from __future__ import annotations

import copy
import torch
import types
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from examples.isaaclab_adapter import IsaacLabVecEnv
from examples.maniskill3_adapter import ManiSkill3VecEnv
from examples.training_utils import (
    DEFAULT_CONFIGS_BY_ENV_AND_ALGO,
    NAMED_BENCHMARK_ENV_DEFAULTS,
    apply_named_benchmark_defaults,
    build_env,
    load_train_cfg,
    resolve_env_backend,
)
from rsl_rl.env import ActionChunkingVecEnv
from rsl_rl.runners import OnPolicyRunner


@dataclass(frozen=True)
class _Space:
    shape: tuple[int, ...]


class _FakeManiSkillBase:
    def __init__(self, num_envs: int) -> None:
        self.device = torch.device("cpu")
        self.max_episode_steps = 5
        self.elapsed_steps = torch.zeros(num_envs, dtype=torch.long)
        self.single_action_space = _Space((2,))


class _FakeManiSkillVectorEnv:
    def __init__(
        self,
        num_envs: int = 2,
        finish_episodes: bool = True,
        simultaneous_boundary: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.device = torch.device("cpu")
        self.unwrapped = _FakeManiSkillBase(num_envs)
        self.finish_episodes = finish_episodes
        self.simultaneous_boundary = simultaneous_boundary
        self.closed = False
        self.last_actions: torch.Tensor | None = None
        self.steps = 0

    def reset(self, seed: int | None = None) -> tuple[dict[str, torch.Tensor], dict]:
        del seed
        self.unwrapped.elapsed_steps.zero_()
        return {
            "state": torch.zeros(self.num_envs, 3),
            "privileged_state": torch.full((self.num_envs, 4), 10.0),
        }, {}

    def step(
        self,
        actions: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        self.last_actions = actions.clone()
        self.steps += 1
        self.unwrapped.elapsed_steps += 1
        terminal = {
            "state": torch.full((self.num_envs, 3), float(self.steps)),
            "privileged_state": torch.full((self.num_envs, 4), float(10 + self.steps)),
        }
        observations = {key: value.clone() for key, value in terminal.items()}
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.finish_episodes:
            truncated[0] = True
            terminated[1] = True
            if self.simultaneous_boundary:
                terminated[0] = True
            observations["state"][0] = 100.0
            observations["state"][1] = 200.0
            observations["privileged_state"][0] = 110.0
            observations["privileged_state"][1] = 210.0
            self.unwrapped.elapsed_steps[truncated | terminated] = 0
        info = {
            "final_observation": terminal,
            "final_info": {
                "episode": {
                    "return": torch.tensor([3.0, 4.0]),
                    "episode_len": torch.tensor([1.0, 1.0]),
                }
            },
        }
        return observations, torch.ones(self.num_envs), terminated, truncated, info

    def close(self) -> None:
        self.closed = True


class _FakeDeferredManiSkillVectorEnv:
    """Small no-autoreset vector env used to exercise chunk boundary handling."""

    def __init__(self) -> None:
        self.num_envs = 2
        self.device = torch.device("cpu")
        self.unwrapped = _FakeManiSkillBase(self.num_envs)
        self.unwrapped.single_action_space = _Space((1,))
        self.auto_reset = False
        self.state = torch.zeros(self.num_envs, 1)
        self.action_history: list[torch.Tensor] = []
        self.partial_resets: list[torch.Tensor] = []

    def reset(
        self,
        seed: int | None = None,
        options: dict | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict]:
        del seed
        if options is None or "env_idx" not in options:
            env_idx = torch.arange(self.num_envs)
            self.state.zero_()
            self.unwrapped.elapsed_steps.zero_()
        else:
            env_idx = torch.as_tensor(options["env_idx"], dtype=torch.long)
            self.partial_resets.append(env_idx.clone())
            self.state[env_idx] = -10.0
            self.unwrapped.elapsed_steps[env_idx] = 0
        return {"state": self.state.clone()}, {}

    def step(
        self,
        actions: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        actions = actions.reshape(self.num_envs, 1)
        self.action_history.append(actions.clone())
        self.state += actions
        self.unwrapped.elapsed_steps += 1
        terminated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated = torch.zeros(self.num_envs, dtype=torch.bool)
        truncated[0] = self.unwrapped.elapsed_steps[0] >= 2
        info = {
            "episode": {
                "return": self.state[:, 0].clone(),
                "episode_len": self.unwrapped.elapsed_steps.clone(),
            }
        }
        return (
            {"state": self.state.clone()},
            actions[:, 0].clone(),
            terminated,
            truncated,
            info,
        )

    def render(self) -> torch.Tensor:
        return self.state[:, None, None, :].expand(-1, 2, 2, 3).clone()

    def close(self) -> None:
        pass


class _FakeIsaacBase:
    def __init__(self, finite_horizon: bool = False) -> None:
        self.num_envs = 2
        self.device = torch.device("cpu")
        self.single_action_space = _Space((2,))
        self.max_episode_length = 8
        self.episode_length_buf = torch.zeros(2, dtype=torch.long)
        self.cfg = types.SimpleNamespace(is_finite_horizon=finite_horizon)
        self.current = torch.zeros(2, 3)
        self.last_actions: torch.Tensor | None = None
        self.seed_value: int | None = None

    def seed(self, seed: int) -> int:
        self.seed_value = seed
        return seed

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return {"policy": self.current.clone(), "critic": self.current.clone() + 10.0}

    def _reset_idx(self, env_ids: torch.Tensor) -> None:
        self.current[env_ids] = -5.0
        self.episode_length_buf[env_ids] = 0


class _FakeIsaacEnv:
    def __init__(self, finite_horizon: bool = False) -> None:
        self.unwrapped = _FakeIsaacBase(finite_horizon=finite_horizon)
        self.closed = False

    def reset(self) -> tuple[dict[str, torch.Tensor], dict]:
        self.unwrapped.current.zero_()
        self.unwrapped.episode_length_buf.zero_()
        return self.unwrapped._get_observations(), {}

    def step(
        self,
        actions: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        self.unwrapped.last_actions = actions.clone()
        self.unwrapped.current += 2.0
        self.unwrapped.episode_length_buf += 1
        terminated = torch.tensor([False, False])
        truncated = torch.tensor([True, False])
        self.unwrapped._reset_idx((terminated | truncated).nonzero(as_tuple=False).squeeze(-1))
        return (
            self.unwrapped._get_observations(),
            torch.tensor([1.0, 2.0]),
            terminated,
            truncated,
            {"log": {"/task/progress": torch.tensor(0.5)}},
        )

    def close(self) -> None:
        self.closed = True


class _FakeSimulationApp:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


class RoboticsBenchmarkAdapterTest(unittest.TestCase):
    def test_named_benchmarks_cover_every_cli_algorithm(self) -> None:
        expected = {
            "ppo",
            "reppo",
            "dmerl_maxent_wpo",
            "da_mdp_ppo",
            "da_mdp_reppo",
            "da_mdp_wpo",
        }
        for benchmark in ("maniskill3", "isaaclab"):
            self.assertEqual(set(DEFAULT_CONFIGS_BY_ENV_AND_ALGO[benchmark]), expected)
            self.assertIn(benchmark, NAMED_BENCHMARK_ENV_DEFAULTS)

    def test_named_benchmark_defaults_replace_only_the_environment(self) -> None:
        cfg = load_train_cfg(DEFAULT_CONFIGS_BY_ENV_AND_ALGO["maniskill3"]["da_mdp_ppo"])
        original_algorithm = copy.deepcopy(cfg["algorithm"])

        apply_named_benchmark_defaults(cfg, "maniskill3", "da_mdp_ppo")

        self.assertEqual(cfg["env"]["kind"], "maniskill3")
        self.assertEqual(cfg["env"]["task_id"], "PickCube-v1")
        self.assertEqual(cfg["algorithm"], original_algorithm)
        self.assertEqual(cfg["max_iterations"], 1000)
        self.assertEqual(cfg["obs_groups"]["critic"], ["critic"])

    def test_backend_resolution_and_first_class_factory_routing(self) -> None:
        self.assertEqual(resolve_env_backend("auto", {"kind": "maniskill"}, None, None), "maniskill3")
        self.assertEqual(resolve_env_backend("auto", {"kind": "isaac_lab"}, None, None), "isaaclab")

        fake = _FakeManiSkillVectorEnv()
        adapted = ManiSkill3VecEnv(fake, {"task_id": "PickCube-v1"}, seed=1, device="cpu")
        with patch("examples.maniskill3_adapter.make_env", return_value=adapted):
            env, close_fn, backend = build_env(
                "auto",
                {"seed": 1, "env": {"kind": "maniskill3", "task_id": "PickCube-v1"}},
                "cpu",
            )
        self.assertIs(env, adapted)
        self.assertEqual(backend, "maniskill3")
        close_fn()
        self.assertTrue(fake.closed)

    def test_maniskill_adapter_preserves_terminal_observations_and_metrics(self) -> None:
        native = _FakeManiSkillVectorEnv()
        env = ManiSkill3VecEnv(native, {"task_id": "PickCube-v1", "clip_actions": 0.5}, 7, "cpu")
        env.set_action_transform("tanh")

        observations, rewards, dones, extras = env.step(torch.tensor([[10.0, -10.0], [0.0, 0.0]]))

        self.assertEqual(dones.tolist(), [True, True])
        self.assertEqual(extras["time_outs"].tolist(), [True, False])
        self.assertEqual(extras["success_bootstraps"].tolist(), [False, False])
        torch.testing.assert_close(
            extras["terminal_observations"]["policy"],
            torch.full((2, 3), 1.0),
        )
        torch.testing.assert_close(
            extras["terminal_observations"]["critic"],
            torch.full((2, 4), 11.0),
        )
        torch.testing.assert_close(observations["policy"][0], torch.full((3,), 100.0))
        torch.testing.assert_close(observations["policy"][1], torch.full((3,), 200.0))
        self.assertEqual(rewards.tolist(), [1.0, 1.0])
        self.assertLessEqual(float(native.last_actions.abs().max()), 0.5)
        self.assertEqual(extras["episode"]["return"].tolist(), [3.0, 4.0])

    def test_maniskill_can_bootstrap_success_without_relabeling_timeouts(self) -> None:
        native = _FakeManiSkillVectorEnv()
        env = ManiSkill3VecEnv(
            native,
            {"task_id": "PickCube-v1", "bootstrap_on_success": True},
            7,
            "cpu",
        )

        _, _, dones, extras = env.step(torch.zeros(2, 2))

        self.assertEqual(dones.tolist(), [True, True])
        self.assertEqual(extras["time_outs"].tolist(), [True, False])
        self.assertEqual(extras["success_bootstraps"].tolist(), [False, True])

    def test_maniskill_true_termination_precedes_a_simultaneous_timeout(self) -> None:
        native = _FakeManiSkillVectorEnv(simultaneous_boundary=True)
        env = ManiSkill3VecEnv(native, {"task_id": "PickCube-v1"}, 7, "cpu")

        _, _, dones, extras = env.step(torch.zeros(2, 2))

        self.assertEqual(dones.tolist(), [True, True])
        self.assertEqual(extras["time_outs"].tolist(), [False, False])

    def test_maniskill_chunk_defers_reset_until_all_substeps_finish(self) -> None:
        native = _FakeDeferredManiSkillVectorEnv()
        base_env = ManiSkill3VecEnv(
            native,
            {
                "task_id": "PickCube-v1",
                "clip_actions": None,
                "capture_terminal_render": True,
            },
            7,
            "cpu",
        )
        env = ActionChunkingVecEnv(base_env, action_chunk_size=4)

        observations, rewards, dones, extras = env.step(
            torch.tensor(
                [
                    [1.0, 2.0, 99.0, 99.0],
                    [4.0, 5.0, 6.0, 7.0],
                ]
            )
        )

        self.assertEqual(
            [actions[:, 0].tolist() for actions in native.action_history],
            [[1.0, 4.0], [2.0, 5.0], [0.0, 6.0], [0.0, 7.0]],
        )
        torch.testing.assert_close(rewards, torch.tensor([3.0, 22.0]))
        self.assertEqual(dones.tolist(), [True, False])
        self.assertEqual(extras["time_outs"].tolist(), [True, False])
        self.assertEqual(
            extras["action_chunk_active"].tolist(),
            [[True, True], [True, True], [False, True], [False, True]],
        )
        torch.testing.assert_close(
            extras["terminal_observations"]["policy"][0, 0],
            torch.tensor(3.0),
        )
        torch.testing.assert_close(
            observations["policy"][:, 0],
            torch.tensor([-10.0, 22.0]),
        )
        self.assertEqual(base_env.episode_length_buf.tolist(), [0, 4])
        self.assertEqual([indices.tolist() for indices in native.partial_resets], [[0]])
        torch.testing.assert_close(
            extras["terminal_render"][0],
            torch.full((2, 2, 3), 3.0),
        )

    def test_maniskill_captures_terminal_render_before_partial_reset(self) -> None:
        native = _FakeDeferredManiSkillVectorEnv()
        env = ManiSkill3VecEnv(
            native,
            {
                "task_id": "PickCube-v1",
                "clip_actions": None,
                "capture_terminal_render": True,
            },
            7,
            "cpu",
        )

        env.step(torch.ones(2, 1))
        observations, _, dones, extras = env.step(torch.ones(2, 1))

        self.assertEqual(dones.tolist(), [True, False])
        torch.testing.assert_close(
            extras["terminal_render"][0],
            torch.full((2, 2, 3), 2.0),
        )
        torch.testing.assert_close(observations["policy"][0], torch.tensor([-10.0]))
        torch.testing.assert_close(env.render()[0], torch.full((2, 2, 3), -10.0))

    def test_isaaclab_adapter_captures_pre_reset_observations(self) -> None:
        native = _FakeIsaacEnv()
        simulation_app = _FakeSimulationApp()
        env = IsaacLabVecEnv(native, {"task_id": "Isaac-Ant-Direct-v0"}, 13, "cpu", simulation_app)

        observations, rewards, dones, extras = env.step(torch.zeros(2, 2))

        self.assertEqual(native.unwrapped.seed_value, 13)
        self.assertEqual(dones.tolist(), [True, False])
        self.assertEqual(extras["time_outs"].tolist(), [True, False])
        torch.testing.assert_close(
            extras["terminal_observations"]["policy"],
            torch.full((2, 3), 2.0),
        )
        torch.testing.assert_close(
            extras["terminal_observations"]["critic"],
            torch.full((2, 3), 12.0),
        )
        torch.testing.assert_close(observations["policy"][0], torch.full((3,), -5.0))
        self.assertEqual(rewards.tolist(), [1.0, 2.0])
        self.assertIn("/task/progress", extras["log"])

        env.close()
        self.assertTrue(native.closed)
        self.assertTrue(simulation_app.closed)

    def test_isaaclab_finite_horizon_truncation_is_a_true_terminal(self) -> None:
        env = IsaacLabVecEnv(_FakeIsaacEnv(finite_horizon=True), {}, 1, "cpu")

        _, _, dones, extras = env.step(torch.zeros(2, 2))

        self.assertEqual(dones.tolist(), [True, False])
        self.assertEqual(extras["time_outs"].tolist(), [False, False])

    def test_da_mdp_runner_collects_from_maniskill_adapter(self) -> None:
        native = _FakeManiSkillVectorEnv(num_envs=4, finish_episodes=False)
        env = ManiSkill3VecEnv(native, {"task_id": "PickCube-v1"}, 0, "cpu")
        cfg = load_train_cfg(DEFAULT_CONFIGS_BY_ENV_AND_ALGO["maniskill3"]["da_mdp_ppo"])
        apply_named_benchmark_defaults(cfg, "maniskill3", "da_mdp_ppo")
        cfg["num_steps_per_env"] = 2
        cfg["max_iterations"] = 1
        cfg["policy"]["actor_hidden_dims"] = [16]
        cfg["policy"]["critic_hidden_dims"] = [16]
        cfg["policy"]["diffusion_steps"] = 2
        cfg["policy"]["num_time_frequencies"] = 4
        cfg["policy"]["num_critic_bins"] = 31
        cfg["algorithm"]["num_mini_batches"] = 2
        cfg["algorithm"]["num_learning_epochs"] = 1

        runner = OnPolicyRunner(env=env, train_cfg=cfg, log_dir=None, device="cpu")
        summary = runner.learn(1, init_at_random_ep_len=False)

        self.assertEqual(summary.environment_steps, 8)
        self.assertEqual(native.steps, 2)


if __name__ == "__main__":
    unittest.main()
