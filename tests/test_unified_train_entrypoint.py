from __future__ import annotations

import importlib
import numpy as np
import pathlib
import sys
import torch
import types
import unittest
from collections.abc import Callable
from unittest.mock import patch

from examples.train import parse_args, resolve_config_path
from examples.training_utils import (
    DEFAULT_CONFIGS_BY_ENV_AND_ALGO,
    GPUPointMassVecEnv,
    GymVectorEnv,
    apply_maniskill_horizon_gamma_default,
    build_env,
    load_train_cfg,
    resolve_env_backend,
)
from rsl_rl.env import TurningDoubleWellVecEnv
from rsl_rl.runners import OnPolicyRunner


class FactoryEnv:
    def __init__(self, env_cfg: dict, seed: int, device: str) -> None:
        self.env_cfg = env_cfg
        self.seed = seed
        self.device = device
        self.closed = False

    def close(self) -> None:
        self.closed = True


def make_factory_env(env_cfg: dict, seed: int, device: str) -> tuple[FactoryEnv, Callable[[], None]]:
    env = FactoryEnv(env_cfg, seed, device)
    return env, env.close


class FakeGymVectorEnv:
    def __init__(self, env_id: str, num_envs: int, seed: int = 1, device: str = "cpu") -> None:
        self.env_id = env_id
        self.num_envs = num_envs
        self.seed = seed
        self.device = device
        self.closed = False

    def close(self) -> None:
        self.closed = True


class EpisodeLengthOnlyEnv:
    def __init__(self, max_episode_length: int | torch.Tensor, num_envs: int = 4) -> None:
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.max_episode_length = max_episode_length


class FakeGymSpace:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


class FakeCountingGymEnv:
    def __init__(self) -> None:
        self.spec = types.SimpleNamespace(max_episode_steps=3)
        self.action_space = FakeGymSpace((1,))
        self.observation_space = FakeGymSpace((1,))
        self.reset_calls = 0
        self.step_calls = 0
        self.last_seed = None

    def reset(self, seed: int | None = None):
        self.reset_calls += 1
        self.last_seed = seed
        return np.array([100.0 + self.reset_calls], dtype=np.float32), {}

    def step(self, action: np.ndarray):
        self.step_calls += 1
        return np.array([float(self.step_calls)], dtype=np.float32), 1.0, False, False, {}


class UnifiedTrainEntrypointTest(unittest.TestCase):
    def test_maniskill_gamma_defaults_to_horizon_heuristic(self) -> None:
        for horizon, expected_gamma in ((100, 0.9), (50, 0.8)):
            with self.subTest(horizon=horizon):
                train_cfg = {"algorithm": {"class_name": "DAMDPREPPO"}}

                gamma = apply_maniskill_horizon_gamma_default(train_cfg, horizon)

                self.assertAlmostEqual(gamma, expected_gamma)
                self.assertAlmostEqual(train_cfg["algorithm"]["gamma"], expected_gamma)

    def test_maniskill_gamma_auto_name_uses_horizon_heuristic(self) -> None:
        train_cfg = {
            "algorithm": {"class_name": "DAMDPREPPO", "gamma": "auto_horizon"}
        }

        gamma = apply_maniskill_horizon_gamma_default(train_cfg, 50)

        self.assertAlmostEqual(gamma, 0.8)
        self.assertAlmostEqual(train_cfg["algorithm"]["gamma"], 0.8)

    def test_maniskill_numeric_gamma_remains_an_explicit_override(self) -> None:
        train_cfg = {"algorithm": {"class_name": "DAMDPREPPO", "gamma": 0.85}}

        gamma = apply_maniskill_horizon_gamma_default(train_cfg, 50)

        self.assertAlmostEqual(gamma, 0.85)
        self.assertAlmostEqual(train_cfg["algorithm"]["gamma"], 0.85)

    def test_maniskill_horizon_gamma_rejects_too_short_horizon(self) -> None:
        train_cfg = {"algorithm": {"class_name": "DAMDPREPPO"}}

        with self.assertRaisesRegex(ValueError, "requires max_episode_length > 10"):
            apply_maniskill_horizon_gamma_default(train_cfg, 10)

    def test_pointmass_auto_backend_builds_pointmass_env(self) -> None:
        train_cfg = {
            "seed": 3,
            "env": {
                "kind": "pointmass",
                "num_envs": 2,
                "max_episode_length": 5,
            },
        }

        env, close_fn, backend = build_env("auto", train_cfg, "cpu")

        self.assertEqual(backend, "pointmass")
        self.assertIsInstance(env, GPUPointMassVecEnv)
        close_fn()

    def test_gymnasium_auto_backend_builds_gym_env(self) -> None:
        train_cfg = {
            "seed": 7,
            "env": {
                "kind": "gymnasium",
                "id": "Pendulum-v1",
                "num_envs": 4,
            },
        }

        with patch("examples.training_utils.GymVectorEnv", new=FakeGymVectorEnv):
            env, close_fn, backend = build_env("auto", train_cfg, "cpu")

        self.assertEqual(backend, "gymnasium")
        self.assertEqual(env.env_id, "Pendulum-v1")
        self.assertEqual(env.num_envs, 4)
        close_fn()
        self.assertTrue(env.closed)

    def test_turning_double_well_auto_backend_supports_bounded_and_raw_tanh_actions(self) -> None:
        for action_transform in ("bounded", "tanh"):
            with self.subTest(action_transform=action_transform):
                train_cfg = {
                    "seed": 7,
                    "env": {
                        "kind": "turning_double_well",
                        "num_envs": 2,
                        "max_episode_length": 100,
                        "action_transform": action_transform,
                    },
                }

                env, close_fn, backend = build_env("auto", train_cfg, "cpu")

                self.assertEqual(backend, "turning_double_well")
                self.assertIsInstance(env, TurningDoubleWellVecEnv)
                self.assertEqual(env.action_transform, action_transform)
                policy_actions = (
                    torch.tensor([[-0.5], [0.5]])
                    if action_transform == "bounded"
                    else torch.atanh(torch.tensor([[-0.5], [0.5]]))
                )
                torch.testing.assert_close(
                    env.transform_actions(policy_actions),
                    torch.tensor([[-0.5], [0.5]]),
                )
                close_fn()

    def test_mjlab_auto_backend_uses_external_factory_from_config(self) -> None:
        factory_path = f"{__name__}:make_factory_env"
        train_cfg = {
            "seed": 13,
            "env": {
                "kind": "mjlab",
                "factory": factory_path,
                "num_envs": 4,
            },
        }

        env, close_fn, backend = build_env("auto", train_cfg, "cuda:0")

        self.assertEqual(backend, "mjlab")
        self.assertEqual(env.env_cfg, {"kind": "mjlab", "factory": factory_path, "num_envs": 4})
        self.assertEqual(env.seed, 13)
        self.assertEqual(env.device, "cuda:0")
        close_fn()
        self.assertTrue(env.closed)

    def test_mjlab_backend_requires_external_factory(self) -> None:
        train_cfg = {"seed": 13, "env": {"kind": "mjlab", "num_envs": 4}}

        with self.assertRaisesRegex(ValueError, "mjlab backend requires"):
            build_env("auto", train_cfg, "cuda:0")

    def test_env_factory_import_and_close_hook(self) -> None:
        train_cfg = {"seed": 11, "env": {"custom": True}}
        factory_path = f"{__name__}:make_factory_env"

        env, close_fn, backend = build_env("auto", train_cfg, "cpu", env_factory=factory_path)

        self.assertEqual(backend, "factory")
        self.assertEqual(env.env_cfg, {"custom": True})
        self.assertEqual(env.seed, 11)
        close_fn()
        self.assertTrue(env.closed)

    def test_auto_backend_without_kind_or_id_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "Cannot infer environment backend"):
            resolve_env_backend("auto", {}, None, None)

    def test_default_performance_configs_do_not_use_gymnasium_backend(self) -> None:
        for env_configs in DEFAULT_CONFIGS_BY_ENV_AND_ALGO.values():
            for config_path in env_configs.values():
                train_cfg = load_train_cfg(config_path)
                env_cfg = train_cfg["env"]
                self.assertNotEqual(str(env_cfg["kind"]).lower(), "gymnasium", msg=str(config_path))

    def test_cheetahrun_configs_use_playground_factory(self) -> None:
        for config_path in DEFAULT_CONFIGS_BY_ENV_AND_ALGO["cheetahrun"].values():
            train_cfg = load_train_cfg(config_path)
            env_cfg = train_cfg["env"]

            self.assertEqual(env_cfg["kind"], "mujoco_playground", msg=str(config_path))
            self.assertEqual(env_cfg["factory"], "examples.mujoco_playground_adapter:make_env", msg=str(config_path))
            self.assertEqual(env_cfg["task_id"], "CheetahRun", msg=str(config_path))
            self.assertEqual(env_cfg["impl"], "warp", msg=str(config_path))

    def test_train_entrypoint_resolves_turning_double_well_ppo_smoke_config(self) -> None:
        args = parse_args(["--env", "turning_double_well", "--algo", "ppo"])

        self.assertEqual(
            resolve_config_path(args),
            pathlib.Path("config/checks/ppo_turning_double_well.yaml"),
        )

    def test_train_entrypoint_resolves_cheetahrun_dmerl_maxent_wpo_config(
        self,
    ) -> None:
        args = parse_args(["--env", "cheetahrun", "--algo", "dmerl_maxent_wpo"])

        self.assertEqual(
            resolve_config_path(args),
            pathlib.Path("config/baselines/dmerl_maxent_wpo_cheetahrun.yaml"),
        )

    def test_train_entrypoint_accepts_rollout_layout_overrides(self) -> None:
        args = parse_args(
            [
                "--num-envs",
                "1024",
                "--num-steps-per-env",
                "64",
                "--num-mini-batches",
                "128",
                "--learning-rate",
                "0.0006",
                "--temperature-lr",
                "0.000424264068711928",
                "--lagrangian-lr",
                "0.000424264068711928",
                "--kl-bound",
                "0.10",
                "--prior-std",
                "2.0",
                "--max-env-steps",
                "200000000",
                "--resume-from",
                "stage1/model_final.pt",
                "--environment-step-offset",
                "99876864",
                "--total-environment-step-target",
                "199884800",
            ]
        )

        self.assertEqual(args.num_envs, 1024)
        self.assertEqual(args.num_steps_per_env, 64)
        self.assertEqual(args.num_mini_batches, 128)
        self.assertEqual(args.learning_rate, 0.0006)
        self.assertEqual(args.temperature_lr, 0.000424264068711928)
        self.assertEqual(args.lagrangian_lr, 0.000424264068711928)
        self.assertEqual(args.kl_bound, 0.10)
        self.assertEqual(args.prior_std, 2.0)
        self.assertEqual(args.max_env_steps, 200_000_000)
        self.assertEqual(args.resume_from, pathlib.Path("stage1/model_final.pt"))
        self.assertEqual(args.environment_step_offset, 99_876_864)
        self.assertEqual(args.total_environment_step_target, 199_884_800)

    def test_runner_randomizes_initial_episode_lengths_for_scalar_horizon(self) -> None:
        runner = OnPolicyRunner.__new__(OnPolicyRunner)
        runner.env = EpisodeLengthOnlyEnv(max_episode_length=7)
        torch.manual_seed(0)

        runner._randomize_initial_episode_lengths()

        lengths = runner.env.episode_length_buf
        self.assertEqual(lengths.dtype, torch.long)
        self.assertTrue(torch.all(lengths >= 0))
        self.assertTrue(torch.all(lengths < 7))

    def test_runner_randomizes_initial_episode_lengths_for_tensor_horizon(self) -> None:
        runner = OnPolicyRunner.__new__(OnPolicyRunner)
        max_lengths = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        runner.env = EpisodeLengthOnlyEnv(max_episode_length=max_lengths)
        torch.manual_seed(0)

        runner._randomize_initial_episode_lengths()

        lengths = runner.env.episode_length_buf
        self.assertTrue(torch.all(lengths >= 0))
        self.assertTrue(torch.all(lengths < max_lengths))

    def test_runner_randomization_config_can_be_disabled_or_overridden(self) -> None:
        runner = OnPolicyRunner.__new__(OnPolicyRunner)
        runner.init_at_random_ep_len = False

        self.assertFalse(runner._should_init_at_random_ep_len(None))
        self.assertFalse(runner._should_init_at_random_ep_len(False))
        self.assertTrue(runner._should_init_at_random_ep_len(True))

    def test_runner_resolves_log_interval_from_percent(self) -> None:
        runner = OnPolicyRunner.__new__(OnPolicyRunner)
        runner.log_interval_percent = 2.0

        self.assertEqual(runner._resolve_log_interval(1000), 20)
        self.assertEqual(runner._resolve_log_interval(1500), 30)
        self.assertEqual(runner._resolve_log_interval(1), 1)

        runner.log_interval_percent = 0.0
        self.assertEqual(runner._resolve_log_interval(1000), 1)
        runner.log_interval_percent = -1.0
        self.assertEqual(runner._resolve_log_interval(1000), 1)

    def test_runner_log_emit_schedule_keeps_first_interval_and_final_iteration(self) -> None:
        self.assertTrue(OnPolicyRunner._should_emit_log(it=0, start_it=0, total_it=1000, log_interval=20))
        self.assertFalse(OnPolicyRunner._should_emit_log(it=1, start_it=0, total_it=1000, log_interval=20))
        self.assertTrue(OnPolicyRunner._should_emit_log(it=20, start_it=0, total_it=1000, log_interval=20))
        self.assertTrue(OnPolicyRunner._should_emit_log(it=999, start_it=0, total_it=1000, log_interval=20))
        self.assertTrue(OnPolicyRunner._should_emit_log(it=5, start_it=5, total_it=6, log_interval=1))

    def test_gym_vector_env_uses_episode_length_buffer_for_time_outs(self) -> None:
        created_envs: list[FakeCountingGymEnv] = []

        def make_env(env_id: str) -> FakeCountingGymEnv:
            del env_id
            env = FakeCountingGymEnv()
            created_envs.append(env)
            return env

        fake_gym = types.SimpleNamespace(make=make_env)
        with patch.dict(sys.modules, {"gymnasium": fake_gym}):
            env = GymVectorEnv("Fake-v0", num_envs=2, seed=10, device="cpu")
        env.episode_length_buf[:] = torch.tensor([2, 0], dtype=torch.long)

        obs, rewards, dones, extras = env.step(torch.zeros((2, 1), dtype=torch.float32))

        self.assertEqual(dones.tolist(), [True, False])
        self.assertEqual(extras["time_outs"].tolist(), [True, False])
        self.assertEqual(created_envs[0].reset_calls, 2)
        self.assertEqual(created_envs[1].reset_calls, 1)
        self.assertEqual(float(extras["terminal_observations"]["policy"][0, 0].item()), 1.0)
        self.assertEqual(float(obs["policy"][0, 0].item()), 102.0)
        self.assertEqual(float(obs["policy"][1, 0].item()), 1.0)
        self.assertEqual(rewards.tolist(), [1.0, 1.0])

    def test_example_entrypoints_import(self) -> None:
        importlib.import_module("examples.train")


if __name__ == "__main__":
    unittest.main()
