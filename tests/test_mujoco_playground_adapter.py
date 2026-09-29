from __future__ import annotations

import numpy as np
import torch
import types
import unittest
from unittest.mock import patch

import my_mjlab_envs
from examples.mujoco_playground_adapter import (
    MuJoCoPlaygroundVecEnv,
    _get_domain_randomizer,
    _mujoco_warp_graph_capture_mode,
    _mujoco_warp_reset_without_graph_capture,
    _normalize_warp_graph_mode,
    _patch_mujoco_warp_graph_mode,
    _patch_warp_dtype_mapping,
    _vectorized_keys,
    make_env,
)
from rsl_rl.env import RewardBounds
from rsl_rl.runners import OnPolicyRunner


class FakePlaygroundBackend:
    def __init__(self, *, env_cfg: dict, seed: int, device: torch.device) -> None:
        self.env_cfg = dict(env_cfg)
        self.seed = seed
        self.device = device
        self.task_id = str(env_cfg.get("task_id") or "CheetahRun")
        self.impl = str(env_cfg.get("impl") or "warp")
        self.num_envs = int(env_cfg.get("num_envs", 4))
        self.num_actions = 2
        self.max_episode_length = 3
        self.action_repeat = 1
        self.reward_bounds = RewardBounds(0.0, 1.0, "fake_dm_control_suite")
        self.last_episode_lengths = torch.zeros(self.num_envs, dtype=torch.long, device=device)
        self.last_actions = None
        self.last_query_actions = None

    def current_observations(self) -> dict[str, torch.Tensor]:
        state = torch.arange(self.num_envs * 3, dtype=torch.float32, device=self.device).reshape(self.num_envs, 3)
        privileged = state + 100.0
        return {"state": state, "privileged_state": privileged}

    def centers_of_mass(self) -> torch.Tensor:
        index = torch.arange(self.num_envs, dtype=torch.float32, device=self.device)
        return torch.stack((index, -index, torch.ones_like(index)), dim=-1)

    def set_episode_lengths(self, episode_length_buf: torch.Tensor) -> None:
        self.last_episode_lengths = episode_length_buf.detach().clone()

    def render(
        self,
        *,
        env_index: int,
        height: int,
        width: int,
        camera: str | None,
        scene_option: object | None = None,
    ) -> np.ndarray:
        del env_index, camera, scene_option
        return np.zeros((height, width, 3), dtype=np.uint8)

    def render_many(
        self,
        *,
        env_indices: list[int] | None,
        height: int,
        width: int,
        camera: str | None,
        scene_option: object | None = None,
    ) -> list[np.ndarray]:
        del camera, scene_option
        indices = list(range(self.num_envs)) if env_indices is None else env_indices
        return [
            np.full((height, width, 3), env_index, dtype=np.uint8)
            for env_index in indices
        ]

    def capture_transition_query_state(self, episode_length_buf: torch.Tensor) -> dict:
        return {"episode_length_buf": episode_length_buf.detach().clone()}

    def query_transition_state(
        self, query_state: dict, env_ids: torch.Tensor, actions: torch.Tensor
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict]:
        self.last_query_actions = actions.detach().clone()
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        next_lengths = query_state["episode_length_buf"].to(self.device)[env_ids] + self.action_repeat
        time_outs = next_lengths >= self.max_episode_length
        dones = time_outs.clone()
        obs = {"state": torch.full((env_ids.shape[0], 3), 7.0, device=self.device)}
        terminal_observations = {
            "state": torch.full((env_ids.shape[0], 3), 9.0, device=self.device),
            "privileged_state": torch.full((env_ids.shape[0], 3), 11.0, device=self.device),
        }
        rewards = env_ids.to(dtype=torch.float32)
        return obs, rewards, dones, {
            "time_outs": time_outs,
            "terminal_observations": terminal_observations,
            "log": {"fake_metric": 1.5},
        }

    def step(self, actions: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict]:
        self.last_actions = actions.detach().clone()
        next_lengths = self.last_episode_lengths + self.action_repeat
        time_outs = next_lengths >= self.max_episode_length
        dones = time_outs.clone()
        obs = {"state": torch.full((self.num_envs, 3), 7.0, device=self.device)}
        terminal_observations = {
            "state": torch.full((self.num_envs, 3), 9.0, device=self.device),
            "privileged_state": torch.full((self.num_envs, 3), 11.0, device=self.device),
        }
        rewards = torch.arange(self.num_envs, dtype=torch.float32, device=self.device)
        return obs, rewards, dones, {
            "time_outs": time_outs,
            "terminal_observations": terminal_observations,
            "log": {"fake_metric": 1.5},
        }


class MuJoCoPlaygroundAdapterTest(unittest.TestCase):
    def test_domain_randomization_can_be_disabled_without_registry_lookup(self) -> None:
        class FakeRegistry:
            def get_domain_randomizer(self, task_id: str) -> object:
                raise AssertionError(f"unexpected lookup for {task_id}")

        self.assertIsNone(
            _get_domain_randomizer(
                FakeRegistry(),
                "G1JoystickFlatTerrain",
                enabled=False,
            )
        )

    def test_domain_randomization_remains_enabled_by_default(self) -> None:
        expected = object()

        class FakeRegistry:
            def get_domain_randomizer(self, task_id: str) -> object:
                self.task_id = task_id
                return expected

        registry = FakeRegistry()
        self.assertIs(
            _get_domain_randomizer(
                registry,
                "G1JoystickFlatTerrain",
                enabled=True,
            ),
            expected,
        )
        self.assertEqual(registry.task_id, "G1JoystickFlatTerrain")

    def test_declared_reward_bounds_are_exposed(self) -> None:
        backend = FakePlaygroundBackend(
            env_cfg={"num_envs": 2}, seed=1, device=torch.device("cpu")
        )
        env = MuJoCoPlaygroundVecEnv(
            backend=backend,
            env_cfg={"num_envs": 2},
            seed=1,
            device="cpu",
        )

        self.assertEqual(
            env.get_reward_bounds(),
            RewardBounds(0.0, 1.0, "fake_dm_control_suite"),
        )

    def test_vectorized_keys_repeat_identical_seed_groups(self) -> None:
        fake_jax = types.SimpleNamespace(
            random=types.SimpleNamespace(
                split=lambda key, size: np.arange(size * 2).reshape(size, 2)
                + key
            )
        )

        keys = _vectorized_keys(
            fake_jax,
            np,
            7,
            6,
            repeated_seed_group_size=2,
        )

        self.assertEqual(keys.shape, (6, 2))
        np.testing.assert_array_equal(keys[:2], keys[2:4])
        np.testing.assert_array_equal(keys[:2], keys[4:])

    def test_vectorized_keys_reject_invalid_group_size(self) -> None:
        fake_jax = types.SimpleNamespace(
            random=types.SimpleNamespace(split=lambda key, size: np.zeros((size, 2)))
        )

        with self.assertRaisesRegex(ValueError, "divide num_envs"):
            _vectorized_keys(
                fake_jax,
                np,
                0,
                6,
                repeated_seed_group_size=4,
            )

    def test_warp_reset_temporarily_disables_graph_capture(self) -> None:
        try:
            from mujoco.mjx.third_party.warp._src.jax_experimental import ffi as warp_ffi
            from mujoco.mjx.warp import ffi as mjx_warp_ffi
        except ModuleNotFoundError:
            self.skipTest("MuJoCo Playground extras are not installed")

        original = mjx_warp_ffi.jax_callable_variadic_tuple
        calls = []

        def fake_callable(*args: object, **kwargs: object) -> str:
            calls.append((args, kwargs))
            return "callable"

        mjx_warp_ffi.jax_callable_variadic_tuple = fake_callable
        try:
            with _mujoco_warp_reset_without_graph_capture():
                self.assertEqual(mjx_warp_ffi.jax_callable_variadic_tuple("reset"), "callable")
            self.assertIs(mjx_warp_ffi.jax_callable_variadic_tuple, fake_callable)
        finally:
            mjx_warp_ffi.jax_callable_variadic_tuple = original

        self.assertEqual(calls[0][1]["graph_mode"], warp_ffi.GraphMode.NONE)

    def test_warp_staged_mode_is_forwarded_during_tracing(self) -> None:
        try:
            from mujoco.mjx.third_party.warp._src.jax_experimental import ffi as warp_ffi
            from mujoco.mjx.warp import ffi as mjx_warp_ffi
        except ModuleNotFoundError:
            self.skipTest("MuJoCo Playground extras are not installed")

        original = mjx_warp_ffi.jax_callable_variadic_tuple
        calls = []

        def fake_callable(*args: object, **kwargs: object) -> str:
            calls.append((args, kwargs))
            return "callable"

        mjx_warp_ffi.jax_callable_variadic_tuple = fake_callable
        try:
            with _mujoco_warp_graph_capture_mode("warp-staged"):
                self.assertEqual(
                    mjx_warp_ffi.jax_callable_variadic_tuple("step"),
                    "callable",
                )
            self.assertIs(mjx_warp_ffi.jax_callable_variadic_tuple, fake_callable)
        finally:
            mjx_warp_ffi.jax_callable_variadic_tuple = original

        self.assertEqual(calls[0][1]["graph_mode"], warp_ffi.GraphMode.WARP_STAGED)

    def test_warp_graph_mode_validation_lists_supported_modes(self) -> None:
        self.assertEqual(_normalize_warp_graph_mode("WARP-STAGED-EX"), "warp_staged_ex")
        with self.assertRaisesRegex(ValueError, "warp_staged_ex"):
            _normalize_warp_graph_mode("unknown")

    def test_mujoco_graph_mode_compatibility_bridge(self) -> None:
        try:
            from mujoco.mjx.third_party.warp._src.jax_experimental import ffi as warp_ffi
            from mujoco.mjx.warp import types as mjx_warp_types
        except ModuleNotFoundError:
            self.skipTest("MuJoCo Playground extras are not installed")

        original = mjx_warp_types.GraphMode
        mjx_warp_types.GraphMode = int
        try:
            _patch_mujoco_warp_graph_mode()
            self.assertIs(mjx_warp_types.GraphMode, warp_ffi.GraphMode)
        finally:
            mjx_warp_types.GraphMode = original

    def test_make_env_defaults_to_cheetah_run_and_warp(self) -> None:
        with patch("examples.mujoco_playground_adapter.MuJoCoPlaygroundBackend", new=FakePlaygroundBackend):
            env = make_env({"num_envs": 5}, seed=17, device="cpu")

        self.assertIsInstance(env, MuJoCoPlaygroundVecEnv)
        self.assertEqual(env.cfg["task_id"], "CheetahRun")
        self.assertEqual(env.cfg["impl"], "warp")
        self.assertEqual(env.num_envs, 5)
        self.assertEqual(env.backend.seed, 17)

    def test_top_level_factory_alias_uses_adapter(self) -> None:
        with patch("examples.mujoco_playground_adapter.MuJoCoPlaygroundBackend", new=FakePlaygroundBackend):
            env = my_mjlab_envs.make_env({"task_id": "CheetahRun", "num_envs": 2}, seed=3, device="cpu")

        self.assertIsInstance(env, MuJoCoPlaygroundVecEnv)
        self.assertEqual(env.num_envs, 2)

    def test_observations_map_to_policy_and_critic_keys(self) -> None:
        backend = FakePlaygroundBackend(env_cfg={"num_envs": 2}, seed=1, device=torch.device("cpu"))
        env = MuJoCoPlaygroundVecEnv(backend=backend, env_cfg={"num_envs": 2}, seed=1, device="cpu")

        obs = env.get_observations()

        self.assertEqual(set(obs.keys()), {"state", "privileged_state", "policy", "critic"})
        self.assertTrue(torch.equal(obs["policy"], obs["state"]))
        self.assertTrue(torch.equal(obs["critic"], obs["privileged_state"]))

    def test_centers_of_mass_delegate_to_backend(self) -> None:
        backend = FakePlaygroundBackend(
            env_cfg={"num_envs": 3}, seed=1, device=torch.device("cpu")
        )
        env = MuJoCoPlaygroundVecEnv(
            backend=backend,
            env_cfg={"num_envs": 3},
            seed=1,
            device="cpu",
        )

        centers = env.centers_of_mass()

        torch.testing.assert_close(
            centers,
            torch.tensor(
                [[0.0, 0.0, 1.0], [1.0, -1.0, 1.0], [2.0, -2.0, 1.0]]
            ),
        )

    def test_render_delegates_one_vectorized_environment_to_backend(self) -> None:
        backend = FakePlaygroundBackend(
            env_cfg={"num_envs": 2}, seed=1, device=torch.device("cpu")
        )
        env = MuJoCoPlaygroundVecEnv(
            backend=backend,
            env_cfg={"num_envs": 2},
            seed=1,
            device="cpu",
        )

        frame = env.render(env_index=1, height=120, width=160, camera="track")

        self.assertEqual(frame.shape, (120, 160, 3))

    def test_render_many_delegates_selected_vectorized_environments(self) -> None:
        backend = FakePlaygroundBackend(
            env_cfg={"num_envs": 3}, seed=1, device=torch.device("cpu")
        )
        env = MuJoCoPlaygroundVecEnv(
            backend=backend,
            env_cfg={"num_envs": 3},
            seed=1,
            device="cpu",
        )

        frames = env.render_many(
            env_indices=[2, 0], height=60, width=80, camera="track"
        )

        self.assertEqual(len(frames), 2)
        self.assertEqual(frames[0].shape, (60, 80, 3))
        self.assertTrue(np.all(frames[0] == 2))
        self.assertTrue(np.all(frames[1] == 0))

    def test_episode_length_buffer_syncs_before_step_and_resets_timeouts(self) -> None:
        backend = FakePlaygroundBackend(env_cfg={"num_envs": 2}, seed=1, device=torch.device("cpu"))
        env = MuJoCoPlaygroundVecEnv(backend=backend, env_cfg={"num_envs": 2}, seed=1, device="cpu")
        env.episode_length_buf[:] = torch.tensor([2, 0], dtype=torch.long)

        obs, rewards, dones, extras = env.step(torch.zeros((2, 2), dtype=torch.float32))

        self.assertEqual(backend.last_episode_lengths.tolist(), [2, 0])
        self.assertEqual(dones.tolist(), [True, False])
        self.assertEqual(extras["time_outs"].tolist(), [True, False])
        self.assertEqual(env.episode_length_buf.tolist(), [0, 1])
        self.assertEqual(rewards.tolist(), [0.0, 1.0])
        self.assertTrue(torch.all(obs["policy"] == 7.0))
        self.assertTrue(torch.all(extras["terminal_observations"]["policy"] == 9.0))
        self.assertTrue(torch.all(extras["terminal_observations"]["critic"] == 11.0))

    def test_opt_in_tanh_transform_is_applied_at_environment_boundary(self) -> None:
        backend = FakePlaygroundBackend(env_cfg={"num_envs": 2}, seed=1, device=torch.device("cpu"))
        env = MuJoCoPlaygroundVecEnv(backend=backend, env_cfg={"num_envs": 2}, seed=1, device="cpu")
        latent_actions = torch.tensor([[0.0, 2.0], [-2.0, 0.5]])

        env.set_action_transform("tanh")
        env.step(latent_actions)

        self.assertEqual(env.cfg["action_transform"], "tanh")
        self.assertTrue(torch.allclose(backend.last_actions, torch.tanh(latent_actions)))

    def test_query_transitions_match_step_shapes_without_mutating_live_state(self) -> None:
        backend = FakePlaygroundBackend(env_cfg={"num_envs": 3}, seed=1, device=torch.device("cpu"))
        env = MuJoCoPlaygroundVecEnv(backend=backend, env_cfg={"num_envs": 3}, seed=1, device="cpu")
        env.episode_length_buf[:] = torch.tensor([2, 0, 1], dtype=torch.long)
        backend.last_episode_lengths[:] = torch.tensor([99, 99, 99], dtype=torch.long)

        query_state = env.capture_transition_query_state()
        result = env.query_transitions(
            query_state,
            torch.tensor([0, 2], dtype=torch.long),
            torch.zeros((2, 2), dtype=torch.float32),
        )

        self.assertTrue(env.supports_transition_queries())
        self.assertEqual(query_state.episode_length_buf.tolist(), [2, 0, 1])
        self.assertEqual(result.observations.batch_size, torch.Size([2]))
        self.assertEqual(result.dones.tolist(), [True, False])
        self.assertEqual(result.extras["time_outs"].tolist(), [True, False])
        self.assertEqual(result.rewards.tolist(), [0.0, 2.0])
        self.assertTrue(torch.all(result.observations["policy"] == 7.0))
        self.assertTrue(torch.all(result.extras["terminal_observations"]["critic"] == 11.0))
        self.assertEqual(env.episode_length_buf.tolist(), [2, 0, 1])
        self.assertEqual(backend.last_episode_lengths.tolist(), [99, 99, 99])

    def test_captured_transition_state_can_be_restored_for_evaluation(self) -> None:
        backend = FakePlaygroundBackend(env_cfg={"num_envs": 3}, seed=1, device=torch.device("cpu"))
        env = MuJoCoPlaygroundVecEnv(backend=backend, env_cfg={"num_envs": 3}, seed=1, device="cpu")
        env.episode_length_buf[:] = torch.tensor([2, 1, 0], dtype=torch.long)
        captured = env.capture_transition_query_state()
        env.episode_length_buf.zero_()
        backend.env_state = {"changed": True}

        env.restore_transition_query_state(captured)

        self.assertEqual(env.episode_length_buf.tolist(), [2, 1, 0])
        self.assertEqual(backend.env_state["episode_length_buf"].tolist(), [2, 1, 0])

    def test_transition_queries_apply_the_same_tanh_as_live_steps(self) -> None:
        backend = FakePlaygroundBackend(env_cfg={"num_envs": 2}, seed=1, device=torch.device("cpu"))
        env = MuJoCoPlaygroundVecEnv(backend=backend, env_cfg={"num_envs": 2}, seed=1, device="cpu")
        env.set_action_transform("tanh")
        query_state = env.capture_transition_query_state()
        latent_actions = torch.tensor([[3.0, -3.0]])

        env.query_transitions(query_state, torch.tensor([0]), latent_actions)

        self.assertTrue(torch.allclose(backend.last_query_actions, torch.tanh(latent_actions)))

    def test_runner_initial_clock_randomization_syncs_to_backend_on_observation(self) -> None:
        backend = FakePlaygroundBackend(env_cfg={"num_envs": 4}, seed=1, device=torch.device("cpu"))
        env = MuJoCoPlaygroundVecEnv(backend=backend, env_cfg={"num_envs": 4}, seed=1, device="cpu")
        runner = OnPolicyRunner.__new__(OnPolicyRunner)
        runner.env = env
        torch.manual_seed(0)

        runner._randomize_initial_episode_lengths()
        env.get_observations()

        self.assertEqual(backend.last_episode_lengths.tolist(), env.episode_length_buf.tolist())

    def test_missing_playground_dependency_has_clear_error(self) -> None:
        with patch("examples.mujoco_playground_adapter.MuJoCoPlaygroundBackend", side_effect=ModuleNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "MuJoCo Playground adapter dependencies are missing"):
                make_env({"num_envs": 2}, seed=1, device="cpu")

    def test_warp_construction_error_reports_versions(self) -> None:
        error = AttributeError("type object 'int' has no attribute 'WARP'")
        with patch("examples.mujoco_playground_adapter.MuJoCoPlaygroundBackend", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "Failed to construct the MuJoCo Playground Warp environment"):
                make_env({"num_envs": 2}, seed=1, device="cpu")

    def test_warp_dtype_mapping_shim_uses_private_mapping_when_public_mapping_is_missing(self) -> None:
        marker = object()
        warp_module = types.SimpleNamespace(types=types.SimpleNamespace())
        private_types = types.SimpleNamespace(warp_type_to_np_dtype=marker)

        with patch.dict("sys.modules", {"warp._src": types.SimpleNamespace(types=private_types)}):
            _patch_warp_dtype_mapping(warp_module)

        self.assertIs(warp_module.types.warp_type_to_np_dtype, marker)


if __name__ == "__main__":
    unittest.main()
