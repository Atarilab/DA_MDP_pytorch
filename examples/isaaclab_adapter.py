from __future__ import annotations

import importlib
import torch
from collections.abc import Mapping
from tensordict import TensorDict
from typing import Any

from examples.torch_vec_env_adapter import (
    TorchVectorActionMixin,
    action_dimension,
    clone_tensor_tree,
    episode_metrics,
    native_reward_bounds,
)
from rsl_rl.env import RewardBounds, VecEnv


class _TerminalObservationCapture:
    """Capture Isaac Lab observations immediately before its internal auto-reset."""

    def __init__(self, env: Any) -> None:
        self.env = env
        self.original_reset_idx = env._reset_idx
        self.observations: Any | None = None

        def reset_idx_with_capture(env_ids: Any) -> Any:
            self.observations = clone_tensor_tree(_current_isaac_observations(self.env))
            return self.original_reset_idx(env_ids)

        env._reset_idx = reset_idx_with_capture

    def clear(self) -> None:
        self.observations = None

    def restore(self) -> None:
        self.env._reset_idx = self.original_reset_idx


class IsaacLabVecEnv(TorchVectorActionMixin, VecEnv):
    """RSL-RL adapter for Isaac Lab manager-based and direct environments."""

    def __init__(
        self,
        env: Any,
        env_cfg: dict,
        seed: int,
        device: str | torch.device,
        simulation_app: Any | None = None,
    ) -> None:
        self.env = env
        self.unwrapped = getattr(env, "unwrapped", env)
        self.simulation_app = simulation_app
        self.num_envs = int(self.unwrapped.num_envs)
        self.device = torch.device(getattr(self.unwrapped, "device", device))
        self.num_actions = action_dimension(env, self.num_envs)
        self.max_episode_length = int(self.unwrapped.max_episode_length)
        self.action_transform = str(env_cfg.get("action_transform", "none")).lower()
        self.clip_actions = _optional_float(env_cfg.get("clip_actions", 1.0))
        self.policy_obs_key = _optional_string(env_cfg.get("policy_obs_key", "policy"))
        self.critic_obs_key = _optional_string(env_cfg.get("critic_obs_key", "critic"))
        self.cfg = {
            **dict(env_cfg),
            "kind": "isaaclab",
            "task_id": str(env_cfg.get("task_id") or "Isaac-Ant-Direct-v0"),
            "num_envs": self.num_envs,
            "max_episode_length": self.max_episode_length,
            "seed": int(seed),
        }
        self.set_action_transform(self.action_transform)
        seed_fn = getattr(self.unwrapped, "seed", None)
        if callable(seed_fn):
            seed_fn(int(seed))
        self._observations, _ = self.env.reset()
        self._terminal_capture = _TerminalObservationCapture(self.unwrapped)
        self._closed = False

    @property
    def episode_length_buf(self) -> torch.Tensor:
        return self.unwrapped.episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.unwrapped.episode_length_buf.copy_(value.to(device=self.device, dtype=torch.long))

    def get_observations(self) -> TensorDict:
        return self._map_observations(self._observations)

    def get_reward_bounds(self) -> RewardBounds:
        return native_reward_bounds(self.env, source="isaaclab_reward_range")

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        actions = self.transform_actions(
            actions.to(device=self.device, dtype=torch.float32).reshape(self.num_envs, self.num_actions)
        )
        self._terminal_capture.clear()
        observations, rewards, terminated, truncated, info = self.env.step(actions)
        if not isinstance(info, Mapping):
            raise TypeError("Isaac Lab environments must return an info mapping.")

        terminated = torch.as_tensor(terminated, device=self.device, dtype=torch.bool).reshape(self.num_envs)
        truncated = torch.as_tensor(truncated, device=self.device, dtype=torch.bool).reshape(self.num_envs)
        dones = terminated | truncated
        is_finite_horizon = bool(getattr(getattr(self.unwrapped, "cfg", None), "is_finite_horizon", False))
        time_outs = torch.zeros_like(truncated) if is_finite_horizon else truncated

        terminal_raw = info.get("terminal_observations")
        if terminal_raw is None:
            terminal_raw = self._terminal_capture.observations
        if terminal_raw is None:
            if bool(time_outs.any().item()):
                raise RuntimeError(
                    "Isaac Lab reset without exposing a pre-reset observation. Exact timeout bootstrapping "
                    "requires a DirectRLEnv or ManagerBasedRLEnv with an interceptable _reset_idx method."
                )
            terminal_raw = observations

        self._observations = observations
        extras: dict[str, Any] = {
            "time_outs": time_outs,
            "terminal_observations": self._map_observations(terminal_raw),
        }
        if isinstance(info.get("log"), Mapping):
            extras["log"] = dict(info["log"])
        else:
            metrics = episode_metrics(info, dones)
            if metrics:
                extras["episode"] = metrics

        return (
            self._map_observations(observations),
            torch.as_tensor(rewards, device=self.device, dtype=torch.float32).reshape(self.num_envs),
            dones,
            extras,
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._terminal_capture.restore()
        try:
            self.env.close()
        finally:
            if self.simulation_app is not None:
                self.simulation_app.close()


def make_env(env_cfg: dict, seed: int, device: str) -> IsaacLabVecEnv:
    """Launch Isaac Sim and create an Isaac Lab benchmark environment."""
    cfg = dict(env_cfg)
    task_id = str(cfg.get("task_id") or "Isaac-Ant-Direct-v0")
    num_envs = int(cfg.get("num_envs", 4096))
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Isaac Lab adapter requested CUDA, but torch.cuda.is_available() is False.")

    try:
        from isaaclab.app import AppLauncher
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Isaac Lab dependencies are missing. Install Isaac Sim and Isaac Lab using the official "
            "Isaac Lab installation guide, then run this entrypoint with that Python environment."
        ) from error

    launcher_kwargs = dict(cfg.get("app_launcher") or {})
    launcher_kwargs.setdefault("headless", bool(cfg.get("headless", True)))
    launcher_kwargs.setdefault("enable_cameras", bool(cfg.get("enable_cameras")))
    launcher_kwargs.setdefault("device", str(torch_device))
    app_launcher = AppLauncher(**launcher_kwargs)
    simulation_app = app_launcher.app

    raw_env: Any | None = None
    try:
        import gymnasium as gym
        import isaaclab_tasks  # ruff: ignore[unused-import]
        from isaaclab_tasks.utils import parse_env_cfg

        for module_name in cfg.get("task_modules", ()):
            importlib.import_module(str(module_name))

        parsed_cfg = parse_env_cfg(
            task_id,
            device=str(torch_device),
            num_envs=num_envs,
            use_fabric=cfg.get("use_fabric"),
        )
        if hasattr(parsed_cfg, "seed"):
            parsed_cfg.seed = int(seed)
        _apply_config_overrides(parsed_cfg, cfg.get("env_cfg_overrides") or {})

        gym_kwargs = dict(cfg.get("gym_kwargs") or {})
        gym_kwargs["cfg"] = parsed_cfg
        if cfg.get("render_mode") is not None:
            gym_kwargs["render_mode"] = cfg["render_mode"]
        raw_env = gym.make(task_id, **gym_kwargs)
        return IsaacLabVecEnv(raw_env, cfg, seed, torch_device, simulation_app=simulation_app)
    except BaseException:
        if raw_env is not None:
            raw_env.close()
        simulation_app.close()
        raise


def _current_isaac_observations(env: Any) -> Any:
    observation_manager = getattr(env, "observation_manager", None)
    if observation_manager is not None:
        try:
            return observation_manager.compute(update_history=False)
        except TypeError:
            return observation_manager.compute()
    get_observations = getattr(env, "_get_observations", None)
    if callable(get_observations):
        return get_observations()
    raise TypeError(
        "Isaac Lab terminal observation capture supports ManagerBasedRLEnv and DirectRLEnv environments."
    )


def _apply_config_overrides(config: Any, overrides: Mapping[str, Any]) -> None:
    for key, value in overrides.items():
        if isinstance(config, Mapping):
            if key not in config:
                raise ValueError(f"Unknown Isaac Lab config override {key!r}.")
            target = config[key]
        else:
            if not hasattr(config, key):
                raise ValueError(f"Unknown Isaac Lab config override {key!r}.")
            target = getattr(config, key)

        if isinstance(value, Mapping) and (isinstance(target, Mapping) or hasattr(target, "__dict__")):
            _apply_config_overrides(target, value)
        elif isinstance(config, Mapping):
            config[key] = value
        else:
            setattr(config, key, value)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_string(value: Any) -> str | None:
    return None if value is None or str(value).strip() == "" else str(value)


__all__ = ["IsaacLabVecEnv", "make_env"]
