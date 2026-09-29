from __future__ import annotations

import copy
import importlib
import numpy as np
import torch
from collections.abc import Mapping
from tensordict import TensorDict
from typing import Any

from examples.torch_vec_env_adapter import (
    TorchVectorActionMixin,
    action_dimension,
    episode_metrics,
    native_reward_bounds,
)
from rsl_rl.env import RewardBounds, VecEnv
from examples.stackcube_observations import STACKCUBE_TASKS, configure_stackcube_observations


class ManiSkill3VecEnv(TorchVectorActionMixin, VecEnv):
    """RSL-RL adapter for ManiSkill 3's native GPU vector environments."""

    def __init__(self, env: Any, env_cfg: dict, seed: int, device: str | torch.device) -> None:
        self.env = env
        self.unwrapped = getattr(env, "unwrapped", env)
        self.num_envs = int(env.num_envs)
        native_device = getattr(env, "device", getattr(self.unwrapped, "device", device))
        self.device = torch.device(native_device)
        self.num_actions = action_dimension(env, self.num_envs)
        self.max_episode_length = _max_episode_length(env, env_cfg)
        self.bootstrap_on_success = bool(env_cfg.get("bootstrap_on_success"))
        self.capture_terminal_render = bool(env_cfg.get("capture_terminal_render"))
        self.action_transform = str(env_cfg.get("action_transform", "none")).lower()
        self.clip_actions = _optional_float(env_cfg.get("clip_actions", 1.0))
        self.policy_obs_key = _optional_string(env_cfg.get("policy_obs_key"))
        self.critic_obs_key = _optional_string(env_cfg.get("critic_obs_key"))
        self.cfg = {
            **dict(env_cfg),
            "kind": "maniskill3",
            "task_id": str(env_cfg.get("task_id") or "PickCube-v1"),
            "num_envs": self.num_envs,
            "max_episode_length": self.max_episode_length,
            "seed": int(seed),
        }
        self.set_action_transform(self.action_transform)
        self._fallback_episode_length_buf = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )
        self._defer_resets = False
        self._pending_reset_mask = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )
        self._observations, _ = self.env.reset(seed=int(seed))

    @property
    def episode_length_buf(self) -> torch.Tensor:
        for name in ("elapsed_steps", "_elapsed_steps"):
            value = getattr(self.unwrapped, name, None)
            if isinstance(value, torch.Tensor):
                return value
        return self._fallback_episode_length_buf

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor) -> None:
        self.episode_length_buf.copy_(value.to(device=self.device, dtype=torch.long))

    def get_observations(self) -> TensorDict:
        return self._map_observations(self._observations)

    def training_state_dict(self) -> dict:
        from examples.maniskill3_checkpoint import capture
        return capture(self)

    def load_training_state_dict(self, state: dict) -> None:
        from examples.maniskill3_checkpoint import restore
        restore(self, state)

    def validate_training_configuration(self) -> None:
        if self.cfg.get("stack_observation_mode") == "legacy" or getattr(
            self.unwrapped, "stack_observation_mode", None
        ) == "legacy":
            raise ValueError("Legacy StackCube observations are evaluation-only; train a fresh balanced model.")

    def get_reward_bounds(self) -> RewardBounds:
        return native_reward_bounds(self.env, source="maniskill_reward_range")

    def reset(self, seed: int | None = None) -> TensorDict:
        self._observations, _ = self.env.reset(seed=seed)
        self._defer_resets = False
        self._pending_reset_mask.zero_()
        return self.get_observations()

    def render(self) -> Any:
        return self.env.render()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        actions = self.transform_actions(
            actions.to(device=self.device, dtype=torch.float32).reshape(self.num_envs, self.num_actions)
        )
        observations, rewards, terminated, truncated, info = self.env.step(actions)
        if not isinstance(info, Mapping):
            raise TypeError("ManiSkill vector environments must return an info mapping.")

        terminated = torch.as_tensor(terminated, device=self.device, dtype=torch.bool).reshape(self.num_envs)
        truncated = torch.as_tensor(truncated, device=self.device, dtype=torch.bool).reshape(self.num_envs)
        native_dones = terminated | truncated
        already_done = self._pending_reset_mask if self._defer_resets else torch.zeros_like(native_dones)
        dones = native_dones & ~already_done
        # Follow Gymnasium/ManiSkill semantics while giving a genuine task
        # termination precedence when success and the time limit coincide.
        time_outs = truncated & ~terminated & dones
        successes = torch.as_tensor(
            info.get("success", terminated),
            device=self.device,
            dtype=torch.bool,
        ).reshape(self.num_envs)
        success_bootstraps = (
            terminated & successes & dones
            if self.bootstrap_on_success
            else torch.zeros_like(dones)
        )
        terminal_raw = info.get("final_observation")
        if terminal_raw is None:
            terminal_raw = observations

        terminal_render = None
        if self.capture_terminal_render and bool(dones.any().item()):
            # Capture the completed scene before the adapter's partial reset.
            # Render backends may reuse their output buffers, so take an owned
            # copy that cannot be mutated by the subsequent reset.
            terminal_render = _clone_render_output(self.env.render())

        if self._defer_resets:
            self._pending_reset_mask |= native_dones
        elif bool(dones.any().item()) and info.get("final_observation") is None:
            observations = self._reset_envs(dones)

        self._observations = observations
        extras: dict[str, Any] = {
            "time_outs": time_outs,
            "success_bootstraps": success_bootstraps,
            "terminal_observations": self._map_observations(terminal_raw),
        }
        if terminal_render is not None:
            extras["terminal_render"] = terminal_render
        metrics = episode_metrics(info, dones)
        if metrics:
            extras["episode"] = metrics
        elif isinstance(info.get("log"), Mapping):
            extras["log"] = dict(info["log"])

        return (
            self._map_observations(observations),
            torch.as_tensor(rewards, device=self.device, dtype=torch.float32).reshape(self.num_envs),
            dones,
            extras,
        )

    def begin_action_chunk(self) -> None:
        """Defer partial resets until every substep in an action chunk finishes."""
        if self._defer_resets:
            raise RuntimeError("A ManiSkill action chunk is already active.")
        if bool(getattr(self.env, "auto_reset", False)):
            raise RuntimeError(
                "Chunk-safe ManiSkill stepping requires ManiSkillVectorEnv(auto_reset=False)."
            )
        self._pending_reset_mask.zero_()
        self._defer_resets = True

    def finish_action_chunk(self, observations: TensorDict, dones: torch.Tensor) -> TensorDict:
        """Reset completed slots once and return fresh observations for them."""
        if not self._defer_resets:
            raise RuntimeError("No ManiSkill action chunk is active.")
        dones = dones.to(device=self.device, dtype=torch.bool).reshape(self.num_envs)
        if not torch.equal(dones, self._pending_reset_mask):
            raise RuntimeError(
                "Action-chunk boundary mask disagrees with deferred ManiSkill resets."
            )
        self._defer_resets = False
        if bool(dones.any().item()):
            self._observations = self._reset_envs(dones)
            observations = self._map_observations(self._observations)
        self._pending_reset_mask.zero_()
        return observations

    def abort_action_chunk(self) -> None:
        """Restore a usable environment after an exceptional chunk exit."""
        if not self._defer_resets:
            return
        self._defer_resets = False
        if bool(self._pending_reset_mask.any().item()):
            self._observations = self._reset_envs(self._pending_reset_mask)
        self._pending_reset_mask.zero_()

    def _reset_envs(self, dones: torch.Tensor) -> Any:
        env_idx = torch.arange(self.num_envs, device=self.device)[dones]
        observations, _ = self.env.reset(options={"env_idx": env_idx})
        return observations

    def close(self) -> None:
        self.env.close()


def make_env(
    env_cfg: dict, seed: int, device: str, *, checkpoint_evaluation: bool = False
) -> ManiSkill3VecEnv:
    """Create a state-based ManiSkill 3 benchmark environment."""
    cfg = dict(env_cfg)
    configure_stackcube_observations(cfg, checkpoint_evaluation=checkpoint_evaluation)
    task_id = str(cfg.get("task_id") or "PickCube-v1")
    num_envs = int(cfg.get("num_envs", 256))
    torch_device = torch.device(device)
    if torch_device.type == "cpu" and num_envs != 1:
        raise ValueError("ManiSkill's CPU simulator supports num_envs=1; use a CUDA device for vectorized training.")
    if torch_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("ManiSkill3 adapter requested CUDA, but torch.cuda.is_available() is False.")

    try:
        import gymnasium as gym
        import mani_skill.envs  # ruff: ignore[unused-import]
        from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "ManiSkill3 dependencies are missing. Install them with "
            "`python -m pip install 'mani_skill>=3,<4'`."
        ) from error

    for module_name in cfg.get("task_modules", ()):
        importlib.import_module(str(module_name))

    env_kwargs = dict(cfg.get("env_kwargs") or {})
    for key in (
        "obs_mode",
        "control_mode",
        "reward_mode",
        "render_mode",
        "render_backend",
        "sim_backend",
        "reconfiguration_freq",
        "robot_uids",
        "sim_config",
        "sample_stacking_order",
        "stack_observation_mode",
    ):
        if key in cfg and cfg[key] is not None:
            env_kwargs[key] = cfg[key]
    env_kwargs.setdefault("obs_mode", "state")
    env_kwargs.setdefault("render_backend", "none")
    env_kwargs.setdefault("sim_backend", _maniskill_sim_backend(torch_device))
    if task_id in STACKCUBE_TASKS:
        env_kwargs["legacy_checkpoint_evaluation"] = checkpoint_evaluation
    if cfg.get("max_episode_length") is not None:
        env_kwargs.setdefault("max_episode_steps", int(cfg["max_episode_length"]))

    raw_env = gym.make(task_id, num_envs=num_envs, **env_kwargs)
    vector_env = ManiSkillVectorEnv(
        raw_env,
        # The adapter performs ordinary partial resets itself. ActionChunkingVecEnv
        # can therefore defer them until the chunk boundary without consuming
        # unobserved zero-action steps from the next episode.
        auto_reset=False,
        ignore_terminations=bool(cfg.get("ignore_terminations")),
        record_metrics=bool(cfg.get("record_metrics", True)),
    )
    return ManiSkill3VecEnv(vector_env, cfg, seed, torch_device)


def _maniskill_sim_backend(device: torch.device) -> str:
    if device.type == "cpu":
        return "physx_cpu"
    index = 0 if device.index is None else int(device.index)
    return f"physx_cuda:{index}"


def _max_episode_length(env: Any, env_cfg: dict) -> int:
    if env_cfg.get("max_episode_length") is not None:
        return int(env_cfg["max_episode_length"])
    base_env = getattr(env, "unwrapped", env)
    wrapped_env = getattr(env, "_env", None)
    for source, name in (
        (wrapped_env, "max_episode_steps"),
        (wrapped_env, "_max_episode_steps"),
        (base_env, "max_episode_steps"),
        (base_env, "_max_episode_steps"),
        (getattr(wrapped_env, "spec", None), "max_episode_steps"),
        (getattr(env, "spec", None), "max_episode_steps"),
    ):
        value = getattr(source, name, None)
        if value is not None:
            return int(value)
    raise ValueError("Could not determine the ManiSkill episode length; set runner.env.max_episode_length.")


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_string(value: Any) -> str | None:
    return None if value is None or str(value).strip() == "" else str(value)


def _clone_render_output(value: Any) -> Any:
    """Own render buffers before a simulator reset can overwrite them."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, Mapping):
        return {key: _clone_render_output(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone_render_output(item) for item in value)
    if isinstance(value, list):
        return [_clone_render_output(item) for item in value]
    return copy.deepcopy(value)


__all__ = ["ManiSkill3VecEnv", "make_env"]
