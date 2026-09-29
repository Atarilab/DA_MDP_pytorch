# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Torch implementation of the TurningDoubleWell multimodal benchmark.

The benchmark has eight observable headings separated by 45 degrees.  A
normalized action in ``[-1, 1]`` receives a symmetric double-well reward with
maxima at ``-0.5`` and ``+0.5``.  The state transition is deliberately snapped:
negative actions turn the heading by -45 degrees and non-negative actions turn
it by +45 degrees.  As in the source environment, the agent also advances one
step along its new heading.  Position is retained for trajectory diagnostics
but is deliberately absent from the policy observation and reward.

Two action execution conventions are supported explicitly:

``bounded``
    The policy already returns an environment action.  It is clipped to
    ``[-1, 1]`` before reward and transition evaluation.

``tanh``
    The policy returns an unbounded latent.  The environment applies ``tanh``
    and then clips to ``[-1, 1]``.  This is useful for algorithms that model a
    latent Normal and intentionally place the final tanh at the environment
    boundary.
"""

from __future__ import annotations

import math
import torch
from collections.abc import Callable, Sequence
from tensordict import TensorDict
from typing import ClassVar

from rsl_rl.env.vec_env import RewardBounds, VecEnv

NUM_HEADING_STATES = 8
HEADING_STEP_DEGREES = 45.0
WELL_ACTION = 0.5


def turning_double_well_reward(
    actions: torch.Tensor,
    *,
    well_height: float = 0.85,
) -> torch.Tensor:
    r"""Return the exact DMERL TurningDoubleWell reward for normalized actions.

    Let ``u=a^2`` and ``u*=0.25``.  The piecewise reward is

    .. math::

        r(a)=
        \begin{cases}
        h+(1-h)\left[1-(1-u/u^*)^2\right], & u\leq u^*,\\
        1-\left[(u-u^*)/(1-u^*)\right]^2, & u>u^*.
        \end{cases}

    Actions are clipped to ``[-1, 1]`` exactly as in the benchmark wrapper.
    """
    if not 0.0 <= float(well_height) <= 1.0:
        raise ValueError(f"`well_height` must be in [0, 1], got {well_height}.")

    bounded_actions = actions.clamp(-1.0, 1.0)
    u = bounded_actions.square()
    peak_u = WELL_ACTION**2

    left_s = (u / peak_u).clamp(0.0, 1.0)
    right_t = ((u - peak_u) / (1.0 - peak_u)).clamp(0.0, 1.0)
    left_reward = float(well_height) + (1.0 - float(well_height)) * (1.0 - (1.0 - left_s).square())
    right_reward = 1.0 - right_t.square()
    return torch.where(u <= peak_u, left_reward, right_reward)


class TurningDoubleWellVecEnv(VecEnv):
    """GPU-compatible vector environment for the eight-state double-well task."""

    _ACTION_TRANSFORM_ALIASES: ClassVar[dict[str, str]] = {
        "bounded": "bounded",
        "identity": "bounded",
        "none": "bounded",
        "tanh": "tanh",
    }

    def __init__(self, env_cfg: dict | None = None, seed: int = 1, device: str = "cpu") -> None:
        env_cfg = {} if env_cfg is None else dict(env_cfg)
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")

        self.num_envs = int(env_cfg.get("num_envs", 64))
        self.num_actions = 1
        self.max_episode_length = int(env_cfg.get("max_episode_length", env_cfg.get("horizon", 100)))
        self.step_size = float(env_cfg.get("step_size", 1.0))
        self.well_height = float(env_cfg.get("well_height", 0.85))
        self.reset_mode = str(env_cfg.get("reset_mode", "random")).lower()
        if self.num_envs < 1:
            raise ValueError(f"`num_envs` must be positive, got {self.num_envs}.")
        if self.max_episode_length < 1:
            raise ValueError(f"`max_episode_length` must be positive, got {self.max_episode_length}.")
        if self.step_size <= 0.0:
            raise ValueError(f"`step_size` must be positive, got {self.step_size}.")
        if self.reset_mode not in {"random", "balanced"}:
            raise ValueError("`reset_mode` must be either 'random' or 'balanced'.")
        if not 0.0 <= self.well_height <= 1.0:
            raise ValueError(f"`well_height` must be in [0, 1], got {self.well_height}.")

        self._action_transform = "bounded"
        self.set_action_transform(str(env_cfg.get("action_transform", "bounded")))

        self.cfg = {
            **env_cfg,
            "kind": "factory",
            "name": "TurningDoubleWell",
            "num_envs": self.num_envs,
            "max_episode_length": self.max_episode_length,
            "num_heading_states": NUM_HEADING_STATES,
            "heading_step_degrees": HEADING_STEP_DEGREES,
            "step_size": self.step_size,
            "well_actions": (-WELL_ACTION, WELL_ACTION),
            "well_height": self.well_height,
            "action_transform": self._action_transform,
            "snap_transition_to_wells": True,
        }
        self.unwrapped = self

        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(int(seed))
        angles = torch.arange(NUM_HEADING_STATES, device=self.device, dtype=torch.float32) * (
            2.0 * math.pi / NUM_HEADING_STATES
        )
        self._heading_observation_table = torch.stack((angles.cos(), angles.sin()), dim=-1)

        self.heading_index = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.position = torch.zeros(self.num_envs, 2, dtype=torch.float32, device=self.device)
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._episode_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._episode_lengths = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    @property
    def action_transform(self) -> str:
        """Active execution convention, either ``bounded`` or ``tanh``."""
        return self._action_transform

    def set_action_transform(self, transform: str | None) -> None:
        """Set the policy-to-environment action transform.

        Algorithms may call this through ``OnPolicyRunner`` when their policy
        deliberately emits an unbounded latent.
        """
        key = "bounded" if transform is None else str(transform).lower()
        if key not in self._ACTION_TRANSFORM_ALIASES:
            valid = ", ".join(sorted(self._ACTION_TRANSFORM_ALIASES))
            raise ValueError(f"Unknown action transform {transform!r}; expected one of: {valid}.")
        self._action_transform = self._ACTION_TRANSFORM_ALIASES[key]
        if hasattr(self, "cfg"):
            self.cfg["action_transform"] = self._action_transform

    def transform_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Map policy outputs to the normalized actions executed by the task."""
        action_tensor = torch.as_tensor(actions, dtype=torch.float32, device=self.device).reshape(-1, 1)
        if self._action_transform == "tanh":
            action_tensor = torch.tanh(action_tensor)
        return action_tensor.clamp(-1.0, 1.0)

    def observations_from_heading_indices(
        self,
        heading_indices: torch.Tensor | Sequence[int],
    ) -> TensorDict:
        """Construct observations for arbitrary heading indices without mutation."""
        indices = torch.as_tensor(heading_indices, dtype=torch.long, device=self.device).reshape(-1)
        if torch.any((indices < 0) | (indices >= NUM_HEADING_STATES)):
            raise ValueError(f"Heading indices must lie in [0, {NUM_HEADING_STATES - 1}].")
        observations = self._heading_observation_table[indices]
        return TensorDict({"policy": observations}, batch_size=[indices.numel()], device=self.device)

    def get_observations(self) -> TensorDict:
        return self.observations_from_heading_indices(self.heading_index)

    def get_reward_bounds(self) -> RewardBounds:
        return RewardBounds(0.0, 1.0, "turning_double_well")

    def reset_to_heading_indices(self, heading_indices: torch.Tensor | Sequence[int]) -> TensorDict:
        """Reset all environments to caller-selected headings.

        This method is intended for state-conditioned benchmark evaluation.
        """
        indices = torch.as_tensor(heading_indices, dtype=torch.long, device=self.device).reshape(-1)
        if indices.numel() == 1:
            indices = indices.expand(self.num_envs)
        if indices.numel() != self.num_envs:
            raise ValueError(f"Expected one heading or {self.num_envs} headings, received {indices.numel()}.")
        if torch.any((indices < 0) | (indices >= NUM_HEADING_STATES)):
            raise ValueError(f"Heading indices must lie in [0, {NUM_HEADING_STATES - 1}].")
        self.heading_index.copy_(indices)
        self.position.zero_()
        self.episode_length_buf.zero_()
        self._episode_returns.zero_()
        self._episode_lengths.zero_()
        return self.get_observations()

    def _sample_reset_headings(self, reset_ids: torch.Tensor) -> torch.Tensor:
        count = int(reset_ids.sum().item())
        if self.reset_mode == "random":
            return torch.randint(
                NUM_HEADING_STATES,
                (count,),
                generator=self._rng,
                device=self.device,
            )
        env_indices = reset_ids.nonzero(as_tuple=False).squeeze(-1)
        return torch.remainder(env_indices, NUM_HEADING_STATES)

    def _reset(self, reset_ids: torch.Tensor) -> None:
        if not torch.any(reset_ids):
            return
        self.heading_index[reset_ids] = self._sample_reset_headings(reset_ids)
        self.position[reset_ids] = 0.0
        self.episode_length_buf[reset_ids] = 0
        self._episode_returns[reset_ids] = 0.0
        self._episode_lengths[reset_ids] = 0.0

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        executed_actions = self.transform_actions(actions)
        if executed_actions.shape[0] != self.num_envs:
            raise ValueError(
                f"Expected actions for {self.num_envs} environments, received {executed_actions.shape[0]}."
            )
        rewards = turning_double_well_reward(executed_actions.squeeze(-1), well_height=self.well_height)

        # Follow the executable DMERL benchmark exactly: action zero belongs to
        # the positive branch via `where(action >= 0, +1, -1)`.  The paper's
        # appendix prints `a > 0`/`a <= 0`, but the source-code convention is
        # intentional here and is covered by a regression test.
        heading_delta = torch.where(
            executed_actions.squeeze(-1) >= 0.0,
            torch.ones(self.num_envs, dtype=torch.long, device=self.device),
            -torch.ones(self.num_envs, dtype=torch.long, device=self.device),
        )
        self.heading_index.add_(heading_delta).remainder_(NUM_HEADING_STATES)
        self.position.add_(self.step_size * self._heading_observation_table[self.heading_index])
        transition_heading_indices = self.heading_index.clone()
        transition_positions = self.position.clone()

        self.episode_length_buf.add_(1)
        self._episode_returns.add_(rewards)
        self._episode_lengths.add_(1.0)

        time_outs = self.episode_length_buf >= self.max_episode_length
        dones = time_outs.clone()
        terminal_observations = self.get_observations()
        extras: dict = {
            "time_outs": time_outs,
            "terminal_observations": terminal_observations,
            # These transition diagnostics are captured before any automatic
            # timeout reset.  They therefore retain the true terminal state.
            "transition_heading_indices": transition_heading_indices,
            "transition_positions": transition_positions,
            "terminal_positions": transition_positions,
            "log": {
                "/turning_double_well/mean_executed_action": executed_actions.mean(),
                "/turning_double_well/mean_reward": rewards.mean(),
            },
        }

        if torch.any(dones):
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            extras["episode"] = {
                "reward": float(self._episode_returns[done_ids].mean().item()),
                "length": float(self._episode_lengths[done_ids].mean().item()),
            }
            self._reset(dones)

        return self.get_observations(), rewards, dones, extras


def make_turning_double_well_env(
    env_cfg: dict,
    seed: int,
    device: str,
) -> tuple[TurningDoubleWellVecEnv, Callable[[], None]]:
    """Create an environment through ``examples.train --env-backend factory``."""
    env = TurningDoubleWellVecEnv(env_cfg=env_cfg, seed=seed, device=device)
    return env, (lambda: None)
