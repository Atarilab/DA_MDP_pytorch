# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Episode-persistent Gaussian latents for latent-conditioned policies."""

from __future__ import annotations

import torch
from dataclasses import dataclass
from tensordict import TensorDict
from typing import Any

from .vec_env import RewardBounds, TransitionQueryResult, VecEnv


@dataclass(frozen=True)
class EpisodicLatentQueryState:
    """Environment and latent state used for deterministic transition queries."""

    environment_state: Any
    latents: torch.Tensor
    generator_state: torch.Tensor


class EpisodicLatentVecEnv(VecEnv):
    """Add one standard-Normal latent to each episode of a vectorized environment.

    The latent is exposed as a separate observation group. Runner observation
    groups can therefore include it for the actor while leaving it out of the
    critic. A fresh latent is drawn after every terminal transition and the
    pre-reset latent is attached to terminal observations for timeout
    bootstrapping.
    """

    def __init__(
        self,
        env: VecEnv,
        *,
        latent_dim: int = 2,
        seed: int = 0,
        latent_key: str = "latent",
    ) -> None:
        if latent_dim < 1:
            raise ValueError(f"`latent_dim` must be at least one, got {latent_dim}.")
        if not latent_key:
            raise ValueError("`latent_key` must not be empty.")

        self.env = env
        self.latent_dim = int(latent_dim)
        self.latent_key = str(latent_key)
        self.device = torch.device(env.device)
        self.num_envs = int(env.num_envs)
        self.num_actions = int(env.num_actions)
        self.max_episode_length = env.max_episode_length
        self.episode_length_buf = env.episode_length_buf
        self.cfg = dict(env.cfg) if isinstance(env.cfg, dict) else env.cfg
        if isinstance(self.cfg, dict):
            self.cfg = {
                **self.cfg,
                "episodic_latent_dim": self.latent_dim,
                "episodic_latent_seed": int(seed),
                "episodic_latent_key": self.latent_key,
            }
        self.unwrapped = self

        self._latent_seed = int(seed)
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(self._latent_seed)
        self.latents = self._sample_latents(self.num_envs)

        initial_obs = self.env.get_observations()
        if self.latent_key in initial_obs:
            raise ValueError(
                f"Wrapped environment already exposes observation key {self.latent_key!r}."
            )

    def _sample_latents(
        self,
        count: int,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        return torch.randn(
            (int(count), self.latent_dim),
            generator=self._generator if generator is None else generator,
            device=self.device,
            dtype=torch.float32,
        )

    def _augment(
        self,
        observations: TensorDict,
        latents: torch.Tensor,
    ) -> TensorDict:
        if self.latent_key in observations:
            raise ValueError(
                f"Wrapped environment returned reserved observation key {self.latent_key!r}."
            )
        values = {key: value for key, value in observations.items()}
        values[self.latent_key] = latents.to(
            device=observations.device,
            dtype=torch.float32,
        )
        return TensorDict(
            values,
            batch_size=observations.batch_size,
            device=observations.device,
        )

    def get_observations(self) -> TensorDict:
        return self._augment(self.env.get_observations(), self.latents)

    def get_reward_bounds(self) -> RewardBounds:
        return self.env.get_reward_bounds()

    def step(
        self,
        actions: torch.Tensor,
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        episode_latents = self.latents
        observations, rewards, dones, extras = self.env.step(actions)
        done_mask = dones.to(device=self.device, dtype=torch.bool).reshape(self.num_envs)

        candidate_latents = self._sample_latents(self.num_envs)
        self.latents = torch.where(
            done_mask.unsqueeze(-1),
            candidate_latents,
            episode_latents,
        )

        mapped_extras = dict(extras)
        terminal_observations = mapped_extras.get("terminal_observations")
        if terminal_observations is not None:
            mapped_extras["terminal_observations"] = self._augment(
                terminal_observations,
                episode_latents,
            )
        return (
            self._augment(observations, self.latents),
            rewards,
            dones,
            mapped_extras,
        )

    def set_action_transform(self, action_transform: str) -> None:
        setter = getattr(self.env, "set_action_transform", None)
        if not callable(setter):
            raise AttributeError(
                f"{type(self.env).__name__} does not support action transforms."
            )
        setter(action_transform)
        if isinstance(self.cfg, dict):
            self.cfg["action_transform"] = action_transform

    def supports_transition_queries(self) -> bool:
        return bool(self.env.supports_transition_queries())

    def capture_transition_query_state(self) -> EpisodicLatentQueryState:
        if not self.supports_transition_queries():
            raise NotImplementedError(
                f"{type(self.env).__name__} does not support transition queries."
            )
        return EpisodicLatentQueryState(
            environment_state=self.env.capture_transition_query_state(),
            latents=self.latents.detach().clone(),
            generator_state=self._generator.get_state().clone(),
        )

    def restore_transition_query_state(
        self,
        query_state: EpisodicLatentQueryState,
    ) -> None:
        if not isinstance(query_state, EpisodicLatentQueryState):
            raise TypeError(
                "`query_state` must be an EpisodicLatentQueryState, got "
                f"{type(query_state).__name__}."
            )
        restore = getattr(self.env, "restore_transition_query_state", None)
        if not callable(restore):
            raise NotImplementedError(
                f"{type(self.env).__name__} cannot restore transition query states."
            )
        restore(query_state.environment_state)
        self.latents.copy_(
            query_state.latents.to(device=self.device, dtype=self.latents.dtype)
        )
        self._generator.set_state(query_state.generator_state.cpu())

    def query_transitions(
        self,
        query_state: EpisodicLatentQueryState,
        env_ids: torch.Tensor,
        actions: torch.Tensor,
    ) -> TransitionQueryResult:
        if not isinstance(query_state, EpisodicLatentQueryState):
            raise TypeError(
                "`query_state` must be an EpisodicLatentQueryState, got "
                f"{type(query_state).__name__}."
            )
        env_ids = env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
        result = self.env.query_transitions(
            query_state.environment_state,
            env_ids,
            actions,
        )
        episode_latents = query_state.latents.to(
            device=self.device,
            dtype=torch.float32,
        ).index_select(0, env_ids)

        query_generator = torch.Generator(device=self.device)
        query_generator.set_state(query_state.generator_state.cpu())
        all_candidate_latents = self._sample_latents(
            self.num_envs,
            generator=query_generator,
        )
        candidate_latents = all_candidate_latents.index_select(0, env_ids)
        done_mask = result.dones.to(
            device=self.device,
            dtype=torch.bool,
        ).reshape(-1, 1)
        next_latents = torch.where(done_mask, candidate_latents, episode_latents)

        extras = dict(result.extras)
        terminal_observations = extras.get("terminal_observations")
        if terminal_observations is not None:
            extras["terminal_observations"] = self._augment(
                terminal_observations,
                episode_latents,
            )
        return TransitionQueryResult(
            observations=self._augment(result.observations, next_latents),
            rewards=result.rewards,
            dones=result.dones,
            extras=extras,
        )

    def latent_state_dict(self) -> dict[str, torch.Tensor | int | str]:
        """Serialize latent state for exact wrapper-level checkpoint restoration."""
        return {
            "latent_dim": self.latent_dim,
            "latent_key": self.latent_key,
            "latents": self.latents.detach().clone(),
            "generator_state": self._generator.get_state().clone(),
        }

    def load_latent_state_dict(
        self,
        state_dict: dict[str, torch.Tensor | int | str],
    ) -> None:
        if int(state_dict["latent_dim"]) != self.latent_dim:
            raise ValueError(
                "Checkpoint latent dimension does not match the environment: "
                f"{state_dict['latent_dim']} != {self.latent_dim}."
            )
        if str(state_dict["latent_key"]) != self.latent_key:
            raise ValueError(
                "Checkpoint latent key does not match the environment: "
                f"{state_dict['latent_key']!r} != {self.latent_key!r}."
            )
        latents = state_dict["latents"]
        generator_state = state_dict["generator_state"]
        if not isinstance(latents, torch.Tensor) or not isinstance(
            generator_state, torch.Tensor
        ):
            raise TypeError("Latent checkpoint tensors are malformed.")
        if tuple(latents.shape) != (self.num_envs, self.latent_dim):
            raise ValueError(
                "Checkpoint latent shape does not match the environment: "
                f"{tuple(latents.shape)} != {(self.num_envs, self.latent_dim)}."
            )
        self.latents.copy_(latents.to(device=self.device, dtype=self.latents.dtype))
        self._generator.set_state(generator_state.cpu())

    def __getattr__(self, name: str) -> Any:
        # Delegate optional adapter-specific helpers (for example rendering)
        # without making them part of the generic VecEnv contract.
        return getattr(self.env, name)
