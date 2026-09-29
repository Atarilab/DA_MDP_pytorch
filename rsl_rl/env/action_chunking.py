# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Sequential action-chunk execution for vectorized environments."""

from __future__ import annotations

import torch
from collections.abc import Mapping
from copy import deepcopy
from tensordict import TensorDict, TensorDictBase
from typing import Any

from .vec_env import RewardBounds, VecEnv


def resolve_action_chunk_size(value: Any) -> int:
    """Validate and return an action-chunk size."""
    if isinstance(value, bool):
        raise ValueError("`action_chunk_size` must be a positive integer, not a boolean.")
    try:
        chunk_size = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"`action_chunk_size` must be a positive integer, got {value!r}."
        ) from error
    if chunk_size < 1 or chunk_size != value:
        raise ValueError(
            f"`action_chunk_size` must be a positive integer, got {value!r}."
        )
    return chunk_size


def _copy_masked_rows(
    destination: TensorDictBase | Mapping[str, Any],
    source: TensorDictBase | Mapping[str, Any],
    mask: torch.Tensor,
) -> None:
    for key, destination_value in destination.items():
        source_value = source[key]
        if isinstance(destination_value, (TensorDictBase, Mapping)):
            if not isinstance(source_value, (TensorDictBase, Mapping)):
                raise TypeError(f"Observation tree differs at key {key!r}.")
            _copy_masked_rows(destination_value, source_value, mask)
        elif isinstance(destination_value, torch.Tensor) and isinstance(source_value, torch.Tensor):
            destination_value[mask] = source_value[mask]
        else:
            raise TypeError(f"Observation value at key {key!r} must be a tensor or mapping.")


def _clone_render_output(value: Any) -> Any:
    """Own a render result whose backend buffer may be reused next step."""
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, Mapping):
        return {key: _clone_render_output(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_clone_render_output(item) for item in value)
    if isinstance(value, list):
        return [_clone_render_output(item) for item in value]
    copy = getattr(value, "copy", None)
    if callable(copy):
        return copy()
    return deepcopy(value)


def _mean_metric_mappings(
    mappings: list[Mapping[str, Any]],
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    keys = {str(key) for mapping in mappings for key in mapping}
    for key in keys:
        values: list[torch.Tensor] = []
        for mapping in mappings:
            if key not in mapping:
                continue
            value = torch.as_tensor(mapping[key], device=device, dtype=torch.float32)
            values.append(value.reshape(-1).mean())
        if values:
            result[key] = torch.stack(values).mean()
    return result


def _episode_metric_mappings_in_done_order(
    mappings: list[tuple[torch.Tensor, Mapping[str, Any]]],
    *,
    completed: torch.Tensor,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Collect one metric row per completed environment in done-index order.

    Episode metrics are consumed both by the training logger and by evaluators.
    Collapsing them to a scalar makes the logger weight macro steps rather than
    episodes and loses the per-episode values required by evaluation.  A vector
    slot can finish at most once in a chunk, so scatter substep metrics by their
    environment index and finally select the aggregate done mask.
    """
    result: dict[str, torch.Tensor] = {}
    completed = completed.to(device=device, dtype=torch.bool).reshape(-1)
    completed_indices = completed.nonzero(as_tuple=False).reshape(-1)
    keys = {str(key) for _, mapping in mappings for key in mapping}
    for key in keys:
        rows: torch.Tensor | None = None
        seen = torch.zeros_like(completed)
        for done_mask, mapping in mappings:
            if key not in mapping:
                continue
            done_mask = done_mask.to(device=device, dtype=torch.bool).reshape(-1)
            indices = done_mask.nonzero(as_tuple=False).reshape(-1)
            values = torch.as_tensor(mapping[key], device=device)
            if values.ndim == 0:
                values = values.reshape(1)
            if values.shape[0] != indices.numel():
                raise ValueError(
                    f"Episode metric {key!r} has {values.shape[0]} rows for "
                    f"{indices.numel()} completed environments."
                )
            if rows is None:
                rows = torch.empty(
                    (completed.numel(), *values.shape[1:]),
                    dtype=values.dtype,
                    device=device,
                )
            elif tuple(rows.shape[1:]) != tuple(values.shape[1:]):
                raise ValueError(
                    f"Episode metric {key!r} changed shape within an action chunk: "
                    f"{tuple(rows.shape[1:])} != {tuple(values.shape[1:])}."
                )
            if torch.any(seen[indices]):
                raise RuntimeError(
                    "An environment reported episode metrics more than once in one action chunk."
                )
            rows[indices] = values
            seen[indices] = True
        if rows is not None:
            if not torch.equal(seen, completed):
                missing = completed_indices[~seen[completed_indices]].tolist()
                raise ValueError(
                    f"Episode metric {key!r} is missing completed environments {missing}."
                )
            result[key] = rows[completed]
    return result


class ActionChunkingVecEnv(VecEnv):
    """Expose a chunked action while stepping a base ``VecEnv`` sequentially.

    The policy-facing action is flattened as ``(num_envs, chunk_size *
    base_num_actions)``. Each contiguous ``base_num_actions`` slice is sent to
    the wrapped environment in temporal order. Rewards returned to callers are
    undiscounted sums; per-substep rewards and validity masks are included in
    ``extras`` so an algorithm can construct its own discounted macro reward.

    Vector environments must be stepped synchronously. Once an individual
    slot terminates, remaining actions from its stale chunk are therefore
    replaced by zeros and excluded from rewards and transition metadata. This
    prevents a chunk sampled in one episode from being executed in the next.
    """

    def __init__(self, env: VecEnv, action_chunk_size: int) -> None:
        self.env = env
        self.action_chunk_size = resolve_action_chunk_size(action_chunk_size)
        if self.action_chunk_size < 2:
            raise ValueError("ActionChunkingVecEnv is only needed when `action_chunk_size` is greater than one.")

        self.device = torch.device(env.device)
        self.num_envs = int(env.num_envs)
        self.base_num_actions = int(env.num_actions)
        self.num_actions = self.base_num_actions * self.action_chunk_size
        self.environment_steps_per_policy_step = self.action_chunk_size
        self.max_episode_length = env.max_episode_length
        self.episode_length_buf = env.episode_length_buf
        self.cfg = dict(env.cfg) if isinstance(env.cfg, dict) else env.cfg
        if isinstance(self.cfg, dict):
            self.cfg = {
                **self.cfg,
                "action_chunk_size": self.action_chunk_size,
                "base_num_actions": self.base_num_actions,
            }
        self.unwrapped = self
        self._capture_action_chunk_renders = False

    def get_observations(self) -> TensorDict:
        return self.env.get_observations()

    def training_state_dict(self) -> dict | None:
        capture = getattr(self.env, "training_state_dict", None)
        state = capture() if callable(capture) else None
        return None if state is None else {"action_chunk_size": self.action_chunk_size, "env": state}

    def load_training_state_dict(self, state: dict) -> None:
        if state["action_chunk_size"] != self.action_chunk_size:
            raise ValueError("Cannot restore runtime state with a different action chunk size.")
        self.env.load_training_state_dict(state["env"])

    def get_reward_bounds(self) -> RewardBounds:
        bounds = self.env.get_reward_bounds()
        lower = bounds.lower
        upper = bounds.upper
        # At least one substep is always active; later substeps can be masked
        # after a terminal transition. These are safe bounds for the
        # undiscounted aggregate returned by this wrapper.
        if lower is not None:
            lower = (
                lower * self.action_chunk_size
                if lower < 0.0
                else lower
            )
        if upper is not None:
            upper = (
                upper * self.action_chunk_size
                if upper > 0.0
                else upper
            )
        return RewardBounds(
            lower=lower,
            upper=upper,
            source=f"action_chunk_sum({bounds.source})",
        )

    def _reshape_chunks(self, actions: torch.Tensor) -> torch.Tensor:
        actions = actions.to(device=self.device)
        flat_shape = (self.num_envs, self.num_actions)
        chunk_shape = (self.num_envs, self.action_chunk_size, self.base_num_actions)
        if tuple(actions.shape) == flat_shape:
            return actions.reshape(chunk_shape)
        if tuple(actions.shape) == chunk_shape:
            return actions
        raise ValueError(
            "Chunked actions must have shape "
            f"{flat_shape} or {chunk_shape}, got {tuple(actions.shape)}."
        )

    def transform_actions(self, actions: torch.Tensor) -> torch.Tensor:
        chunks = self._reshape_chunks(actions)
        transform = getattr(self.env, "transform_actions", None)
        if not callable(transform):
            transformed = chunks
        else:
            transformed = torch.stack(
                [transform(chunks[:, step]) for step in range(self.action_chunk_size)],
                dim=1,
            )
        return transformed.reshape(self.num_envs, self.num_actions)

    def set_action_transform(self, action_transform: str) -> None:
        setter = getattr(self.env, "set_action_transform", None)
        if not callable(setter):
            raise AttributeError(
                f"{type(self.env).__name__} does not support action transforms."
            )
        setter(action_transform)
        if isinstance(self.cfg, dict):
            self.cfg["action_transform"] = action_transform

    def set_capture_action_chunk_renders(self, enabled: bool) -> None:
        """Capture every physical substep frame for render-only rollouts."""
        if not isinstance(enabled, bool):
            raise ValueError("`enabled` must be a boolean.")
        self._capture_action_chunk_renders = enabled

    def step(
        self,
        actions: torch.Tensor,
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        chunks = self._reshape_chunks(actions)
        begin_action_chunk = getattr(self.env, "begin_action_chunk", None)
        finish_action_chunk = getattr(self.env, "finish_action_chunk", None)
        abort_action_chunk = getattr(self.env, "abort_action_chunk", None)
        deferred_resets = callable(begin_action_chunk)
        if deferred_resets != callable(finish_action_chunk):
            raise RuntimeError(
                "Chunk-aware environments must provide both begin_action_chunk() "
                "and finish_action_chunk()."
            )
        if deferred_resets:
            begin_action_chunk()
        active = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        aggregate_dones = torch.zeros_like(active)
        aggregate_time_outs = torch.zeros_like(active)
        aggregate_success_bootstraps = torch.zeros_like(active)
        rewards_by_step: list[torch.Tensor] = []
        active_by_step: list[torch.Tensor] = []
        renders_by_step: list[Any] = []
        episode_metrics: list[tuple[torch.Tensor, Mapping[str, Any]]] = []
        log_metrics: list[Mapping[str, Any]] = []
        step_extras: dict[str, list[torch.Tensor]] = {}
        terminal_observations: TensorDictBase | None = None
        terminal_render: Any | None = None
        final_observations: TensorDict | None = None
        final_extras: dict[str, Any] = {}

        try:
            for step in range(self.action_chunk_size):
                active_this_step = active.clone()
                base_actions = chunks[:, step]
                if not torch.all(active_this_step):
                    base_actions = torch.where(
                        active_this_step.unsqueeze(-1),
                        base_actions,
                        torch.zeros_like(base_actions),
                    )

                observations, rewards, dones, extras = self.env.step(base_actions)
                final_observations = observations
                final_extras = dict(extras)
                rewards = rewards.to(device=self.device, dtype=torch.float32).reshape(self.num_envs)
                dones = dones.to(device=self.device, dtype=torch.bool).reshape(self.num_envs)
                time_outs = torch.as_tensor(
                    extras.get("time_outs", torch.zeros_like(dones)),
                    device=self.device,
                    dtype=torch.bool,
                ).reshape(self.num_envs)
                if torch.any(time_outs & ~dones):
                    raise ValueError("Action-chunk timeouts must be a subset of dones.")
                success_bootstraps = torch.as_tensor(
                    extras.get("success_bootstraps", torch.zeros_like(dones)),
                    device=self.device,
                    dtype=torch.bool,
                ).reshape(self.num_envs)
                if torch.any(success_bootstraps & ~dones):
                    raise ValueError(
                        "Action-chunk success bootstraps must be a subset of dones."
                    )

                rewards_by_step.append(torch.where(active_this_step, rewards, torch.zeros_like(rewards)))
                active_by_step.append(active_this_step)
                newly_done = active_this_step & dones
                newly_timed_out = newly_done & time_outs
                aggregate_dones |= newly_done
                aggregate_time_outs |= newly_timed_out
                aggregate_success_bootstraps |= newly_done & success_bootstraps

                if self._capture_action_chunk_renders:
                    render_output = (
                        extras.get("terminal_render")
                        if torch.any(newly_done) and extras.get("terminal_render") is not None
                        else self.env.render()
                    )
                    renders_by_step.append(_clone_render_output(render_output))

                step_terminal_observations = extras.get("terminal_observations")
                if step_terminal_observations is not None:
                    if terminal_observations is None:
                        terminal_observations = step_terminal_observations.clone()
                    elif torch.any(newly_done):
                        _copy_masked_rows(
                            terminal_observations,
                            step_terminal_observations,
                            newly_done,
                        )
                elif torch.any(newly_timed_out):
                    raise RuntimeError(
                        "The wrapped environment timed out without terminal observations."
                    )

                if terminal_render is None and torch.any(newly_done):
                    terminal_render = extras.get("terminal_render")

                if isinstance(extras.get("episode"), Mapping):
                    episode_metrics.append((newly_done.clone(), extras["episode"]))
                if isinstance(extras.get("log"), Mapping):
                    log_metrics.append(extras["log"])
                for key, value in extras.items():
                    if key in {
                        "episode",
                        "log",
                        "terminal_observations",
                        "time_outs",
                        "success_bootstraps",
                        "terminal_render",
                    }:
                        continue
                    if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == self.num_envs:
                        step_extras.setdefault(key, []).append(value.detach().clone())

                active &= ~dones
        except Exception:
            if callable(abort_action_chunk):
                abort_action_chunk()
            raise

        if final_observations is None:
            raise RuntimeError("Action chunk did not execute any environment steps.")
        if deferred_resets:
            final_observations = finish_action_chunk(
                final_observations,
                aggregate_dones,
            )

        mapped_extras = {
            key: value
            for key, value in final_extras.items()
            if key
            not in {
                "episode",
                "log",
                "terminal_observations",
                "time_outs",
                "success_bootstraps",
                "terminal_render",
            }
        }
        mapped_extras.update(
            time_outs=aggregate_time_outs,
            success_bootstraps=aggregate_success_bootstraps,
            action_chunk_size=self.action_chunk_size,
            action_chunk_rewards=torch.stack(rewards_by_step),
            action_chunk_active=torch.stack(active_by_step),
            action_chunk_steps=torch.stack(active_by_step).sum(dim=0),
        )
        if terminal_observations is not None:
            mapped_extras["terminal_observations"] = terminal_observations
        if terminal_render is not None:
            mapped_extras["terminal_render"] = terminal_render
        if renders_by_step:
            mapped_extras["action_chunk_renders"] = renders_by_step
        if episode_metrics:
            mapped_extras["episode"] = _episode_metric_mappings_in_done_order(
                episode_metrics,
                completed=aggregate_dones,
                device=self.device,
            )
        if log_metrics:
            mapped_extras["log"] = _mean_metric_mappings(
                log_metrics,
                device=self.device,
            )
        if step_extras:
            mapped_extras["action_chunk_step_extras"] = {
                key: torch.stack(values)
                for key, values in step_extras.items()
                if len(values) == self.action_chunk_size
            }

        aggregate_rewards = torch.stack(rewards_by_step).sum(dim=0)
        return final_observations, aggregate_rewards, aggregate_dones, mapped_extras

    def supports_transition_queries(self) -> bool:
        # A chunk is a mutating multi-step transition, while the generic query
        # interface only promises one non-mutating environment step.
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self.env, name)


__all__ = ["ActionChunkingVecEnv", "resolve_action_chunk_size"]
