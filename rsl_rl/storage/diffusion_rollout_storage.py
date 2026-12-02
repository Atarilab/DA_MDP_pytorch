# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Feed-forward rollout storage for diffusion-augmented MDPs.

The leading dimensions of every buffer are ``[num_base_steps * K, num_envs]``.
Keeping the diffusion dimension flattened makes the storage compatible with the
usual on-policy collection loop, while :meth:`chain_view` restores
``[num_base_steps, K, num_envs, ...]`` when a loss (for example the path KL)
must be reduced over a complete diffusion chain.
"""

from __future__ import annotations

import torch
from collections.abc import Generator, Mapping, Sequence
from dataclasses import dataclass
from tensordict import TensorDict, TensorDictBase
from typing import Any

from rsl_rl.utils.performance import validate_tensor_values

TensorTree = torch.Tensor | TensorDictBase | Mapping[str, "TensorTree"]


def compute_gae_td_lambda(
    rewards: torch.Tensor,
    values: torch.Tensor,
    bootstrap_values: torch.Tensor,
    gammas: torch.Tensor,
    lambdas: torch.Tensor,
    terminations: torch.Tensor,
    boundaries: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE/TD(lambda) targets for an augmented trajectory.

    ``terminations`` controls bootstrapping. A true terminal transition never
    bootstraps. ``boundaries`` controls trace continuation. Both true terminal
    transitions and time-limit truncations end a trace, but a truncation still
    bootstraps from its pre-reset terminal observation.
    """
    expected_shape = rewards.shape
    inputs = {
        "values": values,
        "bootstrap_values": bootstrap_values,
        "gammas": gammas,
        "lambdas": lambdas,
        "terminations": terminations,
        "boundaries": boundaries,
    }
    for name, tensor in inputs.items():
        if tensor.shape != expected_shape:
            raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected {tuple(expected_shape)}.")
    if rewards.ndim < 2:
        raise ValueError("Expected rewards with leading [augmented_step, env] dimensions.")

    advantages = torch.zeros_like(values)
    next_advantage = torch.zeros_like(values[0])
    terminations = terminations.bool()
    boundaries = boundaries.bool()

    for step in reversed(range(rewards.shape[0])):
        has_bootstrap = (~terminations[step]).to(values.dtype)
        continues_trace = (~boundaries[step]).to(values.dtype)
        delta = rewards[step] + gammas[step] * has_bootstrap * bootstrap_values[step] - values[step]
        next_advantage = delta + gammas[step] * lambdas[step] * continues_trace * next_advantage
        advantages[step] = next_advantage

    return advantages, values + advantages


def diffusion_discount_factors(
    final_env_step: torch.Tensor,
    gamma: float,
    gae_lambda: float,
    num_diffusion_steps: int,
    mode: str = "environment_time",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return per-transition discount and trace factors.

    Modes:
        ``environment_time`` keeps environment discounting unchanged:
        intermediate diffusion rows use gamma=1 and the final row uses the
        configured ``gamma``.  The configured ``gae_lambda`` is applied at
        every diffusion row.

        ``released`` applies gamma and lambda at every diffusion row.

        ``paper`` applies the K-th roots of gamma and lambda at every row.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"gamma must be in [0, 1], got {gamma}.")
    if not 0.0 <= gae_lambda <= 1.0:
        raise ValueError(f"gae_lambda must be in [0, 1], got {gae_lambda}.")
    if num_diffusion_steps < 1:
        raise ValueError("num_diffusion_steps must be positive.")

    final_env_step = final_env_step.bool()
    dtype = torch.get_default_dtype()
    if mode == "environment_time":
        gammas = torch.where(
            final_env_step,
            torch.full((), gamma, device=final_env_step.device, dtype=dtype),
            torch.ones((), device=final_env_step.device, dtype=dtype),
        )
        lambdas = torch.full(final_env_step.shape, gae_lambda, device=final_env_step.device, dtype=dtype)
    elif mode == "released":
        gammas = torch.full(final_env_step.shape, gamma, device=final_env_step.device, dtype=dtype)
        lambdas = torch.full(final_env_step.shape, gae_lambda, device=final_env_step.device, dtype=dtype)
    elif mode == "paper":
        gammas = torch.full(
            final_env_step.shape,
            gamma ** (1.0 / num_diffusion_steps),
            device=final_env_step.device,
            dtype=dtype,
        )
        lambdas = torch.full(
            final_env_step.shape,
            gae_lambda ** (1.0 / num_diffusion_steps),
            device=final_env_step.device,
            dtype=dtype,
        )
    else:
        raise ValueError(f"Unknown diffusion discount mode {mode!r}.")
    return gammas, lambdas


@dataclass
class DiffusionTransition:
    """One vectorized row of a diffusion-augmented rollout."""

    actor_observations: TensorTree | None = None
    critic_observations: TensorTree | None = None
    raw_latent: torch.Tensor | None = None
    action: torch.Tensor | None = None
    old_q_log_prob: torch.Tensor | None = None
    old_p_log_prob: torch.Tensor | None = None
    old_q_mean: torch.Tensor | None = None
    old_q_std: torch.Tensor | None = None
    old_p_mean: torch.Tensor | None = None
    old_p_std: torch.Tensor | None = None
    raw_env_reward: torch.Tensor | None = None
    soft_box_penalty: torch.Tensor | None = None
    old_soft_reward: torch.Tensor | None = None
    gamma: torch.Tensor | float | None = None
    gae_lambda: torch.Tensor | float | None = None
    diffusion_step: torch.Tensor | int | None = None
    base_step_index: torch.Tensor | int | None = None
    value: torch.Tensor | None = None
    bootstrap_value: torch.Tensor | None = None
    done: torch.Tensor | bool | None = None
    truncation: torch.Tensor | bool | None = None
    termination: torch.Tensor | bool | None = None
    final_env_step: torch.Tensor | bool | None = None
    q_value: torch.Tensor | None = None
    q_bootstrap_value: torch.Tensor | None = None


@dataclass(frozen=True)
class AuxiliarySuccessor:
    """Observed bootstrap successors missing from the ordinary rollout rows."""

    observations: TensorTree
    actions: torch.Tensor | None


class DiffusionRolloutStorage:
    """Rollout storage for fixed-length diffusion chains and feed-forward policies."""

    Transition = DiffusionTransition

    def __init__(
        self,
        num_envs: int,
        num_base_steps: int,
        num_diffusion_steps: int,
        augmented_actor_observation_example: TensorTree,
        latent_shape: tuple[int, ...] | list[int],
        action_shape: tuple[int, ...] | list[int] | None = None,
        augmented_critic_observation_example: TensorTree | None = None,
        *,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        discount_mode: str = "environment_time",
        store_forward_kernel_parameters: bool = False,
        share_actor_critic_observations: bool = False,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_envs < 1:
            raise ValueError("num_envs must be positive.")
        if num_base_steps < 1:
            raise ValueError("num_base_steps must be positive.")
        if num_diffusion_steps < 1:
            raise ValueError("num_diffusion_steps must be positive.")

        self.num_envs = num_envs
        self.num_base_steps = num_base_steps
        self.num_diffusion_steps = num_diffusion_steps
        self.num_augmented_steps = num_base_steps * num_diffusion_steps
        self.num_transitions_per_env = self.num_augmented_steps
        self.latent_shape = tuple(latent_shape)
        self.action_shape = tuple(action_shape if action_shape is not None else latent_shape)
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.discount_mode = discount_mode
        self.device = torch.device(device)
        if not isinstance(store_forward_kernel_parameters, bool):
            raise ValueError("`store_forward_kernel_parameters` must be a boolean.")
        if not isinstance(share_actor_critic_observations, bool):
            raise ValueError("`share_actor_critic_observations` must be a boolean.")
        self.share_actor_critic_observations = share_actor_critic_observations

        critic_example = (
            augmented_actor_observation_example
            if augmented_critic_observation_example is None
            else augmented_critic_observation_example
        )
        if self.share_actor_critic_observations and critic_example is not augmented_actor_observation_example:
            raise ValueError("Shared observation storage requires the same actor/critic example object.")
        self.actor_observations = _allocate_tree(
            augmented_actor_observation_example, self.num_augmented_steps, self.num_envs, self.device
        )
        # An augmented observation already contains both actor and critic state
        # (including privileged observations and each normalization snapshot).
        # Sharing is explicit so callers with genuinely distinct trees retain
        # their independent buffers and validation.
        self.critic_observations = (
            self.actor_observations
            if self.share_actor_critic_observations
            else _allocate_tree(critic_example, self.num_augmented_steps, self.num_envs, self.device)
        )

        scalar_shape = (self.num_augmented_steps, self.num_envs, 1)
        latent_buffer_shape = (self.num_augmented_steps, self.num_envs, *self.latent_shape)
        action_buffer_shape = (self.num_augmented_steps, self.num_envs, *self.action_shape)

        self.raw_latents = torch.zeros(latent_buffer_shape, device=self.device)
        self.actions = torch.zeros(action_buffer_shape, device=self.device)
        self.old_q_log_probs = torch.zeros(scalar_shape, device=self.device)
        self.old_p_log_probs = torch.zeros(scalar_shape, device=self.device)
        self.old_q_means = torch.zeros(action_buffer_shape, device=self.device)
        self.old_q_stds = torch.zeros(action_buffer_shape, device=self.device)
        self.old_p_means: torch.Tensor | None = None
        self.old_p_stds: torch.Tensor | None = None
        if store_forward_kernel_parameters:
            self.enable_forward_kernel_parameter_storage()
        self.raw_env_rewards = torch.zeros(scalar_shape, device=self.device)
        self.soft_box_penalties = torch.zeros(scalar_shape, device=self.device)
        self.old_soft_rewards = torch.zeros(scalar_shape, device=self.device)
        self.gammas = torch.zeros(scalar_shape, device=self.device)
        self.lambdas = torch.zeros(scalar_shape, device=self.device)
        self.diffusion_steps = torch.zeros(scalar_shape, dtype=torch.long, device=self.device)
        self.base_step_indices = torch.zeros(scalar_shape, dtype=torch.long, device=self.device)
        self.values = torch.zeros(scalar_shape, device=self.device)
        self.bootstrap_values = torch.zeros(scalar_shape, device=self.device)
        self.dones = torch.zeros(scalar_shape, dtype=torch.bool, device=self.device)
        self.truncations = torch.zeros(scalar_shape, dtype=torch.bool, device=self.device)
        self.terminations = torch.zeros(scalar_shape, dtype=torch.bool, device=self.device)
        self.final_env_steps = torch.zeros(scalar_shape, dtype=torch.bool, device=self.device)

        self.value_advantages = torch.zeros(scalar_shape, device=self.device)
        self.value_targets = torch.zeros(scalar_shape, device=self.device)
        self.raw_actor_advantages = torch.zeros(scalar_shape, device=self.device)

        # Q-target buffers are harmless for PPO and let REPPO/WPO reuse the same storage.
        self.q_values = torch.zeros(scalar_shape, device=self.device)
        self.q_bootstrap_values = torch.zeros(scalar_shape, device=self.device)
        self.q_advantages = torch.zeros(scalar_shape, device=self.device)
        self.q_targets = torch.zeros(scalar_shape, device=self.device)

        # Only timeout/success-bootstrap rows and the rollout tail need extra
        # observations. The index maps source rows to this compact target list.
        self.auxiliary_successors: list[AuxiliarySuccessor] = []
        self.auxiliary_successor_indices: torch.Tensor | None = None
        self.auxiliary_successor_features: torch.Tensor | None = None
        self._num_auxiliary_successors = 0

        self.step = 0
        self._targets_computed = False

    def add_auxiliary_successor(
        self,
        step: int,
        observations: TensorTree,
        mask: torch.Tensor,
        actions: torch.Tensor | None = None,
    ) -> None:
        """Retain selected successors and their collection-time normalization."""
        environments = mask.view(-1).nonzero(as_tuple=False).squeeze(-1)
        count = environments.numel()
        if count == 0:
            return
        if self.auxiliary_successor_indices is None:
            self.auxiliary_successor_indices = torch.full(
                (self.num_augmented_steps, self.num_envs), -1, dtype=torch.long, device=self.device
            )

        def select(tree: TensorTree) -> TensorTree:
            if isinstance(tree, (torch.Tensor, TensorDictBase)):
                return tree[environments].detach().clone()
            return {key: select(value) for key, value in tree.items()}

        self.auxiliary_successors.append(AuxiliarySuccessor(
            observations=select(observations),
            actions=None if actions is None else actions[environments].detach().clone(),
        ))
        self.auxiliary_successor_indices[step, environments] = torch.arange(
            self._num_auxiliary_successors, self._num_auxiliary_successors + count, device=self.device
        )
        self._num_auxiliary_successors += count
        self.auxiliary_successor_features = None

    def enable_forward_kernel_parameter_storage(self) -> None:
        """Allocate rollout destination parameters only for an enabled KL."""
        if self.old_p_means is not None:
            return
        shape = (
            self.num_augmented_steps,
            self.num_envs,
            *self.action_shape,
        )
        self.old_p_means = torch.zeros(shape, device=self.device)
        self.old_p_stds = torch.zeros(shape, device=self.device)

    @property
    def is_full(self) -> bool:
        return self.step == self.num_augmented_steps

    @property
    def observations(self) -> TensorTree:
        """Actor observations under the standard rollout-storage name."""
        return self.actor_observations

    @property
    def rewards(self) -> torch.Tensor:
        """Raw environment rewards used by runner finite-value checks."""
        return self.raw_env_rewards

    @property
    def mu(self) -> torch.Tensor:
        """Frozen reverse-kernel means under the standard storage name."""
        return self.old_q_means

    @property
    def sigma(self) -> torch.Tensor:
        """Frozen reverse-kernel standard deviations under the standard storage name."""
        return self.old_q_stds

    @property
    def returns(self) -> torch.Tensor:
        """Value targets under the standard rollout-storage name."""
        return self.value_targets

    @property
    def advantages(self) -> torch.Tensor:
        """Value advantages under the standard rollout-storage name."""
        return self.value_advantages

    @property
    def boundaries(self) -> torch.Tensor:
        """Episode boundaries, including true terminals and timeouts."""
        return self.dones | self.truncations | self.terminations

    @property
    def loss_mask(self) -> torch.Tensor:
        """All collected samples are valid, including timeout transitions."""
        return torch.ones_like(self.dones)

    def add_base_transition(self, transitions: Sequence[DiffusionTransition]) -> None:
        """Append all K rows belonging to one base-environment transition."""
        if len(transitions) != self.num_diffusion_steps:
            raise ValueError(
                f"Expected exactly {self.num_diffusion_steps} diffusion rows, received {len(transitions)}."
            )
        if self.step + len(transitions) > self.num_augmented_steps:
            raise OverflowError("Rollout buffer overflow! Call clear() before adding more transitions.")
        for transition in transitions:
            self.add_transition(transition)

    def add_transition(self, transition: DiffusionTransition) -> None:
        """Append one vectorized augmented transition."""
        if self.step >= self.num_augmented_steps:
            raise OverflowError("Rollout buffer overflow! Call clear() before adding more transitions.")

        required = {
            "actor_observations": transition.actor_observations,
            "raw_latent": transition.raw_latent,
            "action": transition.action,
            "old_q_log_prob": transition.old_q_log_prob,
            "old_p_log_prob": transition.old_p_log_prob,
            "old_q_mean": transition.old_q_mean,
            "old_q_std": transition.old_q_std,
            "raw_env_reward": transition.raw_env_reward,
            "old_soft_reward": transition.old_soft_reward,
            "value": transition.value,
            "bootstrap_value": transition.bootstrap_value,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"Missing required diffusion transition fields: {', '.join(missing)}.")

        critic_observations = (
            transition.actor_observations if transition.critic_observations is None else transition.critic_observations
        )
        if self.share_actor_critic_observations and critic_observations is not transition.actor_observations:
            raise ValueError("Shared observation storage requires the same actor/critic transition object.")
        _copy_tree_row(self.actor_observations, transition.actor_observations, self.step, self.num_envs)
        if not self.share_actor_critic_observations:
            _copy_tree_row(self.critic_observations, critic_observations, self.step, self.num_envs)
        _copy_feature(self.raw_latents[self.step], transition.raw_latent, "raw_latent")
        _copy_feature(self.actions[self.step], transition.action, "action")
        _copy_feature(self.old_q_means[self.step], transition.old_q_mean, "old_q_mean")
        _copy_feature(self.old_q_stds[self.step], transition.old_q_std, "old_q_std")
        if self.old_p_means is not None:
            assert self.old_p_stds is not None
            _copy_feature(self.old_p_means[self.step], transition.old_p_mean, "old_p_mean")
            _copy_feature(self.old_p_stds[self.step], transition.old_p_std, "old_p_std")

        default_diffusion_step = self.step % self.num_diffusion_steps
        default_base_step = self.step // self.num_diffusion_steps
        diffusion_step = _batch_scalar(
            default_diffusion_step if transition.diffusion_step is None else transition.diffusion_step,
            self.num_envs,
            self.device,
            torch.long,
            "diffusion_step",
        )
        base_step_index = _batch_scalar(
            default_base_step if transition.base_step_index is None else transition.base_step_index,
            self.num_envs,
            self.device,
            torch.long,
            "base_step_index",
        )
        if validate_tensor_values() and torch.any((diffusion_step < 0) | (diffusion_step >= self.num_diffusion_steps)):
            raise ValueError(f"diffusion_step must be in [0, {self.num_diffusion_steps - 1}].")

        final_env_step = _batch_scalar(
            diffusion_step == self.num_diffusion_steps - 1
            if transition.final_env_step is None
            else transition.final_env_step,
            self.num_envs,
            self.device,
            torch.bool,
            "final_env_step",
        )
        default_gammas, default_lambdas = diffusion_discount_factors(
            final_env_step,
            self.gamma,
            self.gae_lambda,
            self.num_diffusion_steps,
            self.discount_mode,
        )

        done = _batch_scalar(
            False if transition.done is None else transition.done,
            self.num_envs,
            self.device,
            torch.bool,
            "done",
        )
        truncation = _batch_scalar(
            False if transition.truncation is None else transition.truncation,
            self.num_envs,
            self.device,
            torch.bool,
            "truncation",
        )
        termination = _batch_scalar(
            done & ~truncation if transition.termination is None else transition.termination,
            self.num_envs,
            self.device,
            torch.bool,
            "termination",
        )
        if validate_tensor_values() and torch.any(termination & truncation):
            raise ValueError("A transition cannot be both a true termination and a truncation.")

        scalar_fields: tuple[tuple[torch.Tensor, Any, torch.dtype, str], ...] = (
            (self.old_q_log_probs, transition.old_q_log_prob, torch.float32, "old_q_log_prob"),
            (self.old_p_log_probs, transition.old_p_log_prob, torch.float32, "old_p_log_prob"),
            (self.raw_env_rewards, transition.raw_env_reward, torch.float32, "raw_env_reward"),
            (
                self.soft_box_penalties,
                0.0 if transition.soft_box_penalty is None else transition.soft_box_penalty,
                torch.float32,
                "soft_box_penalty",
            ),
            (self.old_soft_rewards, transition.old_soft_reward, torch.float32, "old_soft_reward"),
            (
                self.gammas,
                default_gammas if transition.gamma is None else transition.gamma,
                torch.float32,
                "gamma",
            ),
            (
                self.lambdas,
                default_lambdas if transition.gae_lambda is None else transition.gae_lambda,
                torch.float32,
                "gae_lambda",
            ),
            (self.diffusion_steps, diffusion_step, torch.long, "diffusion_step"),
            (self.base_step_indices, base_step_index, torch.long, "base_step_index"),
            (self.values, transition.value, torch.float32, "value"),
            (self.bootstrap_values, transition.bootstrap_value, torch.float32, "bootstrap_value"),
            (self.dones, done, torch.bool, "done"),
            (self.truncations, truncation, torch.bool, "truncation"),
            (self.terminations, termination, torch.bool, "termination"),
            (self.final_env_steps, final_env_step, torch.bool, "final_env_step"),
        )
        for destination, source, dtype, name in scalar_fields:
            destination[self.step].copy_(_batch_scalar(source, self.num_envs, self.device, dtype, name))

        if transition.q_value is not None:
            self.q_values[self.step].copy_(
                _batch_scalar(transition.q_value, self.num_envs, self.device, torch.float32, "q_value")
            )
        else:
            self.q_values[self.step].zero_()
        if transition.q_bootstrap_value is not None:
            self.q_bootstrap_values[self.step].copy_(
                _batch_scalar(
                    transition.q_bootstrap_value,
                    self.num_envs,
                    self.device,
                    torch.float32,
                    "q_bootstrap_value",
                )
            )
        else:
            self.q_bootstrap_values[self.step].zero_()

        self.step += 1
        self._targets_computed = False

    def compute_value_targets(self, actor_advantage_scale: float | torch.Tensor = 1.0) -> None:
        """Compute value GAE and retain its raw-scale actor counterpart."""
        self._require_nonempty()
        active = slice(0, self.step)
        advantages, targets = compute_gae_td_lambda(
            self.old_soft_rewards[active],
            self.values[active],
            self.bootstrap_values[active],
            self.gammas[active],
            self.lambdas[active],
            self.terminations[active],
            self.boundaries[active],
        )
        self.value_advantages[active].copy_(advantages)
        self.value_targets[active].copy_(targets)
        scale = torch.as_tensor(actor_advantage_scale, device=self.device, dtype=advantages.dtype)
        self.raw_actor_advantages[active].copy_(advantages * scale)
        self._targets_computed = True

    def compute_q_targets(self, rewards: torch.Tensor | None = None) -> None:
        """Compute TD(lambda) targets for an optional Q critic."""
        self._require_nonempty()
        active = slice(0, self.step)
        q_rewards = self.old_soft_rewards[active] if rewards is None else rewards
        if q_rewards.shape != self.old_soft_rewards[active].shape:
            raise ValueError(
                f"Q rewards have shape {tuple(q_rewards.shape)}, expected {tuple(self.old_soft_rewards[active].shape)}."
            )
        advantages, targets = compute_gae_td_lambda(
            q_rewards,
            self.q_values[active],
            self.q_bootstrap_values[active],
            self.gammas[active],
            self.lambdas[active],
            self.terminations[active],
            self.boundaries[active],
        )
        self.q_advantages[active].copy_(advantages)
        self.q_targets[active].copy_(targets)

    def reconstruct_raw_actor_advantages(self, current_soft_rewards: torch.Tensor) -> torch.Tensor:
        """Insert a differentiable current soft reward into rollout advantages.

        If ``A_old`` was computed with the frozen rollout soft reward, the
        current-policy quantity used by DA-PPO is

        ``A_current = A_old - r_soft_old + r_soft_current``.
        """
        expected_shape = self.old_soft_rewards[: self.step].shape
        if current_soft_rewards.shape != expected_shape:
            raise ValueError(
                f"current_soft_rewards has shape {tuple(current_soft_rewards.shape)}, expected {tuple(expected_shape)}."
            )
        return self.raw_actor_advantages[: self.step] - self.old_soft_rewards[: self.step] + current_soft_rewards

    def chain_view(self, tensor: torch.Tensor) -> torch.Tensor:
        """Restore the explicit K dimension for a complete rollout tensor."""
        if not self.is_full:
            raise RuntimeError("chain_view requires a complete rollout.")
        if tensor.shape[:2] != (self.num_augmented_steps, self.num_envs):
            raise ValueError(
                f"Expected leading dimensions {(self.num_augmented_steps, self.num_envs)}, "
                f"got {tuple(tensor.shape[:2])}."
            )
        return tensor.reshape(self.num_base_steps, self.num_diffusion_steps, self.num_envs, *tensor.shape[2:])

    def aggregate_chains(self, tensor: torch.Tensor, reduction: str = "sum") -> torch.Tensor:
        """Aggregate a per-row quantity over each diffusion chain."""
        chain_tensor = self.chain_view(tensor)
        if reduction == "sum":
            return chain_tensor.sum(dim=1)
        if reduction == "mean":
            return chain_tensor.mean(dim=1)
        raise ValueError(f"Unknown chain reduction {reduction!r}.")

    def mini_batch_generator(
        self,
        num_mini_batches: int,
        num_epochs: int = 1,
        *,
        shuffle: bool = True,
        require_full: bool = True,
        timestep_sampling_probabilities: torch.Tensor | None = None,
        num_sampled_diffusion_steps: int | None = None,
        include_terminal_companion: bool = False,
    ) -> Generator[dict[str, Any], None, None]:
        """Yield complete or importance-sampled diffusion rollout rows.

        With timestep importance sampling, every stored environment chain is
        represented exactly ``num_sampled_diffusion_steps`` times per epoch.
        Its diffusion indices are drawn independently with replacement from
        ``timestep_sampling_probabilities``.  The returned detached weights
        target the original uniform-over-rows objective:

        ``importance_weight = 1 / (K * rho_k)`` for row averages, and
        ``chain_sum_weight = 1 / rho_k`` for diffusion-chain sums.
        """
        self._require_nonempty()
        if not isinstance(include_terminal_companion, bool):
            raise ValueError("include_terminal_companion must be a boolean.")
        if require_full and not self.is_full:
            raise RuntimeError("Cannot create training mini-batches from an incomplete rollout.")
        importance_sampling = timestep_sampling_probabilities is not None
        if importance_sampling:
            if not self.is_full:
                raise RuntimeError("Timestep importance sampling requires a complete rollout.")
            probabilities = torch.as_tensor(
                timestep_sampling_probabilities,
                device=self.device,
                dtype=torch.float32,
            ).detach()
            if probabilities.shape != (self.num_diffusion_steps,):
                raise ValueError(
                    "timestep_sampling_probabilities must have shape "
                    f"({self.num_diffusion_steps},), got {tuple(probabilities.shape)}."
                )
            if not torch.isfinite(probabilities).all() or torch.any(probabilities <= 0.0):
                raise ValueError("Timestep sampling probabilities must be finite and strictly positive.")
            if not torch.isclose(
                probabilities.sum(),
                probabilities.new_tensor(1.0),
                atol=1.0e-6,
                rtol=1.0e-6,
            ):
                raise ValueError("Timestep sampling probabilities must sum to one.")
            if (
                isinstance(num_sampled_diffusion_steps, bool)
                or num_sampled_diffusion_steps is None
                or int(num_sampled_diffusion_steps) != num_sampled_diffusion_steps
                or not 1 <= int(num_sampled_diffusion_steps) <= self.num_diffusion_steps
            ):
                raise ValueError(
                    "num_sampled_diffusion_steps must be an integer in "
                    f"[1, {self.num_diffusion_steps}] when importance sampling is enabled."
                )
            sampled_steps = int(num_sampled_diffusion_steps)
            num_chains = self.num_base_steps * self.num_envs
            batch_size = num_chains * sampled_steps
        else:
            if num_sampled_diffusion_steps is not None:
                raise ValueError(
                    "num_sampled_diffusion_steps is valid only with timestep_sampling_probabilities."
                )
            probabilities = torch.full(
                (self.num_diffusion_steps,),
                1.0 / float(self.num_diffusion_steps),
                device=self.device,
            )
            sampled_steps = self.num_diffusion_steps
            batch_size = self.step * self.num_envs
        if not 1 <= num_mini_batches <= batch_size:
            raise ValueError(f"num_mini_batches must be in [1, {batch_size}].")

        flat_actor_obs = _flatten_tree(self.actor_observations, self.step)
        flat_critic_obs = (
            flat_actor_obs
            if self.share_actor_critic_observations
            else _flatten_tree(self.critic_observations, self.step)
        )
        flat_fields = {
            "raw_latent": self.raw_latents[: self.step].flatten(0, 1),
            "action": self.actions[: self.step].flatten(0, 1),
            "old_q_log_prob": self.old_q_log_probs[: self.step].flatten(0, 1),
            "old_p_log_prob": self.old_p_log_probs[: self.step].flatten(0, 1),
            "old_q_mean": self.old_q_means[: self.step].flatten(0, 1),
            "old_q_std": self.old_q_stds[: self.step].flatten(0, 1),
            "raw_env_reward": self.raw_env_rewards[: self.step].flatten(0, 1),
            "soft_box_penalty": self.soft_box_penalties[: self.step].flatten(0, 1),
            "old_soft_reward": self.old_soft_rewards[: self.step].flatten(0, 1),
            "gamma": self.gammas[: self.step].flatten(0, 1),
            "gae_lambda": self.lambdas[: self.step].flatten(0, 1),
            "diffusion_step": self.diffusion_steps[: self.step].flatten(0, 1),
            "base_step_index": self.base_step_indices[: self.step].flatten(0, 1),
            "value": self.values[: self.step].flatten(0, 1),
            "bootstrap_value": self.bootstrap_values[: self.step].flatten(0, 1),
            "done": self.dones[: self.step].flatten(0, 1),
            "truncation": self.truncations[: self.step].flatten(0, 1),
            "termination": self.terminations[: self.step].flatten(0, 1),
            "boundary": self.boundaries[: self.step].flatten(0, 1),
            "final_env_step": self.final_env_steps[: self.step].flatten(0, 1),
            "loss_mask": self.loss_mask[: self.step].flatten(0, 1),
            "value_advantage": self.value_advantages[: self.step].flatten(0, 1),
            "value_target": self.value_targets[: self.step].flatten(0, 1),
            "raw_actor_advantage": self.raw_actor_advantages[: self.step].flatten(0, 1),
            "q_value": self.q_values[: self.step].flatten(0, 1),
            "q_bootstrap_value": self.q_bootstrap_values[: self.step].flatten(0, 1),
            "q_advantage": self.q_advantages[: self.step].flatten(0, 1),
            "q_target": self.q_targets[: self.step].flatten(0, 1),
        }
        if self.old_p_means is not None:
            assert self.old_p_stds is not None
            flat_fields.update({
                "old_p_mean": self.old_p_means[: self.step].flatten(0, 1),
                "old_p_std": self.old_p_stds[: self.step].flatten(0, 1),
            })
        flat_steps = torch.arange(self.step, device=self.device).view(-1, 1).expand(-1, self.num_envs).flatten()
        flat_envs = torch.arange(self.num_envs, device=self.device).view(1, -1).expand(self.step, -1).flatten()
        flat_chain_ids = self.base_step_indices[: self.step].squeeze(-1) * self.num_envs
        flat_chain_ids = (flat_chain_ids + flat_envs.view(self.step, self.num_envs)).flatten()

        for _ in range(num_epochs):
            if importance_sampling:
                chain_indices = torch.arange(
                    self.num_base_steps * self.num_envs,
                    device=self.device,
                ).repeat_interleave(sampled_steps)
                selected_diffusion_steps = torch.multinomial(
                    probabilities,
                    batch_size,
                    replacement=True,
                )
                base_steps = torch.div(
                    chain_indices,
                    self.num_envs,
                    rounding_mode="floor",
                )
                environment_indices = chain_indices.remainder(self.num_envs)
                augmented_steps = (
                    base_steps * self.num_diffusion_steps
                    + selected_diffusion_steps
                )
                indices = augmented_steps * self.num_envs + environment_indices
                selected_probabilities = probabilities[selected_diffusion_steps]
                if shuffle:
                    permutation = torch.randperm(batch_size, device=self.device)
                    indices = indices[permutation]
                    selected_probabilities = selected_probabilities[permutation]
            else:
                indices = (
                    torch.randperm(batch_size, device=self.device)
                    if shuffle
                    else torch.arange(batch_size, device=self.device)
                )
                selected_probabilities = probabilities[
                    flat_fields["diffusion_step"][indices].view(-1).long()
                ]
            # Split the already shuffled index/probability vectors directly.
            # The previous positions->indices indirection allocated one extra
            # full-size tensor and launched two redundant gather kernels for
            # every minibatch.
            index_batches = torch.tensor_split(indices, num_mini_batches)
            probability_batches = torch.tensor_split(
                selected_probabilities,
                num_mini_batches,
            )
            for batch_indices, batch_probabilities in zip(
                index_batches,
                probability_batches,
                strict=True,
            ):
                actor_observations = _index_tree(flat_actor_obs, batch_indices)
                batch = {
                    "actor_observations": actor_observations,
                    "critic_observations": (
                        actor_observations
                        if self.share_actor_critic_observations
                        else _index_tree(flat_critic_obs, batch_indices)
                    ),
                    **{name: tensor[batch_indices] for name, tensor in flat_fields.items()},
                    "flat_index": batch_indices,
                    "augmented_step_index": flat_steps[batch_indices],
                    "environment_index": flat_envs[batch_indices],
                    "chain_id": flat_chain_ids[batch_indices],
                    "timestep_sampling_probability": batch_probabilities.unsqueeze(-1),
                    "importance_weight": (
                        1.0
                        / (
                            float(self.num_diffusion_steps)
                            * batch_probabilities
                        )
                    ).unsqueeze(-1),
                    "chain_sum_weight": (
                        1.0 / batch_probabilities
                    ).unsqueeze(-1),
                }
                if include_terminal_companion:
                    chain_ids = flat_chain_ids[batch_indices]
                    base_steps = torch.div(
                        chain_ids,
                        self.num_envs,
                        rounding_mode="floor",
                    )
                    environment_indices = chain_ids.remainder(self.num_envs)
                    terminal_augmented_steps = (
                        base_steps * self.num_diffusion_steps
                        + self.num_diffusion_steps
                        - 1
                    )
                    terminal_indices = (
                        terminal_augmented_steps * self.num_envs
                        + environment_indices
                    )
                    batch.update({
                        "terminal_actor_observations": _index_tree(
                            flat_actor_obs,
                            terminal_indices,
                        ),
                    })
                yield batch

    def clear(self) -> None:
        self.step = 0
        self._targets_computed = False
        self.auxiliary_successors.clear()
        self.auxiliary_successor_indices = None
        self.auxiliary_successor_features = None
        self._num_auxiliary_successors = 0

    def _require_nonempty(self) -> None:
        if self.step == 0:
            raise RuntimeError("The diffusion rollout storage is empty.")


def _allocate_tree(tree: TensorTree, steps: int, num_envs: int, device: torch.device) -> TensorTree:
    if isinstance(tree, torch.Tensor):
        if tree.ndim == 0 or tree.shape[0] != num_envs:
            raise ValueError(f"Observation tensor must have leading env dimension {num_envs}, got {tuple(tree.shape)}.")
        return torch.zeros((steps, *tree.shape), dtype=tree.dtype, device=device)
    if isinstance(tree, TensorDictBase):
        data = {key: _allocate_tree(value, steps, num_envs, device) for key, value in tree.items()}
        return TensorDict(data, batch_size=[steps, num_envs], device=device)
    if isinstance(tree, Mapping):
        return {key: _allocate_tree(value, steps, num_envs, device) for key, value in tree.items()}
    raise TypeError(f"Unsupported observation tree leaf {type(tree).__name__}.")


def _copy_tree_row(destination: TensorTree, source: TensorTree, step: int, num_envs: int) -> None:
    if isinstance(destination, torch.Tensor):
        if not isinstance(source, torch.Tensor):
            raise TypeError("Observation tree structure does not match its construction example.")
        if source.shape[0] != num_envs or source.shape != destination[step].shape:
            raise ValueError(
                f"Observation row has shape {tuple(source.shape)}, expected {tuple(destination[step].shape)}."
            )
        destination[step].copy_(source.detach().to(device=destination.device, dtype=destination.dtype))
        return
    if not isinstance(source, Mapping):
        raise TypeError("Observation tree structure does not match its construction example.")
    if set(destination.keys()) != set(source.keys()):
        raise ValueError("Observation tree keys do not match its construction example.")
    for key, destination_value in destination.items():
        _copy_tree_row(destination_value, source[key], step, num_envs)


def _flatten_tree(tree: TensorTree, steps: int) -> TensorTree:
    if isinstance(tree, torch.Tensor):
        return tree[:steps].flatten(0, 1)
    if isinstance(tree, TensorDictBase):
        return tree[:steps].flatten(0, 1)
    return {key: _flatten_tree(value, steps) for key, value in tree.items()}


def _index_tree(tree: TensorTree, indices: torch.Tensor) -> TensorTree:
    if isinstance(tree, (torch.Tensor, TensorDictBase)):
        return tree[indices]
    return {key: _index_tree(value, indices) for key, value in tree.items()}


def _copy_feature(destination: torch.Tensor, source: torch.Tensor | None, name: str) -> None:
    if source is None:
        raise ValueError(f"{name} is required.")
    if source.shape != destination.shape:
        raise ValueError(f"{name} has shape {tuple(source.shape)}, expected {tuple(destination.shape)}.")
    destination.copy_(source.detach().to(device=destination.device, dtype=destination.dtype))


def _batch_scalar(
    value: torch.Tensor | float | int | bool,
    num_envs: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> torch.Tensor:
    tensor = (
        torch.full((), value, device=device)
        if isinstance(value, (float, int, bool))
        else torch.as_tensor(value, device=device)
    )
    if tensor.numel() == 1:
        tensor = tensor.reshape(1, 1).expand(num_envs, 1)
    elif tensor.numel() == num_envs:
        tensor = tensor.reshape(num_envs, 1)
    else:
        raise ValueError(f"{name} must be scalar or contain one value per environment; got {tuple(tensor.shape)}.")
    return tensor.detach().to(dtype=dtype)
