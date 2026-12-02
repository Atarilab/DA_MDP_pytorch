# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Shared rollout and optimization machinery for diffusion-augmented RL.

The normal on-policy runner advances the real environment once per call to
``act``.  This class expands that one call into a complete K-step diffusion
chain, and stores the K augmented-MDP transitions after the real environment
result becomes available in :meth:`process_env_step`.

Concrete algorithms only need to implement :meth:`_actor_loss`.
"""

from __future__ import annotations

import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as functional
import torch.optim as optim
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from tensordict import TensorDict, TensorDictBase
from typing import Any

from rsl_rl.modules.diffusion import (
    DiffusionAugmentedObservation,
    DiffusionChain,
    DiffusionPolicy,
    DiffusionStepEvaluation,
    FrozenNormalization,
    clipped_value_loss,
)
from rsl_rl.modules.diffusion import (
    DiffusionTransition as PolicyDiffusionTransition,
)
from rsl_rl.networks import DiscountedRewardStdNormalizer
from rsl_rl.storage.diffusion_rollout_storage import (
    DiffusionRolloutStorage,
    DiffusionTransition,
    compute_gae_td_lambda,
)

from .config_validation import validate_critic_reward_normalization
from .timeout_bootstrap import bootstrap_boundary_mask, terminal_observations


@dataclass(frozen=True)
class ActorLossOutput:
    """Normalized return type for algorithm-specific actor objectives."""

    loss: torch.Tensor
    metrics: Mapping[str, torch.Tensor | float]


@dataclass(frozen=True)
class DiffusionCandidateBatch:
    """Candidate actions with an explicit candidate count and flat network batch."""

    augmented: DiffusionAugmentedObservation
    actions: torch.Tensor
    evaluation: DiffusionStepEvaluation
    num_candidates: int
    batch_size: int

    def unflatten(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.reshape(self.num_candidates, self.batch_size, *tensor.shape[1:])


@dataclass
class _PendingChain:
    chain: DiffusionChain
    values: tuple[torch.Tensor, ...]
    q_values: tuple[torch.Tensor, ...]


def _frozen(module: nn.Module) -> nn.Module:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def _as_plain_mapping(tree: Mapping[str, Any]) -> dict[str, Any]:
    return {key: _as_plain_mapping(value) if isinstance(value, Mapping) else value for key, value in tree.items()}


def _expand_tensor_flat(value: torch.Tensor, count: int) -> torch.Tensor:
    return value.unsqueeze(0).expand(count, *value.shape).reshape(count * value.shape[0], *value.shape[1:])


def _expand_normalization(transform: FrozenNormalization, count: int) -> FrozenNormalization:
    mean = transform.mean
    inverse_std = transform.inverse_std
    # Serialized rollout transforms have a leading minibatch dimension.  Keep
    # support for a feature-only transform for direct policy use.
    if mean.ndim > 1:
        mean = _expand_tensor_flat(mean, count)
        inverse_std = _expand_tensor_flat(inverse_std, count)
    return FrozenNormalization(mean=mean, inverse_std=inverse_std)


def _expand_augmented_flat(
    augmented: DiffusionAugmentedObservation,
    count: int,
) -> DiffusionAugmentedObservation:
    if count < 1:
        raise ValueError("Candidate count must be positive.")
    return DiffusionAugmentedObservation(
        actor_state=_expand_tensor_flat(augmented.actor_state, count),
        critic_state=_expand_tensor_flat(augmented.critic_state, count),
        latent=_expand_tensor_flat(augmented.latent, count),
        step=_expand_tensor_flat(augmented.step, count),
        diffusion_index=_expand_tensor_flat(augmented.diffusion_index, count),
        actor_state_normalized=_expand_tensor_flat(augmented.actor_state_normalized, count),
        critic_state_normalized=_expand_tensor_flat(augmented.critic_state_normalized, count),
        actor_latent_normalized=_expand_tensor_flat(augmented.actor_latent_normalized, count),
        critic_latent_normalized=_expand_tensor_flat(augmented.critic_latent_normalized, count),
        actor_latent_transform=_expand_normalization(augmented.actor_latent_transform, count),
        critic_latent_transform=_expand_normalization(augmented.critic_latent_transform, count),
    )


class DiffusionAlgorithmBase:
    """Runner-compatible base for DA-MDP PPO, REPPO, and WPO variants.

    Subclasses select a value or Q critic through ``uses_q_critic`` and
    implement ``_actor_loss(batch, augmented, evaluation)``.  The hook may
    ignore the supplied stored-action evaluation and use the current, rollout,
    previous, or candidate sampling helpers instead.
    """

    uses_q_critic = False
    environment_action_transform = None

    def __init__(
        self,
        policy: DiffusionPolicy,
        storage: DiffusionRolloutStorage,
        *,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        discount_mode: str = "environment_time",
        scale_gae_lambda_with_action_chunk: bool = True,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.005,
        temperature: float | None = None,
        use_policy_temperature: bool = False,
        include_entropy_in_returns: bool = True,
        include_action_transform_jacobian: bool = False,
        temperature_action_jacobian_estimator: str = "disabled",
        entropy_reward_mode: str = "masked_discounted",
        learning_rate: float = 1.0e-3,
        actor_learning_rate: float | None = None,
        critic_learning_rate: float | None = None,
        temperature_learning_rate: float | None = None,
        clip_temperature_updates: bool = False,
        max_log_temperature_update: float = 0.1,
        kl_learning_rate: float | None = None,
        forward_kernel_kl_learning_rate: float | None = None,
        use_fused_adam: bool = False,
        compile_train_modules: bool = False,
        compile_mode: str = "default",
        # Source-compatible aliases used by the DMERL configuration files.
        temperature_lr: float | None = None,
        lagrangian_lr: float | None = None,
        max_grad_norm: float = 1.0,
        critic_loss_type: str | None = None,
        critic_auxiliary_loss_coef: float = 0.0,
        cache_auxiliary_features: bool = False,
        auxiliary_feature_batch_size: int = 8192,
        critic_auxiliary_alpha: float = 0.95,
        critic_auxiliary_reward_weight: float = 1.0,
        critic_auxiliary_feature_weight: float = 1.0,
        critic_auxiliary_diffusion_feature_weight: float = 1.0,
        normalize_advantage_per_mini_batch: bool = False,
        normalize_rewards: bool = False,
        reward_norm_use_ema: bool = True,
        reward_norm_ema_alpha: float = 0.01,
        reward_norm_gamma: float | None = None,
        reward_norm_eps: float = 1.0e-8,
        reward_norm_clip: float | None = None,
        bounded_shaped_reward_floor: float | None = None,
        bounded_shaped_reward_smoothing: float = 0.0,
        soft_box_reward_budget: float = 0.0,
        bounded_shaped_reward_floor_source: str = "disabled",
        environment_reward_lower_bound: float | None = None,
        environment_reward_upper_bound: float | None = None,
        schedule: str = "adaptive",
        desired_kl: float | None = 0.01,
        consecutive_kl_direction: str = "forward",
        reverse_kl: bool | None = None,
        diffusion_timestep_sampling: str = "full",
        num_sampled_diffusion_steps: int | None = None,
        timestep_loss_second_moment_decay: float = 0.95,
        timestep_uniform_mix: float = 0.1,
        timestep_sampling_epsilon: float = 1.0e-8,
        fresh_transition_updates: bool = False,
        rnd_cfg: dict | None = None,
        symmetry_cfg: dict | None = None,
        multi_gpu_cfg: dict | None = None,
        device: str = "cpu",
        **_: Any,
    ) -> None:
        if not isinstance(policy, DiffusionPolicy):
            raise TypeError(f"Expected DiffusionPolicy, got {type(policy).__name__}.")
        if not isinstance(storage, DiffusionRolloutStorage):
            raise TypeError(f"Expected DiffusionRolloutStorage, got {type(storage).__name__}.")
        if policy.diffusion_steps != storage.num_diffusion_steps:
            raise ValueError(
                f"Policy/storage diffusion-step mismatch: {policy.diffusion_steps} != {storage.num_diffusion_steps}."
            )
        if fresh_transition_updates:
            raise ValueError("Fresh transition queries are not supported for diffusion chains.")
        if rnd_cfg is not None:
            raise ValueError("RND is not yet supported by diffusion-augmented algorithms.")
        if symmetry_cfg is not None:
            use_symmetry = symmetry_cfg.get("use_data_augmentation", False) or symmetry_cfg.get(
                "use_mirror_loss", False
            )
            if use_symmetry:
                raise ValueError("Symmetry augmentation is not supported for serialized diffusion chains.")
        if critic_auxiliary_loss_coef < 0.0:
            raise ValueError("critic_auxiliary_loss_coef must be non-negative.")
        if not 0.0 <= critic_auxiliary_alpha <= 1.0:
            raise ValueError("critic_auxiliary_alpha must be in [0, 1].")
        auxiliary_weights = {
            "critic_auxiliary_reward_weight": critic_auxiliary_reward_weight,
            "critic_auxiliary_feature_weight": critic_auxiliary_feature_weight,
            "critic_auxiliary_diffusion_feature_weight": (critic_auxiliary_diffusion_feature_weight),
        }
        if any(float(value) < 0.0 for value in auxiliary_weights.values()):
            raise ValueError(f"Critic auxiliary weights must be non-negative: {auxiliary_weights}.")

        self.device = torch.device(device)
        self.policy = policy.to(self.device)
        if not isinstance(use_fused_adam, bool):
            raise ValueError("`use_fused_adam` must be a boolean.")
        if not isinstance(compile_train_modules, bool):
            raise ValueError("`compile_train_modules` must be a boolean.")
        self.use_fused_adam = bool(use_fused_adam and self.device.type == "cuda")
        self.compile_train_modules = bool(
            compile_train_modules and self.device.type == "cuda"
        )
        self.compile_mode = str(compile_mode)
        if self.compile_mode not in {"default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"}:
            raise ValueError(
                "`compile_mode` must be 'default', 'reduce-overhead', "
                "'max-autotune', or 'max-autotune-no-cudagraphs'."
            )
        self.storage = storage
        self.num_learning_epochs = int(num_learning_epochs)
        self.num_mini_batches = int(num_mini_batches)
        self.clip_param = float(clip_param)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.discount_mode = discount_mode
        self.scale_gae_lambda_with_action_chunk = bool(
            scale_gae_lambda_with_action_chunk
        )
        self.value_loss_coef = float(value_loss_coef)
        self.entropy_coef = float(entropy_coef)
        self.fixed_temperature = float(entropy_coef if temperature is None else temperature)
        if not torch.isfinite(torch.tensor(self.fixed_temperature)) or self.fixed_temperature < 0.0:
            raise ValueError(
                "`temperature`/`entropy_coef` must resolve to a finite "
                f"non-negative value, got {self.fixed_temperature}."
            )
        self.use_policy_temperature = bool(use_policy_temperature)
        self.include_entropy_in_returns = bool(include_entropy_in_returns)
        if not isinstance(include_action_transform_jacobian, bool):
            raise ValueError(
                "`include_action_transform_jacobian` must be a boolean."
            )
        self.include_action_transform_jacobian = (
            include_action_transform_jacobian
        )
        self.policy.configure_action_transform_jacobian(
            self.include_action_transform_jacobian
        )
        estimator_aliases = {
            "disabled": "disabled",
            "none": "disabled",
            "fresh_sample": "fresh_terminal_sample",
            "fresh_terminal_sample": "fresh_terminal_sample",
            "fresh_erf_gaussian": "fresh_terminal_erf_gaussian",
            "fresh_terminal_erf_gaussian": "fresh_terminal_erf_gaussian",
        }
        requested_estimator = str(
            temperature_action_jacobian_estimator
        ).lower()
        if requested_estimator not in estimator_aliases:
            choices = ", ".join(sorted({
                "disabled",
                "fresh_terminal_sample",
                "fresh_terminal_erf_gaussian",
            }))
            raise ValueError(
                "`temperature_action_jacobian_estimator` must be one of "
                f"{choices}, got {temperature_action_jacobian_estimator!r}."
            )
        self.temperature_action_jacobian_estimator = estimator_aliases[
            requested_estimator
        ]
        if (
            self.temperature_action_jacobian_estimator != "disabled"
            and not self.include_action_transform_jacobian
        ):
            raise ValueError(
                "A temperature action-Jacobian estimator requires "
                "`include_action_transform_jacobian: true`."
            )
        if (
            self.temperature_action_jacobian_estimator
            == "fresh_terminal_erf_gaussian"
            and self.policy.final_action_transform != "erf"
        ):
            raise ValueError(
                "`fresh_terminal_erf_gaussian` requires "
                "`final_action_transform: erf`."
            )
        self.entropy_reward_mode = str(entropy_reward_mode).lower()
        if self.entropy_reward_mode not in {"masked_discounted", "undiscounted"}:
            raise ValueError(
                "`entropy_reward_mode` must be 'masked_discounted' or "
                "'undiscounted'."
            )
        self.learning_rate = float(learning_rate if actor_learning_rate is None else actor_learning_rate)
        self.critic_learning_rate = float(learning_rate if critic_learning_rate is None else critic_learning_rate)
        if temperature_learning_rate is not None and temperature_lr is not None:
            raise ValueError("Specify only one of `temperature_learning_rate` and `temperature_lr`.")
        if kl_learning_rate is not None and lagrangian_lr is not None:
            raise ValueError("Specify only one of `kl_learning_rate` and `lagrangian_lr`.")
        self.temperature_learning_rate = float(
            self.learning_rate
            if temperature_learning_rate is None and temperature_lr is None
            else temperature_learning_rate
            if temperature_learning_rate is not None
            else temperature_lr
        )
        self.clip_temperature_updates = bool(clip_temperature_updates)
        self.max_log_temperature_update = float(max_log_temperature_update)
        if (
            not torch.isfinite(torch.tensor(self.max_log_temperature_update))
            or self.max_log_temperature_update <= 0.0
        ):
            raise ValueError("`max_log_temperature_update` must be finite and positive.")
        if self.clip_temperature_updates and not self.use_policy_temperature:
            raise ValueError(
                "`clip_temperature_updates` requires `use_policy_temperature: true`."
            )
        self.kl_learning_rate = float(
            self.learning_rate
            if kl_learning_rate is None and lagrangian_lr is None
            else kl_learning_rate
            if kl_learning_rate is not None
            else lagrangian_lr
        )
        self.forward_kernel_kl_learning_rate = float(
            self.kl_learning_rate
            if forward_kernel_kl_learning_rate is None
            else forward_kernel_kl_learning_rate
        )
        learning_rates = {
            "actor": self.learning_rate,
            "critic": self.critic_learning_rate,
            "temperature": self.temperature_learning_rate,
            "kl_lagrangian": self.kl_learning_rate,
            "forward_kernel_kl_lagrangian": self.forward_kernel_kl_learning_rate,
        }
        invalid_learning_rates = {
            name: value
            for name, value in learning_rates.items()
            if not torch.isfinite(torch.tensor(value)) or value <= 0.0
        }
        if invalid_learning_rates:
            raise ValueError(f"All optimizer learning rates must be finite and positive; got {invalid_learning_rates}.")
        self.max_grad_norm = float(max_grad_norm)
        self.critic_auxiliary_loss_coef = float(critic_auxiliary_loss_coef)
        self.critic_auxiliary_alpha = float(critic_auxiliary_alpha)
        self.critic_auxiliary_reward_weight = float(critic_auxiliary_reward_weight)
        self.critic_auxiliary_feature_weight = float(critic_auxiliary_feature_weight)
        self.critic_auxiliary_diffusion_feature_weight = float(critic_auxiliary_diffusion_feature_weight)
        self.normalize_advantage_per_mini_batch = bool(normalize_advantage_per_mini_batch)
        self.bounded_shaped_reward_floor = (
            None
            if bounded_shaped_reward_floor is None
            else float(bounded_shaped_reward_floor)
        )
        self.bounded_shaped_reward_smoothing = float(
            bounded_shaped_reward_smoothing
        )
        self.soft_box_reward_budget = float(soft_box_reward_budget)
        self.bounded_shaped_reward_floor_source = str(
            bounded_shaped_reward_floor_source
        )
        self.environment_reward_lower_bound = (
            None
            if environment_reward_lower_bound is None
            else float(environment_reward_lower_bound)
        )
        self.environment_reward_upper_bound = (
            None
            if environment_reward_upper_bound is None
            else float(environment_reward_upper_bound)
        )
        if (
            self.bounded_shaped_reward_floor is not None
            and not torch.isfinite(
                torch.tensor(self.bounded_shaped_reward_floor)
            )
        ):
            raise ValueError("`bounded_shaped_reward_floor` must be finite.")
        if (
            not torch.isfinite(
                torch.tensor(self.bounded_shaped_reward_smoothing)
            )
            or self.bounded_shaped_reward_smoothing < 0.0
        ):
            raise ValueError(
                "`bounded_shaped_reward_smoothing` must be finite and "
                "non-negative."
            )
        if (
            not torch.isfinite(torch.tensor(self.soft_box_reward_budget))
            or self.soft_box_reward_budget < 0.0
        ):
            raise ValueError(
                "`soft_box_reward_budget` must be finite and non-negative."
            )
        if (
            self.bounded_shaped_reward_floor is not None
            and not self.policy.use_soft_box_action_barrier
        ):
            raise ValueError(
                "Bounded shaped-reward flooring requires the soft-box action barrier."
            )
        self.policy.configure_soft_box_q_mode(
            "learned_bounded_raw"
            if self.bounded_shaped_reward_floor is not None
            else "analytic_clipped"
        )
        self.schedule = schedule
        self.desired_kl = desired_kl
        if reverse_kl is not None:
            consecutive_kl_direction = "reverse" if reverse_kl else "forward"
        self.consecutive_kl_direction = str(consecutive_kl_direction).lower()
        if self.consecutive_kl_direction not in {"forward", "reverse"}:
            raise ValueError(
                "`consecutive_kl_direction` must be 'forward' (rollout || current) or 'reverse' (current || rollout)."
            )
        self.fresh_transition_updates = False

        self.diffusion_timestep_sampling = str(
            diffusion_timestep_sampling
        ).lower()
        if self.diffusion_timestep_sampling not in {
            "full",
            "uniform",
            "vp_likelihood",
            "loss_second_moment",
        }:
            raise ValueError(
                "`diffusion_timestep_sampling` must be 'full', "
                "'uniform', 'vp_likelihood', or 'loss_second_moment'."
            )
        if self.diffusion_timestep_sampling == "full":
            if num_sampled_diffusion_steps is not None:
                raise ValueError(
                    "`num_sampled_diffusion_steps` is valid only when "
                    "diffusion timestep importance sampling is enabled."
                )
            self.num_sampled_diffusion_steps = policy.diffusion_steps
        else:
            if (
                isinstance(num_sampled_diffusion_steps, bool)
                or num_sampled_diffusion_steps is None
                or int(num_sampled_diffusion_steps)
                != num_sampled_diffusion_steps
                or not 1
                <= int(num_sampled_diffusion_steps)
                <= policy.diffusion_steps
            ):
                raise ValueError(
                    "`num_sampled_diffusion_steps` must be an integer in "
                    f"[1, {policy.diffusion_steps}] when timestep importance "
                    "sampling is enabled."
                )
            self.num_sampled_diffusion_steps = int(
                num_sampled_diffusion_steps
            )
        self.timestep_loss_second_moment_decay = float(
            timestep_loss_second_moment_decay
        )
        self.timestep_uniform_mix = float(timestep_uniform_mix)
        self.timestep_sampling_epsilon = float(timestep_sampling_epsilon)
        if not 0.0 <= self.timestep_loss_second_moment_decay < 1.0:
            raise ValueError(
                "`timestep_loss_second_moment_decay` must be in [0, 1)."
            )
        if not 0.0 <= self.timestep_uniform_mix < 1.0:
            raise ValueError("`timestep_uniform_mix` must be in [0, 1).")
        if (
            not torch.isfinite(torch.tensor(self.timestep_sampling_epsilon))
            or self.timestep_sampling_epsilon <= 0.0
        ):
            raise ValueError(
                "`timestep_sampling_epsilon` must be finite and positive."
            )

        storage.gamma = self.gamma
        storage.gae_lambda = self.lam
        storage.discount_mode = self.discount_mode

        critic = self.policy.q_critic if self.uses_q_critic else self.policy.value_critic
        if critic is None:
            kind = "Q" if self.uses_q_critic else "value"
            raise ValueError(f"{type(self).__name__} requires a {kind} critic.")
        if not isinstance(cache_auxiliary_features, bool):
            raise ValueError("`cache_auxiliary_features` must be a boolean.")
        if (
            isinstance(auxiliary_feature_batch_size, bool)
            or not isinstance(auxiliary_feature_batch_size, int)
            or auxiliary_feature_batch_size < 1
        ):
            raise ValueError("`auxiliary_feature_batch_size` must be a positive integer.")
        self.cache_auxiliary_features = cache_auxiliary_features
        self.auxiliary_feature_batch_size = auxiliary_feature_batch_size
        self._auxiliary_feature_targets: torch.Tensor | None = None
        inferred = "hl_gauss" if critic.output_type == "hl_gauss" else "mse"
        self.critic_loss_type = inferred if critic_loss_type is None else critic_loss_type
        if self.critic_loss_type not in {"hl_gauss", "mse", "clipped_mse"}:
            raise ValueError("critic_loss_type must be one of 'hl_gauss', 'mse', or 'clipped_mse'.")
        if self.critic_loss_type == "hl_gauss" and critic.output_type != "hl_gauss":
            raise ValueError("HL-Gauss loss requires an HL-Gauss critic head.")
        if self.critic_loss_type != "hl_gauss" and critic.output_type == "hl_gauss":
            raise ValueError("Scalar MSE losses require a scalar critic head.")
        validate_critic_reward_normalization(
            self.critic_loss_type,
            bool(normalize_rewards),
        )
        if normalize_rewards:
            raise ValueError(
                "Diffusion-augmented algorithms do not currently support "
                "`normalize_rewards: true`. Dynamically changing reward "
                "units requires PopArt-style rescaling of the live critic, "
                "its optimizer state, Q-gradient guidance, and temperature; "
                "rescaling only stored rollout values is inconsistent."
            )
        if self.critic_auxiliary_loss_coef > 0.0 and not getattr(critic, "auxiliary_heads", False):
            raise ValueError(
                "`critic_auxiliary_loss_coef` is positive, but the selected "
                "critic was constructed without auxiliary heads. Set "
                "`critic_auxiliary_heads: true` on the policy or set the "
                "auxiliary coefficient to zero."
            )

        critic_params = self.policy.critic_parameters()
        self.optimizer = optim.Adam(
            [
                {
                    "params": list(self.policy.diffusion.parameters()),
                    "lr": self.learning_rate,
                    "name": "actor",
                },
                {
                    "params": [self.policy.log_alpha_temp],
                    "lr": self.temperature_learning_rate,
                    "name": "temperature",
                },
                {
                    "params": [self.policy.log_alpha_kl],
                    "lr": self.kl_learning_rate,
                    "name": "kl_lagrangian",
                },
                {
                    "params": [self.policy.log_alpha_forward_kernel_kl],
                    "lr": self.forward_kernel_kl_learning_rate,
                    "name": "forward_kernel_kl_lagrangian",
                },
                {"params": critic_params, "lr": self.critic_learning_rate, "name": "critic"},
            ],
            fused=self.use_fused_adam,
        )

        self.rollout_policy = _frozen(copy.deepcopy(self.policy).to(self.device))
        self.old_policy = self.rollout_policy
        if self.compile_train_modules:
            self._compile_tensor_modules()

        self.is_multi_gpu = multi_gpu_cfg is not None
        if multi_gpu_cfg is None:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1
        else:
            self.gpu_global_rank = int(multi_gpu_cfg["global_rank"])
            self.gpu_world_size = int(multi_gpu_cfg["world_size"])

        self.reward_normalizer = None
        self.reward_norm_clip = None if reward_norm_clip is None else float(reward_norm_clip)
        if normalize_rewards:
            self.reward_normalizer = DiscountedRewardStdNormalizer(
                num_envs=storage.num_envs,
                gamma=self.gamma if reward_norm_gamma is None else reward_norm_gamma,
                eps=reward_norm_eps,
                use_ema=reward_norm_use_ema,
                ema_alpha=reward_norm_ema_alpha,
                clip=reward_norm_clip,
                device=str(self.device),
            )

        self.rnd = None
        self.rnd_optimizer = None
        self.symmetry = None
        self.intrinsic_rewards = None
        self._pending: _PendingChain | None = None
        self._prior_cache: torch.Tensor | None = None
        self._snapshots_ready = False
        # Keep this as a Python scalar. ``OnPolicyRunner`` calls
        # ``compute_returns`` under ``torch.inference_mode()``, and retaining a
        # tensor created there makes later learnable-temperature objectives
        # fail when autograd tries to save that inference tensor for backward.
        self._last_reward_scale = 1.0 if self.reward_normalizer is None else 1.0 + float(self.reward_normalizer.eps)
        self._last_critic_unit_conversion = 1.0
        self.policy.set_soft_box_reward_scale(self._last_reward_scale)
        self.rollout_policy.set_soft_box_reward_scale(self._last_reward_scale)
        uniform_timestep_probability = torch.full(
            (self.policy.diffusion_steps,),
            1.0 / float(self.policy.diffusion_steps),
            device=self.device,
        )
        self._timestep_sampling_probabilities = (
            uniform_timestep_probability.clone()
        )
        self._timestep_loss_second_moment = torch.zeros_like(
            uniform_timestep_probability
        )
        self._timestep_moment_updates = 0
        self._full_advantage_mean = 0.0
        self._full_advantage_scale = 1.0
        self._auxiliary_target_fractions: dict[str, float] = {}

    # ---------------------------------------------------------------------
    # Rollout collection
    # ---------------------------------------------------------------------

    def _collection_prior(self, obs: TensorDict) -> torch.Tensor:
        actor_state = self.policy.get_actor_state(obs)
        if self._prior_cache is not None and self._prior_cache.shape == (
            actor_state.shape[0],
            self.policy.num_actions,
        ):
            prior = self._prior_cache
            self._prior_cache = None
            return prior
        self._prior_cache = None
        return self.policy.sample_prior(actor_state)

    def _critic_at_transition(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.policy.value_critic is not None:
            value = self.policy.value(augmented).detach()
        else:
            value = torch.zeros((*next_latent.shape[:-1], 1), device=next_latent.device)
        if self.policy.q_critic is not None:
            q_value = self.policy.q_value(augmented, next_latent).detach()
        else:
            q_value = torch.zeros_like(value)
        return value, q_value

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self._pending is not None:
            raise RuntimeError("act() was called twice without process_env_step().")
        with torch.no_grad():
            # Update the state normalizer once before drawing the prior.
            # This avoids counting one physical
            # observation K times merely because its DA-MDP chain has K rows.
            self.policy.update_state_normalization(obs)
            latent = self._collection_prior(obs)
            latents = [latent]
            transitions: list[PolicyDiffusionTransition] = []
            values: list[torch.Tensor] = []
            q_values: list[torch.Tensor] = []
            state_observation = None
            for step in range(self.policy.diffusion_steps):
                self.policy.update_latent_normalization(latent)
                augmented = self.policy.build_augmented(
                    obs,
                    latent,
                    step,
                    update_normalization=False,
                    state_observation=state_observation,
                )
                state_observation = augmented
                transition = self.policy.sample_step(augmented)
                value, q_value = self._critic_at_transition(augmented, transition.next_latent)
                transitions.append(transition)
                values.append(value)
                q_values.append(q_value)
                latent = transition.next_latent
                latents.append(latent)
            chain = DiffusionChain(
                transitions=tuple(transitions),
                latents=torch.stack(latents),
                action=self.policy.transform_final_action(latent),
            )
            self.policy.last_chain = chain
            self._pending = _PendingChain(chain, tuple(values), tuple(q_values))
            return chain.action

    def _bootstrap_observations(
        self,
        obs: TensorDict,
        time_outs: torch.Tensor,
        extras: Mapping[str, Any],
    ) -> TensorDict:
        if not torch.any(time_outs):
            return obs
        terminal_obs = terminal_observations(time_outs, dict(extras), str(self.device))
        bootstrap_obs = obs.clone()
        mask = time_outs.view(-1)
        # TensorDict iteration yields batch rows rather than field names.
        for key in bootstrap_obs.keys():  # ruff: ignore[in-dict-keys]
            bootstrap_obs[key][mask] = terminal_obs[key][mask]
        return bootstrap_obs

    def _next_bootstraps(
        self,
        bootstrap_obs: TensorDict,
        next_prior: torch.Tensor,
        *,
        auxiliary_successor_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        augmented = self.policy.build_augmented(
            bootstrap_obs,
            next_prior,
            0,
            update_normalization=False,
        )
        next_action = None
        with torch.no_grad():
            value = (
                self.policy.value(augmented)
                if self.policy.value_critic is not None
                else torch.zeros((next_prior.shape[0], 1), device=self.device)
            )
            if self.policy.q_critic is not None:
                next_transition = self.policy.sample_step(augmented)
                next_action = next_transition.next_latent
                q_value = self.policy.q_value(augmented, next_transition.next_latent)
                successor_log_ratio = self.effective_log_ratio(
                    next_transition
                )
            else:
                q_value = torch.zeros_like(value)
                successor_log_ratio = torch.zeros_like(value)
        if auxiliary_successor_mask is not None:
            self.storage.add_auxiliary_successor(
                self.storage.step + self.policy.diffusion_steps - 1,
                augmented.as_dict(),
                auxiliary_successor_mask,
                next_action,
            )
        return (
            value.detach(),
            q_value.detach(),
            successor_log_ratio.detach(),
        )

    def soft_reward_temperature(self) -> torch.Tensor:
        if self.use_policy_temperature:
            return self.policy.alpha_temp.detach()
        return torch.full((), self.fixed_temperature, device=self.device)

    def terminal_action_log_det(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: torch.Tensor,
    ) -> torch.Tensor:
        """Return the enabled terminal transform Jacobian as a column."""
        return self.policy.terminal_action_log_abs_det_jacobian(
            augmented,
            next_latent,
        )

    def effective_log_ratio(
        self,
        transition: PolicyDiffusionTransition,
    ) -> torch.Tensor:
        """Return ``log q - log p - terminal_log_det`` as a column."""
        log_ratio = transition.log_ratio
        if log_ratio.shape[-1:] != (1,):
            log_ratio = log_ratio.unsqueeze(-1)
        return log_ratio - self.terminal_action_log_det(
            transition.augmented,
            transition.next_latent,
        )

    def shaped_environment_reward(
        self,
        environment_reward: torch.Tensor,
        soft_box_penalty: torch.Tensor,
    ) -> torch.Tensor:
        """Combine task and box rewards before adding any entropy reward."""
        shaped = environment_reward - soft_box_penalty
        if self.bounded_shaped_reward_floor is None:
            return shaped
        floor = shaped.new_full((), self.bounded_shaped_reward_floor)
        smoothing = self.bounded_shaped_reward_smoothing
        if smoothing <= 0.0:
            return shaped.clamp_min(floor)
        epsilon = shaped.new_full((), smoothing)
        return floor + epsilon * functional.softplus(
            (shaped - floor) / epsilon
        )

    def value_scale_temperature(self, *, detach: bool = True) -> torch.Tensor:
        """Temperature in the same units as a normalized value/Q critic.

        Rollout soft rewards are formed in raw reward units and then divided by
        ``_last_reward_scale`` for critic regression. Q-based actor objectives
        must divide their temperature by the same frozen scale.
        """
        if self.use_policy_temperature:
            temperature = self.policy.alpha_temp.detach() if detach else self.policy.alpha_temp
        else:
            temperature = torch.full((), self.fixed_temperature, device=self.device)
        return temperature / self._last_reward_scale

    def process_env_step(
        self,
        obs: TensorDict,
        rewards: torch.Tensor,
        dones: torch.Tensor,
        extras: Mapping[str, Any],
    ) -> None:
        if self._pending is None:
            raise RuntimeError("process_env_step() requires a preceding act().")
        pending = self._pending
        self._pending = None

        dones = dones.to(self.device).bool().view(-1)
        bootstrap_boundaries = bootstrap_boundary_mask(dones, extras)
        terminations = dones & ~bootstrap_boundaries
        rewards, environment_steps = self._macro_environment_reward(
            rewards,
            extras,
        )

        bootstrap_obs = self._bootstrap_observations(
            obs,
            bootstrap_boundaries,
            extras,
        )
        # Sample the bootstrap action from the observation it is paired with.
        # In particular, timeout and configured success-bootstrap rows use the
        # terminal observation rather than the post-reset observation returned
        # by the vector environment.
        next_prior = self.policy.sample_prior(
            self.policy.get_actor_state(bootstrap_obs)
        ).detach()
        # Reusing this draw at the next real rollout is valid only when the
        # prior distribution is state independent. A state-dependent prior is
        # redrawn after act() updates and freezes the next state's normalizer.
        self._prior_cache = (
            next_prior
        )
        bootstrap_kwargs = {}
        if self.critic_auxiliary_loss_coef > 0.0:
            rollout_tail = self.storage.step + self.policy.diffusion_steps == self.storage.num_augmented_steps
            bootstrap_kwargs["auxiliary_successor_mask"] = ~terminations & (bootstrap_boundaries | rollout_tail)
        (
            final_value_bootstrap,
            final_q_bootstrap,
            final_successor_log_ratio,
        ) = self._next_bootstraps(
            bootstrap_obs,
            next_prior,
            **bootstrap_kwargs,
        )

        rows: list[DiffusionTransition] = []
        temperature = self.soft_reward_temperature()
        base_step = self.storage.step // self.storage.num_diffusion_steps
        chain_return_rewards: list[torch.Tensor] = []
        for step, transition in enumerate(pending.chain.transitions):
            final = step == self.policy.diffusion_steps - 1
            row_done = dones if final else torch.zeros_like(dones)
            row_bootstrap_boundary = (
                bootstrap_boundaries
                if final
                else torch.zeros_like(bootstrap_boundaries)
            )
            row_termination = terminations if final else torch.zeros_like(terminations)
            row_reward = rewards if final else torch.zeros_like(rewards)
            soft_box_penalty = self.policy.soft_box_terminal_penalty(
                transition.augmented,
                transition.next_latent,
            ).detach().view(-1)

            final_tensor = torch.full_like(dones, final)
            gammas, lambdas = self.storage_discount_factors(
                final_tensor,
                environment_steps=environment_steps,
            )
            if self.uses_q_critic:
                # A soft Q excludes the entropy cost of its own action.  Its
                # Bellman target instead uses
                #
                #   r_i + gamma_i * (Q_{i+1} - tau * ell_{i+1}).
                #
                # Pair the final-row correction with the same sampled
                # successor action used by ``final_q_bootstrap``.  Within a
                # diffusion chain the next stored transition is the
                # successor.  True terminations have no successor soft value.
                if final:
                    entropy_log_ratio = final_successor_log_ratio.view(-1)
                else:
                    entropy_log_ratio = (
                        self.effective_log_ratio(
                            pending.chain.transitions[step + 1]
                        )
                        .detach()
                        .view(-1)
                    )
                entropy_weight = (
                    (~row_termination).to(row_reward.dtype)
                    * gammas.view(-1)
                )
            elif self.entropy_reward_mode == "undiscounted":
                # DA-PPO reconstructs a current-action soft advantage, so its
                # path cost remains attached to the current augmented row.
                entropy_log_ratio = self.effective_log_ratio(
                    transition
                ).detach().view(-1)
                entropy_weight = torch.ones_like(row_reward)
            else:
                entropy_log_ratio = self.effective_log_ratio(
                    transition
                ).detach().view(-1)
                entropy_weight = (~row_termination).to(row_reward.dtype) * gammas.view(-1)
            shaped_environment_reward = self.shaped_environment_reward(
                row_reward,
                soft_box_penalty,
            )
            soft_reward = (
                shaped_environment_reward
                - entropy_weight
                * temperature
                * entropy_log_ratio
            )
            chain_return_rewards.append(
                soft_reward
                if self.include_entropy_in_returns
                else shaped_environment_reward
            )

            value_bootstrap = final_value_bootstrap if final else pending.values[step + 1]
            q_bootstrap = final_q_bootstrap if final else pending.q_values[step + 1]
            serialized = transition.augmented.as_dict()
            rows.append(
                DiffusionTransition(
                    actor_observations=serialized,
                    critic_observations=serialized,
                    raw_latent=transition.augmented.latent,
                    action=transition.next_latent,
                    old_q_log_prob=transition.q_log_prob,
                    old_p_log_prob=transition.p_log_prob,
                    old_q_mean=transition.q_loc,
                    old_q_std=transition.q_scale,
                    old_p_mean=transition.p_loc,
                    old_p_std=transition.p_scale,
                    raw_env_reward=row_reward,
                    soft_box_penalty=soft_box_penalty,
                    old_soft_reward=soft_reward,
                    gamma=gammas,
                    gae_lambda=lambdas,
                    diffusion_step=step,
                    base_step_index=base_step,
                    value=pending.values[step],
                    bootstrap_value=value_bootstrap,
                    done=row_done,
                    truncation=row_bootstrap_boundary,
                    termination=row_termination,
                    final_env_step=final,
                    q_value=pending.q_values[step],
                    q_bootstrap_value=q_bootstrap,
                )
            )
        self.storage.add_base_transition(rows)

        if self.reward_normalizer is not None:
            # Update the base-time scale with whichever return reward the
            # algorithm trains its critic on. Scaling is applied once in
            # compute_returns().
            chain_reward = torch.stack(chain_return_rewards).sum(dim=0)
            self.reward_normalizer(chain_reward, dones)
        self.policy.reset(dones)

    def _macro_environment_reward(
        self,
        rewards: torch.Tensor,
        extras: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a discounted chunk reward and its real-step duration.

        A regular environment transition is a one-element chunk. The action
        chunking wrapper additionally supplies every substep reward and an
        active mask that stops at the first episode boundary for each vector
        slot. This keeps the learned macro transition in real environment
        time without assigning post-reset rewards to the preceding chunk.
        """
        rewards = rewards.to(self.device, dtype=torch.float32).view(-1)
        chunk_rewards = extras.get("action_chunk_rewards")
        chunk_active = extras.get("action_chunk_active")
        if chunk_rewards is None and chunk_active is None:
            return rewards, torch.ones_like(rewards, dtype=torch.long)
        if chunk_rewards is None or chunk_active is None:
            raise ValueError(
                "Action-chunk extras must contain both `action_chunk_rewards` "
                "and `action_chunk_active`."
            )

        chunk_rewards = torch.as_tensor(
            chunk_rewards,
            device=self.device,
            dtype=rewards.dtype,
        )
        chunk_active = torch.as_tensor(
            chunk_active,
            device=self.device,
            dtype=torch.bool,
        )
        if chunk_rewards.ndim != 2 or tuple(chunk_rewards.shape) != tuple(chunk_active.shape):
            raise ValueError(
                "Action-chunk rewards and active masks must have the same "
                f"(chunk_size, num_envs) shape, got {tuple(chunk_rewards.shape)} "
                f"and {tuple(chunk_active.shape)}."
            )
        if chunk_rewards.shape[1] != rewards.numel():
            raise ValueError(
                "Action-chunk environment dimension does not match rewards: "
                f"{chunk_rewards.shape[1]} != {rewards.numel()}."
            )
        environment_steps = chunk_active.sum(dim=0)
        if torch.any(environment_steps < 1):
            raise ValueError("Every action chunk must execute at least one real environment step.")

        exponents = torch.arange(
            chunk_rewards.shape[0],
            device=self.device,
            dtype=rewards.dtype,
        ).unsqueeze(-1)
        discounts = torch.full(
            (),
            self.gamma,
            device=self.device,
            dtype=rewards.dtype,
        ).pow(exponents)
        macro_rewards = (
            chunk_rewards
            * chunk_active.to(dtype=rewards.dtype)
            * discounts
        ).sum(dim=0)
        return macro_rewards, environment_steps

    def storage_discount_factors(
        self,
        final_env_step: torch.Tensor,
        *,
        environment_steps: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from rsl_rl.storage.diffusion_rollout_storage import diffusion_discount_factors

        gammas, lambdas = diffusion_discount_factors(
            final_env_step,
            self.gamma,
            self.lam,
            self.policy.diffusion_steps,
            self.discount_mode,
        )
        if environment_steps is None:
            return gammas, lambdas

        environment_steps = torch.as_tensor(
            environment_steps,
            device=final_env_step.device,
            dtype=gammas.dtype,
        ).reshape(final_env_step.shape)
        if torch.any(environment_steps < 1):
            raise ValueError("environment_steps must be positive.")
        macro_gamma = torch.full(
            (),
            self.gamma,
            device=final_env_step.device,
            dtype=gammas.dtype,
        ).pow(environment_steps)
        if self.discount_mode == "environment_time":
            gammas = torch.where(
                final_env_step.bool(),
                macro_gamma,
                torch.ones_like(macro_gamma),
            )
        elif self.discount_mode == "released":
            gammas = macro_gamma
        elif self.discount_mode == "paper":
            gammas = macro_gamma.pow(1.0 / self.policy.diffusion_steps)
        else:
            raise ValueError(f"Unknown diffusion discount mode {self.discount_mode!r}.")
        if self.scale_gae_lambda_with_action_chunk:
            # Preserve the trace horizon in real environment time. For the
            # environment_time/released conventions this gives lambda**m on
            # every diffusion row; paper mode gives lambda**(m / K).
            lambdas = lambdas.pow(environment_steps)
        return gammas, lambdas

    # ---------------------------------------------------------------------
    # Returns and frozen policy snapshots
    # ---------------------------------------------------------------------

    def _advance_policy_snapshots(self) -> None:
        self._auxiliary_feature_targets = None
        self.rollout_policy.load_state_dict(self.policy.state_dict())
        _frozen(self.rollout_policy)
        self._prepare_auxiliary_successors()
        if self.cache_auxiliary_features and self.critic_auxiliary_loss_coef > 0.0:
            self._prepare_auxiliary_feature_targets()
        self._snapshots_ready = True

    @torch.no_grad()
    def _prepare_auxiliary_feature_targets(self) -> None:
        """Encode each frozen successor once, then gather targets in minibatches.

        The cache is indexed by the source rollout row. Boundary entries use
        the retained pre-reset successor, true terminations use zero, and
        ordinary rows use the next stored augmented observation. Chunking
        bounds temporary activations independently of the rollout size.
        """
        storage = self.storage
        observations = self._flatten_storage_tree(storage.actor_observations)
        steps = storage.step
        num_rows = steps * storage.num_envs

        def slice_tree(tree: Any, start: int, end: int) -> Any:
            if isinstance(tree, torch.Tensor):
                return tree[start:end]
            return {key: slice_tree(value, start, end) for key, value in tree.items()}

        # The first N states have no predecessor inside this rollout. Shift
        # the encoded states directly into their predecessor slots, avoiding
        # a second full-size feature tensor.
        for start in range(storage.num_envs, num_rows, self.auxiliary_feature_batch_size):
            end = min(start + self.auxiliary_feature_batch_size, num_rows)
            augmented = DiffusionAugmentedObservation.from_dict(slice_tree(observations, start, end))
            if self.uses_q_critic:
                actions = storage.actions[:steps].flatten(0, 1)[start:end]
                features = self.rollout_policy.q_features(augmented, actions)
            else:
                features = self.rollout_policy.value_features(augmented)
            if self._auxiliary_feature_targets is None:
                self._auxiliary_feature_targets = features.new_zeros((num_rows, features.shape[-1]))
            self._auxiliary_feature_targets[start - storage.num_envs : end - storage.num_envs].copy_(features)

        # K=1 with a single physical step has no stored successor to encode.
        if self._auxiliary_feature_targets is None:
            critic = self.rollout_policy.q_critic if self.uses_q_critic else self.rollout_policy.value_critic
            reference = storage.values
            self._auxiliary_feature_targets = reference.new_zeros((num_rows, critic.backbone.feature_dim))
        targets = self._auxiliary_feature_targets.view(steps, storage.num_envs, -1)
        step_indices = torch.arange(steps, device=self.device).view(-1, 1).expand(-1, storage.num_envs)
        env_indices = torch.arange(storage.num_envs, device=self.device).expand_as(step_indices)
        stored, retained = self._auxiliary_successor_masks(step_indices, env_indices)
        # masked_fill also removes NaNs from invalid successor states.
        targets.masked_fill_(~stored.unsqueeze(-1), 0.0)
        retained_features = storage.auxiliary_successor_features
        if retained_features is not None:
            selected = retained.nonzero(as_tuple=True)
            indices = storage.auxiliary_successor_indices[selected]
            targets[selected] = retained_features[indices]

    @torch.no_grad()
    def _prepare_auxiliary_successors(self) -> None:
        """Encode retained successors once with the newly frozen rollout critic."""
        targets = []
        for successor in self.storage.auxiliary_successors:
            augmented = DiffusionAugmentedObservation.from_dict(
                _as_plain_mapping(self._tree_to_mapping(successor.observations))
            )
            if self.uses_q_critic:
                if successor.actions is None:
                    raise RuntimeError("Q auxiliary successors require their sampled bootstrap actions.")
                features = self.rollout_policy.q_features(augmented, successor.actions)
            else:
                features = self.rollout_policy.value_features(augmented)
            targets.append(features.detach())
        self.storage.auxiliary_successor_features = torch.cat(targets) if targets else None

    def sync_rollout_policy_to_current(self) -> None:
        state = self.policy.state_dict()
        self.rollout_policy.load_state_dict(state)
        _frozen(self.rollout_policy)
        self._snapshots_ready = False
        self._auxiliary_feature_targets = None

    def policy_snapshot_state_dict(self) -> dict[str, Any]:
        """Return the frozen rollout policy required by DA-MDP updates.

        The rollout snapshot can lag the trainable policy by one update.
        Saving only the trainable policy would therefore change the first
        post-resume consecutive-policy target.
        """
        return {
            "rollout_policy": self.rollout_policy.state_dict(),
            "snapshots_ready": self._snapshots_ready,
            "timestep_sampling_probabilities": (
                self._timestep_sampling_probabilities.detach().cpu()
            ),
            "timestep_loss_second_moment": (
                self._timestep_loss_second_moment.detach().cpu()
            ),
            "timestep_moment_updates": self._timestep_moment_updates,
        }

    def training_state_dict(self) -> dict[str, Any]:
        """Non-module state needed when the simulator continues, not resets."""
        from rsl_rl.utils.checkpoint_state import copy_state
        if self.storage.step != 0:
            raise RuntimeError("Runtime checkpoints require a completed rollout/update.")
        return copy_state({"prior_cache": self._prior_cache,
                           "learning_rate": self.learning_rate,
                           "last_reward_scale": self._last_reward_scale,
                           "last_critic_unit_conversion": self._last_critic_unit_conversion})

    def load_training_state_dict(self, state: dict[str, Any]) -> None:
        from rsl_rl.utils.checkpoint_state import copy_state
        self._prior_cache = copy_state(state["prior_cache"], self.device)
        self.learning_rate = float(state["learning_rate"])
        self._last_reward_scale = float(state["last_reward_scale"])
        self._last_critic_unit_conversion = float(state["last_critic_unit_conversion"])

    def load_policy_snapshot_state_dict(
        self,
        state_dict: Mapping[str, Any] | None,
    ) -> None:
        """Restore frozen policy history, with old-checkpoint compatibility."""
        self._auxiliary_feature_targets = None
        if state_dict is None:
            self.sync_rollout_policy_to_current()
            return
        self.rollout_policy.load_state_dict(state_dict["rollout_policy"])
        _frozen(self.rollout_policy)
        self._snapshots_ready = bool(state_dict.get("snapshots_ready", False))
        if "timestep_sampling_probabilities" in state_dict:
            self._timestep_sampling_probabilities.copy_(
                state_dict["timestep_sampling_probabilities"].to(self.device)
            )
        if "timestep_loss_second_moment" in state_dict:
            self._timestep_loss_second_moment.copy_(
                state_dict["timestep_loss_second_moment"].to(self.device)
            )
        self._timestep_moment_updates = int(
            state_dict.get("timestep_moment_updates", 0)
        )

    @property
    def uses_timestep_importance_sampling(self) -> bool:
        return self.diffusion_timestep_sampling != "full"

    def _mix_timestep_proposal(self, scores: torch.Tensor) -> torch.Tensor:
        scores = scores.detach().to(device=self.device, dtype=torch.float32)
        scores = scores.clamp_min(self.timestep_sampling_epsilon)
        proposal = scores / scores.sum()
        uniform = torch.full_like(
            proposal,
            1.0 / float(self.policy.diffusion_steps),
        )
        proposal = (
            (1.0 - self.timestep_uniform_mix) * proposal
            + self.timestep_uniform_mix * uniform
        )
        return proposal / proposal.sum()

    def _vp_likelihood_timestep_proposal(self) -> torch.Tensor:
        """Frozen analytic likelihood-weighting proposal in storage order."""
        kernel = self.policy.diffusion
        if kernel.sde_formulation == "paper_vp":
            # Paper indices are 1,...,K from data to noise, whereas stored
            # reverse-chain rows run K,...,1.
            delta = kernel.vp_delta.detach()[1 : self.policy.diffusion_steps + 1]
            cumulative = delta.cumsum(dim=0)
            scores = delta / (-torch.expm1(-cumulative)).clamp_min(
                self.timestep_sampling_epsilon
            )
            scores = scores.flip(0)
        else:
            # The Langevin forward kernel has variance
            # sigma_0^2(1-exp(-2 tau/sigma_0^2)); g_i^2=2 eta_i.
            eta = kernel.eta.detach()[: self.policy.diffusion_steps]
            variance_scale = kernel.prior_scale.detach().square().unsqueeze(0)
            remaining_time = eta.flip(0).cumsum(dim=0).flip(0)
            denominator = variance_scale * (
                -torch.expm1(-2.0 * remaining_time / variance_scale)
            )
            scores = 2.0 * eta / denominator.clamp_min(
                self.timestep_sampling_epsilon
            )
        return self._mix_timestep_proposal(scores.mean(dim=-1))

    def _rollout_timestep_loss_proxy(self) -> torch.Tensor:
        active = slice(0, self.storage.step)
        if self.uses_q_critic:
            log_ratio = (
                self.storage.old_q_log_probs[active]
                - self.storage.old_p_log_probs[active]
            )
            proxy = (
                self.value_scale_temperature() * log_ratio
                - self.storage.q_values[active]
            )
        else:
            proxy = self.storage.raw_actor_advantages[active]
        return self.storage.chain_view(proxy).detach()

    def _loss_second_moment_timestep_proposal(self) -> torch.Tensor:
        proxy = self._rollout_timestep_loss_proxy()
        # [base, K, env, 1] -> one second moment per diffusion step.
        reduce_dimensions = tuple(
            dimension for dimension in range(proxy.ndim) if dimension != 1
        )
        moment = proxy.square().mean(dim=reduce_dimensions)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(
                moment,
                op=torch.distributed.ReduceOp.SUM,
            )
            moment /= self.gpu_world_size
        if self._timestep_moment_updates == 0:
            self._timestep_loss_second_moment.copy_(moment)
        else:
            decay = self.timestep_loss_second_moment_decay
            self._timestep_loss_second_moment.mul_(decay).add_(
                moment,
                alpha=1.0 - decay,
            )
        self._timestep_moment_updates += 1
        return self._mix_timestep_proposal(
            self._timestep_loss_second_moment.clamp_min(0.0).sqrt()
        )

    def _prepare_timestep_sampling(self) -> None:
        advantages = self.storage.raw_actor_advantages[: self.storage.step]
        advantage_sum = advantages.sum()
        advantage_square_sum = advantages.square().sum()
        advantage_count = advantages.new_full((), float(advantages.numel()))
        if self.is_multi_gpu:
            for statistic in (
                advantage_sum,
                advantage_square_sum,
                advantage_count,
            ):
                torch.distributed.all_reduce(
                    statistic,
                    op=torch.distributed.ReduceOp.SUM,
                )
        advantage_mean = advantage_sum / advantage_count
        advantage_variance = (
            advantage_square_sum / advantage_count - advantage_mean.square()
        ).clamp_min(0.0)
        self._full_advantage_mean = float(advantage_mean.item())
        self._full_advantage_scale = float(
            advantage_variance.sqrt().item() + 1.0e-8
        )
        active = slice(0, self.storage.step)
        flat_steps = torch.arange(
            self.storage.step,
            device=self.device,
        ).view(-1, 1).expand(-1, self.storage.num_envs)
        environments = torch.arange(self.storage.num_envs, device=self.device).expand_as(flat_steps)
        stored_next, retained_next = self._auxiliary_successor_masks(flat_steps, environments)
        valid_next = stored_next | retained_next
        final_step = (
            self.storage.diffusion_steps[active].squeeze(-1)
            == self.policy.diffusion_steps - 1
        )
        reward_mask = final_step & self.storage.loss_mask[active].squeeze(-1).bool()
        auxiliary_counts = torch.stack([
            valid_next.sum(),
            (valid_next & final_step).sum(),
            reward_mask.sum(),
            # valid_next is boolean; preserve the row count rather than True.
            valid_next.new_full((), valid_next.numel(), dtype=torch.long),
        ]).to(dtype=torch.float32)
        if self.is_multi_gpu:
            torch.distributed.all_reduce(
                auxiliary_counts,
                op=torch.distributed.ReduceOp.SUM,
            )
        auxiliary_denominator = auxiliary_counts[3].clamp_min(1.0)
        self._auxiliary_target_fractions = {
            "diffusion": float(
                (auxiliary_counts[0] / auxiliary_denominator).item()
            ),
            "environment": float(
                (auxiliary_counts[1] / auxiliary_denominator).item()
            ),
            "reward": float(
                (auxiliary_counts[2] / auxiliary_denominator).item()
            ),
        }
        if self.diffusion_timestep_sampling in {"full", "uniform"}:
            self._timestep_sampling_probabilities.fill_(
                1.0 / float(self.policy.diffusion_steps)
            )
        elif self.diffusion_timestep_sampling == "vp_likelihood":
            self._timestep_sampling_probabilities.copy_(
                self._vp_likelihood_timestep_proposal()
            )
        else:
            self._timestep_sampling_probabilities.copy_(
                self._loss_second_moment_timestep_proposal()
            )

    def row_importance_weight(
        self,
        batch: Mapping[str, Any],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        return batch.get("importance_weight", torch.ones_like(reference)).to(
            dtype=reference.dtype
        ).detach()

    def chain_importance_weight(
        self,
        batch: Mapping[str, Any],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        return batch.get(
            "chain_sum_weight",
            torch.full_like(reference, float(self.policy.diffusion_steps)),
        ).to(dtype=reference.dtype).detach()

    def timestep_sampling_metrics(self) -> dict[str, float]:
        probabilities = self._timestep_sampling_probabilities
        entropy = -(probabilities * probabilities.log()).sum()
        effective_steps = entropy.exp()
        metrics = {
            "TimestepSampling/enabled": float(
                self.uses_timestep_importance_sampling
            ),
            "TimestepSampling/num_sampled_steps": float(
                self.num_sampled_diffusion_steps
            ),
            "TimestepSampling/probability_min": float(
                probabilities.min().item()
            ),
            "TimestepSampling/probability_max": float(
                probabilities.max().item()
            ),
            "TimestepSampling/effective_steps": float(effective_steps.item()),
        }
        metrics.update({
            f"TimestepSampling/probability_{step}": float(value.item())
            for step, value in enumerate(probabilities)
        })
        return metrics

    def compute_returns(self, obs: TensorDict) -> None:
        del obs  # Every augmented row already stores its exact bootstrap value.
        if not self.storage.is_full:
            raise RuntimeError("compute_returns() requires a complete diffusion rollout.")
        self._advance_policy_snapshots()

        new_scale = (
            float((self.reward_normalizer.std.detach() + float(self.reward_normalizer.eps)).item())
            if self.reward_normalizer is not None
            else 1.0
        )
        old_scale = self._last_reward_scale
        critic_unit_conversion = old_scale / new_scale
        self._last_critic_unit_conversion = critic_unit_conversion
        active = slice(0, self.storage.step)
        # Values were predicted throughout collection in the critic units from
        # the preceding update. Convert them to the newly frozen reward scale
        # before mixing them with r/new_scale in GAE or TD(lambda).
        for values in (
            self.storage.values,
            self.storage.bootstrap_values,
            self.storage.q_values,
            self.storage.q_bootstrap_values,
        ):
            values[active].mul_(critic_unit_conversion)
        self._last_reward_scale = new_scale
        self.policy.set_soft_box_reward_scale(new_scale)
        self.rollout_policy.set_soft_box_reward_scale(new_scale)
        unscaled_return_rewards = (
            self.storage.old_soft_rewards[active]
            if self.include_entropy_in_returns
            else (
                self.shaped_environment_reward(
                    self.storage.raw_env_rewards[active],
                    self.storage.soft_box_penalties[active],
                )
            )
        )
        scaled_return_rewards = unscaled_return_rewards / new_scale
        if self.reward_norm_clip is not None:
            scaled_return_rewards = scaled_return_rewards.clamp(
                -self.reward_norm_clip,
                self.reward_norm_clip,
            )
        if self.uses_q_critic:
            self.storage.compute_q_targets(rewards=scaled_return_rewards)
            self._prepare_timestep_sampling()
            return

        advantages, targets = compute_gae_td_lambda(
            scaled_return_rewards,
            self.storage.values[active],
            self.storage.bootstrap_values[active],
            self.storage.gammas[active],
            self.storage.lambdas[active],
            self.storage.terminations[active],
            self.storage.boundaries[active],
        )
        self.storage.value_advantages[active].copy_(advantages)
        self.storage.value_targets[active].copy_(targets)
        if self.reward_normalizer is None and self.reward_norm_clip is None:
            raw_advantages = advantages
        else:
            raw_advantages, _ = compute_gae_td_lambda(
                unscaled_return_rewards,
                self.storage.values[active] * new_scale,
                self.storage.bootstrap_values[active] * new_scale,
                self.storage.gammas[active],
                self.storage.lambdas[active],
                self.storage.terminations[active],
                self.storage.boundaries[active],
            )
        self.storage.raw_actor_advantages[active].copy_(raw_advantages)
        self._prepare_timestep_sampling()

    # ---------------------------------------------------------------------
    # Minibatch policy helpers
    # ---------------------------------------------------------------------

    def augmented_from_batch(self, batch: Mapping[str, Any]) -> DiffusionAugmentedObservation:
        values = batch["actor_observations"]
        if isinstance(values, TensorDictBase):
            values = values.to_dict()
        if not isinstance(values, Mapping):
            raise TypeError("actor_observations must be a serialized augmented observation.")
        return DiffusionAugmentedObservation.from_dict(_as_plain_mapping(values))

    def terminal_augmented_from_batch(
        self,
        batch: Mapping[str, Any],
    ) -> DiffusionAugmentedObservation:
        values = batch.get("terminal_actor_observations")
        if values is None:
            raise RuntimeError(
                "The selected temperature action-Jacobian estimator requires "
                "terminal companion observations in every minibatch."
            )
        if isinstance(values, TensorDictBase):
            values = values.to_dict()
        if not isinstance(values, Mapping):
            raise TypeError(
                "terminal_actor_observations must be a serialized augmented "
                "observation."
            )
        return DiffusionAugmentedObservation.from_dict(
            _as_plain_mapping(values)
        )

    def temperature_action_log_det_estimate(
        self,
        batch: Mapping[str, Any],
        reference: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate the current terminal transform Jacobian per chain."""
        estimator = self.temperature_action_jacobian_estimator
        if estimator == "disabled":
            return torch.zeros_like(reference)
        terminal_augmented = self.terminal_augmented_from_batch(batch)
        with torch.no_grad():
            terminal_q = self.policy.reverse_distribution(
                terminal_augmented
            )
            if estimator == "fresh_terminal_sample":
                terminal_latent = terminal_q.sample()
                estimate = self.policy.action_log_abs_det_jacobian(
                    terminal_latent
                )
            else:
                estimate = self.policy.erf_action_log_abs_det_jacobian_gaussian_expectation(
                    terminal_q.loc,
                    terminal_q.scale,
                )
        return estimate.detach().to(
            device=reference.device,
            dtype=reference.dtype,
        )

    def evaluate_current_step(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation | None = None,
    ) -> DiffusionStepEvaluation:
        augmented = self.augmented_from_batch(batch) if augmented is None else augmented
        return self.policy.evaluate_step(augmented, batch["action"])

    def sample_current_step(
        self,
        batch: Mapping[str, Any],
        *,
        reparameterize: bool = True,
    ) -> PolicyDiffusionTransition:
        augmented = self.augmented_from_batch(batch)
        return self.policy.sample_step(augmented, reparameterize=reparameterize)

    def sample_rollout_step(self, batch: Mapping[str, Any]) -> PolicyDiffusionTransition:
        return self.rollout_policy.sample_step(self.augmented_from_batch(batch))

    def sample_rollout_candidates(
        self,
        batch: Mapping[str, Any],
        num_candidates: int,
    ) -> DiffusionCandidateBatch:
        augmented = self.augmented_from_batch(batch)
        batch_size = augmented.latent.shape[0]
        expanded = _expand_augmented_flat(augmented, num_candidates)
        q_distribution = self.rollout_policy.reverse_distribution(expanded)
        actions = q_distribution.sample()
        evaluation = self.rollout_policy.evaluate_step(expanded, actions)
        return DiffusionCandidateBatch(
            augmented=expanded,
            actions=actions,
            evaluation=evaluation,
            num_candidates=num_candidates,
            batch_size=batch_size,
        )

    def local_kl(
        self,
        batch: Mapping[str, Any],
        evaluation: DiffusionStepEvaluation | None = None,
    ) -> torch.Tensor:
        evaluation = self.evaluate_current_step(batch) if evaluation is None else evaluation
        if self.consecutive_kl_direction == "forward":
            return self.policy.distribution_kl_from_parameters(
                batch["old_q_mean"],
                batch["old_q_std"],
                evaluation.q_loc,
                evaluation.q_scale,
            )
        return self.policy.distribution_kl_from_parameters(
            evaluation.q_loc,
            evaluation.q_scale,
            batch["old_q_mean"],
            batch["old_q_std"],
        )

    def chain_kl_from_local(
        self,
        local_kl: torch.Tensor,
        batch: Mapping[str, Any] | None = None,
    ) -> torch.Tensor:
        """Unbiased estimate of the mean sum of local KLs per chain."""
        if batch is None:
            return local_kl.mean() * self.policy.diffusion_steps
        return (
            local_kl
            * self.chain_importance_weight(batch, local_kl)
        ).mean()

    def exact_rollout_chain_kl(self, *, create_graph: bool = False) -> torch.Tensor:
        """Evaluate mean sum_i KL(q_roll || q_current) over every stored chain."""
        if not self.storage.is_full:
            raise RuntimeError("A full rollout is required for exact chain KL.")
        values = self.storage.actor_observations
        flat_values = self._flatten_storage_tree(values)
        augmented = DiffusionAugmentedObservation.from_dict(_as_plain_mapping(flat_values))
        context = torch.enable_grad() if create_graph else torch.no_grad()
        with context:
            evaluation = self.policy.evaluate_step(
                augmented,
                self.storage.actions.flatten(0, 1),
            )
            if self.consecutive_kl_direction == "forward":
                local = self.policy.distribution_kl_from_parameters(
                    self.storage.old_q_means.flatten(0, 1),
                    self.storage.old_q_stds.flatten(0, 1),
                    evaluation.q_loc,
                    evaluation.q_scale,
                )
            else:
                local = self.policy.distribution_kl_from_parameters(
                    evaluation.q_loc,
                    evaluation.q_scale,
                    self.storage.old_q_means.flatten(0, 1),
                    self.storage.old_q_stds.flatten(0, 1),
                )
            local = local.view(
                self.storage.num_augmented_steps,
                self.storage.num_envs,
                1,
            )
            return self.storage.aggregate_chains(local, reduction="sum").mean()

    def _flatten_storage_tree(self, tree: Any) -> Any:
        if isinstance(tree, torch.Tensor):
            return tree[: self.storage.step].flatten(0, 1)
        if isinstance(tree, TensorDictBase):
            return tree[: self.storage.step].flatten(0, 1).to_dict()
        if isinstance(tree, Mapping):
            return {key: self._flatten_storage_tree(value) for key, value in tree.items()}
        raise TypeError(f"Unsupported storage tree leaf {type(tree).__name__}.")

    # ---------------------------------------------------------------------
    # Critic and generic optimization
    # ---------------------------------------------------------------------

    @contextmanager
    def actor_frozen(self) -> Iterator[None]:
        self.policy.set_actor_grad(False)
        try:
            yield
        finally:
            self.policy.set_actor_grad(True)

    @contextmanager
    def critic_frozen(self) -> Iterator[None]:
        self.policy.set_critic_grad(False)
        try:
            yield
        finally:
            self.policy.set_critic_grad(True)

    def _auxiliary_successor_masks(
        self,
        steps: torch.Tensor,
        environments: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Use stored continuations or retained bootstrap successors, never reset rows."""
        terminations = self.storage.terminations[steps, environments].squeeze(-1)
        boundaries = (
            self.storage.dones[steps, environments].squeeze(-1)
            | self.storage.truncations[steps, environments].squeeze(-1)
            | terminations
        )
        stored = (steps + 1 < self.storage.step) & ~boundaries
        indices = self.storage.auxiliary_successor_indices
        retained = torch.zeros_like(stored) if indices is None else indices[steps, environments] >= 0
        retained &= ~stored & ~terminations
        return stored, retained

    def _critic_auxiliary_loss(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: Any,
    ) -> tuple[torch.Tensor, Mapping[str, torch.Tensor | float]]:
        del augmented
        predicted_reward = getattr(evaluation, "predicted_reward", None)
        predicted_next_features = getattr(evaluation, "predicted_next_features", None)
        predicted_next_diffusion_features = getattr(
            evaluation,
            "predicted_next_diffusion_features",
            None,
        )
        if predicted_reward is None or predicted_next_features is None or predicted_next_diffusion_features is None:
            return evaluation.value.new_zeros(()), {}

        flat_step = batch["augmented_step_index"].view(-1).long()
        env_index = batch["environment_index"].view(-1).long()
        next_step = flat_step + 1
        stored_next, retained_next = self._auxiliary_successor_masks(flat_step, env_index)
        valid_next = stored_next | retained_next

        cached_targets = self._auxiliary_feature_targets
        feature_target = (
            torch.zeros_like(predicted_next_features)
            if cached_targets is None
            else cached_targets[flat_step * self.storage.num_envs + env_index]
        )
        if cached_targets is None and stored_next.any():
            selected = stored_next.nonzero(as_tuple=False).squeeze(-1)
            selected_step = next_step[selected]
            selected_env = env_index[selected]
            next_serialized = self._index_storage_tree(
                self.storage.actor_observations,
                selected_step,
                selected_env,
            )
            next_augmented = DiffusionAugmentedObservation.from_dict(
                _as_plain_mapping(self._tree_to_mapping(next_serialized))
            )
            with torch.no_grad():
                if self.uses_q_critic:
                    next_action = self.storage.actions[selected_step, selected_env]
                    next_features = self.rollout_policy.q_features(
                        next_augmented,
                        next_action,
                    )
                else:
                    next_features = self.rollout_policy.value_features(next_augmented)
            feature_target[selected] = next_features
        if cached_targets is None and retained_next.any():
            targets = self.storage.auxiliary_successor_features
            if targets is None:
                raise RuntimeError("Auxiliary successor targets must be prepared with the rollout critic snapshot.")
            indices = self.storage.auxiliary_successor_indices[flat_step[retained_next], env_index[retained_next]]
            feature_target[retained_next] = targets[indices].detach()

        dtype = evaluation.value.dtype
        immediate_mask = valid_next.to(dtype).unsqueeze(-1)
        environment_feature_mask = (
            (valid_next & (batch["diffusion_step"].view(-1).long() == self.policy.diffusion_steps - 1))
            .to(dtype)
            .unsqueeze(-1)
        )
        reward_mask = (
            (batch["diffusion_step"].view(-1).long() == self.policy.diffusion_steps - 1).to(dtype).unsqueeze(-1)
        )
        reward_mask = reward_mask * batch["loss_mask"].to(dtype)

        importance_weight = self.row_importance_weight(
            batch,
            evaluation.value,
        )

        def conditional_mean(
            per_sample: torch.Tensor,
            mask: torch.Tensor,
            target: str,
        ) -> torch.Tensor:
            if not self.uses_timestep_importance_sampling:
                return (per_sample * mask).sum() / mask.sum().clamp_min(1.0)
            target_fraction = per_sample.new_full(
                (),
                self._auxiliary_target_fractions[target]
            ).clamp_min(self.timestep_sampling_epsilon)
            return (per_sample * mask * importance_weight).mean() / target_fraction

        # Corrected DMERL auxiliary semantics:
        # - the environment-transition and reward heads train only at i=K-1;
        # - the next-diffusion head trains at every valid local successor;
        # - targets come from the frozen rollout critic, not the moving critic.
        environment_feature_loss = conditional_mean(
            0.5
            * (predicted_next_features - feature_target)
            .square()
            .mean(dim=-1, keepdim=True),
            environment_feature_mask,
            "environment",
        )
        diffusion_feature_loss = conditional_mean(
            0.5
            * (predicted_next_diffusion_features - feature_target)
            .square()
            .mean(dim=-1, keepdim=True),
            immediate_mask,
            "diffusion",
        )
        reward_target = batch["raw_env_reward"] / self._last_reward_scale
        reward_loss = conditional_mean(
            0.5 * (predicted_reward - reward_target).square(),
            reward_mask,
            "reward",
        )
        environment_loss = 0.5 * (
            self.critic_auxiliary_feature_weight * environment_feature_loss
            + self.critic_auxiliary_reward_weight * reward_loss
        )
        total = (
            self.critic_auxiliary_alpha * environment_loss
            + (1.0 - self.critic_auxiliary_alpha)
            * self.critic_auxiliary_diffusion_feature_weight
            * diffusion_feature_loss
        )
        return total, {
            "Critic/aux_environment_feature": environment_feature_loss.detach(),
            "Critic/aux_diffusion_feature": diffusion_feature_loss.detach(),
            "Critic/aux_reward": reward_loss.detach(),
            "Critic/aux_alpha": evaluation.value.new_full((), self.critic_auxiliary_alpha),
            "Critic/aux_immediate_valid_fraction": (
                immediate_mask * importance_weight
            ).mean().detach(),
            "Critic/aux_environment_feature_fraction": (
                environment_feature_mask * importance_weight
            ).mean().detach(),
            "Critic/aux_reward_fraction": (
                reward_mask * importance_weight
            ).mean().detach(),
        }

    @staticmethod
    def _tree_to_mapping(value: Any) -> Any:
        if isinstance(value, TensorDictBase):
            value = value.to_dict()
        if isinstance(value, Mapping):
            return {key: DiffusionAlgorithmBase._tree_to_mapping(child) for key, child in value.items()}
        return value

    @staticmethod
    def _index_storage_tree(
        tree: Any,
        step: torch.Tensor,
        env: torch.Tensor,
    ) -> Any:
        if isinstance(tree, torch.Tensor):
            return tree[step, env]
        if isinstance(tree, TensorDictBase):
            return tree[step, env]
        if isinstance(tree, Mapping):
            return {key: DiffusionAlgorithmBase._index_storage_tree(value, step, env) for key, value in tree.items()}
        raise TypeError(f"Unsupported storage tree leaf {type(tree).__name__}.")

    def _critic_loss(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        target = batch["q_target"] if self.uses_q_critic else batch["value_target"]
        old_value = batch["q_value"] if self.uses_q_critic else batch["value"]
        mask = batch["loss_mask"].to(dtype=target.dtype)

        if self.uses_q_critic:
            # Q_eff = Q_base(s, clip(x)) - B(x) on the terminal row. Train
            # the categorical/scalar head on Q_base by adding the known
            # analytic barrier back to both its target and rollout value.
            # This avoids asking a clipped critic input to represent multiple
            # raw latents that share the same applied environment action.
            if self.policy.uses_analytic_soft_box_q_penalty:
                terminal_penalty = self.policy.soft_box_terminal_penalty(
                    augmented,
                    batch["action"],
                    critic_units=True,
                ).detach()
                target = target + terminal_penalty
                old_value = old_value + terminal_penalty
            critic_evaluation = self.policy.q_value_with_aux_base(
                augmented,
                batch["action"],
            )
            value = critic_evaluation.value
            if self.critic_loss_type == "hl_gauss":
                logits = critic_evaluation.logits
                target_distribution = self.policy.q_critic.embed_targets(target)
                per_sample = -(target_distribution * functional.log_softmax(logits, dim=-1)).sum(dim=-1, keepdim=True)
            else:
                logits = None
                per_sample = (
                    clipped_value_loss(value, target, old_value, self.clip_param, reduction="none")
                    if self.critic_loss_type == "clipped_mse"
                    else 0.5 * (value - target).square()
                )
        else:
            critic_evaluation = self.policy.value_with_aux(augmented)
            value = critic_evaluation.value
            if self.critic_loss_type == "hl_gauss":
                target_distribution = self.policy.value_critic.embed_targets(target)
                per_sample = -(target_distribution * functional.log_softmax(critic_evaluation.logits, dim=-1)).sum(
                    dim=-1, keepdim=True
                )
            elif self.critic_loss_type == "clipped_mse":
                per_sample = clipped_value_loss(
                    value,
                    target,
                    old_value,
                    self.clip_param,
                    reduction="none",
                )
            else:
                per_sample = 0.5 * (value - target).square()

        importance_weight = self.row_importance_weight(
            batch,
            per_sample,
        )
        value_loss = (
            per_sample * mask * importance_weight
        ).sum() / mask.sum().clamp_min(1.0)
        if self.critic_auxiliary_loss_coef > 0.0:
            auxiliary_loss, auxiliary_metrics = self._critic_auxiliary_loss(
                batch,
                augmented,
                critic_evaluation,
            )
        else:
            auxiliary_loss = value_loss.new_zeros(())
            auxiliary_metrics = {}
        total = value_loss + self.critic_auxiliary_loss_coef * auxiliary_loss
        metrics: dict[str, torch.Tensor | float] = {
            "value": value_loss.detach(),
            "critic_auxiliary": auxiliary_loss.detach(),
        }
        metrics.update(auxiliary_metrics)
        return total, metrics

    def _actor_loss(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> ActorLossOutput | tuple[torch.Tensor, Mapping[str, torch.Tensor | float]] | torch.Tensor:
        raise NotImplementedError

    def _coerce_actor_output(self, result: Any) -> ActorLossOutput:
        if isinstance(result, ActorLossOutput):
            return result
        if isinstance(result, tuple):
            return ActorLossOutput(result[0], result[1])
        if isinstance(result, torch.Tensor):
            return ActorLossOutput(result, {})
        raise TypeError("_actor_loss must return a Tensor, (Tensor, metrics), or ActorLossOutput.")

    def _soft_box_metrics(
        self,
        batch: Mapping[str, Any],
    ) -> dict[str, torch.Tensor | float]:
        if not self.policy.use_soft_box_action_barrier:
            return {}
        raw_action = batch["action"]
        final = batch["final_env_step"].to(raw_action.dtype)
        chain_weight = self.chain_importance_weight(batch, final)
        terminal_weight = chain_weight * final
        coordinate_clipped = (
            raw_action.abs() > self.policy.final_action_clip
        ).to(raw_action.dtype)
        vector_clipped = coordinate_clipped.any(dim=-1, keepdim=True).to(
            raw_action.dtype
        )
        violation = (
            raw_action.abs() - self.policy.final_action_clip
        ).clamp_min(0.0)
        # The terminal barrier is fixed by the rollout action and was already
        # stored before optimization. Reusing it avoids repeating the
        # softplus/log-cosh barrier calculation in every training epoch.
        barrier = (
            batch["soft_box_penalty"].detach()
            / self.policy.soft_box_action_penalty_coef
        )
        shaped_reward = self.shaped_environment_reward(
            batch["raw_env_reward"],
            batch["soft_box_penalty"],
        )

        def terminal_mean(value: torch.Tensor) -> torch.Tensor:
            return (terminal_weight * value).mean()

        metrics: dict[str, torch.Tensor | float] = {
            "SoftBox/enabled": 1.0,
            "SoftBox/bound": self.policy.soft_box_action_bound,
            "SoftBox/temperature": self.policy.soft_box_action_temperature,
            "SoftBox/penalty_coef": self.policy.soft_box_action_penalty_coef,
            "SoftBox/barrier": terminal_mean(barrier),
            "SoftBox/penalty": terminal_mean(batch["soft_box_penalty"]),
            "SoftBox/clipped_coordinate_fraction": terminal_mean(
                coordinate_clipped.mean(dim=-1, keepdim=True)
            ),
            "SoftBox/clipped_action_fraction": terminal_mean(vector_clipped),
            "SoftBox/mean_boundary_violation": terminal_mean(
                violation.mean(dim=-1, keepdim=True)
            ),
            "SoftBox/max_boundary_violation": (
                violation * final
            ).max().detach(),
            "SoftBox/shaped_environment_reward": terminal_mean(
                shaped_reward
            ),
            "SoftBox/q_analytic_penalty_enabled": float(
                self.policy.uses_analytic_soft_box_q_penalty
            ),
        }
        if self.bounded_shaped_reward_floor is not None:
            unclipped_reward = (
                batch["raw_env_reward"] - batch["soft_box_penalty"]
            )
            metrics.update(
                {
                    "SoftBox/shaped_reward_floor": (
                        self.bounded_shaped_reward_floor
                    ),
                    "SoftBox/shaped_reward_smoothing": (
                        self.bounded_shaped_reward_smoothing
                    ),
                    "SoftBox/reward_floor_fraction": terminal_mean(
                        (
                            unclipped_reward
                            < self.bounded_shaped_reward_floor
                        ).to(unclipped_reward.dtype)
                    ),
                }
            )
        return metrics

    def _after_update(self) -> None:
        pass

    def _compile_tensor_modules(self) -> None:
        """Compile tensor-only actor/critic components used by training.

        Compiling the complete algorithm would graph-break on TensorDict,
        distribution wrappers, optimizer mutation, and explicit autograd
        queries. The underlying control and critic networks have stable tensor
        signatures and retain ordinary state-dict keys when compiled in place.
        """
        modules: list[nn.Module] = [self.policy.diffusion.reverse_control]
        if self.policy.diffusion.q_gradient_scale is not None:
            modules.append(self.policy.diffusion.q_gradient_scale)
        critic = self.policy.q_critic if self.uses_q_critic else self.policy.value_critic
        if critic is not None:
            modules.extend((critic.backbone, critic.value_head))
            for name in (
                "auxiliary_prediction",
                "reward_head",
                "next_feature_head",
                "next_diffusion_feature_head",
            ):
                module = getattr(critic, name, None)
                if isinstance(module, nn.Module):
                    modules.append(module)
        for module in modules:
            module.compile(mode=self.compile_mode)

    def _adapt_learning_rate(self, chain_kl: torch.Tensor) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        kl_value = chain_kl.detach()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_value, op=torch.distributed.ReduceOp.SUM)
            kl_value /= self.gpu_world_size
        if self.gpu_global_rank == 0:
            # Read once instead of synchronizing each scalar comparison.
            # Keep tensor dtype when comparing at a threshold (e.g. FP32's
            # representation of 0.005), matching the original schedule.
            kl_cpu = kl_value.cpu()
            if kl_cpu > 2.0 * self.desired_kl:
                self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
            elif 0.0 < kl_cpu < 0.5 * self.desired_kl:
                self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
        if self.is_multi_gpu:
            value = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(value, src=0)
            self.learning_rate = float(value.item())
        self.optimizer.param_groups[0]["lr"] = self.learning_rate

    def _optimize_actor(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
    ) -> tuple[ActorLossOutput, torch.Tensor]:
        self.policy.set_actor_grad(True)
        self.policy.set_critic_grad(False)
        evaluation = self.policy.evaluate_step(augmented, batch["action"])
        chain_kl = self.chain_kl_from_local(
            self.local_kl(batch, evaluation),
            batch,
        )
        self._adapt_learning_rate(chain_kl)
        actor_output = self._coerce_actor_output(self._actor_loss(batch, augmented, evaluation))
        self.optimizer.zero_grad(set_to_none=True)
        actor_output.loss.backward()
        if self.is_multi_gpu:
            self.reduce_parameters()
        nn.utils.clip_grad_norm_(self.policy.diffusion.parameters(), self.max_grad_norm)
        # Keep dual residuals out of the actor norm and independent of each
        # other. Each multiplier is scalar, so its L2 clipping is a clamp;
        # this also avoids squaring very large finite FP32 dual gradients.
        for dual in (
            self.policy.log_alpha_temp,
            self.policy.log_alpha_kl,
            self.policy.log_alpha_forward_kernel_kl,
            self.policy.log_alpha_prior_kl,
        ):
            if dual.grad is not None:
                dual.grad.clamp_(min=-self.max_grad_norm, max=self.max_grad_norm)
        self.optimizer.step()
        temperature_clip_metrics = self._apply_temperature_update_clip()
        actor_output = ActorLossOutput(
            actor_output.loss,
            {**actor_output.metrics, **temperature_clip_metrics},
        )
        return actor_output, chain_kl

    def _apply_temperature_update_clip(self) -> dict[str, torch.Tensor]:
        """Bound log-temperature updates and enforce the positive floor.

        The rollout policy is the trust-region reference for the complete
        learning phase.  Clamping against it after every optimizer step keeps
        the cumulative update within the configured interval rather than
        allowing the bound to accumulate over minibatches.
        """
        with torch.no_grad():
            current = self.policy.log_alpha_temp
            reference = self.rollout_policy.log_alpha_temp.to(
                device=current.device,
                dtype=current.dtype,
            )
            raw_delta = current - reference
            clipped = raw_delta.abs() > self.max_log_temperature_update
            if self.clip_temperature_updates:
                current.copy_(
                    reference
                    + raw_delta.clamp(
                        -self.max_log_temperature_update,
                        self.max_log_temperature_update,
                    )
                )
            minimum_log_temperature = math.log(self.policy.min_alpha_temp)
            floor_clipped = current < minimum_log_temperature
            current.clamp_(min=minimum_log_temperature)
            applied_delta = current - reference
        return {
            "Lagrange/temperature_update_clip_enabled": current.new_full(
                (),
                float(self.clip_temperature_updates)
            ),
            "Lagrange/log_temperature_update": applied_delta.detach().abs(),
            "Lagrange/temperature_update_clipped": (
                clipped.to(dtype=current.dtype)
                if self.clip_temperature_updates
                else torch.zeros_like(current)
            ),
            "Lagrange/minimum_temperature": current.new_full(
                (),
                self.policy.min_alpha_temp
            ),
            "Lagrange/temperature_floor_clipped": floor_clipped.to(
                dtype=current.dtype
            ),
        }

    def _optimize_critic(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        self.policy.set_actor_grad(False)
        self.policy.set_critic_grad(True)
        critic_loss, critic_metrics = self._critic_loss(batch, augmented)
        self.optimizer.zero_grad(set_to_none=True)
        (self.value_loss_coef * critic_loss).backward()
        if self.is_multi_gpu:
            self.reduce_parameters()
        nn.utils.clip_grad_norm_(self.policy.critic_parameters(), self.max_grad_norm)
        self.optimizer.step()
        return critic_loss, critic_metrics

    def _synchronize_metric_sums(
        self,
        tensor_metric_sums: dict[str, torch.Tensor],
        scalar_metric_sums: dict[str, float],
    ) -> None:
        """Average accumulated rollout metrics across distributed ranks."""
        if not self.is_multi_gpu:
            return
        tensor_names = sorted(tensor_metric_sums)
        scalar_names = sorted(scalar_metric_sums)
        packed_values = [
            tensor_metric_sums[name].to(
                device=self.device,
                dtype=torch.float64,
            )
            for name in tensor_names
        ]
        packed_values.extend(
            torch.tensor(
                scalar_metric_sums[name],
                device=self.device,
                dtype=torch.float64,
            )
            for name in scalar_names
        )
        if not packed_values:
            return
        packed_metrics = torch.stack(packed_values)
        torch.distributed.all_reduce(
            packed_metrics,
            op=torch.distributed.ReduceOp.SUM,
        )
        packed_metrics /= self.gpu_world_size
        for index, name in enumerate(tensor_names):
            tensor_metric_sums[name] = packed_metrics[index]
        scalar_offset = len(tensor_names)
        for index, name in enumerate(scalar_names):
            scalar_metric_sums[name] = float(
                packed_metrics[scalar_offset + index].item()
            )

    def update(self) -> dict[str, float]:
        if not self._snapshots_ready:
            self._advance_policy_snapshots()
        cached_auxiliary_features = self._auxiliary_feature_targets is not None
        tensor_metric_sums: dict[str, torch.Tensor] = {}
        scalar_metric_sums: dict[str, float] = {}
        packed_metric_sums: dict[tuple[str, ...], torch.Tensor] = {}
        updates = 0
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches,
            self.num_learning_epochs,
            timestep_sampling_probabilities=(
                self._timestep_sampling_probabilities
                if self.uses_timestep_importance_sampling
                else None
            ),
            num_sampled_diffusion_steps=(
                self.num_sampled_diffusion_steps
                if self.uses_timestep_importance_sampling
                else None
            ),
            include_terminal_companion=(
                self.temperature_action_jacobian_estimator != "disabled"
            ),
        )
        try:
            for batch in generator:
                augmented = self.augmented_from_batch(batch)

                # The executable DMERL Q algorithms update the critic before
                # REPPO/WPO's actor, so the score/value objective uses the
                # freshest Q estimate. DA-PPO retains its actor-then-value
                # ordering.
                if self.uses_q_critic:
                    _critic_loss, critic_metrics = self._optimize_critic(
                        batch,
                        augmented,
                    )
                    actor_output, chain_kl = self._optimize_actor(batch, augmented)
                else:
                    actor_output, chain_kl = self._optimize_actor(batch, augmented)
                    _critic_loss, critic_metrics = self._optimize_critic(
                        batch,
                        augmented,
                    )

                metrics: dict[str, torch.Tensor | float] = {
                    "actor": actor_output.loss.detach(),
                    "Policy/kl_divergence": chain_kl.detach(),
                    **actor_output.metrics,
                    **critic_metrics,
                    **self._soft_box_metrics(batch),
                }
                tensor_names = []
                tensor_values = []
                for name, value in metrics.items():
                    if isinstance(value, torch.Tensor):
                        tensor_names.append(name)
                        detached = value.detach()
                        tensor_values.append(detached.reshape(()) if detached.numel() == 1 else detached.mean())
                    else:
                        scalar_metric_sums[name] = scalar_metric_sums.get(name, 0.0) + float(value)
                if tensor_values:
                    # One vector addition instead of a mean/add kernel pair
                    # for every scalar metric in every minibatch. Group by
                    # schema so optional/subclass metrics can still vary.
                    names = tuple(tensor_names)
                    packed = torch.stack(tensor_values)
                    if names in packed_metric_sums:
                        packed_metric_sums[names].add_(packed)
                    else:
                        packed_metric_sums[names] = packed
                updates += 1
        finally:
            self.policy.set_actor_grad(True)
            self.policy.set_critic_grad(True)
            self._auxiliary_feature_targets = None

        if updates == 0:
            raise RuntimeError("Diffusion update produced no minibatches.")
        self._after_update()
        self.storage.clear()
        self._snapshots_ready = False
        for names, packed in packed_metric_sums.items():
            for name, value in zip(names, packed.unbind(), strict=True):
                tensor_metric_sums[name] = tensor_metric_sums[name] + value if name in tensor_metric_sums else value
        # Synchronize all accumulated metrics in one collective per rollout,
        # rather than inside the hot minibatch loop. Without this reduction,
        # rank zero reported only its local samples even though gradients and
        # timestep statistics were global.
        self._synchronize_metric_sums(
            tensor_metric_sums,
            scalar_metric_sums,
        )
        host_metric_sums = (
            torch.stack(list(tensor_metric_sums.values())).cpu().tolist()
            if tensor_metric_sums else []
        )
        averaged = {
            name: value / updates
            for name, value in zip(tensor_metric_sums, host_metric_sums, strict=True)
        }
        averaged.update({
            name: value / updates
            for name, value in scalar_metric_sums.items()
        })
        averaged.update({
            name: float(value.item()) for name, value in self.policy.diffusion.coefficient_metrics().items()
        })
        averaged["Perf/fused_adam"] = float(self.use_fused_adam)
        averaged["Perf/compiled_train_modules"] = float(self.compile_train_modules)
        averaged["Perf/cached_auxiliary_features"] = float(cached_auxiliary_features)
        averaged.update(self.timestep_sampling_metrics())
        return averaged

    # ---------------------------------------------------------------------
    # Runner/checkpoint/distributed interfaces
    # ---------------------------------------------------------------------

    def train_mode(self) -> None:
        self.policy.train()
        if self.reward_normalizer is not None:
            self.reward_normalizer.train()

    def eval_mode(self) -> None:
        self.policy.eval()
        if self.reward_normalizer is not None:
            self.reward_normalizer.eval()

    def reward_normalizer_state_dict(self) -> dict[str, torch.Tensor] | None:
        return None if self.reward_normalizer is None else self.reward_normalizer.state_dict()

    def load_reward_normalizer_state_dict(
        self,
        state_dict: dict[str, torch.Tensor] | None,
    ) -> None:
        if self.reward_normalizer is not None and state_dict is not None:
            self.reward_normalizer.load_checkpoint_state_dict(state_dict)
            self._last_reward_scale = float((self.reward_normalizer.std + float(self.reward_normalizer.eps)).item())
            self._last_critic_unit_conversion = 1.0
            self.policy.set_soft_box_reward_scale(self._last_reward_scale)
            self.rollout_policy.set_soft_box_reward_scale(
                self._last_reward_scale
            )

    def reward_normalizer_metrics(self) -> dict[str, float]:
        if self.reward_normalizer is None:
            return {}
        return {
            **self.reward_normalizer.metrics(),
            "target_scale": self._last_reward_scale,
            "critic_unit_conversion": self._last_critic_unit_conversion,
        }

    def set_transition_query_env(self, env: Any) -> None:
        del env

    def record_transition_query_state(self, query_state: Any) -> None:
        del query_state

    def broadcast_parameters(self) -> None:
        model_state = [self.policy.state_dict()]
        torch.distributed.broadcast_object_list(model_state, src=0)
        self.policy.load_state_dict(model_state[0])
        self.sync_rollout_policy_to_current()

    def reduce_parameters(self) -> None:
        for parameter in self.policy.parameters():
            if parameter.grad is None:
                continue
            torch.distributed.all_reduce(parameter.grad, op=torch.distributed.ReduceOp.SUM)
            parameter.grad.div_(self.gpu_world_size)
