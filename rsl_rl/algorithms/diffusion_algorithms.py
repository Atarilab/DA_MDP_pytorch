# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Concrete diffusion-augmented maximum-entropy RL algorithms."""

from __future__ import annotations

import math
import torch
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, ClassVar

from rsl_rl.modules.diffusion import (
    DiagonalKernelDistribution,
    DiffusionAugmentedObservation,
    DiffusionStepEvaluation,
    diagonal_distribution_kl,
    sampled_diagonal_distribution_kl,
)

from .diffusion_base import (
    ActorLossOutput,
    DiffusionAlgorithmBase,
    _expand_augmented_flat,
)
from .diffusion_losses import (
    destination_ppo_loss,
    paper_wpo_residual,
    ppo_active_gradient_mask,
)

_DEFAULT_DA_PPO_ENTROPY_MODE = object()

_Q_GUIDANCE_MODE_FLAGS: Mapping[str, tuple[bool, bool, bool]] = {
    "none": (False, False, False),
    "prior_to_target": (True, False, True),
    "local_forward_current_q": (True, True, False),
}


def _resolve_q_guidance_mode(
    guidance_mode: str | None,
    *,
    use_q_gradient_drift: bool | None,
    use_target_score_guidance: bool | None,
    use_prior_terminal_q_guidance: bool | None,
    default_use_q_gradient_drift: bool,
) -> tuple[str, bool, bool, bool]:
    """Resolve the canonical guidance selector or legacy boolean controls."""
    legacy_values = (
        use_q_gradient_drift,
        use_target_score_guidance,
        use_prior_terminal_q_guidance,
    )
    if guidance_mode is not None:
        if any(value is not None for value in legacy_values):
            raise ValueError(
                "`guidance_mode` cannot be combined with the legacy "
                "`use_q_gradient_drift`, `use_target_score_guidance`, or "
                "`use_prior_terminal_q_guidance` controls."
            )
        mode = str(guidance_mode).strip().lower()
        try:
            use_q_gradient_drift, use_target_score_guidance, use_prior_terminal_q_guidance = (
                _Q_GUIDANCE_MODE_FLAGS[mode]
            )
        except KeyError as error:
            raise ValueError(
                "`guidance_mode` must be one of 'none', 'prior_to_target', "
                f"or 'local_forward_current_q', got {guidance_mode!r}."
            ) from error
        return (
            mode,
            use_q_gradient_drift,
            use_target_score_guidance,
            use_prior_terminal_q_guidance,
        )

    use_q_gradient_drift = (
        default_use_q_gradient_drift
        if use_q_gradient_drift is None
        else bool(use_q_gradient_drift)
    )
    use_target_score_guidance = bool(use_target_score_guidance)
    use_prior_terminal_q_guidance = bool(use_prior_terminal_q_guidance)
    if use_prior_terminal_q_guidance:
        mode = "prior_to_target"
    elif use_target_score_guidance:
        mode = "local_forward_current_q"
    elif use_q_gradient_drift:
        # Kept only so archived configurations retain their exact Q-only
        # parameterization. New configurations should use guidance_mode.
        mode = "legacy_current_q"
    else:
        mode = "none"
    return (
        mode,
        use_q_gradient_drift,
        use_target_score_guidance,
        use_prior_terminal_q_guidance,
    )


@dataclass(frozen=True)
class _ForwardKernelKLTerms:
    gate: torch.Tensor
    actor_loss: torch.Tensor
    dual_loss: torch.Tensor
    metrics: dict[str, torch.Tensor]


def _mean_with_mask(
    value: torch.Tensor,
    mask: torch.Tensor,
    importance_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    mask = mask.to(dtype=value.dtype)
    if importance_weight is not None:
        value = value * importance_weight.to(dtype=value.dtype).detach()
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def _as_column(value: torch.Tensor) -> torch.Tensor:
    return value if value.shape[-1:] == (1,) else value.unsqueeze(-1)


def _action_chunk_kl_multiplier(policy: Any, scaling: bool | str) -> float:
    """Return the multiplier that converts a C=1 KL bound to a chunk bound.

    Boolean values retain the archived behavior: ``False`` means no scaling
    and ``True`` means linear scaling. New configurations should use one of
    the explicit ``none``, ``sqrt``, or ``linear`` modes. Square-root scaling
    is the default for new DA-MDP algorithms because it lies between treating
    the full open-loop chunk as one action and granting a fully additive KL
    budget to every physical action.
    """
    if isinstance(scaling, bool):
        mode = "linear" if scaling else "none"
    elif isinstance(scaling, str):
        mode = scaling.strip().lower()
        if mode not in {"none", "sqrt", "linear"}:
            raise ValueError(
                "KL-bound action-chunk scaling must be one of 'none', 'sqrt', "
                f"or 'linear', got {scaling!r}."
            )
    else:
        raise ValueError(
            "KL-bound action-chunk scaling must be a boolean or one of "
            f"'none', 'sqrt', or 'linear', got {scaling!r}."
        )
    action_chunk_size = int(getattr(policy, "action_chunk_size", 1))
    if action_chunk_size < 1:
        raise ValueError("`policy.action_chunk_size` must be a positive integer.")
    if mode == "none":
        return 1.0
    if mode == "sqrt":
        return math.sqrt(action_chunk_size)
    return float(action_chunk_size)


def _resolve_action_chunk_kl_bound(
    bound: float | None,
    policy: Any,
    *,
    scale_by_action_chunk_size: bool | str,
) -> tuple[float | None, float | None, float]:
    """Resolve a configured C=1 KL bound to the full chunked-action bound."""
    multiplier = _action_chunk_kl_multiplier(policy, scale_by_action_chunk_size)
    if bound is None:
        return None, None, multiplier
    configured_bound = float(bound)
    return configured_bound, configured_bound * multiplier, multiplier


def _target_entropy(
    value: float | None,
    policy: Any,
    *,
    factor: float | None,
    default_multiplier: float,
    target_entropy_prior_std: float | None,
) -> tuple[float, float, float, float]:
    """Resolve legacy absolute or new per-coordinate entropy targets.

    DMERL specifies a positive ``ent_target_mult`` and optimizes toward
    ``-policy_action_dim * ent_target_mult``. ``target_entropy_factor`` is the
    corresponding signed per-policy-coordinate interface, so action chunking
    is included through ``policy.num_actions = environment_action_dim * C``.
    ``target_entropy`` remains an already-resolved absolute path target for
    compatibility with archived manifests. The two explicit interfaces are
    mutually exclusive.

    The Gaussian-prior entropy at ``target_entropy_prior_std`` is added to the
    resolved path target, while the lower-bound estimate uses the entropy of
    the prior actually sampled by the run. This keeps the numerical target
    fixed when the run prior changes and requires the learned path entropy to
    compensate for that change. Passing ``None`` for
    ``target_entropy_prior_std`` restores the legacy behavior of using the run
    prior on both sides of the constraint.
    """
    if value is not None and factor is not None:
        raise ValueError("Specify either the absolute legacy `target_entropy` or `target_entropy_factor`, not both.")
    if value is not None:
        path_target = float(value)
        if not math.isfinite(path_target):
            raise ValueError("`target_entropy` must be a finite absolute path target or None.")
    else:
        resolved_factor = -float(default_multiplier) if factor is None else float(factor)
        if not math.isfinite(resolved_factor):
            raise ValueError("`target_entropy_factor` must be a finite per-coordinate factor or None.")
        path_target = resolved_factor * float(policy.num_actions)
    prior_entropy = float(policy.diffusion.prior_entropy.detach().item())
    if getattr(policy.diffusion, "use_beta_diffusion", False):
        if target_entropy_prior_std is not None:
            raise ValueError(
                "`target_entropy_prior_std` is Gaussian-specific and must be null for bounded Beta diffusion."
            )
        target_prior_entropy = prior_entropy
    elif target_entropy_prior_std is None:
        target_prior_entropy = prior_entropy
    else:
        if (
            isinstance(target_entropy_prior_std, bool)
            or not math.isfinite(float(target_entropy_prior_std))
            or float(target_entropy_prior_std) <= 0.0
        ):
            raise ValueError("`target_entropy_prior_std` must be a finite positive number or None.")
        latent_dim = int(policy.diffusion.prior_scale.numel())
        reference_std = float(target_entropy_prior_std)
        target_prior_entropy = 0.5 * latent_dim * math.log(2.0 * math.pi * math.e * reference_std**2)
    return (
        path_target,
        path_target + target_prior_entropy,
        prior_entropy,
        target_prior_entropy,
    )


class _DiffusionTrustRegion:
    """Shared analytic trust-region and entropy-dual terms."""

    def _init_diffusion_trust_region(
        self,
        *,
        kl_bound: float | None,
        scale_kl_bound_by_action_chunk_size: bool | str,
        target_entropy: float | None,
        target_entropy_factor: float | None,
        target_entropy_prior_std: float | None,
        update_entropy_lagrangian: bool,
        update_kl_lagrangian: bool,
        use_clipped_objective: bool,
        actor_kl_clip_mode: str | None,
        kl_scope: str,
        update_forward_kernel_kl_lagrangian: bool = False,
        use_log_dual_loss: bool = False,
        default_entropy_target_multiplier: float = 8.0,
    ) -> None:
        bound = self.desired_kl if kl_bound is None else kl_bound
        configured_bound, effective_bound, multiplier = _resolve_action_chunk_kl_bound(
            bound,
            self.policy,
            scale_by_action_chunk_size=scale_kl_bound_by_action_chunk_size,
        )
        if effective_bound is None or not math.isfinite(effective_bound) or effective_bound <= 0.0:
            raise ValueError("A positive `kl_bound` or `desired_kl` is required.")
        if kl_scope not in {"local", "chain"}:
            raise ValueError("`kl_scope` must be either 'local' or 'chain'.")
        assert configured_bound is not None
        self.configured_kl_bound = configured_bound
        self.kl_bound = effective_bound
        self.scale_kl_bound_by_action_chunk_size = scale_kl_bound_by_action_chunk_size
        self.kl_bound_action_chunk_multiplier = multiplier
        (
            self.path_target_entropy,
            self.target_entropy,
            self.prior_entropy,
            self.target_prior_entropy,
        ) = _target_entropy(
            target_entropy,
            self.policy,
            factor=target_entropy_factor,
            default_multiplier=default_entropy_target_multiplier,
            target_entropy_prior_std=target_entropy_prior_std,
        )
        self.target_entropy_prior_std = target_entropy_prior_std
        self.temperature_target_entropy = float(self.target_entropy)
        self.update_entropy_lagrangian = bool(update_entropy_lagrangian)
        self.update_kl_lagrangian = bool(update_kl_lagrangian)
        self.use_log_dual_loss = bool(use_log_dual_loss)
        if self.use_log_dual_loss and not (
            self.update_entropy_lagrangian or self.update_kl_lagrangian or update_forward_kernel_kl_lagrangian
        ):
            raise ValueError("`use_log_dual_loss` requires at least one enabled entropy or KL Lagrangian update.")
        if actor_kl_clip_mode is None:
            actor_kl_clip_mode = "clipped" if use_clipped_objective else "value"
        self.actor_kl_clip_mode = str(actor_kl_clip_mode).lower()
        if self.actor_kl_clip_mode not in {"full", "clipped", "value"}:
            raise ValueError("`actor_kl_clip_mode` must be one of 'full', 'clipped', or 'value'.")
        self.use_clipped_objective = self.actor_kl_clip_mode == "clipped"
        self.kl_scope = kl_scope

    def _init_forward_kernel_trust_region(
        self,
        *,
        forward_kernel_kl_mode: str,
        forward_kernel_constraint_type: str,
        forward_kernel_kl_direction: str,
        forward_kernel_kl_bound: float | None,
        scale_forward_kernel_kl_bound_by_action_chunk_size: bool | str | None,
        forward_kernel_kl_scope: str | None,
        forward_kernel_path_num_samples: int,
        forward_kernel_path_penalty: str,
        forward_kernel_path_state_reduction: str,
        update_forward_kernel_kl_lagrangian: bool,
    ) -> None:
        mode = str(forward_kernel_kl_mode).lower()
        if mode not in {"disabled", "value", "full", "clipped"}:
            raise ValueError("`forward_kernel_kl_mode` must be one of 'disabled', 'value', 'full', or 'clipped'.")
        constraint_type = str(forward_kernel_constraint_type).lower()
        if constraint_type not in {"kl", "path_log_change"}:
            raise ValueError(
                "`forward_kernel_constraint_type` must be either 'kl' or "
                "'path_log_change'."
            )
        if (
            isinstance(forward_kernel_path_num_samples, bool)
            or int(forward_kernel_path_num_samples) != forward_kernel_path_num_samples
            or int(forward_kernel_path_num_samples) < 1
        ):
            raise ValueError("`forward_kernel_path_num_samples` must be a positive integer.")
        path_penalty = str(forward_kernel_path_penalty).lower()
        if path_penalty not in {"l1", "l2"}:
            raise ValueError("`forward_kernel_path_penalty` must be either 'l1' or 'l2'.")
        path_state_reduction = str(forward_kernel_path_state_reduction).lower()
        if path_state_reduction not in {"mean", "max"}:
            raise ValueError("`forward_kernel_path_state_reduction` must be either 'mean' or 'max'.")
        direction_aliases = {
            "forward": "forward",
            "rollout_to_current": "forward",
            "reverse": "reverse",
            "current_to_rollout": "reverse",
        }
        requested_direction = str(forward_kernel_kl_direction).lower()
        if requested_direction not in direction_aliases:
            raise ValueError(
                "`forward_kernel_kl_direction` must be 'forward' / "
                "'rollout_to_current' or 'reverse' / 'current_to_rollout'."
            )
        scope = self.kl_scope if forward_kernel_kl_scope is None else str(forward_kernel_kl_scope).lower()
        if scope not in {"local", "chain"}:
            raise ValueError("`forward_kernel_kl_scope` must be either 'local' or 'chain'.")
        if constraint_type == "path_log_change":
            # G_{pi_c,pi_r} is a sum over the complete candidate reverse path;
            # unlike the analytic KL option it has no local-scope variant.
            scope = "chain"
        if scale_forward_kernel_kl_bound_by_action_chunk_size is None:
            scale_forward_kernel_kl_bound_by_action_chunk_size = self.scale_kl_bound_by_action_chunk_size
        bound = (
            getattr(self, "configured_kl_bound", None) if forward_kernel_kl_bound is None else forward_kernel_kl_bound
        )
        configured_bound, effective_bound, multiplier = _resolve_action_chunk_kl_bound(
            bound,
            self.policy,
            scale_by_action_chunk_size=scale_forward_kernel_kl_bound_by_action_chunk_size,
        )
        enabled = mode != "disabled" or bool(update_forward_kernel_kl_lagrangian)
        if enabled and (effective_bound is None or not math.isfinite(effective_bound) or effective_bound <= 0.0):
            raise ValueError(
                "A positive `forward_kernel_kl_bound`, `kl_bound`, or "
                "`desired_kl` is required when the forward-kernel trust region is enabled."
            )
        self.forward_kernel_kl_mode = mode
        self.forward_kernel_constraint_type = constraint_type
        self.forward_kernel_kl_direction = direction_aliases[requested_direction]
        self.forward_kernel_kl_scope = scope
        self.forward_kernel_path_num_samples = int(forward_kernel_path_num_samples)
        self.forward_kernel_path_penalty = path_penalty
        self.forward_kernel_path_state_reduction = path_state_reduction
        self.configured_forward_kernel_kl_bound = configured_bound
        self.forward_kernel_kl_bound = effective_bound
        self.scale_forward_kernel_kl_bound_by_action_chunk_size = scale_forward_kernel_kl_bound_by_action_chunk_size
        self.forward_kernel_kl_bound_action_chunk_multiplier = multiplier
        self.update_forward_kernel_kl_lagrangian = bool(update_forward_kernel_kl_lagrangian)
        self.forward_kernel_kl_enabled = enabled
        # The rollout anchor is also required for diagnostics when the trust
        # region is disabled or uses a sampled path-change constraint.
        self.storage.enable_forward_kernel_parameter_storage()

    def _forward_kernel_path_augmented(
        self,
        template: DiffusionAugmentedObservation,
        latent: torch.Tensor,
        step: int,
    ) -> DiffusionAugmentedObservation:
        """Build one fixed-conditioning row on a sampled candidate path."""
        chain_step = torch.full_like(template.step, float(step))
        diffusion_index = (
            float(self.policy.diffusion_steps) - chain_step
            if self.policy.sde_formulation == "paper_vp"
            else chain_step
        )
        return DiffusionAugmentedObservation(
            actor_state=template.actor_state,
            critic_state=template.critic_state,
            latent=latent,
            step=chain_step,
            diffusion_index=diffusion_index,
            actor_state_normalized=template.actor_state_normalized,
            critic_state_normalized=template.critic_state_normalized,
            actor_latent_normalized=template.actor_latent_transform.normalize(latent),
            critic_latent_normalized=template.critic_latent_transform.normalize(latent),
            actor_latent_transform=template.actor_latent_transform,
            critic_latent_transform=template.critic_latent_transform,
        )

    def forward_kernel_path_log_change(
        self,
        augmented: DiffusionAugmentedObservation,
    ) -> torch.Tensor:
        """Sample candidate reverse paths and return their signed forward change.

        The result has shape ``[M, B, 1]`` and is the sampled quantity

        ``sum_k log pi_current(a^k | a^{k-1}, s)
               - log pi_rollout(a^k | a^{k-1}, s)``.

        Reverse-path samples and rollout forward densities are detached.  The
        only differentiable path is therefore through the explicit current
        forward log densities, as required by the direct constraint in the
        theory appendix.
        """
        num_samples = self.forward_kernel_path_num_samples
        batch_size = augmented.latent.shape[0]
        expanded = _expand_augmented_flat(augmented, num_samples)
        candidate_prior = self.policy.prior_distribution(
            expanded.actor_state_normalized,
            detach_parameters=True,
        )
        with torch.no_grad():
            latent = candidate_prior.sample().detach()

        local_log_changes = []
        for step in range(self.policy.diffusion_steps):
            path_augmented = self._forward_kernel_path_augmented(
                expanded,
                latent,
                step,
            )
            with torch.no_grad():
                candidate_reverse = self.policy.reverse_distribution(
                    path_augmented,
                )
                next_latent = candidate_reverse.sample().detach()

            current_forward = self.policy.destination_distribution(
                path_augmented,
                next_latent,
            )
            rollout_forward = self.rollout_policy.destination_distribution(
                path_augmented,
                next_latent,
            )
            local_log_changes.append(
                _as_column(current_forward.log_prob(path_augmented.latent))
                - _as_column(
                    rollout_forward.log_prob(path_augmented.latent)
                ).detach()
            )
            latent = next_latent

        signed_path_change = torch.stack(local_log_changes, dim=1).sum(dim=1)
        return signed_path_change.reshape(num_samples, batch_size, 1)

    def _reduce_forward_path_constraint(
        self,
        value: torch.Tensor,
        mask: torch.Tensor | None,
        importance_weight: torch.Tensor,
    ) -> torch.Tensor:
        if self.forward_kernel_path_state_reduction == "mean":
            return (
                _mean_with_mask(value, mask, importance_weight)
                if mask is not None
                else (importance_weight.detach() * value).mean()
            )
        valid = (
            torch.ones_like(value, dtype=torch.bool)
            if mask is None
            else mask.to(dtype=torch.bool)
        )
        masked = value.masked_fill(~valid, -torch.inf)
        return torch.where(
            valid.any(),
            masked.amax(),
            value.new_zeros(()),
        )

    def forward_kernel_local_kl(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> torch.Tensor:
        del augmented
        rollout_distribution = self.policy.distribution_from_parameters(
            batch["old_p_mean"],
            batch["old_p_std"],
        )
        if self.forward_kernel_kl_direction == "forward":
            return diagonal_distribution_kl(
                rollout_distribution,
                self.policy.distribution_from_parameters(
                    evaluation.p_loc,
                    evaluation.p_scale,
                ),
            )
        return diagonal_distribution_kl(
            self.policy.distribution_from_parameters(
                evaluation.p_loc,
                evaluation.p_scale,
            ),
            rollout_distribution,
        )

    def _forward_kernel_kl_terms(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
        reference: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
    ) -> _ForwardKernelKLTerms:
        all_allowed = torch.ones_like(_as_column(evaluation.p_log_prob), dtype=torch.bool)
        zero = reference.new_zeros(())
        # Always measure analytic conditional KL against the stored rollout
        # kernels. Measurement alone must not build an autograd graph, sample
        # paths, alter the primary-loss gates, or enable either dual update.
        with torch.set_grad_enabled(
            torch.is_grad_enabled()
            and self.forward_kernel_kl_enabled
            and self.forward_kernel_constraint_type == "kl"
        ):
            local_kl = _as_column(self.forward_kernel_local_kl(batch, augmented, evaluation))
            kl_values = (
                self.chain_importance_weight(batch, local_kl) * local_kl
                if self.forward_kernel_kl_scope == "chain"
                else self.row_importance_weight(batch, local_kl) * local_kl
            )
            analytic_kl_mean = (
                _mean_with_mask(kl_values, mask) if mask is not None else kl_values.mean()
            )
            local_kl_mean = local_kl.mean()
        if not self.forward_kernel_kl_enabled:
            return _ForwardKernelKLTerms(
                gate=all_allowed,
                actor_loss=zero,
                dual_loss=zero,
                metrics={
                    "ForwardKernelTrustRegion/value": zero.detach(),
                    "ForwardKernelTrustRegion/is_path_log_change": zero.new_full(
                        (),
                        float(self.forward_kernel_constraint_type == "path_log_change")
                    ),
                    "ForwardKernelKL/value": analytic_kl_mean.detach(),
                    "ForwardKernelKL/local": local_kl_mean.detach(),
                    "ForwardKernelKL/measured": zero.new_ones(()),
                    "ForwardKernelTrustRegion/enabled": zero.detach(),
                    "ForwardKernelKL/clipped_fraction": zero.detach(),
                    "ForwardKernelKL/configured_bound": zero.new_full(
                        (), self.configured_forward_kernel_kl_bound or 0.0
                    ),
                    "ForwardKernelKL/effective_bound": zero.new_full((), self.forward_kernel_kl_bound or 0.0),
                    "ForwardKernelKL/action_chunk_multiplier": zero.new_full(
                        (),
                        self.forward_kernel_kl_bound_action_chunk_multiplier
                    ),
                    "ForwardKernelPath/abs_log_change": zero.detach(),
                    "ForwardKernelPath/rms_log_change": zero.detach(),
                    "ForwardKernelPath/mean_square_log_change": zero.detach(),
                    "ForwardKernelPath/signed_log_change": zero.detach(),
                    "ForwardKernelPath/state_max": zero.detach(),
                    "ForwardKernelPath/num_samples": zero.new_full(
                        (),
                        self.forward_kernel_path_num_samples
                    ),
                    "ForwardKernelPath/uses_batch_max": zero.new_full(
                        (),
                        float(self.forward_kernel_path_state_reduction == "max")
                    ),
                    "ForwardKernelPath/uses_l2_penalty": zero.new_full(
                        (),
                        float(self.forward_kernel_path_penalty == "l2")
                    ),
                    "Lagrange/alpha_forward_kernel_kl": self.policy.alpha_forward_kernel_kl.detach(),
                    "Lagrange/forward_kernel_kl_loss": zero.detach(),
                },
            )

        signed_path_mean = zero
        path_l1_value = zero
        path_l2_value = zero
        path_mean_square_value = zero
        path_state_max = zero
        if self.forward_kernel_constraint_type == "kl":
            constraint_per_state = (
                local_kl * self.policy.diffusion_steps
                if self.forward_kernel_kl_scope == "chain"
                else local_kl
            )
            importance_weight = self.row_importance_weight(
                batch,
                constraint_per_state,
            )
            dual_mean = analytic_kl_mean
        else:
            signed_path_change = self.forward_kernel_path_log_change(augmented)
            signed_per_state = signed_path_change.mean(dim=0)
            l1_per_state = signed_path_change.abs().mean(dim=0)
            mean_square_per_state = signed_path_change.square().mean(dim=0)
            constraint_per_state = (
                mean_square_per_state
                if self.forward_kernel_path_penalty == "l2"
                else l1_per_state
            )
            importance_weight = self.row_importance_weight(
                batch,
                constraint_per_state,
            )
            dual_mean = self._reduce_forward_path_constraint(
                constraint_per_state,
                mask,
                importance_weight,
            )
            signed_path_mean = (
                _mean_with_mask(signed_per_state, mask, importance_weight)
                if mask is not None
                else (importance_weight.detach() * signed_per_state).mean()
            )
            path_l1_value = self._reduce_forward_path_constraint(
                l1_per_state,
                mask,
                importance_weight,
            )
            path_mean_square_value = self._reduce_forward_path_constraint(
                mean_square_per_state,
                mask,
                importance_weight,
            )
            path_l2_value = path_mean_square_value.clamp_min(0.0).sqrt()
            valid = (
                torch.ones_like(constraint_per_state, dtype=torch.bool)
                if mask is None
                else mask.to(dtype=torch.bool)
            )
            path_state_max_internal = torch.where(
                valid.any(),
                constraint_per_state.masked_fill(~valid, -torch.inf).amax(),
                zero,
            )
            path_state_max = (
                path_state_max_internal.clamp_min(0.0).sqrt()
                if self.forward_kernel_path_penalty == "l2"
                else path_state_max_internal
            )

        assert self.forward_kernel_kl_bound is not None
        internal_bound = (
            self.forward_kernel_kl_bound**2
            if self.forward_kernel_constraint_type == "path_log_change"
            and self.forward_kernel_path_penalty == "l2"
            else self.forward_kernel_kl_bound
        )
        gate = (
            (constraint_per_state <= internal_bound).detach()
            if self.forward_kernel_kl_mode == "clipped"
            else all_allowed
        )
        penalty = (
            self.policy.alpha_forward_kernel_kl.detach()
            * constraint_per_state
        )
        if self.forward_kernel_kl_mode == "full":
            actor_terms = penalty
        elif self.forward_kernel_kl_mode == "clipped":
            actor_terms = torch.where(gate, torch.zeros_like(penalty), penalty)
        else:
            actor_terms = torch.zeros_like(penalty)
        actor_loss = (
            self._reduce_forward_path_constraint(
                actor_terms,
                mask,
                importance_weight,
            )
            if self.forward_kernel_constraint_type == "path_log_change"
            else (
                _mean_with_mask(actor_terms, mask, importance_weight)
                if mask is not None
                else (importance_weight.detach() * actor_terms).mean()
            )
        )

        dual_loss = zero
        if self.update_forward_kernel_kl_lagrangian:
            coordinate = (
                self.policy.log_alpha_forward_kernel_kl
                if self.use_log_dual_loss
                else self.policy.alpha_forward_kernel_kl
            )
            dual_loss = coordinate * (internal_bound - dual_mean).detach()
        clipped_fraction = (
            _mean_with_mask((~gate).to(reference.dtype), mask, importance_weight)
            if mask is not None
            else (importance_weight.detach() * (~gate).to(reference.dtype)).mean()
        )
        reported_value = (
            path_l2_value
            if self.forward_kernel_constraint_type == "path_log_change"
            and self.forward_kernel_path_penalty == "l2"
            else dual_mean
        )
        return _ForwardKernelKLTerms(
            gate=gate,
            actor_loss=actor_loss,
            dual_loss=dual_loss,
            metrics={
                "ForwardKernelTrustRegion/value": reported_value.detach(),
                "ForwardKernelTrustRegion/is_path_log_change": dual_mean.new_full(
                    (),
                    float(self.forward_kernel_constraint_type == "path_log_change")
                ),
                "ForwardKernelKL/value": analytic_kl_mean.detach(),
                "ForwardKernelKL/local": local_kl_mean.detach(),
                "ForwardKernelKL/measured": zero.new_ones(()),
                "ForwardKernelTrustRegion/enabled": zero.new_ones(()),
                "ForwardKernelKL/clipped_fraction": clipped_fraction.detach(),
                "ForwardKernelKL/configured_bound": dual_mean.new_full((), self.configured_forward_kernel_kl_bound),
                "ForwardKernelKL/effective_bound": dual_mean.new_full((), self.forward_kernel_kl_bound),
                "ForwardKernelKL/action_chunk_multiplier": dual_mean.new_full(
                    (),
                    self.forward_kernel_kl_bound_action_chunk_multiplier
                ),
                "ForwardKernelPath/abs_log_change": (
                    path_l1_value.detach()
                    if self.forward_kernel_constraint_type == "path_log_change"
                    else zero.detach()
                ),
                "ForwardKernelPath/rms_log_change": path_l2_value.detach(),
                "ForwardKernelPath/mean_square_log_change": path_mean_square_value.detach(),
                "ForwardKernelPath/signed_log_change": signed_path_mean.detach(),
                "ForwardKernelPath/state_max": path_state_max.detach(),
                "ForwardKernelPath/num_samples": dual_mean.new_full(
                    (),
                    self.forward_kernel_path_num_samples
                ),
                "ForwardKernelPath/uses_batch_max": dual_mean.new_full(
                    (),
                    float(self.forward_kernel_path_state_reduction == "max")
                ),
                "ForwardKernelPath/uses_l2_penalty": dual_mean.new_full(
                    (),
                    float(self.forward_kernel_path_penalty == "l2")
                ),
                "Lagrange/alpha_forward_kernel_kl": self.policy.alpha_forward_kernel_kl.detach(),
                "Lagrange/forward_kernel_kl_loss": dual_loss.detach(),
            },
        )

    def _forward_primary_log_prob(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: torch.Tensor,
        current_log_prob: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        current_log_prob = _as_column(current_log_prob)
        if self.forward_kernel_kl_mode != "clipped":
            return current_log_prob
        detached_distribution = self.policy.destination_distribution(
            augmented,
            next_latent,
            detach_parameters=True,
        )
        detached_parameter_log_prob = _as_column(detached_distribution.log_prob(augmented.latent))
        return torch.where(gate, current_log_prob, detached_parameter_log_prob)

    def _reverse_primary_gate(self, kl_per_sample: torch.Tensor) -> torch.Tensor:
        if self.actor_kl_clip_mode != "clipped":
            return torch.ones_like(kl_per_sample, dtype=torch.bool)
        return (kl_per_sample <= self.kl_bound).detach()

    def _reverse_trust_region_penalty(
        self,
        kl_per_sample: torch.Tensor,
        gate: torch.Tensor,
        importance_weight: torch.Tensor,
    ) -> torch.Tensor:
        if self.actor_kl_clip_mode == "value":
            return kl_per_sample.new_zeros(())
        penalty = self.policy.alpha_kl.detach() * kl_per_sample
        if self.actor_kl_clip_mode == "clipped":
            penalty = torch.where(gate, torch.zeros_like(penalty), penalty)
        return (importance_weight.detach() * penalty).mean()

    def _sample_kl(
        self,
        batch: Mapping[str, Any],
        evaluation: DiffusionStepEvaluation,
    ) -> torch.Tensor:
        local = _as_column(self.local_kl(batch, evaluation))
        if self.kl_scope == "chain":
            return local * self.policy.diffusion_steps
        return local

    def _entropy_lower_bound(self, log_ratio: torch.Tensor) -> torch.Tensor:
        return -float(self.policy.diffusion_steps) * _as_column(log_ratio) + float(self.prior_entropy)

    def _importance_corrected_entropy_lower_bound(
        self,
        batch: Mapping[str, Any],
        log_ratio: torch.Tensor,
    ) -> torch.Tensor:
        log_ratio = _as_column(log_ratio)
        return (
            -self.chain_importance_weight(batch, log_ratio) * log_ratio
            + float(self.prior_entropy)
        )

    def _temperature_entropy_estimate(
        self,
        batch: Mapping[str, Any],
        path_entropy_lower_bound: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the configured latent or transformed entropy lower bound."""
        path_entropy_lower_bound = _as_column(path_entropy_lower_bound)
        action_log_det = self.temperature_action_log_det_estimate(
            batch,
            path_entropy_lower_bound,
        )
        temperature_entropy = path_entropy_lower_bound + action_log_det
        estimator = self.temperature_action_jacobian_estimator
        metrics = {
            "Entropy/path_lower_bound": path_entropy_lower_bound.mean().detach(),
            "Entropy/temperature_action_log_abs_det_jacobian": (
                action_log_det.mean().detach()
            ),
            "Entropy/transformed_lower_bound": (
                temperature_entropy.mean().detach()
            ),
            "Entropy/path_total_target": path_entropy_lower_bound.new_full(
                (),
                self.target_entropy
            ),
            "Entropy/temperature_jacobian_estimator_disabled": (
                path_entropy_lower_bound.new_full(
                    (),
                    float(estimator == "disabled")
                )
            ),
            "Entropy/temperature_jacobian_estimator_fresh_terminal_sample": (
                path_entropy_lower_bound.new_full(
                    (),
                    float(estimator == "fresh_terminal_sample")
                )
            ),
            "Entropy/temperature_jacobian_estimator_fresh_terminal_erf_gaussian": (
                path_entropy_lower_bound.new_full(
                    (),
                    float(estimator == "fresh_terminal_erf_gaussian")
                )
            ),
        }
        return temperature_entropy, metrics

    def _dual_kl(
        self,
        batch: Mapping[str, Any],
        local_kl: torch.Tensor,
    ) -> torch.Tensor:
        local_kl = _as_column(local_kl)
        weight = (
            self.chain_importance_weight(batch, local_kl)
            if self.kl_scope == "chain"
            else self.row_importance_weight(batch, local_kl)
        )
        return weight * local_kl

    def _trust_region_objective(
        self,
        primary_per_sample: torch.Tensor,
        kl_per_sample: torch.Tensor,
        importance_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if importance_weight is None:
            importance_weight = torch.ones_like(primary_per_sample)
        importance_weight = importance_weight.detach()
        if self.actor_kl_clip_mode == "value":
            return (importance_weight * primary_per_sample).mean()
        penalty = self.policy.alpha_kl.detach() * kl_per_sample
        if self.actor_kl_clip_mode == "full":
            return (importance_weight * (primary_per_sample + penalty)).mean()
        selected = torch.where(
            (kl_per_sample <= self.kl_bound).detach(),
            primary_per_sample,
            penalty,
        )
        return (importance_weight * selected).mean()

    def _dual_loss(
        self,
        entropy_estimate: torch.Tensor,
        kl_per_sample: torch.Tensor,
        *,
        entropy_metrics: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        entropy_mean = entropy_estimate.mean()
        entropy_gap = entropy_mean - self.temperature_target_entropy
        temperature_loss = entropy_estimate.new_zeros(())
        if self.update_entropy_lagrangian:
            # The optional log-coordinate objective has a non-vanishing
            # gradient with respect to log(alpha), independent of alpha.
            temperature_coordinate = self.policy.log_alpha_temp if self.use_log_dual_loss else self.policy.alpha_temp
            temperature_loss = temperature_coordinate * entropy_gap.detach()
        kl_loss = entropy_estimate.new_zeros(())
        if self.update_kl_lagrangian:
            # Minimizing in log(lambda) increases lambda when KL > bound.
            kl_coordinate = self.policy.log_alpha_kl if self.use_log_dual_loss else self.policy.alpha_kl
            kl_loss = kl_coordinate * (self.kl_bound - kl_per_sample.mean()).detach()
        metrics = {
            # Preserve these established keys as aliases for the statistic
            # that actually controls the temperature.
            "Entropy/lower_bound": entropy_mean.detach(),
            "Entropy/target": entropy_estimate.new_full(
                (),
                self.temperature_target_entropy
            ),
            "Entropy/path_target": entropy_estimate.new_full(
                (),
                self.path_target_entropy
            ),
            "Entropy/prior": entropy_estimate.new_full((), self.prior_entropy),
            "Entropy/prior_reference": entropy_estimate.new_full(
                (),
                self.target_prior_entropy
            ),
            "Entropy/gap": entropy_gap.detach(),
            "Entropy/temperature_estimate": entropy_mean.detach(),
            "Entropy/temperature_target": entropy_estimate.new_full(
                (),
                self.temperature_target_entropy
            ),
            "Entropy/temperature_gap": entropy_gap.detach(),
            "Lagrange/temperature": self.policy.alpha_temp.detach(),
            "Lagrange/temperature_loss": temperature_loss.detach(),
            "Lagrange/alpha_kl": self.policy.alpha_kl.detach(),
            "Lagrange/kl_loss": kl_loss.detach(),
            "Lagrange/use_log_dual_loss": entropy_estimate.new_full((), float(self.use_log_dual_loss)),
            "Policy/local_or_chain_kl": kl_per_sample.mean().detach(),
            "Policy/configured_kl_bound": entropy_estimate.new_full((), self.configured_kl_bound),
            "Policy/effective_kl_bound": entropy_estimate.new_full((), self.kl_bound),
            "Policy/kl_bound_action_chunk_multiplier": entropy_estimate.new_full(
                (),
                self.kl_bound_action_chunk_multiplier
            ),
        }
        if entropy_metrics is not None:
            metrics.update(entropy_metrics)
        return temperature_loss + kl_loss, metrics


class DAMDPPPO(_DiffusionTrustRegion, DiffusionAlgorithmBase):
    """DA-MDP:PPO with one of three non-overlapping path-gradient estimators."""

    uses_q_critic = False
    ENTROPY_ACTOR_LOSS_MODES: ClassVar[set[str]] = {
        "soft_advantage_fresh_forward",
        "soft_advantage_clipped_forward",
        "separate_path_loss",
    }
    LEGACY_ENTROPY_ACTOR_LOSS_MODE_ALIASES: ClassVar[dict[str, str]] = {
        "soft_advantage": "soft_advantage_clipped_forward",
        "on_policy": "separate_path_loss",
        "importance_sampled_active": "soft_advantage_clipped_forward",
    }

    def __init__(
        self,
        *args: Any,
        update_entropy_lagrangian: bool = True,
        use_log_temperature_dual_loss: bool = False,
        use_log_dual_loss: bool | None = None,
        target_entropy: float | None = None,
        target_entropy_factor: float | None = None,
        target_entropy_prior_std: float | None = 3.0,
        separate_entropy_loss: bool = False,
        entropy_actor_loss_mode: str | object | None = _DEFAULT_DA_PPO_ENTROPY_MODE,
        scale_entropy_loss_by_advantage_std: bool = True,
        update_kl_lagrangian: bool = False,
        kl_bound: float | None = None,
        scale_kl_bound_by_action_chunk_size: bool | str = "sqrt",
        kl_scope: str = "chain",
        forward_kernel_kl_mode: str = "disabled",
        forward_kernel_constraint_type: str = "kl",
        forward_kernel_kl_direction: str = "forward",
        forward_kernel_kl_bound: float | None = None,
        scale_forward_kernel_kl_bound_by_action_chunk_size: bool | str | None = None,
        forward_kernel_kl_scope: str | None = None,
        forward_kernel_path_num_samples: int = 1,
        forward_kernel_path_penalty: str = "l1",
        forward_kernel_path_state_reduction: str = "mean",
        update_forward_kernel_kl_lagrangian: bool = False,
        auxiliary_loss_alpha: float = 0.95,
        auxiliary_reward_weight: float = 1.0,
        auxiliary_feature_weight: float = 1.0,
        **kwargs: Any,
    ) -> None:
        # DA-MDP:PPO tunes its entropy temperature by default. Resolve the
        # public configuration to exactly one of the three non-overlapping
        # actor-gradient estimators. Historical names remain input aliases to
        # their closest corrected mode so archived manifests remain loadable.
        entropy_mode_was_defaulted = entropy_actor_loss_mode is _DEFAULT_DA_PPO_ENTROPY_MODE
        if separate_entropy_loss and not entropy_mode_was_defaulted and entropy_actor_loss_mode is not None:
            raise ValueError("Specify `entropy_actor_loss_mode` or the legacy `separate_entropy_loss` flag, not both.")
        if separate_entropy_loss:
            explicit_entropy_mode = "separate_path_loss"
        elif entropy_mode_was_defaulted:
            explicit_entropy_mode = "soft_advantage_fresh_forward"
        elif entropy_actor_loss_mode is None:
            # The old null mode reconstructed the current soft advantage and
            # used the stored, clipping-aware destination correction.
            explicit_entropy_mode = "soft_advantage_clipped_forward"
        else:
            requested_entropy_mode = str(entropy_actor_loss_mode).lower()
            explicit_entropy_mode = self.LEGACY_ENTROPY_ACTOR_LOSS_MODE_ALIASES.get(
                requested_entropy_mode,
                requested_entropy_mode,
            )
        if explicit_entropy_mode not in self.ENTROPY_ACTOR_LOSS_MODES:
            choices = ", ".join(sorted(self.ENTROPY_ACTOR_LOSS_MODES))
            raise ValueError(f"`entropy_actor_loss_mode` must be one of {choices}.")
        kwargs["use_policy_temperature"] = bool(update_entropy_lagrangian)
        kwargs["include_entropy_in_returns"] = True
        kwargs["entropy_reward_mode"] = "undiscounted"
        kwargs.setdefault("critic_auxiliary_alpha", auxiliary_loss_alpha)
        kwargs.setdefault(
            "critic_auxiliary_reward_weight",
            auxiliary_reward_weight,
        )
        kwargs.setdefault(
            "critic_auxiliary_feature_weight",
            auxiliary_feature_weight,
        )
        super().__init__(*args, **kwargs)
        self.update_entropy_lagrangian = bool(update_entropy_lagrangian)
        self.use_log_temperature_dual_loss = bool(use_log_temperature_dual_loss)
        # Keep the original temperature-specific option as an alias. Either
        # switch selects log-coordinate updates for every enabled positive
        # dual, including the optional PPO KL multiplier.
        resolved_log_dual_loss = (
            self.update_entropy_lagrangian
            if use_log_dual_loss is None
            else bool(use_log_dual_loss)
        )
        self.use_log_dual_loss = bool(
            resolved_log_dual_loss or self.use_log_temperature_dual_loss
        )
        if self.use_log_temperature_dual_loss and not self.update_entropy_lagrangian:
            raise ValueError("`use_log_temperature_dual_loss` requires `update_entropy_lagrangian: true`.")
        (
            self.path_target_entropy,
            self.target_entropy,
            self.prior_entropy,
            self.target_prior_entropy,
        ) = _target_entropy(
            target_entropy,
            self.policy,
            factor=target_entropy_factor,
            default_multiplier=8.0,
            target_entropy_prior_std=target_entropy_prior_std,
        )
        self.target_entropy_prior_std = target_entropy_prior_std
        self.temperature_target_entropy = float(self.target_entropy)
        self.separate_entropy_loss = explicit_entropy_mode == "separate_path_loss"
        self.entropy_actor_loss_mode = explicit_entropy_mode
        self.scale_entropy_loss_by_advantage_std = bool(scale_entropy_loss_by_advantage_std)
        self.update_kl_lagrangian = bool(update_kl_lagrangian)
        if self.use_log_dual_loss and not (
            self.update_entropy_lagrangian or self.update_kl_lagrangian or update_forward_kernel_kl_lagrangian
        ):
            raise ValueError("`use_log_dual_loss` requires at least one enabled entropy or KL Lagrangian update.")
        if kl_scope not in {"local", "chain"}:
            raise ValueError("`kl_scope` must be either 'local' or 'chain'.")
        self.kl_scope = str(kl_scope)
        resolved_kl_bound = self.desired_kl if kl_bound is None else kl_bound
        configured_kl_bound, effective_kl_bound, multiplier = _resolve_action_chunk_kl_bound(
            resolved_kl_bound,
            self.policy,
            scale_by_action_chunk_size=scale_kl_bound_by_action_chunk_size,
        )
        if self.update_kl_lagrangian and (
            effective_kl_bound is None or not math.isfinite(effective_kl_bound) or effective_kl_bound <= 0.0
        ):
            raise ValueError(
                "A positive `kl_bound` or `desired_kl` is required when `update_kl_lagrangian` is enabled."
            )
        self.configured_kl_bound = configured_kl_bound
        self.kl_bound = effective_kl_bound
        self.scale_kl_bound_by_action_chunk_size = scale_kl_bound_by_action_chunk_size
        self.kl_bound_action_chunk_multiplier = multiplier
        self._init_forward_kernel_trust_region(
            forward_kernel_kl_mode=forward_kernel_kl_mode,
            forward_kernel_constraint_type=forward_kernel_constraint_type,
            forward_kernel_kl_direction=forward_kernel_kl_direction,
            forward_kernel_kl_bound=forward_kernel_kl_bound,
            scale_forward_kernel_kl_bound_by_action_chunk_size=(scale_forward_kernel_kl_bound_by_action_chunk_size),
            forward_kernel_kl_scope=forward_kernel_kl_scope,
            forward_kernel_path_num_samples=forward_kernel_path_num_samples,
            forward_kernel_path_penalty=forward_kernel_path_penalty,
            forward_kernel_path_state_reduction=(forward_kernel_path_state_reduction),
            update_forward_kernel_kl_lagrangian=update_forward_kernel_kl_lagrangian,
        )

    def _actor_loss(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> ActorLossOutput:
        ratio = torch.exp(_as_column(evaluation.q_log_prob) - batch["old_q_log_prob"])
        loss_mask = batch["loss_mask"].to(ratio.dtype)
        forward_kl = self._forward_kernel_kl_terms(
            batch,
            augmented,
            evaluation,
            ratio,
            mask=loss_mask,
        )
        evaluation_p_log_prob = self._forward_primary_log_prob(
            augmented,
            batch.get("action"),
            evaluation.p_log_prob,
            forward_kl.gate,
        )
        entropy_mask = (~batch["termination"].bool()).to(batch["raw_env_reward"].dtype)
        temperature = self.soft_reward_temperature()
        shaped_env_reward = self.shaped_environment_reward(
            batch["raw_env_reward"],
            batch.get(
                "soft_box_penalty",
                torch.zeros_like(batch["raw_env_reward"]),
            ),
        )
        stored_log_ratio = (
            _as_column(evaluation.q_log_prob) - evaluation_p_log_prob
            if self.forward_kernel_kl_enabled
            else _as_column(evaluation.log_ratio)
        )
        if self.include_action_transform_jacobian:
            stored_terminal_log_det = self.terminal_action_log_det(
                augmented,
                batch["action"],
            )
        else:
            stored_terminal_log_det = torch.zeros_like(stored_log_ratio)
        stored_effective_log_ratio = stored_log_ratio - stored_terminal_log_det

        fresh_transition = None
        fresh_p_log_prob = None
        fresh_log_ratio = None
        fresh_effective_log_ratio = None
        fresh_terminal_log_det = None
        needs_fresh_actor_transition = self.entropy_actor_loss_mode in {
            "soft_advantage_fresh_forward",
            "separate_path_loss",
        }
        needs_fresh_temperature_transition = self.update_entropy_lagrangian
        if needs_fresh_actor_transition or needs_fresh_temperature_transition:
            # Mode 1 samples without reparameterization so its forward loss
            # contains only the direct destination-kernel derivative. Mode 3
            # reparameterizes the complete path loss through both kernels.
            # Mode 2 also takes a non-reparameterized current-policy sample
            # when automatic temperature tuning is active; that independent
            # sample is used only by the detached entropy constraint below.
            reverse_kernel = getattr(evaluation, "reverse_kernel", None)
            sample_kwargs = {} if reverse_kernel is None else {"reverse_kernel": reverse_kernel}
            # The current kernel has already been evaluated for the PPO ratio.
            # Draw fresh noise from it, preserving the independent entropy
            # estimator. Temperature-only samples never need an autograd graph.
            with nullcontext() if needs_fresh_actor_transition else torch.no_grad():
                fresh_transition = self.policy.sample_step(
                    augmented,
                    reparameterize=self.entropy_actor_loss_mode == "separate_path_loss",
                    **sample_kwargs,
                )
            fresh_p_log_prob = _as_column(fresh_transition.p_log_prob)
            if self.forward_kernel_kl_enabled:
                fresh_p_log_prob = self._forward_primary_log_prob(
                    augmented,
                    fresh_transition.next_latent,
                    fresh_p_log_prob,
                    forward_kl.gate,
                )
            fresh_log_ratio = (
                _as_column(fresh_transition.q_log_prob) - fresh_p_log_prob
                if self.forward_kernel_kl_enabled
                else _as_column(fresh_transition.log_ratio)
            )
            if self.include_action_transform_jacobian:
                fresh_terminal_log_det = self.terminal_action_log_det(
                    augmented,
                    fresh_transition.next_latent,
                )
            else:
                fresh_terminal_log_det = torch.zeros_like(fresh_log_ratio)
            fresh_effective_log_ratio = fresh_log_ratio - fresh_terminal_log_det

        if self.entropy_actor_loss_mode in {
            "soft_advantage_fresh_forward",
            "soft_advantage_clipped_forward",
        }:
            current_soft_reward = (
                shaped_env_reward
                - temperature * stored_effective_log_ratio
            )
            raw_advantage = batch["raw_actor_advantage"] - batch["old_soft_reward"] + current_soft_reward
        else:
            # Remove only the collected immediate path cost.  Adding the raw
            # environment reward back preserves the task reward at this row;
            # future rollout-time path costs inside GAE remain frozen.
            raw_advantage = (
                batch["raw_actor_advantage"]
                - batch["old_soft_reward"]
                + shaped_env_reward
            )

        if self.uses_timestep_importance_sampling:
            advantage_mean = raw_advantage.new_full((), self._full_advantage_mean)
            advantage_scale = (
                raw_advantage.new_full((), self._full_advantage_scale)
                if self.normalize_advantage_per_mini_batch
                else raw_advantage.new_ones(())
            )
        elif self.normalize_advantage_per_mini_batch:
            advantage_mean = raw_advantage.mean().detach()
            advantage_scale = raw_advantage.std(unbiased=False).detach() + 1.0e-8
        else:
            # Match DMERL DA-MDP:PPO exactly: disabling advantage
            # normalization skips only division by the standard deviation.
            # Minibatch centering remains active in both branches.
            advantage_mean = raw_advantage.mean().detach()
            advantage_scale = raw_advantage.new_ones(())
        actor_advantage = ((raw_advantage - advantage_mean) / advantage_scale).detach()

        clipped_ratio = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
        reverse_loss = -torch.minimum(
            ratio * actor_advantage,
            clipped_ratio * actor_advantage,
        )
        importance_weight = self.row_importance_weight(
            batch,
            reverse_loss,
        )
        reverse_loss = _mean_with_mask(
            reverse_loss,
            loss_mask,
            importance_weight,
        )

        active = ppo_active_gradient_mask(ratio, actor_advantage, self.clip_param)
        entropy_loss = reverse_loss.new_zeros(())
        destination_loss = reverse_loss.new_zeros(())
        entropy_denominator = (
            advantage_scale.detach() if self.scale_entropy_loss_by_advantage_std else advantage_scale.new_ones(())
        )
        destination_active = torch.zeros_like(active)
        if self.entropy_actor_loss_mode == "soft_advantage_fresh_forward":
            assert fresh_p_log_prob is not None
            destination_loss = _mean_with_mask(
                -temperature * fresh_p_log_prob / entropy_denominator,
                loss_mask,
                importance_weight,
            )
            destination_active = torch.ones_like(active)
        elif self.entropy_actor_loss_mode == "soft_advantage_clipped_forward":
            destination_loss = destination_ppo_loss(
                destination_log_prob=evaluation_p_log_prob,
                ratio=ratio,
                active_mask=active,
                temperature=temperature,
                entropy_discount=torch.ones_like(batch["gamma"]),
                entropy_mask=torch.ones_like(entropy_mask),
                advantage_scale=advantage_scale,
                sample_weight=loss_mask * importance_weight,
                normalization_weight=loss_mask,
            )
            destination_active = active
        else:
            assert fresh_effective_log_ratio is not None
            entropy_loss = _mean_with_mask(
                temperature
                * fresh_effective_log_ratio
                / entropy_denominator,
                loss_mask,
                importance_weight,
            )
        primary = reverse_loss + destination_loss + entropy_loss

        # Temperature tuning starts from latent path entropy, independently of
        # the actor's terminal correction. The configured estimator below adds
        # the action Jacobian once; using the effective ratio would count it
        # twice and would also change the meaning of the disabled estimator.
        entropy_log_ratio = (
            fresh_log_ratio
            if self.update_entropy_lagrangian
            else (
                fresh_log_ratio
                if fresh_log_ratio is not None
                else stored_log_ratio
            )
        )
        assert entropy_log_ratio is not None
        entropy_lower = -self.chain_importance_weight(
            batch, entropy_log_ratio
        ) * entropy_log_ratio + float(self.prior_entropy)
        temperature_entropy, temperature_entropy_metrics = (
            self._temperature_entropy_estimate(
                batch,
                entropy_lower,
            )
        )
        entropy_mean = temperature_entropy.mean()
        entropy_gap = entropy_mean - self.temperature_target_entropy
        temperature_loss = primary.new_zeros(())
        if self.update_entropy_lagrangian:
            if self.use_log_dual_loss:
                temperature_loss = self.policy.log_alpha_temp * entropy_gap.detach()
            else:
                temperature_loss = self.policy.alpha_temp * entropy_gap.detach()
        kl_mean = primary.new_zeros(())
        actor_kl_loss = primary.new_zeros(())
        kl_lagrangian_loss = primary.new_zeros(())
        if self.update_kl_lagrangian:
            local_kl = _as_column(self.local_kl(batch, evaluation))
            if self.kl_scope == "chain":
                kl_per_sample = self.chain_importance_weight(batch, local_kl) * local_kl
            else:
                kl_per_sample = self.row_importance_weight(batch, local_kl) * local_kl
            kl_mean = _mean_with_mask(kl_per_sample, loss_mask)
            actor_kl_loss = self.policy.alpha_kl.detach() * kl_mean
            assert self.kl_bound is not None
            kl_coordinate = self.policy.log_alpha_kl if self.use_log_dual_loss else self.policy.alpha_kl
            kl_lagrangian_loss = kl_coordinate * (self.kl_bound - kl_mean).detach()
        loss = (
            primary
            + temperature_loss
            + actor_kl_loss
            + kl_lagrangian_loss
            + forward_kl.actor_loss
            + forward_kl.dual_loss
        )
        clip_fraction = _mean_with_mask(
            ((ratio - 1.0).abs() > self.clip_param).float(),
            loss_mask,
            importance_weight,
        )
        return ActorLossOutput(
            loss=loss,
            metrics={
                "PPO/reverse_loss": reverse_loss.detach(),
                "PPO/destination_loss": destination_loss.detach(),
                "PPO/entropy_loss": entropy_loss.detach(),
                "Entropy/action_log_abs_det_jacobian": _mean_with_mask(
                    (
                        fresh_terminal_log_det
                        if fresh_terminal_log_det is not None
                        else stored_terminal_log_det
                    ),
                    loss_mask,
                    importance_weight,
                ).detach(),
                "PPO/clip_fraction": clip_fraction.detach(),
                "PPO/active_destination_fraction": _mean_with_mask(
                    destination_active.float(),
                    loss_mask,
                    importance_weight,
                ).detach(),
                "PPO/raw_advantage_mean": _mean_with_mask(
                    raw_advantage,
                    loss_mask,
                    importance_weight,
                ).detach(),
                "PPO/advantage_center": advantage_mean,
                "PPO/advantage_scale": advantage_scale,
                "PPO/entropy_mode_soft_advantage_fresh_forward": primary.new_full(
                    (),
                    float(self.entropy_actor_loss_mode == "soft_advantage_fresh_forward")
                ),
                "PPO/entropy_mode_soft_advantage_clipped_forward": primary.new_full(
                    (),
                    float(self.entropy_actor_loss_mode == "soft_advantage_clipped_forward")
                ),
                "PPO/entropy_mode_separate_path_loss": primary.new_full(
                    (),
                    float(self.entropy_actor_loss_mode == "separate_path_loss")
                ),
                "Entropy/lower_bound": entropy_mean.detach(),
                "Entropy/target": entropy_lower.new_full(
                    (),
                    self.temperature_target_entropy
                ),
                "Entropy/path_target": entropy_lower.new_full((), self.path_target_entropy),
                "Entropy/prior": entropy_lower.new_full((), self.prior_entropy),
                "Entropy/prior_reference": entropy_lower.new_full((), self.target_prior_entropy),
                "Entropy/gap": entropy_gap.detach(),
                "Entropy/temperature_estimate": entropy_mean.detach(),
                "Entropy/temperature_target": entropy_lower.new_full(
                    (),
                    self.temperature_target_entropy
                ),
                "Entropy/temperature_gap": entropy_gap.detach(),
                "Lagrange/temperature": temperature.detach(),
                "Lagrange/temperature_loss": temperature_loss.detach(),
                "Lagrange/alpha_kl": self.policy.alpha_kl.detach(),
                "Lagrange/actor_kl_loss": actor_kl_loss.detach(),
                "Lagrange/kl_loss": kl_lagrangian_loss.detach(),
                "Lagrange/use_log_dual_loss": primary.new_full((), float(self.use_log_dual_loss)),
                "Policy/local_or_chain_kl": kl_mean.detach(),
                "Policy/configured_kl_bound": primary.new_full((), self.configured_kl_bound or 0.0),
                "Policy/effective_kl_bound": primary.new_full((), self.kl_bound or 0.0),
                "Policy/kl_bound_action_chunk_multiplier": primary.new_full((), self.kl_bound_action_chunk_multiplier),
                **temperature_entropy_metrics,
                **forward_kl.metrics,
            },
        )


class DAMDPREPPO(_DiffusionTrustRegion, DiffusionAlgorithmBase):
    """DA-MDP:REPPO using reparameterized local reverse-kernel samples."""

    uses_q_critic = True

    def __init__(
        self,
        *args: Any,
        kl_bound: float | None = None,
        scale_kl_bound_by_action_chunk_size: bool | str = "sqrt",
        target_entropy: float | None = None,
        target_entropy_factor: float | None = None,
        target_entropy_prior_std: float | None = 3.0,
        update_entropy_lagrangian: bool = True,
        update_kl_lagrangian: bool = True,
        use_log_dual_loss: bool = False,
        use_clipped_objective: bool = True,
        actor_kl_clip_mode: str | None = None,
        kl_scope: str = "chain",
        forward_kernel_kl_mode: str = "disabled",
        forward_kernel_constraint_type: str = "kl",
        forward_kernel_kl_direction: str = "forward",
        forward_kernel_kl_bound: float | None = None,
        scale_forward_kernel_kl_bound_by_action_chunk_size: bool | str | None = None,
        forward_kernel_kl_scope: str | None = None,
        forward_kernel_path_num_samples: int = 1,
        forward_kernel_path_penalty: str = "l1",
        forward_kernel_path_state_reduction: str = "mean",
        update_forward_kernel_kl_lagrangian: bool = False,
        kl_estimator: str = "analytic",
        kl_num_samples: int = 4,
        guidance_mode: str | None = None,
        use_q_gradient_drift: bool | None = None,
        use_target_score_guidance: bool | None = None,
        use_prior_terminal_q_guidance: bool | None = None,
        langevin_guidance_schedule: str = "cosine",
        learn_langevin_guidance_schedule: bool = False,
        q_gradient_clip: float = 1.0e2,
        drift_output_clip: float = 1.0e4,
        reuse_current_reverse_kernel_evaluation: bool = False,
        **kwargs: Any,
    ) -> None:
        self.kl_estimator = str(kl_estimator).lower()
        if self.kl_estimator not in {"analytic", "sampled"}:
            raise ValueError("`kl_estimator` must be either 'analytic' or 'sampled'.")
        if isinstance(kl_num_samples, bool) or int(kl_num_samples) != kl_num_samples or int(kl_num_samples) < 1:
            raise ValueError(f"`kl_num_samples` must be a positive integer, got {kl_num_samples!r}.")
        self.kl_num_samples = int(kl_num_samples)
        policy = args[0] if args else kwargs.get("policy")
        if not hasattr(policy, "configure_q_gradient_drift"):
            raise TypeError("DAMDPREPPO requires a diffusion policy that supports Q-gradient drift configuration.")
        (
            self.guidance_mode,
            use_q_gradient_drift,
            use_target_score_guidance,
            use_prior_terminal_q_guidance,
        ) = _resolve_q_guidance_mode(
            guidance_mode,
            use_q_gradient_drift=use_q_gradient_drift,
            use_target_score_guidance=use_target_score_guidance,
            use_prior_terminal_q_guidance=use_prior_terminal_q_guidance,
            default_use_q_gradient_drift=True,
        )
        policy.configure_q_gradient_drift(
            enabled=use_q_gradient_drift,
            use_target_score_guidance=use_target_score_guidance,
            use_prior_terminal_q_guidance=use_prior_terminal_q_guidance,
            langevin_guidance_schedule=langevin_guidance_schedule,
            learn_langevin_guidance_schedule=learn_langevin_guidance_schedule,
            q_gradient_clip=q_gradient_clip,
            drift_output_clip=drift_output_clip,
        )
        self.use_q_gradient_drift = bool(use_q_gradient_drift)
        self.use_target_score_guidance = bool(use_target_score_guidance)
        self.use_prior_terminal_q_guidance = bool(
            use_prior_terminal_q_guidance
        )
        self.langevin_guidance_schedule = str(
            langevin_guidance_schedule
        ).lower()
        self.learn_langevin_guidance_schedule = bool(
            learn_langevin_guidance_schedule
        )
        self.q_gradient_clip = float(q_gradient_clip)
        self.drift_output_clip = float(drift_output_clip)
        if not isinstance(reuse_current_reverse_kernel_evaluation, bool):
            raise ValueError(
                "`reuse_current_reverse_kernel_evaluation` must be a boolean."
            )
        self.reuse_current_reverse_kernel_evaluation = (
            reuse_current_reverse_kernel_evaluation
        )
        kwargs["use_policy_temperature"] = True
        super().__init__(*args, **kwargs)
        self._init_diffusion_trust_region(
            kl_bound=kl_bound,
            scale_kl_bound_by_action_chunk_size=(scale_kl_bound_by_action_chunk_size),
            target_entropy=target_entropy,
            target_entropy_factor=target_entropy_factor,
            target_entropy_prior_std=target_entropy_prior_std,
            update_entropy_lagrangian=update_entropy_lagrangian,
            update_kl_lagrangian=update_kl_lagrangian,
            use_clipped_objective=use_clipped_objective,
            actor_kl_clip_mode=actor_kl_clip_mode,
            kl_scope=kl_scope,
            update_forward_kernel_kl_lagrangian=update_forward_kernel_kl_lagrangian,
            use_log_dual_loss=use_log_dual_loss,
            default_entropy_target_multiplier=8.0,
        )
        self._init_forward_kernel_trust_region(
            forward_kernel_kl_mode=forward_kernel_kl_mode,
            forward_kernel_constraint_type=forward_kernel_constraint_type,
            forward_kernel_kl_direction=forward_kernel_kl_direction,
            forward_kernel_kl_bound=forward_kernel_kl_bound,
            scale_forward_kernel_kl_bound_by_action_chunk_size=(scale_forward_kernel_kl_bound_by_action_chunk_size),
            forward_kernel_kl_scope=forward_kernel_kl_scope,
            forward_kernel_path_num_samples=forward_kernel_path_num_samples,
            forward_kernel_path_penalty=forward_kernel_path_penalty,
            forward_kernel_path_state_reduction=(forward_kernel_path_state_reduction),
            update_forward_kernel_kl_lagrangian=update_forward_kernel_kl_lagrangian,
        )

    def _actor_reverse_distribution(
        self,
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> DiagonalKernelDistribution:
        """Construct the actor sample distribution using the configured path."""
        if not self.reuse_current_reverse_kernel_evaluation:
            return self.policy.reverse_distribution(augmented)
        return self.policy.distribution_from_parameters(
            evaluation.q_loc,
            evaluation.q_scale,
        )

    def local_kl(
        self,
        batch: Mapping[str, Any],
        evaluation: DiffusionStepEvaluation | None = None,
    ) -> torch.Tensor:
        evaluation = self.evaluate_current_step(batch) if evaluation is None else evaluation
        if self.kl_estimator == "analytic":
            return super().local_kl(batch, evaluation)
        if self.consecutive_kl_direction == "forward":
            source_loc, source_scale = batch["old_q_mean"], batch["old_q_std"]
            target_loc, target_scale = evaluation.q_loc, evaluation.q_scale
        else:
            source_loc, source_scale = evaluation.q_loc, evaluation.q_scale
            target_loc, target_scale = batch["old_q_mean"], batch["old_q_std"]
        return sampled_diagonal_distribution_kl(
            self.policy.distribution_from_parameters(source_loc, source_scale),
            self.policy.distribution_from_parameters(target_loc, target_scale),
            num_samples=self.kl_num_samples,
        )

    def _actor_loss(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> ActorLossOutput:
        local_kl = _as_column(self.local_kl(batch, evaluation))
        policy_kl = local_kl * self.policy.diffusion_steps if self.kl_scope == "chain" else local_kl
        forward_kl = self._forward_kernel_kl_terms(
            batch,
            augmented,
            evaluation,
            evaluation.p_log_prob,
        )
        if self.forward_kernel_kl_enabled:
            reverse_gate = self._reverse_primary_gate(policy_kl)
            current_q = self._actor_reverse_distribution(
                augmented,
                evaluation,
            )
            gated_q = self.policy.distribution_with_gradient_gate(
                current_q,
                reverse_gate,
            )
            next_latent = gated_q.rsample()
            entropy_q_log_prob = gated_q.log_prob(next_latent)
            current_p = self.policy.destination_distribution(augmented, next_latent)
            p_log_prob = self._forward_primary_log_prob(
                augmented,
                next_latent,
                current_p.log_prob(augmented.latent),
                forward_kl.gate,
            )
            log_ratio = _as_column(entropy_q_log_prob) - p_log_prob
            q_value = self.policy.q_value(augmented, next_latent)
            terminal_log_det = self.terminal_action_log_det(
                augmented,
                next_latent,
            )
            primary = (
                self.value_scale_temperature()
                * (log_ratio - terminal_log_det)
                - q_value
            )
            importance_weight = self.row_importance_weight(batch, primary)
            policy_loss = (
                (importance_weight.detach() * primary).mean()
                + self._reverse_trust_region_penalty(
                    policy_kl,
                    reverse_gate,
                    importance_weight,
                )
                + forward_kl.actor_loss
            )
        else:
            current_q = self._actor_reverse_distribution(
                augmented,
                evaluation,
            )
            next_latent = current_q.rsample()
            entropy_q_log_prob = current_q.log_prob(next_latent)
            current_p = self.policy.destination_distribution(
                augmented,
                next_latent,
            )
            log_ratio = _as_column(entropy_q_log_prob) - current_p.log_prob(
                augmented.latent
            )
            q_value = self.policy.q_value(augmented, next_latent)
            terminal_log_det = self.terminal_action_log_det(
                augmented,
                next_latent,
            )
            primary = (
                self.value_scale_temperature()
                * (log_ratio - terminal_log_det)
                - q_value
            )
            importance_weight = self.row_importance_weight(batch, primary)
            policy_loss = self._trust_region_objective(
                primary,
                policy_kl,
                importance_weight,
            )
        entropy_lower = self._importance_corrected_entropy_lower_bound(
            batch,
            log_ratio,
        )
        temperature_entropy, temperature_entropy_metrics = (
            self._temperature_entropy_estimate(
                batch,
                entropy_lower,
            )
        )
        dual_kl = self._dual_kl(batch, local_kl)
        dual_loss, dual_metrics = self._dual_loss(
            temperature_entropy,
            dual_kl,
            entropy_metrics=temperature_entropy_metrics,
        )
        return ActorLossOutput(
            policy_loss + dual_loss + forward_kl.dual_loss,
            {
                "REPPO/policy_loss": policy_loss.detach(),
                "REPPO/q_value": (importance_weight * q_value).mean().detach(),
                "REPPO/log_path_ratio": (importance_weight * log_ratio).mean().detach(),
                "Entropy/action_log_abs_det_jacobian": (
                    self.chain_importance_weight(batch, terminal_log_det)
                    * terminal_log_det
                ).mean().detach(),
                "REPPO/reuse_current_reverse_kernel_evaluation": primary.new_full(
                    (),
                    float(self.reuse_current_reverse_kernel_evaluation)
                ),
                **self.policy.diffusion.q_gradient_drift_metrics(),
                **dual_metrics,
                **forward_kl.metrics,
            },
        )


class DAMDPWPO(_DiffusionTrustRegion, DiffusionAlgorithmBase):
    """DA-MDP:WPO with current-policy score locations."""

    uses_q_critic = True
    DEFAULT_FINAL_ACTION_CLIP: ClassVar[float] = 0.999

    def __init__(
        self,
        *args: Any,
        kl_bound: float | None = None,
        scale_kl_bound_by_action_chunk_size: bool | str = "sqrt",
        target_entropy: float | None = None,
        target_entropy_factor: float | None = None,
        target_entropy_prior_std: float | None = 3.0,
        update_entropy_lagrangian: bool = True,
        update_kl_lagrangian: bool = True,
        use_log_dual_loss: bool = False,
        use_clipped_objective: bool = True,
        actor_kl_clip_mode: str | None = None,
        kl_scope: str = "chain",
        forward_kernel_kl_mode: str = "disabled",
        forward_kernel_constraint_type: str = "kl",
        forward_kernel_kl_direction: str = "forward",
        forward_kernel_kl_bound: float | None = None,
        scale_forward_kernel_kl_bound_by_action_chunk_size: bool | str | None = None,
        forward_kernel_kl_scope: str | None = None,
        forward_kernel_path_num_samples: int = 1,
        forward_kernel_path_penalty: str = "l1",
        forward_kernel_path_state_reduction: str = "mean",
        update_forward_kernel_kl_lagrangian: bool = False,
        guidance_mode: str | None = None,
        use_q_gradient_drift: bool | None = None,
        use_target_score_guidance: bool | None = None,
        use_prior_terminal_q_guidance: bool | None = None,
        langevin_guidance_schedule: str = "cosine",
        learn_langevin_guidance_schedule: bool = False,
        q_gradient_clip: float = 1.0e2,
        drift_output_clip: float = 1.0e4,
        gaussian_fisher_preconditioning: bool = False,
        fisher_delta_epsilon: float = 1.0e-6,
        fisher_variance_epsilon: float = 1.0e-6,
        fisher_diagonal_epsilon: float = 1.0e-8,
        fisher_correlation_epsilon: float = 1.0e-5,
        fisher_relative_damping: float = 1.0e-4,
        fisher_determinant_epsilon: float = 1.0e-8,
        fisher_max_preconditioner: float = 1.0e4,
        **kwargs: Any,
    ) -> None:
        if "actor_sampling_policy" in kwargs:
            raise ValueError(
                "`actor_sampling_policy` has been removed; DA-MDP:WPO always samples current-policy score locations."
            )
        policy = args[0] if args else kwargs.get("policy")
        if not hasattr(policy, "configure_q_gradient_drift"):
            raise TypeError(
                "DAMDPWPO requires a diffusion policy that supports Q-gradient drift configuration."
            )
        if not getattr(policy, "_final_action_clip_was_explicit", True):
            # Apply before the base constructor makes frozen rollout snapshots.
            policy.final_action_clip = self.DEFAULT_FINAL_ACTION_CLIP
        (
            self.guidance_mode,
            use_q_gradient_drift,
            use_target_score_guidance,
            use_prior_terminal_q_guidance,
        ) = _resolve_q_guidance_mode(
            guidance_mode,
            use_q_gradient_drift=use_q_gradient_drift,
            use_target_score_guidance=use_target_score_guidance,
            use_prior_terminal_q_guidance=use_prior_terminal_q_guidance,
            default_use_q_gradient_drift=False,
        )
        policy.configure_q_gradient_drift(
            enabled=use_q_gradient_drift,
            use_target_score_guidance=use_target_score_guidance,
            use_prior_terminal_q_guidance=use_prior_terminal_q_guidance,
            langevin_guidance_schedule=langevin_guidance_schedule,
            learn_langevin_guidance_schedule=learn_langevin_guidance_schedule,
            q_gradient_clip=q_gradient_clip,
            drift_output_clip=drift_output_clip,
        )
        self.use_q_gradient_drift = bool(use_q_gradient_drift)
        self.use_target_score_guidance = bool(use_target_score_guidance)
        self.use_prior_terminal_q_guidance = bool(
            use_prior_terminal_q_guidance
        )
        self.langevin_guidance_schedule = str(
            langevin_guidance_schedule
        ).lower()
        self.learn_langevin_guidance_schedule = bool(
            learn_langevin_guidance_schedule
        )
        self.q_gradient_clip = float(q_gradient_clip)
        self.drift_output_clip = float(drift_output_clip)
        kwargs["use_policy_temperature"] = True
        super().__init__(*args, **kwargs)
        # Paired q/p kernels may share their transition coefficient. WPO
        # differentiates both scores through the policy's kernel API, which
        # already implements shared-edge and shifted-endpoint indexing.
        if self.policy.diffusion.reuse_terminal_diffusion_coefficient:
            raise ValueError(
                "DA-MDP:WPO requires an independent terminal coefficient; set "
                "`reuse_terminal_diffusion_coefficient: false`."
            )
        self._init_diffusion_trust_region(
            kl_bound=kl_bound,
            scale_kl_bound_by_action_chunk_size=(scale_kl_bound_by_action_chunk_size),
            target_entropy=target_entropy,
            target_entropy_factor=target_entropy_factor,
            target_entropy_prior_std=target_entropy_prior_std,
            update_entropy_lagrangian=update_entropy_lagrangian,
            update_kl_lagrangian=update_kl_lagrangian,
            use_clipped_objective=use_clipped_objective,
            actor_kl_clip_mode=actor_kl_clip_mode,
            kl_scope=kl_scope,
            update_forward_kernel_kl_lagrangian=update_forward_kernel_kl_lagrangian,
            use_log_dual_loss=use_log_dual_loss,
        )
        self._init_forward_kernel_trust_region(
            forward_kernel_kl_mode=forward_kernel_kl_mode,
            forward_kernel_constraint_type=forward_kernel_constraint_type,
            forward_kernel_kl_direction=forward_kernel_kl_direction,
            forward_kernel_kl_bound=forward_kernel_kl_bound,
            scale_forward_kernel_kl_bound_by_action_chunk_size=(scale_forward_kernel_kl_bound_by_action_chunk_size),
            forward_kernel_kl_scope=forward_kernel_kl_scope,
            forward_kernel_path_num_samples=forward_kernel_path_num_samples,
            forward_kernel_path_penalty=forward_kernel_path_penalty,
            forward_kernel_path_state_reduction=(forward_kernel_path_state_reduction),
            update_forward_kernel_kl_lagrangian=update_forward_kernel_kl_lagrangian,
        )
        self.gaussian_fisher_preconditioning = bool(gaussian_fisher_preconditioning)
        if self.gaussian_fisher_preconditioning:
            if self.policy.diffusion.use_beta_diffusion:
                raise ValueError(
                    "`gaussian_fisher_preconditioning` is specific to Gaussian kernels and "
                    "must be false for bounded Beta diffusion."
                )
            if not hasattr(self.policy, "configure_wpo_fisher_preconditioning"):
                raise TypeError(
                    "Gaussian WPO Fisher preconditioning requires a diffusion policy that exposes kernel coordinates."
                )
            self.policy.configure_wpo_fisher_preconditioning(
                delta_epsilon=fisher_delta_epsilon,
                variance_epsilon=fisher_variance_epsilon,
                diagonal_epsilon=fisher_diagonal_epsilon,
                correlation_epsilon=fisher_correlation_epsilon,
                relative_damping=fisher_relative_damping,
                determinant_epsilon=fisher_determinant_epsilon,
                max_preconditioner=fisher_max_preconditioner,
            )

    def _actor_loss(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> ActorLossOutput:
        local_kl = _as_column(self.local_kl(batch, evaluation))
        policy_kl = local_kl * self.policy.diffusion_steps if self.kl_scope == "chain" else local_kl
        forward_kl = self._forward_kernel_kl_terms(
            batch,
            augmented,
            evaluation,
            evaluation.p_log_prob,
        )
        # Match the executable WPO update: evaluate score matching at samples
        # drawn from the current reverse kernel. The sample is detached below,
        # so this selects score locations without adding a pathwise gradient.
        sampling_transition = self.policy.sample_step(augmented)
        action = sampling_transition.next_latent.detach().requires_grad_(True)
        scores = self.policy.action_scores(
            augmented,
            action,
            create_graph=True,
            wpo_fisher_preconditioning=self.gaussian_fisher_preconditioning,
        )
        q_value = self.policy.q_value(augmented, scores.next_latent)
        q_gradient = torch.autograd.grad(
            q_value.sum(),
            scores.next_latent,
            create_graph=False,
            retain_graph=True,
        )[0]
        if self.include_action_transform_jacobian:
            terminal_log_det = self.terminal_action_log_det(
                augmented,
                scores.next_latent,
            )
            action_log_det_score = torch.autograd.grad(
                terminal_log_det.sum(),
                scores.next_latent,
                create_graph=False,
                retain_graph=True,
            )[0]
        else:
            terminal_log_det = scores.next_latent.new_zeros(
                (*scores.next_latent.shape[:-1], 1)
            )
            action_log_det_score = torch.zeros_like(scores.next_latent)
        residual = paper_wpo_residual(
            scores.q_score,
            scores.p_score,
            q_gradient,
            self.value_scale_temperature(),
            action_log_det_score,
        )
        if self.forward_kernel_kl_enabled:
            reverse_gate = self._reverse_primary_gate(policy_kl)
            tracked_q_score = torch.where(
                reverse_gate,
                scores.q_score,
                scores.q_score.detach(),
            )
            tracked_p_score = torch.where(
                forward_kl.gate,
                scores.p_score,
                scores.p_score.detach(),
            )
        else:
            tracked_q_score = scores.q_score
            tracked_p_score = scores.p_score
        tracked_score = tracked_q_score - tracked_p_score
        primary_per_sample = (residual.detach() * tracked_score).sum(dim=-1, keepdim=True)

        importance_weight = self.row_importance_weight(
            batch,
            primary_per_sample,
        )
        if self.forward_kernel_kl_enabled:
            policy_loss = (
                (importance_weight.detach() * primary_per_sample).mean()
                + self._reverse_trust_region_penalty(
                    policy_kl,
                    reverse_gate,
                    importance_weight,
                )
                + forward_kl.actor_loss
            )
        else:
            policy_loss = self._trust_region_objective(
                primary_per_sample,
                policy_kl,
                importance_weight,
            )
        current_entropy_transition = self.policy.sample_step(
            augmented,
            reparameterize=True,
        )
        entropy_lower = self._importance_corrected_entropy_lower_bound(
            batch,
            current_entropy_transition.log_ratio,
        )
        temperature_entropy, temperature_entropy_metrics = (
            self._temperature_entropy_estimate(
                batch,
                entropy_lower,
            )
        )
        dual_kl = self._dual_kl(batch, local_kl)
        dual_loss, dual_metrics = self._dual_loss(
            temperature_entropy,
            dual_kl,
            entropy_metrics=temperature_entropy_metrics,
        )
        return ActorLossOutput(
            policy_loss + dual_loss + forward_kl.dual_loss,
            {
                "WPO/policy_loss": policy_loss.detach(),
                "WPO/residual_norm": (importance_weight.view(-1) * residual.norm(dim=-1)).mean().detach(),
                "WPO/q_gradient_norm": (importance_weight.view(-1) * q_gradient.norm(dim=-1)).mean().detach(),
                "Entropy/action_log_abs_det_jacobian": (
                    self.chain_importance_weight(batch, terminal_log_det)
                    * terminal_log_det
                ).mean().detach(),
                "WPO/gaussian_fisher_preconditioning": primary_per_sample.new_full(
                    (),
                    float(self.gaussian_fisher_preconditioning)
                ),
                **(self.policy.diffusion.wpo_fisher_metrics() if self.gaussian_fisher_preconditioning else {}),
                **dual_metrics,
                **forward_kl.metrics,
            },
        )


__all__ = [
    "DAMDPPPO",
    "DAMDPREPPO",
    "DAMDPWPO",
]
