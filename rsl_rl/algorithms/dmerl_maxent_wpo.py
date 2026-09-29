# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""DMERL-style maximum-entropy Wasserstein policy optimization."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.distributions import kl_divergence

from rsl_rl.networks import TanhNormal

from .reppo import REPPO
from .wpo_regularization import (
    PFAU_MEAN_KL_COEFFICIENT,
    PFAU_STD_KL_COEFFICIENT,
    decoupled_gaussian_kl_parts,
    pfau_soft_kl_loss,
)


POLICY_KL_ESTIMATORS = {"k1", "k3", "analytic"}
ACTOR_KL_CLIP_MODES = {"clipped", "full"}
POLICY_KL_K3_MAX_LOG_RATIO = 20.0


def dmerl_wpo_residual(
    policy_action_grad: torch.Tensor,
    q_action_grad: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Return the action-score residual from Eq. 4 of the DA-MDP paper."""
    return temperature.detach() * policy_action_grad - q_action_grad.detach()


def select_dmerl_actor_loss(
    wpo_loss: torch.Tensor,
    policy_kl: torch.Tensor,
    kl_multiplier: torch.Tensor,
    kl_bound: float,
    actor_kl_clip_mode: str,
    reduce_kl: bool,
) -> torch.Tensor:
    """Combine the WPO and trust-region terms using DMERL's branch rule."""
    kl_penalty = float(reduce_kl) * kl_multiplier.detach() * policy_kl
    if actor_kl_clip_mode == "full":
        return wpo_loss + kl_penalty
    if actor_kl_clip_mode == "clipped":
        return torch.where((policy_kl < kl_bound).detach(), wpo_loss, kl_penalty)
    allowed_modes = ", ".join(sorted(ACTOR_KL_CLIP_MODES))
    raise ValueError(
        f"`actor_kl_clip_mode` has to be one of {allowed_modes}, got {actor_kl_clip_mode!r}."
    )


class DMERLMaxEntWPO(REPPO):
    """Maximum-entropy WPO actor update ported from DMERL's JAX implementation.

    REPPO still owns rollout collection, soft returns, critic updates, and the
    frozen rollout policy. This class replaces only the actor objective with
    the action-score loss and separate KL trust region used by DMERL.
    """

    def __init__(
        self,
        *args,
        kl_bound: float = 0.05,
        kl_num_samples: int = 16,
        kl_estimator: str = "analytic",
        num_wpo_action_samples: int = 1,
        action_clip_value: float = 0.999,
        reverse_kl: bool = False,
        actor_kl_clip_mode: str = "clipped",
        reduce_kl: bool = True,
        use_pfau_kl_regularization: bool = False,
        pfau_mean_kl_coefficient: float = PFAU_MEAN_KL_COEFFICIENT,
        pfau_std_kl_coefficient: float = PFAU_STD_KL_COEFFICIENT,
        disable_wpo_fisher_preconditioning: bool = False,
        update_entropy_lagrangian: bool = True,
        update_kl_lagrangian: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        if kl_bound <= 0.0:
            raise ValueError(f"`kl_bound` has to be > 0, got {kl_bound}.")
        if kl_num_samples < 1:
            raise ValueError(f"`kl_num_samples` has to be >= 1, got {kl_num_samples}.")
        if num_wpo_action_samples < 1:
            raise ValueError(
                "`num_wpo_action_samples` has to be >= 1, "
                f"got {num_wpo_action_samples}."
            )
        if kl_estimator not in POLICY_KL_ESTIMATORS:
            allowed_estimators = ", ".join(sorted(POLICY_KL_ESTIMATORS))
            raise ValueError(
                f"`kl_estimator` has to be one of {allowed_estimators}, got {kl_estimator!r}."
            )
        if actor_kl_clip_mode not in ACTOR_KL_CLIP_MODES:
            allowed_modes = ", ".join(sorted(ACTOR_KL_CLIP_MODES))
            raise ValueError(
                f"`actor_kl_clip_mode` has to be one of {allowed_modes}, "
                f"got {actor_kl_clip_mode!r}."
            )
        if pfau_mean_kl_coefficient < 0.0:
            raise ValueError(
                "`pfau_mean_kl_coefficient` has to be >= 0, got "
                f"{pfau_mean_kl_coefficient}."
            )
        if pfau_std_kl_coefficient < 0.0:
            raise ValueError(
                "`pfau_std_kl_coefficient` has to be >= 0, got "
                f"{pfau_std_kl_coefficient}."
            )
        if not (0.0 < action_clip_value <= 1.0):
            raise ValueError(
                f"`action_clip_value` has to be in (0, 1], got {action_clip_value}."
            )

        self.kl_bound = float(kl_bound)
        self.kl_num_samples = int(kl_num_samples)
        self.kl_estimator = kl_estimator
        self.num_wpo_action_samples = int(num_wpo_action_samples)
        self.action_clip_value = float(action_clip_value)
        self.reverse_kl = bool(reverse_kl)
        self.actor_kl_clip_mode = actor_kl_clip_mode
        self.reduce_kl = bool(reduce_kl)
        self.use_pfau_kl_regularization = bool(use_pfau_kl_regularization)
        self.pfau_mean_kl_coefficient = float(pfau_mean_kl_coefficient)
        self.pfau_std_kl_coefficient = float(pfau_std_kl_coefficient)
        self.disable_wpo_fisher_preconditioning = bool(
            disable_wpo_fisher_preconditioning
        )
        self.update_entropy_lagrangian = bool(update_entropy_lagrangian)
        self.update_kl_lagrangian = bool(update_kl_lagrangian)
        self._set_policy_wpo_preconditioning(
            not self.disable_wpo_fisher_preconditioning
        )

    def _set_policy_wpo_preconditioning(self, enabled: bool) -> None:
        for policy in (self.policy, self.old_policy):
            if hasattr(policy, "set_wpo_fisher_preconditioning"):
                policy.set_wpo_fisher_preconditioning(enabled)

    def _action_gradient(
        self,
        values: torch.Tensor,
        actions: torch.Tensor,
        *,
        create_graph: bool,
    ) -> torch.Tensor:
        return torch.autograd.grad(
            values.sum(),
            actions,
            create_graph=create_graph,
            retain_graph=True,
        )[0]

    def _clip_distribution_actions(
        self,
        actions: torch.Tensor,
        distribution,
    ) -> torch.Tensor:
        if hasattr(distribution, "_mean_offset") and hasattr(distribution, "_scale"):
            offset = torch.as_tensor(
                distribution._mean_offset,
                dtype=actions.dtype,
                device=actions.device,
            )
            half_range = torch.as_tensor(
                distribution._scale,
                dtype=actions.dtype,
                device=actions.device,
            )
        else:
            lower_bound = float(getattr(self.policy, "action_lower_bound", -1.0))
            upper_bound = float(getattr(self.policy, "action_upper_bound", 1.0))
            if upper_bound <= lower_bound:
                raise ValueError(
                    "Policy action upper bound must be greater than its lower bound."
                )
            offset = actions.new_tensor(0.5 * (upper_bound + lower_bound))
            half_range = actions.new_tensor(0.5 * (upper_bound - lower_bound))
        lower = offset - self.action_clip_value * half_range
        upper = offset + self.action_clip_value * half_range
        return torch.minimum(torch.maximum(actions, lower), upper)

    def _analytic_policy_kl(
        self,
        predicted_policy,
        old_policy_distribution,
    ) -> torch.Tensor:
        if self.reverse_kl:
            source_distribution = predicted_policy
            target_distribution = old_policy_distribution
        else:
            source_distribution = old_policy_distribution
            target_distribution = predicted_policy
        source_base = getattr(source_distribution, "base_dist", source_distribution)
        target_base = getattr(target_distribution, "base_dist", target_distribution)
        return kl_divergence(source_base, target_base).sum(dim=-1)

    def _sampled_policy_kl_estimates(
        self,
        predicted_policy,
        old_policy_distribution,
    ) -> dict[str, torch.Tensor]:
        if self.reverse_kl:
            actions = predicted_policy.rsample((self.kl_num_samples,))
            actions = self._clip_distribution_actions(actions, predicted_policy)
            current_log_prob = predicted_policy.log_prob(actions).sum(dim=-1)
            old_log_prob = old_policy_distribution.log_prob(actions).sum(dim=-1)
            log_density_ratio = old_log_prob - current_log_prob
        else:
            with torch.no_grad():
                actions = old_policy_distribution.sample((self.kl_num_samples,))
                actions = self._clip_distribution_actions(
                    actions,
                    old_policy_distribution,
                )
                old_log_prob = old_policy_distribution.log_prob(actions).sum(dim=-1)
            current_log_prob = predicted_policy.log_prob(actions).sum(dim=-1)
            log_density_ratio = current_log_prob - old_log_prob

        k3_log_ratio = log_density_ratio.clamp_max(POLICY_KL_K3_MAX_LOG_RATIO)
        return {
            "k1": (-log_density_ratio).mean(dim=0),
            "k3": (
                torch.expm1(k3_log_ratio) - k3_log_ratio
            ).mean(dim=0),
            "k3_clipped_fraction": (
                log_density_ratio > POLICY_KL_K3_MAX_LOG_RATIO
            ).float().mean(dim=0),
        }

    def _policy_kl_estimates(
        self,
        predicted_policy,
        old_policy_distribution,
    ) -> dict[str, torch.Tensor]:
        estimates = self._sampled_policy_kl_estimates(
            predicted_policy,
            old_policy_distribution,
        )
        estimates["analytic"] = self._analytic_policy_kl(
            predicted_policy,
            old_policy_distribution,
        )
        return estimates

    def _dual_losses(
        self,
        entropy: torch.Tensor,
        policy_kl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        temperature_loss = torch.zeros((), device=self.device)
        if self.update_entropy_lagrangian:
            temperature_loss = self.policy.alpha_temp * (
                entropy.mean() - self.target_entropy
            ).detach()

        kl_lagrangian_loss = torch.zeros((), device=self.device)
        if self.update_kl_lagrangian and not self.use_pfau_kl_regularization:
            kl_lagrangian_loss = -self.policy.alpha_kl * (
                policy_kl.mean() - self.kl_bound
            ).detach()
        return temperature_loss, kl_lagrangian_loss

    def _sample_score_actions_and_entropy(
        self,
        predicted_policy,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        sample_shape = torch.Size([self.num_wpo_action_samples])
        if isinstance(predicted_policy, TanhNormal):
            actions, pre_tanh = predicted_policy.rsample_with_pre_tanh(sample_shape)
            entropy = -predicted_policy.log_prob_from_pre_tanh(pre_tanh).sum(
                dim=-1
            ).mean(dim=0)
            return actions, entropy, pre_tanh

        actions = predicted_policy.rsample(sample_shape)
        entropy = -predicted_policy.log_prob(actions).sum(dim=-1).mean(dim=0)
        return actions, entropy, None

    def update_actor(self, minibatch: dict) -> dict:
        obs_batch = minibatch["obs_batch"]
        hidden_states_batch = minibatch["hidden_states_batch"]
        masks_batch = minibatch["masks_batch"]

        conventional_kl_policy = None
        if self.use_pfau_kl_regularization:
            preconditioning_enabled = bool(
                getattr(self.policy, "wpo_fisher_preconditioning_enabled", False)
            )
            if hasattr(self.policy, "set_wpo_fisher_preconditioning"):
                self.policy.set_wpo_fisher_preconditioning(False)
            try:
                self._policy_act(
                    self.policy,
                    obs_batch,
                    hidden_states_batch,
                    masks_batch,
                )
                conventional_kl_policy = self.policy.distribution
            finally:
                if hasattr(self.policy, "set_wpo_fisher_preconditioning"):
                    self.policy.set_wpo_fisher_preconditioning(
                        preconditioning_enabled
                    )

        self._policy_act(self.policy, obs_batch, hidden_states_batch, masks_batch)
        predicted_policy = self.policy.distribution
        raw_score_actions, entropy, raw_score_pre_tanh = (
            self._sample_score_actions_and_entropy(predicted_policy)
        )
        score_pre_tanh = None
        if raw_score_pre_tanh is not None:
            latent_clip_value = torch.atanh(
                raw_score_pre_tanh.new_tensor(self.action_clip_value)
            )
            score_pre_tanh = raw_score_pre_tanh.clamp(
                -latent_clip_value,
                latent_clip_value,
            ).detach()
            clipped_score_actions = predicted_policy.action_from_pre_tanh(
                score_pre_tanh
            )
        else:
            clipped_score_actions = self._clip_distribution_actions(
                raw_score_actions,
                predicted_policy,
            )
        score_action_clip_fraction = (
            clipped_score_actions != raw_score_actions
        ).float().mean()
        score_actions = clipped_score_actions.detach().requires_grad_(True)

        with torch.no_grad():
            self._policy_act(
                self.old_policy,
                obs_batch,
                hidden_states_batch,
                masks_batch,
            )
        old_policy_distribution = self.old_policy.distribution
        policy_kl_estimates = self._policy_kl_estimates(
            predicted_policy,
            old_policy_distribution,
        )
        policy_kl = policy_kl_estimates[self.kl_estimator]
        if conventional_kl_policy is not None:
            mean_kl, std_kl = decoupled_gaussian_kl_parts(
                old_policy_distribution,
                conventional_kl_policy,
            )
            separate_kl_loss = pfau_soft_kl_loss(
                mean_kl,
                std_kl,
                self.pfau_mean_kl_coefficient,
                self.pfau_std_kl_coefficient,
            )
        else:
            mean_kl = policy_kl.new_zeros(policy_kl.shape)
            std_kl = policy_kl.new_zeros(policy_kl.shape)
            separate_kl_loss = policy_kl.new_zeros(policy_kl.shape)

        if score_pre_tanh is None:
            log_prob = predicted_policy.log_prob(score_actions).sum(dim=-1)
            policy_action_grad = self._action_gradient(
                log_prob,
                score_actions,
                create_graph=True,
            )
        else:
            policy_action_grad = predicted_policy.action_score_from_pre_tanh(
                score_pre_tanh
            )

        self._set_critic_grad(False)
        try:
            q_values = self._evaluate_sampled_action_values(
                obs_batch,
                score_actions,
                hidden_states_batch,
                masks_batch,
            )
            q_action_grad = self._action_gradient(
                q_values,
                score_actions,
                create_graph=False,
            ).detach()

            residual = dmerl_wpo_residual(
                policy_action_grad,
                q_action_grad,
                self.policy.alpha_temp,
            )
            per_sample_wpo_loss = (
                residual.detach() * policy_action_grad
            ).sum(dim=-1)
            if self.use_pfau_kl_regularization:
                per_sample_policy_loss = per_sample_wpo_loss + separate_kl_loss
            else:
                per_sample_policy_loss = select_dmerl_actor_loss(
                    per_sample_wpo_loss,
                    policy_kl,
                    self.policy.alpha_kl,
                    self.kl_bound,
                    self.actor_kl_clip_mode,
                    self.reduce_kl,
                )
            policy_loss = per_sample_policy_loss.mean()

            temperature_loss, kl_lagrangian_loss = self._dual_losses(
                entropy,
                policy_kl,
            )

            actor_loss = policy_loss + temperature_loss + kl_lagrangian_loss
            finite_tensors = {
                "actor loss": actor_loss,
                "entropy": entropy,
                "policy KL": policy_kl,
                "policy action gradient": policy_action_grad,
                "Q action gradient": q_action_grad,
                "score residual": residual,
            }
            for name, value in finite_tensors.items():
                if not torch.isfinite(value).all():
                    raise FloatingPointError(
                        f"DMERLMaxEntWPO {name} contains NaN or Inf."
                    )
            self.optimizer.zero_grad()
            actor_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(
                self.policy.parameters(),
                self.max_grad_norm,
                error_if_nonfinite=True,
            )
            self.optimizer.step()
        finally:
            self._set_critic_grad(True)

        constrained_fraction = (policy_kl.detach() >= self.kl_bound).float().mean()
        return {
            "actor_loss": actor_loss.item(),
            "entropy": entropy.mean().item(),
            "DMERLMaxEntWPO/policy_loss": policy_loss.item(),
            "DMERLMaxEntWPO/wpo_score_loss": per_sample_wpo_loss.mean().item(),
            "DMERLMaxEntWPO/temperature_loss": temperature_loss.item(),
            "DMERLMaxEntWPO/kl_lagrangian_loss": kl_lagrangian_loss.item(),
            "DMERLMaxEntWPO/kl_divergence": policy_kl.mean().item(),
            "DMERLMaxEntWPO/pfau_mean_kl": mean_kl.mean().item(),
            "DMERLMaxEntWPO/pfau_std_kl": std_kl.mean().item(),
            "DMERLMaxEntWPO/pfau_kl_loss": separate_kl_loss.mean().item(),
            "DMERLMaxEntWPO/use_pfau_kl_regularization": float(
                self.use_pfau_kl_regularization
            ),
            "DMERLMaxEntWPO/kl_divergence_k1": policy_kl_estimates["k1"].mean().item(),
            "DMERLMaxEntWPO/kl_divergence_k3": policy_kl_estimates["k3"].mean().item(),
            "DMERLMaxEntWPO/kl_divergence_analytic": policy_kl_estimates["analytic"].mean().item(),
            "DMERLMaxEntWPO/kl_divergence_k3_clipped_fraction": (
                policy_kl_estimates["k3_clipped_fraction"].mean().item()
            ),
            "DMERLMaxEntWPO/constrained_fraction": constrained_fraction.item(),
            "DMERLMaxEntWPO/reverse_kl": float(self.reverse_kl),
            "DMERLMaxEntWPO/reduce_kl": float(self.reduce_kl),
            "DMERLMaxEntWPO/num_wpo_action_samples": float(
                self.num_wpo_action_samples
            ),
            "DMERLMaxEntWPO/fisher_preconditioning_enabled": float(
                not self.disable_wpo_fisher_preconditioning
            ),
            "DMERLMaxEntWPO/score_action_clip_fraction": score_action_clip_fraction.item(),
            "DMERLMaxEntWPO/critic_action_saturation_fraction": (
                score_actions.detach().abs() >= 0.98
            ).float().mean().item(),
            "DMERLMaxEntWPO/q_action_grad_rms": q_action_grad.square().mean().sqrt().item(),
            "DMERLMaxEntWPO/policy_action_grad_rms": (
                policy_action_grad.detach().square().mean().sqrt().item()
            ),
            "DMERLMaxEntWPO/residual_rms": residual.detach().square().mean().sqrt().item(),
            **self._lagrange_metrics(),
        }


__all__ = [
    "ACTOR_KL_CLIP_MODES",
    "DMERLMaxEntWPO",
    "POLICY_KL_ESTIMATORS",
    "dmerl_wpo_residual",
    "select_dmerl_actor_loss",
]
