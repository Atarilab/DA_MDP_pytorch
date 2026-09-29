# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Small, testable loss components shared by diffusion-augmented algorithms."""

from __future__ import annotations

import torch


def ppo_active_gradient_mask(
    ratio: torch.Tensor,
    advantage: torch.Tensor,
    clip_param: float,
) -> torch.Tensor:
    """Return PPO's sample-wise active branch mask.

    The clipping-aware DA:PPO mode uses the same mask for the reverse-kernel
    score gradient and the learned destination-kernel correction.
    """
    clipped_ratio = ratio.clamp(1.0 - clip_param, 1.0 + clip_param)
    unclipped_objective = ratio * advantage
    clipped_objective = clipped_ratio * advantage
    inside_interval = (ratio >= 1.0 - clip_param) & (ratio <= 1.0 + clip_param)
    return (unclipped_objective < clipped_objective) | inside_interval


def reconstruct_da_ppo_advantage(
    actor_advantage: torch.Tensor,
    old_soft_reward_raw: torch.Tensor,
    raw_reward: torch.Tensor,
    current_log_path_ratio: torch.Tensor,
    temperature: torch.Tensor | float,
    entropy_discount: torch.Tensor,
    entropy_mask: torch.Tensor,
) -> torch.Tensor:
    """Insert the current DA path term into a rollout-time PPO advantage.

    ``actor_advantage`` must already be in raw reward units. At the behavior
    policy this expression equals the original advantage when rollout and
    update use the same entropy discount and terminal mask.
    """
    return (
        actor_advantage
        - old_soft_reward_raw
        + raw_reward
        - entropy_mask * entropy_discount * temperature * current_log_path_ratio
    )


def destination_ppo_loss(
    destination_log_prob: torch.Tensor,
    ratio: torch.Tensor,
    active_mask: torch.Tensor,
    temperature: torch.Tensor | float,
    entropy_discount: torch.Tensor,
    entropy_mask: torch.Tensor,
    advantage_scale: torch.Tensor | float,
    sample_weight: torch.Tensor | None = None,
    normalization_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """PPO-clipped correction for a learnable forward/destination kernel."""
    tracked_log_prob = torch.where(
        active_mask,
        destination_log_prob,
        destination_log_prob.detach(),
    )
    terms = -ratio.detach() * entropy_mask * entropy_discount * temperature * tracked_log_prob / advantage_scale
    if sample_weight is not None:
        terms = terms * sample_weight
        denominator = (
            sample_weight.sum()
            if normalization_weight is None
            else normalization_weight.sum()
        )
        return terms.sum() / denominator.clamp_min(1.0e-8)
    return terms.mean()


def paper_wpo_residual(
    reverse_score: torch.Tensor,
    destination_score: torch.Tensor,
    q_action_gradient: torch.Tensor,
    temperature: torch.Tensor | float,
    action_log_det_score: torch.Tensor | None = None,
) -> torch.Tensor:
    """Action-space residual from DA-MDP:WPO, Eq. (11)."""
    jacobian_score = (
        torch.zeros_like(reverse_score)
        if action_log_det_score is None
        else action_log_det_score
    )
    return temperature * (
        reverse_score - destination_score - jacobian_score
    ) - q_action_gradient
