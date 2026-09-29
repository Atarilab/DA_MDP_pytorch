from __future__ import annotations

import torch

from rsl_rl.algorithms.diffusion_losses import (
    destination_ppo_loss,
    paper_wpo_residual,
    ppo_active_gradient_mask,
    reconstruct_da_ppo_advantage,
)
from rsl_rl.algorithms.gaussian_kl import diagonal_gaussian_kl_from_stats


def test_exact_diagonal_gaussian_kl_is_zero_for_identical_policies() -> None:
    mean = torch.tensor([[0.2, -0.3], [1.0, 2.0]])
    std = torch.tensor([[0.7, 1.2], [0.5, 2.5]])
    kl = diagonal_gaussian_kl_from_stats(mean, std, mean, std)
    torch.testing.assert_close(kl, torch.zeros_like(kl), atol=1.0e-7, rtol=0.0)


def test_wpo_residual_subtracts_terminal_action_jacobian_score() -> None:
    reverse_score = torch.tensor([[3.0, -1.0]])
    destination_score = torch.tensor([[1.0, 2.0]])
    q_gradient = torch.tensor([[0.5, -0.25]])
    jacobian_score = torch.tensor([[-2.0, 0.75]])

    residual = paper_wpo_residual(
        reverse_score,
        destination_score,
        q_gradient,
        temperature=0.2,
        action_log_det_score=jacobian_score,
    )
    expected = 0.2 * (
        reverse_score - destination_score - jacobian_score
    ) - q_gradient
    torch.testing.assert_close(residual, expected)


def test_exact_diagonal_gaussian_kl_matches_torch_distribution() -> None:
    old_mean = torch.tensor([[0.2, -0.3]])
    old_std = torch.tensor([[0.7, 1.2]])
    new_mean = torch.tensor([[-0.1, 0.5]])
    new_std = torch.tensor([[1.1, 0.6]])
    expected = torch.distributions.kl_divergence(
        torch.distributions.Normal(old_mean, old_std),
        torch.distributions.Normal(new_mean, new_std),
    ).sum(dim=-1)
    actual = diagonal_gaussian_kl_from_stats(
        old_mean,
        old_std,
        new_mean,
        new_std,
    )
    torch.testing.assert_close(actual, expected)


def test_exact_diagonal_gaussian_kl_retains_current_policy_gradient() -> None:
    old_mean = torch.tensor([[0.0, 0.0]])
    old_std = torch.tensor([[1.0, 1.0]])
    new_mean = torch.tensor([[0.5, -0.25]], requires_grad=True)
    new_log_std = torch.tensor([[0.1, -0.2]], requires_grad=True)

    loss = diagonal_gaussian_kl_from_stats(
        old_mean,
        old_std,
        new_mean,
        new_log_std.exp(),
    ).sum()
    loss.backward()

    assert new_mean.grad is not None
    assert new_log_std.grad is not None
    assert torch.count_nonzero(new_mean.grad) == new_mean.numel()
    assert torch.count_nonzero(new_log_std.grad) == new_log_std.numel()


def test_reconstructed_advantage_recovers_behavior_advantage() -> None:
    actor_advantage = torch.tensor([1.25, -0.5])
    raw_reward = torch.tensor([0.0, 2.0])
    entropy_mask = torch.tensor([1.0, 1.0])
    entropy_discount = torch.tensor([1.0, 0.99])
    temperature = torch.tensor(0.2)
    old_log_ratio = torch.tensor([0.4, -0.3])
    old_soft_reward = raw_reward - entropy_mask * entropy_discount * temperature * old_log_ratio
    reconstructed = reconstruct_da_ppo_advantage(
        actor_advantage,
        old_soft_reward,
        raw_reward,
        old_log_ratio,
        temperature,
        entropy_discount,
        entropy_mask,
    )
    torch.testing.assert_close(reconstructed, actor_advantage)


def test_destination_gradient_uses_same_ppo_clip_mask() -> None:
    ratio = torch.tensor([1.3, 1.3, 0.7, 0.7])
    advantage = torch.tensor([1.0, -1.0, 1.0, -1.0])
    mask = ppo_active_gradient_mask(ratio, advantage, clip_param=0.2)
    assert mask.tolist() == [False, True, True, False]

    destination_log_prob = torch.zeros(4, requires_grad=True)
    loss = destination_ppo_loss(
        destination_log_prob,
        ratio,
        mask,
        temperature=1.0,
        entropy_discount=torch.ones(4),
        entropy_mask=torch.ones(4),
        advantage_scale=1.0,
    )
    loss.backward()
    nonzero_gradient = destination_log_prob.grad.abs().bool()
    assert torch.equal(nonzero_gradient, mask)
