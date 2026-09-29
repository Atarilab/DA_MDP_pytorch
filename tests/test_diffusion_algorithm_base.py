from __future__ import annotations

import torch
from collections.abc import Mapping
from tensordict import TensorDict
from typing import Any

import pytest

from rsl_rl.algorithms.diffusion_base import DiffusionAlgorithmBase
from rsl_rl.modules.diffusion import (
    DiffusionActorCritic,
    DiffusionAugmentedObservation,
    DiffusionStepEvaluation,
)
from rsl_rl.storage.diffusion_rollout_storage import DiffusionRolloutStorage


class _FakeDAMDPPPO(DiffusionAlgorithmBase):
    def _actor_loss(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> torch.Tensor:
        del batch, augmented
        return -evaluation.q_log_prob.mean()


def _make_algorithm(
    num_envs: int = 3,
    num_diffusion_steps: int = 2,
    *,
    final_action_clip: float = 1.0,
) -> tuple[_FakeDAMDPPPO, TensorDict]:
    obs = TensorDict({"policy": torch.randn(num_envs, 2)}, batch_size=[num_envs])
    policy = DiffusionActorCritic(
        obs,
        {"policy": ["policy"], "critic": ["policy"]},
        1,
        diffusion_steps=num_diffusion_steps,
        final_action_clip=final_action_clip,
        actor_hidden_dims=(8, 8),
        critic_hidden_dims=(8, 8),
        value_output_type="hl_gauss",
        num_critic_bins=11,
        vmin=-5.0,
        vmax=5.0,
    )
    prior = policy.sample_prior(policy.get_actor_state(obs))
    example = policy.build_augmented(obs, prior, 0).as_dict()
    storage = DiffusionRolloutStorage(
        num_envs,
        num_base_steps=2,
        num_diffusion_steps=num_diffusion_steps,
        augmented_actor_observation_example=example,
        latent_shape=(1,),
    )
    algorithm = _FakeDAMDPPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=None,
    )
    return algorithm, obs


def test_collection_respects_post_tanh_action_clip() -> None:
    algorithm, obs = _make_algorithm(final_action_clip=0.2)

    actions = algorithm.act(obs)

    assert torch.all(actions.abs() <= 0.2)
    assert torch.equal(actions, algorithm.policy.last_chain.action)


@pytest.mark.parametrize(
    "dual_name",
    ["log_alpha_temp", "log_alpha_kl", "log_alpha_forward_kernel_kl", "log_alpha_prior_kl"],
)
@pytest.mark.parametrize("dual_gradient", [1.0e-4, -1.0e20, 1.0e20])
@pytest.mark.parametrize("actor_gradient_scale", [0.02, 1.0])
def test_actor_and_dual_gradients_are_clipped_independently(
    monkeypatch: pytest.MonkeyPatch,
    dual_name: str,
    dual_gradient: float,
    actor_gradient_scale: float,
) -> None:
    algorithm, obs = _make_algorithm()
    policy = algorithm.policy
    parameter = next(p for p in policy.diffusion.parameters() if p.numel() >= 2)
    coefficient = parameter.new_tensor([3.0, 4.0]) * actor_gradient_scale
    dual = getattr(policy, dual_name)
    other_dual = policy.log_alpha_kl if dual_name != "log_alpha_kl" else policy.log_alpha_temp
    other_gradient = 0.1 * algorithm.max_grad_norm

    def actor_loss(
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> torch.Tensor:
        del batch, augmented, evaluation
        return (
            (parameter.flatten()[:2] * coefficient).sum()
            + dual_gradient * dual
            + other_gradient * other_dual
        )

    monkeypatch.setattr(algorithm, "_actor_loss", actor_loss)
    prior = policy.sample_prior(policy.get_actor_state(obs))
    augmented = policy.build_augmented(obs, prior, 0)
    distribution = policy.reverse_distribution(augmented)
    batch = {
        "action": distribution.sample().detach(),
        "old_q_mean": distribution.loc.detach(),
        "old_q_std": distribution.scale.detach(),
    }
    algorithm._optimize_actor(batch, augmented)

    expected = torch.zeros_like(parameter)
    norm = coefficient.norm()
    expected.flatten()[:2] = coefficient * min(
        1.0, algorithm.max_grad_norm / (float(norm) + 1.0e-6)
    )
    torch.testing.assert_close(parameter.grad, expected)
    assert torch.isfinite(parameter).all()
    assert dual.grad is not None and torch.isfinite(dual.grad)
    assert dual.grad.item() == pytest.approx(
        max(-algorithm.max_grad_norm, min(algorithm.max_grad_norm, dual_gradient))
    )
    assert other_dual.grad.item() == pytest.approx(other_gradient)


def test_collection_expands_base_steps_and_reuses_cached_prior() -> None:
    algorithm, obs = _make_algorithm()
    num_envs = obs.batch_size[0]

    actions = algorithm.act(obs)
    assert actions.shape == (num_envs, 1)
    assert torch.all(actions.abs() <= 1.0)

    next_obs = TensorDict({"policy": torch.randn(num_envs, 2)}, batch_size=[num_envs])
    dones = torch.tensor([False, True, False])
    time_outs = torch.tensor([False, True, False])
    terminal_obs = TensorDict({"policy": torch.randn(num_envs, 2)}, batch_size=[num_envs])
    algorithm.process_env_step(
        next_obs,
        torch.randn(num_envs),
        dones,
        {"time_outs": time_outs, "terminal_observations": terminal_obs},
    )
    cached_prior = algorithm._prior_cache.clone()

    assert algorithm.storage.step == algorithm.policy.diffusion_steps
    assert not algorithm.storage.final_env_steps[0].any()
    assert algorithm.storage.final_env_steps[1].all()
    assert algorithm.storage.raw_env_rewards[0].eq(0.0).all()

    algorithm.act(next_obs)
    assert torch.equal(algorithm.policy.last_chain.latents[0], cached_prior)
    final_obs = TensorDict({"policy": torch.randn(num_envs, 2)}, batch_size=[num_envs])
    algorithm.process_env_step(
        final_obs,
        torch.randn(num_envs),
        torch.zeros(num_envs, dtype=torch.bool),
        {"time_outs": torch.zeros(num_envs, dtype=torch.bool)},
    )

    algorithm.compute_returns(final_obs)
    metrics = algorithm.update()
    assert algorithm.storage.step == 0
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
