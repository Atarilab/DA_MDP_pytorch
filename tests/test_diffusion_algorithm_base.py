from __future__ import annotations

import torch
from collections.abc import Mapping
from tensordict import TensorDict
from typing import Any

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
