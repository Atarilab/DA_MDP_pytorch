from __future__ import annotations

import torch
from tensordict import TensorDict

import pytest

from rsl_rl.storage.diffusion_rollout_storage import (
    DiffusionRolloutStorage,
    DiffusionTransition,
    compute_gae_td_lambda,
)


def _make_storage(
    *,
    num_envs: int = 1,
    num_base_steps: int = 1,
    num_diffusion_steps: int = 3,
    observation_kind: str = "mapping",
    share_observations: bool = False,
) -> DiffusionRolloutStorage:
    observation_data = {
        "state": torch.zeros(num_envs, 3),
        "latent": torch.zeros(num_envs, 2),
        "time": torch.zeros(num_envs, 1),
    }
    observation = (
        TensorDict(observation_data, batch_size=[num_envs]) if observation_kind == "tensordict" else observation_data
    )
    return DiffusionRolloutStorage(
        num_envs=num_envs,
        num_base_steps=num_base_steps,
        num_diffusion_steps=num_diffusion_steps,
        augmented_actor_observation_example=observation,
        augmented_critic_observation_example=observation,
        latent_shape=(2,),
        gamma=0.9,
        gae_lambda=0.5,
        discount_mode="environment_time",
        store_forward_kernel_parameters=True,
        share_actor_critic_observations=share_observations,
    )


@pytest.mark.parametrize("observation_kind", ["mapping", "tensordict"])
def test_shared_observation_storage_preserves_batches_and_owns_data(observation_kind: str) -> None:
    batches = []
    for shared in (False, True):
        storage = _make_storage(num_envs=2, observation_kind=observation_kind, share_observations=shared)
        assert (storage.actor_observations is storage.critic_observations) is shared
        for step in range(3):
            transition = _transition(storage, step)
            storage.add_transition(transition)
            transition.actor_observations["state"].fill_(1000)
        storage.compute_value_targets()
        batch = next(storage.mini_batch_generator(1, shuffle=False))
        assert (batch["actor_observations"] is batch["critic_observations"]) is shared
        assert torch.all(batch["actor_observations"]["state"] < 1000)
        batches.append(batch)
    torch.testing.assert_close(batches[0], batches[1], rtol=0, atol=0)


def test_shared_observation_storage_rejects_distinct_trees_before_copy() -> None:
    example = {"state": torch.zeros(2, 3)}
    with pytest.raises(ValueError, match="same actor/critic example"):
        DiffusionRolloutStorage(
            2, 1, 1, example, (2,), augmented_critic_observation_example=dict(example),
            share_actor_critic_observations=True,
        )
    storage = _make_storage(share_observations=True)
    transition = _transition(storage, 0)
    transition.critic_observations = dict(transition.actor_observations)
    with pytest.raises(ValueError, match="same actor/critic transition"):
        storage.add_transition(transition)
    assert storage.step == 0


def _transition(
    storage: DiffusionRolloutStorage,
    diffusion_step: int,
    *,
    soft_reward: torch.Tensor | float = 1.0,
    raw_reward: torch.Tensor | float = 1.0,
    value: torch.Tensor | float = 0.0,
    bootstrap_value: torch.Tensor | float = 0.0,
    done: torch.Tensor | bool = False,
    truncation: torch.Tensor | bool = False,
    q_value: torch.Tensor | float | None = None,
    q_bootstrap_value: torch.Tensor | float | None = None,
) -> DiffusionTransition:
    num_envs = storage.num_envs
    observation = {
        "state": torch.full((num_envs, 3), float(diffusion_step)),
        "latent": torch.full((num_envs, 2), float(diffusion_step)),
        "time": torch.full((num_envs, 1), float(diffusion_step)),
    }
    if isinstance(storage.actor_observations, TensorDict):
        observation = TensorDict(observation, batch_size=[num_envs])
    return DiffusionTransition(
        actor_observations=observation,
        critic_observations=observation,
        raw_latent=torch.full((num_envs, 2), float(diffusion_step)),
        action=torch.full((num_envs, 2), float(diffusion_step + 1)),
        old_q_log_prob=torch.full((num_envs,), -0.1),
        old_p_log_prob=torch.full((num_envs,), -0.2),
        old_q_mean=torch.full((num_envs, 2), 0.3),
        old_q_std=torch.full((num_envs, 2), 0.7),
        old_p_mean=torch.full((num_envs, 2), -0.4),
        old_p_std=torch.full((num_envs, 2), 0.8),
        raw_env_reward=torch.as_tensor(raw_reward).expand(num_envs),
        old_soft_reward=torch.as_tensor(soft_reward).expand(num_envs),
        diffusion_step=diffusion_step,
        value=torch.as_tensor(value).expand(num_envs),
        bootstrap_value=torch.as_tensor(bootstrap_value).expand(num_envs),
        done=done,
        truncation=truncation,
        q_value=None if q_value is None else torch.as_tensor(q_value).expand(num_envs),
        q_bootstrap_value=(None if q_bootstrap_value is None else torch.as_tensor(q_bootstrap_value).expand(num_envs)),
    )


def test_environment_time_uses_gamma_only_at_final_step_and_lambda_every_step() -> None:
    storage = _make_storage()
    storage.add_base_transition([_transition(storage, step) for step in range(3)])

    torch.testing.assert_close(storage.gammas[:, 0, 0], torch.tensor([1.0, 1.0, 0.9]))
    torch.testing.assert_close(storage.lambdas[:, 0, 0], torch.tensor([0.5, 0.5, 0.5]))
    assert storage.final_env_steps[:, 0, 0].tolist() == [False, False, True]


def test_environment_time_gae_uses_lambda_at_each_diffusion_step() -> None:
    storage = _make_storage()
    storage.add_base_transition([_transition(storage, step) for step in range(3)])
    storage.compute_value_targets()

    # A_2=1, A_1=1 + 0.5 A_2, A_0=1 + 0.5 A_1.
    torch.testing.assert_close(storage.value_advantages[:, 0, 0], torch.tensor([1.75, 1.5, 1.0]))
    torch.testing.assert_close(storage.value_targets, storage.value_advantages)


def test_timeout_bootstraps_but_stops_trace_and_remains_valid_for_losses() -> None:
    storage = _make_storage(num_envs=2, num_diffusion_steps=1)
    storage.add_transition(
        _transition(
            storage,
            0,
            value=torch.tensor([2.0, 2.0]),
            bootstrap_value=torch.tensor([10.0, 10.0]),
            done=torch.tensor([True, True]),
            truncation=torch.tensor([True, False]),
        )
    )
    storage.compute_value_targets()

    # Timeout: 1 + 0.9 * 10 - 2 = 8. True terminal: 1 - 2 = -1.
    torch.testing.assert_close(storage.value_advantages[0, :, 0], torch.tensor([8.0, -1.0]))
    torch.testing.assert_close(storage.value_targets[0, :, 0], torch.tensor([10.0, 1.0]))
    assert storage.terminations[0, :, 0].tolist() == [False, True]
    assert storage.boundaries[0, :, 0].tolist() == [True, True]
    assert storage.loss_mask[0, :, 0].tolist() == [True, True]


def test_boundary_prevents_advantage_from_crossing_into_next_episode() -> None:
    rewards = torch.tensor([[[1.0]], [[100.0]]])
    values = torch.zeros_like(rewards)
    bootstrap_values = torch.tensor([[[10.0]], [[0.0]]])
    gammas = torch.tensor([[[0.9]], [[0.9]]])
    lambdas = torch.tensor([[[0.5]], [[0.5]]])
    terminations = torch.tensor([[[False]], [[False]]])
    boundaries = torch.tensor([[[True]], [[False]]])

    advantages, targets = compute_gae_td_lambda(
        rewards,
        values,
        bootstrap_values,
        gammas,
        lambdas,
        terminations,
        boundaries,
    )

    torch.testing.assert_close(advantages[:, 0, 0], torch.tensor([10.0, 100.0]))
    torch.testing.assert_close(targets, advantages)


def test_q_targets_share_timeout_and_trace_semantics() -> None:
    storage = _make_storage(num_envs=2, num_diffusion_steps=1)
    storage.add_transition(
        _transition(
            storage,
            0,
            value=0.0,
            bootstrap_value=0.0,
            done=torch.tensor([True, True]),
            truncation=torch.tensor([True, False]),
            q_value=torch.tensor([2.0, 2.0]),
            q_bootstrap_value=torch.tensor([10.0, 10.0]),
        )
    )
    storage.compute_q_targets()

    torch.testing.assert_close(storage.q_advantages[0, :, 0], torch.tensor([8.0, -1.0]))
    torch.testing.assert_close(storage.q_targets[0, :, 0], torch.tensor([10.0, 1.0]))


def test_raw_actor_advantage_reconstruction_replaces_old_soft_reward() -> None:
    storage = _make_storage(num_diffusion_steps=1)
    storage.add_transition(_transition(storage, 0, soft_reward=0.5, raw_reward=1.0, value=0.0, bootstrap_value=0.0))
    storage.compute_value_targets(actor_advantage_scale=4.0)

    current_soft_reward = torch.tensor([[[0.25]]])
    reconstructed = storage.reconstruct_raw_actor_advantages(current_soft_reward)

    # Raw actor advantage is 0.5 * 4 = 2. Replace old 0.5 by current 0.25.
    torch.testing.assert_close(reconstructed, torch.tensor([[[1.75]]]))


def test_standard_runner_aliases_are_views_of_diffusion_buffers() -> None:
    storage = _make_storage(num_diffusion_steps=1)

    assert storage.observations is storage.actor_observations
    assert storage.rewards is storage.raw_env_rewards
    assert storage.mu is storage.old_q_means
    assert storage.sigma is storage.old_q_stds
    assert storage.returns is storage.value_targets
    assert storage.advantages is storage.value_advantages


def test_forward_kernel_parameter_storage_is_lazy() -> None:
    storage = DiffusionRolloutStorage(
        num_envs=1,
        num_base_steps=1,
        num_diffusion_steps=1,
        augmented_actor_observation_example={
            "state": torch.zeros(1, 3),
            "latent": torch.zeros(1, 2),
            "time": torch.zeros(1, 1),
        },
        latent_shape=(2,),
    )
    assert storage.old_p_means is None
    assert storage.old_p_stds is None

    storage.enable_forward_kernel_parameter_storage()

    assert storage.old_p_means is not None
    assert storage.old_p_stds is not None
    assert storage.old_p_means.shape == (1, 1, 2)


def test_minibatch_contains_all_fields_and_chain_grouping_metadata() -> None:
    storage = _make_storage(
        num_envs=2,
        num_base_steps=2,
        num_diffusion_steps=2,
        observation_kind="tensordict",
    )
    for base_step in range(2):
        storage.add_base_transition([
            _transition(storage, diffusion_step, raw_reward=float(base_step)) for diffusion_step in range(2)
        ])
    storage.compute_value_targets()
    storage.compute_q_targets()

    batch = next(storage.mini_batch_generator(num_mini_batches=1, shuffle=False))
    expected_fields = {
        "actor_observations",
        "critic_observations",
        "raw_latent",
        "action",
        "old_q_log_prob",
        "old_p_log_prob",
        "old_q_mean",
        "old_q_std",
        "old_p_mean",
        "old_p_std",
        "raw_env_reward",
        "soft_box_penalty",
        "old_soft_reward",
        "gamma",
        "gae_lambda",
        "diffusion_step",
        "base_step_index",
        "value",
        "bootstrap_value",
        "done",
        "truncation",
        "termination",
        "boundary",
        "final_env_step",
        "loss_mask",
        "value_advantage",
        "value_target",
        "raw_actor_advantage",
        "q_value",
        "q_bootstrap_value",
        "q_advantage",
        "q_target",
        "flat_index",
        "augmented_step_index",
        "environment_index",
        "chain_id",
        "timestep_sampling_probability",
        "importance_weight",
        "chain_sum_weight",
    }
    assert set(batch) == expected_fields
    assert isinstance(batch["actor_observations"], TensorDict)
    assert batch["raw_latent"].shape == (8, 2)
    assert batch["loss_mask"].all()
    assert batch["chain_id"].tolist() == [0, 1, 0, 1, 2, 3, 2, 3]

    per_row_kl = torch.arange(8, dtype=torch.float32).reshape(4, 2, 1)
    chain_kl = storage.aggregate_chains(per_row_kl)
    torch.testing.assert_close(chain_kl[:, :, 0], torch.tensor([[2.0, 4.0], [10.0, 12.0]]))


def test_minibatch_terminal_companion_selects_each_rows_chain_terminal() -> None:
    storage = _make_storage(
        num_envs=2,
        num_base_steps=2,
        num_diffusion_steps=2,
        observation_kind="tensordict",
    )
    for base_step in range(storage.num_base_steps):
        storage.add_base_transition([
            _transition(storage, diffusion_step, raw_reward=float(base_step))
            for diffusion_step in range(storage.num_diffusion_steps)
        ])
    storage.compute_value_targets()
    storage.compute_q_targets()

    batch = next(storage.mini_batch_generator(
        num_mini_batches=1,
        shuffle=False,
        include_terminal_companion=True,
    ))

    assert batch["terminal_actor_observations"].batch_size == torch.Size([8])
    torch.testing.assert_close(
        batch["terminal_actor_observations"]["latent"],
        torch.ones(8, 2),
    )


def test_minibatch_timestep_importance_sampling_returns_exact_weights() -> None:
    storage = _make_storage(
        num_envs=2,
        num_base_steps=3,
        num_diffusion_steps=2,
    )
    for base_step in range(storage.num_base_steps):
        storage.add_base_transition([
            _transition(storage, diffusion_step, raw_reward=float(base_step))
            for diffusion_step in range(storage.num_diffusion_steps)
        ])
    storage.compute_value_targets()
    storage.compute_q_targets()

    probabilities = torch.tensor([0.2, 0.8])
    torch.manual_seed(3)
    batch = next(storage.mini_batch_generator(
        num_mini_batches=1,
        shuffle=False,
        timestep_sampling_probabilities=probabilities,
        num_sampled_diffusion_steps=2,
    ))

    assert batch["diffusion_step"].shape == (12, 1)
    assert torch.equal(
        torch.bincount(batch["chain_id"], minlength=6),
        torch.full((6,), 2),
    )
    sampled_probability = probabilities[batch["diffusion_step"].view(-1)]
    torch.testing.assert_close(
        batch["timestep_sampling_probability"].view(-1),
        sampled_probability,
    )
    torch.testing.assert_close(
        batch["importance_weight"].view(-1),
        1.0 / (2.0 * sampled_probability),
    )
    torch.testing.assert_close(
        batch["chain_sum_weight"].view(-1),
        1.0 / sampled_probability,
    )
