"""Boundary feature targets must follow continuing transitions, not reset episodes."""

from __future__ import annotations

import torch
from copy import deepcopy
from tensordict import TensorDict
from types import SimpleNamespace
from typing import Any

import pytest
from test_diffusion_algorithms import _make_policy_and_storage

from rsl_rl.algorithms import DAMDPPPO, DAMDPREPPO, DAMDPWPO
from rsl_rl.algorithms.diffusion_base import DiffusionAlgorithmBase
from rsl_rl.modules import DiffusionActorCritic, DiffusionActorQ
from rsl_rl.modules.diffusion import DiffusionAugmentedObservation

ALGORITHMS = [(DAMDPPPO, DiffusionActorCritic), (DAMDPREPPO, DiffusionActorQ), (DAMDPWPO, DiffusionActorQ)]
PolicyClass = type[DiffusionActorCritic] | type[DiffusionActorQ]
BootstrapRecord = tuple[dict[str, Any], torch.Tensor | None]


def make_algorithm(
    algorithm_class: type[DiffusionAlgorithmBase],
    policy_class: PolicyClass,
    *,
    steps: int = 3,
    loss: str = "hl_gauss",
    coefficient: float = 0.1,
    cache_features: bool = False,
) -> tuple[DiffusionAlgorithmBase, TensorDict]:
    policy, storage, obs = _make_policy_and_storage(
        policy_class,
        num_envs=4,
        num_base_steps=2,
        diffusion_steps=steps,
        critic_output_type="hl_gauss" if loss == "hl_gauss" else "scalar",
        policy_cfg={
            **({"critic_auxiliary_heads": True} if policy_class is DiffusionActorQ else {}),
            "actor_obs_normalization": True,
            "critic_obs_normalization": True,
            "actor_latent_normalization": True,
            "critic_latent_normalization": True,
        },
    )
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=2,
        num_mini_batches=1,
        critic_loss_type=loss,
        critic_auxiliary_loss_coef=coefficient,
        cache_auxiliary_features=cache_features,
        auxiliary_feature_batch_size=5,
        desired_kl=0.05,
        kl_bound=0.05,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    return algorithm, obs


def collect(
    algorithm: DiffusionAlgorithmBase, obs: TensorDict, monkeypatch: pytest.MonkeyPatch
) -> tuple[TensorDict, list[BootstrapRecord], list[torch.Tensor], list[TensorDict]]:
    """Collect timeouts, success resets, true terminals, and a continuing tail."""
    captured = []
    method_name = "q_value" if algorithm.uses_q_critic else "value"
    original = getattr(algorithm.policy, method_name)

    def capture(augmented: DiffusionAugmentedObservation, *args: Any, **kwargs: Any) -> torch.Tensor:
        result = original(augmented, *args, **kwargs)
        captured.append((deepcopy(augmented.as_dict()), None if not args else args[0].detach().clone()))
        return result

    bootstrap_records = []
    actions = []
    observations = []
    with monkeypatch.context() as patch:
        patch.setattr(algorithm.policy, method_name, capture)
        for step in range(2):
            actions.append(algorithm.act(obs).clone())
            next_obs = TensorDict({"policy": torch.full((4, 2), 20.0 + step)}, batch_size=[4])
            final_obs = TensorDict({"policy": torch.full((4, 2), -10.0 - step)}, batch_size=[4])
            dones = torch.tensor([step == 0, True, True, False])
            timeouts = torch.tensor([step == 0, step == 1, False, False])
            successes = torch.tensor([False, step == 0, False, False])
            algorithm.process_env_step(
                next_obs,
                torch.tensor([1.0, 2.0, 3.0, 4.0]),
                dones,
                {"time_outs": timeouts, "success_bootstraps": successes, "terminal_observations": final_obs},
            )
            # The last critic evaluation is the actual bootstrap evaluation,
            # including its sampled Q action and normalization snapshot.
            bootstrap_records.append(captured[-1])
            expected_obs = next_obs["policy"].clone()
            expected_obs[timeouts | successes] = final_obs["policy"][timeouts | successes]
            torch.testing.assert_close(captured[-1][0]["critic_state"], expected_obs)
            observations.extend([next_obs, final_obs])
            obs = next_obs
    return obs, bootstrap_records, actions, observations


def features(
    algorithm: DiffusionAlgorithmBase, serialized: dict[str, Any], action: torch.Tensor | None = None
) -> torch.Tensor:
    augmented = DiffusionAugmentedObservation.from_dict(serialized)
    with torch.no_grad():
        if algorithm.uses_q_critic:
            return algorithm.rollout_policy.q_value_with_aux(augmented, action).features
        return algorithm.rollout_policy.value_with_aux(augmented).features


@pytest.mark.parametrize(("algorithm_class", "policy_class"), ALGORITHMS)
@pytest.mark.parametrize("steps", [1, 3])
@pytest.mark.parametrize("loss", ["hl_gauss", "mse", "clipped_mse"])
@pytest.mark.parametrize("cache_features", [False, True])
def test_auxiliary_boundary_targets_use_observed_successors_and_frozen_critic(
    algorithm_class: type[DiffusionAlgorithmBase],
    policy_class: PolicyClass,
    steps: int,
    loss: str,
    cache_features: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(19)
    algorithm, obs = make_algorithm(
        algorithm_class, policy_class, steps=steps, loss=loss, cache_features=cache_features
    )
    obs, bootstraps, _, source_observations = collect(algorithm, obs, monkeypatch)
    storage = algorithm.storage
    assert len(storage.auxiliary_successors) == 2
    selected_envs = [torch.tensor([0, 1]), torch.tensor([0, 1, 3])]
    for record, (expected, action), selected in zip(
        storage.auxiliary_successors, bootstraps, selected_envs, strict=True
    ):
        for field in ("critic_state", "critic_state_normalized", "critic_latent_normalized"):
            torch.testing.assert_close(record.observations[field], expected[field][selected])
        for field in ("mean", "inverse_std"):
            torch.testing.assert_close(
                record.observations["critic_latent_transform"][field],
                expected["critic_latent_transform"][field][selected],
            )
        if algorithm.uses_q_critic:
            torch.testing.assert_close(record.actions, action[selected])
            assert not record.actions.requires_grad

    # Simulate vector-environment buffer reuse and a stale previous snapshot.
    # Retained observations must own their data, and targets must use the new
    # rollout snapshot rather than whichever snapshot existed during collection.
    for source in source_observations:
        source["policy"].fill_(1234.0)
    with torch.no_grad():
        for parameter in algorithm.rollout_policy.critic_parameters():
            parameter.add_(2.0)
    algorithm.compute_returns(obs)
    expected_retained = torch.cat([
        features(algorithm, serialized, action)[selected]
        for (serialized, action), selected in zip(bootstraps, selected_envs, strict=True)
    ])
    torch.testing.assert_close(storage.auxiliary_successor_features, expected_retained)
    assert not storage.auxiliary_successor_features.requires_grad

    batch = next(storage.mini_batch_generator(1, 1, shuffle=False))
    augmented = algorithm.augmented_from_batch(batch)
    evaluation = (
        algorithm.policy.q_value_with_aux(augmented, batch["action"])
        if algorithm.uses_q_critic
        else algorithm.policy.value_with_aux(augmented)
    )
    targets = torch.zeros_like(evaluation.features)
    expected_valid = ~batch["termination"].bool()
    for row in range(storage.step):
        for env in range(storage.num_envs):
            position = row * storage.num_envs + env
            if storage.terminations[row, env]:
                continue
            if row + 1 == storage.step or storage.boundaries[row, env]:
                serialized, action = bootstraps[row // steps]
                targets[position] = features(algorithm, serialized, action)[env]
            else:
                serialized = algorithm._index_storage_tree(
                    storage.actor_observations, torch.tensor([row + 1]), torch.tensor([env])
                )
                action = storage.actions[row + 1, env].unsqueeze(0)
                targets[position] = features(algorithm, serialized, action)[0]
    auxiliary, metrics = algorithm._critic_auxiliary_loss(batch, augmented, evaluation)
    environment_mask = expected_valid & batch["final_env_step"].bool()
    expected_diffusion = 0.5 * (evaluation.predicted_next_diffusion_features - targets).square().mean(-1, keepdim=True)
    expected_environment = 0.5 * (evaluation.predicted_next_features - targets).square().mean(-1, keepdim=True)
    torch.testing.assert_close(metrics["Critic/aux_diffusion_feature"], expected_diffusion[expected_valid].mean())
    torch.testing.assert_close(metrics["Critic/aux_environment_feature"], expected_environment[environment_mask].mean())
    assert algorithm._auxiliary_target_fractions["diffusion"] == pytest.approx(expected_valid.float().mean().item())
    assert algorithm._auxiliary_target_fractions["environment"] == pytest.approx(environment_mask.float().mean().item())

    # Include nonzero boundary prediction error, so target selection changes
    # training gradients rather than only a logging statistic.
    evaluation.predicted_next_features.retain_grad()
    evaluation.predicted_next_diffusion_features.retain_grad()
    auxiliary.backward()
    retained = storage.auxiliary_successor_indices.flatten() >= 0
    assert torch.all(evaluation.predicted_next_features.grad[retained].abs().sum(-1) > 0)
    assert torch.all(evaluation.predicted_next_features.grad[~expected_valid.view(-1)] == 0)
    assert all(parameter.grad is None for parameter in algorithm.policy.actor_parameters())
    assert all(parameter.grad is None for parameter in algorithm.rollout_policy.parameters())

    fixed_evaluation = SimpleNamespace(**{
        name: getattr(evaluation, name).detach().clone()
        for name in ("value", "predicted_reward", "predicted_next_features", "predicted_next_diffusion_features")
    })
    frozen_targets = storage.auxiliary_successor_features.clone()
    algorithm._optimize_critic(batch, augmented)
    torch.testing.assert_close(storage.auxiliary_successor_features, frozen_targets, rtol=0, atol=0)
    after, _ = algorithm._critic_auxiliary_loss(batch, augmented, fixed_evaluation)
    torch.testing.assert_close(after, auxiliary.detach(), rtol=0, atol=0)
    metrics = algorithm.update()
    assert metrics["critic_auxiliary"] > 0
    assert storage.step == 0
    assert storage.auxiliary_successors == []
    assert storage.auxiliary_successor_indices is None
    assert storage.auxiliary_successor_features is None
    assert algorithm._auxiliary_feature_targets is None


@pytest.mark.parametrize(("algorithm_class", "policy_class"), ALGORITHMS)
def test_auxiliary_capture_preserves_rollout_rng_rewards_and_returns(
    algorithm_class: type[DiffusionAlgorithmBase], policy_class: PolicyClass, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = []
    for coefficient in (0.0, 0.1):
        torch.manual_seed(37)
        algorithm, obs = make_algorithm(algorithm_class, policy_class, coefficient=coefficient)
        obs, _, actions, _ = collect(algorithm, obs, monkeypatch)
        algorithm.compute_returns(obs)
        storage = algorithm.storage
        results.append([
            *actions,
            torch.get_rng_state(),
            storage.values.clone(),
            storage.q_values.clone(),
            storage.bootstrap_values.clone(),
            storage.q_bootstrap_values.clone(),
            storage.value_targets.clone(),
            storage.q_targets.clone(),
            storage.raw_actor_advantages.clone(),
            storage.raw_env_rewards.clone(),
            storage.old_soft_rewards.clone(),
        ])
        if coefficient == 0:
            assert storage.auxiliary_successors == []
            assert storage.auxiliary_successor_indices is None
    for disabled, enabled in zip(*results, strict=True):
        torch.testing.assert_close(disabled, enabled, rtol=0, atol=0)


@pytest.mark.parametrize(("algorithm_class", "policy_class"), ALGORITHMS)
def test_nonuniform_timestep_auxiliary_estimate_matches_full_loss(
    algorithm_class: type[DiffusionAlgorithmBase], policy_class: PolicyClass, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(53)
    algorithm, obs = make_algorithm(algorithm_class, policy_class)
    obs, _, _, _ = collect(algorithm, obs, monkeypatch)
    algorithm.compute_returns(obs)
    batch = next(algorithm.storage.mini_batch_generator(1, 1, shuffle=False))
    width = algorithm.storage.auxiliary_successor_features.shape[-1]
    count = batch["value"].shape[0]
    evaluation = SimpleNamespace(
        value=torch.zeros(count, 1),
        predicted_reward=torch.randn(count, 1),
        predicted_next_features=torch.randn(count, width),
        predicted_next_diffusion_features=torch.randn(count, width),
    )
    full, full_metrics = algorithm._critic_auxiliary_loss(batch, None, evaluation)
    probabilities = torch.tensor([0.1, 0.3, 0.6])
    algorithm.diffusion_timestep_sampling = "vp_likelihood"
    expected = torch.zeros(())
    expected_metrics = {name: torch.zeros(()) for name in full_metrics if name.startswith("Critic/aux_")}
    # Enumerate the proposal exactly, rather than relying on a noisy Monte Carlo test.
    for step, probability in enumerate(probabilities):
        selected = batch["diffusion_step"].view(-1) == step
        subset = {name: value[selected] for name, value in batch.items() if isinstance(value, torch.Tensor)}
        subset["importance_weight"] = torch.full_like(subset["value"], 1.0 / (3.0 * probability))
        subset_evaluation = SimpleNamespace(**{name: value[selected] for name, value in vars(evaluation).items()})
        loss, metrics = algorithm._critic_auxiliary_loss(subset, None, subset_evaluation)
        expected += probability * loss
        for name in expected_metrics:
            expected_metrics[name] += probability * metrics[name]
    torch.testing.assert_close(expected, full)
    for name in expected_metrics:
        torch.testing.assert_close(expected_metrics[name], full_metrics[name])
