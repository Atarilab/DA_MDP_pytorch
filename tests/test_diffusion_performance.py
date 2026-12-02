"""Numerical and execution regressions for the diffusion fast paths."""

from __future__ import annotations

import torch
from copy import deepcopy
from dataclasses import replace
from typing import Any

import pytest
from test_diffusion_algorithm_base import _make_algorithm
from test_diffusion_algorithms import _make_policy_and_storage

from rsl_rl.algorithms import DAMDPPPO, DAMDPREPPO
from rsl_rl.modules import DiffusionActorCritic, DiffusionActorQ
from rsl_rl.storage import DiffusionRolloutStorage
from rsl_rl.utils.performance import trusted_tensor_execution


@pytest.mark.parametrize("policy_class", [DiffusionActorCritic, DiffusionActorQ])
@pytest.mark.parametrize("dmerl", [False, True])
@pytest.mark.parametrize("output_type", ["scalar", "hl_gauss"])
def test_value_and_feature_queries_skip_unused_heads(
    policy_class: type, dmerl: bool, output_type: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    policy, _, obs = _make_policy_and_storage(
        policy_class,
        critic_output_type=output_type,
        policy_cfg={
            "dmerl_architecture": dmerl,
            **({"critic_auxiliary_heads": True} if policy_class is DiffusionActorQ else {}),
        },
    )
    latent = policy.sample_prior(policy.get_actor_state(obs))
    augmented = policy.build_augmented(obs, latent, 0)
    if policy_class is DiffusionActorQ:
        critic = policy.q_critic
        evaluation = policy.q_value_with_aux(augmented, latent)

        def value() -> torch.Tensor:
            return policy.q_value(augmented, latent)

        def features() -> torch.Tensor:
            return policy.q_features(augmented, latent)

    else:
        critic = policy.value_critic
        evaluation = policy.value_with_aux(augmented)

        def value() -> torch.Tensor:
            return policy.value(augmented)

        def features() -> torch.Tensor:
            return policy.value_features(augmented)

    evaluation.value.sum().backward()
    expected_gradients = [None if p.grad is None else p.grad.clone() for p in policy.parameters()]
    policy.zero_grad(set_to_none=True)

    def unused(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("An unused critic head ran")

    for name in ("auxiliary_prediction", "reward_head", "next_feature_head", "next_diffusion_feature_head"):
        head = getattr(critic, name, None)
        if head is not None:
            monkeypatch.setattr(head, "forward", unused)
    actual = value()
    torch.testing.assert_close(actual, evaluation.value, rtol=0, atol=0)
    actual.sum().backward()
    for parameter, expected in zip(policy.parameters(), expected_gradients, strict=True):
        if expected is None:
            assert parameter.grad is None
        else:
            torch.testing.assert_close(parameter.grad, expected, rtol=0, atol=0)
    monkeypatch.setattr(critic.value_head, "forward", unused)
    torch.testing.assert_close(features(), evaluation.features, rtol=0, atol=0)


@pytest.mark.parametrize("kernel", ["langevin", "vp", "beta"])
@pytest.mark.parametrize("reparameterize", [False, True])
def test_reused_reverse_kernel_preserves_samples_and_gradients(kernel: str, reparameterize: bool) -> None:
    torch.manual_seed(123)
    policy, _, obs = _make_policy_and_storage(
        DiffusionActorCritic,
        critic_output_type="scalar",
        policy_cfg={
            "use_beta_diffusion": kernel == "beta",
            "sde_formulation": "paper_vp" if kernel == "vp" else "dmerl_langevin",
            "final_action_transform": "raw_clip" if kernel == "beta" else "tanh_clip",
        },
    )
    latent = policy.sample_prior(policy.get_actor_state(obs))
    augmented = policy.build_augmented(obs, latent, 0)
    next_latent = policy.sample_step(augmented).next_latent
    results = []
    for reuse in (False, True):
        policy.zero_grad(set_to_none=True)
        torch.manual_seed(321)
        evaluation = policy.evaluate_step(augmented, next_latent)
        transition = policy.sample_step(
            augmented,
            reparameterize=reparameterize,
            reverse_kernel=evaluation.reverse_kernel if reuse else None,
        )
        loss = evaluation.q_log_prob.mean() + transition.q_log_prob.mean() + transition.p_log_prob.mean()
        loss.backward()
        results.append((
            transition.next_latent.detach(),
            loss.detach(),
            [p.grad.clone() for p in policy.parameters() if p.grad is not None],
        ))
    torch.testing.assert_close(results[0], results[1], rtol=1.0e-5, atol=1.0e-6)


@pytest.mark.parametrize("dmerl", [False, True])
@pytest.mark.parametrize("entropy_mode", sorted(DAMDPPPO.ENTROPY_ACTOR_LOSS_MODES))
def test_optimized_ppo_update_matches_original_execution(
    dmerl: bool, entropy_mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    results = []
    for optimized in (False, True):
        torch.manual_seed(23)
        policy, storage, obs = _make_policy_and_storage(
            DiffusionActorCritic,
            num_envs=4,
            num_base_steps=2,
            diffusion_steps=3,
            critic_output_type="scalar",
            policy_cfg={"dmerl_architecture": dmerl},
        )
        if optimized:
            example = policy.build_augmented(obs, torch.zeros(4, 1), 0).as_dict()
            storage = DiffusionRolloutStorage(4, 2, 3, example, (1,), share_actor_critic_observations=True)
        else:
            original_augmented = policy.build_augmented
            monkeypatch.setattr(
                policy,
                "build_augmented",
                lambda *args, original=original_augmented, state_observation=None, **kwargs: original(*args, **kwargs),
            )
            original_evaluate = policy.evaluate_step
            monkeypatch.setattr(
                policy,
                "evaluate_step",
                lambda *args, original=original_evaluate, **kwargs: replace(
                    original(*args, **kwargs), reverse_kernel=None
                ),
            )
            monkeypatch.setattr(policy, "value", lambda augmented, model=policy: model.value_with_aux(augmented).value)
        algorithm = DAMDPPPO(
            policy,
            storage,
            num_learning_epochs=2,
            num_mini_batches=2,
            entropy_actor_loss_mode=entropy_mode,
            critic_auxiliary_loss_coef=0.05,
            cache_auxiliary_features=optimized,
            auxiliary_feature_batch_size=5,
        )
        if not optimized:
            monkeypatch.setattr(
                algorithm.rollout_policy,
                "value_features",
                lambda augmented, model=algorithm.rollout_policy: model.value_with_aux(augmented).features,
            )
        actions = []
        with trusted_tensor_execution(), torch.inference_mode():
            for step in range(2):
                actions.append(algorithm.act(obs).clone())
                algorithm.process_env_step(
                    obs,
                    torch.arange(4, dtype=torch.float32),
                    torch.tensor([True, True, False, False]),
                    {"time_outs": torch.tensor([True, False, False, False]), "terminal_observations": obs + 2},
                )
            algorithm.compute_returns(obs)
        metrics = algorithm.update()
        assert metrics.pop("Perf/cached_auxiliary_features") == pytest.approx(float(optimized))
        optimizer_state = deepcopy(algorithm.optimizer.state_dict())
        # Group names are metadata, outside assert_close's numeric tree types.
        for group in optimizer_state["param_groups"]:
            group.pop("name")
        results.append((actions, deepcopy(policy.state_dict()), optimizer_state, metrics))
    torch.testing.assert_close(results[0], results[1], rtol=2.0e-5, atol=2.0e-6)


def test_packed_metrics_preserve_vectors_scalars_and_optional_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    from rsl_rl.algorithms.diffusion_base import ActorLossOutput

    algorithm, obs = _make_algorithm()
    algorithm.num_learning_epochs = 2
    algorithm.num_mini_batches = 2
    for _ in range(2):
        algorithm.act(obs)
        algorithm.process_env_step(obs, torch.ones(3), torch.zeros(3, dtype=torch.bool), {"time_outs": torch.zeros(3)})
    algorithm.compute_returns(obs)
    calls = 0

    def actor(*args: Any) -> tuple[ActorLossOutput, torch.Tensor]:
        nonlocal calls
        calls += 1
        scalar = torch.tensor(float(calls))
        metrics = {"scalar": scalar, "vector": torch.tensor([calls, calls + 2.0]), "python": calls * 10.0}
        if calls % 2 == 0:
            metrics["optional"] = metrics["vector"]
        return ActorLossOutput(scalar, metrics), scalar

    monkeypatch.setattr(algorithm, "_optimize_actor", actor)
    monkeypatch.setattr(algorithm, "_optimize_critic", lambda *args: (torch.zeros(()), {}))
    metrics = algorithm.update()
    assert calls == 4
    assert metrics["scalar"] == pytest.approx(2.5)
    assert metrics["vector"] == pytest.approx(3.5)
    assert metrics["python"] == pytest.approx(25.0)
    assert metrics["optional"] == pytest.approx(2.0)


def test_reused_state_keeps_each_latent_normalization_snapshot() -> None:
    policy, _, obs = _make_policy_and_storage(
        DiffusionActorCritic,
        diffusion_steps=3,
        policy_cfg={
            "actor_obs_normalization": True,
            "critic_obs_normalization": True,
            "actor_latent_normalization": True,
            "critic_latent_normalization": True,
        },
    )
    policy.update_state_normalization(obs)
    first = None
    for step in range(3):
        latent = torch.randn(4, 1) + step * 10
        policy.update_latent_normalization(latent)
        expected = policy.build_augmented(obs, latent, step)
        actual = policy.build_augmented(obs, latent, step, state_observation=first)
        torch.testing.assert_close(actual.as_dict(), expected.as_dict(), rtol=0, atol=0)
        if first is None:
            first = actual
        else:
            assert actual.actor_state is first.actor_state
            assert actual.critic_state_normalized is first.critic_state_normalized
            assert not torch.equal(actual.actor_latent_transform.mean, first.actor_latent_transform.mean)
    with pytest.raises(ValueError, match="reuse state observations"):
        policy.build_augmented(obs, latent, 0, state_observation=first, update_normalization=True)


@pytest.mark.parametrize(
    "policy_class,algorithm_class", [(DiffusionActorCritic, DAMDPPPO), (DiffusionActorQ, DAMDPREPPO)]
)
@pytest.mark.parametrize("auxiliary_coefficient", [0.0, 0.05])
def test_feature_cache_handles_single_step_terminal_rollouts(
    policy_class: type, algorithm_class: type, auxiliary_coefficient: float
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        policy_class,
        num_envs=4,
        num_base_steps=1,
        diffusion_steps=1,
        critic_output_type="scalar",
        policy_cfg={"critic_auxiliary_heads": True} if policy_class is DiffusionActorQ else {},
    )
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        cache_auxiliary_features=True,
        critic_auxiliary_loss_coef=auxiliary_coefficient,
    )
    with torch.inference_mode():
        algorithm.act(obs)
        algorithm.process_env_step(obs, torch.ones(4), torch.ones(4, dtype=torch.bool), {"time_outs": torch.zeros(4)})
        algorithm.compute_returns(obs)
    assert storage.auxiliary_successor_features is None
    if auxiliary_coefficient > 0:
        assert torch.count_nonzero(algorithm._auxiliary_feature_targets) == 0
    else:
        assert algorithm._auxiliary_feature_targets is None
    algorithm.update()
    assert algorithm._auxiliary_feature_targets is None


def test_cached_targets_are_not_reencoded_during_epochs_and_are_cleared_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    algorithm, obs = _make_algorithm()
    algorithm.cache_auxiliary_features = True
    algorithm.critic_auxiliary_loss_coef = 0.1
    for _ in range(2):
        algorithm.act(obs)
        algorithm.process_env_step(obs, torch.ones(3), torch.zeros(3, dtype=torch.bool), {"time_outs": torch.zeros(3)})
    with torch.inference_mode():
        algorithm.compute_returns(obs)
    assert algorithm._auxiliary_feature_targets is not None

    def unexpected_encode(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Frozen targets were encoded again")

    monkeypatch.setattr(algorithm.rollout_policy, "value_features", unexpected_encode)
    batch = next(algorithm.storage.mini_batch_generator(1))
    augmented = algorithm.augmented_from_batch(batch)
    algorithm._optimize_critic(batch, augmented)

    def failed_update(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("injected failure")

    monkeypatch.setattr(algorithm, "_optimize_actor", failed_update)
    with pytest.raises(RuntimeError, match="injected failure"):
        algorithm.update()
    assert algorithm._auxiliary_feature_targets is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_adaptive_schedule_retains_tensor_comparison_at_thresholds(dtype: torch.dtype) -> None:
    algorithm, _ = _make_algorithm()
    algorithm.desired_kl = 0.01
    for threshold in (0.005, 0.02):
        value = torch.tensor(threshold, dtype=dtype)
        for kl in (torch.nextafter(value, torch.zeros_like(value)), value, torch.nextafter(value, value + 1)):
            algorithm.learning_rate = 0.001
            expected = 0.001
            if kl > 2 * algorithm.desired_kl:
                expected /= 1.5
            elif 0 < kl < 0.5 * algorithm.desired_kl:
                expected *= 1.5
            algorithm._adapt_learning_rate(kl)
            assert algorithm.learning_rate == pytest.approx(expected, rel=0, abs=0)
