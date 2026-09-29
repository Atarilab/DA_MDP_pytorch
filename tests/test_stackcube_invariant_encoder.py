import torch
from tensordict import TensorDict

import pytest

from rsl_rl.modules.diffusion import DiffusionActorCritic, DiffusionActorQ, RunningMeanStd
from rsl_rl.modules.stackcube_invariant import (
    BALANCED_STACKCUBE_FIELDS,
    OBJECT_INDICES,
    PAIR_INDICES,
    ROBOT_INDICES,
    StackCubeInvariantEncoder,
    stackcube_swap_indices,
    validate_stackcube_state_schema,
)


def observations(state: torch.Tensor) -> TensorDict:
    return TensorDict({"policy": state, "critic": state}, batch_size=[len(state)])


def policy(
    *,
    invariant: bool = True,
    dmerl: bool = True,
    formulation: str = "dmerl_langevin",
    normalize: bool = True,
) -> DiffusionActorQ:
    return DiffusionActorQ(
        observations(torch.zeros(4, 85)),
        {"policy": ["policy"], "critic": ["critic"]},
        8,
        stackcube_permutation_invariant=invariant,
        actor_hidden_dims=[32, 32],
        critic_hidden_dims=[32, 32],
        dmerl_architecture=dmerl,
        actor_obs_normalization=normalize,
        critic_obs_normalization=normalize,
        sde_formulation=formulation,
        diffusion_steps=2,
        learn_destination=formulation == "dmerl_langevin",
        critic_auxiliary_heads=True,
        num_critic_bins=11,
    )


def test_layout_partition_and_full_label_swap() -> None:
    all_indices = (*ROBOT_INDICES, *PAIR_INDICES, *OBJECT_INDICES[0], *OBJECT_INDICES[1])
    assert sorted(all_indices) == list(range(85))
    permutation = torch.tensor(stackcube_swap_indices())
    assert torch.equal(permutation[permutation], torch.arange(85))
    assert len(OBJECT_INDICES[0]) == len(OBJECT_INDICES[1]) == 27


def test_schema_validation_checks_names_and_order_not_only_width() -> None:
    state = {"agent": {}, "extra": {}}
    for key, width in BALANCED_STACKCUBE_FIELDS:
        group, name = key.split(".")
        state[group][name] = torch.zeros(2, width)
    validate_stackcube_state_schema(state)
    state["extra"]["unknown"] = state["extra"].pop("cubeA_pose")
    with pytest.raises(ValueError, match="schema"):
        validate_stackcube_state_schema(state)


def test_pooled_normalization_matches_both_objects_and_preserves_count() -> None:
    torch.manual_seed(17)
    permutation = torch.tensor(stackcube_swap_indices())
    normalizer = RunningMeanStd(85, feature_permutation=stackcube_swap_indices())
    batches = [torch.randn(n, 85) + torch.arange(85) for n in (3, 5, 7)]
    for batch in batches:
        normalizer.update(batch)
    all_states = torch.cat(batches)
    pooled = torch.cat((all_states, all_states[:, permutation]))
    torch.testing.assert_close(normalizer.mean, pooled.mean(0))
    torch.testing.assert_close(normalizer.variance, pooled.var(0, unbiased=False), atol=1e-4, rtol=1e-5)
    assert normalizer.count == 15
    torch.testing.assert_close(
        normalizer(all_states[:, permutation]), normalizer(all_states)[:, permutation], rtol=0, atol=0
    )
    frozen = normalizer.snapshot()
    old = frozen.normalize(all_states).clone()
    normalizer.update(torch.randn(5, 85))
    torch.testing.assert_close(frozen.normalize(all_states), old, rtol=0, atol=0)


def test_encoder_is_invariant_and_sensitive_to_relative_geometry() -> None:
    torch.manual_seed(18)
    encoder = StackCubeInvariantEncoder()
    state = torch.randn(8, 85, requires_grad=True)
    permutation = torch.tensor(stackcube_swap_indices())
    torch.testing.assert_close(encoder(state), encoder(state[:, permutation]), rtol=0, atol=0)
    changed = state.detach().clone()
    changed[:, OBJECT_INDICES[0][0]] += 1
    changed[:, OBJECT_INDICES[1][0]] -= 1
    assert not torch.allclose(encoder(state), encoder(changed))
    encoder(state).square().sum().backward()
    assert state.grad is not None and torch.isfinite(state.grad).all()
    assert all(p.grad is not None for p in encoder.parameters())


@pytest.mark.parametrize("dmerl", [True, False])
@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("formulation", ["dmerl_langevin"])
def test_policy_critic_guidance_and_prior_are_label_invariant(
    dmerl: bool,
    normalize: bool,
    formulation: str,
) -> None:
    torch.manual_seed(19)
    model = policy(dmerl=dmerl, formulation=formulation, normalize=normalize)
    # Test nontrivial actor outputs/guidance, not only the near-zero initial head.
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "normalizer" not in name:
                value.add_(0.03 * torch.randn_like(value))
    if formulation == "dmerl_langevin":
        model.configure_q_gradient_drift(enabled=True, use_target_score_guidance=True)
        with torch.no_grad():
            model.diffusion.q_gradient_scale.output.weight.fill_(0.1)
    state = torch.randn(4, 85)
    model.update_state_normalization(observations(state + torch.arange(85)))
    swapped = state[:, stackcube_swap_indices()]
    latent = torch.randn(4, 8)
    aug = model.build_augmented(observations(state), latent, 0)
    other = model.build_augmented(observations(swapped), latent, 0)
    for a, b in ((aug, other),):
        torch.testing.assert_close(model.q_critic(a, latent), model.q_critic(b, latent))
        torch.testing.assert_close(model.q_gradient_at_current_latent(a), model.q_gradient_at_current_latent(b))
        reverse, reverse_swapped = model.reverse_distribution(a), model.reverse_distribution(b)
        torch.testing.assert_close(reverse.loc, reverse_swapped.loc)
        torch.testing.assert_close(reverse.scale, reverse_swapped.scale)
        destination, destination_swapped = (
            model.destination_distribution(a, latent),
            model.destination_distribution(b, latent),
        )
        torch.testing.assert_close(destination.loc, destination_swapped.loc)
    prior = model.prior_distribution(aug.actor_state_normalized)
    prior_swapped = model.prior_distribution(other.actor_state_normalized)
    torch.testing.assert_close(prior.loc, prior_swapped.loc)
    torch.testing.assert_close(prior.scale, prior_swapped.scale)
    restored = policy(dmerl=dmerl, formulation=formulation, normalize=normalize)
    if formulation == "dmerl_langevin":
        restored.configure_q_gradient_drift(enabled=True, use_target_score_guidance=True)
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored.q_critic(aug, latent), model.q_critic(aug, latent))


def test_encoders_train_in_the_correct_optimizer_groups() -> None:
    torch.manual_seed(20)
    model = policy()
    model.update_state_normalization(observations(torch.randn(4, 85)))
    aug = model.build_augmented(observations(torch.randn(4, 85)), torch.randn(4, 8), 0)
    actor_encoder = model.diffusion.reverse_control.state_encoder
    critic_encoder = model.q_critic.backbone.state_encoder
    actor_ids = {id(p) for p in model.actor_parameters()}
    critic_ids = {id(p) for p in model.critic_parameters()}
    assert not actor_ids & critic_ids
    assert all(id(p) in actor_ids for p in actor_encoder.parameters())
    assert all(id(p) in critic_ids for p in critic_encoder.parameters())
    for encoder, parameters, loss_fn in (
        (actor_encoder, model.actor_parameters(), lambda: model.reverse_distribution(aug).loc.square().sum()),
        (critic_encoder, model.critic_parameters(), lambda: model.q_critic(aug, torch.randn(4, 8)).square().sum()),
    ):
        optimizer = torch.optim.Adam(parameters, lr=0.001)
        before = [p.detach().clone() for p in encoder.parameters()]
        optimizer.zero_grad()
        loss_fn().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in encoder.parameters())
        optimizer.step()
        assert any(not torch.equal(old, new) for old, new in zip(before, encoder.parameters()))


def test_flag_off_preserves_legacy_state_dict_and_rejects_incompatible_checkpoint() -> None:
    model = policy(invariant=False)
    assert not any("state_encoder" in key for key in model.state_dict())
    with pytest.raises(RuntimeError, match="Missing key"):
        policy().load_state_dict(model.state_dict(), strict=True)
    with pytest.raises(ValueError, match="85D"):
        DiffusionActorQ(
            observations(torch.zeros(4, 88)), {"policy": ["policy"]}, 8, stackcube_permutation_invariant=True
        )


@pytest.mark.parametrize("chunk_size", [1, 4])
@pytest.mark.parametrize("sampler", ["sde", "gaussian_mean", "ode"])
def test_complete_chain_and_value_critic_are_invariant(chunk_size: int, sampler: str) -> None:
    torch.manual_seed(21)
    state = torch.randn(4, 85)
    model = DiffusionActorCritic(
        observations(state),
        {"policy": ["policy"], "critic": ["critic"]},
        8 * chunk_size,
        action_chunk_size=chunk_size,
        stackcube_permutation_invariant=True,
        actor_hidden_dims=[16, 16],
        critic_hidden_dims=[16, 16],
        diffusion_steps=2,
        sde_formulation="dmerl_langevin",
        num_critic_bins=11,
    )
    model.update_state_normalization(observations(torch.randn(4, 85) + torch.arange(85)))
    swapped = state[:, stackcube_swap_indices()]
    torch.manual_seed(22)
    chain = model.sample_chain(observations(state), diffusion_sampler=sampler)
    torch.manual_seed(22)
    other = model.sample_chain(observations(swapped), diffusion_sampler=sampler)
    torch.testing.assert_close(chain.action, other.action)
    torch.testing.assert_close(
        model.value(chain.transitions[0].augmented),
        model.value(other.transitions[0].augmented),
    )


def test_wrong_task_is_rejected_before_simulator_construction() -> None:
    from examples.training_utils import build_env

    with pytest.raises(ValueError, match="only supported for symmetric StackCube"):
        build_env(
            "auto",
            {
                "policy": {"stackcube_permutation_invariant": True},
                "env": {"kind": "maniskill3", "task_id": "PushTSymmetricTrain-v1"},
            },
            "cpu",
        )
