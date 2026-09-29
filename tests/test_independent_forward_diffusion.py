import math
import torch
from copy import deepcopy
from pathlib import Path
from tensordict import TensorDict

import pytest

from rsl_rl.algorithms import DAMDPWPO
from rsl_rl.modules import DiffusionActorQ
from rsl_rl.modules.diffusion import diagonal_gaussian_kl
from rsl_rl.storage import DiffusionRolloutStorage


def make_policy(k: int = 4, **overrides: object) -> tuple[DiffusionActorQ, TensorDict]:
    obs = TensorDict({"policy": torch.randn(4, 2)}, batch_size=[4])
    cfg = dict(
        diffusion_steps=k,
        actor_hidden_dims=(8,),
        critic_hidden_dims=(8,),
        num_time_frequencies=2,
        sde_formulation="dmerl_langevin",
        dt=0.125,
        dt_schedule="released_cosine",
        normalize_dt=True,
        friction=1.0,
        learn_dt=False,
        learn_friction=False,
        learn_eta=True,
        per_step_eta=True,
        independent_forward_diffusion_coefficients=True,
        learn_destination=False,
        q_output_type="scalar",
    )
    cfg.update(overrides)
    policy = DiffusionActorQ(obs, {"policy": ["policy"], "critic": ["policy"]}, 3, **cfg)
    return policy, obs


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_equal_cosine_initialization_with_disjoint_parameter_storage(k: int) -> None:
    policy, obs = make_policy(k)
    kernel = policy.diffusion
    assert kernel.raw_eta.shape == kernel.raw_forward_eta.shape == (k, 3)
    assert kernel.raw_eta is not kernel.raw_forward_eta
    assert kernel.raw_eta.data_ptr() != kernel.raw_forward_eta.data_ptr()
    torch.testing.assert_close(kernel.eta, kernel.forward_eta, rtol=0, atol=0)
    # Independent scalar formula verifies the released REPPO schedule, including
    # the cancellation of common dt/friction normalization in eta = dt/friction.
    expected = torch.tensor([
        0.125 * (0.999 * math.cos(math.pi / 2 * (0.008 + i / k) / 1.008) ** 2 + 0.001) for i in range(k)
    ])
    torch.testing.assert_close(kernel.eta[:, 0], expected)
    for i in range(k):
        augmented = policy.build_augmented(obs, torch.randn(4, 3), i)
        reverse = policy.reverse_distribution(augmented)
        forward = policy.destination_distribution(augmented, torch.randn(4, 3))
        torch.testing.assert_close(reverse.scale, forward.scale, rtol=0, atol=0)


def test_forward_endpoint_mean_uses_its_own_coefficient_on_every_edge() -> None:
    policy, obs = make_policy()
    kernel = policy.diffusion
    with torch.no_grad():
        kernel.raw_forward_eta.add_(torch.arange(4).view(4, 1) * 0.2 + 0.1)
    y = torch.randn(4, 3)
    for i in range(4):
        augmented = policy.build_augmented(obs, torch.randn(4, 3), i)
        forward = policy.destination_distribution(augmented, y)
        eta = kernel.forward_eta[i]
        torch.testing.assert_close(forward.loc, y + eta * kernel.prior_drift(y))
        torch.testing.assert_close(forward.scale.square(), (2 * eta).expand_as(y))
        reverse = policy.reverse_distribution(augmented)
        torch.testing.assert_close(reverse.scale.square(), (2 * kernel.eta[i]).expand_as(y))


@pytest.mark.parametrize("direction", ["reverse", "forward"])
def test_kernel_coefficient_gradients_and_optimizer_updates_are_independent(direction: str) -> None:
    policy, obs = make_policy()
    kernel = policy.diffusion
    parameters = {"reverse": kernel.raw_eta, "forward": kernel.raw_forward_eta}
    active = parameters[direction]
    other = parameters["forward" if direction == "reverse" else "reverse"]
    before_other = other.detach().clone()
    augmented = policy.build_augmented(obs, torch.randn(4, 3), 2)
    distribution = (
        policy.reverse_distribution(augmented)
        if direction == "reverse"
        else policy.destination_distribution(augmented, torch.randn(4, 3))
    )
    distribution.scale.square().sum().backward()
    assert other.grad is None
    assert active.grad is not None and active.grad[2].abs().sum() > 0
    assert active.grad[[0, 1, 3]].count_nonzero() == 0
    optimizer = torch.optim.Adam([active, other], lr=0.01)
    optimizer.step()
    torch.testing.assert_close(other, before_other, rtol=0, atol=0)
    assert not torch.equal(kernel.eta[2], kernel.forward_eta[2])
    assert id(active) in {id(p) for p in policy.actor_parameters()}


def test_detached_forward_preserves_action_derivative_without_coefficient_derivative() -> None:
    policy, obs = make_policy()
    augmented = policy.build_augmented(obs, torch.randn(4, 3), 3)
    y = torch.randn(4, 3, requires_grad=True)
    forward = policy.diffusion.destination_distribution(augmented, y, detach_parameters=True)
    forward.log_prob(augmented.latent).sum().backward()
    assert y.grad is not None and y.grad.abs().sum() > 0
    assert policy.diffusion.raw_eta.grad is None
    assert policy.diffusion.raw_forward_eta.grad is None


def test_checkpoint_roundtrip_retains_distinct_coefficients_and_optimizer_moments(tmp_path: Path) -> None:
    policy, _ = make_policy()
    optimizer = torch.optim.Adam(policy.actor_parameters(), lr=0.01)
    (policy.diffusion.eta.sum() - 2 * policy.diffusion.forward_eta.sum()).backward()
    optimizer.step()
    assert not torch.equal(policy.diffusion.eta, policy.diffusion.forward_eta)
    path = tmp_path / "checkpoint.pt"
    torch.save({"policy": policy.state_dict(), "optimizer": optimizer.state_dict()}, path)
    restored, _ = make_policy()
    restored_optimizer = torch.optim.Adam(restored.actor_parameters(), lr=0.01)
    checkpoint = torch.load(path, weights_only=True)
    restored.load_state_dict(checkpoint["policy"])
    restored_optimizer.load_state_dict(checkpoint["optimizer"])
    torch.testing.assert_close(restored.diffusion.eta, policy.diffusion.eta, rtol=0, atol=0)
    torch.testing.assert_close(restored.diffusion.forward_eta, policy.diffusion.forward_eta, rtol=0, atol=0)
    for old, new in zip(policy.actor_parameters(), restored.actor_parameters(), strict=True):
        if old in optimizer.state:
            torch.testing.assert_close(optimizer.state[old]["exp_avg"], restored_optimizer.state[new]["exp_avg"])
    assert restored.diffusion.raw_eta.data_ptr() != restored.diffusion.raw_forward_eta.data_ptr()


def test_default_endpoint_mode_remains_unchanged() -> None:
    policy, obs = make_policy(independent_forward_diffusion_coefficients=False)
    kernel = policy.diffusion
    assert kernel.raw_eta.shape == (5, 3)
    assert "diffusion.raw_forward_eta" not in policy.state_dict()
    augmented = policy.build_augmented(obs, torch.randn(4, 3), 1)
    forward = policy.destination_distribution(augmented, torch.randn(4, 3))
    torch.testing.assert_close(forward.scale.square(), (2 * kernel.eta[2]).expand(4, 3))
    clone = deepcopy(policy)
    clone.load_state_dict(policy.state_dict(), strict=True)


@pytest.mark.parametrize(
    "overrides",
    [
        {"learn_eta": False},
        {"per_step_eta": False},
        {"learn_dt": True},
        {"learn_friction": True},
        {"use_shared_transition_coefficient": True},
        {"reuse_terminal_diffusion_coefficient": True},
        {"sde_formulation": "paper_vp"},
        {"use_beta_diffusion": True, "final_action_transform": "raw_clip"},
    ],
)
def test_incompatible_parameterizations_are_rejected(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="independent_forward_diffusion_coefficients"):
        make_policy(**overrides)


def make_wpo() -> tuple[DAMDPWPO, DiffusionActorQ, DiffusionRolloutStorage, TensorDict]:
    policy, obs = make_policy()
    augmented = policy.build_augmented(obs, torch.zeros(4, 3), 0).as_dict()
    storage = DiffusionRolloutStorage(
        num_envs=4,
        num_base_steps=2,
        num_diffusion_steps=4,
        augmented_actor_observation_example=augmented,
        augmented_critic_observation_example=augmented,
        latent_shape=(3,),
        action_shape=(3,),
    )
    algorithm = DAMDPWPO(
        policy,
        storage,
        num_learning_epochs=2,
        num_mini_batches=1,
        critic_loss_type="mse",
        learning_rate=3e-4,
        kl_bound=0.04,
        kl_scope="chain",
        use_log_dual_loss=True,
        forward_kernel_kl_mode="full",
        forward_kernel_kl_bound=0.04,
        forward_kernel_kl_direction="forward",
        forward_kernel_kl_scope="chain",
        update_forward_kernel_kl_lagrangian=True,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    return algorithm, policy, storage, obs


def test_forward_kl_penalty_has_correct_direction_and_independent_gradient() -> None:
    algorithm, policy, _, obs = make_wpo()
    augmented = policy.build_augmented(obs, torch.randn(4, 3), 3)
    y = torch.randn(4, 3)
    old = algorithm.rollout_policy.destination_distribution(augmented, y)
    with torch.no_grad():
        policy.diffusion.raw_forward_eta[3].add_(1.0)
    evaluation = policy.evaluate_step(augmented, y)
    batch = {"old_p_mean": old.loc, "old_p_std": old.scale}
    terms = algorithm._forward_kernel_kl_terms(batch, augmented, evaluation, evaluation.p_log_prob)
    expected = diagonal_gaussian_kl(old.loc, old.scale, evaluation.p_loc, evaluation.p_scale)
    torch.testing.assert_close(terms.actor_loss, policy.alpha_forward_kernel_kl.detach() * 4 * expected.mean())
    terms.actor_loss.backward()
    assert policy.diffusion.raw_eta.grad is None
    assert policy.diffusion.raw_forward_eta.grad[3].abs().sum() > 0
    assert policy.diffusion.raw_forward_eta.grad[:3].count_nonzero() == 0
    policy.zero_grad(set_to_none=True)
    terms.dual_loss.backward()
    assert policy.log_alpha_forward_kernel_kl.grad < 0  # Gradient descent increases the weight.


def test_wpo_rollouts_update_both_schedules_and_preserve_frozen_snapshot() -> None:
    torch.manual_seed(104)
    algorithm, policy, storage, obs = make_wpo()
    initial_reverse = policy.diffusion.raw_eta.detach().clone()
    initial_forward = policy.diffusion.raw_forward_eta.detach().clone()
    for _ in range(2):
        for _ in range(storage.num_base_steps):
            algorithm.act(obs)
            next_obs = TensorDict({"policy": torch.randn(4, 2)}, batch_size=[4])
            algorithm.process_env_step(
                next_obs,
                torch.randn(4),
                torch.zeros(4, dtype=torch.bool),
                {"time_outs": torch.zeros(4, dtype=torch.bool)},
            )
            obs = next_obs
        algorithm.compute_returns(obs)
        metrics = algorithm.update()
        assert all(math.isfinite(float(v)) for v in metrics.values())
    assert not torch.equal(policy.diffusion.raw_eta, initial_reverse)
    assert not torch.equal(policy.diffusion.raw_forward_eta, initial_forward)
    # Tiny policy changes can make the logged FP32 KL round to zero. Verify
    # the changed forward distribution against its frozen reference in FP64.
    latent = torch.zeros(4, 3)
    augmented = policy.build_augmented(obs, latent, 1)
    reference = algorithm.rollout_policy.destination_distribution(augmented, latent)
    current = policy.destination_distribution(augmented, latent)
    kl = diagonal_gaussian_kl(
        reference.loc.double(), reference.scale.double(),
        current.loc.double(), current.scale.double(),
    )
    assert kl.mean() > 0
    assert metrics["Diffusion/forward_reverse_eta_abs_difference_mean"] > 0
    snapshot = algorithm.policy_snapshot_state_dict()
    assert "diffusion.raw_forward_eta" in snapshot["rollout_policy"]
    assert not algorithm.rollout_policy.diffusion.raw_forward_eta.requires_grad
