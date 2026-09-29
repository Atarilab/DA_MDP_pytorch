from __future__ import annotations

import math
import torch
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tensordict import TensorDict
from types import SimpleNamespace

import pytest

from examples.training_utils import load_train_cfg
from rsl_rl.algorithms import (
    DAMDPPPO,
    DAMDPREPPO,
    DAMDPWPO,
)
from rsl_rl.algorithms.diffusion_base import ActorLossOutput
from rsl_rl.env import TurningDoubleWellVecEnv
from rsl_rl.modules import DiffusionActorCritic, DiffusionActorQ
from rsl_rl.modules.diffusion import (
    DiffusionAugmentedObservation,
    DiffusionTransition,
    diagonal_gaussian_kl,
)
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import DiffusionRolloutStorage

AlgorithmFactory = Callable[..., object]
PolicyClass = type[DiffusionActorCritic] | type[DiffusionActorQ]


def _add_unchanged_forward_kernel(batch: dict, evaluation: SimpleNamespace) -> None:
    """Supply constant Gaussian parameters to synthetic PPO loss fixtures."""
    evaluation.p_loc = torch.zeros_like(evaluation.p_log_prob)
    evaluation.p_scale = torch.ones_like(evaluation.p_log_prob)
    batch["old_p_mean"] = evaluation.p_loc.clone()
    batch["old_p_std"] = evaluation.p_scale.clone()


def _make_small_da_reppo_runner() -> OnPolicyRunner:
    config_path = (
        Path(__file__).resolve().parents[1] / "config" / "checks/da_reppo_turning_double_well.yaml"
    )
    train_cfg = deepcopy(load_train_cfg(config_path))
    train_cfg["num_steps_per_env"] = 2
    train_cfg["max_iterations"] = 1
    train_cfg["save_interval"] = 100
    train_cfg["env"]["num_envs"] = 2
    train_cfg["algorithm"]["num_learning_epochs"] = 1
    train_cfg["algorithm"]["num_mini_batches"] = 1
    env = TurningDoubleWellVecEnv(
        env_cfg=train_cfg["env"],
        seed=int(train_cfg["seed"]),
        device="cpu",
    )
    return OnPolicyRunner(
        env=env,
        train_cfg=train_cfg,
        log_dir=None,
        device="cpu",
    )


def _make_policy_and_storage(
    policy_class: PolicyClass,
    *,
    num_envs: int = 4,
    num_base_steps: int = 2,
    diffusion_steps: int = 2,
    action_chunk_size: int = 1,
    environment_action_dim: int = 1,
    critic_auxiliary_heads: bool = True,
    critic_output_type: str = "hl_gauss",
    policy_cfg: dict[str, object] | None = None,
) -> tuple[
    DiffusionActorCritic | DiffusionActorQ,
    DiffusionRolloutStorage,
    TensorDict,
]:
    obs = TensorDict(
        {"policy": torch.randn(num_envs, 2)},
        batch_size=[num_envs],
    )
    output_cfg = (
        {
            "value_output_type": critic_output_type,
            "critic_auxiliary_heads": critic_auxiliary_heads,
        }
        if policy_class is DiffusionActorCritic
        else {"q_output_type": critic_output_type}
    )
    num_actions = environment_action_dim * action_chunk_size
    policy = policy_class(
        obs,
        {"policy": ["policy"], "critic": ["policy"]},
        num_actions,
        diffusion_steps=diffusion_steps,
        action_chunk_size=action_chunk_size,
        actor_hidden_dims=(8, 8),
        critic_hidden_dims=(8, 8),
        num_time_frequencies=2,
        num_critic_bins=11,
        vmin=-5.0,
        vmax=5.0,
        **({} if policy_cfg is None else policy_cfg),
        **output_cfg,
    )
    prior = policy.sample_prior(policy.get_actor_state(obs))
    example = policy.build_augmented(obs, prior, 0).as_dict()
    storage = DiffusionRolloutStorage(
        num_envs=num_envs,
        num_base_steps=num_base_steps,
        num_diffusion_steps=diffusion_steps,
        augmented_actor_observation_example=example,
        augmented_critic_observation_example=example,
        latent_shape=(num_actions,),
        action_shape=(num_actions,),
    )
    return policy, storage, obs


def test_da_mdp_success_boundary_bootstraps_but_true_terminal_does_not() -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        num_envs=2,
        num_base_steps=1,
        diffusion_steps=2,
        critic_output_type="scalar",
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="mse",
        desired_kl=0.05,
        kl_bound=0.05,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    algorithm.act(obs)
    next_obs = TensorDict(
        {"policy": torch.randn(2, 2)},
        batch_size=[2],
    )
    terminal_obs = TensorDict(
        {"policy": torch.randn(2, 2)},
        batch_size=[2],
    )
    algorithm.process_env_step(
        next_obs,
        torch.ones(2),
        torch.tensor([True, True]),
        {
            "time_outs": torch.tensor([False, False]),
            "success_bootstraps": torch.tensor([True, False]),
            "terminal_observations": terminal_obs,
        },
    )

    torch.testing.assert_close(
        storage.truncations[:, :, 0],
        torch.tensor([[False, False], [True, False]]),
    )
    torch.testing.assert_close(
        storage.terminations[:, :, 0],
        torch.tensor([[False, False], [False, True]]),
    )










def test_diffusion_hl_gauss_rejects_reward_normalization() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorCritic)

    with pytest.raises(
        ValueError,
        match="HL-Gauss critic loss cannot be combined",
    ):
        DAMDPPPO(
            policy,
            storage,
            critic_loss_type="hl_gauss",
            normalize_rewards=True,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


@pytest.mark.parametrize(
    ("algorithm_class", "policy_class", "algorithm_cfg"),
    [
        (
            DAMDPPPO,
            DiffusionActorCritic,
            {
                "critic_auxiliary_loss_coef": 0.1,
                "temperature": 0.01,
            },
        ),
        (
            DAMDPPPO,
            DiffusionActorCritic,
            {
                "temperature": 0.01,
                "separate_entropy_loss": True,
                "update_kl_lagrangian": True,
                "kl_bound": 0.04,
            },
        ),
        (
            DAMDPPPO,
            DiffusionActorCritic,
            {
                "temperature": 0.01,
                "diffusion_timestep_sampling": "vp_likelihood",
                "num_sampled_diffusion_steps": 1,
            },
        ),
        (
            DAMDPPPO,
            DiffusionActorCritic,
            {
                "temperature": 0.01,
                "forward_kernel_kl_mode": "clipped",
                "forward_kernel_kl_bound": 0.04,
                "update_forward_kernel_kl_lagrangian": True,
            },
        ),
        *(
            (
                DAMDPPPO,
                DiffusionActorCritic,
                {
                    "temperature": 0.01,
                    "entropy_actor_loss_mode": entropy_mode,
                },
            )
            for entropy_mode in sorted(DAMDPPPO.ENTROPY_ACTOR_LOSS_MODES)
        ),
        (
            DAMDPREPPO,
            DiffusionActorQ,
            {"kl_bound": 0.05},
        ),
        (
            DAMDPREPPO,
            DiffusionActorQ,
            {
                "kl_bound": 0.05,
                "diffusion_timestep_sampling": "uniform",
                "num_sampled_diffusion_steps": 1,
            },
        ),
        (
            DAMDPREPPO,
            DiffusionActorQ,
            {
                "kl_bound": 0.05,
                "diffusion_timestep_sampling": "vp_likelihood",
                "num_sampled_diffusion_steps": 1,
            },
        ),
        (
            DAMDPREPPO,
            DiffusionActorQ,
            {
                "kl_bound": 0.05,
                "diffusion_timestep_sampling": "loss_second_moment",
                "num_sampled_diffusion_steps": 1,
            },
        ),
        (
            DAMDPREPPO,
            DiffusionActorQ,
            {
                "kl_bound": 0.05,
                "use_target_score_guidance": True,
            },
        ),
        (
            DAMDPREPPO,
            DiffusionActorQ,
            {
                "kl_bound": 0.05,
                "forward_kernel_kl_mode": "clipped",
                "forward_kernel_kl_bound": 0.04,
                "update_forward_kernel_kl_lagrangian": True,
            },
        ),
        (
            DAMDPWPO,
            DiffusionActorQ,
            {"kl_bound": 0.05},
        ),
        (
            DAMDPWPO,
            DiffusionActorQ,
            {
                "kl_bound": 0.05,
                "diffusion_timestep_sampling": "loss_second_moment",
                "num_sampled_diffusion_steps": 1,
            },
        ),
        (
            DAMDPWPO,
            DiffusionActorQ,
            {
                "kl_bound": 0.05,
                "forward_kernel_kl_mode": "clipped",
                "forward_kernel_kl_bound": 0.04,
                "update_forward_kernel_kl_lagrangian": True,
            },
        ),
        (
            DAMDPWPO,
            DiffusionActorQ,
            {
                "kl_bound": 0.05,
                "gaussian_fisher_preconditioning": True,
                "actor_kl_clip_mode": "clipped",
                "update_kl_lagrangian": True,
            },
        ),
    ],
)
def test_diffusion_algorithms_complete_collection_and_update(
    algorithm_class: AlgorithmFactory,
    policy_class: PolicyClass,
    algorithm_cfg: dict,
) -> None:
    torch.manual_seed(7)
    policy, storage, obs = _make_policy_and_storage(policy_class)
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        learning_rate=3.0e-4,
        normalize_rewards=False,
        reward_norm_use_ema=False,
        rnd_cfg=None,
        symmetry_cfg=None,
        **algorithm_cfg,
    )

    for base_step in range(storage.num_base_steps):
        actions = algorithm.act(obs)
        assert actions.shape == (storage.num_envs, 1)
        assert torch.all(actions.abs() <= 1.0)
        next_obs = TensorDict(
            {"policy": torch.randn(storage.num_envs, 2)},
            batch_size=[storage.num_envs],
        )
        dones = torch.zeros(storage.num_envs, dtype=torch.bool)
        if base_step == 0:
            dones[0] = True
        algorithm.process_env_step(
            next_obs,
            torch.randn(storage.num_envs),
            dones,
            {
                "time_outs": dones.clone(),
                "terminal_observations": TensorDict(
                    {"policy": torch.randn(storage.num_envs, 2)},
                    batch_size=[storage.num_envs],
                ),
            },
        )
        obs = next_obs

    assert storage.is_full
    algorithm.compute_returns(obs)
    metrics = algorithm.update()

    assert storage.step == 0
    assert metrics
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())
    assert metrics["ForwardKernelKL/measured"] == pytest.approx(1.0)
    assert metrics["ForwardKernelTrustRegion/enabled"] == pytest.approx(
        float(algorithm.forward_kernel_kl_enabled)
    )
    if algorithm.diffusion_timestep_sampling == "uniform":
        expected_probability = 1.0 / policy.diffusion_steps
        assert metrics["TimestepSampling/enabled"] == pytest.approx(1.0)
        assert metrics["TimestepSampling/num_sampled_steps"] == pytest.approx(1.0)
        for step in range(policy.diffusion_steps):
            assert metrics[f"TimestepSampling/probability_{step}"] == pytest.approx(
                expected_probability
            )
    if algorithm_class is DAMDPPPO and not algorithm.update_entropy_lagrangian:
        # Fixed-temperature PPO must report the effective configured value,
        # not the dormant policy-temperature parameter.
        assert metrics["Lagrange/temperature"] == pytest.approx(0.01)


@pytest.mark.parametrize(
    ("algorithm_class", "policy_class", "algorithm_cfg"),
    [
        (DAMDPPPO, DiffusionActorCritic, {"temperature": 0.01}),
        (DAMDPREPPO, DiffusionActorQ, {"kl_bound": 0.05}),
        (DAMDPWPO, DiffusionActorQ, {"kl_bound": 0.05}),
    ],
)
def test_action_transform_jacobian_completes_each_da_mdp_update(
    algorithm_class: AlgorithmFactory,
    policy_class: PolicyClass,
    algorithm_cfg: dict[str, object],
) -> None:
    torch.manual_seed(31)
    policy, storage, obs = _make_policy_and_storage(
        policy_class,
        # The Jacobian variant requires the full invertible transform range.
        policy_cfg={"final_action_transform": "erf", "final_action_clip": 1.0},
    )
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        learning_rate=3.0e-4,
        include_action_transform_jacobian=True,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
        **algorithm_cfg,
    )

    for _ in range(storage.num_base_steps):
        actions = algorithm.act(obs)
        assert torch.all(actions >= -1.0)
        assert torch.all(actions <= 1.0)
        next_obs = TensorDict(
            {"policy": torch.randn(storage.num_envs, 2)},
            batch_size=[storage.num_envs],
        )
        algorithm.process_env_step(
            next_obs,
            torch.randn(storage.num_envs),
            torch.zeros(storage.num_envs, dtype=torch.bool),
            {"time_outs": torch.zeros(storage.num_envs, dtype=torch.bool)},
        )
        obs = next_obs

    algorithm.compute_returns(obs)
    metrics = algorithm.update()
    assert torch.isfinite(
        torch.tensor(metrics["Entropy/action_log_abs_det_jacobian"])
    )


@pytest.mark.parametrize(
    ("transform", "estimator"),
    [
        ("tanh_clip", "fresh_terminal_sample"),
        ("erf", "fresh_terminal_erf_gaussian"),
    ],
)
def test_reppo_temperature_action_jacobian_estimator_completes_update(
    transform: str,
    estimator: str,
) -> None:
    torch.manual_seed(37)
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={
            "final_action_transform": transform,
            "final_action_erf_scale": 1.0,
        },
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        learning_rate=3.0e-4,
        include_action_transform_jacobian=True,
        temperature_action_jacobian_estimator=estimator,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    for _ in range(storage.num_base_steps):
        algorithm.act(obs)
        next_obs = TensorDict(
            {"policy": torch.randn(storage.num_envs, 2)},
            batch_size=[storage.num_envs],
        )
        algorithm.process_env_step(
            next_obs,
            torch.randn(storage.num_envs),
            torch.zeros(storage.num_envs, dtype=torch.bool),
            {"time_outs": torch.zeros(storage.num_envs, dtype=torch.bool)},
        )
        obs = next_obs

    algorithm.compute_returns(obs)
    metrics = algorithm.update()

    assert torch.isfinite(
        torch.tensor(
            metrics[
                "Entropy/temperature_action_log_abs_det_jacobian"
            ]
        )
    )
    assert metrics[
        f"Entropy/temperature_jacobian_estimator_{estimator}"
    ] == pytest.approx(1.0)
    assert metrics["Entropy/temperature_jacobian_estimator_disabled"] == (
        pytest.approx(0.0)
    )
    assert metrics["Entropy/transformed_lower_bound"] == pytest.approx(
        metrics["Entropy/path_lower_bound"]
        + metrics["Entropy/temperature_action_log_abs_det_jacobian"]
    )


@pytest.mark.parametrize("entropy_mode", sorted(DAMDPPPO.ENTROPY_ACTOR_LOSS_MODES))
@pytest.mark.parametrize(
    ("actor_jacobian", "temperature_estimator", "expected_jacobian"),
    [
        (False, "disabled", 0.0),
        (True, "disabled", 0.0),
        (True, "fresh_terminal_sample", -0.7),
    ],
)
def test_ppo_temperature_counts_only_the_selected_jacobian_once(
    monkeypatch: pytest.MonkeyPatch,
    entropy_mode: str,
    actor_jacobian: bool,
    temperature_estimator: str,
    expected_jacobian: float,
) -> None:
    torch.manual_seed(41)
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=2,
        num_base_steps=1,
        diffusion_steps=2,
        critic_output_type="scalar",
        policy_cfg={"final_action_transform": "tanh_clip", "final_action_clip": 1.0},
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        critic_loss_type="mse",
        entropy_actor_loss_mode=entropy_mode,
        include_action_transform_jacobian=actor_jacobian,
        temperature_action_jacobian_estimator=temperature_estimator,
        target_entropy=-4.35,
        target_entropy_prior_std=None,
        use_log_dual_loss=True,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    # A constant transform contribution makes zero, one, and two corrections
    # distinguishable without relying on the random terminal action samples.
    monkeypatch.setattr(
        policy,
        "action_log_abs_det_jacobian",
        lambda latent: latent.new_full((*latent.shape[:-1], 1), -0.7),
    )
    algorithm.act(obs)
    algorithm.process_env_step(
        obs,
        torch.ones(storage.num_envs),
        torch.zeros(storage.num_envs, dtype=torch.bool),
        {"time_outs": torch.zeros(storage.num_envs, dtype=torch.bool)},
    )
    algorithm.compute_returns(obs)
    original_sample_step = policy.sample_step

    def sample_with_known_log_ratio(*args: object, **kwargs: object) -> DiffusionTransition:
        transition = original_sample_step(*args, **kwargs)
        return replace(transition, q_log_prob=transition.p_log_prob + 2.0)

    monkeypatch.setattr(policy, "sample_step", sample_with_known_log_ratio)
    batch = next(storage.mini_batch_generator(1, include_terminal_companion=True))
    augmented = algorithm.augmented_from_batch(batch)
    evaluation = algorithm.evaluate_current_step(batch, augmented)
    output = algorithm._actor_loss(batch, augmented, evaluation)

    # Two denoising steps with log(q/p)=2 give H_X = H_prior - 4.
    latent_entropy = policy.log_alpha_temp.new_tensor(algorithm.prior_entropy - 4.0)
    torch.testing.assert_close(output.metrics["Entropy/path_lower_bound"], latent_entropy)
    torch.testing.assert_close(
        output.metrics["Entropy/transformed_lower_bound"],
        latent_entropy + expected_jacobian,
    )
    output.loss.backward()
    # The chosen target puts the latent and transformed estimates on opposite
    # sides: the temperature must decrease for one and increase for the other.
    torch.testing.assert_close(
        policy.log_alpha_temp.grad,
        policy.log_alpha_temp.new_tensor(0.35 + expected_jacobian),
    )


def test_temperature_action_jacobian_estimator_requires_actor_correction() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    with pytest.raises(ValueError, match="include_action_transform_jacobian"):
        DAMDPREPPO(
            policy,
            storage,
            temperature_action_jacobian_estimator="fresh_terminal_sample",
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_exact_temperature_action_jacobian_estimator_requires_erf() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    with pytest.raises(ValueError, match="final_action_transform: erf"):
        DAMDPREPPO(
            policy,
            storage,
            include_action_transform_jacobian=True,
            temperature_action_jacobian_estimator=(
                "fresh_terminal_erf_gaussian"
            ),
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


@pytest.mark.parametrize("algorithm_class", [DAMDPREPPO, DAMDPWPO])
def test_q_rollout_rewards_use_successor_log_ratio(
    algorithm_class: AlgorithmFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        num_envs=2,
        num_base_steps=1,
        diffusion_steps=2,
        critic_output_type="scalar",
    )
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="mse",
        desired_kl=0.05,
        kl_bound=0.05,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    with torch.no_grad():
        policy.log_alpha_temp.fill_(math.log(0.1))

    # Two rollout transitions followed by the sampled successor transition
    # paired with the final-row Q bootstrap.
    prescribed_ratios = iter((2.0, 3.0, 5.0))
    original_sample_step = policy.sample_step

    def sample_step_with_prescribed_ratio(
        *args: object,
        **kwargs: object,
    ) -> DiffusionTransition:
        transition = original_sample_step(*args, **kwargs)
        ratio = next(prescribed_ratios)
        return replace(
            transition,
            q_log_prob=transition.p_log_prob + ratio,
        )

    monkeypatch.setattr(policy, "sample_step", sample_step_with_prescribed_ratio)

    algorithm.act(obs)
    next_obs = TensorDict(
        {"policy": torch.randn(storage.num_envs, 2)},
        batch_size=[storage.num_envs],
    )
    algorithm.process_env_step(
        next_obs,
        torch.full((storage.num_envs,), 7.0),
        torch.tensor([False, True]),
        {"time_outs": torch.tensor([False, False])},
    )

    # The current ratios remain 2 and 3 in storage, but the Q rewards use 3
    # and 5 respectively.  A true terminal has no successor entropy term.
    stored_ratios = storage.old_q_log_probs - storage.old_p_log_probs
    torch.testing.assert_close(
        stored_ratios[:, :, 0],
        torch.tensor([[2.0, 2.0], [3.0, 3.0]]),
    )
    expected = torch.tensor(
        [
            [-0.3, -0.3],
            [7.0 - 0.99 * 0.5, 7.0],
        ]
    )
    torch.testing.assert_close(storage.old_soft_rewards[:, :, 0], expected)


@pytest.mark.parametrize("algorithm_class", [DAMDPREPPO, DAMDPWPO])
def test_q_rollout_reward_uses_successor_terminal_jacobian(
    algorithm_class: AlgorithmFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=2,
        critic_output_type="scalar",
        policy_cfg={"final_action_transform": "erf", "final_action_clip": 1.0},
    )
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="mse",
        desired_kl=0.05,
        kl_bound=0.05,
        include_action_transform_jacobian=True,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    with torch.no_grad():
        policy.log_alpha_temp.fill_(math.log(0.1))

    sampled_transitions = []
    prescribed_ratios = iter((2.0, 3.0, 5.0))
    original_sample_step = policy.sample_step

    def sample_step_with_prescribed_ratio(
        *args: object,
        **kwargs: object,
    ) -> DiffusionTransition:
        transition = original_sample_step(*args, **kwargs)
        transition = replace(
            transition,
            q_log_prob=transition.p_log_prob + next(prescribed_ratios),
        )
        sampled_transitions.append(transition)
        return transition

    monkeypatch.setattr(policy, "sample_step", sample_step_with_prescribed_ratio)

    algorithm.act(obs)
    next_obs = TensorDict(
        {"policy": torch.randn(1, 2)},
        batch_size=[1],
    )
    algorithm.process_env_step(
        next_obs,
        torch.tensor([7.0]),
        torch.tensor([False]),
        {"time_outs": torch.tensor([False])},
    )

    successor_terminal_log_det = policy.action_log_abs_det_jacobian(
        sampled_transitions[1].next_latent
    ).squeeze()
    expected = torch.stack(
        (
            -0.3 + 0.1 * successor_terminal_log_det,
            successor_terminal_log_det.new_tensor(7.0 - 0.99 * 0.5),
        )
    )
    torch.testing.assert_close(storage.old_soft_rewards[:, 0, 0], expected)


def test_single_step_q_boundary_uses_successor_terminal_jacobian(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
        critic_output_type="scalar",
        policy_cfg={"final_action_transform": "tanh_clip"},
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="mse",
        desired_kl=0.05,
        kl_bound=0.05,
        include_action_transform_jacobian=True,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    with torch.no_grad():
        policy.log_alpha_temp.fill_(math.log(0.1))

    sampled_transitions = []
    prescribed_ratios = iter((2.0, 5.0))
    original_sample_step = policy.sample_step

    def sample_step_with_prescribed_ratio(
        *args: object,
        **kwargs: object,
    ) -> DiffusionTransition:
        transition = original_sample_step(*args, **kwargs)
        transition = replace(
            transition,
            q_log_prob=transition.p_log_prob + next(prescribed_ratios),
        )
        sampled_transitions.append(transition)
        return transition

    monkeypatch.setattr(policy, "sample_step", sample_step_with_prescribed_ratio)

    algorithm.act(obs)
    next_obs = TensorDict(
        {"policy": torch.randn(1, 2)},
        batch_size=[1],
    )
    algorithm.process_env_step(
        next_obs,
        torch.tensor([7.0]),
        torch.tensor([False]),
        {"time_outs": torch.tensor([False])},
    )

    successor_log_det = policy.action_log_abs_det_jacobian(
        sampled_transitions[1].next_latent
    ).squeeze()
    expected = 7.0 - 0.99 * 0.1 * (5.0 - successor_log_det)
    torch.testing.assert_close(
        storage.old_soft_rewards[0, 0, 0],
        expected,
    )


def test_ppo_uses_current_terminal_jacobian_but_latent_temperature_entropy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=2,
        critic_output_type="scalar",
        policy_cfg={"final_action_transform": "erf"},
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="mse",
        temperature=0.1,
        include_action_transform_jacobian=True,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    sampled_transitions = []
    prescribed_ratios = iter((2.0, 3.0))
    original_sample_step = policy.sample_step

    def sample_step_with_prescribed_ratio(
        *args: object,
        **kwargs: object,
    ) -> DiffusionTransition:
        transition = original_sample_step(*args, **kwargs)
        transition = replace(
            transition,
            q_log_prob=transition.p_log_prob + next(prescribed_ratios),
        )
        sampled_transitions.append(transition)
        return transition

    monkeypatch.setattr(policy, "sample_step", sample_step_with_prescribed_ratio)

    algorithm.act(obs)
    next_obs = TensorDict(
        {"policy": torch.randn(1, 2)},
        batch_size=[1],
    )
    algorithm.process_env_step(
        next_obs,
        torch.tensor([7.0]),
        torch.tensor([False]),
        {"time_outs": torch.tensor([False])},
    )

    terminal_log_det = policy.action_log_abs_det_jacobian(
        sampled_transitions[1].next_latent
    ).squeeze()
    expected = torch.stack(
        (
            terminal_log_det.new_tensor(-0.2),
            7.0 - 0.3 + 0.1 * terminal_log_det,
        )
    )
    torch.testing.assert_close(storage.old_soft_rewards[:, 0, 0], expected)

    latent_log_ratio = torch.tensor([[3.0]])
    entropy_batch = {"chain_sum_weight": torch.ones(1, 1)}
    entropy_lower = algorithm._importance_corrected_entropy_lower_bound(
        entropy_batch,
        latent_log_ratio,
    )
    torch.testing.assert_close(
        entropy_lower,
        torch.tensor([[algorithm.prior_entropy - 3.0]]),
    )


@pytest.mark.parametrize(
    ("algorithm_class", "policy_class", "algorithm_cfg"),
    [
        (DAMDPPPO, DiffusionActorCritic, {"temperature": 0.01}),
        (DAMDPREPPO, DiffusionActorQ, {"kl_bound": 0.05}),
        (DAMDPWPO, DiffusionActorQ, {"kl_bound": 0.05}),
    ],
)
def test_bounded_beta_diffusion_completes_each_da_mdp_update(
    algorithm_class: AlgorithmFactory,
    policy_class: PolicyClass,
    algorithm_cfg: dict[str, object],
) -> None:
    torch.manual_seed(13)
    policy, storage, obs = _make_policy_and_storage(
        policy_class,
        policy_cfg={
            "sde_formulation": "dmerl_langevin",
            "use_beta_diffusion": True,
            "beta_prior_alpha": 2.0,
            "beta_prior_beta": 2.0,
            "beta_diffusion_schedule": "cosine",
            "final_action_transform": "raw_clip",
        },
    )
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        learning_rate=3.0e-4,
        target_entropy_factor=-4.0,
        target_entropy_prior_std=None,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
        **algorithm_cfg,
    )

    for _ in range(storage.num_base_steps):
        actions = algorithm.act(obs)
        assert torch.all(actions > -1.0)
        assert torch.all(actions < 1.0)
        next_obs = TensorDict(
            {"policy": torch.randn(storage.num_envs, 2)},
            batch_size=[storage.num_envs],
        )
        algorithm.process_env_step(
            next_obs,
            torch.randn(storage.num_envs),
            torch.zeros(storage.num_envs, dtype=torch.bool),
            {"time_outs": torch.zeros(storage.num_envs, dtype=torch.bool)},
        )
        obs = next_obs

    algorithm.compute_returns(obs)
    metrics = algorithm.update()
    assert metrics
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


@pytest.mark.parametrize(
    ("algorithm_class", "policy_class", "algorithm_cfg"),
    [
        (DAMDPPPO, DiffusionActorCritic, {"temperature": 0.01}),
        (DAMDPREPPO, DiffusionActorQ, {"kl_bound": 0.05}),
        (DAMDPWPO, DiffusionActorQ, {"kl_bound": 0.05}),
    ],
)
def test_soft_box_action_barrier_completes_each_da_mdp_update(
    algorithm_class: AlgorithmFactory,
    policy_class: PolicyClass,
    algorithm_cfg: dict[str, object],
) -> None:
    torch.manual_seed(17)
    policy, storage, obs = _make_policy_and_storage(
        policy_class,
        policy_cfg={
            "sde_formulation": "dmerl_langevin",
            "prior_std": 0.5,
            "use_soft_box_action_barrier": True,
            "soft_box_action_bound": 1.2,
            "soft_box_action_temperature": 0.1,
            "soft_box_action_penalty_coef": 1.0,
            "final_action_transform": "raw_clip",
        },
    )
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        learning_rate=3.0e-4,
        target_entropy_factor=-8.0,
        target_entropy_prior_std=None,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
        **algorithm_cfg,
    )

    for _ in range(storage.num_base_steps):
        actions = algorithm.act(obs)
        assert torch.all(actions >= -1.0)
        assert torch.all(actions <= 1.0)
        next_obs = TensorDict(
            {"policy": torch.randn(storage.num_envs, 2)},
            batch_size=[storage.num_envs],
        )
        algorithm.process_env_step(
            next_obs,
            torch.randn(storage.num_envs),
            torch.zeros(storage.num_envs, dtype=torch.bool),
            {"time_outs": torch.zeros(storage.num_envs, dtype=torch.bool)},
        )
        obs = next_obs

    penalties = storage.chain_view(storage.soft_box_penalties)
    torch.testing.assert_close(
        penalties[:, :-1],
        torch.zeros_like(penalties[:, :-1]),
    )
    assert torch.all(penalties[:, -1] >= 0.0)
    expected_barrier = (
        penalties[:, -1].mean().item()
        / policy.soft_box_action_penalty_coef
    )

    algorithm.compute_returns(obs)
    metrics = algorithm.update()
    assert metrics["SoftBox/enabled"] == pytest.approx(1.0)
    assert metrics["SoftBox/barrier"] == pytest.approx(expected_barrier)
    assert 0.0 <= metrics["SoftBox/clipped_coordinate_fraction"] <= 1.0
    assert all(torch.isfinite(torch.tensor(value)) for value in metrics.values())


def test_bounded_soft_box_reward_uses_smooth_floor_and_raw_q() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={
            "use_soft_box_action_barrier": True,
            "soft_box_action_bound": 1.2,
            "soft_box_action_temperature": 0.1,
            "soft_box_action_penalty_coef": 0.05,
            "final_action_transform": "raw_clip",
        },
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        bounded_shaped_reward_floor=-1.0,
        bounded_shaped_reward_smoothing=0.05,
        soft_box_reward_budget=1.0,
        normalize_rewards=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    environment_reward = torch.tensor([0.2, 0.5])
    box_penalty = torch.tensor([3.0, 0.1])

    shaped = algorithm.shaped_environment_reward(
        environment_reward,
        box_penalty,
    )
    expected = -1.0 + 0.05 * torch.nn.functional.softplus(
        (environment_reward - box_penalty + 1.0) / 0.05
    )

    torch.testing.assert_close(shaped, expected)
    assert policy._soft_box_q_mode == "learned_bounded_raw"
    assert policy.uses_analytic_soft_box_q_penalty is False
    assert shaped[0] >= -1.0


@pytest.mark.parametrize(
    ("reuse_setting", "expected_calls"),
    [(None, 2), (True, 1)],
)
def test_da_reppo_reverse_kernel_evaluation_reuse_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
    reuse_setting: bool | None,
    expected_calls: int,
) -> None:
    torch.manual_seed(23)
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        num_base_steps=1,
        diffusion_steps=2,
    )
    reuse_kwargs = (
        {}
        if reuse_setting is None
        else {"reuse_current_reverse_kernel_evaluation": reuse_setting}
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        learning_rate=3.0e-4,
        kl_bound=0.05,
        normalize_rewards=False,
        use_fused_adam=True,
        compile_train_modules=True,
        rnd_cfg=None,
        symmetry_cfg=None,
        **reuse_kwargs,
    )

    actions = algorithm.act(obs)
    next_obs = TensorDict(
        {"policy": torch.randn(storage.num_envs, 2)},
        batch_size=[storage.num_envs],
    )
    algorithm.process_env_step(
        next_obs,
        torch.randn(storage.num_envs),
        torch.zeros(storage.num_envs, dtype=torch.bool),
        {"time_outs": torch.zeros(storage.num_envs, dtype=torch.bool)},
    )
    assert actions.shape == (storage.num_envs, 1)
    algorithm.compute_returns(next_obs)

    calls = 0
    original = algorithm.policy.reverse_distribution

    def counted_reverse_distribution(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(
        algorithm.policy,
        "reverse_distribution",
        counted_reverse_distribution,
    )
    metrics = algorithm.update()

    assert calls == expected_calls
    assert algorithm.reuse_current_reverse_kernel_evaluation is bool(
        reuse_setting
    )
    # CUDA-only acceleration requests must degrade cleanly on CPU.
    assert metrics["Perf/fused_adam"] == pytest.approx(0.0)
    assert metrics["Perf/compiled_train_modules"] == pytest.approx(0.0)


def test_bounded_beta_wpo_rejects_gaussian_fisher_preconditioning() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={
            "sde_formulation": "dmerl_langevin",
            "use_beta_diffusion": True,
            "final_action_transform": "raw_clip",
        },
    )
    with pytest.raises(ValueError, match="specific to Gaussian kernels"):
        DAMDPWPO(
            policy,
            storage,
            gaussian_fisher_preconditioning=True,
            desired_kl=0.05,
            kl_bound=0.05,
            target_entropy_prior_std=None,
            critic_loss_type="hl_gauss",
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_da_wpo_rejects_terminal_coefficient_reuse() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    policy.diffusion.reuse_terminal_diffusion_coefficient = True

    with pytest.raises(ValueError, match="DA-MDP:WPO requires"):
        DAMDPWPO(
            policy,
            storage,
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


@pytest.mark.parametrize("learn_eta", [False, True])
def test_da_wpo_shared_linear_coefficients_survive_update(learn_eta: bool) -> None:
    torch.manual_seed(7)
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        diffusion_steps=4,
        policy_cfg={
            "sde_formulation": "dmerl_langevin",
            "dt_schedule": "explicit",
            "dt": [0.2896875, 0.1940625, 0.0984375, 0.0028125],
            "friction": 0.25,
            "normalize_dt": True,
            "learn_dt": False,
            "learn_friction": False,
            "learn_eta": learn_eta,
            "per_step_eta": True,
            "use_shared_transition_coefficient": True,
        },
    )
    algorithm = DAMDPWPO(policy, storage, num_learning_epochs=2, num_mini_batches=2,
        critic_loss_type="hl_gauss", kl_bound=0.02, use_q_gradient_drift=True,
        rnd_cfg=None, symmetry_cfg=None)
    before = policy.diffusion.eta.detach().clone()
    torch.testing.assert_close(before[:4, 0], torch.tensor([1.15875, .77625, .39375, .01125]))
    for _ in range(storage.num_base_steps):
        algorithm.act(obs)
        algorithm.process_env_step(obs, torch.randn(storage.num_envs),
            torch.zeros(storage.num_envs, dtype=torch.bool),
            {"time_outs": torch.zeros(storage.num_envs, dtype=torch.bool)})
    algorithm.compute_returns(obs)
    metrics = algorithm.update()
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["ForwardKernelKL/measured"] == 1
    after = policy.diffusion.eta.detach()
    assert (not torch.equal(before, after)) == learn_eta
    latent = policy.sample_prior(policy.get_actor_state(obs))
    for step in range(4):
        augmented = policy.build_augmented(obs, latent, step)
        transition = policy.sample_step(augmented)
        torch.testing.assert_close(transition.q_scale, transition.p_scale, rtol=0, atol=0)
        torch.testing.assert_close(transition.q_scale,
            (2 * after[step]).sqrt().expand_as(transition.q_scale))
        latent = transition.next_latent.detach()


def test_da_wpo_rejects_removed_actor_sampling_policy_option() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)

    with pytest.raises(ValueError, match=r"actor_sampling_policy.*removed"):
        DAMDPWPO(
            policy,
            storage,
            actor_sampling_policy="rollout",
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_da_wpo_fisher_preconditioning_keeps_kl_trust_region_active() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)

    algorithm = DAMDPWPO(
        policy,
        storage,
        gaussian_fisher_preconditioning=True,
        actor_kl_clip_mode="clipped",
        update_kl_lagrangian=True,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert algorithm.gaussian_fisher_preconditioning
    assert algorithm.actor_kl_clip_mode == "clipped"
    assert algorithm.update_kl_lagrangian


@pytest.mark.parametrize(
    ("algorithm_class", "policy_class"),
    [
        (DAMDPPPO, DiffusionActorCritic),
        (DAMDPREPPO, DiffusionActorQ),
        (DAMDPWPO, DiffusionActorQ),
    ],
)
def test_da_mdp_kl_bound_uses_sqrt_action_chunk_scaling_by_default(
    algorithm_class: AlgorithmFactory,
    policy_class: PolicyClass,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        policy_class,
        action_chunk_size=4,
    )
    algorithm = algorithm_class(
        policy,
        storage,
        update_kl_lagrangian=True,
        kl_bound=0.05,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.configured_kl_bound == pytest.approx(0.05)
    assert algorithm.kl_bound == pytest.approx(0.10)
    assert algorithm.kl_bound_action_chunk_multiplier == pytest.approx(2.0)


def test_da_mdp_kl_bound_retains_explicit_linear_action_chunk_scaling() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        action_chunk_size=4,
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        kl_bound=0.05,
        scale_kl_bound_by_action_chunk_size="linear",
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.configured_kl_bound == pytest.approx(0.05)
    assert algorithm.kl_bound == pytest.approx(0.20)
    assert algorithm.kl_bound_action_chunk_multiplier == pytest.approx(4.0)


def test_da_mdp_kl_bound_action_chunk_scaling_can_be_disabled() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        action_chunk_size=4,
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        kl_bound=0.05,
        scale_kl_bound_by_action_chunk_size=False,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.configured_kl_bound == pytest.approx(0.05)
    assert algorithm.kl_bound == pytest.approx(0.05)
    assert algorithm.kl_bound_action_chunk_multiplier == pytest.approx(1.0)


def test_forward_kernel_kl_bound_scales_once_and_can_override_main_scaling() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        action_chunk_size=4,
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        kl_bound=0.05,
        forward_kernel_kl_mode="value",
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert algorithm.configured_forward_kernel_kl_bound == pytest.approx(0.05)
    assert algorithm.forward_kernel_kl_bound == pytest.approx(0.10)
    assert algorithm.forward_kernel_kl_bound_action_chunk_multiplier == pytest.approx(2.0)

    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        action_chunk_size=4,
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        kl_bound=0.05,
        forward_kernel_kl_mode="value",
        forward_kernel_kl_bound=0.03,
        scale_forward_kernel_kl_bound_by_action_chunk_size=False,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert algorithm.configured_forward_kernel_kl_bound == pytest.approx(0.03)
    assert algorithm.forward_kernel_kl_bound == pytest.approx(0.03)
    assert algorithm.forward_kernel_kl_bound_action_chunk_multiplier == pytest.approx(1.0)


def test_final_reward_auxiliary_keeps_terminal_timeout_and_rollout_tail_rows() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=3,
        num_base_steps=3,
        diffusion_steps=2,
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        critic_auxiliary_loss_coef=0.1,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    storage.step = storage.num_augmented_steps
    algorithm._last_reward_scale = 1.0

    # These are the final diffusion rows for three environment transitions:
    # a true terminal, a time-limit truncation, and the final rollout row.
    batch = {
        "augmented_step_index": torch.tensor([1, 3, 5]),
        "environment_index": torch.tensor([0, 1, 2]),
        "diffusion_step": torch.tensor([[1], [1], [1]]),
        "boundary": torch.tensor([[True], [True], [False]]),
        "termination": torch.tensor([[True], [False], [False]]),
        "truncation": torch.tensor([[False], [True], [False]]),
        "loss_mask": torch.ones(3, 1, dtype=torch.bool),
        "raw_env_reward": torch.tensor([[2.0], [3.0], [4.0]]),
    }
    # Successor validity is shared by loss evaluation and full-rollout sampling
    # statistics, so this synthetic minibatch must agree with its source rows.
    rows, envs = batch["augmented_step_index"], batch["environment_index"]
    storage.terminations[rows, envs] = batch["termination"]
    storage.truncations[rows, envs] = batch["truncation"]
    predicted_reward = torch.zeros(3, 1, requires_grad=True)
    predicted_next_features = torch.zeros(3, 2, requires_grad=True)
    predicted_next_diffusion_features = torch.zeros(3, 2, requires_grad=True)
    evaluation = SimpleNamespace(
        value=torch.zeros(3, 1),
        predicted_reward=predicted_reward,
        predicted_next_features=predicted_next_features,
        predicted_next_diffusion_features=predicted_next_diffusion_features,
    )

    loss, metrics = algorithm._critic_auxiliary_loss(batch, None, evaluation)
    loss.backward()

    # Immediate rewards remain known at all three rows even though none has a
    # retained successor from which to construct an environment-feature target.
    torch.testing.assert_close(metrics["Critic/aux_reward"], torch.tensor(29.0 / 6.0))
    torch.testing.assert_close(metrics["Critic/aux_reward_fraction"], torch.tensor(1.0))
    torch.testing.assert_close(
        metrics["Critic/aux_environment_feature"],
        torch.tensor(0.0),
    )
    torch.testing.assert_close(
        metrics["Critic/aux_environment_feature_fraction"],
        torch.tensor(0.0),
    )
    assert torch.all(predicted_reward.grad.abs() > 0)
    torch.testing.assert_close(
        predicted_next_features.grad,
        torch.zeros_like(predicted_next_features),
    )


def test_positive_auxiliary_coefficient_requires_critic_auxiliary_heads() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        critic_auxiliary_heads=False,
    )

    with pytest.raises(ValueError, match="constructed without auxiliary heads"):
        DAMDPPPO(
            policy,
            storage,
            critic_loss_type="hl_gauss",
            critic_auxiliary_loss_coef=0.1,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


@pytest.mark.parametrize(
    ("normalize_advantages", "expected_scale"),
    [
        (False, 1.0),
        (True, (torch.tensor([1.0, 2.0, 5.0]).std(unbiased=False) + 1.0e-8).item()),
    ],
)
def test_da_ppo_advantage_normalization_matches_dmerl(
    normalize_advantages: bool,
    expected_scale: float,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=3,
        num_base_steps=1,
        diffusion_steps=1,
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        temperature=2.0,
        update_entropy_lagrangian=False,
        entropy_actor_loss_mode=None,
        normalize_advantage_per_mini_batch=normalize_advantages,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    raw_advantage = torch.tensor([[1.0], [2.0], [5.0]])
    zeros = torch.zeros_like(raw_advantage)
    batch = {
        "old_q_log_prob": zeros,
        "termination": torch.zeros_like(raw_advantage, dtype=torch.bool),
        "raw_env_reward": zeros,
        "raw_actor_advantage": raw_advantage,
        "old_soft_reward": zeros,
        "gamma": torch.ones_like(raw_advantage),
        "loss_mask": torch.ones_like(raw_advantage, dtype=torch.bool),
    }
    destination_log_prob = torch.zeros_like(raw_advantage, requires_grad=True)
    evaluation = SimpleNamespace(
        q_log_prob=zeros,
        p_log_prob=destination_log_prob,
        log_ratio=zeros,
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    # DMERL always subtracts the minibatch mean. Setting normalization false
    # skips only division by the standard deviation.
    torch.testing.assert_close(
        output.metrics["PPO/advantage_center"],
        raw_advantage.mean(),
    )
    torch.testing.assert_close(
        output.metrics["PPO/advantage_scale"],
        torch.tensor(expected_scale),
    )
    torch.testing.assert_close(
        output.metrics["PPO/reverse_loss"],
        torch.tensor(0.0),
        atol=1.0e-6,
        rtol=0.0,
    )
    torch.testing.assert_close(
        destination_log_prob.grad,
        torch.full_like(destination_log_prob, -2.0 / (3.0 * expected_scale)),
    )


def test_da_ppo_explicit_entropy_mode_validation() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorCritic)
    with pytest.raises(ValueError, match="entropy_actor_loss_mode"):
        DAMDPPPO(
            policy,
            storage,
            entropy_actor_loss_mode="unknown",
            critic_loss_type="hl_gauss",
            rnd_cfg=None,
            symmetry_cfg=None,
        )

    policy, storage, _ = _make_policy_and_storage(DiffusionActorCritic)
    with pytest.raises(ValueError, match="not both"):
        DAMDPPPO(
            policy,
            storage,
            separate_entropy_loss=True,
            entropy_actor_loss_mode="separate_path_loss",
            critic_loss_type="hl_gauss",
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_da_ppo_defaults_to_fresh_forward_soft_advantage_mode() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorCritic)
    algorithm = DAMDPPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert {
        "soft_advantage_fresh_forward",
        "soft_advantage_clipped_forward",
        "separate_path_loss",
    } == DAMDPPPO.ENTROPY_ACTOR_LOSS_MODES
    assert algorithm.entropy_actor_loss_mode == "soft_advantage_fresh_forward"
    assert algorithm.include_entropy_in_returns
    assert algorithm.entropy_reward_mode == "undiscounted"


def test_da_ppo_clipped_forward_replaces_immediate_reward_and_uses_stored_destination() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=2,
        num_base_steps=1,
        diffusion_steps=1,
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        temperature=2.0,
        update_entropy_lagrangian=False,
        entropy_actor_loss_mode="soft_advantage_clipped_forward",
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    zeros = torch.zeros(2, 1)
    destination_log_prob = torch.tensor([[-2.0], [-4.0]], requires_grad=True)
    batch = {
        "old_q_log_prob": zeros,
        # Explicit corrected modes must not suppress or discount the path cost.
        "termination": torch.ones(2, 1, dtype=torch.bool),
        "raw_env_reward": torch.tensor([[1.0], [2.0]]),
        "raw_actor_advantage": torch.tensor([[10.0], [20.0]]),
        "old_soft_reward": torch.tensor([[3.0], [7.0]]),
        "gamma": zeros,
        "loss_mask": torch.ones(2, 1, dtype=torch.bool),
    }
    evaluation = SimpleNamespace(
        q_log_prob=zeros,
        p_log_prob=destination_log_prob,
        log_ratio=torch.tensor([[2.0], [4.0]]),
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    # B = A_old - r_soft_old + r_env - alpha * (log q - log p) = [4, 7].
    torch.testing.assert_close(
        output.metrics["PPO/advantage_center"],
        torch.tensor(5.5),
    )
    torch.testing.assert_close(output.metrics["PPO/entropy_loss"], torch.tensor(0.0))
    torch.testing.assert_close(
        destination_log_prob.grad,
        torch.full_like(destination_log_prob, -1.0),
    )
    assert algorithm.include_entropy_in_returns
    assert algorithm.entropy_reward_mode == "undiscounted"


def test_da_ppo_separate_path_loss_uses_base_advantage_and_updates_each_path_side_once() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=2,
        num_base_steps=1,
        diffusion_steps=1,
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        temperature=2.0,
        update_entropy_lagrangian=False,
        entropy_actor_loss_mode="separate_path_loss",
        normalize_advantage_per_mini_batch=True,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    current_q_log_prob = torch.tensor([[1.0], [3.0]], requires_grad=True)
    current_p_log_prob = torch.zeros(2, 1, requires_grad=True)

    def sample_current_policy(
        augmented: DiffusionAugmentedObservation,
        *,
        deterministic: bool = False,
        reparameterize: bool = False,
    ) -> SimpleNamespace:
        del augmented, deterministic
        assert reparameterize
        return SimpleNamespace(
            next_latent=zeros,
            q_log_prob=current_q_log_prob,
            p_log_prob=current_p_log_prob,
            log_ratio=current_q_log_prob - current_p_log_prob,
        )

    algorithm.policy.sample_step = sample_current_policy
    zeros = torch.zeros(2, 1)
    stored_destination_log_prob = torch.zeros(2, 1, requires_grad=True)
    batch = {
        "old_q_log_prob": zeros,
        "termination": torch.ones(2, 1, dtype=torch.bool),
        "raw_env_reward": torch.tensor([[2.0], [1.0]]),
        "raw_actor_advantage": torch.tensor([[3.0], [9.0]]),
        "old_soft_reward": torch.tensor([[1.0], [2.0]]),
        "gamma": zeros,
        "loss_mask": torch.ones(2, 1, dtype=torch.bool),
    }
    evaluation = SimpleNamespace(
        q_log_prob=zeros,
        p_log_prob=stored_destination_log_prob,
        log_ratio=zeros,
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    # Reward advantages are [4, 8], hence mean=6 and population std=2.
    torch.testing.assert_close(output.metrics["PPO/advantage_center"], torch.tensor(6.0))
    torch.testing.assert_close(output.metrics["PPO/advantage_scale"], torch.tensor(2.0))
    torch.testing.assert_close(output.metrics["PPO/entropy_loss"], torch.tensor(2.0))
    torch.testing.assert_close(current_q_log_prob.grad, torch.full_like(current_q_log_prob, 0.5))
    torch.testing.assert_close(
        current_p_log_prob.grad,
        torch.full_like(current_p_log_prob, -0.5),
    )
    assert stored_destination_log_prob.grad is None
    assert algorithm.include_entropy_in_returns


def test_da_ppo_fresh_forward_uses_unmasked_nonreparameterized_current_samples() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=2,
        num_base_steps=1,
        diffusion_steps=1,
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        temperature=2.0,
        update_entropy_lagrangian=False,
        entropy_actor_loss_mode="soft_advantage_fresh_forward",
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    fresh_q_log_prob = torch.zeros(2, 1, requires_grad=True)
    fresh_p_log_prob = torch.zeros(2, 1, requires_grad=True)
    captured: dict[str, bool] = {}

    def sample_current_policy(
        augmented: DiffusionAugmentedObservation,
        *,
        deterministic: bool = False,
        reparameterize: bool = False,
    ) -> SimpleNamespace:
        del augmented, deterministic
        captured["reparameterize"] = reparameterize
        return SimpleNamespace(
            next_latent=torch.zeros(2, 1),
            q_log_prob=fresh_q_log_prob,
            p_log_prob=fresh_p_log_prob,
            log_ratio=fresh_q_log_prob - fresh_p_log_prob,
        )

    algorithm.policy.sample_step = sample_current_policy
    zeros = torch.zeros(2, 1)
    batch = {
        "old_q_log_prob": zeros,
        "termination": torch.ones(2, 1, dtype=torch.bool),
        "raw_env_reward": zeros,
        "raw_actor_advantage": torch.tensor([[1.0], [-1.0]]),
        "old_soft_reward": zeros,
        "gamma": zeros,
        "loss_mask": torch.ones(2, 1, dtype=torch.bool),
    }
    evaluation = SimpleNamespace(
        q_log_prob=torch.log(torch.tensor([[1.3], [0.7]])).requires_grad_(),
        p_log_prob=zeros,
        log_ratio=zeros,
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    assert captured["reparameterize"] is False
    assert fresh_q_log_prob.grad is None
    torch.testing.assert_close(fresh_p_log_prob.grad, torch.full_like(fresh_p_log_prob, -1.0))
    torch.testing.assert_close(
        output.metrics["PPO/active_destination_fraction"],
        torch.tensor(1.0),
    )
    assert algorithm.include_entropy_in_returns


@pytest.mark.parametrize(
    ("log_ratio", "expected_gradient_sign"),
    [
        (2.0, -1),  # H=-2 is below the -1 target, so gradient descent raises alpha.
        (0.0, 1),  # H=0 is above the -1 target, so gradient descent lowers alpha.
    ],
)
def test_da_ppo_temperature_lagrangian_uses_fresh_on_policy_entropy(
    log_ratio: float,
    expected_gradient_sign: int,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        temperature=2.0e-4,
        temperature_lr=3.0e-4,
        update_entropy_lagrangian=True,
        entropy_actor_loss_mode=None,
        target_entropy=-1.0,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    captured: dict[str, bool] = {}

    def sample_current_policy(
        augmented: DiffusionAugmentedObservation,
        *,
        deterministic: bool = False,
        reparameterize: bool = False,
    ) -> SimpleNamespace:
        del augmented, deterministic
        captured["reparameterize"] = reparameterize
        current_log_ratio = torch.full((1, 1), log_ratio)
        return SimpleNamespace(
            next_latent=torch.zeros(1, 1),
            q_log_prob=current_log_ratio,
            p_log_prob=torch.zeros(1, 1),
            log_ratio=current_log_ratio,
        )

    algorithm.policy.sample_step = sample_current_policy
    zeros = torch.zeros(1, 1)
    batch = {
        "old_q_log_prob": zeros,
        "termination": torch.zeros(1, 1, dtype=torch.bool),
        "raw_env_reward": zeros,
        "raw_actor_advantage": zeros,
        "old_soft_reward": zeros,
        "gamma": torch.ones(1, 1),
        "loss_mask": torch.ones(1, 1, dtype=torch.bool),
    }
    evaluation = SimpleNamespace(
        q_log_prob=zeros,
        p_log_prob=zeros,
        # Deliberately disagree with the fresh transition: the temperature
        # update must not use this stored rollout-action estimate.
        log_ratio=torch.full((1, 1), -log_ratio),
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    assert captured["reparameterize"] is False
    assert torch.sign(policy.log_alpha_temp.grad).item() == expected_gradient_sign
    assert output.metrics["Entropy/path_target"] == pytest.approx(-1.0)
    assert output.metrics["Entropy/prior"] == pytest.approx(policy.diffusion.prior_entropy.item())
    reference_prior = 0.5 * policy.num_actions * math.log(2.0 * math.pi * math.e * 3.0**2)
    assert output.metrics["Entropy/prior_reference"] == pytest.approx(reference_prior)
    assert output.metrics["Entropy/target"] == pytest.approx(-1.0 + reference_prior)
    assert output.metrics["Entropy/gap"] == pytest.approx(
        -log_ratio + 1.0 + policy.diffusion.prior_entropy.item() - reference_prior
    )
    temperature_group = next(group for group in algorithm.optimizer.param_groups if group["name"] == "temperature")
    assert temperature_group["lr"] == pytest.approx(3.0e-4)


def test_da_ppo_separate_path_loss_samples_current_policy_without_importance_weights() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=2,
        num_base_steps=1,
        diffusion_steps=1,
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        temperature=2.0,
        update_entropy_lagrangian=False,
        entropy_actor_loss_mode="separate_path_loss",
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    current_log_ratio = torch.tensor([[1.0], [3.0]], requires_grad=True)
    captured: dict[str, bool] = {}

    def sample_current_policy(
        augmented: DiffusionAugmentedObservation,
        *,
        deterministic: bool = False,
        reparameterize: bool = False,
    ) -> SimpleNamespace:
        del augmented, deterministic
        captured["reparameterize"] = reparameterize
        return SimpleNamespace(
            next_latent=torch.zeros(2, 1),
            q_log_prob=current_log_ratio,
            p_log_prob=torch.zeros(2, 1),
            log_ratio=current_log_ratio,
        )

    algorithm.policy.sample_step = sample_current_policy
    zeros = torch.zeros(2, 1)
    batch = {
        # The stored-action importance ratio is two. It must affect only the
        # task PPO surrogate, not the separately sampled entropy objective.
        "old_q_log_prob": zeros,
        # Neither the augmented discount nor the termination mask belongs in
        # the separately sampled, standard PPO-style entropy objective.
        "termination": torch.tensor([[True], [False]]),
        "raw_env_reward": zeros,
        "raw_actor_advantage": zeros,
        "old_soft_reward": torch.full((2, 1), -100.0),
        "gamma": torch.tensor([[0.0], [0.5]]),
        "loss_mask": torch.ones(2, 1, dtype=torch.bool),
    }
    evaluation = SimpleNamespace(
        q_log_prob=torch.full((2, 1), torch.log(torch.tensor(2.0))),
        p_log_prob=zeros,
        log_ratio=torch.full((2, 1), 100.0),
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    assert captured["reparameterize"] is True
    assert output.metrics["PPO/entropy_loss"] == pytest.approx(4.0)
    torch.testing.assert_close(current_log_ratio.grad, torch.ones_like(current_log_ratio))
    assert algorithm.include_entropy_in_returns


@pytest.mark.parametrize("initial_temperature", [1.0e-8, 1.0e-2])
def test_da_ppo_log_temperature_dual_has_non_vanishing_gradient_and_uses_adam(
    initial_temperature: float,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
    )
    policy.log_alpha_temp.data.fill_(torch.log(torch.tensor(initial_temperature)).item())
    algorithm = DAMDPPPO(
        policy,
        storage,
        update_entropy_lagrangian=True,
        entropy_actor_loss_mode=None,
        use_log_temperature_dual_loss=True,
        target_entropy=-1.0,
        target_entropy_prior_std=None,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    fresh_log_ratio = torch.full((1, 1), 2.0)

    def sample_current_policy(
        augmented: DiffusionAugmentedObservation,
        *,
        deterministic: bool = False,
        reparameterize: bool = False,
    ) -> SimpleNamespace:
        del augmented, deterministic
        assert not reparameterize
        return SimpleNamespace(
            next_latent=torch.zeros(1, 1),
            q_log_prob=fresh_log_ratio,
            p_log_prob=torch.zeros(1, 1),
            log_ratio=fresh_log_ratio,
        )

    algorithm.policy.sample_step = sample_current_policy
    zeros = torch.zeros(1, 1)
    batch = {
        "old_q_log_prob": zeros,
        "termination": torch.zeros(1, 1, dtype=torch.bool),
        "raw_env_reward": zeros,
        "raw_actor_advantage": zeros,
        "old_soft_reward": zeros,
        "gamma": torch.ones(1, 1),
        "loss_mask": torch.ones(1, 1, dtype=torch.bool),
    }
    evaluation = SimpleNamespace(
        q_log_prob=zeros,
        p_log_prob=zeros,
        log_ratio=torch.full((1, 1), 2.0),
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    # H=-2 and H_target=-1, so gap=-1 independently of alpha=exp(rho).
    torch.testing.assert_close(policy.log_alpha_temp.grad, torch.tensor(-1.0))
    assert isinstance(algorithm.optimizer, torch.optim.Adam)


def test_da_ppo_log_temperature_dual_requires_temperature_updates() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
    )

    with pytest.raises(ValueError, match=r"requires.*update_entropy_lagrangian"):
        DAMDPPPO(
            policy,
            storage,
            update_entropy_lagrangian=False,
            use_log_temperature_dual_loss=True,
            critic_loss_type="hl_gauss",
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_da_ppo_defaults_to_log_coordinate_temperature_tuning() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorCritic)
    algorithm = DAMDPPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.update_entropy_lagrangian
    assert algorithm.use_policy_temperature
    assert algorithm.use_log_dual_loss


def test_diffusion_temperature_floor_prevents_exp_underflow() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        policy_cfg={"min_alpha_temp": 1.0e-8},
    )
    policy.log_alpha_temp.data.fill_(-1000.0)
    algorithm = DAMDPPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    metrics = algorithm._apply_temperature_update_clip()

    assert policy.alpha_temp.item() == pytest.approx(1.0e-8)
    assert policy.log_alpha_temp.item() == pytest.approx(math.log(1.0e-8))
    assert metrics["Lagrange/temperature_floor_clipped"].item() == pytest.approx(1.0)
    assert metrics["Lagrange/minimum_temperature"].item() == pytest.approx(1.0e-8)


@pytest.mark.parametrize(
    ("flag_config", "update_entropy_lagrangian"),
    [
        ({"use_log_dual_loss": True}, False),
        ({"use_log_temperature_dual_loss": True}, True),
    ],
)
def test_da_ppo_log_dual_also_has_non_vanishing_kl_gradient(
    flag_config: dict[str, bool],
    update_entropy_lagrangian: bool,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
    )
    policy.log_alpha_kl.data.fill_(torch.log(torch.tensor(1.0e-8)).item())
    algorithm = DAMDPPPO(
        policy,
        storage,
        temperature=0.0,
        entropy_actor_loss_mode=None,
        update_entropy_lagrangian=update_entropy_lagrangian,
        update_kl_lagrangian=True,
        target_entropy=0.0,
        kl_bound=0.1,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
        **flag_config,
    )
    if update_entropy_lagrangian:
        algorithm.policy.sample_step = lambda augmented, deterministic=False, reparameterize=False: SimpleNamespace(
            next_latent=torch.zeros(1, 1),
            q_log_prob=torch.zeros(1, 1),
            p_log_prob=torch.zeros(1, 1),
            log_ratio=torch.zeros(1, 1),
        )
    zeros = torch.zeros(1, 1)
    batch = {
        "old_q_log_prob": zeros,
        "old_q_mean": zeros,
        "old_q_std": torch.ones(1, 1),
        "termination": torch.zeros(1, 1, dtype=torch.bool),
        "raw_env_reward": zeros,
        "raw_actor_advantage": zeros,
        "old_soft_reward": zeros,
        "gamma": torch.ones(1, 1),
        "loss_mask": torch.ones(1, 1, dtype=torch.bool),
    }
    evaluation = SimpleNamespace(
        q_log_prob=zeros,
        p_log_prob=zeros,
        log_ratio=zeros,
        q_loc=torch.ones(1, 1, requires_grad=True),
        q_scale=torch.ones(1, 1),
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    # KL=0.5 and bound=0.1, so dL/dlog(alpha_kl)=-0.4 even though
    # alpha_kl itself is only 1e-8. The legacy temperature-named switch must
    # select the same KL update for backward compatibility.
    torch.testing.assert_close(policy.log_alpha_kl.grad, torch.tensor(-0.4))
    assert output.metrics["Lagrange/use_log_dual_loss"] == pytest.approx(1.0)


def test_da_ppo_separate_path_loss_retains_soft_rewards_for_gae() -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
        critic_output_type="scalar",
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        entropy_actor_loss_mode="separate_path_loss",
        critic_loss_type="mse",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    storage.step = storage.num_augmented_steps
    storage.raw_env_rewards.fill_(3.0)
    storage.old_soft_rewards.fill_(-7.0)
    storage.values.zero_()
    storage.bootstrap_values.zero_()
    storage.gammas.fill_(1.0)
    storage.lambdas.fill_(1.0)
    storage.dones.fill_(True)
    storage.terminations.fill_(True)

    algorithm.compute_returns(obs)

    torch.testing.assert_close(storage.value_targets, torch.tensor([[[-7.0]]]))
    torch.testing.assert_close(
        storage.raw_actor_advantages,
        torch.tensor([[[-7.0]]]),
    )


@pytest.mark.parametrize("use_log_dual_loss", [False, True])
def test_da_reppo_log_dual_switches_temperature_and_kl_gradients(
    use_log_dual_loss: bool,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
    )
    initial_temperature = 2.0e-5
    initial_kl_lagrangian = 3.0e-5
    policy.log_alpha_temp.data.fill_(torch.log(torch.tensor(initial_temperature)).item())
    policy.log_alpha_kl.data.fill_(torch.log(torch.tensor(initial_kl_lagrangian)).item())
    algorithm = DAMDPREPPO(
        policy,
        storage,
        target_entropy=-1.0,
        target_entropy_prior_std=None,
        kl_bound=0.1,
        use_log_dual_loss=use_log_dual_loss,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    entropy_lower = algorithm._entropy_lower_bound(torch.tensor([[2.0]]))
    dual_loss, metrics = algorithm._dual_loss(
        entropy_lower,
        torch.tensor([[0.5]]),
    )
    dual_loss.backward()

    temperature_scale = 1.0 if use_log_dual_loss else initial_temperature
    kl_scale = 1.0 if use_log_dual_loss else initial_kl_lagrangian
    torch.testing.assert_close(
        policy.log_alpha_temp.grad,
        torch.tensor(-temperature_scale),
    )
    torch.testing.assert_close(
        policy.log_alpha_kl.grad,
        torch.tensor(-0.4 * kl_scale),
    )
    assert metrics["Lagrange/use_log_dual_loss"] == pytest.approx(float(use_log_dual_loss))
    assert isinstance(algorithm.optimizer, torch.optim.Adam)


@pytest.mark.parametrize(
    ("current_mean", "expected_dual_gradient_sign"),
    [(1.0, -1), (0.0, 1)],
)
def test_da_ppo_optional_kl_lagrangian_enforces_analytic_chain_bound(
    current_mean: float,
    expected_dual_gradient_sign: int,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorCritic,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
    )
    algorithm = DAMDPPPO(
        policy,
        storage,
        temperature=0.0,
        entropy_actor_loss_mode=None,
        update_entropy_lagrangian=False,
        update_kl_lagrangian=True,
        kl_bound=0.1,
        critic_loss_type="hl_gauss",
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    zeros = torch.zeros(1, 1)
    current_loc = torch.full((1, 1), current_mean, requires_grad=True)
    batch = {
        "old_q_log_prob": zeros,
        "old_q_mean": zeros,
        "old_q_std": torch.ones(1, 1),
        "termination": torch.zeros(1, 1, dtype=torch.bool),
        "raw_env_reward": zeros,
        "raw_actor_advantage": zeros,
        "old_soft_reward": zeros,
        "gamma": torch.ones(1, 1),
        "loss_mask": torch.ones(1, 1, dtype=torch.bool),
    }
    evaluation = SimpleNamespace(
        q_log_prob=zeros,
        p_log_prob=zeros,
        log_ratio=zeros,
        q_loc=current_loc,
        q_scale=torch.ones(1, 1),
    )

    _add_unchanged_forward_kernel(batch, evaluation)
    output = algorithm._actor_loss(batch, None, evaluation)
    output.loss.backward()

    expected_kl = 0.5 * current_mean**2
    assert output.metrics["Policy/local_or_chain_kl"] == pytest.approx(expected_kl)
    assert torch.sign(policy.log_alpha_kl.grad).item() == expected_dual_gradient_sign
    if current_mean:
        assert current_loc.grad.item() > 0.0


@pytest.mark.parametrize(
    ("algorithm_class", "policy_class", "algorithm_cfg"),
    [
        (DAMDPPPO, DiffusionActorCritic, {}),
        (DAMDPREPPO, DiffusionActorQ, {"kl_bound": 0.05}),
    ],
)
def test_diffusion_algorithms_reject_dynamic_reward_normalization(
    algorithm_class: AlgorithmFactory,
    policy_class: PolicyClass,
    algorithm_cfg: dict,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        policy_class,
        num_envs=1,
        num_base_steps=1,
        diffusion_steps=1,
        critic_output_type="scalar",
    )
    with pytest.raises(
        ValueError,
        match="Diffusion-augmented algorithms do not currently support",
    ):
        algorithm_class(
            policy,
            storage,
            num_learning_epochs=1,
            num_mini_batches=1,
            critic_loss_type="mse",
            desired_kl=0.05,
            normalize_rewards=True,
            rnd_cfg=None,
            symmetry_cfg=None,
            **algorithm_cfg,
        )


def test_distributed_metric_sums_are_globally_averaged_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorCritic)
    algorithm = DAMDPPPO(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        multi_gpu_cfg={"global_rank": 0, "world_size": 2},
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    reductions: list[torch.Tensor] = []

    def fake_all_reduce(
        packed: torch.Tensor,
        op: object,
    ) -> None:
        del op
        reductions.append(packed.detach().clone())
        # Sorted packing order is tensor a, tensor z, scalar b.
        packed.add_(torch.tensor([8.0, 6.0, 10.0], dtype=packed.dtype))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    tensor_sums = {"z": torch.tensor(2.0), "a": torch.tensor(4.0)}
    scalar_sums = {"b": 6.0}

    algorithm._synchronize_metric_sums(tensor_sums, scalar_sums)

    assert len(reductions) == 1
    torch.testing.assert_close(
        reductions[0],
        torch.tensor([4.0, 2.0, 6.0], dtype=torch.float64),
    )
    assert tensor_sums["a"].item() == pytest.approx(6.0)
    assert tensor_sums["z"].item() == pytest.approx(4.0)
    assert scalar_sums["b"] == pytest.approx(8.0)


def test_diffusion_duals_have_independent_optimizer_learning_rates() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    algorithm = DAMDPREPPO(
        policy,
        storage,
        learning_rate=1.0e-3,
        critic_learning_rate=2.0e-3,
        temperature_lr=3.0e-4,
        lagrangian_lr=4.0e-4,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    learning_rates = {group["name"]: group["lr"] for group in algorithm.optimizer.param_groups}
    assert learning_rates == {
        "actor": 1.0e-3,
        "temperature": 3.0e-4,
        "kl_lagrangian": 4.0e-4,
        "forward_kernel_kl_lagrangian": 4.0e-4,
        "critic": 2.0e-3,
    }


def test_forward_kernel_kl_dual_defaults_follow_existing_kl_dual() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={"init_alpha_kl": 0.37},
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        lagrangian_lr=4.0e-4,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert policy.alpha_forward_kernel_kl.item() == pytest.approx(0.37)
    learning_rates = {group["name"]: group["lr"] for group in algorithm.optimizer.param_groups}
    assert learning_rates["forward_kernel_kl_lagrangian"] == pytest.approx(learning_rates["kl_lagrangian"])


def test_forward_kernel_kl_dual_allows_explicit_overrides() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={
            "init_alpha_kl": 0.37,
            "init_alpha_forward_kernel_kl": 0.19,
        },
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        lagrangian_lr=4.0e-4,
        forward_kernel_kl_learning_rate=7.0e-4,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert policy.alpha_forward_kernel_kl.item() == pytest.approx(0.19)
    learning_rates = {group["name"]: group["lr"] for group in algorithm.optimizer.param_groups}
    assert learning_rates["forward_kernel_kl_lagrangian"] == pytest.approx(7.0e-4)


def test_runner_checkpoint_preserves_diffusion_policy_snapshots(tmp_path: Path) -> None:
    runner = _make_small_da_reppo_runner()
    with torch.no_grad():
        next(runner.alg.policy.parameters()).fill_(0.11)
        next(runner.alg.rollout_policy.parameters()).fill_(0.22)
    runner.alg._snapshots_ready = True

    expected_policy = {key: value.detach().clone() for key, value in runner.alg.policy.state_dict().items()}
    expected_snapshots = {
        name: ({key: value.detach().clone() for key, value in state.items()} if isinstance(state, dict) else state)
        for name, state in runner.alg.policy_snapshot_state_dict().items()
    }
    checkpoint = tmp_path / "diffusion_snapshot.pt"
    runner.save(str(checkpoint))

    restored = _make_small_da_reppo_runner()
    restored.load(str(checkpoint), load_optimizer=True)

    for key, expected in expected_policy.items():
        torch.testing.assert_close(restored.alg.policy.state_dict()[key], expected)
    for snapshot_name in ("rollout_policy",):
        actual_state = getattr(restored.alg, snapshot_name).state_dict()
        for key, expected in expected_snapshots[snapshot_name].items():
            torch.testing.assert_close(actual_state[key], expected)
    assert restored.alg._snapshots_ready is expected_snapshots["snapshots_ready"]


def test_entropy_target_uses_fixed_reference_prior_by_default() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    reference_prior = 0.5 * policy.num_actions * math.log(2.0 * math.pi * math.e * 3.0**2)
    default_target = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        target_entropy=None,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert default_target.path_target_entropy == pytest.approx(-8.0)
    assert default_target.prior_entropy == pytest.approx(policy.diffusion.prior_entropy.item())
    assert default_target.target_prior_entropy == pytest.approx(reference_prior)
    assert default_target.target_entropy == pytest.approx(-8.0 + reference_prior)

    chunked_policy, chunked_storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        action_chunk_size=4,
        environment_action_dim=2,
    )
    chunked_target = DAMDPREPPO(
        chunked_policy,
        chunked_storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        target_entropy=None,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert chunked_policy.num_actions == 8
    assert chunked_policy.environment_action_dim == 2
    assert chunked_target.path_target_entropy == pytest.approx(-64.0)
    chunked_reference_prior = 0.5 * chunked_policy.num_actions * math.log(2.0 * math.pi * math.e * 3.0**2)
    assert chunked_target.target_entropy == pytest.approx(-64.0 + chunked_reference_prior)

    explicit_chunked_target = DAMDPREPPO(
        chunked_policy,
        chunked_storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        target_entropy=-2.2,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    # target_entropy remains an already-resolved legacy target so archived
    # manifests retain their original meaning.
    assert explicit_chunked_target.path_target_entropy == pytest.approx(-2.2)

    factor_chunked_target = DAMDPREPPO(
        chunked_policy,
        chunked_storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        target_entropy_factor=-2.2,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert factor_chunked_target.path_target_entropy == pytest.approx(-17.6)

    ppo_policy, ppo_storage, _ = _make_policy_and_storage(DiffusionActorCritic)
    ppo_target = DAMDPPPO(
        ppo_policy,
        ppo_storage,
        critic_loss_type="hl_gauss",
        target_entropy=None,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert ppo_target.path_target_entropy == pytest.approx(-8.0)
    assert ppo_target.target_entropy == pytest.approx(
        -8.0 + 0.5 * ppo_policy.num_actions * math.log(2.0 * math.pi * math.e * 3.0**2)
    )

    second_policy, second_storage, _ = _make_policy_and_storage(DiffusionActorQ)
    explicit_target = DAMDPREPPO(
        second_policy,
        second_storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        target_entropy=-2.2,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert explicit_target.path_target_entropy == pytest.approx(-2.2)
    assert explicit_target.target_entropy == pytest.approx(
        -2.2 + 0.5 * second_policy.num_actions * math.log(2.0 * math.pi * math.e * 3.0**2)
    )

    log_ratio = torch.tensor([[1.25]])
    entropy_lower = explicit_target._entropy_lower_bound(log_ratio)
    expected_gap = (
        -float(second_policy.diffusion_steps) * 1.25
        - (-2.2)
        + second_policy.diffusion.prior_entropy.item()
        - explicit_target.target_prior_entropy
    )
    assert entropy_lower.mean().item() - explicit_target.target_entropy == pytest.approx(expected_gap)

    legacy_current_prior_target = DAMDPREPPO(
        second_policy,
        second_storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        target_entropy=-2.2,
        target_entropy_prior_std=None,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert legacy_current_prior_target.target_entropy == pytest.approx(
        -2.2 + second_policy.diffusion.prior_entropy.item()
    )

    with pytest.raises(ValueError, match=r"either.*target_entropy"):
        DAMDPREPPO(
            second_policy,
            second_storage,
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            target_entropy=-2.2,
            target_entropy_factor=-8.0,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


@pytest.mark.parametrize("invalid_reference_std", [True, 0.0, -1.0, float("inf"), float("nan")])
def test_entropy_target_reference_prior_std_must_be_positive_and_finite(
    invalid_reference_std: float,
) -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorCritic)
    with pytest.raises(ValueError, match="target_entropy_prior_std"):
        DAMDPPPO(
            policy,
            storage,
            target_entropy_prior_std=invalid_reference_std,
            critic_loss_type="hl_gauss",
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_reppo_enables_dds_q_gradient_drift_by_default() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    assert not policy.diffusion.use_q_gradient_drift

    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.use_q_gradient_drift
    assert not algorithm.use_target_score_guidance
    assert policy.diffusion.use_q_gradient_drift
    assert not policy.diffusion.use_target_score_guidance
    assert policy.diffusion.q_gradient_clip == pytest.approx(100.0)
    assert policy.diffusion.drift_output_clip == pytest.approx(1.0e4)
    assert policy.diffusion.q_gradient_scale is not None
    actor_parameters = {
        id(parameter)
        for group in algorithm.optimizer.param_groups
        if group["name"] == "actor"
        for parameter in group["params"]
    }
    assert id(policy.diffusion.q_gradient_scale.output.weight) in actor_parameters


def test_reppo_can_enable_local_target_score_guidance() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        use_target_score_guidance=True,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.use_q_gradient_drift
    assert algorithm.use_target_score_guidance
    assert policy.diffusion.use_target_score_guidance


def test_reppo_can_enable_learned_prior_terminal_q_guidance() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={"sde_formulation": "dmerl_langevin"},
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        use_prior_terminal_q_guidance=True,
        langevin_guidance_schedule="cosine",
        learn_langevin_guidance_schedule=True,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.use_prior_terminal_q_guidance
    assert algorithm.learn_langevin_guidance_schedule
    assert policy.diffusion.use_prior_terminal_q_guidance
    raw_schedule = policy.diffusion.raw_langevin_guidance_increments
    assert raw_schedule is not None
    actor_parameters = {
        id(parameter)
        for group in algorithm.optimizer.param_groups
        if group["name"] == "actor"
        for parameter in group["params"]
    }
    assert id(raw_schedule) in actor_parameters


def test_wpo_can_enable_fixed_prior_terminal_q_guidance() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={"sde_formulation": "dmerl_langevin"},
    )
    algorithm = DAMDPWPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        use_q_gradient_drift=True,
        use_prior_terminal_q_guidance=True,
        langevin_guidance_schedule="linear",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.use_prior_terminal_q_guidance
    assert policy.diffusion.use_prior_terminal_q_guidance
    assert not policy.diffusion.learn_langevin_guidance_schedule
    torch.testing.assert_close(
        policy.diffusion.prior_terminal_q_interpolation_schedule,
        torch.tensor([0.0, 1.0]),
    )


def test_reppo_rejects_target_score_guidance_without_q_gradient_drift() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    with pytest.raises(ValueError, match="requires `use_q_gradient_drift`"):
        DAMDPREPPO(
            policy,
            storage,
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            use_q_gradient_drift=False,
            use_target_score_guidance=True,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_reppo_can_disable_dds_q_gradient_drift() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        use_q_gradient_drift=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert not algorithm.use_q_gradient_drift
    assert not policy.diffusion.use_q_gradient_drift
    assert policy.diffusion.q_gradient_scale is None


@pytest.mark.parametrize(
    ("guidance_mode", "use_q_gradient", "use_local", "use_prior"),
    (
        ("none", False, False, False),
        ("prior_to_target", True, False, True),
        ("local_forward_current_q", True, True, False),
    ),
)
def test_reppo_canonical_guidance_modes(
    guidance_mode: str,
    use_q_gradient: bool,
    use_local: bool,
    use_prior: bool,
) -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={"sde_formulation": "dmerl_langevin"},
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        guidance_mode=guidance_mode,
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.guidance_mode == guidance_mode
    assert policy.diffusion.use_q_gradient_drift is use_q_gradient
    assert policy.diffusion.use_target_score_guidance is use_local
    assert policy.diffusion.use_prior_terminal_q_guidance is use_prior


def test_guidance_mode_rejects_legacy_boolean_controls() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    with pytest.raises(ValueError, match="cannot be combined"):
        DAMDPREPPO(
            policy,
            storage,
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            guidance_mode="none",
            use_q_gradient_drift=False,
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_guidance_mode_rejects_unknown_value() -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    with pytest.raises(ValueError, match="guidance_mode"):
        DAMDPREPPO(
            policy,
            storage,
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            guidance_mode="terminal_only",
            rnd_cfg=None,
            symmetry_cfg=None,
        )


def test_wpo_uses_the_same_canonical_guidance_selector() -> None:
    policy, storage, _ = _make_policy_and_storage(
        DiffusionActorQ,
        policy_cfg={"sde_formulation": "dmerl_langevin"},
    )
    algorithm = DAMDPWPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        guidance_mode="prior_to_target",
        rnd_cfg=None,
        symmetry_cfg=None,
    )

    assert algorithm.guidance_mode == "prior_to_target"
    assert policy.diffusion.use_q_gradient_drift is True
    assert policy.diffusion.use_target_score_guidance is False
    assert policy.diffusion.use_prior_terminal_q_guidance is True


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_consecutive_policy_kl_uses_exact_requested_direction(direction: str) -> None:
    policy, storage, obs = _make_policy_and_storage(DiffusionActorQ)
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        consecutive_kl_direction=direction,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    latent = torch.randn(storage.num_envs, 1)
    augmented = policy.build_augmented(obs, latent, 0)
    action = torch.randn_like(latent)
    evaluation = policy.evaluate_step(augmented, action)
    old_mean = evaluation.q_loc.detach() + 0.37
    old_std = evaluation.q_scale.detach() * 1.23
    batch = {
        "old_q_mean": old_mean,
        "old_q_std": old_std,
    }

    actual = algorithm.local_kl(batch, evaluation)
    expected = (
        diagonal_gaussian_kl(
            old_mean,
            old_std,
            evaluation.q_loc,
            evaluation.q_scale,
        )
        if direction == "forward"
        else diagonal_gaussian_kl(
            evaluation.q_loc,
            evaluation.q_scale,
            old_mean,
            old_std,
        )
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_forward_kernel_kl_uses_exact_requested_direction(direction: str) -> None:
    policy, storage, obs = _make_policy_and_storage(DiffusionActorQ)
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        forward_kernel_kl_mode="value",
        forward_kernel_kl_direction=direction,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    with torch.no_grad():
        policy.diffusion.raw_vp_beta.add_(0.4)
    latent = torch.randn(storage.num_envs, 1)
    augmented = policy.build_augmented(obs, latent, 0)
    action = torch.randn_like(latent)
    evaluation = policy.evaluate_step(augmented, action)
    rollout_distribution = algorithm.rollout_policy.destination_distribution(
        augmented,
        action,
    )

    actual = algorithm.forward_kernel_local_kl(
        {
            "old_p_mean": rollout_distribution.loc,
            "old_p_std": rollout_distribution.scale,
        },
        augmented,
        evaluation,
    )
    expected = (
        diagonal_gaussian_kl(
            rollout_distribution.loc,
            rollout_distribution.scale,
            evaluation.p_loc,
            evaluation.p_scale,
        )
        if direction == "forward"
        else diagonal_gaussian_kl(
            evaluation.p_loc,
            evaluation.p_scale,
            rollout_distribution.loc,
            rollout_distribution.scale,
        )
    )
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("constraint_type", ["kl", "path_log_change"])
@pytest.mark.parametrize("scope", ["local", "chain"])
@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_disabled_forward_trust_region_measures_kl_without_changing_optimization(
    constraint_type: str, scope: str, direction: str,
) -> None:
    policy, storage, obs = _make_policy_and_storage(DiffusionActorQ, diffusion_steps=4)
    algorithm = DAMDPWPO(
        policy, storage, critic_loss_type="hl_gauss", desired_kl=0.04,
        forward_kernel_kl_mode="disabled", forward_kernel_constraint_type=constraint_type,
        forward_kernel_kl_scope=scope, forward_kernel_kl_direction=direction,
        update_forward_kernel_kl_lagrangian=False, rnd_cfg=None, symmetry_cfg=None,
    )
    assert storage.old_p_means is not None and storage.old_p_stds is not None
    assert not algorithm.forward_kernel_kl_enabled
    # No path samples or RNG changes are needed for analytic diagnostics.
    def no_path_samples(_):
        raise AssertionError("Disabled trust-region diagnostics must not sample paths")
    algorithm.forward_kernel_path_log_change = no_path_samples
    old_mean = torch.zeros(storage.num_envs, 1)
    old_std = torch.ones_like(old_mean)
    current_mean = torch.full_like(old_mean, 0.5, requires_grad=True)
    current_std = torch.full_like(old_std, 2.0, requires_grad=True)
    evaluation = SimpleNamespace(p_loc=current_mean, p_scale=current_std, p_log_prob=old_mean)
    augmented = policy.build_augmented(obs, old_mean, 0)
    rng_before = torch.random.get_rng_state().clone()
    terms = algorithm._forward_kernel_kl_terms(
        {"old_p_mean": old_mean, "old_p_std": old_std}, augmented, evaluation, old_mean,
    )
    expected = (
        diagonal_gaussian_kl(old_mean, old_std, current_mean, current_std)
        if direction == "forward"
        else diagonal_gaussian_kl(current_mean, current_std, old_mean, old_std)
    ).mean()
    multiplier = policy.diffusion_steps if algorithm.forward_kernel_kl_scope == "chain" else 1
    torch.testing.assert_close(terms.metrics["ForwardKernelKL/value"], multiplier * expected)
    torch.testing.assert_close(terms.metrics["ForwardKernelKL/local"], expected)
    assert terms.metrics["ForwardKernelKL/value"].item() > 0
    assert terms.metrics["ForwardKernelKL/measured"].item() == 1
    assert terms.metrics["ForwardKernelTrustRegion/enabled"].item() == 0
    assert terms.gate.all() and terms.actor_loss.item() == terms.dual_loss.item() == 0
    assert not any(v.requires_grad for v in terms.metrics.values())
    assert not terms.actor_loss.requires_grad and not terms.dual_loss.requires_grad
    torch.testing.assert_close(torch.random.get_rng_state(), rng_before)
    assert torch.is_grad_enabled()


def test_forward_kernel_kl_constrains_learned_beta_schedule() -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        diffusion_steps=4,
        policy_cfg={
            "sde_formulation": "dmerl_langevin",
            "use_beta_diffusion": True,
            "learn_beta_diffusion_schedule": True,
            "learn_vp_beta": False,
            "final_action_transform": "raw_clip",
        },
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.08,
        forward_kernel_kl_mode="full",
        forward_kernel_kl_direction="forward",
        forward_kernel_kl_bound=0.08,
        forward_kernel_kl_scope="chain",
        update_forward_kernel_kl_lagrangian=True,
        target_entropy_prior_std=None,
        update_entropy_lagrangian=False,
        update_kl_lagrangian=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    with torch.no_grad():
        policy.diffusion.raw_beta_forward_retention.add_(0.25)
    latent = torch.full((storage.num_envs, 1), 0.2)
    action = torch.full_like(latent, -0.3)
    augmented = policy.build_augmented(obs, latent, 1)
    evaluation = policy.evaluate_step(augmented, action)
    rollout_distribution = algorithm.rollout_policy.destination_distribution(
        augmented,
        action,
    )
    terms = algorithm._forward_kernel_kl_terms(
        {
            "old_p_mean": rollout_distribution.loc,
            "old_p_std": rollout_distribution.scale,
            "diffusion_step": torch.ones(storage.num_envs, 1),
        },
        augmented,
        evaluation,
        evaluation.p_log_prob,
    )

    self_contained_loss = terms.actor_loss + terms.dual_loss
    self_contained_loss.backward()
    schedule_gradient = policy.diffusion.raw_beta_forward_retention.grad
    assert schedule_gradient is not None
    assert torch.isfinite(schedule_gradient).all()
    assert torch.count_nonzero(schedule_gradient) > 0
    assert terms.metrics["ForwardKernelKL/value"].item() > 0.0
    assert terms.metrics["ForwardKernelKL/effective_bound"].item() == pytest.approx(0.08)


def test_forward_kernel_path_constraint_samples_complete_candidate_paths() -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        diffusion_steps=3,
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        forward_kernel_kl_mode="value",
        forward_kernel_constraint_type="path_log_change",
        forward_kernel_kl_scope="local",
        forward_kernel_path_num_samples=4,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    latent = torch.randn(storage.num_envs, 1)
    augmented = policy.build_augmented(obs, latent, 2)

    torch.manual_seed(123)
    path_change = algorithm.forward_kernel_path_log_change(augmented)

    assert algorithm.forward_kernel_kl_scope == "chain"
    assert storage.old_p_means is not None
    assert storage.old_p_stds is not None
    assert path_change.shape == (4, storage.num_envs, 1)
    torch.testing.assert_close(path_change, torch.zeros_like(path_change))


@pytest.mark.parametrize(
    ("state_reduction", "expected"),
    [("mean", 2.5), ("max", 4.0)],
)
def test_forward_kernel_path_constraint_reduces_absolute_path_change_per_state(
    state_reduction: str,
    expected: float,
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        num_envs=2,
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        forward_kernel_kl_mode="value",
        forward_kernel_constraint_type="path_log_change",
        forward_kernel_path_num_samples=2,
        forward_kernel_path_state_reduction=state_reduction,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    latent = torch.randn(storage.num_envs, 1)
    augmented = policy.build_augmented(obs, latent, 0)
    evaluation = policy.evaluate_step(augmented, torch.randn_like(latent))
    prescribed_path_changes = torch.tensor(
        [[[1.0], [3.0]], [[-1.0], [5.0]]],
        dtype=latent.dtype,
    )
    algorithm.forward_kernel_path_log_change = lambda _: prescribed_path_changes

    terms = algorithm._forward_kernel_kl_terms(
        {"old_p_mean": evaluation.p_loc.detach(), "old_p_std": evaluation.p_scale.detach()},
        augmented,
        evaluation,
        evaluation.p_log_prob,
    )

    assert terms.metrics["ForwardKernelTrustRegion/value"].item() == pytest.approx(expected)
    # The synthetic rollout/current kernels match even though path change is
    # prescribed as nonzero: these must remain distinct logged quantities.
    assert terms.metrics["ForwardKernelKL/value"].item() == pytest.approx(0.0)
    assert terms.metrics["ForwardKernelPath/abs_log_change"].item() == pytest.approx(expected)
    assert terms.metrics["ForwardKernelPath/state_max"].item() == pytest.approx(4.0)
    assert terms.metrics["ForwardKernelPath/signed_log_change"].item() == pytest.approx(2.0)


def test_forward_kernel_l2_path_constraint_uses_mse_loss_and_rms_budget() -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        num_envs=2,
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        forward_kernel_kl_mode="full",
        forward_kernel_constraint_type="path_log_change",
        forward_kernel_kl_bound=0.05,
        forward_kernel_path_num_samples=2,
        forward_kernel_path_penalty="l2",
        update_forward_kernel_kl_lagrangian=True,
        use_log_dual_loss=True,
        update_entropy_lagrangian=False,
        update_kl_lagrangian=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    latent = torch.randn(storage.num_envs, 1)
    augmented = policy.build_augmented(obs, latent, 0)
    evaluation = policy.evaluate_step(augmented, torch.randn_like(latent))
    prescribed_path_changes = torch.tensor(
        [[[1.0], [3.0]], [[-1.0], [5.0]]],
        dtype=latent.dtype,
    )
    algorithm.forward_kernel_path_log_change = lambda _: prescribed_path_changes

    terms = algorithm._forward_kernel_kl_terms(
        {"old_p_mean": evaluation.p_loc.detach(), "old_p_std": evaluation.p_scale.detach()},
        augmented,
        evaluation,
        evaluation.p_log_prob,
    )

    expected_mean_square = 9.0
    expected_rms = 3.0
    assert terms.metrics["ForwardKernelTrustRegion/value"].item() == pytest.approx(expected_rms)
    assert terms.metrics["ForwardKernelPath/mean_square_log_change"].item() == pytest.approx(
        expected_mean_square
    )
    assert terms.metrics["ForwardKernelPath/rms_log_change"].item() == pytest.approx(expected_rms)
    assert terms.metrics["ForwardKernelPath/abs_log_change"].item() == pytest.approx(2.5)
    torch.testing.assert_close(
        terms.actor_loss,
        policy.alpha_forward_kernel_kl.detach() * expected_mean_square,
    )
    torch.testing.assert_close(
        terms.dual_loss,
        policy.log_alpha_forward_kernel_kl * (0.05**2 - expected_mean_square),
    )


@pytest.mark.parametrize(
    ("algorithm_class", "policy_cfg"),
    [
        (DAMDPREPPO, {}),
        (DAMDPWPO, {}),
    ],
)
def test_forward_kernel_l2_path_constraint_is_available_to_all_q_algorithms(
    algorithm_class: AlgorithmFactory,
    policy_cfg: dict[str, object],
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        num_envs=2,
        diffusion_steps=2,
        policy_cfg=policy_cfg,
    )
    algorithm = algorithm_class(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        forward_kernel_kl_mode="value",
        forward_kernel_constraint_type="path_log_change",
        forward_kernel_path_num_samples=2,
        forward_kernel_path_penalty="l2",
        update_forward_kernel_kl_lagrangian=False,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    latent = torch.randn(storage.num_envs, 1)
    augmented = policy.build_augmented(obs, latent, 0)
    evaluation = policy.evaluate_step(augmented, torch.randn_like(latent))

    torch.manual_seed(456)
    anchor_change = algorithm.forward_kernel_path_log_change(augmented)
    torch.testing.assert_close(anchor_change, torch.zeros_like(anchor_change))

    prescribed_path_changes = torch.tensor(
        [[[1.0], [3.0]], [[-1.0], [5.0]]],
        dtype=latent.dtype,
    )
    algorithm.forward_kernel_path_log_change = lambda _: prescribed_path_changes
    terms = algorithm._forward_kernel_kl_terms(
        {"old_p_mean": evaluation.p_loc.detach(), "old_p_std": evaluation.p_scale.detach()},
        augmented,
        evaluation,
        evaluation.p_log_prob,
    )

    assert algorithm.forward_kernel_constraint_type == "path_log_change"
    assert algorithm.forward_kernel_path_penalty == "l2"
    assert storage.old_p_means is not None
    assert terms.metrics["ForwardKernelTrustRegion/value"].item() == pytest.approx(3.0)
    assert terms.metrics["ForwardKernelPath/uses_l2_penalty"].item() == pytest.approx(1.0)


@pytest.mark.parametrize("path_penalty", ["l1", "l2"])
def test_forward_kernel_path_constraint_gradient_uses_only_explicit_current_forward_density(
    path_penalty: str,
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        diffusion_steps=2,
        policy_cfg={
            "sde_formulation": "dmerl_langevin",
            "learn_destination": True,
            "learn_vp_beta": False,
        },
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        actor_kl_clip_mode="value",
        update_kl_lagrangian=False,
        update_entropy_lagrangian=False,
        forward_kernel_kl_mode="full",
        forward_kernel_constraint_type="path_log_change",
        forward_kernel_path_num_samples=2,
        forward_kernel_path_penalty=path_penalty,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert policy.diffusion.destination_control is not None
    destination_parameters = list(policy.diffusion.destination_control.parameters())
    reverse_parameters = list(policy.diffusion.reverse_control.parameters())
    with torch.no_grad():
        destination_parameters[-1].add_(0.5)
    latent = torch.randn(storage.num_envs, 1)
    augmented = policy.build_augmented(obs, latent, 0)
    evaluation = policy.evaluate_step(augmented, torch.randn_like(latent))

    torch.manual_seed(321)
    terms = algorithm._forward_kernel_kl_terms(
        {"old_p_mean": evaluation.p_loc.detach(), "old_p_std": evaluation.p_scale.detach()},
        augmented,
        evaluation,
        evaluation.p_log_prob,
    )
    terms.actor_loss.backward()

    assert terms.metrics["ForwardKernelPath/abs_log_change"].item() > 0.0
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
        for parameter in destination_parameters
    )
    assert all(
        parameter.grad is None or torch.count_nonzero(parameter.grad) == 0
        for parameter in reverse_parameters
    )


def test_forward_kernel_clipping_removes_primary_destination_parameter_gradient() -> None:
    policy, storage, obs = _make_policy_and_storage(
        DiffusionActorQ,
        diffusion_steps=1,
        policy_cfg={
            "sde_formulation": "dmerl_langevin",
            "learn_destination": True,
            "learn_vp_beta": False,
        },
    )
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        actor_kl_clip_mode="value",
        update_kl_lagrangian=False,
        update_entropy_lagrangian=False,
        forward_kernel_kl_mode="clipped",
        forward_kernel_kl_bound=1.0e-12,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    assert policy.diffusion.destination_control is not None
    destination_parameters = list(policy.diffusion.destination_control.parameters())
    with torch.no_grad():
        destination_parameters[-1].fill_(0.5)
    latent = torch.randn(storage.num_envs, 1)
    action = torch.randn_like(latent).requires_grad_(True)
    augmented = policy.build_augmented(obs, latent, 0)
    evaluation = policy.evaluate_step(augmented, action)
    rollout_p = algorithm.rollout_policy.destination_distribution(
        augmented,
        action,
    )
    batch = {
        "old_p_mean": rollout_p.loc,
        "old_p_std": rollout_p.scale,
    }
    terms = algorithm._forward_kernel_kl_terms(
        batch,
        augmented,
        evaluation,
        evaluation.p_log_prob,
    )
    assert not terms.gate.any()

    current_distribution = policy.destination_distribution(augmented, action)
    gated_log_prob = algorithm._forward_primary_log_prob(
        augmented,
        action,
        current_distribution.log_prob(augmented.latent),
        terms.gate,
    )
    (-gated_log_prob.mean()).backward()
    assert action.grad is not None
    assert torch.count_nonzero(action.grad) > 0
    assert all(
        parameter.grad is None or torch.count_nonzero(parameter.grad) == 0 for parameter in destination_parameters
    )

    policy.zero_grad(set_to_none=True)
    evaluation = policy.evaluate_step(augmented, action)
    terms = algorithm._forward_kernel_kl_terms(
        batch,
        augmented,
        evaluation,
        evaluation.p_log_prob,
    )
    terms.actor_loss.backward()
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0 for parameter in destination_parameters
    )


def test_forward_kernel_log_dual_increases_when_kl_exceeds_bound() -> None:
    policy, storage, obs = _make_policy_and_storage(DiffusionActorQ)
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        use_log_dual_loss=True,
        update_entropy_lagrangian=False,
        update_kl_lagrangian=False,
        forward_kernel_kl_mode="value",
        forward_kernel_kl_bound=1.0e-12,
        update_forward_kernel_kl_lagrangian=True,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    with torch.no_grad():
        policy.diffusion.raw_vp_beta.add_(0.4)
    latent = torch.randn(storage.num_envs, 1)
    action = torch.randn_like(latent)
    augmented = policy.build_augmented(obs, latent, 0)
    evaluation = policy.evaluate_step(augmented, action)
    rollout_p = algorithm.rollout_policy.destination_distribution(
        augmented,
        action,
    )
    terms = algorithm._forward_kernel_kl_terms(
        {
            "old_p_mean": rollout_p.loc,
            "old_p_std": rollout_p.scale,
        },
        augmented,
        evaluation,
        evaluation.p_log_prob,
    )

    terms.dual_loss.backward()

    assert policy.log_alpha_forward_kernel_kl.grad is not None
    assert policy.log_alpha_forward_kernel_kl.grad.item() < 0.0


@pytest.mark.parametrize("direction", ["forward", "reverse"])
def test_reppo_sampled_policy_kl_uses_requested_direction_and_sample_count(direction: str) -> None:
    policy, storage, obs = _make_policy_and_storage(DiffusionActorQ)
    algorithm = DAMDPREPPO(
        policy,
        storage,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        kl_bound=0.05,
        consecutive_kl_direction=direction,
        kl_estimator="sampled",
        kl_num_samples=4,
        rnd_cfg=None,
        symmetry_cfg=None,
    )
    latent = torch.randn(storage.num_envs, 1)
    augmented = policy.build_augmented(obs, latent, 0)
    evaluation = policy.evaluate_step(augmented, torch.randn_like(latent))
    evaluation.q_loc.retain_grad()
    evaluation.q_scale.retain_grad()
    old_mean = evaluation.q_loc.detach() + 0.37
    old_std = evaluation.q_scale.detach() * 1.23
    batch = {"old_q_mean": old_mean, "old_q_std": old_std}

    torch.manual_seed(1234)
    actual = algorithm.local_kl(batch, evaluation)
    if direction == "forward":
        source = (old_mean, old_std)
        target = (evaluation.q_loc, evaluation.q_scale)
    else:
        source = (evaluation.q_loc, evaluation.q_scale)
        target = (old_mean, old_std)
    torch.manual_seed(1234)
    source_distribution = torch.distributions.Normal(*source)
    target_distribution = torch.distributions.Normal(*target)
    samples = source_distribution.rsample((4,))
    expected = (source_distribution.log_prob(samples) - target_distribution.log_prob(samples)).sum(dim=-1).mean(dim=0)

    assert algorithm.kl_estimator == "sampled"
    assert algorithm.kl_num_samples == 4
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert evaluation.q_loc.grad is not None
    assert evaluation.q_scale.grad is not None
    assert torch.isfinite(evaluation.q_loc.grad).all()
    assert torch.isfinite(evaluation.q_scale.grad).all()


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"kl_estimator": "unknown"}, "kl_estimator"),
        ({"kl_num_samples": 0}, "kl_num_samples"),
        ({"kl_num_samples": True}, "kl_num_samples"),
    ],
)
def test_reppo_rejects_invalid_kl_estimator_configuration(
    overrides: dict[str, object],
    message: str,
) -> None:
    policy, storage, _ = _make_policy_and_storage(DiffusionActorQ)
    with pytest.raises(ValueError, match=message):
        DAMDPREPPO(
            policy,
            storage,
            critic_loss_type="hl_gauss",
            desired_kl=0.05,
            kl_bound=0.05,
            rnd_cfg=None,
            symmetry_cfg=None,
            **overrides,
        )


@pytest.mark.parametrize(
    ("algorithm_class", "policy_class", "expected_order", "algorithm_cfg"),
    [
        (
            DAMDPPPO,
            DiffusionActorCritic,
            ["actor", "critic"],
            {"temperature": 0.01},
        ),
        (
            DAMDPREPPO,
            DiffusionActorQ,
            ["critic", "actor"],
            {"kl_bound": 0.05},
        ),
    ],
)
def test_update_order_matches_dmerl_q_critic_first(
    algorithm_class: AlgorithmFactory,
    policy_class: PolicyClass,
    expected_order: list[str],
    algorithm_cfg: dict,
) -> None:
    policy, storage, obs = _make_policy_and_storage(
        policy_class,
        num_base_steps=1,
    )
    algorithm = algorithm_class(
        policy,
        storage,
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="hl_gauss",
        desired_kl=0.05,
        rnd_cfg=None,
        symmetry_cfg=None,
        **algorithm_cfg,
    )
    algorithm.act(obs)
    next_obs = TensorDict(
        {"policy": torch.randn(storage.num_envs, 2)},
        batch_size=[storage.num_envs],
    )
    algorithm.process_env_step(
        next_obs,
        torch.zeros(storage.num_envs),
        torch.zeros(storage.num_envs, dtype=torch.bool),
        {"time_outs": torch.zeros(storage.num_envs, dtype=torch.bool)},
    )
    algorithm.compute_returns(next_obs)

    order: list[str] = []

    def fake_actor(
        batch: object,
        augmented: object,
    ) -> tuple[ActorLossOutput, torch.Tensor]:
        del batch, augmented
        order.append("actor")
        zero = torch.zeros(())
        return ActorLossOutput(zero, {}), zero

    def fake_critic(
        batch: object,
        augmented: object,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | float]]:
        del batch, augmented
        order.append("critic")
        return torch.zeros(()), {}

    algorithm._optimize_actor = fake_actor
    algorithm._optimize_critic = fake_critic
    algorithm.update()
    assert order == expected_order
