from __future__ import annotations

import math
import torch
import unittest
from copy import deepcopy
from tensordict import TensorDict
from torch import nn
from unittest.mock import patch

from rsl_rl.modules.diffusion import (
    DiagonalBeta,
    DiffusionActorCritic,
    DiffusionActorQ,
    DiffusionAugmentedObservation,
    RunningMeanStd,
    diagonal_beta_kl,
    diagonal_gaussian_kl,
    soft_box_barrier,
    soft_box_log_density,
)


def make_observations(batch_size: int = 5, offset: float = 0.0) -> TensorDict:
    return TensorDict(
        {
            "policy": torch.arange(batch_size * 3, dtype=torch.float32).reshape(batch_size, 3) + offset,
            "critic": torch.arange(batch_size * 4, dtype=torch.float32).reshape(batch_size, 4) - offset,
        },
        batch_size=[batch_size],
    )


def make_policy(
    *,
    critic: str = "value",
    normalize: bool = True,
    learn_destination: bool = True,
) -> DiffusionActorCritic | DiffusionActorQ:
    observations = make_observations()
    policy_cls = DiffusionActorCritic if critic == "value" else DiffusionActorQ
    return policy_cls(
        observations,
        {"policy": ["policy"], "critic": ["critic"]},
        2,
        actor_obs_normalization=normalize,
        critic_obs_normalization=normalize,
        actor_hidden_dims=(16, 16),
        critic_hidden_dims=(16, 16),
        diffusion_steps=3,
        sde_formulation="dmerl_langevin",
        prior_std=3.0,
        dt=(0.01, 0.02, 0.03),
        friction=(1.0, 2.0),
        learn_destination=learn_destination,
        num_time_frequencies=4,
        num_critic_bins=11,
        vmin=-5.0,
        vmax=5.0,
        critic_auxiliary_heads=critic == "value",
    )


class EndpointStepControl(nn.Module):
    def forward(
        self,
        state: torch.Tensor,
        latent: torch.Tensor,
        step: torch.Tensor,
        raw_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del state, latent
        if raw_latent is None:
            raise ValueError("raw_latent is required")
        return step.expand_as(raw_latent)


class ZeroControl(nn.Module):
    def forward(
        self,
        state: torch.Tensor,
        latent: torch.Tensor,
        step: torch.Tensor,
        raw_latent: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del state, step, raw_latent
        return torch.zeros_like(latent)


class QuadraticQ(nn.Module):
    output_type = "scalar"

    def forward(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: torch.Tensor,
        *,
        return_logits: bool = False,
    ) -> torch.Tensor:
        del augmented
        if return_logits:
            raise RuntimeError("QuadraticQ does not produce logits.")
        return next_latent.square().sum(dim=-1, keepdim=True)


class StepWeightedLinearQ(nn.Module):
    output_type = "scalar"

    def forward(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: torch.Tensor,
        *,
        return_logits: bool = False,
    ) -> torch.Tensor:
        if return_logits:
            raise RuntimeError("StepWeightedLinearQ does not produce logits.")
        return (
            (augmented.diffusion_index + 1.0)
            * next_latent.sum(dim=-1, keepdim=True)
        )


class DiffusionModuleTest(unittest.TestCase):
    def test_final_action_transforms_have_exact_log_jacobians(self) -> None:
        observations = make_observations(batch_size=2)
        latent_values = torch.tensor(
            [[-1.0, 0.25], [0.5, 1.25]],
            dtype=torch.float64,
        )
        for transform in ("tanh_clip", "erf", "smooth_box"):
            with self.subTest(transform=transform):
                policy = DiffusionActorQ(
                    observations,
                    {"policy": ["policy"], "critic": ["critic"]},
                    2,
                    actor_hidden_dims=(16, 16),
                    critic_hidden_dims=(16, 16),
                    diffusion_steps=3,
                    sde_formulation="dmerl_langevin",
                    final_action_transform=transform,
                    final_action_erf_scale=math.sqrt(math.pi) / 2.0,
                    final_action_smooth_box_bound=1.2,
                    final_action_smooth_box_temperature=0.1,
                    num_time_frequencies=4,
                    q_output_type="scalar",
                ).to(dtype=torch.float64)
                policy.configure_action_transform_jacobian(True)
                latent = latent_values.clone().requires_grad_(True)
                action = policy.transform_final_action(latent)
                derivative = torch.autograd.grad(
                    action.sum(),
                    latent,
                    create_graph=False,
                )[0]
                expected = derivative.abs().log().sum(dim=-1, keepdim=True)

                torch.testing.assert_close(
                    policy.action_log_abs_det_jacobian(latent),
                    expected,
                    atol=1.0e-10,
                    rtol=1.0e-10,
                )
                torch.testing.assert_close(
                    policy.transform_critic_action(latent),
                    action,
                )
                final_augmented = policy.build_augmented(
                    observations,
                    torch.zeros_like(latent),
                    2,
                )
                intermediate_augmented = policy.build_augmented(
                    observations,
                    torch.zeros_like(latent),
                    1,
                )
                torch.testing.assert_close(
                    policy.terminal_action_log_abs_det_jacobian(
                        final_augmented,
                        latent,
                    ),
                    expected,
                )
                torch.testing.assert_close(
                    policy.terminal_action_log_abs_det_jacobian(
                        intermediate_augmented,
                        latent,
                    ),
                    torch.zeros_like(expected),
                )

                if transform == "smooth_box":
                    density_log_det = (
                        math.log(2.0)
                        + soft_box_log_density(
                            latent,
                            bound=1.2,
                            temperature=0.1,
                        )
                    ).sum(dim=-1, keepdim=True)
                    torch.testing.assert_close(expected, density_log_det)

    def test_erf_gaussian_log_jacobian_expectation_is_exact(self) -> None:
        observations = make_observations(batch_size=3)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            final_action_transform="erf",
            final_action_erf_scale=1.0,
            num_time_frequencies=4,
            q_output_type="scalar",
        ).to(dtype=torch.float64)
        loc = torch.tensor(
            [[0.1, -0.4], [0.7, 0.2], [-0.3, 0.8]],
            dtype=torch.float64,
        )
        scale = torch.tensor(
            [[0.2, 0.5], [0.9, 0.4], [0.6, 0.3]],
            dtype=torch.float64,
        )
        expected = (
            math.log(2.0 / math.sqrt(math.pi))
            - loc.square()
            - scale.square()
        ).sum(dim=-1, keepdim=True)

        torch.testing.assert_close(
            policy.erf_action_log_abs_det_jacobian_gaussian_expectation(
                loc,
                scale,
            ),
            expected,
        )

    def test_action_transform_jacobian_rejects_noninvertible_paths(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            final_action_transform="raw_clip",
            use_soft_box_action_barrier=True,
            num_time_frequencies=4,
            q_output_type="scalar",
        )
        with self.assertRaisesRegex(ValueError, "must not be combined"):
            policy.configure_action_transform_jacobian(True)

    def test_training_q_gradient_reuses_inputs_but_inference_rollouts_copy(self) -> None:
        policy = make_policy(critic="q")
        observations = make_observations()
        latent = torch.randn(5, 2)
        augmented = policy.build_augmented(observations, latent, 0)
        action = torch.randn_like(latent)

        with patch.object(
            type(policy),
            "_autograd_augmented_copy",
            wraps=type(policy)._autograd_augmented_copy,
        ) as copy_inputs:
            gradient = policy.q_gradient_at_action(augmented, action)
            copy_inputs.assert_not_called()
        self.assertTrue(torch.isfinite(gradient).all())

        with torch.inference_mode():
            inference_augmented = policy.build_augmented(
                observations,
                latent,
                0,
            )
            inference_action = torch.randn_like(latent)
        with patch.object(
            type(policy),
            "_autograd_augmented_copy",
            wraps=type(policy)._autograd_augmented_copy,
        ) as copy_inputs:
            gradient = policy.q_gradient_at_action(
                inference_augmented,
                inference_action,
            )
            copy_inputs.assert_called_once_with(inference_augmented)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_soft_box_density_is_normalized_and_barrier_is_stable(self) -> None:
        values = torch.linspace(-8.0, 8.0, 200_001, dtype=torch.float64)
        density = soft_box_log_density(
            values,
            bound=1.2,
            temperature=0.1,
        ).exp()
        torch.testing.assert_close(
            torch.trapezoid(density, values),
            torch.tensor(1.0, dtype=torch.float64),
            atol=1.0e-8,
            rtol=1.0e-8,
        )
        samples = torch.tensor([[0.0, 1.0, 1.2, 1000.0]])
        barrier = soft_box_barrier(
            samples,
            bound=1.2,
            temperature=0.1,
            sum_last_dim=False,
        )
        self.assertTrue(torch.isfinite(barrier).all())
        self.assertEqual(float(barrier[0, 0]), 0.0)
        self.assertLess(float(barrier[0, 1]), float(barrier[0, 2]))
        self.assertLess(float(barrier[0, 2]), float(barrier[0, 3]))

    def test_soft_box_q_uses_clipped_action_and_raw_terminal_barrier(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=3,
            prior_std=0.5,
            sde_formulation="dmerl_langevin",
            use_soft_box_action_barrier=True,
            soft_box_action_bound=1.2,
            soft_box_action_temperature=0.1,
            soft_box_action_penalty_coef=1.0,
            final_action_transform="raw_clip",
            num_time_frequencies=4,
            q_output_type="scalar",
        )
        policy.q_critic = QuadraticQ()
        latent = torch.zeros(2, 2)
        augmented = policy.build_augmented(observations, latent, 2)
        raw_action = torch.tensor([[2.0, -3.0], [0.5, -0.25]])

        torch.testing.assert_close(
            policy.q_critic_action(raw_action),
            raw_action.clamp(-1.0, 1.0),
        )
        expected = (
            raw_action.clamp(-1.0, 1.0).square().sum(dim=-1, keepdim=True)
            - policy.soft_box_terminal_penalty(augmented, raw_action)
        )
        torch.testing.assert_close(policy.q_value(augmented, raw_action), expected)

        gradient = policy.q_gradient_at_action(augmented, raw_action)
        self.assertTrue(torch.isfinite(gradient).all())
        # Outside the environment bounds, clipped Q has zero pathwise
        # derivative and only the inward soft-box gradient remains.
        self.assertLess(float(gradient[0, 0]), 0.0)
        self.assertGreater(float(gradient[0, 1]), 0.0)

    def test_bounded_soft_box_q_learns_directly_from_raw_latent(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=3,
            prior_std=0.5,
            sde_formulation="dmerl_langevin",
            use_soft_box_action_barrier=True,
            soft_box_action_bound=1.2,
            soft_box_action_temperature=0.1,
            soft_box_action_penalty_coef=1.0,
            final_action_transform="raw_clip",
            num_time_frequencies=4,
            q_output_type="scalar",
        )
        policy.q_critic = QuadraticQ()
        policy.configure_soft_box_q_mode("learned_bounded_raw")
        latent = torch.zeros(2, 2)
        augmented = policy.build_augmented(observations, latent, 2)
        raw_action = torch.tensor(
            [[2.0, -3.0], [0.5, -0.25]],
            requires_grad=True,
        )

        torch.testing.assert_close(policy.q_critic_action(raw_action), raw_action)
        expected = raw_action.square().sum(dim=-1, keepdim=True)
        torch.testing.assert_close(policy.q_value(augmented, raw_action), expected)
        torch.testing.assert_close(
            policy.q_gradient_at_action(augmented, raw_action),
            2.0 * raw_action,
        )

    def test_soft_box_rejects_tanh_and_beta_combinations(self) -> None:
        observations = make_observations(batch_size=2)
        common = {
            "obs": observations,
            "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
            "num_actions": 2,
            "actor_hidden_dims": (16, 16),
            "critic_hidden_dims": (16, 16),
            "diffusion_steps": 3,
            "use_soft_box_action_barrier": True,
            "num_time_frequencies": 4,
        }
        with self.assertRaisesRegex(ValueError, "requires clipped raw actions"):
            DiffusionActorQ(
                **common,
                final_action_transform="tanh_clip",
            )
        with self.assertRaisesRegex(ValueError, "already-bounded Beta"):
            DiffusionActorQ(
                **common,
                use_beta_diffusion=True,
                final_action_transform="raw_clip",
            )

    def test_bounded_beta_prior_and_forward_endpoint_are_exact(self) -> None:
        observations = make_observations(batch_size=4)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=4,
            sde_formulation="dmerl_langevin",
            use_beta_diffusion=True,
            beta_prior_alpha=2.0,
            beta_prior_beta=2.0,
            beta_diffusion_schedule="cosine",
            final_action_transform="raw_clip",
            num_time_frequencies=4,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
        )

        prior = policy.prior_distribution(policy.get_actor_state(observations))
        self.assertIsInstance(prior, DiagonalBeta)
        samples = prior.rsample((32,))
        self.assertTrue(torch.all(samples > -1.0))
        self.assertTrue(torch.all(samples < 1.0))

        initial = policy.sample_prior(policy.get_actor_state(observations))
        augmented = policy.build_augmented(observations, initial, 0)
        left = policy.destination_distribution(augmented, torch.full_like(initial, -0.9))
        right = policy.destination_distribution(augmented, torch.full_like(initial, 0.9))
        torch.testing.assert_close(left.alpha, torch.full_like(left.alpha, 2.0))
        torch.testing.assert_close(left.beta, torch.full_like(left.beta, 2.0))
        torch.testing.assert_close(left.alpha, right.alpha)
        torch.testing.assert_close(left.beta, right.beta)
        self.assertEqual(float(policy.diffusion.beta_forward_retention[-1]), 0.0)

    def test_bounded_beta_chain_has_finite_pathwise_gradients(self) -> None:
        observations = make_observations(batch_size=4)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=4,
            sde_formulation="dmerl_langevin",
            use_beta_diffusion=True,
            final_action_transform="raw_clip",
            num_time_frequencies=4,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
        )
        chain = policy.sample_chain(observations, reparameterize=True)
        loss = chain.action.square().mean() + chain.path_log_ratio.mean()
        loss.backward()

        self.assertTrue(torch.all(chain.latents > -1.0))
        self.assertTrue(torch.all(chain.latents < 1.0))
        gradients = [
            parameter.grad
            for parameter in policy.diffusion.reverse_control.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))

    def test_bounded_beta_schedule_can_be_learned_with_fixed_prior_endpoint(self) -> None:
        observations = make_observations(batch_size=4)
        fixed = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=4,
            sde_formulation="dmerl_langevin",
            use_beta_diffusion=True,
            beta_diffusion_schedule="cosine",
            final_action_transform="raw_clip",
            num_time_frequencies=4,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
        )
        learned = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=4,
            sde_formulation="dmerl_langevin",
            use_beta_diffusion=True,
            beta_diffusion_schedule="cosine",
            learn_beta_diffusion_schedule=True,
            final_action_transform="raw_clip",
            num_time_frequencies=4,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
        )

        torch.testing.assert_close(
            learned.diffusion.beta_retention,
            fixed.diffusion.beta_retention,
        )
        self.assertEqual(
            float(learned.diffusion.beta_retention[-1].detach()),
            0.0,
        )
        self.assertTrue(
            isinstance(
                learned.diffusion.raw_beta_forward_retention,
                nn.Parameter,
            )
        )

        latent = torch.full((4, 2), 0.25)
        augmented = learned.build_augmented(observations, latent, 1)
        distribution = learned.destination_distribution(
            augmented,
            torch.full_like(latent, -0.4),
        )
        loss = -distribution.log_prob(latent).mean()
        loss.backward()
        gradient = learned.diffusion.raw_beta_forward_retention.grad
        self.assertIsNotNone(gradient)
        assert gradient is not None
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(int(torch.count_nonzero(gradient)), 0)

    def test_learned_beta_schedule_rejects_gaussian_diffusion(self) -> None:
        observations = make_observations(batch_size=2)
        with self.assertRaisesRegex(
            ValueError,
            "requires `use_beta_diffusion: true`",
        ):
            DiffusionActorQ(
                observations,
                {"policy": ["policy"], "critic": ["critic"]},
                2,
                actor_hidden_dims=(16, 16),
                critic_hidden_dims=(16, 16),
                diffusion_steps=4,
                learn_beta_diffusion_schedule=True,
                num_time_frequencies=4,
                num_critic_bins=11,
                vmin=-5.0,
                vmax=5.0,
            )

    def test_bounded_beta_floor_can_represent_u_shaped_kernel(self) -> None:
        observations = make_observations(batch_size=4)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=4,
            sde_formulation="dmerl_langevin",
            use_beta_diffusion=True,
            beta_min_concentration=0.5,
            final_action_transform="raw_clip",
            num_time_frequencies=4,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
        )
        output = [
            module
            for module in policy.diffusion.reverse_control.modules()
            if isinstance(module, nn.Linear)
        ][-1]
        with torch.no_grad():
            output.weight.zero_()
            output.bias[:2].zero_()
            output.bias[2:].fill_(math.log(0.25))

        latent = torch.zeros(4, 2)
        augmented = policy.build_augmented(observations, latent, 0)
        reverse = policy.reverse_distribution(augmented)

        torch.testing.assert_close(reverse.alpha, torch.full_like(latent, 0.5))
        torch.testing.assert_close(reverse.beta, torch.full_like(latent, 0.5))

    def test_beta_mean_sampler_selects_each_conditional_mean(self) -> None:
        observations = make_observations(batch_size=4)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=4,
            sde_formulation="dmerl_langevin",
            use_beta_diffusion=True,
            final_action_transform="raw_clip",
            num_time_frequencies=4,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
        )
        latent = torch.tensor(
            [[-0.8, 0.6], [0.3, -0.2], [0.5, 0.7], [-0.4, -0.9]]
        )
        augmented = policy.build_augmented(observations, latent, 1)
        expected = policy.reverse_distribution(augmented).mean
        rng_before = torch.random.get_rng_state()

        transition = policy.sample_beta_mean_step(augmented)

        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        torch.testing.assert_close(transition.next_latent, expected)
        torch.testing.assert_close(
            transition.next_latent,
            2.0 * transition.q_loc / (transition.q_loc + transition.q_scale) - 1.0,
        )

        torch.manual_seed(123)
        first_chain = policy.sample_chain(
            observations,
            diffusion_sampler="beta_mean",
        )
        torch.manual_seed(123)
        second_chain = policy.sample_chain(
            observations,
            diffusion_sampler="beta_mean",
        )
        torch.testing.assert_close(first_chain.latents, second_chain.latents)
        for item in first_chain.transitions:
            torch.testing.assert_close(
                item.next_latent,
                2.0 * item.q_loc / (item.q_loc + item.q_scale) - 1.0,
            )

        rng_before = torch.random.get_rng_state()
        deterministic_chain = policy.sample_chain(
            observations,
            diffusion_sampler="beta_mean",
            use_prior_mean=True,
        )
        repeated_chain = policy.sample_chain(
            observations,
            diffusion_sampler="beta_mean",
            use_prior_mean=True,
        )
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        torch.testing.assert_close(
            deterministic_chain.latents[0],
            policy.prior_mean(policy.get_actor_state(observations)),
        )
        torch.testing.assert_close(
            deterministic_chain.latents,
            repeated_chain.latents,
        )

        with self.assertRaisesRegex(ValueError, "requires Gaussian"):
            policy.sample_chain(observations, diffusion_sampler="gaussian_mean")

        gaussian_policy = make_policy(critic="q", normalize=False)
        gaussian_augmented = gaussian_policy.build_augmented(
            observations,
            latent,
            1,
        )
        with self.assertRaisesRegex(ValueError, "requires bounded Beta"):
            gaussian_policy.sample_beta_mean_step(gaussian_augmented)

        rng_before = torch.random.get_rng_state()
        gaussian_chain = gaussian_policy.sample_chain(
            observations,
            diffusion_sampler="gaussian_mean",
            use_prior_mean=True,
        )
        repeated_gaussian_chain = gaussian_policy.sample_chain(
            observations,
            diffusion_sampler="gaussian_mean",
            use_prior_mean=True,
        )
        self.assertTrue(torch.equal(rng_before, torch.random.get_rng_state()))
        torch.testing.assert_close(
            gaussian_chain.latents[0],
            gaussian_policy.prior_mean(
                gaussian_policy.get_actor_state(observations)
            ),
        )
        torch.testing.assert_close(
            gaussian_chain.latents,
            repeated_gaussian_chain.latents,
        )

    def test_diagonal_beta_kl_matches_torch(self) -> None:
        alpha = torch.tensor([[2.0, 3.0], [1.5, 4.0]])
        beta = torch.tensor([[2.5, 1.2], [3.5, 2.0]])
        new_alpha = alpha + 0.3
        new_beta = beta + 0.4
        actual = diagonal_beta_kl(alpha, beta, new_alpha, new_beta)
        expected = torch.distributions.kl_divergence(
            torch.distributions.Beta(alpha, beta),
            torch.distributions.Beta(new_alpha, new_beta),
        ).sum(dim=-1)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(
            diagonal_beta_kl(alpha, beta, alpha, beta),
            torch.zeros(alpha.shape[0]),
            atol=1.0e-6,
            rtol=0.0,
        )

    def test_q_critic_omits_current_latent(self) -> None:
        observations = make_observations(batch_size=2)
        policy = make_policy(critic="q", normalize=False)
        proposed_action = torch.tensor([[0.3, -0.7], [1.2, -0.2]])
        first = policy.build_augmented(
            observations,
            torch.tensor([[1.0, -2.0], [-0.5, 0.25]]),
            1,
        )
        second = policy.build_augmented(
            observations,
            torch.tensor([[-4.0, 3.0], [7.0, -6.0]]),
            1,
        )

        torch.testing.assert_close(
            policy.q_value(first, proposed_action),
            policy.q_value(second, proposed_action),
        )

    def test_removed_q_current_latent_option_is_rejected(self) -> None:
        observations = make_observations(batch_size=2)
        with self.assertRaisesRegex(ValueError, "has been removed"):
            DiffusionActorQ(
                observations,
                {"policy": ["policy"], "critic": ["critic"]},
                2,
                q_include_current_latent=True,
            )

    def test_policy_uses_bounded_tanh_q_actions(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=2,
        )
        query = torch.tensor([[2.0, 5.0], [4.0, 1.0]])

        torch.testing.assert_close(
            policy.transform_critic_action(query),
            torch.tanh(query),
        )
        torch.testing.assert_close(
            policy.transform_final_action(query),
            torch.tanh(query),
        )

    def test_gaussian_policy_rejects_raw_environment_actions(self) -> None:
        observations = make_observations(batch_size=2)
        with self.assertRaisesRegex(
            ValueError,
            "requires a smooth bounded final-action transform",
        ):
            DiffusionActorQ(
                observations,
                {"policy": ["policy"], "critic": ["critic"]},
                2,
                final_action_transform="raw_clip",
            )

    def test_tanh_q_input_backpropagates_the_change_of_variables_chain_rule(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=2,
        )
        policy.q_critic = QuadraticQ()
        latent = torch.tensor(
            [[0.3, -0.7], [1.2, -0.2]],
            requires_grad=True,
        )
        augmented = policy.build_augmented(
            observations,
            torch.zeros_like(latent),
            1,
        )

        gradient = torch.autograd.grad(
            policy.q_value(augmented, latent).sum(),
            latent,
        )[0]
        bounded = torch.tanh(latent)
        expected = 2.0 * bounded * (1.0 - bounded.square())
        torch.testing.assert_close(gradient, expected)

    def test_q_gradient_drift_applies_inner_and_outer_elementwise_clips(
        self,
    ) -> None:
        policy = make_policy(
            critic="q",
            normalize=False,
            learn_destination=False,
        )
        policy.configure_q_gradient_drift(
            enabled=True,
            q_gradient_clip=100.0,
            drift_output_clip=150.0,
        )
        scale = policy.diffusion.q_gradient_scale
        self.assertIsNotNone(scale)
        assert scale is not None
        with torch.no_grad():
            scale.output.weight.zero_()
            scale.output.bias.copy_(torch.tensor([2.0, -3.0]))

        base_control = torch.zeros(2, 2)
        step = torch.zeros(2, 1)
        q_gradient = torch.tensor([[150.0, -50.0], [-120.0, 20.0]])
        actual = policy.diffusion.parameterize_reverse_control(
            base_control,
            step,
            q_gradient,
        )

        torch.testing.assert_close(
            actual,
            torch.tensor([[150.0, 150.0], [-150.0, -60.0]]),
        )
        metrics = policy.diffusion.q_gradient_drift_metrics()
        self.assertEqual(float(metrics["Diffusion/q_gradient_clip_fraction"]), 0.5)
        self.assertEqual(float(metrics["Diffusion/drift_clip_fraction"]), 0.5)
        self.assertEqual(float(metrics["Diffusion/q_gradient_scale_abs_mean"]), 2.5)

    def test_q_gradient_drift_uses_q_action_gradient_inside_inference_mode(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = make_policy(
            critic="q",
            normalize=False,
            learn_destination=False,
        )
        policy.q_critic = QuadraticQ()
        policy.diffusion.reverse_control = ZeroControl()
        policy.configure_q_gradient_drift(
            enabled=True,
            q_gradient_clip=100.0,
            drift_output_clip=1.0e4,
        )
        scale = policy.diffusion.q_gradient_scale
        self.assertIsNotNone(scale)
        assert scale is not None
        with torch.no_grad():
            scale.output.weight.zero_()
            scale.output.bias.fill_(1.0)
        latent = torch.tensor([[1.0, -2.0], [-0.5, 0.25]])

        with torch.inference_mode():
            augmented = policy.build_augmented(observations, latent, 0)
            q_gradient = policy.q_gradient_at_current_latent(augmented)
            distribution = policy.reverse_distribution(augmented)

        bounded_latent = torch.tanh(latent)
        expected_q_gradient = 2.0 * bounded_latent * (
            1.0 - bounded_latent.square()
        )
        torch.testing.assert_close(q_gradient, expected_q_gradient)
        eta, _ = policy.diffusion._coefficients(augmented.step, latent)
        expected_loc = latent + eta * (
            policy.diffusion.prior_drift(latent) + expected_q_gradient
        )
        torch.testing.assert_close(distribution.loc, expected_loc)

        with torch.inference_mode():
            mean_transition = policy.sample_gaussian_mean_step(augmented)
        torch.testing.assert_close(mean_transition.next_latent, expected_loc)
        torch.testing.assert_close(mean_transition.next_latent, mean_transition.q_loc)

    def test_forward_kernel_score_at_current_latent_matches_dmerl_kernel(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = make_policy(
            critic="q",
            normalize=False,
            learn_destination=False,
        )
        latent = torch.tensor([[1.0, -2.0], [-0.5, 0.25]])

        with torch.inference_mode():
            augmented = policy.build_augmented(observations, latent, 0)
            actual = policy.forward_kernel_score_at_current_latent(augmented)

        forward_coefficient_step = (
            augmented.step
            if policy.diffusion.use_shared_transition_coefficient
            else augmented.step + 1
        )
        forward_eta, _ = policy.diffusion._coefficients(
            forward_coefficient_step,
            latent,
        )
        prior_variance = policy.diffusion.prior_scale.square().to(latent)
        contraction = 1.0 - forward_eta / prior_variance
        expected = contraction * latent / (2.0 * prior_variance)
        torch.testing.assert_close(actual, expected)

    def test_target_score_guidance_uses_temperature_rescaled_detached_score(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = make_policy(
            critic="q",
            normalize=False,
            learn_destination=False,
        )
        policy.q_critic = QuadraticQ()
        policy.diffusion.reverse_control = ZeroControl()
        policy.configure_q_gradient_drift(
            enabled=True,
            use_target_score_guidance=True,
            q_gradient_clip=100.0,
            drift_output_clip=1.0e4,
        )
        scale = policy.diffusion.q_gradient_scale
        self.assertIsNotNone(scale)
        assert scale is not None
        with torch.no_grad():
            scale.output.weight.zero_()
            scale.output.bias.fill_(1.0)
            policy.log_alpha_temp.fill_(math.log(0.5))
        latent = torch.tensor([[1.0, -2.0], [-0.5, 0.25]])

        with torch.inference_mode():
            augmented = policy.build_augmented(observations, latent, 0)
            distribution = policy.reverse_distribution(augmented)

        eta, _ = policy.diffusion._coefficients(augmented.step, latent)
        forward_coefficient_step = (
            augmented.step
            if policy.diffusion.use_shared_transition_coefficient
            else augmented.step + 1
        )
        forward_eta, _ = policy.diffusion._coefficients(
            forward_coefficient_step,
            latent,
        )
        prior_variance = policy.diffusion.prior_scale.square().to(latent)
        contraction = 1.0 - forward_eta / prior_variance
        forward_score = contraction * latent / (2.0 * prior_variance)
        bounded_latent = torch.tanh(latent)
        q_gradient = 2.0 * bounded_latent * (
            1.0 - bounded_latent.square()
        )
        expected_guidance = 0.5 * forward_score + q_gradient
        expected_loc = latent + eta * (
            policy.diffusion.prior_drift(latent) + expected_guidance
        )
        torch.testing.assert_close(distribution.loc, expected_loc)
        metrics = policy.diffusion.q_gradient_drift_metrics()
        self.assertEqual(float(metrics["Diffusion/use_target_score_guidance"]), 1.0)
        self.assertGreater(float(metrics["Diffusion/forward_score_abs_max"]), 0.0)

        base_control = torch.zeros(2, 2, requires_grad=True)
        q_gradient = torch.tensor(
            [[1.0, -2.0], [0.5, 3.0]],
            requires_grad=True,
        )
        forward_score = torch.tensor(
            [[4.0, 2.0], [-1.0, 0.25]],
            requires_grad=True,
        )
        temperature = torch.tensor(0.5, requires_grad=True)
        guided_control = policy.diffusion.parameterize_reverse_control(
            base_control,
            torch.zeros(2, 1),
            q_gradient,
            forward_score=forward_score,
            temperature=temperature,
        )
        guided_control.sum().backward()

        self.assertIsNotNone(base_control.grad)
        self.assertIsNone(q_gradient.grad)
        self.assertIsNone(forward_score.grad)
        self.assertIsNone(temperature.grad)

    def test_prior_terminal_q_guidance_interpolates_clipped_score_feature(
        self,
    ) -> None:
        policy = make_policy(
            critic="q",
            normalize=False,
            learn_destination=False,
        )
        policy.configure_q_gradient_drift(
            enabled=True,
            use_prior_terminal_q_guidance=True,
            langevin_guidance_schedule="cosine",
            q_gradient_clip=100.0,
            drift_output_clip=1.0e4,
        )
        scale = policy.diffusion.q_gradient_scale
        self.assertIsNotNone(scale)
        assert scale is not None
        with torch.no_grad():
            scale.output.weight.zero_()
            scale.output.bias.fill_(1.0)

        base_control = torch.zeros(3, 2, requires_grad=True)
        step = torch.arange(3, dtype=torch.float32).unsqueeze(-1)
        q_gradient = torch.full_like(base_control, 4.0, requires_grad=True)
        prior_score = torch.full_like(base_control, -2.0, requires_grad=True)
        temperature = torch.tensor(0.5, requires_grad=True)
        actual = policy.diffusion.parameterize_reverse_control(
            base_control,
            step,
            q_gradient,
            prior_score=prior_score,
            temperature=temperature,
        )

        interpolation = torch.tensor([[0.0], [0.5], [1.0]])
        expected = (
            0.5 * (1.0 - interpolation) * prior_score.detach()
            + interpolation * q_gradient.detach()
        )
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertIsNotNone(base_control.grad)
        self.assertIsNone(q_gradient.grad)
        self.assertIsNone(prior_score.grad)
        self.assertIsNone(temperature.grad)

    def test_learned_langevin_guidance_schedule_is_monotone_and_trainable(
        self,
    ) -> None:
        policy = make_policy(
            critic="q",
            normalize=False,
            learn_destination=False,
        )
        policy.configure_q_gradient_drift(
            enabled=True,
            use_prior_terminal_q_guidance=True,
            langevin_guidance_schedule="cosine",
            learn_langevin_guidance_schedule=True,
        )
        raw_increments = policy.diffusion.raw_langevin_guidance_increments
        self.assertIsNotNone(raw_increments)
        assert raw_increments is not None
        schedule = policy.diffusion.prior_terminal_q_interpolation_schedule
        self.assertEqual(schedule[0].item(), 0.0)
        self.assertEqual(schedule[-1].item(), 1.0)
        self.assertTrue(bool(torch.all(schedule.diff() > 0.0)))

        scale = policy.diffusion.q_gradient_scale
        assert scale is not None
        with torch.no_grad():
            scale.output.weight.zero_()
            scale.output.bias.fill_(1.0)
        base_control = torch.zeros(3, 2)
        step = torch.arange(3, dtype=torch.float32).unsqueeze(-1)
        result = policy.diffusion.parameterize_reverse_control(
            base_control,
            step,
            torch.full_like(base_control, 3.0),
            prior_score=torch.full_like(base_control, -1.0),
            temperature=torch.tensor(0.5),
        )
        result.sum().backward()
        self.assertIsNotNone(raw_increments.grad)
        self.assertGreater(float(raw_increments.grad.abs().sum()), 0.0)

    def test_terminal_q_guidance_queries_last_diffusion_critic(self) -> None:
        policy = make_policy(
            critic="q",
            normalize=False,
            learn_destination=False,
        )
        policy.q_critic = StepWeightedLinearQ()
        observations = make_observations(batch_size=2)
        latent = torch.zeros(2, 2)
        augmented = policy.build_augmented(observations, latent, 0)

        current_gradient = policy.q_gradient_at_current_latent(augmented)
        terminal_gradient = policy.q_gradient_at_terminal_step(augmented)

        torch.testing.assert_close(current_gradient, torch.ones_like(latent))
        torch.testing.assert_close(
            terminal_gradient,
            torch.full_like(latent, float(policy.diffusion_steps)),
        )

    def test_running_normalization_snapshot_uses_configured_epsilon(self) -> None:
        normalizer = RunningMeanStd(2, epsilon=1.0e-2)
        normalizer.update(torch.tensor([[1.0, -2.0], [1.0, -2.0]]))

        snapshot = normalizer.snapshot()

        torch.testing.assert_close(snapshot.mean, torch.tensor([1.0, -2.0]))
        torch.testing.assert_close(
            snapshot.inverse_std,
            torch.full((2,), 1.0 / math.sqrt(1.0e-2)),
        )

    def test_dmerl_schedule_rejects_ambiguous_vector_and_accepts_explicit_axes(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        common = {
            "actor_obs_normalization": False,
            "critic_obs_normalization": False,
            "actor_hidden_dims": (8,),
            "critic_hidden_dims": (8,),
            "diffusion_steps": 2,
            "sde_formulation": "dmerl_langevin",
        }
        with self.assertRaisesRegex(ValueError, "Ambiguous one-dimensional `dt`"):
            DiffusionActorCritic(
                observations,
                {"policy": ["policy"], "critic": ["critic"]},
                2,
                dt=(0.1, 0.2),
                **common,
            )

        action_wise = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            dt=((0.1, 0.2),),
            **common,
        )
        step_wise = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            dt=((0.1,), (0.2,)),
            **common,
        )

        torch.testing.assert_close(
            action_wise.diffusion.dt,
            torch.full((3, 2), 0.5),
        )
        torch.testing.assert_close(
            step_wise.diffusion.dt,
            torch.tensor(
                [
                    [1.0 / 3.0, 1.0 / 3.0],
                    [2.0 / 3.0, 2.0 / 3.0],
                    [2.0 / 3.0, 2.0 / 3.0],
                ]
            ),
        )

    def test_fractional_and_nonfinite_chain_and_kernel_indices_are_rejected(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        dmerl_policy = make_policy(normalize=False)
        reference = torch.zeros(2, 2)
        for invalid in (0.5, math.nan, math.inf):
            with (
                self.subTest(kind="chain", invalid=invalid),
                self.assertRaisesRegex(ValueError, "finite|integer-valued"),
            ):
                dmerl_policy.build_augmented(
                    observations,
                    reference,
                    invalid,
                )
            with (
                self.subTest(kind="dmerl_kernel", invalid=invalid),
                self.assertRaisesRegex(ValueError, "finite|integer-valued"),
            ):
                dmerl_policy.diffusion._coefficients(
                    torch.full((2, 1), invalid),
                    reference,
                )

        paper_policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=2,
            sde_formulation="paper_vp",
        )
        for invalid in (0.5, math.nan, math.inf):
            with (
                self.subTest(kind="paper_kernel", invalid=invalid),
                self.assertRaisesRegex(ValueError, "finite|integer-valued"),
            ):
                paper_policy.diffusion._vp_coefficients(
                    torch.full((2, 1), invalid),
                    reference,
                )

    def test_paper_vp_kernels_match_equations_and_index_mapping(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=3,
            sde_formulation="paper_vp",
            vp_beta=(0.2, 0.4, 0.6, 0.8),
            learn_vp_beta=False,
            vp_auto_dt=False,
            vp_dt=(0.05, 0.10, 0.15, 0.20),
            learn_vp_dt=False,
            vp_noise_scale=2.0,
        )
        latent = torch.tensor([[1.0, -2.0], [-0.5, 0.25]])
        next_latent = torch.tensor([[0.3, -0.7], [1.2, -0.2]])

        first = policy.build_augmented(observations, latent, 0)
        self.assertTrue(torch.equal(first.step, torch.zeros_like(first.step)))
        self.assertTrue(
            torch.equal(
                first.diffusion_index,
                torch.full_like(first.diffusion_index, 3.0),
            )
        )
        reverse = policy.reverse_distribution(first)
        # k=3: delta_3 = 0.8 * 0.20 = 0.16.
        torch.testing.assert_close(reverse.loc, (1.0 + 0.5 * 0.16) * latent)
        torch.testing.assert_close(
            reverse.scale,
            torch.full_like(latent, 2.0 * math.sqrt(0.16)),
        )

        destination = policy.destination_distribution(first, next_latent)
        # The paired p(a^3 | a^2) uses delta_2 = 0.6 * 0.15 = 0.09.
        torch.testing.assert_close(
            destination.loc,
            (1.0 - 0.5 * 0.09) * next_latent,
        )
        torch.testing.assert_close(
            destination.scale,
            torch.full_like(next_latent, 2.0 * math.sqrt(0.09)),
        )

        last = policy.build_augmented(observations, latent, 2)
        self.assertTrue(
            torch.equal(
                last.diffusion_index,
                torch.ones_like(last.diffusion_index),
            )
        )
        final_reverse = policy.reverse_distribution(last)
        final_destination = policy.destination_distribution(last, next_latent)
        # Final reverse row: q uses delta_1 and p uses delta_0.
        torch.testing.assert_close(
            final_reverse.loc,
            (1.0 + 0.5 * 0.04) * latent,
        )
        torch.testing.assert_close(
            final_destination.loc,
            (1.0 - 0.5 * 0.01) * next_latent,
        )

    def test_paper_vp_control_uses_nu_squared_and_paper_time(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=3,
            sde_formulation="paper_vp",
            vp_beta=0.8,
            learn_vp_beta=False,
            vp_auto_dt=True,
            vp_total_time=0.6,
            vp_noise_scale=3.0,
        )
        last_linear = [
            module for module in policy.diffusion.reverse_control.modules() if isinstance(module, nn.Linear)
        ][-1]
        with torch.no_grad():
            last_linear.weight.zero_()
            last_linear.bias.fill_(0.25)

        latent = torch.tensor([[1.0, -2.0], [-0.5, 0.25]])
        augmented = policy.build_augmented(observations, latent, 1)
        distribution = policy.reverse_distribution(augmented)

        # i=1 -> paper k=2, delta=0.8*(0.6/3)=0.16.
        delta = 0.16
        expected = (1.0 + 0.5 * delta) * latent + (3.0**2) * delta * torch.full_like(latent, 0.25)
        torch.testing.assert_close(distribution.loc, expected)
        self.assertTrue(
            torch.equal(
                augmented.diffusion_index,
                torch.full_like(augmented.diffusion_index, 2.0),
            )
        )

    def test_paper_vp_shared_transition_coefficient_uses_reverse_edge(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=3,
            sde_formulation="paper_vp",
            vp_beta=(0.2, 0.4, 0.6, 0.8),
            learn_vp_beta=False,
            vp_auto_dt=False,
            vp_dt=(0.05, 0.10, 0.15, 0.20),
            learn_vp_dt=False,
            vp_noise_scale=2.0,
            use_shared_transition_coefficient=True,
        )
        latent = torch.tensor([[1.0, -2.0], [-0.5, 0.25]])
        next_latent = torch.tensor([[0.3, -0.7], [1.2, -0.2]])
        augmented = policy.build_augmented(observations, latent, 0)

        reverse = policy.reverse_distribution(augmented)
        destination = policy.destination_distribution(augmented, next_latent)

        # Both kernels on k=3 use delta_3 = 0.8 * 0.20 = 0.16.
        torch.testing.assert_close(
            destination.loc,
            (1.0 - 0.5 * 0.16) * next_latent,
        )
        torch.testing.assert_close(destination.scale, reverse.scale)

    def test_paper_vp_auto_dt_and_learnability_modes(self) -> None:
        observations = make_observations(batch_size=2)
        learned_beta = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=4,
            sde_formulation="paper_vp",
            vp_beta_start=0.2,
            vp_beta_end=1.0,
            learn_vp_beta=True,
            vp_auto_dt=True,
            vp_total_time=1.2,
            learn_vp_dt=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        self.assertEqual(learned_beta.diffusion.raw_vp_beta.shape, (5, 2))
        torch.testing.assert_close(
            learned_beta.diffusion.beta[:, 0],
            torch.linspace(0.2, 1.0, 5),
        )
        torch.testing.assert_close(
            learned_beta.diffusion.vp_dt,
            torch.full((5, 1), 0.3),
        )
        self.assertAlmostEqual(
            float(learned_beta.diffusion.vp_dt[1:].sum()),
            1.2,
            places=6,
        )
        self.assertAlmostEqual(
            float(learned_beta.diffusion.vp_dt[:-1].sum()),
            1.2,
            places=6,
        )

        learned_dt = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=4,
            sde_formulation="paper_vp",
            vp_beta=0.5,
            learn_vp_beta=False,
            vp_auto_dt=True,
            vp_total_time=1.2,
            learn_vp_dt=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        self.assertEqual(learned_dt.diffusion.raw_vp_dt.shape, (5, 1))
        self.assertFalse(hasattr(learned_dt.diffusion, "raw_vp_beta"))

        with self.assertRaisesRegex(ValueError, "cannot both be true"):
            DiffusionActorCritic(
                observations,
                {"policy": ["policy"], "critic": ["critic"]},
                2,
                learn_vp_beta=True,
                learn_vp_dt=True,
            )
        with self.assertRaisesRegex(ValueError, "vp_beta"):
            DiffusionActorCritic(
                observations,
                {"policy": ["policy"], "critic": ["critic"]},
                2,
                diffusion_steps=3,
                vp_beta=(0.1, 0.2, 0.3),
            )
        with self.assertRaisesRegex(ValueError, "no learned destination"):
            DiffusionActorCritic(
                observations,
                {"policy": ["policy"], "critic": ["critic"]},
                2,
                learn_destination=True,
            )

    def test_paper_vp_reverse_and_forward_use_disjoint_beta_entries(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=3,
            sde_formulation="paper_vp",
            vp_beta=0.5,
            learn_vp_beta=True,
            vp_auto_dt=True,
            vp_total_time=1.0,
        )
        latent = torch.tensor([[1.0, -2.0], [-0.5, 0.25]])
        next_latent = torch.tensor([[0.3, -0.7], [1.2, -0.2]])
        augmented = policy.build_augmented(observations, latent, 0)

        reverse = policy.reverse_distribution(augmented)
        reverse_gradient = torch.autograd.grad(
            reverse.loc.sum() + reverse.scale.sum(),
            policy.diffusion.raw_vp_beta,
            retain_graph=True,
        )[0]
        destination = policy.destination_distribution(augmented, next_latent)
        destination_gradient = torch.autograd.grad(
            destination.loc.sum() + destination.scale.sum(),
            policy.diffusion.raw_vp_beta,
        )[0]

        self.assertEqual(
            int(torch.count_nonzero(reverse_gradient[3])),
            reverse_gradient[3].numel(),
        )
        self.assertEqual(int(torch.count_nonzero(reverse_gradient[:3])), 0)
        self.assertEqual(
            int(torch.count_nonzero(destination_gradient[2])),
            destination_gradient[2].numel(),
        )
        self.assertEqual(int(torch.count_nonzero(destination_gradient[:2])), 0)
        self.assertEqual(int(torch.count_nonzero(destination_gradient[3:])), 0)

    def test_dmerl_architecture_shapes_and_state_dict_round_trip(self) -> None:
        observations = make_observations()
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(256, 256, 256),
            critic_hidden_dims=(512, 512),
            activation="elu",
            diffusion_steps=3,
            num_time_frequencies=2,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
            critic_auxiliary_heads=True,
            dmerl_architecture=True,
            sde_formulation="dmerl_langevin",
        )

        control = policy.diffusion.reverse_control
        control_linears = [module for module in control.network.modules() if isinstance(module, nn.Linear)]
        control_norms = [module for module in control.network.modules() if isinstance(module, nn.LayerNorm)]
        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in control_linears],
            [(23, 256), (256, 256), (256, 256), (256, 2)],
        )
        self.assertEqual(len(control_norms), 3)
        self.assertFalse(control.network.residual)
        self.assertEqual(control.time_embedding.phase.shape, (32,))
        self.assertEqual(control.time_embedding.encoder[0].in_features, 64)
        self.assertEqual(control.time_embedding.encoder[0].out_features, 32)
        self.assertEqual(control.time_embedding.encoder[2].out_features, 16)
        torch.testing.assert_close(
            control.time_embedding.frequencies[[0, -1]],
            torch.tensor([0.1, 100.0]),
        )
        for layer in control_linears[-1:]:
            self.assertGreater(int(torch.count_nonzero(layer.weight)), 0)
            self.assertLess(float(layer.weight.abs().max()), 1.0e-7)
            torch.testing.assert_close(layer.bias, torch.zeros_like(layer.bias))

        critic = policy.q_critic
        self.assertIsNotNone(critic)
        self.assertEqual(critic.backbone.feature_dim, 512)
        self.assertEqual(critic.backbone.network.input_layer.in_features, 22)
        self.assertEqual(critic.backbone.network.input_layer.out_features, 512)
        self.assertEqual(critic.backbone.network.output_layer.out_features, 512)
        self.assertIsInstance(critic.backbone.network.normalization, nn.LayerNorm)
        torch.testing.assert_close(
            critic.backbone.time_embedding.frequencies[[0, -1]],
            torch.tensor([0.1, 50.0]),
        )
        value_head_linears = [module for module in critic.value_head.modules() if isinstance(module, nn.Linear)]
        auxiliary_linears = [
            module for module in critic.auxiliary_prediction.modules() if isinstance(module, nn.Linear)
        ]
        self.assertEqual(len(value_head_linears), 2)
        self.assertEqual(len(auxiliary_linears), 2)
        self.assertEqual(auxiliary_linears[-1].out_features, 2 * 512 + 1)

        latent = torch.linspace(-1.0, 1.0, 10).reshape(5, 2)
        next_latent = latent + 0.3
        augmented = policy.build_augmented(observations, latent, 1)
        evaluation = policy.q_value_with_aux(augmented, next_latent)
        self.assertEqual(evaluation.value.shape, (5, 1))
        self.assertEqual(evaluation.logits.shape, (5, 11))
        self.assertEqual(evaluation.features.shape, (5, 512))
        self.assertEqual(evaluation.predicted_reward.shape, (5, 1))
        self.assertEqual(evaluation.predicted_next_features.shape, (5, 512))
        self.assertEqual(evaluation.predicted_next_diffusion_features.shape, (5, 512))

        with torch.no_grad():
            control.time_embedding.phase.fill_(0.25)
        serialized = deepcopy(policy.state_dict())
        restored = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(256, 256, 256),
            critic_hidden_dims=(512, 512),
            diffusion_steps=3,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
            critic_auxiliary_heads=True,
            dmerl_architecture=True,
            sde_formulation="dmerl_langevin",
        )
        self.assertTrue(restored.load_state_dict(serialized, strict=True))
        restored_augmented = restored.build_augmented(observations, latent, 1)
        restored_evaluation = restored.q_value_with_aux(restored_augmented, next_latent)
        torch.testing.assert_close(restored_evaluation.value, evaluation.value)
        torch.testing.assert_close(restored_evaluation.logits, evaluation.logits)
        torch.testing.assert_close(
            restored.diffusion.reverse_control.time_embedding.phase,
            torch.full((32,), 0.25),
        )

    def test_dmerl_actor_supports_paper_residual_layer_norm_architecture(self) -> None:
        observations = make_observations()
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(512, 512, 512),
            critic_hidden_dims=(512, 512),
            diffusion_steps=8,
            num_critic_bins=11,
            vmin=-15.0,
            vmax=15.0,
            dmerl_architecture=True,
            dmerl_actor_layer_norm=True,
            dmerl_actor_residual=True,
            sde_formulation="dmerl_langevin",
        )

        control = policy.diffusion.reverse_control
        linears = [module for module in control.network.modules() if isinstance(module, nn.Linear)]
        norms = [module for module in control.network.modules() if isinstance(module, nn.LayerNorm)]
        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in linears],
            [(23, 512), (512, 512), (512, 512), (512, 2)],
        )
        self.assertEqual(len(norms), 3)
        output = control(
            torch.zeros(5, 3),
            torch.zeros(5, 2),
            torch.zeros(5, 1, dtype=torch.long),
            raw_latent=torch.zeros(5, 2),
        )
        self.assertEqual(output.shape, (5, 2))

    def test_dmerl_actor_layer_norm_default_can_be_disabled(self) -> None:
        observations = make_observations()
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=3,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
            dmerl_architecture=True,
            dmerl_actor_layer_norm=False,
            sde_formulation="dmerl_langevin",
        )

        control = policy.diffusion.reverse_control
        self.assertIsInstance(control.network, nn.Sequential)
        self.assertFalse(any(isinstance(module, nn.LayerNorm) for module in control.network.modules()))

    def test_gaussian_policy_loads_checkpoint_before_beta_prior_buffers(self) -> None:
        observations = make_observations()
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 16),
            diffusion_steps=2,
            num_time_frequencies=2,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
        )
        legacy_state = deepcopy(policy.state_dict())
        del legacy_state["diffusion.beta_prior_alpha"]
        del legacy_state["diffusion.beta_prior_beta"]

        self.assertTrue(policy.load_state_dict(legacy_state, strict=True))
        torch.testing.assert_close(
            policy.diffusion.beta_prior_alpha,
            torch.full_like(policy.diffusion.beta_prior_alpha, 2.0),
        )
        torch.testing.assert_close(
            policy.diffusion.beta_prior_beta,
            torch.full_like(policy.diffusion.beta_prior_beta, 2.0),
        )

    def test_dmerl_architecture_honors_actor_and_critic_hidden_dims(self) -> None:
        observations = make_observations()
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(384, 384, 384),
            critic_hidden_dims=(768, 768),
            diffusion_steps=3,
            num_critic_bins=11,
            vmin=-5.0,
            vmax=5.0,
            critic_auxiliary_heads=True,
            dmerl_architecture=True,
            sde_formulation="dmerl_langevin",
        )

        control_linears = [
            module
            for module in policy.diffusion.reverse_control.network.modules()
            if isinstance(module, nn.Linear)
        ]
        self.assertEqual(
            [(layer.in_features, layer.out_features) for layer in control_linears],
            [(23, 384), (384, 384), (384, 384), (384, 2)],
        )

        critic = policy.q_critic
        self.assertIsNotNone(critic)
        self.assertEqual(critic.backbone.hidden_width, 768)
        self.assertEqual(critic.backbone.feature_dim, 768)
        self.assertEqual(critic.backbone.network.input_layer.out_features, 768)
        self.assertEqual(critic.backbone.network.output_layer.out_features, 768)
        self.assertEqual(critic.value_head.hidden.out_features, 768)
        self.assertEqual(critic.value_head.output.linear.in_features, 768)
        self.assertEqual(critic.auxiliary_prediction.input_layer.out_features, 768)
        self.assertEqual(critic.auxiliary_prediction.output_layer.out_features, 2 * 768 + 1)

        latent = torch.linspace(-1.0, 1.0, 10).reshape(5, 2)
        evaluation = policy.q_value_with_aux(
            policy.build_augmented(observations, latent, 1),
            latent + 0.3,
        )
        self.assertEqual(evaluation.features.shape, (5, 768))
        self.assertEqual(evaluation.predicted_next_features.shape, (5, 768))
        self.assertEqual(evaluation.predicted_next_diffusion_features.shape, (5, 768))

    def test_terminal_coefficient_reuse_matches_jax_clamping(self) -> None:
        observations = make_observations()
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            dt=(0.01, 0.02, 0.03),
            friction=2.0,
            learn_dt=True,
            per_step_dt=True,
            learn_friction=True,
            per_step_friction=True,
            reuse_terminal_diffusion_coefficient=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        self.assertEqual(policy.diffusion.raw_dt.shape, (3, 2))
        self.assertEqual(policy.diffusion.raw_friction.shape, (3, 2))
        reference = torch.zeros(2, 2)
        final_forward_eta, final_forward_scale = policy.diffusion._coefficients(
            torch.full((2, 1), 2.0),
            reference,
        )
        terminal_destination_eta, terminal_destination_scale = policy.diffusion._coefficients(
            torch.full((2, 1), 3.0),
            reference,
        )
        torch.testing.assert_close(terminal_destination_eta, final_forward_eta)
        torch.testing.assert_close(terminal_destination_scale, final_forward_scale)

        independent_terminal = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            dt=(0.01, 0.02, 0.03),
            learn_dt=True,
            per_step_dt=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        self.assertEqual(independent_terminal.diffusion.raw_dt.shape, (4, 2))

        shared = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            dt=(0.01, 0.02, 0.03),
            dt_schedule="explicit",
            friction=2.0,
            reuse_terminal_diffusion_coefficient=True,
            use_shared_transition_coefficient=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        self.assertEqual(shared.diffusion.dt.shape, (3, 2))
        final_latent = torch.zeros(5, 2)
        final = shared.build_augmented(
            observations,
            final_latent,
            2,
        )
        final_reverse = shared.reverse_distribution(final)
        final_destination = shared.destination_distribution(final, final_latent)
        torch.testing.assert_close(final_destination.scale, final_reverse.scale)

    def test_dmerl_cosine_squared_dt_schedule_uses_half_cosine_envelope(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=8,
            sde_formulation="dmerl_langevin",
            dt_schedule="cosine_squared",
            dt_schedule_start=0.125,
            dt_schedule_end=0.02125,
            friction=0.4,
            reuse_terminal_diffusion_coefficient=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        expected = torch.tensor(
            [
                0.125,
                0.119862760,
                0.105468533,
                0.084668273,
                0.061581727,
                0.040781467,
                0.026387240,
                0.02125,
            ]
        )

        raw_expected = expected
        expected = raw_expected / raw_expected.sum()
        torch.testing.assert_close(policy.diffusion.dt[:, 0], expected)
        torch.testing.assert_close(policy.diffusion.dt[:, 1], expected)
        torch.testing.assert_close(
            policy.diffusion.friction[:, 0],
            torch.full((8,), 0.4 / 0.585),
        )
        torch.testing.assert_close(policy.diffusion.eta[:, 0], raw_expected / 0.4)
        self.assertAlmostEqual(float(policy.diffusion.dt[:, 0].sum()), 1.0, places=6)

    def test_dmerl_released_cosine_dt_schedule_matches_released_values(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=8,
            sde_formulation="dmerl_langevin",
            dt=0.125,
            dt_schedule="released_cosine",
            normalize_dt=False,
            friction=1.0,
            learn_dt=False,
            use_shared_transition_coefficient=True,
            reuse_terminal_diffusion_coefficient=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        expected = torch.tensor(
            [
                0.1249805933,
                0.1197122605,
                0.1058792059,
                0.0855545138,
                0.0617841345,
                0.0381304045,
                0.0181381789,
                0.0048035831,
            ]
        )

        self.assertEqual(policy.diffusion.dt_schedule, "released_cosine")
        torch.testing.assert_close(policy.diffusion.dt[:, 0], expected)
        torch.testing.assert_close(policy.diffusion.dt[:, 1], expected)
        torch.testing.assert_close(policy.diffusion.eta[:, 0], expected)

        # The released scheduler evaluates k=0,...,K-1 at t=(K-k)/K.
        # Consequently, the final transition uses t=1/K rather than t=0:
        # the configured minimum multiplier is not an effective endpoint.
        nominal_t0_dt = 0.125 * 0.001
        self.assertAlmostEqual(
            float(policy.diffusion.dt[-1, 0] / nominal_t0_dt),
            38.428665,
            places=4,
        )
        self.assertAlmostEqual(
            math.sqrt(2.0 * float(policy.diffusion.eta[-1, 0])),
            0.09801615,
            places=6,
        )

    def test_dmerl_released_cosine_preserves_source_eta_when_dt_is_normalized(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=8,
            sde_formulation="dmerl_langevin",
            dt=0.125,
            dt_schedule="released_cosine",
            friction=1.0,
            learn_dt=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        source_eta = torch.tensor(
            [
                0.1249805933,
                0.1197122605,
                0.1058792059,
                0.0855545138,
                0.0617841345,
                0.0381304045,
                0.0181381789,
                0.0048035831,
                0.0048035831,
            ]
        )

        self.assertAlmostEqual(float(policy.diffusion.dt[:8, 0].sum()), 1.0, places=6)
        torch.testing.assert_close(policy.diffusion.eta[:, 0], source_eta)

    def test_learned_dmerl_dt_remains_normalized_per_action_dimension(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            dt=((0.1,), (0.2,), (0.4,)),
            learn_dt=True,
            per_step_dt=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        with torch.no_grad():
            policy.diffusion.raw_dt.add_(
                torch.tensor(
                    [
                        [0.4, -0.7],
                        [-0.2, 0.9],
                        [1.1, -0.3],
                        [0.0, 0.0],
                    ]
                )
            )

        torch.testing.assert_close(
            policy.diffusion.dt[:3].sum(dim=0),
            torch.ones(2),
        )

    def test_direct_eta_has_one_parameter_per_step_and_action_dimension(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            dt=((0.1,), (0.2,), (0.4,)),
            friction=1.0,
            learn_eta=True,
            per_step_eta=True,
            reuse_terminal_diffusion_coefficient=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        self.assertEqual(policy.diffusion.raw_eta.shape, (3, 2))
        before = policy.diffusion.eta.detach().clone()
        with torch.no_grad():
            policy.diffusion.raw_eta[1, 1].add_(0.5)
        changed = policy.diffusion.eta.detach() != before
        expected_changed = torch.zeros_like(changed)
        expected_changed[1, 1] = True
        self.assertTrue(torch.equal(changed, expected_changed))

    def test_direct_eta_has_independent_terminal_parameter_without_reuse(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            dt=((0.1,), (0.2,), (0.4,)),
            friction=1.0,
            learn_eta=True,
            per_step_eta=True,
            reuse_terminal_diffusion_coefficient=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        self.assertEqual(policy.diffusion.raw_eta.shape, (4, 2))
        before = policy.diffusion.eta.detach().clone()
        with torch.no_grad():
            policy.diffusion.raw_eta[3, 1].add_(0.5)
        changed = policy.diffusion.eta.detach() != before
        expected_changed = torch.zeros_like(changed)
        expected_changed[3, 1] = True
        self.assertTrue(torch.equal(changed, expected_changed))

    def test_default_prior_std_is_2_2_and_prior_entropy_is_exact(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=2,
            sde_formulation="dmerl_langevin",
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )

        torch.testing.assert_close(
            policy.diffusion.prior_scale,
            torch.full((2,), 2.2),
        )
        expected_entropy = math.log(2.0 * math.pi * math.e * 2.2**2)
        self.assertAlmostEqual(
            float(policy.diffusion.prior_entropy),
            expected_entropy,
            places=6,
        )

    def test_direct_eta_uses_softplus_and_preserves_dt_over_friction_init(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            dt=(0.12, 0.06, 0.03),
            friction=0.30,
            learn_eta=True,
            per_step_eta=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        expected_eta = policy.diffusion.dt / policy.diffusion.friction

        self.assertTrue(hasattr(policy.diffusion, "raw_eta"))
        self.assertFalse(hasattr(policy.diffusion, "raw_friction"))
        torch.testing.assert_close(policy.diffusion.eta, expected_eta)

        policy.diffusion.eta.sum().backward()
        self.assertIsNotNone(policy.diffusion.raw_eta.grad)
        with torch.no_grad():
            policy.diffusion.raw_eta.fill_(-100.0)
        self.assertTrue(torch.all(policy.diffusion.eta > 0.0))

    def test_direct_eta_rejects_redundant_dt_or_friction_learning(self) -> None:
        observations = make_observations(batch_size=2)
        common = {
            "obs": observations,
            "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
            "num_actions": 2,
            "diffusion_steps": 2,
            "sde_formulation": "dmerl_langevin",
            "learn_eta": True,
            "actor_hidden_dims": (8,),
            "critic_hidden_dims": (8,),
        }
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            DiffusionActorCritic(**common, learn_dt=True)
        with self.assertRaisesRegex(ValueError, "cannot be combined"):
            DiffusionActorCritic(**common, learn_friction=True)

    def test_dmerl_shared_transition_coefficient_defaults_to_cosine_squared(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=8,
            sde_formulation="dmerl_langevin",
            dt=(0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08),
            dt_schedule_start=0.125,
            dt_schedule_end=0.02125,
            use_shared_transition_coefficient=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        expected = torch.tensor(
            [
                0.125,
                0.119862760,
                0.105468533,
                0.084668273,
                0.061581727,
                0.040781467,
                0.026387240,
                0.02125,
                0.02125,
            ]
        )

        self.assertEqual(policy.diffusion.dt_schedule, "cosine_squared")
        expected = expected / expected[:8].sum()
        torch.testing.assert_close(policy.diffusion.dt[:, 0], expected)
        self.assertAlmostEqual(float(policy.diffusion.dt[:8, 0].sum()), 1.0, places=6)

    def test_dmerl_shared_transition_coefficient_allows_explicit_dt_override(
        self,
    ) -> None:
        observations = make_observations(batch_size=2)
        explicit_dt = torch.tensor([0.01, 0.02, 0.03, 0.04])
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=3,
            sde_formulation="dmerl_langevin",
            dt=explicit_dt,
            dt_schedule="explicit",
            use_shared_transition_coefficient=True,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )

        self.assertEqual(policy.diffusion.dt_schedule, "explicit")
        expected_dt = explicit_dt / explicit_dt[:3].sum()
        torch.testing.assert_close(policy.diffusion.dt[:, 0], expected_dt)
        self.assertAlmostEqual(float(policy.diffusion.dt[:3, 0].sum()), 1.0)

    def test_dmerl_shared_coefficient_keeps_destination_endpoint_control(self) -> None:
        observations = make_observations(batch_size=2)
        common = {
            "actor_obs_normalization": False,
            "critic_obs_normalization": False,
            "actor_latent_normalization": False,
            "critic_latent_normalization": False,
            "actor_hidden_dims": (8,),
            "critic_hidden_dims": (8,),
            "diffusion_steps": 3,
            "sde_formulation": "dmerl_langevin",
            "prior_std": 2.0,
            "dt": (0.02, 0.05, 0.09, 0.14),
            "dt_schedule": "explicit",
            "normalize_dt": False,
            "friction": 1.0,
            "learn_destination": True,
        }
        endpoint_policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            **common,
        )
        shared_policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            use_shared_transition_coefficient=True,
            **common,
        )
        endpoint_policy.diffusion.destination_control = EndpointStepControl()
        shared_policy.diffusion.destination_control = EndpointStepControl()
        latent = torch.tensor([[1.0, -2.0], [-0.5, 0.25]])
        next_latent = torch.tensor([[0.3, -0.7], [1.2, -0.2]])
        endpoint_augmented = endpoint_policy.build_augmented(
            observations,
            latent,
            1,
        )
        shared_augmented = shared_policy.build_augmented(
            observations,
            latent,
            1,
        )

        reverse = shared_policy.reverse_distribution(shared_augmented)
        endpoint_destination = endpoint_policy.destination_distribution(
            endpoint_augmented,
            next_latent,
        )
        shared_destination = shared_policy.destination_distribution(
            shared_augmented,
            next_latent,
        )

        # The default uses endpoint eta_2=0.09. Shared mode uses eta_1=0.05,
        # while both controls still see destination endpoint i+1=2.
        expected_control = torch.full_like(next_latent, 2.0)
        expected_endpoint_loc = next_latent + 0.09 * (
            -next_latent / (2.0**2) + expected_control
        )
        expected_shared_loc = next_latent + 0.05 * (
            -next_latent / (2.0**2) + expected_control
        )
        torch.testing.assert_close(
            endpoint_destination.loc,
            expected_endpoint_loc,
        )
        torch.testing.assert_close(
            shared_destination.loc,
            expected_shared_loc,
        )
        torch.testing.assert_close(shared_destination.scale, reverse.scale)

    def test_final_action_clip_is_applied_only_after_tanh(self) -> None:
        observations = make_observations()
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            diffusion_steps=2,
            prior_std=10.0,
            final_action_clip=0.2,
            final_action_transform="tanh_clip",
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        torch.manual_seed(23)
        chain = policy.sample_chain(observations)
        expected_action = torch.tanh(chain.latents[-1]).clamp(-0.2, 0.2)
        torch.testing.assert_close(chain.action, expected_action)
        self.assertTrue(torch.all(chain.action.abs() <= 0.2))

        with self.assertRaisesRegex(ValueError, "final_action_clip"):
            DiffusionActorCritic(
                observations,
                {"policy": ["policy"], "critic": ["critic"]},
                2,
                final_action_clip=1.1,
            )

    def test_dmerl_ode_step_halves_only_the_score_control(self) -> None:
        observations = make_observations(batch_size=2)
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=2,
            sde_formulation="dmerl_langevin",
            prior_std=2.0,
            dt=0.2,
            normalize_dt=False,
            friction=2.0,
            learn_destination=False,
        )
        output_layer = [
            module for module in policy.diffusion.reverse_control.modules() if isinstance(module, nn.Linear)
        ][-1]
        with torch.no_grad():
            output_layer.weight.zero_()
            output_layer.bias.copy_(torch.tensor([2.0, -4.0]))

        latent = torch.tensor([[1.0, -2.0], [-3.0, 4.0]])
        augmented = policy.build_augmented(observations, latent, 0)
        rng_before = torch.random.get_rng_state()
        transition = policy.sample_dmerl_ode_step(augmented)
        rng_after = torch.random.get_rng_state()

        # Source evaluator: x' = x + eta * (prior_drift(x) + 0.5 * u).
        # Here eta=dt/friction=0.1 and prior_drift(x)=-x/prior_std^2.
        expected = latent + 0.1 * (-latent / 2.0**2 + 0.5 * torch.tensor([2.0, -4.0]))
        torch.testing.assert_close(transition.next_latent, expected)
        self.assertTrue(torch.equal(rng_before, rng_after))

        mean_transition = policy.sample_gaussian_mean_step(augmented)
        expected_mean = latent + 0.1 * (
            -latent / 2.0**2 + torch.tensor([2.0, -4.0])
        )
        torch.testing.assert_close(mean_transition.next_latent, expected_mean)
        torch.testing.assert_close(mean_transition.next_latent, mean_transition.q_loc)

    def test_probability_flow_ode_sampler_supports_paper_vp_and_rejects_reparameterization(self) -> None:
        observations = make_observations(batch_size=2)
        dmerl_policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=2,
            sde_formulation="dmerl_langevin",
        )
        with self.assertRaisesRegex(ValueError, "cannot be reparameterized"):
            dmerl_policy.sample_chain(
                observations,
                diffusion_sampler="ode",
                reparameterize=True,
            )

        paper_policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_obs_normalization=False,
            critic_obs_normalization=False,
            actor_latent_normalization=False,
            critic_latent_normalization=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
            diffusion_steps=2,
            sde_formulation="paper_vp",
            prior_std=2.0,
            vp_beta=0.2,
            learn_vp_beta=False,
            vp_auto_dt=False,
            vp_dt=0.1,
            vp_noise_scale=3.0,
        )
        output_layer = [
            module for module in paper_policy.diffusion.reverse_control.modules() if isinstance(module, nn.Linear)
        ][-1]
        with torch.no_grad():
            output_layer.weight.zero_()
            output_layer.bias.copy_(torch.tensor([2.0, -4.0]))

        latent = torch.tensor([[1.0, -2.0], [-3.0, 4.0]])
        paper_augmented = paper_policy.build_augmented(
            observations,
            latent,
            0,
        )
        rng_before = torch.random.get_rng_state()
        transition = paper_policy.sample_probability_flow_ode_step(
            paper_augmented,
        )
        rng_after = torch.random.get_rng_state()

        # delta=beta*dt=0.02 and nu=3:
        # x'=(1+delta/2)x + 0.5*nu^2*delta*u.
        expected = 1.01 * latent + 0.09 * torch.tensor([2.0, -4.0])
        torch.testing.assert_close(transition.next_latent, expected)
        self.assertTrue(torch.equal(rng_before, rng_after))

        mean_transition = paper_policy.sample_gaussian_mean_step(
            paper_augmented
        )
        expected_mean = 1.01 * latent + 0.18 * torch.tensor([2.0, -4.0])
        torch.testing.assert_close(mean_transition.next_latent, expected_mean)
        torch.testing.assert_close(mean_transition.next_latent, mean_transition.q_loc)

        with self.assertRaisesRegex(ValueError, "defined only"):
            paper_policy.sample_dmerl_ode_step(paper_augmented)

    def test_control_output_clip_accepts_yaml_scientific_notation_string(self) -> None:
        observations = make_observations()
        policy = DiffusionActorCritic(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            2,
            actor_hidden_dims=(8, 8),
            critic_hidden_dims=(8, 8),
            control_output_clip="1.0e4",
        )

        self.assertEqual(policy.diffusion.reverse_control.output_clip, 1.0e4)

    def test_complete_chain_and_critic_shapes(self) -> None:
        torch.manual_seed(7)
        observations = make_observations()
        policy = make_policy(critic="value")
        chain = policy.sample_chain(observations)

        self.assertEqual(chain.latents.shape, (4, 5, 2))
        self.assertEqual(chain.action.shape, (5, 2))
        self.assertEqual(chain.q_loc.shape, (3, 5, 2))
        self.assertEqual(chain.q_scale.shape, (3, 5, 2))
        self.assertEqual(chain.p_loc.shape, (3, 5, 2))
        self.assertEqual(chain.q_log_prob.shape, (3, 5))
        self.assertEqual(chain.path_log_ratio.shape, (5,))
        self.assertTrue(torch.all(chain.action <= 1.0))
        self.assertTrue(torch.all(chain.action >= -1.0))

        augmented = chain.transitions[0].augmented
        value, logits = policy.value(augmented, return_logits=True)
        value_evaluation = policy.value_with_aux(augmented)
        self.assertEqual(value.shape, (5, 1))
        self.assertEqual(logits.shape, (5, 11))
        self.assertEqual(value_evaluation.predicted_reward.shape, (5, 1))
        self.assertEqual(value_evaluation.predicted_next_features.shape, (5, 16))
        self.assertEqual(value_evaluation.predicted_next_diffusion_features.shape, (5, 16))

        q_policy = make_policy(critic="q")
        q_augmented = q_policy.build_augmented(observations, chain.latents[0], 0)
        q_value, q_logits = q_policy.q_value(q_augmented, chain.latents[1], return_logits=True)
        self.assertEqual(q_value.shape, (5, 1))
        self.assertEqual(q_logits.shape, (5, 11))

    def test_destination_parameters_do_not_depend_on_prediction_target(self) -> None:
        torch.manual_seed(11)
        observations = make_observations()
        policy = make_policy(normalize=False, learn_destination=True)
        destination_control = policy.diffusion.destination_control
        self.assertIsNotNone(destination_control)

        # Undo the intentionally zero initialization so this test exercises the
        # learned destination-control path, rather than only the fixed drift.
        for module in destination_control.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.2)
                nn.init.normal_(module.bias, mean=0.0, std=0.2)

        first_target = torch.full((5, 2), -4.0)
        second_target = torch.full((5, 2), 7.0)
        destination_latent = torch.tensor([[0.2, -0.3]]).expand(5, 2)
        first_augmented = policy.build_augmented(observations, first_target, 1)
        second_augmented = policy.build_augmented(observations, second_target, 1)

        first_distribution = policy.destination_distribution(first_augmented, destination_latent)
        second_distribution = policy.destination_distribution(second_augmented, destination_latent)
        torch.testing.assert_close(first_distribution.loc, second_distribution.loc, rtol=0.0, atol=0.0)
        torch.testing.assert_close(first_distribution.scale, second_distribution.scale, rtol=0.0, atol=0.0)

        # The target enters only here, when the already-constructed distribution
        # is evaluated.
        self.assertFalse(
            torch.allclose(
                first_distribution.log_prob(first_augmented.latent),
                second_distribution.log_prob(second_augmented.latent),
            )
        )

    def test_exact_diagonal_kl_is_zero_for_identical_policies(self) -> None:
        loc = torch.tensor([[0.1, -0.4], [3.0, 2.0]], dtype=torch.float64)
        scale = torch.tensor([[0.3, 1.7], [2.5, 0.9]], dtype=torch.float64)
        identity_kl = diagonal_gaussian_kl(loc, scale, loc.clone(), scale.clone())
        torch.testing.assert_close(identity_kl, torch.zeros(2, dtype=torch.float64), rtol=0.0, atol=0.0)

        new_loc = loc + torch.tensor([[0.2, 0.0], [-0.3, 0.1]], dtype=torch.float64)
        new_scale = scale * torch.tensor([[1.2, 0.8], [0.7, 1.1]], dtype=torch.float64)
        expected = torch.distributions.kl_divergence(
            torch.distributions.Independent(torch.distributions.Normal(loc, scale), 1),
            torch.distributions.Independent(torch.distributions.Normal(new_loc, new_scale), 1),
        )
        actual = diagonal_gaussian_kl(loc, scale, new_loc, new_scale)
        torch.testing.assert_close(actual, expected)

    def test_normalization_only_updates_explicitly_and_augmented_state_is_frozen(self) -> None:
        observations = make_observations()
        policy = make_policy(normalize=True)
        latent = torch.linspace(-2.0, 2.0, 10).reshape(5, 2)

        self.assertEqual(policy.actor_state_normalizer.count.item(), 0.0)
        policy.build_augmented(observations, latent, 0)
        self.assertEqual(policy.actor_state_normalizer.count.item(), 0.0)

        frozen = policy.build_augmented(observations, latent, 0, update_normalization=True)
        self.assertEqual(policy.actor_state_normalizer.count.item(), 5.0)
        next_latent = latent + 0.25
        reverse_before = policy.reverse_distribution(frozen)
        destination_before = policy.destination_distribution(frozen, next_latent)

        shifted_observations = make_observations(offset=10_000.0)
        shifted_latent = latent + 5_000.0
        policy.build_augmented(
            shifted_observations,
            shifted_latent,
            2,
            update_normalization=True,
        )
        self.assertEqual(policy.actor_state_normalizer.count.item(), 10.0)

        reverse_after = policy.reverse_distribution(frozen)
        destination_after = policy.destination_distribution(frozen, next_latent)
        torch.testing.assert_close(reverse_before.loc, reverse_after.loc, rtol=0.0, atol=0.0)
        torch.testing.assert_close(destination_before.loc, destination_after.loc, rtol=0.0, atol=0.0)

        restored = DiffusionAugmentedObservation.from_dict(frozen.as_dict())
        restored_reverse = policy.reverse_distribution(restored)
        restored_destination = policy.destination_distribution(restored, next_latent)
        torch.testing.assert_close(reverse_before.loc, restored_reverse.loc, rtol=0.0, atol=0.0)
        torch.testing.assert_close(destination_before.loc, restored_destination.loc, rtol=0.0, atol=0.0)

    def test_actor_and_critic_parameter_sets_are_disjoint(self) -> None:
        policy = make_policy(critic="value")
        actor_ids = {id(parameter) for parameter in policy.actor_parameters()}
        critic_ids = {id(parameter) for parameter in policy.critic_parameters()}
        self.assertTrue(actor_ids)
        self.assertTrue(critic_ids)
        self.assertTrue(actor_ids.isdisjoint(critic_ids))
        self.assertIn(id(policy.log_alpha_temp), actor_ids)
        self.assertIn(id(policy.log_alpha_kl), actor_ids)
        self.assertIn(id(policy.log_alpha_forward_kernel_kl), actor_ids)
        self.assertFalse(hasattr(policy, "log_alpha_momentum"))

        policy.set_critic_grad(False)
        self.assertTrue(all(not parameter.requires_grad for parameter in policy.critic_parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in policy.actor_parameters()))
        policy.set_critic_grad(True)

    def test_vp_wpo_fisher_proxy_matches_exact_coupled_inverse(self) -> None:
        observations = make_observations(batch_size=1)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            1,
            diffusion_steps=2,
            sde_formulation="paper_vp",
            vp_noise_scale=1.7,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        policy.configure_wpo_fisher_preconditioning(
            delta_epsilon=1.0e-12,
            variance_epsilon=1.0e-12,
            diagonal_epsilon=1.0e-12,
            correlation_epsilon=1.0e-7,
            relative_damping=0.0,
            determinant_epsilon=1.0e-12,
            max_preconditioner=1.0e12,
        )
        control = torch.tensor([[0.3]], requires_grad=True)
        delta = torch.tensor([[0.4]], requires_grad=True)
        latent = torch.tensor([[0.2]])
        proxy_control, proxy_delta = policy.diffusion._wpo_fisher_coordinate_proxy(
            control,
            delta,
            latent,
        )
        torch.testing.assert_close(proxy_control, control)
        torch.testing.assert_close(proxy_delta, delta)

        raw_gradient = torch.tensor([[[0.7], [-0.2]]])
        loss = (
            raw_gradient[:, 0] * proxy_control
            + raw_gradient[:, 1] * proxy_delta
        ).sum()
        actual_control_gradient, actual_delta_gradient = torch.autograd.grad(
            loss,
            (control, delta),
        )

        noise_variance = 1.7**2
        variance = noise_variance * delta.detach()
        c = 0.5 * latent + noise_variance * control.detach()
        expected_inverse = torch.stack(
            (
                torch.cat(
                    (
                        1.0 / variance + 2.0 * c.square() / noise_variance**2,
                        -2.0 * delta.detach() * c / noise_variance,
                    ),
                    dim=-1,
                ),
                torch.cat(
                    (
                        -2.0 * delta.detach() * c / noise_variance,
                        2.0 * delta.detach().square(),
                    ),
                    dim=-1,
                ),
            ),
            dim=-2,
        )
        expected_gradient = torch.matmul(
            expected_inverse,
            raw_gradient,
        )
        torch.testing.assert_close(
            actual_control_gradient,
            expected_gradient[:, 0],
            rtol=2.0e-5,
            atol=2.0e-6,
        )
        torch.testing.assert_close(
            actual_delta_gradient,
            expected_gradient[:, 1],
            rtol=2.0e-5,
            atol=2.0e-6,
        )

    def test_wpo_fisher_proxy_with_fixed_coefficient_uses_only_f_uu(self) -> None:
        observations = make_observations(batch_size=1)
        policy = DiffusionActorQ(
            observations,
            {"policy": ["policy"], "critic": ["critic"]},
            1,
            diffusion_steps=2,
            sde_formulation="paper_vp",
            vp_noise_scale=2.0,
            learn_vp_beta=False,
            actor_hidden_dims=(8,),
            critic_hidden_dims=(8,),
        )
        control = torch.tensor([[0.3]], requires_grad=True)
        delta = torch.tensor([[0.25]])
        latent = torch.tensor([[0.2]])
        proxy_control, proxy_delta = policy.diffusion._wpo_fisher_coordinate_proxy(
            control,
            delta,
            latent,
        )
        loss = (0.7 * proxy_control - 0.2 * proxy_delta).sum()
        actual_gradient = torch.autograd.grad(loss, control)[0]
        # F_uu = nu^2 delta = 4 * 0.25 = 1.
        torch.testing.assert_close(actual_gradient, torch.full_like(control, 0.7))


if __name__ == "__main__":
    unittest.main()
