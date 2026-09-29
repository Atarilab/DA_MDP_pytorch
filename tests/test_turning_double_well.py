from __future__ import annotations

import math
import numpy as np
import torch
import unittest
from pathlib import Path
from tensordict import TensorDict

import yaml

from rsl_rl.env.turning_double_well import (
    TurningDoubleWellVecEnv,
    turning_double_well_reward,
)
from rsl_rl.env.turning_double_well_evaluation import (
    evaluate_multimodal_policy,
    evaluate_paper_compatible_policy,
    evaluate_returns_by_starting_heading,
)
from rsl_rl.modules import DiffusionActorCritic
from tools.evaluate_turning_double_well import resolve_diffusion_sampler


class TurningDoubleWellEnvironmentTest(unittest.TestCase):
    def test_reward_matches_independent_jax_source_formula_oracle(self) -> None:
        actions = torch.linspace(-1.5, 1.5, 601)
        bounded = actions.clamp(-1.0, 1.0)
        # Independent transcription of DMERL's angle-domain implementation:
        # delta=clip(a)*90 degrees, u=(delta/90)^2, peak_u=(45/90)^2.
        turn_degrees = bounded * 90.0
        u = (turn_degrees / 90.0).square()
        peak_u = (45.0 / 90.0) ** 2
        left_s = (u / peak_u).clamp(0.0, 1.0)
        right_t = ((u - peak_u) / (1.0 - peak_u)).clamp(0.0, 1.0)
        source_formula = torch.where(
            u <= peak_u,
            0.85 + 0.15 * (1.0 - (1.0 - left_s).square()),
            1.0 - right_t.square(),
        )

        torch.testing.assert_close(turning_double_well_reward(actions), source_formula)
        # DMERL accepts the closed interval well_height in [0, 1].
        torch.testing.assert_close(
            turning_double_well_reward(torch.tensor([0.0, -0.5, 0.5]), well_height=1.0),
            torch.ones(3),
        )

    def test_reward_has_exact_symmetric_wells_at_plus_minus_point_five(self) -> None:
        actions = torch.tensor([-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0])

        rewards = turning_double_well_reward(actions)

        expected = torch.tensor([0.0, 1.0, 0.915625, 0.85, 0.915625, 1.0, 0.0])
        torch.testing.assert_close(rewards, expected, rtol=0.0, atol=1.0e-6)
        torch.testing.assert_close(rewards, rewards.flip(0), rtol=0.0, atol=0.0)

    def test_transition_snaps_to_neighboring_heading_by_action_sign(self) -> None:
        env = TurningDoubleWellVecEnv(
            {
                "num_envs": 4,
                "max_episode_length": 2,
                "reset_mode": "balanced",
                "action_transform": "bounded",
            },
            seed=3,
            device="cpu",
        )
        env.reset_to_heading_indices([0, 0, 7, 4])

        observations, _, dones, _ = env.step(torch.tensor([[-0.2], [0.0], [0.9], [-3.0]]))

        self.assertEqual(env.heading_index.tolist(), [7, 1, 0, 3])
        self.assertFalse(torch.any(dones))
        expected = env.observations_from_heading_indices([7, 1, 0, 3])["policy"]
        torch.testing.assert_close(observations["policy"], expected)

    def test_timeout_exposes_terminal_heading_before_balanced_auto_reset(self) -> None:
        env = TurningDoubleWellVecEnv(
            {
                "num_envs": 4,
                "max_episode_length": 2,
                "reset_mode": "balanced",
            },
            seed=3,
            device="cpu",
        )
        env.reset_to_heading_indices([0, 0, 7, 4])
        env.step(torch.tensor([[-0.2], [0.0], [0.9], [-0.1]]))

        observations, _, dones, extras = env.step(torch.ones(4, 1))

        self.assertTrue(torch.all(dones))
        self.assertTrue(torch.all(extras["time_outs"]))
        expected_terminal = env.observations_from_heading_indices([0, 2, 1, 4])["policy"]
        torch.testing.assert_close(extras["terminal_observations"]["policy"], expected_terminal)
        self.assertEqual(extras["transition_heading_indices"].tolist(), [0, 2, 1, 4])
        self.assertEqual(tuple(extras["terminal_positions"].shape), (4, 2))
        self.assertGreater(float(extras["terminal_positions"].abs().sum().item()), 0.0)
        self.assertEqual(env.episode_length_buf.tolist(), [0, 0, 0, 0])
        self.assertEqual(env.heading_index.tolist(), [0, 1, 2, 3])
        torch.testing.assert_close(env.position, torch.zeros_like(env.position))
        torch.testing.assert_close(
            observations["policy"],
            env.observations_from_heading_indices([0, 1, 2, 3])["policy"],
        )

    def test_action_execution_convention_is_explicit(self) -> None:
        env = TurningDoubleWellVecEnv(
            {"num_envs": 3, "action_transform": "tanh"},
            device="cpu",
        )
        raw_actions = torch.tensor([[0.0], [math.atanh(0.5)], [20.0]])

        executed = env.transform_actions(raw_actions)

        torch.testing.assert_close(
            executed,
            torch.tensor([[0.0], [0.5], [1.0]]),
            rtol=0.0,
            atol=1.0e-6,
        )
        env.set_action_transform("bounded")
        torch.testing.assert_close(
            env.transform_actions(torch.tensor([[-2.0], [0.25], [2.0]])),
            torch.tensor([[-1.0], [0.25], [1.0]]),
        )

    def test_heading_observation_transition_and_position_match_source_formula(self) -> None:
        env = TurningDoubleWellVecEnv(
            {
                "num_envs": 16,
                "max_episode_length": 3,
                "step_size": 1.25,
                "action_transform": "bounded",
            },
            seed=7,
            device="cpu",
        )
        initial_headings = torch.arange(8).repeat(2)
        env.reset_to_heading_indices(initial_headings)
        actions = torch.cat((-torch.full((8, 1), 0.25), torch.full((8, 1), 0.25)))

        observations, _, _, extras = env.step(actions)

        deltas = torch.cat((-torch.ones(8, dtype=torch.long), torch.ones(8, dtype=torch.long)))
        expected_headings = torch.remainder(initial_headings + deltas, 8)
        angles = expected_headings.to(torch.float32) * (2.0 * math.pi / 8.0)
        expected_directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
        expected_positions = 1.25 * expected_directions
        self.assertEqual(env.heading_index.tolist(), expected_headings.tolist())
        torch.testing.assert_close(observations["policy"], expected_directions, atol=1.0e-6, rtol=0.0)
        torch.testing.assert_close(env.position, expected_positions, atol=1.0e-6, rtol=0.0)
        torch.testing.assert_close(extras["transition_positions"], expected_positions, atol=1.0e-6, rtol=0.0)

        env.reset_to_heading_indices(torch.arange(8).repeat(2))
        torch.testing.assert_close(env.position, torch.zeros_like(env.position))


class TurningDoubleWellEvaluationTest(unittest.TestCase):
    @staticmethod
    def _sampler_policy(formulation: str) -> DiffusionActorCritic:
        policy = DiffusionActorCritic.__new__(DiffusionActorCritic)
        object.__setattr__(policy, "sde_formulation", formulation)
        return policy

    @staticmethod
    def _sampler_algorithm(
        class_name: str,
        *,
        fixed_temperature: float,
        use_policy_temperature: bool,
    ) -> object:
        algorithm = type(class_name, (), {})()
        algorithm.fixed_temperature = fixed_temperature
        algorithm.use_policy_temperature = use_policy_temperature
        return algorithm

    def test_source_figure_diffusion_sampler_resolution_matrix(self) -> None:
        source_policy = self._sampler_policy("dmerl_langevin")
        cases = [
            ("DAMDPPPO", 0.05, False, "sde"),
            ("DAMDPPPO", 0.0, False, "ode"),
            ("DAMDPPPO", 0.0, True, "sde"),
            ("DAMDPREPPO", 0.0, False, "sde"),
            ("DAMDPWPO", 0.0, False, "sde"),
        ]
        for class_name, temperature, learned, expected in cases:
            with self.subTest(
                class_name=class_name,
                temperature=temperature,
                learned=learned,
            ):
                algorithm = self._sampler_algorithm(
                    class_name,
                    fixed_temperature=temperature,
                    use_policy_temperature=learned,
                )
                self.assertEqual(
                    resolve_diffusion_sampler(source_policy, algorithm, "auto"),
                    expected,
                )

        paper_policy = self._sampler_policy("paper_vp")
        zero_temperature_ppo = self._sampler_algorithm(
            "DAMDPPPO",
            fixed_temperature=0.0,
            use_policy_temperature=False,
        )
        self.assertEqual(
            resolve_diffusion_sampler(
                paper_policy,
                zero_temperature_ppo,
                "auto",
            ),
            "sde",
        )

    def test_explicit_diffusion_sampler_override_and_non_diffusion_guards(
        self,
    ) -> None:
        policy = self._sampler_policy("dmerl_langevin")
        nonzero_ppo = self._sampler_algorithm(
            "DAMDPPPO",
            fixed_temperature=0.05,
            use_policy_temperature=False,
        )
        self.assertEqual(
            resolve_diffusion_sampler(policy, nonzero_ppo, "ode"),
            "ode",
        )
        self.assertEqual(
            resolve_diffusion_sampler(policy, nonzero_ppo, "sde"),
            "sde",
        )
        self.assertEqual(
            resolve_diffusion_sampler(object(), object(), "auto"),
            "not_applicable",
        )
        with self.assertRaisesRegex(ValueError, "only to a DiffusionPolicy"):
            resolve_diffusion_sampler(object(), object(), "ode")

    def test_paper_report_uses_raw_5000_sample_60_bin_protocol_without_pass_rule(self) -> None:
        env = TurningDoubleWellVecEnv(
            {"num_envs": 100, "max_episode_length": 4, "action_transform": "bounded"},
            seed=4,
            device="cpu",
        )

        def symmetric_well_sampler(observations: TensorDict) -> torch.Tensor:
            batch_size = observations.batch_size[0]
            signs = torch.where(
                torch.arange(batch_size) % 2 == 0,
                -torch.ones(batch_size),
                torch.ones(batch_size),
            )
            return (0.5 * signs).unsqueeze(-1)

        report = evaluate_paper_compatible_policy(
            symmetric_well_sampler,
            env,
            sampling_batch_size=100,
            seed=13,
        )

        self.assertEqual(report["evaluation_profile"], "paper_compatible_histograms")
        self.assertEqual(report["samples_per_heading"], 5000)
        self.assertEqual(report["histogram_bins"], 60)
        self.assertIsNone(report["automated_acceptance_threshold"])
        self.assertNotIn("multimodal_benchmark_pass", report)
        self.assertNotIn("acceptance_thresholds", report)
        self.assertEqual(len(report["per_heading"]), 8)
        for state_report in report["per_heading"]:
            histogram = state_report["action_histogram"]
            self.assertEqual(histogram["num_samples"], 5000)
            self.assertEqual(histogram["num_bins"], 60)
            self.assertEqual(len(histogram["bin_edges"]), 61)
            self.assertEqual(sum(histogram["counts"]), 5000)
            bin_width = histogram["bin_edges"][1] - histogram["bin_edges"][0]
            self.assertAlmostEqual(float(np.sum(histogram["density"])) * bin_width, 1.0)

    def test_behavior_report_exposes_visitation_and_spatial_summaries(self) -> None:
        env = TurningDoubleWellVecEnv(
            {
                "num_envs": 8,
                "max_episode_length": 2,
                "step_size": 1.0,
                "action_transform": "bounded",
            },
            seed=2,
            device="cpu",
        )

        def positive_well_sampler(observations: TensorDict) -> torch.Tensor:
            return torch.full((observations.batch_size[0], 1), 0.5)

        report = evaluate_returns_by_starting_heading(
            positive_well_sampler,
            env,
            episodes_per_heading=1,
        )

        visitation = report["state_visitation"]
        self.assertTrue(visitation["includes_initial_state"])
        self.assertEqual(visitation["num_recorded_states"], 3 * 8)
        self.assertEqual(visitation["counts"], [3] * 8)
        self.assertAlmostEqual(sum(visitation["fractions"]), 1.0)
        spatial = report["spatial_trajectory"]
        self.assertTrue(spatial["includes_initial_position"])
        self.assertEqual(spatial["num_trajectories"], 8)
        self.assertAlmostEqual(spatial["mean_path_length"], 2.0, places=6)
        self.assertEqual(len(spatial["per_starting_heading"]), 8)

    def test_evaluator_requires_both_modes_in_every_heading_state(self) -> None:
        episodes_per_heading = 2
        env = TurningDoubleWellVecEnv(
            {
                "num_envs": 8 * episodes_per_heading,
                "max_episode_length": 100,
                "action_transform": "bounded",
            },
            seed=5,
            device="cpu",
        )

        def symmetric_well_sampler(observations: TensorDict) -> torch.Tensor:
            batch_size = observations.batch_size[0]
            signs = torch.where(
                torch.arange(batch_size) % 2 == 0,
                -torch.ones(batch_size),
                torch.ones(batch_size),
            )
            return (0.5 * signs).unsqueeze(-1)

        report = evaluate_multimodal_policy(
            symmetric_well_sampler,
            env,
            samples_per_heading=1024,
            episodes_per_heading=episodes_per_heading,
            sampling_batch_size=128,
            seed=11,
            num_bins=401,
        )

        self.assertEqual(report["states_with_exact_two_mode_coverage"], 8)
        self.assertEqual(report["evaluation_profile"], "extended_automated_diagnostic")
        self.assertIn("not specified by the paper", report["criteria_provenance"])
        self.assertTrue(report["all_states_exact_two_mode_coverage"])
        self.assertTrue(report["multimodal_benchmark_pass"])
        self.assertAlmostEqual(report["minimum_observed_sign_mass"], 0.5)
        self.assertAlmostEqual(
            report["maximum_observed_mirrored_histogram_total_variation"],
            0.0,
        )
        self.assertAlmostEqual(report["returns"]["mean_episode_return"], 100.0)
        self.assertIn("state_visitation", report["returns"])
        self.assertIn("spatial_trajectory", report["returns"])
        self.assertTrue(all(record["exact_two_mode_coverage"] for record in report["per_heading"]))


class TurningDoubleWellProtocolTest(unittest.TestCase):
    def test_source_faithful_training_presets_match_executable_dmerl_budgets(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        expected = {
            "turning_double_well_da_mdp_ppo_dmerl.yaml": {
                "steps": 64,
                "iterations": 153,
                "algorithm": "DAMDPPPO",
                "entropy_target": None,
                "temperature": 0.05,
                "clip": 1.0,
                "final_action_transform": "tanh_clip",
                "normalization_epsilon": 1.0e-8,
                "critic_latent_normalization": True,
                "critic_auxiliary_heads": True,
                "critic_auxiliary_loss_coef": 0.35,
            },
            "turning_double_well_da_mdp_ppo_zero_dmerl.yaml": {
                "steps": 64,
                "iterations": 153,
                "algorithm": "DAMDPPPO",
                "entropy_target": None,
                "temperature": 0.0,
                "clip": 1.0,
                "final_action_transform": "tanh_clip",
                "normalization_epsilon": 1.0e-8,
                "critic_latent_normalization": True,
                "critic_auxiliary_heads": True,
                "critic_auxiliary_loss_coef": 0.35,
            },
            "turning_double_well_da_mdp_reppo_dmerl.yaml": {
                "steps": 64,
                "iterations": 153,
                "algorithm": "DAMDPREPPO",
                "entropy_target": None,
                "clip": 0.999,
                "final_action_transform": "tanh_clip",
                "normalization_epsilon": 1.0e-2,
                "critic_latent_normalization": False,
                "critic_auxiliary_heads": True,
                "critic_auxiliary_loss_coef": 0.25,
            },
            "turning_double_well_da_mdp_wpo_dmerl.yaml": {
                "steps": 128,
                "iterations": 76,
                "algorithm": "DAMDPWPO",
                "entropy_target": None,
                "entropy_target_factor": -8.0,
                "clip": 0.999,
                "final_action_transform": "tanh_clip",
                "normalization_epsilon": 1.0e-2,
                "critic_latent_normalization": False,
                "critic_auxiliary_heads": True,
                "critic_auxiliary_loss_coef": 0.05,
            },
        }

        for filename, values in expected.items():
            path = repo_root / "config" / "benchmark" / filename
            with self.subTest(filename=filename), path.open(encoding="utf-8") as stream:
                runner = yaml.safe_load(stream)["runner"]

            self.assertFalse(runner["init_at_random_ep_len"])
            self.assertEqual(runner["env"]["num_envs"], 1024)
            self.assertEqual(runner["num_steps_per_env"], values["steps"])
            self.assertEqual(runner["max_iterations"], values["iterations"])
            self.assertEqual(
                runner["num_steps_per_env"] * runner["env"]["num_envs"] * runner["max_iterations"],
                10_027_008 if values["iterations"] == 153 else 9_961_472,
            )
            self.assertEqual(runner["policy"]["diffusion_steps"], 8)
            self.assertTrue(runner["policy"]["dmerl_architecture"])
            self.assertTrue(runner["policy"]["dmerl_duplicate_raw_latent"])
            self.assertEqual(
                runner["policy"]["sde_formulation"],
                "dmerl_langevin",
            )
            self.assertEqual(runner["policy"]["final_action_clip"], values["clip"])
            self.assertEqual(
                runner["policy"]["final_action_transform"],
                values["final_action_transform"],
            )
            self.assertEqual(
                runner["policy"]["normalization_epsilon"],
                values["normalization_epsilon"],
            )
            self.assertIs(
                runner["policy"]["critic_latent_normalization"],
                values["critic_latent_normalization"],
            )
            self.assertIs(
                runner["policy"]["critic_auxiliary_heads"],
                values["critic_auxiliary_heads"],
            )
            self.assertEqual(runner["algorithm"]["class_name"], values["algorithm"])
            self.assertEqual(runner["algorithm"]["num_mini_batches"], 64)
            self.assertEqual(runner["algorithm"]["num_learning_epochs"], 8)
            self.assertEqual(
                runner["algorithm"]["critic_auxiliary_loss_coef"],
                values["critic_auxiliary_loss_coef"],
            )
            self.assertEqual(
                runner["algorithm"]["target_entropy"],
                values["entropy_target"],
            )
            self.assertEqual(
                runner["algorithm"].get("target_entropy_factor"),
                values.get("entropy_target_factor"),
            )
            if "temperature" in values:
                self.assertEqual(
                    runner["algorithm"]["temperature"],
                    values["temperature"],
                )
            self.assertEqual(runner["algorithm"]["discount_mode"], "environment_time")
            self.assertFalse(runner["algorithm"]["normalize_rewards"])

    def test_protocol_records_dmerl_zero_action_and_strict_budget_override(self) -> None:
        path = Path(__file__).resolve().parents[1] / "config" / "benchmark" / "turning_double_well_protocol.yaml"
        with path.open(encoding="utf-8") as stream:
            protocol = yaml.safe_load(stream)

        self.assertEqual(
            protocol["environment"]["zero_action_transition"],
            "plus_45_degrees",
        )
        self.assertEqual(
            protocol["strict_at_most_10m_overrides"]["DA-MDP:PPO"]["max_iterations"],
            152,
        )
        self.assertEqual(
            protocol["paper_compatible_evaluation"]["samples_per_heading"],
            5000,
        )
        self.assertEqual(protocol["paper_compatible_evaluation"]["histogram_bins"], 60)
        self.assertEqual(
            protocol["paper_compatible_evaluation"]["sampler"],
            {
                "DA-MDP:PPO (temperature 0.05)": "sde",
                "DA-MDP:PPO (temperature 0)": "ode",
                "DA:RePPO": "sde",
                "DA-MDP:WPO": "sde",
            },
        )


if __name__ == "__main__":
    unittest.main()
