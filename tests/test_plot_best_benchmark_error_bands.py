from __future__ import annotations

import math
import numpy as np
import pathlib
import tempfile
import unittest

from examples.plot_best_benchmark_curves import (
    _mean_curve,
    mean_normalized_task_curve,
    metric_curve,
    momentum_hyperparameter_label,
    parse_args,
    plot_diagnostic_setting_curves,
    select_best_complete_reppo_baseline,
    setting_series_label,
)


class PlotBestBenchmarkErrorBandsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.curves = [
            (np.asarray([0.0, 1.0]), np.asarray([1.0, 3.0])),
            (np.asarray([0.0, 1.0]), np.asarray([3.0, 5.0])),
        ]

    def test_standard_deviation_band_uses_seed_sample_spread(self) -> None:
        grid, mean, lower, upper, seed_count = _mean_curve(self.curves, "std")

        self.assertEqual(seed_count, 2)
        np.testing.assert_allclose(mean, 2.0 + 2.0 * grid)
        np.testing.assert_allclose(mean - lower, math.sqrt(2.0))
        np.testing.assert_allclose(upper - mean, math.sqrt(2.0))

    def test_standard_error_band_scales_by_seed_count(self) -> None:
        _, mean, lower, upper, seed_count = _mean_curve(self.curves, "sem")

        self.assertEqual(seed_count, 2)
        np.testing.assert_allclose(mean - lower, 1.0)
        np.testing.assert_allclose(upper - mean, 1.0)

    def test_single_seed_has_no_band(self) -> None:
        x_values, rewards = self.curves[0]
        actual_x, mean, lower, upper, seed_count = _mean_curve(
            [(x_values, rewards)],
            "std",
        )

        self.assertEqual(seed_count, 1)
        np.testing.assert_array_equal(actual_x, x_values)
        np.testing.assert_array_equal(lower, mean)
        np.testing.assert_array_equal(upper, mean)

    def test_cli_defaults_to_standard_deviation_and_allows_sem(self) -> None:
        self.assertEqual(parse_args([]).error_band, "std")
        self.assertEqual(parse_args(["--error-band", "sem"]).error_band, "sem")

    def test_cli_accepts_multiple_additional_result_roots(self) -> None:
        args = parse_args(["--additional-root", "old-runs", "--additional-root", "other-runs"])

        self.assertEqual(
            args.additional_root,
            [pathlib.Path("old-runs"), pathlib.Path("other-runs")],
        )

    def test_metric_curve_filters_nonfinite_values_and_smooths(self) -> None:
        x_values, values = metric_curve(
            {
                "metrics": [
                    {"environment_steps": 1, "Entropy/gap": 1.0},
                    {"environment_steps": 2, "Entropy/gap": float("nan")},
                    {"environment_steps": 3, "Entropy/gap": 3.0},
                ]
            },
            "Entropy/gap",
            smooth_window=2,
        )

        np.testing.assert_array_equal(x_values, [1.0, 3.0])
        np.testing.assert_array_equal(values, [1.0, 2.0])

    def test_diagnostic_plot_writes_temperature_curve(self) -> None:
        setting_id = "logdual_shared_cos2_a2e4"
        record = {
            "campaign": "test",
            "run_id": "diagnostic_run",
            "setting_id": setting_id,
            "algorithm": "da_mdp_ppo",
            "task_id": "PendulumSwingup",
            "seed": 1,
            "status": {"state": "running"},
            "summary": {"environment_steps": 2},
            "metrics": [
                {
                    "environment_steps": 1,
                    "train_mean_reward": 0.0,
                    "Lagrange/temperature": 2.0e-4,
                },
                {
                    "environment_steps": 2,
                    "train_mean_reward": 1.0,
                    "Lagrange/temperature": 1.0e-4,
                },
            ],
        }
        with tempfile.TemporaryDirectory() as temporary_directory:
            output = pathlib.Path(temporary_directory) / "temperature.png"
            metadata = plot_diagnostic_setting_curves(
                [record],
                [("da_mdp_ppo", setting_id)],
                output,
                metric="Lagrange/temperature",
                ylabel="Learned temperature",
                tasks=("PendulumSwingup",),
                smooth_window=1,
                error_band="none",
                log_y=True,
            )

            self.assertTrue(output.is_file())
            self.assertEqual(metadata[0]["metric"], "Lagrange/temperature")

    def test_da_mdp_ppo_setting_label_summarizes_experiment(self) -> None:
        label = setting_series_label(
            "da_mdp_ppo",
            "logdual_separateentropy_shared_cos2_envtime_a2e5",
            {
                "learning_rate": 4.0e-4,
                "entropy_actor_loss_mode": "importance_sampled_active",
                "normalize_advantage_per_mini_batch": True,
                "num_learning_epochs": 8,
                "num_mini_batches": 64,
                "temperature_lr": 6.0e-4,
                "update_entropy_lagrangian": True,
            },
            {
                "action_chunk_size": 4,
                "dt_schedule": "dime_cosine",
                "friction": 1.0,
                "init_alpha_temp": 2.0e-5,
                "learn_dt": False,
                "learn_eta": False,
                "learn_friction": True,
                "prior_std": 2.5,
                "use_shared_transition_coefficient": True,
            },
        )

        self.assertIn("DA-MDP: PPO", label)
        self.assertIn("released cosine", label)
        self.assertIn("C=4", label)
        self.assertIn("shared", label)
        self.assertIn("2.5", label)
        self.assertIn("learned", label)
        self.assertIn("fixed", label)
        self.assertIn("log dual", label)
        self.assertIn("separate entropy", label)
        self.assertIn("IS path loss + active mask", label)
        self.assertIn("normalized advantages", label)
        self.assertIn("8 epochs", label)
        self.assertIn("64 minibatches", label)
        self.assertIn("policy LR=4e-4", label)
        self.assertIn("dual LR=6e-4", label)

    def test_da_mdp_ppo_setting_label_distinguishes_schedule_and_parameterization(self) -> None:
        common_algorithm = {
            "learning_rate": 3.0e-4,
            "temperature_lr": 3.0e-4,
            "update_entropy_lagrangian": True,
            "target_entropy": None,
            "target_entropy_prior_std": 3.0,
        }
        common_policy = {
            "action_chunk_size": 4,
            "friction": 0.8,
            "init_alpha_temp": 0.01,
            "prior_std": 2.2,
            "use_shared_transition_coefficient": True,
        }
        learned_eta = setting_series_label(
            "da_mdp_ppo",
            "cosine_squared_f08_eta",
            common_algorithm,
            {
                **common_policy,
                "dt_schedule": "cosine_squared",
                "learn_eta": True,
            },
        )
        fixed_eta = setting_series_label(
            "da_mdp_ppo",
            "cosine_squared_f08_fixed_eta",
            common_algorithm,
            {
                **common_policy,
                "dt_schedule": "cosine_squared",
                "learn_eta": False,
                "learn_dt": False,
            },
        )

        self.assertIn("cos", learned_eta)
        self.assertIn("learned", learned_eta)
        self.assertIn("target $\\sigma_0$=3", learned_eta)
        self.assertIn("fixed", fixed_eta)
        self.assertNotEqual(learned_eta, fixed_eta)

    def test_select_best_complete_non_momentum_reppo_baseline(self) -> None:
        def record(
            setting: str,
            task: str,
            score: float,
            *,
            class_name: str = "REPPO",
        ) -> dict[str, object]:
            return {
                "campaign": "test",
                "run_id": f"{setting}_{task}",
                "setting_id": setting,
                "variant_number": 0,
                "parent_setting_id": None,
                "changed_factor": {},
                "algorithm": "reppo",
                "task_id": task,
                "seed": 1,
                "algorithm_config": {"class_name": class_name},
                "deterministic": {"mean_normalized_return": score},
                "stochastic": {},
                "untrained": {},
                "summary": {"environment_steps": 100},
                "failure": {},
                "status": {"state": "completed"},
                "runtime": {},
                "metrics": [
                    {
                        "environment_steps": 100,
                        "train_mean_reward": score,
                    }
                ],
            }

        records = [
            record("weaker", "HopperHop", 0.2),
            record("weaker", "HumanoidRun", 0.3),
            record("best", "HopperHop", 0.5),
            record("best", "HumanoidRun", 0.6),
            record("incomplete", "HopperHop", 0.9),
            record(
                "momentum",
                "HopperHop",
                1.0,
                class_name="MomentumREPPO",
            ),
            record(
                "momentum",
                "HumanoidRun",
                1.0,
                class_name="MomentumREPPO",
            ),
        ]

        setting, details = select_best_complete_reppo_baseline(
            records,
            ("HopperHop", "HumanoidRun"),
        )

        self.assertEqual(setting, "best")
        self.assertEqual(details["setting_id"], "best")

    def test_mean_task_curve_uses_equal_per_step_task_weights(self) -> None:
        def record(
            task: str,
            rewards: tuple[float, float],
            lengths: tuple[float, float],
        ) -> dict[str, object]:
            return {
                "task_id": task,
                "metrics": [
                    {
                        "environment_steps": step,
                        "train_mean_reward": reward,
                        "train_mean_episode_length": length,
                    }
                    for step, reward, length in zip(
                        (1_000_000, 2_000_000),
                        rewards,
                        lengths,
                        strict=True,
                    )
                ],
            }

        aggregate = mean_normalized_task_curve(
            [
                record("TaskA", (10.0, 20.0), (10.0, 10.0)),
                record("TaskB", (6.0, 12.0), (3.0, 4.0)),
            ],
            ("TaskA", "TaskB"),
        )

        self.assertIsNotNone(aggregate)
        x_values, rewards = aggregate
        self.assertEqual(x_values.size, 240)
        np.testing.assert_allclose(x_values[[0, -1]], [1_000_000, 2_000_000])
        np.testing.assert_allclose(rewards, x_values / 1_000_000.0 + 0.5)
        self.assertIsNone(
            mean_normalized_task_curve(
                [record("TaskA", (10.0, 20.0), (10.0, 10.0))],
                ("TaskA", "TaskB"),
            )
        )

    def test_momentum_label_includes_searched_hyperparameters(self) -> None:
        base = {
            "algorithm": "reppo",
            "setting_id": "optuna_trial_0004",
            "algorithm_config": {
                "class_name": "MomentumREPPO",
                "momentum_step_fraction": 0.05,
                "init_alpha_momentum": 1.0e-4,
                "momentum_reference_mode": "previous",
            },
        }
        self.assertEqual(
            momentum_hyperparameter_label(base),
            "optuna_trial_0004 | beta=0.05, alpha_m0=0.0001, ref=previous",
        )

        ema = {
            **base,
            "algorithm_config": {
                **base["algorithm_config"],
                "momentum_reference_mode": "ema",
                "momentum_ema_beta": 2.0 ** (-1.0 / 10.0),
            },
        }
        self.assertIn("ref=ema(h=10, rho=0.933)", momentum_hyperparameter_label(ema))


if __name__ == "__main__":
    unittest.main()
