from __future__ import annotations

import unittest
from typing import Any
from unittest.mock import patch

from rsl_rl.algorithms import (
    DAMDPREPPO,
    PPO,
    REPPO,
)
from rsl_rl.env import RewardBounds
from rsl_rl.modules import ActorCritic, ActorQ, DiffusionActorQ
from rsl_rl.runners.on_policy_runner import (
    build_run_semantics_metadata,
    resolve_bounded_shaped_reward_config,
)
from rsl_rl.utils import wandb_utils
from rsl_rl.utils.logger import Logger
from rsl_rl.utils.wandb_utils import WandbSummaryWriter


class FakeBackend:
    clip_actions = 1.0
    action_repeat = 1


class FakeMuJoCoPlaygroundEnv:
    def __init__(self) -> None:
        self.backend = FakeBackend()
        self.cfg = {"kind": "mujoco_playground"}
        self.max_episode_length = 1000

    def get_reward_bounds(self) -> RewardBounds:
        return RewardBounds(0.0, 1.0, "fake_dm_control_suite")


class RecordingConfigWriter:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def store_config(
        self,
        env_cfg: Any,
        train_cfg: dict[str, Any],
        run_semantics: dict[str, Any] | None = None,
    ) -> None:
        self.calls.append({
            "env_cfg": env_cfg,
            "train_cfg": train_cfg,
            "run_semantics": run_semantics,
        })


class RunSemanticsMetadataTest(unittest.TestCase):
    def test_automatic_shaped_reward_floor_uses_declared_lower_bound(self) -> None:
        resolved = resolve_bounded_shaped_reward_config(
            {
                "bounded_shaped_reward_floor": "auto",
                "soft_box_reward_budget": 1.0,
                "bounded_shaped_reward_smoothing": 0.05,
            },
            {"use_soft_box_action_barrier": True},
            FakeMuJoCoPlaygroundEnv(),
        )

        self.assertEqual(resolved["bounded_shaped_reward_floor"], -1.0)
        self.assertEqual(
            resolved["bounded_shaped_reward_floor_source"],
            "fake_dm_control_suite-minus-budget",
        )
        self.assertEqual(resolved["environment_reward_lower_bound"], 0.0)
        self.assertEqual(resolved["environment_reward_upper_bound"], 1.0)

    def test_ppo_actor_critic_reports_normal_policy_with_env_clip(self) -> None:
        env = FakeMuJoCoPlaygroundEnv()
        policy = ActorCritic.__new__(ActorCritic)
        alg = PPO.__new__(PPO)

        metadata = build_run_semantics_metadata(env, policy, alg)

        self.assertEqual(metadata["algorithm_class"], "PPO")
        self.assertEqual(metadata["policy_class"], "ActorCritic")
        self.assertEqual(metadata["policy_distribution_type"], "normal")
        self.assertEqual(metadata["policy_action_transform"], "none")
        self.assertIsNone(metadata["policy_action_bounds"])
        self.assertEqual(metadata["env_action_transform"], "clip")
        self.assertEqual(metadata["env_action_clip"], 1.0)
        self.assertEqual(metadata["effective_action_path"], "normal_sample_then_env_clip")
        self.assertEqual(metadata["entropy_domain"], "unbounded_normal")

    def test_actor_q_tanh_algorithms_report_bounded_tanh_entropy_domain(self) -> None:
        env = FakeMuJoCoPlaygroundEnv()
        policy = ActorQ.__new__(ActorQ)
        policy.distribution_type = "tanh"
        policy.action_lower_bound = -1.0
        policy.action_upper_bound = 1.0

        for alg_class in (REPPO,):
            with self.subTest(algorithm=alg_class.__name__):
                alg = alg_class.__new__(alg_class)
                alg.use_tanh_entropy = True

                metadata = build_run_semantics_metadata(env, policy, alg)

                self.assertEqual(metadata["algorithm_class"], alg_class.__name__)
                self.assertEqual(metadata["policy_class"], "ActorQ")
                self.assertEqual(metadata["policy_distribution_type"], "tanh")
                self.assertEqual(metadata["policy_action_transform"], "tanh_scaled")
                self.assertEqual(metadata["policy_action_bounds"], {"lower": -1.0, "upper": 1.0})
                self.assertEqual(metadata["effective_action_path"], "tanh_scaled_then_env_clip_guard")
                self.assertEqual(metadata["entropy_domain"], "bounded_tanh_mc")

    def test_diffusion_policy_reports_selected_final_action_transform(self) -> None:
        env = FakeMuJoCoPlaygroundEnv()
        expected = {
            "tanh_clip": (
                "diffusion_chain_then_tanh_clip",
                "diffusion_chain_then_tanh_clip_then_env_clip_guard",
            ),
            "erf": (
                "diffusion_chain_then_erf",
                "diffusion_chain_then_erf_then_env_clip_guard",
            ),
            "smooth_box": (
                "diffusion_chain_then_smooth_box",
                "diffusion_chain_then_smooth_box_then_env_clip_guard",
            ),
        }

        for transform, (policy_transform, effective_path) in expected.items():
            with self.subTest(transform=transform):
                policy = DiffusionActorQ.__new__(DiffusionActorQ)
                policy.final_action_transform = transform
                alg = DAMDPREPPO.__new__(DAMDPREPPO)
                alg.include_action_transform_jacobian = transform != "tanh_clip"
                alg.temperature_action_jacobian_estimator = "disabled"

                metadata = build_run_semantics_metadata(env, policy, alg)

                self.assertEqual(metadata["policy_distribution_type"], "diffusion")
                self.assertEqual(
                    metadata["policy_action_transform"],
                    policy_transform,
                )
                self.assertEqual(metadata["effective_action_path"], effective_path)
                self.assertEqual(
                    metadata["entropy_domain"],
                    "diffusion_path_entropy_lower_bound",
                )
                self.assertEqual(
                    metadata["temperature_entropy_domain"],
                    "latent_diffusion_path",
                )
                self.assertEqual(
                    metadata["include_action_transform_jacobian"],
                    transform != "tanh_clip",
                )
                self.assertEqual(
                    metadata["temperature_action_jacobian_estimator"],
                    "disabled",
                )

    def test_diffusion_policy_reports_transformed_temperature_estimator(self) -> None:
        env = FakeMuJoCoPlaygroundEnv()
        policy = DiffusionActorQ.__new__(DiffusionActorQ)
        policy.final_action_transform = "erf"
        alg = DAMDPREPPO.__new__(DAMDPREPPO)
        alg.include_action_transform_jacobian = True
        alg.temperature_action_jacobian_estimator = (
            "fresh_terminal_erf_gaussian"
        )

        metadata = build_run_semantics_metadata(env, policy, alg)

        self.assertEqual(
            metadata["temperature_entropy_domain"],
            "transformed_environment_action_lower_bound",
        )
        self.assertEqual(
            metadata["temperature_action_jacobian_estimator"],
            "fresh_terminal_erf_gaussian",
        )

    def test_timeout_metadata_reports_time_out_key_and_bootstrap(self) -> None:
        metadata = build_run_semantics_metadata(
            FakeMuJoCoPlaygroundEnv(),
            ActorCritic.__new__(ActorCritic),
            PPO.__new__(PPO),
        )

        self.assertEqual(metadata["timeout_key"], 'extras["time_outs"]')
        self.assertEqual(metadata["timeout_source"], 'mujoco_playground_info["truncation"]')
        self.assertTrue(metadata["timeout_bootstrap_enabled"])
        self.assertEqual(metadata["max_episode_length"], 1000)
        self.assertEqual(metadata["action_repeat"], 1)


class LoggerRunSemanticsTest(unittest.TestCase):
    def test_wandb_logger_store_config_receives_run_semantics(self) -> None:
        writer = RecordingConfigWriter()
        run_semantics = {"effective_action_path": "normal_sample_then_env_clip"}

        def prepare_writer(logger: Logger) -> None:
            logger.writer = writer

        cfg = {"logger": "wandb", "algorithm": {"rnd_cfg": None}}
        with (
            patch.object(Logger, "_prepare_logging_writer", prepare_writer),
            patch.object(Logger, "_store_code_state", lambda self: None),
        ):
            Logger(
                log_dir="logs/test",
                cfg=cfg,
                env_cfg={"kind": "mujoco_playground"},
                num_envs=1,
                is_distributed=False,
                gpu_world_size=1,
                gpu_global_rank=0,
                device="cpu",
                run_semantics=run_semantics,
            )

        self.assertEqual(len(writer.calls), 1)
        self.assertIs(writer.calls[0]["run_semantics"], run_semantics)


class WandbAtomicLoggingTest(unittest.TestCase):
    def test_resumed_budget_can_change_without_relaxing_algorithm_checks(self) -> None:
        stored = {}

        def update(values, allow_val_change=False):
            for key, value in values.items():
                if key in stored and stored[key] != value and not allow_val_change:
                    raise ValueError(key)
                stored[key] = value

        writer = WandbSummaryWriter.__new__(WandbSummaryWriter)
        config = {"policy": {"width": 512}, "algorithm": {"gamma": 0.8}, "max_iterations": 96}
        with patch.object(wandb_utils.wandb, "config") as wandb_config:
            wandb_config.update.side_effect = update
            writer.store_config({}, config, {"total_steps": 50_000_000})
            writer.store_config({}, {**config, "max_iterations": 95}, {"total_steps": 200_000_000})
            with self.assertRaisesRegex(ValueError, "alg_cfg"):
                writer.store_config({}, {**config, "algorithm": {"gamma": 0.9}})

    def test_cluster_study_metadata_groups_wandb_runs(self) -> None:
        with (
            patch.dict(
                "os.environ",
                {
                    "CLUSTER_RUN_STUDY_ID": "entropy-v2",
                    "CLUSTER_RUN_STUDY_RUN_ID": "candidate-hopper",
                    "CLUSTER_RUN_STUDY_VARIANT": "on_policy",
                },
                clear=False,
            ),
            patch.object(wandb_utils.SummaryWriter, "__init__", return_value=None),
            patch.object(wandb_utils.wandb, "init") as wandb_init,
            patch.object(wandb_utils.wandb, "config") as wandb_config,
            patch.object(wandb_utils.wandb, "define_metric"),
        ):
            WandbSummaryWriter(
                "logs/example",
                10,
                {
                    "wandb_project": "test",
                    "policy": {},
                    "algorithm": {},
                },
            )

        self.assertEqual(wandb_init.call_args.kwargs["group"], "entropy-v2")
        self.assertEqual(wandb_init.call_args.kwargs["job_type"], "on_policy")
        self.assertIn("study-run:candidate-hopper", wandb_init.call_args.kwargs["tags"])
        wandb_config.update.assert_any_call(
            {"log_dir": "logs/example"}, allow_val_change=True
        )
        wandb_config.update.assert_any_call({
            "cluster_run_study_id": "entropy-v2",
            "cluster_run_study_run_id": "candidate-hopper",
            "cluster_run_study_variant": "on_policy",
        })

    def test_cluster_study_metadata_shortens_long_wandb_tags(self) -> None:
        study_id = "da_mdp_reppo_chunk4_dime_mb128_kl_entropy_s1_110m_20260814"
        study_run_id = "da_reppo_chunk4_dime_mb128_kl016_entropy_m4_hopperhop_s1_110m"
        with (
            patch.dict(
                "os.environ",
                {
                    "CLUSTER_RUN_STUDY_ID": study_id,
                    "CLUSTER_RUN_STUDY_RUN_ID": study_run_id,
                    "CLUSTER_RUN_STUDY_VARIANT": "mb128_kl016_entropy_m4",
                },
                clear=False,
            ),
            patch.object(wandb_utils.SummaryWriter, "__init__", return_value=None),
            patch.object(wandb_utils.wandb, "init") as wandb_init,
            patch.object(wandb_utils.wandb, "config") as wandb_config,
            patch.object(wandb_utils.wandb, "define_metric"),
        ):
            WandbSummaryWriter(
                "logs/example",
                10,
                {
                    "wandb_project": "test",
                    "policy": {},
                    "algorithm": {},
                },
            )

        tags = wandb_init.call_args.kwargs["tags"]
        self.assertTrue(all(len(tag) <= 64 for tag in tags))
        self.assertEqual(tags[0], wandb_utils._study_tag("study", study_id))
        self.assertEqual(tags[1], wandb_utils._study_tag("study-run", study_run_id))
        self.assertNotEqual(
            tags[1],
            wandb_utils._study_tag("study-run", f"{study_run_id}-different"),
        )
        wandb_config.update.assert_any_call({
            "cluster_run_study_id": study_id,
            "cluster_run_study_run_id": study_run_id,
            "cluster_run_study_variant": "mb128_kl016_entropy_m4",
        })

    def test_metric_namespaces_use_environment_step_axes(self) -> None:
        with (
            patch.object(wandb_utils.SummaryWriter, "__init__", return_value=None),
            patch.object(wandb_utils.wandb, "init"),
            patch.object(wandb_utils.wandb, "config"),
            patch.object(wandb_utils.wandb, "define_metric") as define_metric,
        ):
            WandbSummaryWriter(
                "logs/example",
                10,
                {
                    "wandb_project": "test",
                    "policy": {},
                    "algorithm": {},
                },
            )

        definitions = {
            (
                call.args[0],
                call.kwargs.get("step_metric"),
                call.kwargs.get("step_sync"),
            )
            for call in define_metric.call_args_list
        }
        for namespace in (
            "Train/*",
            "Episode/*",
            "Loss/*",
            "Policy/*",
            "Perf/*",
            "RewardNorm/*",
            "Rnd/*",
            "Entropy/*",
            "Lagrange/*",
            "Critic/*",
            "PPO/*",
            "REPPO/*",
            "WPO/*",
            "DMERLMaxEntWPO/*",
        ):
            self.assertIn(
                (namespace, "Train/environment_steps", True),
                definitions,
            )
        for namespace in (
            "Evaluation/*",
            "Latent Diagnostics/*",
            "Latent Videos/*",
        ):
            self.assertIn(
                (namespace, "Evaluation/environment_steps", True),
                definitions,
            )

    def test_scalars_commit_as_one_row_without_explicit_wandb_step(self) -> None:
        writer = WandbSummaryWriter.__new__(WandbSummaryWriter)
        writer._wandb_pending = {}

        with (
            patch.object(wandb_utils.SummaryWriter, "add_scalar"),
            patch.object(wandb_utils.wandb, "run", object()),
            patch.object(wandb_utils.wandb, "log") as wandb_log,
        ):
            writer.add_scalar("Loss/value", 1.25, global_step=17)
            writer.add_scalar(
                "Train/environment_steps",
                4_980_736,
                global_step=17,
            )
            wandb_log.assert_not_called()

            writer.commit()

        wandb_log.assert_called_once_with({
            "Loss/value": 1.25,
            "Train/environment_steps": 4_980_736,
        })
        self.assertEqual(writer._wandb_pending, {})


if __name__ == "__main__":
    unittest.main()
