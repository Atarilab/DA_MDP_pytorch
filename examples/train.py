#!/usr/bin/env python3
# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

# ruff: file-ignore[module-import-not-at-top-of-file]
import argparse
import pathlib
import sys

# Allow running this script from source without installing the package.
REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.benchmark_utils import (
    DEFAULT_WANDB_PROJECT,
    RunArtifacts,
    StopSignal,
    classify_failure,
    parse_step_list,
    resolve_training_horizon,
    runtime_metadata,
    seed_everything,
)
from examples.periodic_evaluation import PeriodicEvaluator, compose_progress_callbacks
from examples.training_utils import (
    DEFAULT_CONFIGS_BY_ENV_AND_ALGO,
    apply_named_benchmark_defaults,
    apply_no_log_checkpoint_dir,
    build_env,
    load_train_cfg,
    resolve_default_config,
    resolve_log_dir,
    update_run_metadata,
)
from rsl_rl.env import resolve_action_chunk_size
from rsl_rl.runners import OnPolicyRunner


def parse_args(
    argv: list[str] | None = None,
    default_config: pathlib.Path | None = None,
    default_env: str | None = None,
    default_device: str = "cpu",
    default_log_dir: str = "auto",
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train DA-MDP algorithms and PPO/REPPO/DMERL baselines on built-in "
            "or custom VecEnv environments."
        )
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=default_config,
        help="Path to yaml training config. If omitted, a default config is selected from --env and --algo.",
    )
    parser.add_argument(
        "--algo",
        type=str,
        default="da_mdp_ppo",
        choices=[
            "ppo",
            "reppo",
            "dmerl_maxent_wpo",
            "da_mdp_ppo",
            "da_mdp_reppo",
            "da_mdp_wpo",
        ],
        help="Algorithm used when selecting a default config.",
    )
    parser.add_argument(
        "--env",
        type=str,
        default=default_env,
        choices=sorted(DEFAULT_CONFIGS_BY_ENV_AND_ALGO.keys()),
        help="Named example environment used for default config selection. Defaults to pointmass if no config is set.",
    )
    parser.add_argument(
        "--env-backend",
        type=str,
        default="auto",
        choices=[
            "auto",
            "pointmass",
            "turning_double_well",
            "mujoco_playground",
            "mjlab",
            "maniskill3",
            "isaaclab",
            "gymnasium",
            "factory",
        ],
        help="Environment backend. 'auto' uses runner.env.kind, env id, or --env-factory.",
    )
    parser.add_argument(
        "--env-id",
        type=str,
        default=None,
        help="Gymnasium environment id. Overrides runner.env.id for gymnasium backends.",
    )
    parser.add_argument(
        "--env-factory",
        type=str,
        default=None,
        help="Custom VecEnv factory in module:function form.",
    )
    parser.add_argument("--device", type=str, default=default_device, help="Torch device, e.g. cpu or cuda:0.")
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Optional override for runner.env.num_envs from the config.",
    )
    parser.add_argument(
        "--num-steps-per-env",
        type=int,
        default=None,
        help="Optional override for runner.num_steps_per_env from the config.",
    )
    parser.add_argument(
        "--num-mini-batches",
        type=int,
        default=None,
        help="Optional override for runner.algorithm.num_mini_batches from the config.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Optional override for runner.algorithm.learning_rate from the config.",
    )
    parser.add_argument(
        "--temperature-lr",
        type=float,
        default=None,
        help="Optional override for runner.algorithm.temperature_lr from the config.",
    )
    parser.add_argument(
        "--lagrangian-lr",
        type=float,
        default=None,
        help="Optional override for runner.algorithm.lagrangian_lr from the config.",
    )
    parser.add_argument(
        "--kl-bound",
        type=float,
        default=None,
        help="Optional override for runner.algorithm.kl_bound from the config.",
    )
    parser.add_argument(
        "--prior-std",
        type=float,
        default=None,
        help="Optional override for runner.policy.prior_std from the config.",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=None,
        help=(
            "Optional iteration limit. When an environment-step budget is set, "
            "this is an explicit additional cap."
        ),
    )
    parser.add_argument(
        "--max-env-steps",
        type=int,
        default=None,
        help=(
            "Override runner.max_env_steps and stop after the largest number "
            "of complete rollout steps not exceeding this value."
        ),
    )
    parser.add_argument(
        "--resume-from",
        type=pathlib.Path,
        default=None,
        help="Resume policy and optimizer state from this checkpoint.",
    )
    parser.add_argument(
        "--environment-step-offset",
        type=int,
        default=0,
        help="Environment interactions completed by earlier stages of this run.",
    )
    parser.add_argument(
        "--total-environment-step-target",
        type=int,
        default=None,
        help="Total interaction target across all resumed stages, used for logging and checkpoints.",
    )
    parser.add_argument("--task-id", type=str, default=None, help="Override runner.env.task_id.")
    parser.add_argument("--seed", type=int, default=None, help="Override runner.seed.")
    parser.add_argument("--run-id", type=str, default=None, help="Stable run identifier used in logs and artifacts.")
    parser.add_argument(
        "--setting-id",
        type=str,
        default=None,
        help="Environment-independent hyperparameter setting identifier for benchmark aggregation.",
    )
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=None,
        help=f"Override the W&B project (benchmark default: {DEFAULT_WANDB_PROJECT}).",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help="Canonical benchmark artifact directory; also becomes the checkpoint/log directory.",
    )
    parser.add_argument(
        "--checkpoint-env-steps",
        type=str,
        default=None,
        help="Comma-separated environment-step milestones for additional checkpoints.",
    )
    parser.add_argument(
        "--evaluation-interval-percent",
        type=float,
        default=None,
        help=(
            "Run a fixed-seed evaluation whenever this percentage of training "
            "iterations completes. The benchmark launcher uses 10 percent."
        ),
    )
    parser.add_argument("--evaluation-num-envs", type=int, default=128)
    parser.add_argument("--evaluation-num-episodes", type=int, default=128)
    parser.add_argument("--evaluation-seed", type=int, default=10_000)
    parser.add_argument("--evaluation-policy-seed", type=int, default=20_000)
    parser.add_argument(
        "--evaluation-mode",
        choices=("deterministic", "stochastic"),
        default="deterministic",
    )
    parser.add_argument(
        "--evaluation-sampling",
        "--evaluation-diffusion-sampler",
        dest="evaluation_sampling",
        choices=("sde", "ode", "gaussian_mean", "beta_mean"),
        default="gaussian_mean",
        help=(
            "Diffusion sampler used by periodic evaluation. The legacy "
            "--evaluation-diffusion-sampler spelling remains accepted."
        ),
    )
    parser.add_argument(
        "--evaluation-use-prior-mean",
        action="store_true",
        help=(
            "Initialize periodic diffusion evaluations at the prior mean. "
            "Combine with a conditional-mean sampler for a deterministic mean path."
        ),
    )
    parser.add_argument("--evaluation-episode-length", type=int, default=None)
    parser.add_argument(
        "--log-dir",
        type=str,
        default=default_log_dir,
        help="Directory for checkpoints and logs. Use 'none' to disable logging, or 'auto' for logs/<experiment_name>.",
    )
    return parser.parse_args(argv)


def resolve_config_path(args: argparse.Namespace) -> pathlib.Path:
    if args.config is not None:
        return args.config
    env_name = args.env if args.env is not None else (
        "turning_double_well" if args.algo.startswith("da_mdp_") else "pointmass"
    )
    return resolve_default_config(env_name, args.algo)


def _env_tag(args: argparse.Namespace, train_cfg: dict, resolved_backend: str) -> str:
    if args.env is not None:
        return str(args.env).lower()
    if args.env_id is not None:
        return args.env_id.lower().replace("-", "_")

    env_cfg = train_cfg.get("env", {})
    if "task_id" in env_cfg:
        return str(env_cfg["task_id"]).lower()
    if "id" in env_cfg:
        return str(env_cfg["id"]).lower().replace("-", "_")
    if "kind" in env_cfg:
        return str(env_cfg["kind"]).lower()
    return resolved_backend


def run_training(args: argparse.Namespace) -> None:
    config_path = resolve_config_path(args)
    train_cfg = load_train_cfg(config_path)
    if args.config is None and args.env is not None:
        apply_named_benchmark_defaults(train_cfg, args.env, args.algo)
    if "env" not in train_cfg or train_cfg["env"] is None:
        train_cfg["env"] = {}
    env_cfg = train_cfg["env"]

    if args.num_envs is not None:
        if args.num_envs < 1:
            raise ValueError("--num-envs must be positive.")
        env_cfg["num_envs"] = int(args.num_envs)
    if args.num_steps_per_env is not None:
        if args.num_steps_per_env < 1:
            raise ValueError("--num-steps-per-env must be positive.")
        train_cfg["num_steps_per_env"] = int(args.num_steps_per_env)
    if args.num_mini_batches is not None:
        if args.num_mini_batches < 1:
            raise ValueError("--num-mini-batches must be positive.")
        train_cfg["algorithm"]["num_mini_batches"] = int(args.num_mini_batches)
    for argument_name, config_name in (
        ("learning_rate", "learning_rate"),
        ("temperature_lr", "temperature_lr"),
        ("lagrangian_lr", "lagrangian_lr"),
        ("kl_bound", "kl_bound"),
    ):
        value = getattr(args, argument_name)
        if value is not None:
            if value <= 0.0:
                option_name = argument_name.replace("_", "-")
                raise ValueError(f"--{option_name} must be positive.")
            train_cfg["algorithm"][config_name] = float(value)
    if args.prior_std is not None:
        if args.prior_std <= 0.0:
            raise ValueError("--prior-std must be positive.")
        train_cfg["policy"]["prior_std"] = float(args.prior_std)
    if args.task_id is not None:
        env_cfg["task_id"] = args.task_id
    if args.env_id is not None:
        env_cfg["id"] = args.env_id
    if args.seed is not None:
        train_cfg["seed"] = int(args.seed)
    if args.run_id is not None:
        train_cfg["run_name"] = args.run_id
    if args.setting_id is not None:
        train_cfg["benchmark_setting_id"] = args.setting_id
    if args.wandb_project is not None:
        train_cfg["wandb_project"] = args.wandb_project

    seed_everything(int(train_cfg.get("seed", 1)))

    environment_step_offset = int(args.environment_step_offset)
    if environment_step_offset < 0:
        raise ValueError("--environment-step-offset must be non-negative.")
    if environment_step_offset and args.resume_from is None:
        raise ValueError("--environment-step-offset requires --resume-from.")
    if (
        args.total_environment_step_target is not None
        and int(args.total_environment_step_target) < environment_step_offset
    ):
        raise ValueError(
            "--total-environment-step-target cannot be smaller than "
            "--environment-step-offset."
        )

    run_id = args.run_id
    if run_id is None and args.output_dir is not None:
        run_id = args.output_dir.name
    artifacts = RunArtifacts(args.output_dir, run_id or "run") if args.output_dir is not None else None
    stop_signal = StopSignal()
    stop_signal.install()
    algo_tag = str(train_cfg["algorithm"]["class_name"]).lower()
    update_run_metadata(train_cfg, _env_tag(args, train_cfg, args.env_backend), algo_tag)
    if artifacts is not None:
        artifacts.start(train_cfg, runtime_metadata(REPO_ROOT, args.device))

    def env_close_fn() -> None:
        return None

    try:
        env, env_close_fn, _ = build_env(
            env_backend=args.env_backend,
            train_cfg=train_cfg,
            device=args.device,
            env_id=args.env_id,
            env_factory=args.env_factory,
        )

        action_chunk_size = resolve_action_chunk_size(
            train_cfg.get("policy", {}).get("action_chunk_size", 1)
        )
        max_iters, max_env_steps = resolve_training_horizon(
            cli_max_env_steps=args.max_env_steps,
            configured_max_env_steps=train_cfg.get("max_env_steps"),
            cli_max_iterations=args.max_iters,
            configured_max_iterations=train_cfg.get("max_iterations"),
            num_envs=env.num_envs,
            num_steps_per_env=int(train_cfg["num_steps_per_env"]),
            environment_steps_per_policy_step=action_chunk_size,
        )
        # Materialize runtime-derived limits so resolved_config.yaml describes
        # the training horizon that is actually used.
        train_cfg["max_iterations"] = max_iters
        train_cfg["max_env_steps"] = max_env_steps
        if artifacts is not None:
            artifacts.record_effective_config(train_cfg)

        log_dir = (
            str(args.output_dir.resolve()) if args.output_dir is not None else resolve_log_dir(args.log_dir, train_cfg)
        )
        runner = OnPolicyRunner(
            env=env,
            train_cfg=train_cfg,
            log_dir=log_dir,
            device=args.device,
        )

        if args.resume_from is not None:
            resume_path = args.resume_from.resolve()
            if not resume_path.is_file():
                raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
            runner.load(str(resume_path), map_location=args.device, restore_training_state=True)
            # Checkpoints record the most recently completed iteration.  Start
            # at the following iteration rather than repeating its update.
            runner.current_learning_iteration += 1

        if log_dir is None:
            apply_no_log_checkpoint_dir(runner)

        if artifacts is not None:
            runner.save(str(artifacts.output_dir / "model_initial.pt"))

        periodic_evaluator = None
        if args.evaluation_interval_percent is not None:
            if artifacts is None:
                raise ValueError(
                    "Periodic evaluation requires --output-dir so checkpoints "
                    "and evaluation reports have a canonical location."
                )
            periodic_evaluator = PeriodicEvaluator(
                runner=runner,
                config=artifacts.output_dir / "resolved_config.yaml",
                output_dir=artifacts.output_dir,
                task_id=str(env_cfg.get("task_id") or args.task_id or ""),
                device=args.device,
                total_iterations=runner.current_learning_iteration + max_iters,
                completed_iterations_offset=runner.current_learning_iteration,
                interval_percent=args.evaluation_interval_percent,
                num_envs=args.evaluation_num_envs,
                num_episodes=args.evaluation_num_episodes,
                seed=args.evaluation_seed,
                policy_seed=args.evaluation_policy_seed,
                mode=args.evaluation_mode,
                eval_sampling=args.evaluation_sampling,
                use_prior_mean=args.evaluation_use_prior_mean,
                episode_length=args.evaluation_episode_length,
            )

        summary = runner.learn(
            num_learning_iterations=max_iters,
            max_env_steps=max_env_steps,
            checkpoint_env_steps=parse_step_list(args.checkpoint_env_steps),
            progress_callback=compose_progress_callbacks(
                artifacts.append_progress if artifacts is not None else None,
                periodic_evaluator,
            ),
            stop_requested=stop_signal,
            environment_step_offset=environment_step_offset,
            total_environment_step_target=args.total_environment_step_target,
        )
        if artifacts is not None:
            final_checkpoint = artifacts.output_dir / "model_final.pt"
            runner.save(str(final_checkpoint))
            artifacts.finish(summary, final_checkpoint)
    except BaseException as error:
        if artifacts is not None:
            artifacts.fail(error, classify_failure(error))
        raise
    finally:
        env_close_fn()


def main(
    argv: list[str] | None = None,
    default_config: pathlib.Path | None = None,
    default_env: str | None = None,
    default_device: str = "cpu",
    default_log_dir: str = "auto",
) -> None:
    args = parse_args(
        argv=argv,
        default_config=default_config,
        default_env=default_env,
        default_device=default_device,
        default_log_dir=default_log_dir,
    )
    run_training(args)


if __name__ == "__main__":
    main()
