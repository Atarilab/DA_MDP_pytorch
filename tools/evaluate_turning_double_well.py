#!/usr/bin/env python3
"""Evaluate a checkpoint on all eight TurningDoubleWell heading states."""

from __future__ import annotations

# ruff: file-ignore[module-import-not-at-top-of-file]
import argparse
import json
import pathlib
import sys
import torch
from tensordict import TensorDict
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.training_utils import load_train_cfg
from rsl_rl.env.turning_double_well import TurningDoubleWellVecEnv
from rsl_rl.env.turning_double_well_evaluation import (
    evaluate_extended_multimodal_policy,
    evaluate_paper_compatible_policy,
)
from rsl_rl.modules.diffusion import DiffusionPolicy
from rsl_rl.runners import OnPolicyRunner


def resolve_diffusion_sampler(
    policy: object,
    algorithm: object,
    requested_sampler: str,
) -> str:
    """Resolve the source figure's method/temperature-specific sampler."""
    requested = str(requested_sampler).lower()
    if requested not in {"auto", "sde", "ode"}:
        raise ValueError("`requested_sampler` must be one of 'auto', 'sde', or 'ode'.")
    is_diffusion = isinstance(policy, DiffusionPolicy)
    if not is_diffusion:
        if requested != "auto":
            raise ValueError("`--diffusion-sampler` applies only to a DiffusionPolicy.")
        return "not_applicable"
    if requested != "auto":
        return requested

    # The released paper compositor has two DA-PPO slots. Its regular
    # nonzero-temperature DME-PPO slot uses SDE sampling, while the separate
    # zero-temperature DPPO slot uses the probability-flow ODE. REPPO and WPO
    # use SDE on TurningDoubleWell.
    is_source_ppo = policy.sde_formulation == "dmerl_langevin" and algorithm.__class__.__name__ == "DAMDPPPO"
    uses_learned_temperature = bool(getattr(algorithm, "use_policy_temperature", False))
    fixed_temperature = float(getattr(algorithm, "fixed_temperature", 0.0))
    if is_source_ppo and not uses_learned_temperature and fixed_temperature <= 0.0:
        return "ode"
    return "sde"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate every TurningDoubleWell heading using either paper-compatible raw "
            "histograms, the extended automated diagnostic, or both."
        )
    )
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=20_000)
    parser.add_argument(
        "--report-profile",
        choices=("paper", "extended", "both"),
        default="extended",
        help=(
            "'paper' uses 5,000 samples and 60 raw bins with no pass threshold; "
            "'extended' uses the repository's automated KDE/mode diagnostics."
        ),
    )
    parser.add_argument(
        "--samples-per-heading",
        type=int,
        default=None,
        help="Override the profile default (paper: 5000, extended: 4096).",
    )
    parser.add_argument("--episodes-per-heading", type=int, default=16)
    parser.add_argument("--sampling-batch-size", type=int, default=None)
    parser.add_argument(
        "--action-transform",
        choices=("auto", "bounded", "tanh"),
        default="auto",
        help=(
            "Environment-level override. 'auto' keeps the config convention; "
            "'tanh' is available only for policies that do not already "
            "transform their final diffusion latent."
        ),
    )
    parser.add_argument(
        "--diffusion-sampler",
        choices=("auto", "sde", "ode"),
        default="auto",
        help=(
            "Diffusion-chain sampler. For executable-DMERL TurningDoubleWell "
            "parity, 'auto' selects SDE for nonzero-temperature DA-PPO and "
            "REPPO/WPO, and ODE for the separate zero-temperature DA-PPO slot."
        ),
    )
    parser.add_argument("--bandwidth", type=float, default=0.02)
    parser.add_argument("--prominence", type=float, default=0.05)
    parser.add_argument("--minimum-mode-separation", type=float, default=0.04)
    parser.add_argument("--peak-tolerance", type=float, default=0.10)
    parser.add_argument("--paper-histogram-bins", type=int, default=60)
    return parser.parse_args(argv)


def evaluate_checkpoint(args: argparse.Namespace) -> dict[str, Any]:
    if args.episodes_per_heading < 1:
        raise ValueError("`episodes-per-heading` must be positive.")

    train_cfg = load_train_cfg(args.config)
    env_cfg = dict(train_cfg.get("env", {}))
    env_cfg["num_envs"] = 8 * int(args.episodes_per_heading)
    train_cfg["env"] = env_cfg

    env = TurningDoubleWellVecEnv(
        env_cfg=env_cfg,
        seed=int(args.seed),
        device=args.device,
    )
    runner = OnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=None, device=args.device)
    env = runner.env
    runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
    runner.eval_mode()

    policy = runner.alg.policy
    is_diffusion = isinstance(policy, DiffusionPolicy)
    if args.action_transform != "auto":
        if is_diffusion and args.action_transform == "tanh":
            raise ValueError(
                "Diffusion policies already define their final latent transform; "
                "`--action-transform tanh` would apply a second tanh. Use "
                "`auto` or `bounded`."
            )
        env.set_action_transform(args.action_transform)

    resolved_sampler = resolve_diffusion_sampler(
        policy,
        runner.alg,
        str(args.diffusion_sampler),
    )

    def sample_training_actions(observations: TensorDict) -> torch.Tensor:
        observations = observations.to(args.device)
        if not is_diffusion:
            return policy.act(observations)
        return policy.sample_chain(
            observations,
            diffusion_sampler=resolved_sampler,
        ).action

    def sample_paper_histogram_actions(observations: TensorDict) -> torch.Tensor:
        observations = observations.to(args.device)
        if not is_diffusion:
            return policy.act(observations)
        chain = policy.sample_chain(
            observations,
            diffusion_sampler=resolved_sampler,
        )
        if policy.sde_formulation == "dmerl_langevin":
            # make_tdw_paper_figures.py applies tanh to the raw final latent
            # but omits the training wrapper's optional 0.999 guard clip.
            return torch.tanh(chain.latents[-1])
        return chain.action

    common_metadata = {
        "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "evaluation_seed": int(args.seed),
        "diffusion_sampler": resolved_sampler,
    }
    requested_profile = str(args.report_profile)
    requested_samples = args.samples_per_heading

    def paper_report() -> dict[str, Any]:
        report = evaluate_paper_compatible_policy(
            sample_paper_histogram_actions,
            env,
            behavior_action_sampler=sample_training_actions,
            samples_per_heading=5000 if requested_samples is None else int(requested_samples),
            episodes_per_heading=int(args.episodes_per_heading),
            sampling_batch_size=args.sampling_batch_size,
            seed=int(args.seed),
            num_bins=int(args.paper_histogram_bins),
        )
        report["action_postprocess"] = (
            "tanh_raw_final_latent_without_guard_clip"
            if is_diffusion and policy.sde_formulation == "dmerl_langevin"
            else "configured_policy_action"
        )
        report.update(common_metadata)
        return report

    def extended_report() -> dict[str, Any]:
        report = evaluate_extended_multimodal_policy(
            sample_training_actions,
            env,
            samples_per_heading=4096 if requested_samples is None else int(requested_samples),
            episodes_per_heading=int(args.episodes_per_heading),
            sampling_batch_size=args.sampling_batch_size,
            seed=int(args.seed),
            bandwidth=float(args.bandwidth),
            prominence_fraction=float(args.prominence),
            minimum_separation=float(args.minimum_mode_separation),
            peak_tolerance=float(args.peak_tolerance),
        )
        report["action_postprocess"] = "configured_policy_action"
        report.update(common_metadata)
        return report

    if requested_profile == "paper":
        return paper_report()
    if requested_profile == "extended":
        return extended_report()
    return {
        "schema_version": 1,
        "evaluation_profile": "paper_and_extended",
        "reports": {
            "paper": paper_report(),
            "extended": extended_report(),
        },
        **common_metadata,
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = evaluate_checkpoint(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    extended = result.get("reports", {}).get("extended") if "reports" in result else result
    if extended.get("evaluation_profile") == "extended_automated_diagnostic":
        print(
            "TurningDoubleWell extended diagnostic: "
            f"states={extended['states_with_exact_two_mode_coverage']}/8, "
            f"return={extended['returns']['mean_episode_return']:.4f}, "
            f"pass={extended['multimodal_benchmark_pass']}"
        )
    else:
        print(
            "TurningDoubleWell paper-compatible report: "
            f"states={len(result['per_heading'])}, "
            f"samples/state={result['samples_per_heading']}, "
            f"bins={result['histogram_bins']} (no automated pass threshold)"
        )


if __name__ == "__main__":
    main()
