#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import pathlib
import statistics
import sys
import torch
from collections.abc import Mapping
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.benchmark_utils import (  # ruff: ignore[module-import-not-at-top-of-file]
    DEFAULT_EVALUATION_EPISODES,
    DEFAULT_EVALUATION_SEED,
    atomic_write_json,
    runtime_metadata,
    seed_everything,
)
from examples.training_utils import build_env, load_train_cfg  # ruff: ignore[module-import-not-at-top-of-file]
from rsl_rl.runners import OnPolicyRunner  # ruff: ignore[module-import-not-at-top-of-file]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an RSL-RL checkpoint on fixed seeded episodes.")
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--task-id", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=DEFAULT_EVALUATION_EPISODES)
    parser.add_argument("--num-episodes", type=int, default=DEFAULT_EVALUATION_EPISODES)
    parser.add_argument("--seed", type=int, default=DEFAULT_EVALUATION_SEED)
    parser.add_argument("--policy-seed", type=int, default=20_000)
    parser.add_argument(
        "--impl",
        choices=("warp", "jax", "cpp"),
        default=None,
        help="Optional MuJoCo Playground simulator implementation override.",
    )
    parser.add_argument(
        "--warp-kernel-cache-dir",
        type=pathlib.Path,
        default=None,
        help="Writable Warp kernel-cache directory for MuJoCo Warp evaluation.",
    )
    parser.add_argument("--mode", choices=("deterministic", "stochastic"), default="deterministic")
    parser.add_argument(
        "--eval-sampling",
        "--diffusion-sampler",
        dest="eval_sampling",
        choices=("sde", "ode", "gaussian_mean", "beta_mean"),
        default="gaussian_mean",
        help=(
            "Diffusion evaluation sampler. `ode` uses probability-flow "
            "transitions, `gaussian_mean` selects every reverse Gaussian's "
            "conditional mean, `beta_mean` selects every reverse Beta's "
            "conditional mean, and `sde` samples every reverse kernel. "
            "The legacy --diffusion-sampler spelling remains accepted."
        ),
    )
    parser.add_argument(
        "--use-prior-mean",
        action="store_true",
        help=(
            "Initialize the diffusion chain at the prior mean instead of "
            "sampling the prior. Combine this with gaussian_mean or beta_mean "
            "for a fully deterministic mean path."
        ),
    )
    parser.add_argument(
        "--episode-length",
        type=int,
        default=None,
        help="Optional evaluation-only episode horizon override, intended for short infrastructure smoke tests.",
    )
    parser.add_argument("--output", type=pathlib.Path, required=True)
    return parser.parse_args(argv)


def summarize_episode_returns(returns: list[float], lengths: list[int]) -> dict[str, Any]:
    if not returns or len(returns) != len(lengths):
        raise ValueError("Evaluation requires matching non-empty episode returns and lengths.")
    normalized = [episode_return / max(length, 1) for episode_return, length in zip(returns, lengths)]
    return {
        "num_episodes": len(returns),
        "episode_returns": returns,
        "episode_lengths": lengths,
        "normalized_returns": normalized,
        "mean_episode_return": statistics.fmean(returns),
        "median_episode_return": statistics.median(returns),
        "std_episode_return": statistics.stdev(returns) if len(returns) > 1 else 0.0,
        "min_episode_return": min(returns),
        "max_episode_return": max(returns),
        "mean_normalized_return": statistics.fmean(normalized),
        "median_normalized_return": statistics.median(normalized),
        "std_normalized_return": statistics.stdev(normalized) if len(normalized) > 1 else 0.0,
    }


def requires_fresh_episode_resets(num_envs: int, num_episodes: int) -> bool:
    """Return whether an evaluator environment must produce multiple episodes."""
    return num_episodes > num_envs


def apply_episode_length_override(env_cfg: dict[str, Any], episode_length: int | None) -> int | None:
    """Apply the generic evaluation horizon to every supported adapter key."""
    if episode_length is None:
        return None
    episode_length = int(episode_length)
    if episode_length < 1:
        raise ValueError("`episode_length` must be positive when provided.")
    # Playground reads ``episode_length`` while the ManiSkill adapter passes
    # ``max_episode_length`` through to Gymnasium as ``max_episode_steps``.
    env_cfg["episode_length"] = episode_length
    env_cfg["max_episode_length"] = episode_length
    return episode_length


def completed_episode_successes(extras: Mapping[str, Any], done_count: int) -> tuple[str, list[bool]] | None:
    """Extract ManiSkill-style terminal success metrics in done-index order."""
    episode = extras.get("episode")
    if not isinstance(episode, Mapping):
        return None
    for key in ("success_once", "success_at_end", "success"):
        value = episode.get(key)
        if value is None:
            continue
        values = torch.as_tensor(value).detach().reshape(-1).cpu()
        if values.numel() != done_count:
            raise ValueError(
                f"Episode success metric '{key}' has {values.numel()} values for {done_count} completed episodes."
            )
        return key, [bool(item) for item in values.tolist()]
    return None


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_envs < 1 or args.num_episodes < 1:
        raise ValueError("`num_envs` and `num_episodes` must be positive.")

    train_cfg = load_train_cfg(args.config)
    train_cfg["seed"] = int(args.seed)
    env_cfg = train_cfg.setdefault("env", {})
    env_cfg["num_envs"] = int(args.num_envs)
    if getattr(args, "impl", None) is not None:
        env_cfg["impl"] = str(args.impl)
    if getattr(args, "warp_kernel_cache_dir", None) is not None:
        env_cfg["warp_kernel_cache_dir"] = str(args.warp_kernel_cache_dir)
    # A full randomized reset is only needed when an environment contributes
    # more than one episode. Playground's vectorized wrapper otherwise
    # computes a complete reset state on every step, even before any episode
    # has ended. The canonical 128-env/128-episode evaluation therefore uses
    # the initial seeded reset and avoids that substantial redundant work.
    env_cfg["full_reset"] = requires_fresh_episode_resets(args.num_envs, args.num_episodes)
    episode_length = apply_episode_length_override(
        env_cfg,
        getattr(args, "episode_length", None),
    )
    if args.task_id is not None:
        env_cfg["task_id"] = args.task_id

    seed_everything(int(args.policy_seed))

    env, close_fn, _ = build_env(
        env_backend="auto",
        train_cfg=train_cfg,
        device=args.device,
        checkpoint_evaluation=True,
    )
    try:
        runner = OnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=None, device=args.device)
        env = runner.env
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        runner.eval_mode()
        # Runner construction consumes random numbers. Reset here so seeded
        # stochastic sampling is identical for every loaded policy.
        seed_everything(int(args.policy_seed))
        deterministic_policy = runner.get_inference_policy(device=args.device)
        eval_sampling = str(
            getattr(
                args,
                "eval_sampling",
                getattr(args, "diffusion_sampler", "gaussian_mean"),
            )
        ).lower()
        if eval_sampling not in {"sde", "ode", "gaussian_mean", "beta_mean"}:
            raise ValueError(
                "`eval_sampling` must be 'sde', 'ode', 'gaussian_mean', or "
                "'beta_mean', "
                f"got {eval_sampling!r}."
            )
        is_diffusion_policy = hasattr(runner.alg.policy, "sample_chain")

        obs = env.get_observations().to(args.device)
        current_returns = torch.zeros(env.num_envs, dtype=torch.float32, device=args.device)
        current_lengths = torch.zeros(env.num_envs, dtype=torch.long, device=args.device)
        # Assign episode quotas before stepping so fast-terminating environments
        # cannot replace episodes from environments with longer trajectories.
        episode_targets = torch.full_like(current_lengths, args.num_episodes // env.num_envs)
        episode_targets[: args.num_episodes % env.num_envs] += 1
        completed_per_env = torch.zeros_like(current_lengths)
        episode_returns: list[float] = []
        episode_lengths: list[int] = []
        episode_env_ids: list[int] = []
        episode_indices: list[int] = []
        episode_successes: list[bool] = []
        success_metric: str | None = None
        success_metrics_complete = True
        saturated_actions = 0
        total_actions = 0

        episodes_per_env = math.ceil(args.num_episodes / env.num_envs)
        environment_steps_per_policy_step = int(
            getattr(env, "environment_steps_per_policy_step", 1)
        )
        maximum_policy_steps = math.ceil(
            int(env.max_episode_length) / environment_steps_per_policy_step
        )
        maximum_steps = maximum_policy_steps * (episodes_per_env + 1)
        for _ in range(maximum_steps):
            active_envs = completed_per_env < episode_targets
            with torch.inference_mode():
                if is_diffusion_policy:
                    actions = deterministic_policy(
                        obs,
                        diffusion_sampler=eval_sampling,
                        use_prior_mean=bool(
                            getattr(args, "use_prior_mean", False)
                        ),
                    )
                else:
                    actions = (
                        deterministic_policy(obs)
                        if args.mode == "deterministic"
                        else runner.alg.policy.act(obs)
                    )

                if train_cfg["algorithm"].get("scale_actions", False):
                    upper = float(train_cfg["algorithm"].get("action_upper_bound", 1.0))
                    lower = float(train_cfg["algorithm"].get("action_lower_bound", -1.0))
                    actions = actions * (upper - lower) / 2.0 + (upper + lower) / 2.0

                if not torch.isfinite(actions).all():
                    raise FloatingPointError("Non-finite evaluation actions detected.")
                transform_actions = getattr(env, "transform_actions", None)
                diagnostic_actions = transform_actions(actions) if callable(transform_actions) else actions

                obs, rewards, dones, extras = env.step(actions.to(env.device))
                obs = obs.to(args.device)
                rewards = rewards.to(args.device)
                dones = dones.to(args.device).bool()
                if not torch.isfinite(rewards).all():
                    raise FloatingPointError("Non-finite evaluation rewards detected.")

                action_chunk_active = extras.get("action_chunk_active")
                if action_chunk_active is None:
                    valid_diagnostic_actions = diagnostic_actions[active_envs].reshape(-1)
                else:
                    active = torch.as_tensor(
                        action_chunk_active,
                        device=diagnostic_actions.device,
                        dtype=torch.bool,
                    ).transpose(0, 1)
                    active = active & active_envs.unsqueeze(-1)
                    chunk_size = active.shape[1]
                    action_dim = diagnostic_actions.shape[-1] // chunk_size
                    diagnostic_chunks = diagnostic_actions.reshape(
                        env.num_envs,
                        chunk_size,
                        action_dim,
                    )
                    valid_diagnostic_actions = diagnostic_chunks[
                        active.unsqueeze(-1).expand_as(diagnostic_chunks)
                    ]
                saturated_actions += int((valid_diagnostic_actions.abs() >= 0.98).sum().item())
                total_actions += valid_diagnostic_actions.numel()

                current_returns += torch.where(active_envs, rewards, 0.0)
                action_chunk_steps = extras.get("action_chunk_steps")
                if action_chunk_steps is None:
                    current_lengths += active_envs.to(current_lengths.dtype)
                else:
                    step_counts = torch.as_tensor(
                        action_chunk_steps,
                        device=args.device,
                        dtype=current_lengths.dtype,
                    ).reshape(env.num_envs)
                    current_lengths += torch.where(active_envs, step_counts, 0)
                done_indices = dones.nonzero(as_tuple=False).view(-1).tolist()
                step_success = completed_episode_successes(extras, len(done_indices)) if done_indices else None
                if step_success is None:
                    if done_indices:
                        success_metrics_complete = False
                    step_successes: list[bool] = []
                else:
                    step_success_metric, step_successes = step_success
                    if success_metric is None:
                        success_metric = step_success_metric
                    elif success_metric != step_success_metric:
                        raise ValueError(
                            f"Episode success metric changed from '{success_metric}' to '{step_success_metric}'."
                        )

                for done_offset, env_index in enumerate(done_indices):
                    if not bool(active_envs[env_index]):
                        continue
                    episode_returns.append(float(current_returns[env_index].item()))
                    episode_lengths.append(int(current_lengths[env_index].item()))
                    episode_env_ids.append(env_index)
                    completed_per_env[env_index] += 1
                    episode_indices.append(int(completed_per_env[env_index].item()))
                    if step_successes:
                        episode_successes.append(step_successes[done_offset])
                    current_returns[env_index] = 0.0
                    current_lengths[env_index] = 0
                    if len(episode_returns) == args.num_episodes:
                        break
                if len(episode_returns) == args.num_episodes:
                    break

        if len(episode_returns) != args.num_episodes:
            raise RuntimeError(
                f"Collected {len(episode_returns)} of {args.num_episodes} requested episodes "
                f"within {maximum_steps} evaluation steps."
            )
        if not torch.equal(completed_per_env, episode_targets):
            raise RuntimeError("Evaluation did not complete the assigned per-environment episode quotas.")

        result = {
            "schema_version": 1,
            "episode_accounting": "fixed_per_environment_quota",
            "episode_env_ids": episode_env_ids,
            "episode_indices": episode_indices,
            "episode_targets_per_env": episode_targets.cpu().tolist(),
            "completed_episodes_per_env": completed_per_env.cpu().tolist(),
            "mode": args.mode,
            "eval_sampling": eval_sampling if is_diffusion_policy else None,
            # Retain the old report key so existing aggregation scripts can
            # read new reports without mistaking their sampling semantics.
            "diffusion_sampler": eval_sampling if is_diffusion_policy else None,
            "use_prior_mean": (
                bool(getattr(args, "use_prior_mean", False))
                if is_diffusion_policy
                else None
            ),
            "task_id": env_cfg.get("task_id"),
            "checkpoint": str(args.checkpoint.resolve()),
            "environment_seed": int(args.seed),
            "policy_seed": int(args.policy_seed),
            "warp_kernel_cache_dir": env_cfg.get("warp_kernel_cache_dir"),
            "num_envs": int(args.num_envs),
            "environment_implementation": env_cfg.get("impl"),
            "full_reset_between_episodes": bool(env_cfg["full_reset"]),
            "episode_length_override": int(episode_length) if episode_length is not None else None,
            "action_saturation_fraction": saturated_actions / max(total_actions, 1),
            "runtime": runtime_metadata(REPO_ROOT, args.device),
            **summarize_episode_returns(episode_returns, episode_lengths),
        }
        if success_metrics_complete and success_metric is not None and len(episode_successes) == args.num_episodes:
            result.update(
                success_metric=success_metric,
                successes=episode_successes,
                success_rate=statistics.fmean(episode_successes),
            )
        return result
    finally:
        close_fn()


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    result = evaluate(args)
    atomic_write_json(args.output, result)
    success = f", success={result['success_rate']:.4f}" if "success_rate" in result else ""
    print(
        f"{result['mode']} {result['task_id']}: "
        f"return={result['mean_episode_return']:.4f}, "
        f"normalized={result['mean_normalized_return']:.6f}{success}"
    )


if __name__ == "__main__":
    main()
