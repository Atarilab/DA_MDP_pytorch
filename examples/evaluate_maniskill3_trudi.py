#!/usr/bin/env python3
"""Report strict-success StackCube diversity; preserve PushT and legacy raw fields."""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import sys
import torch
from collections.abc import Mapping
from tensordict import TensorDict
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.benchmark_utils import seed_everything  # ruff: ignore[module-import-not-at-top-of-file]
from examples.evaluate import apply_episode_length_override  # ruff: ignore[module-import-not-at-top-of-file]
from examples.training_utils import build_env, load_train_cfg  # ruff: ignore[module-import-not-at-top-of-file]
from examples.maniskill_policy_sampling import resolve_sampling, sample_action  # noqa: E402 -- repository path is configured above.
from rsl_rl.env import resolve_action_chunk_size  # ruff: ignore[module-import-not-at-top-of-file]
from rsl_rl.runners import OnPolicyRunner  # ruff: ignore[module-import-not-at-top-of-file]

TASK_SPECS = {
    "PushTSymmetricTest-v1": {
        "kind": "pusht",
        "raw_reward_scale": 3.0,
        "evaluation_horizon": 200,
    },
    "StackCubeSymmetricTest-v1": {
        "kind": "stackcube",
        "raw_reward_scale": 8.0,
        "evaluation_horizon": 100,
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute raw full-horizon return and behavior entropy on the "
            "deterministic symmetric ManiSkill test tasks from TruDi Appendix D."
        )
    )
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--task-id", choices=tuple(TASK_SPECS), required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--environment-seed", type=int, default=10_000)
    parser.add_argument("--policy-seed", type=int, default=20_000)
    parser.add_argument("--num-rollouts", type=int, default=200)
    parser.add_argument("--sampling", choices=("auto", "ode", "sde", "gaussian_mean", "beta_mean", "gaussian", "mean"), default="auto")
    parser.add_argument("--horizon", type=int, default=None,
                        help="Physical evaluation steps; defaults to StackCube 100 / PushT 200. Use 50 to reproduce the old StackCube horizon.")
    parser.add_argument(
        "--stacking-goal-observation",
        choices=("neutral", "a_on_b", "b_on_a"),
        default="neutral",
        help=(
            "Two-value goal feature appended only when a sampled-order StackCube "
            "checkpoint expects it but the order-symmetric test task omits it."
        ),
    )
    return parser.parse_args(argv)


def _yaw_from_quaternion(quaternion: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quaternion.unbind(dim=-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))


def _behavior_entropy(counts: list[int], denominator: int) -> float:
    if denominator < 1:
        return 0.0
    probabilities = [count / denominator for count in counts if count > 0]
    return float(-sum(probability * math.log2(probability) for probability in probabilities))


def _summarize(values: torch.Tensor) -> dict[str, float]:
    values = values.detach().to(device="cpu", dtype=torch.float64)
    count = int(values.numel())
    standard_deviation = float(values.std(unbiased=False).item())
    standard_error = standard_deviation / math.sqrt(count)
    return {
        "mean": float(values.mean().item()),
        "standard_deviation": standard_deviation,
        "standard_error": standard_error,
        "ci95_low": float(values.mean().item() - 1.96 * standard_error),
        "ci95_high": float(values.mean().item() + 1.96 * standard_error),
        "minimum": float(values.min().item()),
        "maximum": float(values.max().item()),
    }


def _reshape_action_chunks(
    actions: torch.Tensor,
    *,
    num_rollouts: int,
    action_chunk_size: int,
    environment_action_dim: int,
) -> torch.Tensor:
    """Return policy actions as environment-time-ordered subactions."""
    flat_shape = (num_rollouts, action_chunk_size * environment_action_dim)
    chunk_shape = (num_rollouts, action_chunk_size, environment_action_dim)
    if tuple(actions.shape) == flat_shape:
        return actions.reshape(chunk_shape)
    if tuple(actions.shape) == chunk_shape:
        return actions
    raise ValueError(
        "Policy actions must have shape "
        f"{flat_shape} or {chunk_shape}, got {tuple(actions.shape)}."
    )


def _find_task_env(env: Any, kind: str) -> Any:
    required_attribute = "tee" if kind == "pusht" else "cubeA"
    queue = [env]
    visited: set[int] = set()
    while queue:
        candidate = queue.pop(0)
        if id(candidate) in visited:
            continue
        visited.add(id(candidate))
        if hasattr(candidate, required_attribute):
            return candidate
        for attribute in ("env", "unwrapped", "_env"):
            child = getattr(candidate, attribute, None)
            if child is not None and id(child) not in visited:
                queue.append(child)
    raise AttributeError(f"Could not find the {kind} task state below {type(env).__name__}.")


def _stacking_goal_values(name: str, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    values = {
        "neutral": (0.5, 0.5),
        "a_on_b": (1.0, 0.0),
        "b_on_a": (0.0, 1.0),
    }[name]
    return torch.tensor(values, device=device, dtype=dtype)


def _adapt_observations(
    observations: TensorDict,
    expected_dimensions: Mapping[str, int],
    stacking_goal_observation: str,
) -> tuple[TensorDict, str]:
    adapted = observations.clone(False)
    adaptation = "none"
    for key, expected_dimension in expected_dimensions.items():
        if key not in observations:
            continue
        value = observations[key]
        missing = int(expected_dimension) - int(value.shape[-1])
        if missing == 0:
            continue
        if missing != 2:
            raise ValueError(
                f"Checkpoint expects {expected_dimension} {key!r} features, but the "
                f"test task provides {value.shape[-1]}; only the two-value StackCube "
                "goal feature can be adapted."
            )
        goal = _stacking_goal_values(
            stacking_goal_observation,
            device=value.device,
            dtype=value.dtype,
        ).expand(*value.shape[:-1], 2)
        adapted[key] = torch.cat((value, goal), dim=-1)
        adaptation = f"append_stacking_goal_{stacking_goal_observation}"
    return adapted, adaptation


def _locate_flat_feature_slices(
    observations: TensorDict,
    feature: torch.Tensor,
) -> dict[str, slice]:
    """Locate one structured task feature inside flattened policy observations."""
    width = int(feature.shape[-1])
    slices: dict[str, slice] = {}
    for key in ("policy", "critic"):
        if key not in observations:
            continue
        value = observations[key]
        candidates = [
            start
            for start in range(int(value.shape[-1]) - width + 1)
            if torch.allclose(
                value[..., start : start + width],
                feature,
                atol=2.0e-5,
                rtol=0.0,
            )
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected exactly one flattened occurrence of the StackCube nearest "
                f"feature in {key!r}, found {candidates}."
            )
        slices[key] = slice(candidates[0], candidates[0] + width)
    return slices


def _symmetrize_stack_nearest_ties(
    observations: TensorDict,
    task_env: Any,
    feature_slices: Mapping[str, slice] | None,
) -> tuple[TensorDict, dict[str, slice], int]:
    """Remove a floating-point tie break from the exactly symmetric test state."""
    if getattr(task_env, "stack_observation_mode", "legacy") == "balanced":
        return observations, {}, 0
    tcp = task_env.agent.tcp.pose.p
    tcp_to_a = task_env.cubeA.pose.p - tcp
    tcp_to_b = task_env.cubeB.pose.p - tcp
    distance_a = torch.linalg.norm(tcp_to_a, dim=1)
    distance_b = torch.linalg.norm(tcp_to_b, dim=1)
    ties = torch.abs(distance_a - distance_b) <= 2.0e-5
    nearest = torch.where((distance_a <= distance_b)[:, None], tcp_to_a, tcp_to_b)
    if feature_slices is None:
        if callable(getattr(task_env, "_get_obs_state_dict", None)):
            # The nearest vector also equals one of the two explicit cube
            # vectors. Locate its named schema entry, not a numeric duplicate.
            pieces: list[torch.Tensor] = []
            found: list[slice] = []
            offset = 0

            def visit(tree: Mapping[str, Any]) -> None:
                nonlocal offset
                for key, value in tree.items():
                    if isinstance(value, Mapping):
                        visit(value)
                        continue
                    tensor = torch.as_tensor(value, device=tcp.device).reshape(tcp.shape[0], -1)
                    width = tensor.shape[-1]
                    if key == "tcp_to_nearest_cube_pos":
                        found.append(slice(offset, offset + width))
                    pieces.append(tensor)
                    offset += width

            visit(task_env._get_obs_state_dict(task_env.evaluate()))
            if len(found) != 1:
                raise RuntimeError("Expected one named nearest-cube feature in the legacy observation schema.")
            flat = torch.cat(pieces, dim=-1)
            feature_slices = {}
            for key in ("policy", "critic"):
                if key in observations:
                    torch.testing.assert_close(observations[key], flat, rtol=0., atol=2e-5)
                    feature_slices[key] = found[0]
        else:
            feature_slices = _locate_flat_feature_slices(observations, nearest)
    symmetric_value = (tcp_to_a + tcp_to_b) / 2
    adapted = observations.clone(False)
    for key, feature_slice in feature_slices.items():
        value = observations[key].clone()
        value[ties, feature_slice] = symmetric_value[ties]
        adapted[key] = value
    return adapted, dict(feature_slices), int(ties.sum().item())


def _mode_summary(
    mode_zero: torch.Tensor,
    mode_one: torch.Tensor,
    success_once: torch.Tensor,
    successful_mode_zero: torch.Tensor,
    successful_mode_one: torch.Tensor,
    labels: tuple[str, str],
) -> dict[str, Any]:
    overlap = mode_zero & mode_one
    if bool(overlap.any().item()):
        raise RuntimeError("A rollout was classified into both TruDi behavior modes.")
    num_rollouts = int(mode_zero.numel())
    counts = [int(mode_zero.sum().item()), int(mode_one.sum().item())]
    classified_count = sum(counts)
    successful_overlap = successful_mode_zero & successful_mode_one
    if bool(successful_overlap.any().item()):
        raise RuntimeError("A rollout first succeeded in both TruDi behavior modes.")
    successful_classified = successful_mode_zero | successful_mode_one
    successful_counts = [
        int(successful_mode_zero.sum().item()),
        int(successful_mode_one.sum().item()),
    ]
    successful_classified_count = sum(successful_counts)
    return {
        "labels": list(labels),
        "counts": dict(zip(labels, counts, strict=True)),
        "probabilities_over_all_rollouts": dict(zip(labels, [count / num_rollouts for count in counts], strict=True)),
        "classified_count": classified_count,
        "unclassified_count": num_rollouts - classified_count,
        # Equation 35 uses N, the total number of evaluation trajectories.
        "trudi_behavior_entropy": _behavior_entropy(counts, num_rollouts),
        "classified_only_entropy": _behavior_entropy(counts, classified_count),
        "successful_counts": dict(zip(labels, successful_counts, strict=True)),
        "successful_classified_count": successful_classified_count,
        "successful_unclassified_count": int(success_once.sum().item() - successful_classified.sum().item()),
        "success_conditioned_entropy": _behavior_entropy(
            successful_counts,
            successful_classified_count,
        ),
    }


def _stack_height_modes(height_difference: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Relative cube-center height only; deliberately not a task-success test."""
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Height threshold must be finite and positive.")
    return height_difference > threshold, height_difference < -threshold


def _stackcube_behavior_metrics(
    height_difference: torch.Tensor,
    final_blue_success: torch.Tensor,
    final_red_success: torch.Tensor,
    success_once: torch.Tensor,
    first_blue_success: torch.Tensor,
    first_red_success: torch.Tensor,
) -> dict[str, Any]:
    """Keep incompatible classifiers/denominators visible; never replace old metrics."""
    definitions = {
        "trudi_assumed_height_1cm": (
            *_stack_height_modes(height_difference, .01),
            "Final relative height >1 cm; includes failed trajectories. Author-informed assumption, not verified evaluation code.",
        ),
        "legacy_paper_height_4cm": (
            *_stack_height_modes(height_difference, .04),
            "Final relative height >4 cm, as stated in the paper; includes failed trajectories.",
        ),
        "legacy_strict_final_success": (
            final_blue_success, final_red_success,
            "Original task-success predicate at the final step: alignment, release and stability required.",
        ),
        "legacy_first_success": (
            first_blue_success, first_red_success,
            "Mode at the first strict task success; later loss of success does not change this label.",
        ),
    }
    metrics = {}
    for name, (blue, red, definition) in definitions.items():
        stats = _mode_summary(blue, red, success_once, first_blue_success, first_red_success,
                              ("blue_above_red", "red_above_blue"))
        metrics[name] = {
            **stats,
            "classifier": definition,
            "mode_score_all_N_bits": stats["trudi_behavior_entropy"],
            "conditional_mode_entropy_bits": stats["classified_only_entropy"] if stats["classified_count"] else None,
            "all_N_definition": "-sum over two modes of (N_m/N) log2(N_m/N); unclassified cases remain in N. Partial-category score can exceed one bit.",
            "conditional_definition": "Normalize over classified trajectories for THIS classifier; undefined if none. Height classifiers include failed attempts, strict classifiers do not.",
            "unclassified_rule": "Neither mode predicate holds; no arbitrary assignment or clipping of entropy.",
        }
    return metrics


def evaluate(args: argparse.Namespace) -> dict[str, Any]:
    if args.num_rollouts < 1:
        raise ValueError("--num-rollouts must be positive.")
    task_spec = TASK_SPECS[args.task_id]
    task_kind = str(task_spec["kind"])
    requested_horizon = getattr(args, "horizon", None)
    evaluation_horizon = int(task_spec["evaluation_horizon"] if requested_horizon is None else requested_horizon)
    if evaluation_horizon < 1:
        raise ValueError("--horizon must be positive.")

    # Construct the actor with the training observation shape before swapping
    # to the deterministic paper test environment.
    train_cfg = load_train_cfg(args.config)
    train_cfg["seed"] = int(args.environment_seed)
    train_cfg.setdefault("env", {})["num_envs"] = 1
    seed_everything(int(args.policy_seed))
    loader_env, loader_close, _ = build_env("auto", train_cfg, args.device, checkpoint_evaluation=True)
    try:
        loader_observations = loader_env.get_observations()
        expected_dimensions = {
            key: int(loader_observations[key].shape[-1]) for key in ("policy", "critic") if key in loader_observations
        }
        runner = OnPolicyRunner(
            env=loader_env,
            train_cfg=train_cfg,
            log_dir=None,
            device=args.device,
        )
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        runner.eval_mode()
        policy = runner.alg.policy
        sampling = resolve_sampling(policy, getattr(args, "sampling", "auto"))
    finally:
        loader_close()

    eval_cfg = copy.deepcopy(train_cfg)
    # Only the evaluation environment changes; keep the trained policy's gamma.
    apply_episode_length_override(eval_cfg["env"], evaluation_horizon)
    eval_cfg["seed"] = int(args.environment_seed)
    eval_cfg["env"].update(
        task_id=args.task_id,
        num_envs=int(args.num_rollouts),
        reward_mode="dense",
        ignore_terminations=True,
        record_metrics=False,
        auto_reset=False,
    )
    eval_env, eval_close, backend = build_env("auto", eval_cfg, args.device, checkpoint_evaluation=True)
    deferred_resets = False
    try:
        with torch.inference_mode():
            observations = eval_env.reset(seed=int(args.environment_seed)).to(args.device)
        task_env = _find_task_env(eval_env, task_kind)
        stack_feature_slices: dict[str, slice] | None = None
        initial_tie_count = 0
        if task_kind == "stackcube":
            observations, stack_feature_slices, initial_tie_count = _symmetrize_stack_nearest_ties(
                observations,
                task_env,
                stack_feature_slices,
            )
        observations, observation_adaptation = _adapt_observations(
            observations,
            expected_dimensions,
            args.stacking_goal_observation,
        )
        if stack_feature_slices:
            observation_adaptation += "+symmetrize_nearest_cube_ties"
        initial_policy_observations = observations["policy"]
        maximum_initial_observation_difference = float(
            torch.max(torch.abs(initial_policy_observations - initial_policy_observations[:1])).item()
        )
        if maximum_initial_observation_difference > 2.0e-5:
            raise RuntimeError(
                "TruDi evaluation rollouts did not start from an identical policy observation "
                f"(maximum difference {maximum_initial_observation_difference:.3e})."
            )
        device = torch.device(eval_env.device)
        episode_returns = torch.zeros(args.num_rollouts, device=device)
        first_success_returns = torch.zeros_like(episode_returns)
        success_once = torch.zeros(args.num_rollouts, dtype=torch.bool, device=device)
        successful_mode_zero = torch.zeros_like(success_once)
        successful_mode_one = torch.zeros_like(success_once)
        first_success_step = torch.full(
            (args.num_rollouts,),
            -1,
            dtype=torch.long,
            device=device,
        )

        if task_kind == "pusht":
            previous_yaw = _yaw_from_quaternion(task_env.tee.pose.q).clone()
            total_rotation = torch.zeros(args.num_rollouts, device=device)
        else:
            previous_yaw = None
            total_rotation = None

        begin_action_chunk = getattr(eval_env, "begin_action_chunk", None)
        abort_action_chunk = getattr(eval_env, "abort_action_chunk", None)
        if not callable(begin_action_chunk) or not callable(abort_action_chunk):
            raise RuntimeError("TruDi evaluation requires deferred ManiSkill resets.")
        begin_action_chunk()
        deferred_resets = True
        seed_everything(int(args.policy_seed))

        action_chunk_size = resolve_action_chunk_size(
            train_cfg["policy"].get("action_chunk_size", 1)
        )
        environment_action_dim = int(eval_env.num_actions)
        horizon = int(eval_env.max_episode_length)
        physical_step = 0
        policy_decisions = 0
        while physical_step < horizon:
            with torch.inference_mode():
                actions = sample_action(policy, observations, sampling)
            action_chunks = _reshape_action_chunks(
                actions.to(device),
                num_rollouts=int(args.num_rollouts),
                action_chunk_size=action_chunk_size,
                environment_action_dim=environment_action_dim,
            )
            policy_decisions += 1
            next_observations = None
            for chunk_step in range(action_chunk_size):
                if physical_step >= horizon:
                    break
                with torch.inference_mode():
                    next_observations, rewards, _, _ = eval_env.step(
                        action_chunks[:, chunk_step]
                    )
                physical_step += 1
                episode_returns += rewards

                if task_kind == "pusht":
                    assert previous_yaw is not None and total_rotation is not None
                    current_yaw = _yaw_from_quaternion(task_env.tee.pose.q)
                    yaw_increment = torch.atan2(
                        torch.sin(current_yaw - previous_yaw),
                        torch.cos(current_yaw - previous_yaw),
                    )
                    total_rotation += yaw_increment
                    previous_yaw = current_yaw

                task_info = task_env.evaluate()
                successful = torch.as_tensor(
                    task_info["success"],
                    device=device,
                    dtype=torch.bool,
                )
                newly_successful = successful & ~success_once
                first_success_step[newly_successful] = physical_step
                first_success_returns[newly_successful] = episode_returns[newly_successful]
                if task_kind == "pusht":
                    assert total_rotation is not None
                    successful_mode_zero |= newly_successful & (total_rotation > 0)
                    successful_mode_one |= newly_successful & (total_rotation < 0)
                else:
                    successful_mode_zero |= newly_successful & torch.as_tensor(
                        task_info["success_B_on_A"],
                        device=device,
                        dtype=torch.bool,
                    )
                    successful_mode_one |= newly_successful & torch.as_tensor(
                        task_info["success_A_on_B"],
                        device=device,
                        dtype=torch.bool,
                    )
                success_once |= successful

            if next_observations is None:
                raise RuntimeError("A policy decision executed no physical environment steps.")
            next_observations = next_observations.to(args.device)
            if task_kind == "stackcube":
                next_observations, stack_feature_slices, _ = _symmetrize_stack_nearest_ties(
                    next_observations,
                    task_env,
                    stack_feature_slices,
                )
            observations, current_adaptation = _adapt_observations(
                next_observations,
                expected_dimensions,
                args.stacking_goal_observation,
            )
            if stack_feature_slices:
                current_adaptation += "+symmetrize_nearest_cube_ties"
            if current_adaptation != observation_adaptation:
                raise RuntimeError("Observation adaptation changed during evaluation.")

        final_info = task_env.evaluate()
        final_success = torch.as_tensor(
            final_info["success"],
            device=device,
            dtype=torch.bool,
        )
        if task_kind == "pusht":
            assert total_rotation is not None
            mode_zero = total_rotation > 0
            mode_one = total_rotation < 0
            mode_labels = ("counter_clockwise", "clockwise")
            mode_statistic = total_rotation
        else:
            height = 0.04
            red_height = task_env.cubeA.pose.p[:, 2]
            blue_height = task_env.cubeB.pose.p[:, 2]
            mode_zero = blue_height > red_height + height
            mode_one = red_height > blue_height + height
            mode_labels = ("blue_on_red", "red_on_blue")
            mode_statistic = blue_height - red_height

        mode_summary = _mode_summary(
            mode_zero,
            mode_one,
            success_once,
            successful_mode_zero,
            successful_mode_one,
            mode_labels,
        )
        if task_kind == "stackcube":
            behavior_metrics = _stackcube_behavior_metrics(
                mode_statistic,
                torch.as_tensor(final_info["success_B_on_A"], device=device, dtype=torch.bool),
                torch.as_tensor(final_info["success_A_on_B"], device=device, dtype=torch.bool),
                success_once, successful_mode_zero, successful_mode_one,
            )
        else:
            behavior_metrics = {"trudi_assumed_rotation_sign": {
                **mode_summary,
                "classifier": "Sign of cumulative unwrapped rotation at final step; failed trajectories included.",
                "mode_score_all_N_bits": mode_summary["trudi_behavior_entropy"],
                "conditional_mode_entropy_bits": mode_summary["classified_only_entropy"] if mode_summary["classified_count"] else None,
            }}
        successful_steps = first_success_step[first_success_step >= 0]
        result = {
            "schema_version": 2,
            "protocol": "symmetric_manipulation_v2",
            "backend": backend,
            "task_id": args.task_id,
            "config": str(args.config.resolve()),
            "checkpoint": str(args.checkpoint.resolve()),
            "num_rollouts": int(args.num_rollouts),
            "horizon": horizon,
            "action_chunk_size": action_chunk_size,
            "policy_decisions": policy_decisions,
            "environment_seed": int(args.environment_seed),
            "policy_seed": int(args.policy_seed),
            "sampler": {"ode": "probability_flow_ode", "gaussian": "gaussian_stochastic",
                        "mean": "gaussian_mean"}.get(sampling, sampling),
            "reward_mode": "dense",
            "raw_reward_scale": float(task_spec["raw_reward_scale"]),
            "ignore_success_terminations": True,
            "fixed_initial_state": True,
            "maximum_initial_observation_difference": maximum_initial_observation_difference,
            "initial_symmetrized_nearest_tie_count": initial_tie_count,
            "observation_adaptation": observation_adaptation,
            "stacking_goal_observation": (args.stacking_goal_observation if task_kind == "stackcube" else None),
            "raw_full_horizon_return": _summarize(episode_returns),
            "normalized_full_horizon_return": _summarize(episode_returns / float(task_spec["raw_reward_scale"])),
            "legacy_successful_first_success_raw_return": (
                _summarize(first_success_returns[success_once]) if bool(success_once.any()) else None
            ),
            "return_protocol": "All rollouts, including failures, full physical horizon; no reset or freezing after success. Reward units reported both ways.",
            "success_once_rate": float(success_once.float().mean().item()),
            "final_success_rate": float(final_success.float().mean().item()),
            "first_success_step": (None if successful_steps.numel() == 0 else _summarize(successful_steps)),
            "modes": mode_summary,
            "modes_compatibility_note": "Legacy field preserved: StackCube uses paper height >4cm, PushT rotation sign. Use explicitly named behavior_metrics for new reporting.",
            "behavior_metrics": behavior_metrics,
            "rollouts": [
                {
                    "index": index,
                    "raw_return": float(episode_returns[index].item()),
                    "success_once": bool(success_once[index].item()),
                    "final_success": bool(final_success[index].item()),
                    "first_success_step": int(first_success_step[index].item()),
                    "first_success_raw_return": float(first_success_returns[index].item()) if bool(success_once[index]) else None,
                    "mode": (
                        mode_labels[0]
                        if bool(mode_zero[index].item())
                        else mode_labels[1]
                        if bool(mode_one[index].item())
                        else None
                    ),
                    "mode_statistic": float(mode_statistic[index].item()),
                }
                for index in range(args.num_rollouts)
            ],
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return result
    finally:
        if deferred_resets:
            abort_action_chunk = getattr(eval_env, "abort_action_chunk", None)
            if callable(abort_action_chunk):
                # ManiSkill controller reset buffers can be inference tensors.
                with torch.inference_mode():
                    abort_action_chunk()
        eval_close()


def _stackcube_successful_behavior_report(result: Mapping[str, Any]) -> dict[str, Any]:
    """StackCube summaries use only successful modes, never height-only entropy or S."""
    n = int(result["num_rollouts"])
    if n < 1:
        raise ValueError("A behavior report requires at least one rollout.")
    definitions = [
        (
            "first_strict_success",
            result["behavior_metrics"]["legacy_first_success"]["counts"],
            result["success_once_rate"],
        ),
        (
            "strict_final_success",
            result["behavior_metrics"]["legacy_strict_final_success"]["counts"],
            result["final_success_rate"],
        ),
    ]
    report = {}
    for name, counts, success_rate in definitions:
        classified = sum(int(count) for count in counts.values())
        successes = round(float(success_rate) * n)
        if not 0 <= classified <= successes <= n:
            raise ValueError("Successful mode counts exceed the strict task-success count.")
        entropy = _behavior_entropy(list(counts.values()), classified) if classified else None
        report[name] = {
            "strict_task_success_rate": float(success_rate),
            "successful_mode_counts": counts,
            "successful_unclassified_count": successes - classified,
            "conditional_successful_mode_entropy_bits": entropy,
            "success_weighted_mode_entropy_bits": classified / n * entropy if entropy is not None else 0.0,
        }
    return report


def main(argv: list[str] | None = None) -> None:
    result = evaluate(parse_args(argv))
    summary = {
        key: result[key]
        for key in (
            "task_id",
            "checkpoint",
            "num_rollouts",
            "horizon",
            "raw_full_horizon_return",
            "success_once_rate",
            "final_success_rate",
            "first_success_step",
            "observation_adaptation",
        )
    }
    if TASK_SPECS[result["task_id"]]["kind"] == "stackcube":
        summary["successful_behavior"] = _stackcube_successful_behavior_report(result)
    else:
        summary["modes"] = result["modes"]
        summary["behavior_metrics"] = result["behavior_metrics"]
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
