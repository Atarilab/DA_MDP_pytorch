#!/usr/bin/env python3
"""Render fixed-state StackCube and PushT samples from the final checkpoints."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import mediapy as media
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.benchmark_utils import seed_everything  # ruff: ignore[module-import-not-at-top-of-file]
from examples.evaluate_maniskill3_trudi import (  # ruff: ignore[module-import-not-at-top-of-file]
    _adapt_observations,
    _find_task_env,
    _reshape_action_chunks,
    _yaw_from_quaternion,
)
from examples.render_maniskill3 import _overlay_trajectories, _rgb_frame  # ruff: ignore[module-import-not-at-top-of-file]
from examples.training_utils import build_env, load_train_cfg  # ruff: ignore[module-import-not-at-top-of-file]
from rsl_rl.env import resolve_action_chunk_size  # ruff: ignore[module-import-not-at-top-of-file]
from rsl_rl.runners import OnPolicyRunner  # ruff: ignore[module-import-not-at-top-of-file]

ENVIRONMENT_SEED = 10_000
POLICY_SEED = 20_000
NUM_SAMPLES = 8
FPS = 10
FINAL_HOLD_FRAMES = 20
TILE_SIZE = 300
BANNER_HEIGHT = 64


def _symmetrize_stack_nearest_ties(
    observations: Any,
    task: Any,
    feature_slices: dict[str, slice] | None,
) -> tuple[Any, dict[str, slice], int]:
    """Neutralize only the explicit nearest-cube feature at exact ties.

    At the deterministic reset, ``tcp_to_cubeA_pos`` and the selected
    ``tcp_to_nearest_cube_pos`` are numerically identical. The custom nearest
    feature is appended later in the flattened task observation, so select the
    last matching occurrence while preserving the cube-specific vector.
    """
    tcp = task.agent.tcp.pose.p
    tcp_to_a = task.cubeA.pose.p - tcp
    tcp_to_b = task.cubeB.pose.p - tcp
    distance_a = torch.linalg.norm(tcp_to_a, dim=1)
    distance_b = torch.linalg.norm(tcp_to_b, dim=1)
    ties = torch.abs(distance_a - distance_b) <= 2.0e-5
    nearest = torch.where((distance_a <= distance_b)[:, None], tcp_to_a, tcp_to_b)
    if feature_slices is None:
        width = int(nearest.shape[-1])
        feature_slices = {}
        for key in ("policy", "critic"):
            if key not in observations:
                continue
            value = observations[key]
            candidates = [
                start
                for start in range(int(value.shape[-1]) - width + 1)
                if torch.allclose(
                    value[..., start : start + width],
                    nearest,
                    atol=2.0e-5,
                    rtol=0.0,
                )
            ]
            if not candidates:
                raise RuntimeError(f"Could not locate nearest-cube feature in {key!r}.")
            start = candidates[-1]
            feature_slices[key] = slice(start, start + width)
    symmetric_value = (tcp_to_a + tcp_to_b) / 2
    adapted = observations.clone(False)
    for key, feature_slice in feature_slices.items():
        value = observations[key].clone()
        value[ties, feature_slice] = symmetric_value[ties]
        adapted[key] = value
    return adapted, feature_slices, int(ties.sum().item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--task-id",
        choices=("StackCubeSymmetricTest-v1", "PushTSymmetricTest-v1"),
        required=True,
    )
    parser.add_argument("--output-prefix", type=Path, required=True)
    parser.add_argument("--test-block-yaw-degrees", type=float, default=None)
    parser.add_argument(
        "--sampler",
        choices=("sde", "ode", "gaussian_mean"),
        default="gaussian_mean",
    )
    parser.add_argument("--policy-seed-start", type=int, default=POLICY_SEED)
    parser.add_argument("--num-samples", type=int, default=NUM_SAMPLES)
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=None)
    return parser.parse_args()


def _font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default()


def _resize(frame: np.ndarray) -> np.ndarray:
    image = Image.fromarray(frame)
    image.thumbnail((TILE_SIZE, TILE_SIZE), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (TILE_SIZE, TILE_SIZE), (18, 18, 18))
    canvas.paste(image, ((TILE_SIZE - image.width) // 2, (TILE_SIZE - image.height) // 2))
    return np.asarray(canvas)


def _label(frame: np.ndarray, sample: dict[str, Any], frame_index: int) -> np.ndarray:
    image = _resize(frame)
    canvas = Image.new("RGB", (TILE_SIZE, TILE_SIZE + BANNER_HEIGHT), (10, 10, 10))
    canvas.paste(Image.fromarray(image), (0, BANNER_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    success = bool(sample["success_once"])
    color = (65, 215, 115) if success else (255, 105, 90)
    status = "SUCCESS" if success else "FAILED"
    mode = str(sample.get("mode") or "unclassified").replace("_", " ")
    held = frame_index > int(sample["last_simulation_step"])
    step = min(frame_index, int(sample["last_simulation_step"]))
    draw.text((9, 5), f"seed {sample['policy_seed']} | {status}", fill=color, font=_font(16, bold=True))
    draw.text(
        (9, 34),
        f"{mode} | step {step}" + (" | HELD" if held else ""),
        fill=(225, 225, 225),
        font=_font(13),
    )
    return np.asarray(canvas)


def _load_policy(config: Path, checkpoint: Path) -> tuple[dict, Any, dict[str, int]]:
    train_cfg = load_train_cfg(config)
    train_cfg["seed"] = ENVIRONMENT_SEED
    train_cfg["env"]["num_envs"] = 1
    seed_everything(POLICY_SEED)
    loader, close, _ = build_env("auto", train_cfg, "cuda:0", checkpoint_evaluation=True)
    try:
        observations = loader.get_observations()
        dimensions = {
            key: int(observations[key].shape[-1])
            for key in ("policy", "critic")
            if key in observations
        }
        runner = OnPolicyRunner(env=loader, train_cfg=train_cfg, log_dir=None, device="cuda:0")
        runner.load(str(checkpoint), load_optimizer=False, map_location="cuda:0")
        runner.eval_mode()
        policy = runner.get_inference_policy(device="cuda:0")
    finally:
        close()
    return train_cfg, policy, dimensions


def _rollout(
    env: Any,
    task: Any,
    policy: Any,
    expected_dimensions: dict[str, int],
    task_kind: str,
    action_chunk_size: int,
    policy_seed: int,
    sampler: str,
) -> dict[str, Any]:
    with torch.inference_mode():
        observations = env.reset(seed=ENVIRONMENT_SEED).to("cuda:0")
    feature_slices = None
    tie_count = 0
    if task_kind == "stackcube":
        observations, feature_slices, tie_count = _symmetrize_stack_nearest_ties(
            observations, task, feature_slices
        )
    observations, adaptation = _adapt_observations(observations, expected_dimensions, "neutral")
    if task_kind == "stackcube":
        adaptation += "+symmetrize_nearest_cube_ties"

    seed_everything(policy_seed)
    frames = [_rgb_frame(env.render()).copy()]
    episode_return = 0.0
    success_once = False
    first_success_step: int | None = None
    mode: str | None = None
    physical_step = 0
    horizon = int(env.max_episode_length)
    base_action_dim = int(env.num_actions)
    previous_yaw = _yaw_from_quaternion(task.tee.pose.q).clone() if task_kind == "pusht" else None
    total_rotation = torch.zeros(1, device=env.device) if task_kind == "pusht" else None

    env.begin_action_chunk()
    try:
        while physical_step < horizon and not success_once:
            with torch.inference_mode():
                actions = policy(observations, diffusion_sampler=sampler)
            chunks = _reshape_action_chunks(
                actions.to(env.device),
                num_rollouts=1,
                action_chunk_size=action_chunk_size,
                environment_action_dim=base_action_dim,
            )
            next_observations = None
            for chunk_step in range(action_chunk_size):
                if physical_step >= horizon:
                    break
                with torch.inference_mode():
                    next_observations, rewards, _, _ = env.step(chunks[:, chunk_step])
                physical_step += 1
                episode_return += float(rewards[0].item())
                frames.append(_rgb_frame(env.render()).copy())

                if task_kind == "pusht":
                    assert previous_yaw is not None and total_rotation is not None
                    current_yaw = _yaw_from_quaternion(task.tee.pose.q)
                    total_rotation += torch.atan2(
                        torch.sin(current_yaw - previous_yaw),
                        torch.cos(current_yaw - previous_yaw),
                    )
                    previous_yaw = current_yaw

                info = task.evaluate()
                if bool(info["success"][0].item()):
                    success_once = True
                    first_success_step = physical_step
                    if task_kind == "stackcube":
                        if bool(info["success_B_on_A"][0].item()):
                            mode = "blue_on_red"
                        elif bool(info["success_A_on_B"][0].item()):
                            mode = "red_on_blue"
                    else:
                        assert total_rotation is not None
                        mode = "counter_clockwise" if total_rotation[0] > 0 else "clockwise"
                    break

            if success_once:
                break
            if next_observations is None:
                raise RuntimeError("A policy decision executed no physical action.")
            observations = next_observations.to("cuda:0")
            if task_kind == "stackcube":
                observations, feature_slices, _ = _symmetrize_stack_nearest_ties(
                    observations, task, feature_slices
                )
            observations, current_adaptation = _adapt_observations(
                observations, expected_dimensions, "neutral"
            )
            if task_kind == "stackcube":
                current_adaptation += "+symmetrize_nearest_cube_ties"
            if current_adaptation != adaptation:
                raise RuntimeError("Observation adaptation changed during rollout.")

        if mode is None and task_kind == "pusht" and total_rotation is not None:
            if abs(float(total_rotation[0].item())) > 1e-6:
                mode = "counter_clockwise" if total_rotation[0] > 0 else "clockwise"
        if mode is None and task_kind == "stackcube":
            red_z = float(task.cubeA.pose.p[0, 2].item())
            blue_z = float(task.cubeB.pose.p[0, 2].item())
            if blue_z > red_z + 0.04:
                mode = "blue_on_red"
            elif red_z > blue_z + 0.04:
                mode = "red_on_blue"
    finally:
        with torch.inference_mode():
            env.abort_action_chunk()

    last_step = len(frames) - 1
    target_length = horizon + 1 + FINAL_HOLD_FRAMES
    frames.extend([frames[-1]] * max(0, target_length - len(frames)))
    return {
        "policy_seed": policy_seed,
        "environment_seed": ENVIRONMENT_SEED,
        "success_once": success_once,
        "first_success_step": first_success_step,
        "mode": mode,
        "episode_return_until_stop": episode_return,
        "last_simulation_step": last_step,
        "initial_symmetrized_nearest_tie_count": tie_count,
        "observation_adaptation": adaptation,
        "frames": frames,
    }


def _write_outputs(prefix: Path, samples: list[dict[str, Any]]) -> None:
    columns = min(4, len(samples))
    rows = math.ceil(len(samples) / columns)
    blank = np.zeros((TILE_SIZE + BANNER_HEIGHT, TILE_SIZE, 3), dtype=np.uint8)
    frame_count = max(len(sample["frames"]) for sample in samples)
    grids = []
    raw_trajectories = []
    for sample in samples:
        trajectory = list(sample["frames"])
        trajectory.extend([trajectory[-1]] * (frame_count - len(trajectory)))
        raw_trajectories.append(trajectory)
    for frame_index in range(frame_count):
        tiles = [_label(sample["frames"][min(frame_index, len(sample["frames"]) - 1)], sample, frame_index) for sample in samples]
        tiles.extend([blank] * (rows * columns - len(tiles)))
        grids.append(
            np.concatenate(
                [np.concatenate(tiles[row * columns : (row + 1) * columns], axis=1) for row in range(rows)],
                axis=0,
            )
        )
    prefix.parent.mkdir(parents=True, exist_ok=True)
    media.write_video(prefix.with_name(prefix.name + "_grid.mp4"), grids, fps=FPS)
    media.write_video(
        prefix.with_name(prefix.name + "_overlay.mp4"),
        _overlay_trajectories(raw_trajectories),
        fps=FPS,
    )
    Image.fromarray(grids[-1]).save(prefix.with_name(prefix.name + "_final.png"))


def main() -> None:
    args = parse_args()
    if args.num_samples < 1:
        raise ValueError("--num-samples must be positive")
    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    train_cfg, policy, expected_dimensions = _load_policy(args.config, args.checkpoint)
    task_kind = "stackcube" if args.task_id.startswith("StackCube") else "pusht"
    eval_cfg = copy.deepcopy(train_cfg)
    eval_cfg["seed"] = ENVIRONMENT_SEED
    eval_cfg["env"].update(
        task_id=args.task_id,
        num_envs=1,
        reward_mode="dense",
        ignore_terminations=True,
        record_metrics=False,
        auto_reset=False,
        render_mode="rgb_array",
        render_backend="sapien_cuda",
    )
    if args.test_block_yaw_degrees is not None:
        if task_kind != "pusht":
            raise ValueError("Block yaw override is only valid for PushT.")
        env_kwargs = dict(eval_cfg["env"].get("env_kwargs") or {})
        env_kwargs["test_block_yaw"] = math.radians(args.test_block_yaw_degrees)
        eval_cfg["env"]["env_kwargs"] = env_kwargs

    env, close, backend = build_env("auto", eval_cfg, "cuda:0", checkpoint_evaluation=True)
    action_chunk_size = resolve_action_chunk_size(train_cfg["policy"].get("action_chunk_size", 1))
    task = _find_task_env(env, task_kind)
    try:
        samples = []
        policy_seeds = args.policy_seeds or list(
            range(args.policy_seed_start, args.policy_seed_start + args.num_samples)
        )
        for policy_seed in policy_seeds:
            print(f"Rendering {args.task_id}, policy seed {policy_seed}...", flush=True)
            samples.append(
                _rollout(
                    env,
                    task,
                    policy,
                    expected_dimensions,
                    task_kind,
                    action_chunk_size,
                    policy_seed,
                    args.sampler,
                )
            )
    finally:
        close()

    _write_outputs(args.output_prefix, samples)
    serializable = [{key: value for key, value in sample.items() if key != "frames"} for sample in samples]
    successes = sum(bool(sample["success_once"]) for sample in samples)
    mode_counts: dict[str, int] = {}
    for sample in samples:
        mode = str(sample.get("mode") or "unclassified")
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
    metadata = {
        "schema_version": 1,
        "task_id": args.task_id,
        "checkpoint": str(args.checkpoint.resolve()),
        "config": str(args.config.resolve()),
        "backend": backend,
        "action_chunk_size": action_chunk_size,
        "environment_seed": ENVIRONMENT_SEED,
        "policy_seeds": policy_seeds,
        "eval_sampling": args.sampler,
        "test_block_yaw_degrees": args.test_block_yaw_degrees,
        "success_count": successes,
        "success_rate": successes / len(samples),
        "mode_counts": mode_counts,
        "final_frame_behavior": "hold first success frame or final horizon frame; never show reset",
        "samples": serializable,
    }
    args.output_prefix.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
