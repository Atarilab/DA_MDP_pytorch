#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import numpy as np
import pathlib
import sys
import torch
from collections.abc import Mapping
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.benchmark_utils import seed_everything  # ruff: ignore[module-import-not-at-top-of-file]
from examples.evaluate import apply_episode_length_override  # ruff: ignore[module-import-not-at-top-of-file]
from examples.training_utils import build_env, load_train_cfg  # ruff: ignore[module-import-not-at-top-of-file]
from examples.maniskill_policy_sampling import resolve_sampling, sample_action  # noqa: E402 -- repository path is configured above.
from rsl_rl.runners import OnPolicyRunner  # ruff: ignore[module-import-not-at-top-of-file]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Render fixed-environment ManiSkill policy samples to an MP4 "
            "mosaic. Policy seeds vary while the environment seed is held fixed."
        )
    )
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument(
        "--task-id",
        type=str,
        default=None,
        help="Optional evaluation-task override, e.g. a deterministic symmetric test task.",
    )
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument(
        "--overlay-output",
        type=pathlib.Path,
        default=None,
        help="Optional MP4 where fixed-seed samples are alpha-averaged into one frame.",
    )
    parser.add_argument("--metadata", type=pathlib.Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--policy-seed", type=int, default=20_000)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--grid-columns", type=int, default=4)
    parser.add_argument(
        "--episode-length",
        type=int,
        default=None,
        help="Optional rendering-only episode horizon override.",
    )
    parser.add_argument(
        "--test-block-yaw-degrees",
        type=float,
        default=None,
        help=(
            "Optional PushTSymmetricTest-v1 block yaw in degrees. The robot, "
            "block position, and goal remain fixed."
        ),
    )
    parser.add_argument(
        "--eval-sampling",
        "--diffusion-sampler",
        dest="eval_sampling",
        choices=("sde", "ode", "gaussian_mean", "beta_mean", "gaussian", "mean", "auto"),
        default="gaussian_mean",
    )
    parser.add_argument(
        "--use-prior-mean",
        action="store_true",
        help="Initialize the rendered diffusion chain at the prior mean.",
    )
    parser.add_argument("--fps", type=int, default=20)
    return parser.parse_args(argv)


def _first_leaf(value: Any) -> Any:
    while isinstance(value, Mapping):
        if not value:
            raise ValueError("Render output mapping is empty.")
        value = value[sorted(value)[0]]
    return value


def _rgb_frame(value: Any) -> np.ndarray:
    value = _first_leaf(value)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    frame = np.asarray(value)
    while frame.ndim > 3:
        frame = frame[0]
    if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
        raise ValueError(f"Expected an RGB(A) frame, got shape {frame.shape}.")
    frame = frame[..., :3]
    if np.issubdtype(frame.dtype, np.floating):
        frame = np.clip(frame * (255.0 if float(frame.max()) <= 1.0 else 1.0), 0.0, 255.0)
    return frame.astype(np.uint8, copy=False)


def _tile_frames(frames: list[np.ndarray], columns: int) -> np.ndarray:
    if not frames:
        raise ValueError("At least one frame is required for a mosaic.")
    if columns < 1:
        raise ValueError("Mosaic columns must be positive.")
    frames = [_rgb_frame(frame) for frame in frames]
    height, width, channels = frames[0].shape
    if any(frame.shape != (height, width, channels) for frame in frames):
        raise ValueError("All mosaic frames must have the same shape.")
    if len(frames) == 1:
        return frames[0]
    columns = min(columns, len(frames))
    rows = math.ceil(len(frames) / columns)
    mosaic = np.zeros((rows * height, columns * width, channels), dtype=np.uint8)
    for index, frame in enumerate(frames):
        row, column = divmod(index, columns)
        mosaic[
            row * height : (row + 1) * height,
            column * width : (column + 1) * width,
        ] = frame
    return mosaic


def _tile_trajectories(
    trajectories: list[list[np.ndarray]],
    columns: int,
) -> list[np.ndarray]:
    if not trajectories or any(not trajectory for trajectory in trajectories):
        raise ValueError("Every mosaic sample must contain at least one frame.")
    maximum_frames = max(len(trajectory) for trajectory in trajectories)
    return [
        _tile_frames(
            [trajectory[min(frame_index, len(trajectory) - 1)] for trajectory in trajectories],
            columns,
        )
        for frame_index in range(maximum_frames)
    ]


def _overlay_trajectories(trajectories: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Alpha-average synchronized rollouts over their shared fixed background."""
    if not trajectories or any(not trajectory for trajectory in trajectories):
        raise ValueError("Every overlay sample must contain at least one frame.")
    maximum_frames = max(len(trajectory) for trajectory in trajectories)
    overlays: list[np.ndarray] = []
    for frame_index in range(maximum_frames):
        synchronized = [
            _rgb_frame(trajectory[min(frame_index, len(trajectory) - 1)])
            for trajectory in trajectories
        ]
        if any(frame.shape != synchronized[0].shape for frame in synchronized):
            raise ValueError("All overlay frames must have the same shape.")
        mean_frame = np.mean(np.stack(synchronized, axis=0), axis=0)
        overlays.append(np.rint(mean_frame).astype(np.uint8))
    return overlays


def _frame_after_step(env: Any, dones: torch.Tensor, extras: Mapping[str, Any]) -> tuple[np.ndarray, bool]:
    """Use the pre-reset terminal scene when the current episode ended."""
    terminal_render = extras.get("terminal_render")
    used_terminal_render = bool(dones.reshape(-1)[0].item()) and terminal_render is not None
    render_output = terminal_render if used_terminal_render else env.render()
    return _rgb_frame(render_output), used_terminal_render


def _frames_after_step(
    env: Any,
    dones: torch.Tensor,
    extras: Mapping[str, Any],
) -> tuple[list[np.ndarray], bool]:
    """Return one frame per executed physical action, including within chunks."""
    chunk_renders = extras.get("action_chunk_renders")
    chunk_active = extras.get("action_chunk_active")
    if chunk_renders is None and chunk_active is None:
        frame, used_terminal_render = _frame_after_step(env, dones, extras)
        return [frame], used_terminal_render
    if chunk_renders is None or chunk_active is None:
        raise ValueError(
            "Chunked render extras must contain both `action_chunk_renders` "
            "and `action_chunk_active`."
        )
    active = torch.as_tensor(chunk_active, dtype=torch.bool)
    if active.ndim != 2 or active.shape[1] != 1:
        raise ValueError(
            "Fixed-seed rendering expects action-chunk activity with shape "
            f"(chunk_size, 1), got {tuple(active.shape)}."
        )
    if len(chunk_renders) != active.shape[0]:
        raise ValueError(
            "Action-chunk render count does not match its active mask: "
            f"{len(chunk_renders)} != {active.shape[0]}."
        )
    frames = [
        _rgb_frame(chunk_renders[index])
        for index in range(active.shape[0])
        if bool(active[index, 0].item())
    ]
    if not frames:
        raise ValueError("An action chunk must execute at least one physical step.")
    used_terminal_render = bool(dones.reshape(-1)[0].item()) and extras.get("terminal_render") is not None
    return frames, used_terminal_render


def render(args: argparse.Namespace) -> dict[str, Any]:
    if args.fps < 1:
        raise ValueError("--fps must be positive.")
    if args.num_samples < 1:
        raise ValueError("--num-samples must be positive.")
    if args.grid_columns < 1:
        raise ValueError("--grid-columns must be positive.")
    train_cfg = load_train_cfg(args.config)
    train_cfg["seed"] = int(args.seed)
    env_cfg = train_cfg.setdefault("env", {})
    episode_length_override = apply_episode_length_override(
        env_cfg,
        getattr(args, "episode_length", None),
    )
    if args.task_id is not None:
        env_cfg["task_id"] = args.task_id
    test_block_yaw_degrees = getattr(args, "test_block_yaw_degrees", None)
    if test_block_yaw_degrees is not None:
        test_block_yaw_degrees = float(test_block_yaw_degrees)
        if not math.isfinite(test_block_yaw_degrees):
            raise ValueError("`test_block_yaw_degrees` must be finite.")
        if env_cfg.get("task_id") != "PushTSymmetricTest-v1":
            raise ValueError(
                "`--test-block-yaw-degrees` requires --task-id PushTSymmetricTest-v1."
            )
        env_kwargs = dict(env_cfg.get("env_kwargs") or {})
        env_kwargs["test_block_yaw"] = math.radians(test_block_yaw_degrees)
        env_cfg["env_kwargs"] = env_kwargs
    env_cfg.update(
        num_envs=1,
        render_mode="rgb_array",
        render_backend="sapien_cuda",
        record_metrics=True,
        auto_reset=False,
        capture_terminal_render=True,
    )
    seed_everything(int(args.policy_seed))
    env, close_fn, backend = build_env("auto", train_cfg, args.device, checkpoint_evaluation=True)
    try:
        runner = OnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=None, device=args.device)
        env = runner.env
        runner.load(str(args.checkpoint), load_optimizer=False, map_location=args.device)
        runner.eval_mode()
        policy = runner.alg.policy
        sampling = resolve_sampling(policy, args.eval_sampling)
        enable_substep_renders = getattr(env, "set_capture_action_chunk_renders", None)
        if callable(enable_substep_renders):
            enable_substep_renders(True)
        environment_steps_per_policy_step = int(
            getattr(env, "environment_steps_per_policy_step", 1)
        )
        maximum_policy_steps = math.ceil(
            int(env.max_episode_length) / environment_steps_per_policy_step
        )
        trajectories: list[list[np.ndarray]] = []
        sample_results: list[dict[str, Any]] = []
        for sample_index in range(args.num_samples):
            policy_seed = int(args.policy_seed) + sample_index
            seed_everything(policy_seed)
            # ManiSkill controller reset buffers can be inference tensors;
            # reset them inside inference mode just like the training loop's
            # automatic episode resets.
            with torch.inference_mode():
                obs = env.reset(seed=int(args.seed)).to(args.device)
            frames = [_rgb_frame(env.render())]
            episode_return = 0.0
            episode_length = 0
            terminated = False
            held_terminal_frame = False

            for _ in range(maximum_policy_steps):
                with torch.inference_mode():
                    actions = sample_action(policy, obs, sampling, use_prior_mean=args.use_prior_mean)
                    obs, rewards, dones, extras = env.step(actions.to(env.device))
                obs = obs.to(args.device)
                step_frames, used_terminal_render = _frames_after_step(env, dones, extras)
                frames.extend(step_frames)
                held_terminal_frame |= used_terminal_render
                episode_return += float(rewards[0].item())
                action_chunk_steps = extras.get("action_chunk_steps")
                episode_length += (
                    1
                    if action_chunk_steps is None
                    else int(torch.as_tensor(action_chunk_steps).reshape(-1)[0].item())
                )
                if bool(dones[0].item()):
                    terminated = True
                    break

            if trajectories and not np.array_equal(frames[0], trajectories[0][0]):
                raise RuntimeError(
                    "Fixed-seed ManiSkill samples did not start from the same rendered state."
                )
            trajectories.append(frames)
            sample_results.append(
                {
                    "sample_index": sample_index,
                    "environment_seed": int(args.seed),
                    "policy_seed": policy_seed,
                    "episode_return": episode_return,
                    "episode_length": episode_length,
                    "episode_ended": terminated,
                    "held_terminal_frame": held_terminal_frame,
                    "num_frames": len(frames),
                }
            )

        import imageio_ffmpeg
        import mediapy as media

        frames = _tile_trajectories(trajectories, args.grid_columns)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        media.write_video(args.output, frames, fps=args.fps)
        if args.overlay_output is not None:
            args.overlay_output.parent.mkdir(parents=True, exist_ok=True)
            media.write_video(
                args.overlay_output,
                _overlay_trajectories(trajectories),
                fps=args.fps,
            )
        result = {
            "schema_version": 1,
            "backend": backend,
            "checkpoint": str(args.checkpoint.resolve()),
            "video": str(args.output.resolve()),
            "overlay_video": (
                None if args.overlay_output is None else str(args.overlay_output.resolve())
            ),
            "seed": int(args.seed),
            "policy_seed": int(args.policy_seed),
            "fixed_environment_seed": int(args.seed),
            "task_id": str(env_cfg.get("task_id")),
            "test_block_yaw_degrees": test_block_yaw_degrees,
            "num_samples": int(args.num_samples),
            "grid_columns": min(int(args.grid_columns), int(args.num_samples)),
            "eval_sampling": str(args.eval_sampling),
            "diffusion_sampler": str(args.eval_sampling),
            "use_prior_mean": bool(args.use_prior_mean),
            "episode_length_override": episode_length_override,
            "num_frames": len(frames),
            "fps": int(args.fps),
            "samples": sample_results,
        }
        if args.num_samples == 1:
            result.update(
                episode_return=sample_results[0]["episode_return"],
                episode_length=sample_results[0]["episode_length"],
                episode_ended=sample_results[0]["episode_ended"],
            )
        if args.metadata is not None:
            args.metadata.parent.mkdir(parents=True, exist_ok=True)
            args.metadata.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return result
    finally:
        close_fn()


def main(argv: list[str] | None = None) -> None:
    result = render(parse_args(argv))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
