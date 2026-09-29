#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import numpy as np
import os
import pathlib
import sys
import torch
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.benchmark_utils import seed_everything  # ruff: ignore[module-import-not-at-top-of-file]
from examples.training_utils import build_env, load_train_cfg  # ruff: ignore[module-import-not-at-top-of-file]
from rsl_rl.runners import OnPolicyRunner  # ruff: ignore[module-import-not-at-top-of-file]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render MuJoCo Playground checkpoint samples to an MP4 mosaic."
    )
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--metadata", type=pathlib.Path, default=None)
    parser.add_argument("--trajectory-output", type=pathlib.Path, default=None)
    parser.add_argument("--trajectory-data", type=pathlib.Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--policy-seed", type=int, default=20_000)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--camera", type=str, default=None)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-policy-steps", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--grid-columns", type=int, default=4)
    parser.add_argument("--impl", choices=("warp", "jax", "cpp"), default=None)
    parser.add_argument(
        "--eval-sampling",
        "--diffusion-sampler",
        dest="eval_sampling",
        choices=("sde", "ode", "gaussian_mean", "beta_mean"),
        default="gaussian_mean",
        help=(
            "Diffusion sampler used to render the policy. The legacy "
            "--diffusion-sampler spelling remains accepted."
        ),
    )
    parser.add_argument(
        "--use-prior-mean",
        action="store_true",
        help="Initialize the rendered diffusion chain at the prior mean.",
    )
    parser.add_argument(
        "--foreground-only",
        action="store_true",
        help="Render only MuJoCo visual geom group 2 on a floor-free background.",
    )
    return parser.parse_args(argv)


def _rgb_frame(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    frame = np.asarray(value)
    if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
        raise ValueError(f"Expected an RGB(A) frame, got shape {frame.shape}.")
    frame = frame[..., :3]
    if np.issubdtype(frame.dtype, np.floating):
        scale = 255.0 if float(frame.max()) <= 1.0 else 1.0
        frame = np.clip(frame * scale, 0.0, 255.0)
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


def _trajectory_statistics(
    centers_of_mass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if centers_of_mass.ndim != 3 or centers_of_mass.shape[-1] != 3:
        raise ValueError(
            "Center-of-mass trajectory must have shape [time, samples, 3]."
        )
    xy = centers_of_mass[..., :2]
    path_lengths = np.linalg.norm(np.diff(xy, axis=0), axis=-1).sum(axis=0)
    displacements = np.linalg.norm(xy[-1] - xy[0], axis=-1)
    return path_lengths, displacements


def _write_trajectory_plot(
    output: pathlib.Path,
    centers_of_mass: np.ndarray,
    episode_returns: np.ndarray,
) -> None:
    import matplotlib.pyplot as plt

    _, displacements = _trajectory_statistics(centers_of_mass)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, 8), dpi=160)
    colors = plt.colormaps["tab20"].resampled(centers_of_mass.shape[1])
    for index in range(centers_of_mass.shape[1]):
        xy = centers_of_mass[:, index, :2]
        color = colors(index)
        axis.plot(
            xy[:, 0],
            xy[:, 1],
            color=color,
            linewidth=1.8,
            alpha=0.9,
            label=(
                f"{index + 1}: return {episode_returns[index]:.1f}, "
                f"disp. {displacements[index]:.1f} m"
            ),
        )
        axis.scatter(xy[-1, 0], xy[-1, 1], color=color, s=25, zorder=3)
        axis.annotate(
            str(index + 1),
            xy[-1],
            xytext=(3, 3),
            textcoords="offset points",
            fontsize=7,
            color=color,
        )
    start = centers_of_mass[0, 0, :2]
    axis.scatter(
        start[0],
        start[1],
        color="black",
        marker="*",
        s=90,
        zorder=4,
        label="shared start",
    )
    axis.set(
        title="HumanoidWalk ODE samples: top-down center-of-mass trajectories",
        xlabel="World x (m)",
        ylabel="World y (m)",
    )
    axis.set_aspect("equal", adjustable="datalim")
    axis.grid(True, alpha=0.25)
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        fontsize=7,
        frameon=False,
    )
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def render(args: argparse.Namespace) -> dict[str, Any]:
    for name in (
        "fps",
        "height",
        "width",
        "frame_stride",
        "num_samples",
        "grid_columns",
    ):
        if int(getattr(args, name)) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if args.max_policy_steps is not None and args.max_policy_steps < 1:
        raise ValueError("--max-policy-steps must be positive when provided.")
    os.environ.setdefault("MUJOCO_GL", "egl")
    if torch.device(args.device).type == "cpu":
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
    else:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    train_cfg = load_train_cfg(args.config)
    train_cfg["seed"] = int(args.seed)
    env_cfg = train_cfg.setdefault("env", {})
    env_cfg.update(
        num_envs=int(args.num_samples),
        full_reset=False,
        collect_step_metrics=False,
        warp_graph_mode="none",
    )
    env_cfg["warp_kernel_cache_dir"] = str(
        pathlib.Path(os.environ.get("TMPDIR", "/tmp"))
        / "da-mdp-mujoco-render-warp"
    )
    if args.num_samples > 1:
        # Repeat one environment seed across the batch so the only source of
        # diversity is the policy's independently sampled diffusion prior.
        env_cfg["repeated_seed_group_size"] = 1
    if args.impl is not None:
        env_cfg["impl"] = args.impl

    seed_everything(int(args.policy_seed))
    env, close_fn, backend = build_env("auto", train_cfg, args.device)
    try:
        runner = OnPolicyRunner(
            env=env,
            train_cfg=train_cfg,
            log_dir=None,
            device=args.device,
        )
        env = runner.env
        runner.load(
            str(args.checkpoint),
            load_optimizer=False,
            map_location=args.device,
        )
        runner.eval_mode()
        seed_everything(int(args.policy_seed))
        policy = runner.get_inference_policy(device=args.device)
        obs = env.get_observations().to(args.device)

        scene_option = None
        if args.foreground_only:
            import mujoco

            scene_option = mujoco.MjvOption()
            scene_option.geomgroup[:] = 0
            scene_option.geomgroup[2] = 1

        def render_samples() -> list[np.ndarray]:
            if args.num_samples == 1:
                values = [
                    env.render(
                        height=args.height,
                        width=args.width,
                        camera=args.camera,
                        scene_option=scene_option,
                    )
                ]
            else:
                values = env.render_many(
                    height=args.height,
                    width=args.width,
                    camera=args.camera,
                    scene_option=scene_option,
                )
            return [_rgb_frame(value) for value in values]

        sample_frames = render_samples()
        initial_frame = _tile_frames(sample_frames, args.grid_columns)
        sample_centers = env.centers_of_mass().detach().cpu().numpy()
        center_of_mass_frames = [sample_centers.copy()]
        episode_returns = torch.zeros(args.num_samples, dtype=torch.float64)
        episode_lengths = torch.zeros(args.num_samples, dtype=torch.long)
        episode_ended = torch.zeros(args.num_samples, dtype=torch.bool)
        active = torch.ones(args.num_samples, dtype=torch.bool)
        environment_steps_per_policy_step = int(
            getattr(env, "environment_steps_per_policy_step", 1)
        )
        maximum_policy_steps = math.ceil(
            int(env.max_episode_length) / environment_steps_per_policy_step
        )
        if args.max_policy_steps is not None:
            maximum_policy_steps = min(
                maximum_policy_steps,
                int(args.max_policy_steps),
            )
        import imageio_ffmpeg
        import mediapy as media

        args.output.parent.mkdir(parents=True, exist_ok=True)
        media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
        num_frames = 1
        with media.VideoWriter(
            args.output,
            initial_frame.shape[:2],
            fps=args.fps,
        ) as video_writer:
            video_writer.add_image(initial_frame)
            for policy_step in range(maximum_policy_steps):
                with torch.inference_mode():
                    if hasattr(runner.alg.policy, "sample_chain"):
                        actions = policy(
                            obs,
                            diffusion_sampler=args.eval_sampling,
                            use_prior_mean=args.use_prior_mean,
                        )
                    else:
                        actions = policy(obs)
                    if train_cfg["algorithm"].get("scale_actions", False):
                        upper = float(
                            train_cfg["algorithm"].get("action_upper_bound", 1.0)
                        )
                        lower = float(
                            train_cfg["algorithm"].get("action_lower_bound", -1.0)
                        )
                        actions = (
                            actions * (upper - lower) / 2.0
                            + (upper + lower) / 2.0
                        )
                    obs, rewards, dones, extras = env.step(actions.to(env.device))
                obs = obs.to(args.device)
                rewards_cpu = rewards.detach().cpu().to(dtype=torch.float64)
                episode_returns[active] += rewards_cpu[active]
                action_chunk_steps = extras.get("action_chunk_steps")
                if action_chunk_steps is None:
                    step_lengths = torch.ones(args.num_samples, dtype=torch.long)
                else:
                    step_lengths = torch.as_tensor(action_chunk_steps).detach().cpu()
                    step_lengths = step_lengths.to(dtype=torch.long).reshape(-1)
                    if step_lengths.numel() == 1:
                        step_lengths = step_lengths.expand(args.num_samples)
                episode_lengths[active] += step_lengths[active]
                dones_cpu = dones.detach().cpu().bool()
                just_ended = active & dones_cpu
                episode_ended |= just_ended
                active &= ~dones_cpu
                current_centers = env.centers_of_mass().detach().cpu().numpy()
                sample_centers[active.numpy()] = current_centers[active.numpy()]
                center_of_mass_frames.append(sample_centers.copy())
                if (policy_step + 1) % args.frame_stride == 0:
                    current_frames = render_samples()
                    for index in range(args.num_samples):
                        if active[index]:
                            sample_frames[index] = current_frames[index]
                    video_writer.add_image(
                        _tile_frames(sample_frames, args.grid_columns)
                    )
                    num_frames += 1
                if not bool(active.any()):
                    break

        center_of_mass_trajectory = np.stack(center_of_mass_frames)
        path_lengths, displacements = _trajectory_statistics(
            center_of_mass_trajectory
        )
        if args.trajectory_output is not None:
            _write_trajectory_plot(
                args.trajectory_output,
                center_of_mass_trajectory,
                episode_returns.numpy(),
            )
        if args.trajectory_data is not None:
            args.trajectory_data.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.trajectory_data,
                center_of_mass=center_of_mass_trajectory,
                episode_returns=episode_returns.numpy(),
                episode_lengths=episode_lengths.numpy(),
            )
        result = {
            "schema_version": 1,
            "backend": backend,
            "checkpoint": str(args.checkpoint.resolve()),
            "video": str(args.output.resolve()),
            "seed": int(args.seed),
            "policy_seed": int(args.policy_seed),
            "eval_sampling": args.eval_sampling,
            "diffusion_sampler": args.eval_sampling,
            "use_prior_mean": bool(args.use_prior_mean),
            "foreground_only": bool(args.foreground_only),
            "num_samples": int(args.num_samples),
            "grid_columns": min(int(args.grid_columns), int(args.num_samples)),
            "identical_environment_initialization": args.num_samples > 1,
            "episode_returns": episode_returns.tolist(),
            "episode_lengths": episode_lengths.tolist(),
            "episodes_ended": episode_ended.tolist(),
            "mean_episode_return": float(episode_returns.mean().item()),
            "num_frames": num_frames,
            "fps": int(args.fps),
            "cell_height": int(args.height),
            "cell_width": int(args.width),
            "video_height": int(initial_frame.shape[0]),
            "video_width": int(initial_frame.shape[1]),
            "camera": args.camera,
            "maximum_policy_steps": maximum_policy_steps,
            "center_of_mass_path_lengths": path_lengths.tolist(),
            "center_of_mass_displacements": displacements.tolist(),
            "final_center_of_mass_xy": center_of_mass_trajectory[-1, :, :2].tolist(),
            "trajectory_output": (
                None
                if args.trajectory_output is None
                else str(args.trajectory_output.resolve())
            ),
            "trajectory_data": (
                None
                if args.trajectory_data is None
                else str(args.trajectory_data.resolve())
            ),
        }
        if args.num_samples == 1:
            result.update(
                episode_return=float(episode_returns[0].item()),
                episode_length=int(episode_lengths[0].item()),
                episode_ended=bool(episode_ended[0].item()),
                height=int(args.height),
                width=int(args.width),
            )
        if args.metadata is not None:
            args.metadata.parent.mkdir(parents=True, exist_ok=True)
            args.metadata.write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return result
    finally:
        close_fn()


def main(argv: list[str] | None = None) -> None:
    print(json.dumps(render(parse_args(argv)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
