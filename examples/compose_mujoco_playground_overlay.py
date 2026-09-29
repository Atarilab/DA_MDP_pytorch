#!/usr/bin/env python3
"""Compose a common-scene motion overlay from a fixed-seed rollout mosaic."""

from __future__ import annotations

import argparse
import contextlib
import html
import json
import numpy as np
import pathlib
from collections.abc import Iterator
from typing import Any

import imageio_ffmpeg
import mediapy as media
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

PANEL_WIDTH = 720
PANEL_HEIGHT = 608
HEADER_HEIGHT = 68
COLORS = (
    (76, 120, 168),
    (237, 95, 114),
    (39, 138, 56),
    (208, 183, 43),
    (88, 186, 216),
    (173, 52, 120),
    (151, 151, 151),
    (240, 122, 36),
)
STATIC_POLICY_STEPS = (0, 200, 400, 600, 800, 1000)
STATIC_OPACITIES = (0.24, 0.42, 0.56, 0.70, 0.84, 1.0)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-video", type=pathlib.Path, required=True)
    parser.add_argument("--trajectory-data", type=pathlib.Path, required=True)
    parser.add_argument("--rollout-metadata", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--ghost-stride", type=int, default=10)
    parser.add_argument("--ghost-window", type=int, default=80)
    return parser.parse_args(argv)


def _font(size: int, *, bold: bool = False) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = pathlib.Path("/usr/share/fonts/truetype/dejavu") / name
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _video_frames(path: pathlib.Path) -> tuple[dict[str, Any], Iterator[np.ndarray]]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    width, height = metadata["size"]

    def frames() -> Iterator[np.ndarray]:
        for raw in reader:
            yield np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)

    return metadata, frames()


def _split_grid(
    frame: np.ndarray,
    *,
    num_samples: int,
    columns: int,
    cell_height: int,
    cell_width: int,
) -> list[np.ndarray]:
    rows = (num_samples + columns - 1) // columns
    expected = (rows * cell_height, columns * cell_width, 3)
    if frame.shape != expected:
        raise ValueError(f"Expected rollout-grid shape {expected}, got {frame.shape}.")
    return [
        frame[
            (index // columns) * cell_height : (index // columns + 1) * cell_height,
            (index % columns) * cell_width : (index % columns + 1) * cell_width,
        ]
        for index in range(num_samples)
    ]


def _body_cutout(cell: np.ndarray, color: tuple[int, int, int]) -> Image.Image:
    """Extract MuJoCo visual-group pixels from a white-background render."""
    rgb = cell.astype(np.float32)
    mask = np.max(255.0 - rgb, axis=-1) > 5.0
    mask = ndimage.binary_closing(mask, structure=np.ones((2, 2), dtype=bool))
    labels, count = ndimage.label(mask)
    if count:
        sizes = ndimage.sum(mask, labels, range(1, count + 1))
        keep = np.zeros(count + 1, dtype=bool)
        keep[1:] = sizes >= 4
        mask = keep[labels]
    ys, xs = np.nonzero(mask)
    if not len(xs):
        raise RuntimeError("No foreground robot pixels were detected.")
    margin = 3
    left = max(0, int(xs.min()) - margin)
    right = min(cell.shape[1], int(xs.max()) + margin + 1)
    top = max(0, int(ys.min()) - margin)
    bottom = min(cell.shape[0], int(ys.max()) + margin + 1)
    crop_rgb = rgb[top:bottom, left:right]
    crop_mask = mask[top:bottom, left:right]
    luminance = (0.299 * crop_rgb[..., 0] + 0.587 * crop_rgb[..., 1] + 0.114 * crop_rgb[..., 2]) / 255.0
    shade = np.clip(0.40 + 0.92 * luminance, 0.0, 1.2)
    tinted = np.clip(
        np.asarray(color, dtype=np.float32)[None, None, :] * shade[..., None],
        0.0,
        255.0,
    )
    alpha = ndimage.gaussian_filter(crop_mask.astype(np.float32), sigma=0.55)
    rgba = np.concatenate((tinted, 255.0 * alpha[..., None]), axis=-1)
    return Image.fromarray(rgba.astype(np.uint8), mode="RGBA")


def _bounds(centers: np.ndarray) -> tuple[float, float, float, float]:
    relative = centers[..., :2] - centers[0:1, :, :2]
    xy = relative.reshape(-1, 2)
    xmin, ymin = np.nanmin(xy, axis=0)
    xmax, ymax = np.nanmax(xy, axis=0)
    xmid, ymid = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    xspan = max(float(xmax - xmin) * 1.18, 5.6)
    yspan = max(float(ymax - ymin) * 1.22, 4.6)
    return (
        float(xmid - 0.5 * xspan),
        float(xmid + 0.5 * xspan),
        float(ymid - 0.5 * yspan),
        float(ymid + 0.5 * yspan),
    )


def _project(xy: np.ndarray, bounds: tuple[float, float, float, float]) -> np.ndarray:
    xmin, xmax, ymin, ymax = bounds
    nx = np.clip((xy[..., 0] - xmin) / (xmax - xmin), -0.1, 1.1)
    depth = np.clip((xy[..., 1] - ymin) / (ymax - ymin), -0.1, 1.1)
    bottom_left = np.asarray((42.0, 570.0))
    bottom_right = np.asarray((678.0, 570.0))
    top_left = np.asarray((230.0, 192.0))
    top_right = np.asarray((490.0, 192.0))
    left = bottom_left + depth[..., None] * (top_left - bottom_left)
    right = bottom_right + depth[..., None] * (top_right - bottom_right)
    return left + nx[..., None] * (right - left)


def _background(title: str, bounds: tuple[float, float, float, float]) -> Image.Image:
    array = np.zeros((PANEL_HEIGHT, PANEL_WIDTH, 4), dtype=np.uint8)
    array[:HEADER_HEIGHT, :, :3] = (247, 248, 250)
    array[:HEADER_HEIGHT, :, 3] = 255
    for row in range(HEADER_HEIGHT, PANEL_HEIGHT):
        fraction = (row - HEADER_HEIGHT) / max(1, PANEL_HEIGHT - HEADER_HEIGHT - 1)
        color = np.asarray((35, 55, 72)) * (1.0 - fraction) + np.asarray((84, 112, 131)) * fraction
        array[row, :, :3] = color.astype(np.uint8)
        array[row, :, 3] = 255
    image = Image.fromarray(array, mode="RGBA")
    draw = ImageDraw.Draw(image, "RGBA")
    grid_color = (210, 225, 234, 178)
    xmin, xmax, ymin, ymax = bounds
    for fraction in np.linspace(0.0, 1.0, 11):
        horizontal = np.asarray([[xmin, ymin + fraction * (ymax - ymin)], [xmax, ymin + fraction * (ymax - ymin)]])
        vertical = np.asarray([[xmin + fraction * (xmax - xmin), ymin], [xmin + fraction * (xmax - xmin), ymax]])
        draw.line([tuple(point) for point in _project(horizontal, bounds)], fill=grid_color, width=1)
        draw.line([tuple(point) for point in _project(vertical, bounds)], fill=grid_color, width=1)
    draw.text((14, 7), title, font=_font(20, bold=True), fill=(18, 25, 32, 255))
    draw.text((14, 43), "Samples", font=_font(12), fill=(52, 65, 78, 255))
    for index, color in enumerate(COLORS):
        x = 92 + index * 70
        draw.ellipse((x - 6, 41, x + 6, 53), fill=(*color, 255), outline=(255, 255, 255, 220), width=1)
        draw.text((x + 10, 39), str(index + 1), font=_font(12), fill=(36, 45, 54, 255))
    return image


def _draw_path(
    image: Image.Image,
    points: np.ndarray,
    color: tuple[int, int, int],
    *,
    video: bool,
) -> None:
    if len(points) < 2:
        return
    draw = ImageDraw.Draw(image, "RGBA")
    if not video:
        draw.line([tuple(point) for point in points], fill=(*color, 185), width=3)
        return
    segment_count = min(18, len(points) - 1)
    edges = np.linspace(0, len(points) - 1, segment_count + 1, dtype=int)
    for index in range(segment_count):
        start, stop = edges[index], edges[index + 1]
        alpha = int(45 + 145 * (index + 1) / segment_count)
        draw.line(
            [tuple(point) for point in points[start : stop + 1]],
            fill=(*color, alpha),
            width=3,
        )


def _place_cutout(
    image: Image.Image,
    cutout: Image.Image,
    point: np.ndarray,
    depth: float,
    opacity: float,
) -> None:
    scale = 0.58 * (1.05 - 0.30 * np.clip(depth, 0.0, 1.0))
    width = max(1, round(cutout.width * scale))
    height = max(1, round(cutout.height * scale))
    resized = cutout.resize((width, height), Image.Resampling.LANCZOS)
    if opacity < 0.999:
        alpha = np.asarray(resized.getchannel("A"), dtype=np.float32)
        resized.putalpha(Image.fromarray(np.clip(alpha * opacity, 0, 255).astype(np.uint8)))
    destination = (round(float(point[0]) - width / 2), round(float(point[1]) - height))
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    layer.paste(resized, destination, resized)
    image.alpha_composite(layer)


def _panel(
    *,
    title: str,
    centers: np.ndarray,
    bounds: tuple[float, float, float, float],
    frame_stride: int,
    current_frame_index: int,
    current_cutouts: list[Image.Image],
    history: list[tuple[int, list[Image.Image]]],
    static: bool,
    ghost_window: int,
) -> Image.Image:
    image = _background(title, bounds)
    relative = centers[..., :2] - centers[0:1, :, :2]
    policy_step = min(current_frame_index * frame_stride, relative.shape[0] - 1)
    for sample, color in enumerate(COLORS):
        projected = _project(relative[: policy_step + 1, sample], bounds)
        _draw_path(image, projected, color, video=not static)
    poses: list[tuple[float, int, Image.Image, np.ndarray, float, float]] = []
    if static:
        for opacity, (frame_index, cutouts) in zip(STATIC_OPACITIES, history, strict=True):
            step = min(frame_index * frame_stride, relative.shape[0] - 1)
            if frame_index == 0:
                sample = 6
                xy = relative[step, sample]
                depth = (xy[1] - bounds[2]) / (bounds[3] - bounds[2])
                point = _project(xy, bounds)
                poses.append((float(point[1]), sample, cutouts[sample], point, depth, opacity))
                continue
            for sample, cutout in enumerate(cutouts):
                xy = relative[step, sample]
                depth = (xy[1] - bounds[2]) / (bounds[3] - bounds[2])
                point = _project(xy, bounds)
                poses.append((float(point[1]), sample, cutout, point, depth, opacity))
    else:
        for frame_index, cutouts in history:
            age = current_frame_index - frame_index
            opacity = 0.08 + 0.32 * max(0.0, 1.0 - age / ghost_window)
            step = min(frame_index * frame_stride, relative.shape[0] - 1)
            for sample, cutout in enumerate(cutouts):
                xy = relative[step, sample]
                depth = (xy[1] - bounds[2]) / (bounds[3] - bounds[2])
                point = _project(xy, bounds)
                poses.append((float(point[1]), sample, cutout, point, depth, opacity))
        for sample, cutout in enumerate(current_cutouts):
            xy = relative[policy_step, sample]
            depth = (xy[1] - bounds[2]) / (bounds[3] - bounds[2])
            point = _project(xy, bounds)
            poses.append((float(point[1]), sample, cutout, point, depth, 0.98))
    for _, _, cutout, point, depth, opacity in sorted(poses, key=lambda value: value[0]):
        _place_cutout(image, cutout, point, depth, opacity)
    draw = ImageDraw.Draw(image, "RGBA")
    for sample, color in enumerate(COLORS):
        point = _project(relative[policy_step, sample], bounds)
        draw.ellipse(
            (point[0] - 4, point[1] - 4, point[0] + 4, point[1] + 4),
            fill=(*color, 220),
            outline=(255, 255, 255, 220),
            width=1,
        )
    if not static:
        label = f"step {policy_step:04d} / {relative.shape[0] - 1:04d}"
        box = draw.textbbox((0, 0), label, font=_font(13, bold=True))
        width = box[2] - box[0]
        draw.rounded_rectangle(
            (PANEL_WIDTH - width - 23, PANEL_HEIGHT - 31, PANEL_WIDTH - 7, PANEL_HEIGHT - 7),
            radius=4,
            fill=(248, 250, 252, 235),
        )
        draw.text(
            (PANEL_WIDTH - width - 15, PANEL_HEIGHT - 28),
            label,
            font=_font(13, bold=True),
            fill=(28, 37, 45, 255),
        )
    return image


def _write_topdown(
    centers: np.ndarray,
    episode_lengths: np.ndarray,
    output: pathlib.Path,
    title: str,
    bounds: tuple[float, float, float, float],
) -> None:
    import matplotlib.pyplot as plt

    relative = centers[..., :2] - centers[0:1, :, :2]
    figure, axis = plt.subplots(figsize=(6.6, 5.9), dpi=180)
    for sample, color in enumerate(COLORS):
        rgb = np.asarray(color, dtype=np.float32) / 255.0
        stop = min(int(episode_lengths[sample]), len(relative) - 1) + 1
        xy = relative[:stop, sample]
        axis.plot(xy[:, 0], xy[:, 1], color=rgb, linewidth=2.0, alpha=0.92)
        axis.scatter(xy[-1, 0], xy[-1, 1], s=36, color=rgb, edgecolor="white", linewidth=0.7, zorder=4)
        axis.annotate(
            str(sample + 1),
            xy[-1],
            xytext=(4, 4),
            textcoords="offset points",
            color=rgb,
            fontsize=8,
            weight="bold",
        )
    axis.scatter(0.0, 0.0, color="black", marker="*", s=82, zorder=5)
    axis.set_title(title, fontsize=12, weight="bold")
    axis.set_xlim(bounds[0], bounds[1])
    axis.set_ylim(bounds[2], bounds[3])
    axis.set_aspect("equal", adjustable="box")
    axis.grid(True, color="#c7d0d8", alpha=0.58, linewidth=0.75)
    axis.set_xlabel("Centered COM x (m)")
    axis.set_ylabel("Centered COM y (m)")
    figure.tight_layout()
    figure.savefig(output, bbox_inches="tight")
    plt.close(figure)


def compose(args: argparse.Namespace) -> dict[str, Any]:
    if args.frame_stride < 1 or args.ghost_stride < 1 or args.ghost_window < 1:
        raise ValueError("Frame and history strides/windows must be positive.")
    rollout = json.loads(args.rollout_metadata.read_text(encoding="utf-8"))
    trajectory = np.load(args.trajectory_data)
    centers = trajectory["center_of_mass"]
    episode_lengths = np.asarray(trajectory["episode_lengths"], dtype=int)
    num_samples = int(rollout["num_samples"])
    if num_samples != len(COLORS):
        raise ValueError(f"Expected {len(COLORS)} samples, got {num_samples}.")
    bounds = _bounds(centers)
    video_metadata, frames = _video_frames(args.source_video)
    total_frames = round(float(video_metadata["duration"]) * float(video_metadata["fps"]))
    static_frame_indices = tuple(min(round(step / args.frame_stride), total_frames - 1) for step in STATIC_POLICY_STEPS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    video_output = args.output_dir / "motion_overlay.mp4"
    image_output = args.output_dir / "motion_overlay.png"
    topdown_output = args.output_dir / "topdown_com.png"
    last_frame_output = args.output_dir / "last_frame.png"
    html_output = args.output_dir / "motion_overlay.html"
    metadata_output = args.output_dir / "metadata.json"
    history: list[tuple[int, list[Image.Image]]] = []
    snapshots: dict[int, list[Image.Image]] = {}
    last_panel: Image.Image | None = None

    media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
    with contextlib.ExitStack() as stack:
        writer = stack.enter_context(
            media.VideoWriter(
                video_output,
                (PANEL_HEIGHT, PANEL_WIDTH),
                fps=float(video_metadata["fps"]),
            )
        )
        for frame_index, frame in enumerate(frames):
            if frame_index >= total_frames:
                break
            cells = _split_grid(
                frame,
                num_samples=num_samples,
                columns=int(rollout["grid_columns"]),
                cell_height=int(rollout["cell_height"]),
                cell_width=int(rollout["cell_width"]),
            )
            cutouts = [_body_cutout(cell, COLORS[index]) for index, cell in enumerate(cells)]
            if frame_index in static_frame_indices:
                snapshots[frame_index] = cutouts
            if frame_index % args.ghost_stride == 0:
                history.append((frame_index, cutouts))
            recent = [item for item in history if frame_index - item[0] <= args.ghost_window and item[0] < frame_index]
            last_panel = _panel(
                title=args.title,
                centers=centers,
                bounds=bounds,
                frame_stride=args.frame_stride,
                current_frame_index=frame_index,
                current_cutouts=cutouts,
                history=recent,
                static=False,
                ghost_window=args.ghost_window,
            ).convert("RGB")
            writer.add_image(np.asarray(last_panel))

    missing = set(static_frame_indices) - set(snapshots)
    if missing:
        raise RuntimeError(f"Missing static source frames: {sorted(missing)}")
    static_history = [(index, snapshots[index]) for index in static_frame_indices]
    static_panel = _panel(
        title=args.title,
        centers=centers,
        bounds=bounds,
        frame_stride=args.frame_stride,
        current_frame_index=static_frame_indices[-1],
        current_cutouts=static_history[-1][1],
        history=static_history,
        static=True,
        ghost_window=args.ghost_window,
    ).convert("RGB")
    static_panel.save(image_output, optimize=True)
    if last_panel is None:
        raise RuntimeError("Source video contained no frames.")
    last_panel.save(last_frame_output, optimize=True)
    _write_topdown(centers, episode_lengths, topdown_output, args.title, bounds)
    html_output.write_text(
        '<!doctype html><meta charset="utf-8"><title>'
        + html.escape(args.title)
        + '</title><video controls autoplay loop muted playsinline width="100%" '
        + 'src="motion_overlay.mp4"></video>\n',
        encoding="utf-8",
    )
    result = {
        "schema_version": 1,
        "title": args.title,
        "environment_seed": int(rollout["seed"]),
        "policy_seed": int(rollout["policy_seed"]),
        "sampler": rollout["diffusion_sampler"],
        "eval_sampling": rollout.get(
            "eval_sampling",
            rollout["diffusion_sampler"],
        ),
        "num_independent_samples": num_samples,
        "policy_steps": int(rollout["maximum_policy_steps"]),
        "video_frame_stride": args.frame_stride,
        "video_frames": total_frames,
        "fps": float(video_metadata["fps"]),
        "shared_world_bounds_xy": list(bounds),
        "static_pose_steps": list(STATIC_POLICY_STEPS),
        "episode_returns": rollout["episode_returns"],
        "episode_lengths": rollout["episode_lengths"],
        "center_of_mass_displacements": rollout["center_of_mass_displacements"],
        "outputs": {
            "source_foreground_video": str(args.source_video.resolve()),
            "motion_overlay_video": str(video_output.resolve()),
            "motion_overlay_image": str(image_output.resolve()),
            "topdown_image": str(topdown_output.resolve()),
            "trajectory_data": str(args.trajectory_data.resolve()),
            "html": str(html_output.resolve()),
        },
    }
    metadata_output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return result


def main(argv: list[str] | None = None) -> None:
    print(json.dumps(compose(parse_args(argv)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
