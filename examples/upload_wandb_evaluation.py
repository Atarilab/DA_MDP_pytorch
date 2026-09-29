#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Attach a completed evaluation and video to a W&B training run.")
    parser.add_argument("--project", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--environment-steps", type=int, required=True)
    parser.add_argument("--evaluation", type=pathlib.Path, required=True)
    parser.add_argument("--video", type=pathlib.Path, required=True)
    parser.add_argument("--config", type=pathlib.Path, default=None)
    return parser.parse_args(argv)


def evaluation_metrics(evaluation: dict[str, Any], environment_steps: int) -> dict[str, Any]:
    metrics: dict[str, Any] = {"Evaluation/environment_steps": int(environment_steps)}
    for key in (
        "mean_episode_return",
        "median_episode_return",
        "std_episode_return",
        "mean_normalized_return",
        "median_normalized_return",
        "std_normalized_return",
        "action_saturation_fraction",
        "success_rate",
    ):
        if key in evaluation:
            metrics[f"Evaluation/{key}"] = evaluation[key]
    return metrics


def upload(args: argparse.Namespace) -> None:
    if not args.evaluation.is_file():
        raise FileNotFoundError(args.evaluation)
    if not args.video.is_file():
        raise FileNotFoundError(args.video)

    import wandb

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    run = wandb.init(project=args.project, id=args.run_id, resume="allow", name=args.run_id)
    try:
        run.log(
            {
                **evaluation_metrics(evaluation, args.environment_steps),
                "Evaluation/video": wandb.Video(str(args.video), format="mp4"),
            }
        )
        artifact = wandb.Artifact(f"{args.run_id}-evaluation", type="evaluation")
        artifact.add_file(str(args.evaluation), name=args.evaluation.name)
        artifact.add_file(str(args.video), name=args.video.name)
        if args.config is not None and args.config.is_file():
            artifact.add_file(str(args.config), name=args.config.name)
        run.log_artifact(artifact)
    finally:
        run.finish()


def main(argv: list[str] | None = None) -> None:
    upload(parse_args(argv))


if __name__ == "__main__":
    main()
