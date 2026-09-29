from __future__ import annotations

import contextlib
import json
import math
import numpy as np
import pathlib
import random
import subprocess
import sys
import torch
from collections.abc import Generator
from types import SimpleNamespace
from typing import Any, Callable

from examples.benchmark_utils import atomic_write_json
from examples.upload_wandb_evaluation import evaluation_metrics

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def evaluation_iteration_targets(
    total_iterations: int,
    interval_percent: float = 10.0,
) -> tuple[int, ...]:
    """Return unique completed-iteration milestones through 100 percent."""
    total_iterations = int(total_iterations)
    interval_percent = float(interval_percent)
    if total_iterations < 1:
        raise ValueError("`total_iterations` must be positive.")
    if not math.isfinite(interval_percent) or not 0.0 < interval_percent <= 100.0:
        raise ValueError("`interval_percent` must be finite and in (0, 100].")

    milestones: set[int] = {total_iterations}
    percentage = interval_percent
    while percentage < 100.0:
        milestones.add(
            min(
                total_iterations,
                max(1, math.ceil(total_iterations * percentage / 100.0)),
            )
        )
        percentage += interval_percent
    return tuple(sorted(milestones))


@contextlib.contextmanager
def preserve_training_rng_state() -> Generator[None, None, None]:
    """Keep a seeded evaluation from changing subsequent training samples."""
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def run_evaluation_subprocess(args: SimpleNamespace) -> dict[str, Any]:
    """Evaluate in a child process so native JAX/Warp state dies with it."""
    command = [
        sys.executable,
        str(REPO_ROOT / "examples" / "evaluate.py"),
        "--config",
        str(args.config),
        "--checkpoint",
        str(args.checkpoint),
        "--task-id",
        str(args.task_id),
        "--device",
        str(args.device),
        "--num-envs",
        str(args.num_envs),
        "--num-episodes",
        str(args.num_episodes),
        "--seed",
        str(args.seed),
        "--policy-seed",
        str(args.policy_seed),
        "--mode",
        str(args.mode),
        "--eval-sampling",
        str(args.eval_sampling),
        "--output",
        str(args.output),
    ]
    if bool(getattr(args, "use_prior_mean", False)):
        command.append("--use-prior-mean")
    if args.episode_length is not None:
        command.extend(("--episode-length", str(args.episode_length)))
    subprocess.run(command, cwd=REPO_ROOT, check=True)
    return json.loads(pathlib.Path(args.output).read_text(encoding="utf-8"))


class PeriodicEvaluator:
    """Evaluate checkpoints at fixed training-percentage milestones."""

    def __init__(
        self,
        *,
        runner: Any,
        config: pathlib.Path,
        output_dir: pathlib.Path,
        task_id: str,
        device: str,
        total_iterations: int,
        completed_iterations_offset: int = 0,
        interval_percent: float = 10.0,
        num_envs: int = 128,
        num_episodes: int = 128,
        seed: int = 10_000,
        policy_seed: int = 20_000,
        mode: str = "deterministic",
        eval_sampling: str = "gaussian_mean",
        use_prior_mean: bool = False,
        episode_length: int | None = None,
        evaluate_fn: Callable[[SimpleNamespace], dict[str, Any]] | None = None,
    ) -> None:
        self.runner = runner
        self.config = pathlib.Path(config)
        self.output_dir = pathlib.Path(output_dir)
        self.task_id = str(task_id)
        self.device = str(device)
        self.total_iterations = int(total_iterations)
        self.completed_iterations_offset = int(completed_iterations_offset)
        if self.completed_iterations_offset < 0:
            raise ValueError("Completed-iteration offset must be non-negative.")
        if self.completed_iterations_offset > self.total_iterations:
            raise ValueError(
                "Completed-iteration offset cannot exceed total iterations."
            )
        self.targets = evaluation_iteration_targets(
            self.total_iterations,
            interval_percent,
        )
        self.num_envs = int(num_envs)
        self.num_episodes = int(num_episodes)
        self.seed = int(seed)
        self.policy_seed = int(policy_seed)
        self.mode = str(mode)
        self.eval_sampling = str(eval_sampling)
        self.use_prior_mean = bool(use_prior_mean)
        self.episode_length = episode_length
        self.evaluate_fn = run_evaluation_subprocess if evaluate_fn is None else evaluate_fn
        self._next_target = sum(
            target <= self.completed_iterations_offset for target in self.targets
        )

        if self.num_envs < 1 or self.num_episodes < 1:
            raise ValueError("Periodic evaluation environment and episode counts must be positive.")
        if self.mode not in {"deterministic", "stochastic"}:
            raise ValueError("Periodic evaluation mode must be 'deterministic' or 'stochastic'.")
        if self.eval_sampling not in {
            "sde",
            "ode",
            "gaussian_mean",
            "beta_mean",
        }:
            raise ValueError(
                "Periodic evaluation sampling must be 'sde', 'ode', "
                "'gaussian_mean', or 'beta_mean'."
            )

    def __call__(self, progress: dict[str, float | int]) -> None:
        completed_iterations = (
            self.completed_iterations_offset
            + int(progress["completed_iterations"])
        )
        environment_steps = int(progress["total_environment_steps"])
        while (
            self._next_target < len(self.targets)
            and completed_iterations >= self.targets[self._next_target]
        ):
            target_iteration = self.targets[self._next_target]
            self._evaluate_milestone(
                completed_iterations=completed_iterations,
                target_iteration=target_iteration,
                environment_steps=environment_steps,
            )
            self._next_target += 1

    def _evaluate_milestone(
        self,
        *,
        completed_iterations: int,
        target_iteration: int,
        environment_steps: int,
    ) -> None:
        checkpoint = self.output_dir / f"model_evaluation_steps_{environment_steps}.pt"
        output = self.output_dir / f"evaluation_steps_{environment_steps}.json"
        self.runner.save(str(checkpoint))
        args = SimpleNamespace(
            config=self.config,
            checkpoint=checkpoint,
            task_id=self.task_id,
            device=self.device,
            num_envs=self.num_envs,
            num_episodes=self.num_episodes,
            seed=self.seed,
            policy_seed=self.policy_seed,
            mode=self.mode,
            eval_sampling=self.eval_sampling,
            use_prior_mean=self.use_prior_mean,
            episode_length=self.episode_length,
            output=output,
        )
        with preserve_training_rng_state():
            result = self.evaluate_fn(args)
        result = {
            **result,
            "training_completed_iterations": completed_iterations,
            "training_target_iteration": target_iteration,
            "training_total_iterations": self.total_iterations,
            "training_environment_steps": environment_steps,
        }
        atomic_write_json(output, result)
        self._log_result(result, environment_steps, completed_iterations)

    def _log_result(
        self,
        result: dict[str, Any],
        environment_steps: int,
        completed_iterations: int,
    ) -> None:
        logger = self.runner.logger
        writer = logger.writer
        if writer is None or logger.disable_logs:
            return
        metrics = {
            **evaluation_metrics(result, environment_steps),
            "Evaluation/training_iteration": completed_iterations,
            "Evaluation/training_progress_fraction": (
                completed_iterations / self.total_iterations
            ),
        }
        for tag, value in metrics.items():
            writer.add_scalar(tag, value, global_step=environment_steps)
        commit = getattr(writer, "commit", None)
        if callable(commit):
            commit()


def compose_progress_callbacks(
    *callbacks: Callable[[dict[str, float | int]], None] | None,
) -> Callable[[dict[str, float | int]], None] | None:
    active = tuple(callback for callback in callbacks if callback is not None)
    if not active:
        return None

    def callback(progress: dict[str, float | int]) -> None:
        for item in active:
            item(progress)

    return callback
