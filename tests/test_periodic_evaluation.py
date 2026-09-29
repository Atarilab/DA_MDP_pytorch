from __future__ import annotations

import json
import numpy as np
import pathlib
import random
import tempfile
import torch
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from examples.periodic_evaluation import (
    PeriodicEvaluator,
    evaluation_iteration_targets,
    run_evaluation_subprocess,
)


class _Writer:
    def __init__(self) -> None:
        self.scalars: list[tuple[str, float | int, int]] = []
        self.commits = 0

    def add_scalar(self, tag: str, value: float | int, global_step: int) -> None:
        self.scalars.append((tag, value, global_step))

    def commit(self) -> None:
        self.commits += 1


class _Runner:
    def __init__(self) -> None:
        self.writer = _Writer()
        self.logger = SimpleNamespace(writer=self.writer, disable_logs=False)
        self.saved: list[pathlib.Path] = []

    def save(self, path: str) -> None:
        checkpoint = pathlib.Path(path)
        checkpoint.touch()
        self.saved.append(checkpoint)


def test_ten_percent_targets_cover_763_iterations_once() -> None:
    assert evaluation_iteration_targets(763) == (
        77,
        153,
        229,
        306,
        382,
        458,
        535,
        611,
        687,
        763,
    )


@pytest.mark.parametrize("use_prior_mean", (False, True))
def test_subprocess_evaluation_uses_cli_and_reads_child_report(use_prior_mean: bool) -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = pathlib.Path(temporary)
        output = root / "evaluation.json"
        args = SimpleNamespace(
            config=root / "config.yaml",
            checkpoint=root / "model.pt",
            task_id="HumanoidWalk",
            device="cuda:0",
            num_envs=8,
            num_episodes=8,
            seed=10_000,
            policy_seed=20_000,
            mode="deterministic",
            eval_sampling="gaussian_mean",
            use_prior_mean=use_prior_mean,
            episode_length=250,
            output=output,
        )

        def fake_run(
            command: list[str], *, cwd: pathlib.Path, check: bool
        ) -> None:
            assert check is True
            assert pathlib.Path(cwd) == pathlib.Path(__file__).resolve().parents[1]
            assert command[1].endswith("examples/evaluate.py")
            assert command[command.index("--task-id") + 1] == "HumanoidWalk"
            assert command[command.index("--episode-length") + 1] == "250"
            from examples.evaluate import parse_args

            child_args = parse_args(command[2:])
            assert child_args.eval_sampling == "gaussian_mean"
            assert child_args.use_prior_mean is use_prior_mean
            output.write_text(
                json.dumps({"schema_version": 1, "mean_episode_return": 12.5}),
                encoding="utf-8",
            )

        with patch("examples.periodic_evaluation.subprocess.run", side_effect=fake_run):
            result = run_evaluation_subprocess(args)

    assert result["mean_episode_return"] == pytest.approx(12.5)


def test_periodic_evaluator_writes_reports_and_logs_wandb_scalars() -> None:
    runner = _Runner()
    calls: list[SimpleNamespace] = []

    def fake_evaluate(args: SimpleNamespace) -> dict:
        calls.append(args)
        return {
            "schema_version": 1,
            "mean_episode_return": float(args.checkpoint.stem.rsplit("_", 1)[-1]),
            "mean_normalized_return": 0.5,
            "action_saturation_fraction": 0.25,
        }

    with tempfile.TemporaryDirectory() as temporary:
        output_dir = pathlib.Path(temporary)
        config = output_dir / "resolved_config.yaml"
        config.touch()
        evaluator = PeriodicEvaluator(
            runner=runner,
            config=config,
            output_dir=output_dir,
            task_id="HumanoidWalk",
            device="cpu",
            total_iterations=10,
            interval_percent=10.0,
            num_envs=2,
            num_episodes=2,
            eval_sampling="ode",
            use_prior_mean=True,
            evaluate_fn=fake_evaluate,
        )
        for completed in range(1, 11):
            evaluator(
                {
                    "completed_iterations": completed,
                    "total_environment_steps": completed * 100,
                }
            )

        reports = sorted(output_dir.glob("evaluation_steps_*.json"))
        final_report = json.loads(
            (output_dir / "evaluation_steps_1000.json").read_text(encoding="utf-8")
        )

    assert len(calls) == 10
    assert all(call.use_prior_mean is True for call in calls)
    assert len(runner.saved) == 10
    assert len(reports) == 10
    assert runner.writer.commits == 10
    assert final_report["training_total_iterations"] == 10
    assert final_report["training_target_iteration"] == 10
    assert any(
        tag == "Evaluation/mean_episode_return" and step == 1000
        for tag, _value, step in runner.writer.scalars
    )
    assert any(
        tag == "Evaluation/environment_steps" and value == 1000
        for tag, value, _step in runner.writer.scalars
    )


def test_periodic_evaluator_skips_completed_resume_milestones() -> None:
    runner = _Runner()
    calls: list[SimpleNamespace] = []

    def fake_evaluate(args: SimpleNamespace) -> dict:
        calls.append(args)
        return {"schema_version": 1, "mean_episode_return": 1.0}

    with tempfile.TemporaryDirectory() as temporary:
        output_dir = pathlib.Path(temporary)
        config = output_dir / "resolved_config.yaml"
        config.touch()
        evaluator = PeriodicEvaluator(
            runner=runner,
            config=config,
            output_dir=output_dir,
            task_id="HumanoidWalk",
            device="cpu",
            total_iterations=10,
            completed_iterations_offset=6,
            interval_percent=20.0,
            num_envs=1,
            num_episodes=1,
            evaluate_fn=fake_evaluate,
        )
        for stage_completed in range(1, 5):
            evaluator(
                {
                    "completed_iterations": stage_completed,
                    "total_environment_steps": (6 + stage_completed) * 100,
                }
            )

        reports = sorted(output_dir.glob("evaluation_steps_*.json"))

    assert len(calls) == 2
    assert [path.name for path in reports] == [
        "evaluation_steps_1000.json",
        "evaluation_steps_800.json",
    ]


def test_periodic_evaluation_restores_training_rng_state() -> None:
    runner = _Runner()

    def consume_rng(_args: SimpleNamespace) -> dict:
        random.random()
        np.random.rand()
        torch.rand(1)
        return {"schema_version": 1, "mean_episode_return": 1.0}

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    expected = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    with tempfile.TemporaryDirectory() as temporary:
        output_dir = pathlib.Path(temporary)
        config = output_dir / "resolved_config.yaml"
        config.touch()
        evaluator = PeriodicEvaluator(
            runner=runner,
            config=config,
            output_dir=output_dir,
            task_id="HumanoidWalk",
            device="cpu",
            total_iterations=10,
            interval_percent=10.0,
            num_envs=1,
            num_episodes=1,
            evaluate_fn=consume_rng,
        )
        evaluator(
            {
                "completed_iterations": 1,
                "total_environment_steps": 100,
            }
        )
    actual = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))

    assert actual == pytest.approx(expected)
