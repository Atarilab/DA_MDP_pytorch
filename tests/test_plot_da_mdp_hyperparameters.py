from __future__ import annotations

import math

from examples.plot_da_mdp_hyperparameters import (
    RunRecord,
    deduplicate_runs,
    history_from_rows,
    normalize_run_payload,
    paired_effects,
    smooth_points,
    tail_score,
)


def _run(
    *,
    run_id: str,
    algorithm: str = "ppo_fixed",
    discount: str = "environment_time",
    shared: bool = False,
    values: tuple[float, ...] = (1.0, 2.0, 3.0),
    seed: int = 1,
) -> RunRecord:
    return RunRecord(
        project="project",
        run_id=run_id,
        name=run_id,
        state="finished",
        task="PendulumSwingup",
        seed=seed,
        algorithm=algorithm,
        discount_mode=discount,
        shared_coefficient=shared,
        temperature_mode="fixed" if algorithm == "ppo_fixed" else "lagrangian",
        gamma=0.99,
        lam=0.98,
        target_entropy=-4.0,
        expected_steps=30,
        history={"Train/mean_reward": [[10.0 * (index + 1), value] for index, value in enumerate(values)]},
    )


def test_normalize_nested_wandb_config() -> None:
    run = normalize_run_payload(
        {
            "project": "p",
            "id": "abc",
            "name": "a-run",
            "config": {
                "alg_cfg": {
                    "discount_mode": "environment_time",
                    "gamma": 0.99,
                    "lam": 0.98,
                    "update_entropy_lagrangian": True,
                    "target_entropy": -4.0,
                },
                "policy_cfg": {"use_shared_transition_coefficient": True},
                "env_cfg": {"task_id": "AcrobotSwingup"},
                "run_semantics": {"algorithm_class": "DAMDPPPO"},
                "seed": 7,
            },
            "history": {"Train/mean_reward": [[2, 1], [1, 0], [2, 3]]},
        },
        50_000_000,
    )

    assert run.algorithm == "ppo_dual"
    assert run.discount_mode == "environment_time"
    assert run.shared_coefficient is True
    assert run.task == "AcrobotSwingup"
    assert run.seed == 7
    assert run.history["Train/mean_reward"] == [[1.0, 0.0], [2.0, 3.0]]


def test_history_rows_keep_reppo_metrics_when_ppo_diagnostic_is_missing() -> None:
    history = history_from_rows(
        [
            {
                "Train/environment_steps": 10,
                "Train/mean_reward": 1.5,
                "REPPO/q_value": 2.0,
            },
            {
                "Train/environment_steps": 20,
                "Train/mean_reward": 3.0,
                "REPPO/q_value": 4.0,
            },
        ],
        "Train/environment_steps",
        ("Train/mean_reward", "Entropy/gap", "REPPO/q_value"),
    )

    assert history["Train/mean_reward"] == [[10.0, 1.5], [20.0, 3.0]]
    assert history["REPPO/q_value"] == [[10.0, 2.0], [20.0, 4.0]]
    assert history["Entropy/gap"] == []


def test_tail_score_and_centered_smoothing() -> None:
    points = [[10, 1], [20, 3], [30, 5], [40, 7]]

    assert math.isclose(tail_score(points, horizon=40, tail_fraction=0.5) or math.nan, 5.0)
    assert math.isclose(tail_score(points, horizon=25, tail_fraction=0.01) or math.nan, 4.0)
    assert smooth_points(points, window=3) == [
        [10.0, 2.0],
        [20.0, 3.0],
        [30.0, 5.0],
        [40.0, 6.0],
    ]


def test_retry_deduplication_keeps_longest_curve() -> None:
    short = _run(run_id="short", values=(1.0, 2.0))
    long = _run(run_id="long", values=(1.0, 2.0, 3.0))

    assert [run.run_id for run in deduplicate_runs([short, long])] == ["long"]


def test_paired_effects_match_only_the_changed_factor_at_common_horizon() -> None:
    runs = [
        _run(run_id="env-step", values=(1.0, 2.0, 3.0)),
        _run(run_id="rel-step", discount="released", values=(2.0, 4.0)),
        _run(run_id="env-shared", shared=True, values=(3.0, 4.0, 5.0)),
        _run(run_id="rel-shared", discount="released", shared=True, values=(4.0, 6.0, 8.0)),
        _run(run_id="dual-env-step", algorithm="ppo_dual", values=(2.0, 3.0, 4.0)),
    ]

    effects = paired_effects(runs, "Train/mean_reward", tail_fraction=0.1)
    discount = next(
        effect
        for effect in effects
        if effect.factor.startswith("discount") and effect.context == "per-step beta"
    )
    coefficient = next(
        effect
        for effect in effects
        if effect.factor.startswith("coefficient") and effect.context == "environment time"
    )
    temperature = next(effect for effect in effects if effect.factor.startswith("temperature"))

    assert math.isclose(discount.horizon, 20.0)
    assert math.isclose(discount.delta, 2.0)
    assert math.isclose(coefficient.delta, 2.0)
    assert math.isclose(temperature.delta, 1.0)
