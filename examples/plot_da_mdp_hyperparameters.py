#!/usr/bin/env python3
"""Download DA-MDP W&B runs and build a compact hyperparameter report.

The report is designed for the factorial DA-MDP experiments in this repository.
It compares algorithm, discount convention, transition-coefficient sharing, and
PPO temperature optimization while making partial runs and replicate counts
visible.  No pandas or seaborn dependency is required.

Example:
    uv run --extra mujoco-playground python examples/plot_da_mdp_hyperparameters.py \
        --entity YOUR_WANDB_ENTITY \
        --project freppo_da_mdp_sde_discount_tempdual_50m_gamma099_lameach \
        --output-dir plots/da_mdp_gamma099_lameach

Use ``--offline`` to regenerate figures from the cached ``runs.json`` without
contacting W&B.  Use ``--refresh`` to replace an existing cache.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import difflib
import json
import math
import pathlib
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

DEFAULT_PROJECT = "freppo_da_mdp_sde_discount_tempdual_50m_gamma099_lameach"
DEFAULT_METRIC = "Train/mean_reward"
DEFAULT_STEP_KEY = "Train/environment_steps"
DIAGNOSTIC_METRICS = ("Lagrange/temperature", "Entropy/gap")
ALGORITHM_ORDER = ("ppo_fixed", "ppo_dual", "reppo")
TASK_ORDER = ("PendulumSwingup", "AcrobotSwingup", "HopperHop")
ALGORITHM_LABELS = {
    "ppo_fixed": "DA-MDP: PPO\nfixed temperature",
    "ppo_dual": "DA-MDP: PPO\ndual temperature",
    "reppo": "DA-MDP: REPPO",
}
SHORT_ALGORITHM_LABELS = {
    "ppo_fixed": "PPO fixed T",
    "ppo_dual": "PPO dual T",
    "reppo": "REPPO",
}
DISCOUNT_ORDER = ("environment_time", "released")
DISCOUNT_LABELS = {
    "environment_time": "environment time",
    "released": "released",
}
COEFFICIENT_ORDER = (False, True)
COEFFICIENT_LABELS = {False: "per-step beta", True: "shared beta"}
CONDITION_COLORS = {
    ("environment_time", False): "#0072B2",
    ("environment_time", True): "#56B4E9",
    ("released", False): "#D55E00",
    ("released", True): "#E69F00",
}
HISTORY_METRICS = (
    DEFAULT_METRIC,
    "Train/mean_episode_length",
    "Lagrange/temperature",
    "Lagrange/temperature_loss",
    "Entropy/lower_bound",
    "Entropy/target",
    "Entropy/gap",
    "Diffusion/eta_min",
    "Diffusion/eta_mean",
    "Diffusion/eta_max",
    "Policy/kl_divergence",
)


@dataclasses.dataclass
class RunRecord:
    project: str
    run_id: str
    name: str
    state: str
    task: str
    seed: int
    algorithm: str
    discount_mode: str
    shared_coefficient: bool
    temperature_mode: str
    gamma: float | None
    lam: float | None
    target_entropy: float | None
    expected_steps: int
    history: dict[str, list[list[float]]]
    url: str = ""
    created_at: str = ""

    @property
    def max_steps(self) -> float:
        return max(
            (point[0] for points in self.history.values() for point in points),
            default=0.0,
        )

    @property
    def completion(self) -> float:
        if self.expected_steps <= 0:
            return 0.0
        return min(1.0, self.max_steps / self.expected_steps)

    @property
    def cell_key(self) -> tuple[Any, ...]:
        return (
            self.task,
            self.seed,
            self.algorithm,
            self.discount_mode,
            self.shared_coefficient,
        )


@dataclasses.dataclass
class PairEffect:
    factor: str
    task: str
    algorithm: str
    context: str
    seed: int
    base_run_id: str
    comparison_run_id: str
    horizon: float
    completion: float
    base_score: float
    comparison_score: float
    delta: float


def _finite_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _as_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value.lower() in {"true", "1", "yes"}:
            return True
        if value.lower() in {"false", "0", "no"}:
            return False
    if value is None:
        return default
    return bool(value)


def config_value(config: Mapping[str, Any], *paths: str) -> Any:
    """Return the first value found in either flat or nested W&B config."""
    for path in paths:
        if path in config:
            return config[path]
        value: Any = config
        found = True
        for part in path.split("."):
            if not isinstance(value, Mapping) or part not in value:
                found = False
                break
            value = value[part]
        if found:
            return value
    return None


def _clean_points(points: Iterable[Sequence[Any]]) -> list[list[float]]:
    by_step: dict[float, float] = {}
    for point in points:
        if len(point) < 2:
            continue
        step = _finite_float(point[0])
        value = _finite_float(point[1])
        if step is not None and value is not None:
            by_step[step] = value
    return [[step, by_step[step]] for step in sorted(by_step)]


def history_from_rows(
    rows: Iterable[Mapping[str, Any]], step_key: str, metrics: Sequence[str]
) -> dict[str, list[list[float]]]:
    """Collect every requested metric that is present in each W&B row.

    W&B's ``scan_history(keys=...)`` only returns rows containing every key in
    that argument.  DA-MDP algorithms intentionally log different diagnostic
    sets, so filtering by the union of all metrics would discard complete
    REPPO histories when a PPO-only metric is absent.
    """
    history: dict[str, list[list[float]]] = {metric: [] for metric in metrics}
    for row in rows:
        step = _finite_float(row.get(step_key))
        if step is None:
            continue
        for metric in metrics:
            value = _finite_float(row.get(metric))
            if value is not None:
                history[metric].append([step, value])
    return {metric: _clean_points(points) for metric, points in history.items()}


def normalize_run_payload(payload: Mapping[str, Any], default_expected_steps: int) -> RunRecord:
    config = payload.get("config")
    config = config if isinstance(config, Mapping) else {}
    name = str(payload.get("name") or payload.get("run_id") or "unnamed")
    algorithm_class = str(
        config_value(config, "run_semantics.algorithm_class", "algorithm_class", "algorithm") or ""
    )
    is_reppo = "reppo" in algorithm_class.lower() or "da_reppo" in name.lower()
    update_temperature = _as_bool(
        config_value(
            config,
            "alg_cfg.update_entropy_lagrangian",
            "algorithm.update_entropy_lagrangian",
            "update_entropy_lagrangian",
        ),
        default="lagrangian" in name.lower(),
    )
    if is_reppo:
        algorithm = "reppo"
        temperature_mode = "lagrangian"
    elif update_temperature:
        algorithm = "ppo_dual"
        temperature_mode = "lagrangian"
    else:
        algorithm = "ppo_fixed"
        temperature_mode = "fixed"

    discount_mode = str(
        config_value(config, "alg_cfg.discount_mode", "algorithm.discount_mode", "discount_mode")
        or ("environment_time" if "envtime" in name.lower() else "released")
    )
    shared = _as_bool(
        config_value(
            config,
            "policy_cfg.use_shared_transition_coefficient",
            "policy.use_shared_transition_coefficient",
            "use_shared_transition_coefficient",
        ),
        default="_shared_" in name.lower(),
    )
    expected = config_value(
        config,
        "runner_cfg.max_env_steps",
        "requested_max_env_steps",
        "max_env_steps",
    )
    try:
        expected_steps = int(expected) if expected is not None else int(default_expected_steps)
    except (TypeError, ValueError):
        expected_steps = int(default_expected_steps)
    history_payload = payload.get("history")
    history_payload = history_payload if isinstance(history_payload, Mapping) else {}
    history = {
        str(metric): _clean_points(points)
        for metric, points in history_payload.items()
        if isinstance(points, Sequence) and not isinstance(points, (str, bytes))
    }
    return RunRecord(
        project=str(payload.get("project") or ""),
        run_id=str(payload.get("run_id") or payload.get("id") or name),
        name=name,
        state=str(payload.get("state") or "unknown"),
        task=str(
            config_value(config, "env_cfg.task_id", "runner_cfg.task_id", "task_id")
            or payload.get("task")
            or "unknown"
        ),
        seed=int(config_value(config, "seed", "runner_cfg.seed") or payload.get("seed") or 0),
        algorithm=algorithm,
        discount_mode=discount_mode,
        shared_coefficient=shared,
        temperature_mode=temperature_mode,
        gamma=_finite_float(config_value(config, "alg_cfg.gamma", "algorithm.gamma", "gamma")),
        lam=_finite_float(config_value(config, "alg_cfg.lam", "algorithm.lam", "lam")),
        target_entropy=_finite_float(
            config_value(config, "alg_cfg.target_entropy", "algorithm.target_entropy", "target_entropy")
        ),
        expected_steps=expected_steps,
        history=history,
        url=str(payload.get("url") or ""),
        created_at=str(payload.get("created_at") or ""),
    )


def deduplicate_runs(runs: Sequence[RunRecord]) -> list[RunRecord]:
    """Keep the longest (then newest) retry for every factorial cell and seed."""
    selected: dict[tuple[Any, ...], RunRecord] = {}
    for run in runs:
        previous = selected.get(run.cell_key)
        if previous is None or (run.max_steps, run.created_at) > (previous.max_steps, previous.created_at):
            selected[run.cell_key] = run
    return sorted(
        selected.values(),
        key=lambda run: (
            run.task,
            ALGORITHM_ORDER.index(run.algorithm) if run.algorithm in ALGORITHM_ORDER else 99,
            DISCOUNT_ORDER.index(run.discount_mode) if run.discount_mode in DISCOUNT_ORDER else 99,
            run.shared_coefficient,
            run.seed,
        ),
    )


def smooth_points(points: Sequence[Sequence[float]], window: int) -> list[list[float]]:
    clean = _clean_points(points)
    if window <= 1 or len(clean) <= 1:
        return clean
    radius = window // 2
    values = [point[1] for point in clean]
    prefix = [0.0]
    for value in values:
        prefix.append(prefix[-1] + value)
    result: list[list[float]] = []
    for index, point in enumerate(clean):
        lo = max(0, index - radius)
        hi = min(len(clean), index + radius + 1)
        result.append([point[0], (prefix[hi] - prefix[lo]) / (hi - lo)])
    return result


def tail_score(points: Sequence[Sequence[float]], horizon: float, tail_fraction: float) -> float | None:
    """Mean the final fraction before a horizon, with interpolation fallback."""
    clean = _clean_points(points)
    if not clean or horizon <= 0:
        return None
    horizon = min(float(horizon), clean[-1][0])
    lo = horizon * max(0.0, 1.0 - tail_fraction)
    values = [value for step, value in clean if lo <= step <= horizon]
    if values:
        return sum(values) / len(values)
    before = [(step, value) for step, value in clean if step <= horizon]
    after = [(step, value) for step, value in clean if step >= horizon]
    if not before:
        return clean[0][1]
    if not after:
        return before[-1][1]
    x0, y0 = before[-1]
    x1, y1 = after[0]
    if x1 == x0:
        return y1
    weight = (horizon - x0) / (x1 - x0)
    return y0 + weight * (y1 - y0)


def _series(run: RunRecord, metric: str, smooth_window: int = 1) -> list[list[float]]:
    return smooth_points(run.history.get(metric, []), smooth_window)


def _mean_curve(
    runs: Sequence[RunRecord], metric: str, smooth_window: int, grid_points: int = 240
) -> tuple[list[float], list[float], list[float], list[int]]:
    import numpy as np

    curves = [_series(run, metric, smooth_window) for run in runs]
    curves = [curve for curve in curves if curve]
    if not curves:
        return [], [], [], []
    low = min(curve[0][0] for curve in curves)
    high = max(curve[-1][0] for curve in curves)
    grid = np.linspace(low, high, grid_points)
    values = np.full((len(curves), grid_points), np.nan)
    for row, curve in enumerate(curves):
        x = np.asarray([point[0] for point in curve], dtype=float)
        y = np.asarray([point[1] for point in curve], dtype=float)
        valid = (grid >= x[0]) & (grid <= x[-1])
        values[row, valid] = np.interp(grid[valid], x, y)
    count = np.sum(np.isfinite(values), axis=0)
    mean = np.nanmean(values, axis=0)
    std = np.nanstd(values, axis=0, ddof=0)
    sem = np.divide(std, np.sqrt(count), out=np.zeros_like(std), where=count > 1)
    return grid.tolist(), mean.tolist(), sem.tolist(), count.astype(int).tolist()


def _group_runs(runs: Sequence[RunRecord]) -> dict[tuple[Any, ...], list[RunRecord]]:
    grouped: dict[tuple[Any, ...], list[RunRecord]] = defaultdict(list)
    for run in runs:
        grouped[run.task, run.algorithm, run.discount_mode, run.shared_coefficient].append(run)
    return grouped


def _ordered_tasks(runs: Sequence[RunRecord]) -> list[str]:
    tasks = {run.task for run in runs}
    return sorted(tasks, key=lambda task: (TASK_ORDER.index(task) if task in TASK_ORDER else 99, task))


def paired_effects(
    runs: Sequence[RunRecord], metric: str, tail_fraction: float
) -> list[PairEffect]:
    by_cell = {run.cell_key: run for run in runs if run.history.get(metric)}
    effects: list[PairEffect] = []

    def append_pair(
        factor: str,
        base: RunRecord | None,
        comparison: RunRecord | None,
        context: str,
        algorithm: str,
    ) -> None:
        if base is None or comparison is None:
            return
        horizon = min(base.max_steps, comparison.max_steps, base.expected_steps, comparison.expected_steps)
        base_score = tail_score(base.history.get(metric, []), horizon, tail_fraction)
        comparison_score = tail_score(comparison.history.get(metric, []), horizon, tail_fraction)
        if base_score is None or comparison_score is None:
            return
        expected = min(base.expected_steps, comparison.expected_steps)
        effects.append(
            PairEffect(
                factor=factor,
                task=base.task,
                algorithm=algorithm,
                context=context,
                seed=base.seed,
                base_run_id=base.run_id,
                comparison_run_id=comparison.run_id,
                horizon=horizon,
                completion=horizon / expected if expected > 0 else 0.0,
                base_score=base_score,
                comparison_score=comparison_score,
                delta=comparison_score - base_score,
            )
        )

    tasks = _ordered_tasks(runs)
    seeds = sorted({run.seed for run in runs})
    for task in tasks:
        for seed in seeds:
            for algorithm in ALGORITHM_ORDER:
                for shared in COEFFICIENT_ORDER:
                    append_pair(
                        "discount: released - environment time",
                        by_cell.get((task, seed, algorithm, "environment_time", shared)),
                        by_cell.get((task, seed, algorithm, "released", shared)),
                        COEFFICIENT_LABELS[shared],
                        algorithm,
                    )
                for discount in DISCOUNT_ORDER:
                    append_pair(
                        "coefficient: shared - per-step",
                        by_cell.get((task, seed, algorithm, discount, False)),
                        by_cell.get((task, seed, algorithm, discount, True)),
                        DISCOUNT_LABELS[discount],
                        algorithm,
                    )
            for discount in DISCOUNT_ORDER:
                for shared in COEFFICIENT_ORDER:
                    append_pair(
                        "temperature: dual - fixed",
                        by_cell.get((task, seed, "ppo_fixed", discount, shared)),
                        by_cell.get((task, seed, "ppo_dual", discount, shared)),
                        f"{DISCOUNT_LABELS[discount]}, {COEFFICIENT_LABELS[shared]}",
                        "ppo_temperature",
                    )
    return effects


def _require_matplotlib() -> tuple[Any, Any]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib import colors
    except ImportError as exc:
        raise RuntimeError(
            "Plotting requires matplotlib. Install the project plotting dependencies with "
            "`uv sync --extra mujoco-playground`."
        ) from exc
    return plt, colors


def _save_figure(fig: Any, output: pathlib.Path, formats: Sequence[str]) -> list[pathlib.Path]:
    written = []
    for extension in formats:
        path = output.with_suffix(f".{extension}")
        fig.savefig(path, dpi=180, bbox_inches="tight")
        written.append(path)
    return written


def plot_learning_curves(
    runs: Sequence[RunRecord],
    output: pathlib.Path,
    metric: str,
    smooth_window: int,
    formats: Sequence[str],
) -> list[pathlib.Path]:
    plt, _ = _require_matplotlib()
    tasks = _ordered_tasks(runs)
    if not tasks:
        return []
    fig, axes = plt.subplots(
        len(tasks), len(ALGORITHM_ORDER), figsize=(15.5, 4.0 * len(tasks)), squeeze=False, sharex=True
    )
    grouped = _group_runs(runs)
    legend_handles: list[Any] = []
    legend_labels: list[str] = []
    for row, task in enumerate(tasks):
        for column, algorithm in enumerate(ALGORITHM_ORDER):
            ax = axes[row][column]
            for discount in DISCOUNT_ORDER:
                for shared in COEFFICIENT_ORDER:
                    condition_runs = grouped.get((task, algorithm, discount, shared), [])
                    x, mean, sem, count = _mean_curve(condition_runs, metric, smooth_window)
                    if not x:
                        continue
                    color = CONDITION_COLORS[discount, shared]
                    label = f"{DISCOUNT_LABELS[discount]} · {COEFFICIENT_LABELS[shared]}"
                    (line,) = ax.plot(x, mean, color=color, linewidth=2.0, label=label)
                    if max(count, default=0) > 1:
                        lower = [value - error for value, error in zip(mean, sem, strict=True)]
                        upper = [value + error for value, error in zip(mean, sem, strict=True)]
                        ax.fill_between(x, lower, upper, color=color, alpha=0.17, linewidth=0)
                    if label not in legend_labels:
                        legend_handles.append(line)
                        legend_labels.append(label)
            if row == 0:
                ax.set_title(ALGORITHM_LABELS[algorithm])
            if column == 0:
                ax.set_ylabel(f"{task}\nmean reward")
            if row == len(tasks) - 1:
                ax.set_xlabel("environment steps")
            ax.grid(alpha=0.25)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
            if not ax.lines:
                ax.text(0.5, 0.5, "no runs", ha="center", va="center", transform=ax.transAxes)
    fig.suptitle(
        "DA-MDP learning curves\nColor jointly encodes discount mode and beta parameterization",
        fontsize=15,
        y=0.995,
    )
    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.935))
    fig.tight_layout(rect=(0, 0, 1, 0.875))
    written = _save_figure(fig, output, formats)
    plt.close(fig)
    return written


def _cell_scores(
    cell_runs: Sequence[RunRecord], metric: str, tail_fraction: float
) -> tuple[float | None, int, float]:
    scores = []
    completions = []
    for run in cell_runs:
        score = tail_score(run.history.get(metric, []), run.max_steps, tail_fraction)
        if score is not None:
            scores.append(score)
            completions.append(run.completion)
    if not scores:
        return None, 0, 0.0
    return sum(scores) / len(scores), len(scores), sum(completions) / len(completions)


def plot_final_heatmaps(
    runs: Sequence[RunRecord],
    output: pathlib.Path,
    metric: str,
    tail_fraction: float,
    formats: Sequence[str],
) -> list[pathlib.Path]:
    plt, colors = _require_matplotlib()
    import numpy as np

    tasks = _ordered_tasks(runs)
    grouped = _group_runs(runs)
    fig, axes = plt.subplots(
        len(tasks), len(ALGORITHM_ORDER), figsize=(12.5, 3.4 * len(tasks)), squeeze=False
    )
    for row, task in enumerate(tasks):
        task_scores = []
        cached: dict[tuple[str, str, bool], tuple[float | None, int, float]] = {}
        for algorithm in ALGORITHM_ORDER:
            for discount in DISCOUNT_ORDER:
                for shared in COEFFICIENT_ORDER:
                    value = _cell_scores(
                        grouped.get((task, algorithm, discount, shared), []), metric, tail_fraction
                    )
                    cached[algorithm, discount, shared] = value
                    if value[0] is not None:
                        task_scores.append(value[0])
        if task_scores:
            low, high = min(task_scores), max(task_scores)
            if math.isclose(low, high):
                low, high = low - 0.5, high + 0.5
        else:
            low, high = 0.0, 1.0
        norm = colors.Normalize(vmin=low, vmax=high)
        for column, algorithm in enumerate(ALGORITHM_ORDER):
            ax = axes[row][column]
            matrix = np.full((2, 2), np.nan)
            for discount_index, discount in enumerate(DISCOUNT_ORDER):
                for shared_index, shared in enumerate(COEFFICIENT_ORDER):
                    score, count, completion = cached[algorithm, discount, shared]
                    if score is None:
                        label = "missing"
                    else:
                        matrix[discount_index, shared_index] = score
                        label = f"{score:.3g}\nn={count} · {completion:.0%}"
                    ax.text(
                        shared_index,
                        discount_index,
                        label,
                        ha="center",
                        va="center",
                        fontsize=9,
                        color="white" if score is not None and norm(score) < 0.38 else "black",
                    )
            ax.imshow(matrix, cmap="viridis", norm=norm, aspect="auto")
            ax.set_xticks(range(2), ["per-step beta", "shared beta"])
            ax.set_yticks(range(2), ["environment", "released"] if column == 0 else ["", ""])
            if row == 0:
                ax.set_title(ALGORITHM_LABELS[algorithm])
            if column == 0:
                ax.set_ylabel(task)
            ax.tick_params(axis="x", labelrotation=12)
    fig.suptitle(
        f"Final-window mean reward (last {tail_fraction:.0%} of each run)\n"
        "Cell annotation: score, replicate count, and training completion",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    written = _save_figure(fig, output, formats)
    plt.close(fig)
    return written


def plot_paired_effects(
    effects: Sequence[PairEffect], output: pathlib.Path, formats: Sequence[str]
) -> list[pathlib.Path]:
    plt, _ = _require_matplotlib()
    tasks = sorted(
        {effect.task for effect in effects},
        key=lambda task: (TASK_ORDER.index(task) if task in TASK_ORDER else 99, task),
    )
    if not tasks:
        return []
    factors = (
        "discount: released - environment time",
        "coefficient: shared - per-step",
        "temperature: dual - fixed",
    )
    fig, axes = plt.subplots(3, len(tasks), figsize=(4.7 * len(tasks), 10.5), squeeze=False)
    context_colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
    for row, factor in enumerate(factors):
        for column, task in enumerate(tasks):
            ax = axes[row][column]
            selected = [effect for effect in effects if effect.factor == factor and effect.task == task]
            if factor == "temperature: dual - fixed":
                categories = list(DISCOUNT_ORDER)
                category_of = lambda effect: next(  # ruff: ignore[lambda-assignment]
                    key for key, label in DISCOUNT_LABELS.items() if effect.context.startswith(label)
                )
            else:
                categories = list(ALGORITHM_ORDER)
                category_of = lambda effect: effect.algorithm  # ruff: ignore[lambda-assignment]
            contexts = sorted({effect.context for effect in selected})
            offsets = {
                context: (index - (len(contexts) - 1) / 2) * 0.16
                for index, context in enumerate(contexts)
            }
            for context_index, context in enumerate(contexts):
                color = context_colors[context_index % len(context_colors)]
                for category_index, category in enumerate(categories):
                    values = [
                        effect
                        for effect in selected
                        if effect.context == context and category_of(effect) == category
                    ]
                    if not values:
                        continue
                    x = category_index + offsets[context]
                    for seed_index, effect in enumerate(values):
                        jitter = (seed_index - (len(values) - 1) / 2) * 0.025
                        ax.scatter(
                            x + jitter,
                            effect.delta,
                            s=43,
                            color=color,
                            alpha=max(0.25, min(1.0, effect.completion)),
                            edgecolor="white",
                            linewidth=0.6,
                            zorder=3,
                        )
                    mean = sum(effect.delta for effect in values) / len(values)
                    ax.plot([x - 0.055, x + 0.055], [mean, mean], color=color, linewidth=2.4)
            ax.axhline(0.0, color="#555555", linewidth=1.0)
            ax.grid(axis="y", alpha=0.25)
            ax.set_xticks(
                range(len(categories)),
                [
                    SHORT_ALGORITHM_LABELS.get(category, DISCOUNT_LABELS.get(category, category))
                    for category in categories
                ],
                rotation=10,
            )
            if row == 0:
                ax.set_title(task)
            if column == 0:
                ax.set_ylabel(f"{factor}\nreward delta")
            if not selected:
                ax.text(0.5, 0.5, "no matched pairs", ha="center", va="center", transform=ax.transAxes)
            if contexts:
                handles = [
                    plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=context_colors[i], label=c)
                    for i, c in enumerate(contexts)
                ]
                ax.legend(handles=handles, fontsize=7.5, loc="best")
    fig.suptitle(
        "Matched hyperparameter effects at a common training horizon\n"
        "Positive values favor the first term; faint points are partial runs",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    written = _save_figure(fig, output, formats)
    plt.close(fig)
    return written


def plot_lagrange_diagnostics(
    runs: Sequence[RunRecord],
    output: pathlib.Path,
    smooth_window: int,
    formats: Sequence[str],
) -> list[pathlib.Path]:
    plt, _ = _require_matplotlib()
    tasks = _ordered_tasks(runs)
    lagrange_runs = [run for run in runs if run.algorithm in {"ppo_dual", "reppo"}]
    if not tasks or not any(run.history.get("Lagrange/temperature") for run in lagrange_runs):
        return []
    metrics = (("Lagrange/temperature", "temperature"), ("Entropy/gap", "entropy gap"))
    fig, axes = plt.subplots(2, len(tasks), figsize=(5.0 * len(tasks), 7.5), squeeze=False, sharex="col")
    palette = {
        ("ppo_dual", "environment_time"): "#0072B2",
        ("ppo_dual", "released"): "#56B4E9",
        ("reppo", "environment_time"): "#D55E00",
        ("reppo", "released"): "#E69F00",
    }
    grouped = _group_runs(lagrange_runs)
    handles: list[Any] = []
    labels: list[str] = []
    for row, (metric, metric_label) in enumerate(metrics):
        for column, task in enumerate(tasks):
            ax = axes[row][column]
            for algorithm in ("ppo_dual", "reppo"):
                for discount in DISCOUNT_ORDER:
                    for shared in COEFFICIENT_ORDER:
                        condition_runs = grouped.get((task, algorithm, discount, shared), [])
                        x, mean, sem, count = _mean_curve(condition_runs, metric, smooth_window)
                        if not x:
                            continue
                        label = (
                            f"{SHORT_ALGORITHM_LABELS[algorithm]} · {DISCOUNT_LABELS[discount]} · "
                            f"{COEFFICIENT_LABELS[shared]}"
                        )
                        (line,) = ax.plot(
                            x,
                            mean,
                            color=palette[algorithm, discount],
                            linestyle="--" if shared else "-",
                            linewidth=2.0,
                            label=label,
                        )
                        if max(count, default=0) > 1:
                            ax.fill_between(
                                x,
                                [value - error for value, error in zip(mean, sem, strict=True)],
                                [value + error for value, error in zip(mean, sem, strict=True)],
                                color=palette[algorithm, discount],
                                alpha=0.12,
                            )
                        if label not in labels:
                            handles.append(line)
                            labels.append(label)
            if row == 0:
                ax.set_title(task)
            if column == 0:
                ax.set_ylabel(metric_label)
            if row == 1:
                ax.set_xlabel("environment steps")
            ax.grid(alpha=0.25)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(6, 6))
    fig.suptitle("Lagrange-temperature diagnostics", fontsize=15)
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, 0.95))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    written = _save_figure(fig, output, formats)
    plt.close(fig)
    return written


def plot_coverage(
    runs: Sequence[RunRecord], output: pathlib.Path, formats: Sequence[str]
) -> list[pathlib.Path]:
    plt, colors = _require_matplotlib()
    import numpy as np

    tasks = _ordered_tasks(runs)
    conditions = [
        (algorithm, discount, shared)
        for algorithm in ALGORITHM_ORDER
        for discount in DISCOUNT_ORDER
        for shared in COEFFICIENT_ORDER
    ]
    matrix = np.full((len(tasks), len(conditions)), np.nan)
    counts = np.zeros_like(matrix, dtype=int)
    states: dict[tuple[int, int], set[str]] = defaultdict(set)
    for row, task in enumerate(tasks):
        for column, condition in enumerate(conditions):
            cell = [
                run
                for run in runs
                if (run.task, run.algorithm, run.discount_mode, run.shared_coefficient)
                == (task, *condition)
            ]
            if cell:
                matrix[row, column] = sum(run.completion for run in cell) / len(cell)
                counts[row, column] = len(cell)
                states[row, column] = {run.state for run in cell}
    fig, ax = plt.subplots(figsize=(18, max(3.2, 1.25 * len(tasks))))
    cmap = colors.LinearSegmentedColormap.from_list("completion", ["#d73027", "#fee08b", "#1a9850"])
    ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")
    for row in range(len(tasks)):
        for column in range(len(conditions)):
            if not math.isfinite(matrix[row, column]):
                label = "missing"
            else:
                state = ",".join(sorted(states[row, column]))
                label = f"{matrix[row, column]:.0%}\nn={counts[row, column]}\n{state}"
            ax.text(column, row, label, ha="center", va="center", fontsize=7.5)
    labels = [
        f"{SHORT_ALGORITHM_LABELS[a]}\n{DISCOUNT_LABELS[d]}\n{COEFFICIENT_LABELS[s]}"
        for a, d, s in conditions
    ]
    ax.set_xticks(range(len(conditions)), labels, rotation=42, ha="right")
    ax.set_yticks(range(len(tasks)), tasks)
    ax.set_title("Run coverage: fraction of intended environment steps")
    fig.tight_layout()
    written = _save_figure(fig, output, formats)
    plt.close(fig)
    return written


def write_tables(
    runs: Sequence[RunRecord],
    effects: Sequence[PairEffect],
    output_dir: pathlib.Path,
    metric: str,
    tail_fraction: float,
) -> list[pathlib.Path]:
    summary_path = output_dir / "run_summary.csv"
    fields = (
        "project",
        "run_id",
        "name",
        "state",
        "task",
        "seed",
        "algorithm",
        "discount_mode",
        "shared_coefficient",
        "temperature_mode",
        "gamma",
        "lambda",
        "target_entropy",
        "max_steps",
        "expected_steps",
        "completion",
        "tail_score",
        "url",
    )
    with summary_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {
                    "project": run.project,
                    "run_id": run.run_id,
                    "name": run.name,
                    "state": run.state,
                    "task": run.task,
                    "seed": run.seed,
                    "algorithm": run.algorithm,
                    "discount_mode": run.discount_mode,
                    "shared_coefficient": run.shared_coefficient,
                    "temperature_mode": run.temperature_mode,
                    "gamma": run.gamma,
                    "lambda": run.lam,
                    "target_entropy": run.target_entropy,
                    "max_steps": int(run.max_steps),
                    "expected_steps": run.expected_steps,
                    "completion": run.completion,
                    "tail_score": tail_score(run.history.get(metric, []), run.max_steps, tail_fraction),
                    "url": run.url,
                }
            )
    effects_path = output_dir / "paired_effects.csv"
    effect_fields = tuple(field.name for field in dataclasses.fields(PairEffect))
    with effects_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=effect_fields)
        writer.writeheader()
        for effect in effects:
            writer.writerow(dataclasses.asdict(effect))
    return [summary_path, effects_path]


def write_report(
    runs: Sequence[RunRecord],
    effects: Sequence[PairEffect],
    output_dir: pathlib.Path,
    projects: Sequence[str],
    metric: str,
    tail_fraction: float,
) -> pathlib.Path:
    seeds_per_cell: dict[tuple[Any, ...], set[int]] = defaultdict(set)
    for run in runs:
        seeds_per_cell[run.task, run.algorithm, run.discount_mode, run.shared_coefficient].add(run.seed)
    replicate_counts = [len(seeds) for seeds in seeds_per_cell.values()]
    partial = sum(run.completion < 0.98 for run in runs)
    gamma_by_discount = {
        discount: sorted({run.gamma for run in runs if run.discount_mode == discount and run.gamma is not None})
        for discount in DISCOUNT_ORDER
    }
    gamma_description = "; ".join(
        f"{DISCOUNT_LABELS[discount]} gamma={','.join(f'{value:g}' for value in values) or 'unknown'}"
        for discount, values in gamma_by_discount.items()
    )
    lines = [
        "# DA-MDP hyperparameter report",
        "",
        f"Projects: {', '.join(projects)}",
        f"Runs after retry deduplication: {len(runs)}",
        f"Metric: `{metric}`",
        f"Final score: mean over the last {tail_fraction:.0%} of a curve.",
        f"Partial runs (<98% complete): {partial}",
        "",
        "## How to read the figures",
        "",
        "- `01_learning_curves` keeps each factorial condition separate. Shading is SEM and is only "
        "drawn when at least two seeds contribute at that step.",
        "- `02_final_heatmaps` shows final-window score, seed count, and completion in every cell.",
        "- `03_paired_effects` compares matched runs at their common horizon. Positive means the "
        "first term in the row label performed better.",
        "- `04_lagrange_diagnostics` shows learned temperature and entropy-gap behavior for PPO-dual "
        "and REPPO.",
        "- `05_run_coverage` should be checked before interpreting any other figure.",
        "",
        "## Statistical caution",
        "",
    ]
    if replicate_counts and min(replicate_counts) < 2:
        lines.append(
            "At least one condition has only one seed. Those comparisons are descriptive; they do not "
            "estimate between-seed uncertainty or establish statistical significance."
        )
    else:
        lines.append("Every observed condition has at least two seeds; learning-curve bands show SEM.")
    lines.extend(
        [
            "",
            "The discount comparison is a comparison of the complete configured discount conventions. "
            "If gamma differs between modes, placement and gamma are jointly changed and cannot be "
            "identified as separate causal effects from this matrix.",
            f"Observed discount configuration: {gamma_description}.",
            "",
            f"Matched comparisons available: {len(effects)}",
            "",
            "The CSV files contain the underlying final scores and paired deltas for custom analysis.",
            "",
        ]
    )
    path = output_dir / "README.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def fetch_wandb_runs(
    entity: str,
    projects: Sequence[str],
    step_key: str,
    metrics: Sequence[str],
    expected_steps: int,
    timeout: int,
) -> list[RunRecord]:
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "Downloading runs requires wandb. Install it with `uv sync --extra mujoco-playground`."
        ) from exc
    api = wandb.Api(timeout=timeout)
    records: list[RunRecord] = []
    for project in projects:
        try:
            remote_runs = list(api.runs(f"{entity}/{project}"))
        except ValueError as exc:
            if "Could not find project" not in str(exc):
                raise
            try:
                available = sorted(item.name for item in api.projects(entity))
            except Exception:  # W&B may deny project listing even when direct run access is allowed.
                available = []
            similar = difflib.get_close_matches(project, available, n=5, cutoff=0.35)
            details = (
                f" Similar projects: {', '.join(similar)}."
                if similar
                else " No similarly named projects were visible to this account."
            )
            raise RuntimeError(
                f"W&B project {entity}/{project!s} does not exist or is not visible.{details} "
                "If this campaign uses W&B offline mode, sync its run directories before plotting. "
                "The script will not silently substitute another project because its hyperparameters "
                "may differ."
            ) from exc
        print(f"{project}: downloading {len(remote_runs)} run histories", file=sys.stderr)
        for index, remote in enumerate(remote_runs, start=1):
            # Do not pass ``keys`` here. W&B treats it as an all-keys row
            # filter, while PPO and REPPO do not share every diagnostic key.
            history = history_from_rows(
                remote.scan_history(page_size=10_000),
                step_key,
                metrics,
            )
            payload = {
                "project": project,
                "run_id": remote.id,
                "name": remote.name,
                "state": remote.state,
                "config": dict(remote.config),
                "history": history,
                "url": remote.url,
                "created_at": getattr(remote, "created_at", ""),
            }
            records.append(normalize_run_payload(payload, expected_steps))
            print(
                f"  [{index:02d}/{len(remote_runs):02d}] {remote.name}: "
                f"{records[-1].max_steps / 1e6:.1f}M steps",
                file=sys.stderr,
            )
    return records


def save_cache(runs: Sequence[RunRecord], path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    document = {"schema_version": 1, "runs": [dataclasses.asdict(run) for run in runs]}
    path.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_cache(path: pathlib.Path, expected_steps: int) -> list[RunRecord]:
    document = json.loads(path.read_text(encoding="utf-8"))
    payloads = document.get("runs", []) if isinstance(document, Mapping) else document
    if not isinstance(payloads, list):
        raise ValueError(f"Invalid run cache: {path}")
    records = []
    for payload in payloads:
        if not isinstance(payload, Mapping):
            continue
        if "algorithm" in payload and "discount_mode" in payload:
            values = dict(payload)
            values.setdefault("expected_steps", expected_steps)
            values["history"] = {
                metric: _clean_points(points) for metric, points in values.get("history", {}).items()
            }
            records.append(RunRecord(**values))
        else:
            records.append(normalize_run_payload(payload, expected_steps))
    return records


def generate_report(
    runs: Sequence[RunRecord],
    output_dir: pathlib.Path,
    projects: Sequence[str],
    metric: str,
    smooth_window: int,
    tail_fraction: float,
    formats: Sequence[str],
) -> list[pathlib.Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = deduplicate_runs(runs)
    if not runs:
        raise ValueError("No DA-MDP runs were found.")
    effects = paired_effects(runs, metric, tail_fraction)
    written: list[pathlib.Path] = []
    written.extend(
        plot_learning_curves(runs, output_dir / "01_learning_curves", metric, smooth_window, formats)
    )
    written.extend(
        plot_final_heatmaps(runs, output_dir / "02_final_heatmaps", metric, tail_fraction, formats)
    )
    written.extend(plot_paired_effects(effects, output_dir / "03_paired_effects", formats))
    written.extend(
        plot_lagrange_diagnostics(runs, output_dir / "04_lagrange_diagnostics", smooth_window, formats)
    )
    written.extend(plot_coverage(runs, output_dir / "05_run_coverage", formats))
    written.extend(write_tables(runs, effects, output_dir, metric, tail_fraction))
    written.append(write_report(runs, effects, output_dir, projects, metric, tail_fraction))
    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entity", required=True, help="W&B entity/username")
    parser.add_argument(
        "--project",
        action="append",
        dest="projects",
        help=f"W&B project (repeatable; default: {DEFAULT_PROJECT})",
    )
    parser.add_argument(
        "--output-dir", type=pathlib.Path, default=pathlib.Path("plots/da_mdp_hyperparameters")
    )
    parser.add_argument("--cache", type=pathlib.Path, help="Cache path (default: OUTPUT_DIR/runs.json)")
    parser.add_argument("--offline", action="store_true", help="Read the cache without contacting W&B")
    parser.add_argument(
        "--refresh", action="store_true", help="Download W&B even if a cache already exists"
    )
    parser.add_argument("--metric", default=DEFAULT_METRIC)
    parser.add_argument("--step-key", default=DEFAULT_STEP_KEY)
    parser.add_argument("--expected-steps", type=int, default=50_000_000)
    parser.add_argument("--smooth-window", type=int, default=5)
    parser.add_argument("--tail-fraction", type=float, default=0.10)
    parser.add_argument("--formats", default="png", help="Comma-separated output formats, e.g. png,pdf")
    parser.add_argument("--wandb-timeout", type=int, default=60)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.expected_steps <= 0:
        raise ValueError("--expected-steps must be positive")
    if args.smooth_window <= 0:
        raise ValueError("--smooth-window must be positive")
    if not 0 < args.tail_fraction <= 1:
        raise ValueError("--tail-fraction must be in (0, 1]")
    projects = args.projects or [DEFAULT_PROJECT]
    formats = tuple(item.strip().lstrip(".") for item in args.formats.split(",") if item.strip())
    if not formats:
        raise ValueError("--formats must contain at least one format")
    cache = args.cache or args.output_dir / "runs.json"
    metrics = tuple(dict.fromkeys((args.metric, *HISTORY_METRICS)))
    if args.offline:
        if not cache.exists():
            raise FileNotFoundError(f"Offline cache does not exist: {cache}")
        runs = load_cache(cache, args.expected_steps)
    elif cache.exists() and not args.refresh:
        print(f"Using cached runs from {cache}; pass --refresh to update them.", file=sys.stderr)
        runs = load_cache(cache, args.expected_steps)
    else:
        try:
            runs = fetch_wandb_runs(
                args.entity,
                projects,
                args.step_key,
                metrics,
                args.expected_steps,
                args.wandb_timeout,
            )
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        save_cache(runs, cache)
    written = generate_report(
        runs,
        args.output_dir,
        projects,
        args.metric,
        args.smooth_window,
        args.tail_fraction,
        formats,
    )
    print(f"Wrote {len(written)} report files to {args.output_dir}")
    for path in written:
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
