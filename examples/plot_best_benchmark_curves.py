#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import numpy as np
import pathlib
import shutil
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.benchmark_report import (  # ruff: ignore[module-import-not-at-top-of-file]
    aggregate_settings,
    evaluation_rows,
    load_runs,
)
from examples.benchmark_utils import (  # ruff: ignore[module-import-not-at-top-of-file]
    DMC_CONTROL_SUITE_TASKS,
    TUNING_TASKS,
    atomic_write_json,
)

ALGORITHM_ORDER = (
    "ppo",
    "da_mdp_ppo",
    "reppo",
    "da_mdp_reppo",
    "maxent_freppo",
    "da_mdp_freppo",
    "maxent_wpo",
    "da_mdp_wpo",
    "da_mdp_maxent_wpo",
)
PLOT_TASKS = DMC_CONTROL_SUITE_TASKS
ALGORITHM_LABELS = {
    "ppo": "PPO",
    "da_mdp_ppo": "DA-MDP: PPO",
    "reppo": "REPPO",
    "da_mdp_reppo": "DA-MDP: REPPO",
    "maxent_freppo": "MaxEntFREPPO",
    "da_mdp_freppo": "DA-MDP: FREPPO",
    "maxent_wpo": "MaxEntWPO",
    "da_mdp_wpo": "DA-MDP: WPO",
    "da_mdp_maxent_wpo": "DA-MDP: MaxEntWPO",
}
ALGORITHM_COLORS = {
    "ppo": "#4c78a8",
    "da_mdp_ppo": "#72b7b2",
    "reppo": "#f58518",
    "da_mdp_reppo": "#eeca3b",
    "maxent_freppo": "#54a24b",
    "da_mdp_freppo": "#b279a2",
    "maxent_wpo": "#e45756",
    "da_mdp_wpo": "#ff9da6",
    "da_mdp_maxent_wpo": "#79706e",
}
# A high-contrast palette beginning with the colorblind-friendly Okabe-Ito
# colors and extending with distinguishable Tableau/Tol colors. Comparison
# plots assign colors to complete
# (algorithm, setting) series rather than to algorithms, so ablations of one
# algorithm remain visually distinguishable.
SETTING_COLORS = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#6F4E37",
    "#56B4E9",
    "#4D4D4D",
    "#882255",
    "#44AA99",
    "#332288",
    "#999933",
    "#117733",
    "#88CCEE",
    "#DDCC77",
    "#AA4499",
    "#661100",
    "#6699CC",
    "#AA4466",
    "#4477AA",
)
LINE_STYLES = ("-", "--", ":", "-.")
ERROR_BAND_MODES = ("none", "std", "sem")
LIGHTWEIGHT_RESULT_FILES = (
    "run.json",
    "status.json",
    "metrics.jsonl",
    "training_summary.json",
    "failure.json",
    "resolved_config.yaml",
    "evaluation_*.json",
)
EXCLUDED_CAMPAIGN_PREFIXES = ("packing_", "preflight")


def _run_environment_steps(record: dict[str, Any]) -> int:
    metrics = record.get("metrics") or []
    if metrics:
        return max(int(point.get("environment_steps", 0)) for point in metrics)
    for document_name in ("summary", "failure", "status"):
        document = record.get(document_name) or {}
        if document.get("environment_steps") is not None:
            return int(document["environment_steps"])
    return 0


def is_study_record(record: dict[str, Any]) -> bool:
    campaign = str(record.get("campaign", ""))
    return not campaign.startswith(EXCLUDED_CAMPAIGN_PREFIXES)


def parse_setting_overrides(values: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected ALGORITHM=SETTING for --setting, got {value!r}.")
        algorithm, setting = (part.strip() for part in value.split("=", maxsplit=1))
        if not algorithm or not setting:
            raise ValueError(f"Expected ALGORITHM=SETTING for --setting, got {value!r}.")
        overrides[algorithm] = setting
    return overrides


def parse_comparison_settings(values: list[str]) -> list[tuple[str, str]]:
    comparisons: list[tuple[str, str]] = []
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected ALGORITHM=SETTING for --compare-setting, got {value!r}.")
        algorithm, setting = (part.strip() for part in value.split("=", maxsplit=1))
        if not algorithm or not setting:
            raise ValueError(f"Expected ALGORITHM=SETTING for --compare-setting, got {value!r}.")
        pair = (algorithm, setting)
        if pair not in comparisons:
            comparisons.append(pair)
    return comparisons


def select_best_settings(
    records: list[dict[str, Any]],
    overrides: dict[str, str] | None = None,
) -> tuple[dict[str, str], dict[str, dict[str, Any]]]:
    """Select one shared setting per algorithm from evaluations available so far."""
    overrides = overrides or {}
    aggregates = aggregate_settings(evaluation_rows(records))
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for aggregate in aggregates:
        candidates[str(aggregate["algorithm"])].append(aggregate)

    available_settings: dict[str, set[str]] = defaultdict(set)
    for record in records:
        available_settings[str(record["algorithm"])].add(str(record["setting_id"]))

    selected: dict[str, str] = {}
    details: dict[str, dict[str, Any]] = {}
    for algorithm in ALGORITHM_ORDER:
        requested = overrides.get(algorithm)
        if requested is not None:
            if requested not in available_settings.get(algorithm, set()):
                available = ", ".join(sorted(available_settings.get(algorithm, set()))) or "none"
                raise ValueError(f"Unknown setting {requested!r} for {algorithm}; available settings: {available}.")
            selected[algorithm] = requested
            matching = [item for item in candidates.get(algorithm, []) if item["setting_id"] == requested]
            details[algorithm] = (
                dict(matching[0])
                if matching
                else {
                    "algorithm": algorithm,
                    "setting_id": requested,
                    "selection_reason": "manual override without a completed deterministic evaluation",
                    "tasks": {},
                    "macro_mean": None,
                    "worst_environment": None,
                }
            )
            details[algorithm]["selection_reason"] = "manual override"
            continue

        evaluated = candidates.get(algorithm, [])
        if evaluated:
            best = max(
                evaluated,
                key=lambda item: (
                    float(item["macro_mean"]),
                    len(item["tasks"]),
                    float(item["worst_environment"]),
                ),
            )
            selected[algorithm] = str(best["setting_id"])
            details[algorithm] = {
                **best,
                "selection_reason": "highest macro-mean deterministic normalized return available so far",
            }
            continue

        setting_steps: dict[str, int] = defaultdict(int)
        for record in records:
            if record["algorithm"] == algorithm:
                setting = str(record["setting_id"])
                setting_steps[setting] = max(setting_steps[setting], _run_environment_steps(record))
        if setting_steps:
            setting = max(setting_steps, key=setting_steps.__getitem__)
            selected[algorithm] = setting
            details[algorithm] = {
                "algorithm": algorithm,
                "setting_id": setting,
                "selection_reason": "longest training run; no deterministic evaluation is available",
                "tasks": {},
                "macro_mean": None,
                "worst_environment": None,
            }
    return selected, details


def select_curve_records(
    records: list[dict[str, Any]],
    selected_settings: dict[str, str],
) -> list[dict[str, Any]]:
    return select_setting_curve_records(records, list(selected_settings.items()))


def select_setting_curve_records(
    records: list[dict[str, Any]],
    setting_series: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Keep the longest curve for duplicate algorithm/task/setting/seed runs."""
    requested = set(setting_series)
    series_order = {pair: index for index, pair in enumerate(setting_series)}
    longest: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for record in records:
        algorithm = str(record["algorithm"])
        setting_id = str(record["setting_id"])
        if (algorithm, setting_id) not in requested:
            continue
        points = [point for point in record.get("metrics", []) if point.get("train_mean_reward") is not None]
        if not points:
            continue
        key = (algorithm, setting_id, str(record["task_id"]), int(record["seed"]))
        previous = longest.get(key)
        if previous is None or _run_environment_steps(record) > _run_environment_steps(previous):
            longest[key] = record
    return sorted(
        longest.values(),
        key=lambda record: (
            PLOT_TASKS.index(record["task_id"]) if record["task_id"] in PLOT_TASKS else len(PLOT_TASKS),
            series_order[str(record["algorithm"]), str(record["setting_id"])],
            int(record["seed"]),
        ),
    )


def available_setting_series(records: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return every algorithm/setting pair with at least one training-reward point."""
    available = {
        (str(record["algorithm"]), str(record["setting_id"]))
        for record in records
        if any(point.get("train_mean_reward") is not None for point in record.get("metrics", []))
    }
    algorithm_rank = {algorithm: index for index, algorithm in enumerate(ALGORITHM_ORDER)}
    return sorted(
        available,
        key=lambda pair: (
            algorithm_rank.get(pair[0], len(ALGORITHM_ORDER)),
            pair[0],
            pair[1] != "default",
            pair[1],
        ),
    )


def select_best_complete_reppo_baseline(
    records: list[dict[str, Any]],
    tasks: tuple[str, ...],
) -> tuple[str, dict[str, Any]]:
    """Select the best non-momentum REPPO setting covering every requested task."""
    task_set = set(tasks)
    baseline_records = [
        record
        for record in records
        if str(record["algorithm"]) == "reppo"
        and str((record.get("algorithm_config") or {}).get("class_name", "")) != "MomentumREPPO"
        and str(record["task_id"]) in task_set
    ]
    tasks_by_setting: dict[str, set[str]] = defaultdict(set)
    for record in baseline_records:
        if any(point.get("train_mean_reward") is not None for point in record.get("metrics", [])):
            tasks_by_setting[str(record["setting_id"])].add(str(record["task_id"]))
    complete_settings = {
        setting_id for setting_id, available_tasks in tasks_by_setting.items() if task_set <= available_tasks
    }
    if not complete_settings:
        raise ValueError("No non-momentum REPPO setting covers every requested baseline task.")
    complete_records = [record for record in baseline_records if str(record["setting_id"]) in complete_settings]
    selected, details = select_best_settings(complete_records)
    setting_id = selected.get("reppo")
    if setting_id is None:
        raise ValueError("Could not select a non-momentum REPPO baseline.")
    return setting_id, details["reppo"]


def setting_series_styles(
    setting_series: list[tuple[str, str]],
    *,
    color_by: str,
) -> dict[tuple[str, str], dict[str, str]]:
    """Assign deterministic colors and line styles to plotted series."""
    if color_by not in {"algorithm", "series"}:
        raise ValueError(f"Unsupported color mode {color_by!r}.")

    styles: dict[tuple[str, str], dict[str, str]] = {}
    setting_count: dict[str, int] = defaultdict(int)
    for series_index, pair in enumerate(setting_series):
        algorithm, _ = pair
        if color_by == "algorithm":
            algorithm_index = setting_count[algorithm]
            color = ALGORITHM_COLORS.get(algorithm, "#777777")
            line_style = LINE_STYLES[algorithm_index % len(LINE_STYLES)]
            setting_count[algorithm] += 1
        else:
            color = SETTING_COLORS[series_index % len(SETTING_COLORS)]
            line_style = LINE_STYLES[series_index % len(LINE_STYLES)]
        styles[pair] = {"color": color, "linestyle": line_style}
    return styles


def _compact_learning_rate(value: Any) -> str:
    """Format a learning rate compactly without a zero-padded exponent."""
    number = float(value)
    mantissa, exponent = f"{number:.3e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def setting_series_label(
    algorithm: str,
    setting_id: str,
    algorithm_config: dict[str, Any] | None = None,
    policy_config: dict[str, Any] | None = None,
) -> str:
    """Return a self-contained legend label for DA-MDP experiment settings."""
    algorithm_label = ALGORITHM_LABELS.get(algorithm, algorithm)
    if algorithm != "da_mdp_ppo":
        return f"{algorithm_label} ({setting_id})"

    config = algorithm_config or {}
    policy = policy_config or {}
    diffusion_details: list[str] = []
    optimization_details: list[str] = []

    requested_schedule = str(policy.get("dt_schedule", "")).lower()
    if requested_schedule in {"dime", "dime_cosine", "dime_cosine_squared"} or "dimecos" in setting_id:
        diffusion_details.append("released cosine")
    elif requested_schedule in {"cosine_squared", "squared_cosine"}:
        diffusion_details.append(r"front-loaded $\cos^2$" if "frontloaded" in setting_id else r"$\cos^2$")
    elif requested_schedule == "auto":
        auto_is_cosine_squared = str(policy.get("sde_formulation", "dmerl_langevin")).lower() in {
            "dmerl",
            "langevin",
            "dmerl_langevin",
        } and bool(policy.get("use_shared_transition_coefficient", False))
        diffusion_details.append(r"$\cos^2$ (auto)" if auto_is_cosine_squared else "auto schedule")
    elif requested_schedule == "explicit":
        diffusion_details.append("linear" if setting_id.startswith("linear") else "explicit schedule")
    elif "cos2" in setting_id:
        diffusion_details.append(r"$\cos^2$")
    elif "dmerl_langevin" in setting_id:
        diffusion_details.append("linear")

    if policy.get("action_chunk_size") is not None:
        diffusion_details.append(f"C={int(policy['action_chunk_size'])}")
    if policy.get("use_shared_transition_coefficient"):
        diffusion_details.append(r"shared $\beta$")
    if policy.get("prior_std") is not None:
        diffusion_details.append(rf"$\sigma_0$={float(policy['prior_std']):g}")
    if policy.get("friction") is not None:
        friction = float(policy["friction"])
        diffusion_details.append(
            rf"$f_0$={friction:g}$\to$learned" if policy.get("learn_friction") else rf"$f$={friction:g}"
        )
    if policy.get("learn_eta"):
        diffusion_details.append(r"learned $\eta_i$")
    elif policy.get("learn_dt"):
        diffusion_details.append(r"learned $dt_i$")
    elif policy:
        diffusion_details.append(r"fixed $dt_i$")

    if "logdual" in setting_id or config.get("use_log_dual_loss") or config.get("use_log_temperature_dual_loss"):
        optimization_details.append("log dual")
    elif "lagrangian" in setting_id:
        optimization_details.append("exponential dual")
    if "separateentropy" in setting_id:
        optimization_details.append("separate entropy")
    entropy_mode = config.get("entropy_actor_loss_mode")
    entropy_mode_labels = {
        "soft_advantage": "soft reward inside PPO",
        "on_policy": "fresh on-policy path loss",
        "importance_sampled_active": "IS path loss + active mask",
    }
    if entropy_mode in entropy_mode_labels:
        optimization_details.append(entropy_mode_labels[str(entropy_mode)])
    if config.get("normalize_advantage_per_mini_batch"):
        optimization_details.append("normalized advantages")
    if config.get("num_learning_epochs") is not None:
        optimization_details.append(f"{int(config['num_learning_epochs'])} epochs")
    if config.get("num_mini_batches") is not None:
        optimization_details.append(f"{int(config['num_mini_batches'])} minibatches")
    if policy.get("init_alpha_temp") is not None:
        optimization_details.append(rf"$\alpha_0$={_compact_learning_rate(policy['init_alpha_temp'])}")
    elif "a2e5" in setting_id:
        optimization_details.append(r"$\alpha_0=2\times10^{-5}$")
    elif "a2e4" in setting_id:
        optimization_details.append(r"$\alpha_0=2\times10^{-4}$")
    if "target_entropy" in config:
        target_entropy = config["target_entropy"]
        optimization_details.append(
            r"path $H^*$=auto" if target_entropy is None else rf"path $H^*$={float(target_entropy):g}"
        )
    if "target_entropy_prior_std" in config:
        reference_std = config["target_entropy_prior_std"]
        optimization_details.append(
            "target prior=run prior" if reference_std is None else rf"target $\sigma_0$={float(reference_std):g}"
        )
    if config.get("learning_rate") is not None:
        optimization_details.append(f"policy LR={_compact_learning_rate(config['learning_rate'])}")
    if config.get("update_entropy_lagrangian") and config.get("temperature_lr") is not None:
        optimization_details.append(f"dual LR={_compact_learning_rate(config['temperature_lr'])}")
    if not diffusion_details and not optimization_details:
        return f"{algorithm_label} ({setting_id})"
    first_line = f"{algorithm_label}: {', '.join(diffusion_details)}" if diffusion_details else algorithm_label
    return "\n".join((first_line, ", ".join(optimization_details))) if optimization_details else first_line


def _configure_detailed_legend(figure: Any, handle_count: int) -> tuple[int, float]:
    """Allocate readable space for two-line setting labels below a figure."""
    if handle_count <= 0:
        return 1, 0.0
    columns = min(2, handle_count)
    rows = math.ceil(handle_count / columns)
    width, height = figure.get_size_inches()
    extra_height = 0.48 * rows
    figure.set_size_inches(width, height + extra_height, forward=True)
    bottom_margin = min(0.52, (extra_height + 0.42) / (height + extra_height))
    return columns, bottom_margin


def _smooth_values(values: np.ndarray, smooth_window: int) -> np.ndarray:
    if smooth_window <= 1 or values.size <= 1:
        return values
    window = min(int(smooth_window), int(values.size))
    kernel = np.ones(window, dtype=float) / float(window)
    smoothed = np.convolve(values, kernel, mode="valid")
    prefix = np.asarray(
        [statistics.fmean(values[:index]) for index in range(1, window)],
        dtype=float,
    )
    return np.concatenate((prefix, smoothed))


def reward_curve(
    record: dict[str, Any],
    x_axis: str,
    smooth_window: int = 1,
) -> tuple[np.ndarray, np.ndarray, str]:
    points = [point for point in record["metrics"] if point.get("train_mean_reward") is not None]
    rewards = np.asarray([float(point["train_mean_reward"]) for point in points], dtype=float)
    rewards = _smooth_values(rewards, smooth_window)

    if x_axis == "steps":
        x_values = np.asarray([float(point["environment_steps"]) for point in points], dtype=float)
        return x_values, rewards, "environment_steps"
    if x_axis != "wallclock":
        raise ValueError(f"Unsupported x-axis {x_axis!r}.")

    elapsed = []
    cumulative_iteration_seconds = 0.0
    exact = True
    for point in points:
        cumulative_iteration_seconds += float(point.get("iteration_time_seconds", 0.0))
        wall_time = point.get("elapsed_wall_time_seconds", point.get("wall_time_seconds"))
        if wall_time is None:
            exact = False
            wall_time = cumulative_iteration_seconds
        elapsed.append(float(wall_time))
    source = "logged_elapsed_wall_time" if exact else "cumulative_iteration_time_fallback"
    return np.asarray(elapsed, dtype=float), rewards, source


def metric_curve(
    record: dict[str, Any],
    metric: str,
    smooth_window: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return one finite diagnostic metric against environment steps."""
    points = [
        point
        for point in record.get("metrics", [])
        if point.get("environment_steps") is not None
        and point.get(metric) is not None
        and math.isfinite(float(point[metric]))
    ]
    x_values = np.asarray(
        [float(point["environment_steps"]) for point in points],
        dtype=float,
    )
    values = np.asarray([float(point[metric]) for point in points], dtype=float)
    return x_values, _smooth_values(values, smooth_window)


def normalized_training_curve(
    record: dict[str, Any],
    smooth_window: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the evaluation-compatible per-step training reward curve."""
    points = [
        point
        for point in record["metrics"]
        if point.get("train_mean_reward") is not None
        and point.get("train_mean_episode_length") is not None
        and float(point["train_mean_episode_length"]) > 0.0
    ]
    x_values = np.asarray(
        [float(point["environment_steps"]) for point in points],
        dtype=float,
    )
    rewards = np.asarray(
        [float(point["train_mean_reward"]) / float(point["train_mean_episode_length"]) for point in points],
        dtype=float,
    )
    return x_values, _smooth_values(rewards, smooth_window)


def momentum_hyperparameter_label(record: dict[str, Any]) -> str:
    setting_id = str(record["setting_id"])
    config = record.get("algorithm_config") or {}
    if str(record["algorithm"]) == "da_mdp_ppo":
        return setting_series_label(
            "da_mdp_ppo",
            setting_id,
            config,
            record.get("policy_config") or {},
        )
    if str(config.get("class_name")) != "MomentumREPPO":
        return f"{ALGORITHM_LABELS.get(str(record['algorithm']), record['algorithm'])} ({setting_id})"

    beta = float(config.get("momentum_step_fraction", 0.0))
    alpha = float(config.get("init_alpha_momentum", 0.0))
    reference = str(config.get("momentum_reference_mode", "previous"))
    if reference == "ema":
        rho = float(config.get("momentum_ema_beta", 0.0))
        if 0.0 < rho < 1.0:
            half_life = math.log(0.5) / math.log(rho)
            rounded_half_life = round(half_life)
            half_life_text = (
                str(rounded_half_life)
                if math.isclose(half_life, rounded_half_life, rel_tol=1.0e-6)
                else f"{half_life:.3g}"
            )
            reference_text = f"ema(h={half_life_text}, rho={rho:.3g})"
        else:
            reference_text = f"ema(rho={rho:.3g})"
    else:
        reference_text = "previous"
    return f"{setting_id} | beta={beta:.3g}, alpha_m0={alpha:.3g}, ref={reference_text}"


def _mean_curve(
    curves: list[tuple[np.ndarray, np.ndarray]],
    error_band: str = "std",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int] | None:
    if error_band not in ERROR_BAND_MODES:
        raise ValueError(f"Unsupported error-band mode {error_band!r}; choose from {', '.join(ERROR_BAND_MODES)}.")
    if not curves:
        return None
    if len(curves) == 1:
        x_values, rewards = curves[0]
        return x_values, rewards, rewards, rewards, 1
    start = max(float(x_values[0]) for x_values, _ in curves)
    end = min(float(x_values[-1]) for x_values, _ in curves)
    if end <= start:
        return None
    grid = np.linspace(start, end, 240)
    interpolated = np.vstack([np.interp(grid, x_values, rewards) for x_values, rewards in curves])
    mean = np.mean(interpolated, axis=0)
    spread = np.zeros_like(mean)
    if error_band != "none":
        spread = np.std(interpolated, axis=0, ddof=1)
        if error_band == "sem":
            spread = spread / math.sqrt(len(curves))
    return grid, mean, mean - spread, mean + spread, len(curves)


def _error_band_title_suffix(error_band: str) -> str:
    if error_band == "std":
        return "; shading is ±1 seed SD"
    if error_band == "sem":
        return "; shading is ±1 seed SEM"
    return ""


def _available_tasks(records: list[dict[str, Any]], requested_tasks: tuple[str, ...]) -> tuple[str, ...]:
    present = {str(record["task_id"]) for record in records}
    return tuple(task for task in requested_tasks if task in present)


def mean_normalized_task_curve(
    records: list[dict[str, Any]],
    tasks: tuple[str, ...],
    smooth_window: int = 1,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Average equally weighted per-step reward curves over every requested task."""
    task_curves: list[tuple[np.ndarray, np.ndarray]] = []
    for task in tasks:
        seed_curves = []
        for record in records:
            if str(record["task_id"]) != task:
                continue
            x_values, rewards = normalized_training_curve(
                record,
                smooth_window=smooth_window,
            )
            if x_values.size:
                seed_curves.append((x_values, rewards))
        task_mean = _mean_curve(seed_curves, error_band="none")
        if task_mean is None:
            return None
        task_curves.append((task_mean[0], task_mean[1]))

    aggregate = _mean_curve(task_curves, error_band="none")
    if aggregate is None:
        return None
    return aggregate[0], aggregate[1]


def plot_mean_normalized_task_curves(
    records: list[dict[str, Any]],
    setting_series: list[tuple[str, str]],
    output: pathlib.Path,
    *,
    tasks: tuple[str, ...],
    smooth_window: int,
) -> list[dict[str, Any]]:
    """Plot each setting's equally weighted mean over a complete task set."""
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Matplotlib is required. Run with `uv run --with 'matplotlib>=3.10,<4' python ...`."
        ) from error

    selected_records = select_setting_curve_records(records, setting_series)
    styles = setting_series_styles(setting_series, color_by="series")
    figure, axis = plt.subplots(figsize=(15, 8))
    metadata = []
    for algorithm, setting_id in setting_series:
        series_records = [
            record
            for record in selected_records
            if record["algorithm"] == algorithm and str(record["setting_id"]) == setting_id
        ]
        aggregate = mean_normalized_task_curve(
            series_records,
            tasks,
            smooth_window=smooth_window,
        )
        if aggregate is None:
            continue
        label = momentum_hyperparameter_label(series_records[0])
        style = styles[algorithm, setting_id]
        axis.plot(
            aggregate[0] / 1.0e6,
            aggregate[1],
            color=style["color"],
            linestyle=style["linestyle"],
            linewidth=2.2,
            label=label,
        )
        metadata.append({
            "algorithm": algorithm,
            "setting_id": setting_id,
            "label": label,
            "tasks": list(tasks),
            "environment_steps": int(aggregate[0][-1]),
        })

    if not metadata:
        plt.close(figure)
        return []
    axis.set_xlabel("Environment steps per task (millions)")
    axis.set_ylabel("Mean training reward per episode step")
    axis.set_title(
        f"Mean normalized training curve across {len(tasks)} environments\n"
        "Each environment has equal weight; incomplete task sets are omitted"
    )
    axis.grid(alpha=0.25)
    legend_columns = min(3, len(metadata))
    axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=legend_columns,
        fontsize=8,
        frameon=False,
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return metadata


def plot_reward_curves(
    records: list[dict[str, Any]],
    selected_settings: dict[str, str],
    output: pathlib.Path,
    *,
    x_axis: str,
    tasks: tuple[str, ...],
    smooth_window: int,
    error_band: str,
) -> list[dict[str, Any]]:
    return plot_setting_curves(
        records,
        list(selected_settings.items()),
        output,
        x_axis=x_axis,
        tasks=tasks,
        smooth_window=smooth_window,
        title=(
            "Best shared hyperparameter setting per algorithm so far\n"
            "Individual seeds are thin when multiple; thick lines are seed means"
            f"{_error_band_title_suffix(error_band)}"
        ),
        color_by="algorithm",
        error_band=error_band,
    )


def plot_setting_curves(
    records: list[dict[str, Any]],
    setting_series: list[tuple[str, str]],
    output: pathlib.Path,
    *,
    x_axis: str,
    tasks: tuple[str, ...],
    smooth_window: int,
    title: str,
    color_by: str = "series",
    error_band: str = "std",
) -> list[dict[str, Any]]:
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Matplotlib is required. Run with `uv run --with 'matplotlib>=3.10,<4' python ...`."
        ) from error

    selected_records = select_setting_curve_records(records, setting_series)
    tasks = _available_tasks(selected_records, tasks)
    if not selected_records or not tasks:
        raise ValueError("No reward curves matched the selected settings and tasks.")

    series_styles = setting_series_styles(setting_series, color_by=color_by)

    figure, axes = plt.subplots(
        1,
        len(tasks),
        figsize=(5.2 * len(tasks), 4.6),
        squeeze=False,
        sharex=False,
    )
    curve_metadata = []
    for task, axis in zip(tasks, axes.flat, strict=True):
        for algorithm, setting_id in setting_series:
            series_records = [
                record
                for record in selected_records
                if record["task_id"] == task
                and record["algorithm"] == algorithm
                and str(record["setting_id"]) == setting_id
            ]
            curves = []
            style = series_styles[algorithm, setting_id]
            line_style = style["linestyle"]
            color = style["color"]
            for record in series_records:
                x_values, rewards, wall_time_source = reward_curve(
                    record,
                    x_axis,
                    smooth_window=smooth_window,
                )
                plotted_x = x_values / 1.0e6 if x_axis == "steps" else x_values / 3600.0
                curves.append((plotted_x, rewards))
                if len(series_records) > 1:
                    axis.plot(
                        plotted_x,
                        rewards,
                        color=color,
                        linestyle=line_style,
                        linewidth=1.0,
                        alpha=0.24,
                    )
                curve_metadata.append({
                    "algorithm": algorithm,
                    "setting_id": setting_id,
                    "task_id": task,
                    "seed": int(record["seed"]),
                    "campaign": record["campaign"],
                    "run_id": record["run_id"],
                    "state": record["status"].get("state"),
                    "environment_steps": _run_environment_steps(record),
                    "wall_time_source": wall_time_source,
                    "color": color,
                    "linestyle": line_style,
                })
            mean = _mean_curve(curves, error_band)
            if mean is not None:
                if error_band != "none" and mean[4] > 1:
                    axis.fill_between(
                        mean[0],
                        mean[2],
                        mean[3],
                        color=color,
                        alpha=0.14,
                        linewidth=0.0,
                    )
                axis.plot(
                    mean[0],
                    mean[1],
                    color=color,
                    linestyle=line_style,
                    linewidth=2.2,
                    label=setting_series_label(
                        algorithm,
                        setting_id,
                        series_records[0].get("algorithm_config") if series_records else None,
                        series_records[0].get("policy_config") if series_records else None,
                    ),
                )

        axis.set_title(task)
        axis.set_xlabel(
            "Environment steps (millions)" if x_axis == "steps" else "Cumulative training wall-clock (hours)"
        )
        axis.set_ylabel("Training episode return")
        axis.grid(alpha=0.25)

    handles: dict[str, Any] = {}
    for axis in axes.flat:
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        handles.update(zip(axis_labels, axis_handles, strict=True))
    if handles:
        legend_columns, legend_margin = _configure_detailed_legend(figure, len(handles))
        figure.legend(
            handles.values(),
            handles.keys(),
            loc="lower center",
            ncol=legend_columns,
            fontsize=8.5,
            frameon=False,
        )
    else:
        legend_margin = 0.0
    figure.suptitle(title, fontsize=13)
    figure.tight_layout(rect=(0.0, legend_margin, 1.0, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return curve_metadata


def plot_diagnostic_setting_curves(
    records: list[dict[str, Any]],
    setting_series: list[tuple[str, str]],
    output: pathlib.Path,
    *,
    metric: str,
    ylabel: str,
    tasks: tuple[str, ...],
    smooth_window: int,
    error_band: str,
    log_y: bool = False,
    target_metric: str | None = None,
    reference_value: float | None = None,
) -> list[dict[str, Any]]:
    """Plot a logged optimization diagnostic for matched settings and tasks."""
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Matplotlib is required. Run with `uv run --with 'matplotlib>=3.10,<4' python ...`."
        ) from error

    selected_records = select_setting_curve_records(records, setting_series)
    tasks = _available_tasks(selected_records, tasks)
    if not selected_records or not tasks:
        return []
    series_styles = setting_series_styles(setting_series, color_by="series")
    figure, axes = plt.subplots(
        1,
        len(tasks),
        figsize=(5.2 * len(tasks), 4.6),
        squeeze=False,
        sharex=False,
    )
    curve_metadata: list[dict[str, Any]] = []
    plotted_curve_count = 0
    for task, axis in zip(tasks, axes.flat, strict=True):
        for algorithm, setting_id in setting_series:
            series_records = [
                record
                for record in selected_records
                if record["task_id"] == task
                and record["algorithm"] == algorithm
                and str(record["setting_id"]) == setting_id
            ]
            curves = []
            style = series_styles[algorithm, setting_id]
            for record in series_records:
                x_values, values = metric_curve(
                    record,
                    metric,
                    smooth_window=smooth_window,
                )
                if log_y:
                    positive = values > 0.0
                    x_values = x_values[positive]
                    values = values[positive]
                if not x_values.size:
                    continue
                plotted_x = x_values / 1.0e6
                curves.append((plotted_x, values))
                if len(series_records) > 1:
                    axis.plot(
                        plotted_x,
                        values,
                        color=style["color"],
                        linestyle=style["linestyle"],
                        linewidth=1.0,
                        alpha=0.24,
                    )
                curve_metadata.append({
                    "metric": metric,
                    "algorithm": algorithm,
                    "setting_id": setting_id,
                    "task_id": task,
                    "seed": int(record["seed"]),
                    "campaign": record["campaign"],
                    "run_id": record["run_id"],
                    "state": record["status"].get("state"),
                    "environment_steps": _run_environment_steps(record),
                })
            mean = _mean_curve(curves, error_band)
            if mean is None:
                continue
            plotted_curve_count += 1
            if error_band != "none" and mean[4] > 1:
                axis.fill_between(
                    mean[0],
                    mean[2],
                    mean[3],
                    color=style["color"],
                    alpha=0.14,
                    linewidth=0.0,
                )
            axis.plot(
                mean[0],
                mean[1],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=2.2,
                label=setting_series_label(
                    algorithm,
                    setting_id,
                    series_records[0].get("algorithm_config") if series_records else None,
                    series_records[0].get("policy_config") if series_records else None,
                ),
            )

        reference_values: list[float] = []
        if target_metric is not None:
            reference_values = sorted({
                float(point[target_metric])
                for record in selected_records
                if record["task_id"] == task
                for point in record.get("metrics", [])
                if point.get(target_metric) is not None and math.isfinite(float(point[target_metric]))
            })
        elif reference_value is not None:
            reference_values = [float(reference_value)]
        for index, value in enumerate(reference_values):
            axis.axhline(
                value,
                color="#555555",
                linestyle="--",
                linewidth=1.2,
                alpha=0.75,
                label="target" if index == 0 else f"target {value:g}",
            )
        axis.set_title(task)
        axis.set_xlabel("Environment steps (millions)")
        axis.set_ylabel(ylabel)
        if log_y:
            axis.set_yscale("log")
        axis.grid(alpha=0.25)

    if plotted_curve_count == 0:
        plt.close(figure)
        return []
    handles: dict[str, Any] = {}
    for axis in axes.flat:
        axis_handles, axis_labels = axis.get_legend_handles_labels()
        handles.update(zip(axis_labels, axis_handles, strict=True))
    legend_columns, legend_margin = _configure_detailed_legend(figure, len(handles))
    if handles:
        figure.legend(
            handles.values(),
            handles.keys(),
            loc="lower center",
            ncol=legend_columns,
            fontsize=8.5,
            frameon=False,
        )
    figure.suptitle(
        f"{ylabel} across matched DA-MDP settings{_error_band_title_suffix(error_band)}",
        fontsize=13,
    )
    figure.tight_layout(rect=(0.0, legend_margin, 1.0, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return curve_metadata


def comparison_setting_series(
    records: list[dict[str, Any]],
    selected_settings: dict[str, str],
    comparisons: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    available = {(str(record["algorithm"]), str(record["setting_id"])) for record in records}
    compared_algorithms = []
    for algorithm, setting_id in comparisons:
        if algorithm not in ALGORITHM_ORDER:
            raise ValueError(f"Unknown comparison algorithm {algorithm!r}.")
        if (algorithm, setting_id) not in available:
            algorithm_settings = sorted(
                setting for available_algorithm, setting in available if available_algorithm == algorithm
            )
            choices = ", ".join(algorithm_settings) or "none"
            raise ValueError(f"Unknown setting {setting_id!r} for {algorithm}; available settings: {choices}.")
        if algorithm not in compared_algorithms:
            compared_algorithms.append(algorithm)

    series: list[tuple[str, str]] = []
    for algorithm in compared_algorithms:
        if algorithm in selected_settings:
            series.append((algorithm, selected_settings[algorithm]))
        for pair in comparisons:
            if pair[0] == algorithm and pair not in series:
                series.append(pair)
    return series


def sync_lightweight_results(source: str, destination: pathlib.Path) -> None:
    if shutil.which("rsync") is None:
        raise RuntimeError("`rsync` is required for --sync-from but was not found.")
    destination.mkdir(parents=True, exist_ok=True)
    command = ["rsync", "-az", "--prune-empty-dirs"]
    command.extend(["--include", "*/"])
    for pattern in LIGHTWEIGHT_RESULT_FILES:
        command.extend(["--include", pattern])
    command.extend(["--exclude", "*", f"{source.rstrip('/')}/", f"{destination.resolve()}/"])
    subprocess.run(command, check=True)


def write_plots(
    root: pathlib.Path,
    output_dir: pathlib.Path,
    *,
    additional_roots: tuple[pathlib.Path, ...] = (),
    reppo_baseline_root: pathlib.Path | None = None,
    setting_overrides: dict[str, str] | None = None,
    comparison_settings: list[tuple[str, str]] | None = None,
    compare_all_settings: bool = False,
    tasks: tuple[str, ...] = TUNING_TASKS,
    smooth_window: int = 1,
    error_band: str = "std",
) -> dict[str, Any]:
    records = load_runs(root)
    for additional_root in additional_roots:
        records.extend(load_runs(additional_root))
    records = [record for record in records if is_study_record(record)]
    if not records:
        raise ValueError(f"No benchmark run artifacts were found below {root}.")
    reppo_baseline_setting = None
    reppo_baseline_details = None
    if reppo_baseline_root is not None:
        baseline_records = [record for record in load_runs(reppo_baseline_root) if is_study_record(record)]
        reppo_baseline_setting, reppo_baseline_details = select_best_complete_reppo_baseline(baseline_records, tasks)
        records.extend(
            record
            for record in baseline_records
            if str(record["algorithm"]) == "reppo"
            and str(record["setting_id"]) == reppo_baseline_setting
            and str((record.get("algorithm_config") or {}).get("class_name", "")) != "MomentumREPPO"
        )
    selected, selection_details = select_best_settings(records, setting_overrides)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_reward_curves(
        records,
        selected,
        output_dir / "reward_vs_environment_steps.png",
        x_axis="steps",
        tasks=tasks,
        smooth_window=smooth_window,
        error_band=error_band,
    )
    wallclock_metadata = plot_reward_curves(
        records,
        selected,
        output_dir / "reward_vs_wallclock.png",
        x_axis="wallclock",
        tasks=tasks,
        smooth_window=smooth_window,
        error_band=error_band,
    )
    requested_comparisons = list(comparison_settings or [])
    all_series = available_setting_series(records)
    if compare_all_settings:
        for pair in all_series:
            if pair not in requested_comparisons:
                requested_comparisons.append(pair)

    comparison_series: list[tuple[str, str]] = []
    comparison_metadata: list[dict[str, Any]] = []
    diagnostic_metadata: list[dict[str, Any]] = []
    diagnostic_plot_files: list[str] = []
    all_setting_plot_files: list[str] = []
    mean_across_tasks_metadata: list[dict[str, Any]] = []
    if requested_comparisons:
        comparison_series = comparison_setting_series(
            records,
            selected,
            requested_comparisons,
        )
        plot_setting_curves(
            records,
            comparison_series,
            output_dir / "reward_vs_environment_steps_setting_comparison.png",
            x_axis="steps",
            tasks=tasks,
            smooth_window=smooth_window,
            title=(
                "Matched hyperparameter-setting comparison\n"
                "Individual seeds are thin when multiple; thick lines are seed means"
                f"{_error_band_title_suffix(error_band)}"
            ),
            error_band=error_band,
        )
        comparison_metadata = plot_setting_curves(
            records,
            comparison_series,
            output_dir / "reward_vs_wallclock_setting_comparison.png",
            x_axis="wallclock",
            tasks=tasks,
            smooth_window=smooth_window,
            title=(
                "Matched hyperparameter-setting comparison\n"
                "Individual seeds are thin when multiple; thick lines are seed means"
                f"{_error_band_title_suffix(error_band)}"
            ),
            error_band=error_band,
        )
        diagnostic_specs = (
            (
                "learned_temperature_vs_environment_steps_setting_comparison.png",
                "Lagrange/temperature",
                "Learned temperature",
                True,
                None,
                None,
            ),
            (
                "entropy_lower_bound_vs_environment_steps_setting_comparison.png",
                "Entropy/lower_bound",
                "Entropy lower bound",
                False,
                "Entropy/target",
                None,
            ),
            (
                "entropy_gap_vs_environment_steps_setting_comparison.png",
                "Entropy/gap",
                "Entropy gap",
                False,
                None,
                0.0,
            ),
            (
                "ppo_clip_fraction_vs_environment_steps_setting_comparison.png",
                "PPO/clip_fraction",
                "PPO clip fraction",
                False,
                None,
                None,
            ),
            (
                "policy_kl_vs_environment_steps_setting_comparison.png",
                "Policy/local_or_chain_kl",
                "Policy KL",
                False,
                None,
                0.0,
            ),
            (
                "kl_lagrange_multiplier_vs_environment_steps_setting_comparison.png",
                "Lagrange/alpha_kl",
                "KL Lagrange multiplier",
                True,
                None,
                None,
            ),
        )
        for (
            filename,
            metric,
            ylabel,
            log_y,
            target_metric,
            reference_value,
        ) in diagnostic_specs:
            metadata = plot_diagnostic_setting_curves(
                records,
                comparison_series,
                output_dir / filename,
                metric=metric,
                ylabel=ylabel,
                tasks=tasks,
                smooth_window=smooth_window,
                error_band=error_band,
                log_y=log_y,
                target_metric=target_metric,
                reference_value=reference_value,
            )
            if metadata:
                diagnostic_plot_files.append(filename)
                diagnostic_metadata.extend(metadata)
    if compare_all_settings:
        for algorithm in ALGORITHM_ORDER:
            algorithm_series = [pair for pair in all_series if pair[0] == algorithm]
            if not algorithm_series:
                continue
            algorithm_label = ALGORITHM_LABELS.get(algorithm, algorithm)
            for x_axis, axis_label in (("steps", "environment_steps"), ("wallclock", "wallclock")):
                filename = f"reward_vs_{axis_label}_all_settings_{algorithm}.png"
                plot_setting_curves(
                    records,
                    algorithm_series,
                    output_dir / filename,
                    x_axis=x_axis,
                    tasks=tasks,
                    smooth_window=smooth_window,
                    title=(
                        f"All available {algorithm_label} settings\n"
                        "Individual seeds are thin when multiple; thick lines are seed means"
                        f"{_error_band_title_suffix(error_band)}"
                    ),
                    error_band=error_band,
                )
                all_setting_plot_files.append(filename)
            mean_filename = f"mean_normalized_reward_across_tasks_all_settings_{algorithm}.png"
            aggregate_metadata = plot_mean_normalized_task_curves(
                records,
                algorithm_series,
                output_dir / mean_filename,
                tasks=tasks,
                smooth_window=smooth_window,
            )
            if aggregate_metadata:
                all_setting_plot_files.append(mean_filename)
                mean_across_tasks_metadata.extend(aggregate_metadata)
    document = {
        "schema_version": 1,
        "generated_at_unix": time.time(),
        "root": str(root.resolve()),
        "additional_roots": [str(path.resolve()) for path in additional_roots],
        "reppo_baseline_root": (str(reppo_baseline_root.resolve()) if reppo_baseline_root is not None else None),
        "reppo_baseline_setting": reppo_baseline_setting,
        "reppo_baseline_details": reppo_baseline_details,
        "selected_settings": selected,
        "selection_details": selection_details,
        "comparison_setting_series": [
            {"algorithm": algorithm, "setting_id": setting_id} for algorithm, setting_id in comparison_series
        ],
        "compare_all_settings": compare_all_settings,
        "all_setting_series": [
            {"algorithm": algorithm, "setting_id": setting_id} for algorithm, setting_id in all_series
        ],
        "all_setting_plot_files": all_setting_plot_files,
        "tasks": list(tasks),
        "smooth_window": smooth_window,
        "error_band": error_band,
        "curves": wallclock_metadata,
        "comparison_curves": comparison_metadata,
        "diagnostic_plot_files": diagnostic_plot_files,
        "diagnostic_curves": diagnostic_metadata,
        "mean_across_tasks_curves": mean_across_tasks_metadata,
        "wallclock_fallback_runs": sorted({
            item["run_id"]
            for item in wallclock_metadata
            if item["wall_time_source"] == "cumulative_iteration_time_fallback"
        }),
    }
    atomic_write_json(output_dir / "selected_settings.json", document)
    return document


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot reward curves for each algorithm's best shared setting available so far."
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path("cluster_runs/mujoco_benchmark"),
        help="Local benchmark result tree.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=None,
        help="Plot destination (default: ROOT/plots).",
    )
    parser.add_argument(
        "--additional-root",
        action="append",
        default=[],
        type=pathlib.Path,
        help="Additional local benchmark result tree to include; may be repeated.",
    )
    parser.add_argument(
        "--sync-from",
        help="Optional rsync source, for example HOST:/absolute/path/to/mujoco_benchmark.",
    )
    parser.add_argument(
        "--reppo-baseline-root",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional benchmark result tree from which the best complete "
            "non-momentum REPPO setting is added to all-setting plots."
        ),
    )
    parser.add_argument(
        "--sync-reppo-baseline-from",
        help="Optional rsync source to update --reppo-baseline-root before plotting.",
    )
    parser.add_argument(
        "--setting",
        action="append",
        default=[],
        metavar="ALGORITHM=SETTING",
        help="Override automatic best-setting selection; may be repeated.",
    )
    parser.add_argument(
        "--compare-setting",
        action="append",
        default=[],
        metavar="ALGORITHM=SETTING",
        help=("Add a setting to a matched comparison against that algorithm's selected setting; may be repeated."),
    )
    parser.add_argument(
        "--all-settings",
        "--compare-all-settings",
        dest="compare_all_settings",
        action="store_true",
        help=(
            "Plot every discovered setting with training metrics, including readable "
            "per-algorithm environment-step and wall-clock comparisons."
        ),
    )
    parser.add_argument(
        "--tasks",
        default=",".join(TUNING_TASKS),
        help="Comma-separated tasks to plot.",
    )
    parser.add_argument(
        "--include-humanoid",
        action="store_true",
        help="Append HumanoidRun to --tasks when data are available.",
    )
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=1,
        help="Trailing moving-average window in logged points (default: 1, no extra smoothing).",
    )
    parser.add_argument(
        "--error-band",
        choices=ERROR_BAND_MODES,
        default="std",
        help=(
            "Seed uncertainty around the mean: std for ±1 standard deviation, "
            "sem for ±1 standard error, or none (default: std)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.smooth_window < 1:
        raise ValueError("--smooth-window must be at least 1.")
    if args.sync_from:
        sync_lightweight_results(args.sync_from, args.root)
    if args.sync_reppo_baseline_from:
        if args.reppo_baseline_root is None:
            raise ValueError("--sync-reppo-baseline-from requires --reppo-baseline-root.")
        sync_lightweight_results(
            args.sync_reppo_baseline_from,
            args.reppo_baseline_root,
        )
    tasks = tuple(task.strip() for task in args.tasks.split(",") if task.strip())
    if args.include_humanoid and "HumanoidRun" not in tasks:
        tasks = (*tasks, "HumanoidRun")
    unknown_tasks = sorted(set(tasks) - set(PLOT_TASKS))
    if unknown_tasks:
        raise ValueError(f"Unknown tasks: {', '.join(unknown_tasks)}.")
    output_dir = args.output_dir or args.root / "plots"
    result = write_plots(
        args.root,
        output_dir,
        additional_roots=tuple(args.additional_root),
        reppo_baseline_root=args.reppo_baseline_root,
        setting_overrides=parse_setting_overrides(args.setting),
        comparison_settings=parse_comparison_settings(args.compare_setting),
        compare_all_settings=args.compare_all_settings,
        tasks=tasks,
        smooth_window=args.smooth_window,
        error_band=args.error_band,
    )
    print(f"Wrote plots to {output_dir.resolve()}")
    for algorithm in ALGORITHM_ORDER:
        if algorithm in result["selected_settings"]:
            print(f"  {algorithm}: {result['selected_settings'][algorithm]}")
    if result["comparison_setting_series"]:
        print("Comparison settings:")
        for item in result["comparison_setting_series"]:
            print(f"  {item['algorithm']}: {item['setting_id']}")
    if result["all_setting_plot_files"]:
        print("All-setting plots:")
        for filename in result["all_setting_plot_files"]:
            print(f"  {filename}")
    if result["diagnostic_plot_files"]:
        print("Diagnostic plots:")
        for filename in result["diagnostic_plot_files"]:
            print(f"  {filename}")
    if result["reppo_baseline_setting"]:
        print(f"Non-momentum REPPO baseline: {result['reppo_baseline_setting']}")


if __name__ == "__main__":
    main()
