#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import pathlib
import re
import statistics
import sys
import textwrap
from collections import defaultdict
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.benchmark_utils import (  # ruff: ignore[module-import-not-at-top-of-file]
    FINAL_TASKS,
    TUNING_TASKS,
    atomic_write_json,
)

ALGORITHM_NAMES = {
    "PPO": "ppo",
    "REPPO": "reppo",
    "MomentumREPPO": "reppo",
    "MaxEntFREPPO": "maxent_freppo",
    "MaxEntWPO": "maxent_wpo",
    "DAMDPPPO": "da_mdp_ppo",
    "DAMDPREPPO": "da_mdp_reppo",
    "DiffusionPPO": "da_mdp_ppo",
    "DiffusionMaxEntREPPO": "da_mdp_reppo",
    "DiffusionMaxEntFREPPO": "da_mdp_freppo",
    "DAMDPWPO": "da_mdp_wpo",
    "DiffusionWPO": "da_mdp_wpo",
    "DiffusionMaxEntWPO": "da_mdp_maxent_wpo",
}

ALGORITHM_LABELS = {
    "ppo": "PPO",
    "reppo": "REPPO",
    "maxent_freppo": "MaxEntFREPPO",
    "maxent_wpo": "MaxEntWPO",
    "da_mdp_ppo": "DA-MDP: PPO",
    "da_mdp_reppo": "DA-MDP: REPPO",
    "da_mdp_freppo": "DA-MDP: FREPPO",
    "da_mdp_wpo": "DA-MDP: WPO",
    "da_mdp_maxent_wpo": "DA-MDP: MaxEntWPO",
}

ABLATION_COLORS = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#6F4E37",
    "#56B4E9",
    "#4D4D4D",
)

EXCLUDED_ANALYSIS_CAMPAIGN_MARKERS = (
    "preflight",
    "packing_",
    "recover_",
    "launcher_failures",
)


def _read_json(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _read_metrics(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _metric_mean(points: list[dict[str, Any]], candidates: tuple[str, ...]) -> float | None:
    for candidate in candidates:
        values = [float(point[candidate]) for point in points if point.get(candidate) is not None]
        if values:
            return statistics.fmean(values)
    return None


def load_runs(root: pathlib.Path) -> list[dict[str, Any]]:
    records = []
    for run_path in sorted(root.rglob("run.json")):
        run_dir = run_path.parent
        run_document = _read_json(run_path) or {}
        cfg = run_document.get("train_cfg", {})
        algorithm_class = cfg.get("algorithm", {}).get("class_name")
        record = {
            "run_id": run_document.get("run_id", run_dir.name),
            "run_dir": str(run_dir),
            "campaign": run_dir.parent.name,
            "algorithm": ALGORITHM_NAMES.get(str(algorithm_class), str(algorithm_class).lower()),
            "task_id": cfg.get("env", {}).get("task_id"),
            "seed": cfg.get("seed"),
            "setting_id": cfg.get("benchmark_setting_id", "default"),
            "variant_number": cfg.get("benchmark_variant_number", 0),
            "parent_setting_id": cfg.get("benchmark_parent_setting_id"),
            "changed_factor": cfg.get("benchmark_changed_factor", {}),
            "algorithm_config": cfg.get("algorithm", {}),
            "policy_config": cfg.get("policy", {}),
            "runtime": run_document.get("runtime", {}),
            "status": _read_json(run_dir / "status.json") or {},
            "summary": _read_json(run_dir / "training_summary.json"),
            "failure": _read_json(run_dir / "failure.json"),
            "deterministic": _read_json(run_dir / "evaluation_deterministic.json"),
            "stochastic": _read_json(run_dir / "evaluation_stochastic.json"),
            "untrained": _read_json(run_dir / "evaluation_untrained.json"),
            "metrics_path": run_dir / "metrics.jsonl",
            "metrics": _read_metrics(run_dir / "metrics.jsonl"),
        }
        records.append(record)
    return records


def is_analysis_record(record: dict[str, Any]) -> bool:
    """Exclude infrastructure/recovery smokes from scientific summaries."""
    campaign = str(record.get("campaign", "")).lower()
    return not any(marker in campaign for marker in EXCLUDED_ANALYSIS_CAMPAIGN_MARKERS)


def _is_ablation_campaign(campaign: str) -> bool:
    campaign = campaign.lower()
    if not campaign or not is_analysis_record({"campaign": campaign}):
        return False
    return not campaign.startswith(("baseline_", "final_"))


def _record_environment_steps(record: dict[str, Any]) -> int:
    metrics = record.get("metrics") or []
    metric_steps = [
        int(point["environment_steps"])
        for point in metrics
        if point.get("environment_steps") is not None
    ]
    if metric_steps:
        return max(metric_steps)
    for document_name in ("summary", "failure", "status"):
        document = record.get(document_name) or {}
        if document.get("environment_steps") is not None:
            return int(document["environment_steps"])
    return 0


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _setting_order(records: list[dict[str, Any]], setting_ids: set[str]) -> list[str]:
    metadata: dict[str, tuple[int, bool, str]] = {}
    for setting_id in setting_ids:
        setting_records = [
            record for record in records if str(record["setting_id"]) == setting_id
        ]
        variant_number = min(
            (int(record.get("variant_number") or 0) for record in setting_records),
            default=0,
        )
        unchanged = any(not (record.get("changed_factor") or {}) for record in setting_records)
        metadata[setting_id] = (variant_number, not unchanged, setting_id)
    return sorted(setting_ids, key=metadata.__getitem__)


def _matched_parent_records(
    all_records: list[dict[str, Any]],
    local_records: list[dict[str, Any]],
    *,
    algorithm: str,
    parent_setting_id: str,
) -> list[dict[str, Any]]:
    candidates = [
        record
        for record in all_records
        if record["algorithm"] == algorithm
        and str(record["setting_id"]) == parent_setting_id
        and is_analysis_record(record)
        and any(
            point.get("train_mean_reward") is not None
            for point in record.get("metrics", [])
        )
    ]
    if not candidates:
        return []

    targets: dict[tuple[str, int], int] = {}
    for record in local_records:
        key = (str(record["task_id"]), int(record["seed"]))
        targets[key] = max(targets.get(key, 0), _record_environment_steps(record))

    matched = []
    for (task_id, seed), target_steps in sorted(targets.items()):
        task_candidates = [
            record
            for record in candidates
            if str(record["task_id"]) == task_id and int(record["seed"]) == seed
        ]
        if not task_candidates:
            task_candidates = [
                record for record in candidates if str(record["task_id"]) == task_id
            ]
        if not task_candidates:
            continue
        selected = min(
            task_candidates,
            key=lambda record: (
                abs(_record_environment_steps(record) - target_steps),
                -_record_environment_steps(record),
                str(record["campaign"]),
            ),
        )
        selected = dict(selected)
        selected["ablation_curve_max_steps"] = target_steps
        matched.append(selected)
    return matched


def _make_ablation_group(
    *,
    group_id: str,
    title: str,
    algorithm: str,
    local_records: list[dict[str, Any]],
    all_records: list[dict[str, Any]],
) -> dict[str, Any]:
    local_setting_ids = {str(record["setting_id"]) for record in local_records}
    missing_parents = {
        str(record["parent_setting_id"])
        for record in local_records
        if record.get("parent_setting_id")
        and str(record["parent_setting_id"]) not in local_setting_ids
    }
    external_parent_records = []
    for parent_setting_id in sorted(missing_parents):
        external_parent_records.extend(
            _matched_parent_records(
                all_records,
                local_records,
                algorithm=algorithm,
                parent_setting_id=parent_setting_id,
            )
        )
    records = [*external_parent_records, *local_records]
    setting_ids = local_setting_ids | {
        str(record["setting_id"]) for record in external_parent_records
    }
    settings = _setting_order(records, setting_ids)

    unchanged_settings = [
        setting_id
        for setting_id in settings
        if any(
            str(record["setting_id"]) == setting_id
            and not (record.get("changed_factor") or {})
            for record in records
        )
    ]
    external_parent_ids = {
        str(record["setting_id"]) for record in external_parent_records
    }
    local_unchanged_settings = [
        setting_id
        for setting_id in unchanged_settings
        if setting_id in local_setting_ids
    ]
    if len(local_setting_ids) == 1 and external_parent_ids:
        control_setting_id = next(
            setting_id for setting_id in settings if setting_id in external_parent_ids
        )
    elif local_unchanged_settings:
        control_setting_id = local_unchanged_settings[0]
    elif unchanged_settings:
        control_setting_id = unchanged_settings[0]
    else:
        control_setting_id = next(
            (setting_id for setting_id in settings if setting_id in external_parent_ids),
            None,
        )
    if control_setting_id is not None:
        settings = [
            control_setting_id,
            *(setting_id for setting_id in settings if setting_id != control_setting_id),
        ]
    return {
        "group_id": group_id,
        "slug": _slug(group_id),
        "title": title,
        "algorithm": algorithm,
        "records": records,
        "local_record_count": len(local_records),
        "settings": settings,
        "local_settings": _setting_order(local_records, local_setting_ids),
        "external_parent_settings": sorted(external_parent_ids),
        "control_setting_id": control_setting_id,
    }


def build_ablation_groups(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group runs into readable, causally scoped ablation comparisons."""
    eligible = [
        record
        for record in records
        if _is_ablation_campaign(str(record.get("campaign", "")))
        and any(
            point.get("train_mean_reward") is not None
            for point in record.get("metrics", [])
        )
    ]
    by_campaign_algorithm: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in eligible:
        by_campaign_algorithm[str(record["campaign"]), str(record["algorithm"])].append(record)

    groups = []
    settings_in_multi_setting_groups: set[tuple[str, str]] = set()
    for (campaign, algorithm), local_records in sorted(by_campaign_algorithm.items()):
        setting_ids = {str(record["setting_id"]) for record in local_records}
        if len(setting_ids) < 2:
            continue
        settings_in_multi_setting_groups.update(
            (algorithm, setting_id) for setting_id in setting_ids
        )
        groups.append(
            _make_ablation_group(
                group_id=f"{campaign}__{algorithm}",
                title=f"{ALGORITHM_LABELS.get(algorithm, algorithm)} — {campaign}",
                algorithm=algorithm,
                local_records=local_records,
                all_records=records,
            )
        )

    single_variant_groups: dict[
        tuple[str, str, str, str], list[dict[str, Any]]
    ] = defaultdict(list)
    for record in eligible:
        algorithm = str(record["algorithm"])
        setting_id = str(record["setting_id"])
        parent_setting_id = record.get("parent_setting_id")
        if (algorithm, setting_id) in settings_in_multi_setting_groups:
            continue
        if not parent_setting_id:
            continue
        signature = (
            algorithm,
            setting_id,
            str(parent_setting_id),
            json.dumps(record.get("changed_factor") or {}, sort_keys=True),
        )
        single_variant_groups[signature].append(record)

    for (
        algorithm,
        setting_id,
        parent_setting_id,
        _changed_factor,
    ), local_records in sorted(single_variant_groups.items()):
        group_id = f"{algorithm}__{setting_id}_vs_{parent_setting_id}"
        groups.append(
            _make_ablation_group(
                group_id=group_id,
                title=(
                    f"{ALGORITHM_LABELS.get(algorithm, algorithm)} — "
                    f"{setting_id} vs {parent_setting_id}"
                ),
                algorithm=algorithm,
                local_records=local_records,
                all_records=records,
            )
        )
    return sorted(groups, key=lambda group: group["group_id"])


def evaluation_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for record in records:
        deterministic = record["deterministic"] or {}
        stochastic = record["stochastic"] or {}
        untrained = record["untrained"] or {}
        summary = record["summary"] or {}
        failure = record["failure"] or {}
        metrics = record["metrics"]
        iteration_seconds = sum(float(point.get("iteration_time_seconds", 0.0)) for point in metrics)
        environment_steps = summary.get("environment_steps", failure.get("environment_steps"))
        throughput = (
            float(environment_steps) / iteration_seconds
            if environment_steps is not None and iteration_seconds > 0.0
            else None
        )
        wall_time = summary.get("wall_time_seconds", failure.get("wall_time_seconds"))
        gpu_share = float(record["runtime"].get("benchmark_gpu_share", 1.0))
        rows.append({
            "campaign": record["campaign"],
            "run_id": record["run_id"],
            "setting_id": record["setting_id"],
            "variant_number": record["variant_number"],
            "parent_setting_id": record["parent_setting_id"],
            "changed_factor": json.dumps(record["changed_factor"], sort_keys=True),
            "algorithm": record["algorithm"],
            "task_id": record["task_id"],
            "seed": record["seed"],
            "state": record["status"].get("state"),
            "failure_classification": failure.get("classification", record["status"].get("failure_classification")),
            "environment_steps": environment_steps,
            "wall_time_seconds": wall_time,
            "environment_steps_per_second": throughput,
            "gpu_share": gpu_share,
            "gpu_hours": float(wall_time) * gpu_share / 3600.0 if wall_time is not None else None,
            "deterministic_return": deterministic.get("mean_episode_return"),
            "deterministic_normalized_return": deterministic.get("mean_normalized_return"),
            "stochastic_return": stochastic.get("mean_episode_return"),
            "stochastic_normalized_return": stochastic.get("mean_normalized_return"),
            "untrained_normalized_return": untrained.get("mean_normalized_return"),
            "action_saturation_fraction": deterministic.get("action_saturation_fraction"),
            "training_action_saturation_fraction": _metric_mean(metrics, ("action_saturation_fraction",)),
            "critic_support_saturation_fraction": _metric_mean(metrics, ("critic_support_saturation_fraction",)),
            "policy_kl": _metric_mean(
                metrics,
                (
                    "Policy/kl_divergence",
                    "MaxEntFREPPO/forward_kl",
                    "target_snis_kl",
                ),
            ),
            "ess_normalized": _metric_mean(
                metrics,
                (
                    "MaxEntFREPPO/ess_normalized",
                    "target_snis_weight_ess_normalized",
                ),
            ),
            "mean_action_std": _metric_mean(metrics, ("mean_action_std",)),
            "algorithm_hyperparameters": json.dumps(record["algorithm_config"], sort_keys=True, separators=(",", ":")),
        })
    return rows


def aggregate_settings(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["algorithm"], row["setting_id"]].append(row)

    aggregates = []
    for (algorithm, setting_id), setting_rows in grouped.items():
        longest_rows: dict[tuple[Any, Any], dict[str, Any]] = {}
        for row in setting_rows:
            key = (row["task_id"], row.get("seed"))
            previous = longest_rows.get(key)
            if previous is None or int(row.get("environment_steps") or -1) > int(
                previous.get("environment_steps") or -1
            ):
                longest_rows[key] = row
        by_task: dict[str, list[float]] = defaultdict(list)
        for row in longest_rows.values():
            if row["deterministic_normalized_return"] is not None:
                by_task[str(row["task_id"])].append(float(row["deterministic_normalized_return"]))
        if not by_task:
            continue
        task_statistics = {
            task: {
                "mean": statistics.fmean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "seed_values": values,
            }
            for task, values in by_task.items()
        }
        task_means = {task: values["mean"] for task, values in task_statistics.items()}
        failed_runs = sum(row["state"] == "failed" for row in setting_rows)
        throughputs = [
            float(row["environment_steps_per_second"])
            for row in setting_rows
            if row.get("environment_steps_per_second") is not None
        ]
        aggregates.append({
            "algorithm": algorithm,
            "setting_id": setting_id,
            "num_runs": len(setting_rows),
            "tasks": task_statistics,
            "macro_mean": statistics.fmean(task_means.values()),
            "worst_environment": min(task_means.values()),
            "failure_rate": failed_runs / len(setting_rows),
            "mean_environment_steps_per_second": (statistics.fmean(throughputs) if throughputs else None),
            "gpu_hours": sum(float(row["gpu_hours"]) for row in setting_rows if row.get("gpu_hours") is not None),
            "complete_tuning_suite": all(task in task_means for task in TUNING_TASKS),
            "complete_final_suite": all(task in task_means for task in FINAL_TASKS),
        })
    return sorted(aggregates, key=lambda item: (-item["macro_mean"], -item["worst_environment"]))


def paired_differences(
    rows: list[dict[str, Any]], aggregates: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    best_setting: dict[str, str] = {}
    by_algorithm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for aggregate in aggregates:
        by_algorithm[aggregate["algorithm"]].append(aggregate)
    for algorithm, candidates in by_algorithm.items():
        selected = max(
            candidates,
            key=lambda item: (
                item["complete_final_suite"],
                item["complete_tuning_suite"],
                item["macro_mean"],
                item["worst_environment"],
            ),
        )
        best_setting[algorithm] = selected["setting_id"]
    selected_rows = [
        row
        for row in rows
        if best_setting.get(row["algorithm"]) == row["setting_id"]
        and row["deterministic_normalized_return"] is not None
    ]
    scores_by_algorithm = {
        algorithm: {
            (row["task_id"], row["seed"]): float(row["deterministic_normalized_return"])
            for row in selected_rows
            if row["algorithm"] == algorithm
        }
        for algorithm in best_setting
    }
    raw = []
    summaries = []
    for algorithm_a, algorithm_b in itertools.combinations(sorted(scores_by_algorithm), 2):
        keys = sorted(set(scores_by_algorithm[algorithm_a]) & set(scores_by_algorithm[algorithm_b]))
        differences = []
        for task_id, seed in keys:
            difference = (
                scores_by_algorithm[algorithm_a][task_id, seed] - scores_by_algorithm[algorithm_b][task_id, seed]
            )
            differences.append(difference)
            raw.append({
                "algorithm_a": algorithm_a,
                "setting_a": best_setting[algorithm_a],
                "algorithm_b": algorithm_b,
                "setting_b": best_setting[algorithm_b],
                "task_id": task_id,
                "seed": seed,
                "normalized_return_difference_a_minus_b": difference,
            })
        if differences:
            summaries.append({
                "algorithm_a": algorithm_a,
                "algorithm_b": algorithm_b,
                "num_pairs": len(differences),
                "mean_difference_a_minus_b": statistics.fmean(differences),
                "sample_std": statistics.stdev(differences) if len(differences) > 1 else 0.0,
                "paired_values": differences,
            })
    return raw, summaries


def packing_results(root: pathlib.Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    records_by_run_id = {(record["campaign"], record["run_id"]): record for record in records}
    candidates = []
    for schedule_path in sorted(root.rglob("schedule.json")):
        schedule = _read_json(schedule_path) or {}
        if schedule.get("wave") != "packing":
            continue
        candidate_records = [
            records_by_run_id[str(schedule.get("campaign")), run_id]
            for run_id in schedule.get("runs", [])
            if (str(schedule.get("campaign")), run_id) in records_by_run_id
        ]
        wpo_humanoid = [
            record
            for record in candidate_records
            if record["algorithm"] == "maxent_wpo" and record["task_id"] == "HumanoidRun"
        ]
        complete = len(candidate_records) == len(schedule.get("runs", [])) and all(
            record["status"].get("state") == "completed" for record in candidate_records
        )
        worst_case_complete = bool(wpo_humanoid) and all(
            record["status"].get("state") == "completed" for record in wpo_humanoid
        )
        run_rows = evaluation_rows(candidate_records)
        throughputs = [
            float(row["environment_steps_per_second"])
            for row in run_rows
            if row["environment_steps_per_second"] is not None
        ]
        deterministic_results = {
            record["run_id"]: float(record["deterministic"]["mean_normalized_return"])
            for record in candidate_records
            if record["deterministic"] is not None and record["deterministic"].get("mean_normalized_return") is not None
        }
        candidates.append({
            "campaign": schedule.get("campaign"),
            "concurrency_per_gpu": schedule.get("concurrency_per_gpu"),
            "num_envs": schedule.get("num_envs"),
            "use_mps": bool(schedule.get("use_mps", False)),
            "complete": complete,
            "maxent_wpo_humanoid_complete": worst_case_complete,
            "aggregate_environment_steps_per_second": sum(throughputs),
            "fixed_seed_deterministic_results": deterministic_results,
            "eligible": complete and worst_case_complete,
        })

    by_configuration = {
        (
            candidate["concurrency_per_gpu"],
            tuple(candidate["num_envs"] or []),
        ): candidate
        for candidate in candidates
        if not candidate["use_mps"]
    }
    for candidate in candidates:
        if not candidate["use_mps"]:
            continue
        reference = by_configuration.get((candidate["concurrency_per_gpu"], tuple(candidate["num_envs"] or [])))
        if reference is None or reference["aggregate_environment_steps_per_second"] <= 0.0:
            candidate["eligible"] = False
            candidate["mps_reason"] = "missing non-MPS reference"
            continue
        gain = (
            candidate["aggregate_environment_steps_per_second"] / reference["aggregate_environment_steps_per_second"]
            - 1.0
        )
        candidate["mps_throughput_gain"] = gain
        shared_runs = set(candidate["fixed_seed_deterministic_results"]) & set(
            reference["fixed_seed_deterministic_results"]
        )
        max_return_difference = (
            max(
                abs(
                    candidate["fixed_seed_deterministic_results"][run_id]
                    - reference["fixed_seed_deterministic_results"][run_id]
                )
                for run_id in shared_runs
            )
            if shared_runs
            else None
        )
        candidate["mps_max_abs_fixed_seed_return_difference"] = max_return_difference
        if (
            len(shared_runs) != len(reference["fixed_seed_deterministic_results"])
            or max_return_difference is None
            or max_return_difference > 1.0e-6
        ):
            candidate["eligible"] = False
            candidate["mps_reason"] = "fixed-seed smoke result changed or was missing"
        if gain < 0.05:
            candidate["eligible"] = False
            candidate["mps_reason"] = "throughput gain below 5%"

    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    selected = max(eligible, key=lambda item: item["aggregate_environment_steps_per_second"]) if eligible else None
    return {
        "candidates": candidates,
        "selected": selected,
        "stop_required": bool(candidates) and selected is None,
    }


def assess_instability(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ppo_by_task: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row["algorithm"] == "ppo" and row["deterministic_normalized_return"] is not None:
            ppo_by_task[str(row["task_id"])].append(float(row["deterministic_normalized_return"]))
    ppo_reference = {task: max(values) for task, values in ppo_by_task.items()}

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["algorithm"], row["setting_id"]].append(row)

    gates = []
    for (algorithm, setting_id), setting_rows in sorted(grouped.items()):
        hard_failures = sum(row["state"] == "failed" for row in setting_rows)
        task_scores: dict[str, list[float]] = defaultdict(list)
        task_untrained: dict[str, list[float]] = defaultdict(list)
        for row in setting_rows:
            task = str(row["task_id"])
            if row["deterministic_normalized_return"] is not None:
                task_scores[task].append(float(row["deterministic_normalized_return"]))
            if row["untrained_normalized_return"] is not None:
                task_untrained[task].append(float(row["untrained_normalized_return"]))

        ineffective_tasks = []
        spread_tasks = []
        for task, values in task_scores.items():
            mean_score = statistics.fmean(values)
            initial = statistics.fmean(task_untrained.get(task, [0.0]))
            ppo_score = ppo_reference.get(task)
            if ppo_score is not None and mean_score <= initial + 0.05 and mean_score < 0.25 * ppo_score:
                ineffective_tasks.append(task)
            if len(values) >= 2 and max(values) - min(values) > 0.30:
                spread_tasks.append(task)

        reasons = []
        if hard_failures >= 2:
            reasons.append(f"{hard_failures} hard failures")
        if len(ineffective_tasks) >= 2:
            reasons.append(f"ineffective on {', '.join(sorted(ineffective_tasks))}")
        if len(spread_tasks) >= 2:
            reasons.append(f"seed spread >0.30 on {', '.join(sorted(spread_tasks))}")
        gates.append({
            "algorithm": algorithm,
            "setting_id": setting_id,
            "provisionally_unstable": bool(reasons),
            "reasons": reasons,
            "hard_failures": hard_failures,
            "ineffective_tasks": ineffective_tasks,
            "large_seed_spread_tasks": spread_tasks,
        })
    return gates


def _write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _ablation_reward_curve(
    record: dict[str, Any],
    *,
    x_axis: str,
) -> tuple[list[float], list[float]]:
    points = [
        point
        for point in record.get("metrics", [])
        if point.get("train_mean_reward") is not None
        and point.get("environment_steps") is not None
    ]
    max_steps = record.get("ablation_curve_max_steps")
    if max_steps is not None:
        points = [
            point
            for point in points
            if int(point["environment_steps"]) <= int(max_steps)
        ]
    rewards = [float(point["train_mean_reward"]) for point in points]
    if x_axis == "steps":
        return (
            [float(point["environment_steps"]) / 1.0e6 for point in points],
            rewards,
        )
    if x_axis != "wallclock":
        raise ValueError(f"Unsupported ablation x-axis {x_axis!r}.")
    cumulative_seconds = 0.0
    wallclock_hours = []
    for point in points:
        cumulative_seconds += float(point.get("iteration_time_seconds", 0.0))
        elapsed = point.get("elapsed_wall_time_seconds", point.get("wall_time_seconds"))
        wallclock_hours.append(
            float(elapsed if elapsed is not None else cumulative_seconds) / 3600.0
        )
    return wallclock_hours, rewards


def _deduplicate_ablation_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    longest: dict[tuple[str, str, int], dict[str, Any]] = {}
    for record in records:
        key = (
            str(record["setting_id"]),
            str(record["task_id"]),
            int(record["seed"]),
        )
        effective_steps = min(
            _record_environment_steps(record),
            int(record.get("ablation_curve_max_steps") or sys.maxsize),
        )
        previous = longest.get(key)
        if previous is None:
            longest[key] = record
            continue
        previous_steps = min(
            _record_environment_steps(previous),
            int(previous.get("ablation_curve_max_steps") or sys.maxsize),
        )
        if effective_steps > previous_steps:
            longest[key] = record
    return list(longest.values())


def _mean_ablation_curve(
    curves: list[tuple[list[float], list[float]]],
) -> tuple[list[float], list[float]] | None:
    curves = [(x_values, rewards) for x_values, rewards in curves if x_values]
    if not curves:
        return None
    if len(curves) == 1:
        return curves[0]
    try:
        import numpy as np
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "NumPy is required for seed-mean ablation curves."
        ) from error
    start = max(x_values[0] for x_values, _ in curves)
    end = min(x_values[-1] for x_values, _ in curves)
    if end <= start:
        return None
    grid = np.linspace(start, end, 240)
    interpolated = np.vstack(
        [np.interp(grid, x_values, rewards) for x_values, rewards in curves]
    )
    return grid.tolist(), np.mean(interpolated, axis=0).tolist()


def _setting_changed_factor(
    records: list[dict[str, Any]],
    setting_id: str,
) -> dict[str, Any]:
    candidates = [
        record.get("changed_factor") or {}
        for record in records
        if str(record["setting_id"]) == setting_id
    ]
    return max(candidates, key=len, default={})


def _format_changed_factor(changed_factor: dict[str, Any]) -> str:
    if not changed_factor:
        return "control/reference"
    return ", ".join(
        f"`{key}={value}`" for key, value in sorted(changed_factor.items())
    )


def _latest_training_statistics(
    group: dict[str, Any],
) -> dict[str, dict[str, dict[str, Any]]]:
    records = _deduplicate_ablation_records(group["records"])
    values: dict[tuple[str, str], list[tuple[float, int]]] = defaultdict(list)
    for record in records:
        x_values, rewards = _ablation_reward_curve(record, x_axis="steps")
        if not rewards:
            continue
        values[str(record["task_id"]), str(record["setting_id"])].append(
            (rewards[-1], round(x_values[-1] * 1.0e6))
        )
    statistics_by_task: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for (task_id, setting_id), setting_values in values.items():
        rewards = [value for value, _ in setting_values]
        steps = [step for _, step in setting_values]
        statistics_by_task[task_id][setting_id] = {
            "mean_latest_training_return": statistics.fmean(rewards),
            "sample_std": statistics.stdev(rewards) if len(rewards) > 1 else 0.0,
            "num_seeds": len(rewards),
            "min_environment_steps": min(steps),
            "max_environment_steps": max(steps),
        }
    return dict(statistics_by_task)


def _short_changed_factor(changed_factor: dict[str, Any]) -> str:
    if not changed_factor:
        return "control/reference"
    return ", ".join(
        f"{key.removeprefix('algorithm.').removeprefix('policy.')}={value}"
        for key, value in sorted(changed_factor.items())
    )


def ablation_figure_annotation(group: dict[str, Any]) -> str:
    """Return compact explanatory text suitable for embedding in the PNG."""
    records = group["records"]
    control_setting_id = group.get("control_setting_id")
    setting_descriptions = []
    for setting_id in group["settings"]:
        if setting_id == control_setting_id:
            description = "control"
        elif setting_id in group["external_parent_settings"]:
            description = "external parent"
        else:
            description = _short_changed_factor(
                _setting_changed_factor(records, setting_id)
            )
        setting_descriptions.append(f"{setting_id} [{description}]")

    latest = _latest_training_statistics(group)
    observations = []
    positive_tasks = []
    nonpositive_tasks = []
    best_variants = []
    matched_control_observations = 0
    has_unequal_horizons = False
    for task_id in FINAL_TASKS:
        task_values = latest.get(task_id)
        if not task_values:
            continue
        variant_values = {
            setting_id: values
            for setting_id, values in task_values.items()
            if setting_id != control_setting_id
        }
        if control_setting_id in task_values and variant_values:
            matched_control_observations += 1
            best_setting_id, best = max(
                variant_values.items(),
                key=lambda item: item[1]["mean_latest_training_return"],
            )
            control = task_values[control_setting_id]
            difference = (
                best["mean_latest_training_return"]
                - control["mean_latest_training_return"]
            )
            best_variants.append(best_setting_id)
            (positive_tasks if difference > 0.0 else nonpositive_tasks).append(task_id)
            all_steps = [
                values["max_environment_steps"] for values in task_values.values()
            ]
            unequal_horizon = max(all_steps) != min(all_steps)
            has_unequal_horizons = has_unequal_horizons or unequal_horizon
            observations.append(
                f"{task_id}: {best_setting_id} {best['mean_latest_training_return']:.2f} "
                f"vs {control_setting_id} {control['mean_latest_training_return']:.2f} "
                f"(difference {difference:+.2f}"
                f"{'; unequal horizons' if unequal_horizon else ''})"
            )
        else:
            best_setting_id, best = max(
                task_values.items(),
                key=lambda item: item[1]["mean_latest_training_return"],
            )
            observations.append(
                f"{task_id}: {best_setting_id} "
                f"{best['mean_latest_training_return']:.2f} (no matched control)"
            )

    if not observations:
        conclusion = "Provisional conclusion: no training-return observations are available yet."
    elif not control_setting_id or matched_control_observations == 0:
        conclusion = "Provisional conclusion: no matched-control conclusion is possible."
    elif positive_tasks and not nonpositive_tasks:
        if len(set(best_variants)) == 1:
            conclusion = (
                f"Provisional conclusion: {best_variants[0]} is above the control "
                f"on all {len(positive_tasks)} plotted environments."
            )
        else:
            conclusion = (
                "Provisional conclusion: a variant is above the control on every "
                "plotted environment, but the best variant is environment-dependent."
            )
    elif nonpositive_tasks and not positive_tasks:
        conclusion = (
            "Provisional conclusion: no tested variant is above the control at the "
            "latest logged point on any plotted environment."
        )
    else:
        conclusion = (
            "Provisional conclusion: mixed—variants are above the control on "
            f"{', '.join(positive_tasks)}, but not on {', '.join(nonpositive_tasks)}."
        )

    caveats = [
        "training-return snapshot, not final deterministic evaluation",
        "thin curves are seeds and thick curves are seed means",
    ]
    if has_unequal_horizons:
        caveats.append("some horizons differ")
    if any(
        str(record.get("status", {}).get("state")) != "completed"
        for record in records
    ):
        caveats.append("some runs are incomplete")
    sections = [
        "Ablated: " + "; ".join(setting_descriptions) + ".",
        "Observed latest training return: " + "; ".join(observations) + ".",
        conclusion,
        "Caveat: " + "; ".join(caveats) + ".",
    ]
    return "\n".join(
        textwrap.fill(section, width=160, subsequent_indent="  ")
        for section in sections
    )


def ablation_summary_lines(group: dict[str, Any]) -> list[str]:
    records = group["records"]
    states = [str(record.get("status", {}).get("state")) for record in records]
    completed = sum(state == "completed" for state in states)
    lines = [
        (
            f"- Scope: {group['local_record_count']} study runs; "
            f"{completed}/{len(records)} plotted runs completed. "
            "External parent curves, when needed, are matched to the closest "
            "task/seed horizon and truncated to the ablation horizon."
        )
    ]
    for setting_id in group["settings"]:
        changed_factor = _setting_changed_factor(records, setting_id)
        origin = (
            "external parent"
            if setting_id in group["external_parent_settings"]
            else _format_changed_factor(changed_factor)
        )
        lines.append(f"- `{setting_id}`: {origin}.")

    latest = _latest_training_statistics(group)
    control_setting_id = group.get("control_setting_id")
    for task_id in FINAL_TASKS:
        task_values = latest.get(task_id)
        if not task_values:
            continue
        variant_values = {
            setting_id: values
            for setting_id, values in task_values.items()
            if setting_id != control_setting_id
        }
        if control_setting_id in task_values and variant_values:
            best_setting_id, best = max(
                variant_values.items(),
                key=lambda item: item[1]["mean_latest_training_return"],
            )
            control = task_values[control_setting_id]
            difference = (
                best["mean_latest_training_return"]
                - control["mean_latest_training_return"]
            )
            horizon_note = ""
            all_steps = [
                values["max_environment_steps"] for values in task_values.values()
            ]
            if max(all_steps) != min(all_steps):
                horizon_note = " Horizons differ, so this is not a matched final-score claim."
            lines.append(
                f"- {task_id}: best variant `{best_setting_id}` has latest mean "
                f"training return {best['mean_latest_training_return']:.3f}, versus "
                f"{control['mean_latest_training_return']:.3f} for "
                f"`{control_setting_id}` (difference {difference:+.3f})."
                f"{horizon_note}"
            )
        else:
            best_setting_id, best = max(
                task_values.items(),
                key=lambda item: item[1]["mean_latest_training_return"],
            )
            lines.append(
                f"- {task_id}: `{best_setting_id}` has the highest latest mean "
                f"training return ({best['mean_latest_training_return']:.3f}); "
                "no matched control curve is available in this ablation."
            )
    lines.append(
        "- Interpretation is descriptive: curves show training episode return, "
        "and incomplete/single-seed studies should not be treated as final evidence."
    )
    return lines


def _plot_ablation_group(
    group: dict[str, Any],
    output: pathlib.Path,
) -> dict[str, Any]:
    try:
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ModuleNotFoundError:
        return {"generated": False, "reason": "matplotlib unavailable"}

    records = _deduplicate_ablation_records(group["records"])
    tasks = [
        task
        for task in FINAL_TASKS
        if any(
            str(record["task_id"]) == task
            and any(
                point.get("train_mean_reward") is not None
                for point in record.get("metrics", [])
            )
            for record in records
        )
    ]
    if not tasks:
        return {"generated": False, "reason": "no training reward curves"}

    annotation = ablation_figure_annotation(group)
    annotation_lines = annotation.count("\n") + 1
    annotation_height_inches = max(1.55, 0.22 * annotation_lines + 0.4)
    figure_height = 3.7 * len(tasks) + 1.1 + annotation_height_inches
    figure, axes = plt.subplots(
        len(tasks),
        2,
        figsize=(13.5, figure_height),
        squeeze=False,
    )
    settings = list(group["settings"])
    colors = {
        setting_id: ABLATION_COLORS[index % len(ABLATION_COLORS)]
        for index, setting_id in enumerate(settings)
    }
    for row_index, task_id in enumerate(tasks):
        for column_index, x_axis in enumerate(("steps", "wallclock")):
            axis = axes[row_index, column_index]
            for setting_id in settings:
                setting_records = [
                    record
                    for record in records
                    if str(record["task_id"]) == task_id
                    and str(record["setting_id"]) == setting_id
                ]
                curves = []
                for record in setting_records:
                    x_values, rewards = _ablation_reward_curve(
                        record,
                        x_axis=x_axis,
                    )
                    if not x_values:
                        continue
                    curves.append((x_values, rewards))
                    if len(setting_records) > 1:
                        axis.plot(
                            x_values,
                            rewards,
                            color=colors[setting_id],
                            linewidth=0.9,
                            alpha=0.24,
                        )
                mean_curve = _mean_ablation_curve(curves)
                if mean_curve is not None:
                    axis.plot(
                        mean_curve[0],
                        mean_curve[1],
                        color=colors[setting_id],
                        linewidth=2.2,
                    )
            axis.set_title(
                f"{task_id} — "
                f"{'environment steps' if x_axis == 'steps' else 'wall-clock'}"
            )
            axis.set_xlabel(
                "Environment steps (millions)"
                if x_axis == "steps"
                else "Cumulative training wall-clock (hours)"
            )
            if column_index == 0:
                axis.set_ylabel("Training episode return")
            axis.grid(alpha=0.25)

    legend_columns = min(3, len(settings))
    legend_rows = math.ceil(len(settings) / legend_columns)
    legend_handles = [
        Line2D([0], [0], color=colors[setting_id], linewidth=2.4, label=setting_id)
        for setting_id in settings
    ]
    figure.suptitle(
        f"{group['title']}\nThin lines: seeds; thick lines: seed means",
        fontsize=13,
        y=0.995,
    )
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=legend_columns,
        fontsize=8,
        frameon=False,
    )
    figure.text(
        0.075,
        0.018,
        annotation,
        ha="left",
        va="bottom",
        fontsize=8.1,
        linespacing=1.3,
        bbox={
            "boxstyle": "round,pad=0.55",
            "facecolor": "#F7F7F7",
            "edgecolor": "#B8B8B8",
            "linewidth": 0.8,
        },
    )
    top = max(0.76, 0.91 - 0.025 * max(0, legend_rows - 1))
    bottom = min(0.32, (annotation_height_inches + 0.18) / figure_height)
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=bottom,
        top=top,
        hspace=0.55,
        wspace=0.23,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return {
        "generated": True,
        "file": str(output),
        "tasks": tasks,
        "settings": settings,
        "summary_lines": ablation_summary_lines(group),
        "latest_training_statistics": _latest_training_statistics(group),
    }


def write_ablation_figures(
    records: list[dict[str, Any]],
    output_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    groups = build_ablation_groups(records)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for group in groups:
        output = output_dir / f"{group['slug']}.png"
        result = _plot_ablation_group(group, output)
        results.append({
            "group_id": group["group_id"],
            "title": group["title"],
            "algorithm": group["algorithm"],
            "control_setting_id": group["control_setting_id"],
            "local_settings": group["local_settings"],
            "external_parent_settings": group["external_parent_settings"],
            "filename": output.name,
            **result,
        })
    return results


def write_report(root: pathlib.Path, output_dir: pathlib.Path) -> None:
    all_records = load_runs(root)
    records = [record for record in all_records if is_analysis_record(record)]
    rows = evaluation_rows(records)
    aggregates = aggregate_settings(rows)
    gates = assess_instability(rows)
    pair_rows, pair_summaries = paired_differences(rows, aggregates)
    packing = packing_results(root, all_records)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "evaluations.csv", rows)
    _write_csv(output_dir / "paired_differences.csv", pair_rows)
    atomic_write_json(output_dir / "aggregates.json", {"settings": aggregates})
    atomic_write_json(output_dir / "paired_differences.json", {"comparisons": pair_summaries})
    atomic_write_json(output_dir / "instability_gates.json", {"gates": gates})
    atomic_write_json(output_dir / "packing.json", packing)
    ablations = write_ablation_figures(all_records, output_dir / "ablations")
    atomic_write_json(output_dir / "ablations.json", {"ablations": ablations})
    legacy_combined_plot = output_dir / "learning_curves.png"
    if legacy_combined_plot.is_file():
        legacy_combined_plot.unlink()

    lines = [
        "# MuJoCo Playground benchmark",
        "",
        f"Runs discovered: {len(all_records)}",
        "",
        (
            f"Scientific runs analyzed: {len(records)} "
            f"({len(all_records) - len(records)} infrastructure/preflight/recovery "
            "runs excluded)"
        ),
        "",
        "## Setting ranking",
        "",
        "| Algorithm | Setting | Runs | Macro mean | Worst environment | Failure rate | GPU-hours | Final suite |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    lines.extend([
        f"| {aggregate['algorithm']} | {aggregate['setting_id']} | {aggregate['num_runs']} | "
        f"{aggregate['macro_mean']:.4f} | {aggregate['worst_environment']:.4f} | "
        f"{aggregate['failure_rate']:.1%} | {aggregate['gpu_hours']:.2f} | "
        f"{'yes' if aggregate['complete_final_suite'] else 'no'} |"
        for aggregate in aggregates
    ])
    lines.extend(["", "## Ablation figures", ""])
    generated_ablations = [
        ablation for ablation in ablations if ablation.get("generated")
    ]
    if not generated_ablations:
        lines.append("No ablation figures could be generated.")
        lines.append("")
    for ablation in generated_ablations:
        lines.append(f"### {ablation['title']}")
        lines.append("")
        lines.append(f"![{ablation['title']}](ablations/{ablation['filename']})")
        lines.append("")
        lines.extend(ablation["summary_lines"])
        lines.append("")
    lines.extend(["", "## Per-environment seed results", ""])
    for aggregate in aggregates:
        lines.append(f"### {aggregate['algorithm']} / {aggregate['setting_id']}")
        lines.append("")
        for task, values in aggregate["tasks"].items():
            seed_values = ", ".join(f"{value:.4f}" for value in values["seed_values"])
            lines.append(f"- {task}: {values['mean']:.4f} ± {values['sample_std']:.4f}; seed values [{seed_values}]")
        lines.append("")
    lines.extend(["## Paired algorithm differences", ""])
    lines.extend([
        f"- {comparison['algorithm_a']} - {comparison['algorithm_b']}: "
        f"{comparison['mean_difference_a_minus_b']:.4f} ± {comparison['sample_std']:.4f} "
        f"across {comparison['num_pairs']} matched task/seed pairs"
        for comparison in pair_summaries
    ])
    lines.extend(["", "## Instability gates", ""])
    for gate in gates:
        status = "PAUSE" if gate["provisionally_unstable"] else "pass"
        reason = "; ".join(gate["reasons"]) if gate["reasons"] else "none"
        lines.append(f"- {gate['algorithm']} / {gate['setting_id']}: {status} ({reason})")
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate MuJoCo benchmark artifacts.")
    parser.add_argument("--root", type=pathlib.Path, required=True)
    parser.add_argument("--output-dir", type=pathlib.Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    write_report(args.root, args.output_dir)


if __name__ == "__main__":
    main()
