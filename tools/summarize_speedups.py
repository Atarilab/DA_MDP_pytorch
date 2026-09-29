"""Summarize completed speedup probes, including repeated baselines and GPU use."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def summarize(roots: list[Path]) -> dict:
    groups = defaultdict(list)
    for root in roots:
        for path in sorted(root.glob("*/summary.json")):
            summary = json.loads(path.read_text())
            all_rows = [json.loads(line) for line in (path.parent / "iterations.jsonl").read_text().splitlines()]
            warmup = summary["warmup_iterations"]
            rows = all_rows[warmup:]
            start = all_rows[warmup - 1]["unix_time"]
            end = rows[-1]["unix_time"]
            with (path.parent / "gpu.csv").open() as stream:
                samples = [r for r in csv.DictReader(stream) if start <= float(r["unix_time"]) <= end]
            groups[summary["task"], summary["variant"]].append({
                "directory": str(path.parent),
                "summary": summary,
                "rows": rows,
                "gpu": samples,
            })
    result = {"variants": [], "baseline_repeats": {}}
    baseline_times = {}
    for (task, variant), runs in groups.items():
        if variant == "baseline":
            baseline_times[task] = statistics.mean(row["wall_iteration_seconds"] for run in runs for row in run["rows"])
            result["baseline_repeats"][task] = [
                {
                    "directory": run["directory"],
                    "wall_seconds_mean": statistics.mean(r["wall_iteration_seconds"] for r in run["rows"]),
                }
                for run in runs
            ]
    for (task, variant), runs in groups.items():
        rows = [row for run in runs for row in run["rows"]]
        gpu = [sample for run in runs for sample in run["gpu"]]
        wall = [r["wall_iteration_seconds"] for r in rows]
        entry = {
            "task": task,
            "variant": variant,
            "runs": len(runs),
            "measured_iterations": len(rows),
            "wall_seconds_mean": statistics.mean(wall),
            "wall_seconds_range": [min(wall), max(wall)],
            "collection_seconds_mean": statistics.mean(r["collect_time_seconds"] for r in rows),
            "learning_seconds_mean": statistics.mean(r["learn_time_seconds"] for r in rows),
            "steps_per_second": sum(r["collection_size"] for r in rows) / sum(wall),
            "speedup_percent": (baseline_times[task] / statistics.mean(wall) - 1) * 100,
            "cpu_core_equivalents": sum(r["cpu_seconds"] for r in rows) / sum(wall),
            "gpu_utilization_mean_percent": statistics.mean(float(r["utilization_gpu_pct"]) for r in gpu)
            if gpu
            else None,
            "gpu_memory_peak_mib": max(float(r["memory_used_mib"]) for r in gpu) if gpu else None,
            "host_max_rss_mib": max(r["summary"]["host_max_rss_kib"] for r in runs) / 1024,
            "setup_seconds": [r["summary"]["setup_seconds"] for r in runs],
            "directories": [r["directory"] for r in runs],
        }
        result["variants"].append(entry)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summarize(args.roots)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("task     variant           wall sec   collect   learn   steps/sec   speedup    GPU%")
    for row in report["variants"]:
        print(
            f"{row['task']:8} {row['variant']:17} {row['wall_seconds_mean']:8.2f} "
            f"{row['collection_seconds_mean']:8.2f} {row['learning_seconds_mean']:7.2f} "
            f"{row['steps_per_second']:11.0f} {row['speedup_percent']:+8.1f}% "
            f"{row['gpu_utilization_mean_percent'] or 0:7.1f}"
        )


if __name__ == "__main__":
    main()
