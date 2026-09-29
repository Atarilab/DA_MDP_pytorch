"""Isolated ablations of execution optimizations at unchanged training settings.

Each variant runs in a fresh process on one GPU. First iterations are warm-up;
both phase timings and callback-to-callback wall times are retained. Evaluation
and checkpoint serialization are excluded equally from every variant. Baseline
explicitly disables the production speedups; recommended uses their defaults.
Run from the repository root with -m tools.benchmark_speedups.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = {
    "hopper": "config/performance/hopper_actor256_reference.yaml",
    "pusht": "config/benchmark/maniskill3_pusht_trudi_da_mdp_reppo_local_current_q_g09_200m.yaml",
    "g1": "config/benchmark/mujoco_playground_g1_joystick_flat_da_mdp_reppo_hlgauss.yaml",
}
VARIANTS = {
    "baseline",
    "validation",
    "fused",
    "compile",
    "graph",
    "graph_staged",
    "overlap",
    "recommended",
}


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def monitor_gpu(path: Path, stop: threading.Event) -> None:
    with path.open("w") as stream:
        stream.write("unix_time,index,utilization_gpu_pct,memory_used_mib,memory_total_mib,power_w\n")
        while not stop.is_set():
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            for line in result.stdout.splitlines():
                stream.write(f"{time.time()},{line}\n")
            stream.flush()
            stop.wait(1)


def configuration(args: argparse.Namespace) -> dict:
    import yaml

    cfg = yaml.safe_load((ROOT / CONFIGS[args.task]).read_text())["runner"]
    cfg.update(seed=args.seed, logger="tensorboard", save_interval=1000000)
    cfg["algorithm"].update(use_fused_adam=False, compile_train_modules=False, compile_mode="default")
    cfg["diffusion_tensor_validation"] = "full"
    if args.task == "hopper":
        # Match the inspected actor256, no-chunk, 64-step HopperHop campaign.
        cfg["env"].update(task_id="HopperHop")
        cfg["policy"].update(action_chunk_size=1, actor_hidden_dims=[256, 256, 256])
    if args.task != "pusht":
        cfg["env"].update(impl="warp", warp_graph_mode="none")
    if args.variant in {"validation", "recommended"}:
        cfg["diffusion_tensor_validation"] = "rollout"
    if args.variant == "recommended":
        cfg["algorithm"].pop("use_fused_adam")
    if args.variant == "fused":
        cfg["algorithm"]["use_fused_adam"] = True
    if args.variant == "compile":
        cfg["algorithm"]["compile_train_modules"] = True
    if args.task == "pusht":
        cfg["env"].setdefault("env_kwargs", {})["optimize_overlap"] = args.variant in {"overlap", "recommended"}
    if args.task != "pusht":
        if args.variant == "graph":
            cfg["env"]["warp_graph_mode"] = "warp"
        elif args.variant == "graph_staged":
            cfg["env"]["warp_graph_mode"] = "warp_staged"
        elif args.variant == "recommended":
            cfg["env"]["warp_graph_mode"] = args.recommended_graph
    # Only used for local smoke tests, explicitly recorded in resolved_config.
    for argument, key, section in (
        (args.num_envs, "num_envs", "env"),
        (args.minibatches, "num_mini_batches", "algorithm"),
        (args.epochs, "num_learning_epochs", "algorithm"),
    ):
        if argument is not None:
            cfg[section][key] = argument
    if args.horizon is not None:
        cfg["num_steps_per_env"] = args.horizon
    return cfg


def train(args: argparse.Namespace) -> None:
    import numpy as np
    import torch

    import yaml

    from examples.benchmark_utils import runtime_metadata
    from examples.training_utils import build_env
    from rsl_rl.runners import OnPolicyRunner

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    cfg = configuration(args)
    (output / "resolved_config.yaml").write_text(yaml.safe_dump({"runner": cfg}, sort_keys=False))
    write_json(
        output / "metadata.json",
        {
            "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "runtime": runtime_metadata(ROOT, "cuda:0"),
        },
    )
    stop = threading.Event()
    monitor = threading.Thread(target=monitor_gpu, args=(output / "gpu.csv", stop), daemon=True)
    monitor.start()
    started = time.perf_counter()

    def close_env() -> None:
        pass

    runner = None
    rows = []
    try:
        env, close_env, _ = build_env(cfg["env"]["kind"], cfg, "cuda:0")
        runner = OnPolicyRunner(env, cfg, log_dir=str(output / "tensorboard"), device="cuda:0")
        # Snapshotting and evaluation are not the operations under comparison.
        runner.save = lambda *a, **kw: None
        setup_seconds = time.perf_counter() - started
        # The runner owns validation scopes, including the first full iteration.
        previous = time.perf_counter()
        previous_cpu = time.process_time()

        def record(metrics: dict) -> None:
            nonlocal previous, previous_cpu
            now, cpu = time.perf_counter(), time.process_time()
            row = dict(metrics)
            row.update(
                wall_iteration_seconds=now - previous,
                cpu_seconds=cpu - previous_cpu,
                unix_time=time.time(),
                torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                torch_peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            )
            previous, previous_cpu = now, cpu
            rows.append(row)
            with (output / "iterations.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            if len(rows) == args.warmup:
                torch.cuda.reset_peak_memory_stats()

        runner.learn(args.warmup + args.iterations, progress_callback=record)
        sample = rows[args.warmup :]
        measurements = {
            key: {
                "median": statistics.median(row[key] for row in sample),
                "min": min(row[key] for row in sample),
                "max": max(row[key] for row in sample),
            }
            for key in (
                "collect_time_seconds",
                "learn_time_seconds",
                "inner_training_time_seconds",
                "wall_iteration_seconds",
                "steps_per_second",
                "cpu_seconds",
            )
        }
        elapsed = time.perf_counter() - started
        summary = {
            "task": args.task,
            "variant": args.variant,
            "seed": args.seed,
            "setup_seconds": setup_seconds,
            "wall_seconds": elapsed,
            "warmup_iterations": args.warmup,
            "measured_iterations": len(sample),
            "measurements": measurements,
            "collection_size": sample[0]["collection_size"],
            "wall_steps_per_second": sum(r["collection_size"] for r in sample)
            / sum(r["wall_iteration_seconds"] for r in sample),
            "torch_peak_allocated_bytes": max(r["torch_peak_allocated_bytes"] for r in sample),
            "torch_peak_reserved_bytes": max(r["torch_peak_reserved_bytes"] for r in sample),
            "host_max_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "parameter_checksums": {},
            "state": "completed",
        }
        for name, tensor in runner.alg.policy.state_dict().items():
            summary["parameter_checksums"][name] = hashlib.sha256(
                tensor.detach().cpu().contiguous().numpy().tobytes()
            ).hexdigest()
        # Small end-state snapshots make numerical differences reviewable.
        torch.save(
            {"policy": runner.alg.policy.state_dict(), "optimizer": runner.alg.optimizer.state_dict()},
            output / "final_state.pt",
        )
        write_json(output / "summary.json", summary)
        print(
            "SPEEDUP_RESULT " + json.dumps({k: v for k, v in summary.items() if k != "parameter_checksums"}), flush=True
        )
    except BaseException as error:
        write_json(
            output / "failure.json",
            {"type": type(error).__name__, "message": str(error), "wall_seconds": time.perf_counter() - started},
        )
        raise
    finally:
        stop.set()
        monitor.join(timeout=5)
        if runner is not None and runner.logger.writer is not None:
            runner.logger.writer.close()
        close_env()


def suite(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    cases = []
    for task in args.tasks.split(","):
        variants = ["baseline", "validation", "fused", "compile", "recommended"]
        variants += ["overlap"] if task == "pusht" else ["graph", "graph_staged"]
        if args.variants:
            variants = args.variants.split(",")
        # Repeat baseline at the end to expose drift or changing GPU contention.
        for index, variant in enumerate([*variants, "baseline"]):
            dest = args.output / f"{task}_{index:02d}_{variant}"
            command = [
                sys.executable,
                "-u",
                "-m",
                "tools.benchmark_speedups",
                "train",
                "--task",
                task,
                "--variant",
                variant,
                "--output",
                str(dest),
                "--warmup",
                str(args.warmup),
                "--iterations",
                str(args.iterations),
                "--seed",
                str(args.seed),
                "--threads",
                str(args.threads),
                "--recommended-graph",
                args.recommended_graph,
            ]
            for name in ("num_envs", "horizon", "minibatches", "epochs"):
                if getattr(args, name) is not None:
                    command.extend(["--" + name.replace("_", "-"), str(getattr(args, name))])
            print("START", task, variant, dest, flush=True)
            start = time.time()
            with (args.output / f"{dest.name}.log").open("w") as log:
                try:
                    result = subprocess.run(
                        command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=args.case_timeout, check=False
                    )
                    returncode = result.returncode
                except subprocess.TimeoutExpired:
                    returncode = 124
            cases.append({
                "task": task,
                "variant": variant,
                "directory": str(dest),
                "returncode": returncode,
                "started_at": start,
                "wall_seconds": time.time() - start,
            })
            write_json(args.output / "cases.json", cases)
            print("FINISH", task, variant, returncode, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "suite"])
    parser.add_argument("--task", choices=CONFIGS, default="hopper")
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="baseline")
    parser.add_argument("--tasks", default="hopper,pusht")
    parser.add_argument("--variants")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--case-timeout", type=int, default=1200)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--minibatches", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--recommended-graph", choices=["none", "warp", "warp_staged"], default="warp")
    args = parser.parse_args()
    if args.warmup < 2 or args.iterations < 1:
        parser.error("At least two warm-up iterations and one measured iteration are required.")
    if set(args.tasks.split(",")) - CONFIGS.keys():
        parser.error("Unknown task in --tasks.")
    if args.variants and set(args.variants.split(",")) - VARIANTS:
        parser.error("Unknown variant in --variants.")
    (train if args.mode == "train" else suite)(args)


if __name__ == "__main__":
    main()
