"""Check the default Warp graph path against graph-free execution on a cluster.

Fresh processes exercise two contact-rich tasks, episode resets, and training.
This is a compatibility/finite-value check, not a physics-equivalence benchmark.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def graph_counts() -> dict[str, int]:
    # Inspect the registry in the locked Warp version to distinguish genuine
    # captures from a silently graph-free trace. This is diagnostic code only.
    from mujoco.mjx.third_party.warp._src.jax_experimental import ffi

    counts: dict[str, int] = {}
    for function in ffi._FFI_CALLABLE_REGISTRY.values():
        mode = function.graph_mode.name
        counts[mode] = counts.get(mode, 0) + len(function.captures)
    return counts


def probe(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = {
        "task": args.task,
        "requested_mode": args.mode,
        "target": os.environ.get("WARP_PROBE_TARGET"),
        "hostname": platform.node(),
        "job_id": os.environ.get("SLURM_JOB_ID"),
        "state": "failed",
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "jax", "mujoco", "mujoco-mjx", "mujoco-warp", "warp-lang")
        },
    }
    try:
        import torch

        from examples.mujoco_playground_adapter import make_env
        from examples.training_utils import load_train_cfg
        from rsl_rl.runners import OnPolicyRunner

        torch.set_num_threads(4)
        torch.manual_seed(217)
        cfg = load_train_cfg(ROOT / "config/performance/hopper_actor256_reference.yaml")
        cfg.update(num_steps_per_env=16, init_at_random_ep_len=False)
        cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
        cfg["env"].update(task_id=args.task, num_envs=128, episode_length=16, collect_step_metrics=False)
        # Omit the setting to test the actual adapter default.
        cfg["env"].pop("warp_graph_mode", None)
        if args.mode == "none":
            cfg["env"]["warp_graph_mode"] = "none"
        env = make_env(cfg["env"], seed=217, device="cuda:0")
        report["resolved_mode"] = env.backend.warp_graph_mode
        expected = "warp" if args.mode == "default" else "none"
        if env.backend.warp_graph_mode != expected:
            raise AssertionError(f"Expected {expected}, got {env.backend.warp_graph_mode}")
        report["jax_devices"] = [str(d) for d in env.backend.jax.devices()]
        report["torch_device"] = torch.cuda.get_device_name(0)
        completed_episodes = 0
        for _ in range(64):
            actions = torch.rand((env.num_envs, env.num_actions), device="cuda:0") * 2 - 1
            obs, rewards, dones, _ = env.step(actions)
            for tensor in [*obs.values(), rewards, dones]:
                if not tensor.is_cuda or not torch.isfinite(tensor).all():
                    raise AssertionError("Simulator returned a non-CUDA or non-finite tensor")
            completed_episodes += int(dones.sum())
        if completed_episodes < env.num_envs:
            raise AssertionError("Probe did not exercise episode resets")
        report["completed_episodes"] = completed_episodes
        report["graphs_after_simulation"] = graph_counts()
        runner = OnPolicyRunner(env, cfg, log_dir=None, device="cuda:0")
        rows = []
        runner.learn(4, progress_callback=rows.append)
        report["training_iterations"] = len(rows)
        report["training_metrics"] = rows
        report["graphs_after_training"] = graph_counts()
        captured = report["graphs_after_training"].get("WARP", 0)
        if args.mode == "default" and captured == 0:
            raise AssertionError("No cached Warp graphs found after simulation and training")
        if args.mode == "none" and captured != 0:
            raise AssertionError("Graph-free baseline unexpectedly captured Warp graphs")
        report["gpu_status"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        report["state"] = "passed"
    except BaseException as error:
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        report["seconds"] = time.perf_counter() - started
        write_json(args.output / "result.json", report)
        print(
            "WARP_COMPATIBILITY_RESULT " + json.dumps({k: v for k, v in report.items() if k != "training_metrics"}),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["none", "default"])
    parser.add_argument("--task", choices=["HopperHop", "HumanoidWalk"], default="HopperHop")
    args = parser.parse_args()
    if args.mode:
        probe(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    cases = []
    for task in ("HopperHop", "HumanoidWalk"):
        for mode in ("none", "default"):
            destination = args.output / f"{task}_{mode}"
            command = [
                sys.executable,
                "-u",
                "-m",
                "tools.check_warp_cluster",
                "--task",
                task,
                "--mode",
                mode,
                "--output",
                str(destination),
            ]
            print(f"START {task} {mode}", flush=True)
            with destination.with_suffix(".log").open("w") as stream:
                try:
                    result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
                    code = result.returncode
                except subprocess.TimeoutExpired:
                    code = 124
            cases.append({"task": task, "mode": mode, "returncode": code, "directory": str(destination)})
            write_json(args.output / "cases.json", cases)
            print(f"FINISH {task} {mode}: {code}", flush=True)
    if any(case["returncode"] != 0 for case in cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
