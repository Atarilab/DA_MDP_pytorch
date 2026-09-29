"""Compare fixed-action MuJoCo trajectories across CUDA graph modes."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import torch
from pathlib import Path


def compare(actual: dict, baseline: dict) -> dict:
    result = {
        key: {
            "exact": torch.equal(actual[key], baseline[key]),
            "max_abs": float((actual[key].float() - baseline[key].float()).abs().max()),
        }
        for key in ["initial_observations", "initial_qpos", "initial_qvel", "observations", "rewards", "dones"]
    }
    result["first_step_observations_max_abs"] = float(
        (actual["observations"][0] - baseline["observations"][0]).abs().max()
    )
    return result


def record(args: argparse.Namespace) -> None:
    from examples.mujoco_playground_adapter import make_env

    torch.set_num_threads(4)
    torch.manual_seed(12)
    env = make_env(
        {
            "task_id": args.task,
            "num_envs": args.num_envs,
            "impl": "warp",
            "warp_graph_mode": args.mode,
            "collect_step_metrics": False,
        },
        21,
        "cuda:0",
    )
    generator = torch.Generator().manual_seed(593)
    actions = torch.rand((args.steps, args.num_envs, env.num_actions), generator=generator) * 2 - 1
    initial_observations = env.get_observations()["policy"].cpu().clone()
    initial_qpos = torch.utils.dlpack.from_dlpack(env.backend.env_state.data.qpos).cpu().clone()
    initial_qvel = torch.utils.dlpack.from_dlpack(env.backend.env_state.data.qvel).cpu().clone()
    observations, rewards, dones = [], [], []
    # Synchronize and copy snapshots solely for the equivalence check. This is
    # not a simulator-throughput benchmark; phase timings come from training.
    start = time.perf_counter()
    for action in actions:
        obs, reward, done, _ = env.step(action.cuda())
        observations.append(obs["policy"].detach().cpu().clone())
        rewards.append(reward.cpu().clone())
        dones.append(done.cpu().clone())
    torch.save(
        {
            "initial_observations": initial_observations,
            "initial_qpos": initial_qpos,
            "initial_qvel": initial_qvel,
            "observations": torch.stack(observations),
            "rewards": torch.stack(rewards),
            "dones": torch.stack(dones),
            "wall_seconds": time.perf_counter() - start,
        },
        args.output / f"{args.task}_{args.mode}_{args.run_index}.pt",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", default="HopperHop")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--mode", choices=["none", "warp", "warp_staged"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--run-index", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode is not None:
        record(args)
        return
    statuses = {}
    cases = [(mode, i) for mode in ["none", "warp", "warp_staged"] for i in range(args.repeats)]
    for mode, index in cases:
        label = f"{mode}_{index}"
        command = [
            sys.executable,
            "-u",
            "-m",
            "tools.check_mujoco_graphs",
            "--output",
            str(args.output),
            "--task",
            args.task,
            "--num-envs",
            str(args.num_envs),
            "--steps",
            str(args.steps),
            "--mode",
            mode,
            "--run-index",
            str(index),
        ]
        print(f"START {label}", flush=True)
        with (args.output / f"{args.task}_{label}.log").open("w") as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False, timeout=600)
        statuses[label] = result.returncode
    report = {
        "task": args.task,
        "num_envs": args.num_envs,
        "steps": args.steps,
        "returncodes": statuses,
        "comparisons": {},
        "within_mode_comparisons": {},
    }
    if statuses["none_0"] == 0:
        baseline = torch.load(args.output / f"{args.task}_none_0.pt", weights_only=True)
        for label, status in statuses.items():
            if status != 0 or label == "none_0":
                continue
            actual = torch.load(args.output / f"{args.task}_{label}.pt", weights_only=True)
            report["comparisons"][label] = compare(actual, baseline)
    for mode in ["none", "warp", "warp_staged"]:
        if statuses[f"{mode}_0"] != 0:
            continue
        baseline = torch.load(args.output / f"{args.task}_{mode}_0.pt", weights_only=True)
        for index in range(1, args.repeats):
            if statuses[f"{mode}_{index}"] == 0:
                actual = torch.load(args.output / f"{args.task}_{mode}_{index}.pt", weights_only=True)
                report["within_mode_comparisons"][f"{mode}_{index}"] = compare(actual, baseline)
    (args.output / f"{args.task}_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    main()
