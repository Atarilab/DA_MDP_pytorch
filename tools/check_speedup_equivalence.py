"""GPU numerical checks and focused PushT overlap benchmark (no cluster submission)."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import time
import torch
from pathlib import Path
from tensordict import TensorDict

import yaml

from rsl_rl.env import RewardBounds, VecEnv
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils.performance import trusted_tensor_execution

ROOT = Path(__file__).resolve().parents[1]


class ScriptedEnv(VecEnv):
    """Fixed observations/rewards/boundaries isolate the update from chaotic physics."""

    def __init__(self, device: str, seed: int = 923) -> None:
        generator = torch.Generator().manual_seed(seed)
        self.device = torch.device(device)
        self.num_envs, self.num_actions, self.max_episode_length = 32, 3, 100
        self.episode_length_buf = torch.zeros(32, dtype=torch.long, device=device)
        self.cfg = {"kind": "scripted_equivalence", "num_envs": 32}
        self.states = torch.randn(5, 32, 12, generator=generator).to(device)
        self.terminals = torch.randn(4, 32, 12, generator=generator).to(device)
        self.rewards = torch.randn(4, 32, generator=generator).to(device)
        self.cursor = 0
        self.actions = []

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.states[self.cursor]}, batch_size=[32], device=self.device)

    def get_reward_bounds(self) -> RewardBounds:
        return RewardBounds()

    def step(self, action: torch.Tensor) -> tuple:
        self.actions.append(action.detach().clone())
        t = self.cursor
        self.cursor += 1
        dones = (torch.arange(32, device=self.device) + t) % 7 == 0
        timeouts = dones & (torch.arange(32, device=self.device) % 2 == 0)
        success = dones & ~timeouts & (torch.arange(32, device=self.device) % 3 == 0)
        return (
            self.get_observations(),
            self.rewards[t],
            dones,
            {
                "time_outs": timeouts,
                "success_bootstraps": success,
                "terminal_observations": TensorDict({"policy": self.terminals[t]}, batch_size=[32], device=self.device),
            },
        )


def difference(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    delta = (actual - expected).abs()
    return {
        "exact": torch.equal(actual, expected),
        "max_abs": float(delta.max()),
        "rms": float(delta.square().mean().sqrt()),
        "close": torch.allclose(actual, expected, atol=2e-5, rtol=2e-4),
    }


def algorithm_checks(device: str) -> dict:
    cfg = yaml.safe_load(
        (ROOT / "config/benchmark/maniskill3_pusht_trudi_da_mdp_reppo_local_current_q_g09_200m.yaml").read_text()
    )["runner"]
    cfg.update(
        num_steps_per_env=4, obs_groups={"policy": ["policy"], "critic": ["policy"]}, init_at_random_ep_len=False
    )
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=2)
    outputs = {}
    for variant in ["baseline", "validation", "fused", "compile", "combined"]:
        torch.manual_seed(981)
        env = ScriptedEnv(device)
        c = copy.deepcopy(cfg)
        c["algorithm"].update(
            use_fused_adam=variant in {"fused", "combined"},
            compile_train_modules=variant in {"compile", "combined"},
            compile_mode="default",
        )
        runner = OnPolicyRunner(env, c, log_dir=None, device=device)
        alg = runner.alg
        with trusted_tensor_execution(variant in {"validation", "combined"}):
            obs = env.get_observations()
            with torch.inference_mode():
                for _ in range(4):
                    actions = alg.act(obs)
                    obs, rewards, dones, extras = env.step(actions)
                    alg.process_env_step(obs, rewards, dones, extras)
                runner._validate_and_summarize_rollout(obs)
                alg.compute_returns(obs)
            trajectory = (
                torch
                .cat([
                    torch.stack(env.actions).flatten(),
                    alg.storage.values.flatten(),
                    alg.storage.q_targets.flatten(),
                    alg.storage.old_q_log_probs.flatten(),
                ])
                .detach()
                .cpu()
            )
            rng_before_update = torch.cuda.get_rng_state() if device.startswith("cuda") else torch.get_rng_state()
            metrics = alg.update()
            runner._validate_finite_training_state(metrics)
        params = torch.cat([p.detach().flatten().cpu() for p in alg.policy.parameters()])
        grads = torch.cat([p.grad.detach().flatten().cpu() for p in alg.policy.parameters() if p.grad is not None])
        outputs[variant] = {
            "trajectory": trajectory,
            "parameters": params,
            "gradients": grads,
            "rng_before_update": rng_before_update,
        }
    baseline = outputs.pop("baseline")
    return {
        variant: {
            key: difference(value, baseline[key])
            if value.is_floating_point()
            else {"exact": torch.equal(value, baseline[key])}
            for key, value in result.items()
        }
        for variant, result in outputs.items()
    }


def overlap_checks(device: str, batches: int) -> dict:
    from mani_skill.envs.tasks.tabletop.push_t import PushTEnv

    from examples.maniskill3_multimodal_tasks import _buffered_push_t_overlap

    spec = importlib.util.spec_from_file_location("speedup_test_fixtures", ROOT / "tests/test_speedup_experiments.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(51)
    results = {
        k: {"samples": 0, "different_overlap": 0, "different_success": 0, "max_abs": 0.0} for k in ["buffers", "inv_ex"]
    }
    env = None
    for _ in range(batches):
        env = module.overlap_fixture(1024, device)
        matrix = env.quat_to_zrot(env.goal_tee.pose.q)
        matrix[:, :2, 2] = env.goal_tee.pose.p[:, :2]
        env.world_to_goal_trans = torch.linalg.inv(matrix)
        baseline = PushTEnv.pseudo_render_intersection(env)
        for variant in results:
            if variant == "inv_ex":
                env.world_to_goal_trans = torch.linalg.inv_ex(matrix, check_errors=False).inverse
            else:
                env.world_to_goal_trans = torch.linalg.inv(matrix)
            actual = _buffered_push_t_overlap(env)
            result = results[variant]
            result["samples"] += baseline.numel()
            result["different_overlap"] += int((actual != baseline).sum())
            result["different_success"] += int(((actual >= 0.9) != (baseline >= 0.9)).sum())
            result["max_abs"] = max(result["max_abs"], float((actual - baseline).abs().max()))
    timings = {}
    for variant in ["baseline", *results]:

        def compute(variant: str = variant) -> torch.Tensor:
            if variant == "inv_ex":
                env.world_to_goal_trans = torch.linalg.inv_ex(matrix, check_errors=False).inverse
            else:
                env.world_to_goal_trans = torch.linalg.inv(matrix)
            return PushTEnv.pseudo_render_intersection(env) if variant == "baseline" else _buffered_push_t_overlap(env)

        for _ in range(10):
            compute()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(100):
            compute()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        timings[variant] = (time.perf_counter() - start) / 100
    return {"equivalence": results, "seconds_per_call": timings}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overlap-batches", type=int, default=100)
    parser.add_argument("--only", choices=["all", "algorithm", "overlap"], default="all")
    args = parser.parse_args()
    if args.overlap_batches < 1:
        parser.error("--overlap-batches must be positive.")
    torch.set_num_threads(4)
    report = {"device": args.device, "torch": torch.__version__}
    if args.only in {"all", "algorithm"}:
        report["algorithm"] = algorithm_checks(args.device)
    if args.only in {"all", "overlap"}:
        report["overlap"] = overlap_checks(args.device, args.overlap_batches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
