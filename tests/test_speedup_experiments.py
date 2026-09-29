from __future__ import annotations

import torch
from copy import deepcopy
from pathlib import Path
from tensordict import TensorDict
from types import SimpleNamespace
from typing import Any

import pytest

from rsl_rl.modules.diffusion import DiffusionActorQ, RunningMeanStd
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils.performance import trusted_tensor_execution, validate_tensor_values


def make_small_runner(
    device: str = "cpu", *, mode: str | None = None, task: str | None = None, fused: bool | None = None
) -> OnPolicyRunner:
    from examples.training_utils import load_train_cfg
    from rsl_rl.env import TurningDoubleWellVecEnv

    cfg = deepcopy(
        load_train_cfg(
            Path(__file__).resolve().parents[1] / "config/example_config_da_mdp_reppo_turning_double_well_smoke.yaml"
        )
    )
    cfg.update(num_steps_per_env=2, init_at_random_ep_len=False)
    cfg["env"]["num_envs"] = 2
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1)
    if mode is not None:
        cfg["diffusion_tensor_validation"] = mode
    if fused is not None:
        cfg["algorithm"]["use_fused_adam"] = fused
    env = TurningDoubleWellVecEnv(cfg["env"], seed=19, device=device)
    if task is not None:
        # Exercise task-default resolution using a cheap vectorized simulator.
        env.cfg.update(kind="mujoco_playground", task_id=task)
    return OnPolicyRunner(env, cfg, log_dir=None, device=device)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize(
    "task,fused_override", [(None, None), ("HopperHop", None), ("HopperHop", False), ("WalkerRun", None)]
)
def test_runner_resolves_measured_defaults_and_preserves_overrides(
    device: str, task: str | None, fused_override: bool | None
) -> None:
    runner = make_small_runner(device, task=task, fused=fused_override)
    assert runner.cfg["diffusion_tensor_validation"] == ("rollout" if device.startswith("cuda") else "full")
    assert runner.alg.use_fused_adam == (
        device.startswith("cuda") and task == "HopperHop" and fused_override is not False
    )
    assert not runner.alg.compile_train_modules


@pytest.mark.parametrize("mode", ["full", "rollout"])
@pytest.mark.parametrize("fail_update", [False, True])
def test_runner_scopes_validation_and_restores_it_on_failure(
    mode: str, fail_update: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = make_small_runner(mode=mode)
    observations = {name: [] for name in ["act", "process", "update", "environment", "callback"]}

    def record(obj: Any, method: str, key: str) -> None:
        original = getattr(obj, method)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            observations[key].append(validate_tensor_values())
            if key == "update" and fail_update and len(observations[key]) == 2:
                raise RuntimeError("injected update failure")
            return original(*args, **kwargs)

        monkeypatch.setattr(obj, method, wrapped)

    record(runner.alg, "act", "act")
    record(runner.alg, "process_env_step", "process")
    record(runner.alg, "update", "update")
    record(runner.env, "step", "environment")

    def callback(_: dict) -> None:
        observations["callback"].append(validate_tensor_values())

    if fail_update:
        with pytest.raises(RuntimeError, match="injected update failure"):
            runner.learn(2, progress_callback=callback)
    else:
        runner.learn(2, progress_callback=callback)
    assert validate_tensor_values()
    assert observations["update"] == [True, mode == "full"]
    assert observations["act"] == observations["process"] == [True, True, mode == "full", mode == "full"]
    assert observations["environment"] == [True] * 4
    assert observations["callback"] == [True] * (1 if fail_update else 2)
    if not fail_update:
        # Each new learn() invocation starts with a fully checked iteration.
        runner.learn(1)
        assert observations["update"][-1] is True


def test_runner_full_and_rollout_validation_train_identically() -> None:
    states = []
    for mode in ["full", "rollout"]:
        torch.manual_seed(312)
        runner = make_small_runner(mode=mode)
        runner.learn(2)
        states.append(deepcopy(runner.alg.policy.state_dict()))
    for key in states[0]:
        torch.testing.assert_close(states[0][key], states[1][key], rtol=0, atol=0)


def test_runner_rejects_unknown_validation_mode() -> None:
    with pytest.raises(ValueError, match="diffusion_tensor_validation"):
        make_small_runner(mode="disabled")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for fused Adam")
@pytest.mark.parametrize("fused", [False, True])
def test_resumed_optimizer_uses_current_execution_mode(fused: bool, tmp_path: Path) -> None:
    source = make_small_runner("cuda:0", task="HopperHop", fused=not fused)
    source.learn(1)
    path = tmp_path / "checkpoint.pt"
    source.save(str(path))
    resumed = make_small_runner("cuda:0", task="HopperHop", fused=fused)
    resumed.load(str(path))
    assert all(group["fused"] is fused for group in resumed.alg.optimizer.param_groups)
    # Exercise the loaded moments and step tensors, not just the option value.
    resumed.learn(1)
    assert all(torch.isfinite(p).all() for p in resumed.alg.policy.parameters())


def test_trusted_context_restores_validation_after_exception() -> None:
    with pytest.raises(RuntimeError), trusted_tensor_execution():
        assert not validate_tensor_values()
        raise RuntimeError("stop")
    assert validate_tensor_values()


@pytest.mark.parametrize("populated", [False, True])
def test_normalization_is_exact(populated: bool) -> None:
    normalizer = RunningMeanStd(5)
    if populated:
        normalizer.update(torch.randn(23, 5))
    expected = normalizer.variance
    with trusted_tensor_execution():
        torch.testing.assert_close(normalizer.variance, expected, rtol=0, atol=0)


@pytest.mark.parametrize("kernel", ["langevin", "beta", "vp"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
def test_diffusion_outputs_and_gradients_preserved(kernel: str, device: str) -> None:
    torch.manual_seed(321)
    obs = TensorDict({"policy": torch.randn(16, 4, device=device)}, batch_size=[16])
    policy = DiffusionActorQ(
        obs,
        {"policy": ["policy"], "critic": ["policy"]},
        2,
        actor_hidden_dims=[16, 16],
        critic_hidden_dims=[16, 16],
        diffusion_steps=8,
        use_beta_diffusion=kernel == "beta",
        sde_formulation="paper_vp" if kernel == "vp" else "dmerl_langevin",
        final_action_transform="raw_clip" if kernel == "beta" else "tanh_clip",
        num_critic_bins=11,
        vmin=-5,
        vmax=5,
    ).to(device)
    candidate = deepcopy(policy)

    def evaluate(model: DiffusionActorQ, fast: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        torch.manual_seed(442)
        with trusted_tensor_execution(fast):
            latent = model.sample_prior(model.get_actor_state(obs))
            result = []
            loss = 0
            for step in range(8):
                augmented = model.build_augmented(obs, latent, step)
                transition = model.sample_step(augmented, reparameterize=True)
                latent = transition.next_latent
                result.append(latent.detach().clone())
                loss = loss + transition.q_log_prob.mean() + transition.p_log_prob.mean()
            loss.backward()
        return torch.stack(result), [p.grad for p in model.parameters() if p.grad is not None]

    expected, expected_grads = evaluate(policy, False)
    actual, actual_grads = evaluate(candidate, True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert len(expected_grads) == len(actual_grads)
    for actual, expected in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
@pytest.mark.parametrize("invalid", ["reward", "index", "boundaries", "timeout", "parameter"])
def test_trusted_mode_retains_rollout_and_parameter_diagnostics(device: str, invalid: str) -> None:
    runner = OnPolicyRunner.__new__(OnPolicyRunner)
    storage = SimpleNamespace(
        actions=torch.zeros(1, 2, 1, device=device),
        rewards=torch.ones(1, 2, 1, device=device),
        values=torch.zeros(1, 2, 1, device=device),
        observations=TensorDict({"policy": torch.ones(1, 2, 1, device=device)}, batch_size=[1, 2]),
        diffusion_steps=torch.zeros(1, 2, 1, dtype=torch.long, device=device),
        num_diffusion_steps=8,
        terminations=torch.zeros(1, 2, 1, dtype=torch.bool, device=device),
        truncations=torch.zeros(1, 2, 1, dtype=torch.bool, device=device),
        dones=torch.zeros(1, 2, 1, dtype=torch.bool, device=device),
    )
    runner.alg = SimpleNamespace(storage=storage, policy=torch.nn.Linear(1, 1).to(device))
    final_obs = TensorDict({"policy": torch.ones(2, 1, device=device)}, batch_size=[2])
    with trusted_tensor_execution():
        assert runner._validate_and_summarize_rollout(final_obs)["action_saturation_fraction"] == 0
        runner._validate_finite_training_state({"loss": 1.0})
        if invalid == "parameter":
            runner.alg.policy.weight.data.fill_(float("inf"))
            with pytest.raises(FloatingPointError, match="weight"):
                runner._validate_finite_training_state({"loss": 1.0})
            return
        if invalid == "reward":
            storage.rewards[0, 0, 0] = float("nan")
            error, message = FloatingPointError, "rollout.rewards"
        else:
            error, message = ValueError, "Invalid diffusion indices or episode-boundary"
            if invalid == "index":
                storage.diffusion_steps[0, 0, 0] = 8
            elif invalid == "boundaries":
                storage.terminations[0, 0, 0] = True
                storage.truncations[0, 0, 0] = True
                storage.dones[0, 0, 0] = True
            elif invalid == "timeout":
                storage.truncations[0, 0, 0] = True
        with pytest.raises(error, match=message):
            runner._validate_and_summarize_rollout(final_obs)


def overlap_fixture(batch_size: int = 1024, device: str = "cpu") -> SimpleNamespace:
    """Stock PushT's raster, without constructing a simulator."""
    from mani_skill.envs.tasks.tabletop.push_t import PushTEnv

    from examples.maniskill3_multimodal_tasks import _z_quaternion

    res = 64
    grid = torch.arange(res, dtype=torch.float32, device=device).view(1, res).repeat(res, 1) - res / 2
    uv = (torch.stack((grid, -grid.T)) + 0.5) / ((res / 2) / 0.15)
    mask = torch.zeros(res, res, device=device)
    for box in (
        torch.tensor([[-0.1, 0.025], [0.1, 0.025], [-0.1, -0.025], [0.1, -0.025]]),
        torch.tensor([[-0.025, 0.175], [0.025, 0.175], [-0.025, 0.025], [0.025, 0.025]]),
    ):
        box[:, 1] -= 0.0375
        box = (box * ((res / 2) / 0.15) + res / 2).long()
        mask.T[box[0, 0] : box[1, 0], box[2, 1] : box[0, 1]] = 1
    env = SimpleNamespace(res=res, uv_grid=uv, uv_half_width=0.15, tee_render=mask.flip(0), device=device)
    env.homo_uv = torch.cat((uv, torch.ones_like(uv[:1])))
    env.quat_to_z_euler = lambda q: PushTEnv.quat_to_z_euler(env, q)
    env.quat_to_zrot = lambda q: PushTEnv.quat_to_zrot(env, q)
    goal_angle = torch.rand(batch_size, device=device) * 6.28
    goal_pos = torch.rand(batch_size, 3, device=device) * 0.4 - 0.2
    env.goal_tee = SimpleNamespace(pose=SimpleNamespace(p=goal_pos, q=_z_quaternion(goal_angle)))
    # Include almost overlapping poses around the 90% success boundary.
    displacement = torch.randn(batch_size, 3, device=device) * 0.02
    env.tee = SimpleNamespace(
        pose=SimpleNamespace(
            p=goal_pos + displacement, q=_z_quaternion(goal_angle + torch.randn(batch_size, device=device) * 0.2)
        )
    )
    return env


@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"])
def test_buffered_overlap_exact_and_outputs_survive_buffer_reuse(device: str) -> None:
    # ManiSkill is an optional project extra; core-only CI still runs the
    # diffusion, runner, and diagnostic checks above.
    push_t_env = pytest.importorskip("mani_skill.envs.tasks.tabletop.push_t").PushTEnv

    from examples.maniskill3_multimodal_tasks import _SymmetricPushTMixin

    torch.manual_seed(44)
    env = overlap_fixture(256, device)
    env.optimize_overlap = True
    matrix = env.quat_to_zrot(env.goal_tee.pose.q)
    matrix[:, :2, 2] = env.goal_tee.pose.p[:, :2]
    env.world_to_goal_trans = torch.linalg.inv(matrix)
    expected = push_t_env.pseudo_render_intersection(env)
    actual = _SymmetricPushTMixin.pseudo_render_intersection(env)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    owned = actual.clone()
    env.tee.pose.p.add_(0.03)
    _SymmetricPushTMixin.pseudo_render_intersection(env)
    torch.testing.assert_close(actual, owned, rtol=0, atol=0)
    # A reconfigured scene replaces the mask; out-of-frame poses also preserve
    # ManiSkill's clipping/quantization behavior.
    previous_source = env._overlap_source_render
    env.tee_render = env.tee_render.clone()
    env.tee_render[:10] = 0
    env.tee.pose.p.uniform_(-1, 1)
    env.goal_tee.pose.p.add_(0.02)
    matrix = env.quat_to_zrot(env.goal_tee.pose.q)
    matrix[:, :2, 2] = env.goal_tee.pose.p[:, :2]
    env.world_to_goal_trans = torch.linalg.inv(matrix)
    expected = push_t_env.pseudo_render_intersection(env)
    actual = _SymmetricPushTMixin.pseudo_render_intersection(env)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert env._overlap_source_render is env.tee_render
    assert env._overlap_source_render is not previous_source
