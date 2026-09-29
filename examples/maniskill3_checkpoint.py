"""ManiSkill rollout-boundary checkpointing (not a PhysX solver serialization).

Restore all exposed state without taking a simulation step or resetting episodes.
GPU PhysX does not expose contact warm-start/sleep caches: resumed contact dynamics
are not guaranteed bitwise identical, even when the saved observable state is.
"""
from __future__ import annotations

import copy
import importlib.metadata
import torch

from rsl_rl.utils.checkpoint_state import copy_state


def _controller_state(controller):
    # Public get_state omits interpolation counters/start targets for some PD
    # controllers; include these explicitly at the control-step boundary.
    attrs = {}
    for name in ("_step", "_start_qpos", "_target_qpos", "_step_size", "_target_pose"):
        if hasattr(controller, name):
            value = getattr(controller, name)
            attrs[name] = {"pose": copy_state(value.raw_pose)} if hasattr(value, "raw_pose") else copy_state(value)
    return {"class": type(controller).__qualname__, "public": copy_state(controller.get_state()), "attrs": attrs,
            "children": {k: _controller_state(v) for k, v in getattr(controller, "controllers", {}).items()}}


def _restore_controller(controller, state, device):
    if type(controller).__qualname__ != state["class"]:
        raise ValueError("Controller type differs from the runtime checkpoint.")
    controller.set_state(copy_state(state["public"], device))
    for name, value in state["attrs"].items():
        if isinstance(value, dict) and "pose" in value:
            from mani_skill.utils.structs import Pose
            value = Pose.create(copy_state(value["pose"], device))
        else:
            value = copy_state(value, device)
        setattr(controller, name, value)
    for name, child in state["children"].items():
        _restore_controller(controller.controllers[name], child, device)


def _signature(adapter):
    base = adapter.unwrapped
    return {"task": adapter.cfg["task_id"], "num_envs": adapter.num_envs,
            "seed": adapter.cfg["seed"],
            "num_actions": adapter.num_actions, "horizon": adapter.max_episode_length,
            "control_mode": base.control_mode, "obs_mode": base.obs_mode,
            "reward_mode": base.reward_mode,
            "sim_freq": base.sim_freq, "control_freq": base.control_freq,
            "enhanced_determinism": base._enhanced_determinism,
            "stack_observation_mode": getattr(base, "stack_observation_mode", None),
            "sample_stacking_order": getattr(base, "sample_stacking_order", None),
            "bootstrap_on_success": adapter.bootstrap_on_success,
            "action_transform": adapter.action_transform, "clip_actions": adapter.clip_actions,
            "mani_skill": importlib.metadata.version("mani_skill"),
            "sapien": importlib.metadata.version("sapien")}


def capture(adapter):
    base = adapter.unwrapped
    if adapter._defer_resets or adapter._pending_reset_mask.any():
        raise RuntimeError("Checkpointing inside an unfinished action chunk is unsupported.")
    if base.reconfiguration_freq != 0:
        raise RuntimeError("Runtime checkpoints require a fixed scene (reconfiguration_freq=0).")
    rng = {k: copy.deepcopy(getattr(base, k)) for k in ("_main_seed", "_episode_seed")}
    # BatchedRNG.__getattribute__ proxies methods, so serialize the constituent
    # numpy generators, not BatchedRNG.get_state()/deepcopy(BatchedRNG).
    for name in ("_batched_main_rng", "_batched_episode_rng"):
        rng[name] = [r.get_state() for r in getattr(base, name).rngs]
    rng["_main_rng"] = base._main_rng.get_state()
    # _episode_rng aliases the first batched episode generator in ManiSkill.
    rng["_episode_rng"] = base._episode_rng.get_state()
    wrappers = []
    wrapper = adapter.env._env
    while wrapper is not base:
        wrappers.append({"class": type(wrapper).__qualname__, "attrs": {
            name: copy_state(vars(wrapper)[name]) for name in ("_elapsed_steps", "_has_reset") if name in vars(wrapper)}})
        wrapper = wrapper.env
    drives = {name: {"qpos": copy_state(art.get_drive_targets()),
                     "qvel": copy_state(art.get_drive_velocities()), "qf": copy_state(art.get_qf())}
              for name, art in base.scene.state_dict_registry.articulations.items()}
    # Task-specific non-simulator state. Actor/goal poses are in get_state_dict.
    task = {name: copy_state(getattr(base, name)) for name in
            ("_stack_goal_a_on_b", "world_to_goal_trans") if hasattr(base, name)}
    return {"version": 1, "signature": _signature(adapter),
            "fidelity": "exposed_state; PhysX GPU solver/contact caches unavailable",
            "sim": copy_state(base.get_state_dict()), "controller": _controller_state(base.agent.controller),
            "drives": drives, "task": task, "rng": rng, "wrappers": wrappers,
            "elapsed_steps": copy_state(adapter.episode_length_buf),
            "reconfig_counter": base._reconfig_counter,
            "reset_mask": copy_state(base.scene._reset_mask),
            "observations": copy_state(adapter._observations),
            "metrics": {name: copy_state(getattr(adapter.env, name)) for name in
                        ("returns", "success_once", "fail_once") if hasattr(adapter.env, name)}}


@torch.inference_mode()
def restore(adapter, state):
    # Rollouts create simulator buffers under inference_mode. Restore under
    # the same mode so in-place writes remain valid when learn() resumes.
    if state["version"] != 1 or state["signature"] != _signature(adapter):
        raise ValueError(f"Incompatible ManiSkill runtime checkpoint: {state.get('signature')} != {_signature(adapter)}")
    base, device = adapter.unwrapped, adapter.device
    base.set_state_dict(copy_state(state["sim"], device))
    _restore_controller(base.agent.controller, state["controller"], device)
    base.scene._reset_mask[:] = True
    for name, drives in state["drives"].items():
        art = base.scene.state_dict_registry.articulations[name]
        art.set_joint_drive_targets(copy_state(drives["qpos"], device), joints=art.active_joints)
        art.set_joint_drive_velocity_targets(copy_state(drives["qvel"], device), joints=art.active_joints)
        art.set_qf(copy_state(drives["qf"], device))
    if base.gpu_sim_enabled:
        base.scene._gpu_apply_all()
        base.scene.px.gpu_update_articulation_kinematics()
        base.scene._gpu_fetch_all()
    base.scene._reset_mask.copy_(state["reset_mask"].to(device))
    for name, value in state["task"].items():
        setattr(base, name, copy_state(value, device))
    adapter.episode_length_buf.copy_(state["elapsed_steps"].to(device))
    base._reconfig_counter = state["reconfig_counter"]
    for name in ("_main_seed", "_episode_seed"):
        setattr(base, name, copy.deepcopy(state["rng"][name]))
    for name in ("_batched_main_rng", "_batched_episode_rng"):
        for generator, rng_state in zip(getattr(base, name).rngs, state["rng"][name], strict=True):
            generator.set_state(rng_state)
    base._main_rng.set_state(state["rng"]["_main_rng"])
    base._episode_rng = base._batched_episode_rng.rngs[0]
    base._episode_rng.set_state(state["rng"]["_episode_rng"])
    wrapper = adapter.env._env
    for row in state["wrappers"]:
        if type(wrapper).__qualname__ != row["class"]:
            raise ValueError("ManiSkill wrapper stack differs from checkpoint.")
        for name, value in row["attrs"].items():
            setattr(wrapper, name, copy_state(value, device))
        wrapper = wrapper.env
    if wrapper is not base:
        raise ValueError("ManiSkill wrapper stack differs from checkpoint.")
    for name, value in state["metrics"].items():
        setattr(adapter.env, name, copy_state(value, device))
    adapter._observations = copy_state(state["observations"], device)
    adapter._defer_resets = False
    adapter._pending_reset_mask.zero_()
