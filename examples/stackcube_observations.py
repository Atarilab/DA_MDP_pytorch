"""One observation contract for new StackCube training and archived evaluation."""

STACKCUBE_TASKS = frozenset(("StackCubeSymmetricTrain-v1", "StackCubeSymmetricTest-v1"))


def configure_stackcube_observations(env_cfg: dict, *, checkpoint_evaluation: bool = False) -> None:
    """Resolve and record the layout before constructing an environment.

    Archived resolved configs predate the explicit layout field and used 88D
    legacy inputs. Only checkpoint evaluation interprets an omitted field that
    way. New training always writes ``balanced`` into the resolved config.
    """
    if env_cfg.get("task_id") not in STACKCUBE_TASKS:
        return
    kwargs = dict(env_cfg.get("env_kwargs") or {})
    if "legacy_checkpoint_evaluation" in env_cfg or "legacy_checkpoint_evaluation" in kwargs:
        raise ValueError("legacy_checkpoint_evaluation is an evaluation API flag, not a training config option.")
    key = "stack_observation_mode"
    if key in env_cfg and key in kwargs and env_cfg[key] != kwargs[key]:
        raise ValueError("Conflicting stack_observation_mode in runner.env and runner.env.env_kwargs.")
    default = "legacy" if checkpoint_evaluation else "balanced"
    mode = env_cfg.get(key, kwargs.get(key, default))
    if mode not in ("balanced", "legacy"):
        raise ValueError(f"Invalid stack_observation_mode={mode!r}; new training requires 'balanced'.")
    if mode != "balanced" and not checkpoint_evaluation:
        raise ValueError(
            "StackCube training requires stack_observation_mode='balanced' (85D). "
            "The legacy 88D layout is supported only for evaluating old checkpoints; "
            "do not resume legacy training or substitute a midpoint observation."
        )
    env_cfg[key] = mode
    kwargs.pop(key, None)
    if "env_kwargs" in env_cfg:
        env_cfg["env_kwargs"] = kwargs
