from __future__ import annotations

import importlib
import math
import pathlib
import torch
from collections.abc import Callable
from copy import deepcopy
from tensordict import TensorDict
from typing import Any

from rsl_rl.algorithms import DAMDPWPO
from rsl_rl.env import RewardBounds, TurningDoubleWellVecEnv, VecEnv
from rsl_rl.runners import OnPolicyRunner

DEFAULT_CONFIGS_BY_ENV_AND_ALGO = {
    "pointmass": {
        "reppo": pathlib.Path("config/baselines/reppo_pointmass.yaml"),
        "ppo": pathlib.Path("config/baselines/ppo_pointmass.yaml"),
    },
    "cheetahrun": {
        "dmerl_maxent_wpo": pathlib.Path("config/baselines/dmerl_maxent_wpo_cheetahrun.yaml"),
        "reppo": pathlib.Path("config/baselines/reppo_cheetahrun.yaml"),
        "ppo": pathlib.Path("config/baselines/ppo_cheetahrun.yaml"),
    },
    "turning_double_well": {
        "da_mdp_reppo": pathlib.Path(
            "config/checks/da_reppo_turning_double_well.yaml"
        ),
        "da_mdp_ppo": pathlib.Path(
            "config/checks/da_ppo_turning_double_well.yaml"
        ),
        "da_mdp_wpo": pathlib.Path(
            "config/checks/da_wpo_turning_double_well.yaml"
        ),
        "ppo": pathlib.Path("config/checks/ppo_turning_double_well.yaml"),
    },
}

_PORTABLE_CONFIGS_BY_ALGO = {
    "ppo": pathlib.Path("config/baselines/ppo_pointmass.yaml"),
    "reppo": pathlib.Path("config/baselines/reppo_pointmass.yaml"),
    "dmerl_maxent_wpo": pathlib.Path("config/baselines/dmerl_maxent_wpo_cheetahrun.yaml"),
    "da_mdp_ppo": pathlib.Path("config/checks/da_ppo_turning_double_well.yaml"),
    "da_mdp_reppo": pathlib.Path(
        "config/checks/da_reppo_turning_double_well.yaml"
    ),

    "da_mdp_wpo": pathlib.Path("config/checks/da_wpo_turning_double_well.yaml"),
}

NAMED_BENCHMARK_ENV_DEFAULTS = {
    "maniskill3": {
        "kind": "maniskill3",
        "task_id": "PickCube-v1",
        "num_envs": 256,
        "obs_mode": "state",
        "control_mode": "pd_joint_delta_pos",
        "render_backend": "none",
        "clip_actions": 1.0,
        "action_transform": "none",
        "record_metrics": True,
    },
    "isaaclab": {
        "kind": "isaaclab",
        "task_id": "Isaac-Ant-Direct-v0",
        "num_envs": 4096,
        "headless": True,
        "enable_cameras": False,
        "clip_actions": 1.0,
        "action_transform": "none",
        "use_fabric": True,
    },
}

MANISKILL_HORIZON_GAMMA_DISCOUNTED_STEPS = 10.0
MANISKILL_HORIZON_GAMMA_NAMES = {"auto", "auto_horizon", "horizon"}

for _benchmark_name in NAMED_BENCHMARK_ENV_DEFAULTS:
    DEFAULT_CONFIGS_BY_ENV_AND_ALGO[_benchmark_name] = dict(_PORTABLE_CONFIGS_BY_ALGO)


class GPUPointMassVecEnv(VecEnv):
    """Fully torch-native vectorized 1D point-mass control environment."""

    def __init__(self, env_cfg: dict, seed: int = 1, device: str = "cuda:0") -> None:
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but torch.cuda.is_available() is False.")

        self.cfg = env_cfg
        self.num_envs = int(env_cfg.get("num_envs", 8192))
        self.num_actions = 1
        self.step_dt = float(env_cfg.get("step_dt", 0.05))
        self.max_episode_length = int(env_cfg.get("max_episode_length", 200))
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.unwrapped = self

        self.action_low = float(env_cfg.get("action_low", -1.0))
        self.action_high = float(env_cfg.get("action_high", 1.0))
        self.position_limit = float(env_cfg.get("position_limit", 2.0))
        self.velocity_limit = float(env_cfg.get("velocity_limit", 4.0))
        self.damping = float(env_cfg.get("damping", 0.2))

        self.reward_pos_weight = float(env_cfg.get("reward_pos_weight", 2.0))
        self.reward_vel_weight = float(env_cfg.get("reward_vel_weight", 0.1))
        self.reward_action_weight = float(env_cfg.get("reward_action_weight", 0.01))

        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(seed)

        self.pos = torch.zeros((self.num_envs, 1), device=self.device)
        self.vel = torch.zeros((self.num_envs, 1), device=self.device)
        self.target = torch.zeros((self.num_envs, 1), device=self.device)
        self._episode_returns = torch.zeros(self.num_envs, device=self.device)
        self._episode_lengths = torch.zeros(self.num_envs, device=self.device)

        self._reset(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))

    def _sample_uniform(self, shape: tuple[int, ...], low: float, high: float) -> torch.Tensor:
        return low + (high - low) * torch.rand(shape, generator=self._rng, device=self.device)

    def _reset(self, reset_ids: torch.Tensor) -> None:
        count = int(reset_ids.sum().item())
        if count == 0:
            return
        self.pos[reset_ids] = self._sample_uniform((count, 1), -0.5, 0.5)
        self.vel[reset_ids] = self._sample_uniform((count, 1), -0.2, 0.2)
        self.target[reset_ids] = self._sample_uniform((count, 1), -1.0, 1.0)
        self.episode_length_buf[reset_ids] = 0
        self._episode_returns[reset_ids] = 0.0
        self._episode_lengths[reset_ids] = 0.0

    def get_observations(self) -> TensorDict:
        obs = torch.cat((self.pos, self.vel, self.target), dim=-1)
        return TensorDict({"policy": obs}, batch_size=[self.num_envs], device=self.device)

    def get_reward_bounds(self) -> RewardBounds:
        maximum_position_error = self.position_limit + 1.0
        minimum = -(
            self.reward_pos_weight * maximum_position_error**2
            + self.reward_vel_weight * self.velocity_limit**2
            + self.reward_action_weight
            * max(abs(self.action_low), abs(self.action_high)) ** 2
        )
        return RewardBounds(minimum, 0.0, "gpu_point_mass")

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        a = actions.view(self.num_envs, 1).clamp(self.action_low, self.action_high)

        self.vel = self.vel + self.step_dt * (a - self.damping * self.vel)
        self.vel = self.vel.clamp(-self.velocity_limit, self.velocity_limit)
        self.pos = self.pos + self.step_dt * self.vel
        self.pos = self.pos.clamp(-self.position_limit, self.position_limit)

        error = self.pos - self.target
        rewards = -(
            self.reward_pos_weight * error.square()
            + self.reward_vel_weight * self.vel.square()
            + self.reward_action_weight * a.square()
        ).squeeze(-1)

        self._episode_returns += rewards
        self._episode_lengths += 1.0
        self.episode_length_buf += 1

        time_outs = self.episode_length_buf >= self.max_episode_length
        dones = time_outs.clone()
        terminal_observations = self.get_observations()

        extras: dict[str, torch.Tensor | TensorDict | dict[str, float]] = {
            "time_outs": time_outs,
            "terminal_observations": terminal_observations,
        }
        if dones.any():
            done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
            extras["episode"] = {
                "reward": float(self._episode_returns[done_ids].mean().item()),
                "length": float(self._episode_lengths[done_ids].mean().item()),
            }
            self._reset(dones)

        return self.get_observations(), rewards, dones, extras


class GymVectorEnv(VecEnv):
    """Compatibility Gymnasium wrapper that steps Python env instances one by one."""

    def __init__(self, env_id: str, num_envs: int, seed: int = 1, device: str = "cpu") -> None:
        try:
            import gymnasium as gym
        except ModuleNotFoundError as err:
            raise RuntimeError("Gymnasium is required for GymVectorEnv. Install with: pip install gymnasium") from err

        self.device = torch.device(device)
        self.cfg = {"kind": "gymnasium", "id": env_id, "num_envs": num_envs}
        self.envs = [gym.make(env_id) for _ in range(num_envs)]
        self.num_envs = num_envs
        self.num_actions = int(self.envs[0].action_space.shape[0])
        self.max_episode_length = int(self.envs[0].spec.max_episode_steps)  # type: ignore[union-attr]
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        obs_dim = int(self.envs[0].observation_space.shape[0])
        self._obs = torch.zeros((self.num_envs, obs_dim), dtype=torch.float32, device=self.device)
        self._episode_returns = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._episode_lengths = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        for i, env in enumerate(self.envs):
            obs_i, _ = env.reset(seed=seed + i)
            self._obs[i] = torch.tensor(obs_i, dtype=torch.float32, device=self.device)

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self._obs.clone()}, batch_size=[self.num_envs], device=self.device)

    def get_reward_bounds(self) -> RewardBounds:
        reward_range = getattr(self.envs[0], "reward_range", None)
        if reward_range is None or len(reward_range) != 2:
            return RewardBounds()
        lower, upper = (float(value) for value in reward_range)
        return RewardBounds(
            lower=lower if math.isfinite(lower) else None,
            upper=upper if math.isfinite(upper) else None,
            source="gymnasium_reward_range",
        )

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        actions_np = actions.detach().cpu().numpy()
        next_obs = torch.empty_like(self._obs)
        terminal_obs = torch.empty_like(self._obs)
        rewards = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        dones = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        time_outs = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        finished_returns: list[float] = []
        finished_lengths: list[int] = []

        for i, env in enumerate(self.envs):
            obs_i, reward_i, terminated_i, truncated_i, _ = env.step(actions_np[i])
            terminal_obs[i] = torch.tensor(obs_i, dtype=torch.float32, device=self.device)

            self._episode_returns[i] += float(reward_i)
            self._episode_lengths[i] += 1.0
            self.episode_length_buf[i] += 1
            wrapped_time_out_i = bool(self.episode_length_buf[i] >= self.max_episode_length)
            time_out_i = bool(truncated_i or wrapped_time_out_i)
            done_i = bool(terminated_i or time_out_i)

            if done_i:
                finished_returns.append(float(self._episode_returns[i].item()))
                finished_lengths.append(int(self._episode_lengths[i].item()))
                obs_i, _ = env.reset()
                self._episode_returns[i] = 0.0
                self._episode_lengths[i] = 0.0
                self.episode_length_buf[i] = 0

            next_obs[i] = torch.tensor(obs_i, dtype=torch.float32, device=self.device)
            rewards[i] = float(reward_i)
            dones[i] = done_i
            time_outs[i] = time_out_i

        self._obs = next_obs
        extras: dict[str, torch.Tensor | TensorDict | dict[str, float]] = {
            "time_outs": time_outs,
            "terminal_observations": TensorDict(
                {"policy": terminal_obs},
                batch_size=[self.num_envs],
                device=self.device,
            ),
        }
        if finished_returns:
            extras["episode"] = {
                "reward": float(sum(finished_returns) / len(finished_returns)),
                "length": float(sum(finished_lengths) / len(finished_lengths)),
            }
        return self.get_observations(), rewards, dones, extras

    def close(self) -> None:
        for env in self.envs:
            env.close()


def load_train_cfg(config_path: pathlib.Path) -> dict:
    import yaml

    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if "runner" not in cfg:
        raise ValueError(f"Configuration at '{config_path}' must contain a top-level 'runner' key.")
    train_cfg = cfg["runner"]
    if train_cfg.get("algorithm", {}).get("class_name") == "DAMDPWPO":
        policy_cfg = train_cfg.get("policy", {})
        if policy_cfg.get("final_action_clip") is None:
            # Materialize the default before run.json/resolved_config.yaml are
            # written, so checkpoint evaluation uses the recorded action bound.
            policy_cfg["final_action_clip"] = DAMDPWPO.DEFAULT_FINAL_ACTION_CLIP
    return train_cfg


def apply_named_benchmark_defaults(train_cfg: dict, env_name: str, algo: str) -> None:
    """Replace a portable algorithm config's environment with a named benchmark preset."""
    normalized_name = str(env_name).lower()
    if normalized_name not in NAMED_BENCHMARK_ENV_DEFAULTS:
        return
    train_cfg["env"] = deepcopy(NAMED_BENCHMARK_ENV_DEFAULTS[normalized_name])
    train_cfg["obs_groups"] = {"policy": ["policy"], "critic": ["critic"]}
    train_cfg["experiment_name"] = f"{algo}_{normalized_name}"
    train_cfg["run_name"] = ""
    configured_max_iterations = train_cfg.get("max_iterations", 1)
    if (
        str(algo).startswith("da_mdp_")
        and configured_max_iterations is not None
        and int(configured_max_iterations) <= 1
    ):
        train_cfg["max_iterations"] = 1000
        train_cfg["save_interval"] = 50


def resolve_default_config(env_name: str, algo: str) -> pathlib.Path:
    if env_name not in DEFAULT_CONFIGS_BY_ENV_AND_ALGO:
        raise ValueError(f"Unknown example environment '{env_name}'.")
    env_configs = DEFAULT_CONFIGS_BY_ENV_AND_ALGO[env_name]
    if algo not in env_configs:
        raise ValueError(f"No default {algo.upper()} config is available for example environment '{env_name}'.")
    return env_configs[algo]


def resolve_log_dir(log_dir_arg: str, train_cfg: dict) -> str | None:
    normalized = log_dir_arg.lower()
    if normalized == "none":
        return None
    if normalized == "auto":
        experiment_name = str(train_cfg.get("experiment_name", "rsl_rl_run"))
        return str(pathlib.Path("logs") / experiment_name)
    return str(pathlib.Path(log_dir_arg))


def apply_no_log_checkpoint_dir(runner: OnPolicyRunner) -> None:
    checkpoint_dir = pathlib.Path(".da_mdp_no_log_checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    runner.logger.log_dir = str(checkpoint_dir)
    runner.logger.log = lambda *args, **kwargs: None


def resolve_env_backend(env_backend: str, env_cfg: dict, env_id: str | None, env_factory: str | None) -> str:
    if env_backend != "auto":
        return {"maniskill": "maniskill3", "isaac_lab": "isaaclab"}.get(env_backend, env_backend)

    env_kind = str(env_cfg.get("kind", "")).lower()
    env_kind = {"maniskill": "maniskill3", "isaac_lab": "isaaclab"}.get(env_kind, env_kind)
    if env_kind in {
        "pointmass",
        "turning_double_well",
        "gymnasium",
        "factory",
        "mjlab",
        "mujoco_playground",
        "maniskill3",
        "isaaclab",
    }:
        return env_kind

    if env_factory is not None:
        return "factory"
    if str(env_cfg.get("id", "")).lower() == "pointmass":
        return "pointmass"
    if env_id is not None or "id" in env_cfg:
        return "gymnasium"

    raise ValueError(
        "Cannot infer environment backend. Set runner.env.kind to 'pointmass', 'turning_double_well', "
        "'mujoco_playground', 'maniskill3', 'isaaclab', or 'gymnasium', or pass "
        "--env-backend/--env-factory."
    )


def resolve_vectorized_factory_path(env_cfg: dict, env_factory: str | None, backend_name: str) -> str:
    if env_factory is not None:
        return env_factory
    if "factory" in env_cfg and env_cfg["factory"] is not None and str(env_cfg["factory"]).strip() != "":
        return str(env_cfg["factory"])
    raise ValueError(
        f"The {backend_name} backend requires a vectorized VecEnv factory via --env-factory "
        "or runner.env.factory. The factory must create a GPU-vectorized environment and return "
        "a VecEnv or (env, close_fn)."
    )


def import_env_factory(factory_path: str) -> Callable[[dict, int, str], VecEnv | tuple[VecEnv, Callable[[], None]]]:
    if ":" not in factory_path:
        raise ValueError("--env-factory must use the format 'module:function'.")

    module_name, function_name = factory_path.split(":", 1)
    if module_name == "" or function_name == "":
        raise ValueError("--env-factory must use the format 'module:function'.")

    module = importlib.import_module(module_name)
    if function_name not in module.__dict__:
        raise ValueError(f"Environment factory '{function_name}' was not found in module '{module_name}'.")
    factory = module.__dict__[function_name]
    if not callable(factory):
        raise ValueError(f"Environment factory '{factory_path}' is not callable.")
    return factory


def normalize_factory_result(result: Any) -> tuple[VecEnv, Callable[[], None]]:
    if isinstance(result, tuple):
        if len(result) != 2:
            raise ValueError("Environment factory tuple results must be '(env, close_fn)'.")
        env, close_fn = result
        if not callable(close_fn):
            raise ValueError("Environment factory close hook must be callable.")
        return env, close_fn
    return result, (lambda: None)


def apply_maniskill_horizon_gamma_default(
    train_cfg: dict,
    max_episode_length: int,
) -> float | None:
    """Resolve ManiSkill's default discount from the physical-step horizon.

    A numeric ``algorithm.gamma`` remains an explicit override. If gamma is
    omitted, null, or one of the supported automatic names, use the RePPO/
    TruDi ManiSkill convention ``1 - 10 / H``. The resolved float is written
    back to the configuration so checkpoints and ``resolved_config.yaml``
    record the value that training actually used.
    """

    algorithm_cfg = train_cfg.get("algorithm")
    if not isinstance(algorithm_cfg, dict):
        return None

    configured_gamma = algorithm_cfg.get("gamma")
    use_horizon_default = configured_gamma is None or (
        isinstance(configured_gamma, str)
        and configured_gamma.strip().lower() in MANISKILL_HORIZON_GAMMA_NAMES
    )
    if not use_horizon_default:
        return float(configured_gamma)

    horizon = int(max_episode_length)
    if horizon <= MANISKILL_HORIZON_GAMMA_DISCOUNTED_STEPS:
        raise ValueError(
            "ManiSkill horizon-derived gamma requires max_episode_length > "
            f"{MANISKILL_HORIZON_GAMMA_DISCOUNTED_STEPS:g}, got {horizon}. "
            "Set algorithm.gamma explicitly for shorter horizons."
        )
    gamma = 1.0 - MANISKILL_HORIZON_GAMMA_DISCOUNTED_STEPS / horizon
    algorithm_cfg["gamma"] = gamma
    return gamma


def build_env(
    env_backend: str,
    train_cfg: dict,
    device: str,
    env_id: str | None = None,
    env_factory: str | None = None,
    *,
    checkpoint_evaluation: bool = False,
) -> tuple[VecEnv, Callable[[], None], str]:
    env_cfg = train_cfg.get("env", {})
    seed = int(train_cfg.get("seed", 1))
    resolved_backend = resolve_env_backend(env_backend, env_cfg, env_id, env_factory)
    invariant_stackcube = train_cfg.get("policy", {}).get("stackcube_permutation_invariant", False)
    if invariant_stackcube:
        from examples.stackcube_observations import STACKCUBE_TASKS

        if resolved_backend != "maniskill3" or env_cfg.get("task_id") not in STACKCUBE_TASKS:
            raise ValueError("stackcube_permutation_invariant is only supported for symmetric StackCube.")

    if resolved_backend == "pointmass":
        env = GPUPointMassVecEnv(env_cfg=env_cfg, seed=seed, device=device)
        return env, (lambda: None), resolved_backend

    if resolved_backend == "turning_double_well":
        env = TurningDoubleWellVecEnv(env_cfg=env_cfg, seed=seed, device=device)
        return env, (lambda: None), resolved_backend

    if resolved_backend == "gymnasium":
        if env_id is None and "id" not in env_cfg:
            raise ValueError("Gymnasium backend requires --env-id or runner.env.id.")
        resolved_env_id = env_id if env_id is not None else str(env_cfg["id"])
        num_envs = int(env_cfg.get("num_envs", 32))
        env = GymVectorEnv(env_id=resolved_env_id, num_envs=num_envs, seed=seed, device=device)
        return env, env.close, resolved_backend

    if resolved_backend == "maniskill3":
        from examples.maniskill3_adapter import make_env as make_maniskill3_env
        from examples.stackcube_observations import configure_stackcube_observations

        configure_stackcube_observations(env_cfg, checkpoint_evaluation=checkpoint_evaluation)
        env = make_maniskill3_env(
            env_cfg=env_cfg, seed=seed, device=device, checkpoint_evaluation=checkpoint_evaluation
        )
        if invariant_stackcube:
            from rsl_rl.modules.stackcube_invariant import validate_stackcube_state_schema

            try:
                if env_cfg["stack_observation_mode"] != "balanced":
                    raise ValueError("stackcube_permutation_invariant requires stack_observation_mode='balanced'.")
                raw = env.unwrapped
                validate_stackcube_state_schema(raw._get_obs_state_dict(raw.get_info()))
            except Exception:
                env.close()
                raise
        apply_maniskill_horizon_gamma_default(train_cfg, env.max_episode_length)
        return env, env.close, resolved_backend

    if resolved_backend == "isaaclab":
        from examples.isaaclab_adapter import make_env as make_isaaclab_env

        env = make_isaaclab_env(env_cfg=env_cfg, seed=seed, device=device)
        return env, env.close, resolved_backend

    if resolved_backend in {"mjlab", "mujoco_playground"}:
        factory_path = resolve_vectorized_factory_path(env_cfg, env_factory, resolved_backend)
        factory = import_env_factory(factory_path)
        env, close_fn = normalize_factory_result(factory(env_cfg=env_cfg, seed=seed, device=device))
        return env, close_fn, resolved_backend

    if resolved_backend == "factory":
        if env_factory is None:
            raise ValueError("Factory backend requires --env-factory module:function.")
        factory = import_env_factory(env_factory)
        env, close_fn = normalize_factory_result(factory(env_cfg=env_cfg, seed=seed, device=device))
        return env, close_fn, resolved_backend

    raise ValueError(f"Unknown environment backend '{resolved_backend}'.")


def update_run_metadata(train_cfg: dict, env_tag: str, algo_tag: str) -> None:
    wandb_project = train_cfg.get("wandb_project")
    if isinstance(wandb_project, str) and wandb_project != "":
        suffix = f"_{env_tag}"
        if not wandb_project.endswith(suffix):
            train_cfg["wandb_project"] = f"{wandb_project}{suffix}"

    base_run_name = str(train_cfg.get("run_name", "")).strip()
    prefix = f"{env_tag}_{algo_tag}"
    train_cfg["run_name"] = prefix if base_run_name == "" else f"{prefix}_{base_run_name}"
