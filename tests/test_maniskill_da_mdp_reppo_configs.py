from __future__ import annotations

import math
from pathlib import Path

import pytest

from examples.training_utils import load_train_cfg

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("filename", "task_id", "per_step_reward_upper", "vmin", "vmax"),
    [
        (
            "maniskill3_pusht_da_mdp_reppo_chunk4_hlgauss.yaml",
            "PushT-v1",
            1.05,
            -10.0,
            30.0,
        ),
        (
            "maniskill3_pullcubetool_da_mdp_reppo_chunk4_hlgauss.yaml",
            "PullCubeTool-v1",
            2.7,
            -15.0,
            40.0,
        ),
    ],
)
def test_maniskill_chunk4_da_mdp_reppo_config(
    filename: str,
    task_id: str,
    per_step_reward_upper: float,
    vmin: float,
    vmax: float,
) -> None:
    cfg = load_train_cfg(ROOT / "config" / "benchmark" / filename)
    env = cfg["env"]
    policy = cfg["policy"]
    algorithm = cfg["algorithm"]

    assert env["kind"] == "maniskill3"
    assert env["task_id"] == task_id
    assert env["reward_mode"] == "normalized_dense"
    assert env["max_episode_length"] == 100
    assert cfg["init_at_random_ep_len"] is False
    assert policy["class_name"] == "DiffusionActorQ"
    assert policy["action_chunk_size"] == 4
    assert policy["q_output_type"] == "hl_gauss"
    assert (policy["vmin"], policy["vmax"]) == (vmin, vmax)
    assert algorithm["class_name"] == "DAMDPREPPO"
    assert algorithm["gamma"] == pytest.approx(0.9)
    assert algorithm["discount_mode"] == "environment_time"
    assert algorithm["scale_gae_lambda_with_action_chunk"] is True
    assert algorithm["scale_kl_bound_by_action_chunk_size"] is True

    real_environment_steps = (
        cfg["max_iterations"]
        * cfg["num_steps_per_env"]
        * env["num_envs"]
        * policy["action_chunk_size"]
    )
    assert 49_000_000 <= real_environment_steps <= 50_000_000

    critic_rows = (
        cfg["num_steps_per_env"]
        * env["num_envs"]
        * policy["diffusion_steps"]
    )
    assert critic_rows // algorithm["num_mini_batches"] == 4096
    assert critic_rows % algorithm["num_mini_batches"] == 0

    discounted_environment_ceiling = per_step_reward_upper * (
        1.0 - math.pow(algorithm["gamma"], env["max_episode_length"])
    ) / (1.0 - algorithm["gamma"])
    assert policy["vmax"] >= 1.4 * discounted_environment_ceiling
    assert policy["vmin"] == vmin


def test_pusht_enables_the_renderer_required_by_its_scene_builder() -> None:
    cfg = load_train_cfg(
        ROOT
        / "config"
        / "benchmark"
        / "maniskill3_pusht_da_mdp_reppo_chunk4_hlgauss.yaml"
    )

    assert cfg["env"]["render_backend"] == "sapien_cuda"


@pytest.mark.parametrize(
    "task",
    ["pusht", "pullcubetool"],
)
def test_maniskill_prior_terminal_q_configs_are_controlled_comparisons(
    task: str,
) -> None:
    baseline = load_train_cfg(
        ROOT
        / "config"
        / "benchmark"
        / f"maniskill3_{task}_da_mdp_reppo_chunk4_hlgauss.yaml"
    )
    bridge = load_train_cfg(
        ROOT
        / "config"
        / "benchmark"
        / f"maniskill3_{task}_da_mdp_reppo_chunk4_prior_terminal_q_hlgauss.yaml"
    )

    baseline_algorithm = baseline["algorithm"]
    bridge_algorithm = bridge["algorithm"]
    assert baseline_algorithm["use_q_gradient_drift"] is True
    assert baseline_algorithm["use_target_score_guidance"] is True
    assert baseline["logger"] == "wandb"
    assert baseline["wandb_project"] == "da_mdp_pytorch"

    assert bridge_algorithm["use_q_gradient_drift"] is True
    assert bridge_algorithm["use_target_score_guidance"] is False
    assert bridge_algorithm["use_prior_terminal_q_guidance"] is True
    assert bridge_algorithm["langevin_guidance_schedule"] == "cosine"
    assert bridge_algorithm["learn_langevin_guidance_schedule"] is False
    assert bridge["logger"] == "tensorboard"
    assert bridge["wandb_project"].endswith(f"_{bridge['env']['task_id'].lower()}")

    ignored_runner_fields = {
        "experiment_name",
        "run_name",
        "logger",
        "wandb_project",
    }
    assert {
        key: value
        for key, value in baseline.items()
        if key not in ignored_runner_fields | {"algorithm"}
    } == {
        key: value
        for key, value in bridge.items()
        if key not in ignored_runner_fields | {"algorithm"}
    }
    ignored_algorithm_fields = {
        "use_target_score_guidance",
        "use_prior_terminal_q_guidance",
        "langevin_guidance_schedule",
        "learn_langevin_guidance_schedule",
    }
    assert {
        key: value
        for key, value in baseline_algorithm.items()
        if key not in ignored_algorithm_fields
    } == {
        key: value
        for key, value in bridge_algorithm.items()
        if key not in ignored_algorithm_fields
    }
