from __future__ import annotations

import torch
from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from tensordict import TensorDict
from typing import Any

import pytest

from examples.training_utils import load_train_cfg
from rsl_rl.algorithms.diffusion_base import DiffusionAlgorithmBase
from rsl_rl.env import ActionChunkingVecEnv, TurningDoubleWellVecEnv, VecEnv
from rsl_rl.modules import DiffusionActorCritic
from rsl_rl.modules.diffusion import DiffusionAugmentedObservation, DiffusionStepEvaluation
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import DiffusionRolloutStorage
from rsl_rl.utils.logger import Logger


class _ChunkTestEnv(VecEnv):
    def __init__(self, *, done_step: int | None = None) -> None:
        self.num_envs = 2
        self.num_actions = 1
        self.device = torch.device("cpu")
        self.max_episode_length = 100
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.cfg = {"kind": "chunk_test"}
        self.done_step = done_step
        self.step_index = 0
        self.state = torch.zeros(self.num_envs, 1)
        self.action_history: list[torch.Tensor] = []

    def get_observations(self) -> TensorDict:
        return TensorDict(
            {"policy": self.state.clone()},
            batch_size=[self.num_envs],
        )

    def render(self) -> torch.Tensor:
        return self.state.clone()

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        actions = actions.reshape(self.num_envs, self.num_actions)
        self.action_history.append(actions.clone())
        self.step_index += 1
        self.state += actions
        self.episode_length_buf += 1

        dones = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.done_step is not None and self.step_index == self.done_step:
            dones[0] = True
        terminal_observations = self.get_observations()
        self.state[dones] = 0.0
        self.episode_length_buf[dones] = 0
        return self.get_observations(), actions[:, 0].clone(), dones, {
            "time_outs": dones.clone(),
            "terminal_observations": terminal_observations,
        }


class _StaggeredEpisodeMetricEnv(VecEnv):
    def __init__(self) -> None:
        self.num_envs = 3
        self.num_actions = 1
        self.device = torch.device("cpu")
        self.max_episode_length = 100
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.cfg = {"kind": "staggered_metric_test"}
        self.step_index = 0
        self.state = torch.zeros(self.num_envs, 1)

    def get_observations(self) -> TensorDict:
        return TensorDict({"policy": self.state.clone()}, batch_size=[self.num_envs])

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        self.step_index += 1
        self.episode_length_buf += 1
        dones = torch.zeros(self.num_envs, dtype=torch.bool)
        if self.step_index == 1:
            dones[0] = True
            episode = {"return": torch.tensor([1.0])}
        else:
            dones[1:] = True
            episode = {"return": torch.tensor([3.0, 5.0])}
        return self.get_observations(), torch.zeros(self.num_envs), dones, {
            "time_outs": torch.zeros_like(dones),
            "terminal_observations": self.get_observations(),
            "episode": episode,
        }


class _LossOnlyDiffusionAlgorithm(DiffusionAlgorithmBase):
    def _actor_loss(
        self,
        batch: Mapping[str, Any],
        augmented: DiffusionAugmentedObservation,
        evaluation: DiffusionStepEvaluation,
    ) -> torch.Tensor:
        del batch, augmented
        return -evaluation.q_log_prob.mean()


def _make_discount_algorithm(*, gamma: float = 0.9) -> tuple[_LossOnlyDiffusionAlgorithm, TensorDict]:
    num_envs = 2
    obs = TensorDict(
        {"policy": torch.zeros(num_envs, 2)},
        batch_size=[num_envs],
    )
    policy = DiffusionActorCritic(
        obs,
        {"policy": ["policy"], "critic": ["policy"]},
        3,
        action_chunk_size=3,
        diffusion_steps=2,
        actor_hidden_dims=(8,),
        critic_hidden_dims=(8,),
        num_time_frequencies=2,
        value_output_type="scalar",
    )
    prior = policy.sample_prior(policy.get_actor_state(obs))
    example = policy.build_augmented(obs, prior, 0).as_dict()
    storage = DiffusionRolloutStorage(
        num_envs=num_envs,
        num_base_steps=1,
        num_diffusion_steps=2,
        augmented_actor_observation_example=example,
        latent_shape=(3,),
        action_shape=(3,),
        gamma=gamma,
        gae_lambda=0.8,
        discount_mode="environment_time",
    )
    algorithm = _LossOnlyDiffusionAlgorithm(
        policy,
        storage,
        gamma=gamma,
        lam=0.8,
        discount_mode="environment_time",
        num_learning_epochs=1,
        num_mini_batches=1,
        critic_loss_type="mse",
        desired_kl=None,
    )
    return algorithm, obs


def test_action_chunk_executes_base_actions_in_temporal_order() -> None:
    base = _ChunkTestEnv()
    env = ActionChunkingVecEnv(base, 3)
    actions = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

    observations, rewards, dones, extras = env.step(actions)

    assert [row[:, 0].tolist() for row in base.action_history] == [
        [1.0, 4.0],
        [2.0, 5.0],
        [3.0, 6.0],
    ]
    torch.testing.assert_close(observations["policy"][:, 0], torch.tensor([6.0, 15.0]))
    torch.testing.assert_close(rewards, torch.tensor([6.0, 15.0]))
    assert not dones.any()
    assert extras["action_chunk_active"].all()
    assert extras["action_chunk_steps"].tolist() == [3, 3]


def test_action_chunk_can_capture_every_physical_substep_render() -> None:
    base = _ChunkTestEnv()
    env = ActionChunkingVecEnv(base, 3)
    env.set_capture_action_chunk_renders(True)

    _, _, _, extras = env.step(
        torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    )

    assert len(extras["action_chunk_renders"]) == 3
    torch.testing.assert_close(
        torch.stack(extras["action_chunk_renders"]),
        torch.tensor(
            [
                [[1.0], [4.0]],
                [[3.0], [9.0]],
                [[6.0], [15.0]],
            ]
        ),
    )


def test_action_chunk_discards_remaining_actions_after_episode_boundary() -> None:
    base = _ChunkTestEnv(done_step=2)
    env = ActionChunkingVecEnv(base, 3)
    actions = torch.tensor([[1.0, 2.0, 99.0], [4.0, 5.0, 6.0]])

    _, rewards, dones, extras = env.step(actions)

    # Slot zero terminated after its second action. Its stale third action is
    # replaced with zero and its post-reset reward is excluded.
    assert base.action_history[-1][:, 0].tolist() == [0.0, 6.0]
    torch.testing.assert_close(rewards, torch.tensor([3.0, 15.0]))
    assert dones.tolist() == [True, False]
    assert extras["time_outs"].tolist() == [True, False]
    assert extras["action_chunk_active"].tolist() == [
        [True, True],
        [True, True],
        [False, True],
    ]
    assert extras["action_chunk_steps"].tolist() == [2, 3]
    torch.testing.assert_close(
        extras["terminal_observations"]["policy"][0, 0],
        torch.tensor(3.0),
    )


def test_action_chunk_weights_metrics_by_completed_episode_count() -> None:
    env = ActionChunkingVecEnv(_StaggeredEpisodeMetricEnv(), 2)

    _, _, dones, extras = env.step(torch.zeros(3, 2))

    assert dones.tolist() == [True, True, True]
    # One completion reports 1 on substep one; two completions report 3 and 5
    # on substep two. Preserve all values in aggregate done-index order so the
    # logger can weight episodes exactly and evaluators can inspect each one.
    torch.testing.assert_close(
        extras["episode"]["return"],
        torch.tensor([1.0, 3.0, 5.0]),
    )


def test_diffusion_algorithm_uses_discounted_chunk_reward_and_macro_gamma() -> None:
    algorithm, obs = _make_discount_algorithm(gamma=0.9)
    algorithm.act(obs)
    next_obs = TensorDict(
        {"policy": torch.ones(2, 2)},
        batch_size=[2],
    )
    active = torch.tensor(
        [[True, True], [True, True], [False, True]],
    )
    algorithm.process_env_step(
        next_obs,
        torch.tensor([3.0, 60.0]),
        torch.tensor([True, False]),
        {
            "time_outs": torch.tensor([False, False]),
            "action_chunk_rewards": torch.tensor(
                [[1.0, 10.0], [2.0, 20.0], [0.0, 30.0]],
            ),
            "action_chunk_active": active,
        },
    )

    final = algorithm.policy.diffusion_steps - 1
    torch.testing.assert_close(
        algorithm.storage.raw_env_rewards[final, :, 0],
        torch.tensor([1.0 + 0.9 * 2.0, 10.0 + 0.9 * 20.0 + 0.9**2 * 30.0]),
    )
    torch.testing.assert_close(
        algorithm.storage.gammas[:, :, 0],
        torch.tensor([[1.0, 1.0], [0.9**2, 0.9**3]]),
    )
    torch.testing.assert_close(
        algorithm.storage.lambdas[:, :, 0],
        torch.tensor([[0.8**2, 0.8**3], [0.8**2, 0.8**3]]),
    )


def test_action_chunk_lambda_real_time_scaling_can_be_disabled() -> None:
    algorithm, _ = _make_discount_algorithm(gamma=0.9)
    algorithm.scale_gae_lambda_with_action_chunk = False
    final = torch.tensor([False, True])

    _, lambdas = algorithm.storage_discount_factors(
        final,
        environment_steps=torch.tensor([2, 3]),
    )

    torch.testing.assert_close(lambdas, torch.full((2,), 0.8))


def test_logger_counts_chunk_steps_with_vector_shaped_episode_buffers() -> None:
    logger = Logger.__new__(Logger)
    logger.log_dir = "logs"
    logger.num_envs = 2
    logger.device = "cpu"
    logger.ep_extras = []
    logger.rewbuffer = deque(maxlen=100)
    logger.lenbuffer = deque(maxlen=100)
    logger.cur_reward_sum = torch.zeros(2)
    logger.cur_episode_length = torch.zeros(2)

    logger.process_env_step(
        rewards=torch.tensor([1.0, 2.0]),
        dones=torch.tensor([False, False]),
        extras={"action_chunk_steps": torch.tensor([4, 2])},
    )

    torch.testing.assert_close(logger.cur_reward_sum, torch.tensor([1.0, 2.0]))
    torch.testing.assert_close(logger.cur_episode_length, torch.tensor([4.0, 2.0]))


@pytest.mark.parametrize(
    "config_name",
    [
        "example_config_da_mdp_ppo_turning_double_well_smoke.yaml",
        "example_config_da_mdp_reppo_turning_double_well_smoke.yaml",
        "example_config_da_mdp_wpo_turning_double_well_smoke.yaml",
    ],
)
def test_runner_applies_action_chunking_to_every_da_mdp_algorithm_and_counts_real_steps(
    config_name: str,
) -> None:
    config_path = (
        Path(__file__).resolve().parents[1]
        / "config"
        / config_name
    )
    cfg = deepcopy(load_train_cfg(config_path))
    cfg["num_steps_per_env"] = 2
    cfg["max_iterations"] = 1
    cfg["save_interval"] = 100
    cfg["env"]["num_envs"] = 2
    cfg["policy"]["action_chunk_size"] = 3
    cfg["policy"]["diffusion_steps"] = 2
    cfg["policy"]["actor_hidden_dims"] = [8]
    cfg["policy"]["critic_hidden_dims"] = [8]
    cfg["policy"]["num_time_frequencies"] = 2
    cfg["algorithm"]["num_learning_epochs"] = 1
    cfg["algorithm"]["num_mini_batches"] = 1
    env = TurningDoubleWellVecEnv(cfg["env"], seed=1, device="cpu")

    runner = OnPolicyRunner(env=env, train_cfg=cfg, log_dir=None, device="cpu")
    summary = runner.learn(
        1,
        init_at_random_ep_len=False,
        environment_step_offset=24,
        total_environment_step_target=36,
    )

    assert isinstance(runner.env, ActionChunkingVecEnv)
    assert runner.alg.policy.action_chunk_size == 3
    assert runner.alg.policy.environment_action_dim == 1
    assert runner.alg.policy.num_actions == 3
    assert summary.collection_size == 12
    assert summary.environment_steps == 12
    assert summary.total_environment_steps == 36
    assert env.episode_length_buf.tolist() == [6, 6]
