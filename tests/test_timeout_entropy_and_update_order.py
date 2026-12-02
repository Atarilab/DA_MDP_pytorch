from __future__ import annotations

import torch
import unittest
from collections import deque
from tensordict import TensorDict
from torch import nn
from torch.distributions import Normal
from unittest.mock import patch


from rsl_rl.algorithms import LegacyPPO as PPO
from rsl_rl.algorithms.reppo import REPPO
from rsl_rl.env import TransitionQueryResult
from rsl_rl.networks import DiscountedRewardStdNormalizer, TanhNormal
from rsl_rl.storage import LegacyRolloutStorage as RolloutStorage
from rsl_rl.utils.legacy_logger import Logger


def obs(value: float) -> TensorDict:
    return TensorDict({"policy": torch.tensor([[value]], dtype=torch.float32)}, batch_size=[1])


def obs_batch(values: list[float]) -> TensorDict:
    tensor = torch.tensor(values, dtype=torch.float32).view(-1, 1)
    return TensorDict({"policy": tensor}, batch_size=[len(values)])


def soft_q_obs(q_value: float, log_prob: float) -> TensorDict:
    return TensorDict(
        {
            "policy": torch.tensor([[q_value]], dtype=torch.float32),
            "log_prob": torch.tensor([[log_prob]], dtype=torch.float32),
        },
        batch_size=[1],
    )


class ValueOnlyPolicy(nn.Module):
    is_recurrent = False

    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(1))
        self.action_mean = torch.zeros(1, 1)
        self.action_std = torch.ones(1, 1)

    def act(self, observations: TensorDict, *args, **kwargs) -> torch.Tensor:
        batch_size = observations.batch_size[0]
        self.action_mean = torch.zeros(batch_size, 1)
        self.action_std = torch.ones(batch_size, 1)
        return torch.zeros(batch_size, 1)

    def evaluate(self, observations: TensorDict, *args, **kwargs) -> torch.Tensor:
        return observations["policy"][:, :1] + 0.0 * self.bias

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return torch.zeros(actions.shape[0])

    def update_normalization(self, observations: TensorDict) -> None:
        pass

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass


class SoftValuePolicy(ValueOnlyPolicy):
    num_actions = 1
    vmin = -100.0
    vmax = 100.0

    def __init__(self) -> None:
        super().__init__()
        self.log_alpha_temp = nn.Parameter(torch.zeros(()))
        self.log_alpha_kl = nn.Parameter(torch.zeros(()))

    @property
    def alpha_temp(self) -> torch.Tensor:
        return torch.tensor(0.0)

    @property
    def alpha_kl(self) -> torch.Tensor:
        return torch.tensor(1.0)

    def act(self, observations: TensorDict, *args, **kwargs) -> torch.Tensor:
        batch_size = observations.batch_size[0]
        self.distribution = Normal(torch.zeros(batch_size, 1), torch.ones(batch_size, 1))
        self.action_mean = self.distribution.mean
        self.action_std = self.distribution.stddev
        return self.distribution.mean

    def evaluate(self, observations: TensorDict, actions: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return observations["policy"][:, :1] + 0.0 * actions[:, :1] + 0.0 * self.bias


class ScriptedSoftValuePolicy(SoftValuePolicy):
    def __init__(self, alpha_temp: float) -> None:
        super().__init__()
        self.register_buffer("scripted_alpha_temp", torch.tensor(alpha_temp))
        self._last_log_prob = torch.zeros(1)

    @property
    def alpha_temp(self) -> torch.Tensor:
        return self.scripted_alpha_temp

    def act(self, observations: TensorDict, *args, **kwargs) -> torch.Tensor:
        batch_size = observations.batch_size[0]
        self.distribution = Normal(torch.zeros(batch_size, 1), torch.ones(batch_size, 1))
        self.action_mean = self.distribution.mean
        self.action_std = self.distribution.stddev
        self._last_log_prob = observations["log_prob"][:, 0]
        return self.distribution.mean

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self._last_log_prob






class FixedTanhStatsPolicy(nn.Module):
    is_recurrent = False

    def __init__(self, loc: float = 2.0, scale: float = 0.5) -> None:
        super().__init__()
        self.loc_value = loc
        self.scale_value = scale
        self.distribution = None

    def act(self, observations: TensorDict, *args, **kwargs) -> torch.Tensor:
        batch_size = observations.batch_size[0]
        loc = torch.full((batch_size, 1), self.loc_value)
        scale = torch.full((batch_size, 1), self.scale_value)
        self.distribution = TanhNormal(loc, scale)
        return self.distribution.sample()

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def action_dist_loc(self) -> torch.Tensor:
        return self.distribution.loc

    @property
    def action_dist_scale(self) -> torch.Tensor:
        return self.distribution.scale


class FreshActorCriticPolicy(nn.Module):
    is_recurrent = False
    num_actions = 1

    def __init__(self, log_prob: float = 0.5) -> None:
        super().__init__()
        self.log_prob_value = nn.Parameter(torch.tensor(float(log_prob)))
        self.action_mean = torch.zeros(1, 1)
        self.action_std = torch.ones(1, 1)
        self.entropy = torch.zeros(1)

    def act(self, observations: TensorDict, *args, **kwargs) -> torch.Tensor:
        batch_size = observations.batch_size[0]
        self.action_mean = torch.ones(batch_size, 1)
        self.action_std = torch.ones(batch_size, 1)
        self.distribution = Normal(self.action_mean, self.action_std)
        self.entropy = torch.zeros(batch_size)
        return torch.ones(batch_size, 1)

    def evaluate(self, observations: TensorDict, *args, **kwargs) -> torch.Tensor:
        return observations["policy"][..., :1] + 0.0 * self.log_prob_value

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.log_prob_value.expand(actions.shape[0])

    def update_normalization(self, observations: TensorDict) -> None:
        pass

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass


class FreshQueryEnv:
    def __init__(
        self,
        next_observation_value: float = 5.0,
        done: bool = False,
        time_out: bool = False,
        terminal_observation_value: float | None = None,
    ) -> None:
        self.queried_actions: list[torch.Tensor] = []
        self.next_observation_value = float(next_observation_value)
        self.done = bool(done)
        self.time_out = bool(time_out)
        self.terminal_observation_value = terminal_observation_value

    def supports_transition_queries(self) -> bool:
        return True

    def query_transitions(self, query_state, env_ids: torch.Tensor, actions: torch.Tensor) -> TransitionQueryResult:
        del query_state, env_ids
        self.queried_actions.append(actions.detach().clone())
        batch_size = actions.shape[0]
        extras = {
            "time_outs": torch.full(
                (batch_size,),
                self.time_out,
                dtype=torch.bool,
                device=actions.device,
            )
        }
        if self.terminal_observation_value is not None:
            extras["terminal_observations"] = TensorDict(
                {
                    "policy": torch.full(
                        (batch_size, 1),
                        float(self.terminal_observation_value),
                        dtype=actions.dtype,
                        device=actions.device,
                    )
                },
                batch_size=[batch_size],
                device=actions.device,
            )
        return TransitionQueryResult(
            observations=TensorDict(
                {
                    "policy": torch.full(
                        (batch_size, 1),
                        self.next_observation_value,
                        dtype=actions.dtype,
                        device=actions.device,
                    )
                },
                batch_size=[batch_size],
                device=actions.device,
            ),
            rewards=actions[:, 0] + 1.0,
            dones=torch.full((batch_size,), self.done, dtype=torch.bool, device=actions.device),
            extras=extras,
        )


def add_single_fresh_transition(storage: RolloutStorage, query_state: object = "state-0") -> None:
    transition = RolloutStorage.Transition()
    transition.observations = obs(0.0)
    transition.actions = torch.full((1, 1), 99.0)
    transition.rewards = torch.zeros(1)
    transition.dones = torch.zeros(1, dtype=torch.bool)
    transition.truncations = torch.zeros(1, dtype=torch.bool)
    transition.values = torch.zeros(1, 1)
    transition.timeout_bootstrap_values = torch.zeros(1, 1)
    transition.actions_log_prob = torch.full((1,), 100.0)
    transition.action_mean = torch.zeros(1, 1)
    transition.action_sigma = torch.ones(1, 1)
    transition.transition_query_state = query_state
    storage.add_transition(transition)


class CriticLossPolicy(nn.Module):
    is_recurrent = False

    def __init__(self) -> None:
        super().__init__()
        self.value_prediction = nn.Parameter(torch.tensor([[1.0], [3.0]]))
        self.value_logits = nn.Parameter(torch.tensor([[0.1, 0.2, -0.3], [-0.4, 0.5, 0.0]]))

    def hlgauss_embed(self, targets: torch.Tensor) -> torch.Tensor:
        embedded = torch.zeros(targets.shape[0], 3, dtype=self.value_logits.dtype, device=targets.device)
        embedded[:, 0] = 0.2
        embedded[:, 1] = 0.3
        embedded[:, 2] = 0.5
        return embedded

    def hlgauss_decode(self, logits: torch.Tensor) -> torch.Tensor:
        return torch.zeros(logits.shape[:-1], dtype=logits.dtype, device=logits.device)


class TinyWPOPolicy(nn.Module):
    is_recurrent = False
    num_actions = 1
    vmin = -10.0
    vmax = 10.0

    def __init__(self) -> None:
        super().__init__()
        self.actor_mean = nn.Parameter(torch.tensor([0.25]))
        self.actor_log_std = nn.Parameter(torch.tensor([-0.2]))
        self.log_alpha_temp = nn.Parameter(torch.log(torch.tensor(0.5)))
        self.log_alpha_kl = nn.Parameter(torch.log(torch.tensor(0.25)))
        self.critic = nn.Linear(1, 1, bias=False)
        self.critic_embedding_layer = nn.Identity()
        with torch.no_grad():
            self.critic.weight.fill_(2.0)

    @property
    def alpha_temp(self) -> torch.Tensor:
        return self.log_alpha_temp.exp()

    @property
    def alpha_kl(self) -> torch.Tensor:
        return self.log_alpha_kl.exp()

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    def act(self, observations: TensorDict, *args, **kwargs) -> torch.Tensor:
        batch_size = observations.batch_size[0]
        mean = self.actor_mean.expand(batch_size, 1)
        std = self.actor_log_std.exp().expand(batch_size, 1)
        self.distribution = Normal(mean, std)
        return self.distribution.rsample()

    def evaluate(self, observations: TensorDict, actions: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        return self.critic(actions)

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, observations: TensorDict) -> None:
        pass

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass


class DummyPolicy:
    is_recurrent = False

    @property
    def alpha_temp(self) -> torch.Tensor:
        return torch.tensor(1.0)

    @property
    def alpha_kl(self) -> torch.Tensor:
        return torch.tensor(1.0)

    def state_dict(self) -> dict:
        return {}


class DummyOldPolicy:
    def load_state_dict(self, state_dict: dict) -> None:
        self.loaded = state_dict


class DummyStorage:
    def __init__(self) -> None:
        self.cleared = False

    def mini_batch_generator(self, num_mini_batches: int, num_epochs: int = 8):
        for _ in range(num_mini_batches * num_epochs):
            yield (None, None, None, None, None, None, None, None, None, None, None)

    def clear(self) -> None:
        self.cleared = True


class RecordingWriter:
    def __init__(self) -> None:
        self.scalars: dict[str, tuple[float, int]] = {}
        self.calls: list[tuple[str, float, int]] = []

    def add_scalar(self, key: str, value, step: int) -> None:
        if isinstance(value, torch.Tensor):
            value = value.item()
        self.scalars[key] = (float(value), step)
        self.calls.append((key, float(value), step))




class TimeoutBootstrapTest(unittest.TestCase):
    def make_ppo(self, num_steps: int = 1) -> PPO:
        storage = RolloutStorage("rl", 1, num_steps, obs(0.0), [1])
        return PPO(
            ValueOnlyPolicy(),
            storage,
            gamma=0.9,
            lam=0.95,
            learning_rate=1.0e-3,
            normalize_advantage_per_mini_batch=True,
            rnd_cfg=None,
            symmetry_cfg=None,
        )

    def make_reppo(self, critic_loss_type: str = "hl_gauss") -> REPPO:
        storage = RolloutStorage("rl", 1, 1, obs(0.0), [1])
        return REPPO(
            SoftValuePolicy(),
            storage,
            gamma=0.9,
            lam=0.95,
            learning_rate=1.0e-3,
            critic_loss_type=critic_loss_type,
            rnd_cfg=None,
            symmetry_cfg=None,
        )

    def test_ppo_defaults_to_selected_entropy_coefficient(self) -> None:
        self.assertEqual(self.make_ppo().entropy_coef, 0.005)

    def test_ppo_timeout_uses_terminal_observation_value(self) -> None:
        alg = self.make_ppo()
        alg.act(obs(10.0))
        alg.process_env_step(
            obs(0.0),
            torch.tensor([1.0]),
            torch.tensor([True]),
            {"time_outs": torch.tensor([True]), "terminal_observations": obs(12.0)},
        )
        alg.compute_returns(obs(0.0))

        self.assertAlmostEqual(float(alg.storage.rewards[0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(alg.storage.returns[0, 0, 0]), 1.0 + 0.9 * 12.0, places=5)

    def test_ppo_success_bootstrap_uses_terminal_observation_value(self) -> None:
        alg = self.make_ppo()
        alg.act(obs(10.0))
        alg.process_env_step(
            obs(0.0),
            torch.tensor([1.0]),
            torch.tensor([True]),
            {
                "time_outs": torch.tensor([False]),
                "success_bootstraps": torch.tensor([True]),
                "terminal_observations": obs(12.0),
            },
        )
        alg.compute_returns(obs(0.0))

        self.assertTrue(bool(alg.storage.truncations[0, 0, 0]))
        self.assertAlmostEqual(
            float(alg.storage.returns[0, 0, 0]),
            1.0 + 0.9 * 12.0,
            places=5,
        )

    def test_missing_terminal_observations_for_timeout_raises(self) -> None:
        alg = self.make_ppo()
        alg.act(obs(10.0))

        with self.assertRaisesRegex(ValueError, "terminal_observations"):
            alg.process_env_step(
                obs(0.0),
                torch.tensor([1.0]),
                torch.tensor([True]),
                {"time_outs": torch.tensor([True])},
            )

    def test_timeout_return_does_not_include_next_episode_value(self) -> None:
        alg = self.make_ppo(num_steps=2)
        alg.act(obs(10.0))
        alg.process_env_step(
            obs(100.0),
            torch.tensor([1.0]),
            torch.tensor([True]),
            {"time_outs": torch.tensor([True]), "terminal_observations": obs(12.0)},
        )
        alg.act(obs(100.0))
        alg.process_env_step(
            obs(200.0),
            torch.tensor([2.0]),
            torch.tensor([False]),
            {"time_outs": torch.tensor([False])},
        )
        alg.compute_returns(obs(200.0))

        self.assertAlmostEqual(float(alg.storage.returns[0, 0, 0]), 1.0 + 0.9 * 12.0, places=5)

    def test_reppo_timeout_target_uses_terminal_soft_value(self) -> None:
        alg = self.make_reppo()
        alg.act(obs(5.0))
        alg.process_env_step(
            obs(0.0),
            torch.tensor([1.0]),
            torch.tensor([True]),
            {"time_outs": torch.tensor([True]), "terminal_observations": obs(7.0)},
        )
        alg.compute_returns(obs(0.0))

        self.assertTrue(bool(alg.storage.dones[0, 0, 0]))
        self.assertAlmostEqual(float(alg.storage.rewards[0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(alg.storage.returns[0, 0, 0]), 1.0 + 0.9 * 7.0, places=5)

    def test_reppo_success_bootstrap_uses_terminal_soft_value(self) -> None:
        alg = self.make_reppo()
        alg.act(obs(5.0))
        alg.process_env_step(
            obs(0.0),
            torch.tensor([1.0]),
            torch.tensor([True]),
            {
                "time_outs": torch.tensor([False]),
                "success_bootstraps": torch.tensor([True]),
                "terminal_observations": obs(7.0),
            },
        )
        alg.compute_returns(obs(0.0))

        self.assertTrue(bool(alg.storage.truncations[0, 0, 0]))
        self.assertAlmostEqual(
            float(alg.storage.returns[0, 0, 0]),
            1.0 + 0.9 * 7.0,
            places=5,
        )


class REPPOReturnRecurrenceTest(unittest.TestCase):
    def make_reppo(self, *, num_steps: int, gamma: float, lam: float, alpha_temp: float) -> REPPO:
        storage = RolloutStorage("rl", 1, num_steps, soft_q_obs(0.0, 0.0), [1])
        return REPPO(
            ScriptedSoftValuePolicy(alpha_temp),
            storage,
            gamma=gamma,
            lam=lam,
            learning_rate=1.0e-3,
            critic_loss_type="mse",
            rnd_cfg=None,
            symmetry_cfg=None,
        )

    def test_lambda_one_retains_each_successor_entropy_cost(self) -> None:
        alg = self.make_reppo(num_steps=2, gamma=0.5, lam=1.0, alpha_temp=2.0)
        storage = alg.storage
        storage.rewards[:, 0, 0] = torch.tensor([1.0, 3.0])
        storage.values[:, 0, 0] = torch.tensor([2.0, 5.0])
        storage.actions_log_prob[:, 0, 0] = torch.tensor([0.2, 0.7])

        alg.compute_returns(soft_q_obs(11.0, 1.3))

        # G_1 = 3 - 0.5*2*1.3 + 0.5*11 = 7.2
        # G_0 = 1 - 0.5*2*0.7 + 0.5*G_1 = 3.9
        torch.testing.assert_close(storage.soft_rewards[:, 0, 0], torch.tensor([0.3, 1.7]))
        torch.testing.assert_close(storage.returns[:, 0, 0], torch.tensor([3.9, 7.2]))

    def test_timeout_entropy_is_not_counted_twice(self) -> None:
        alg = self.make_reppo(num_steps=1, gamma=0.9, lam=0.95, alpha_temp=2.0)
        alg.act(soft_q_obs(5.0, 0.4))
        alg.process_env_step(
            soft_q_obs(100.0, 4.0),
            torch.tensor([1.0]),
            torch.tensor([True]),
            {
                "time_outs": torch.tensor([True]),
                "terminal_observations": soft_q_obs(7.0, 0.25),
            },
        )
        alg.compute_returns(soft_q_obs(100.0, 4.0))

        terminal_soft_q = 7.0 - 2.0 * 0.25
        self.assertAlmostEqual(
            float(alg.storage.returns[0, 0, 0]),
            1.0 + 0.9 * terminal_soft_q,
            places=5,
        )


class CriticLossTypeTest(unittest.TestCase):
    def make_loss_alg(self, critic_loss_type: str) -> tuple[REPPO, CriticLossPolicy]:
        alg = REPPO.__new__(REPPO)
        policy = CriticLossPolicy()
        alg.policy = policy
        alg.optimizer = torch.optim.SGD(policy.parameters(), lr=0.0)
        alg.max_grad_norm = 1.0
        alg.is_multi_gpu = False
        alg.critic_loss_type = critic_loss_type

        def policy_evaluate(
            obs_batch,
            actions_batch,
            hidden_states_batch,
            masks_batch,
            return_logits: bool = False,
        ) -> torch.Tensor:
            if return_logits:
                return policy.value_prediction, policy.value_logits
            return policy.value_prediction

        alg._policy_evaluate = policy_evaluate
        return alg, policy

    def test_hl_gauss_critic_loss_preserves_cross_entropy_path(self) -> None:
        alg, policy = self.make_loss_alg("hl_gauss")
        returns_batch = torch.tensor([[2.0], [1.0]])
        minibatch = {
            "obs_batch": obs(0.0),
            "actions_batch": torch.zeros(2, 1),
            "returns_batch": returns_batch,
            "hidden_states_batch": None,
            "masks_batch": None,
        }

        metrics = alg.update_critic(minibatch)
        embedded_returns = policy.hlgauss_embed(returns_batch.view(-1)).view(policy.value_logits.shape)
        expected = -((embedded_returns * torch.log_softmax(policy.value_logits, dim=-1)).sum(-1)).mean()

        self.assertAlmostEqual(metrics["value_loss"], float(expected.item()), places=6)
        self.assertIn("value_prediction_error", metrics)
        self.assertIn("enc_dec_error", metrics)

    def test_mse_critic_loss_uses_decoded_scalar_q(self) -> None:
        alg, _ = self.make_loss_alg("mse")
        returns_batch = torch.tensor([[2.0], [1.0]])
        minibatch = {
            "obs_batch": obs(0.0),
            "actions_batch": torch.zeros(2, 1),
            "returns_batch": returns_batch,
            "hidden_states_batch": None,
            "masks_batch": None,
        }

        metrics = alg.update_critic(minibatch)
        expected = torch.nn.functional.mse_loss(torch.tensor([[1.0], [3.0]]), returns_batch)

        self.assertAlmostEqual(metrics["value_loss"], float(expected.item()), places=6)
        self.assertIn("value_prediction_error", metrics)
        self.assertNotIn("enc_dec_error", metrics)

    def test_invalid_critic_loss_type_raises(self) -> None:
        storage = RolloutStorage("rl", 1, 1, obs(0.0), [1])

        with self.assertRaisesRegex(ValueError, "critic loss type"):
            REPPO(
                SoftValuePolicy(),
                storage,
                learning_rate=1.0e-3,
                critic_loss_type="not-a-loss",
                rnd_cfg=None,
                symmetry_cfg=None,
            )



class FreshTransitionUpdateTest(unittest.TestCase):
    def test_rollout_storage_minibatches_can_expose_time_and_env_indices(self) -> None:
        storage = RolloutStorage(
            "rl",
            2,
            3,
            TensorDict({"policy": torch.zeros(2, 1)}, batch_size=[2]),
            [1],
        )
        for step in range(3):
            transition = RolloutStorage.Transition()
            transition.observations = TensorDict({"policy": torch.full((2, 1), float(step))}, batch_size=[2])
            transition.actions = torch.zeros(2, 1)
            transition.rewards = torch.zeros(2)
            transition.dones = torch.zeros(2, dtype=torch.bool)
            transition.truncations = torch.zeros(2, dtype=torch.bool)
            transition.values = torch.zeros(2, 1)
            transition.timeout_bootstrap_values = torch.zeros(2, 1)
            transition.actions_log_prob = torch.zeros(2)
            transition.action_mean = torch.zeros(2, 1)
            transition.action_sigma = torch.ones(2, 1)
            transition.transition_query_state = f"step-{step}"
            storage.add_transition(transition)

        batch = next(storage.mini_batch_generator(num_mini_batches=1, num_epochs=1, with_indices=True))
        time_indices = batch[-2]
        env_indices = batch[-1]

        self.assertEqual(storage.transition_query_states, ["step-0", "step-1", "step-2"])
        self.assertEqual(
            sorted(zip(time_indices.tolist(), env_indices.tolist())),
            [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)],
        )

    def test_ppo_fresh_update_uses_queried_reward_and_next_value_without_ratio_clipping(self) -> None:
        storage = RolloutStorage("rl", 1, 1, obs(0.0), [1])
        add_single_fresh_transition(storage)
        env = FreshQueryEnv()
        alg = PPO(
            FreshActorCriticPolicy(log_prob=0.5),
            storage,
            num_learning_epochs=1,
            num_mini_batches=1,
            gamma=1.0,
            value_loss_coef=0.0,
            entropy_coef=0.0,
            learning_rate=1.0e-3,
            desired_kl=None,
            schedule="fixed",
            fresh_transition_updates=True,
            rnd_cfg=None,
            symmetry_cfg=None,
        )
        alg.set_transition_query_env(env)

        loss_dict = alg.update()

        self.assertEqual(len(env.queried_actions), 1)
        self.assertTrue(torch.equal(env.queried_actions[0], torch.ones(1, 1)))
        self.assertAlmostEqual(loss_dict["surrogate"], -3.5, places=6)

    def test_ppo_fresh_update_timeout_uses_terminal_observation_value(self) -> None:
        storage = RolloutStorage("rl", 1, 1, obs(0.0), [1])
        add_single_fresh_transition(storage)
        env = FreshQueryEnv(done=True, time_out=True, terminal_observation_value=7.0)
        alg = PPO(
            FreshActorCriticPolicy(log_prob=0.5),
            storage,
            num_learning_epochs=1,
            num_mini_batches=1,
            gamma=1.0,
            value_loss_coef=0.0,
            entropy_coef=0.0,
            learning_rate=1.0e-3,
            desired_kl=None,
            schedule="fixed",
            fresh_transition_updates=True,
            rnd_cfg=None,
            symmetry_cfg=None,
        )
        alg.set_transition_query_env(env)

        loss_dict = alg.update()

        self.assertEqual(len(env.queried_actions), 1)
        self.assertAlmostEqual(loss_dict["surrogate"], -4.5, places=6)

    def test_ppo_fresh_update_timeout_requires_terminal_observation(self) -> None:
        storage = RolloutStorage("rl", 1, 1, obs(0.0), [1])
        add_single_fresh_transition(storage)
        env = FreshQueryEnv(done=True, time_out=True)
        alg = PPO(
            FreshActorCriticPolicy(log_prob=0.5),
            storage,
            num_learning_epochs=1,
            num_mini_batches=1,
            gamma=1.0,
            value_loss_coef=0.0,
            entropy_coef=0.0,
            learning_rate=1.0e-3,
            desired_kl=None,
            schedule="fixed",
            fresh_transition_updates=True,
            rnd_cfg=None,
            symmetry_cfg=None,
        )
        alg.set_transition_query_env(env)

        with self.assertRaisesRegex(ValueError, "terminal_observations"):
            alg.update()




class RewardNormalizationTest(unittest.TestCase):
    def test_ema_normalizer_divides_by_discounted_return_std(self) -> None:
        normalizer = DiscountedRewardStdNormalizer(
            num_envs=2,
            gamma=0.0,
            eps=1.0e-8,
            use_ema=True,
            ema_alpha=0.5,
        )

        normalized = normalizer(torch.tensor([2.0, 6.0]), torch.tensor([False, False]))

        self.assertTrue(torch.allclose(normalized, torch.tensor([1.0, 3.0]), atol=1.0e-6))
        self.assertAlmostEqual(float(normalizer.std.item()), 2.0, places=6)

    def test_whole_history_normalizer_uses_all_discounted_returns(self) -> None:
        normalizer = DiscountedRewardStdNormalizer(
            num_envs=2,
            gamma=0.0,
            eps=1.0e-8,
            use_ema=False,
        )

        normalizer(torch.tensor([2.0, 6.0]), torch.tensor([False, False]))
        normalized = normalizer(torch.tensor([4.0, 8.0]), torch.tensor([False, False]))

        all_returns = torch.tensor([2.0, 6.0, 4.0, 8.0])
        expected_std = all_returns.std(unbiased=False)
        self.assertTrue(torch.allclose(normalized, torch.tensor([4.0, 8.0]) / expected_std, atol=1.0e-6))

    def test_done_resets_only_finished_discounted_returns_after_update(self) -> None:
        normalizer = DiscountedRewardStdNormalizer(
            num_envs=2,
            gamma=0.5,
            eps=1.0e-8,
            use_ema=False,
        )

        normalizer(torch.tensor([2.0, 6.0]), torch.tensor([False, True]))

        self.assertTrue(torch.allclose(normalizer.discounted_returns, torch.tensor([[2.0], [0.0]])))
        self.assertAlmostEqual(float(normalizer.std.item()), 2.0, places=6)

    def test_eval_mode_freezes_statistics(self) -> None:
        normalizer = DiscountedRewardStdNormalizer(
            num_envs=2,
            gamma=0.0,
            eps=1.0e-8,
            use_ema=False,
        )
        normalizer(torch.tensor([2.0, 6.0]), torch.tensor([False, False]))
        count_before = int(normalizer.count.item())
        returns_before = normalizer.discounted_returns.clone()
        normalizer.eval()

        normalized = normalizer(torch.tensor([10.0, 14.0]), torch.tensor([True, True]))

        self.assertTrue(torch.allclose(normalized, torch.tensor([5.0, 7.0]), atol=1.0e-6))
        self.assertEqual(int(normalizer.count.item()), count_before)
        self.assertTrue(torch.allclose(normalizer.discounted_returns, returns_before))

    def test_reward_normalizer_metrics_are_numeric(self) -> None:
        normalizer = DiscountedRewardStdNormalizer(
            num_envs=2,
            gamma=0.0,
            eps=1.0e-8,
            use_ema=True,
            ema_alpha=0.5,
        )

        normalizer(torch.tensor([2.0, 6.0]), torch.tensor([False, False]))
        metrics = normalizer.metrics()

        expected_keys = [
            "std",
            "var",
            "mean_discounted_return",
            "discounted_return_mean",
            "discounted_return_std",
            "discounted_return_abs_max",
            "count",
            "use_ema",
            "ema_alpha",
            "gamma",
            "raw_reward_batch_mean",
            "normalized_reward_batch_mean",
            "normalized_reward_batch_std",
        ]
        for key in expected_keys:
            self.assertIn(key, metrics)
            self.assertIsInstance(metrics[key], float)
        self.assertAlmostEqual(metrics["std"], 2.0, places=6)
        self.assertAlmostEqual(metrics["raw_reward_batch_mean"], 4.0, places=6)
        self.assertAlmostEqual(metrics["normalized_reward_batch_mean"], 2.0, places=6)
        self.assertAlmostEqual(metrics["normalized_reward_batch_std"], 1.0, places=6)

    def make_ppo_reward_alg(self, normalize_rewards: bool) -> PPO:
        observations = obs_batch([0.0, 0.0])
        storage = RolloutStorage("rl", 2, 1, observations, [1])
        return PPO(
            ValueOnlyPolicy(),
            storage,
            gamma=0.0,
            lam=0.95,
            learning_rate=1.0e-3,
            normalize_rewards=normalize_rewards,
            reward_norm_use_ema=False,
            reward_norm_gamma=0.0,
            reward_norm_eps=1.0e-8,
            rnd_cfg=None,
            symmetry_cfg=None,
        )

    def make_reppo_reward_alg(self, normalize_rewards: bool) -> REPPO:
        observations = obs_batch([0.0, 0.0])
        storage = RolloutStorage("rl", 2, 1, observations, [1])
        return REPPO(
            SoftValuePolicy(),
            storage,
            gamma=0.0,
            lam=0.95,
            learning_rate=1.0e-3,
            critic_loss_type="mse",
            normalize_rewards=normalize_rewards,
            reward_norm_use_ema=False,
            reward_norm_gamma=0.0,
            reward_norm_eps=1.0e-8,
            rnd_cfg=None,
            symmetry_cfg=None,
        )

    def test_hl_gauss_rejects_reward_normalization(self) -> None:
        observations = obs_batch([0.0, 0.0])
        storage = RolloutStorage("rl", 2, 1, observations, [1])

        with self.assertRaisesRegex(
            ValueError,
            "HL-Gauss critic loss cannot be combined",
        ):
            REPPO(
                SoftValuePolicy(),
                storage,
                critic_loss_type="hl_gauss",
                normalize_rewards=True,
                rnd_cfg=None,
                symmetry_cfg=None,
            )

    def test_ppo_stores_normalized_rewards_when_enabled(self) -> None:
        alg = self.make_ppo_reward_alg(normalize_rewards=True)
        observations = obs_batch([0.0, 0.0])
        alg.act(observations)
        alg.process_env_step(
            observations,
            torch.tensor([2.0, 6.0]),
            torch.tensor([False, False]),
            {"time_outs": torch.tensor([False, False])},
        )

        self.assertTrue(torch.allclose(alg.storage.rewards[0, :, 0], torch.tensor([1.0, 3.0]), atol=1.0e-6))

    def test_reppo_stores_normalized_rewards_before_soft_targets(self) -> None:
        alg = self.make_reppo_reward_alg(normalize_rewards=True)
        observations = obs_batch([0.0, 0.0])
        alg.act(observations)
        alg.process_env_step(
            observations,
            torch.tensor([2.0, 6.0]),
            torch.tensor([False, False]),
            {"time_outs": torch.tensor([False, False])},
        )

        expected = torch.tensor([1.0, 3.0])
        self.assertTrue(torch.allclose(alg.storage.rewards[0, :, 0], expected, atol=1.0e-6))
        self.assertTrue(torch.allclose(alg.storage.soft_rewards[0, :, 0], expected, atol=1.0e-6))

    def test_disabled_reward_normalization_preserves_raw_rewards(self) -> None:
        alg = self.make_ppo_reward_alg(normalize_rewards=False)
        observations = obs_batch([0.0, 0.0])
        alg.act(observations)
        alg.process_env_step(
            observations,
            torch.tensor([2.0, 6.0]),
            torch.tensor([False, False]),
            {"time_outs": torch.tensor([False, False])},
        )

        self.assertTrue(torch.allclose(alg.storage.rewards[0, :, 0], torch.tensor([2.0, 6.0])))
        self.assertEqual(alg.reward_normalizer_metrics(), {})

    def test_reppo_disabled_reward_normalization_returns_no_metrics(self) -> None:
        alg = self.make_reppo_reward_alg(normalize_rewards=False)

        self.assertEqual(alg.reward_normalizer_metrics(), {})

    def test_ppo_and_reppo_return_reward_normalizer_metrics_when_enabled(self) -> None:
        ppo = self.make_ppo_reward_alg(normalize_rewards=True)
        reppo = self.make_reppo_reward_alg(normalize_rewards=True)

        ppo._normalize_rewards(torch.tensor([2.0, 6.0]), torch.tensor([False, False]))
        reppo._normalize_rewards(torch.tensor([2.0, 6.0]), torch.tensor([False, False]))

        for alg in (ppo, reppo):
            metrics = alg.reward_normalizer_metrics()
            self.assertIn("std", metrics)
            self.assertIn("normalized_reward_batch_mean", metrics)
            self.assertAlmostEqual(metrics["std"], 2.0, places=6)

    def test_reward_normalizer_state_dict_round_trip(self) -> None:
        source = self.make_ppo_reward_alg(normalize_rewards=True)
        target = self.make_ppo_reward_alg(normalize_rewards=True)

        source._normalize_rewards(torch.tensor([2.0, 6.0]), torch.tensor([False, True]))
        target.load_reward_normalizer_state_dict(source.reward_normalizer_state_dict())

        self.assertTrue(torch.allclose(source.reward_normalizer.std, target.reward_normalizer.std))
        self.assertTrue(
            torch.allclose(source.reward_normalizer.discounted_returns, target.reward_normalizer.discounted_returns)
        )

    def test_reward_normalizer_checkpoint_allows_different_num_envs(self) -> None:
        source = DiscountedRewardStdNormalizer(num_envs=2)
        target = DiscountedRewardStdNormalizer(num_envs=4)
        source(torch.tensor([2.0, 6.0]), torch.tensor([False, False]))

        target.load_checkpoint_state_dict(source.state_dict())

        self.assertTrue(torch.allclose(source.std, target.std))
        self.assertEqual(target.discounted_returns.shape, (4, 1))
        self.assertTrue(torch.count_nonzero(target.discounted_returns) == 0)


class LoggerRewardNormalizationTest(unittest.TestCase):
    def make_logger(self) -> tuple[Logger, RecordingWriter]:
        writer = RecordingWriter()
        logger = Logger.__new__(Logger)
        logger.log_dir = "logs"
        logger.disable_logs = False
        logger.cfg = {"num_steps_per_env": 1, "algorithm": {"rnd_cfg": None}}
        logger.num_envs = 1
        logger.gpu_world_size = 1
        logger.device = "cpu"
        logger.tot_timesteps = 0
        logger.tot_time = 0.0
        logger.ep_extras = []
        logger.rewbuffer = deque([10.0], maxlen=100)
        logger.lenbuffer = deque([5.0], maxlen=100)
        logger.writer = writer
        logger.logger_type = "wandb"
        return logger, writer

    def test_logger_writes_reward_norm_metrics_and_keeps_raw_reward_curve(self) -> None:
        logger, writer = self.make_logger()

        logger.log(
            it=3,
            start_it=0,
            total_it=4,
            collect_time=1.0,
            learn_time=1.0,
            loss_dict={"value": 1.0},
            learning_rate=1.0e-3,
            action_std=torch.ones(1),
            rnd_weight=None,
            reward_norm_metrics={"std": 2.0, "normalized_reward_batch_mean": 3.0},
            print_minimal=True,
        )

        self.assertEqual(writer.scalars["Train/mean_reward"], (10.0, 3))
        self.assertEqual(writer.scalars["RewardNorm/std"], (2.0, 3))
        self.assertEqual(writer.scalars["RewardNorm/normalized_reward_batch_mean"], (3.0, 3))

    def test_logger_writes_cumulative_environment_step_axis(self) -> None:
        logger, writer = self.make_logger()

        logger.log(
            it=3,
            start_it=0,
            total_it=4,
            collect_time=1.0,
            learn_time=1.0,
            loss_dict={"value": 1.0},
            learning_rate=1.0e-3,
            action_std=torch.ones(1),
            rnd_weight=None,
            environment_steps=12_345,
            max_environment_steps=20_000,
            print_minimal=True,
        )

        self.assertEqual(
            writer.scalars["Train/environment_steps"],
            (12_345, 3),
        )
        self.assertEqual(writer.scalars["Train/iteration"], (3, 3))
        self.assertEqual(
            writer.scalars["Train/environment_steps_remaining"],
            (7_655, 3),
        )
        self.assertEqual(
            writer.scalars["Train/progress_fraction"],
            (12_345 / 20_000, 3),
        )

    def test_logger_writes_rollout_and_inner_training_times(self) -> None:
        logger, writer = self.make_logger()

        logger.log(
            it=3,
            start_it=0,
            total_it=4,
            collect_time=1.25,
            learn_time=3.5,
            inner_training_time=2.75,
            loss_dict={"value": 1.0},
            learning_rate=1.0e-3,
            action_std=torch.ones(1),
            rnd_weight=None,
            print_minimal=True,
        )

        self.assertEqual(writer.scalars["Perf/rollout_time_seconds"], (1.25, 3))
        self.assertEqual(
            writer.scalars["Perf/inner_training_time_seconds"],
            (2.75, 3),
        )
        self.assertEqual(writer.scalars["Perf/iteration_time_seconds"], (4.75, 3))

    def test_logger_routes_path_metrics_without_loss_prefix(self) -> None:
        logger, writer = self.make_logger()

        logger.log(
            it=3,
            start_it=0,
            total_it=4,
            collect_time=1.0,
            learn_time=1.0,
            loss_dict={"value": 1.0, "Entropy/policy": 2.0, "Lagrange/temperature": 3.0},
            learning_rate=1.0e-3,
            action_std=torch.ones(1),
            rnd_weight=None,
            print_minimal=True,
        )

        self.assertEqual(writer.scalars["Loss/value"], (1.0, 3))
        self.assertEqual(writer.scalars["Entropy/policy"], (2.0, 3))
        self.assertEqual(writer.scalars["Lagrange/temperature"], (3.0, 3))
        self.assertNotIn("Loss/Entropy/policy", writer.scalars)
        self.assertEqual(Logger._loss_metric_console_label("Entropy/policy"), "Entropy/policy")
        self.assertEqual(Logger._loss_metric_console_label("value"), "Mean value loss")

    def test_skipped_wandb_emit_updates_accounting_without_writer_or_console_output(self) -> None:
        logger, writer = self.make_logger()
        logger.ep_extras.append({"reward": torch.tensor([2.0])})

        with patch("builtins.print") as print_mock:
            logger.log(
                it=1,
                start_it=0,
                total_it=4,
                collect_time=1.0,
                learn_time=2.0,
                loss_dict={"value": 1.0},
                learning_rate=1.0e-3,
                action_std=torch.ones(1),
                rnd_weight=None,
                emit=False,
            )

        self.assertEqual(logger.tot_timesteps, 1)
        self.assertEqual(logger.tot_time, 3.0)
        self.assertEqual(writer.calls, [])
        print_mock.assert_not_called()
        self.assertEqual(len(logger.ep_extras), 1)

    def test_emitted_wandb_log_flushes_accumulated_episode_extras(self) -> None:
        logger, writer = self.make_logger()
        logger.ep_extras.append({"reward": torch.tensor([2.0])})

        logger.log(
            it=2,
            start_it=0,
            total_it=4,
            collect_time=1.0,
            learn_time=1.0,
            loss_dict={"value": 1.0},
            learning_rate=1.0e-3,
            action_std=torch.ones(1),
            rnd_weight=None,
            print_minimal=True,
        )

        self.assertEqual(writer.scalars["Episode/reward"], (2.0, 2))
        self.assertEqual(writer.scalars["Train/iteration"], (2, 2))
        self.assertEqual(logger.ep_extras, [])

    def test_percent_log_interval_applies_only_to_wandb_loggers(self) -> None:
        logger, _ = self.make_logger()

        self.assertTrue(logger.uses_percent_log_interval())
        logger.logger_type = "tensorboard"
        self.assertFalse(logger.uses_percent_log_interval())
        logger.logger_type = "neptune"
        self.assertFalse(logger.uses_percent_log_interval())
        logger.writer = None
        logger.logger_type = "wandb"
        self.assertFalse(logger.uses_percent_log_interval())
