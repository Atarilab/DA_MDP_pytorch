from __future__ import annotations

import torch
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples import evaluate as evaluation


@pytest.mark.parametrize(
    ("lengths", "num_episodes", "expected_quotas"),
    [([1, 3], 2, [1, 1]), ([3, 1], 2, [1, 1]), ([2, 2], 2, [1, 1]),
     ([1, 3], 5, [3, 2]), ([1, 2, 3, 4], 2, [1, 1, 0, 0])],
)
def test_evaluator_uses_fixed_episode_quotas_and_masks_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
    lengths: list[int],
    num_episodes: int,
    expected_quotas: list[int],
) -> None:
    num_envs = len(lengths)
    rewards = torch.arange(1, num_envs + 1, dtype=torch.float32)
    action_values = torch.arange(num_envs, dtype=torch.float32).clamp(max=1)
    inference_calls = []
    config = {"algorithm": {}, "env": {}}

    class Env:
        device = "cpu"
        max_episode_length = max(lengths)

        def __init__(self) -> None:
            self.num_envs = num_envs
            self.ages = torch.zeros(num_envs, dtype=torch.long)
            self.steps = 0

        def get_observations(self) -> torch.Tensor:
            return torch.zeros(num_envs, 1)

        def step(
            self, actions: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, dict[str, torch.Tensor]]]:
            self.steps += 1
            self.ages += 1
            dones = self.ages == torch.tensor(lengths)
            self.ages[dones] = 0
            return self.get_observations(), rewards, dones, {
                "episode": {"success_once": torch.ones(int(dones.sum()), dtype=torch.bool)}
            }

    class Runner:
        def __init__(self, env: Env, **kwargs: object) -> None:
            self.env = env
            self.alg = SimpleNamespace(policy=SimpleNamespace(sample_chain=True))

        def load(self, *args: object, **kwargs: object) -> None:
            pass

        def eval_mode(self) -> None:
            pass

        def get_inference_policy(self, **kwargs: object) -> Callable[..., torch.Tensor]:
            def policy(obs: torch.Tensor, **sampling: object) -> torch.Tensor:
                inference_calls.append(sampling)
                return action_values[:, None]
            return policy

    env = Env()
    monkeypatch.setattr(evaluation, "load_train_cfg", lambda path: config)
    monkeypatch.setattr(evaluation, "build_env", lambda **kwargs: (env, lambda: None, None))
    monkeypatch.setattr(evaluation, "OnPolicyRunner", Runner)
    monkeypatch.setattr(evaluation, "runtime_metadata", lambda *args: {})
    monkeypatch.setattr(evaluation, "seed_everything", lambda seed: None)
    args = SimpleNamespace(config=Path("unused.yaml"), checkpoint=Path("unused.pt"),
                           task_id=None, device="cpu", num_envs=num_envs,
                           num_episodes=num_episodes, seed=10000, policy_seed=20000,
                           mode="deterministic", eval_sampling="gaussian_mean", use_prior_mean=True)
    result = evaluation.evaluate(args)

    assert result["episode_accounting"] == "fixed_per_environment_quota"
    assert result["episode_targets_per_env"] == expected_quotas
    assert result["completed_episodes_per_env"] == expected_quotas
    assert Counter(result["episode_env_ids"]) == Counter({i: q for i, q in enumerate(expected_quotas) if q})
    for env_id, episode_index, length, episode_return in zip(
        result["episode_env_ids"], result["episode_indices"],
        result["episode_lengths"], result["episode_returns"], strict=True
    ):
        assert 1 <= episode_index <= expected_quotas[env_id]
        assert length == lengths[env_id]
        assert episode_return == pytest.approx(length * float(rewards[env_id]))
    total_steps = sum(q * length for q, length in zip(expected_quotas, lengths))
    saturated_steps = sum(q * length for i, (q, length) in enumerate(zip(expected_quotas, lengths)) if i > 0)
    assert result["action_saturation_fraction"] == pytest.approx(saturated_steps / total_steps)
    assert result["success_rate"] == pytest.approx(1.0)
    assert env.steps == max(q * length for q, length in zip(expected_quotas, lengths))
    assert config["env"]["full_reset"] is (num_episodes > num_envs)
    assert all(call == {"diffusion_sampler": "gaussian_mean", "use_prior_mean": True} for call in inference_calls)
