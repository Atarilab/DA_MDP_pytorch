from __future__ import annotations

import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from rsl_rl.utils.checkpoint_state import capture_rng_state, copy_state, restore_rng_state
from test_diffusion_algorithms import _make_small_da_reppo_runner
from examples.training_utils import load_train_cfg
from rsl_rl.runners import OnPolicyRunner


def assert_tree_equal(a, b):
    if torch.is_tensor(a):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_tree_equal(x, y)
    else:
        assert a == b


def _runner(kind="reppo"):
    runner = _make_small_da_reppo_runner()
    env = runner.env
    if kind != "reppo":
        config = Path(__file__).resolve().parents[1] / (
            "config/maniskill/stackcube/da_ppo.yaml" if kind == "ppo" else
            "config/maniskill/stackcube/da_wpo.yaml"
        )
        cfg = deepcopy(load_train_cfg(config))
        cfg.update(num_steps_per_env=2, max_iterations=1, save_interval=100, logger="tensorboard")
        cfg["env"] = env.cfg
        cfg["obs_groups"] = {"policy": ["policy"], "critic": ["policy"]}
        cfg["policy"].update(actor_hidden_dims=[32, 32], critic_hidden_dims=[32, 32], diffusion_steps=2, stackcube_permutation_invariant=False)
        cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1, gamma=.8)
        runner = OnPolicyRunner(env=env, train_cfg=cfg, log_dir=None, device="cpu")
    # The toy environment has tensors and its own generator; snapshot both.
    def capture():
        return {name: value.get_state().clone() if isinstance(value, torch.Generator) else copy_state(value)
                for name, value in vars(env).items() if isinstance(value, (torch.Tensor, torch.Generator))}
    def restore(state):
        for name, value in state.items():
            if isinstance(getattr(env, name), torch.Generator):
                getattr(env, name).set_state(value)
            else:
                getattr(env, name).copy_(value)
    env.training_state_dict = capture
    env.load_training_state_dict = restore
    return runner


def test_rng_roundtrip():
    state = capture_rng_state()
    expected = (random.random(), np.random.randn(5), torch.rand(5))
    restore_rng_state(state)
    assert_tree_equal(expected, (random.random(), np.random.randn(5), torch.rand(5)))


def test_checkpoint_is_owned_atomic_and_does_not_advance_rng(tmp_path):
    runner = _runner()
    runner.learn(1)
    before = capture_rng_state()
    runner.save(str(tmp_path / "model.pt"))
    assert_tree_equal(before, capture_rng_state())
    assert not list(tmp_path.glob("*.tmp"))
    saved = torch.load(tmp_path / "model.pt", weights_only=False)
    assert saved["training_runtime_state"]["algorithm"]["prior_cache"] is not None


@pytest.mark.parametrize("kind", ["reppo", "ppo", "wpo"])
def test_resume_matches_uninterrupted_optimizer_update_exactly(tmp_path, kind):
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    original = _runner(kind)
    original.learn(1)
    original.logger.cur_reward_sum[:] = 3.5
    original.logger.rewbuffer.extend([1., 2.])
    original.logger.lenbuffer.extend([5., 6.])
    checkpoint = tmp_path / "runtime.pt"
    original.save(str(checkpoint))
    original.current_learning_iteration += 1
    original.learn(1)
    expected_model = copy_state(original.alg.policy.state_dict())
    expected_optimizer = copy_state(original.alg.optimizer.state_dict())
    expected_env = original.env.training_state_dict()
    expected_rng = capture_rng_state()
    expected_prior = copy_state(original.alg._prior_cache)
    resumed = _runner(kind)
    resumed.load(str(checkpoint), restore_training_state=True)
    resumed.current_learning_iteration += 1
    # Saving the pre-learn checkpoint must retain pending state, and outside
    # randomness between load and learn must not perturb the continuation.
    resumed.save(str(tmp_path / "initial.pt"))
    torch.rand(113)
    resumed._randomize_initial_episode_lengths = lambda: pytest.fail("Restored clocks were randomized")
    resumed.learn(1)
    assert_tree_equal(expected_model, resumed.alg.policy.state_dict())
    assert_tree_equal(expected_optimizer, resumed.alg.optimizer.state_dict())
    assert_tree_equal(expected_env, resumed.env.training_state_dict())
    assert_tree_equal(expected_rng, capture_rng_state())
    assert_tree_equal(expected_prior, resumed.alg._prior_cache)
    assert list(resumed.logger.rewbuffer) == list(original.logger.rewbuffer)
    torch.testing.assert_close(resumed.logger.cur_reward_sum, original.logger.cur_reward_sum, rtol=0, atol=0)


def test_inference_does_not_restore_training_environment(tmp_path):
    original = _runner()
    original.learn(1)
    original.save(str(tmp_path / "runtime.pt"))
    resumed = _runner()
    expected = resumed.env.training_state_dict()
    resumed.load(str(tmp_path / "runtime.pt"), load_optimizer=False)
    assert resumed._pending_training_runtime is None
    assert_tree_equal(expected, resumed.env.training_state_dict())


def test_legacy_resume_warns(tmp_path):
    runner = _runner()
    runner.save(str(tmp_path / "initial.pt"))
    with pytest.warns(RuntimeWarning, match="resets episodes once"):
        runner.load(str(tmp_path / "initial.pt"), restore_training_state=True)


def test_failed_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    runner = _runner()
    path = tmp_path / "model.pt"
    runner.save(str(path))
    original = path.read_bytes()
    def fail_save(data, stream):
        stream.write(b"partial checkpoint")
        raise OSError("simulated interrupted write")
    monkeypatch.setattr(torch, "save", fail_save)
    with pytest.raises(OSError, match="interrupted"):
        runner.save(str(path))
    assert path.read_bytes() == original
    assert not list(tmp_path.glob("*.tmp"))
