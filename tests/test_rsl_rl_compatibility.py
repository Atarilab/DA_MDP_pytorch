"""Exercise the boundary between the v5 core and existing DA-MDP configs."""

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx.reference import ReferenceEvaluator

from examples.training_utils import load_train_cfg
from rsl_rl.algorithms import LegacyPPO
from rsl_rl.env import TurningDoubleWellVecEnv
from rsl_rl.runners import DistillationRunner, OnPolicyRunner, UpstreamDistillationRunner
from rsl_rl.storage import LegacyRolloutStorage
from upstream.runners.test_on_policy_runner import DummyEnv, _make_train_cfg


@pytest.mark.parametrize("name", ["ppo", "da_ppo", "da_reppo", "da_wpo"])
def test_existing_configs_keep_their_runner_and_checkpoint_contract(tmp_path, name):
    config_path = Path(__file__).resolve().parents[1] / f"config/checks/{name}_turning_double_well.yaml"
    cfg = load_train_cfg(config_path)
    cfg.update(num_steps_per_env=2, init_at_random_ep_len=False)
    cfg["env"]["num_envs"] = 2
    cfg["algorithm"].update(num_learning_epochs=1, num_mini_batches=1)
    cfg["policy"].update(actor_hidden_dims=[16], critic_hidden_dims=[16])
    if name != "ppo":
        cfg["policy"]["diffusion_steps"] = 2
    env = TurningDoubleWellVecEnv(cfg["env"], device="cpu", seed=17)
    runner = OnPolicyRunner(env, cfg, log_dir=None)
    assert type(runner) is OnPolicyRunner
    if name == "ppo":
        assert isinstance(runner.alg, LegacyPPO)
        assert isinstance(runner.alg.storage, LegacyRolloutStorage)
    summary = runner.learn(1)
    assert summary.completed_iterations == 1
    assert summary.environment_steps == 4
    path = tmp_path / "model.pt"
    runner.save(str(path))
    saved = torch.load(path, weights_only=False)
    assert "model_state_dict" in saved
    assert "optimizer_state_dict" in saved


@pytest.mark.parametrize("runner_class", [OnPolicyRunner, DistillationRunner])
@pytest.mark.parametrize("model_key", ["actor", "critic", "student", "teacher"])
def test_mixed_configuration_is_rejected_before_constructing_models(runner_class, model_key):
    cfg = {"policy": {}, model_key: {}}
    with pytest.raises(ValueError, match="either"):
        runner_class(None, cfg)


def test_v5_distillation_dispatch_keeps_teacher_load_guard():
    cfg = {
        "num_steps_per_env": 2,
        "save_interval": 100,
        "obs_groups": {"student": ["policy"], "teacher": ["policy"]},
        "student": {"class_name": "MLPModel", "hidden_dims": [16]},
        "teacher": {"class_name": "MLPModel", "hidden_dims": [16]},
        "algorithm": {"class_name": "Distillation", "gradient_length": 2},
    }
    runner = DistillationRunner(DummyEnv(), cfg)
    assert isinstance(runner, UpstreamDistillationRunner)
    with pytest.raises(ValueError, match="Teacher model parameters not loaded"):
        runner.learn(1)


@pytest.mark.filterwarnings("ignore:.*legacy TorchScript.*:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:.*will be removed.*:DeprecationWarning")
@pytest.mark.filterwarnings("ignore::torch.jit.TracerWarning")
@pytest.mark.filterwarnings("ignore::UserWarning:torch.onnx")
@pytest.mark.parametrize("model_type", ["mlp", "cnn", "gru", "lstm"])
def test_v5_runner_exports_valid_onnx_with_matching_outputs(tmp_path, model_type):
    recurrent = model_type in {"gru", "lstm"}
    cfg = _make_train_cfg("rnn" if recurrent else model_type)
    if recurrent:
        cfg["actor"]["rnn_type"] = model_type
        cfg["critic"]["rnn_type"] = model_type
    runner = OnPolicyRunner(DummyEnv(include_image=model_type == "cnn"), cfg)
    runner.export_policy_to_onnx(str(tmp_path))
    exported = onnx.load(tmp_path / "policy.onnx")
    onnx.checker.check_model(exported)
    reference = ReferenceEvaluator(exported)
    model = runner.alg.get_policy().as_onnx().eval()
    inputs = tuple(torch.randn_like(value) for value in model.get_dummy_inputs())
    with torch.no_grad():
        expected = model(*inputs)
    if isinstance(expected, torch.Tensor):
        expected = (expected,)
    expected = tuple(value for value in expected if value is not None)
    assert [value.name for value in exported.graph.output] == model.output_names
    # ONNX 1.20's reference LSTM implements Y and Y_h but not Y_c. Validate
    # its cell output structurally above and compare actions/hidden state.
    compared = [(name, value) for name, value in zip(model.output_names, expected) if name != "c_out"]
    expected = tuple(value for _, value in compared)
    actual = reference.run(
        [name for name, _ in compared], dict(zip(model.input_names, (value.numpy() for value in inputs)))
    )
    assert len(actual) == len(expected)
    for result, tensor in zip(actual, expected):
        np.testing.assert_allclose(result, tensor.numpy(), rtol=1e-4, atol=1e-5)
