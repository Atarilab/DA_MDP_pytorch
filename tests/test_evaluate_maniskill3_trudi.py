from __future__ import annotations

import json
import math
import torch
from tensordict import TensorDict
from types import SimpleNamespace

from examples.evaluate_maniskill3_trudi import (
    _adapt_observations,
    _behavior_entropy,
    _mode_summary,
    _reshape_action_chunks,
    _symmetrize_stack_nearest_ties,
    _stack_height_modes,
    _stackcube_behavior_metrics,
    _stackcube_successful_behavior_report,
    _yaw_from_quaternion,
    TASK_SPECS,
    parse_args,
)


def test_behavior_entropy_matches_binary_base_two_definition() -> None:
    assert math.isclose(_behavior_entropy([100, 100], 200), 1.0)
    assert math.isclose(_behavior_entropy([200, 0], 200), 0.0)


def test_public_report_uses_only_strict_success_modes() -> None:
    result = {
        "task_id": "StackCubeSymmetricTest-v1", "num_rollouts": 100,
        "success_once_rate": .1, "final_success_rate": 0.,
        "behavior_metrics": {
            "legacy_first_success": {"counts": {"blue": 5, "red": 5}},
            "legacy_strict_final_success": {"counts": {"blue": 0, "red": 0}},
            "trudi_assumed_height_1cm": {"counts": {"blue": 50, "red": 50}},
        },
    }
    report = _stackcube_successful_behavior_report(result)
    assert set(report) == {"first_strict_success", "strict_final_success"}
    first = report["first_strict_success"]
    assert first["conditional_successful_mode_entropy_bits"] == 1.
    assert first["success_weighted_mode_entropy_bits"] == .1
    assert first["strict_task_success_rate"] == .1
    final = report["strict_final_success"]
    assert final["conditional_successful_mode_entropy_bits"] is None
    assert final["success_weighted_mode_entropy_bits"] == 0.


def test_pusht_public_report_is_unchanged(monkeypatch, capsys) -> None:
    from examples import evaluate_maniskill3_trudi as evaluator

    result = {
        "task_id": "PushTSymmetricTest-v1", "num_rollouts": 100,
        "checkpoint": "test.pt", "horizon": 200,
        "raw_full_horizon_return": {}, "success_once_rate": .1,
        "final_success_rate": .1, "first_success_step": {},
        "observation_adaptation": None, "behavior_metrics": {"legacy": "preserved"},
        "modes": {"counts": {"cw": 50, "ccw": 50},
                  "successful_counts": {"cw": 10, "ccw": 0}},
    }
    monkeypatch.setattr(evaluator, "parse_args", lambda argv: None)
    monkeypatch.setattr(evaluator, "evaluate", lambda args: result)
    evaluator.main([])
    summary = json.loads(capsys.readouterr().out)
    assert summary == result


def test_mode_summary_reports_literal_and_success_conditioned_entropy() -> None:
    mode_zero = torch.tensor([True, True, False, False])
    mode_one = torch.tensor([False, False, True, False])
    successes = torch.tensor([True, False, True, False])
    successful_mode_zero = torch.tensor([True, False, False, False])
    successful_mode_one = torch.tensor([False, False, True, False])

    summary = _mode_summary(
        mode_zero,
        mode_one,
        successes,
        successful_mode_zero,
        successful_mode_one,
        ("left", "right"),
    )

    assert summary["counts"] == {"left": 2, "right": 1}
    assert summary["unclassified_count"] == 1
    assert math.isclose(summary["success_conditioned_entropy"], 1.0)


def test_neutral_stack_goal_adaptation_appends_symmetric_features() -> None:
    observations = TensorDict(
        {
            "policy": torch.zeros(3, 4),
            "critic": torch.ones(3, 5),
        },
        batch_size=[3],
    )

    adapted, name = _adapt_observations(
        observations,
        {"policy": 6, "critic": 7},
        "neutral",
    )

    assert name == "append_stacking_goal_neutral"
    torch.testing.assert_close(adapted["policy"][:, -2:], torch.full((3, 2), 0.5))
    torch.testing.assert_close(adapted["critic"][:, -2:], torch.full((3, 2), 0.5))


def test_yaw_from_wxyz_quaternion() -> None:
    half_angle = torch.tensor(torch.pi / 4)
    quaternion = torch.tensor([[torch.cos(half_angle), 0.0, 0.0, torch.sin(half_angle)]])

    torch.testing.assert_close(_yaw_from_quaternion(quaternion), torch.tensor([torch.pi / 2]))


def test_chunked_policy_actions_preserve_physical_time_order() -> None:
    actions = torch.arange(2 * 3 * 4).reshape(2, 12)

    chunks = _reshape_action_chunks(
        actions,
        num_rollouts=2,
        action_chunk_size=3,
        environment_action_dim=4,
    )

    assert chunks.shape == (2, 3, 4)
    torch.testing.assert_close(chunks[0, 0], torch.tensor([0, 1, 2, 3]))
    torch.testing.assert_close(chunks[0, 2], torch.tensor([8, 9, 10, 11]))
    torch.testing.assert_close(chunks[1, 0], torch.tensor([12, 13, 14, 15]))


def test_stack_nearest_tie_is_replaced_by_symmetric_average() -> None:
    tcp = torch.zeros(2, 3)
    cube_a = torch.tensor([[0.0, -0.35, 0.0], [0.0, -0.35, 0.0]])
    cube_b = torch.tensor([[0.0, 0.35, 0.0], [0.0, 0.3499999, 0.0]])
    hard_nearest = torch.stack((cube_a[0], cube_b[1]))
    flattened = torch.cat((torch.full((2, 2), 7.0), hard_nearest, torch.ones(2, 1)), dim=-1)
    observations = TensorDict(
        {"policy": flattened.clone(), "critic": flattened.clone()},
        batch_size=[2],
    )
    task = SimpleNamespace(
        agent=SimpleNamespace(tcp=SimpleNamespace(pose=SimpleNamespace(p=tcp))),
        cubeA=SimpleNamespace(pose=SimpleNamespace(p=cube_a)),
        cubeB=SimpleNamespace(pose=SimpleNamespace(p=cube_b)),
    )

    adapted, slices, tie_count = _symmetrize_stack_nearest_ties(
        observations,
        task,
        None,
    )

    assert tie_count == 2
    assert slices == {"policy": slice(2, 5), "critic": slice(2, 5)}
    expected = (cube_a + cube_b) / 2
    torch.testing.assert_close(adapted["policy"][:, 2:5], expected)
    torch.testing.assert_close(adapted["critic"][:, 2:5], expected)


def test_balanced_stack_evaluation_uses_unmodified_training_observation() -> None:
    observations = TensorDict({"policy": torch.randn(2, 5), "critic": torch.randn(2, 5)}, batch_size=[2])
    adapted, slices, count = _symmetrize_stack_nearest_ties(
        observations, SimpleNamespace(stack_observation_mode="balanced"), None,
    )
    assert adapted is observations
    assert slices == {}
    assert count == 0


def test_legacy_tie_correction_uses_named_schema_not_duplicate_cube_vector():
    a = torch.tensor([[0., -.35, 0.]])
    b = -a
    original = torch.cat((a, b, a), dim=1)
    obs = TensorDict({"policy": original.clone(), "critic": original.clone()}, batch_size=[1])
    task = SimpleNamespace(
        stack_observation_mode="legacy",
        agent=SimpleNamespace(tcp=SimpleNamespace(pose=SimpleNamespace(p=torch.zeros_like(a)))),
        cubeA=SimpleNamespace(pose=SimpleNamespace(p=a)),
        cubeB=SimpleNamespace(pose=SimpleNamespace(p=b)),
        evaluate=lambda: {},
        _get_obs_state_dict=lambda info: {"extra": {
            "tcp_to_cubeA_pos": a, "tcp_to_cubeB_pos": b, "tcp_to_nearest_cube_pos": a,
        }},
    )
    result, slices, count = _symmetrize_stack_nearest_ties(obs, task, None)
    assert count == 1 and slices["policy"] == slice(6, 9)
    torch.testing.assert_close(result["policy"][:, :6], original[:, :6])
    torch.testing.assert_close(result["policy"][:, 6:], torch.zeros_like(a))


def test_height_classifier_uses_strict_relative_threshold_with_unclassified_ties():
    height = torch.tensor([.011, -.011, .01, -.01, 0., .06], dtype=torch.float64)
    blue, red = _stack_height_modes(height, .01)
    assert blue.tolist() == [True, False, False, False, False, True]
    assert red.tolist() == [False, True, False, False, False, False]


def test_named_protocols_preserve_height_strict_final_and_first_success_modes():
    # Final heights can label failed/held cubes; a previous success can disappear.
    height = torch.tensor([.03, -.06, 0., .06], dtype=torch.float64)
    first_blue = torch.tensor([False, False, True, True])
    first_red = torch.tensor([False, True, False, False])
    final_blue = torch.tensor([False, False, False, True])
    final_red = torch.tensor([False, True, False, False])
    metrics = _stackcube_behavior_metrics(height, final_blue, final_red,
                                          first_blue | first_red, first_blue, first_red)
    expected = {
        "trudi_assumed_height_1cm": (2, 1),
        "legacy_paper_height_4cm": (1, 1),
        "legacy_strict_final_success": (1, 1),
        "legacy_first_success": (2, 1),
    }
    for key, counts in expected.items():
        assert list(metrics[key]["counts"].values()) == list(counts)
        assert metrics[key]["unclassified_count"] == 4 - sum(counts)
        assert metrics[key]["mode_score_all_N_bits"] == _behavior_entropy(list(counts), 4)
        assert metrics[key]["conditional_mode_entropy_bits"] == _behavior_entropy(list(counts), sum(counts))
    assert metrics["trudi_assumed_height_1cm"]["mode_score_all_N_bits"] != metrics["trudi_assumed_height_1cm"]["conditional_mode_entropy_bits"]


def test_literal_all_N_score_is_not_clipped_or_mislabeled_as_binary_entropy():
    height = torch.tensor([.02, -.02, .02, -.02, 0.])
    no_success = torch.zeros(5, dtype=torch.bool)
    metrics = _stackcube_behavior_metrics(height, no_success, no_success, no_success, no_success, no_success)
    actual = metrics["trudi_assumed_height_1cm"]
    assert actual["mode_score_all_N_bits"] > 1
    assert actual["conditional_mode_entropy_bits"] == 1
    assert actual["unclassified_count"] == 1
    assert metrics["legacy_strict_final_success"]["conditional_mode_entropy_bits"] is None
    assert "can exceed" in actual["all_N_definition"]


def test_evaluation_horizons_are_explicit_and_old_horizons_remain_selectable():
    assert TASK_SPECS["StackCubeSymmetricTest-v1"]["evaluation_horizon"] == 100
    assert TASK_SPECS["PushTSymmetricTest-v1"]["evaluation_horizon"] == 200
    args = parse_args(["--config", "cfg", "--checkpoint", "ckpt", "--output", "out",
                       "--task-id", "StackCubeSymmetricTest-v1", "--horizon", "50"])
    assert args.horizon == 50
