from __future__ import annotations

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
    _yaw_from_quaternion,
)


def test_behavior_entropy_matches_binary_base_two_definition() -> None:
    assert math.isclose(_behavior_entropy([100, 100], 200), 1.0)
    assert math.isclose(_behavior_entropy([200, 0], 200), 0.0)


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
