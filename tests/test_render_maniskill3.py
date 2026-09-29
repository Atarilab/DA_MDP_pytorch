from __future__ import annotations

import numpy as np
import torch

from examples.render_maniskill3 import (
    _frame_after_step,
    _frames_after_step,
    _overlay_trajectories,
    _tile_frames,
    _tile_trajectories,
    parse_args,
)


def _frame(value: int) -> np.ndarray:
    return np.full((2, 3, 3), value, dtype=np.uint8)


def test_tile_frames_uses_row_major_sample_order() -> None:
    mosaic = _tile_frames([_frame(1), _frame(2), _frame(3)], columns=2)

    assert mosaic.shape == (4, 6, 3)
    assert np.all(mosaic[:2, :3] == 1)
    assert np.all(mosaic[:2, 3:] == 2)
    assert np.all(mosaic[2:, :3] == 3)
    assert np.all(mosaic[2:, 3:] == 0)


def test_tile_trajectories_holds_the_last_frame_after_termination() -> None:
    frames = _tile_trajectories(
        [[_frame(1), _frame(2)], [_frame(3)]],
        columns=2,
    )

    assert len(frames) == 2
    assert np.all(frames[1][:, :3] == 2)
    assert np.all(frames[1][:, 3:] == 3)


def test_overlay_trajectories_alpha_averages_synchronized_samples() -> None:
    overlaid = _overlay_trajectories(
        [[np.zeros((2, 2, 3), dtype=np.uint8)], [np.full((2, 2, 3), 100, dtype=np.uint8)]]
    )

    assert len(overlaid) == 1
    np.testing.assert_array_equal(overlaid[0], np.full((2, 2, 3), 50, dtype=np.uint8))


def test_frame_after_step_prefers_pre_reset_terminal_render() -> None:
    class _ResetSceneEnv:
        def render(self) -> np.ndarray:
            return _frame(99)

    frame, held_terminal_frame = _frame_after_step(
        _ResetSceneEnv(),
        torch.tensor([True]),
        {"terminal_render": _frame(7)},
    )

    assert held_terminal_frame
    np.testing.assert_array_equal(frame, _frame(7))


def test_frames_after_step_preserves_every_active_chunk_substep() -> None:
    class _ChunkEnv:
        def render(self) -> np.ndarray:
            return _frame(99)

    frames, held_terminal_frame = _frames_after_step(
        _ChunkEnv(),
        torch.tensor([True]),
        {
            "action_chunk_renders": [_frame(1), _frame(2), _frame(3), _frame(4)],
            "action_chunk_active": torch.tensor(
                [[True], [True], [True], [False]]
            ),
            "terminal_render": _frame(3),
        },
    )

    assert held_terminal_frame
    assert len(frames) == 3
    assert [int(frame[0, 0, 0]) for frame in frames] == [1, 2, 3]


def test_multimodal_render_cli_keeps_environment_and_policy_seeds_separate() -> None:
    args = parse_args(
        [
            "--config",
            "config.yaml",
            "--checkpoint",
            "model.pt",
            "--output",
            "samples.mp4",
            "--seed",
            "10000",
            "--policy-seed",
            "20000",
            "--num-samples",
            "8",
            "--grid-columns",
            "4",
            "--episode-length",
            "150",
            "--test-block-yaw-degrees",
            "90",
        ]
    )

    assert args.seed == 10_000
    assert args.policy_seed == 20_000
    assert args.num_samples == 8
    assert args.grid_columns == 4
    assert args.episode_length == 150
    assert np.isclose(args.test_block_yaw_degrees, 90.0)
    assert args.eval_sampling == "gaussian_mean"
    assert args.use_prior_mean is False
