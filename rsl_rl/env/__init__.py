# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Submodule defining the environment definitions."""

from .action_chunking import ActionChunkingVecEnv, resolve_action_chunk_size
from .episodic_latent import EpisodicLatentQueryState, EpisodicLatentVecEnv
from .turning_double_well import (
    TurningDoubleWellVecEnv,
    make_turning_double_well_env,
    turning_double_well_reward,
)
from .turning_double_well_evaluation import (
    evaluate_extended_multimodal_policy,
    evaluate_multimodal_policy,
    evaluate_paper_compatible_policy,
)
from .vec_env import RewardBounds, TransitionQueryResult, VecEnv

__all__ = [
    "ActionChunkingVecEnv",
    "EpisodicLatentQueryState",
    "EpisodicLatentVecEnv",
    "RewardBounds",
    "TransitionQueryResult",
    "TurningDoubleWellVecEnv",
    "VecEnv",
    "evaluate_extended_multimodal_policy",
    "evaluate_multimodal_policy",
    "evaluate_paper_compatible_policy",
    "make_turning_double_well_env",
    "resolve_action_chunk_size",
    "turning_double_well_reward",
]
