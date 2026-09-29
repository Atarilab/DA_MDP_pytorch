"""Label-invariant encoding of the versioned, balanced StackCube state.

The environment still emits all 85 original features. Each object token
contains its pose, TCP displacement, displacement/heading to the other cube,
stacking displacement, velocities and grasp flag. Every feature is retained;
only the arbitrary A/B slot order is removed by shared encoding and pooling.
"""

import torch
from collections.abc import Mapping
from torch import Tensor, nn

# ManiSkill's insertion-order flattening, with pd_joint_delta_pos on Panda.
# Validate this schema against the live environment, not just its total width.
BALANCED_STACKCUBE_FIELDS = (
    ("agent.qpos", 9),
    ("agent.qvel", 9),
    ("extra.tcp_pose", 7),
    ("extra.cubeA_pose", 7),
    ("extra.cubeB_pose", 7),
    ("extra.tcp_to_cubeA_pos", 3),
    ("extra.tcp_to_cubeB_pos", 3),
    ("extra.cubeA_to_cubeB_pos", 3),
    ("extra.cubeA_heading", 2),
    ("extra.cubeB_heading", 2),
    ("extra.cubeA_to_cubeB_heading", 2),
    ("extra.cubeB_to_cubeA_heading", 2),
    ("extra.cubeB_to_cubeA_pos", 3),
    ("extra.cubeA_to_stack_on_cubeB_pos", 3),
    ("extra.cubeB_to_stack_on_cubeA_pos", 3),
    ("extra.cube_pair_center", 3),
    ("extra.cube_pair_abs_delta", 3),
    ("extra.cubeA_linear_velocity", 3),
    ("extra.cubeA_angular_velocity", 3),
    ("extra.cubeB_linear_velocity", 3),
    ("extra.cubeB_angular_velocity", 3),
    ("extra.cubeA_grasped", 1),
    ("extra.cubeB_grasped", 1),
)
STACKCUBE_STATE_DIM = sum(width for _, width in BALANCED_STACKCUBE_FIELDS)


def _indices(*names: str) -> tuple[int, ...]:
    offsets = {}
    start = 0
    for name, width in BALANCED_STACKCUBE_FIELDS:
        offsets[name] = tuple(range(start, start + width))
        start += width
    return tuple(index for name in names for index in offsets[name])


ROBOT_INDICES = _indices("agent.qpos", "agent.qvel", "extra.tcp_pose")
PAIR_INDICES = _indices("extra.cube_pair_center", "extra.cube_pair_abs_delta")
OBJECT_INDICES = tuple(
    _indices(
        f"extra.cube{cube}_pose",
        f"extra.tcp_to_cube{cube}_pos",
        f"extra.cube{cube}_to_cube{other}_pos",
        f"extra.cube{cube}_heading",
        f"extra.cube{cube}_to_cube{other}_heading",
        f"extra.cube{cube}_to_stack_on_cube{other}_pos",
        f"extra.cube{cube}_linear_velocity",
        f"extra.cube{cube}_angular_velocity",
        f"extra.cube{cube}_grasped",
    )
    for cube, other in (("A", "B"), ("B", "A"))
)


def stackcube_swap_indices() -> tuple[int, ...]:
    """Complete label permutation, including both directional pair features."""
    indices = list(range(STACKCUBE_STATE_DIM))
    for a, b in zip(*OBJECT_INDICES, strict=True):
        indices[a], indices[b] = b, a
    return tuple(indices)


def validate_stackcube_state_schema(state: Mapping) -> None:
    """Fail closed if a simulator/controller update changes observation order."""
    fields = []

    def visit(node: Mapping, prefix: str = "") -> None:
        for key, value in node.items():
            name = f"{prefix}.{key}" if prefix else key
            if isinstance(value, Mapping):
                visit(value, name)
            else:
                if value.ndim != 2:
                    raise ValueError(f"Invariant StackCube requires batched vector features: {name}.")
                fields.append((name, value.shape[-1]))

    visit(state)
    if tuple(fields) != BALANCED_STACKCUBE_FIELDS:
        raise ValueError(
            "stackcube_permutation_invariant requires the balanced 85D Panda "
            f"pd_joint_delta_pos observation schema; observed {fields!r}."
        )


class StackCubeInvariantEncoder(nn.Module):
    """Shared 52->64->54 object MLP, mean pooling, invariant 85D output.

    Separate instances belong to actor/critic optimizers. Within each instance
    both cubes share weights. Raw ordered object features never bypass pooling.
    Keeping output width 85 leaves the existing actor/critic backbones unchanged.
    Normalization must share statistics across matching object-token entries.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("robot_indices", torch.tensor(ROBOT_INDICES), persistent=False)
        self.register_buffer("pair_indices", torch.tensor(PAIR_INDICES), persistent=False)
        self.register_buffer("object_indices", torch.tensor(OBJECT_INDICES).flatten(), persistent=False)
        self.object_encoder = nn.Sequential(
            nn.Linear(len(ROBOT_INDICES) + len(OBJECT_INDICES[0]), 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 54),
        )

    def forward(self, state: Tensor) -> Tensor:
        if state.shape[-1] != STACKCUBE_STATE_DIM:
            raise ValueError("Invariant StackCube encoder expects 85 balanced observation features.")
        robot = state.index_select(-1, self.robot_indices)
        pair = state.index_select(-1, self.pair_indices)
        objects = state.index_select(-1, self.object_indices).reshape(*state.shape[:-1], 2, 27)
        context = robot.unsqueeze(-2).expand(*robot.shape[:-1], 2, robot.shape[-1])
        embeddings = self.object_encoder(torch.cat((context, objects), dim=-1))
        return torch.cat((robot, pair, embeddings.mean(dim=-2)), dim=-1)
