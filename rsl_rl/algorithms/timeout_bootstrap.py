from __future__ import annotations

import torch
from collections.abc import Mapping
from tensordict import TensorDict
from typing import Any

from rsl_rl.utils.performance import validate_tensor_values


def validate_time_outs(dones: torch.Tensor, time_outs: torch.Tensor) -> None:
    if validate_tensor_values() and torch.any(time_outs & ~dones):
        raise ValueError("extras['time_outs'] must be true only where dones is true.")


def bootstrap_boundary_mask(
    dones: torch.Tensor,
    extras: Mapping[str, Any],
) -> torch.Tensor:
    """Return reset boundaries whose terminal observations should bootstrap.

    ``time_outs`` remains the raw time-limit flag. ManiSkill can additionally
    expose ``success_bootstraps`` when a run intentionally follows RePPO's
    convention of treating a success reset as a truncation for learning.
    """
    time_outs = torch.as_tensor(
        extras["time_outs"],
        device=dones.device,
        dtype=torch.bool,
    ).view_as(dones)
    validate_time_outs(dones, time_outs)
    success_bootstraps = torch.as_tensor(
        extras.get("success_bootstraps", torch.zeros_like(dones)),
        device=dones.device,
        dtype=torch.bool,
    ).view_as(dones)
    if validate_tensor_values() and torch.any(success_bootstraps & ~dones):
        raise ValueError(
            "extras['success_bootstraps'] must be true only where dones is true."
        )
    return time_outs | success_bootstraps


def terminal_observations(
    bootstrap_boundaries: torch.Tensor,
    extras: dict[str, torch.Tensor | TensorDict],
    device: str,
) -> TensorDict:
    if torch.any(bootstrap_boundaries) and "terminal_observations" not in extras:
        raise ValueError(
            "extras['terminal_observations'] is required whenever a boundary bootstraps."
        )
    return extras["terminal_observations"].to(device)


def clone_hidden_state(hidden_state):
    if hidden_state is None:
        return None
    if isinstance(hidden_state, tuple):
        return tuple(tensor.clone() for tensor in hidden_state)
    return hidden_state.clone()


def clone_policy_hidden_states(policy):
    if not policy.is_recurrent:
        return None
    hidden_states = policy.get_hidden_states()
    return (
        clone_hidden_state(hidden_states[0]),
        clone_hidden_state(hidden_states[1]),
    )


def restore_policy_hidden_states(policy, hidden_states) -> None:
    if hidden_states is None:
        return
    policy.memory_a.reset(hidden_state=hidden_states[0])
    policy.memory_c.reset(hidden_state=hidden_states[1])
