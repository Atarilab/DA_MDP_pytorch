"""Owned runtime snapshots, independent of checkpoint I/O and device placement."""
from __future__ import annotations

import copy
import random
from collections.abc import Mapping

import numpy as np
import torch
from tensordict import TensorDictBase


def copy_state(value, device="cpu"):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, copy=True)
    if isinstance(value, TensorDictBase):
        return value.apply(lambda x: copy_state(x, device))
    if isinstance(value, Mapping):
        return {k: copy_state(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(copy_state(v, device) for v in value)
    if isinstance(value, list):
        return [copy_state(v, device) for v in value]
    return copy.deepcopy(value)


def capture_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state().clone(),
        "torch_cuda": [x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_initialized() else [],
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        if len(state["torch_cuda"]) != torch.cuda.device_count():
            raise ValueError("Runtime resume requires the same number of visible CUDA devices.")
        torch.cuda.set_rng_state_all([x.cpu() for x in state["torch_cuda"]])
