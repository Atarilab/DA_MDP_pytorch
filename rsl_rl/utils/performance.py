"""Scoped value validation for internally generated diffusion tensors.

Trusted-tensor mode skips redundant value checks inside diffusion kernels.
Shape/configuration checks and the runner's rollout/parameter checks remain.
The runner validates the first training iteration fully, then uses this scope
when ``diffusion_tensor_validation=rollout``. Standalone policy calls and
external callbacks retain full validation. ``full`` mode keeps every check.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_trusted_tensors = ContextVar("rsl_rl_trusted_tensors", default=False)


def validate_tensor_values() -> bool:
    return not _trusted_tensors.get()


@contextmanager
def trusted_tensor_execution(enabled: bool = True) -> Iterator[None]:
    token = _trusted_tensors.set(enabled)
    try:
        yield
    finally:
        _trusted_tensors.reset(token)
