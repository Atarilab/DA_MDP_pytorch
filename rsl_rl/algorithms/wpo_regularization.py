"""Shared Gaussian trust-region utilities for WPO actor updates."""

from __future__ import annotations

import math

import torch


PFAU_MEAN_KL_COEFFICIENT = math.log(2.0)
PFAU_STD_KL_COEFFICIENT = 10_000.0


def decoupled_gaussian_kl_parts(
    old_distribution,
    current_distribution,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Song et al.'s decoupled Gaussian mean and scale KLs.

    A shared invertible action transform, such as tanh followed by an affine
    map, leaves the KL unchanged. Consequently transformed policies are
    decomposed through their diagonal-Gaussian base distributions.

    The mean constraint holds the covariance fixed at the old policy's value,
    while the scale constraint holds the mean fixed. Thus the mean term cannot
    update the current scale and the scale term cannot update the current mean.
    Old-policy statistics are detached by construction.
    """

    old_base = getattr(old_distribution, "base_dist", old_distribution)
    current_base = getattr(current_distribution, "base_dist", current_distribution)
    for name, distribution in (
        ("old_distribution", old_base),
        ("current_distribution", current_base),
    ):
        if not hasattr(distribution, "loc") or not hasattr(distribution, "scale"):
            raise TypeError(
                f"`{name}` must be a diagonal Gaussian or expose a Gaussian "
                "`base_dist` with `loc` and `scale`."
            )

    old_mean = old_base.loc.detach()
    old_std = old_base.scale.detach()
    current_mean = current_base.loc
    current_std = current_base.scale
    old_variance = old_std.square()
    current_variance = current_std.square()

    mean_kl = 0.5 * (old_mean - current_mean).square() / old_variance
    std_kl = (
        torch.log(current_std / old_std)
        + 0.5 * old_std.square() / current_variance
        - 0.5
    )
    return mean_kl.sum(dim=-1), std_kl.sum(dim=-1)


def pfau_soft_kl_loss(
    mean_kl: torch.Tensor,
    std_kl: torch.Tensor,
    mean_coefficient: float,
    std_coefficient: float,
) -> torch.Tensor:
    """Return the separately weighted soft KL regularizer from WPO."""

    return mean_coefficient * mean_kl + std_coefficient * std_kl


__all__ = [
    "PFAU_MEAN_KL_COEFFICIENT",
    "PFAU_STD_KL_COEFFICIENT",
    "decoupled_gaussian_kl_parts",
    "pfau_soft_kl_loss",
]
