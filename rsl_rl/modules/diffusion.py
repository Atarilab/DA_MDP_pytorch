# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Feed-forward diffusion policies for diffusion-augmented MDP algorithms.

The classes in this module intentionally keep the diffusion chain explicit.  A
rollout stores :class:`DiffusionAugmentedObservation` objects (or their tensor
fields), and policy updates evaluate the same local Gaussian kernels using the
normalization statistics that were frozen when the transition was collected.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as functional
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from tensordict import TensorDict
from torch import Tensor
from torch.func import functional_call
from typing import Any

from rsl_rl.modules.stackcube_invariant import StackCubeInvariantEncoder, stackcube_swap_indices
from rsl_rl.networks import MLP
from rsl_rl.utils.hl_gauss import HLGaussLayer
from rsl_rl.utils.performance import validate_tensor_values


def diagonal_gaussian_kl(
    old_loc: Tensor,
    old_scale: Tensor,
    new_loc: Tensor,
    new_scale: Tensor,
    *,
    sum_last_dim: bool = True,
) -> Tensor:
    """Compute the exact ``KL(old || new)`` for diagonal Gaussians.

    Scales are clamped once before applying the closed-form expression.  In
    particular, no epsilon is added inside the logarithmic scale ratio.
    """
    if not (old_loc.shape == old_scale.shape == new_loc.shape == new_scale.shape):
        raise ValueError(
            "Diagonal Gaussian locations and scales must have identical shapes, "
            f"got {old_loc.shape}, {old_scale.shape}, {new_loc.shape}, and {new_scale.shape}."
        )
    if not old_scale.is_floating_point() or not new_scale.is_floating_point():
        raise TypeError("Diagonal Gaussian scales must use a floating-point dtype.")

    min_scale = max(
        math.sqrt(torch.finfo(old_scale.dtype).tiny),
        math.sqrt(torch.finfo(new_scale.dtype).tiny),
    )
    old_scale_safe = old_scale.clamp_min(min_scale)
    new_scale_safe = new_scale.clamp_min(min_scale)
    old_var = old_scale_safe.square()
    new_var = new_scale_safe.square()
    terms = (
        2.0 * (new_scale_safe.log() - old_scale_safe.log()) + (old_var + (old_loc - new_loc).square()) / new_var - 1.0
    )
    kl = 0.5 * terms
    return kl.sum(dim=-1) if sum_last_dim else kl


def sampled_diagonal_gaussian_kl(
    source_loc: Tensor,
    source_scale: Tensor,
    target_loc: Tensor,
    target_scale: Tensor,
    *,
    num_samples: int = 4,
) -> Tensor:
    """Estimate ``KL(source || target)`` with reparameterized samples.

    The returned tensor keeps every leading batch dimension and averages only
    over the newly introduced sample dimension.  Using ``rsample`` preserves
    the correct pathwise gradient when the source distribution is trainable;
    for the usual forward consecutive-policy KL, the stored source statistics
    are already detached.
    """
    if not (source_loc.shape == source_scale.shape == target_loc.shape == target_scale.shape):
        raise ValueError(
            "Diagonal Gaussian locations and scales must have identical shapes, "
            f"got {source_loc.shape}, {source_scale.shape}, {target_loc.shape}, and {target_scale.shape}."
        )
    if isinstance(num_samples, bool) or int(num_samples) != num_samples or int(num_samples) < 1:
        raise ValueError(f"`num_samples` must be a positive integer, got {num_samples!r}.")
    if not source_scale.is_floating_point() or not target_scale.is_floating_point():
        raise TypeError("Diagonal Gaussian scales must use a floating-point dtype.")

    min_scale = max(
        math.sqrt(torch.finfo(source_scale.dtype).tiny),
        math.sqrt(torch.finfo(target_scale.dtype).tiny),
    )
    source = torch.distributions.Normal(
        source_loc, source_scale.clamp_min(min_scale), validate_args=None if validate_tensor_values() else False
    )
    target = torch.distributions.Normal(
        target_loc, target_scale.clamp_min(min_scale), validate_args=None if validate_tensor_values() else False
    )
    samples = source.rsample((int(num_samples),))
    log_ratio = source.log_prob(samples) - target.log_prob(samples)
    return log_ratio.sum(dim=-1).mean(dim=0)


def diagonal_beta_kl(
    old_alpha: Tensor,
    old_beta: Tensor,
    new_alpha: Tensor,
    new_beta: Tensor,
    *,
    sum_last_dim: bool = True,
) -> Tensor:
    """Compute the exact ``KL(old || new)`` for independent Beta variables.

    All concentration parameters are expected to have been stabilized by the
    kernel that produced them.  Clamping once more here protects archived
    rollout statistics and keeps the special functions away from their poles.
    """
    if not (old_alpha.shape == old_beta.shape == new_alpha.shape == new_beta.shape):
        raise ValueError(
            "Diagonal Beta concentration shapes differ: "
            f"{old_alpha.shape}, {old_beta.shape}, {new_alpha.shape}, and {new_beta.shape}."
        )
    if not all(value.is_floating_point() for value in (old_alpha, old_beta, new_alpha, new_beta)):
        raise TypeError("Beta concentrations must use a floating-point dtype.")

    minimum = max(
        torch.finfo(old_alpha.dtype).eps,
        torch.finfo(old_beta.dtype).eps,
        torch.finfo(new_alpha.dtype).eps,
        torch.finfo(new_beta.dtype).eps,
    )
    a = old_alpha.clamp_min(minimum)
    b = old_beta.clamp_min(minimum)
    c = new_alpha.clamp_min(minimum)
    d = new_beta.clamp_min(minimum)
    old_total = a + b
    new_total = c + d
    kl = (
        torch.lgamma(c)
        + torch.lgamma(d)
        - torch.lgamma(new_total)
        - torch.lgamma(a)
        - torch.lgamma(b)
        + torch.lgamma(old_total)
        + (a - c) * torch.digamma(a)
        + (b - d) * torch.digamma(b)
        + (new_total - old_total) * torch.digamma(old_total)
    )
    # Roundoff can make the closed form microscopically negative for nearly
    # identical large concentrations. A KL is non-negative by definition.
    kl = kl.clamp_min(0.0)
    return kl.sum(dim=-1) if sum_last_dim else kl


def soft_box_log_density(
    value: Tensor,
    *,
    bound: float = 1.2,
    temperature: float = 0.1,
) -> Tensor:
    """Return the factorized smooth-box log density per coordinate.

    The scalar density is the Jacobian reference of a smooth clip with
    plateau half-width ``bound``::

        p(x) = [sigmoid((x + B) / delta) - sigmoid((x - B) / delta)] / (2 B).

    Evaluating the equivalent ``cosh`` expression in log space avoids the
    catastrophic cancellation of two saturated sigmoids in the tails.
    """
    bound = float(bound)
    temperature = float(temperature)
    if not math.isfinite(bound) or bound <= 0.0:
        raise ValueError(f"`bound` must be finite and positive, got {bound!r}.")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(
            f"`temperature` must be finite and positive, got {temperature!r}."
        )

    def log_cosh(argument: Tensor) -> Tensor:
        absolute = argument.abs()
        return absolute + functional.softplus(-2.0 * absolute) - math.log(2.0)

    scaled_value = value / temperature
    scaled_bound = value.new_full((), bound / temperature)
    log_denominator = torch.logaddexp(
        log_cosh(scaled_value),
        log_cosh(scaled_bound),
    )
    log_sinh_bound = (
        scaled_bound
        + torch.log(-torch.expm1(-2.0 * scaled_bound))
        - math.log(2.0)
    )
    log_numerator = math.log(0.5 / bound) + log_sinh_bound
    return log_numerator - log_denominator


def soft_box_barrier(
    value: Tensor,
    *,
    bound: float = 1.2,
    temperature: float = 0.1,
    sum_last_dim: bool = True,
) -> Tensor:
    """Return ``log p(0) - log p(value)`` for the smooth-box reference."""
    log_density = soft_box_log_density(
        value,
        bound=bound,
        temperature=temperature,
    )
    log_density_at_zero = soft_box_log_density(
        torch.zeros((), device=value.device, dtype=value.dtype),
        bound=bound,
        temperature=temperature,
    )
    barrier = log_density_at_zero - log_density
    return barrier.sum(dim=-1) if sum_last_dim else barrier


def clipped_value_loss(
    values: Tensor,
    targets: Tensor,
    old_values: Tensor,
    clip_param: float,
    *,
    reduction: str = "mean",
) -> Tensor:
    """PPO's clipped scalar-value loss.

    This helper is deliberately separate from the critic module so an
    algorithm can apply masks or importance weights before reduction.
    """
    if clip_param < 0.0:
        raise ValueError(f"`clip_param` must be non-negative, got {clip_param}.")
    clipped = old_values + (values - old_values).clamp(-clip_param, clip_param)
    loss = 0.5 * torch.maximum((values - targets).square(), (clipped - targets).square())
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError(f"Unknown reduction {reduction!r}; expected 'none', 'mean', or 'sum'.")


@dataclass(frozen=True)
class FrozenNormalization:
    """A collection-time affine normalization transform."""

    mean: Tensor
    inverse_std: Tensor

    def normalize(self, value: Tensor) -> Tensor:
        return (value - self.mean) * self.inverse_std

    def as_dict(self, batch_shape: Sequence[int] | None = None) -> dict[str, Tensor]:
        mean = self.mean
        inverse_std = self.inverse_std
        if batch_shape is not None:
            mean = mean.expand(*batch_shape, mean.shape[-1])
            inverse_std = inverse_std.expand(*batch_shape, inverse_std.shape[-1])
        return {"mean": mean, "inverse_std": inverse_std}

    @classmethod
    def from_dict(cls, values: Mapping[str, Tensor]) -> FrozenNormalization:
        return cls(mean=values["mean"], inverse_std=values["inverse_std"])


class RunningMeanStd(nn.Module):
    """Numerically stable Welford running statistics.

    Calling :meth:`forward` never changes state.  Statistics change only via an
    explicit :meth:`update` call.
    """

    def __init__(
        self, feature_dim: int, epsilon: float = 1.0e-8,
        feature_permutation: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        if feature_dim <= 0:
            raise ValueError(f"`feature_dim` must be positive, got {feature_dim}.")
        if not math.isfinite(float(epsilon)) or epsilon <= 0.0:
            raise ValueError(f"`epsilon` must be finite and positive, got {epsilon}.")
        self.feature_dim = int(feature_dim)
        self.epsilon = float(epsilon)
        self.register_buffer("mean", torch.zeros(feature_dim))
        self.register_buffer("m2", torch.zeros(feature_dim))
        self.register_buffer("count", torch.zeros((), dtype=torch.float64))
        permutation = None if feature_permutation is None else torch.tensor(feature_permutation, dtype=torch.long)
        if permutation is not None:
            identity = torch.arange(feature_dim)
            if (permutation.shape != (feature_dim,) or not torch.equal(permutation.sort().values, identity)
                    or not torch.equal(permutation[permutation], identity)):
                raise ValueError("feature_permutation must be an involutive permutation of all features.")
        self.register_buffer("feature_permutation", permutation, persistent=False)

    @property
    def variance(self) -> Tensor:
        if not validate_tensor_values():
            # Counts are nonnegative integers. Avoid reading the CUDA scalar
            # in every normalizer snapshot, including the empty-state case.
            count = self.count.to(dtype=self.m2.dtype)
            return torch.where(count > 0, self.m2 / count.clamp_min(1), torch.ones_like(self.mean))
        if self.count.item() == 0:
            return torch.ones_like(self.mean)
        return self.m2 / self.count.to(dtype=self.m2.dtype)

    @torch.no_grad()
    def update(self, value: Tensor) -> None:
        if value.shape[-1] != self.feature_dim:
            raise ValueError(f"Expected final feature dimension {self.feature_dim}, got {value.shape[-1]}.")
        flat = value.detach().reshape(-1, self.feature_dim)
        if flat.shape[0] == 0:
            return
        stats_dtype = self.mean.dtype
        flat = flat.to(device=self.mean.device, dtype=stats_dtype)
        batch_count = flat.shape[0]
        batch_mean = flat.mean(dim=0)
        batch_m2 = (flat - batch_mean).square().sum(dim=0)
        if self.feature_permutation is not None:
            # Pool A/B moments with equal weight while counting each environment
            # observation once. Include between-slot variance, not just the
            # average of the two within-slot variances.
            other_mean = batch_mean.index_select(0, self.feature_permutation)
            other_m2 = batch_m2.index_select(0, self.feature_permutation)
            batch_m2 = (batch_m2 + other_m2) * 0.5 + (batch_mean - other_mean).square() * (batch_count * 0.25)
            batch_mean = (batch_mean + other_mean) * 0.5

        old_count = self.count.to(device=self.mean.device, dtype=stats_dtype)
        # Construct constants on device: copying a Python scalar through a CPU
        # tensor synchronizes CUDA, even during otherwise asynchronous rollout.
        added_count = torch.full((), batch_count, device=self.mean.device, dtype=stats_dtype)
        total_count = old_count + added_count
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * (added_count / total_count)
        new_m2 = self.m2 + batch_m2 + delta.square() * old_count * added_count / total_count

        self.mean.copy_(new_mean)
        self.m2.copy_(new_m2)
        self.count.add_(float(batch_count))

    def snapshot(self) -> FrozenNormalization:
        inverse_std = torch.rsqrt(self.variance + self.epsilon)
        # clone() is important: later in-place Welford updates must not mutate a
        # transform stored with a rollout transition.
        return FrozenNormalization(
            mean=self.mean.detach().clone(),
            inverse_std=inverse_std.detach().clone(),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.snapshot().normalize(value)


class FourierTimeEmbedding(nn.Module):
    """Fourier features of a diffusion index in ``[0, diffusion_steps]``."""

    def __init__(self, diffusion_steps: int, num_frequencies: int = 16) -> None:
        super().__init__()
        if diffusion_steps <= 0:
            raise ValueError(f"`diffusion_steps` must be positive, got {diffusion_steps}.")
        if num_frequencies <= 0:
            raise ValueError(f"`num_frequencies` must be positive, got {num_frequencies}.")
        self.diffusion_steps = int(diffusion_steps)
        self.num_frequencies = int(num_frequencies)
        self.phase = nn.Parameter(torch.zeros(num_frequencies))
        self.register_buffer("frequencies", torch.linspace(0.1, 50.0, num_frequencies))

    @property
    def output_dim(self) -> int:
        return 1 + 2 * self.num_frequencies

    def forward(self, step: Tensor) -> Tensor:
        if step.shape[-1:] != (1,):
            raise ValueError(f"Expected diffusion step shape (..., 1), got {step.shape}.")
        normalized_step = step.to(dtype=self.frequencies.dtype) / float(self.diffusion_steps)
        angle = normalized_step * self.frequencies + self.phase
        return torch.cat((normalized_step, angle.sin(), angle.cos()), dim=-1)


class DMERLTimeEmbedding(nn.Module):
    """Learned-phase Fourier time encoder used by the executable DMERL code.

    Unlike :class:`FourierTimeEmbedding`, DMERL applies its frequencies to the
    integer diffusion index directly, omits the raw normalized index, and
    projects the sine/cosine features through a small GELU MLP.
    """

    def __init__(
        self,
        *,
        num_frequencies: int = 32,
        max_frequency: float,
        output_dim: int = 16,
    ) -> None:
        super().__init__()
        if num_frequencies <= 0:
            raise ValueError(f"`num_frequencies` must be positive, got {num_frequencies}.")
        if max_frequency <= 0.1:
            raise ValueError(f"`max_frequency` must be greater than 0.1, got {max_frequency}.")
        if output_dim <= 0:
            raise ValueError(f"`output_dim` must be positive, got {output_dim}.")
        self.num_frequencies = int(num_frequencies)
        self._output_dim = int(output_dim)
        self.phase = nn.Parameter(torch.zeros(num_frequencies))
        self.register_buffer(
            "frequencies",
            torch.linspace(0.1, float(max_frequency), num_frequencies),
        )
        self.encoder = nn.Sequential(
            nn.Linear(2 * num_frequencies, num_frequencies),
            nn.GELU(),
            nn.Linear(num_frequencies, output_dim),
        )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, step: Tensor) -> Tensor:
        if step.shape[-1:] != (1,):
            raise ValueError(f"Expected diffusion step shape (..., 1), got {step.shape}.")
        angle = step.to(dtype=self.frequencies.dtype) * self.frequencies + self.phase
        return self.encoder(torch.cat((angle.sin(), angle.cos()), dim=-1))


class DiagonalGaussian:
    """Small diagonal-Gaussian wrapper with summed log probabilities."""

    def __init__(self, loc: Tensor, scale: Tensor) -> None:
        if loc.shape != scale.shape:
            raise ValueError(f"Gaussian loc/scale shapes differ: {loc.shape} and {scale.shape}.")
        self.loc = loc
        self.scale = scale
        self.base_dist = torch.distributions.Normal(
            loc, scale, validate_args=None if validate_tensor_values() else False
        )

    @property
    def mean(self) -> Tensor:
        return self.loc

    @property
    def stddev(self) -> Tensor:
        return self.scale

    def sample(self, sample_shape: torch.Size | None = None) -> Tensor:
        if sample_shape is None:
            sample_shape = torch.Size()
        return self.base_dist.sample(sample_shape)

    def rsample(self, sample_shape: torch.Size | None = None) -> Tensor:
        if sample_shape is None:
            sample_shape = torch.Size()
        return self.base_dist.rsample(sample_shape)

    def log_prob(self, value: Tensor) -> Tensor:
        return self.base_dist.log_prob(value).sum(dim=-1)

    def entropy(self) -> Tensor:
        return self.base_dist.entropy().sum(dim=-1)


class DiagonalBeta:
    """Independent Beta variables affinely mapped from ``(0, 1)`` to ``(-1, 1)``.

    ``loc`` and ``scale`` intentionally expose the two concentration tensors.
    The diffusion rollout format historically calls its two stored kernel
    parameters mean and standard deviation; retaining two tensors avoids an
    extra allocation and keeps old Gaussian checkpoints/storage compatible.
    Distribution-agnostic code should use :attr:`mean` and :attr:`stddev` for
    moments, and :attr:`alpha`/:attr:`beta` for Beta parameters.
    """

    def __init__(
        self,
        alpha: Tensor,
        beta: Tensor,
        *,
        support_epsilon: float = 1.0e-6,
    ) -> None:
        if alpha.shape != beta.shape:
            raise ValueError(f"Beta alpha/beta shapes differ: {alpha.shape} and {beta.shape}.")
        if not alpha.is_floating_point() or not beta.is_floating_point():
            raise TypeError("Beta concentrations must use a floating-point dtype.")
        epsilon = float(support_epsilon)
        if not math.isfinite(epsilon) or not 0.0 < epsilon < 0.5:
            raise ValueError("`support_epsilon` must be finite and in (0, 0.5).")
        self.alpha = alpha
        self.beta = beta
        self.loc = alpha
        self.scale = beta
        self.support_epsilon = epsilon
        self.base_dist = torch.distributions.Beta(
            alpha, beta, validate_args=None if validate_tensor_values() else False
        )

    @property
    def mean(self) -> Tensor:
        return 2.0 * self.base_dist.mean - 1.0

    @property
    def stddev(self) -> Tensor:
        return 2.0 * self.base_dist.variance.sqrt()

    def sample(self, sample_shape: torch.Size | None = None) -> Tensor:
        if sample_shape is None:
            sample_shape = torch.Size()
        return 2.0 * self.base_dist.sample(sample_shape) - 1.0

    def rsample(self, sample_shape: torch.Size | None = None) -> Tensor:
        if sample_shape is None:
            sample_shape = torch.Size()
        return 2.0 * self.base_dist.rsample(sample_shape) - 1.0

    def log_prob(self, value: Tensor) -> Tensor:
        unit_value = (0.5 * (value + 1.0)).clamp(
            self.support_epsilon,
            1.0 - self.support_epsilon,
        )
        return (self.base_dist.log_prob(unit_value) - math.log(2.0)).sum(dim=-1)

    def entropy(self) -> Tensor:
        return (self.base_dist.entropy() + math.log(2.0)).sum(dim=-1)


DiagonalKernelDistribution = DiagonalGaussian | DiagonalBeta


def diagonal_distribution_kl(
    source: DiagonalKernelDistribution,
    target: DiagonalKernelDistribution,
) -> Tensor:
    """Exact KL between two matching diagonal kernel families."""
    if isinstance(source, DiagonalGaussian) and isinstance(target, DiagonalGaussian):
        return diagonal_gaussian_kl(source.loc, source.scale, target.loc, target.scale)
    if isinstance(source, DiagonalBeta) and isinstance(target, DiagonalBeta):
        return diagonal_beta_kl(source.alpha, source.beta, target.alpha, target.beta)
    raise TypeError(
        "KL requires matching kernel families, got "
        f"{type(source).__name__} and {type(target).__name__}."
    )


def sampled_diagonal_distribution_kl(
    source: DiagonalKernelDistribution,
    target: DiagonalKernelDistribution,
    *,
    num_samples: int,
) -> Tensor:
    """Pathwise Monte Carlo KL for matching diagonal kernel families."""
    if type(source) is not type(target):
        raise TypeError(
            "Sampled KL requires matching kernel families, got "
            f"{type(source).__name__} and {type(target).__name__}."
        )
    if isinstance(num_samples, bool) or int(num_samples) != num_samples or int(num_samples) < 1:
        raise ValueError(f"`num_samples` must be a positive integer, got {num_samples!r}.")
    samples = source.rsample((int(num_samples),))
    return (source.log_prob(samples) - target.log_prob(samples)).mean(dim=0)


@dataclass(frozen=True)
class DiffusionAugmentedObservation:
    """One augmented state with frozen conditioning.

    ``step`` is the increasing chain/storage index ``i = 0, ..., K - 1``.
    ``diffusion_index`` is the index presented to the model.  It equals
    ``i`` for the executable DMERL Langevin formulation and ``K - i`` for the
    paper VP-SDE, whose reverse chain is indexed from ``k = K`` down to one.
    """

    actor_state: Tensor
    critic_state: Tensor
    latent: Tensor
    step: Tensor
    diffusion_index: Tensor
    actor_state_normalized: Tensor
    critic_state_normalized: Tensor
    actor_latent_normalized: Tensor
    critic_latent_normalized: Tensor
    actor_latent_transform: FrozenNormalization
    critic_latent_transform: FrozenNormalization

    def as_dict(self) -> dict[str, Tensor | dict[str, Tensor]]:
        """Convert to a tensor/mapping tree accepted by rollout storage."""
        batch_shape = self.latent.shape[:-1]
        return {
            "actor_state": self.actor_state,
            "critic_state": self.critic_state,
            "latent": self.latent,
            "step": self.step,
            "diffusion_index": self.diffusion_index,
            "actor_state_normalized": self.actor_state_normalized,
            "critic_state_normalized": self.critic_state_normalized,
            "actor_latent_normalized": self.actor_latent_normalized,
            "critic_latent_normalized": self.critic_latent_normalized,
            "actor_latent_transform": self.actor_latent_transform.as_dict(batch_shape),
            "critic_latent_transform": self.critic_latent_transform.as_dict(batch_shape),
        }

    @classmethod
    def from_dict(
        cls,
        values: Mapping[str, Tensor | Mapping[str, Tensor]],
    ) -> DiffusionAugmentedObservation:
        actor_transform = values["actor_latent_transform"]
        critic_transform = values["critic_latent_transform"]
        if not isinstance(actor_transform, Mapping) or not isinstance(critic_transform, Mapping):
            raise TypeError("Serialized normalization transforms must be mappings.")
        tensor_values = {
            key: value
            for key, value in values.items()
            if key not in {"actor_latent_transform", "critic_latent_transform"}
        }
        if not all(isinstance(value, Tensor) for value in tensor_values.values()):
            raise TypeError("Serialized augmented-observation fields must be tensors.")
        return cls(
            actor_state=tensor_values["actor_state"],
            critic_state=tensor_values["critic_state"],
            latent=tensor_values["latent"],
            step=tensor_values["step"],
            diffusion_index=tensor_values["diffusion_index"],
            actor_state_normalized=tensor_values["actor_state_normalized"],
            critic_state_normalized=tensor_values["critic_state_normalized"],
            actor_latent_normalized=tensor_values["actor_latent_normalized"],
            critic_latent_normalized=tensor_values["critic_latent_normalized"],
            actor_latent_transform=FrozenNormalization.from_dict(actor_transform),
            critic_latent_transform=FrozenNormalization.from_dict(critic_transform),
        )


@dataclass(frozen=True)
class DiffusionTransition:
    """A sampled local transition ``x_i -> x_{i+1}``."""

    augmented: DiffusionAugmentedObservation
    next_latent: Tensor
    actor_next_latent_normalized: Tensor
    critic_next_latent_normalized: Tensor
    q_loc: Tensor
    q_scale: Tensor
    p_loc: Tensor
    p_scale: Tensor
    q_log_prob: Tensor
    p_log_prob: Tensor

    @property
    def log_ratio(self) -> Tensor:
        return self.q_log_prob - self.p_log_prob

    def as_dict(self) -> dict[str, Tensor | dict[str, Tensor | dict[str, Tensor]]]:
        return {
            "augmented": self.augmented.as_dict(),
            "next_latent": self.next_latent,
            "actor_next_latent_normalized": self.actor_next_latent_normalized,
            "critic_next_latent_normalized": self.critic_next_latent_normalized,
            "q_loc": self.q_loc,
            "q_scale": self.q_scale,
            "p_loc": self.p_loc,
            "p_scale": self.p_scale,
            "q_log_prob": self.q_log_prob,
            "p_log_prob": self.p_log_prob,
        }

    @classmethod
    def from_dict(
        cls,
        values: Mapping[str, Tensor | Mapping[str, Any]],
    ) -> DiffusionTransition:
        augmented = values["augmented"]
        if not isinstance(augmented, Mapping):
            raise TypeError("Serialized transition augmented state must be a mapping.")
        tensor_values = {key: value for key, value in values.items() if key != "augmented"}
        if not all(isinstance(value, Tensor) for value in tensor_values.values()):
            raise TypeError("Serialized transition fields must be tensors.")
        return cls(
            augmented=DiffusionAugmentedObservation.from_dict(augmented),
            next_latent=tensor_values["next_latent"],
            actor_next_latent_normalized=tensor_values["actor_next_latent_normalized"],
            critic_next_latent_normalized=tensor_values["critic_next_latent_normalized"],
            q_loc=tensor_values["q_loc"],
            q_scale=tensor_values["q_scale"],
            p_loc=tensor_values["p_loc"],
            p_scale=tensor_values["p_scale"],
            q_log_prob=tensor_values["q_log_prob"],
            p_log_prob=tensor_values["p_log_prob"],
        )


@dataclass(frozen=True)
class DiffusionStepEvaluation:
    q_loc: Tensor
    q_scale: Tensor
    p_loc: Tensor
    p_scale: Tensor
    q_log_prob: Tensor
    p_log_prob: Tensor
    # Reuse the current reverse kernel for an independent entropy sample.
    # Defaults to None for callers constructing evaluations from stored tensors.
    reverse_kernel: DiagonalKernelDistribution | None = None

    @property
    def log_ratio(self) -> Tensor:
        return self.q_log_prob - self.p_log_prob


@dataclass(frozen=True)
class DiffusionChain:
    """A complete chain and its collection-time augmented observations."""

    transitions: tuple[DiffusionTransition, ...]
    latents: Tensor
    action: Tensor

    @property
    def q_loc(self) -> Tensor:
        return torch.stack([transition.q_loc for transition in self.transitions])

    @property
    def q_scale(self) -> Tensor:
        return torch.stack([transition.q_scale for transition in self.transitions])

    @property
    def p_loc(self) -> Tensor:
        return torch.stack([transition.p_loc for transition in self.transitions])

    @property
    def p_scale(self) -> Tensor:
        return torch.stack([transition.p_scale for transition in self.transitions])

    @property
    def q_log_prob(self) -> Tensor:
        return torch.stack([transition.q_log_prob for transition in self.transitions])

    @property
    def p_log_prob(self) -> Tensor:
        return torch.stack([transition.p_log_prob for transition in self.transitions])

    @property
    def local_log_ratio(self) -> Tensor:
        return self.q_log_prob - self.p_log_prob

    @property
    def path_log_ratio(self) -> Tensor:
        return self.local_log_ratio.sum(dim=0)


@dataclass(frozen=True)
class DiffusionChainEvaluation:
    q_loc: Tensor
    q_scale: Tensor
    p_loc: Tensor
    p_scale: Tensor
    q_log_prob: Tensor
    p_log_prob: Tensor

    @property
    def local_log_ratio(self) -> Tensor:
        return self.q_log_prob - self.p_log_prob

    @property
    def path_log_ratio(self) -> Tensor:
        return self.local_log_ratio.sum(dim=0)


@dataclass(frozen=True)
class DiffusionScores:
    next_latent: Tensor
    q_score: Tensor
    p_score: Tensor


@dataclass(frozen=True)
class DiffusionValueEvaluation:
    value: Tensor
    logits: Tensor | None
    features: Tensor
    predicted_reward: Tensor | None
    predicted_next_features: Tensor | None
    predicted_next_diffusion_features: Tensor | None


def _positive_schedule(
    value: float | Sequence[float] | Tensor,
    *,
    diffusion_steps: int,
    action_dim: int,
    name: str,
) -> Tensor:
    schedule = torch.as_tensor(value, dtype=torch.float32)
    if schedule.ndim == 0:
        schedule = schedule.expand(diffusion_steps + 1, action_dim).clone()
    elif schedule.ndim == 1:
        matching_axes = [
            label
            for label, size in (
                ("action_dim", action_dim),
                ("diffusion_steps", diffusion_steps),
                ("diffusion_steps+1", diffusion_steps + 1),
            )
            if schedule.numel() == size
        ]
        if len(matching_axes) > 1:
            raise ValueError(
                f"Ambiguous one-dimensional `{name}` with {schedule.numel()} entries: "
                f"it matches {', '.join(matching_axes)}. Use shape (1, {action_dim}) "
                "for an action-wise value, or shape "
                f"({diffusion_steps}, 1)/({diffusion_steps + 1}, 1) for a "
                "step-wise schedule."
            )
        if matching_axes == ["action_dim"]:
            schedule = schedule.view(1, action_dim).expand(diffusion_steps + 1, action_dim).clone()
        elif matching_axes == ["diffusion_steps"]:
            schedule = torch.cat((schedule, schedule[-1:])).view(diffusion_steps + 1, 1)
            schedule = schedule.expand(diffusion_steps + 1, action_dim).clone()
        elif matching_axes == ["diffusion_steps+1"]:
            schedule = schedule.view(diffusion_steps + 1, 1).expand(diffusion_steps + 1, action_dim).clone()
        else:
            raise ValueError(
                f"`{name}` has {schedule.numel()} entries; expected 1, action_dim={action_dim}, "
                f"diffusion_steps={diffusion_steps}, or diffusion_steps+1={diffusion_steps + 1}."
            )
    elif schedule.ndim == 2:
        if schedule.shape == (1, action_dim):
            schedule = schedule.expand(diffusion_steps + 1, action_dim).clone()
        elif schedule.shape == (diffusion_steps, 1):
            schedule = torch.cat((schedule, schedule[-1:]), dim=0)
            schedule = schedule.expand(diffusion_steps + 1, action_dim).clone()
        elif schedule.shape == (diffusion_steps + 1, 1):
            schedule = schedule.expand(diffusion_steps + 1, action_dim).clone()
        elif schedule.shape == (diffusion_steps + 1, action_dim):
            schedule = schedule.clone()
        elif schedule.shape == (diffusion_steps, action_dim):
            schedule = torch.cat((schedule, schedule[-1:]), dim=0)
        else:
            raise ValueError(
                f"Unsupported `{name}` shape {tuple(schedule.shape)}; expected "
                f"(1, {action_dim}), ({diffusion_steps}, 1), "
                f"({diffusion_steps + 1}, 1), ({diffusion_steps}, {action_dim}), "
                f"or ({diffusion_steps + 1}, {action_dim})."
            )
    else:
        raise ValueError(
            f"Unsupported `{name}` shape {tuple(schedule.shape)}; expected a scalar or a schedule "
            f"broadcastable to ({diffusion_steps + 1}, {action_dim})."
        )
    if not torch.isfinite(schedule).all() or not (schedule > 0.0).all():
        raise ValueError(f"`{name}` must contain only finite positive values.")
    return schedule


def _dmerl_dt_schedule(
    value: float | Sequence[float] | Tensor,
    *,
    schedule_type: str,
    schedule_start: float,
    schedule_end: float,
    diffusion_steps: int,
    action_dim: int,
) -> Tensor:
    """Build an explicit, endpoint-cosine, or released cosine schedule."""
    requested = str(schedule_type).lower()
    aliases = {
        "explicit": "explicit",
        "squared_cosine": "cosine_squared",
        "cosine_squared": "cosine_squared",
        "released_cosine": "released_cosine",
        # Backward-compatible selectors used by historical run manifests.
        "dime": "released_cosine",
        "dime_cosine": "released_cosine",
        "dime_cosine_squared": "released_cosine",
    }
    if requested not in aliases:
        raise ValueError(
            "`dt_schedule` must be 'explicit', 'cosine_squared', or "
            "'released_cosine', "
            f"got {schedule_type!r}."
        )
    resolved = aliases[requested]
    if resolved == "explicit":
        return _positive_schedule(
            value,
            diffusion_steps=diffusion_steps,
            action_dim=action_dim,
            name="dt",
        )

    if resolved == "released_cosine":
        base_dt = torch.as_tensor(value, dtype=torch.float32)
        if base_dt.ndim != 0:
            raise ValueError(
                "The released cosine `dt` schedule requires a scalar base `dt`; "
                f"got shape {tuple(base_dt.shape)}."
            )
        if not torch.isfinite(base_dt) or base_dt <= 0.0:
            raise ValueError(
                "The released cosine `dt` schedule requires a finite positive base `dt`."
            )

        # Exact schedule used by the released DA:RePPO implementation:
        #   t = (K - k) / K
        #   c_k = (1 - min) cos^2(pi/2 * (1 + s - t)/(1 + s)) + min
        # with min=0.001, s=0.008, and dt_k=base_dt*c_k.
        step = torch.arange(diffusion_steps, dtype=torch.float32)
        time = (float(diffusion_steps) - step) / float(diffusion_steps)
        offset = 1.0 + 0.008
        multiplier = (1.0 - 0.001) * torch.cos(
            0.5 * math.pi * (offset - time) / offset
        ).square() + 0.001
        return _positive_schedule(
            (base_dt * multiplier).unsqueeze(-1),
            diffusion_steps=diffusion_steps,
            action_dim=action_dim,
            name="dt",
        )

    start = float(schedule_start)
    end = float(schedule_end)
    if not math.isfinite(start) or not math.isfinite(end):
        raise ValueError("Cosine-squared `dt` endpoints must be finite.")
    if start <= 0.0 or end <= 0.0:
        raise ValueError("Cosine-squared `dt` endpoints must be positive.")
    if start < end:
        raise ValueError(
            "Cosine-squared `dt_schedule_start` must be greater than or "
            "equal to `dt_schedule_end`."
        )
    progress = torch.linspace(0.0, 1.0, diffusion_steps)
    half_cosine = 0.5 * (1.0 + torch.cos(math.pi * progress))
    schedule = end + (start - end) * half_cosine
    return _positive_schedule(
        schedule.unsqueeze(-1),
        diffusion_steps=diffusion_steps,
        action_dim=action_dim,
        name="dt",
    )


def _normalize_dmerl_dt(schedule: Tensor, *, diffusion_steps: int) -> Tensor:
    """Normalize the operative reverse-edge increments per action dimension.

    DMERL keeps an optional ``K + 1`` coefficient for the terminal destination
    kernel. Only the first ``K`` entries are reverse-chain integration
    increments, so those entries define the unit-time normalization. Any
    terminal coefficient is rescaled by the same denominator.
    """
    denominator = schedule[:diffusion_steps].sum(dim=0, keepdim=True)
    return schedule / denominator


def _positive_action_vector(
    value: float | Sequence[float] | Tensor,
    *,
    action_dim: int,
    name: str,
) -> Tensor:
    """Return one positive scalar-or-action vector with shape ``[action_dim]``."""
    vector = torch.as_tensor(value, dtype=torch.float32)
    if vector.ndim == 0:
        vector = vector.expand(action_dim).clone()
    elif vector.shape == (action_dim,):
        vector = vector.clone()
    elif vector.shape == (1,):
        vector = vector.expand(action_dim).clone()
    else:
        raise ValueError(f"`{name}` must be a scalar or have shape ({action_dim},), got {tuple(vector.shape)}.")
    if not torch.isfinite(vector).all() or not (vector > 0.0).all():
        raise ValueError(f"`{name}` must contain only finite positive values.")
    return vector


def _vp_beta_schedule(
    value: float | Sequence[float] | Tensor | None,
    *,
    beta_start: float | Sequence[float] | Tensor,
    beta_end: float | Sequence[float] | Tensor,
    diffusion_steps: int,
    action_dim: int,
) -> Tensor:
    """Build the paper coefficient sequence ``beta_0, ..., beta_K``.

    A scalar explicit value initializes an independent coefficient at every
    diffusion index. A one-dimensional explicit sequence is interpreted as a
    scalar coefficient per index and therefore must contain ``K + 1`` values;
    per-action schedules use the unambiguous matrix shape ``[K + 1, A]``.
    """
    if value is None:
        start = _positive_action_vector(
            beta_start,
            action_dim=action_dim,
            name="vp_beta_start",
        )
        end = _positive_action_vector(
            beta_end,
            action_dim=action_dim,
            name="vp_beta_end",
        )
        progress = torch.linspace(0.0, 1.0, diffusion_steps + 1).unsqueeze(-1)
        schedule = start.unsqueeze(0) + progress * (end - start).unsqueeze(0)
    else:
        schedule = torch.as_tensor(value, dtype=torch.float32)
        if schedule.ndim == 0:
            schedule = schedule.expand(diffusion_steps + 1, action_dim).clone()
        elif schedule.shape == (diffusion_steps + 1,):
            schedule = (
                schedule
                .unsqueeze(-1)
                .expand(
                    diffusion_steps + 1,
                    action_dim,
                )
                .clone()
            )
        elif schedule.shape == (diffusion_steps + 1, action_dim):
            schedule = schedule.clone()
        else:
            raise ValueError(
                "`vp_beta` must be a scalar, a scalar schedule with shape "
                f"({diffusion_steps + 1},), or a per-action schedule with shape "
                f"({diffusion_steps + 1}, {action_dim}); got {tuple(schedule.shape)}."
            )
    if not torch.isfinite(schedule).all() or not (schedule > 0.0).all():
        raise ValueError("`vp_beta` must contain only finite positive values.")
    return schedule


def _vp_dt_schedule(
    value: float | Sequence[float] | Tensor | None,
    *,
    auto_dt: bool,
    total_time: float,
    diffusion_steps: int,
) -> Tensor:
    """Build scalar paper integration increments ``Delta_0, ..., Delta_K``."""
    if not math.isfinite(float(total_time)) or float(total_time) <= 0.0:
        raise ValueError(f"`vp_total_time` must be finite and positive, got {total_time}.")
    if auto_dt:
        if value is not None:
            raise ValueError("Set `vp_dt` to null when `vp_auto_dt` is true.")
        schedule = torch.full(
            (diffusion_steps + 1, 1),
            float(total_time) / float(diffusion_steps),
            dtype=torch.float32,
        )
    else:
        if value is None:
            raise ValueError("`vp_dt` is required when `vp_auto_dt` is false.")
        schedule = torch.as_tensor(value, dtype=torch.float32)
        if schedule.ndim == 0:
            schedule = schedule.expand(diffusion_steps + 1, 1).clone()
        elif schedule.shape == (diffusion_steps + 1,):
            schedule = schedule.unsqueeze(-1).clone()
        elif schedule.shape == (diffusion_steps + 1, 1):
            schedule = schedule.clone()
        else:
            raise ValueError(
                f"`vp_dt` must be a scalar or have shape ({diffusion_steps + 1},); got {tuple(schedule.shape)}."
            )
    if not torch.isfinite(schedule).all() or not (schedule > 0.0).all():
        raise ValueError("`vp_dt` must contain only finite positive values.")
    return schedule


def _beta_forward_retention_schedule(
    schedule_type: str,
    *,
    diffusion_steps: int,
) -> Tensor:
    """Return data-to-prior edge correlations for a bounded Beta chain.

    The cumulative signal starts at one at the data endpoint and is exactly
    zero at the prior endpoint. Consequently the final noising edge has zero
    retention and maps *any* input distribution exactly to the configured
    Beta prior. The returned order is the physical forward/noising order;
    generation indexes it in reverse.
    """
    requested = str(schedule_type).lower()
    time = torch.linspace(0.0, 1.0, diffusion_steps + 1, dtype=torch.float64)
    if requested in {"cosine", "cosine_squared"}:
        cumulative = torch.cos(0.5 * math.pi * time)
    elif requested == "linear":
        cumulative = 1.0 - time
    else:
        raise ValueError(
            "`beta_diffusion_schedule` must be 'cosine' or 'linear', "
            f"got {schedule_type!r}."
        )
    cumulative[-1] = 0.0
    retention = cumulative[1:] / cumulative[:-1].clamp_min(torch.finfo(cumulative.dtype).eps)
    if not torch.isfinite(retention).all() or (retention < 0.0).any() or (retention >= 1.0).any():
        raise RuntimeError("The bounded Beta forward schedule produced invalid edge retentions.")
    return retention.to(dtype=torch.float32).unsqueeze(-1)


def _inverse_softplus(value: Tensor) -> Tensor:
    return value + torch.log(-torch.expm1(-value))


def _zero_last_linear(module: nn.Module) -> None:
    for layer in reversed(list(module.modules())):
        if isinstance(layer, nn.Linear):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
            return


class DiffusionControlNetwork(nn.Module):
    """State-conditioned control field with Fourier diffusion-time features."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        diffusion_steps: int,
        hidden_dims: Sequence[int],
        activation: str,
        num_time_frequencies: int,
        output_clip: float | None,
        output_dim: int | None = None,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("`hidden_dims` must contain at least one layer.")
        self.time_embedding = FourierTimeEmbedding(diffusion_steps, num_time_frequencies)
        self.state_encoder = nn.Identity()
        resolved_output_dim = action_dim if output_dim is None else int(output_dim)
        if resolved_output_dim <= 0:
            raise ValueError(f"`output_dim` must be positive, got {output_dim!r}.")
        self.network = MLP(
            state_dim + action_dim + self.time_embedding.output_dim,
            resolved_output_dim,
            list(hidden_dims),
            activation,
        )
        if output_clip is None:
            self.output_clip = None
        else:
            self.output_clip = float(output_clip)
            if not math.isfinite(self.output_clip) or self.output_clip <= 0.0:
                raise ValueError(f"`output_clip` must be finite and positive, got {output_clip!r}.")
        _zero_last_linear(self.network)

    def forward(
        self,
        state: Tensor,
        latent: Tensor,
        step: Tensor,
        raw_latent: Tensor | None = None,
    ) -> Tensor:
        del raw_latent
        state = self.state_encoder(state)
        output = self.network(torch.cat((state, latent, self.time_embedding(step)), dim=-1))
        if self.output_clip is not None:
            output = output.clamp(-self.output_clip, self.output_clip)
        return output


class _ResidualLayerNormMLP(nn.Module):
    """GeLU MLP with optional LayerNorm and same-width residual connections."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        output_dim: int,
        *,
        layer_norm: bool,
        residual: bool,
    ) -> None:
        super().__init__()
        self.hidden_layers = nn.ModuleList()
        self.normalizations = nn.ModuleList()
        previous_dim = input_dim
        for width in hidden_dims:
            self.hidden_layers.append(nn.Linear(previous_dim, width))
            self.normalizations.append(nn.LayerNorm(width) if layer_norm else nn.Identity())
            previous_dim = width
        self.activation = nn.GELU()
        self.residual = bool(residual)
        self.output_layer = nn.Linear(previous_dim, output_dim)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = inputs
        for layer, normalization in zip(self.hidden_layers, self.normalizations, strict=True):
            updated = self.activation(normalization(layer(hidden)))
            if self.residual and updated.shape[-1] == hidden.shape[-1]:
                updated = updated + hidden
            hidden = updated
        return self.output_layer(hidden)


class DMERLControlNetwork(nn.Module):
    """DMERL-conditioned control network with default actor LayerNorm.

    The state/latent path has three width-256 hidden layers with GELU
    activations. ``hidden_dims`` retains those widths while allowing controlled
    architecture ablations. Setting ``layer_norm=False`` reproduces the legacy
    sequential actor. The action-sized output layer keeps the repository's
    stable near-zero initialization.
    """

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        output_clip: float | None,
        duplicate_raw_latent: bool = False,
        output_weight_scale: float = 1.0e-8,
        hidden_dims: Sequence[int] = (256, 256, 256),
        output_dim: int | None = None,
        layer_norm: bool = True,
        residual: bool = False,
    ) -> None:
        super().__init__()
        hidden_dims = tuple(int(width) for width in hidden_dims)
        if not hidden_dims or any(width <= 0 for width in hidden_dims):
            raise ValueError("`actor_hidden_dims` must contain only positive widths.")
        self.duplicate_raw_latent = bool(duplicate_raw_latent)
        self.state_encoder = nn.Identity()
        self.time_embedding = DMERLTimeEmbedding(max_frequency=100.0)
        input_dim = (
            state_dim + action_dim + (action_dim if self.duplicate_raw_latent else 0) + self.time_embedding.output_dim
        )
        resolved_output_dim = action_dim if output_dim is None else int(output_dim)
        if resolved_output_dim <= 0:
            raise ValueError(f"`output_dim` must be positive, got {output_dim!r}.")
        if layer_norm or residual:
            self.network = _ResidualLayerNormMLP(
                input_dim,
                hidden_dims,
                resolved_output_dim,
                layer_norm=bool(layer_norm),
                residual=bool(residual),
            )
        else:
            layers: list[nn.Module] = []
            previous_dim = input_dim
            for width in hidden_dims:
                layers.extend((nn.Linear(previous_dim, width), nn.GELU()))
                previous_dim = width
            layers.append(nn.Linear(previous_dim, resolved_output_dim))
            self.network = nn.Sequential(*layers)
        if output_clip is None:
            self.output_clip = None
        else:
            self.output_clip = float(output_clip)
            if not math.isfinite(self.output_clip) or self.output_clip <= 0.0:
                raise ValueError(f"`output_clip` must be finite and positive, got {output_clip!r}.")
        if not math.isfinite(float(output_weight_scale)) or output_weight_scale < 0.0:
            raise ValueError(f"`output_weight_scale` must be finite and non-negative, got {output_weight_scale}.")
        output_layer = [module for module in self.network.modules() if isinstance(module, nn.Linear)][-1]
        with torch.no_grad():
            output_layer.weight.mul_(float(output_weight_scale))
            output_layer.bias.zero_()

    def forward(
        self,
        state: Tensor,
        latent: Tensor,
        step: Tensor,
        raw_latent: Tensor | None = None,
    ) -> Tensor:
        inputs = [self.state_encoder(state), latent]
        if self.duplicate_raw_latent:
            if raw_latent is None:
                raise ValueError("Executable-DMERL conditioning requires the raw latent.")
            inputs.append(raw_latent)
        inputs.append(self.time_embedding(step))
        output = self.network(torch.cat(inputs, dim=-1))
        if self.output_clip is not None:
            output = output.clamp(-self.output_clip, self.output_clip)
        return output


class QGradientScaleNetwork(nn.Module):
    """Time-conditioned ``NN_2(k)`` from DDS Appendix D.4.3.

    The network produces one learned multiplier per action dimension.  Its
    output layer is zero initialized so enabling Q-gradient drift guidance
    preserves the pre-existing policy at initialization.
    """

    def __init__(
        self,
        action_dim: int,
        diffusion_steps: int,
        num_time_frequencies: int,
        *,
        dmerl_architecture: bool,
    ) -> None:
        super().__init__()
        self.time_embedding = (
            DMERLTimeEmbedding(max_frequency=100.0)
            if dmerl_architecture
            else FourierTimeEmbedding(diffusion_steps, num_time_frequencies)
        )
        self.output = nn.Linear(self.time_embedding.output_dim, action_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, step: Tensor) -> Tensor:
        return self.output(self.time_embedding(step))


class DiffusionKernel(nn.Module):
    """Switchable paper VP-SDE and executable-DMERL diffusion kernels."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        *,
        diffusion_steps: int = 8,
        prior_std: float = 2.2,
        use_beta_diffusion: bool = False,
        beta_prior_alpha: float = 2.0,
        beta_prior_beta: float = 2.0,
        beta_diffusion_schedule: str = "cosine",
        learn_beta_diffusion_schedule: bool = False,
        beta_min_concentration: float = 1.0,
        beta_max_concentration: float = 1.0e4,
        beta_log_concentration_clip: float = 5.0,
        beta_support_epsilon: float = 1.0e-6,
        sde_formulation: str = "paper_vp",
        vp_beta: float | Sequence[float] | Tensor | None = None,
        vp_beta_start: float | Sequence[float] | Tensor = 0.1,
        vp_beta_end: float | Sequence[float] | Tensor = 1.0,
        learn_vp_beta: bool = True,
        vp_auto_dt: bool = True,
        vp_total_time: float = 1.0,
        vp_dt: float | Sequence[float] | Tensor | None = None,
        learn_vp_dt: bool = False,
        vp_noise_scale: float | None = None,
        dt: float | Sequence[float] | Tensor = 0.01,
        dt_schedule: str | None = "auto",
        dt_schedule_start: float = 0.125,
        dt_schedule_end: float = 0.02125,
        normalize_dt: bool = True,
        friction: float | Sequence[float] | Tensor = 0.4,
        learn_dt: bool = False,
        per_step_dt: bool = True,
        learn_friction: bool = False,
        per_step_friction: bool = False,
        learn_eta: bool = False,
        per_step_eta: bool = True,
        learn_destination: bool = False,
        reuse_terminal_diffusion_coefficient: bool = False,
        use_shared_transition_coefficient: bool = False,
        independent_forward_diffusion_coefficients: bool = False,
        hidden_dims: Sequence[int] = (256, 256),
        activation: str = "elu",
        num_time_frequencies: int = 16,
        control_output_clip: float | None = 1.0e4,
        dmerl_architecture: bool = False,
        dmerl_duplicate_raw_latent: bool = True,
        dmerl_actor_layer_norm: bool | None = None,
        dmerl_actor_residual: bool = False,
    ) -> None:
        super().__init__()
        if prior_std <= 0.0:
            raise ValueError(f"`prior_std` must be positive, got {prior_std}.")
        if diffusion_steps <= 0:
            raise ValueError(f"`diffusion_steps` must be positive, got {diffusion_steps}.")
        formulation_aliases = {
            "paper": "paper_vp",
            "vp": "paper_vp",
            "paper_vp": "paper_vp",
            "dmerl": "dmerl_langevin",
            "langevin": "dmerl_langevin",
            "dmerl_langevin": "dmerl_langevin",
        }
        requested_formulation = str(sde_formulation).lower()
        if requested_formulation not in formulation_aliases:
            raise ValueError(
                "`sde_formulation` must be 'paper_vp' or 'dmerl_langevin', "
                f"got {sde_formulation!r}."
            )
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.diffusion_steps = int(diffusion_steps)
        self.use_beta_diffusion = bool(use_beta_diffusion)
        self.kernel_family = "beta" if self.use_beta_diffusion else "gaussian"
        self.sde_formulation = formulation_aliases[requested_formulation]
        self.use_shared_transition_coefficient = bool(use_shared_transition_coefficient)
        self.independent_forward_diffusion_coefficients = bool(independent_forward_diffusion_coefficients)
        requested_dt_schedule = "auto" if dt_schedule is None else str(dt_schedule).lower()
        requested_dt_schedule = {
            # Preserve old manifests while reporting the neutral canonical name.
            "dime": "released_cosine",
            "dime_cosine": "released_cosine",
            "dime_cosine_squared": "released_cosine",
        }.get(requested_dt_schedule, requested_dt_schedule)
        if requested_dt_schedule == "auto":
            self.dt_schedule = (
                "cosine_squared"
                if self.sde_formulation == "dmerl_langevin"
                and self.use_shared_transition_coefficient
                else "explicit"
            )
        else:
            self.dt_schedule = requested_dt_schedule
        self.learn_dt = bool(learn_dt)
        self.per_step_dt = bool(per_step_dt)
        self.normalize_dt = bool(normalize_dt)
        self.learn_friction = bool(learn_friction)
        self.per_step_friction = bool(per_step_friction)
        self.learn_eta = bool(learn_eta)
        self.per_step_eta = bool(per_step_eta)
        self.learn_vp_beta = bool(learn_vp_beta)
        self.learn_beta_diffusion_schedule = bool(
            learn_beta_diffusion_schedule
        )
        self.learn_vp_dt = bool(learn_vp_dt)
        self.vp_auto_dt = bool(vp_auto_dt)
        self.vp_total_time = float(vp_total_time)
        self.learn_destination = bool(learn_destination)
        self.reuse_terminal_diffusion_coefficient = bool(reuse_terminal_diffusion_coefficient)
        if self.independent_forward_diffusion_coefficients:
            if self.sde_formulation != "dmerl_langevin" or self.use_beta_diffusion:
                raise ValueError(
                    "`independent_forward_diffusion_coefficients` requires Gaussian `dmerl_langevin` kernels."
                )
            if not self.learn_eta or not self.per_step_eta or self.learn_dt or self.learn_friction:
                raise ValueError(
                    "`independent_forward_diffusion_coefficients` requires `learn_eta: true`, "
                    "`per_step_eta: true`, `learn_dt: false`, and `learn_friction: false`."
                )
            if self.use_shared_transition_coefficient or self.reuse_terminal_diffusion_coefficient:
                raise ValueError(
                    "`independent_forward_diffusion_coefficients` cannot be combined with "
                    "`use_shared_transition_coefficient` or `reuse_terminal_diffusion_coefficient`."
                )
        self.dmerl_architecture = bool(dmerl_architecture)
        self.dmerl_duplicate_raw_latent = bool(
            dmerl_duplicate_raw_latent and self.dmerl_architecture and self.sde_formulation == "dmerl_langevin"
        )
        self.dmerl_actor_layer_norm = (
            self.dmerl_architecture
            if dmerl_actor_layer_norm is None
            else bool(dmerl_actor_layer_norm)
        )
        self.dmerl_actor_residual = bool(dmerl_actor_residual)
        if (self.dmerl_actor_layer_norm or self.dmerl_actor_residual) and not self.dmerl_architecture:
            raise ValueError(
                "`dmerl_actor_layer_norm` and `dmerl_actor_residual` require "
                "`dmerl_architecture: true`."
            )
        self.num_time_frequencies = int(num_time_frequencies)
        self.use_q_gradient_drift = False
        self.use_target_score_guidance = False
        self.use_prior_terminal_q_guidance = False
        self.langevin_guidance_schedule = "cosine"
        self.learn_langevin_guidance_schedule = False
        self.raw_langevin_guidance_increments: nn.Parameter | None = None
        self.q_gradient_clip = 1.0e2
        self.drift_output_clip = 1.0e4
        self.q_gradient_scale: QGradientScaleNetwork | None = None
        self._last_q_gradient_drift_metrics: dict[str, Tensor] = {}
        self._wpo_fisher_settings = {
            "delta_epsilon": 1.0e-6,
            "variance_epsilon": 1.0e-6,
            "diagonal_epsilon": 1.0e-8,
            "correlation_epsilon": 1.0e-5,
            "relative_damping": 1.0e-4,
            "determinant_epsilon": 1.0e-8,
            "max_preconditioner": 1.0e4,
        }
        self._last_wpo_fisher_metrics: dict[str, Tensor] = {}

        self.register_buffer("prior_mean", torch.zeros(action_dim))
        self.register_buffer("prior_scale", torch.full((action_dim,), float(prior_std)))
        for name, value in (
            ("beta_prior_alpha", beta_prior_alpha),
            ("beta_prior_beta", beta_prior_beta),
            ("beta_min_concentration", beta_min_concentration),
            ("beta_max_concentration", beta_max_concentration),
            ("beta_log_concentration_clip", beta_log_concentration_clip),
            ("beta_support_epsilon", beta_support_epsilon),
        ):
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"`{name}` must be finite and positive, got {value!r}.")
        if float(beta_max_concentration) <= 2.0 * float(beta_min_concentration):
            raise ValueError(
                "`beta_max_concentration` must exceed twice `beta_min_concentration`."
            )
        if float(beta_support_epsilon) >= 0.5:
            raise ValueError("`beta_support_epsilon` must be smaller than 0.5.")
        self.beta_min_concentration = float(beta_min_concentration)
        self.beta_max_concentration = float(beta_max_concentration)
        self.beta_log_concentration_clip = float(beta_log_concentration_clip)
        self.beta_support_epsilon = float(beta_support_epsilon)
        self.beta_diffusion_schedule = str(beta_diffusion_schedule).lower()
        self.register_buffer(
            "beta_prior_alpha",
            torch.full((action_dim,), float(beta_prior_alpha)),
        )
        self.register_buffer(
            "beta_prior_beta",
            torch.full((action_dim,), float(beta_prior_beta)),
        )
        beta_prior = DiagonalBeta(
            self.beta_prior_alpha,
            self.beta_prior_beta,
            support_epsilon=self.beta_support_epsilon,
        )
        initial_entropy = (
            beta_prior.entropy()
            if self.use_beta_diffusion
            else torch.tensor(
                0.5 * action_dim * math.log(2.0 * math.pi * math.e * float(prior_std) ** 2),
                dtype=torch.float32,
            )
        )
        self.register_buffer(
            "initial_prior_entropy",
            initial_entropy.detach().clone(),
            persistent=False,
        )

        if self.use_beta_diffusion:
            if self.learn_destination:
                raise ValueError(
                    "Bounded Beta diffusion requires a fixed prior and no "
                    "state-dependent destination network; set `learn_destination` "
                    "to false. The scalar retention "
                    "schedule can be learned separately with "
                    "`learn_beta_diffusion_schedule`."
                )
            if self.learn_dt or self.learn_friction or self.learn_eta or self.learn_vp_dt:
                raise ValueError(
                    "Bounded Beta diffusion uses `beta_diffusion_schedule`; set Gaussian schedule-learning "
                    "flags (`learn_dt`, `learn_friction`, `learn_eta`, `learn_vp_dt`) to false."
                )
            if self.reuse_terminal_diffusion_coefficient or self.use_shared_transition_coefficient:
                raise ValueError(
                    "Bounded Beta diffusion has one independent coefficient per edge; set "
                    "`reuse_terminal_diffusion_coefficient` and `use_shared_transition_coefficient` to false."
                )
            initial_beta_forward_retention = _beta_forward_retention_schedule(
                self.beta_diffusion_schedule,
                diffusion_steps=diffusion_steps,
            )
            if self.learn_beta_diffusion_schedule:
                # The last noising edge remains exactly equal to the prior
                # (rho_K = 0). The other edge retentions are independently
                # learned in (epsilon, 1-epsilon), so their cumulative product
                # is automatically a monotone data-to-prior schedule.
                self.beta_retention_epsilon = 1.0e-6
                nonterminal = initial_beta_forward_retention[:-1]
                unit_interval = (
                    (nonterminal - self.beta_retention_epsilon)
                    / (1.0 - 2.0 * self.beta_retention_epsilon)
                ).clamp(
                    torch.finfo(nonterminal.dtype).eps,
                    1.0 - torch.finfo(nonterminal.dtype).eps,
                )
                self.raw_beta_forward_retention = nn.Parameter(
                    torch.logit(unit_interval)
                )
            else:
                self.register_buffer(
                    "beta_forward_retention",
                    initial_beta_forward_retention,
                )
        elif self.learn_beta_diffusion_schedule:
            raise ValueError(
                "`learn_beta_diffusion_schedule` requires "
                "`use_beta_diffusion: true`."
            )
        elif self.sde_formulation == "paper_vp":
            if self.dt_schedule != "explicit":
                raise ValueError(
                    "`dt_schedule` belongs to `dmerl_langevin`; Paper VP "
                    "uses `vp_beta` and `vp_dt`."
                )
            if self.learn_vp_beta and self.learn_vp_dt:
                raise ValueError(
                    "`learn_vp_beta` and `learn_vp_dt` cannot both be true: "
                    "the kernels identify only their product beta_k * Delta_k."
                )
            if self.learn_dt or self.learn_friction or self.learn_eta:
                raise ValueError(
                    "`learn_dt`, `learn_friction`, and `learn_eta` belong to "
                    "`dmerl_langevin`; use `learn_vp_beta` or `learn_vp_dt` "
                    "with `paper_vp`."
                )
            if self.learn_destination:
                raise ValueError(
                    "The paper VP forward kernel has no learned destination network; set `learn_destination` to false."
                )
            if self.reuse_terminal_diffusion_coefficient:
                raise ValueError(
                    "`reuse_terminal_diffusion_coefficient` is an executable "
                    "DMERL compatibility option and is not valid for `paper_vp`."
                )
            beta_schedule = _vp_beta_schedule(
                vp_beta,
                beta_start=vp_beta_start,
                beta_end=vp_beta_end,
                diffusion_steps=diffusion_steps,
                action_dim=action_dim,
            )
            delta_t_schedule = _vp_dt_schedule(
                vp_dt,
                auto_dt=self.vp_auto_dt,
                total_time=self.vp_total_time,
                diffusion_steps=diffusion_steps,
            )
            if self.learn_vp_beta:
                # Each beta_k is an independent parameter.  Linear refers to
                # initialization only; sharing endpoint parameters would make
                # q_k and p_{k-1} share learnable parameters and violate the
                # paper's per-transition parameterization.
                self.raw_vp_beta = nn.Parameter(_inverse_softplus(beta_schedule))
            else:
                self.register_buffer("fixed_vp_beta", beta_schedule)
            if self.learn_vp_dt:
                self.raw_vp_dt = nn.Parameter(_inverse_softplus(delta_t_schedule))
            else:
                self.register_buffer("fixed_vp_dt", delta_t_schedule)
            noise_scale = float(prior_std if vp_noise_scale is None else vp_noise_scale)
            if not math.isfinite(noise_scale) or noise_scale <= 0.0:
                raise ValueError(f"`vp_noise_scale` must be finite and positive, got {vp_noise_scale}.")
            self.register_buffer(
                "vp_noise_scale",
                torch.tensor(noise_scale, dtype=torch.float32),
            )
        elif self.sde_formulation == "dmerl_langevin":
            if self.learn_eta and (self.learn_dt or self.learn_friction):
                raise ValueError(
                    "`learn_eta` directly parameterizes the identifiable "
                    "Langevin coefficient and cannot be combined with "
                    "`learn_dt` or `learn_friction`."
                )
            dt_schedule = _dmerl_dt_schedule(
                dt,
                schedule_type=self.dt_schedule,
                schedule_start=dt_schedule_start,
                schedule_end=dt_schedule_end,
                diffusion_steps=diffusion_steps,
                action_dim=action_dim,
            )
            friction_schedule = _positive_schedule(
                friction,
                diffusion_steps=diffusion_steps,
                action_dim=action_dim,
                name="friction",
            )
            if self.reuse_terminal_diffusion_coefficient or self.independent_forward_diffusion_coefficients:
                # Independent forward mode uses two K-row edge tables.
                # JAX clamps an out-of-bounds array index to its final element.
                # The executable DMERL implementation therefore reuses
                # coefficient K-1 for the destination kernel at index K.
                dt_schedule = dt_schedule[:-1]
                friction_schedule = friction_schedule[:-1]
            if self.normalize_dt:
                dt_normalizer = dt_schedule[: self.diffusion_steps].sum(
                    dim=0,
                    keepdim=True,
                )
                dt_schedule = _normalize_dmerl_dt(
                    dt_schedule,
                    diffusion_steps=self.diffusion_steps,
                )
                friction_schedule = friction_schedule / dt_normalizer
            if self.learn_dt and self.per_step_dt:
                self.raw_dt = nn.Parameter(_inverse_softplus(dt_schedule))
            elif self.learn_dt:
                base_dt = dt_schedule[0]
                self.raw_dt = nn.Parameter(_inverse_softplus(base_dt))
                self.register_buffer(
                    "dt_schedule_multiplier",
                    dt_schedule / base_dt,
                )
            else:
                self.register_buffer("fixed_dt", dt_schedule)
            if self.learn_friction and self.per_step_friction:
                self.raw_friction = nn.Parameter(_inverse_softplus(friction_schedule))
            elif self.learn_friction:
                base_friction = friction_schedule[0]
                self.raw_friction = nn.Parameter(_inverse_softplus(base_friction))
                self.register_buffer(
                    "friction_schedule_multiplier",
                    friction_schedule / base_friction,
                )
            else:
                self.register_buffer("fixed_friction", friction_schedule)
            if self.learn_eta:
                eta_schedule = dt_schedule / friction_schedule
                if self.per_step_eta:
                    self.raw_eta = nn.Parameter(_inverse_softplus(eta_schedule))
                    if self.independent_forward_diffusion_coefficients:
                        # Identical initialization with disjoint storage and optimizer state.
                        self.raw_forward_eta = nn.Parameter(self.raw_eta.detach().clone())
                else:
                    base_eta = eta_schedule[0]
                    self.raw_eta = nn.Parameter(_inverse_softplus(base_eta))
                    self.register_buffer(
                        "eta_schedule_multiplier",
                        eta_schedule / base_eta,
                    )

        control_network = DMERLControlNetwork if self.dmerl_architecture else DiffusionControlNetwork
        control_args = (
            (
                state_dim,
                action_dim,
                control_output_clip,
                self.dmerl_duplicate_raw_latent,
            )
            if self.dmerl_architecture
            else (
                state_dim,
                action_dim,
                diffusion_steps,
                hidden_dims,
                activation,
                num_time_frequencies,
                control_output_clip,
            )
        )
        control_kwargs = (
            {
                "hidden_dims": hidden_dims,
                "layer_norm": self.dmerl_actor_layer_norm,
                "residual": self.dmerl_actor_residual,
            }
            if self.dmerl_architecture
            else {}
        )
        control_kwargs["output_dim"] = 2 * action_dim if self.use_beta_diffusion else action_dim
        self.reverse_control = control_network(*control_args, **control_kwargs)
        self.destination_control = (
            control_network(*control_args, **control_kwargs)
            if self.sde_formulation == "dmerl_langevin" and learn_destination
            else None
        )

    def configure_q_gradient_drift(
        self,
        *,
        enabled: bool,
        use_target_score_guidance: bool = False,
        use_prior_terminal_q_guidance: bool = False,
        langevin_guidance_schedule: str = "cosine",
        learn_langevin_guidance_schedule: bool = False,
        q_gradient_clip: float = 1.0e2,
        drift_output_clip: float = 1.0e4,
    ) -> None:
        """Configure the DDS D.4.3 drift parameterization.

        ``q_gradient_clip`` is the elementwise inner clip and
        ``drift_output_clip`` is the elementwise outer clip. When
        ``use_target_score_guidance`` is enabled, the clipped feature is the
        temperature-rescaled target score
        ``alpha * grad_y log p(x | y) + grad_y Q(z, y)`` rather than only
        ``grad_y Q(z, y)``. ``use_prior_terminal_q_guidance`` instead supplies
        ``alpha * (1-lambda_k) * grad log prior + lambda_k * grad Q_K``. This
        preserves both target-score directions without dividing by a
        potentially tiny temperature. The scale branch and optional monotone
        schedule are created lazily so policies that do not use this
        parameterization retain their original architecture and checkpoints.
        """
        gradient_clip = float(q_gradient_clip)
        output_clip = float(drift_output_clip)
        if not math.isfinite(gradient_clip) or gradient_clip <= 0.0:
            raise ValueError(
                "`q_gradient_clip` must be finite and positive, "
                f"got {q_gradient_clip!r}."
            )
        if not math.isfinite(output_clip) or output_clip <= 0.0:
            raise ValueError(
                "`drift_output_clip` must be finite and positive, "
                f"got {drift_output_clip!r}."
            )
        self.q_gradient_clip = gradient_clip
        self.drift_output_clip = output_clip
        self.use_q_gradient_drift = bool(enabled)
        self.use_target_score_guidance = bool(use_target_score_guidance)
        self.use_prior_terminal_q_guidance = bool(
            use_prior_terminal_q_guidance
        )
        requested_schedule = str(langevin_guidance_schedule).lower()
        if requested_schedule not in {"linear", "cosine"}:
            raise ValueError(
                "`langevin_guidance_schedule` must be 'linear' or 'cosine', "
                f"got {langevin_guidance_schedule!r}."
            )
        self.langevin_guidance_schedule = requested_schedule
        self.learn_langevin_guidance_schedule = bool(
            learn_langevin_guidance_schedule
        )
        if self.use_target_score_guidance and not self.use_q_gradient_drift:
            raise ValueError(
                "`use_target_score_guidance` requires `use_q_gradient_drift`."
            )
        if self.use_prior_terminal_q_guidance and not self.use_q_gradient_drift:
            raise ValueError(
                "`use_prior_terminal_q_guidance` requires `use_q_gradient_drift`."
            )
        if self.use_target_score_guidance and self.use_prior_terminal_q_guidance:
            raise ValueError(
                "Local target-score and prior/terminal-Q guidance are mutually exclusive."
            )
        if self.use_prior_terminal_q_guidance and self.sde_formulation != "dmerl_langevin":
            raise ValueError(
                "Prior/terminal-Q Langevin guidance requires "
                "`sde_formulation: dmerl_langevin`."
            )
        if self.use_prior_terminal_q_guidance and self.use_beta_diffusion:
            raise ValueError(
                "Prior/terminal-Q Langevin guidance currently supports only Gaussian kernels."
            )
        if self.learn_langevin_guidance_schedule and not self.use_prior_terminal_q_guidance:
            raise ValueError(
                "`learn_langevin_guidance_schedule` requires "
                "`use_prior_terminal_q_guidance`."
            )
        if (
            self.use_prior_terminal_q_guidance
            and self.learn_langevin_guidance_schedule
            and self.raw_langevin_guidance_increments is None
            and self.diffusion_steps > 1
        ):
            initial_schedule = self._fixed_langevin_guidance_schedule(
                requested_schedule,
                device=self.prior_mean.device,
                dtype=self.prior_mean.dtype,
            )
            increments = initial_schedule.diff().clamp_min(1.0e-6)
            self.raw_langevin_guidance_increments = nn.Parameter(
                _inverse_softplus(increments)
            )
        if not self.use_q_gradient_drift or self.q_gradient_scale is not None:
            return
        scale = QGradientScaleNetwork(
            self.action_dim,
            self.diffusion_steps,
            self.num_time_frequencies,
            dmerl_architecture=self.dmerl_architecture,
        )
        reference = next(
            self.reverse_control.parameters(),
            self.prior_mean,
        )
        self.q_gradient_scale = scale.to(
            device=reference.device,
            dtype=reference.dtype,
        )

    def _fixed_langevin_guidance_schedule(
        self,
        schedule: str,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        if self.diffusion_steps == 1:
            return torch.ones(1, device=device, dtype=dtype)
        time = torch.linspace(
            0.0,
            1.0,
            self.diffusion_steps,
            device=device,
            dtype=dtype,
        )
        if schedule == "linear":
            return time
        return torch.sin(0.5 * math.pi * time).square()

    @property
    def prior_terminal_q_interpolation_schedule(self) -> Tensor:
        """Monotone prior-to-terminal-Q weights with exact endpoints."""
        if (
            not self.learn_langevin_guidance_schedule
            or self.raw_langevin_guidance_increments is None
        ):
            return self._fixed_langevin_guidance_schedule(
                self.langevin_guidance_schedule,
                device=self.prior_mean.device,
                dtype=self.prior_mean.dtype,
            )
        increments = functional.softplus(
            self.raw_langevin_guidance_increments
        ).clamp_min(1.0e-8)
        cumulative = torch.cat((increments.new_zeros(1), increments.cumsum(0)))
        return cumulative / cumulative[-1].clamp_min(1.0e-8)

    def _prior_terminal_q_weight(
        self,
        step: Tensor,
        reference: Tensor,
    ) -> Tensor:
        raw_indices = step.squeeze(-1)
        rounded_indices = raw_indices.round()
        if validate_tensor_values() and (not torch.equal(raw_indices, rounded_indices)):
            raise ValueError("Langevin guidance steps must be integer-valued.")
        indices = rounded_indices.long()
        if validate_tensor_values() and ((indices < 0).any() or (indices >= self.diffusion_steps).any()):
            raise ValueError(
                "Langevin guidance steps must lie in "
                f"[0, {self.diffusion_steps - 1}]."
            )
        schedule = self.prior_terminal_q_interpolation_schedule.to(
            device=reference.device,
            dtype=reference.dtype,
        )
        return schedule[indices].unsqueeze(-1)

    def configure_wpo_fisher_preconditioning(
        self,
        *,
        delta_epsilon: float = 1.0e-6,
        variance_epsilon: float = 1.0e-6,
        diagonal_epsilon: float = 1.0e-8,
        correlation_epsilon: float = 1.0e-5,
        relative_damping: float = 1.0e-4,
        determinant_epsilon: float = 1.0e-8,
        max_preconditioner: float = 1.0e4,
    ) -> None:
        """Configure the detached Gaussian-Fisher inverse used by WPO.

        The preconditioner is activated explicitly by the WPO score-loss
        call. Merely configuring it does not alter rollouts, analytic KLs,
        entropy updates, critic updates, or any other policy evaluation.
        """
        positive = {
            "delta_epsilon": delta_epsilon,
            "variance_epsilon": variance_epsilon,
            "diagonal_epsilon": diagonal_epsilon,
            "determinant_epsilon": determinant_epsilon,
            "max_preconditioner": max_preconditioner,
        }
        for name, value in positive.items():
            if isinstance(value, bool) or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"`fisher_{name}` must be finite and positive, got {value!r}.")
        if (
            isinstance(correlation_epsilon, bool)
            or not math.isfinite(float(correlation_epsilon))
            or not 0.0 < float(correlation_epsilon) < 1.0
        ):
            raise ValueError(
                "`fisher_correlation_epsilon` must be finite and in (0, 1)."
            )
        if (
            isinstance(relative_damping, bool)
            or not math.isfinite(float(relative_damping))
            or float(relative_damping) < 0.0
        ):
            raise ValueError(
                "`fisher_relative_damping` must be finite and non-negative."
            )
        self._wpo_fisher_settings = {
            **{name: float(value) for name, value in positive.items()},
            "correlation_epsilon": float(correlation_epsilon),
            "relative_damping": float(relative_damping),
        }

    @staticmethod
    def _gradient_proxy(value: Tensor, transformed_delta: Tensor) -> Tensor:
        """Keep ``value`` in the forward pass and replace its local Jacobian."""
        return value.detach() + transformed_delta

    def _wpo_fisher_coordinate_proxy(
        self,
        control: Tensor,
        coefficient: Tensor,
        latent: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Apply a detached inverse-Fisher VJP in kernel coordinates.

        For Paper VP the coordinates are ``(u, delta)`` with
        ``delta = beta_k Delta_k``. For executable DMERL they are ``(u, eta)``.
        When the coefficient is fixed, only the exact scalar ``F_uu`` inverse
        is used; no artificial coefficient pathway is introduced.
        """
        settings = self._wpo_fisher_settings
        coefficient_floor = settings["delta_epsilon"]
        variance_floor = settings["variance_epsilon"]
        diagonal_floor = settings["diagonal_epsilon"]
        detached_control = control.detach()
        detached_coefficient = coefficient.detach().clamp_min(coefficient_floor)

        if self.sde_formulation == "paper_vp":
            noise_variance = self.vp_noise_scale.detach().to(
                device=control.device,
                dtype=control.dtype,
            ).square().clamp_min(variance_floor)
            variance = (noise_variance * detached_coefficient).clamp_min(variance_floor)
            mean_coefficient_derivative = (
                0.5 * latent.detach() + noise_variance * detached_control
            )
            fisher_uu = variance
            fisher_cross = mean_coefficient_derivative
            fisher_coefficient = (
                mean_coefficient_derivative.square() / variance
                + 0.5 / detached_coefficient.square()
            )
        else:
            variance = (2.0 * detached_coefficient).clamp_min(variance_floor)
            mean_coefficient_derivative = (
                self.prior_drift(latent).detach() + detached_control
            )
            fisher_uu = (0.5 * detached_coefficient).clamp_min(diagonal_floor)
            fisher_cross = 0.5 * mean_coefficient_derivative
            fisher_coefficient = (
                0.5 * mean_coefficient_derivative.square() / detached_coefficient
                + 0.5 / detached_coefficient.square()
            )

        control_delta = control - detached_control
        if not coefficient.requires_grad:
            inverse_uu = fisher_uu.clamp_min(diagonal_floor).reciprocal()
            inverse_uu = inverse_uu.clamp_max(settings["max_preconditioner"])
            self._last_wpo_fisher_metrics = {
                "WPO/fisher_inverse_abs_max": inverse_uu.max().detach(),
                "WPO/fisher_correlation_abs_max": control.new_zeros(()),
                "WPO/fisher_spectral_cap_fraction": (
                    inverse_uu >= settings["max_preconditioner"]
                ).float().mean().detach(),
                "WPO/fisher_learned_coefficient": control.new_zeros(()),
            }
            return (
                self._gradient_proxy(control, inverse_uu * control_delta),
                coefficient,
            )

        fisher_uu = fisher_uu.clamp_min(diagonal_floor)
        fisher_coefficient = fisher_coefficient.clamp_min(diagonal_floor)
        diagonal_product_sqrt = torch.sqrt(fisher_uu * fisher_coefficient).clamp_min(diagonal_floor)
        correlation = fisher_cross / diagonal_product_sqrt
        correlation_limit = 1.0 - settings["correlation_epsilon"]
        correlation = correlation.clamp(-correlation_limit, correlation_limit)
        damped_diagonal = 1.0 + settings["relative_damping"]
        determinant = (
            damped_diagonal**2 - correlation.square()
        ).clamp_min(settings["determinant_epsilon"])

        inverse_uu = damped_diagonal / (determinant * fisher_uu)
        inverse_coefficient = damped_diagonal / (
            determinant * fisher_coefficient
        )
        inverse_cross = -correlation / (
            determinant * diagonal_product_sqrt
        )

        # Uniformly cap the 2x2 inverse's spectral norm. A common scale retains
        # symmetry and positive definiteness, unlike elementwise clipping.
        trace = inverse_uu + inverse_coefficient
        discriminant = torch.sqrt(
            (inverse_uu - inverse_coefficient).square()
            + 4.0 * inverse_cross.square()
        )
        largest_eigenvalue = 0.5 * (trace + discriminant)
        spectral_scale = (
            settings["max_preconditioner"]
            / largest_eigenvalue.clamp_min(diagonal_floor)
        ).clamp_max(1.0)
        inverse_uu = inverse_uu * spectral_scale
        inverse_cross = inverse_cross * spectral_scale
        inverse_coefficient = inverse_coefficient * spectral_scale

        coefficient_delta = coefficient - coefficient.detach()
        proxy_control_delta = (
            inverse_uu * control_delta
            + inverse_cross * coefficient_delta
        )
        proxy_coefficient_delta = (
            inverse_cross * control_delta
            + inverse_coefficient * coefficient_delta
        )
        self._last_wpo_fisher_metrics = {
            "WPO/fisher_inverse_abs_max": torch.maximum(
                inverse_uu.abs(),
                torch.maximum(inverse_cross.abs(), inverse_coefficient.abs()),
            ).max().detach(),
            "WPO/fisher_correlation_abs_max": correlation.abs().max().detach(),
            "WPO/fisher_spectral_cap_fraction": (spectral_scale < 1.0).float().mean().detach(),
            "WPO/fisher_learned_coefficient": control.new_ones(()),
        }
        return (
            self._gradient_proxy(control, proxy_control_delta),
            self._gradient_proxy(coefficient, proxy_coefficient_delta),
        )

    def wpo_fisher_metrics(self) -> dict[str, Tensor]:
        return dict(self._last_wpo_fisher_metrics)

    def parameterize_reverse_control(
        self,
        base_control: Tensor,
        step: Tensor,
        q_gradient: Tensor | None,
        *,
        forward_score: Tensor | None = None,
        prior_score: Tensor | None = None,
        temperature: Tensor | None = None,
    ) -> Tensor:
        """Apply clipped Q-only or score-bridge drift guidance."""
        if not self.use_q_gradient_drift:
            return base_control
        if q_gradient is None:
            raise RuntimeError(
                "Q-gradient drift guidance is enabled, but no Q gradient was supplied."
            )
        if q_gradient.shape != base_control.shape:
            raise ValueError(
                "Q-gradient and base-control shapes differ: "
                f"{tuple(q_gradient.shape)} and {tuple(base_control.shape)}."
            )
        if self.q_gradient_scale is None:
            raise RuntimeError("Q-gradient drift scale network was not initialized.")
        finite_q_gradient = torch.nan_to_num(
            q_gradient.detach(),
            nan=0.0,
            posinf=self.q_gradient_clip,
            neginf=-self.q_gradient_clip,
        )
        if self.use_prior_terminal_q_guidance:
            if prior_score is None or temperature is None:
                raise RuntimeError(
                    "Prior/terminal-Q drift guidance requires a prior score "
                    "and the current temperature."
                )
            if prior_score.shape != base_control.shape:
                raise ValueError(
                    "Prior-score and base-control shapes differ: "
                    f"{tuple(prior_score.shape)} and {tuple(base_control.shape)}."
                )
            finite_prior_score = torch.nan_to_num(
                prior_score.detach(),
                nan=0.0,
                posinf=self.q_gradient_clip,
                neginf=-self.q_gradient_clip,
            )
            safe_temperature = torch.nan_to_num(
                temperature.detach().to(
                    device=base_control.device,
                    dtype=base_control.dtype,
                ),
                nan=0.0,
                posinf=torch.finfo(base_control.dtype).max,
                neginf=0.0,
            ).clamp_min(0.0)
            interpolation = self._prior_terminal_q_weight(step, base_control)
            temperature_weighted_prior_score = torch.nan_to_num(
                safe_temperature * (1.0 - interpolation) * finite_prior_score,
                nan=0.0,
                posinf=self.q_gradient_clip,
                neginf=-self.q_gradient_clip,
            )
            guidance_gradient = torch.nan_to_num(
                temperature_weighted_prior_score
                + interpolation * finite_q_gradient,
                nan=0.0,
                posinf=self.q_gradient_clip,
                neginf=-self.q_gradient_clip,
            )
            finite_forward_score = torch.zeros_like(finite_q_gradient)
            temperature_weighted_forward_score = finite_forward_score
        elif self.use_target_score_guidance:
            if forward_score is None or temperature is None:
                raise RuntimeError(
                    "Target-score drift guidance requires a forward-kernel "
                    "score and the current temperature."
                )
            if forward_score.shape != base_control.shape:
                raise ValueError(
                    "Forward-score and base-control shapes differ: "
                    f"{tuple(forward_score.shape)} and {tuple(base_control.shape)}."
                )
            finite_forward_score = torch.nan_to_num(
                forward_score.detach(),
                nan=0.0,
                posinf=self.q_gradient_clip,
                neginf=-self.q_gradient_clip,
            )
            safe_temperature = torch.nan_to_num(
                temperature.detach().to(
                    device=base_control.device,
                    dtype=base_control.dtype,
                ),
                nan=0.0,
                posinf=torch.finfo(base_control.dtype).max,
                neginf=0.0,
            ).clamp_min(0.0)
            temperature_weighted_forward_score = torch.nan_to_num(
                safe_temperature * finite_forward_score,
                nan=0.0,
                posinf=self.q_gradient_clip,
                neginf=-self.q_gradient_clip,
            )
            guidance_gradient = torch.nan_to_num(
                temperature_weighted_forward_score + finite_q_gradient,
                nan=0.0,
                posinf=self.q_gradient_clip,
                neginf=-self.q_gradient_clip,
            )
            finite_prior_score = torch.zeros_like(finite_q_gradient)
            temperature_weighted_prior_score = finite_prior_score
            interpolation = finite_q_gradient.new_ones(
                (*finite_q_gradient.shape[:-1], 1)
            )
        else:
            finite_forward_score = torch.zeros_like(finite_q_gradient)
            temperature_weighted_forward_score = finite_forward_score
            finite_prior_score = finite_forward_score
            temperature_weighted_prior_score = finite_forward_score
            interpolation = finite_q_gradient.new_ones(
                (*finite_q_gradient.shape[:-1], 1)
            )
            guidance_gradient = finite_q_gradient
        clipped_gradient = guidance_gradient.clamp(
            -self.q_gradient_clip,
            self.q_gradient_clip,
        )
        scale = self.q_gradient_scale(step)
        unclipped_drift = base_control + scale * clipped_gradient
        drift = unclipped_drift.clamp(
            -self.drift_output_clip,
            self.drift_output_clip,
        )
        self._last_q_gradient_drift_metrics = {
            "Diffusion/q_gradient_abs_max": finite_q_gradient.abs().max().detach(),
            "Diffusion/q_gradient_clip_fraction": (
                finite_q_gradient.abs() > self.q_gradient_clip
            ).float().mean().detach(),
            "Diffusion/forward_score_abs_max": finite_forward_score.abs().max().detach(),
            "Diffusion/temperature_weighted_forward_score_abs_max": (
                temperature_weighted_forward_score.abs().max().detach()
            ),
            "Diffusion/prior_score_abs_max": finite_prior_score.abs().max().detach(),
            "Diffusion/temperature_weighted_prior_score_abs_max": (
                temperature_weighted_prior_score.abs().max().detach()
            ),
            "Diffusion/prior_terminal_q_interpolation_mean": (
                interpolation.mean().detach()
            ),
            "Diffusion/use_prior_terminal_q_guidance": base_control.new_full(
                (),
                float(self.use_prior_terminal_q_guidance)
            ),
            "Diffusion/learn_langevin_guidance_schedule": base_control.new_full(
                (),
                float(self.learn_langevin_guidance_schedule)
            ),
            "Diffusion/guidance_gradient_abs_max": guidance_gradient.abs().max().detach(),
            "Diffusion/guidance_gradient_clip_fraction": (
                guidance_gradient.abs() > self.q_gradient_clip
            ).float().mean().detach(),
            "Diffusion/use_target_score_guidance": base_control.new_full(
                (),
                float(self.use_target_score_guidance)
            ),
            "Diffusion/q_gradient_scale_abs_mean": scale.abs().mean().detach(),
            "Diffusion/drift_clip_fraction": (
                unclipped_drift.abs() > self.drift_output_clip
            ).float().mean().detach(),
        }
        return drift

    def q_gradient_drift_metrics(self) -> dict[str, Tensor]:
        return dict(self._last_q_gradient_drift_metrics)

    @property
    def dt(self) -> Tensor:
        if self.sde_formulation != "dmerl_langevin":
            raise RuntimeError("`dt` is available only for `dmerl_langevin`.")
        if not self.learn_dt:
            return self.fixed_dt
        learned = functional.softplus(self.raw_dt)
        schedule = learned if self.per_step_dt else learned.unsqueeze(0) * self.dt_schedule_multiplier
        if self.normalize_dt:
            schedule = _normalize_dmerl_dt(
                schedule,
                diffusion_steps=self.diffusion_steps,
            )
        return schedule

    @property
    def friction(self) -> Tensor:
        if self.sde_formulation != "dmerl_langevin":
            raise RuntimeError("`friction` is available only for `dmerl_langevin`.")
        if not self.learn_friction:
            return self.fixed_friction
        learned = functional.softplus(self.raw_friction)
        if self.per_step_friction:
            return learned
        return learned.unsqueeze(0) * self.friction_schedule_multiplier

    @property
    def eta(self) -> Tensor:
        if self.sde_formulation != "dmerl_langevin":
            raise RuntimeError("`eta` is available only for `dmerl_langevin`.")
        if self.learn_eta:
            learned = functional.softplus(self.raw_eta)
            if self.per_step_eta:
                return learned
            return learned.unsqueeze(0) * self.eta_schedule_multiplier
        return self.dt / self.friction

    @property
    def forward_eta(self) -> Tensor:
        """Forward/noising coefficients, indexed by edge in independent mode."""
        if self.independent_forward_diffusion_coefficients:
            return functional.softplus(self.raw_forward_eta)
        return self.eta

    @property
    def beta_retention(self) -> Tensor:
        """Current bounded-Beta edge retentions in forward/noising order."""
        if not self.use_beta_diffusion:
            raise RuntimeError(
                "`beta_retention` is available only for bounded Beta diffusion."
            )
        if not self.learn_beta_diffusion_schedule:
            return self.beta_forward_retention
        nonterminal = self.beta_retention_epsilon + (
            1.0 - 2.0 * self.beta_retention_epsilon
        ) * torch.sigmoid(self.raw_beta_forward_retention)
        return torch.cat((nonterminal, nonterminal.new_zeros((1, 1))), dim=0)

    @property
    def prior_entropy(self) -> Tensor:
        """Reference entropy used to initialize fixed entropy targets."""
        if self.use_beta_diffusion:
            return self.initial_prior_entropy
        return 0.5 * torch.log(
            2.0 * math.pi * math.e * self.prior_scale.square()
        ).sum()

    def prior_distribution(
        self,
        state_normalized: Tensor | None,
        *,
        reference: Tensor | None = None,
        batch_shape: Sequence[int] | None = None,
        detach_parameters: bool = False,
    ) -> DiagonalKernelDistribution:
        """Return ``nu_omega(. | s)`` or the configured fixed prior."""
        if self.use_beta_diffusion:
            if batch_shape is None:
                if state_normalized is None:
                    raise ValueError("`batch_shape` is required when no state tensor is supplied.")
                batch_shape = state_normalized.shape[:-1]
            device = self.beta_prior_alpha.device if reference is None else reference.device
            dtype = self.beta_prior_alpha.dtype if reference is None else reference.dtype
            alpha = self.beta_prior_alpha.to(device=device, dtype=dtype).expand(
                *batch_shape,
                self.action_dim,
            )
            beta = self.beta_prior_beta.to(device=device, dtype=dtype).expand_as(alpha)
            return DiagonalBeta(
                alpha,
                beta,
                support_epsilon=self.beta_support_epsilon,
            )
        if batch_shape is None:
            if state_normalized is None:
                raise ValueError("`batch_shape` is required when no state tensor is supplied.")
            batch_shape = state_normalized.shape[:-1]
        device = self.prior_mean.device if reference is None else reference.device
        dtype = self.prior_mean.dtype if reference is None else reference.dtype
        loc = self.prior_mean.to(device=device, dtype=dtype).expand(*batch_shape, self.action_dim)
        scale = self.prior_scale.to(device=device, dtype=dtype).expand_as(loc)
        return DiagonalGaussian(loc, scale)

    def conditional_prior_entropy(self, state_normalized: Tensor) -> Tensor:
        """Analytic ``H[nu_omega(. | s)]`` for each state in a batch."""
        return self.prior_distribution(
            state_normalized,
            reference=state_normalized,
        ).entropy()

    def distribution_from_parameters(
        self,
        first: Tensor,
        second: Tensor,
    ) -> DiagonalKernelDistribution:
        """Reconstruct this kernel family's distribution from stored tensors."""
        if self.use_beta_diffusion:
            return DiagonalBeta(
                first,
                second,
                support_epsilon=self.beta_support_epsilon,
            )
        return DiagonalGaussian(first, second)

    def distribution_kl_from_parameters(
        self,
        source_first: Tensor,
        source_second: Tensor,
        target_first: Tensor,
        target_second: Tensor,
    ) -> Tensor:
        if self.use_beta_diffusion:
            return diagonal_beta_kl(
                source_first,
                source_second,
                target_first,
                target_second,
            )
        return diagonal_gaussian_kl(
            source_first,
            source_second,
            target_first,
            target_second,
        )

    def _beta_edge_parameters(
        self,
        step: Tensor,
        conditioning_latent: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Moment-matched prior-preserving parameters for one Beta edge.

        The forward schedule is stored data-to-prior, whereas ``step`` is the
        generation order. The edge at generation step zero therefore uses the
        final forward coefficient, whose retention is exactly zero.
        """
        raw_indices = step.squeeze(-1)
        rounded_indices = raw_indices.round()
        if validate_tensor_values() and (not torch.equal(raw_indices, rounded_indices)):
            raise ValueError("Bounded Beta diffusion steps must be integer-valued.")
        indices = rounded_indices.long()
        if validate_tensor_values() and ((indices < 0).any() or (indices >= self.diffusion_steps).any()):
            raise ValueError(
                f"Bounded Beta diffusion steps must lie in [0, {self.diffusion_steps - 1}]."
            )
        forward_indices = self.diffusion_steps - 1 - indices
        retention = self.beta_retention.to(
            device=conditioning_latent.device,
            dtype=conditioning_latent.dtype,
        )[forward_indices]
        prior_alpha = self.beta_prior_alpha.to(
            device=conditioning_latent.device,
            dtype=conditioning_latent.dtype,
        )
        prior_beta = self.beta_prior_beta.to(
            device=conditioning_latent.device,
            dtype=conditioning_latent.dtype,
        )
        prior_total = prior_alpha + prior_beta
        prior_mean = prior_alpha / prior_total
        unit_latent = (0.5 * (conditioning_latent + 1.0)).clamp(
            self.beta_support_epsilon,
            1.0 - self.beta_support_epsilon,
        )
        mean = prior_mean + retention * (unit_latent - prior_mean)
        # Matching the stationary prior's first two moments gives
        # kappa_edge = kappa_prior / (1-rho^2). At rho=0 this is exactly the
        # configured prior; as rho approaches one the edge approaches identity.
        total = prior_total / (1.0 - retention.square()).clamp_min(
            torch.finfo(conditioning_latent.dtype).eps
        )
        total = total.clamp_max(self.beta_max_concentration)
        return mean, total, retention

    def _stabilize_beta_parameters(
        self,
        mean: Tensor,
        total: Tensor,
    ) -> tuple[Tensor, Tensor]:
        total = total.clamp(
            min=2.0 * self.beta_min_concentration,
            max=self.beta_max_concentration,
        )
        alpha = (mean * total).clamp_min(self.beta_min_concentration)
        beta = ((1.0 - mean) * total).clamp_min(self.beta_min_concentration)
        return alpha, beta

    @property
    def beta(self) -> Tensor:
        """Paper coefficient sequence ``beta_0, ..., beta_K``."""
        if self.sde_formulation != "paper_vp":
            raise RuntimeError("`beta` is available only for `paper_vp`.")
        if self.learn_vp_beta:
            return functional.softplus(self.raw_vp_beta)
        return self.fixed_vp_beta

    @property
    def vp_dt(self) -> Tensor:
        """Paper integration increments ``Delta_0, ..., Delta_K``."""
        if self.sde_formulation != "paper_vp":
            raise RuntimeError("`vp_dt` is available only for `paper_vp`.")
        if self.learn_vp_dt:
            return functional.softplus(self.raw_vp_dt)
        return self.fixed_vp_dt

    @property
    def vp_delta(self) -> Tensor:
        """Effective paper Euler coefficients ``delta_k = beta_k Delta_k``."""
        return self.beta * self.vp_dt

    def _coefficients(self, step: Tensor, reference: Tensor, *, forward: bool = False) -> tuple[Tensor, Tensor]:
        if self.sde_formulation != "dmerl_langevin":
            raise RuntimeError("`_coefficients` is the `dmerl_langevin` coefficient helper.")
        raw_indices = step.squeeze(-1)
        if validate_tensor_values() and (not torch.isfinite(raw_indices).all()):
            raise ValueError("Diffusion indices must be finite.")
        rounded_indices = raw_indices.round()
        if validate_tensor_values() and (not torch.equal(raw_indices, rounded_indices)):
            raise ValueError("Diffusion indices must be integer-valued; got at least one fractional index.")
        indices = rounded_indices.long()
        maximum_index = self.diffusion_steps - int(self.independent_forward_diffusion_coefficients)
        if validate_tensor_values() and ((indices < 0).any() or (indices > maximum_index).any()):
            raise ValueError(
                f"Diffusion indices must be in [0, {maximum_index}], got "
                f"[{indices.min().item()}, {indices.max().item()}]."
            )
        if self.reuse_terminal_diffusion_coefficient:
            indices = indices.clamp_max(self.diffusion_steps - 1)
        schedule = self.forward_eta if forward else self.eta
        eta = schedule.to(device=reference.device, dtype=reference.dtype)[indices]
        return eta, torch.sqrt(2.0 * eta)

    def _destination_coefficients(
        self,
        step: Tensor,
        reference: Tensor,
        *,
        detach_parameters: bool,
    ) -> tuple[Tensor, Tensor]:
        eta, scale = self._coefficients(step, reference, forward=True)
        if detach_parameters:
            eta = eta.detach()
            scale = scale.detach()
        return eta, scale

    def _vp_coefficients(
        self,
        diffusion_index: Tensor,
        reference: Tensor,
    ) -> tuple[Tensor, Tensor]:
        if self.sde_formulation != "paper_vp":
            raise RuntimeError("`_vp_coefficients` is available only for `paper_vp`.")
        raw_indices = diffusion_index.squeeze(-1)
        if validate_tensor_values() and (not torch.isfinite(raw_indices).all()):
            raise ValueError("Paper diffusion indices must be finite.")
        rounded_indices = raw_indices.round()
        if validate_tensor_values() and (not torch.equal(raw_indices, rounded_indices)):
            raise ValueError("Paper diffusion indices must be integer-valued; got at least one fractional index.")
        indices = rounded_indices.long()
        if validate_tensor_values() and ((indices < 0).any() or (indices > self.diffusion_steps).any()):
            raise ValueError(
                f"Paper diffusion indices must be in [0, {self.diffusion_steps}], "
                f"got [{indices.min().item()}, {indices.max().item()}]."
            )
        delta = self.vp_delta.to(
            device=reference.device,
            dtype=reference.dtype,
        )[indices]
        noise_scale = self.vp_noise_scale.to(
            device=reference.device,
            dtype=reference.dtype,
        )
        return delta, noise_scale * torch.sqrt(delta)

    def _destination_vp_coefficients(
        self,
        diffusion_index: Tensor,
        reference: Tensor,
        *,
        detach_parameters: bool,
    ) -> tuple[Tensor, Tensor]:
        delta, scale = self._vp_coefficients(diffusion_index, reference)
        if detach_parameters:
            delta = delta.detach()
            scale = scale.detach()
        return delta, scale

    def prior_drift(self, latent: Tensor) -> Tensor:
        mean = self.prior_mean.to(device=latent.device, dtype=latent.dtype)
        scale = self.prior_scale.to(device=latent.device, dtype=latent.dtype)
        return -(latent - mean) / scale.square()

    def prior_score(
        self,
        state_normalized: Tensor,
        latent: Tensor,
        *,
        detach_parameters: bool = False,
        prior: DiagonalKernelDistribution | None = None,
    ) -> Tensor:
        if prior is None:
            prior = self.prior_distribution(
                state_normalized,
                reference=latent,
                detach_parameters=detach_parameters,
            )
        if isinstance(prior, DiagonalBeta):
            unit = (0.5 * (latent + 1.0)).clamp(
                self.beta_support_epsilon,
                1.0 - self.beta_support_epsilon,
            )
            return 0.5 * (
                (prior.alpha - 1.0) / unit
                - (prior.beta - 1.0) / (1.0 - unit)
            )
        return -(latent - prior.loc) / prior.scale.square()

    def prior(
        self,
        batch_shape: Sequence[int],
        reference: Tensor | None = None,
        state_normalized: Tensor | None = None,
    ) -> DiagonalKernelDistribution:
        return self.prior_distribution(
            state_normalized,
            reference=reference,
            batch_shape=batch_shape,
        )

    def reverse_distribution(
        self,
        augmented: DiffusionAugmentedObservation,
        *,
        q_gradient: Tensor | None = None,
        forward_score: Tensor | None = None,
        prior_score: Tensor | None = None,
        temperature: Tensor | None = None,
        wpo_fisher_preconditioning: bool = False,
        precomputed_control: Tensor | None = None,
        prior: DiagonalKernelDistribution | None = None,
    ) -> DiagonalKernelDistribution:
        base_control = precomputed_control
        if base_control is None:
            base_control = self.reverse_control(
                augmented.actor_state_normalized,
                augmented.actor_latent_normalized,
                augmented.diffusion_index,
                augmented.latent,
            )
        if self.use_beta_diffusion:
            if wpo_fisher_preconditioning:
                raise ValueError(
                    "Gaussian Fisher preconditioning cannot be applied to bounded Beta kernels."
                )
            mean_control, log_concentration_control = base_control.split(
                self.action_dim,
                dim=-1,
            )
            mean_control = self.parameterize_reverse_control(
                mean_control,
                augmented.diffusion_index,
                q_gradient,
                forward_score=forward_score,
                prior_score=prior_score,
                temperature=temperature,
            )
            base_mean, base_total, retention = self._beta_edge_parameters(
                augmented.step,
                augmented.latent,
            )
            innovation_scale = torch.sqrt(
                (1.0 - retention.square()).clamp_min(
                    torch.finfo(augmented.latent.dtype).eps
                )
            )
            base_logit = torch.logit(
                base_mean.clamp(
                    self.beta_support_epsilon,
                    1.0 - self.beta_support_epsilon,
                )
            )
            mean = torch.sigmoid(base_logit + innovation_scale * mean_control)
            log_multiplier = (
                innovation_scale * log_concentration_control
            ).clamp(
                -self.beta_log_concentration_clip,
                self.beta_log_concentration_clip,
            )
            total = base_total * log_multiplier.exp()
            alpha, beta = self._stabilize_beta_parameters(mean, total)
            return DiagonalBeta(
                alpha,
                beta,
                support_epsilon=self.beta_support_epsilon,
            )
        control = self.parameterize_reverse_control(
            base_control,
            augmented.diffusion_index,
            q_gradient,
            forward_score=forward_score,
            prior_score=prior_score,
            temperature=temperature,
        )
        if self.sde_formulation == "paper_vp":
            delta, scale = self._vp_coefficients(
                augmented.diffusion_index,
                augmented.latent,
            )
            if wpo_fisher_preconditioning:
                control, delta = self._wpo_fisher_coordinate_proxy(
                    control,
                    delta,
                    augmented.latent,
                )
                scale = self.vp_noise_scale.to(
                    device=delta.device,
                    dtype=delta.dtype,
                ) * torch.sqrt(delta)
            noise_variance = self.vp_noise_scale.to(
                device=augmented.latent.device,
                dtype=augmented.latent.dtype,
            ).square()
            loc = (1.0 + 0.5 * delta) * augmented.latent + noise_variance * delta * control
        else:
            eta, scale = self._coefficients(
                augmented.step,
                augmented.latent,
            )
            if wpo_fisher_preconditioning:
                control, eta = self._wpo_fisher_coordinate_proxy(
                    control,
                    eta,
                    augmented.latent,
                )
                scale = torch.sqrt(2.0 * eta)
            loc = augmented.latent + eta * (self.prior_drift(augmented.latent) + control)
        return DiagonalGaussian(loc, scale.expand_as(loc))

    def probability_flow_ode_step(
        self,
        augmented: DiffusionAugmentedObservation,
        *,
        q_gradient: Tensor | None = None,
        forward_score: Tensor | None = None,
        prior_score: Tensor | None = None,
        temperature: Tensor | None = None,
    ) -> Tensor:
        """Apply the formulation-matched probability-flow ODE update.

        The prior remains stochastic, while every conditional transition is
        deterministic.  The standard probability-flow coefficient is 0.5.
        For Paper VP this halves only the learned score/control contribution;
        the reverse-time linear drift remains ``+beta*x/2``.
        """
        if self.use_beta_diffusion:
            raise ValueError(
                "The discrete bounded Beta kernel has no probability-flow ODE; "
                "use `diffusion_sampler: sde` or `diffusion_sampler: beta_mean`."
            )
        base_control = self.reverse_control(
            augmented.actor_state_normalized,
            augmented.actor_latent_normalized,
            augmented.diffusion_index,
            augmented.latent,
        )
        control = self.parameterize_reverse_control(
            base_control,
            augmented.diffusion_index,
            q_gradient,
            forward_score=forward_score,
            prior_score=prior_score,
            temperature=temperature,
        )
        if self.sde_formulation == "paper_vp":
            delta, _ = self._vp_coefficients(
                augmented.diffusion_index,
                augmented.latent,
            )
            noise_variance = self.vp_noise_scale.to(
                device=augmented.latent.device,
                dtype=augmented.latent.dtype,
            ).square()
            return (
                (1.0 + 0.5 * delta) * augmented.latent
                + 0.5 * noise_variance * delta * control
            )
        eta, _ = self._coefficients(augmented.step, augmented.latent)
        return augmented.latent + eta * (
            self.prior_drift(augmented.latent) + 0.5 * control
        )

    def dmerl_ode_step(
        self,
        augmented: DiffusionAugmentedObservation,
        *,
        q_gradient: Tensor | None = None,
        forward_score: Tensor | None = None,
        temperature: Tensor | None = None,
    ) -> Tensor:
        """Compatibility entry point for the executable-DMERL ODE."""
        if self.sde_formulation != "dmerl_langevin":
            raise ValueError(
                "The executable-DMERL ODE sampler is defined only for "
                "`sde_formulation: dmerl_langevin`; use "
                "`probability_flow_ode_step` for Paper VP."
            )
        return self.probability_flow_ode_step(
            augmented,
            q_gradient=q_gradient,
            forward_score=forward_score,
            temperature=temperature,
        )

    def destination_distribution(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
        *,
        detach_parameters: bool = False,
        q_gradient: Tensor | None = None,
        temperature: Tensor | None = None,
        precomputed_control: Tensor | None = None,
        prior: DiagonalKernelDistribution | None = None,
    ) -> DiagonalKernelDistribution:
        """Return ``p(x_i | x_{i+1}, s, i+1)``.

        The target ``x_i`` is deliberately not an input to the learned control.
        It is used only later as the value passed to ``distribution.log_prob``.
        """
        if self.use_beta_diffusion:
            mean, total, _ = self._beta_edge_parameters(
                augmented.step,
                next_latent,
            )
            if detach_parameters:
                mean = mean.detach()
                total = total.detach()
            alpha, beta = self._stabilize_beta_parameters(mean, total)
            return DiagonalBeta(
                alpha,
                beta,
                support_epsilon=self.beta_support_epsilon,
            )
        if self.sde_formulation == "paper_vp":
            # In endpoint mode, the paired forward density uses beta_(k-1).
            # Shared mode treats beta_k * Delta_k as the coefficient attached
            # to the complete transition edge.
            forward_index = (
                augmented.diffusion_index
                if self.use_shared_transition_coefficient
                else augmented.diffusion_index - 1
            )
            delta, scale = self._destination_vp_coefficients(
                forward_index,
                next_latent,
                detach_parameters=detach_parameters,
            )
            loc = (1.0 - 0.5 * delta) * next_latent
        else:
            next_step = augmented.step + 1
            coefficient_step = (
                augmented.step
                if self.use_shared_transition_coefficient or self.independent_forward_diffusion_coefficients
                else next_step
            )
            eta, scale = self._destination_coefficients(
                coefficient_step,
                next_latent,
                detach_parameters=detach_parameters,
            )
            if self.destination_control is None:
                control = torch.zeros_like(next_latent)
            else:
                normalized_next_latent = augmented.actor_latent_transform.normalize(next_latent)
                control_args = (
                    augmented.actor_state_normalized,
                    normalized_next_latent,
                    next_step,
                    next_latent,
                )
                if detach_parameters:
                    detached_parameters = {
                        name: parameter.detach()
                        for name, parameter in self.destination_control.named_parameters()
                    }
                    control = functional_call(
                        self.destination_control,
                        detached_parameters,
                        control_args,
                    )
                else:
                    control = self.destination_control(*control_args)
            loc = next_latent + eta * (self.prior_drift(next_latent) + control)
        return DiagonalGaussian(loc, scale.expand_as(loc))

    def coefficient_metrics(self) -> dict[str, Tensor]:
        """Detached scalar diagnostics suitable for runner logging."""
        if self.use_beta_diffusion:
            retention = self.beta_retention.detach()
            metrics = {
                "Diffusion/beta_retention_min": retention.min(),
                "Diffusion/beta_retention_mean": retention.mean(),
                "Diffusion/beta_retention_max": retention.max(),
                "Diffusion/beta_prior_alpha": self.beta_prior_alpha.detach().mean(),
                "Diffusion/beta_prior_beta": self.beta_prior_beta.detach().mean(),
            }
            metrics.update(
                {
                    f"Diffusion/beta_retention_forward_edge_{index}": value
                    for index, value in enumerate(retention.flatten())
                }
            )
            return metrics
        if self.sde_formulation == "paper_vp":
            beta = self.beta.detach()
            delta_t = self.vp_dt.detach()
            delta = self.vp_delta.detach()
            return {
                "Diffusion/beta_min": beta.min(),
                "Diffusion/beta_mean": beta.mean(),
                "Diffusion/beta_max": beta.max(),
                "Diffusion/dt_min": delta_t.min(),
                "Diffusion/dt_mean": delta_t.mean(),
                "Diffusion/dt_max": delta_t.max(),
                "Diffusion/delta_min": delta.min(),
                "Diffusion/delta_mean": delta.mean(),
                "Diffusion/delta_max": delta.max(),
            }
        eta = self.eta.detach()
        metrics = {
            "Diffusion/eta_min": eta.min(),
            "Diffusion/eta_mean": eta.mean(),
            "Diffusion/eta_max": eta.max(),
        }
        if self.independent_forward_diffusion_coefficients:
            forward_eta = self.forward_eta.detach()
            metrics.update({
                "Diffusion/forward_eta_min": forward_eta.min(),
                "Diffusion/forward_eta_mean": forward_eta.mean(),
                "Diffusion/forward_eta_max": forward_eta.max(),
                "Diffusion/forward_reverse_eta_abs_difference_mean": (forward_eta - eta).abs().mean(),
                "Diffusion/forward_reverse_eta_abs_difference_max": (forward_eta - eta).abs().max(),
            })
            for step in range(self.diffusion_steps):
                metrics[f"Diffusion/reverse_eta_step_{step}"] = eta[step].mean()
                metrics[f"Diffusion/forward_eta_step_{step}"] = forward_eta[step].mean()
        return metrics


class _DiffusionCriticBackbone(nn.Module):
    def __init__(
        self,
        state_dim: int,
        latent_input_dim: int,
        diffusion_steps: int,
        hidden_dims: Sequence[int],
        activation: str,
        num_time_frequencies: int,
    ) -> None:
        super().__init__()
        if not hidden_dims:
            raise ValueError("`critic_hidden_dims` must contain at least one layer.")
        self.time_embedding = FourierTimeEmbedding(diffusion_steps, num_time_frequencies)
        self.feature_dim = int(hidden_dims[-1])
        self.state_encoder = nn.Identity()
        self.network = MLP(
            state_dim + latent_input_dim + self.time_embedding.output_dim,
            self.feature_dim,
            list(hidden_dims[:-1]) or [self.feature_dim],
            activation,
        )

    def forward(self, state: Tensor, latents: Sequence[Tensor], step: Tensor) -> Tensor:
        state = self.state_encoder(state)
        return self.network(torch.cat((state, *latents, self.time_embedding(step)), dim=-1))


class _DMERLTwoLinearStack(nn.Module):
    """Two-linear LayerNorm/SiLU stack matching DMERL's critic FCNN blocks."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        width: int = 512,
        input_activation: bool = False,
    ) -> None:
        super().__init__()
        self.input_activation = nn.SiLU() if input_activation else nn.Identity()
        self.input_layer = nn.Linear(input_dim, width)
        self.normalization = nn.LayerNorm(width)
        self.activation = nn.SiLU()
        self.output_layer = nn.Linear(width, output_dim)

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.input_activation(inputs)
        hidden = self.activation(self.normalization(self.input_layer(hidden)))
        return self.output_layer(hidden)


class _DMERLCriticBackbone(nn.Module):
    """DMERL critic encoder with the paper-correct latent conditioning."""

    def __init__(
        self,
        state_dim: int,
        latent_input_dim: int,
        hidden_dims: Sequence[int],
    ) -> None:
        super().__init__()
        hidden_dims = tuple(int(width) for width in hidden_dims)
        if not hidden_dims or any(width <= 0 for width in hidden_dims):
            raise ValueError("`critic_hidden_dims` must contain only positive widths.")
        if len(hidden_dims) > 2:
            raise ValueError(
                "DMERL critics use a two-linear backbone; "
                "`critic_hidden_dims` must contain one or two widths."
            )
        self.hidden_width = hidden_dims[0]
        self.feature_dim = hidden_dims[-1]
        self.state_encoder = nn.Identity()
        self.time_embedding = DMERLTimeEmbedding(max_frequency=50.0)
        self.network = _DMERLTwoLinearStack(
            state_dim + latent_input_dim + self.time_embedding.output_dim,
            self.feature_dim,
            width=self.hidden_width,
        )

    def forward(self, state: Tensor, latents: Sequence[Tensor], step: Tensor) -> Tensor:
        state = self.state_encoder(state)
        return self.network(torch.cat((state, *latents, self.time_embedding(step)), dim=-1))


class _DMERLHLGaussHead(nn.Module):
    """Two-linear DMERL head terminating in the repository's HL-Gauss layer."""

    def __init__(
        self,
        input_dim: int,
        *,
        hidden_width: int,
        num_bins: int,
        vmin: float,
        vmax: float,
    ) -> None:
        super().__init__()
        self.input_activation = nn.SiLU()
        self.hidden = nn.Linear(input_dim, hidden_width)
        self.normalization = nn.LayerNorm(hidden_width)
        self.activation = nn.SiLU()
        self.output = HLGaussLayer(
            hidden_width,
            min_value=vmin,
            max_value=vmax,
            num_bins=num_bins,
            sigma=0.75,
            offset_mult=40.0,
        )

    @property
    def transform(self) -> Any:
        return self.output.transform

    def forward(
        self,
        inputs: Tensor,
        *,
        return_logits: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        hidden = self.input_activation(inputs)
        hidden = self.activation(self.normalization(self.hidden(hidden)))
        return self.output(hidden, return_logits=return_logits)

    def embed_targets(self, targets: Tensor) -> Tensor:
        return self.output.embed_targets(targets)

    def update_value_range(self, vmin: float, vmax: float) -> None:
        self.output.update_value_range(vmin, vmax)


def _make_dmerl_value_head(
    output_type: str,
    *,
    input_dim: int,
    hidden_width: int,
    num_bins: int,
    vmin: float,
    vmax: float,
) -> nn.Module:
    if output_type == "hl_gauss":
        return _DMERLHLGaussHead(
            input_dim,
            hidden_width=hidden_width,
            num_bins=num_bins,
            vmin=vmin,
            vmax=vmax,
        )
    return _DMERLTwoLinearStack(
        input_dim,
        1,
        width=hidden_width,
        input_activation=True,
    )


class DiffusionValueCritic(nn.Module):
    """Scalar or HL-Gauss value critic on an augmented state."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        diffusion_steps: int,
        *,
        hidden_dims: Sequence[int],
        activation: str,
        output_type: str,
        num_bins: int,
        vmin: float,
        vmax: float,
        num_time_frequencies: int,
        auxiliary_heads: bool,
        dmerl_architecture: bool = False,
    ) -> None:
        super().__init__()
        if output_type == "clipped_mse":
            output_type = "scalar"
        if output_type not in {"scalar", "hl_gauss"}:
            raise ValueError(f"Unknown value output type {output_type!r}.")
        self.output_type = output_type
        self.dmerl_architecture = bool(dmerl_architecture)
        self.backbone = (
            _DMERLCriticBackbone(state_dim, action_dim, hidden_dims)
            if self.dmerl_architecture
            else _DiffusionCriticBackbone(
                state_dim,
                action_dim,
                diffusion_steps,
                hidden_dims,
                activation,
                num_time_frequencies,
            )
        )
        if self.dmerl_architecture:
            self.value_head = _make_dmerl_value_head(
                output_type,
                input_dim=self.backbone.feature_dim,
                hidden_width=self.backbone.hidden_width,
                num_bins=num_bins,
                vmin=vmin,
                vmax=vmax,
            )
        elif output_type == "hl_gauss":
            self.value_head: nn.Module = HLGaussLayer(
                self.backbone.feature_dim,
                min_value=vmin,
                max_value=vmax,
                num_bins=num_bins,
                sigma=0.75,
                offset_mult=40.0,
            )
        else:
            self.value_head = nn.Linear(self.backbone.feature_dim, 1)
        self.auxiliary_heads = bool(auxiliary_heads)
        if self.auxiliary_heads:
            if self.dmerl_architecture:
                self.auxiliary_prediction = _DMERLTwoLinearStack(
                    self.backbone.feature_dim,
                    2 * self.backbone.feature_dim + 1,
                    width=self.backbone.hidden_width,
                    input_activation=True,
                )
            else:
                self.reward_head = nn.Linear(self.backbone.feature_dim, 1)
                self.next_feature_head = nn.Linear(
                    self.backbone.feature_dim,
                    self.backbone.feature_dim,
                )
                self.next_diffusion_feature_head = nn.Linear(
                    self.backbone.feature_dim,
                    self.backbone.feature_dim,
                )

    def encode(self, augmented: DiffusionAugmentedObservation) -> Tensor:
        """Return critic features without running value or prediction heads."""
        return self.backbone(
            augmented.critic_state_normalized,
            (augmented.critic_latent_normalized,),
            augmented.diffusion_index,
        )

    def evaluate(
        self, augmented: DiffusionAugmentedObservation, *, compute_auxiliary: bool = True
    ) -> DiffusionValueEvaluation:
        features = self.encode(augmented)
        logits = None
        if self.output_type == "hl_gauss":
            value, logits = self.value_head(features, return_logits=True)
            value = value.unsqueeze(-1)
        else:
            value = self.value_head(features)
        if self.auxiliary_heads and compute_auxiliary:
            if self.dmerl_architecture:
                predictions = self.auxiliary_prediction(features)
                predicted_reward = predictions[..., :1]
                predicted_next_features = predictions[..., 1 : 1 + self.backbone.feature_dim]
                predicted_next_diffusion_features = predictions[..., 1 + self.backbone.feature_dim :]
            else:
                predicted_reward = self.reward_head(features)
                predicted_next_features = self.next_feature_head(features)
                predicted_next_diffusion_features = self.next_diffusion_feature_head(features)
        else:
            predicted_reward = None
            predicted_next_features = None
            predicted_next_diffusion_features = None
        return DiffusionValueEvaluation(
            value=value,
            logits=logits,
            features=features,
            predicted_reward=predicted_reward,
            predicted_next_features=predicted_next_features,
            predicted_next_diffusion_features=predicted_next_diffusion_features,
        )

    def embed_targets(self, targets: Tensor) -> Tensor:
        if self.output_type != "hl_gauss":
            raise RuntimeError("HL-Gauss targets are only available for an HL-Gauss value critic.")
        return self.value_head.embed_targets(targets.squeeze(-1))


class DiffusionQCritic(nn.Module):
    """Scalar or HL-Gauss action-value critic ``Q(s, i, x_{i+1})``."""

    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        diffusion_steps: int,
        *,
        hidden_dims: Sequence[int],
        activation: str,
        output_type: str,
        num_bins: int,
        vmin: float,
        vmax: float,
        num_time_frequencies: int,
        auxiliary_heads: bool,
        dmerl_architecture: bool = False,
    ) -> None:
        super().__init__()
        if output_type == "clipped_mse":
            output_type = "scalar"
        if output_type not in {"scalar", "hl_gauss"}:
            raise ValueError(f"Unknown Q output type {output_type!r}.")
        self.output_type = output_type
        self.dmerl_architecture = bool(dmerl_architecture)
        self.backbone = (
            _DMERLCriticBackbone(state_dim, action_dim, hidden_dims)
            if self.dmerl_architecture
            else _DiffusionCriticBackbone(
                state_dim,
                action_dim,
                diffusion_steps,
                hidden_dims,
                activation,
                num_time_frequencies,
            )
        )
        if self.dmerl_architecture:
            self.value_head = _make_dmerl_value_head(
                output_type,
                input_dim=self.backbone.feature_dim,
                hidden_width=self.backbone.hidden_width,
                num_bins=num_bins,
                vmin=vmin,
                vmax=vmax,
            )
        elif output_type == "hl_gauss":
            self.value_head: nn.Module = HLGaussLayer(
                self.backbone.feature_dim,
                min_value=vmin,
                max_value=vmax,
                num_bins=num_bins,
                sigma=0.75,
                offset_mult=40.0,
            )
        else:
            self.value_head = nn.Linear(self.backbone.feature_dim, 1)
        self.auxiliary_heads = bool(auxiliary_heads)
        if self.auxiliary_heads:
            if self.dmerl_architecture:
                self.auxiliary_prediction = _DMERLTwoLinearStack(
                    self.backbone.feature_dim,
                    2 * self.backbone.feature_dim + 1,
                    width=self.backbone.hidden_width,
                    input_activation=True,
                )
            else:
                self.reward_head = nn.Linear(self.backbone.feature_dim, 1)
                self.next_feature_head = nn.Linear(
                    self.backbone.feature_dim,
                    self.backbone.feature_dim,
                )
                self.next_diffusion_feature_head = nn.Linear(
                    self.backbone.feature_dim,
                    self.backbone.feature_dim,
                )

    def encode(self, augmented: DiffusionAugmentedObservation, critic_action: Tensor) -> Tensor:
        """Return critic features without running value or prediction heads."""
        return self.backbone(
            augmented.critic_state_normalized,
            (critic_action,),
            augmented.diffusion_index,
        )

    def evaluate(
        self,
        augmented: DiffusionAugmentedObservation,
        critic_action: Tensor,
        *,
        compute_auxiliary: bool = True,
    ) -> DiffusionValueEvaluation:
        features = self.encode(augmented, critic_action)
        logits = None
        if self.output_type == "hl_gauss":
            value, logits = self.value_head(features, return_logits=True)
            value = value.unsqueeze(-1)
        else:
            value = self.value_head(features)
        if self.auxiliary_heads and compute_auxiliary:
            if self.dmerl_architecture:
                predictions = self.auxiliary_prediction(features)
                predicted_reward = predictions[..., :1]
                predicted_next_features = predictions[..., 1 : 1 + self.backbone.feature_dim]
                predicted_next_diffusion_features = predictions[..., 1 + self.backbone.feature_dim :]
            else:
                predicted_reward = self.reward_head(features)
                predicted_next_features = self.next_feature_head(features)
                predicted_next_diffusion_features = self.next_diffusion_feature_head(features)
        else:
            predicted_reward = None
            predicted_next_features = None
            predicted_next_diffusion_features = None
        return DiffusionValueEvaluation(
            value=value,
            logits=logits,
            features=features,
            predicted_reward=predicted_reward,
            predicted_next_features=predicted_next_features,
            predicted_next_diffusion_features=predicted_next_diffusion_features,
        )

    def forward(
        self,
        augmented: DiffusionAugmentedObservation,
        critic_action: Tensor,
        *,
        return_logits: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        evaluation = self.evaluate(augmented, critic_action, compute_auxiliary=False)
        if return_logits:
            if evaluation.logits is None:
                raise RuntimeError("A scalar Q critic does not produce categorical logits.")
            return evaluation.value, evaluation.logits
        return evaluation.value

    def embed_targets(self, targets: Tensor) -> Tensor:
        if self.output_type != "hl_gauss":
            raise RuntimeError("HL-Gauss targets are only available for an HL-Gauss Q critic.")
        return self.value_head.embed_targets(targets.squeeze(-1))


class DiffusionPolicy(nn.Module):
    """Runner-compatible feed-forward diffusion policy and critic."""

    is_recurrent: bool = False
    distribution_type: str = "diffusion"
    action_lower_bound: float = -1.0
    action_upper_bound: float = 1.0

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        *,
        critic_kind: str = "value",
        actor_obs_normalization: bool = True,
        critic_obs_normalization: bool = True,
        actor_latent_normalization: bool | None = None,
        critic_latent_normalization: bool | None = None,
        normalization_epsilon: float = 1.0e-8,
        stackcube_permutation_invariant: bool = False,
        actor_hidden_dims: Sequence[int] = (256, 256, 256),
        critic_hidden_dims: Sequence[int] = (256, 256),
        activation: str = "elu",
        action_chunk_size: int = 1,
        diffusion_steps: int = 8,
        diff_steps: int | None = None,
        prior_std: float = 2.2,
        init_std: float | None = None,
        use_beta_diffusion: bool = False,
        beta_prior_alpha: float = 2.0,
        beta_prior_beta: float = 2.0,
        beta_diffusion_schedule: str = "cosine",
        learn_beta_diffusion_schedule: bool = False,
        beta_min_concentration: float = 1.0,
        beta_max_concentration: float = 1.0e4,
        beta_log_concentration_clip: float = 5.0,
        beta_support_epsilon: float = 1.0e-6,
        sde_formulation: str = "paper_vp",
        vp_beta: float | Sequence[float] | Tensor | None = None,
        vp_beta_start: float | Sequence[float] | Tensor = 0.1,
        vp_beta_end: float | Sequence[float] | Tensor = 1.0,
        learn_vp_beta: bool = True,
        learn_betas: bool | None = None,
        vp_auto_dt: bool = True,
        vp_total_time: float = 1.0,
        vp_dt: float | Sequence[float] | Tensor | None = None,
        learn_vp_dt: bool = False,
        vp_noise_scale: float | None = None,
        dt: float | Sequence[float] | Tensor = 0.01,
        dt_schedule: str | None = "auto",
        dt_schedule_start: float = 0.125,
        dt_schedule_end: float = 0.02125,
        normalize_dt: bool = True,
        friction: float | Sequence[float] | Tensor = 0.4,
        learn_dt: bool = False,
        per_step_dt: bool = True,
        learn_friction: bool = False,
        per_step_friction: bool = False,
        learn_eta: bool = False,
        per_step_eta: bool = True,
        learn_destination: bool = False,
        learn_backward: bool | None = None,
        reuse_terminal_diffusion_coefficient: bool = False,
        use_shared_transition_coefficient: bool = False,
        independent_forward_diffusion_coefficients: bool = False,
        num_time_frequencies: int = 16,
        control_output_clip: float | None = 1.0e4,
        final_action_clip: float | None = None,
        final_action_transform: str = "tanh_clip",
        final_action_erf_scale: float = math.sqrt(math.pi) / 2.0,
        final_action_smooth_box_bound: float = 1.2,
        final_action_smooth_box_temperature: float = 0.1,
        use_soft_box_action_barrier: bool = False,
        soft_box_action_bound: float = 1.2,
        soft_box_action_temperature: float = 0.1,
        soft_box_action_penalty_coef: float = 1.0,
        dmerl_architecture: bool = False,
        dmerl_duplicate_raw_latent: bool = True,
        dmerl_actor_layer_norm: bool | None = None,
        dmerl_actor_residual: bool = False,
        value_output_type: str = "hl_gauss",
        q_output_type: str = "hl_gauss",
        num_critic_bins: int = 301,
        vmin: float = -10.0,
        vmax: float = 10.0,
        critic_auxiliary_heads: bool = False,
        init_alpha_temp: float = 0.1,
        min_alpha_temp: float = 1.0e-20,
        init_alpha_kl: float = 0.1,
        init_alpha_forward_kernel_kl: float | None = None,
        init_alpha_prior_kl: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if "q_include_current_latent" in kwargs:
            raise ValueError(
                "`q_include_current_latent` has been removed; diffusion Q critics "
                "always use Q(s, i, y_i) and omit the current latent."
            )
        del kwargs  # Algorithm-specific configuration is intentionally accepted.
        if diff_steps is not None:
            diffusion_steps = diff_steps
        if init_std is not None:
            prior_std = init_std
        if learn_betas is not None:
            learn_vp_beta = bool(learn_betas)
        if learn_backward is not None:
            learn_destination = learn_backward
        if isinstance(action_chunk_size, bool) or int(action_chunk_size) != action_chunk_size:
            raise ValueError(
                f"`action_chunk_size` must be a positive integer, got {action_chunk_size!r}."
            )
        action_chunk_size = int(action_chunk_size)
        if action_chunk_size < 1:
            raise ValueError(
                f"`action_chunk_size` must be a positive integer, got {action_chunk_size}."
            )
        if int(num_actions) % action_chunk_size != 0:
            raise ValueError(
                "The policy action dimension must be divisible by `action_chunk_size`: "
                f"{num_actions} % {action_chunk_size} != 0."
            )
        # An algorithm may supply its own default after policy construction.
        # Remember explicit values so archived configurations remain reproducible.
        self._final_action_clip_was_explicit = final_action_clip is not None
        final_action_clip = 1.0 if final_action_clip is None else float(final_action_clip)
        if not math.isfinite(final_action_clip) or final_action_clip <= 0.0 or final_action_clip > 1.0:
            raise ValueError(f"`final_action_clip` must be finite and in (0, 1], got {final_action_clip!r}.")
        final_action_aliases = {
            "raw": "raw_clip",
            "clip": "raw_clip",
            "raw_clip": "raw_clip",
            "tanh": "tanh_clip",
            "tanh_clip": "tanh_clip",
            "erf": "erf",
            "erf_clip": "erf",
            "smooth_box": "smooth_box",
            "smooth_box_clip": "smooth_box",
        }
        requested_final_transform = str(final_action_transform).lower()
        if requested_final_transform not in final_action_aliases:
            raise ValueError(
                "`final_action_transform` must be 'raw_clip', 'tanh_clip', "
                f"'erf', or 'smooth_box', got {final_action_transform!r}."
            )
        resolved_final_transform = final_action_aliases[requested_final_transform]
        final_action_erf_scale = float(final_action_erf_scale)
        final_action_smooth_box_bound = float(
            final_action_smooth_box_bound
        )
        final_action_smooth_box_temperature = float(
            final_action_smooth_box_temperature
        )
        if (
            not math.isfinite(final_action_erf_scale)
            or final_action_erf_scale <= 0.0
        ):
            raise ValueError(
                "`final_action_erf_scale` must be finite and positive, got "
                f"{final_action_erf_scale}."
            )
        if (
            not math.isfinite(final_action_smooth_box_bound)
            or final_action_smooth_box_bound <= 0.0
        ):
            raise ValueError(
                "`final_action_smooth_box_bound` must be finite and positive, "
                f"got {final_action_smooth_box_bound}."
            )
        if (
            not math.isfinite(final_action_smooth_box_temperature)
            or final_action_smooth_box_temperature <= 0.0
        ):
            raise ValueError(
                "`final_action_smooth_box_temperature` must be finite and "
                f"positive, got {final_action_smooth_box_temperature}."
            )
        use_beta_diffusion = bool(use_beta_diffusion)
        use_soft_box_action_barrier = bool(use_soft_box_action_barrier)
        if use_beta_diffusion and resolved_final_transform != "raw_clip":
            raise ValueError(
                "Bounded Beta diffusion already produces actions in (-1, 1); "
                "set `final_action_transform: raw_clip`."
            )
        soft_box_action_bound = float(soft_box_action_bound)
        soft_box_action_temperature = float(soft_box_action_temperature)
        soft_box_action_penalty_coef = float(soft_box_action_penalty_coef)
        if use_soft_box_action_barrier:
            if use_beta_diffusion:
                raise ValueError(
                    "The Gaussian soft-box action barrier must not be combined "
                    "with already-bounded Beta diffusion."
                )
            if resolved_final_transform != "raw_clip":
                raise ValueError(
                    "The soft-box action barrier requires clipped raw actions; "
                    "set `final_action_transform: raw_clip`."
                )
            if (
                not math.isfinite(soft_box_action_bound)
                or soft_box_action_bound < final_action_clip
            ):
                raise ValueError(
                    "`soft_box_action_bound` must be finite and at least "
                    f"`final_action_clip` ({final_action_clip}), got "
                    f"{soft_box_action_bound}."
                )
            if (
                not math.isfinite(soft_box_action_temperature)
                or soft_box_action_temperature <= 0.0
            ):
                raise ValueError(
                    "`soft_box_action_temperature` must be finite and positive, "
                    f"got {soft_box_action_temperature}."
                )
            if (
                not math.isfinite(soft_box_action_penalty_coef)
                or soft_box_action_penalty_coef <= 0.0
            ):
                raise ValueError(
                    "`soft_box_action_penalty_coef` must be finite and positive, "
                    f"got {soft_box_action_penalty_coef}."
                )
        if (
            not use_beta_diffusion
            and not use_soft_box_action_barrier
            and resolved_final_transform
            not in {"tanh_clip", "erf", "smooth_box"}
        ):
            raise ValueError(
                "Gaussian diffusion requires a smooth bounded final-action "
                "transform (`tanh_clip`, `erf`, or `smooth_box`) so the "
                "environment always receives bounded diffusion actions."
            )
        if critic_kind not in {"value", "q", "both"}:
            raise ValueError(f"Unknown critic kind {critic_kind!r}; expected 'value', 'q', or 'both'.")
        resolved_init_alpha_forward_kernel_kl = (
            float(init_alpha_kl)
            if init_alpha_forward_kernel_kl is None
            else float(init_alpha_forward_kernel_kl)
        )
        resolved_init_alpha_prior_kl = (
            float(init_alpha_kl)
            if init_alpha_prior_kl is None
            else float(init_alpha_prior_kl)
        )
        for name, value in (
            ("init_alpha_temp", init_alpha_temp),
            ("min_alpha_temp", min_alpha_temp),
            ("init_alpha_kl", init_alpha_kl),
            (
                "init_alpha_forward_kernel_kl",
                resolved_init_alpha_forward_kernel_kl,
            ),
            ("init_alpha_prior_kl", resolved_init_alpha_prior_kl),
        ):
            if not math.isfinite(float(value)) or value <= 0.0:
                raise ValueError(f"`{name}` must be finite and positive, got {value}.")
        if float(init_alpha_temp) < float(min_alpha_temp):
            raise ValueError(
                "`init_alpha_temp` must be greater than or equal to "
                f"`min_alpha_temp`, got {init_alpha_temp} < {min_alpha_temp}."
            )

        self.obs_groups = obs_groups
        self.num_actions = int(num_actions)
        self.action_chunk_size = action_chunk_size
        self.environment_action_dim = self.num_actions // self.action_chunk_size
        self.diffusion_steps = int(diffusion_steps)
        self.critic_kind = critic_kind
        self.dmerl_architecture = bool(dmerl_architecture)
        self.final_action_clip = final_action_clip
        self.final_action_transform = resolved_final_transform
        self.final_action_erf_scale = final_action_erf_scale
        self.final_action_smooth_box_bound = final_action_smooth_box_bound
        self.final_action_smooth_box_temperature = (
            final_action_smooth_box_temperature
        )
        self.include_action_transform_jacobian = False
        self.use_beta_diffusion = use_beta_diffusion
        self.use_soft_box_action_barrier = use_soft_box_action_barrier
        self.soft_box_action_bound = soft_box_action_bound
        self.soft_box_action_temperature = soft_box_action_temperature
        self.soft_box_action_penalty_coef = soft_box_action_penalty_coef
        # The legacy/unbounded reward path can decompose the critic as
        # Q_base(s, clip(x)) - B(x). A bounded task-plus-box reward is not
        # additively separable, so its Q critic must learn the shaped return
        # directly from the raw latent.
        self._soft_box_q_mode = "analytic_clipped"
        # The barrier coefficient is specified in raw environment-reward
        # units. Algorithms update this derived scale whenever optional reward
        # normalization changes the units used by the critic.
        self._soft_box_reward_scale = 1.0
        self.num_critic_bins = int(num_critic_bins)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.actor_obs_normalization = bool(actor_obs_normalization)
        self.critic_obs_normalization = bool(critic_obs_normalization)
        self.actor_latent_normalization = (
            self.actor_obs_normalization if actor_latent_normalization is None else bool(actor_latent_normalization)
        )
        self.critic_latent_normalization = (
            self.critic_obs_normalization if critic_latent_normalization is None else bool(critic_latent_normalization)
        )
        self.min_alpha_temp = float(min_alpha_temp)

        actor_state_dim = self._group_dimension(obs, obs_groups["policy"])
        critic_groups = obs_groups.get("critic", obs_groups["policy"])
        critic_state_dim = self._group_dimension(obs, critic_groups)
        self.actor_state_dim = actor_state_dim
        self.critic_state_dim = critic_state_dim
        if not isinstance(stackcube_permutation_invariant, bool):
            raise ValueError("stackcube_permutation_invariant must be a boolean.")
        self.stackcube_permutation_invariant = stackcube_permutation_invariant
        if stackcube_permutation_invariant and (actor_state_dim != 85 or critic_state_dim != 85):
            raise ValueError("stackcube_permutation_invariant requires balanced 85D actor and critic observations.")
        state_permutation = stackcube_swap_indices() if stackcube_permutation_invariant else None

        self.normalization_epsilon = float(normalization_epsilon)
        self.actor_state_normalizer = RunningMeanStd(
            actor_state_dim,
            epsilon=self.normalization_epsilon,
            feature_permutation=state_permutation,
        )
        self.actor_latent_normalizer = RunningMeanStd(
            num_actions,
            epsilon=self.normalization_epsilon,
        )
        self.critic_state_normalizer = RunningMeanStd(
            critic_state_dim,
            epsilon=self.normalization_epsilon,
            feature_permutation=state_permutation,
        )
        self.critic_latent_normalizer = RunningMeanStd(
            num_actions,
            epsilon=self.normalization_epsilon,
        )
        self.log_alpha_temp = nn.Parameter(torch.log(torch.tensor(float(init_alpha_temp))))
        self.log_alpha_kl = nn.Parameter(torch.log(torch.tensor(float(init_alpha_kl))))
        self.log_alpha_forward_kernel_kl = nn.Parameter(
            torch.log(torch.tensor(resolved_init_alpha_forward_kernel_kl))
        )
        self.log_alpha_prior_kl = nn.Parameter(
            torch.log(torch.tensor(resolved_init_alpha_prior_kl))
        )

        self.diffusion = DiffusionKernel(
            actor_state_dim,
            num_actions,
            diffusion_steps=diffusion_steps,
            prior_std=prior_std,
            use_beta_diffusion=use_beta_diffusion,
            beta_prior_alpha=beta_prior_alpha,
            beta_prior_beta=beta_prior_beta,
            beta_diffusion_schedule=beta_diffusion_schedule,
            learn_beta_diffusion_schedule=learn_beta_diffusion_schedule,
            beta_min_concentration=beta_min_concentration,
            beta_max_concentration=beta_max_concentration,
            beta_log_concentration_clip=beta_log_concentration_clip,
            beta_support_epsilon=beta_support_epsilon,
            sde_formulation=sde_formulation,
            vp_beta=vp_beta,
            vp_beta_start=vp_beta_start,
            vp_beta_end=vp_beta_end,
            learn_vp_beta=learn_vp_beta,
            vp_auto_dt=vp_auto_dt,
            vp_total_time=vp_total_time,
            vp_dt=vp_dt,
            learn_vp_dt=learn_vp_dt,
            vp_noise_scale=vp_noise_scale,
            dt=dt,
            dt_schedule=dt_schedule,
            dt_schedule_start=dt_schedule_start,
            dt_schedule_end=dt_schedule_end,
            normalize_dt=normalize_dt,
            friction=friction,
            learn_dt=learn_dt,
            per_step_dt=per_step_dt,
            learn_friction=learn_friction,
            per_step_friction=per_step_friction,
            learn_eta=learn_eta,
            per_step_eta=per_step_eta,
            learn_destination=learn_destination,
            reuse_terminal_diffusion_coefficient=reuse_terminal_diffusion_coefficient,
            use_shared_transition_coefficient=use_shared_transition_coefficient,
            independent_forward_diffusion_coefficients=independent_forward_diffusion_coefficients,
            hidden_dims=actor_hidden_dims,
            activation=activation,
            num_time_frequencies=num_time_frequencies,
            control_output_clip=control_output_clip,
            dmerl_architecture=self.dmerl_architecture,
            dmerl_duplicate_raw_latent=dmerl_duplicate_raw_latent,
            dmerl_actor_layer_norm=dmerl_actor_layer_norm,
            dmerl_actor_residual=dmerl_actor_residual,
        )
        self.sde_formulation = self.diffusion.sde_formulation
        self.value_critic = (
            DiffusionValueCritic(
                critic_state_dim,
                num_actions,
                diffusion_steps,
                hidden_dims=critic_hidden_dims,
                activation=activation,
                output_type=value_output_type,
                num_bins=num_critic_bins,
                vmin=vmin,
                vmax=vmax,
                num_time_frequencies=num_time_frequencies,
                auxiliary_heads=critic_auxiliary_heads,
                dmerl_architecture=self.dmerl_architecture,
            )
            if critic_kind in {"value", "both"}
            else None
        )
        self.q_critic = (
            DiffusionQCritic(
                critic_state_dim,
                num_actions,
                diffusion_steps,
                hidden_dims=critic_hidden_dims,
                activation=activation,
                output_type=q_output_type,
                num_bins=num_critic_bins,
                vmin=vmin,
                vmax=vmax,
                num_time_frequencies=num_time_frequencies,
                auxiliary_heads=critic_auxiliary_heads,
                dmerl_architecture=self.dmerl_architecture,
            )
            if critic_kind in {"q", "both"}
            else None
        )
        if self.stackcube_permutation_invariant:
            # Encoders live inside the modules evaluated during gradient updates
            # (not in detached rollout observations), with correct optimizer
            # ownership and functional_call parameter detachment.
            self.diffusion.reverse_control.state_encoder = StackCubeInvariantEncoder()
            if self.diffusion.destination_control is not None:
                self.diffusion.destination_control.state_encoder = StackCubeInvariantEncoder()
            for critic in (self.value_critic, self.q_critic):
                if critic is not None:
                    critic.backbone.state_encoder = StackCubeInvariantEncoder()
        self.distribution: DiagonalKernelDistribution | None = None
        self.last_chain: DiffusionChain | None = None

    @property
    def alpha_temp(self) -> Tensor:
        return self.log_alpha_temp.exp().clamp_min(self.min_alpha_temp)

    @property
    def alpha_kl(self) -> Tensor:
        return self.log_alpha_kl.exp()

    @property
    def alpha_forward_kernel_kl(self) -> Tensor:
        return self.log_alpha_forward_kernel_kl.exp()

    @property
    def alpha_prior_kl(self) -> Tensor:
        return self.log_alpha_prior_kl.exp()

    def actor_parameters(self) -> list[nn.Parameter]:
        """Parameters optimized by a reverse/destination-policy update."""
        return [
            *self.diffusion.parameters(),
            self.log_alpha_temp,
            self.log_alpha_kl,
            self.log_alpha_forward_kernel_kl,
            self.log_alpha_prior_kl,
        ]

    def critic_parameters(self) -> list[nn.Parameter]:
        """Parameters optimized by critic-only updates."""
        parameters: list[nn.Parameter] = []
        if self.value_critic is not None:
            parameters.extend(self.value_critic.parameters())
        if self.q_critic is not None:
            parameters.extend(self.q_critic.parameters())
        return parameters

    def set_actor_grad(self, enabled: bool) -> None:
        for parameter in self.actor_parameters():
            parameter.requires_grad_(enabled)

    def set_critic_grad(self, enabled: bool) -> None:
        for parameter in self.critic_parameters():
            parameter.requires_grad_(enabled)

    @staticmethod
    def _group_dimension(obs: TensorDict, groups: Sequence[str]) -> int:
        dimension = 0
        for group in groups:
            value = obs[group]
            if value.ndim != 2:
                raise ValueError(
                    "DiffusionPolicy supports feed-forward continuous vector observations only; "
                    f"group {group!r} has shape {tuple(value.shape)}."
                )
            dimension += value.shape[-1]
        return dimension

    def get_actor_state(self, obs: TensorDict) -> Tensor:
        return torch.cat([obs[group] for group in self.obs_groups["policy"]], dim=-1)

    def get_critic_state(self, obs: TensorDict) -> Tensor:
        groups = self.obs_groups.get("critic", self.obs_groups["policy"])
        return torch.cat([obs[group] for group in groups], dim=-1)

    def _step_tensor(self, step: int | float | Tensor, reference: Tensor) -> Tensor:
        batch_shape = reference.shape[:-1]
        step_tensor = (
            torch.full((), step, device=reference.device)
            if isinstance(step, (int, float))
            else torch.as_tensor(step, device=reference.device)
        )
        if step_tensor.ndim == 0:
            step_tensor = step_tensor.expand(*batch_shape, 1)
        elif step_tensor.shape == batch_shape:
            step_tensor = step_tensor.unsqueeze(-1)
        elif step_tensor.shape != (*batch_shape, 1):
            raise ValueError(
                f"Diffusion step shape {tuple(step_tensor.shape)} is not compatible with "
                f"batch shape {tuple(batch_shape)}."
            )
        step_tensor = step_tensor.to(dtype=reference.dtype)
        if validate_tensor_values() and (not torch.isfinite(step_tensor).all()):
            raise ValueError("Diffusion chain steps must be finite.")
        rounded_step = step_tensor.round()
        if validate_tensor_values() and (not torch.equal(step_tensor, rounded_step)):
            raise ValueError("Diffusion chain steps must be integer-valued; got at least one fractional step.")
        integer_step = rounded_step.long()
        if validate_tensor_values() and ((integer_step < 0).any() or (integer_step >= self.diffusion_steps).any()):
            raise ValueError(f"Diffusion chain steps must be in [0, {self.diffusion_steps - 1}].")
        return rounded_step

    @staticmethod
    def _identity_transform(reference: Tensor) -> FrozenNormalization:
        return FrozenNormalization(
            mean=torch.zeros(reference.shape[-1], device=reference.device, dtype=reference.dtype),
            inverse_std=torch.ones(reference.shape[-1], device=reference.device, dtype=reference.dtype),
        )

    def update_state_normalization(self, obs: TensorDict) -> None:
        """Update state statistics once for one environment observation."""
        actor_state = self.get_actor_state(obs)
        critic_state = self.get_critic_state(obs)
        if self.actor_obs_normalization:
            self.actor_state_normalizer.update(actor_state)
        if self.critic_obs_normalization:
            self.critic_state_normalizer.update(critic_state)

    def update_latent_normalization(self, latent: Tensor) -> None:
        """Update latent statistics once for one diffusion-chain row."""
        if self.actor_latent_normalization:
            self.actor_latent_normalizer.update(latent)
        if self.critic_latent_normalization:
            self.critic_latent_normalizer.update(latent)

    def update_normalization(self, obs: TensorDict, latent: Tensor) -> None:
        """Compatibility helper that updates both state and latent statistics."""
        self.update_state_normalization(obs)
        self.update_latent_normalization(latent)

    def build_augmented(
        self,
        obs: TensorDict,
        latent: Tensor,
        step: int | float | Tensor,
        *,
        update_normalization: bool = False,
        state_observation: DiffusionAugmentedObservation | None = None,
    ) -> DiffusionAugmentedObservation:
        """Build a row, optionally reusing the state of the same diffusion chain.

        ``state_observation`` must belong to the same physical observation and
        frozen state-normalizer snapshot. Latent normalization still uses the
        current snapshot on every call.
        """
        if state_observation is not None and update_normalization:
            raise ValueError("Cannot reuse state observations while updating state normalization.")
        actor_state = self.get_actor_state(obs) if state_observation is None else state_observation.actor_state
        critic_state = self.get_critic_state(obs) if state_observation is None else state_observation.critic_state
        if latent.shape[:-1] != actor_state.shape[:-1] or latent.shape[-1] != self.num_actions:
            raise ValueError(
                f"Latent shape {tuple(latent.shape)} must have batch shape {tuple(actor_state.shape[:-1])} "
                f"and final dimension {self.num_actions}."
            )
        if update_normalization:
            self.update_normalization(obs, latent)

        if state_observation is None:
            actor_state_transform = (
                self.actor_state_normalizer.snapshot()
                if self.actor_obs_normalization
                else self._identity_transform(actor_state)
            )
            critic_state_transform = (
                self.critic_state_normalizer.snapshot()
                if self.critic_obs_normalization
                else self._identity_transform(critic_state)
            )
            actor_state_normalized = actor_state_transform.normalize(actor_state)
            critic_state_normalized = critic_state_transform.normalize(critic_state)
        else:
            actor_state_normalized = state_observation.actor_state_normalized
            critic_state_normalized = state_observation.critic_state_normalized
        actor_latent_transform = (
            self.actor_latent_normalizer.snapshot()
            if self.actor_latent_normalization
            else self._identity_transform(latent)
        )
        critic_latent_transform = (
            self.critic_latent_normalizer.snapshot()
            if self.critic_latent_normalization
            else self._identity_transform(latent)
        )
        chain_step = self._step_tensor(step, latent)
        diffusion_index = float(self.diffusion_steps) - chain_step if self.sde_formulation == "paper_vp" else chain_step
        return DiffusionAugmentedObservation(
            actor_state=actor_state,
            critic_state=critic_state,
            latent=latent,
            step=chain_step,
            diffusion_index=diffusion_index,
            actor_state_normalized=actor_state_normalized,
            critic_state_normalized=critic_state_normalized,
            actor_latent_normalized=actor_latent_transform.normalize(latent),
            critic_latent_normalized=critic_latent_transform.normalize(latent),
            actor_latent_transform=actor_latent_transform,
            critic_latent_transform=critic_latent_transform,
        )

    def transform_critic_action(self, next_latent: Tensor) -> Tensor:
        """Map every proposed denoise action to the bounded Q input domain."""
        if self.use_beta_diffusion:
            return next_latent
        if self.use_soft_box_action_barrier:
            return self.q_critic_action(next_latent)
        return self.transform_final_action(next_latent)

    def _prior_for_batch(
        self,
        batch: int | Sequence[int] | Tensor,
    ) -> DiagonalKernelDistribution:
        if isinstance(batch, Tensor):
            batch_shape = batch.shape[:-1]
            reference = batch
            state_normalized = (
                self.actor_state_normalizer(batch)
                if self.actor_obs_normalization
                else batch
            )
        elif isinstance(batch, int):
            batch_shape = (batch,)
            reference = None
            state_normalized = None
        else:
            batch_shape = tuple(batch)
            reference = None
            state_normalized = None
        return self.diffusion.prior(
            batch_shape,
            reference,
            state_normalized,
        )

    def sample_prior(self, batch: int | Sequence[int] | Tensor) -> Tensor:
        return self._prior_for_batch(batch).sample()

    def prior_mean(self, batch: int | Sequence[int] | Tensor) -> Tensor:
        """Return the mean of the initial diffusion prior without sampling."""
        return self._prior_for_batch(batch).mean

    def prior_distribution(
        self,
        actor_state_normalized: Tensor,
        *,
        detach_parameters: bool = False,
    ) -> DiagonalKernelDistribution:
        return self.diffusion.prior_distribution(
            actor_state_normalized,
            reference=actor_state_normalized,
            detach_parameters=detach_parameters,
        )

    def prior_entropy(self, actor_state_normalized: Tensor) -> Tensor:
        return self.diffusion.conditional_prior_entropy(actor_state_normalized)

    def reverse_distribution(
        self,
        augmented: DiffusionAugmentedObservation,
        *,
        wpo_fisher_preconditioning: bool = False,
        q_gradient: Tensor | None = None,
        precomputed_control: Tensor | None = None,
        prior: DiagonalKernelDistribution | None = None,
    ) -> DiagonalKernelDistribution:
        if q_gradient is None and self.diffusion.use_q_gradient_drift:
            q_gradient = (
                self.q_gradient_at_terminal_step(augmented)
                if self.diffusion.use_prior_terminal_q_guidance
                else self.q_gradient_at_current_latent(augmented)
            )
        forward_score = (
            self.forward_kernel_score_at_current_latent(augmented)
            if self.diffusion.use_target_score_guidance
            else None
        )
        if (
            forward_score is not None
            and self.include_action_transform_jacobian
        ):
            forward_score = (
                forward_score
                + self.terminal_action_log_abs_det_jacobian_score(
                    augmented,
                    augmented.latent,
                )
            )
        prior_score = (
            self.diffusion.prior_score(
                augmented.actor_state_normalized,
                augmented.latent,
                prior=prior,
            )
            if self.diffusion.use_prior_terminal_q_guidance
            else None
        )
        temperature = (
            self.alpha_temp.detach()
            if (
                self.diffusion.use_target_score_guidance
                or self.diffusion.use_prior_terminal_q_guidance
            )
            else None
        )
        self.distribution = self.diffusion.reverse_distribution(
            augmented,
            q_gradient=q_gradient,
            forward_score=forward_score,
            prior_score=prior_score,
            temperature=temperature,
            wpo_fisher_preconditioning=wpo_fisher_preconditioning,
            precomputed_control=precomputed_control,
            prior=prior,
        )
        return self.distribution

    @staticmethod
    def _autograd_augmented_copy(
        augmented: DiffusionAugmentedObservation,
    ) -> DiffusionAugmentedObservation:
        """Copy inference tensors into a grad-enabled autograd context."""
        def clone(value: Tensor) -> Tensor:
            return value.detach().clone()

        return DiffusionAugmentedObservation(
            actor_state=clone(augmented.actor_state),
            critic_state=clone(augmented.critic_state),
            latent=clone(augmented.latent),
            step=clone(augmented.step),
            diffusion_index=clone(augmented.diffusion_index),
            actor_state_normalized=clone(augmented.actor_state_normalized),
            critic_state_normalized=clone(augmented.critic_state_normalized),
            actor_latent_normalized=clone(augmented.actor_latent_normalized),
            critic_latent_normalized=clone(augmented.critic_latent_normalized),
            actor_latent_transform=FrozenNormalization(
                mean=clone(augmented.actor_latent_transform.mean),
                inverse_std=clone(augmented.actor_latent_transform.inverse_std),
            ),
            critic_latent_transform=FrozenNormalization(
                mean=clone(augmented.critic_latent_transform.mean),
                inverse_std=clone(augmented.critic_latent_transform.inverse_std),
            ),
        )

    def q_gradient_at_current_latent(
        self,
        augmented: DiffusionAugmentedObservation,
    ) -> Tensor:
        """Return detached ``grad_x Q(s, x, k)`` for drift conditioning."""
        return self.q_gradient_at_action(augmented, augmented.latent)

    def q_gradient_at_terminal_step(
        self,
        augmented: DiffusionAugmentedObservation,
    ) -> Tensor:
        """Return ``grad_x Q(s, K-1, x)`` at the current chain latent."""
        terminal_step = torch.full_like(
            augmented.step,
            float(self.diffusion_steps - 1),
        )
        terminal_augmented = DiffusionAugmentedObservation(
            actor_state=augmented.actor_state,
            critic_state=augmented.critic_state,
            latent=augmented.latent,
            step=terminal_step,
            diffusion_index=terminal_step,
            actor_state_normalized=augmented.actor_state_normalized,
            critic_state_normalized=augmented.critic_state_normalized,
            actor_latent_normalized=augmented.actor_latent_normalized,
            critic_latent_normalized=augmented.critic_latent_normalized,
            actor_latent_transform=augmented.actor_latent_transform,
            critic_latent_transform=augmented.critic_latent_transform,
        )
        gradient = self.q_gradient_at_action(
            terminal_augmented,
            augmented.latent,
        )
        if self.include_action_transform_jacobian:
            gradient = (
                gradient
                + self.alpha_temp.detach()
                * self.terminal_action_log_abs_det_jacobian_score(
                    terminal_augmented,
                    augmented.latent,
                )
            )
        return gradient

    def q_gradient_at_action(
        self,
        augmented: DiffusionAugmentedObservation,
        action: Tensor,
    ) -> Tensor:
        """Return detached ``grad_a Q(z_i, a)`` at an arbitrary action."""
        if self.q_critic is None:
            raise RuntimeError(
                "Q-gradient drift guidance requires a policy with a Q critic."
            )
        augmented_tensors = (
            augmented.actor_state,
            augmented.critic_state,
            augmented.latent,
            augmented.step,
            augmented.diffusion_index,
            augmented.actor_state_normalized,
            augmented.critic_state_normalized,
            augmented.actor_latent_normalized,
            augmented.critic_latent_normalized,
        )
        needs_inference_copy = torch.is_inference(action) or any(
            torch.is_inference(value) for value in augmented_tensors
        )
        # Rollout collection creates inference tensors, which must be copied
        # before autograd can save them. Optimizer minibatches are ordinary
        # tensors and can be reused directly; only the queried action needs a
        # detached leaf for the Q-action derivative.
        with torch.inference_mode(False), torch.enable_grad():
            differentiable_augmented = (
                self._autograd_augmented_copy(augmented)
                if needs_inference_copy
                else augmented
            )
            query_latent = (
                action.detach().clone()
                if needs_inference_copy
                else action.detach()
            )
            query_latent.requires_grad_(True)
            q_value = self.q_value(differentiable_augmented, query_latent)
            q_gradient = torch.autograd.grad(
                q_value.sum(),
                query_latent,
                create_graph=False,
                retain_graph=False,
            )[0]
        return q_gradient.detach().to(
            device=augmented.latent.device,
            dtype=augmented.latent.dtype,
        )

    def forward_kernel_score_at_current_latent(
        self,
        augmented: DiffusionAugmentedObservation,
    ) -> Tensor:
        """Return detached ``grad_y log p(x | y)`` evaluated at ``y=x``."""
        with torch.inference_mode(False), torch.enable_grad():
            differentiable_augmented = self._autograd_augmented_copy(augmented)
            query_latent = differentiable_augmented.latent.detach().clone()
            query_latent.requires_grad_(True)
            destination = self.destination_distribution(
                differentiable_augmented,
                query_latent,
            )
            forward_log_probability = destination.log_prob(
                differentiable_augmented.latent
            )
            forward_score = torch.autograd.grad(
                forward_log_probability.sum(),
                query_latent,
                create_graph=False,
                retain_graph=False,
            )[0]
        return forward_score.detach().to(
            device=augmented.latent.device,
            dtype=augmented.latent.dtype,
        )

    def configure_q_gradient_drift(
        self,
        *,
        enabled: bool,
        use_target_score_guidance: bool = False,
        use_prior_terminal_q_guidance: bool = False,
        langevin_guidance_schedule: str = "cosine",
        learn_langevin_guidance_schedule: bool = False,
        q_gradient_clip: float = 1.0e2,
        drift_output_clip: float = 1.0e4,
    ) -> None:
        if enabled and self.q_critic is None:
            raise ValueError(
                "Q-gradient drift guidance can only be enabled on a Q-critic policy."
            )
        self.diffusion.configure_q_gradient_drift(
            enabled=enabled,
            use_target_score_guidance=use_target_score_guidance,
            use_prior_terminal_q_guidance=use_prior_terminal_q_guidance,
            langevin_guidance_schedule=langevin_guidance_schedule,
            learn_langevin_guidance_schedule=learn_langevin_guidance_schedule,
            q_gradient_clip=q_gradient_clip,
            drift_output_clip=drift_output_clip,
        )

    def configure_wpo_fisher_preconditioning(self, **settings: float) -> None:
        self.diffusion.configure_wpo_fisher_preconditioning(**settings)

    def destination_distribution(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
        *,
        detach_parameters: bool = False,
        q_gradient: Tensor | None = None,
        precomputed_control: Tensor | None = None,
        prior: DiagonalKernelDistribution | None = None,
    ) -> DiagonalKernelDistribution:
        temperature = None
        return self.diffusion.destination_distribution(
            augmented,
            next_latent,
            detach_parameters=detach_parameters,
            q_gradient=q_gradient,
            temperature=temperature,
            precomputed_control=precomputed_control,
            prior=prior,
        )

    def sample_step(
        self,
        augmented: DiffusionAugmentedObservation,
        *,
        deterministic: bool = False,
        reparameterize: bool = False,
        prior: DiagonalKernelDistribution | None = None,
        reverse_kernel: DiagonalKernelDistribution | None = None,
    ) -> DiffusionTransition:
        q_dist = self.reverse_distribution(augmented, prior=prior) if reverse_kernel is None else reverse_kernel
        if deterministic:
            next_latent = q_dist.mean
        elif reparameterize:
            next_latent = q_dist.rsample()
        else:
            next_latent = q_dist.sample()
        p_dist = self.destination_distribution(
            augmented,
            next_latent,
            prior=prior,
        )
        return DiffusionTransition(
            augmented=augmented,
            next_latent=next_latent,
            actor_next_latent_normalized=augmented.actor_latent_transform.normalize(next_latent),
            critic_next_latent_normalized=self.transform_critic_action(next_latent),
            q_loc=q_dist.loc,
            q_scale=q_dist.scale,
            p_loc=p_dist.loc,
            p_scale=p_dist.scale,
            q_log_prob=q_dist.log_prob(next_latent),
            p_log_prob=p_dist.log_prob(augmented.latent),
        )

    def sample_probability_flow_ode_step(
        self,
        augmented: DiffusionAugmentedObservation,
    ) -> DiffusionTransition:
        """Return one deterministic probability-flow ODE transition."""
        current_prior = None
        q_gradient = None
        if self.diffusion.use_q_gradient_drift:
            q_gradient = (
                self.q_gradient_at_terminal_step(augmented)
                if self.diffusion.use_prior_terminal_q_guidance
                else self.q_gradient_at_current_latent(augmented)
            )
        forward_score = (
            self.forward_kernel_score_at_current_latent(augmented)
            if self.diffusion.use_target_score_guidance
            else None
        )
        if (
            forward_score is not None
            and self.include_action_transform_jacobian
        ):
            forward_score = (
                forward_score
                + self.terminal_action_log_abs_det_jacobian_score(
                    augmented,
                    augmented.latent,
                )
            )
        prior_score = (
            self.diffusion.prior_score(
                augmented.actor_state_normalized,
                augmented.latent,
                prior=current_prior,
            )
            if self.diffusion.use_prior_terminal_q_guidance
            else None
        )
        temperature = (
            self.alpha_temp.detach()
            if (
                self.diffusion.use_target_score_guidance
                or self.diffusion.use_prior_terminal_q_guidance
            )
            else None
        )
        q_dist = self.diffusion.reverse_distribution(
            augmented,
            q_gradient=q_gradient,
            forward_score=forward_score,
            prior_score=prior_score,
            temperature=temperature,
            prior=current_prior,
        )
        self.distribution = q_dist
        next_latent = self.diffusion.probability_flow_ode_step(
            augmented,
            q_gradient=q_gradient,
            forward_score=forward_score,
            prior_score=prior_score,
            temperature=temperature,
        )
        p_dist = self.destination_distribution(
            augmented,
            next_latent,
            prior=current_prior,
        )
        return DiffusionTransition(
            augmented=augmented,
            next_latent=next_latent,
            actor_next_latent_normalized=augmented.actor_latent_transform.normalize(next_latent),
            critic_next_latent_normalized=self.transform_critic_action(next_latent),
            q_loc=q_dist.loc,
            q_scale=q_dist.scale,
            p_loc=p_dist.loc,
            p_scale=p_dist.scale,
            q_log_prob=q_dist.log_prob(next_latent),
            p_log_prob=p_dist.log_prob(augmented.latent),
        )

    def sample_gaussian_mean_step(
        self,
        augmented: DiffusionAugmentedObservation,
    ) -> DiffusionTransition:
        """Return the exact conditional mean of one Gaussian reverse kernel."""
        if self.diffusion.use_beta_diffusion:
            raise ValueError(
                "The `gaussian_mean` sampler requires Gaussian diffusion kernels."
            )
        return self.sample_step(augmented, deterministic=True)

    def sample_beta_mean_step(
        self,
        augmented: DiffusionAugmentedObservation,
    ) -> DiffusionTransition:
        """Return the exact conditional mean of one Beta reverse kernel."""
        if not self.diffusion.use_beta_diffusion:
            raise ValueError(
                "The `beta_mean` sampler requires bounded Beta diffusion kernels."
            )
        return self.sample_step(augmented, deterministic=True)

    def sample_dmerl_ode_step(
        self,
        augmented: DiffusionAugmentedObservation,
    ) -> DiffusionTransition:
        """Compatibility entry point for the executable-DMERL ODE."""
        if self.sde_formulation != "dmerl_langevin":
            raise ValueError(
                "The executable-DMERL ODE sampler is defined only for "
                "`sde_formulation: dmerl_langevin`; use "
                "`sample_probability_flow_ode_step` for Paper VP."
            )
        return self.sample_probability_flow_ode_step(augmented)

    def evaluate_step(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
        *,
        wpo_fisher_preconditioning: bool = False,
    ) -> DiffusionStepEvaluation:
        q_dist = self.reverse_distribution(
            augmented,
            wpo_fisher_preconditioning=wpo_fisher_preconditioning,
        )
        p_dist = self.destination_distribution(augmented, next_latent)
        return DiffusionStepEvaluation(
            q_loc=q_dist.loc,
            q_scale=q_dist.scale,
            p_loc=p_dist.loc,
            p_scale=p_dist.scale,
            q_log_prob=q_dist.log_prob(next_latent),
            p_log_prob=p_dist.log_prob(augmented.latent),
            reverse_kernel=q_dist,
        )

    def action_scores(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
        *,
        create_graph: bool = True,
        wpo_fisher_preconditioning: bool = False,
    ) -> DiffusionScores:
        if not next_latent.requires_grad:
            differentiable_next_latent = next_latent.detach().requires_grad_(True)
        else:
            differentiable_next_latent = next_latent
        evaluation = self.evaluate_step(
            augmented,
            differentiable_next_latent,
            wpo_fisher_preconditioning=wpo_fisher_preconditioning,
        )
        q_score = torch.autograd.grad(
            evaluation.q_log_prob.sum(),
            differentiable_next_latent,
            create_graph=create_graph,
            retain_graph=True,
        )[0]
        p_score = torch.autograd.grad(
            evaluation.p_log_prob.sum(),
            differentiable_next_latent,
            create_graph=create_graph,
            retain_graph=create_graph,
        )[0]
        return DiffusionScores(differentiable_next_latent, q_score, p_score)

    def value(
        self,
        augmented: DiffusionAugmentedObservation,
        *,
        return_logits: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        if self.value_critic is None:
            raise RuntimeError("This diffusion policy was constructed without a value critic.")
        evaluation = self.value_critic.evaluate(augmented, compute_auxiliary=False)
        if return_logits:
            if evaluation.logits is None:
                raise RuntimeError("A scalar value critic does not produce categorical logits.")
            return evaluation.value, evaluation.logits
        return evaluation.value

    def value_with_aux(self, augmented: DiffusionAugmentedObservation) -> DiffusionValueEvaluation:
        if self.value_critic is None:
            raise RuntimeError("This diffusion policy was constructed without a value critic.")
        return self.value_critic.evaluate(augmented)

    def value_features(self, augmented: DiffusionAugmentedObservation) -> Tensor:
        """Encode a frozen auxiliary target without evaluating unused heads."""
        if self.value_critic is None:
            raise RuntimeError("This diffusion policy was constructed without a value critic.")
        return self.value_critic.encode(augmented)

    def set_soft_box_reward_scale(self, scale: float) -> None:
        """Set the raw-reward to critic-unit conversion used by the barrier."""
        scale = float(scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"Soft-box reward scale must be finite and positive, got {scale}."
            )
        self._soft_box_reward_scale = scale

    def configure_soft_box_q_mode(self, mode: str) -> None:
        """Select the Q representation used by the soft-box action path."""
        resolved = str(mode).lower()
        if resolved not in {"analytic_clipped", "learned_bounded_raw"}:
            raise ValueError(
                "Soft-box Q mode must be `analytic_clipped` or "
                "`learned_bounded_raw`."
            )
        if resolved == "learned_bounded_raw" and not self.use_soft_box_action_barrier:
            raise ValueError(
                "The learned bounded raw Q mode requires the soft-box action barrier."
            )
        self._soft_box_q_mode = resolved

    @property
    def uses_analytic_soft_box_q_penalty(self) -> bool:
        return (
            self.use_soft_box_action_barrier
            and self._soft_box_q_mode == "analytic_clipped"
        )

    def soft_box_barrier(self, latent: Tensor) -> Tensor:
        """Return the unweighted smooth-box barrier in raw action coordinates."""
        if not self.use_soft_box_action_barrier:
            return latent.new_zeros((*latent.shape[:-1], 1))
        return soft_box_barrier(
            latent,
            bound=self.soft_box_action_bound,
            temperature=self.soft_box_action_temperature,
        ).unsqueeze(-1)

    def soft_box_terminal_penalty(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
        *,
        critic_units: bool = False,
    ) -> Tensor:
        """Return the barrier penalty only on the final augmented-MDP row."""
        barrier = self.soft_box_barrier(next_latent)
        final = augmented.step.round().long() == self.diffusion_steps - 1
        penalty = self.soft_box_action_penalty_coef * barrier * final.to(barrier.dtype)
        return penalty / self._soft_box_reward_scale if critic_units else penalty

    def q_critic_action(self, next_latent: Tensor) -> Tensor:
        """Map a denoising sample to the action coordinates seen by Q."""
        if not self.use_soft_box_action_barrier:
            return next_latent
        if self._soft_box_q_mode == "learned_bounded_raw":
            return next_latent
        # Match the action applied to the environment. The raw sample remains
        # available to the explicit barrier and all diffusion likelihoods.
        return next_latent.clamp(
            min=-self.final_action_clip,
            max=self.final_action_clip,
        )

    def q_value_base(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
        *,
        return_logits: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Evaluate the learned Q component before the analytic barrier."""
        if self.q_critic is None:
            raise RuntimeError("This diffusion policy was constructed without a Q critic.")
        critic_action = self.transform_critic_action(next_latent)
        return self.q_critic(
            augmented,
            critic_action,
            return_logits=return_logits,
        )

    def q_value(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
        *,
        return_logits: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        result = self.q_value_base(
            augmented,
            next_latent,
            return_logits=return_logits,
        )
        penalty = (
            self.soft_box_terminal_penalty(
                augmented,
                next_latent,
                critic_units=True,
            )
            if self.uses_analytic_soft_box_q_penalty
            else next_latent.new_zeros((*next_latent.shape[:-1], 1))
        )
        if return_logits:
            value, logits = result
            return value - penalty, logits
        return result - penalty

    def q_value_with_aux_base(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
    ) -> DiffusionValueEvaluation:
        """Evaluate learned Q features before the analytic terminal barrier."""
        if self.q_critic is None:
            raise RuntimeError("This diffusion policy was constructed without a Q critic.")
        critic_action = self.transform_critic_action(next_latent)
        return self.q_critic.evaluate(
            augmented,
            critic_action,
        )

    def q_features(self, augmented: DiffusionAugmentedObservation, next_latent: Tensor) -> Tensor:
        """Encode a Q auxiliary target with the same action transform as Q."""
        if self.q_critic is None:
            raise RuntimeError("This diffusion policy was constructed without a Q critic.")
        return self.q_critic.encode(augmented, self.transform_critic_action(next_latent))

    def q_value_with_aux(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
    ) -> DiffusionValueEvaluation:
        evaluation = self.q_value_with_aux_base(augmented, next_latent)
        penalty = (
            self.soft_box_terminal_penalty(
                augmented,
                next_latent,
                critic_units=True,
            )
            if self.uses_analytic_soft_box_q_penalty
            else next_latent.new_zeros((*next_latent.shape[:-1], 1))
        )
        return DiffusionValueEvaluation(
            value=evaluation.value - penalty,
            logits=evaluation.logits,
            features=evaluation.features,
            predicted_reward=evaluation.predicted_reward,
            predicted_next_features=evaluation.predicted_next_features,
            predicted_next_diffusion_features=(
                evaluation.predicted_next_diffusion_features
            ),
        )

    def evaluate(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor | None = None,
        *,
        return_logits: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Compatibility dispatch to the configured value or Q critic."""
        if next_latent is None:
            return self.value(augmented, return_logits=return_logits)
        return self.q_value(augmented, next_latent, return_logits=return_logits)

    def _hl_gauss_head(self) -> HLGaussLayer:
        if self.value_critic is not None and self.value_critic.output_type == "hl_gauss":
            return self.value_critic.value_head
        if self.q_critic is not None and self.q_critic.output_type == "hl_gauss":
            return self.q_critic.value_head
        raise RuntimeError("This diffusion policy does not have an HL-Gauss critic.")

    def hlgauss_embed(self, targets: Tensor) -> Tensor:
        return self._hl_gauss_head().embed_targets(targets)

    def hlgauss_decode(self, logits: Tensor) -> Tensor:
        return self._hl_gauss_head().transform.decode(logits)

    def set_critic_value_range(self, vmin: float, vmax: float) -> None:
        if vmax <= vmin:
            raise ValueError(f"`vmax` must be greater than `vmin`, got {vmin} and {vmax}.")
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        if self.value_critic is not None and self.value_critic.output_type == "hl_gauss":
            self.value_critic.value_head.update_value_range(self.vmin, self.vmax)
        if self.q_critic is not None and self.q_critic.output_type == "hl_gauss":
            self.q_critic.value_head.update_value_range(self.vmin, self.vmax)

    def sample_chain(
        self,
        obs: TensorDict,
        *,
        deterministic: bool = False,
        reparameterize: bool = False,
        update_normalization: bool = False,
        diffusion_sampler: str = "sde",
        use_prior_mean: bool = False,
    ) -> DiffusionChain:
        sampler = str(diffusion_sampler).lower()
        if sampler not in {"sde", "ode", "gaussian_mean", "beta_mean"}:
            raise ValueError(
                "`diffusion_sampler` must be 'sde', 'ode', "
                f"'gaussian_mean', or 'beta_mean', got {diffusion_sampler!r}."
            )
        if sampler != "sde" and reparameterize:
            raise ValueError(
                f"The deterministic {sampler} sampler cannot be reparameterized."
            )
        if sampler == "gaussian_mean" and self.diffusion.use_beta_diffusion:
            raise ValueError(
                "The `gaussian_mean` sampler requires Gaussian diffusion kernels."
            )
        if sampler == "beta_mean" and not self.diffusion.use_beta_diffusion:
            raise ValueError(
                "The `beta_mean` sampler requires bounded Beta diffusion kernels."
            )
        actor_state = self.get_actor_state(obs)
        latent = (
            self.prior_mean(actor_state)
            if use_prior_mean
            else self.sample_prior(actor_state)
        )
        latents = [latent]
        transitions = []
        state_observation = None
        for step in range(self.diffusion_steps):
            augmented = self.build_augmented(
                obs,
                latent,
                step,
                update_normalization=update_normalization,
                state_observation=state_observation,
            )
            if not update_normalization:
                state_observation = augmented
            if sampler == "ode":
                transition = self.sample_probability_flow_ode_step(augmented)
            elif sampler == "gaussian_mean":
                transition = self.sample_gaussian_mean_step(augmented)
            elif sampler == "beta_mean":
                transition = self.sample_beta_mean_step(augmented)
            else:
                transition = self.sample_step(
                    augmented,
                    deterministic=deterministic,
                    reparameterize=reparameterize,
                )
            transitions.append(transition)
            latent = transition.next_latent
            latents.append(latent)
        chain = DiffusionChain(
            transitions=tuple(transitions),
            latents=torch.stack(latents),
            action=self.transform_final_action(latent),
        )
        self.last_chain = chain
        return chain

    def transform_final_action(self, latent: Tensor) -> Tensor:
        """Map the final diffusion latent to the environment action.

        Beta and soft-box-barrier policies use raw clipping. Gaussian policies
        use the selected smooth map into ``(-1, 1)`` followed by the existing
        numerical environment-bound guard.
        """
        if self.final_action_transform == "tanh_clip":
            action = torch.tanh(latent)
        elif self.final_action_transform == "erf":
            action = torch.erf(self.final_action_erf_scale * latent)
        elif self.final_action_transform == "smooth_box":
            bound = self.final_action_smooth_box_bound
            temperature = self.final_action_smooth_box_temperature
            action = (
                temperature
                / bound
                * (
                    functional.softplus((latent + bound) / temperature)
                    - functional.softplus((latent - bound) / temperature)
                )
                - 1.0
            )
        else:
            action = latent
        return action.clamp(
            min=-self.final_action_clip,
            max=self.final_action_clip,
        )

    def configure_action_transform_jacobian(self, enabled: bool) -> None:
        """Enable a terminal change-of-variables target correction.

        This switch affects soft rewards, actor target potentials, and target
        score guidance. Temperature tuning remains in latent path space unless
        its independent terminal-Jacobian estimator is enabled.
        """
        if not isinstance(enabled, bool):
            raise ValueError(
                "`include_action_transform_jacobian` must be a boolean."
            )
        if enabled:
            if self.use_beta_diffusion:
                raise ValueError(
                    "Bounded Beta diffusion has no additional final action "
                    "transform Jacobian."
                )
            if self.use_soft_box_action_barrier:
                raise ValueError(
                    "The final action-transform Jacobian must not be combined "
                    "with the Gaussian soft-box reward barrier."
                )
            if self.final_action_transform == "raw_clip":
                raise ValueError(
                    "A hard-clipped raw action is not invertible and has no "
                    "valid change-of-variables Jacobian."
                )
            if not math.isclose(
                self.final_action_clip,
                1.0,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            ):
                raise ValueError(
                    "The action-transform Jacobian requires "
                    "`final_action_clip: 1.0`; clipping inside the transform "
                    "range would make the action map non-invertible."
                )
        self.include_action_transform_jacobian = enabled

    def action_log_abs_det_jacobian(self, latent: Tensor) -> Tensor:
        """Return ``log |det df(latent)/dlatent|`` for the selected map."""
        if self.final_action_transform == "tanh_clip":
            absolute = latent.abs()
            elementwise = 2.0 * (
                math.log(2.0)
                - absolute
                - functional.softplus(-2.0 * absolute)
            )
        elif self.final_action_transform == "erf":
            scale = self.final_action_erf_scale
            elementwise = (
                math.log(2.0 * scale / math.sqrt(math.pi))
                - (scale * latent).square()
            )
        elif self.final_action_transform == "smooth_box":
            bound = self.final_action_smooth_box_bound
            temperature = self.final_action_smooth_box_temperature
            scaled_latent = latent / temperature
            scaled_bound = latent.new_full((), bound / temperature)

            def log_cosh(value: Tensor) -> Tensor:
                absolute = value.abs()
                return (
                    absolute
                    + functional.softplus(-2.0 * absolute)
                    - math.log(2.0)
                )

            log_sinh_bound = (
                scaled_bound
                + torch.log1p(-torch.exp(-2.0 * scaled_bound))
                - math.log(2.0)
            )
            log_denominator = torch.logaddexp(
                log_cosh(scaled_latent),
                log_cosh(scaled_bound),
            )
            elementwise = (
                log_sinh_bound
                - log_denominator
                - math.log(bound)
            )
        else:
            raise RuntimeError(
                "The raw clipped action map has no change-of-variables "
                "Jacobian."
            )
        return elementwise.sum(dim=-1, keepdim=True)

    def erf_action_log_abs_det_jacobian_gaussian_expectation(
        self,
        loc: Tensor,
        scale: Tensor,
    ) -> Tensor:
        """Return the exact ``E[log |J_erf(X)|]`` for diagonal Gaussian X."""
        if self.final_action_transform != "erf":
            raise RuntimeError(
                "The exact Gaussian action-Jacobian expectation is available "
                "only for `final_action_transform: erf`."
            )
        if loc.shape != scale.shape:
            raise ValueError(
                "Gaussian location and scale must have matching shapes, got "
                f"{tuple(loc.shape)} and {tuple(scale.shape)}."
            )
        coefficient = self.final_action_erf_scale
        elementwise = (
            math.log(2.0 * coefficient / math.sqrt(math.pi))
            - coefficient**2 * (loc.square() + scale.square())
        )
        return elementwise.sum(dim=-1, keepdim=True)

    def terminal_action_log_abs_det_jacobian(
        self,
        augmented: DiffusionAugmentedObservation,
        next_latent: Tensor,
    ) -> Tensor:
        """Return the selected transform Jacobian only on the final row."""
        if not self.include_action_transform_jacobian:
            return next_latent.new_zeros((*next_latent.shape[:-1], 1))
        final = augmented.step.round().long() == self.diffusion_steps - 1
        return (
            final.to(dtype=next_latent.dtype)
            * self.action_log_abs_det_jacobian(next_latent)
        )

    def terminal_action_log_abs_det_jacobian_score(
        self,
        augmented: DiffusionAugmentedObservation,
        latent: Tensor,
    ) -> Tensor:
        """Return detached ``grad_x j_f(x)`` with the final-row mask."""
        if not self.include_action_transform_jacobian:
            return torch.zeros_like(latent)
        with torch.inference_mode(False), torch.enable_grad():
            query = latent.detach().clone().requires_grad_(True)
            log_det = self.terminal_action_log_abs_det_jacobian(
                self._autograd_augmented_copy(augmented),
                query,
            )
            score = torch.autograd.grad(
                log_det.sum(),
                query,
                create_graph=False,
                retain_graph=False,
            )[0]
        return score.detach().to(device=latent.device, dtype=latent.dtype)

    def evaluate_chain(self, chain: DiffusionChain) -> DiffusionChainEvaluation:
        evaluations = [
            self.evaluate_step(transition.augmented, transition.next_latent) for transition in chain.transitions
        ]
        return DiffusionChainEvaluation(
            q_loc=torch.stack([evaluation.q_loc for evaluation in evaluations]),
            q_scale=torch.stack([evaluation.q_scale for evaluation in evaluations]),
            p_loc=torch.stack([evaluation.p_loc for evaluation in evaluations]),
            p_scale=torch.stack([evaluation.p_scale for evaluation in evaluations]),
            q_log_prob=torch.stack([evaluation.q_log_prob for evaluation in evaluations]),
            p_log_prob=torch.stack([evaluation.p_log_prob for evaluation in evaluations]),
        )

    def chain_kl(self, old_chain: DiffusionChain, new_evaluation: DiffusionChainEvaluation) -> Tensor:
        local_kl = self.diffusion.distribution_kl_from_parameters(
            old_chain.q_loc,
            old_chain.q_scale,
            new_evaluation.q_loc,
            new_evaluation.q_scale,
        )
        return local_kl.sum(dim=0)

    def distribution_from_parameters(
        self,
        first: Tensor,
        second: Tensor,
    ) -> DiagonalKernelDistribution:
        return self.diffusion.distribution_from_parameters(first, second)

    def distribution_kl_from_parameters(
        self,
        source_first: Tensor,
        source_second: Tensor,
        target_first: Tensor,
        target_second: Tensor,
    ) -> Tensor:
        return self.diffusion.distribution_kl_from_parameters(
            source_first,
            source_second,
            target_first,
            target_second,
        )

    def distribution_with_gradient_gate(
        self,
        distribution: DiagonalKernelDistribution,
        gate: Tensor,
    ) -> DiagonalKernelDistribution:
        """Keep distribution values while gating gradients sample-wise."""
        return self.distribution_from_parameters(
            torch.where(gate, distribution.loc, distribution.loc.detach()),
            torch.where(gate, distribution.scale, distribution.scale.detach()),
        )

    def act(self, obs: TensorDict, **kwargs: Any) -> Tensor:
        return self.sample_chain(obs, **kwargs).action

    @torch.no_grad()
    def act_inference(
        self,
        obs: TensorDict,
        *,
        deterministic: bool = False,
        diffusion_sampler: str = "sde",
        use_prior_mean: bool = False,
    ) -> Tensor:
        return self.sample_chain(
            obs,
            deterministic=deterministic,
            diffusion_sampler=diffusion_sampler,
            use_prior_mean=use_prior_mean,
        ).action

    @property
    def action_mean(self) -> Tensor:
        if self.distribution is None:
            raise RuntimeError("No local reverse distribution has been evaluated yet.")
        return self.distribution.mean

    @property
    def action_std(self) -> Tensor:
        if self.distribution is None:
            raise RuntimeError("No local reverse distribution has been evaluated yet.")
        return self.distribution.stddev

    @property
    def action_dist_loc(self) -> Tensor:
        return self.action_mean

    @property
    def action_dist_scale(self) -> Tensor:
        return self.action_std

    @property
    def entropy(self) -> Tensor:
        if self.distribution is None:
            raise RuntimeError("No local reverse distribution has been evaluated yet.")
        return self.distribution.entropy()

    def get_actions_log_prob(self, actions: Tensor) -> Tensor:
        if self.distribution is None:
            raise RuntimeError("No local reverse distribution has been evaluated yet.")
        return self.distribution.log_prob(actions)

    def reset(self, dones: Tensor | None = None) -> None:
        del dones

    def load_state_dict(self, state_dict: dict[str, Any], strict: bool = True) -> bool:
        if "log_alpha_forward_kernel_kl" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["log_alpha_forward_kernel_kl"] = state_dict.get(
                "log_alpha_kl",
                self.log_alpha_kl.detach(),
            ).clone()
        if "log_alpha_prior_kl" not in state_dict:
            state_dict = dict(state_dict)
            state_dict["log_alpha_prior_kl"] = state_dict.get(
                "log_alpha_kl",
                self.log_alpha_kl.detach(),
            ).clone()
        for key, default in (
            ("diffusion.beta_prior_alpha", self.diffusion.beta_prior_alpha),
            ("diffusion.beta_prior_beta", self.diffusion.beta_prior_beta),
        ):
            if key not in state_dict:
                state_dict = dict(state_dict)
                state_dict[key] = default.detach().clone()
        super().load_state_dict(state_dict, strict=strict)
        return True


class DiffusionActorCritic(DiffusionPolicy):
    """Diffusion policy with an augmented-state value critic."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("critic_kind", None)
        super().__init__(obs, obs_groups, num_actions, critic_kind="value", **kwargs)


class DiffusionActorQ(DiffusionPolicy):
    """Diffusion policy with an augmented-state action-value critic."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        **kwargs: Any,
    ) -> None:
        kwargs.pop("critic_kind", None)
        super().__init__(obs, obs_groups, num_actions, critic_kind="q", **kwargs)
