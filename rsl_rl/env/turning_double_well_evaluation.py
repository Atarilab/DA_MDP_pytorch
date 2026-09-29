# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""State-conditioned evaluation for the TurningDoubleWell benchmark.

Two intentionally distinct reports are provided:

``evaluate_paper_compatible_policy``
    Reproduces the action-histogram protocol used by the DMERL paper tooling:
    5,000 samples per heading and 60 raw histogram bins.  It reports
    measurements and behavior summaries without inventing an acceptance test.

``evaluate_extended_multimodal_policy``
    Adds automated KDE-like mode detection, sign-mass, and mirror-symmetry
    diagnostics.  These thresholds are repository diagnostics, not thresholds
    specified by the paper or its released evaluator.
"""

from __future__ import annotations

import math
import numpy as np
import torch
from collections.abc import Callable
from tensordict import TensorDict
from typing import Any

from rsl_rl.env.turning_double_well import (
    HEADING_STEP_DEGREES,
    NUM_HEADING_STATES,
    WELL_ACTION,
    TurningDoubleWellVecEnv,
)

ActionSampler = Callable[[TensorDict], torch.Tensor]


def heading_degrees(heading_index: int) -> float:
    """Map an integer heading state to a signed angle in ``[-180, 180)``."""
    angle = float(heading_index) * HEADING_STEP_DEGREES
    return (angle + 180.0) % 360.0 - 180.0


def _gaussian_smoothed_histogram(
    actions: np.ndarray,
    *,
    num_bins: int,
    bandwidth: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if num_bins < 32:
        raise ValueError("`num_bins` must be at least 32.")
    if bandwidth <= 0.0:
        raise ValueError("`bandwidth` must be positive.")

    probabilities, edges = np.histogram(actions, bins=num_bins, range=(-1.0, 1.0))
    probabilities = probabilities.astype(np.float64)
    probabilities /= max(float(probabilities.sum()), 1.0)
    centers = 0.5 * (edges[1:] + edges[:-1])

    bin_width = float(edges[1] - edges[0])
    sigma_bins = float(bandwidth) / bin_width
    radius = max(1, int(np.ceil(4.0 * sigma_bins)))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * np.square(offsets / sigma_bins))
    kernel /= kernel.sum()
    smoothed = np.convolve(np.pad(probabilities, radius, mode="constant"), kernel, mode="valid")
    return centers, probabilities, smoothed


def _peak_prominence(curve: np.ndarray, peak_index: int) -> float:
    """Compute the usual vertical peak prominence without a SciPy dependency."""
    peak_height = float(curve[peak_index])

    left_boundary = 0
    for index in range(peak_index - 1, -1, -1):
        if float(curve[index]) > peak_height:
            left_boundary = index + 1
            break
    right_boundary = curve.size - 1
    for index in range(peak_index + 1, curve.size):
        if float(curve[index]) > peak_height:
            right_boundary = index - 1
            break

    left_minimum = float(np.min(curve[left_boundary : peak_index + 1]))
    right_minimum = float(np.min(curve[peak_index : right_boundary + 1]))
    return peak_height - max(left_minimum, right_minimum)


def significant_modes(
    action_centers: np.ndarray,
    smoothed_density: np.ndarray,
    *,
    prominence_fraction: float = 0.05,
    minimum_separation: float = 0.04,
) -> tuple[np.ndarray, np.ndarray]:
    """Locate significant modes for the extended automated diagnostic.

    The 5% relative-prominence threshold and minimum separation of
    ``2 * bandwidth`` are explicit choices made by this diagnostic.  The DMERL
    paper tooling visualizes raw histograms and does not define these as
    benchmark acceptance thresholds.
    """
    centers = np.asarray(action_centers, dtype=np.float64)
    density = np.asarray(smoothed_density, dtype=np.float64)
    if centers.ndim != 1 or density.shape != centers.shape or centers.size < 3:
        raise ValueError("Action centers and density must be matching one-dimensional arrays.")
    if not 0.0 <= prominence_fraction <= 1.0:
        raise ValueError("`prominence_fraction` must be in [0, 1].")
    if minimum_separation < 0.0:
        raise ValueError("`minimum_separation` must be non-negative.")

    local_maxima = np.nonzero((density[1:-1] > density[:-2]) & (density[1:-1] >= density[2:]))[0] + 1
    maximum = float(np.max(density))
    if maximum <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    candidates = []
    for index in local_maxima.tolist():
        relative_prominence = _peak_prominence(density, index) / maximum
        if relative_prominence >= prominence_fraction:
            candidates.append((index, relative_prominence))

    # Keep the most prominent member of any group violating the requested
    # action-space separation, then present modes from left to right.
    selected: list[tuple[int, float]] = []
    for index, prominence in sorted(candidates, key=lambda item: item[1], reverse=True):
        if all(abs(float(centers[index] - centers[other])) >= minimum_separation for other, _ in selected):
            selected.append((index, prominence))
    selected.sort(key=lambda item: float(centers[item[0]]))

    return (
        np.asarray([centers[index] for index, _ in selected], dtype=np.float64),
        np.asarray([prominence for _, prominence in selected], dtype=np.float64),
    )


def analyze_state_actions(
    actions: np.ndarray,
    *,
    num_bins: int = 4001,
    bandwidth: float = 0.02,
    prominence_fraction: float = 0.05,
    minimum_separation: float = 0.04,
    peak_tolerance: float = 0.10,
) -> dict[str, Any]:
    """Summarize modality, expected-well coverage, mass, and symmetry."""
    values = np.asarray(actions, dtype=np.float64).reshape(-1)
    if values.size < 2:
        raise ValueError("At least two policy samples are required per heading.")
    if np.any(~np.isfinite(values)):
        raise FloatingPointError("Non-finite TurningDoubleWell action samples detected.")
    if np.any((values < -1.0) | (values > 1.0)):
        raise ValueError("Evaluator expects final executed actions in [-1, 1].")

    centers, probabilities, density = _gaussian_smoothed_histogram(
        values,
        num_bins=num_bins,
        bandwidth=bandwidth,
    )
    positions, prominences = significant_modes(
        centers,
        density,
        prominence_fraction=prominence_fraction,
        minimum_separation=minimum_separation,
    )

    negative_peak_hit = bool(np.any(np.abs(positions + WELL_ACTION) <= peak_tolerance))
    positive_peak_hit = bool(np.any(np.abs(positions - WELL_ACTION) <= peak_tolerance))
    negative_mass = float(np.mean(values < 0.0))
    positive_mass = float(np.mean(values > 0.0))
    zero_mass = max(0.0, 1.0 - negative_mass - positive_mass)
    nonzero_mass = negative_mass + positive_mass
    minimum_sign_mass = min(negative_mass, positive_mass)
    sign_balance = (
        min(negative_mass, positive_mass) / max(negative_mass, positive_mass)
        if max(negative_mass, positive_mass) > 0.0
        else 0.0
    )
    mirrored_histogram_tv_raw = 0.5 * float(np.abs(probabilities - probabilities[::-1]).sum())
    smoothed_probabilities = density / max(float(density.sum()), np.finfo(np.float64).tiny)
    mirrored_histogram_tv = 0.5 * float(np.abs(smoothed_probabilities - smoothed_probabilities[::-1]).sum())

    return {
        "num_samples": int(values.size),
        "mode_count": int(positions.size),
        "mode_positions": positions.tolist(),
        "relative_prominences": prominences.tolist(),
        "negative_peak_near_minus_0_5": negative_peak_hit,
        "positive_peak_near_plus_0_5": positive_peak_hit,
        "has_both_expected_modes": negative_peak_hit and positive_peak_hit,
        "exact_two_mode_coverage": bool(positions.size == 2 and negative_peak_hit and positive_peak_hit),
        "negative_action_mass": negative_mass,
        "positive_action_mass": positive_mass,
        "zero_action_mass": zero_mass,
        "nonzero_action_mass": nonzero_mass,
        "minimum_sign_mass": minimum_sign_mass,
        "negative_positive_mass_ratio": sign_balance,
        "mirrored_histogram_total_variation": mirrored_histogram_tv,
        "raw_mirrored_histogram_total_variation": mirrored_histogram_tv_raw,
        "mean_action": float(values.mean()),
        "mean_absolute_action": float(np.abs(values).mean()),
        "saturation_fraction": float(np.mean(np.abs(values) >= 0.98)),
    }


def sample_state_conditioned_actions(
    sample_actions: ActionSampler,
    env: TurningDoubleWellVecEnv,
    *,
    samples_per_heading: int = 4096,
    batch_size: int | None = None,
) -> dict[int, np.ndarray]:
    """Sample the final executed action distribution at each of eight states."""
    if samples_per_heading < 2:
        raise ValueError("`samples_per_heading` must be at least two.")
    resolved_batch_size = env.num_envs if batch_size is None else int(batch_size)
    if resolved_batch_size < 1:
        raise ValueError("`batch_size` must be positive.")

    samples: dict[int, np.ndarray] = {}
    with torch.inference_mode():
        for heading_index in range(NUM_HEADING_STATES):
            state_samples: list[np.ndarray] = []
            remaining = samples_per_heading
            while remaining > 0:
                current_batch = min(remaining, resolved_batch_size)
                headings = torch.full(
                    (current_batch,),
                    heading_index,
                    dtype=torch.long,
                    device=env.device,
                )
                observations = env.observations_from_heading_indices(headings)
                policy_actions = sample_actions(observations)
                if not isinstance(policy_actions, torch.Tensor):
                    raise TypeError("The policy action sampler must return a torch.Tensor.")
                executed_actions = env.transform_actions(policy_actions)
                action_chunk_size = int(getattr(env, "action_chunk_size", 1))
                base_num_actions = int(getattr(env, "base_num_actions", env.num_actions))
                expected_shape = (
                    current_batch,
                    action_chunk_size * base_num_actions,
                )
                if tuple(executed_actions.shape) != expected_shape or base_num_actions != 1:
                    raise ValueError(
                        "The policy action sampler must return one scalar base action per chunk position; "
                        f"received shape {tuple(policy_actions.shape)}."
                    )
                # Only the first chunk element is executed from the queried
                # heading. Later elements are open-loop actions at successor
                # states and are therefore not samples of pi(a | queried s).
                first_actions = executed_actions.reshape(
                    current_batch,
                    action_chunk_size,
                    base_num_actions,
                )[:, 0, 0]
                state_samples.append(first_actions.detach().cpu().numpy())
                remaining -= current_batch
            samples[heading_index] = np.concatenate(state_samples)
    return samples


def paper_action_histogram(actions: np.ndarray, *, num_bins: int = 60) -> dict[str, Any]:
    """Return the raw histogram representation used by the paper figure code.

    This intentionally performs no smoothing, peak detection, or pass/fail
    classification.  Matplotlib's ``density=True`` histogram in the DMERL
    figure tool is represented by the ``density`` field below.
    """
    values = np.asarray(actions, dtype=np.float64).reshape(-1)
    if values.size < 1:
        raise ValueError("At least one policy sample is required.")
    if num_bins < 1:
        raise ValueError("`num_bins` must be positive.")
    if np.any(~np.isfinite(values)):
        raise FloatingPointError("Non-finite TurningDoubleWell action samples detected.")
    if np.any((values < -1.0) | (values > 1.0)):
        raise ValueError("Evaluator expects final executed actions in [-1, 1].")

    counts, edges = np.histogram(values, bins=int(num_bins), range=(-1.0, 1.0), density=False)
    density, _ = np.histogram(values, bins=int(num_bins), range=(-1.0, 1.0), density=True)
    return {
        "num_samples": int(values.size),
        "num_bins": int(num_bins),
        "bin_edges": edges.tolist(),
        "counts": counts.astype(np.int64).tolist(),
        "density": density.astype(np.float64).tolist(),
        "mean_action": float(values.mean()),
        "mean_absolute_action": float(np.abs(values).mean()),
    }


def evaluate_paper_compatible_policy(
    sample_actions: ActionSampler,
    env: TurningDoubleWellVecEnv,
    *,
    behavior_action_sampler: ActionSampler | None = None,
    samples_per_heading: int = 5000,
    episodes_per_heading: int | None = None,
    sampling_batch_size: int | None = None,
    seed: int = 0,
    num_bins: int = 60,
) -> dict[str, Any]:
    """Produce the paper-style per-heading action-histogram report.

    The defaults match ``eval_models/make_tdw_paper_figures.py`` in DMERL.
    The paper establishes multimodality visually, so this report deliberately
    contains no automated ``pass`` field or acceptance threshold.
    """
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    samples = sample_state_conditioned_actions(
        sample_actions,
        env,
        samples_per_heading=samples_per_heading,
        batch_size=sampling_batch_size,
    )

    per_heading = [
        {
            "heading_index": heading_index,
            "heading_degrees": heading_degrees(heading_index),
            "action_histogram": paper_action_histogram(samples[heading_index], num_bins=num_bins),
        }
        for heading_index in range(NUM_HEADING_STATES)
    ]

    result: dict[str, Any] = {
        "schema_version": 1,
        "evaluation_profile": "paper_compatible_histograms",
        "environment": "TurningDoubleWell",
        "num_heading_states": NUM_HEADING_STATES,
        "well_actions": [-WELL_ACTION, WELL_ACTION],
        "action_transform": env.action_transform,
        "samples_per_heading": int(samples_per_heading),
        "histogram_bins": int(num_bins),
        "automated_acceptance_threshold": None,
        "per_heading": per_heading,
    }

    if episodes_per_heading is not None:
        torch.manual_seed(int(seed) + 1)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed) + 1)
        result["behavior"] = evaluate_returns_by_starting_heading(
            (sample_actions if behavior_action_sampler is None else behavior_action_sampler),
            env,
            episodes_per_heading=episodes_per_heading,
        )
    return result


def _state_visitation_summary(
    heading_trajectory: torch.Tensor,
    starting_headings: torch.Tensor,
) -> dict[str, Any]:
    """Summarize heading visitation, including initial and post-step states."""

    def counts_and_fractions(values: torch.Tensor) -> tuple[list[int], list[float]]:
        counts = torch.bincount(values.reshape(-1), minlength=NUM_HEADING_STATES)
        fractions = counts.to(torch.float64) / max(int(counts.sum().item()), 1)
        return counts.detach().cpu().tolist(), fractions.detach().cpu().tolist()

    counts, fractions = counts_and_fractions(heading_trajectory)
    per_starting_heading = []
    for heading_index in range(NUM_HEADING_STATES):
        selector = starting_headings == heading_index
        state_counts, state_fractions = counts_and_fractions(heading_trajectory[:, selector])
        per_starting_heading.append({
            "starting_heading_index": heading_index,
            "starting_heading_degrees": heading_degrees(heading_index),
            "counts": state_counts,
            "fractions": state_fractions,
        })

    return {
        "includes_initial_state": True,
        "num_recorded_states": int(heading_trajectory.numel()),
        "counts": counts,
        "fractions": fractions,
        "per_starting_heading": per_starting_heading,
    }


def _spatial_trajectory_summary(
    position_trajectory: torch.Tensor,
    starting_headings: torch.Tensor,
) -> dict[str, Any]:
    """Summarize the unobserved 2-D trajectories tracked by the source task."""
    increments = position_trajectory[1:] - position_trajectory[:-1]
    path_lengths = increments.norm(dim=-1).sum(dim=0)
    final_positions = position_trajectory[-1]
    final_distances = final_positions.norm(dim=-1)

    def summarize(selector: torch.Tensor) -> dict[str, Any]:
        selected_positions = position_trajectory[:, selector]
        selected_final = final_positions[selector]
        selected_distances = final_distances[selector]
        selected_lengths = path_lengths[selector]
        flattened = selected_positions.reshape(-1, 2)
        return {
            "num_trajectories": int(selector.sum().item()),
            "mean_final_position": selected_final.mean(dim=0).detach().cpu().tolist(),
            "std_final_position": selected_final.std(dim=0, unbiased=False).detach().cpu().tolist(),
            "mean_final_distance_from_origin": float(selected_distances.mean().item()),
            "std_final_distance_from_origin": float(selected_distances.std(unbiased=False).item()),
            "mean_path_length": float(selected_lengths.mean().item()),
            "coordinate_bounds": {
                "min": flattened.amin(dim=0).detach().cpu().tolist(),
                "max": flattened.amax(dim=0).detach().cpu().tolist(),
            },
        }

    all_selector = torch.ones_like(starting_headings, dtype=torch.bool)
    result = summarize(all_selector)
    result["includes_initial_position"] = True
    result["per_starting_heading"] = [
        {
            "starting_heading_index": heading_index,
            "starting_heading_degrees": heading_degrees(heading_index),
            **summarize(starting_headings == heading_index),
        }
        for heading_index in range(NUM_HEADING_STATES)
    ]
    return result


def evaluate_returns_by_starting_heading(
    sample_actions: ActionSampler,
    env: TurningDoubleWellVecEnv,
    *,
    episodes_per_heading: int,
) -> dict[str, Any]:
    """Run complete episodes from a balanced set of starting headings."""
    if episodes_per_heading < 1:
        raise ValueError("`episodes_per_heading` must be positive.")
    required_envs = NUM_HEADING_STATES * episodes_per_heading
    if env.num_envs != required_envs:
        raise ValueError(
            "Return evaluation needs exactly 8 * episodes_per_heading environments; "
            f"expected {required_envs}, got {env.num_envs}."
        )

    starting_headings = torch.arange(
        NUM_HEADING_STATES,
        dtype=torch.long,
        device=env.device,
    ).repeat_interleave(episodes_per_heading)
    observations = env.reset_to_heading_indices(starting_headings)
    returns = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    heading_trajectory = [env.heading_index.clone()]
    position_trajectory = [env.position.clone()]

    environment_steps_per_policy_step = int(
        getattr(env, "environment_steps_per_policy_step", 1)
    )
    maximum_policy_steps = math.ceil(
        int(env.max_episode_length) / environment_steps_per_policy_step
    )
    with torch.inference_mode():
        for step_index in range(maximum_policy_steps):
            policy_actions = sample_actions(observations)
            observations, rewards, dones, extras = env.step(policy_actions)
            returns.add_(rewards)
            chunk_extras = extras.get("action_chunk_step_extras")
            chunk_active = extras.get("action_chunk_active")
            if isinstance(chunk_extras, dict) and chunk_active is not None:
                active = torch.as_tensor(chunk_active, device=env.device, dtype=torch.bool)
                headings = chunk_extras["transition_heading_indices"]
                positions = chunk_extras["transition_positions"]
                for chunk_step in range(active.shape[0]):
                    if torch.all(active[chunk_step]):
                        heading_trajectory.append(headings[chunk_step].clone())
                        position_trajectory.append(positions[chunk_step].clone())
            else:
                heading_trajectory.append(extras["transition_heading_indices"].clone())
                position_trajectory.append(extras["transition_positions"].clone())
            if step_index + 1 < maximum_policy_steps and torch.any(dones):
                raise RuntimeError("TurningDoubleWell episode terminated before its configured horizon.")
        if not torch.all(dones):
            raise RuntimeError("TurningDoubleWell episode did not time out at its configured horizon.")

    stacked_headings = torch.stack(heading_trajectory)
    stacked_positions = torch.stack(position_trajectory)
    return_array = returns.detach().cpu().numpy().reshape(NUM_HEADING_STATES, episodes_per_heading)
    per_heading = []
    for heading_index in range(NUM_HEADING_STATES):
        state_returns = return_array[heading_index]
        per_heading.append({
            "heading_index": heading_index,
            "heading_degrees": heading_degrees(heading_index),
            "num_episodes": episodes_per_heading,
            "mean_episode_return": float(state_returns.mean()),
            "std_episode_return": float(state_returns.std()),
            "min_episode_return": float(state_returns.min()),
            "max_episode_return": float(state_returns.max()),
            "mean_reward_per_step": float(state_returns.mean() / env.max_episode_length),
        })

    return {
        "episodes_per_heading": episodes_per_heading,
        "num_episodes": int(return_array.size),
        "horizon": int(env.max_episode_length),
        "mean_episode_return": float(return_array.mean()),
        "std_episode_return": float(return_array.std()),
        "mean_reward_per_step": float(return_array.mean() / env.max_episode_length),
        "per_heading": per_heading,
        "state_visitation": _state_visitation_summary(stacked_headings, starting_headings),
        "spatial_trajectory": _spatial_trajectory_summary(stacked_positions, starting_headings),
    }


def evaluate_extended_multimodal_policy(
    sample_actions: ActionSampler,
    env: TurningDoubleWellVecEnv,
    *,
    samples_per_heading: int = 4096,
    episodes_per_heading: int | None = None,
    sampling_batch_size: int | None = None,
    seed: int = 0,
    num_bins: int = 4001,
    bandwidth: float = 0.02,
    prominence_fraction: float = 0.05,
    minimum_separation: float = 0.04,
    peak_tolerance: float = 0.10,
    minimum_required_sign_mass: float = 0.10,
    maximum_symmetry_tv: float = 0.35,
) -> dict[str, Any]:
    """Run the extended automated multimodality diagnostic.

    Its acceptance thresholds are deliberately reported as local diagnostic
    choices and must not be presented as paper-defined benchmark thresholds.
    """
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    samples = sample_state_conditioned_actions(
        sample_actions,
        env,
        samples_per_heading=samples_per_heading,
        batch_size=sampling_batch_size,
    )

    per_heading = []
    for heading_index in range(NUM_HEADING_STATES):
        analysis = analyze_state_actions(
            samples[heading_index],
            num_bins=num_bins,
            bandwidth=bandwidth,
            prominence_fraction=prominence_fraction,
            minimum_separation=minimum_separation,
            peak_tolerance=peak_tolerance,
        )
        per_heading.append({
            "heading_index": heading_index,
            "heading_degrees": heading_degrees(heading_index),
            **analysis,
        })

    exact_coverage = [bool(record["exact_two_mode_coverage"]) for record in per_heading]
    both_modes = [bool(record["has_both_expected_modes"]) for record in per_heading]
    minimum_sign_mass = min(float(record["minimum_sign_mass"]) for record in per_heading)
    maximum_observed_symmetry_tv = max(float(record["mirrored_histogram_total_variation"]) for record in per_heading)
    all_states_exact = all(exact_coverage)
    all_states_have_both = all(both_modes)
    benchmark_pass = (
        all_states_exact
        and minimum_sign_mass >= minimum_required_sign_mass
        and maximum_observed_symmetry_tv <= maximum_symmetry_tv
    )

    result: dict[str, Any] = {
        "schema_version": 1,
        "evaluation_profile": "extended_automated_diagnostic",
        "criteria_provenance": "Repository extended diagnostic; not specified by the paper or DMERL figure code",
        "environment": "TurningDoubleWell",
        "num_heading_states": NUM_HEADING_STATES,
        "well_actions": [-WELL_ACTION, WELL_ACTION],
        "action_transform": env.action_transform,
        "samples_per_heading": samples_per_heading,
        "mode_detection": {
            "num_bins": num_bins,
            "gaussian_bandwidth": bandwidth,
            "relative_prominence": prominence_fraction,
            "minimum_separation": minimum_separation,
            "expected_peak_tolerance": peak_tolerance,
        },
        "acceptance_thresholds": {
            "minimum_sign_mass": minimum_required_sign_mass,
            "maximum_mirrored_histogram_total_variation": maximum_symmetry_tv,
        },
        "per_heading": per_heading,
        "states_with_exact_two_mode_coverage": int(sum(exact_coverage)),
        "states_with_both_expected_modes": int(sum(both_modes)),
        "state_coverage_fraction": float(sum(exact_coverage) / NUM_HEADING_STATES),
        "all_states_exact_two_mode_coverage": all_states_exact,
        "all_states_have_both_expected_modes": all_states_have_both,
        "minimum_observed_sign_mass": minimum_sign_mass,
        "maximum_observed_mirrored_histogram_total_variation": maximum_observed_symmetry_tv,
        "multimodal_benchmark_pass": benchmark_pass,
    }

    if episodes_per_heading is not None:
        torch.manual_seed(int(seed) + 1)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed) + 1)
        result["returns"] = evaluate_returns_by_starting_heading(
            sample_actions,
            env,
            episodes_per_heading=episodes_per_heading,
        )
    return result


def evaluate_multimodal_policy(
    sample_actions: ActionSampler,
    env: TurningDoubleWellVecEnv,
    **kwargs: Any,
) -> dict[str, Any]:
    """Backward-compatible alias for :func:`evaluate_extended_multimodal_policy`."""
    return evaluate_extended_multimodal_policy(sample_actions, env, **kwargs)
