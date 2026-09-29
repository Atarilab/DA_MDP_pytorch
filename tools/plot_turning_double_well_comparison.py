#!/usr/bin/env python3
"""Plot TurningDoubleWell ``paper_and_extended`` evaluation reports.

Each row shows one evaluated policy and each column shows one heading state.
The filled steps are the paper-compatible raw action densities.  Dashed lines
mark the benchmark's expected wells, while solid lines and triangles mark
modes found by the extended diagnostic.  :func:`save_evaluation_grid` is the
generic renderer; the historical two-report CLI remains available below.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class HeadingHistogram:
    """Paper histogram and extended modes for one heading state."""

    heading_index: int
    heading_degrees: float
    bin_edges: np.ndarray
    density: np.ndarray
    mode_positions: np.ndarray
    has_both_expected_modes: bool


@dataclass(frozen=True)
class EvaluationRun:
    """Validated fields needed to draw one evaluation row."""

    label: str
    source: pathlib.Path
    expected_modes: tuple[float, float]
    headings: tuple[HeadingHistogram, ...]

    @property
    def states_with_both_expected_modes(self) -> int:
        return sum(record.has_both_expected_modes for record in self.headings)


def _require_mapping(value: Any, *, source: pathlib.Path, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{source}: `{field}` must be a JSON object.")
    return value


def _records_by_heading(
    value: Any,
    *,
    source: pathlib.Path,
    field: str,
) -> dict[int, dict[str, Any]]:
    if not isinstance(value, list):
        raise ValueError(f"{source}: `{field}` must be a JSON array.")
    records: dict[int, dict[str, Any]] = {}
    for position, raw_record in enumerate(value):
        record = _require_mapping(
            raw_record,
            source=source,
            field=f"{field}[{position}]",
        )
        if "heading_index" not in record:
            raise ValueError(f"{source}: `{field}[{position}].heading_index` is missing.")
        heading_index = int(record["heading_index"])
        if heading_index in records:
            raise ValueError(f"{source}: duplicate heading index {heading_index} in `{field}`.")
        records[heading_index] = record
    return records


def _finite_vector(
    value: Any,
    *,
    source: pathlib.Path,
    field: str,
) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{source}: `{field}` must contain numeric values.") from error
    if vector.ndim != 1:
        raise ValueError(f"{source}: `{field}` must be one-dimensional.")
    if np.any(~np.isfinite(vector)):
        raise ValueError(f"{source}: `{field}` contains a non-finite value.")
    return vector


def load_evaluation(path: pathlib.Path, *, label: str) -> EvaluationRun:
    """Load and validate a combined paper/extended evaluator JSON file."""
    source = pathlib.Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{source}: invalid JSON ({error}).") from error
    payload = _require_mapping(payload, source=source, field="<root>")
    reports = _require_mapping(payload.get("reports"), source=source, field="reports")
    paper = _require_mapping(reports.get("paper"), source=source, field="reports.paper")
    extended = _require_mapping(
        reports.get("extended"),
        source=source,
        field="reports.extended",
    )

    if paper.get("evaluation_profile") != "paper_compatible_histograms":
        raise ValueError(
            f"{source}: `reports.paper` is not a paper-compatible histogram report."
        )
    if extended.get("evaluation_profile") != "extended_automated_diagnostic":
        raise ValueError(
            f"{source}: `reports.extended` is not an extended diagnostic report."
        )

    expected = _finite_vector(
        paper.get("well_actions"),
        source=source,
        field="reports.paper.well_actions",
    )
    if expected.size != 2:
        raise ValueError(f"{source}: `reports.paper.well_actions` must contain two actions.")
    expected.sort()

    paper_records = _records_by_heading(
        paper.get("per_heading"),
        source=source,
        field="reports.paper.per_heading",
    )
    extended_records = _records_by_heading(
        extended.get("per_heading"),
        source=source,
        field="reports.extended.per_heading",
    )
    if set(paper_records) != set(extended_records):
        raise ValueError(
            f"{source}: paper and extended reports have different heading indices "
            f"({sorted(paper_records)} versus {sorted(extended_records)})."
        )
    if sorted(paper_records) != list(range(8)):
        raise ValueError(
            f"{source}: TurningDoubleWell requires heading indices 0 through 7; "
            f"found {sorted(paper_records)}."
        )

    headings = []
    for heading_index in sorted(paper_records):
        paper_record = paper_records[heading_index]
        extended_record = extended_records[heading_index]
        histogram = _require_mapping(
            paper_record.get("action_histogram"),
            source=source,
            field=f"reports.paper.per_heading[{heading_index}].action_histogram",
        )
        edges = _finite_vector(
            histogram.get("bin_edges"),
            source=source,
            field=f"reports.paper.per_heading[{heading_index}].action_histogram.bin_edges",
        )
        density = _finite_vector(
            histogram.get("density"),
            source=source,
            field=f"reports.paper.per_heading[{heading_index}].action_histogram.density",
        )
        if edges.size != density.size + 1:
            raise ValueError(
                f"{source}: heading {heading_index} must have one more bin edge "
                "than density value."
            )
        if density.size == 0 or np.any(density < 0.0):
            raise ValueError(
                f"{source}: heading {heading_index} has an empty or negative density."
            )
        if np.any(np.diff(edges) <= 0.0):
            raise ValueError(
                f"{source}: heading {heading_index} histogram edges are not increasing."
            )
        modes = _finite_vector(
            extended_record.get("mode_positions"),
            source=source,
            field=f"reports.extended.per_heading[{heading_index}].mode_positions",
        )
        if np.any((modes < edges[0]) | (modes > edges[-1])):
            raise ValueError(
                f"{source}: heading {heading_index} has a detected mode outside "
                "the histogram range."
            )

        paper_degrees = float(paper_record["heading_degrees"])
        extended_degrees = float(extended_record["heading_degrees"])
        if not np.isfinite(paper_degrees) or not np.isclose(
            paper_degrees,
            extended_degrees,
        ):
            raise ValueError(
                f"{source}: paper and extended heading angles disagree for "
                f"heading {heading_index}."
            )
        headings.append(
            HeadingHistogram(
                heading_index=heading_index,
                heading_degrees=paper_degrees,
                bin_edges=edges,
                density=density,
                mode_positions=modes,
                has_both_expected_modes=bool(
                    extended_record.get("has_both_expected_modes", False)
                ),
            )
        )

    return EvaluationRun(
        label=str(label),
        source=source.resolve(),
        expected_modes=(float(expected[0]), float(expected[1])),
        headings=tuple(headings),
    )


def _angle_label(angle_degrees: float) -> str:
    rounded = round(angle_degrees)
    value = str(rounded) if np.isclose(angle_degrees, rounded) else f"{angle_degrees:g}"
    return f"{value}°"


def _validate_compatible_runs(
    runs: Sequence[EvaluationRun],
) -> tuple[EvaluationRun, ...]:
    resolved_runs = tuple(runs)
    if not resolved_runs:
        raise ValueError("At least one evaluation report is required.")

    reference = resolved_runs[0]
    reference_indices = [record.heading_index for record in reference.headings]
    for run in resolved_runs[1:]:
        if run.expected_modes != reference.expected_modes:
            raise ValueError(
                "Evaluation reports contain different expected well actions: "
                f"{reference.expected_modes} in {reference.source} versus "
                f"{run.expected_modes} in {run.source}."
            )
        indices = [record.heading_index for record in run.headings]
        if indices != reference_indices:
            raise ValueError(
                "Evaluation reports contain different heading indices: "
                f"{reference_indices} in {reference.source} versus "
                f"{indices} in {run.source}."
            )
    return resolved_runs


def save_evaluation_grid(
    runs: Sequence[EvaluationRun],
    *,
    output_prefix: pathlib.Path,
    title: str | None = None,
    dpi: int = 180,
    write_pdf: bool = True,
) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Render one row per evaluation and one column per heading state."""
    resolved_runs = _validate_compatible_runs(runs)
    if dpi < 1:
        raise ValueError("`dpi` must be positive.")

    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
    except ImportError as error:
        raise RuntimeError(
            "This plotting tool requires matplotlib. Install the repository's "
            "`mujoco-playground` optional dependencies or install matplotlib."
        ) from error

    colors = (
        "#2878B5",
        "#E1812C",
        "#59A14F",
        "#B07AA1",
        "#E15759",
        "#76B7B2",
        "#F28E2B",
        "#4E79A7",
        "#EDC948",
        "#9C755F",
    )
    row_count = len(resolved_runs)
    heading_count = len(resolved_runs[0].headings)
    figure, axes = plt.subplots(
        row_count,
        heading_count,
        figsize=(22.0, 2.55 * row_count + 1.35),
        sharex=True,
        sharey="col",
        squeeze=False,
    )
    for row_index, run in enumerate(resolved_runs):
        color = colors[row_index % len(colors)]
        for column_index, record in enumerate(run.headings):
            axis = axes[row_index, column_index]
            axis.stairs(
                record.density,
                record.bin_edges,
                fill=True,
                color=color,
                alpha=0.56,
                linewidth=1.0,
                zorder=1,
            )
            for expected_mode in run.expected_modes:
                axis.axvline(
                    expected_mode,
                    color="#4D4D4D",
                    linestyle=(0, (4, 3)),
                    linewidth=1.15,
                    zorder=2,
                )
            for detected_mode in record.mode_positions:
                axis.axvline(
                    detected_mode,
                    color="#C44E52",
                    linewidth=1.25,
                    alpha=0.9,
                    zorder=3,
                )
                axis.plot(
                    [detected_mode],
                    [0.98],
                    marker="v",
                    markersize=4.0,
                    color="#C44E52",
                    transform=axis.get_xaxis_transform(),
                    clip_on=False,
                    zorder=4,
                )
            axis.set_xlim(record.bin_edges[0], record.bin_edges[-1])
            axis.grid(axis="y", color="#D8D8D8", linewidth=0.55, alpha=0.75)
            axis.spines["top"].set_visible(False)
            axis.spines["right"].set_visible(False)
            axis.tick_params(labelsize=8)
            axis.text(
                0.97,
                0.94,
                "both: yes" if record.has_both_expected_modes else "both: no",
                color="#2E7D32" if record.has_both_expected_modes else "#B23A48",
                ha="right",
                va="top",
                fontsize=7,
                fontweight="bold",
                transform=axis.transAxes,
                zorder=5,
            )
            if row_index == 0:
                axis.set_title(
                    f"Heading {record.heading_index}\n{_angle_label(record.heading_degrees)}",
                    fontsize=10,
                )
            if row_index == row_count - 1:
                axis.set_xlabel("Action", fontsize=9)
            if column_index == 0:
                axis.set_ylabel("Probability density", fontsize=9)

    figure.tight_layout(rect=(0.085, 0.04, 0.995, 0.86), h_pad=1.3, w_pad=0.7)
    for row_index, run in enumerate(resolved_runs):
        row_bounds = axes[row_index, 0].get_position()
        figure.text(
            0.012,
            0.5 * (row_bounds.y0 + row_bounds.y1),
            f"{run.label}\nBoth wells: "
            f"{run.states_with_both_expected_modes}/{len(run.headings)}",
            ha="left",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    resolved_title = title or "TurningDoubleWell learned-policy histograms"
    figure.suptitle(resolved_title, fontsize=14, y=0.985)
    legend_handles = [
        Patch(facecolor=colors[0], alpha=0.56, label="Action density"),
        Line2D(
            [0],
            [0],
            color="#4D4D4D",
            linestyle=(0, (4, 3)),
            linewidth=1.15,
            label="Expected modes",
        ),
        Line2D(
            [0],
            [0],
            color="#C44E52",
            marker="v",
            linewidth=1.25,
            markersize=4.0,
            label="Detected modes",
        ),
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=3,
        frameon=False,
        fontsize=9,
    )

    prefix = pathlib.Path(output_prefix)
    if prefix.suffix.lower() in {".png", ".pdf"}:
        prefix = prefix.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = prefix.parent / f"{prefix.name}.png"
    pdf_path = prefix.parent / f"{prefix.name}.pdf" if write_pdf else None
    try:
        figure.savefig(png_path, dpi=int(dpi), bbox_inches="tight")
        if pdf_path is not None:
            figure.savefig(pdf_path, bbox_inches="tight")
    finally:
        plt.close(figure)
    return png_path, pdf_path


def save_comparison_plot(
    endpoint: EvaluationRun,
    shared: EvaluationRun,
    *,
    output_prefix: pathlib.Path,
    title: str | None = None,
    dpi: int = 180,
    write_pdf: bool = True,
) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Render the historical endpoint-versus-shared two-row figure."""
    return save_evaluation_grid(
        (endpoint, shared),
        output_prefix=output_prefix,
        title=title or f"{endpoint.label} vs {shared.label}",
        dpi=dpi,
        write_pdf=write_pdf,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot paper histograms and extended detected modes for endpoint and "
            "shared-transition-coefficient TurningDoubleWell evaluations."
        )
    )
    parser.add_argument(
        "--endpoint",
        type=pathlib.Path,
        required=True,
        help="Endpoint-coefficient `evaluation_final_both.json`.",
    )
    parser.add_argument(
        "--shared",
        type=pathlib.Path,
        required=True,
        help="Shared-transition-coefficient `evaluation_final_both.json`.",
    )
    parser.add_argument("--endpoint-label", default="Endpoint coefficient")
    parser.add_argument("--shared-label", default="Shared transition coefficient")
    parser.add_argument(
        "--title",
        default=None,
        help="Figure title; defaults to '<endpoint-label> vs <shared-label>'.",
    )
    parser.add_argument(
        "--output-prefix",
        type=pathlib.Path,
        required=True,
        help="Output path without an extension; PNG and PDF are written by default.",
    )
    parser.add_argument("--dpi", type=int, default=180, help="PNG resolution.")
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Write only the PNG output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    endpoint = load_evaluation(args.endpoint, label=args.endpoint_label)
    shared = load_evaluation(args.shared, label=args.shared_label)
    png_path, pdf_path = save_comparison_plot(
        endpoint,
        shared,
        output_prefix=args.output_prefix,
        title=args.title,
        dpi=args.dpi,
        write_pdf=not args.no_pdf,
    )
    print(f"Wrote {png_path}")
    if pdf_path is not None:
        print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
