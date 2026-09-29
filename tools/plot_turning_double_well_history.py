#!/usr/bin/env python3
"""Plot one or more TurningDoubleWell checkpoint evaluation reports.

Example:

    python tools/plot_turning_double_well_history.py \
      --report "1.0M steps=logs/run/evaluation_1015808_both.json" \
      --report "3.3M steps=logs/run/evaluation_3276800_both.json" \
      --output-prefix logs/run/learned_histogram_history

Every ``--report`` adds one row.  Each row contains all eight heading states,
the paper-compatible action density, expected wells, detected modes, and
per-state plus aggregate two-well coverage.
"""

from __future__ import annotations

import argparse
import pathlib

if __package__:
    from tools.plot_turning_double_well_comparison import (
        load_evaluation,
        save_evaluation_grid,
    )
else:
    from plot_turning_double_well_comparison import (
        load_evaluation,
        save_evaluation_grid,
    )


def labeled_report(value: str) -> tuple[str, pathlib.Path]:
    """Parse a ``LABEL=PATH`` command-line value."""
    label, separator, raw_path = value.partition("=")
    label = label.strip()
    raw_path = raw_path.strip()
    if not separator or not label or not raw_path:
        raise argparse.ArgumentTypeError(
            "A report must use `LABEL=PATH`, for example "
            "`--report '1.0M steps=logs/run/evaluation.json'`."
        )
    return label, pathlib.Path(raw_path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot one or more TurningDoubleWell paper-and-extended checkpoint "
            "evaluations as an N-by-8 histogram grid."
        )
    )
    parser.add_argument(
        "--report",
        action="append",
        type=labeled_report,
        required=True,
        metavar="LABEL=PATH",
        help=(
            "Labeled `evaluation_*_both.json` input. Repeat this option to add "
            "checkpoint rows in temporal order."
        ),
    )
    parser.add_argument(
        "--title",
        default="TurningDoubleWell learned-policy histograms",
        help="Figure title.",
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
    runs = [
        load_evaluation(report_path, label=label)
        for label, report_path in args.report
    ]
    png_path, pdf_path = save_evaluation_grid(
        runs,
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
