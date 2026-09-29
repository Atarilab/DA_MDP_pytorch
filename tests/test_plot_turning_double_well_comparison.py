from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.plot_turning_double_well_comparison import (
    load_evaluation,
    main,
    save_evaluation_grid,
)
from tools.plot_turning_double_well_history import main as history_main


def _evaluation_payload(*, detected_offset: float = 0.0) -> dict:
    edges = np.linspace(-1.0, 1.0, 61)
    centers = 0.5 * (edges[:-1] + edges[1:])
    density = np.exp(-0.5 * np.square((centers + 0.5) / 0.08))
    density += np.exp(-0.5 * np.square((centers - 0.5) / 0.08))
    density /= density.sum() * (edges[1] - edges[0])

    paper_records = []
    extended_records = []
    for heading_index in reversed(range(8)):
        heading_degrees = (heading_index * 45.0 + 180.0) % 360.0 - 180.0
        paper_records.append(
            {
                "heading_index": heading_index,
                "heading_degrees": heading_degrees,
                "action_histogram": {
                    "num_samples": 5000,
                    "num_bins": 60,
                    "bin_edges": edges.tolist(),
                    "counts": [0] * 60,
                    "density": density.tolist(),
                },
            }
        )
        extended_records.append(
            {
                "heading_index": heading_index,
                "heading_degrees": heading_degrees,
                "mode_positions": [
                    -0.5 + detected_offset,
                    0.5 + detected_offset,
                ],
                "has_both_expected_modes": True,
            }
        )
    return {
        "schema_version": 1,
        "evaluation_profile": "paper_and_extended",
        "reports": {
            "paper": {
                "evaluation_profile": "paper_compatible_histograms",
                "well_actions": [-0.5, 0.5],
                "per_heading": paper_records,
            },
            "extended": {
                "evaluation_profile": "extended_automated_diagnostic",
                "per_heading": extended_records,
            },
        },
    }


class TurningDoubleWellComparisonPlotTest(unittest.TestCase):
    def test_loader_joins_and_sorts_reports_by_heading_index(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "evaluation.json"
            path.write_text(json.dumps(_evaluation_payload()), encoding="utf-8")

            run = load_evaluation(path, label="test")

        self.assertEqual([record.heading_index for record in run.headings], list(range(8)))
        self.assertEqual(run.expected_modes, (-0.5, 0.5))
        self.assertEqual(run.states_with_both_expected_modes, 8)

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") is not None,
        "matplotlib is not installed",
    )
    def test_cli_writes_png_and_pdf_from_synthetic_reports(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            endpoint_path = root / "endpoint.json"
            shared_path = root / "shared.json"
            endpoint_path.write_text(json.dumps(_evaluation_payload()), encoding="utf-8")
            shared_path.write_text(
                json.dumps(_evaluation_payload(detected_offset=0.01)),
                encoding="utf-8",
            )
            prefix = root / "comparison"

            main(
                [
                    "--endpoint",
                    str(endpoint_path),
                    "--shared",
                    str(shared_path),
                    "--endpoint-label",
                    "Endpoint test",
                    "--shared-label",
                    "Shared test",
                    "--title",
                    "Synthetic comparison",
                    "--output-prefix",
                    str(prefix),
                ]
            )

            self.assertEqual(prefix.with_suffix(".png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertTrue(prefix.with_suffix(".pdf").read_bytes().startswith(b"%PDF"))

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") is not None,
        "matplotlib is not installed",
    )
    def test_history_cli_supports_a_single_report(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_path = root / "checkpoint.json"
            report_path.write_text(json.dumps(_evaluation_payload()), encoding="utf-8")
            prefix = root / "single_checkpoint"

            history_main(
                [
                    "--report",
                    f"1.0M steps={report_path}",
                    "--output-prefix",
                    str(prefix),
                    "--no-pdf",
                ]
            )

            self.assertEqual(prefix.with_suffix(".png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertFalse(prefix.with_suffix(".pdf").exists())

    @unittest.skipUnless(
        importlib.util.find_spec("matplotlib") is not None,
        "matplotlib is not installed",
    )
    def test_generic_renderer_supports_multiple_checkpoint_rows(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = []
            for checkpoint_index in range(3):
                report_path = root / f"checkpoint_{checkpoint_index}.json"
                report_path.write_text(
                    json.dumps(
                        _evaluation_payload(detected_offset=checkpoint_index * 0.005)
                    ),
                    encoding="utf-8",
                )
                runs.append(
                    load_evaluation(
                        report_path,
                        label=f"Checkpoint {checkpoint_index}",
                    )
                )

            png_path, pdf_path = save_evaluation_grid(
                runs,
                output_prefix=root / "history",
                title="Synthetic checkpoint history",
            )

            self.assertEqual(png_path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertIsNotNone(pdf_path)
            assert pdf_path is not None
            self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
