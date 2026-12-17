"""Consolidated compositor, distribution, and event-sequence panel upgrade tests.

Consolidates test_compositor_upgrade, test_distribution_upgrade, and test_sequence_upgrade.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brainplot._spec import compose as brain_plot
from brainplot._spec import sequence as seq
from brainplot._spec.distribution import draw_distribution, plot_distribution

SEQ_HEADER = "subject,trial,state,start_ms,end_ms\n"
SEQ_CSV = SEQ_HEADER + (
    "01,1,B,500,700\n"
    "01,1,A,0,100\n"
    "01,1,C,700,800\n"
    "02,1,B,100,200\n"
    "02,1,C,200,300\n"
    "01,1,A,100,300\n"
    "01,2,C,0,200\n"
    "02,1,C,300,350\n"
)


class CompositorUpgrade(unittest.TestCase):
    def test_bad_geometry_is_reported_without_reading_data(self):
        for delta, message in [
            ({"layout": {"cols": 0}}, "positive integers"),
            ({"layout": {"rows": 1, "cols": 2}}, "overlaps"),
            ({"layout": {"rows": 1, "cols": 1}}, "extends beyond"),
            ({"width_mm": float("inf")}, "positive finite"),
            ({"name": "../wrong"}, "filename stem"),
        ]:
            spec = {
                "panels": [
                    {"type": "erp_table", "data": "unused", "row": 0, "col": 0},
                    {"type": "erp_table", "data": "unused", "row": 0, "col": 0, "colspan": 2, "sharex_with": 1},
                ],
                **delta,
            }
            self.assertTrue(any(message in e for e in brain_plot.validate_contract(spec)))

    def test_rejects_forward_axes_reference(self):
        spec = {
            "panels": [
                {"type": "erp_table", "data": "unused", "sharex_with": 1},
                {"type": "erp_table", "data": "unused"},
            ]
        }
        self.assertIn("earlier panel", " ".join(brain_plot.validate_contract(spec)))

    def test_resumes_version_from_archive_and_partial_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            history = root / "_history"
            history.mkdir()
            (history / "plot_v04.svg").write_bytes(b"archived")
            (root / "plot_v04.svg").write_bytes(b"active")
            (root / "plot_v09.pdf").write_bytes(b"partial")
            self.assertEqual(brain_plot._next_versioned_stem(root, "plot").name, "plot_v10")
            self.assertEqual((history / "plot_v04.svg").read_bytes(), b"archived")
            self.assertEqual((root / "plot_v04.svg").read_bytes(), b"active")
            self.assertEqual((history / "plot_v09.pdf").read_bytes(), b"partial")

    def test_catalogue_lists_real_routes_without_data(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(brain_plot.main(["list-types"]), 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(len(data["standalone"]["distribution"]), 5)
        self.assertEqual(len(data["standalone"]["sequence"]), 4)
        self.assertIn("brain-accessible", data["presets"])
        self.assertIn("erp_table", data["panels"])


class DistributionUpgrade(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(
            {
                "group": ["A"] * 4 + ["B"] * 4,
                "value": [1, 1, 2, 4, 4, 4, 5, 7],
                "pre": np.arange(8),
                "post": np.arange(8) + np.array([-0.25, 0.6, 0.2, 1, 2, 0.5, 1, 0.9]),
            }
        )

    def spec(self, kind, **kwargs):
        return {"kind": kind, "data": "data.csv", "out": "plot", "dpi": 150, **kwargs}

    def draw(self, spec):
        fig, facts = draw_distribution(self.frame, spec)
        self.addCleanup(plt.close, fig)
        fig.canvas.draw()
        return fig, facts

    def test_ecdf_integrates_ties(self):
        fig, facts = self.draw(self.spec("ecdf", value="value", group="group", group_order=["B", "A"]))
        curve = fig.axes[0].lines[0]
        self.assertEqual(curve.get_drawstyle(), "steps-post")
        np.testing.assert_array_equal(curve.get_ydata(), [0.0, 0.5, 0.75, 1.0, 1.0])
        self.assertEqual(list(facts["group_sizes"]), ["B", "A"])

    def test_paired_delta_has_no_fabricated_ci(self):
        _, facts = self.draw(self.spec("paired-delta", before="pre", after="post"))
        self.assertAlmostEqual(facts["mean_difference"], float((self.frame.post - self.frame.pre).mean()))
        self.assertEqual(facts["pairs"], 8)
        self.assertIsNone(facts["author_interval"])
        interval = {"low": 0.1, "high": 1.5, "label": "Author interval"}
        _, facts = self.draw(self.spec("paired-delta", before="pre", after="post", author_interval=interval))
        self.assertEqual(facts["author_interval"], interval)

    def test_agreement_uses_paired_sample_sd(self):
        _, facts = self.draw(self.spec("agreement", before="pre", after="post"))
        diff = self.frame.post - self.frame.pre
        np.testing.assert_allclose(facts["limits_of_agreement"], np.array([-1, 1]) * 1.96 * diff.std() + diff.mean())

    def test_normal_qq_uses_sorted_observations(self):
        fig, facts = self.draw(self.spec("normal-qq", value="value"))
        xy = fig.axes[0].collections[0].get_offsets()
        self.assertTrue(np.all(np.diff(xy[:, 0]) > 0))
        np.testing.assert_allclose(xy[:, 1], np.sort(self.frame.value))
        self.assertEqual(facts["n"], len(self.frame))

    def test_quantile_shift_encodes_direction(self):
        _, facts = self.draw(
            self.spec(
                "quantile-shift", value="value", group="group", group_order=["B", "A"], probabilities=[0.25, 0.5, 0.75]
            )
        )
        np.testing.assert_allclose(facts["differences"], [-3, -3, -3])

    def test_validation(self):
        cases = [
            (self.spec("ecdf", value="value", group="group", group_order=["A", "A"]), "exactly once"),
            (self.spec("ecdf", value="value", group="value"), "distinct"),
            (self.spec("paired-delta", before="pre", after="pre"), "distinct"),
            (
                self.spec(
                    "paired-delta",
                    before="pre",
                    after="post",
                    author_interval={"low": -2, "high": -0.1, "label": "Incorrect"},
                ),
                "around mean",
            ),
            (self.spec("normal-qq", value="absent"), "column not found"),
            (self.spec("ecdf", value="group"), "must contain numbers"),
            (self.spec("ecdf", value="value", unsupported=True), "unknown"),
            (
                self.spec(
                    "quantile-shift", value="value", group="group", group_order=["A", "B"], probabilities=[0.7, 0.5]
                ),
                "strictly increasing",
            ),
        ]
        for spec, match in cases:
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, match):
                draw_distribution(self.frame, spec)
        with self.assertRaisesRegex(ValueError, "non-finite"):
            draw_distribution(self.frame.assign(value=np.nan), self.spec("ecdf", value="value"))

    def test_cli_writes_editable_svg_and_versions_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            temp = Path(temp)
            self.frame.to_csv(temp / "data.csv", index=False)
            spec = self.spec("ecdf", value="value")
            (temp / "chart.json").write_text(json.dumps(spec))
            subprocess.run(
                [sys.executable, "-m", "brainplot._spec.distribution", str(temp / "chart.json")],
                check=True,
                capture_output=True,
            )
            data = (temp / "plot.png").read_bytes()
            self.assertTrue(data.startswith(b"\x89PNG"))
            self.assertIn("<text", (temp / "plot.svg").read_text())
            second = plot_distribution(spec, temp)
            self.assertEqual(second["png"].name, "plot_v02.png")
            self.assertEqual((temp / "plot.png").read_bytes(), data)
            self.assertEqual(json.loads(second["run"].read_text())["facts"]["group_sizes"], {"All observations": 8})
            (temp / "data.csv").write_text("value,value\n0,1\n")
            with self.assertRaisesRegex(ValueError, "unique"):
                plot_distribution(spec, temp)


class Sequences(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.csv = self.root / "intervals.csv"
        self.csv.write_text(SEQ_CSV, encoding="utf-8")
        self.ds = seq.load(self.csv, ["A", "B", "C", "None"])

    def test_adjacent_within_track_no_gap_bridge(self):
        c, p, skipped = seq.transition_counts(self.ds)
        np.testing.assert_array_equal(c, [[1, 0, 0, 0], [0, 0, 2, 0], [0, 0, 1, 0], [0, 0, 0, 0]])
        np.testing.assert_allclose(p[:3].sum(axis=1), 1)
        self.assertTrue(np.all(np.isnan(p[3])))
        self.assertEqual(p[0, 1], 0)
        self.assertEqual(skipped, 1)
        c, _, skipped = seq.transition_counts(self.ds, max_gap_ms=200)
        self.assertEqual(c[0, 1], 1)
        self.assertEqual(skipped, 0)
        self.assertEqual(c.sum(), 5)

    def test_occupancy_partial_bins_and_missing(self):
        edges, fraction, missing = seq.occupancy(self.ds, 200, [0, 350])
        np.testing.assert_array_equal(edges, [0, 200, 350])
        np.testing.assert_allclose(fraction[:, 0], [1 / 3, 1 / 6, 1 / 3, 0])
        np.testing.assert_allclose(fraction[:, 1], [100 / 450, 0, 150 / 450, 0])
        np.testing.assert_allclose(missing, [1 / 6, 200 / 450])
        np.testing.assert_allclose(fraction.sum(axis=0) + missing, 1)
        _, arr, missing = seq.occupancy(self.ds, 50, [900, 990])
        self.assertFalse(arr.any())
        np.testing.assert_array_equal(missing, 1)

    def test_scanpath_and_dwell_keep_duration(self):
        fig, meta = seq.render(self.ds, "scanpath", window_ms=[50, 760])
        self.addCleanup(plt.close, fig)
        self.assertEqual(fig.axes[0].get_xlim(), (50, 760))
        self.assertEqual(meta["metrics"]["track_order"], [["01", "1"], ["01", "2"], ["02", "1"]])
        first = fig.axes[0].collections[0].get_paths()[0].vertices
        self.assertEqual((min(first[:, 0]), max(first[:, 0])), (50, 100))
        fig, meta = seq.render(self.ds, "dwell")
        self.addCleanup(plt.close, fig)
        self.assertEqual(meta["metrics"]["by_state"]["A"], {"n": 2, "q25_ms": 125, "median_ms": 150, "q75_ms": 175})
        self.assertEqual(meta["metrics"]["by_state"]["None"], {"n": 0})

    def test_validation(self):
        cases = [
            ("subject,state,start_ms,start_ms,end_ms\n", "unique column"),
            (SEQ_HEADER + "01,1,A,0,20\n01,1,B,10,30\n", "overlapping"),
            (SEQ_HEADER + "01,1,A,nan,20\n", "finite"),
            (SEQ_HEADER + "01,1,A,20,20\n", "strictly positive"),
            (SEQ_HEADER + "01,,A,0,20\n", "empty"),
            (SEQ_HEADER + "01,1,A,0,20,unexpected\n", "malformed"),
        ]
        for data, message in cases:
            self.csv.write_text(data, encoding="utf-8")
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                seq.load(self.csv)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            seq.transition_counts(self.ds, -2)
        with self.assertRaisesRegex(ValueError, "positive"):
            seq.occupancy(self.ds, 0)
        with self.assertRaisesRegex(ValueError, "2000 bins"):
            seq.occupancy(self.ds, 0.1)
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            seq.occupancy(self.ds, 5, [20, 10])

    def test_render_export_and_cli(self):
        env = {**os.environ, "MPLBACKEND": "Agg"}
        command = [
            sys.executable,
            "-m",
            "brainplot._spec.sequence",
            "transitions",
            str(self.csv),
            "--state-order",
            *self.ds.states,
            "--out",
            str(self.root),
        ]
        for n in range(2):
            process = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
            out = Path(process.stdout.strip())
            self.assertEqual(out.name, "sequence_transitions" if n == 0 else "sequence_transitions_v02")
            self.assertGreater((out / "figure.png").stat().st_size, 2000)
            self.assertIn("<text", (out / "figure.svg").read_text(encoding="utf-8"))
            meta = json.loads((out / "_run.json").read_text(encoding="utf-8"))
            self.assertIsNone(meta["metrics"]["probability"][-1][0])
            self.assertEqual(meta["source_sha256"], self.ds.sha256)
        for mode in ("scanpath", "occupancy", "dwell"):
            fig, meta = seq.render(self.ds, mode)
            try:
                out = seq.export(fig, meta, self.root, dpi=80)
            finally:
                plt.close(fig)
            self.assertGreater((out / "figure.png").stat().st_size, 1000)
            self.assertIn("<text", (out / "figure.svg").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
