"""Numerical contracts and headless rendering checks for event sequence charts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import sequence_plot as seq

HEADER = "subject,trial,state,start_ms,end_ms\n"
CSV = HEADER + (
    "01,1,B,500,700\n"
    "01,1,A,0,100\n"
    "01,1,C,700,800\n"
    "02,1,B,100,200\n"
    "02,1,C,200,300\n"
    "01,1,A,100,300\n"
    "01,2,C,0,200\n"
    "02,1,C,300,350\n"
)


class Sequences(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.csv = self.root / "intervals.csv"
        self.csv.write_text(CSV, encoding="utf-8")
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
            (HEADER + "01,1,A,0,20\n01,1,B,10,30\n", "overlapping"),
            (HEADER + "01,1,A,nan,20\n", "finite"),
            (HEADER + "01,1,A,20,20\n", "strictly positive"),
            (HEADER + "01,,A,0,20\n", "empty"),
            (HEADER + "01,1,A,0,20,unexpected\n", "malformed"),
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
            str(HERE / "sequence_plot.py"),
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
