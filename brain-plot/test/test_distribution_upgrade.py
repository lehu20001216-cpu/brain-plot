"""Reproducible descriptive distribution and agreement figure checks."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distribution_plot import draw_distribution, plot_distribution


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
                [sys.executable, str(ROOT / "distribution_plot.py"), str(temp / "chart.json")],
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


if __name__ == "__main__":
    unittest.main()
