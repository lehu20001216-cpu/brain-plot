"""End-to-end guards for the unified CLI and presentation upgrade."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import brain_plot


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


if __name__ == "__main__":
    unittest.main()
