"""Integration checks. Install brainplot and generate examples/make_demo_data.py first."""

import copy
import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("svg")  # Backend must remain unchanged, including on Matplotlib 3.8.
import matplotlib.pyplot as plt

import brainplot as bp

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "examples" / "specs"
DEMO = ROOT / "examples" / "demo_data"


class BrainplotAPITest(unittest.TestCase):
    def assert_pngs(self, pngs):
        self.assertTrue(pngs)
        for path in pngs:
            self.assertTrue(path.is_absolute() and path.is_file() and path.suffix == ".png", path)
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

    def test_errors_and_live_figure(self):
        before = list(sys.path)
        with tempfile.TemporaryDirectory(prefix="脑图 空格 ") as folder:
            bad = Path(folder) / "坏 JSON.json"
            bad.write_text("{", encoding="utf-8")
            nonobject = Path(folder) / "list.json"
            nonobject.write_text("[]", encoding="utf-8")
            fig, ax = plt.subplots()
            ax.plot([0, 1], [1, 2])
            try:
                with plt.rc_context({"font.size": 19}):
                    for spec, match in [
                        (bad, "JSONDecodeError"),
                        (bad.with_name("missing.json"), "FileNotFoundError"),
                        (nonobject, "JSON object"),
                        ({"data": folder}, "conditions"),
                        (None, "JSON path"),
                        ([], "JSON path"),
                    ]:
                        with self.subTest(spec=spec), self.assertRaisesRegex(bp.BrainPlotError, match):
                            bp.erp(spec, show=False)
                    self.assertTrue(plt.fignum_exists(fig.number))
                    self.assertIs(plt.gcf(), fig)
                    self.assertEqual(plt.rcParams["font.size"], 19)
                    self.assertEqual(matplotlib.get_backend().lower(), "svg")
                    self.assertEqual(sys.path, before)
            finally:
                plt.close(fig)

    def test_keyboard_interrupt_is_not_wrapped(self):
        with patch.object(bp, "_worker", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            bp.erp({"data": "unused"}, show=False)

    def test_existing_module_name_not_reused(self):
        same_name_user_module = types.ModuleType("erp_plot")
        with patch.dict(sys.modules, {"erp_plot": same_name_user_module}):
            self.assertEqual(set(bp.inspect(DEMO)["groups"]), {"Control", "Patient"})
            self.assertIs(sys.modules["erp_plot"], same_name_user_module)

    def test_erp_json_and_dict_and_microstate(self):
        self.assertTrue(DEMO.is_dir(), "Generate examples/make_demo_data.py before running tests.")
        fig, ax = plt.subplots()
        ax.plot([0, 1], [1, 2])
        cwd = Path.cwd()
        try:
            with plt.rc_context({"lines.linewidth": 4.5}):
                self.assert_pngs(bp.erp(SPECS / "p3_combo.json", show=False))
                os.chdir(SPECS)
                data = json.loads(Path("p3_combo.json").read_text(encoding="utf-8"))
                saved = copy.deepcopy(data)
                self.assert_pngs(bp.erp(data, show=False))
                self.assertEqual(data, saved)
                os.chdir(cwd)
                self.assert_pngs(bp.microstate(SPECS / "microstate_k4.json", show=False))
                self.assertTrue(plt.fignum_exists(fig.number))
                self.assertIs(plt.gcf(), fig)
                self.assertEqual(plt.rcParams["lines.linewidth"], 4.5)
                self.assertEqual(matplotlib.get_backend().lower(), "svg")
        finally:
            os.chdir(cwd)
            plt.close(fig)

    def test_compose_keeps_existing_figures_even_on_agg(self):
        with tempfile.TemporaryDirectory(prefix="brainplot-compose-") as folder:
            root = Path(folder)
            table = root / "scores.csv"
            table.write_text("x,y\n1,2\n2,4\n3,3\n4,6\n", encoding="utf-8")
            spec = root / "compose.json"
            spec.write_text(
                json.dumps({"panels": [{"type": "stats_scatter", "x": "x", "y": "y", "data": "scores.csv"}]}),
                encoding="utf-8",
            )
            plt.switch_backend("agg")
            fig, ax = plt.subplots()
            ax.plot([0, 1], [1, 2])
            try:
                pngs = bp.compose(spec, show=False)
                self.assert_pngs(pngs)
                self.assertEqual(pngs[0].parent, root.resolve() / "brain_plot_out")
                self.assertTrue(plt.fignum_exists(fig.number))
                self.assertIs(plt.gcf(), fig)
                with self.assertRaisesRegex(bp.BrainPlotError, "invalid spec"):
                    bp.compose({"panels": []}, show=False)
            finally:
                plt.close(fig)
                plt.switch_backend("svg")

    def test_optional_source_dependency_error(self):
        if importlib.util.find_spec("pyvista") is not None:
            self.skipTest("PyVista installed; missing-extra assertion applies to the base install")
        with self.assertRaisesRegex(bp.BrainPlotError, r"pyvista.*brainplot\[source\]"):
            bp.source({"data": str(DEMO)}, show=False)


if __name__ == "__main__":
    unittest.main()
