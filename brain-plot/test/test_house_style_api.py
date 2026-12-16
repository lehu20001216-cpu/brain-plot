"""House-style acceptance checks, using synthetic data and no notebook globals."""

import unittest
from unittest import mock
from pathlib import Path
import runpy

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp
from brainplot._house import STYLE
from brainplot._render._axes import house_families
from matplotlib.font_manager import FontProperties, findfont


class HouseStyleTest(unittest.TestCase):
    def tearDown(self):
        plt.close("all")
        bp.set_style()

    def test_existing_axes_and_display_only_units(self):
        t = np.linspace(-0.2, 0.4, 61)
        traces = np.array([4 * np.sin(12 * t), np.cos(12 * t)])
        vals = np.ones((3, t.size))
        calls = [
            lambda ax, unit: bp.plot_erp_waveform(traces, times=t, unit="uV", ax=ax, time_unit=unit),
            lambda ax, unit: bp.plot_butterfly(traces, times=t, unit="uV", ax=ax, time_unit=unit),
            lambda ax, unit: bp.plot_gfp(traces, times=t, unit="uV", ax=ax, time_unit=unit),
            lambda ax, unit: bp.plot_tfr(vals, times=t, freqs=[4, 8, 13], ax=ax, time_unit=unit),
            lambda ax, unit: bp.plot_cluster_raster(traces, times=t, channels=["Cz", "Pz"], ax=ax, time_unit=unit),
        ]
        for i, call in enumerate(calls):
            fig, (a, b, control) = plt.subplots(1, 3, figsize=(10, 3))
            baseline, canvas, prior = dict(matplotlib.rcParams), fig.canvas, control.spines["top"].get_visible()
            for ax, unit in [(a, "ms"), (b, "s")]:
                call(ax, unit)
                self.assertFalse(ax.spines["top"].get_visible())
                self.assertFalse(ax.spines["right"].get_visible())
                self.assertEqual(ax.spines["left"].get_linewidth(), STYLE["axes.linewidth"])
            np.testing.assert_array_equal(a.get_xticks(), b.get_xticks())
            self.assertEqual((fig.canvas, dict(matplotlib.rcParams)), (canvas, baseline))
            self.assertEqual(control.spines["top"].get_visible(), prior)
            self.assertEqual(matplotlib.get_backend().lower(), "svg")
            if i == 0:
                self.assertFalse(a.yaxis_inverted())
                self.assertEqual(a.spines["bottom"].get_position(), ("outward", 0))
                self.assertEqual(a.get_xlabel(), "Time (ms)")
                self.assertEqual(b.get_xlabel(), "Time (s)")
                np.testing.assert_array_equal(a.lines[0].get_xdata(), t)
                # Verify style="legacy" preserves crossing axes at (0, 0) and negative-up polarity
                fig_l, ax_l = plt.subplots()
                bp.plot_erp_waveform(traces, times=t, unit="uV", ax=ax_l, style="legacy")
                self.assertTrue(ax_l.yaxis_inverted())
                self.assertEqual(ax_l.spines["bottom"].get_position(), ("data", 0))
                plt.close(fig_l)
            else:
                self.assertEqual(a.get_xlabel(), "Time (ms)")
                self.assertEqual(b.get_xlabel(), "Time (s)")
                np.testing.assert_allclose(
                    [float(x.get_text().replace("−", "-")) for x in a.get_xticklabels()],
                    [1000 * float(x.get_text().replace("−", "-")) for x in b.get_xticklabels()],
                )
            plt.close(fig)
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            bp.plot_erp_waveform(traces, times=t, unit="uV", time_unit="min")

    def test_topography_and_font_priority(self):
        names = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "O2"]
        info = mne.create_info(names, 250, "eeg")
        info.set_montage("biosemi64")
        data = np.linspace(-2, 4, len(names))
        a = bp.plot_topomap(data, info=info, unit="uV", time=0.12)
        fig = bp.plot_topomap_row([data], info=info, unit="uV", times=[0.12])
        self.assertEqual(a.images[0].get_cmap().name, "RdBu_r")
        self.assertEqual(a.images[0].get_clim(), fig.axes[0].images[0].get_clim())
        self.assertEqual(len(a.collections[0].levels), 9)  # 8 intervals
        self.assertEqual(a.title.get_fontfamily(), list(house_families()))
        with matplotlib.rc_context(STYLE):
            self.assertEqual(
                findfont(FontProperties(family=[STYLE["font.family"]])), findfont(a.title.get_fontproperties())
            )

    def test_public_spec_vs_primitive(self):
        example = Path(__file__).resolve().parents[2] / "docs/gallery_examples/plot_08_compare_spec.py"
        with mock.patch("matplotlib.pyplot.show"):
            result = runpy.run_path(str(example))
        self.assertGreater(result["primitive_image"].shape[1], 500)
        self.assertGreater(result["spec_image"].shape[1], 500)


if __name__ == "__main__":
    unittest.main()
