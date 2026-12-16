"""Small integration checks for the stage-2 EEG graphics API (synthetic only)."""

import unittest

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.axes import Axes

import brainplot as bp


class EEGRenderAPITest(unittest.TestCase):
    def tearDown(self):
        bp.set_style()
        plt.close("all")

    def test_existing_axes_and_context_local_style(self):
        fig, (left, right) = plt.subplots(1, 2)
        old_canvas = fig.canvas
        old_artist = right.plot([0, 1], [1, 2])[0]
        before = dict(matplotlib.rcParams)
        t = np.linspace(-0.1, 0.2, 31)
        values = np.vstack((np.arange(t.size), -np.arange(t.size)))
        with bp.theme("brain-accessible") as active:
            self.assertIs(bp.plot_butterfly(values, times=t, unit="µV", show_gfp=True, ax=left), left)
            self.assertEqual(left.lines[0].get_color(), active.colors[0])
            self.assertEqual(len(left.lines), 3)
            np.testing.assert_array_equal(left.lines[-1].get_ydata(), np.arange(t.size))
            with bp.theme("brain-talk"):
                self.assertEqual(bp.plot_butterfly(values, times=t, unit="µV").lines[0].get_linewidth(), 1.1)
            default_accessible = bp.plot_butterfly(values, times=t, unit="µV")
            self.assertEqual(default_accessible.lines[0].get_color(), active.colors[0])
        bp.set_style("brain-paper", palette=("#0066aa", "#ff0000"))
        self.assertEqual(bp.plot_butterfly(values, times=t, unit="µV").lines[0].get_color(), "#0066aa")
        self.assertIsNot(bp.plot_gfp(values, times=t, unit="µV").figure, fig)
        self.assertEqual(dict(matplotlib.rcParams), before)
        self.assertIs(fig.canvas, old_canvas)
        self.assertIs(right.lines[0], old_artist)
        self.assertEqual(matplotlib.get_backend().lower(), "svg")
        self.assertTrue(plt.fignum_exists(fig.number))

    def test_gfp_evoked_and_epochs_and_precomputed(self):
        info = mne.create_info(["Fz", "Cz"], 100, "eeg")
        values = np.vstack((np.arange(12), -np.arange(12))) * 1e-6
        evoked = mne.EvokedArray(values, info, tmin=-0.03)
        before = evoked.data.copy()
        expected = np.arange(12)
        ax = bp.plot_gfp(evoked)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), expected)
        np.testing.assert_array_equal(evoked.data, before)
        self.assertIsInstance(ax, Axes)

        epochs = mne.EpochsArray(np.stack([values, values * 3]), info, tmin=-0.03, verbose="error")
        with self.assertRaisesRegex(ValueError, "reduce"):
            bp.plot_gfp(epochs)
        got = bp.plot_gfp(epochs, reduce="mean").lines[0].get_ydata()
        np.testing.assert_allclose(got, expected * 2)

        labels = ["A"] * 6 + ["B"] * 6
        trace = bp.plot_gfp(expected, times=evoked.times, unit="uV", labels=labels)
        self.assertEqual([patch.get_label() for patch in trace.collections], ["A", "B"])
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            bp.plot_gfp(expected, times=evoked.times[:-1], unit="uV")
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            bp.plot_butterfly(values, times=evoked.times, unit="msec")

    def test_public_scope(self):
        legacy_plot_names = {
            "plot_erp_waveform",
            "plot_topomap",
            "plot_topomap_row",
            "plot_butterfly",
            "plot_gfp",
            "plot_tfr",
            "plot_cluster_raster",
            "plot_psd",
            "plot_psd_topomap",
            "plot_mvpa_timecourse",
            "plot_mvpa_generalization",
            "plot_erp_image",
            "plot_behavior",
            "plot_conn",
            "plot_distribution",
            "plot_sequence",
            "plot_stats",
            "plot_grammar",
            "plot_source",
            "plot_neuro_map",
        }
        expected_namespaces = {"erp", "tfr", "topo", "microstate", "decoding", "stats", "source", "behavior"}
        self.assertTrue(expected_namespaces.issubset(set(bp.__all__)))
        self.assertIn("plot", bp.__all__)
        self.assertTrue(all(callable(getattr(bp, name)) for name in legacy_plot_names))
        self.assertTrue(all(callable(getattr(bp, name)) for name in ("erp", "tfr", "cluster", "microstate", "source")))


if __name__ == "__main__":
    unittest.main()
