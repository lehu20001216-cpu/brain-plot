"""Consolidated unit and isolation tests for the low-level EEG render primitives API.

Consolidates house-style, waveform, topomap, spectral (TFR & cluster raster), and
stage-2 EEG render (butterfly/GFP/theme) checks into a single module while preserving
every assertion and non-Agg backend isolation check.
"""

import runpy
import unittest
from pathlib import Path
from unittest import mock
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findfont
from scipy.stats import t as student_t

import brainplot as bp
from brainplot import plot_cluster_raster, plot_tfr, plot_topomap, plot_topomap_row
from brainplot._house import STYLE
from brainplot._render._axes import house_families
from brainplot._render.topomap import draw_topomap


def _evoked(values, *, names=("Fz", "Cz"), tmin=-0.1, nave=1):
    return mne.EvokedArray(
        np.asarray(values) * 1e-6, mne.create_info(names, sfreq=10, ch_types="eeg"), tmin=tmin, nave=nave
    )


def _topo_example(mixed=False):
    channels = ["Fp1", "Fp2", "Fz", "C3", "C4", "Pz", "O1", "O2"]
    types = ["eeg"] * len(channels)
    if mixed:
        channels.append("STI 014")
        types.append("stim")
    info = mne.create_info(channels, 100, types)
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info.set_montage(montage)
    data = np.linspace(-4, 5, len(channels))[:, None] * np.linspace(0.5, 1.5, 61)[None, :]
    return mne.EvokedArray(data * 1e-6, info, tmin=-0.1, verbose="error")


class HouseStyleTest(unittest.TestCase):
    def setUp(self):
        self._prev_backend = matplotlib.get_backend()
        plt.switch_backend("svg")

    def tearDown(self):
        plt.close("all")
        bp.set_style()
        plt.switch_backend(self._prev_backend)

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


class SpectralAPITest(unittest.TestCase):
    def setUp(self):
        self._prev_backend = matplotlib.get_backend()
        plt.switch_backend("svg")
        self.fig, (self.ax, self.cax) = plt.subplots(1, 2)
        self.old = self.ax.plot([-1, 0, 1], [1, 0, 1])[0]
        self.canvas = self.fig.canvas
        self.position = self.ax.get_position().frozen()
        self.params = dict(matplotlib.rcParams)

    def tearDown(self):
        plt.close(self.fig)
        plt.switch_backend(self._prev_backend)

    def assert_isolation(self):
        self.assertEqual(matplotlib.get_backend().lower(), "svg")
        self.assertEqual(dict(matplotlib.rcParams), self.params)
        self.assertTrue(plt.fignum_exists(self.fig.number))
        self.assertIs(self.fig.canvas, self.canvas)
        self.assertIn(self.old, self.ax.lines)
        np.testing.assert_array_equal(self.ax.get_position().bounds, self.position.bounds)

    def test_tfr_values_seconds_limits_and_colorbar(self):
        values = np.array([[0.15, 0.3, 0.4], [0.2, 0.4, 0.65]])
        out = plot_tfr(values, times=[-0.2, 0, 0.2], freqs=[8, 12], measure="itc", ax=self.ax, cax=self.cax)
        self.assertIs(out, self.ax)
        artist = out.collections[-1]
        np.testing.assert_allclose(np.asarray(artist.get_array()).reshape(values.shape), values)
        self.assertEqual(out.get_xlabel(), "Time (ms)")
        self.assertEqual(artist.get_clim(), (0, 0.65))
        self.assertEqual(self.cax.get_ylabel(), "ITC")
        self.assertEqual(len(self.fig.axes), 2)
        self.assert_isolation()

    def test_tfr_mne_channel_and_epoch_mean_are_explicit(self):
        rng = np.random.default_rng(42)
        info = mne.create_info(["Fz", "Cz"], sfreq=64, ch_types="eeg")
        epochs = mne.EpochsArray(rng.normal(size=(3, 2, 128)) * 1e-6, info, tmin=-0.25, verbose=False)
        tfr = epochs.compute_tfr("morlet", freqs=[4, 8], n_cycles=2, return_itc=False, average=False, verbose=False)
        before = tfr.data.copy()
        with self.assertRaisesRegex(ValueError, "reduce"):
            plot_tfr(tfr, ax=self.ax)
        self.assertIs(plot_tfr(tfr, picks=["Cz"], reduce="mean", ax=self.ax), self.ax)
        got = np.asarray(self.ax.collections[-1].get_array()).reshape(2, 128)
        np.testing.assert_allclose(got, before[:, 1].mean(axis=0))
        np.testing.assert_array_equal(tfr.data, before)
        self.assertEqual(tfr.ch_names, ["Fz", "Cz"])
        avg = tfr.average()
        self.assertIs(plot_tfr(avg, picks=["Fz"], ax=self.ax), self.ax)
        got = np.asarray(self.ax.collections[-1].get_array()).reshape(2, 128)
        np.testing.assert_allclose(got, avg.data[0])
        self.assert_isolation()

    def test_raster_mask_preserves_scientific_values_and_order(self):
        values = np.array([[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]])
        sig = np.array([[False, True, True], [True, False, False]])
        out = plot_cluster_raster(
            values,
            times=[-0.1, 0, 0.1],
            channels=["Fz", "Cz"],
            sig_mask=sig,
            display="masked",
            ax=self.ax,
            cax=self.cax,
        )
        self.assertIs(out, self.ax)
        img = out.images[-1]
        np.testing.assert_array_equal(img.get_array().mask, ~sig)
        np.testing.assert_allclose(img.get_array().compressed(), values[sig])
        np.testing.assert_allclose(img.get_extent(), [-0.15, 0.15, 1.5, -0.5])
        self.assertEqual([tick.get_text() for tick in out.get_yticklabels()], ["Fz", "Cz"])
        self.assert_isolation()

    def test_invalid_times_and_explicit_units(self):
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_tfr(np.ones((2, 3)), freqs=[5, 12])
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_tfr(np.ones((2, 3)), times=[0, 0.1, 0.05], freqs=[5, 12])
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_cluster_raster(np.ones((2, 3)), times=[0, 0.1, 0.21], channels=["Fz", "Cz"])
        with self.assertRaisesRegex(ValueError, "boolean"):
            plot_cluster_raster(np.ones((2, 3)), times=[0, 0.1, 0.2], channels=["Fz", "Cz"], sig_mask=np.ones((2, 3)))
        with self.assertRaisesRegex(ValueError, "fraction"):
            plot_tfr(np.ones((2, 3)), times=[0, 0.1, 0.2], freqs=[5, 12], measure="itc", unit="dB")
        self.assert_isolation()


class EEGRenderAPITest(unittest.TestCase):
    def setUp(self):
        self._prev_backend = matplotlib.get_backend()
        plt.switch_backend("svg")

    def tearDown(self):
        bp.set_style()
        plt.close("all")
        plt.switch_backend(self._prev_backend)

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


class TopomapTest(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_existing_axes_figure_and_rcparams_not_changed(self):
        existing_fig, existing_ax = plt.subplots()
        self.addCleanup(plt.close, existing_fig)
        (existing_line,) = existing_ax.plot([0, 1], [1, 2])
        position = existing_ax.get_position(original=True).bounds
        backend = matplotlib.get_backend()
        canvas = existing_fig.canvas
        figures = plt.get_fignums()
        rcparams = dict(matplotlib.rcParams)
        evoked = _topo_example()
        data_before = evoked.data.copy()
        self.assertIs(plot_topomap(evoked, time=0.12, average=0.02, ax=existing_ax), existing_ax)
        self.assertIn(existing_line, existing_ax.lines)
        self.assertEqual(existing_ax.get_xlabel(), "120 ms")
        self.assertEqual(matplotlib.get_backend(), backend)
        self.assertEqual(plt.get_fignums(), figures)
        self.assertEqual(dict(matplotlib.rcParams), rcparams)
        self.assertIs(existing_fig.canvas, canvas)
        self.assertEqual(existing_ax.get_position(original=True).bounds, position)
        np.testing.assert_array_equal(evoked.data, data_before)

    def test_row_units_shared_scale_and_colorbar(self):
        evoked = _topo_example()
        vals = evoked.data[:, [25, 30]].T
        fig = Figure(figsize=(6, 2.2))
        FigureCanvasAgg(fig)
        a0, a1, cax = fig.subplots(1, 3)
        before = [ax.get_position(original=True).bounds for ax in (a0, a1, cax)]
        vals[0] = np.abs(vals[0])  # Mix nonnegative and signed; cmap must not vary by panel.
        self.assertIs(
            plot_topomap_row(vals, info=evoked.info, times=[0.15, 0.20], unit="V", axes=[a0, a1], cax=cax), fig
        )
        self.assertEqual([ax.get_position(original=True).bounds for ax in (a0, a1, cax)], before)
        self.assertEqual(a0.get_xlabel(), "150 ms")
        self.assertEqual(a1.get_xlabel(), "200 ms")
        self.assertEqual(a0.images[0].get_clim(), a1.images[0].get_clim())
        self.assertEqual(a0.images[0].get_cmap().name, a1.images[0].get_cmap().name)
        self.assertEqual(cax.get_ylabel(), "µV")
        self.assertGreater(a0.images[0].get_clim()[1], 1.0)

    def test_evoked_selection_limits_and_values(self):
        evoked = _topo_example(mixed=True)
        with self.assertRaisesRegex(ValueError, "one channel type"):
            plot_topomap(evoked, time=0.12)
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_topomap(evoked, time=120, ch_type="eeg")
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_topomap(evoked, time=None, ch_type="eeg")
        marked = np.array([True] * 8 + [False])
        with patch("mne.viz.plot_topomap", wraps=mne.viz.plot_topomap) as mne_topo:
            plot_topomap(evoked, time=0.12, average=0.02, ch_type="eeg", mask=marked)
            args, kwargs = mne_topo.call_args
        np.testing.assert_allclose(args[0], evoked.data[:8, 21:24].mean(axis=-1) * 1e6)
        np.testing.assert_array_equal(kwargs["mask"], marked[:8])
        self.assertEqual(args[1]["ch_names"], evoked.ch_names[:8])
        self.assertFalse(kwargs["show"])

    def test_shared_adapter_is_pixel_identical_to_mne(self):
        evoked = _topo_example()
        pixels = []
        values = evoked.data[:, 21] * 1e6
        kwargs = dict(show=False, res=48, sensors=False, vlim=(-4.0, 4.0), cmap="RdBu_r")
        for render in (mne.viz.plot_topomap, lambda v, i, axes, **k: draw_topomap(v, i, axes=axes, legacy=True, **k)):
            fig = Figure(figsize=(2, 2))
            canvas = FigureCanvasAgg(fig)
            render(values, evoked.info, axes=fig.add_subplot(111), **kwargs)
            canvas.draw()
            pixels.append(np.asarray(canvas.buffer_rgba()).copy())
        np.testing.assert_array_equal(*pixels)


class WaveformAPITest(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def assert_band(self, ax, time, lower, upper):
        self.assertEqual(len(ax.collections), 1)
        vertices = ax.collections[0].get_paths()[0].vertices
        for x, lo, hi in zip(time, lower, upper):
            at_x = vertices[np.isclose(vertices[:, 0], x, rtol=0, atol=1e-10), 1]
            self.assertGreater(len(at_x), 0)
            np.testing.assert_allclose([at_x.min(), at_x.max()], [lo, hi], rtol=0, atol=1e-10)

    def test_compare_evoke_mean_and_student_t_bands(self):
        names = ["Fz", "Cz"]
        e1 = _evoked([[1, 2, 4], [100, 100, 100]], names=names, nave=1)
        e2 = _evoked([[3, 5, 6], [200, 200, 200]], names=names, nave=20)
        e3 = _evoked([[9, 8, 7], [300, 300, 300]], names=names, nave=100)
        times = [-0.1, 0, 0.1]
        samples = np.array([[1, 2, 4], [3, 5, 6], [9, 8, 7]])
        mean = samples.mean(axis=0)
        se = samples.std(axis=0, ddof=1) / np.sqrt(3)
        for option, mult in (("se", 1.0), ("ci95", student_t.ppf(0.975, df=2))):
            with self.subTest(band=option):
                ax = bp.plot_erp_waveform({"Target": [e1, e2, e3]}, picks="Fz", band=option)
                np.testing.assert_allclose(ax.lines[0].get_xdata(), times)
                np.testing.assert_allclose(ax.lines[0].get_ydata(), mean)
                self.assertEqual(ax.lines[0].get_label(), "Target")
                self.assert_band(ax, times, mean - se * mult, mean + se * mult)
        np.testing.assert_allclose(e1.data[0], np.array([1, 2, 4]) * 1e-6)
        self.assertEqual(e1.ch_names, names)

    def test_dict_mixed_lone_and_list_without_estimated_band(self):
        a = _evoked([[0, 2, 1], [4, 2, 7]])
        b = _evoked([[3, 4, 5], [6, 8, 10]])
        ax = bp.plot_erp_waveform({"A": a, "B": [a, b]})
        expected_a = a.data.mean(axis=0) * 1e6
        expected_b = np.mean([a.data.mean(axis=0), b.data.mean(axis=0)], axis=0) * 1e6
        np.testing.assert_allclose(ax.lines[0].get_ydata(), expected_a)
        np.testing.assert_allclose(ax.lines[1].get_ydata(), expected_b)
        self.assertEqual([line.get_label() for line in ax.lines[:2]], ["A", "B"])
        ax_leg = bp.plot_erp_waveform({"A": a, "B": [a, b]}, style="legacy")
        self.assertEqual([line.get_label() for line in ax_leg.lines], ["A", "B"])
        mixed = bp.plot_erp_waveform({"A": a, "B": [a, b]}, band="se")
        width = np.abs(a.data.mean(axis=0) - b.data.mean(axis=0)) * 0.5e6
        self.assert_band(mixed, a.times, expected_b - width, expected_b + width)
        with self.assertRaisesRegex(ValueError, "at least two"):
            bp.plot_erp_waveform({"A": [a], "B": [a, b]}, band="se")

    def test_array_precomputed_bounds_and_symmetric_band(self):
        data = np.array([2, 4, 8]) * 1e-6
        times = [-0.1, 0.0, 0.1]
        err = np.array([1, 0.5, 2]) * 1e-6
        bounds = (data - 0.2e-6, data + 0.3e-6)
        for arg, (lo, hi) in ((err, (data - err, data + err)), (bounds, bounds)):
            with self.subTest(band=arg):
                ax = bp.plot_erp_waveform(data, times=times, unit="V", band=arg, windows=[(-0.1, -0.02, "baseline")])
                self.assert_band(ax, np.array(times), lo * 1e6, hi * 1e6)
                np.testing.assert_allclose(ax.lines[0].get_ydata(), [2, 4, 8])
                self.assertEqual(len(ax.patches), 1)
        for invalid in (np.array([0.5]), np.array([0.5, -0.5, 0.5]), (data, data - 0.1e-6)):
            with self.assertRaises(ValueError):
                bp.plot_erp_waveform(data, times=times, unit="V", band=invalid)

    def test_epochs_requires_explicit_aggregation_and_picks(self):
        info = mne.create_info(["Fz", "Cz", "EOG"], 10, ["eeg", "eeg", "eog"])
        raw = np.array([[[1, 2, 3], [3, 2, 1], [7, 8, 9]], [[9, 8, 7], [6, 7, 8], [5, 4, 3]]], dtype=float)
        epochs = mne.EpochsArray(raw * 1e-6, info, tmin=-0.1, verbose="error")
        with self.assertRaisesRegex(ValueError, "reduce='mean'"):
            bp.plot_erp_waveform(epochs)
        with self.assertRaisesRegex(ValueError, "picks"):
            bp.plot_erp_waveform(epochs, reduce="mean")
        ax = bp.plot_erp_waveform(epochs, picks=["Cz"], reduce="mean")
        np.testing.assert_allclose(ax.lines[0].get_ydata(), raw[:, 1, :].mean(axis=0))

    def test_time_errors_explicitly_state_seconds_and_alignment(self):
        a = _evoked([[1, 2, 3], [1, 2, 3]])
        b = _evoked([[1, 2, 3], [1, 2, 3]], tmin=0.1)
        for kwargs in (
            {"times": None, "unit": "uV"},
            {"times": [0.0, 0.1, 0.05], "unit": "uV"},
            {"times": [0.0, 0.1, 0.2], "unit": "nV"},
            {"times": [0.0, 0.1, 0.2]},
        ):
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, "times 单位为秒"):
                bp.plot_erp_waveform([1, 2, 3], **kwargs)
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            bp.plot_erp_waveform({"A": [a, b]})
        c = _evoked([[1, 2, 3], [1, 2, 3]], names=("Cz", "Fz"))
        with self.assertRaisesRegex(ValueError, "ordered"):
            bp.plot_erp_waveform({"A": [a, c]})

    def test_existing_axes_canvas_and_style_not_global(self):
        fig, ax = plt.subplots()
        (prior_line,) = ax.plot([0, 1], [1, 0])
        canvas = fig.canvas
        before_rc = dict(matplotlib.rcParams)
        before_backend = matplotlib.get_backend()
        try:
            with bp.theme("brain-accessible"):
                result = bp.plot_erp_waveform(
                    [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]], times=[0.0, 0.1, 0.2], labels=["one", "two"], unit="uV", ax=ax
                )
            self.assertIs(result, ax)
            self.assertIs(fig.canvas, canvas)
            self.assertIs(ax.lines[0], prior_line)
            self.assertNotEqual(ax.lines[1].get_marker(), ax.lines[2].get_marker())
            self.assertEqual(matplotlib.get_backend(), before_backend)
            self.assertEqual(dict(matplotlib.rcParams), before_rc)
            self.assertTrue(plt.fignum_exists(fig.number))
        finally:
            plt.close(fig)


if __name__ == "__main__":
    unittest.main()
