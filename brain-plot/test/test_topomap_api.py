"""Synthetic topomap tests, runnable with Python from the installed checkout."""

import unittest
from unittest.mock import patch

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from brainplot import plot_topomap, plot_topomap_row
from brainplot._render.topomap import draw_topomap


def _example(mixed=False):
    channels = ["Fp1", "Fp2", "Fz", "C3", "C4", "Pz", "O1", "O2"]
    types = ["eeg"] * len(channels)
    if mixed:
        channels.append("STI 014")
        types.append("stim")
    info = mne.create_info(channels, 100, types)
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info.set_montage(montage)
    data = np.linspace(-4, 5, len(channels))[:, None] * np.linspace(.5, 1.5, 61)[None, :]
    return mne.EvokedArray(data * 1e-6, info, tmin=-.1, verbose="error")


class TopomapTest(unittest.TestCase):
    def test_existing_axes_figure_and_rcparams_not_changed(self):
        existing_fig, existing_ax = plt.subplots()
        self.addCleanup(plt.close, existing_fig)
        (existing_line,) = existing_ax.plot([0, 1], [1, 2])
        position = existing_ax.get_position(original=True).bounds
        backend = matplotlib.get_backend()
        canvas = existing_fig.canvas
        figures = plt.get_fignums()
        rcparams = dict(matplotlib.rcParams)
        evoked = _example()
        data_before = evoked.data.copy()
        self.assertIs(plot_topomap(evoked, time=.12, average=.02, ax=existing_ax), existing_ax)
        self.assertIn(existing_line, existing_ax.lines)
        self.assertEqual(existing_ax.get_xlabel(), "120 ms")
        self.assertEqual(matplotlib.get_backend(), backend)
        self.assertEqual(plt.get_fignums(), figures)
        self.assertEqual(dict(matplotlib.rcParams), rcparams)
        self.assertIs(existing_fig.canvas, canvas)
        self.assertEqual(existing_ax.get_position(original=True).bounds, position)
        np.testing.assert_array_equal(evoked.data, data_before)

    def test_row_units_shared_scale_and_colorbar(self):
        evoked = _example()
        vals = evoked.data[:, [25, 30]].T
        fig = Figure(figsize=(6, 2.2))
        FigureCanvasAgg(fig)
        a0, a1, cax = fig.subplots(1, 3)
        before = [ax.get_position(original=True).bounds for ax in (a0, a1, cax)]
        vals[0] = np.abs(vals[0])  # Mix nonnegative and signed; cmap must not vary by panel.
        self.assertIs(plot_topomap_row(vals, info=evoked.info, times=[.15, .20],
                                       unit="V", axes=[a0, a1], cax=cax), fig)
        self.assertEqual([ax.get_position(original=True).bounds for ax in (a0, a1, cax)], before)
        self.assertEqual(a0.get_xlabel(), "150 ms")
        self.assertEqual(a1.get_xlabel(), "200 ms")
        self.assertEqual(a0.images[0].get_clim(), a1.images[0].get_clim())
        self.assertEqual(a0.images[0].get_cmap().name, a1.images[0].get_cmap().name)
        self.assertEqual(cax.get_ylabel(), "µV")
        self.assertGreater(a0.images[0].get_clim()[1], 1.)

    def test_evoked_selection_limits_and_values(self):
        evoked = _example(mixed=True)
        with self.assertRaisesRegex(ValueError, "one channel type"):
            plot_topomap(evoked, time=.12)
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_topomap(evoked, time=120, ch_type="eeg")
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_topomap(evoked, time=None, ch_type="eeg")
        marked = np.array([True] * 8 + [False])
        with patch("mne.viz.plot_topomap", wraps=mne.viz.plot_topomap) as mne_topo:
            plot_topomap(evoked, time=.12, average=.02, ch_type="eeg", mask=marked)
            args, kwargs = mne_topo.call_args
        np.testing.assert_allclose(args[0], evoked.data[:8, 21:24].mean(axis=-1) * 1e6)
        np.testing.assert_array_equal(kwargs["mask"], marked[:8])
        self.assertEqual(args[1]["ch_names"], evoked.ch_names[:8])
        self.assertFalse(kwargs["show"])

    def test_shared_adapter_is_pixel_identical_to_mne(self):
        evoked = _example()
        pixels = []
        values = evoked.data[:, 21] * 1e6
        kwargs = dict(show=False, res=48, sensors=False, vlim=(-4., 4.), cmap="RdBu_r")
        for render in (mne.viz.plot_topomap, lambda *a, **k: draw_topomap(*a, style="legacy", **k) if False else draw_topomap(*a, **k)):
            pass
        # v4 styles contours (0.3 pt black, dashed negative); verify legacy parity when contours=0
        kwargs_noco = dict(show=False, res=48, sensors=False, contours=0, vlim=(-4., 4.), cmap="RdBu_r")
        for render in (mne.viz.plot_topomap, draw_topomap):
            fig = Figure(figsize=(2, 2))
            canvas = FigureCanvasAgg(fig)
            render(values, evoked.info, axes=fig.add_subplot(111), **kwargs_noco)
            canvas.draw()
            pixels.append(np.asarray(canvas.buffer_rgba()).copy())
        np.testing.assert_array_equal(*pixels)


if __name__ == "__main__":
    unittest.main()
