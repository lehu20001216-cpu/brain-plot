"""Stage-2 waveform checks with in-memory synthetic data only."""

import unittest

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.stats import t as student_t

import brainplot as bp


def _evoked(values, *, names=("Fz", "Cz"), tmin=-.1, nave=1):
    return mne.EvokedArray(np.asarray(values) * 1e-6,
                           mne.create_info(names, sfreq=10, ch_types="eeg"),
                           tmin=tmin, nave=nave)


class WaveformAPITest(unittest.TestCase):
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
        times = [-.1, 0, .1]
        samples = np.array([[1, 2, 4], [3, 5, 6], [9, 8, 7]])
        mean = samples.mean(axis=0)
        se = samples.std(axis=0, ddof=1) / np.sqrt(3)
        for option, mult in (("se", 1.0), ("ci95", student_t.ppf(.975, df=2))):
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
        times = [-.1, 0., .1]
        err = np.array([1, .5, 2]) * 1e-6
        bounds = (data - .2e-6, data + .3e-6)
        for arg, (lo, hi) in ((err, (data - err, data + err)), (bounds, bounds)):
            with self.subTest(band=arg):
                ax = bp.plot_erp_waveform(data, times=times, unit="V", band=arg,
                                          windows=[(-.1, -.02, "baseline")])
                self.assert_band(ax, np.array(times), lo * 1e6, hi * 1e6)
                np.testing.assert_allclose(ax.lines[0].get_ydata(), [2, 4, 8])
                self.assertEqual(len(ax.patches), 1)
        for invalid in (np.array([.5]), np.array([.5, -.5, .5]), (data, data - .1e-6)):
            with self.assertRaises(ValueError):
                bp.plot_erp_waveform(data, times=times, unit="V", band=invalid)

    def test_epochs_requires_explicit_aggregation_and_picks(self):
        info = mne.create_info(["Fz", "Cz", "EOG"], 10, ["eeg", "eeg", "eog"])
        raw = np.array([[[1, 2, 3], [3, 2, 1], [7, 8, 9]],
                        [[9, 8, 7], [6, 7, 8], [5, 4, 3]]], dtype=float)
        epochs = mne.EpochsArray(raw * 1e-6, info, tmin=-.1, verbose="error")
        with self.assertRaisesRegex(ValueError, "reduce='mean'"):
            bp.plot_erp_waveform(epochs)
        with self.assertRaisesRegex(ValueError, "picks"):
            bp.plot_erp_waveform(epochs, reduce="mean")
        ax = bp.plot_erp_waveform(epochs, picks=["Cz"], reduce="mean")
        np.testing.assert_allclose(ax.lines[0].get_ydata(), raw[:, 1, :].mean(axis=0))

    def test_time_errors_explicitly_state_seconds_and_alignment(self):
        a = _evoked([[1, 2, 3], [1, 2, 3]])
        b = _evoked([[1, 2, 3], [1, 2, 3]], tmin=.1)
        for kwargs in ({"times": None, "unit": "uV"}, {"times": [0., 0.1, 0.05], "unit": "uV"},
                       {"times": [0., 0.1, 0.2], "unit": "nV"}, {"times": [0., 0.1, 0.2]}):
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, "times 单位为秒"):
                bp.plot_erp_waveform([1, 2, 3], **kwargs)
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            bp.plot_erp_waveform({"A": [a, b]})
        c = _evoked([[1, 2, 3], [1, 2, 3]], names=("Cz", "Fz"))
        with self.assertRaisesRegex(ValueError, "ordered"):
            bp.plot_erp_waveform({"A": [a, c]})

    def test_existing_axes_canvas_and_style_not_global(self):
        fig, ax = plt.subplots()
        prior_line, = ax.plot([0, 1], [1, 0])
        canvas = fig.canvas
        before_rc = dict(matplotlib.rcParams)
        before_backend = matplotlib.get_backend()
        try:
            with bp.theme("brain-accessible"):
                result = bp.plot_erp_waveform([[0., 1., 0.], [1., 0., 1.]], times=[0., .1, .2],
                                               labels=["one", "two"], unit="uV", ax=ax)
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
