"""Synthetic numerical and axes-isolation checks for the spectral primitives."""

import unittest

import matplotlib

matplotlib.use("svg")  # Check that a non-Agg caller remains untouched.
import matplotlib.pyplot as plt
import mne
import numpy as np

from brainplot import plot_cluster_raster, plot_tfr


class SpectralAPITest(unittest.TestCase):
    def setUp(self):
        self.fig, (self.ax, self.cax) = plt.subplots(1, 2)
        self.old = self.ax.plot([-1, 0, 1], [1, 0, 1])[0]
        self.canvas = self.fig.canvas
        self.position = self.ax.get_position().frozen()
        self.params = dict(matplotlib.rcParams)

    def tearDown(self):
        plt.close(self.fig)

    def assert_isolation(self):
        self.assertEqual(matplotlib.get_backend().lower(), "svg")
        self.assertEqual(dict(matplotlib.rcParams), self.params)
        self.assertTrue(plt.fignum_exists(self.fig.number))
        self.assertIs(self.fig.canvas, self.canvas)
        self.assertIn(self.old, self.ax.lines)
        np.testing.assert_array_equal(self.ax.get_position().bounds, self.position.bounds)

    def test_tfr_values_seconds_limits_and_colorbar(self):
        values = np.array([[0.15, 0.3, 0.4], [0.2, 0.4, 0.65]])
        out = plot_tfr(values, times=[-.2, 0, .2], freqs=[8, 12], measure="itc",
                       ax=self.ax, cax=self.cax)
        self.assertIs(out, self.ax)
        artist = out.collections[-1]
        np.testing.assert_allclose(np.asarray(artist.get_array()).reshape(values.shape), values)
        self.assertEqual(out.get_xlabel(), "Time (ms)")
        self.assertEqual(artist.get_clim(), (0, .65))
        self.assertEqual(self.cax.get_ylabel(), "ITC")
        self.assertEqual(len(self.fig.axes), 2)
        self.assert_isolation()

    def test_tfr_mne_channel_and_epoch_mean_are_explicit(self):
        rng = np.random.default_rng(42)
        info = mne.create_info(["Fz", "Cz"], sfreq=64, ch_types="eeg")
        epochs = mne.EpochsArray(rng.normal(size=(3, 2, 128)) * 1e-6,
                                 info, tmin=-.25, verbose=False)
        tfr = epochs.compute_tfr("morlet", freqs=[4, 8], n_cycles=2,
                                 return_itc=False, average=False, verbose=False)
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
        values = np.array([[1., -2., 3.], [4., 5., -6.]])
        sig = np.array([[False, True, True], [True, False, False]])
        out = plot_cluster_raster(values, times=[-.1, 0, .1], channels=["Fz", "Cz"],
                                  sig_mask=sig, display="masked", ax=self.ax, cax=self.cax)
        self.assertIs(out, self.ax)
        img = out.images[-1]
        np.testing.assert_array_equal(img.get_array().mask, ~sig)
        np.testing.assert_allclose(img.get_array().compressed(), values[sig])
        np.testing.assert_allclose(img.get_extent(), [-.15, .15, 1.5, -.5])
        self.assertEqual([tick.get_text() for tick in out.get_yticklabels()], ["Fz", "Cz"])
        self.assert_isolation()

    def test_invalid_times_and_explicit_units(self):
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_tfr(np.ones((2, 3)), freqs=[5, 12])
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_tfr(np.ones((2, 3)), times=[0, .1, .05], freqs=[5, 12])
        with self.assertRaisesRegex(ValueError, "times 单位为秒"):
            plot_cluster_raster(np.ones((2, 3)), times=[0, .1, .21], channels=["Fz", "Cz"])
        with self.assertRaisesRegex(ValueError, "boolean"):
            plot_cluster_raster(np.ones((2, 3)), times=[0, .1, .2], channels=["Fz", "Cz"],
                                sig_mask=np.ones((2, 3)))
        with self.assertRaisesRegex(ValueError, "fraction"):
            plot_tfr(np.ones((2, 3)), times=[0, .1, .2], freqs=[5, 12],
                     measure="itc", unit="dB")
        self.assert_isolation()


if __name__ == "__main__":
    unittest.main()
