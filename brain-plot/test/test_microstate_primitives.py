"""Early regressions for prepared templates and ribbons (synthetic only)."""
import unittest

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex
import mne
import numpy as np

import brainplot as bp


class MicrostatePrimitivesTest(unittest.TestCase):
    def test_scales_colors_units_and_axes(self):
        montage = mne.channels.make_standard_montage("biosemi64")
        info = mne.create_info(montage.ch_names, 250, "eeg")
        info.set_montage(montage)
        pos = np.array([channel["loc"][:3] for channel in info["chs"]])
        data = np.stack([pos[:, 0], pos[:, 1]])
        original = data.copy()
        fig, (a, b, ribbon, unrelated) = plt.subplots(1, 4)
        self.addCleanup(plt.close, fig)
        other, = unrelated.plot([0, 1], [1, 2])
        rc, canvas = dict(matplotlib.rcParams), fig.canvas
        names = ["S3-P3", "S1-N2"]
        self.assertIs(bp.plot_microstate_templates(data, info=info, state_names=names, axes=[a, b]), fig)
        self.assertEqual(a.images[0].get_clim(), b.images[0].get_clim())
        self.assertEqual(to_hex(a.patches[-1].get_edgecolor()), "#42b540")
        self.assertIs(bp.plot_segmentation([0, 0, -1, 1, 1], times=[-.2, -.1, 0, .1, .2],
                                           state_names=names, ax=ribbon), ribbon)
        self.assertEqual(ribbon.get_xlabel(), "Time (ms)")
        self.assertEqual([to_hex(p.get_facecolor()) for p in ribbon.patches], ["#42b540", "#00468b"])
        np.testing.assert_allclose([p.get_x() for p in ribbon.patches], [-.25, .05])
        self.assertEqual(dict(matplotlib.rcParams), rc)
        self.assertIs(fig.canvas, canvas)
        self.assertIs(unrelated.lines[0], other)
        np.testing.assert_array_equal(original, data)

    def test_invalid_segmentation(self):
        for labels in ([0.0, 1.0], [-2, 0], [1, 10]):
            with self.assertRaises(ValueError):
                bp.plot_segmentation(labels, times=[0, .1])


if __name__ == "__main__":
    unittest.main()
