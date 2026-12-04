"""Public slide helpers use one package and leave notebook canvases alone."""

import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class UnifiedEntryTest(unittest.TestCase):
    def test_slide_helpers_and_deprecated_aliases_in_a_fresh_process(self):
        code = """
import sys
import warnings
import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np

plt.switch_backend("svg")
fig, (ax, other) = plt.subplots(1, 2)
line, = other.plot([0, 1], [1, 2])
old_canvas = fig.canvas
old_rc = dict(matplotlib.rcParams)

import brainplot as bp
sys.path.insert(0, "brain-plot")
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    import brainplot_api as old
assert len(seen) == 1 and seen[0].category is DeprecationWarning
assert all(getattr(old, name) is getattr(bp, name) for name in old.__all__)
assert "erp_plot" not in sys.modules and "microstate_plot" not in sys.modules
assert bp.state_colour("S3-P3") == bp.STATE_COLOURS[2]

names = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1", "O2"]
info = mne.create_info(names, sfreq=100, ch_types="eeg")
info.set_montage("biosemi64")
values = np.arange(7, dtype=float) - 3
np.testing.assert_equal(bp.to_info_order(values[::-1], names[::-1], info), values)
sphere = bp.common_sphere(info)
vmax = bp.shared_vmax([values, values * 2], info, sphere)
assert vmax >= max(abs(values))
assert bp.topomap(ax, values, info, sphere, vmax, bp.state_colour("S3-P3"), label="S3") is ax
assert len(ax.images) == 1 and ax.images[0].get_clim() == (-vmax, vmax)

templates = np.array([[1., -1.], [-1., 1.]]) / np.sqrt(2)
samples = np.repeat(templates.T, 8, axis=1)
np.testing.assert_equal(bp.segment(samples, templates, 100, 0, True), np.repeat([0, 1], 8))
assert plt.get_backend().lower() == "svg"
assert fig.canvas is old_canvas and dict(matplotlib.rcParams) == old_rc
assert other.lines[0] is line
"""
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)

    def test_cli_and_package_point_to_same_implementations(self):
        code = """
import sys
sys.path.insert(0, "brain-plot")
import erp_plot as ep
import microstate_plot as ms
import brainplot as bp
assert ms.topomap is bp.topomap and ms.segment is bp.segment
assert ms.STATE_COLOURS is bp.STATE_COLOURS
assert ep.common_sphere is bp.common_sphere and ep.TOPO is bp.TOPO
"""
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)


if __name__ == "__main__":
    unittest.main()
