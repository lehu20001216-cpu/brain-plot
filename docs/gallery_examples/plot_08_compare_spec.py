"""
Compare the spec and in-memory house styles on real EEG
=======================================================

Both sides receive the same real PhysioNet EEGBCI subjects, conditions, and
time window. The declarative spec adds manuscript layout (panel letter, ROI
and condition placement). The in-memory ``bp.erp.plot(..., ax=ax)`` call uses
the same house-style settings while leaving the surrounding figure to the
caller. Time inputs remain in seconds; displayed ticks use ms.
"""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

if "__file__" in globals():
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))

from examples.real_eeg_data import load_real_eeg_fixture  # noqa: E402

d = load_real_eeg_fixture()
conditions = {
    "Rest": d["ev_rest"],
    "Left Imagery": d["ev_left"],
}

with TemporaryDirectory(prefix="brainplot-style-") as directory:
    data = Path(directory) / "eegbci"
    data.mkdir()
    for i, evokeds in enumerate(zip(*conditions.values()), 1):
        mne.write_evokeds(data / f"sub-{i:02d}-ave.fif", list(evokeds), verbose="error")
    # The temporary paths and progress from the spec renderer aren't part of the manual.
    with redirect_stdout(io.StringIO()):
        (spec_png,) = bp.erp.plot(
            {
                "data": str(data),
                "kind": "erp",
                "overlay": "conditions",
                "error": "sem",
                "xlim_ms": [-200, 600],
                "channels": ["Cz", "Pz"],
                "conditions": {"Rest": "Rest", "Left Imagery": "Left Imagery"},
                "components": [{"name": "P3", "tmin_ms": 300, "tmax_ms": 450, "window_source": "EEGBCI"}],
            },
            show=False,
        )
    spec_image = plt.imread(spec_png)
    spec_svg = spec_png.with_suffix(".svg").read_text(encoding="utf-8")

primitive = Figure(figsize=(180 / 25.4, 120 / 25.4), dpi=160)
canvas = FigureCanvasAgg(primitive)
ax = primitive.add_axes([12 / 180, 9 / 120, 148 / 180, 102 / 120])
bp.erp.plot(
    conditions,
    kind="waveform",
    picks=["Cz", "Pz"],
    band="se",
    windows=[(0.30, 0.45, "P3")],
    ax=ax,
)
canvas.draw()
primitive_image = np.asarray(canvas.buffer_rgba()).copy()

# Compare key properties, not the full canvas: the spec owns its outer layout.
for line, color in zip(ax.lines, ("#0072b2", "#d55e00")):
    assert line.get_color().lower() == color and color in spec_svg.lower()
    assert line.get_linewidth() == 1.15
    np.testing.assert_array_equal(line.get_xdata(), conditions["Rest"][0].times)
assert all(not ax.spines[side].get_visible() for side in ("top", "right"))
assert not ax.yaxis_inverted() and ("Arial" in spec_svg or "Arimo" in spec_svg)
assert ax.get_xlabel() == "Time (ms)" and "Time (ms)" in spec_svg
assert any(text.get_text() == "Cz, Pz" and text.get_fontsize() == 7 for text in ax.texts)
tick_texts = [t.get_text() for t in ax.get_xticklabels()]
for label in ("−200", "200", "400"):
    assert label in tick_texts
    assert f">{label}<" in spec_svg
assert all(band.get_alpha() == 0.13 for band in ax.collections)

fig, panels = plt.subplots(1, 2, figsize=(9.0, 3.46), layout="constrained")
for panel, title, image in zip(panels, ("High-level spec", "In-memory API"), (spec_image, primitive_image)):
    panel.imshow(image)
    panel.set_title(title, fontsize=11)
    panel.set_axis_off()
plt.show()
