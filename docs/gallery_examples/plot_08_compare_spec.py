"""
Compare the spec and in-memory house styles
===========================================

Both sides receive the same synthetic subjects, conditions, and time window.
The spec adds manuscript layout (panel letter, ROI and condition placement).
The in-memory panel uses the same visual settings but leaves the surrounding
figure to the caller. Time inputs remain in seconds; displayed ticks use ms.
"""

from contextlib import redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

times = np.arange(-100, 301) / 500
names = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "O1", "O2"]
info = mne.create_info(names, 500, "eeg")
info.set_montage("biosemi64")
conditions = {"Standard": [], "Target": []}
for shift in (-0.55, -0.15, 0.2, 0.55):
    for condition, height in [("Standard", 2.4), ("Target", 4.8)]:
        peak = (height + shift) * np.exp(-0.5 * ((times - 0.33) / 0.057) ** 2)
        trough = (1.7 + 0.2 * shift) * np.exp(-0.5 * ((times - 0.14) / 0.035) ** 2)
        signal = peak - trough + 0.11 * np.sin(28 * times + shift)
        values = np.linspace(0.35, 1.17, len(names))[:, None] * signal * 1e-6
        evoked = mne.EvokedArray(values, info, tmin=times[0], nave=30, comment=condition)
        conditions[condition].append(evoked)

with TemporaryDirectory(prefix="brainplot-style-") as directory:
    data = Path(directory) / "synthetic"
    data.mkdir()
    for i, evokeds in enumerate(zip(*conditions.values()), 1):
        mne.write_evokeds(data / f"sub-{i:02d}-ave.fif", list(evokeds), verbose="error")
    # The temporary paths and progress from the spec renderer aren't part of the manual.
    with redirect_stdout(io.StringIO()):
        (spec_png,) = bp.erp(
            {
                "data": str(data),
                "kind": "erp",
                "overlay": "conditions",
                "error": "sem",
                "xlim_ms": [-200, 600],
                "channels": ["Cz", "Pz"],
                "conditions": {"Standard": "Standard", "Target": "Target"},
                "components": [{"name": "P3", "tmin_ms": 250, "tmax_ms": 400, "window_source": "synthetic"}],
            },
            show=False,
        )
    spec_image = plt.imread(spec_png)
    spec_svg = spec_png.with_suffix(".svg").read_text(encoding="utf-8")

primitive = Figure(figsize=(180 / 25.4, 120 / 25.4), dpi=160)
canvas = FigureCanvasAgg(primitive)
ax = primitive.add_axes([12 / 180, 9 / 120, 148 / 180, 102 / 120])
bp.plot_erp_waveform(
    conditions,
    picks=["Cz", "Pz"],
    band="se",
    windows=[(0.25, 0.4, "P3")],
    ax=ax,
)
canvas.draw()
primitive_image = np.asarray(canvas.buffer_rgba()).copy()

# Compare key properties, not the full canvas: the spec owns its outer layout.
for line, color in zip(ax.lines, ("#00468b", "#ed0000")):
    assert line.get_color().lower() == color and color in spec_svg.lower()
    assert line.get_linewidth() == 1.0
    np.testing.assert_array_equal(line.get_xdata(), conditions["Standard"][0].times)
assert all(not ax.spines[side].get_visible() for side in ("top", "right"))
assert ax.yaxis_inverted() and ("Arial" in spec_svg or "Arimo" in spec_svg)
assert ax.get_xlabel() == "Time (ms)" and "Time (ms)" in spec_svg
assert any(text.get_text() == "Cz, Pz" and text.get_fontsize() == 7 for text in ax.texts)
tick_texts = [t.get_text() for t in ax.get_xticklabels()]
for label in ("−200", "200", "400"):
    assert label in tick_texts
    assert f">{label}<" in spec_svg
assert all(band.get_alpha() == 0.15 for band in ax.collections)

fig, panels = plt.subplots(1, 2, figsize=(9.0, 3.46), layout="constrained")
for panel, title, image in zip(panels, ("High-level spec", "In-memory API"), (spec_image, primitive_image)):
    panel.imshow(image)
    panel.set_title(title, fontsize=11)
    panel.set_axis_off()
plt.show()
