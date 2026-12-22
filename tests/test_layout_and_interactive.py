"""Tests for content-driven layout tokens, redesigned behavior plots, and interactive topo_grid."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import mne
import numpy as np
import pandas as pd
import pytest
from matplotlib.backend_bases import MouseEvent

import brainplot as bp
from brainplot._tokens import LAYOUT_TOKENS, snap_width_mm


def _make_sample_evokeds():
    chs = ["Fz", "Cz", "Pz", "F3", "F4", "C3", "C4", "P3", "P4"]
    info = mne.create_info(chs, sfreq=100.0, ch_types="eeg")
    info.set_montage("biosemi64", on_missing="ignore")
    t = np.linspace(-0.2, 0.6, 81)
    rng = np.random.default_rng(42)
    ev1 = mne.EvokedArray(rng.normal(0, 2e-6, (len(chs), len(t))), info.copy(), tmin=-0.2, comment="CondA")
    ev2 = mne.EvokedArray(rng.normal(0, 2e-6, (len(chs), len(t))), info.copy(), tmin=-0.2, comment="CondB")
    return {"CondA": ev1, "CondB": ev2}


def test_layout_tokens_and_snap():
    assert LAYOUT_TOKENS.ts_panel_w_mm == 70.0
    assert LAYOUT_TOKENS.ts_panel_h_mm == 42.0
    assert LAYOUT_TOKENS.topo_single_mm == 28.0
    assert LAYOUT_TOKENS.width_tiers_mm == (88.0, 120.0, 180.0)
    assert snap_width_mm(75.0) == 88.0
    assert snap_width_mm(110.0) == 120.0
    assert snap_width_mm(150.0) == 180.0


def test_topo_grid_click_popup_agg():
    conds = _make_sample_evokeds()
    disp = bp.erp.plot(conds, kind="waveform", by="electrode", windows=[(0.3, 0.5, "N400")], interactive=True)
    fig = disp.fig
    fig.canvas.draw()

    inset_axes = [a for a in fig.axes if getattr(a, "_brainplot_topo_inset", False)]
    assert len(inset_axes) >= 2
    target_ax = inset_axes[1]  # "Cz"
    # Construct a synthetic left-click event inside target_ax
    bb = target_ax.get_window_extent()
    cx = 0.5 * (bb.x0 + bb.x1)
    cy = 0.5 * (bb.y0 + bb.y1)
    ev = MouseEvent("button_press_event", fig.canvas, cx, cy, button=1)
    ev.inaxes = target_ax
    fig._brainplot_topo_click_callback(ev)

    popup = getattr(fig, "_brainplot_last_popup", None)
    assert popup is not None, "Expected clicking a topo_grid inset to pop up a zoom figure."
    assert getattr(popup, "_brainplot_zoom_channel", None) == "Cz"
    popup_ax = popup.axes[0]
    assert popup_ax.get_title() == "Cz"
    # Two condition lines (legend entries matching CondA, CondB)
    labeled_lines = [ln for ln in popup_ax.lines if ln.get_label() in ("CondA", "CondB")]
    assert len(labeled_lines) == 2

    import matplotlib.pyplot as plt

    plt.close(popup)
    plt.close(fig)


def test_topo_grid_full_size():
    conds = _make_sample_evokeds()
    disp = bp.erp.plot(conds, kind="waveform", by="electrode", size="full")
    w_mm, h_mm = disp.fig.get_size_inches() * 25.4
    assert abs(w_mm - 180.0) < 0.5
    assert abs(h_mm - 240.0) < 0.5
    import matplotlib.pyplot as plt

    plt.close(disp.fig)


def test_erp_image_sorted_by_a_metadata_column():
    chs = ["Cz", "Pz"]
    info = mne.create_info(chs, sfreq=100.0, ch_types="eeg")
    info.set_montage("biosemi64", on_missing="ignore")
    rng = np.random.default_rng(123)
    n_ep, n_t = 20, 81
    data = rng.normal(0, 2e-6, (n_ep, len(chs), n_t))
    events = np.column_stack([np.arange(n_ep) * 100, np.zeros(n_ep, dtype=int), np.ones(n_ep, dtype=int)])
    rt_s = rng.uniform(0.2, 0.7, size=n_ep)
    ep = mne.EpochsArray(data, info, events=events, tmin=-0.2, verbose="ERROR")
    ep.metadata = pd.DataFrame({"RT": rt_s * 1000.0})

    disp = bp.erp.erpimage_waveform(ep, picks=["Cz", "Pz"], sort_by="RT", overlay_times=rt_s, sigma=1.0)
    fig = disp.fig
    # Trial order must equal ascending RT
    from scipy.ndimage import gaussian_filter1d

    sorted_uv = data.mean(axis=1)[np.argsort(rt_s)] * 1e6
    assert np.allclose(fig.axes[0].images[0].get_array(), gaussian_filter1d(sorted_uv, 1.0, axis=0, mode="reflect"))
    with pytest.raises(ValueError, match="columns: RT"):
        bp.erp.erpimage_waveform(ep, sort_by="rt")

    # Image axes must contain a monotonic overlay RT curve matching sorted RT
    img_ax = fig.axes[0]
    overlay_lines = [ln for ln in img_ax.lines if len(ln.get_xdata()) == n_ep]
    assert overlay_lines, "Expected MNE overlay RT curve in image axes."
    x_ov = np.asarray(overlay_lines[0].get_xdata(), dtype=float)
    assert np.all(np.diff(x_ov) >= -1e-9), "Overlay RT curve must be monotonically non-decreasing."
    assert np.allclose(x_ov, np.sort(rt_s), atol=1e-6)

    import matplotlib.pyplot as plt

    plt.close(fig)


def test_behavior_recommended_kinds():
    rng = np.random.default_rng(7)
    rows = []
    for sub in range(1, 13):
        for cond in ("Lit", "Met", "Rep"):
            for grp in ("High", "Low"):
                rows.append({"sub": sub, "cond": cond, "grp": grp, "RT": 600 + rng.normal(0, 80)})
    df = pd.DataFrame(rows)
    df_single = df[df["grp"] == "High"]

    for kind, kw in [
        ("paired", dict(x="cond", y="RT", subject="sub", ci=True)),
        ("points", dict(x="cond", y="RT")),
        ("raincloud", dict(x="cond", y="RT")),
        ("interaction", dict(x="cond", y="RT", hue="grp")),
    ]:
        data = df if kind == "interaction" else df_single
        disp = bp.behavior.plot(data, kind=kind, **kw)
        w_mm, _h_mm = disp.fig.get_size_inches() * 25.4
        assert w_mm <= 90.0, f"{kind} width {w_mm:.1f} mm exceeds single column"
        import matplotlib.pyplot as plt

        plt.close(disp.fig)
