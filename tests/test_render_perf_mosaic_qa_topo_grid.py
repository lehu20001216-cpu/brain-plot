"""Proof and regression tests for 5 P2 insights:
1. f1a38fe4-811a-4966-ad67-bc939d208bfb: Mosaic scoped house style context for custom subfigure axes.
2. 49802418-4a18-4096-99d0-9161d1d35e8e: Default strict .save() QA for stats:conn, microstate:transitions/sequence/ribbon.
3. cae23ec3-13d0-4341-9618-6abcbf3b4e6d: Shared topo grid helpers in brainplot._render._scalp.
4. 2b138bd7-58df-4ee7-a6cf-7b49c79e0779: Figure-free single-render topomap color limit evaluation.
5. 52b80b8c-6f09-4cd6-8f41-46ac8bde6c92: Vectorized O(1) PathCollection circular connectogram edges + QA handling.
"""

from __future__ import annotations

from pathlib import Path as FsPath

import matplotlib as mpl
import matplotlib.colors as mcolors
import mne
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
from matplotlib.figure import Figure
from matplotlib.path import Path

import brainplot as bp
from brainplot._house import TOPO, common_sphere
from brainplot._qa import evaluate_figure
from brainplot._render._scalp import (
    _draw_topo_grid_head_background,
    _place_topo_scale_axes,
    _resolve_topo_grid_canvas,
)
from brainplot._render.modalities import plot_conn
from brainplot._render.spectral import plot_tfr_topo_grid
from brainplot._render.topomap import _house_maps, plot_topomap, plot_topomap_row
from brainplot._render.waveform import render_erp_topo_grid
from brainplot._slide_helpers import TopomapGridInterpolator
from brainplot._style import DARK_SLIDE_INK, resolve_style

_CHANNELS_7 = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1", "O2"]


def _make_eeg_info(ch_names: list[str] = _CHANNELS_7, sfreq: float = 100.0) -> mne.Info:
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info.set_montage(montage)
    return info


def _make_evoked(seed: int = 0) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    info = _make_eeg_info()
    times = np.linspace(-0.2, 0.6, 81)
    wave = np.sin(2.0 * np.pi * 2.5 * times) * 4e-6
    data = wave[None, :] + rng.normal(0.0, 0.5e-6, size=(len(_CHANNELS_7), times.size))
    return mne.EvokedArray(data, info, tmin=-0.2, comment="Target")


# ===========================================================================
# 1. Insight f1a38fe4-811a-4966-ad67-bc939d208bfb: Mosaic scoped style context
# ===========================================================================


def test_mosaic_custom_subfigure_axes_receive_house_styling_and_restore_rcparams() -> None:
    orig_top = mpl.rcParams["axes.spines.top"]
    orig_right = mpl.rcParams["axes.spines.right"]
    orig_fontsize = mpl.rcParams["font.size"]
    orig_tick_len = mpl.rcParams["xtick.major.size"]
    orig_lw = mpl.rcParams["axes.linewidth"]

    with bp.mosaic([["a", "custom"]], subfigure_keys={"custom"}) as m:
        sf = m.subfig("custom")
        ax_custom = sf.add_subplot(111)
        ax_custom.plot([0, 1, 2], [0, 1, 0.5])

        active = resolve_style()
        assert not ax_custom.spines["top"].get_visible()
        assert not ax_custom.spines["right"].get_visible()
        assert ax_custom.spines["left"].get_visible()
        assert ax_custom.spines["bottom"].get_visible()
        assert mpl.rcParams["font.size"] == pytest.approx(active.font_size)
        assert mpl.rcParams["xtick.major.size"] == pytest.approx(active.tick_length)
        assert mpl.rcParams["axes.linewidth"] == pytest.approx(active.axes_linewidth)

    assert mpl.rcParams["axes.spines.top"] == orig_top
    assert mpl.rcParams["axes.spines.right"] == orig_right
    assert mpl.rcParams["font.size"] == orig_fontsize
    assert mpl.rcParams["xtick.major.size"] == orig_tick_len
    assert mpl.rcParams["axes.linewidth"] == orig_lw


def test_mosaic_restores_rcparams_on_exception() -> None:
    orig_top = mpl.rcParams["axes.spines.top"]
    orig_fontsize = mpl.rcParams["font.size"]

    with pytest.raises(RuntimeError, match="boom"):
        with bp.mosaic([["custom"]], subfigure_keys={"custom"}) as m:
            _ = m.subfig("custom").add_subplot(111)
            assert mpl.rcParams["axes.spines.top"] is False
            raise RuntimeError("boom")

    assert mpl.rcParams["axes.spines.top"] == orig_top
    assert mpl.rcParams["font.size"] == orig_fontsize


def test_mosaic_scoped_style_handles_ppt_dark_and_fidelity_modes() -> None:
    orig_text_color = mpl.rcParams["text.color"]
    orig_top = mpl.rcParams["axes.spines.top"]

    # Dark PPT mode applies dark ink and prop cycle inside Mosaic
    with bp.ppt_context(dark=True):
        ppt_style = resolve_style()
        with bp.mosaic([["custom"]], subfigure_keys={"custom"}, style=ppt_style) as m:
            ax_dark = m.subfig("custom").add_subplot(111)
            ax_dark.plot([0, 1], [1, 2])
            assert mcolors.to_hex(mpl.rcParams["text.color"]).lower() == DARK_SLIDE_INK.lower()
            assert not ax_dark.spines["top"].get_visible()

    assert mpl.rcParams["text.color"] == orig_text_color

    # Fidelity mode does not force house spine hiding
    with mpl.rc_context({"axes.spines.top": True, "axes.spines.right": True}):
        fidelity_style = resolve_style(mode="fidelity")
        with bp.mosaic([["custom"]], subfigure_keys={"custom"}, style=fidelity_style) as m:
            ax_fid = m.subfig("custom").add_subplot(111)
            assert ax_fid.spines["top"].get_visible()
            assert ax_fid.spines["right"].get_visible()

    assert mpl.rcParams["axes.spines.top"] == orig_top


# ===========================================================================
# 2. Insight 49802418-4a18-4096-99d0-9161d1d35e8e: Strict .save() QA for 4 renderers
# ===========================================================================


def test_four_builtin_renderers_pass_default_strict_save_qa(tmp_path: FsPath) -> None:
    rng = np.random.default_rng(42)
    mat = rng.uniform(-0.9, 0.9, size=(6, 6))
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 1.0)
    states = ["S1", "S1", "S2", "S3", "S2", "S1", "S3", "S3", "S4", "S1", "S4", "S2"]

    cases = [
        ("stats_conn", lambda: bp.stats.plot(mat, kind="connectivity", labels=[f"ROI_{i}" for i in range(6)])),
        ("stats_matrix", lambda: bp.stats.plot(mat, kind="connectivity", labels=[f"ROI_{i}" for i in range(6)])),
        ("microstate_transitions", lambda: bp.microstate.plot(states, kind="transitions")),
        ("microstate_sequence", lambda: bp.microstate.plot(states, kind="ribbon")),
        ("microstate_ribbon", lambda: bp.microstate.plot(states, kind="ribbon")),
    ]

    for name, builder in cases:
        disp = builder()
        try:
            report = disp.qa()
            assert report["fail_count"] == 0, f"{name} failed QA: {report['checks']}"
            out = tmp_path / f"{name}.png"
            disp.save(out, dpi=150)
            assert out.is_file() and out.stat().st_size > 0
        finally:
            disp.close()


# ===========================================================================
# 3. Insight cae23ec3-13d0-4341-9618-6abcbf3b4e6d: Shared topo grid helpers
# ===========================================================================


def test_shared_topo_grid_helpers_and_erp_tfr_scale_parity() -> None:
    active = resolve_style()

    # Mutual exclusivity check
    fig = Figure(figsize=(6, 4), dpi=100)
    FigureCanvasAgg(fig)
    ax_host = fig.add_subplot(111)
    with pytest.raises(ValueError, match="Specify at most one"):
        _resolve_topo_grid_canvas(fig, None, ax_host, figsize_mm=(160, 120), dpi=150, style=active)

    with pytest.raises(TypeError, match="matplotlib.axes.Axes"):
        _resolve_topo_grid_canvas(None, None, "not-an-axes", figsize_mm=(160, 120), dpi=150, style=active)

    with pytest.raises(TypeError, match="matplotlib.figure.SubFigure"):
        _resolve_topo_grid_canvas(None, "not-a-subfig", None, figsize_mm=(160, 120), dpi=150, style=active)

    # Standalone canvas resolution + head background + scale placement
    w_mm, h_mm, container, host_ax, root_fig, add_slot = _resolve_topo_grid_canvas(
        None, None, None, figsize_mm=(160.0, 120.0), dpi=150, style=active
    )
    assert (w_mm, h_mm) == (160.0, 120.0)
    assert host_ax is None and container is root_fig

    head_ax = _draw_topo_grid_head_background(
        add_slot, cx_head=80.0, cy_head=60.0, r_head=40.0, w_mm=w_mm, h_mm=h_mm, style=active
    )
    assert getattr(head_ax, "_brainplot_is_background", False) is True
    assert head_ax.get_zorder() == 0

    # ERP vs TFR scale bounds & offsets
    erp_scale = _place_topo_scale_axes(
        add_slot,
        boxes_mm=[],
        w_mm=180.0,
        h_mm=130.0,
        origin_x_mm=8.5,
        origin_y_mm=14.0,
        width_frac=0.14,
        width_bounds_mm=(14.0, 24.0),
        height_frac=0.11,
        height_bounds_mm=(10.0, 17.0),
        style=active,
    )
    assert getattr(erp_scale, "_brainplot_topo_scale", False) is True
    assert erp_scale.get_zorder() == 3
    erp_pos = erp_scale.get_position()
    assert erp_pos.x0 == pytest.approx(8.5 / 180.0, abs=1e-6)
    assert erp_pos.width == pytest.approx(24.0 / 180.0, abs=1e-6)
    assert erp_pos.height == pytest.approx(0.11, abs=1e-6)

    tfr_scale = _place_topo_scale_axes(
        add_slot,
        boxes_mm=[],
        w_mm=180.0,
        h_mm=130.0,
        origin_x_mm=8.0,
        origin_y_mm=8.0,
        width_frac=0.13,
        width_bounds_mm=(14.0, 22.0),
        height_frac=0.11,
        height_bounds_mm=(10.0, 16.0),
        style=active,
    )
    assert getattr(tfr_scale, "_brainplot_topo_scale", False) is True
    tfr_pos = tfr_scale.get_position()
    assert tfr_pos.x0 == pytest.approx(8.0 / 180.0, abs=1e-6)
    assert tfr_pos.width == pytest.approx(22.0 / 180.0, abs=1e-6)
    assert tfr_pos.height == pytest.approx(0.11, abs=1e-6)

    # Full ERP & TFR topo grids preserve all 3 QA flags
    evoked = _make_evoked()
    erp_fig, _ = render_erp_topo_grid(evoked.info, evoked.times, (evoked.data * 1e6)[None, :, :], labels=["Target"])
    assert sum(bool(getattr(a, "_brainplot_is_background", False)) for a in erp_fig.axes) == 1
    assert sum(bool(getattr(a, "_brainplot_topo_inset", False)) for a in erp_fig.axes) == len(_CHANNELS_7)
    assert sum(bool(getattr(a, "_brainplot_topo_scale", False)) for a in erp_fig.axes) == 1

    times = np.linspace(-0.2, 0.6, 21)
    freqs = np.linspace(4.0, 30.0, 8)
    tfr_arr = np.ones((len(_CHANNELS_7), freqs.size, times.size), dtype=float)
    tfr_fig = plot_tfr_topo_grid(tfr_arr, times=times, freqs=freqs, info=evoked.info, unit="dB")
    assert sum(bool(getattr(a, "_brainplot_is_background", False)) for a in tfr_fig.axes) == 1
    assert sum(bool(getattr(a, "_brainplot_topo_inset", False)) for a in tfr_fig.axes) == len(_CHANNELS_7)
    assert sum(bool(getattr(a, "_brainplot_topo_scale", False)) for a in tfr_fig.axes) == 1


# ===========================================================================
# 4. Insight 2b138bd7-58df-4ee7-a6cf-7b49c79e0779: Single-render topomap limits
# ===========================================================================


def test_topomap_vlim_none_renders_each_map_once_without_scratch_figure(monkeypatch: pytest.MonkeyPatch) -> None:
    import brainplot._render.topomap as topo_mod

    evoked = _make_evoked()
    draw_calls = 0
    orig_draw = topo_mod.draw_topomap

    def counting_draw(*args, **kwargs):
        nonlocal draw_calls
        draw_calls += 1
        return orig_draw(*args, **kwargs)

    monkeypatch.setattr(topo_mod, "draw_topomap", counting_draw)

    # _house_maps itself should never allocate a scratch figure or call draw_topomap
    new_ax_calls = 0
    orig_new_ax = topo_mod.new_ax

    def counting_new_ax(*args, **kwargs):
        nonlocal new_ax_calls
        new_ax_calls += 1
        return orig_new_ax(*args, **kwargs)

    monkeypatch.setattr(topo_mod, "new_ax", counting_new_ax)

    vals = (evoked.data[:, [20, 40, 60]].T * 1e6).copy()
    house = _house_maps(None, vals, evoked.info, "eeg", None)
    assert draw_calls == 0
    assert new_ax_calls == 0

    # Verify vlim parity with mne.viz.plot_topomap peak
    sphere = common_sphere(evoked.info)
    ref_peak = float(np.max(np.abs(vals)))
    scratch = Figure().subplots()
    for row in vals:
        scratch.clear()
        im, _ = orig_draw(
            row,
            evoked.info,
            axes=scratch,
            ch_type="eeg",
            contours=0,
            sensors=False,
            extrapolate=TOPO["extrapolate"],
            image_interp=TOPO["image_interp"],
            sphere=sphere,
        )
        arr = im.get_array()
        if np.ma.count(arr):
            ref_peak = max(ref_peak, float(np.ma.abs(arr).max()))
    assert house["vlim"][0] == pytest.approx(-ref_peak, rel=1e-6, abs=1e-6)
    assert house["vlim"][1] == pytest.approx(ref_peak, rel=1e-6, abs=1e-6)

    # Partial vlim preserves explicit endpoint
    house_partial = _house_maps((None, 12.0), vals, evoked.info, "eeg", None)
    assert house_partial["vlim"] == pytest.approx((-ref_peak, 12.0), rel=1e-6, abs=1e-6)

    # Single plot_topomap calls draw_topomap exactly once
    draw_calls = 0
    plot_topomap(evoked, time=0.25)
    assert draw_calls == 1

    # Row plot_topomap_row with 4 maps calls draw_topomap exactly 4 times
    draw_calls = 0
    plot_topomap_row(evoked, times=[0.0, 0.15, 0.30, 0.45])
    assert draw_calls == 4

    # Fallback path in TopomapGridInterpolator forwards ch_type and still produces identical peak
    interp_fb = TopomapGridInterpolator(
        evoked.info, sphere, image_interp=TOPO["image_interp"], extrapolate=TOPO["extrapolate"], ch_type="eeg"
    )
    interp_fb._fallback = True
    interp_fb._interp = None
    assert interp_fb.peak(vals[0]) == pytest.approx(
        TopomapGridInterpolator(
            evoked.info, sphere, image_interp=TOPO["image_interp"], extrapolate=TOPO["extrapolate"], ch_type="eeg"
        ).peak(vals[0]),
        rel=1e-6,
        abs=1e-6,
    )


# ===========================================================================
# 5. Insight 52b80b8c-6f09-4cd6-8f41-46ac8bde6c92: Vectorized O(1) conn circle
# ===========================================================================


def test_conn_circle_o1_edge_artist_count_and_strict_qa(tmp_path: FsPath) -> None:
    rng = np.random.default_rng(7)
    n = 64
    mat = rng.uniform(-1.0, 1.0, size=(n, n))
    mat = 0.5 * (mat + mat.T)
    np.fill_diagonal(mat, 0.0)
    labels = [f"C{i:02d}" for i in range(n)]

    disp = bp.stats.plot(mat, kind="connectogram", labels=labels, threshold=0.2)
    try:
        ax = disp.ax
        assert len(ax.patches) == 0
        edge_colls = [c for c in ax.collections if isinstance(c, PathCollection) and c.get_transform() == ax.transData]
        assert len(edge_colls) == 1
        expected_edges = int(np.sum(np.abs(mat[np.triu_indices(n, k=1)]) >= 0.2))
        assert len(edge_colls[0].get_paths()) == expected_edges
        assert all(Path.CURVE3 in p.codes for p in edge_colls[0].get_paths()[:10])

        # QA counts the offset-less data-space PathCollection as a visible data artist
        report = disp.qa()
        assert report["fail_count"] == 0, f"conn circle failed QA: {report['checks']}"
        out = tmp_path / "conn_circle_64.png"
        disp.save(out, dpi=120)
        assert out.is_file()
    finally:
        disp.close()

    # Empty edge set (threshold above max or top_k=0) creates zero edge collections and does not crash
    ax_empty = plot_conn(mat, kind="circle", labels=labels, top_k=0)
    assert len(ax_empty.patches) == 0
    edge_colls_empty = [
        c for c in ax_empty.collections if isinstance(c, PathCollection) and c.get_transform() == ax_empty.transData
    ]
    assert len(edge_colls_empty) == 0

    # Offset-less PathCollection QA check still counts in-view visible edges on a standalone axis
    fig_qa = Figure(figsize=(3.5, 3.5), dpi=100)
    FigureCanvasAgg(fig_qa)
    ax_qa = fig_qa.add_subplot(111)
    p = Path([(-0.8, 0.0), (0.0, 0.4), (0.8, 0.0)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    coll = PathCollection([p], facecolors="none", edgecolors=[(0.1, 0.2, 0.7, 0.9)], linewidths=[1.5])
    ax_qa.add_collection(coll, autolim=False)
    ax_qa.set_xlim(-1.0, 1.0)
    ax_qa.set_ylim(-1.0, 1.0)
    rep = evaluate_figure(fig_qa)
    empty_chk = [c for c in rep["checks"] if c["check_id"] == "empty_data_panel"][0]
    assert empty_chk["severity"] == "PASS"


def test_empty_data_panel_qa_rejects_empty_scatter_and_invisible_data_path_collections() -> None:
    def _empty_panel_severity(fig: Figure) -> str:
        rep = evaluate_figure(fig)
        return [c for c in rep["checks"] if c["check_id"] == "empty_data_panel"][0]["severity"]

    # (a) Empty scatter plot must FAIL empty_data_panel QA (no fall-through to marker unit-circle path)
    fig_scatter = Figure(figsize=(3.5, 3.5), dpi=100)
    FigureCanvasAgg(fig_scatter)
    ax_scatter = fig_scatter.add_subplot(111)
    ax_scatter.scatter([], [], color="blue")
    assert _empty_panel_severity(fig_scatter) == "FAIL"

    # (b) Out-of-view data-space PathCollection must FAIL empty_data_panel QA
    fig_oov = Figure(figsize=(3.5, 3.5), dpi=100)
    FigureCanvasAgg(fig_oov)
    ax_oov = fig_oov.add_subplot(111)
    p_oov = Path([(10.0, 10.0), (11.0, 11.0), (12.0, 10.0)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    coll_oov = PathCollection([p_oov], facecolors="none", edgecolors=[(0.1, 0.2, 0.7, 0.9)], linewidths=[1.5])
    ax_oov.add_collection(coll_oov, autolim=False)
    ax_oov.set_xlim(-1.0, 1.0)
    ax_oov.set_ylim(-1.0, 1.0)
    assert _empty_panel_severity(fig_oov) == "FAIL"

    # (c1) Transparent (alpha=0.0) data-space PathCollection must FAIL empty_data_panel QA
    fig_alpha = Figure(figsize=(3.5, 3.5), dpi=100)
    FigureCanvasAgg(fig_alpha)
    ax_alpha = fig_alpha.add_subplot(111)
    p_vis = Path([(-0.8, 0.0), (0.0, 0.4), (0.8, 0.0)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    coll_alpha = PathCollection(
        [p_vis], facecolors="none", edgecolors=[(0.1, 0.2, 0.7, 0.9)], linewidths=[1.5], alpha=0.0
    )
    ax_alpha.add_collection(coll_alpha, autolim=False)
    ax_alpha.set_xlim(-1.0, 1.0)
    ax_alpha.set_ylim(-1.0, 1.0)
    assert _empty_panel_severity(fig_alpha) == "FAIL"

    # (c2) Zero-linewidth with facecolors="none" data-space PathCollection must FAIL empty_data_panel QA
    fig_zero_lw = Figure(figsize=(3.5, 3.5), dpi=100)
    FigureCanvasAgg(fig_zero_lw)
    ax_zero_lw = fig_zero_lw.add_subplot(111)
    coll_zero_lw = PathCollection([p_vis], facecolors="none", edgecolors=[(0.1, 0.2, 0.7, 0.9)], linewidths=[0.0])
    ax_zero_lw.add_collection(coll_zero_lw, autolim=False)
    ax_zero_lw.set_xlim(-1.0, 1.0)
    ax_zero_lw.set_ylim(-1.0, 1.0)
    assert _empty_panel_severity(fig_zero_lw) == "FAIL"
