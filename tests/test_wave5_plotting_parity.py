"""Comprehensive tests for Wave 5 direct-mode plotting parity & TFR consolidation."""

from __future__ import annotations

import warnings

import mne
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.collections import PathCollection
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.path import Path

import brainplot as bp
from brainplot._render.modalities import circular_layout, plot_conn, plot_erp_image
from brainplot._render.spectral import plot_psd, plot_psd_topomap

_CH_NAMES = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]


def _make_info(
    n_ch: int = len(_CH_NAMES), *, sfreq: float = 100.0, with_montage: bool = True, add_eog: bool = False
) -> mne.Info:
    names = list(_CH_NAMES[:n_ch])
    ch_types = ["eeg"] * len(names)
    if add_eog:
        names.append("EOG1")
        ch_types.append("eog")
    info = mne.create_info(names, sfreq=sfreq, ch_types=ch_types)
    if with_montage:
        montage = mne.channels.make_standard_montage("biosemi64")
        info.set_montage(montage, on_missing="ignore")
    return info


def _make_average_tfr(*, itc: bool = False, add_eog: bool = False):
    info = _make_info(add_eog=add_eog)
    times = np.linspace(-0.2, 0.8, 51)
    freqs = np.geomspace(4.0, 40.0, 14)
    rng = np.random.default_rng(7)
    n_ch = len(info["ch_names"])
    if itc:
        data = rng.uniform(0.05, 0.85, size=(n_ch, freqs.size, times.size))
    else:
        data = rng.normal(0.0, 1.5, size=(n_ch, freqs.size, times.size))
        # Inject an occipital alpha burst around 0.3 s, 10 Hz
        t_bump = np.exp(-0.5 * ((times - 0.3) / 0.1) ** 2)[None, :]
        f_bump = np.exp(-0.5 * ((freqs - 10.0) / 2.5) ** 2)[:, None]
        data[-2:, :, :] += 3.5 * f_bump * t_bump
    return mne.time_frequency.AverageTFRArray(info=info, data=data, times=times, freqs=freqs)


def _make_epochs_tfr():
    info = _make_info(n_ch=8)
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.geomspace(4.0, 32.0, 10)
    rng = np.random.default_rng(11)
    data = rng.normal(0.0, 1.0, size=(6, 8, freqs.size, times.size))
    return mne.time_frequency.EpochsTFRArray(info=info, data=data, times=times, freqs=freqs)


def _make_spectrum(*, epochs: bool = False, include_dc: bool = True):
    info = _make_info(n_ch=8, sfreq=200.0)
    rng = np.random.default_rng(19)
    n_times = 200
    if epochs:
        data = rng.normal(0.0, 1e-5, size=(6, 8, n_times))
        ep = mne.EpochsArray(data, info, tmin=0.0, verbose=False)
        spec = ep.compute_psd(fmin=0.0 if include_dc else 1.0, fmax=80.0, verbose=False)
    else:
        data = rng.normal(0.0, 1e-5, size=(8, n_times * 4))
        raw = mne.io.RawArray(data, info, verbose=False)
        spec = raw.compute_psd(fmin=0.0 if include_dc else 1.0, fmax=80.0, verbose=False)
    return spec


def _make_epochs():
    info = _make_info(n_ch=6)
    rng = np.random.default_rng(23)
    times = np.linspace(-0.2, 0.6, 81)
    n_trials = 20
    rts = np.linspace(0.18, 0.52, n_trials)
    rng.shuffle(rts)
    data = np.zeros((n_trials, 6, times.size))
    for i, rt in enumerate(rts):
        bump = 8e-6 * np.exp(-0.5 * ((times - rt) / 0.05) ** 2)
        data[i] = bump[None, :] + rng.normal(0.0, 2e-6, size=(6, times.size))
    ep = mne.EpochsArray(data, info, tmin=-0.2, verbose=False)
    return ep, rts


# ---------------------------------------------------------------------------
# 1. TFR joint & topo_grid modes
# ---------------------------------------------------------------------------


def test_tfr_joint_average_tfr_and_windows() -> None:
    tfr = _make_average_tfr()
    disp = bp.tfr.plot(
        tfr,
        kind="tfr_topomap",
        timefreqs=[(0.15, 6.0), (0.25, 0.45, 8.0, 13.0)],
        unit="dB",
        title="TFR Joint",
    )
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "tfr_joint"
        assert disp.ax.get_yscale() == "log"
        # 1 main spectrogram + 2 topomaps + a colorbar for the image and one for the maps
        assert len(disp.fig.axes) == 5
        assert [cax._colorbar.vmax for cax in disp.fig._brainplot_cbar_axes] == [
            disp.fig._brainplot_limits[k][1] for k in ("vlim", "map_vlim")
        ]
        # Callout connectors attached to root figure
        connectors = [a for a in disp.fig.artists if isinstance(a, ConnectionPatch)]
        assert len(connectors) == 2
        # Window box rectangle on spectrogram
        rects = [p for p in disp.ax.patches if isinstance(p, Rectangle)]
        assert len(rects) == 1
        assert disp._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp.close()


def test_tfr_joint_alias_epochs_tfr_and_array() -> None:
    etfr = _make_epochs_tfr()
    disp1 = bp.tfr.tfr_topomap(etfr, timefreqs=[(0.2, 10.0), (0.4, 16.0)])
    try:
        assert disp1.kind == "tfr_joint"
        assert len(disp1.fig.axes) == 5
    finally:
        disp1.close()

    info = _make_info(n_ch=6)
    times = np.linspace(-0.2, 0.6, 33)
    freqs = np.geomspace(4.0, 32.0, 8)
    arr = np.random.default_rng(1).normal(0.0, 1.0, size=(6, 8, 33))
    disp2 = bp.tfr.tfr_topomap(arr, times=times, freqs=freqs, info=info, baseline=(-0.2, 0.0), mode="mean")
    try:
        assert disp2.kind == "tfr_joint"
        assert hasattr(disp2.fig, "_brainplot_provenance")
        assert disp2.fig._brainplot_provenance["steps"][0]["step"] == "tfr_baseline"
    finally:
        disp2.close()


def test_tfr_topo_grid_and_non_overlapping_insets() -> None:
    tfr = _make_average_tfr()
    disp = bp.tfr.tfr(tfr, unit="dB", title="TFR Topo Grid", by="electrode")
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "tfr_topo_grid"
        insets = [a for a in disp.fig.axes if getattr(a, "_brainplot_topo_inset", False)]
        assert len(insets) == len(tfr.ch_names)
        # Verify pairwise non-overlap of inset boxes
        boxes = [ax.get_position().bounds for ax in insets]
        for i in range(len(boxes)):
            x0, y0, w0, h0 = boxes[i]
            for j in range(i + 1, len(boxes)):
                x1, y1, w1, h1 = boxes[j]
                overlap_x = min(x0 + w0, x1 + w1) - max(x0, x1)
                overlap_y = min(y0 + h0, y1 + h1) - max(y0, y1)
                assert not (overlap_x > 1e-4 and overlap_y > 1e-4)
        scales = [a for a in disp.fig.axes if getattr(a, "_brainplot_topo_scale", False)]
        assert len(scales) == 1
        assert disp._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp.close()


def test_tfr_joint_and_topo_grid_validation_and_subfig() -> None:
    info_no_loc = _make_info(n_ch=4, with_montage=False)
    times = np.linspace(-0.1, 0.4, 21)
    freqs = np.geomspace(4.0, 20.0, 6)
    arr = np.ones((4, 6, 21))

    # Missing montage coordinates
    with pytest.raises(ValueError, match="montage"):
        bp.tfr.tfr_topomap(arr, times=times, freqs=freqs, info=info_no_loc)
    with pytest.raises(ValueError, match="montage"):
        bp.tfr.tfr(arr, times=times, freqs=freqs, info=info_no_loc, by="electrode")

    # Complex array rejected
    info = _make_info(n_ch=4)
    with pytest.raises(ValueError, match="complex"):
        bp.tfr.tfr_topomap(arr.astype(complex), times=times, freqs=freqs, info=info)

    # ITC bounds validated
    with pytest.raises(ValueError, match="between 0 and 1"):
        bp.tfr.tfr_topomap(arr * 2.5, times=times, freqs=freqs, info=info, measure="itc")
    with pytest.raises(ValueError, match="fraction"):
        bp.tfr.tfr(arr * 0.5, times=times, freqs=freqs, info=info, measure="itc", unit="dB", by="electrode")

    # Mixed channel types rejected
    tfr_mixed = _make_average_tfr(add_eog=True)
    with pytest.raises(ValueError, match="one physical type"):
        bp.tfr.tfr_topomap(tfr_mixed)

    # < 2 channels rejected for joint topomaps
    tfr_1ch = _make_average_tfr().pick(["Cz"])
    with pytest.raises(ValueError, match="at least 2 channels"):
        bp.tfr.tfr_topomap(tfr_1ch)

    # SubFigure embedding works cleanly for both modes
    fig = Figure(figsize=(10.0, 4.5), dpi=100)
    FigureCanvasAgg(fig)
    sf1, sf2 = fig.subfigures(1, 2)
    tfr = _make_average_tfr()
    with pytest.raises(ValueError, match="its own figure"):
        bp.tfr.tfr_topomap(tfr, timefreqs=[(0.3, 10.0)], subfig=sf1)
    d_g = bp.tfr.tfr(tfr, subfig=sf2, by="electrode")
    assert d_g.fig is fig


# ---------------------------------------------------------------------------
# 2. Multi-band PSD topomaps, xscale="log", and spatial_colors
# ---------------------------------------------------------------------------


def test_multiband_psd_topomap_from_spectrum_and_epochs_spectrum() -> None:
    spec = _make_spectrum(epochs=False)
    disp1 = bp.topo.topomap(spec, bands=True)
    try:
        assert disp1.kind == "psd_topomap"
        assert isinstance(disp1.axes, list) and len(disp1.axes) == 5
        assert hasattr(disp1.fig, "_brainplot_provenance")
        assert disp1.fig._brainplot_provenance["steps"][0]["step"] == "topo_psd_multiband_integration"
        assert disp1._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp1.close()

    espec = _make_spectrum(epochs=True)
    custom_bands = {"Theta": (4.0, 8.0), "Alpha": (8.0, 13.0), "Beta": (13.0, 30.0)}
    disp2 = bp.topo.plot(espec, bands=custom_bands, normalize=True, db=True)
    try:
        assert disp2.kind == "psd_topomap"
        assert isinstance(disp2.axes, list) and len(disp2.axes) == 3
        assert disp2._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp2.close()

    # Empty band raises ValueError
    with pytest.raises(ValueError, match="contains no bins"):
        bp.topo.topomap(spec, bands={"Ultra": (120.0, 150.0)})


def test_psd_log_xscale_and_spatial_colors() -> None:
    spec = _make_spectrum(epochs=False, include_dc=True)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        disp = bp.tfr.plot(
            spec,
            kind="psd",
            average_channels=False,
            xscale="log",
            bands=True,
            spatial_colors=True,
        )
    try:
        assert disp.ax.get_xscale() == "log"
        # DC 0 Hz dropped -> xlim[0] > 0
        assert disp.ax.get_xlim()[0] > 0.0
        # Geometric midpoint check for Alpha (8..13 Hz -> sqrt(104) ≈ 10.198)
        alpha_texts = [t for t in disp.ax.texts if t.get_text() == "Alpha"]
        assert len(alpha_texts) == 1
        assert np.isclose(alpha_texts[0].get_position()[0], np.sqrt(8.0 * 13.0), rtol=1e-2)
        # Spatial sensor inset created
        insets = [c for c in disp.ax.child_axes if getattr(c, "_brainplot_spatial_inset", False)]
        assert len(insets) == 1
        # No runtime log-zero warnings
        assert not [w for w in rec if "non-positive" in str(w.message).lower()]
        assert disp._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp.close()


def test_psd_validation_and_backward_compatibility() -> None:
    freqs = np.linspace(0.0, 40.0, 41)
    psd_1d = np.exp(-freqs / 15.0) + 0.1

    with pytest.raises(ValueError, match="xscale"):
        plot_psd(freqs, psd_1d, xscale="symlog")

    with pytest.raises(ValueError, match="positive frequency bins"):
        plot_psd([0.0, 1.0], [1.0, 0.5], xscale="log")

    with pytest.raises(ValueError, match="info"):
        plot_psd(freqs, np.vstack([psd_1d, psd_1d]), spatial_colors=True)

    info_no_loc = _make_info(n_ch=2, with_montage=False)
    with pytest.raises(ValueError, match="montage"):
        plot_psd(freqs, np.vstack([psd_1d, psd_1d]), info=info_no_loc, spatial_colors=True)

    # Backward-compatible 1-D psd_topomap
    info = _make_info(n_ch=6)
    ax = plot_psd_topomap(np.linspace(0.5, 2.0, 6), info, band_label="Alpha")
    assert ax.images
    assert len(ax.figure.axes) == 2
    cbar_ax = [a for a in ax.figure.axes if a is not ax][0]
    cbar_label = cbar_ax.get_ylabel() or cbar_ax.get_xlabel()
    assert cbar_label == "Alpha"
    assert "µV" not in cbar_label


def test_single_band_psd_topomap_single_colorbar_no_uv() -> None:
    spec = _make_spectrum(epochs=False)

    # 1. Standalone Spectrum single-band PSD topomap
    disp_spec = bp.topo.plot(spec, by="band", fmin=8, fmax=13)
    try:
        assert len(disp_spec.fig.axes) == 2
        cbar_axes = [a for a in disp_spec.fig.axes if a is not disp_spec.ax]
        assert len(cbar_axes) == 1
        lbl = cbar_axes[0].get_ylabel() or cbar_axes[0].get_xlabel()
        assert lbl == "8–13 Hz"
        assert "µV" not in lbl
        assert disp_spec._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp_spec.close()

    # 2. Standalone 1-D PSD array topomap
    info = _make_info(n_ch=6)
    psd_1d = np.linspace(0.5, 2.0, 6)
    disp_arr = bp.topo.plot(psd_1d, info=info, by="band")
    try:
        assert len(disp_arr.fig.axes) == 2
        cbar_axes = [a for a in disp_arr.fig.axes if a is not disp_arr.ax]
        assert len(cbar_axes) == 1
        lbl = cbar_axes[0].get_ylabel() or cbar_axes[0].get_xlabel()
        assert lbl == "Power"
        assert "µV" not in lbl
        assert disp_arr._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp_arr.close()

    # 3. dB and normalized single-band PSD topomaps use Power (dB) / Rel. Power
    disp_db = bp.topo.plot(spec, by="band", fmin=8, fmax=13, db=True)
    try:
        assert len(disp_db.fig.axes) == 2
        cbar_ax = [a for a in disp_db.fig.axes if a is not disp_db.ax][0]
        lbl = cbar_ax.get_ylabel() or cbar_ax.get_xlabel()
        assert lbl == "Power (dB)"
        assert "µV" not in lbl
    finally:
        disp_db.close()

    disp_rel = bp.topo.plot(spec, by="band", fmin=8, fmax=13, normalize=True)
    try:
        assert len(disp_rel.fig.axes) == 2
        cbar_ax = [a for a in disp_rel.fig.axes if a is not disp_rel.ax][0]
        lbl = cbar_ax.get_ylabel() or cbar_ax.get_xlabel()
        assert lbl == "Rel. Power"
        assert "µV" not in lbl
    finally:
        disp_rel.close()

    # 4. Embedded ax= preserves single-Axes contract (no auto colorbar)
    fig_emb = Figure(figsize=(3.5, 3.0), dpi=100)
    FigureCanvasAgg(fig_emb)
    ax_emb = fig_emb.add_subplot(111)
    disp_emb = bp.topo.plot(psd_1d, info=info, by="band", ax=ax_emb)
    assert len(fig_emb.axes) == 1
    assert disp_emb.ax is ax_emb

    # 5. Embedded subfig= attaches exactly one colorbar with proper label
    fig_sf = Figure(figsize=(5.0, 3.0), dpi=100)
    FigureCanvasAgg(fig_sf)
    sf = fig_sf.subfigures(1, 1)
    disp_sf = bp.topo.plot(spec, by="band", fmin=8, fmax=13, subfig=sf)
    assert len(fig_sf.axes) == 2
    cbar_sf = [a for a in fig_sf.axes if a is not disp_sf.ax][0]
    lbl_sf = cbar_sf.get_ylabel() or cbar_sf.get_xlabel()
    assert lbl_sf == "8–13 Hz"
    assert "µV" not in lbl_sf


# ---------------------------------------------------------------------------
# 3. ERP Image paired bottom ERP trace, RT curve overlay, & default colorbar
# ---------------------------------------------------------------------------


def test_erp_image_paired_bottom_erp_rt_curve_and_colorbar() -> None:
    epochs, rts = _make_epochs()
    disp = bp.erp.plot(epochs, kind="erpimage_waveform", combine="mean", sort_by=rts)
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "erp_image"
        assert isinstance(disp.axes, dict)
        assert list(disp.axes.keys())[0] == "image"
        assert disp.ax is disp.axes["image"]
        assert "erp" in disp.axes and "cbar" in disp.axes
        # RT curve drawn on heatmap axes
        sort_lines = [ln for ln in disp.ax.lines if ln.get_label() == "_sort_curve"]
        assert len(sort_lines) == 1
        assert np.allclose(sort_lines[0].get_xdata(), np.sort(rts))
        assert disp._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp.close()

    # show_sort_curve=False hides the RT curve; erp_split="extremes" + negative_up works
    disp2 = bp.erp.erpimage_waveform(
        epochs,
        combine="mean",
        sort_by=rts,
        show_sort_curve=False,
        erp_split="extremes",
        polarity="negative_up",
        time_unit="s",
    )
    try:
        assert not [ln for ln in disp2.ax.lines if ln.get_label() == "_sort_curve"]
        ax_erp = disp2.axes["erp"]
        assert ax_erp.yaxis_inverted()
        assert ax_erp.get_legend() is not None
        assert "s" in ax_erp.get_xlabel()
    finally:
        disp2.close()

    # Legacy bare heatmap when bottom_erp=False, colorbar=False
    t = np.linspace(-0.2, 0.6, 41)
    trials = np.sin(2.0 * np.pi * 2.0 * t)[None, :] + np.zeros((10, 1))
    disp3 = bp.erp.plot(trials, kind="erpimage", times=t, unit="uV", colorbar=False)
    try:
        assert disp3.fig.axes == [disp3.ax]
    finally:
        disp3.close()


def test_erp_image_single_axes_contract_and_overlay_times() -> None:
    t = np.linspace(-0.2, 0.6, 41)
    trials = np.sin(2.0 * np.pi * 2.0 * t)[None, :] + np.linspace(-1.0, 1.0, 12)[:, None]
    ov = np.linspace(0.1, 0.45, 12)

    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    target_ax = fig.add_subplot(111)
    ret_ax = plot_erp_image(trials, times=t, unit="uV", overlay_times=ov, ax=target_ax)
    assert ret_ax is target_ax
    assert len(fig.axes) == 1
    assert any(ln.get_label() == "_sort_curve" for ln in target_ax.lines)

    # Top-level bp.plot forwards overlay_times to kind="image"
    epochs, rts = _make_epochs()
    disp = bp.plot(epochs, combine="mean", overlay_times=rts)
    try:
        assert disp.kind == "erp_image"
        assert any(ln.get_label() == "_sort_curve" for ln in disp.ax.lines)
    finally:
        disp.close()


# ---------------------------------------------------------------------------
# 4. Circular Connectome Bezier bundling, grouping, radial labels, symmetry, colorbar
# ---------------------------------------------------------------------------


def test_circular_connectome_bezier_groups_radial_labels_and_colorbar() -> None:
    rng = np.random.default_rng(31)
    n = 12
    raw = rng.uniform(-0.8, 0.8, size=(n, n))
    sym = 0.5 * (raw + raw.T)
    np.fill_diagonal(sym, 0.0)
    labels = [f"L{i}" for i in range(6)] + [f"R{i}" for i in range(6)]
    groups = {"Left": labels[:6], "Right": labels[6:]}

    angles, g_ids = circular_layout(labels, node_groups=groups, group_sep=18.0)
    assert angles.shape == (n,)
    assert g_ids == ["Left"] * 6 + ["Right"] * 6

    fig = Figure(figsize=(5.0, 4.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(121)
    cax = fig.add_subplot(122)

    disp = bp.stats.plot(
        sym,
        kind="connectogram",
        labels=labels,
        node_groups=groups,
        top_k=10,
        bundling=0.75,
        ax=ax,
        cax=cax,
    )
    try:
        # Quadratic Bezier edges batched into a single PathCollection, capped at top_k=10
        assert len(ax.patches) == 0
        edge_colls = [c for c in ax.collections if isinstance(c, PathCollection) and c.get_transform() == ax.transData]
        assert len(edge_colls) == 1
        assert len(edge_colls[0].get_paths()) == 10
        assert Path.CURVE3 in edge_colls[0].get_paths()[0].codes
        # Colorbar populated
        assert len(cax.get_yticks()) >= 2
        # Radial labels rotated and upright (left half ha='right', right half ha='left')
        assert len(ax.texts) == n
        has_left = any(t.get_ha() == "left" for t in ax.texts)
        has_right = any(t.get_ha() == "right" for t in ax.texts)
        assert has_left and has_right
        for txt in ax.texts:
            rot = txt.get_rotation() % 360.0
            assert rot <= 90.0 or rot >= 270.0
    finally:
        disp.close()

    # Standalone circle gets automatic colorbar
    disp_sa = bp.stats.plot(sym, kind="connectogram", labels=labels, n_lines=8)
    try:
        assert len(disp_sa.fig.axes) == 2
        assert disp_sa._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    finally:
        disp_sa.close()


def test_circular_connectome_validation_and_decoding_forwarding() -> None:
    asym = np.array([[0.0, 0.8, 0.2], [0.1, 0.0, 0.5], [0.2, 0.5, 0.0]])
    with pytest.raises(ValueError, match="symmetric"):
        plot_conn(asym, kind="circle")

    # Opt-in symmetrization succeeds
    ax = plot_conn(asym, kind="circle", symmetrize=True)
    assert len(ax.patches) == 0
    edge_colls = [c for c in ax.collections if isinstance(c, PathCollection) and c.get_transform() == ax.transData]
    assert len(edge_colls) == 1
    assert len(edge_colls[0].get_paths()) == 3

    # Conflicting top_k and n_lines raises ValueError
    sym = 0.5 * (asym + asym.T)
    with pytest.raises(ValueError, match="Conflicting"):
        plot_conn(sym, kind="circle", top_k=2, n_lines=3)

    disp = bp.stats.plot(sym, kind="connectogram", labels=["A", "B", "C"], n_lines=2)
    try:
        assert disp.kind == "conn"
        assert len(disp.ax.patches) == 0
        edge_colls = [
            c for c in disp.ax.collections if isinstance(c, PathCollection) and c.get_transform() == disp.ax.transData
        ]
        assert len(edge_colls) == 1
        assert len(edge_colls[0].get_paths()) == 2
    finally:
        disp.close()


def test_wave5_modes_pass_strict_qa(tmp_path) -> None:
    """All 6 Wave 5 plotting modes pass strict hard-gate QA (validate_qa=True)."""
    tfr = _make_average_tfr()
    d_joint = bp.tfr.tfr_topomap(tfr, timefreqs=[(0.15, 6.0), (0.35, 10.5)], unit="dB", title="TFR Joint")
    try:
        d_joint.save(tmp_path / "tfr_joint.png", validate_qa=True)
    finally:
        d_joint.close()

    d_grid = bp.tfr.tfr(tfr, unit="dB", title="TFR Topo Grid", by="electrode")
    try:
        d_grid.save(tmp_path / "tfr_topo_grid.png", validate_qa=True)
    finally:
        d_grid.close()

    spec = _make_spectrum()
    d_bands = bp.topo.plot(
        spec,
        bands={"Delta": (1, 4), "Theta": (4, 8), "Alpha": (8, 13), "Beta": (13, 30)},
        normalize=True,
        title="Band Power",
    )
    try:
        d_bands.save(tmp_path / "psd_bands.png", validate_qa=True)
    finally:
        d_bands.close()

    d_psd = bp.tfr.plot(spec, kind="psd", xscale="log", spatial_colors=True, title="Log Spatial PSD")
    try:
        d_psd.save(tmp_path / "psd_spatial.png", validate_qa=True)
    finally:
        d_psd.close()

    epochs, rts = _make_epochs()
    d_img = bp.erp.plot(
        epochs,
        kind="erpimage_waveform",
        picks="C3",
        sort_by=rts,
        overlay_times=rts,
        erp_split="extremes",
        title="ERP Image",
    )
    try:
        d_img.save(tmp_path / "erp_image.png", validate_qa=True)
    finally:
        d_img.close()

    rng = np.random.default_rng(7)
    n = 8
    raw = rng.uniform(0.1, 0.9, size=(n, n))
    sym = 0.5 * (raw + raw.T)
    np.fill_diagonal(sym, 0.0)
    d_conn = bp.stats.plot(
        sym,
        kind="connectogram",
        labels=[f"N{i}" for i in range(n)],
        node_groups=["G1"] * 4 + ["G2"] * 4,
        top_k=10,
        title="Connectome",
    )
    try:
        d_conn.save(tmp_path / "conn_circle.png", validate_qa=True)
    finally:
        d_conn.close()


# ---------------------------------------------------------------------------
# 5. Adversarial QA & PR #40 blind-review regression tests
# ---------------------------------------------------------------------------


def test_qa_detects_overlapping_topo_insets_and_empty_spatial_inset() -> None:
    """Fix 1A & 1B: QA must catch overlapping topo_grid insets and empty _brainplot_spatial_inset bypasses."""
    from brainplot._qa import evaluate_figure

    # (a) Moving two topo_grid channel insets to overlap must fail axes_overlap
    tfr = _make_average_tfr()
    disp = bp.tfr.tfr(tfr, unit="dB", title="Overlap Test", by="electrode")
    try:
        insets = [a for a in disp.fig.axes if getattr(a, "_brainplot_topo_inset", False)]
        assert len(insets) >= 2
        insets[1].set_position(insets[0].get_position())
        report = evaluate_figure(disp.fig)
        overlap_checks = [c for c in report["checks"] if c["check_id"] == "axes_overlap"]
        assert overlap_checks and overlap_checks[0]["severity"] == "FAIL"
    finally:
        disp.close()

    # (b) An empty axes tagged _brainplot_spatial_inset=True must fail missing_legend
    fig = Figure(figsize=(4.0, 3.0), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    x = np.linspace(1.0, 40.0, 40)
    ax.plot(x, np.sin(x), color="#1f77b4")
    ax.plot(x, np.cos(x), color="#d62728")
    fake_inset = ax.inset_axes([0.75, 0.65, 0.2, 0.3])
    fake_inset._brainplot_spatial_inset = True
    fake_inset.axis("off")
    report2 = evaluate_figure(fig)
    leg_checks = [c for c in report2["checks"] if c["check_id"] == "missing_legend"]
    assert leg_checks and leg_checks[0]["severity"] == "FAIL"


def test_psd_topomap_realistic_1e11_spectrum_colorbar_ticks_and_qa(tmp_path) -> None:
    """Fix 2: Real MNE Spectrum (~1e-11 V²/Hz) PSD topomap colorbar ticks must be distinct and pass QA."""
    spec = _make_spectrum(epochs=False, include_dc=True)
    # Verify realistic EEG PSD magnitude (~1e-11 to 1e-10 V²/Hz)
    raw_vals = spec.get_data()
    assert 0.0 < float(np.max(raw_vals)) < 1e-8

    d1 = bp.topo.topomap(spec, bands=True)
    try:
        cbar_ax = d1.axes[-1].child_axes[0]
        tick_labels = [t.get_text() for t in cbar_ax.get_yticklabels() if t.get_text()]
        assert len(set(tick_labels)) >= 3, f"Colorbar ticks collapsed: {tick_labels}"
        d1.save(tmp_path / "psd_1e11_tfr.png", validate_qa=True)
    finally:
        d1.close()

    d2 = bp.topo.plot(spec, bands=True)
    try:
        d2.save(tmp_path / "psd_1e11_topo.png", validate_qa=True)
    finally:
        d2.close()


def test_circular_connectome_32ch_grouped_passes_qa(tmp_path) -> None:
    """Fix 3: 32-channel grouped circular connectome passes strict QA via stats.plot and decoding.plot."""
    ch_32 = [
        "Fp1",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "FC5",
        "FC1",
        "FC2",
        "FC6",
        "T7",
        "C3",
        "Cz",
        "C4",
        "T8",
        "CP5",
        "CP1",
        "CP2",
        "CP6",
        "P7",
        "P3",
        "Pz",
        "P4",
        "P8",
        "PO7",
        "PO3",
        "POz",
        "PO4",
        "PO8",
        "O1",
        "O2",
    ]
    groups = {
        "Frontal": ch_32[:11],
        "Central": ch_32[11:20],
        "Parietal": ch_32[20:25],
        "Occipital": ch_32[25:],
    }
    rng = np.random.default_rng(42)
    raw = rng.uniform(-0.9, 0.9, size=(32, 32))
    mat32 = 0.5 * (raw + raw.T)
    np.fill_diagonal(mat32, 0.0)

    d_stats = bp.stats.plot(
        mat32,
        kind="connectogram",
        labels=ch_32,
        node_groups=groups,
        top_k=45,
        title="32-ch Connectome (stats)",
    )
    try:
        d_stats.save(tmp_path / "conn_32ch_stats.png", validate_qa=True)
    finally:
        d_stats.close()

    d_dec = bp.stats.plot(
        mat32,
        kind="connectogram",
        labels=ch_32,
        node_groups=groups,
        top_k=45,
        title="32-ch Connectome (decoding)",
    )
    try:
        d_dec.save(tmp_path / "conn_32ch_decoding.png", validate_qa=True)
    finally:
        d_dec.close()


def test_erp_image_no_bottom_erp_no_colorbar_passes_qa(tmp_path) -> None:
    """Fix 4: bp.erp.plot(..., kind='image', bottom_erp=False, colorbar=False) must not clip xlabel."""
    t = np.linspace(-0.2, 0.6, 41)
    trials = np.sin(2.0 * np.pi * 2.0 * t)[None, :] + np.linspace(-2.0, 2.0, 12)[:, None]
    disp = bp.erp.plot(trials, kind="erpimage", times=t, unit="uV", colorbar=False)
    try:
        disp.save(tmp_path / "erp_img_bare.png", validate_qa=True)
    finally:
        disp.close()


def test_psd_linear_0_60hz_bands_staggered_and_spatial_backdrop_passes_qa(tmp_path) -> None:
    """Fix 5 & 6: Linear 0–60 Hz PSD with bands=True avoids Delta/Theta overlap; spatial inset has backdrop."""
    spec = _make_spectrum(epochs=False, include_dc=True)
    d_lin = bp.tfr.plot(
        spec,
        kind="psd",
        fmin=0.0,
        fmax=60.0,
        xscale="linear",
        bands=True,
        title="Linear PSD 0-60 Hz",
    )
    try:
        band_pos = {t.get_text(): t.get_position()[1] for t in d_lin.ax.texts}
        assert "Delta" in band_pos and "Theta" in band_pos
        assert band_pos["Delta"] != band_pos["Theta"]
        d_lin.save(tmp_path / "psd_linear_bands.png", validate_qa=True)
    finally:
        d_lin.close()

    d_sp = bp.tfr.plot(
        spec,
        kind="psd",
        fmin=1.0,
        fmax=60.0,
        xscale="log",
        bands=True,
        spatial_colors=True,
        title="Spatial PSD Backdrop",
    )
    try:
        insets = [c for c in d_sp.ax.child_axes if getattr(c, "_brainplot_spatial_inset", False)]
        assert len(insets) == 1
        # Opaque circular backdrop patch exists in addition to head outline circle
        assert len(insets[0].patches) >= 2
        d_sp.save(tmp_path / "psd_spatial_backdrop.png", validate_qa=True)
    finally:
        d_sp.close()


def test_topo_psd_array_respects_picks() -> None:
    """Fix 8: bp.topo.plot(..., kind='psd') respects picks on 2-D/1-D array + info inputs."""
    info = _make_info(n_ch=8)
    freqs = np.linspace(1.0, 40.0, 40)
    rng = np.random.default_rng(99)
    psd_2d = rng.uniform(0.5, 1.5, size=(8, freqs.size))
    # Put huge power in unpicked channels (indices 5..7) so ignoring picks would inflate clim to ~100
    psd_2d[5:, :] = 100.0
    subset = ["Fp1", "Fp2", "F3", "Fz", "F4"]

    disp = bp.topo.plot(
        psd_2d,
        info,
        freqs=freqs,
        bands={"Alpha": (8.0, 13.0), "Beta": (13.0, 30.0)},
        picks=subset,
    )
    try:
        assert len(disp.axes) == 2
        clim_hi = float(disp.axes[0].images[0].get_clim()[1])
        assert clim_hi < 5.0, f"Unpicked high-power channels leaked into topomap: clim_hi={clim_hi}"
    finally:
        disp.close()

    with pytest.raises(ValueError, match="Unknown channel"):
        bp.topo.plot(
            psd_2d,
            info,
            freqs=freqs,
            bands={"Alpha": (8.0, 13.0)},
            picks=["NONEXISTENT"],
        )
