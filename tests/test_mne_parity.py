"""Automated parity tests between brainplot and MNE-Python.

1. Signature / naming parity against the installed MNE version (fails on
   undocumented divergences and fails on stale entries in EXCEPTIONS).
2. Numerical parity on real ERP CORE data (relative tolerance <= 1e-7).
3. Behavioral checks for topo.topomap MNE mask shape and tfr.psd(dB=True).
"""

from __future__ import annotations

import inspect

import matplotlib
import mne
import numpy as np
import pytest
from scipy import stats as sp_stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import brainplot as bp
from brainplot import compute as bp_compute
from brainplot._namespace import FIGURES

# ---------------------------------------------------------------------------
# 1. Mapping: brainplot figure -> MNE reference callable(s)
# ---------------------------------------------------------------------------

MNE_MAP: dict[str, tuple[object, ...]] = {
    "erp.waveform": (mne.viz.plot_compare_evokeds,),
    "erp.difference": (mne.viz.plot_compare_evokeds,),
    "erp.butterfly": (mne.Evoked.plot,),
    "erp.gfp": (mne.viz.plot_compare_evokeds,),
    "erp.erpimage": (mne.Epochs.plot_image,),
    "erp.waveform_topomap": (mne.viz.plot_compare_evokeds, mne.Evoked.plot_topomap),
    "erp.butterfly_topomap": (mne.Evoked.plot_joint,),
    "erp.erpimage_waveform": (mne.Epochs.plot_image,),
    "topo.topomap": (mne.viz.plot_topomap, mne.Evoked.plot_topomap),
    "tfr.tfr": (mne.time_frequency.AverageTFR.plot,),
    "tfr.psd": (mne.time_frequency.Spectrum.plot,),
    "tfr.tfr_topomap": (mne.time_frequency.AverageTFR.plot_joint,),
    "tfr.waveform_tfr": (mne.time_frequency.AverageTFR.plot,),
    "ica.topomap": (mne.preprocessing.ICA.plot_components,),
    "ica.topomap_erpimage_psd_variance": (mne.preprocessing.ICA.plot_properties,),
    "source.cortex": (mne.SourceEstimate.plot,),
    "stats.topomap": (mne.viz.plot_topomap,),
    "stats.raster_topomap": (mne.viz.plot_topomap,),
}

# Parameters whose name and meaning match MNE across mapped figures.
SHARED_PARAMS: frozenset[str] = frozenset(
    {
        "alpha",
        "average",
        "bands",
        "baseline",
        "ch_type",
        "cmap",
        "colorbar",
        "colors",
        "combine",
        "data",
        "fmax",
        "fmin",
        "inst",
        "invert_y",
        "linestyles",
        "mask",
        "mask_params",
        "mode",
        "ncols",
        "nrows",
        "overlay_times",
        "picks",
        "sensors",
        "sigma",
        "time_unit",
        "timefreqs",
        "times",
        "topomap_args",
        "vlim",
        "xscale",
        "xlim",
        "ylim",
    }
)

# Intentional divergences from MNE, one reason per entry.
EXCEPTIONS: dict[str, str] = {
    "ax": "Retained for consistency with matplotlib/seaborn (MNE uses axes).",
    "size_mm": "Physical print dimensions in millimetres for journal columns (MNE uses figsize in inches).",
    "windows": "Multi-window shading/averaging intervals in seconds (MNE uses scalar tmin/tmax).",
    "unit": "Single physical unit string such as 'uV' (MNE uses dict units).",
    "db": "PEP 8 lowercase spelling of MNE's dB.",
    "ch_names": "Channel name list matching MNE object attribute .ch_names (MNE plot_topomap uses names).",
    "ci": "Defaults to False (no implicit error band) and uses pointwise analytical t-interval (MNE uses bootstrap).",
    "style_mode": "House vs fidelity style/QA mode (no MNE equivalent).",
    # Shared concepts on array-capable or multi-input figures whose MNE counterpart lives on another method
    "baseline": "Horizontal reference line on curve figures or TFR baseline window.",
    "bands": "Frequency bands dict/flag on PSD and topomap figures.",
    "cmap": "Colormap override matching matplotlib/MNE 2D convention.",
    "combine": "Channel/epoch aggregation mode (requires explicit picks on multi-channel waveform).",
    "fmax": "Upper frequency bound for spectral figures.",
    "fmin": "Lower frequency bound for spectral figures.",
    "invert_y": "Invert voltage y-axis (negative up), matching plot_compare_evokeds.",
    "mask": "Boolean significance mask or MNE cluster result.",
    "picks": "Channel selector matching MNE convention.",
    "sensors": "Sensor marker toggle/spec matching MNE topomap convention.",
    "time_unit": "Display unit ('ms' default); all inputs remain in seconds.",
    "times": "Sample time axis for arrays or target map times in seconds for Evoked.",
    "vlim": "Symmetric or explicit colormap bounds (vmin, vmax).",
    # brainplot-specific layout / stats / styling / composition arguments
    "accessible": "Colorblind- and grayscale-safe house rendering switch.",
    "aperiodic": "Overlay 1/f aperiodic fit on PSD.",
    "average_ref": "Explicit average-reference check/switch.",
    "axes_facecolor": "House-style axes background override.",
    "band_label": "Caption/legend label for uncertainty band.",
    "by": "Switch single-figure facet layout (time, band, electrode).",
    "caption": "Attach automatic publication caption to Display.",
    "cax": "Explicit colorbar axes container.",
    "component": "Component label for single-window topomap.",
    "components": "Condition x component table definitions for topomap grids.",
    "cond_labels": "Explicit display labels for conditions.",
    "dash_redundancy": "Use distinct line dashes alongside colors for grayscale legibility.",
    "diameter_mm": "Physical scalp disc diameter in millimetres.",
    "difference": "Include difference panel/map alongside conditions.",
    "erp_split": "Trial split mode for erpimage_waveform.",
    "error": "Deprecated/legacy uncertainty map selector.",
    "evoked": "Evoked object input for combined waveform_tfr figure.",
    "facecolor": "House-style figure background override.",
    "factors": "Explicit factorial column mapping for tables.",
    "fit_range": "Frequency range for PSD aperiodic fit.",
    "fits": "Precomputed aperiodic fits.",
    "font_size": "Global house-style base font size override.",
    "force": "Override double-processing safety guard.",
    "freqs": "Frequency vector for array TFR input.",
    "gif": "Optional output path for animated topomap GIF.",
    "grid": "Toggle subtle gridlines via house style.",
    "group_label": "Display label for group factor.",
    "group_labels": "Display labels for groups.",
    "group_title": "Title above a group row of topomaps.",
    "highlight_channels": "Highlight named channels on topomap.",
    "hue": "Seaborn-style color grouping column for table input.",
    "ica": "Fitted MNE ICA object input.",
    "info": "MNE Info object supplying sensor positions for array input.",
    "label": "Label for single topomap panel.",
    "labels": "Display labels for curves, maps, or states.",
    "linewidth": "Global house-style linewidth override.",
    "map_placement": "Placement of inset/side topomaps.",
    "measure": "TFR measure selector ('power' or 'itc').",
    "method": "Uncertainty/animation method selector on topomap.",
    "min_peak_distance_s": "Minimum peak separation in seconds for auto peak selection.",
    "n_peaks": "Maximum number of peaks for butterfly_topomap.",
    "names": "Boolean flag to print channel names on topomap.",
    "overlay": "Factor overlay mode on waveform_topomap.",
    "palette": "Named house-style color palette.",
    "panel_label_case": "House-style case for panel letters ('upper' or 'lower').",
    "parts": "Per-part style dictionary for brainplot's parts system.",
    "ppt_theme": "Presentation theme override.",
    "ppt_transparent": "Transparent background for slide export.",
    "psd_fmax": "Upper frequency bound for ICA properties PSD panel.",
    "psd_fmin": "Lower frequency bound for ICA properties PSD panel.",
    "psd_values": "Optional precomputed PSD values for direct bp.tfr.psd(freqs, psd_values).",
    "quantity": "Colorbar quantity name when not a t/F statistic.",
    "roi_label": "Display ROI electrode names on waveform plot.",
    "row_label": "Row label for a single topomap row.",
    "save": "Save figure immediately after drawing.",
    "second": "Optional positional Info or scalar time on bp.topo.topomap.",
    "show_gfp": "Overlay GFP trace on butterfly plot.",
    "show_sort_curve": "Overlay sorting-variable curve on ERP image.",
    "sort_by": "Sort single trials by column/vector (avoids conflict with behavior order=).",
    "spatial_colors": "Color PSD curves by sensor location.",
    "spines": "Toggle axes spines via house style.",
    "split": "Facet table input into separate panels by factor.",
    "stat_data": "Channel x time statistic matrix input for raster_topomap.",
    "stat_test": "Inline waveform statistical test selector.",
    "style": "House-style preset or Style object.",
    "subfig": "Target matplotlib SubFigure container.",
    "text_color": "Global house-style text color override.",
    "tfr": "AverageTFR input for combined waveform_tfr figure.",
    "title": "Figure/axes title post-plot option.",
    "tone": "House-style color tone preset.",
    "topomap_sensors": "Style-level default sensor marker setting.",
    "uncertainty": "Per-channel SE/SD array for mean+uncertainty topomap pair.",
    "values": "Data/statistic values input.",
    "within": "Within-subject error correction factor.",
    "xlabel": "X-axis label post-plot option.",
    "ylabel": "Y-axis label post-plot option.",
}


def _public_params(bp_key: str) -> set[str]:
    domain, fig = bp_key.split(".")
    fn = getattr(getattr(bp, domain), fig)
    sig = inspect.signature(fn)
    from brainplot._parts import flat_names
    from brainplot._signature import entry

    fig_entry = entry(domain, fig)
    part_args = set(flat_names(fig_entry)) if fig_entry else set()
    return {name for name in sig.parameters if name not in ("self", "args", "kwargs", *part_args)}


def _mne_params(refs: tuple[object, ...]) -> set[str]:
    out: set[str] = set()
    for fn in refs:
        out.update(k for k in inspect.signature(fn).parameters if k not in ("self", "args", "kwargs"))
    return out


def test_parameter_names_and_exceptions_are_current():
    assert set(MNE_MAP) <= {f"{d}.{f}" for d, fs in FIGURES.items() for f in fs}
    unknown: list[str] = []
    seen_exc: set[str] = set()
    for bp_key, refs in MNE_MAP.items():
        bp_p = _public_params(bp_key)
        mne_p = _mne_params(refs)
        for name in sorted(bp_p):
            if name in EXCEPTIONS:
                seen_exc.add(name)
            elif name in SHARED_PARAMS and (name in mne_p or name in {"data", "alpha", "xlim", "ylim"}):
                continue
            else:
                unknown.append(f"{bp_key}: {name}")
    assert not unknown, "New/unclassified parameters on MNE-mapped figures:\n" + "\n".join(unknown)
    # Keep SHARED_PARAMS and EXCEPTIONS free of obsolete entries that no longer exist on any mapped figure.
    all_bp_params = set().union(*(_public_params(k) for k in MNE_MAP))
    stale_exc = sorted(k for k in EXCEPTIONS if k not in all_bp_params)
    assert not stale_exc, f"Stale entries in EXCEPTIONS (no longer on any MNE-mapped figure): {stale_exc}"


def test_tfr_psd_rejects_capital_dB_with_hint():
    trials, _ = bp.datasets.n170_trials()
    spec = trials.compute_psd(fmin=1.0, fmax=20.0, verbose=False)
    with pytest.raises(TypeError, match="db="):
        bp.tfr.psd(spec, picks="PO8", dB=True)


# ---------------------------------------------------------------------------
# 2. topo.topomap accepts MNE (n_channels, n_times) mask shape
# ---------------------------------------------------------------------------


def _marker_coords(ax) -> np.ndarray:
    """Return sorted (x, y) coordinates of masked-sensor markers drawn on ax."""
    pts = []
    for ln in ax.lines:
        if ln.get_marker() not in ("", "None", None):
            x, y = np.asarray(ln.get_xdata(), dtype=float), np.asarray(ln.get_ydata(), dtype=float)
            if x.size:
                pts.extend(zip(x.tolist(), y.tolist()))
    return np.asarray(sorted(pts), dtype=float) if pts else np.empty((0, 2))


def test_topo_topomap_accepts_mne_channel_by_time_mask():
    ev = bp.datasets.n170_average()["Face"].copy().pick("eeg")
    n_ch, n_t = ev.data.shape
    t_req = 0.17
    idx_near = int(np.argmin(np.abs(ev.times - t_req)))
    mask_2d = np.zeros((n_ch, n_t), dtype=bool)
    mask_2d[[ev.ch_names.index("PO7"), ev.ch_names.index("PO8")], idx_near] = True

    d_bp = bp.topo.topomap(ev, times=t_req, mask=mask_2d)
    pts_bp = _marker_coords(d_bp.ax)
    plt.close(d_bp.fig)

    fig_m, ax_m = plt.subplots()
    ev.plot_topomap(times=t_req, mask=mask_2d, axes=ax_m, show=False, colorbar=False)
    pts_mne = _marker_coords(ax_m)
    plt.close(fig_m)

    assert pts_bp.shape == (2, 2)
    assert pts_mne.shape == (2, 2)
    np.testing.assert_allclose(pts_bp, pts_mne, rtol=1e-5, atol=1e-5)


def test_topo_topomap_mne_mask_with_average_matches_mne_nearest_sample():
    """MNE slices mask at the nearest sample time_idx even when average= is passed."""
    ev = bp.datasets.n170_average()["Face"].copy().pick("eeg")
    n_ch, n_t = ev.data.shape
    t_req = 0.17
    idx_near = int(np.argmin(np.abs(ev.times - t_req)))
    mask_2d = np.zeros((n_ch, n_t), dtype=bool)
    # Mark only at idx_near+2 (inside average=0.05 window, NOT at idx_near)
    mask_2d[ev.ch_names.index("PO8"), idx_near + 2] = True
    # Mark PO7 at idx_near
    mask_2d[ev.ch_names.index("PO7"), idx_near] = True

    d_bp = bp.topo.topomap(ev, times=t_req, average=0.05, mask=mask_2d)
    pts_bp = _marker_coords(d_bp.ax)
    plt.close(d_bp.fig)

    fig_m, ax_m = plt.subplots()
    ev.plot_topomap(times=t_req, average=0.05, mask=mask_2d, axes=ax_m, show=False, colorbar=False)
    pts_mne = _marker_coords(ax_m)
    plt.close(fig_m)

    assert pts_bp.shape == (1, 2)
    assert pts_mne.shape == (1, 2)
    np.testing.assert_allclose(pts_bp, pts_mne, rtol=1e-5, atol=1e-5)


def test_topo_topomap_ambiguous_mask_shape_raises():
    """When n_maps == n_channels == n_times, (n_maps, n_channels) and (n_channels, n_times) are both valid."""
    names = ["Fp1", "Fp2", "Cz"]
    builtin = mne.channels.get_builtin_montages()
    montage = "colin27_1005" if "colin27_1005" in builtin else "standard_1005"
    info = mne.create_info(names, 50.0, "eeg").set_montage(montage)
    ev = mne.EvokedArray(np.zeros((3, 3)), info, tmin=0.0)
    mask = np.zeros((3, 3), dtype=bool)
    with pytest.raises(ValueError, match="ambiguous"):
        bp.topo.topomap(ev, times=list(ev.times), mask=mask)


# ---------------------------------------------------------------------------
# 3. Numerical parity on real ERP CORE data (rtol <= 1e-7)
# ---------------------------------------------------------------------------


def test_gfp_parity():
    face = bp.datasets.n170_average()["Face"].copy().pick("eeg")
    d_bp = bp.erp.gfp(face)
    y_bp = np.asarray(d_bp.ax.lines[0].get_ydata(), dtype=float)
    plt.close(d_bp.fig)

    fig_m, ax_m = plt.subplots()
    mne.viz.plot_compare_evokeds({"Face": face}, combine="gfp", axes=ax_m, show=False)
    y_mne = np.asarray([ln.get_ydata() for ln in ax_m.lines if len(ln.get_ydata()) == len(face.times)][0], dtype=float)
    plt.close(fig_m)

    np.testing.assert_allclose(y_bp, y_mne, rtol=1e-7, atol=1e-12)


def test_multi_subject_mean_and_ci_parity():
    table = bp.datasets.n170()
    faces = [ev.copy().pick(["PO7", "PO8"]) for ev in table[table.condition == "Face"].evoked]
    roi = ["PO7", "PO8"]

    d_bp = bp.erp.waveform({"Face": faces}, picks=roi, ci="ci95")
    y_bp = np.asarray(d_bp.ax.lines[0].get_ydata(), dtype=float)
    polys = [c for c in d_bp.ax.collections if hasattr(c, "get_paths") and c.get_paths()]
    verts = polys[0].get_paths()[0].vertices
    xs, ys = verts[:, 0], verts[:, 1]
    ux = np.unique(np.round(xs, 12))
    bp_hw = np.array([(ys[np.isclose(xs, x)].max() - ys[np.isclose(xs, x)].min()) / 2.0 for x in ux])
    plt.close(d_bp.fig)

    fig_m, ax_m = plt.subplots()
    mne.viz.plot_compare_evokeds({"Face": faces}, picks=roi, combine="mean", ci=0.95, axes=ax_m, show=False)
    y_mne = np.asarray(
        [ln.get_ydata() for ln in ax_m.lines if len(ln.get_ydata()) == len(faces[0].times)][0], dtype=float
    )
    plt.close(fig_m)

    np.testing.assert_allclose(y_bp, y_mne, rtol=1e-7, atol=1e-12)

    # CI compared only to analytical pointwise t-interval (not MNE bootstrap).
    arr = np.stack([ev.get_data(picks=roi).mean(axis=0) * 1e6 for ev in faces], axis=0)
    se = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
    hw_t = sp_stats.t.ppf(0.975, df=arr.shape[0] - 1) * se
    np.testing.assert_allclose(bp_hw, hw_t, rtol=1e-7, atol=1e-12)


def test_plot_joint_peaks_parity():
    face = bp.datasets.n170_average()["Face"].copy().pick("eeg")
    d_bp = bp.erp.butterfly_topomap(face, times="peaks")
    bp_peaks = sorted(
        float(ax.get_title().strip().split()[0]) * (1000.0 if ax.get_title().strip().endswith(" s") else 1.0)
        for ax in d_bp.fig.axes
        if ax.get_title().strip().endswith((" s", " ms"))
    )
    plt.close(d_bp.fig)

    fig_m = face.plot_joint(times="peaks", show=False)
    mne_peaks = sorted(
        float(ax.get_title().strip().split()[0]) * (1000.0 if ax.get_title().strip().endswith(" s") else 1.0)
        for ax in fig_m.axes
        if ax.get_title().strip().endswith((" s", " ms"))
    )
    plt.close(fig_m)

    assert bp_peaks == mne_peaks


def test_topomap_grid_parity():
    face = bp.datasets.n170_average()["Face"].copy().pick("eeg")
    t_req = 0.17
    idx_near = int(np.argmin(np.abs(face.times - t_req)))
    d_bp = bp.topo.topomap(face, times=t_req)
    arr_bp = np.asarray(d_bp.ax.images[0].get_array(), dtype=float)
    plt.close(d_bp.fig)

    fig_m, ax_m = plt.subplots()
    mne.viz.plot_topomap(face.get_data()[:, idx_near] * 1e6, face.info, axes=ax_m, res=arr_bp.shape[0], show=False)
    arr_m = np.asarray(ax_m.images[0].get_array(), dtype=float)
    plt.close(fig_m)

    assert arr_bp.shape == arr_m.shape
    mask = np.isfinite(arr_bp) & np.isfinite(arr_m)
    np.testing.assert_allclose(arr_bp[mask], arr_m[mask], rtol=1e-7, atol=1e-12)


def test_tfr_baseline_parity():
    trials, _ = bp.datasets.n170_trials()
    sub = trials.copy().pick(["PO8"])
    freqs = np.linspace(6.0, 20.0, 8)
    power = (
        sub.compute_tfr("morlet", freqs=freqs, n_cycles=freqs / 3.0, return_itc=False, average=True, verbose=False)
        if hasattr(sub, "compute_tfr")
        else mne.time_frequency.tfr_morlet(
            sub, freqs=freqs, n_cycles=freqs / 3.0, return_itc=False, average=True, verbose=False
        )
    )
    baseline = (-0.2, 0.0)
    for mode in ("mean", "ratio", "logratio", "percent", "zscore"):
        p_mne = power.copy().apply_baseline(baseline=baseline, mode=mode, verbose=False).data[0]
        p_bp = bp_compute.apply_tfr_baseline(power.data[0].copy(), times=power.times, baseline=baseline, mode=mode)
        np.testing.assert_allclose(p_bp, p_mne, rtol=1e-7, atol=1e-12)


def test_tfr_baseline_zlogratio_and_mode_kw():
    trials, _ = bp.datasets.n170_trials()
    sub = trials.copy().pick(["PO8"])
    freqs = np.linspace(6.0, 20.0, 8)
    power = (
        sub.compute_tfr("morlet", freqs=freqs, n_cycles=freqs / 3.0, return_itc=False, average=True, verbose=False)
        if hasattr(sub, "compute_tfr")
        else mne.time_frequency.tfr_morlet(
            sub, freqs=freqs, n_cycles=freqs / 3.0, return_itc=False, average=True, verbose=False
        )
    )
    p_mne = power.copy().apply_baseline(baseline=(-0.2, 0.0), mode="zlogratio", verbose=False).data[0]
    p_bp = bp_compute.apply_tfr_baseline(
        power.data[0].copy(), times=power.times, baseline=(-0.2, 0.0), mode="zlogratio"
    )
    np.testing.assert_allclose(p_bp, p_mne, rtol=1e-7, atol=1e-12)

    d = bp.tfr.tfr(power, picks="PO8", baseline=(-0.2, 0.0), mode="logratio")
    plt.close(d.fig)


def test_psd_linear_parity():
    trials, _ = bp.datasets.n170_trials()
    spec = trials.compute_psd(fmin=1.0, fmax=40.0, verbose=False)
    d_bp = bp.tfr.psd(spec, picks="PO8", db=False, fmin=1.0, fmax=40.0)
    y_bp = np.asarray(d_bp.ax.lines[0].get_ydata(), dtype=float)
    plt.close(d_bp.fig)

    fig_m = spec.plot(picks="PO8", average=True, dB=False, amplitude=False, show=False)
    y_mne = np.asarray(
        [ln.get_ydata() for ln in fig_m.axes[0].lines if len(ln.get_ydata()) == len(y_bp)][0], dtype=float
    )
    plt.close(fig_m)

    np.testing.assert_allclose(y_bp, y_mne, rtol=1e-7, atol=1e-12)


def test_psd_db_matches_mne_uV2_reference():
    trials, _ = bp.datasets.n170_trials()
    spec = trials.compute_psd(fmin=1.0, fmax=40.0, verbose=False)
    d_bp = bp.tfr.psd(spec, picks="PO8", db=True, fmin=1.0, fmax=40.0)
    y_bp = np.asarray(d_bp.ax.lines[0].get_ydata(), dtype=float)
    plt.close(d_bp.fig)

    fig_m = spec.plot(picks="PO8", average=True, dB=True, show=False)
    y_mne = np.asarray(
        [ln.get_ydata() for ln in fig_m.axes[0].lines if len(ln.get_ydata()) == len(y_bp)][0], dtype=float
    )
    plt.close(fig_m)

    np.testing.assert_allclose(y_bp, y_mne, rtol=1e-7, atol=1e-12)
