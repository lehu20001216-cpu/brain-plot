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
        "hemi",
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
        "size",
        "subject",
        "subjects_dir",
        "surface",
        "time_unit",
        "timefreqs",
        "times",
        "topomap_args",
        "views",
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
    "mask_window": "Time windows shaded in a waveform, in seconds; none by default.",
    "mask_title": "Names of the shaded windows.",
    "unit": "Single physical unit string such as 'uV' (MNE uses dict units).",
    "db": "PEP 8 lowercase spelling of MNE's dB.",
    "ch_names": "Channel name list matching MNE object attribute .ch_names (MNE plot_topomap uses names).",
    "ci": "Defaults to False (no implicit error band) and uses pointwise analytical t-interval (MNE uses bootstrap).",
    "colors": "One colour per condition on every figure that shows conditions (MNE: plot_compare_evokeds only).",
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
    "aperiodic": "Overlay 1/f aperiodic fit on PSD.",
    "average_ref": "Explicit average-reference check/switch.",
    "band_label": "Caption/legend label for uncertainty band.",
    "by": "Switch single-figure facet layout (time, band, electrode).",
    "caption": "Attach automatic publication caption to Display.",
    "cax": "Explicit colorbar axes container.",
    "cluster_ids": "Integer cluster id map for FieldTrip-style cluster p-value lookup.",
    "colorbar_label": "Text label for the horizontal colorbar on 3-D cortex maps.",
    "component": "Component label for single-window topomap.",
    "components": "Condition x component table definitions for topomap grids.",
    "cond_labels": "Explicit display labels for conditions.",
    "conditions": "Optional condition traces drawn under cluster topomaps when show_waveform=True.",
    "dash_redundancy": "Use distinct line dashes alongside colors for grayscale legibility.",
    "diameter_mm": "Physical scalp disc diameter in millimetres.",
    "difference": "Include difference panel/map alongside conditions.",
    "erp_split": "Trial split mode for erpimage_waveform.",
    "error": "Deprecated/legacy uncertainty map selector.",
    "evoked": "Evoked object input for combined waveform_tfr figure.",
    "factors": "Explicit factorial column mapping for tables.",
    "fit_range": "Frequency range for PSD aperiodic fit.",
    "fits": "Precomputed aperiodic fits.",
    "force": "Override double-processing safety guard.",
    "freqs": "Frequency vector for array TFR input.",
    "gif": "Optional output path for animated topomap GIF.",
    "group_label": "Display label for group factor.",
    "group_labels": "Display labels for groups.",
    "group_title": "Title above a group row of topomaps.",
    "highlight_channels": "Highlight named channels on topomap.",
    "hue": "Seaborn-style color grouping column for table input.",
    "ica": "Fitted MNE ICA object input.",
    "info": "MNE Info object supplying sensor positions for array input.",
    "label": "Label for single topomap panel.",
    "labels": "Display labels for curves, maps, or states.",
    "map_placement": "Placement of inset/side topomaps.",
    "max_pct": "Upper percentile for cortex color scale (fmax).",
    "measure": "TFR measure selector ('power' or 'itc').",
    "method": "Uncertainty/animation method selector on topomap.",
    "min_peak_distance_ms": "Minimum peak separation in milliseconds for auto peak selection.",
    "n_maps": "Number of evenly spaced/split topomap windows on stats.topomap.",
    "n_peaks": "Maximum number of peaks for butterfly_topomap.",
    "names": "Boolean flag to print channel names on topomap.",
    "negclusters": "FieldTrip-style negative cluster summaries carrying 'prob'.",
    "overlay": "Factor overlay mode on waveform_topomap.",
    "parts": "Per-part style dictionary for brainplot's parts system.",
    "posclusters": "FieldTrip-style positive cluster summaries carrying 'prob'.",
    "prob": "Per-cell p-value array for cluster topomap window labels.",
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
    "show_waveform": "Draw cluster-averaged waveform beneath stats.topomap row.",
    "signed": "Color both positive and negative cortical values symmetrically.",
    "sort_by": "Sort single trials by column/vector (avoids conflict with behavior order=).",
    "spatial_colors": "Color PSD curves by sensor location.",
    "order": "Order of conditions or factor levels; MNE follows the order of the dict.",
    "split": "Facet table input into separate panels by factor.",
    "stat_data": "Channel x time statistic matrix input for raster_topomap.",
    "stat_method": "Multiple-comparison method for 3-D subject arrays in stats.topomap.",
    "stat_test": "Inline waveform statistical test selector.",
    "statistic": "Statistic label ('t' or 'F') on stats.topomap.",
    "style": "House-style preset or Style object.",
    "style_kwargs": "Additional global style and flat part overrides (validated at runtime).",
    "subfig": "Target matplotlib SubFigure container.",
    "tfr": "AverageTFR input for combined waveform_tfr figure.",
    "threshold_pct": "Lower percentile threshold for cortex maps (fmin).",
    "time": "Single time point in seconds on source.cortex.",
    "title": "Figure/axes title post-plot option.",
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


def _centred(evoked):
    """The same average for MNE with the head centre brainplot uses: MNE's default lies behind Cz on a real head."""
    from brainplot._slide_helpers import centred, common_sphere

    info, sphere = centred(evoked.info, common_sphere(evoked.info))
    return mne.EvokedArray(evoked.data, info, tmin=evoked.times[0], baseline=evoked.baseline), sphere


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
    same, sphere = _centred(ev)
    same.plot_topomap(times=t_req, mask=mask_2d, sphere=sphere, axes=ax_m, show=False, colorbar=False)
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
    same, sphere = _centred(ev)
    same.plot_topomap(times=t_req, average=0.05, mask=mask_2d, sphere=sphere, axes=ax_m, show=False, colorbar=False)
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


def test_the_head_centre_is_mnes_own_sphere_and_leaves_the_data_alone():
    from brainplot._slide_helpers import centred, common_sphere
    from mne.channels.layout import _find_topomap_coords

    info = bp.datasets.n170_average()["Face"].copy().pick("eeg").info
    before = np.array([ch["loc"][:3] for ch in info["chs"]])
    sphere = np.array(common_sphere(info))
    assert sphere[1] > 0.01  # this file has positions from a real head
    moved, about_zero = centred(info, sphere)
    picks = np.arange(len(info["ch_names"]))
    mne_xy = _find_topomap_coords(info, picks, sphere=sphere) - sphere[:2]
    np.testing.assert_allclose(_find_topomap_coords(moved, picks, sphere=np.array(about_zero)), mne_xy, atol=1e-12)
    np.testing.assert_array_equal(before, [ch["loc"][:3] for ch in info["chs"]])


def test_topomap_grid_parity():
    face = bp.datasets.n170_average()["Face"].copy().pick("eeg")
    t_req = 0.17
    idx_near = int(np.argmin(np.abs(face.times - t_req)))
    d_bp = bp.topo.topomap(face, times=t_req)
    arr_bp = np.asarray(d_bp.ax.images[0].get_array(), dtype=float)
    plt.close(d_bp.fig)

    fig_m, ax_m = plt.subplots()
    same, sphere = _centred(face)
    values = face.get_data()[:, idx_near] * 1e6
    mne.viz.plot_topomap(values, same.info, sphere=sphere, axes=ax_m, res=arr_bp.shape[0], show=False)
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

    d_wt = bp.tfr.waveform_tfr(sub.average(), power, picks="PO8", baseline=(-0.2, 0.0), mode="zlogratio")
    cb_wt = [ax for ax in d_wt.fig.axes if hasattr(ax, "_colorbar")][0]
    assert cb_wt.get_ylabel() == "z"
    plt.close(d_wt.fig)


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


def _measurement_table(rates):
    import pandas as pd

    rows = []
    for i, rate in enumerate(rates):
        info = mne.create_info(["Cz", "Pz", "Eye"], rate, ["eeg", "eeg", "eog"])
        data = np.arange(3 * rate).reshape(3, rate) ** 2 * 1e-12
        rows.append((f"S{i}", mne.EvokedArray(data, info, tmin=-0.2), "A", i))
    return pd.DataFrame(rows, columns=["subject", "evoked", "condition", "age"]).iloc[::-1]


@pytest.mark.parametrize("rate", [250, 256, 500, 1000])
@pytest.mark.parametrize("offsets", [(28, 38), (28.2, 38.7), (28.1, 28.2), (28.5, 39.5)])
def test_measurement_crop(rate, offsets):
    table = _measurement_table([rate])
    ev = table.evoked.iloc[0]
    window = (offsets[0] / rate, offsets[1] / rate)
    expected = ev.copy().crop(*window).data.mean(axis=1) * 1e6
    for data in (ev, ev.data):
        actual = bp_compute.extract_window_amplitude(data, ev.times, window)
        np.testing.assert_allclose(actual * 1e6, expected, rtol=0, atol=1e-10)
    result = bp.amplitude(table, window, ["Cz", "Pz"])
    assert result.amplitude.iloc[0] == pytest.approx(expected[:2].mean(), abs=1e-10)


def test_amplitude_mixed_rates_and_difference():
    import pandas as pd

    table = _measurement_table([250, 256, 500, 1000])
    original = table.copy()
    copies = [ev.copy() for ev in table.evoked]
    result = bp.amplitude(table, (0.11, 0.15), "Cz")
    expected = [ev.copy().crop(0.11, 0.15).data[0].mean() * 1e6 for ev in copies]
    np.testing.assert_allclose(result.amplitude, expected, rtol=0, atol=1e-10)
    assert list(result) == ["subject", "amplitude", "condition", "age"]
    pd.testing.assert_frame_equal(result.drop(columns="amplitude"), table.drop(columns="evoked"))
    pd.testing.assert_frame_equal(table, original)
    for ev, copy in zip(table.evoked, copies):
        np.testing.assert_array_equal(ev.data, copy.data)
        np.testing.assert_array_equal(ev.times, copy.times)
        assert ev.ch_names == copy.ch_names
    gap = bp.difference(pd.concat([table, table.assign(condition="B")]), condition=("A", "B"))
    assert (bp.amplitude(gap, (0.11, 0.15), ["Cz"]).amplitude == 0).all()


def test_amplitude_checks():
    import pandas as pd

    t = _measurement_table([256])
    w = (0.11, 0.15)
    for data, picks, msg in [
        (pd.concat([t, t]), "Cz", "condition"),
        (t.assign(amplitude=1), "Cz", "amplitude"),
        (t, "Eye", "EEG"),
        (t, "missing", "missing"),
    ]:
        with pytest.raises(ValueError, match=msg):
            bp.amplitude(data, w, picks)
    with pytest.raises(ValueError, match="-0.19"):
        bp.amplitude(t, (3, 4), "Cz")
    ev = t.evoked.iloc[0]
    ev.info["bads"] = ["Pz"]
    with pytest.raises(ValueError, match="S0.*Pz"):
        bp.amplitude(t, w, "Pz")
    ev.data[0, :] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bp.amplitude(t, w, "Cz")


def test_irregular_measurement_and_point():
    t = np.array([0, 0.1, 0.3, 0.31])
    assert bp_compute.extract_window_amplitude(t, t, (0.08, 0.29)) == 0.1
    assert bp_compute.extract_window_amplitude(t, t, (0.27, 0.27)) == 0.3


def test_plot_measurements_agree(monkeypatch):
    from brainplot._render import presets, topomap

    table = bp.datasets.n170().query("condition == 'Face'").iloc[:3]
    ev = table.evoked.iloc[0]
    window = (0.11, 0.15)
    ch = ev.ch_names.index("PO8")
    expected = ev.copy().crop(*window).data[ch].mean() * 1e6
    maps, bars = [], []
    original_maps = topomap._maps
    original_bars = presets._compute_combo_bar_data

    def capture_maps(*args, **kwargs):
        result = original_maps(*args, **kwargs)
        maps.append(result[0][0, ch])
        return result

    def capture_bars(*args, **kwargs):
        result = original_bars(*args, **kwargs)
        bars.extend(row["amplitude"] for row in result[1][0])
        return result

    monkeypatch.setattr(topomap, "_maps", capture_maps)
    monkeypatch.setattr(presets, "_compute_combo_bar_data", capture_bars)
    bp.topo.topomap(ev, times=0.13, average=0.04).close()
    bp.stats.topomap(ev.data * 1e6, times=ev.times, info=ev.info, windows=[window]).close()
    bp.erp.waveform_topomap_bar(table, picks="PO8", windows=window).close()
    assert len(maps) >= 2
    measured = bp.amplitude(table, window, "PO8").amplitude
    np.testing.assert_allclose(bars, measured, atol=1e-10, rtol=0)
    value = bp_compute.extract_window_amplitude(ev, None, window)[ch] * 1e6
    np.testing.assert_allclose([*maps[:2], bars[0], value], expected, atol=1e-10, rtol=0)


def test_mne_numerical_cores(monkeypatch):
    from unittest.mock import Mock
    from brainplot._inputs import mean_evoked

    calls = []
    for module, name in [
        (mne.stats, "fdr_correction"),
        (mne.stats, "bonferroni_correction"),
        (mne, "set_eeg_reference"),
        (mne, "combine_evoked"),
        (mne, "grand_average"),
    ]:
        spy = Mock(wraps=getattr(module, name))
        monkeypatch.setattr(module, name, spy)
        calls.append(spy)
    a, b = _measurement_table([256, 256]).evoked
    a.nave, b.nave = 6, 12
    np.testing.assert_allclose(bp_compute._benjamini_hochberg(np.array([0.01, np.nan, 0.5])), [0.02, 1, 0.5])
    bp_compute.compute_paired_or_onesample_stats(np.arange(24).reshape(3, 2, 4), method="bonferroni")
    ref = bp_compute.ensure_average_ref(a)
    np.testing.assert_allclose(ref.data[:2].mean(0), 0, atol=1e-20)
    diff = bp_compute.compute_difference_wave(a, b)
    assert diff.nave == 4
    assert calls[3].called
    avg = mean_evoked([a, b], "test")
    assert avg.nave == 2 and avg.comment == "test"
    assert all(spy.called for spy in calls)


def test_difference_keeps_custom_grid_tolerance():
    a, b = _measurement_table([256, 256]).evoked
    b.shift_time(0.001)
    diff = bp_compute.compute_difference_wave(a, b, atol=0.002)
    np.testing.assert_array_equal(diff.times, a.times)
    np.testing.assert_array_equal(diff.data, a.data - b.data)
    assert diff.nave == 0.5


def test_measurement_bins_and_baseline():
    from brainplot._render.cluster_layouts import _make_bin_masks

    ev = _measurement_table([256]).evoked.iloc[0]
    t = ev.times
    masks = [mask for mask, _ in _make_bin_masks(t, None)]
    np.testing.assert_array_equal(np.sum(masks, axis=0), np.ones_like(t))
    window = (0.11, 0.15)
    exact = (t >= window[0]) & (t <= window[1])
    baseline = bp_compute.apply_erp_baseline(ev.data, t, baseline=window)
    np.testing.assert_allclose(baseline, ev.data - ev.data[:, exact].mean(1, keepdims=True))
    [(manual, _)] = _make_bin_masks(t, [window])
    np.testing.assert_array_equal(t[manual], ev.copy().crop(*window).times)


def test_amplitude_repeated_subject_numbers_in_different_groups():
    import pandas as pd

    t = _measurement_table([256])
    groups = pd.concat([t.assign(group="A"), t.assign(group="B")])
    with pytest.warns(UserWarning, match="different people"):
        out = bp.amplitude(groups, (0.11, 0.15), "Cz")
    pd.testing.assert_frame_equal(out.drop(columns="amplitude"), groups.drop(columns="evoked"))
    assert out.amplitude.nunique() == 1


def _flat_evoked(names, n=50, sfreq=100.0, value=1.0):
    info = mne.create_info(list(names), sfreq, "eeg")
    return mne.EvokedArray(np.full((len(names), n), value * 1e-6), info, tmin=-0.1, comment="Face", verbose="error")


def _two_people(first, second):
    import pandas as pd

    return pd.DataFrame({"subject": ["01", "02"], "condition": "Face", "evoked": [first, second]})


@pytest.mark.parametrize("picks", ["eeg", [0, -1], ["eeg"]])
def test_amplitude_wants_the_same_electrodes_of_everybody(picks):
    table = _two_people(_flat_evoked(["Cz", "Pz", "Oz"]), _flat_evoked(["Cz", "Pz"]))
    with pytest.raises(ValueError, match="02 lacks Oz"):
        bp.amplitude(table, (0.0, 0.1), picks)
    assert list(bp.amplitude(table, (0.0, 0.1), ["Pz", "Cz"]).amplitude) == pytest.approx([1.0, 1.0])
    other_order = _two_people(_flat_evoked(["Cz", "Pz"]), _flat_evoked(["Pz", "Cz"]))
    assert len(bp.amplitude(other_order, (0.0, 0.1), "eeg")) == 2


def test_amplitude_refuses_a_window_past_the_recording():
    table = _two_people(_flat_evoked(["Cz"]), _flat_evoked(["Cz"], n=26))  # 02 ends at 0.15 s
    with pytest.raises(ValueError, match=r"02: .*-0\.1 to 0\.15 s"):
        bp.amplitude(table, (0.10, 0.30), "Cz")
    with pytest.raises(ValueError, match=r"01: .*-0\.1 to 0\.39 s"):
        bp.amplitude(table, (-0.2, 0.1), "Cz")
    assert len(bp.amplitude(table, (-0.1, 0.15), "Cz")) == 2


@pytest.mark.parametrize("sfreq", [250.0, 256.0, 500.0, 1000.0])
def test_amplitude_takes_an_end_less_than_a_sample_past_the_last_one(sfreq):
    ev = _flat_evoked(["Cz"], n=int(0.9 * sfreq), sfreq=sfreq)
    ev.data[0] = np.arange(ev.times.size) * 1e-6
    end = ev.times[-1] + 0.8 / sfreq
    got = bp.amplitude(_two_people(ev, ev), (0.3, end), "Cz").amplitude[0]
    assert got == pytest.approx(ev.copy().crop(0.3, ev.times[-1]).data.mean() * 1e6)
    with pytest.raises(ValueError, match="01: "):
        bp.amplitude(_two_people(ev, ev), (0.3, ev.times[-1] + 1 / sfreq), "Cz")
