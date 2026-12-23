"""First-use API usability tests from the perspective of an MNE-Python user.

Uses only ERP CORE datasets shipped in ``bp.datasets`` plus small synthetic arrays
for non-ERP figure families.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from PIL import Image
import pytest

import brainplot as bp
from brainplot._aliases import DEPRECATED_ALIASES

SIG_PARAM = "mask"
RASTER_SIG_PARAM = "mask"

ROI = ["PO7", "PO8"]
N170_WINDOW = (0.13, 0.20)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def n170_avg():
    mne.set_log_level("ERROR")
    return bp.datasets.n170_average()


@pytest.fixture(scope="module")
def n170_table():
    mne.set_log_level("ERROR")
    return bp.datasets.n170()


@pytest.fixture(scope="module")
def cluster_1d(n170_table, n170_avg):
    x_face = np.stack([e.get_data(picks=ROI).mean(axis=0) for e in n170_table[n170_table.condition == "Face"].evoked])
    x_car = np.stack([e.get_data(picks=ROI).mean(axis=0) for e in n170_table[n170_table.condition == "Car"].evoked])
    diff_uv = (x_face - x_car) * 1e6
    t_idx, clu_idx, p_idx, h0_idx = mne.stats.permutation_cluster_1samp_test(
        diff_uv, n_permutations=200, seed=1, out_type="indices", verbose=False
    )
    t_m, clu_m, p_m, h0_m = mne.stats.permutation_cluster_1samp_test(
        diff_uv, n_permutations=200, seed=1, out_type="mask", verbose=False
    )
    return {
        "times": n170_avg["Face"].times,
        "indices": (t_idx, clu_idx, p_idx, h0_idx),
        "mask": (t_m, clu_m, p_m, h0_m),
    }


@pytest.fixture(scope="module")
def cluster_2d(n170_table, n170_avg):
    face = n170_avg["Face"]
    x_face = np.stack([e.data.T for e in n170_table[n170_table.condition == "Face"].evoked])
    x_car = np.stack([e.data.T for e in n170_table[n170_table.condition == "Car"].evoked])
    adj, _ = mne.channels.find_ch_adjacency(face.info, "eeg")
    res = mne.stats.spatio_temporal_cluster_1samp_test(
        x_face - x_car, n_permutations=50, adjacency=adj, seed=1, verbose=False
    )
    return {"info": face.info, "times": face.times, "result": res}


def _curves(ax, n_times: int) -> list[np.ndarray]:
    return [np.asarray(ln.get_ydata(), dtype=float) for ln in ax.lines if len(ln.get_xdata()) == n_times]


def _rgba(disp: bp.Display) -> np.ndarray:
    disp.fig.set_dpi(100)
    disp.fig.canvas.draw()
    return np.asarray(disp.fig.canvas.buffer_rgba())[..., :3].copy()


# ============================================================================
# 1. Core first-use workflows
# ============================================================================


def test_task_a_two_condition_waveform_values_and_options(n170_avg):
    face, car = n170_avg["Face"], n170_avg["Car"]
    two = {"Face": face, "Car": car}
    d = bp.erp.waveform(
        two,
        picks=ROI,
        colors={"Face": "#111111", "Car": "#CC3311"},
        invert_y=True,
        xlim=(0.0, 0.4),
        windows=[(*N170_WINDOW, "N170")],
    )
    ys = _curves(d.ax, len(face.times))
    assert len(ys) == 2
    assert np.allclose(ys[0], face.get_data(picks=ROI).mean(axis=0) * 1e6, atol=1e-4)
    assert np.allclose(ys[1], car.get_data(picks=ROI).mean(axis=0) * 1e6, atol=1e-4)
    assert d.ax.yaxis_inverted()
    assert d.ax.get_xlim() == pytest.approx((0.0, 0.4))
    with pytest.raises(ValueError, match="seconds"):
        bp.erp.waveform(two, picks=ROI, windows=[(130, 200)])


def test_task_a_speeds_trials_and_grouped_table(n170_table):
    speeds = bp.datasets.n170_speeds()
    d_sp = bp.erp.waveform(speeds, picks=ROI)
    assert len(_curves(d_sp.ax, len(next(iter(speeds.values())).times))) == len(speeds)

    trials, rt = bp.datasets.n170_trials()
    d_tr = bp.erp.waveform(trials, picks="PO8", combine="mean")
    assert len(_curves(d_tr.ax, len(trials.times))) == 1
    d_img = bp.erp.erpimage_waveform(trials, picks="PO8", sort_by=rt)
    assert d_img.fig is not None

    d_tbl = bp.erp.waveform(
        n170_table,
        picks=ROI,
        hue="condition",
        split="sex",
        condition=["Face", "Car"],
        ci=0.95,
        within="condition",
    )
    assert "within subjects" in d_tbl.caption()


def test_task_b_difference_via_bp_difference_and_waveform(n170_avg, n170_table):
    diff_ev = mne.combine_evoked([n170_avg["Face"], n170_avg["Car"]], [1, -1])
    d_ev = bp.erp.waveform(diff_ev, picks=ROI, windows=[(*N170_WINDOW, "N170")])
    ys = _curves(d_ev.ax, len(diff_ev.times))
    assert np.allclose(ys[0], diff_ev.get_data(picks=ROI).mean(axis=0) * 1e6, atol=1e-4)

    gap = bp.difference(n170_table, condition=("Face", "Car"))
    d_gap = bp.erp.waveform(gap, picks=ROI, hue="sex", ci=0.95, windows=[(*N170_WINDOW, "N170")])
    assert "n =" in d_gap.caption()


def test_task_c_topomap_working_forms(n170_avg):
    face, car = n170_avg["Face"], n170_avg["Car"]
    two = {"Face": face, "Car": car}
    d1 = bp.topo.topomap(face, times=0.17, average=0.05, vlim=(-5, 5), sensors=False)
    d2 = bp.topo.topomap(face, times=[0.10, 0.17, 0.25])
    d3 = bp.topo.topomap(two, windows=N170_WINDOW)
    d4 = bp.topo.topomap(face.data[:, 95], face.info, unit="V")
    assert all(isinstance(d, bp.Display) for d in (d1, d2, d3, d4))
    assert len(d2.fig.axes) >= 3


def test_task_d_cluster_results_manual_conversion_works(n170_avg, cluster_1d, cluster_2d):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    tt = cluster_1d["times"]
    _, clu_m, p_m, _ = cluster_1d["mask"]
    intervals = [(float(tt[c[0]][0]), float(tt[c[0]][-1])) for c, p in zip(clu_m, p_m) if p < 0.05]
    assert intervals
    d_int = bp.erp.waveform(two, picks=ROI, **{SIG_PARAM: intervals})
    bool_1d = np.zeros(len(tt), dtype=bool)
    for c, p in zip(clu_m, p_m):
        if p < 0.05:
            bool_1d[c[0]] = True
    d_bool = bp.erp.waveform(two, picks=ROI, **{SIG_PARAM: bool_1d})
    assert isinstance(d_int, bp.Display) and isinstance(d_bool, bp.Display)

    t_obs, clu_3, p_3, _ = cluster_2d["result"]
    sig_2d = np.zeros(t_obs.shape, dtype=bool)
    for clu, p in zip(clu_3, p_3):
        if p < 0.05:
            sig_2d[clu] = True
    d_r = bp.stats.raster(
        t_obs.T,
        times=cluster_2d["times"],
        ch_names=cluster_2d["info"]["ch_names"],
        **{RASTER_SIG_PARAM: sig_2d.T},
    )
    d_rt = bp.stats.raster_topomap(
        t_obs.T,
        times=cluster_2d["times"],
        ch_names=cluster_2d["info"]["ch_names"],
        info=cluster_2d["info"],
        windows=N170_WINDOW,
        **{RASTER_SIG_PARAM: sig_2d.T},
    )
    assert isinstance(d_r, bp.Display) and isinstance(d_rt, bp.Display)


def test_task_e_compose_and_matplotlib_ax_hosting(n170_avg):
    face, car = n170_avg["Face"], n170_avg["Car"]
    two = {"Face": face, "Car": car}
    d_comp = bp.compose(
        [
            bp.erp.waveform.panel(two, picks=ROI),
            bp.topo.topomap.panel(two, windows=(*N170_WINDOW, "N170"), difference=True),
        ]
    )
    assert isinstance(d_comp, bp.Display)
    assert len(d_comp.fig.axes) >= 4

    d_joint = bp.erp.butterfly_topomap(face, times="peaks")
    assert isinstance(d_joint, bp.Display)

    fig, axes = plt.subplots(1, 2, figsize=(7, 3))
    bp.erp.waveform(two, picks=ROI, ax=axes[0])
    bp.topo.topomap(face, times=0.17, ax=axes[1])
    assert len(axes[0].lines) >= 2 and len(axes[1].images) >= 1


def test_task_f_export_formats_and_exact_dimensions(n170_avg, tmp_path):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    d = bp.erp.waveform(two, picks=ROI, size_mm=(89, 60))
    w_mm, h_mm = d.fig.get_size_inches() * 25.4
    assert w_mm == pytest.approx(89.0, abs=0.1)
    assert h_mm == pytest.approx(60.0, abs=0.1)

    outputs = d.save(tmp_path / "fig", formats=("png", "pdf", "svg", "tiff"), dpi=300)
    assert set(outputs) == {"png", "pdf", "svg", "tiff"}
    for p in outputs.values():
        assert p.exists() and p.stat().st_size > 0
    with Image.open(outputs["tiff"]) as im:
        assert im.info.get("compression") == "tiff_lzw"

    # Default save writes exact size_mm (within 0.1 mm) without bbox_inches='tight'
    with Image.open(outputs["png"]) as im:
        dpi = im.info.get("dpi", (300.0, 300.0))
        assert im.width / dpi[0] * 25.4 == pytest.approx(89.0, abs=0.1)
        assert im.height / dpi[1] * 25.4 == pytest.approx(60.0, abs=0.1)

    # Explicit bbox_inches="tight" still works
    tight_png = d.save(tmp_path / "tight.png", dpi=300, bbox_inches="tight")
    assert tight_png.exists()

    # Composed figure stays within 180 mm width under default export
    d_comp = bp.compose(
        [
            bp.erp.waveform.panel(two, picks=ROI),
            bp.topo.topomap.panel(two, windows=(*N170_WINDOW, "N170"), difference=True),
        ]
    )
    comp_png = d_comp.save(tmp_path / "comp.png", dpi=150)
    with Image.open(comp_png) as im:
        dpi = im.info.get("dpi", (150.0, 150.0))
        assert im.width / dpi[0] * 25.4 <= 180.5

    # Overflowing text outside the canvas is blocked with an actionable fix
    d_clip = bp.erp.waveform(two, picks=ROI, size_mm=(89, 60))
    d_clip.fig.text(1.05, 0.5, "Overflowing outside canvas", ha="left")
    with pytest.raises(ValueError, match=r"size_mm=|bbox_inches='tight'|canvas"):
        d_clip.save(tmp_path / "clipped.png", dpi=150)


# ============================================================================
# 2. Group A: 4 silent surprises fixed
# ============================================================================


def test_waveform_without_picks_requires_explicit_selection(n170_avg, n170_table, tmp_path):
    face, car = n170_avg["Face"], n170_avg["Car"]
    two = {"Face": face, "Car": car}
    for call in (
        lambda: bp.erp.waveform(face),
        lambda: bp.erp.waveform(face, picks="eeg"),
        lambda: bp.erp.waveform(two),
        lambda: bp.erp.waveform(n170_table, hue="condition", condition=["Face", "Car"]),
        lambda: bp.erp.waveform_topomap(two, windows=N170_WINDOW),
    ):
        with pytest.raises(ValueError) as exc:
            call()
        msg = str(exc.value)
        assert "28 channels" in msg
        assert "picks=" in msg
        assert "bp.erp.gfp" in msg
        assert "bp.erp.butterfly" in msg
        assert 'by="electrode"' in msg

    # Loaded bundle via bp.erp.waveform also requires picks
    path = tmp_path / "face-ave.fif"
    face.save(path, overwrite=True, verbose="ERROR")
    bundle = bp.load(path)
    with pytest.raises(ValueError, match="28 channels"):
        bp.erp.waveform(bundle)
    assert isinstance(bp.erp.waveform(bundle, picks=ROI), bp.Display)

    # Panel and inset paths also require picks
    with pytest.raises(ValueError, match="28 channels"):
        bp.compose([bp.erp.waveform.panel(two)])
    with pytest.raises(ValueError, match="28 channels"):
        bp.compose([bp.erp.waveform.panel(two, inset=N170_WINDOW)])

    # Explicit combine="mean" and by="electrode" succeed
    assert isinstance(bp.erp.waveform(face, combine="mean"), bp.Display)
    assert isinstance(bp.erp.waveform(face, by="electrode"), bp.Display)

    # Epochs erpimage / erpimage_waveform with multi-channel Epochs require picks
    trials, _ = bp.datasets.n170_trials()
    if len(trials.ch_names) > 1:
        with pytest.raises(ValueError, match="picks="):
            bp.erp.erpimage(trials)
        with pytest.raises(ValueError, match="picks="):
            bp.erp.erpimage_waveform(trials)
        assert isinstance(bp.erp.erpimage(trials, combine="mean"), bp.Display)


def test_erp_difference_and_gfp_reject_unlabelled_volts_array(n170_avg):
    diff_ev = mne.combine_evoked([n170_avg["Face"], n170_avg["Car"]], [1, -1])
    raw_volts = diff_ev.get_data(picks=ROI).mean(axis=0)
    with pytest.raises(ValueError, match=r'unit="V"'):
        bp.erp.difference(raw_volts, times=diff_ev.times)
    d_v = bp.erp.difference(raw_volts, times=diff_ev.times, unit="V")
    ys = _curves(d_v.ax, len(diff_ev.times))
    assert np.allclose(ys[0], raw_volts * 1e6, atol=1e-4)

    # Normal µV-scale array without unit= keeps old µV behaviour
    d_uv = bp.erp.difference(raw_volts * 1e6, times=diff_ev.times)
    ys_uv = _curves(d_uv.ax, len(diff_ev.times))
    assert np.allclose(ys_uv[0], raw_volts * 1e6, atol=1e-4)

    # Same volt guard for erp.gfp on raw array mappings
    gfp_v = np.std(diff_ev.data, axis=0)
    with pytest.raises(ValueError, match=r'unit="V"'):
        bp.erp.gfp({"Diff": gfp_v}, times=diff_ev.times)
    d_gfp_v = bp.erp.gfp({"Diff": gfp_v}, times=diff_ev.times, unit="V")
    assert np.allclose(_curves(d_gfp_v.ax, len(diff_ev.times))[0], gfp_v * 1e6, atol=1e-4)


def test_waveform_xlim_in_ms_raises_with_seconds_hint(n170_avg):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    with pytest.raises(ValueError, match=r"seconds.*0, 0\.4"):
        bp.erp.waveform(two, picks=ROI, xlim=(0, 400))
    # Slightly wider xlim in seconds is still allowed
    d_wide = bp.erp.waveform(two, picks=ROI, xlim=(-0.5, 1.5))
    assert d_wide.ax.get_xlim() == pytest.approx((-0.5, 1.5))


# ============================================================================
# 3. Group B: Direct MNE objects & cluster results
# ============================================================================


def test_erp_difference_accepts_evoked_two_cond_dict_and_table(n170_avg, n170_table):
    face, car = n170_avg["Face"], n170_avg["Car"]
    diff_ev = mne.combine_evoked([face, car], [1, -1])
    expected_uv = diff_ev.get_data(picks=ROI).mean(axis=0) * 1e6

    # 1. Single Evoked
    d_ev = bp.erp.difference(diff_ev, picks=ROI, windows=N170_WINDOW)
    ys = _curves(d_ev.ax, len(diff_ev.times))
    assert len(ys) == 1 and np.allclose(ys[0], expected_uv, atol=1e-4)

    # 2. Two-condition dict: draws first minus second and shows it in legend
    d_two = bp.erp.difference({"Face": face, "Car": car}, picks=ROI, windows=N170_WINDOW)
    ys2 = _curves(d_two.ax, len(diff_ev.times))
    assert len(ys2) == 1 and np.allclose(ys2[0], expected_uv, atol=1e-4)
    leg = d_two.ax.get_legend()
    assert leg is not None and any("Face" in t.get_text() and "Car" in t.get_text() for t in leg.get_texts())

    # >2 conditions raises with copy-pasteable examples
    with pytest.raises(ValueError, match=r"(?s)2 conditions.*bp\.erp\.difference"):
        bp.erp.difference(n170_avg, picks=ROI)

    # Without picks raises A1
    with pytest.raises(ValueError, match="28 channels"):
        bp.erp.difference(diff_ev)

    # 3. Grouped table from bp.difference with hue, split, ci
    gap = bp.difference(n170_table, condition=("Face", "Car"))
    d_tbl = bp.erp.difference(gap, picks=ROI, hue="sex", ci=0.95)
    assert isinstance(d_tbl, bp.Display) and "n =" in d_tbl.caption()
    d_split = bp.erp.difference(gap, picks=ROI, split="sex", ci="se")
    assert isinstance(d_split, bp.Display)

    # 4. Works in .panel() and bp.compose()
    d_comp = bp.compose(
        [
            bp.erp.waveform.panel({"Face": face, "Car": car}, picks=ROI),
            bp.erp.difference.panel({"Face": face, "Car": car}, picks=ROI),
        ]
    )
    assert isinstance(d_comp, bp.Display) and len(d_comp.fig.axes) >= 2


def test_topomap_accepts_scalar_times_and_multi_cond_error_omits_split(n170_avg):
    face, car = n170_avg["Face"], n170_avg["Car"]
    d1 = bp.topo.topomap(face, times=0.17)
    with pytest.warns(FutureWarning, match="time= is now times="):
        d1_old = bp.topo.topomap(face, time=0.17)
    assert np.array_equal(_rgba(d1), _rgba(d1_old))

    d2 = bp.topo.topomap(face, times=0.17, average=0.05)
    assert isinstance(d2, bp.Display)

    with pytest.raises(ValueError) as exc:
        bp.topo.topomap({"Face": face, "Car": car}, times=[0.10, 0.17, 0.25])
    msg = str(exc.value)
    assert "split=" not in msg
    assert "windows=" in msg


def test_cluster_masks_1d_and_2d_all_forms(n170_avg, cluster_1d, cluster_2d):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    t_m, clu_m, p_m, h0_m = cluster_1d["mask"]
    t_i, clu_i, p_i, h0_i = cluster_1d["indices"]

    # 1D: (clusters, pvals) out_type='mask', out_type='indices', and full 4-tuple
    d_m = bp.erp.waveform(two, picks=ROI, mask=(clu_m, p_m))
    d_i = bp.erp.waveform(two, picks=ROI, mask=(clu_i, p_i))
    d_4 = bp.erp.waveform(two, picks=ROI, mask=(t_m, clu_m, p_m, h0_m))
    assert d_m.parts.get("significance")
    assert d_i.parts.get("significance")
    assert d_4.parts.get("significance")
    assert "p < 0.05" in d_m.caption()

    # Empty / non-significant clusters draw nothing and record threshold in caption
    d_none = bp.erp.waveform(two, picks=ROI, mask=(clu_m, np.ones_like(p_m)))
    assert not d_none.parts.get("significance")
    assert "p < 0.05" in d_none.caption()
    d_empty = bp.erp.waveform(two, picks=ROI, mask=(np.array([]), np.array([])))
    assert not d_empty.parts.get("significance")

    # 2-tuple of intervals must NOT be confused with (clusters, p_values)
    d_two_intervals = bp.erp.waveform(two, picks=ROI, mask=((0.10, 0.20), (0.30, 0.40)))
    assert len(d_two_intervals.parts.get("significance", ())) == 2

    # Shape mismatch states expected and received shapes
    with pytest.raises(ValueError, match=r"\(10,\).*expected shape \(256,\)"):
        bp.erp.waveform(two, picks=ROI, mask=np.zeros(10, dtype=bool))

    # 2D MNE spatio-temporal cluster results + info= + auto-transpose on raster, raster_topomap, topomap
    t_obs, clusters, pvals, h0 = cluster_2d["result"]
    d_r = bp.stats.raster(t_obs, times=cluster_2d["times"], info=cluster_2d["info"], mask=(clusters, pvals))
    d_r4 = bp.stats.raster(t_obs, times=cluster_2d["times"], info=cluster_2d["info"], mask=(t_obs, clusters, pvals, h0))
    d_rt = bp.stats.raster_topomap(
        t_obs,
        times=cluster_2d["times"],
        info=cluster_2d["info"],
        windows=N170_WINDOW,
        mask=(clusters, pvals),
    )
    d_top = bp.stats.topomap(
        t_obs,
        times=cluster_2d["times"],
        info=cluster_2d["info"],
        mask=(clusters, pvals),
    )
    assert all(isinstance(d, bp.Display) for d in (d_r, d_r4, d_rt, d_top))

    # Square matrix keeps (n_channels, n_times) orientation
    n_sq = 6
    sq_vals = np.arange(n_sq * n_sq, dtype=float).reshape(n_sq, n_sq)
    sq_times = np.linspace(0.0, 0.5, n_sq)
    d_sq = bp.stats.raster(sq_vals, times=sq_times, ch_names=[f"C{i}" for i in range(n_sq)])
    assert np.allclose(d_sq.ax.images[0].get_array(), sq_vals)


# ============================================================================
# 4. Group C: Unified parameter names & alias compatibility
# ============================================================================


def test_deprecated_aliases_warn_match_pixels_and_refuse_both(n170_avg):
    face, car = n170_avg["Face"], n170_avg["Car"]
    two = {"Face": face, "Car": car}
    t = face.times
    rng = np.random.default_rng(7)
    subj_2d = rng.normal(size=(8, t.size))
    bool_1d = (t >= 0.13) & (t <= 0.20)
    t_mat = rng.normal(size=(len(face.ch_names), t.size))
    mask_2d = np.zeros_like(t_mat, dtype=bool)
    mask_2d[:3, 80:110] = True
    freqs = np.linspace(1.0, 30.0, 20)
    psd_1d = np.exp(-freqs / 10.0)
    psd_sem = 0.05 * psd_1d
    dec_t = np.linspace(-0.1, 0.5, 31)
    dec_subj = 0.5 + 0.08 * rng.normal(size=(6, dec_t.size))
    templates = rng.normal(size=(4, len(face.ch_names)))
    trials, rt = bp.datasets.n170_trials()

    cases = [
        # (figure_key, old_kw, new_kw, draw_fn)
        (
            "erp.waveform",
            {"significance_mask": bool_1d},
            {"mask": bool_1d},
            lambda **kw: bp.erp.waveform(two, picks=ROI, **kw),
        ),
        (
            "erp.waveform",
            {"band": "se"},
            {"ci": "se"},
            lambda **kw: bp.erp.waveform({"A": subj_2d, "B": subj_2d + 0.5}, times=t, unit="uV", **kw),
        ),
        (
            "erp.waveform",
            {"polarity": "negative_up"},
            {"invert_y": True},
            lambda **kw: bp.erp.waveform(two, picks=ROI, **kw),
        ),
        (
            "erp.waveform",
            {"reduce": "mean"},
            {"combine": "mean"},
            lambda **kw: bp.erp.waveform(face, **kw),
        ),
        (
            "erp.waveform_topomap",
            {"window": N170_WINDOW},
            {"windows": N170_WINDOW},
            lambda **kw: bp.erp.waveform_topomap(two, picks=ROI, **kw),
        ),
        (
            "erp.butterfly_topomap",
            {"figsize": (4.0, 2.5)},
            {"size_mm": (101.6, 63.5)},
            lambda **kw: bp.erp.butterfly_topomap(face, times=[0.17], **kw),
        ),
        (
            "erp.erpimage_waveform",
            {"show_ci": True},
            {"ci": "se"},
            lambda **kw: bp.erp.erpimage_waveform(trials, picks="PO8", sort_by=rt, **kw),
        ),
        (
            "topo.topomap",
            {"time": 0.17},
            {"times": 0.17},
            lambda **kw: bp.topo.topomap(face, **kw),
        ),
        (
            "topo.topomap",
            {"vmax": 4.0},
            {"vlim": (-4.0, 4.0)},
            lambda **kw: bp.topo.topomap(face, times=0.17, **kw),
        ),
        (
            "topo.topomap",
            {"window": N170_WINDOW},
            {"windows": N170_WINDOW},
            lambda **kw: bp.topo.topomap(two, **kw),
        ),
        (
            "stats.raster",
            {"channels": face.ch_names, "sig_mask": mask_2d, "highlight_window": N170_WINDOW},
            {"ch_names": face.ch_names, "mask": mask_2d, "windows": N170_WINDOW},
            lambda **kw: bp.stats.raster(t_mat, times=t, **kw),
        ),
        (
            "stats.raster_topomap",
            {"channels": face.ch_names, "sig_mask": mask_2d, "window": N170_WINDOW},
            {"ch_names": face.ch_names, "mask": mask_2d, "windows": N170_WINDOW},
            lambda **kw: bp.stats.raster_topomap(t_mat, times=t, info=face.info, **kw),
        ),
        (
            "tfr.psd",
            {"sem": psd_sem},
            {"ci": psd_sem},
            lambda **kw: bp.tfr.psd(freqs, psd_1d, **kw),
        ),
        (
            "decoding.decoding",
            {"auto_sem": True, "sig_mask": (dec_t > 0.1) & (dec_t < 0.3)},
            {"ci": "se", "mask": (dec_t > 0.1) & (dec_t < 0.3)},
            lambda **kw: bp.decoding.decoding(dec_t, dec_subj, **kw),
        ),
        (
            "microstate.templates",
            {"figsize": (5.0, 1.5)},
            {"size_mm": (127.0, 38.1)},
            lambda **kw: bp.microstate.templates(templates, info=face.info, **kw),
        ),
        (
            "microstate.templates_butterfly_ribbon",
            {"window_ms": (0.0, 400.0)},
            {"windows": (0.0, 0.4)},
            lambda **kw: bp.microstate.templates_butterfly_ribbon(face, templates, **kw),
        ),
    ]

    for fig_key, old_kw, new_kw, draw in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            d_new = draw(**new_kw)
        img_new = _rgba(d_new)
        with pytest.warns(FutureWarning) as rec:
            d_old = draw(**old_kw)
        img_old = _rgba(d_old)
        assert np.array_equal(img_new, img_old), f"pixel mismatch for {fig_key} {list(old_kw)}"
        warn_text = " ".join(str(w.message) for w in rec)
        for new_name in new_kw:
            assert new_name in warn_text, f"warning for {fig_key} did not name {new_name}"
        # Passing old and new together raises TypeError
        first_old = next(iter(old_kw))
        first_new = DEPRECATED_ALIASES[fig_key][first_old].new
        with pytest.raises(TypeError, match="cannot pass both"):
            draw(**{first_old: old_kw[first_old], first_new: new_kw[first_new]})

    # Also works through .panel(), bp.<domain>.plot(kind=...), and bp.plot(...)
    with pytest.warns(FutureWarning, match="window= is now windows="):
        bp.compose([bp.topo.topomap.panel(two, window=N170_WINDOW)])
    with pytest.warns(FutureWarning, match="time= is now times="):
        bp.topo.plot(face, kind="topomap", time=0.17)
    with pytest.warns(FutureWarning, match="time= is now times="):
        bp.plot(face, time=0.17)

    # combine="gfp" redirects to bp.erp.gfp
    with pytest.raises(ValueError, match=r"bp\.erp\.gfp"):
        bp.erp.waveform(face, combine="gfp")

    # ci accepts float confidence level, "se", True, False/None
    d_ci90 = bp.erp.waveform({"A": subj_2d, "B": subj_2d + 0.5}, times=t, unit="uV", ci=0.90)
    assert "90%" in d_ci90.caption()
    d_ci_none = bp.erp.waveform({"A": subj_2d, "B": subj_2d + 0.5}, times=t, unit="uV", ci=False)
    assert not d_ci_none.parts.get("band")


# ============================================================================
# 5. Group D: Error quality & MNE hints
# ============================================================================


def test_errors_name_user_called_function_not_internal(n170_avg, cluster_2d):
    diff_ev = mne.combine_evoked([n170_avg["Face"], n170_avg["Car"]], [1, -1])
    with pytest.raises(TypeError) as e1:
        bp.erp.difference(diff_ev, unknown_kwarg=1)
    msg1 = str(e1.value)
    assert "difference" in msg1 and "timecourse" not in msg1

    t_obs, _, _, _ = cluster_2d["result"]
    with pytest.raises(TypeError) as e2:
        bp.stats.raster_topomap(t_obs.T, info=cluster_2d["info"])  # missing required times=
    msg2 = str(e2.value)
    assert "raster_topomap" in msg2 and "plot_cluster_summary" not in msg2


@pytest.mark.parametrize(
    "bad_kwargs, expected_hint",
    [
        ({"tmin": 0.0}, "xlim"),
        ({"tmax": 0.4}, "xlim"),
        ({"show": False}, r"Display|save"),
        ({"styles": {"Face": {"linewidth": 3}}}, r"parts|linestyles|line_width"),
        ({"vlines": [0.17]}, r"windows|axvline"),
        ({"axes": None}, "ax="),
        ({"figsize": (5, 3)}, r"size_mm=\(127, 76\)"),
    ],
    ids=["tmin", "tmax", "show", "styles", "vlines", "axes", "figsize"],
)
def test_mne_kwarg_errors_suggest_brainplot_equivalent(n170_avg, bad_kwargs, expected_hint):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    with pytest.raises(TypeError, match=expected_hint):
        bp.erp.waveform(two, picks=ROI, **bad_kwargs)


def test_mne_kwarg_hints_on_topomap(n170_avg):
    face = n170_avg["Face"]
    with pytest.raises(TypeError, match=r"contour=False|contour_"):
        bp.topo.topomap(face, times=0.17, contours=0)
    with pytest.raises(TypeError, match="names=True"):
        bp.topo.topomap(face, times=0.17, show_names=True)
    with pytest.raises(TypeError, match=r"uncertainty=|error="):
        bp.topo.topomap(face, times=0.17, ci=0.95)


def test_waveform_evoked_list_and_mne_ylim_dict_and_no_mixed_chinese(n170_avg):
    face, car = n170_avg["Face"], n170_avg["Car"]
    two = {"Face": face, "Car": car}

    with pytest.raises(TypeError) as exc_list:
        bp.erp.waveform([face, car], picks=ROI)
    assert "dict" in str(exc_list.value).lower()
    assert "float() argument" not in str(exc_list.value)

    with pytest.raises((TypeError, ValueError)) as exc_ylim:
        bp.erp.waveform(two, picks=ROI, ylim={"eeg": [-5, 8]})
    assert "could not convert string to float" not in str(exc_ylim.value)

    for call in (
        lambda: bp.topo.topomap(face),
        lambda: bp.topo.topomap(face, times=170),
        lambda: bp.topo.topomap(face.data[:, 95], face.info),
    ):
        with pytest.raises(ValueError) as exc:
            call()
        assert "单位为秒" not in str(exc.value)


def test_docs_examples_trigger_no_parameter_future_warnings():
    """Every manual figure script and quickstart runs without triggering deprecated-parameter FutureWarnings."""
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[1]
    scripts = [
        *sorted((root / "docs" / "figures").glob("*/plot_*.py")),
        root / "docs" / "quickstart" / "plot_quickstart.py",
    ]
    sys.path.insert(0, str(root / "docs" / "figures"))
    try:
        for script in scripts:
            code = script.read_text(encoding="utf-8")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", FutureWarning)
                exec(compile(code, str(script), "exec"), {"__name__": "__main__"})
            plt.close("all")
            param_warns = [w for w in caught if issubclass(w.category, FutureWarning)]
            assert not param_warns, f"{script.relative_to(root)} emitted FutureWarning: {param_warns[0].message}"
    finally:
        sys.path.pop(0)
        bp.set_style("brain-paper", theme="house")
        plt.close("all")


def test_clusters_that_fit_both_ways_round_are_refused_not_guessed():
    from brainplot._masks import resolve_mask

    times, channels = (a.ravel() for a in np.meshgrid(np.arange(10, 20), [3, 4], indexing="ij"))
    clusters, p = [(times, channels)], np.array([0.01])
    like = {"expected_shape": (64, 200), "allow_transpose": True}
    with pytest.raises(ValueError, match="t_obs"):
        resolve_mask((clusters, p), **like)
    marked, _ = resolve_mask((np.zeros((200, 64)), clusters, p, np.zeros(9)), **like)
    assert set(np.flatnonzero(marked.any(1))) == {3, 4}
    late = [*clusters, (times + 150, channels)]  # only one way round holds the second cluster
    marked, _ = resolve_mask((late, np.array([0.01, 0.9])), **like)
    assert set(np.flatnonzero(marked.any(1))) == {3, 4}
