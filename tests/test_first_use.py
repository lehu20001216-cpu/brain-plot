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
    with pytest.raises(TypeError, match=r"epochs\.average"):
        bp.erp.waveform(trials, picks="PO8", combine="mean")
    d_tr = bp.erp.waveform(trials.average(), picks="PO8", combine="mean")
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


def test_a_channel_type_is_no_choice_of_electrodes(n170_avg, tmp_path):
    face, car = n170_avg["Face"], n170_avg["Car"]
    two = {"Face": face, "Car": car}
    for call in (
        lambda: bp.erp.waveform(face, picks="eeg"),
        lambda: bp.erp.waveform_topomap(two, windows=N170_WINDOW, picks="eeg"),
    ):
        with pytest.raises(ValueError) as exc:
            call()
        msg = str(exc.value)
        assert "28 channels" in msg
        assert "picks=" in msg
        assert "bp.erp.gfp" in msg
        assert "bp.erp.butterfly" in msg
        assert 'by="electrode"' in msg

    # A loaded bundle is enough by itself, too
    path = tmp_path / "face-ave.fif"
    face.save(path, overwrite=True, verbose="ERROR")
    bundle = bp.load(path)
    assert isinstance(bp.erp.waveform(bundle), bp.Display)
    assert isinstance(bp.erp.waveform(bundle, picks=ROI), bp.Display)

    # A panel shows one electrode, with maps inside, too
    for panel in (bp.erp.waveform.panel(two), bp.erp.waveform.panel(two, inset=N170_WINDOW)):
        assert "Pz" in {t.get_text() for ax in bp.compose([panel]).fig.axes for t in ax.texts}

    # Explicit combine="mean" and by="electrode" succeed
    assert isinstance(bp.erp.waveform(face, combine="mean"), bp.Display)
    assert isinstance(bp.erp.waveform(face, by="electrode"), bp.Display)

    # Epochs erpimage / erpimage_waveform with multi-channel Epochs choose one electrode
    trials, _ = bp.datasets.n170_trials()
    if len(trials.ch_names) > 1:
        assert isinstance(bp.erp.erpimage(trials), bp.Display)
        assert isinstance(bp.erp.erpimage_waveform(trials), bp.Display)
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
    d_ev = bp.erp.difference(diff_ev, picks=ROI, mask_window=N170_WINDOW)
    ys = _curves(d_ev.ax, len(diff_ev.times))
    assert len(ys) == 1 and np.allclose(ys[0], expected_uv, atol=1e-4)

    # 2. Two-condition dict: draws first minus second and shows it in legend
    d_two = bp.erp.difference({"Face": face, "Car": car}, picks=ROI, mask_window=N170_WINDOW)
    ys2 = _curves(d_two.ax, len(diff_ev.times))
    assert len(ys2) == 1 and np.allclose(ys2[0], expected_uv, atol=1e-4)
    leg = d_two.ax.get_legend()
    assert leg is not None and any("Face" in t.get_text() and "Car" in t.get_text() for t in leg.get_texts())

    # >2 conditions raises with copy-pasteable examples
    with pytest.raises(ValueError, match=r"(?s)2 conditions.*bp\.erp\.difference"):
        bp.erp.difference(n170_avg, picks=ROI)

    # Without picks a panel for each midline electrode, or the strongest one
    assert isinstance(bp.erp.difference(diff_ev), bp.Display)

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


@pytest.mark.slow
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
            {"ch_names": face.ch_names, "mask": mask_2d, "mask_window": N170_WINDOW},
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
            lambda **kw: bp.tfr.psd(freqs, psd_1d, unit="µV²/Hz", **kw),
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
            lambda **kw: bp.microstate.templates_butterfly_ribbon(templates, face, **kw),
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

    face_named, car_named = face.copy(), car.copy()
    face_named.comment, car_named.comment = "Face", "Car"
    assert bp.erp.waveform([face_named, car_named], picks=ROI).fig.axes
    assert bp.topo.topomap([face_named, car_named], times=0.17).fig.axes
    blank = car.copy()
    blank.comment = " "
    with pytest.raises(TypeError, match="comments"):
        bp.topo.topomap([face_named, blank], times=0.17)
    with pytest.raises(TypeError) as exc_list:
        bp.erp.waveform([face, car], picks=ROI)
    assert "dict" in str(exc_list.value).lower()
    assert "float() argument" not in str(exc_list.value)

    with pytest.raises((TypeError, ValueError)) as exc_ylim:
        bp.erp.waveform(two, picks=ROI, ylim={"eeg": [-5, 8]})
    assert "could not convert string to float" not in str(exc_ylim.value)

    for call in (
        lambda: bp.topo.topomap(face, times=170),
        lambda: bp.topo.topomap(face.data[:, 95], face.info),
    ):
        with pytest.raises(ValueError) as exc:
            call()
        assert "单位为秒" not in str(exc.value)


@pytest.mark.slow
@pytest.mark.parametrize("cortex", [False, True], ids=["other", "cortex"])
def test_docs_examples_trigger_no_parameter_future_warnings(cortex, monkeypatch):
    """Every manual figure script and quickstart runs without triggering deprecated-parameter FutureWarnings."""
    from pathlib import Path
    import sys

    root = Path(__file__).resolve().parents[1]
    if cortex:
        pytest.importorskip("pyvista")
    scripts = [
        *sorted((root / "docs" / "figures").glob("*/plot_*.py")),
        root / "docs" / "quickstart" / "plot_quickstart.py",
    ]
    sys.path.insert(0, str(root / "docs" / "figures"))
    try:
        for script in scripts:
            if (script == root / "docs/figures/source/plot_cortex.py") != cortex:
                continue
            code = script.read_text(encoding="utf-8")
            monkeypatch.chdir(script.parent)  # as the gallery runs them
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


# ============================================================================
# 5. MNE-aligned `mode=` (TFR baseline) vs `style_mode=` (house/fidelity/ppt)
# ============================================================================

_SIX_BASELINE_MODES = ("mean", "ratio", "logratio", "percent", "zscore", "zlogratio")


def _make_sample_tfr():
    info = mne.create_info(ch_names=["Fz", "Cz", "Pz", "Oz"], sfreq=100.0, ch_types="eeg")
    info.set_montage("fsaverage_1020", on_missing="ignore")
    times = np.round(np.linspace(-0.2, 0.4, 61), 6)
    freqs = np.array([4.0, 8.0, 12.0, 20.0, 30.0])
    rng = np.random.default_rng(123)
    data = rng.uniform(1e-12, 1e-11, size=(4, 5, 61))
    return mne.time_frequency.AverageTFRArray(info, data, times, freqs)


@pytest.mark.parametrize("bl_mode", _SIX_BASELINE_MODES)
def test_tfr_mode_matches_mne_apply_baseline_all_six(bl_mode):
    from brainplot.compute import apply_tfr_baseline

    tfr = _make_sample_tfr()
    baseline = (-0.2, 0.0)
    expected = tfr.copy().apply_baseline(baseline, mode=bl_mode, verbose=False).data.mean(axis=0)

    d = bp.tfr.tfr(tfr, combine="mean", baseline=baseline, mode=bl_mode)
    mesh = d.ax.collections[0]
    raw_drawn = np.asarray(mesh.get_array(), dtype=float)
    if raw_drawn.size == expected.size:
        drawn = raw_drawn.reshape(expected.shape)
        np.testing.assert_allclose(drawn, expected, rtol=1e-10, atol=1e-12)
    else:
        # draw_tfr_mesh resamples gouraud shading to a fine (linear in t, linear in log f) grid
        t, lf = np.asarray(tfr.times, float), np.log(np.asarray(tfr.freqs, float))
        tt = np.linspace(t[0], t[-1], max(len(t), 600))
        ff = np.linspace(lf[0], lf[-1], max(len(lf), 300))
        interp_ref = np.stack([np.interp(tt, t, row) for row in expected])
        interp_ref = np.stack([np.interp(ff, lf, col) for col in interp_ref.T], axis=1)
        np.testing.assert_allclose(raw_drawn.reshape(interp_ref.shape), interp_ref, rtol=1e-10, atol=1e-12)

    # Array formula also matches MNE exactly (including zlogratio)
    arr_out = apply_tfr_baseline(tfr.data.mean(axis=0), times=tfr.times, baseline=baseline, mode=bl_mode)
    arr_ref = mne.baseline.rescale(tfr.data.mean(axis=0).copy(), tfr.times, baseline, mode=bl_mode, verbose=False)
    np.testing.assert_allclose(arr_out, arr_ref, rtol=1e-10, atol=1e-12)
    plt.close("all")


def test_tfr_default_mode_is_logratio_and_baseline_mode_alias_warns():
    tfr = _make_sample_tfr()
    baseline = (-0.2, 0.0)
    d_default = bp.tfr.tfr(tfr, combine="mean", baseline=baseline)
    d_log = bp.tfr.tfr(tfr, combine="mean", baseline=baseline, mode="logratio")
    assert np.array_equal(_rgba(d_default), _rgba(d_log))

    d_new = bp.tfr.tfr(tfr, combine="mean", baseline=baseline, mode="mean")
    with pytest.warns(FutureWarning, match=r"baseline_mode=.*mode="):
        d_old = bp.tfr.tfr(tfr, combine="mean", baseline=baseline, baseline_mode="mean")
    assert np.array_equal(_rgba(d_new), _rgba(d_old))

    d_j_new = bp.tfr.tfr_topomap(tfr, baseline=baseline, mode="percent")
    with pytest.warns(FutureWarning, match=r"baseline_mode=.*mode="):
        d_j_old = bp.tfr.tfr_topomap(tfr, baseline=baseline, baseline_mode="percent")
    assert np.array_equal(_rgba(d_j_new), _rgba(d_j_old))
    plt.close("all")


@pytest.mark.parametrize("s_mode", ("house", "fidelity"))
def test_old_style_mode_warns_and_matches_pixels(n170_avg, s_mode):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    d_new = bp.erp.waveform(two, picks=ROI, style_mode=s_mode)
    with pytest.warns(FutureWarning, match=r"mode=.*style_mode="):
        d_old = bp.erp.waveform(two, picks=ROI, mode=s_mode)
    assert np.array_equal(_rgba(d_new), _rgba(d_old))

    tfr = _make_sample_tfr()
    dt_new = bp.tfr.tfr(tfr, combine="mean", style_mode=s_mode)
    with pytest.warns(FutureWarning, match=r"mode=.*style_mode="):
        dt_old = bp.tfr.tfr(tfr, combine="mean", mode=s_mode)
    assert np.array_equal(_rgba(dt_new), _rgba(dt_old))
    plt.close("all")


def test_old_ppt_mode_warns_on_qa_and_save(n170_avg, tmp_path):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    d = bp.erp.waveform(two, picks=ROI)
    qa_new = d.qa(style_mode="ppt")
    with pytest.warns(FutureWarning, match=r"mode=.*style_mode="):
        qa_old = d.qa(mode="ppt")
    assert qa_new["mode"] == qa_old["mode"] == "ppt"

    p_new = tmp_path / "new.png"
    p_old = tmp_path / "old.png"
    d.save(p_new, dpi=100, style_mode="ppt", validate_qa=False)
    with pytest.warns(FutureWarning, match=r"mode=.*style_mode="):
        d.save(p_old, dpi=100, mode="ppt", validate_qa=False)
    assert p_old.exists()
    plt.close("all")


def test_style_context_helpers_accept_style_mode_and_warn_on_old_mode():
    try:
        with bp.theme(style_mode="fidelity") as st:
            assert st.mode == "fidelity"
        with pytest.warns(FutureWarning, match=r"mode=.*style_mode="):
            with bp.theme(mode="fidelity") as st_old:
                assert st_old.mode == "fidelity"
        with pytest.warns(FutureWarning, match=r"mode=.*style_mode="):
            with bp.house_context(mode="fidelity") as st_h:
                assert st_h.mode == "fidelity"
        with pytest.warns(FutureWarning, match=r"mode=.*style_mode="):
            bp.set_style(mode="fidelity")
        assert bp.active_style_context()["mode"] == "fidelity"
    finally:
        bp.set_style("brain-paper", theme="house")


def test_mode_and_style_mode_errors(n170_avg, tmp_path):
    tfr = _make_sample_tfr()
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}

    # Unknown mode on TFR lists all 6 baseline modes and mentions style_mode=
    with pytest.raises(ValueError) as exc:
        bp.tfr.tfr(tfr, combine="mean", baseline=(-0.2, 0.0), mode="bogus")
    msg = str(exc.value)
    for m in _SIX_BASELINE_MODES:
        assert m in msg
    assert "style_mode=" in msg

    # TFR mode='logratio' without baseline= raises instead of silently ignoring
    with pytest.raises(ValueError, match=r"baseline=\("):
        bp.tfr.tfr(tfr, combine="mean", mode="logratio")
    with pytest.raises(ValueError, match=r"baseline=\("):
        bp.tfr.tfr_topomap(tfr, mode="mean")

    # Non-TFR figure with mode='logratio' says no baseline correction
    with pytest.raises(ValueError, match=r"baseline correction"):
        bp.erp.waveform(two, picks=ROI, mode="logratio")

    # Passing both old and new raises TypeError
    with pytest.raises(TypeError):
        bp.tfr.tfr(tfr, combine="mean", baseline=(-0.2, 0.0), mode="mean", baseline_mode="ratio")
    with pytest.raises(TypeError):
        bp.tfr.tfr(tfr, combine="mean", mode="house", style_mode="fidelity")
    with pytest.raises(TypeError):
        bp.erp.waveform(two, picks=ROI, mode="house", style_mode="fidelity")
    with pytest.raises(TypeError):
        bp.set_style(style_mode="house", mode="fidelity")
    with pytest.raises(TypeError):
        with bp.theme(style_mode="house", mode="fidelity"):
            pass
    d = bp.erp.waveform(two, picks=ROI)
    with pytest.raises(TypeError):
        d.qa(style_mode="ppt", mode="house")
    with pytest.raises(TypeError):
        d.save(tmp_path / "x.png", style_mode="ppt", mode="house")
    plt.close("all")


# ============================================================================
# 6. PSD units match MNE Spectrum.plot(dB=...) and raw arrays avoid fake uV^2/Hz
# ============================================================================


@pytest.mark.parametrize("db", (True, False))
def test_psd_matches_mne_spectrum_units_and_labels(db):
    epochs, _ = bp.datasets.n170_trials()
    spec = epochs.compute_psd(fmin=1.0, fmax=20.0, verbose=False).average()

    fig_mne = spec.plot(picks="PO8", dB=db, show=False, average=False)
    mne_line = next(ln for ln in fig_mne.axes[0].lines if len(ln.get_xdata()) == len(spec.freqs))
    mne_y = np.asarray(mne_line.get_ydata(), dtype=float)
    plt.close(fig_mne)

    d = bp.tfr.psd(spec, picks="PO8", db=db)
    bp_y = np.asarray(d.ax.lines[0].get_ydata(), dtype=float)
    np.testing.assert_allclose(bp_y, mne_y, rtol=1e-6, atol=1e-6)
    expected_ylabel = "PSD (dB re 1 µV²/Hz)" if db else "PSD (µV²/Hz)"
    assert d.ax.get_ylabel() == expected_ylabel
    d.qa(strict=True)
    plt.close("all")


def test_psd_epochs_spectrum_ci_and_raw_array_labels():
    epochs, _ = bp.datasets.n170_trials()
    ep_spec = epochs.compute_psd(fmin=1.0, fmax=20.0, verbose=False)

    d_db = bp.tfr.psd(ep_spec, picks="PO8", db=True, ci="se")
    assert d_db.ax.get_ylabel() == "PSD (dB re 1 µV²/Hz)"
    assert len(d_db.ax.collections) >= 1  # confidence band drawn

    d_lin = bp.tfr.psd(ep_spec, picks="PO8", db=False)
    assert d_lin.ax.get_ylabel() == "PSD (µV²/Hz)"
    assert float(np.max(d_lin.ax.lines[0].get_ydata())) > 1e-6  # in uV^2/Hz, not ~1e-12 V^2/Hz

    # Explicit unit= overrides default label
    d_custom = bp.tfr.psd(ep_spec, picks="PO8", db=False, unit="custom")
    assert d_custom.ax.get_ylabel() == "PSD (custom)"

    # Raw arrays: do not modify values, and do not claim uV^2/Hz when db=False and unit= is omitted
    freqs = np.linspace(1.0, 20.0, 20)
    raw = np.linspace(2.0, 1.0, 20)
    d_arr_lin = bp.tfr.psd(freqs, raw, db=False)
    assert d_arr_lin.ax.get_ylabel() == "PSD"
    np.testing.assert_allclose(d_arr_lin.ax.lines[0].get_ydata(), raw)

    d_arr_db = bp.tfr.psd(freqs, raw, db=True)
    assert d_arr_db.ax.get_ylabel() == "PSD (dB)"

    # Multi-condition raw array mapping
    d_multi = bp.tfr.psd({"A": np.vstack([raw, raw * 1.1]), "B": np.vstack([raw * 0.9, raw])}, freqs=freqs, db=False)
    assert d_multi.ax.get_ylabel() == "PSD"
    plt.close("all")


# ============================================================================
# 7. Clean signatures, parts= parity, real type hints, clean dir()
# ============================================================================

_EXPECTED_POSITIONAL: dict[str, list[str]] = {
    "erp.waveform": ["data"],
    "erp.difference": ["data"],
    "erp.butterfly": ["data"],
    "erp.gfp": ["data"],
    "erp.erpimage": ["data"],
    "erp.waveform_topomap": ["data"],
    "erp.waveform_topomap_bar": ["data"],
    "erp.butterfly_topomap": ["data"],
    "erp.erpimage_waveform": ["data"],
    "topo.topomap": ["data", "second"],
    "topo.electrodes": ["info", "rois", "names"],
    "tfr.tfr": ["data"],
    "tfr.psd": ["data", "psd_values"],
    "tfr.tfr_topomap": ["data"],
    "tfr.waveform_tfr": ["evoked", "tfr"],
    "microstate.templates": ["centers", "info"],
    "microstate.ribbon": ["data"],
    "microstate.share": ["data"],
    "microstate.coverage": ["data"],
    "microstate.transitions": ["data"],
    "microstate.gfp": ["data"],
    "microstate.tanova": ["data"],
    "microstate.templates_butterfly_ribbon": ["templates", "evoked"],
    "microstate.templates_gfp": ["templates", "evoked"],
    "microstate.tanova_gfp_topomap": ["dissimilarity", "evokeds"],
    "decoding.decoding": ["data", "scores"],
    "decoding.generalization": ["data", "scores"],
    "decoding.confusion": ["data", "scores"],
    "stats.raster": ["data"],
    "stats.topomap": ["values"],
    "stats.null": ["data"],
    "stats.timecourse": ["data"],
    "stats.heatmap": ["data"],
    "stats.forest": ["data"],
    "stats.scatter": ["data"],
    "stats.sweep": ["data"],
    "stats.connectivity": ["data"],
    "stats.network": ["matrix", "info"],
    "stats.connectogram": ["data"],
    "stats.raster_topomap": ["stat_data"],
    "stats.topomap_waveform": ["result"],
    "behavior.raincloud": ["data"],
    "behavior.box": ["data"],
    "behavior.violin": ["data"],
    "behavior.bar": ["data"],
    "behavior.points": ["data"],
    "behavior.paired": ["data"],
    "behavior.interaction": ["data"],
    "behavior.histogram": ["data"],
    "behavior.ecdf": ["data"],
    "behavior.qq": ["data"],
    "behavior.quantiles": ["data"],
    "eye.scanpath": ["data"],
    "eye.fixations": ["data"],
    "eye.position": ["data"],
    "eye.saccades": ["data"],
    "eye.pupil": ["data"],
    "eye.looks": ["data"],
    "eye.dwell": ["data"],
    "eye.regions": ["data"],
    "source.cortex": ["data"],
    "source.ortho": ["data"],
    "source.slice": ["data"],
    "source.glassbrain": ["data"],
    "source.envelope": ["data"],
    "source.traces": ["data"],
    "source.envelope_waveform": ["stc", "evoked"],
    "ica.topomap": ["ica"],
    "ica.topomap_erpimage_psd_variance": ["ica", "inst"],
}

_SIG_OVER_35_ALLOWED = {"topo.topomap", "microstate.gfp", "erp.waveform", "tfr.psd"}


def test_signatures_hide_flat_parts_and_obscure_style_kwargs():
    import inspect

    from brainplot._namespace import FIGURES
    from brainplot._parts import flat_names
    from brainplot._signature import entry

    obscure_style = {"facecolor", "axes_facecolor", "text_color", "ppt_theme", "ppt_transparent", "visual_tone"}
    for domain, names in FIGURES.items():
        mod = getattr(bp, domain)
        for name in names:
            key = f"{domain}.{name}"
            fn = getattr(mod, name)
            sig = inspect.signature(fn)
            params = list(sig.parameters.values())
            pos = [p.name for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
            assert pos == _EXPECTED_POSITIONAL.get(key, []), f"{key} positional args changed: {pos}"

            fig = entry(domain, name)
            if not fig:
                continue
            names_set = {p.name for p in params if p.kind is not p.VAR_KEYWORD}
            assert any(p.kind is p.VAR_KEYWORD and p.name == "style_kwargs" for p in params), (
                f"{key} missing **style_kwargs"
            )
            flat = set(flat_names(fig))
            assert not (names_set & flat), f"{key} still exposes flat part args: {sorted(names_set & flat)[:5]}"
            assert not (names_set & obscure_style), f"{key} still exposes style args: {names_set & obscure_style}"
            if key not in _SIG_OVER_35_ALLOWED:
                assert len(names_set) <= 35, f"{key} has {len(names_set)} exposed params (>35)"


def test_flat_part_args_still_work_without_warning_and_match_parts(n170_avg):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        d_flat = bp.erp.waveform(two, picks=ROI, line_width=2.1)
    assert not [w for w in caught if issubclass(w.category, FutureWarning)]
    d_parts = bp.erp.waveform(two, picks=ROI, parts={"line": {"width": 2.1}})
    assert np.array_equal(_rgba(d_flat), _rgba(d_parts))
    plt.close("all")


def test_misspelled_kwarg_still_raises_with_suggestion(n170_avg):
    two = {"Face": n170_avg["Face"], "Car": n170_avg["Car"]}
    with pytest.raises(TypeError, match=r"line_width"):
        bp.erp.waveform(two, picks=ROI, line_wdth=2.0)
    with pytest.raises(TypeError, match=r"picks"):
        bp.erp.waveform(two, pikcs=ROI)


@pytest.mark.parametrize("by", [None, "electrode"])
def test_linestyles_by_name_as_in_mne(by):
    two = {k: v for k, v in bp.datasets.n170_average().items() if k in ("Face", "Car")}
    picks = {"picks": "PO8"} if by is None else {"by": by}
    drawn = [
        [ln.get_linestyle() for ln in bp.erp.waveform(two, linestyles=ls, **picks).fig.findobj(plt.Line2D)]
        for ls in ({"Car": "--", "Face": ":"}, [":", "--"])
    ]
    assert drawn[0] == drawn[1] and ":" in drawn[0]
    with pytest.raises(ValueError, match="Cars"):
        bp.erp.waveform(two, linestyles={"Cars": "--"}, **picks)


def test_dir_is_clean_and_documented_in_api_rst():
    from pathlib import Path

    from brainplot._namespace import FIGURES

    api_text = (Path(__file__).resolve().parents[1] / "docs" / "manual" / "api.rst").read_text(encoding="utf-8")
    junk = {"os", "sys", "Any", "TYPE_CHECKING", "annotations", "partial", "import_module", "scoped_style"}
    pub_bp = [n for n in dir(bp) if not n.startswith("_")]
    assert not (set(pub_bp) & junk), f"dir(bp) contains internals: {set(pub_bp) & junk}"
    for n in pub_bp:
        obj = getattr(bp, n)
        assert getattr(obj, "__doc__", None) or n in ("COLOR_THEMES", "SELECTABLE_STYLE_PRESETS", "VISUAL_TONES"), n
        assert (
            n in api_text
            or n in FIGURES
            or n in ("ingest", "mosaic", "look", "compute", "plugins", "ppt", "datasets", "check_env")
        ), f"bp.{n} missing from api.rst"

    for domain in FIGURES:
        mod = getattr(bp, domain)
        pub = [n for n in dir(mod) if not n.startswith("_")]
        assert not (set(pub) & junk), f"dir(bp.{domain}) contains internals: {set(pub) & junk}"
        for n in pub:
            obj = getattr(mod, n)
            assert getattr(obj, "__doc__", None), f"bp.{domain}.{n} has no doc"
            assert n in api_text, f"bp.{domain}.{n} missing from api.rst"


def test_figure_doc_includes_parts_table_and_example():
    import ast
    import re

    from brainplot._namespace import FIGURES
    from brainplot._parts import _check_value, flat_names
    from brainplot._signature import entry

    for domain, names in FIGURES.items():
        for name in names:
            fig = entry(domain, name)
            if not fig:
                continue
            doc = getattr(getattr(bp, domain), name).__doc__ or ""
            assert "Parts" in doc and "parts=" in doc, f"{domain}.{name} missing Parts/parts= example"
            m = re.search(r"Style any part via ``parts=(\{.*?\})``", doc)
            assert m, f"{domain}.{name} missing parseable parts= example in docstring"
            parsed = ast.literal_eval(m.group(1))
            assert isinstance(parsed, dict) and parsed, f"{domain}.{name} example parsed empty"
            flat = flat_names(fig)
            for part, val in parsed.items():
                assert part in flat, f"{domain}.{name} example uses unknown part {part!r}"
                if isinstance(val, dict):
                    for prop, pval in val.items():
                        assert f"{part}_{prop}" in flat, f"{domain}.{name} example uses unknown {part}.{prop}"
                        _check_value(f"{domain}.{name}", prop, pval)
                else:
                    assert isinstance(val, bool)


def test_pyright_sees_real_types_and_catches_bad_calls(tmp_path):
    from pathlib import Path
    import shutil
    import subprocess
    import sys

    pyright = shutil.which("pyright")
    if not pyright:
        pytest.skip("pyright not installed")
    root = str(Path(__file__).resolve().parents[1])
    ok_file = tmp_path / "ok.py"
    ok_file.write_text(
        "import brainplot as bp\n"
        "ev = bp.datasets.n170_average()['Face']\n"
        "d = bp.erp.waveform(ev, picks='PO8', time_unit='ms', roi_label=True, style_mode='house')\n",
        encoding="utf-8",
    )
    bad_file = tmp_path / "bad.py"
    bad_file.write_text(
        "import brainplot as bp\n"
        "ev = bp.datasets.n170_average()['Face']\n"
        "bp.erp.waveform(ev, picks=3.5)\n"
        "bp.erp.waveform(ev, time_unit='min')\n"
        "bp.erp.waveform(ev, style_mode='ppt')\n",
        encoding="utf-8",
    )
    env = {**__import__("os").environ, "PYTHONPATH": root}
    res_ok = subprocess.run(
        [pyright, "--pythonpath", sys.executable, str(ok_file)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_ok.returncode == 0, f"Expected 0 pyright errors for valid call:\n{res_ok.stdout}\n{res_ok.stderr}"
    res_bad = subprocess.run(
        [pyright, "--pythonpath", sys.executable, str(bad_file)],
        capture_output=True,
        text=True,
        env=env,
    )
    assert res_bad.returncode != 0
    for line_no in (":3:", ":4:", ":5:"):
        assert line_no in res_bad.stdout, f"Expected pyright error on line {line_no}:\n{res_bad.stdout}"


def test_itc_rejects_baseline_and_mode():
    data = np.full((6, 12), 0.3)
    freqs = np.linspace(4.0, 20.0, 6)
    times = np.linspace(-0.2, 0.6, 12)
    # baseline=None and mode=None are allowed
    assert isinstance(bp.tfr.tfr(data, freqs=freqs, times=times, measure="itc", baseline=None), bp.Display)
    assert isinstance(bp.tfr.tfr(data, freqs=freqs, times=times, measure="itc", mode=None), bp.Display)
    for fn in (bp.tfr.tfr, bp.tfr.tfr_topomap):
        extra = (
            {"timefreqs": [(0.2, 10.0)], "info": bp.datasets.n170_average()["Face"].info}
            if fn is bp.tfr.tfr_topomap
            else {}
        )
        arr = np.full((28, 6, 12), 0.3) if fn is bp.tfr.tfr_topomap else data
        with pytest.raises(ValueError, match="ITC"):
            fn(arr, freqs=freqs, times=times, measure="itc", baseline=(-0.2, 0.0), **extra)
        with pytest.raises(ValueError, match="ITC"):
            fn(arr, freqs=freqs, times=times, measure="itc", mode="logratio", **extra)
        with pytest.raises(ValueError, match="ITC"):
            fn(arr, freqs=freqs, times=times, measure="itc", baseline=(-0.2, 0.0), mode="zscore", **extra)


def test_waveform_tfr_unit_and_baseline_labels():
    trials, _ = bp.datasets.n170_trials()
    ev = trials.average().pick(["PO8"])
    freqs = np.linspace(6.0, 20.0, 6)
    power = (
        trials.copy()
        .pick(["PO8"])
        .compute_tfr("morlet", freqs=freqs, n_cycles=freqs / 3.0, average=True, verbose=False)
    )

    # Without baseline or unit, colorbar says Power (not hardcoded dB)
    d_plain = bp.tfr.waveform_tfr(ev, power, picks="PO8")
    cb_plain = [ax for ax in d_plain.fig.axes if hasattr(ax, "_colorbar")][0]
    assert cb_plain.get_ylabel() == "Power"

    # Explicit unit wins
    d_unit = bp.tfr.waveform_tfr(ev, power, picks="PO8", unit="dB")
    cb_unit = [ax for ax in d_unit.fig.axes if hasattr(ax, "_colorbar")][0]
    assert "dB" in cb_unit.get_ylabel()

    # Baseline-corrected labels on bp.tfr.tfr and bp.tfr.waveform_tfr
    expected = {
        "logratio": "log10 ratio",
        "percent": "Change (fraction)",
        "zscore": "z",
        "zlogratio": "z",
        "ratio": "Ratio",
        "mean": "Power change",
    }
    for mode, label in expected.items():
        d_t = bp.tfr.tfr(power, picks="PO8", baseline=(-0.2, 0.0), mode=mode)
        cb_t = [ax for ax in d_t.fig.axes if hasattr(ax, "_colorbar")][0]
        assert cb_t.get_ylabel() == label, f"tfr mode={mode}: got {cb_t.get_ylabel()!r}"
        plt.close(d_t.fig)

    d_wt = bp.tfr.waveform_tfr(ev, power, picks="PO8", baseline=(-0.2, 0.0), mode="logratio")
    cb_wt = [ax for ax in d_wt.fig.axes if hasattr(ax, "_colorbar")][0]
    assert cb_wt.get_ylabel() == "log10 ratio"

    # Explicit unit overrides baseline label
    d_ov = bp.tfr.tfr(power, picks="PO8", baseline=(-0.2, 0.0), mode="logratio", unit="custom")
    cb_ov = [ax for ax in d_ov.fig.axes if hasattr(ax, "_colorbar")][0]
    assert "custom" in cb_ov.get_ylabel()


def test_tfr_topo_grid_rounds_ms_ticks():
    trials, _ = bp.datasets.n170_trials()
    freqs = np.linspace(6.0, 20.0, 6)
    power = trials.compute_tfr("morlet", freqs=freqs, n_cycles=freqs / 3.0, average=True, verbose=False)
    d = bp.tfr.tfr(power, by="electrode", baseline=(-0.2, 0.0), mode="logratio")
    scale_ax = [ax for ax in d.fig.axes if getattr(ax, "_brainplot_topo_scale", False)][0]
    labels = [t.get_text() for t in scale_ax.get_xticklabels()]
    assert labels == ["−199", "797 ms"], labels


def test_tfr_psd_aperiodic_accepts_mne_spectrum():
    trials, _ = bp.datasets.n170_trials()
    spec = trials.compute_psd(fmin=1, fmax=20, verbose=False)
    d_ep = bp.tfr.psd(spec, aperiodic=True)
    assert "µV²/Hz" in d_ep.ax.get_ylabel()
    d_avg = bp.tfr.psd(spec.average(), aperiodic=True)
    assert "µV²/Hz" in d_avg.ax.get_ylabel()
