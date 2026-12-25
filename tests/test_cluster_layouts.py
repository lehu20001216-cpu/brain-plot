"""Tests for the two cluster layouts: ``columns`` (raster_topomap dict) and ``waves`` (topomap_waveform)."""

from __future__ import annotations

import warnings

import mne
import numpy as np
import pytest

import brainplot as bp


# --------------------------------------------------------------------------- helpers


def _make_info(n_channels: int = 19) -> mne.Info:
    montage = mne.channels.make_standard_montage("biosemi64")
    # Pick a clean 10-20 subset with Left, Midline (1/2/z), and Right electrodes
    if n_channels == 19:
        names = [
            "Fp1",
            "Fp2",
            "F7",
            "F3",
            "Fz",
            "F4",
            "F8",
            "T7",
            "C3",
            "Cz",
            "C4",
            "T8",
            "P7",
            "P3",
            "Pz",
            "P4",
            "P8",
            "O1",
            "O2",
        ]
    else:
        names = list(montage.ch_names[:n_channels])
    info = mne.create_info(names, sfreq=250.0, ch_types="eeg")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        info.set_montage(montage)
    return info


def _make_evokeds(info: mne.Info, times: np.ndarray, n_subj: int = 6, seed: int = 0):
    rng = np.random.default_rng(seed)
    n_ch, n_t = len(info["ch_names"]), len(times)
    face_list, car_list = [], []
    # Base ERP + planted difference on P7, P8, O1, O2, P3, P4 around 0.11..0.15 s
    base = 2e-6 * np.sin(2 * np.pi * 5.0 * times)
    diff_win = np.exp(-0.5 * ((times - 0.132) / 0.015) ** 2)
    target_chs = {"P8": -5e-6, "P7": -4.5e-6, "O2": -4e-6, "O1": -3.5e-6, "P4": -3e-6, "P3": -2.5e-6}
    for _ in range(n_subj):
        a = np.tile(base, (n_ch, 1)) + rng.normal(0, 0.4e-6, (n_ch, n_t))
        b = np.tile(base, (n_ch, 1)) + rng.normal(0, 0.4e-6, (n_ch, n_t))
        for ch, amp in target_chs.items():
            if ch in info["ch_names"]:
                idx = info["ch_names"].index(ch)
                a[idx] += amp * diff_win
        face_list.append(mne.EvokedArray(a, info.copy(), tmin=float(times[0]), verbose=False))
        car_list.append(mne.EvokedArray(b, info.copy(), tmin=float(times[0]), verbose=False))
    return face_list, car_list


def _planted_cluster_result(
    info: mne.Info,
    times: np.ndarray,
    *,
    out_type: str = "mask",
    n_perm: int = 200,
    p_val: float = 0.005,
):
    """Build a synthetic MNE 4-tuple (t_obs, clusters, p_values, h0) with known peak, window, channels, and top-6."""
    n_t, n_ch = len(times), len(info["ch_names"])
    t_obs = np.zeros((n_t, n_ch), dtype=float)
    # Cluster spans 0.100..0.148 s (so peak at 0.140 s -> peak ± 25 ms = 0.115..0.165 clipped to 0.115..0.148 s!)
    t_mask = (times >= 0.100 - 1e-9) & (times <= 0.148 + 1e-9)
    t_inds = np.flatnonzero(t_mask)
    peak_idx = int(np.argmin(np.abs(times - 0.140)))
    # 8 channels in the cluster with strictly decreasing summed |t| so top-6 is unambiguous
    clu_ch_names = ["P8", "P7", "O2", "O1", "P4", "P3", "Pz", "Cz"]
    weights = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]
    ch_inds = [info["ch_names"].index(c) for c in clu_ch_names]

    cmask = np.zeros((n_t, n_ch), dtype=bool)
    for w, ci in zip(weights, ch_inds):
        cmask[t_inds, ci] = True
        t_obs[t_inds, ci] = -w
        t_obs[peak_idx, ci] = -w * 3.0  # unambiguous peak at 0.140 s

    if out_type == "mask":
        clusters = [cmask]
    elif out_type == "indices":
        clusters = [np.where(cmask)]
    else:
        raise ValueError(out_type)
    p_values = np.array([p_val], dtype=float)
    h0 = np.ones(n_perm, dtype=float)
    return (
        (t_obs, clusters, p_values, h0),
        clu_ch_names[:6],
        float(times[peak_idx]),
        (float(times[t_inds[0]]), float(times[t_inds[-1]])),
    )


def _all_texts(fig) -> list[str]:
    texts = [t.get_text() for t in fig.texts if t.get_text()]
    for ax in fig.axes:
        if ax.get_title():
            texts.append(ax.get_title())
        for t in ax.texts:
            if t.get_text():
                texts.append(t.get_text())
    return texts


def _fig_rgba(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba()).copy()


# --------------------------------------------------------------------------- A1: columns


class TestColumnsLayout:
    def test_three_contrasts_with_empty_and_out_types_match(self):
        info = _make_info(19)
        times = np.linspace(-0.1, 0.5, 151)
        res_mask, _, _, _ = _planted_cluster_result(info, times, out_type="mask")
        res_idx, _, _, _ = _planted_cluster_result(info, times, out_type="indices")
        # Contrast with no significant cluster (real sub-threshold t-values, no cluster)
        t_empty = np.random.default_rng(7).normal(0.0, 0.9, (len(times), len(info["ch_names"])))
        res_none = (t_empty, [], np.array([], dtype=float), np.ones(100))

        d_mask = bp.stats.raster_topomap(
            {"Face vs Car": res_mask, "Alt vs Base": res_mask, "Null": res_none},
            times=times,
            info=info,
            alpha=0.05,
        )
        d_idx = bp.stats.raster_topomap(
            {"Face vs Car": res_idx, "Alt vs Base": res_idx, "Null": res_none},
            times=times,
            info=info,
            alpha=0.05,
        )
        d_mask.qa(strict=True)
        assert np.array_equal(_fig_rgba(d_mask.fig), _fig_rgba(d_idx.fig))
        joined = "\n".join(_all_texts(d_mask.fig))
        assert "no significant cluster" in joined.lower()
        assert "Face vs Car" in joined
        assert "Null" in joined
        # 3 contrasts * 8 topomaps = 24 topomap axes
        topo_axes = [ax for ax in d_mask.fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
        assert len(topo_axes) == 24
        # Automatic full-sentence caption + user caption= override
        cap = d_mask.caption()
        assert cap is not None
        assert "t-statistic" in cap and "p < 0.05" in cap and "white dots" in cap and "Null" in cap
        d_custom = bp.stats.raster_topomap(
            {"Face vs Car": res_mask}, times=times, info=info, caption="Custom col caption."
        )
        assert d_custom.caption() == "Custom col caption."

    def test_equal_row_height_in_mm_across_hemispheres(self):
        info = _make_info(19)
        times = np.linspace(-0.1, 0.5, 121)
        res, _, _, _ = _planted_cluster_result(info, times, out_type="mask")
        disp = bp.stats.raster_topomap({"Face vs Car": res}, times=times, info=info)
        disp.qa(strict=True)
        # Find the 3 hemisphere raster axes (have imshow image and are not topomaps/colorbars)
        raster_axes = [
            ax
            for ax in disp.fig.axes
            if ax.images and not getattr(ax, "_brainplot_is_topomap", False) and not hasattr(ax, "_colorbar")
        ]
        assert len(raster_axes) == 3
        fig_h_mm = disp.fig.get_figheight() * 25.4
        row_heights = [ax.get_position().height * fig_h_mm / ax.images[0].get_array().shape[0] for ax in raster_axes]
        assert np.allclose(row_heights, row_heights[0], rtol=1e-2)

    def test_hemisphere_grouping_z_midline_odd_left_even_right_and_position_fallback(self):
        from brainplot._render.cluster_layouts import _hemisphere_groups

        names = ["Fp1", "C1", "O2", "Cz", "SideL"]
        # Coords (x, y): SideL has no digit/z and sits on the left (x = -0.06)
        coords = np.array(
            [
                [-0.03, 0.08],  # Fp1 -> Left (odd)
                [-0.02, 0.00],  # C1  -> Left (odd)
                [0.03, -0.08],  # O2  -> Right (even)
                [0.00, 0.00],  # Cz  -> Midline (ends in z)
                [-0.06, 0.02],  # SideL -> Left (by position)
            ],
            dtype=float,
        )
        groups = dict(_hemisphere_groups(names, coords))
        assert [names[i] for i in groups["Left"]] == ["Fp1", "SideL", "C1"]
        assert [names[i] for i in groups["Midline"]] == ["Cz"]
        assert [names[i] for i in groups["Right"]] == ["O2"]

    def test_plain_arrays_with_mask_dict_and_f_statistic_and_windows(self):
        info = _make_info(19)
        times = np.linspace(0.0, 0.4, 101)
        arr = np.abs(np.random.default_rng(1).normal(1.5, 0.5, (len(info["ch_names"]), len(times))))
        sig = np.zeros_like(arr, dtype=bool)
        sig[:4, 25:50] = True
        disp = bp.stats.raster_topomap(
            {"Main Effect": arr, "Interaction": arr * 0.5},
            times=times,
            info=info,
            mask={"Main Effect": sig, "Interaction": np.zeros_like(sig)},
            statistic="F",
            windows=[(0.05, 0.15), (0.15, 0.25), (0.25, 0.35)],
        )
        disp.qa(strict=True)
        topo_axes = [ax for ax in disp.fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
        assert len(topo_axes) == 6  # 2 contrasts * 3 windows
        # F-statistic scale is unsigned (vmin == 0)
        for ax in topo_axes:
            vmin, vmax = ax.images[0].get_clim()
            assert vmin == pytest.approx(0.0)
            assert vmax > 0.0

    def test_errors_more_than_three_contrasts_and_wrong_shapes(self):
        info = _make_info(19)
        times = np.linspace(0.0, 0.4, 81)
        res, _, _, _ = _planted_cluster_result(info, times)
        with pytest.raises(ValueError, match="raster_topomap"):
            bp.stats.raster_topomap({"A": res, "B": res, "C": res, "D": res}, times=times, info=info)
        with pytest.raises(ValueError, match="raster_topomap"):
            bp.stats.raster_topomap({}, times=times, info=info)
        bad_arr = np.zeros((5, 10))
        with pytest.raises(ValueError, match="raster_topomap"):
            bp.stats.raster_topomap({"Bad": bad_arr}, times=times, info=info)

    def test_save_png_pdf_svg_text_stays_text(self, tmp_path):
        info = _make_info(19)
        times = np.linspace(-0.1, 0.4, 101)
        res, _, _, _ = _planted_cluster_result(info, times)
        disp = bp.stats.raster_topomap({"Face vs Car": res}, times=times, info=info)
        for ext in ("png", "pdf", "svg"):
            out = tmp_path / f"columns.{ext}"
            disp.save(out)
            assert out.exists() and out.stat().st_size > 0
        svg_text = (tmp_path / "columns.svg").read_text(encoding="utf-8")
        assert "<text" in svg_text


# --------------------------------------------------------------------------- A2: waves


class TestWavesLayout:
    def test_planted_cluster_known_answers_and_out_types_match(self, capsys):
        info = _make_info(19)
        times = np.linspace(-0.1, 0.4, 126)  # 4 ms step -> 0.100, 0.140, 0.148 exact
        face, car = _make_evokeds(info, times, n_subj=6)
        res_mask, expected_top6, peak_s, (t0, t1) = _planted_cluster_result(
            info, times, out_type="mask", n_perm=200, p_val=0.005
        )
        res_idx, _, _, _ = _planted_cluster_result(info, times, out_type="indices", n_perm=200, p_val=0.005)

        d_mask = bp.stats.topomap_waveform(res_mask, conditions={"Face": face, "Car": car}, alpha=0.05)
        captured = capsys.readouterr().out
        for ch in expected_top6:
            assert ch in captured

        d_idx = bp.stats.topomap_waveform(res_idx, conditions={"Face": face, "Car": car}, alpha=0.05)
        d_mask.qa(strict=True)
        assert np.array_equal(_fig_rgba(d_mask.fig), _fig_rgba(d_idx.fig))

        joined = "\n".join(_all_texts(d_mask.fig))
        assert f"Cluster 1: {t0 * 1000:.0f}–{t1 * 1000:.0f} ms, p < 0.005, 8 channels" in joined
        assert f"peak {peak_s * 1000:.0f} ms" in joined
        # Positive up by default
        wf_axes = [
            ax
            for ax in d_mask.fig.axes
            if not getattr(ax, "_brainplot_is_topomap", False) and not hasattr(ax, "_colorbar")
        ]
        assert len(wf_axes) == 1
        assert not wf_axes[0].yaxis_inverted()
        # No error band by default (only 1 PolyCollection or Patch for cluster window, no fill_between PolyCollections)
        from matplotlib.collections import PolyCollection

        assert len([c for c in wf_axes[0].collections if isinstance(c, PolyCollection)]) == 0
        # Automatic full-sentence caption (no band mentioned when ci=None) + user caption= override
        cap = d_mask.caption()
        assert cap is not None
        assert "Face minus Car" in cap and "µV" in cap and "±25 ms" in cap
        assert "Black dots: electrodes averaged in the waveforms" in cap
        assert "white dots" not in cap
        assert "200 permutations" in cap and "Sassenhagen & Draschkow, 2019" in cap
        assert "shaded bands" not in cap
        for ch in expected_top6:
            assert ch in cap
        d_custom = bp.stats.topomap_waveform(
            res_mask, conditions={"Face": face, "Car": car}, caption="Custom wave caption."
        )
        assert d_custom.caption() == "Custom wave caption."
        # One kind of dot: the electrodes of the waveform
        topo_ax = [ax for ax in d_mask.fig.axes if getattr(ax, "_brainplot_is_topomap", False)][0]
        black_pts = [ln for ln in topo_ax.lines if ln.get_marker() == "o" and ln.get_markerfacecolor() == "black"]
        white_pts = [ln for ln in topo_ax.lines if ln.get_marker() == "o" and ln.get_markerfacecolor() == "white"]
        assert len(black_pts) == 1 and len(black_pts[0].get_xdata()) == 6
        assert not white_pts

    def test_overlapping_clusters_keep_own_cells(self, capsys):
        info = _make_info(19)
        times = np.linspace(-0.1, 0.4, 126)
        face, car = _make_evokeds(info, times, n_subj=5)
        n_t, n_ch = len(times), len(info["ch_names"])
        t_obs = np.zeros((n_t, n_ch), dtype=float)

        # Cluster 1 (p=0.01): posterior channels P8, P7, O2, O1 at 0.100..0.200 s, peak at 0.120 s
        t_idx = np.flatnonzero((times >= 0.100 - 1e-9) & (times <= 0.200 + 1e-9))
        p1_idx = int(np.argmin(np.abs(times - 0.120)))
        p2_idx = int(np.argmin(np.abs(times - 0.180)))
        c1_chs = [info["ch_names"].index(c) for c in ("P8", "P7", "O2", "O1")]
        c2_chs = [info["ch_names"].index(c) for c in ("Fz", "Fp1", "Fp2", "F3")]

        m1 = np.zeros((n_t, n_ch), dtype=bool)
        m2 = np.zeros((n_t, n_ch), dtype=bool)
        for ci in c1_chs:
            m1[t_idx, ci] = True
            t_obs[t_idx, ci] = -2.0
            t_obs[p1_idx, ci] = -6.0
        for ci in c2_chs:
            m2[t_idx, ci] = True
            t_obs[t_idx, ci] = 3.0
            t_obs[p2_idx, ci] = 15.0  # much larger than cluster 1! Must NOT pull cluster 1's peak or picks!

        res = (t_obs, [m2, m1], np.array([0.02, 0.01]), np.ones(200))  # m1 has smaller p -> Cluster 1
        disp = bp.stats.topomap_waveform(res, conditions={"Face": face, "Car": car})
        disp.qa(strict=True)
        joined = "\n".join(_all_texts(disp.fig))
        assert "peak 120 ms" in joined
        assert "peak 180 ms" in joined
        assert "Cluster 1: 100–200 ms, p = 0.010, 4 channels" in joined
        assert "Cluster 2: 100–200 ms, p = 0.020, 4 channels" in joined

    def test_picks_ci_single_evoked_and_cropped_times(self):
        info = _make_info(19)
        epoch_times = np.linspace(-0.2, 0.6, 201)
        crop_mask = (epoch_times >= 0.0 - 1e-9) & (epoch_times <= 0.4 + 1e-9)
        stat_times = epoch_times[crop_mask]
        face, car = _make_evokeds(info, epoch_times, n_subj=6)
        res, _, _, _ = _planted_cluster_result(info, stat_times)

        # With picks and ci="se" and cropped times=
        disp = bp.stats.topomap_waveform(
            res,
            conditions={"Face": face, "Car": car},
            times=stat_times,
            picks=["PO8" if "PO8" in info["ch_names"] else "P8", "P7"],
            ci="se",
        )
        disp.qa(strict=True)
        wf_axes = [
            ax
            for ax in disp.fig.axes
            if not getattr(ax, "_brainplot_is_topomap", False) and not hasattr(ax, "_colorbar")
        ]
        # Whole epoch shown on waveform x-axis (U8)
        assert wf_axes[0].get_xlim()[0] == pytest.approx(epoch_times[0], abs=1e-3)
        assert wf_axes[0].get_xlim()[1] == pytest.approx(epoch_times[-1], abs=1e-3)
        assert "standard error of the mean" in (disp.caption() or "")

        # Single Evoked per condition works when ci=None
        d_one = bp.stats.topomap_waveform(
            res,
            conditions={"Face": face[0], "Car": car[0]},
            times=stat_times,
            picks={1: ["P8", "P7"]},
        )
        d_one.qa(strict=True)

    def test_more_than_six_clusters_pagination(self, capsys):
        info = _make_info(19)
        times = np.linspace(-0.1, 0.6, 176)
        face, car = _make_evokeds(info, times, n_subj=4)
        n_t, n_ch = len(times), len(info["ch_names"])
        t_obs = np.zeros((n_t, n_ch), dtype=float)
        clusters = []
        pvals = []
        for k in range(8):
            m = np.zeros((n_t, n_ch), dtype=bool)
            t0 = 10 + k * 18
            m[t0 : t0 + 12, k : k + 3] = True
            t_obs[m] = 3.0 + k
            clusters.append(m)
            pvals.append(0.005 + k * 0.002)
        res = (t_obs, clusters, np.array(pvals), np.ones(200))

        d1 = bp.stats.topomap_waveform(res, conditions={"Face": face, "Car": car})
        out = capsys.readouterr().out
        assert "7" in out and "8" in out
        d1.qa(strict=True)
        topo_axes = [ax for ax in d1.fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
        assert len(topo_axes) == 6

        d2 = bp.stats.topomap_waveform(res, conditions={"Face": face, "Car": car}, clusters=[7, 8])
        d2.qa(strict=True)
        topo_axes2 = [ax for ax in d2.fig.axes if getattr(ax, "_brainplot_is_topomap", False)]
        assert len(topo_axes2) == 2
        joined2 = "\n".join(_all_texts(d2.fig))
        assert "Cluster 7:" in joined2 and "Cluster 8:" in joined2

    def test_errors_union_mask_no_sig_and_mismatched_channels(self):
        info = _make_info(19)
        times = np.linspace(-0.1, 0.4, 126)
        face, car = _make_evokeds(info, times, n_subj=4)
        # Union mask rejected
        union_mask = np.zeros((len(times), len(info["ch_names"])), dtype=bool)
        with pytest.raises(ValueError, match="topomap_waveform"):
            bp.stats.topomap_waveform(union_mask, conditions={"Face": face, "Car": car})
        # No significant cluster rejected
        res_nosig = (np.zeros((len(times), len(info["ch_names"]))), [], np.array([]), np.ones(100))
        with pytest.raises(ValueError, match="topomap_waveform"):
            bp.stats.topomap_waveform(res_nosig, conditions={"Face": face, "Car": car})
        # Mismatched channels rejected
        res_ok, _, _, _ = _planted_cluster_result(info, times)
        car_drop = [ev.copy().drop_channels(["Cz"]) for ev in car]
        with pytest.raises(ValueError, match="topomap_waveform"):
            bp.stats.topomap_waveform(res_ok, conditions={"Face": face, "Car": car_drop})

    def test_save_png_pdf_svg_text_stays_text(self, tmp_path):
        info = _make_info(19)
        times = np.linspace(-0.1, 0.4, 126)
        face, car = _make_evokeds(info, times, n_subj=4)
        res, _, _, _ = _planted_cluster_result(info, times)
        disp = bp.stats.topomap_waveform(res, conditions={"Face": face, "Car": car})
        for ext in ("png", "pdf", "svg"):
            out = tmp_path / f"waves.{ext}"
            disp.save(out)
            assert out.exists() and out.stat().st_size > 0
        svg_text = (tmp_path / "waves.svg").read_text(encoding="utf-8")
        assert "<text" in svg_text
