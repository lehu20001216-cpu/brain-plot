"""Tests for bp.erp.waveform_topomap_bar: known-answer bars/dots, colours, invert_y, windows, errors, bads, designs."""

from __future__ import annotations

import matplotlib
import mne
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb

matplotlib.use("Agg")

import brainplot as bp

NAMES = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 PO7 PO8 O1 Oz O2".split()
BUILTIN = mne.channels.get_builtin_montages()
MONTAGE = "colin27_1005" if "colin27_1005" in BUILTIN else "standard_1005"


def _info(bads: list[str] | None = None) -> mne.Info:
    info = mne.create_info(NAMES, 200.0, "eeg").set_montage(MONTAGE)
    if bads:
        info["bads"] = list(bads)
    return info


def _make_known_evokeds(
    n_subj: int = 6,
    *,
    bads: list[str] | None = None,
    bad_scale: float = 1.0,
) -> tuple[dict[str, list[mne.EvokedArray]], dict[str, dict[str, np.ndarray]]]:
    """Build synthetic per-person Evokeds with exact known window means at PO7/PO8."""
    times = np.arange(-0.1, 0.4, 0.005)  # 200 Hz, 100 samples
    info = _info(bads=bads)
    p1_mask = (times >= 0.08 - 1e-9) & (times <= 0.11 + 1e-9)
    n170_mask = (times >= 0.11 - 1e-9) & (times <= 0.15 + 1e-9)
    # Disjoint sample masks for exact known amplitudes
    p1_only = (times >= 0.08 - 1e-9) & (times < 0.11 - 1e-9)
    n170_only = (times >= 0.11 - 1e-9) & (times <= 0.15 + 1e-9)

    # Exact per-subject values in µV
    expected = {
        "P1": {
            "Face": np.array([1.2, 2.0, 2.8, 1.6, 2.4, 3.2][:n_subj], dtype=float),
            "Car": np.array([0.8, 1.4, 1.0, 1.8, 1.2, 1.6][:n_subj], dtype=float),
        },
        "N170": {
            "Face": np.array([-5.0, -4.2, -6.0, -3.8, -5.4, -4.6][:n_subj], dtype=float),
            "Car": np.array([-1.5, -2.0, -1.0, -2.5, -1.8, -1.2][:n_subj], dtype=float),
        },
    }
    idx_po7 = NAMES.index("PO7")
    idx_po8 = NAMES.index("PO8")

    data: dict[str, list[mne.EvokedArray]] = {"Face": [], "Car": []}
    for cond_i, cond in enumerate(("Face", "Car")):
        for s in range(n_subj):
            arr = np.zeros((len(NAMES), len(times)), dtype=float)
            # Small smooth background on other channels for non-degenerate topomaps
            for ch_i in range(len(NAMES)):
                arr[ch_i] = (0.3 + 0.05 * ch_i + 0.1 * cond_i) * np.sin(10.0 * times) * 1e-6
            # Set PO7 and PO8 so their mean over [PO7, PO8] equals the exact known values
            # (with a slight offset between PO7 and PO8 that cancels on averaging)
            p1_v = expected["P1"][cond][s] * 1e-6
            n170_v = expected["N170"][cond][s] * 1e-6
            arr[idx_po7, p1_only] = p1_v + 0.2e-6
            arr[idx_po8, p1_only] = p1_v - 0.2e-6
            arr[idx_po7, n170_only] = n170_v - 0.3e-6
            arr[idx_po8, n170_only] = n170_v + 0.3e-6
            # Set boundary sample 0.11 to n170_v; recompute exact expected mean over closed [0.08, 0.11] and [0.11, 0.15]
            if bads:
                for b in bads:
                    arr[NAMES.index(b)] *= bad_scale
            ev = mne.EvokedArray(arr, info.copy(), tmin=float(times[0]), nave=20, comment=cond, verbose="ERROR")
            data[cond].append(ev)

    # Compute exact expected means over the closed intervals on [PO7, PO8]
    exact: dict[str, dict[str, np.ndarray]] = {"P1": {}, "N170": {}}
    for cond in ("Face", "Car"):
        exact["P1"][cond] = np.array(
            [ev.data[[idx_po7, idx_po8]][:, p1_mask].mean() * 1e6 for ev in data[cond]], dtype=float
        )
        exact["N170"][cond] = np.array(
            [ev.data[[idx_po7, idx_po8]][:, n170_mask].mean() * 1e6 for ev in data[cond]], dtype=float
        )
    return data, exact


def _bar_axes(disp) -> list:
    """Return axes in Display that hold bar containers."""
    return [ax for ax in disp.fig.axes if any(getattr(p, "_brainplot_part", None) == "bar" for p in ax.patches)]


def _wave_axes(disp) -> list:
    """Return axes in Display that hold ERP waveform lines (excluding topomap and bar axes)."""
    bars = set(_bar_axes(disp))
    out = []
    for ax in disp.fig.axes:
        if ax in bars:
            continue
        if any(getattr(ln, "_brainplot_part", None) == "line" for ln in ax.lines):
            out.append(ax)
    return out


def test_known_answer_bars_dots_waveform_and_colors():
    data, exact = _make_known_evokeds()
    disp = bp.erp.waveform_topomap_bar(
        data,
        picks=["PO7", "PO8"],
        windows={"P1": (0.08, 0.11), "N170": (0.11, 0.15)},
    )
    try:
        assert disp.qa()["fail_count"] == 0, disp.qa()
        # Width <= 180 mm (C8)
        assert disp.fig.get_figwidth() * 25.4 <= 180.5

        waves = _wave_axes(disp)
        bars = _bar_axes(disp)
        assert len(waves) == 1
        assert len(bars) == 2

        wave_ax = waves[0]
        # No error band and no shaded window by default (U7)
        assert not [c for c in wave_ax.collections if getattr(c, "_brainplot_part", None) == "band"]
        assert not [p for p in wave_ax.patches if getattr(p, "_brainplot_part", None) == "window"]

        # Waveform curves match grand average over the exact same people and electrodes
        wave_lines = [ln for ln in wave_ax.lines if getattr(ln, "_brainplot_part", None) == "line"]
        assert len(wave_lines) == 2
        idx_roi = [NAMES.index("PO7"), NAMES.index("PO8")]
        wave_colors = {}
        for cond, ln in zip(("Face", "Car"), wave_lines):
            expected_curve = np.mean([ev.data[idx_roi].mean(axis=0) * 1e6 for ev in data[cond]], axis=0)
            np.testing.assert_allclose(ln.get_ydata(), expected_curve, rtol=1e-5, atol=1e-5)
            wave_colors[cond] = to_rgb(ln.get_color())

        # Check each bar panel: ylabel, bar heights, start at 0, dots, colors, no legend inside
        for bar_ax, comp in zip(bars, ("P1", "N170")):
            assert bar_ax.get_ylabel() == f"{comp} (µV)"
            assert bar_ax.get_legend() is None
            patches = [p for p in bar_ax.patches if getattr(p, "_brainplot_part", None) == "bar"]
            assert len(patches) == 2
            for cond, patch in zip(("Face", "Car"), patches):
                assert patch.get_y() == pytest.approx(0.0)
                assert patch.get_height() == pytest.approx(float(np.mean(exact[comp][cond])), rel=1e-5, abs=1e-5)
                assert to_rgb(patch.get_edgecolor()) == pytest.approx(wave_colors[cond], abs=1e-3)
            # Negative component hangs down when invert_y is False
            if comp == "N170":
                assert all(p.get_height() < 0 for p in patches)
                lo, hi = bar_ax.get_ylim()
                assert lo < hi

            # Dots match exact per-person values
            dots = [c for c in bar_ax.collections if getattr(c, "_brainplot_part", None) == "point"]
            assert len(dots) == 2
            for cond, coll in zip(("Face", "Car"), dots):
                ys = np.sort(coll.get_offsets()[:, 1])
                np.testing.assert_allclose(ys, np.sort(exact[comp][cond]), rtol=1e-5, atol=1e-5)
    finally:
        disp.close()


def test_invert_y_flips_waveform_and_bars():
    data, _ = _make_known_evokeds()
    disp = bp.erp.waveform_topomap_bar(
        data,
        picks=["PO7", "PO8"],
        windows={"P1": (0.08, 0.11), "N170": (0.11, 0.15)},
        invert_y=True,
    )
    try:
        waves = _wave_axes(disp)
        bars = _bar_axes(disp)
        assert len(waves) == 1 and len(bars) == 2
        assert waves[0].get_ylim()[0] > waves[0].get_ylim()[1]
        for bar_ax in bars:
            assert bar_ax.get_ylim()[0] > bar_ax.get_ylim()[1]
    finally:
        disp.close()


def test_dict_and_tuple_windows_and_shared_dict_on_waveform_topomap():
    data, _ = _make_known_evokeds()
    # Unnamed single tuple window -> ylabel uses ms span
    d_tuple = bp.erp.waveform_topomap_bar(data, picks="PO8", windows=(0.11, 0.15))
    try:
        bars = _bar_axes(d_tuple)
        assert len(bars) == 1
        assert bars[0].get_ylabel() == "110–150 ms (µV)"
    finally:
        d_tuple.close()

    # List of 3-tuples
    d_list = bp.erp.waveform_topomap_bar(data, picks="PO8", windows=[(0.08, 0.11, "P1"), (0.11, 0.15, "N170")])
    try:
        assert [ax.get_ylabel() for ax in _bar_axes(d_list)] == ["P1 (µV)", "N170 (µV)"]
    finally:
        d_list.close()

    # Shared dict windows also works on bp.erp.waveform_topomap
    means = {k: mne.grand_average(v) for k, v in data.items()}
    d_wt = bp.erp.waveform_topomap(means, picks="PO8", windows={"P1": (0.08, 0.11), "N170": (0.11, 0.15)})
    try:
        assert d_wt.qa()["fail_count"] == 0, d_wt.qa()
    finally:
        d_wt.close()


def test_data_alone_auto_defaults(capsys):
    data, _ = _make_known_evokeds()
    disp = bp.erp.waveform_topomap_bar(data)
    try:
        out = capsys.readouterr().out
        assert "Chosen for you:" in out
        assert disp.qa()["fail_count"] == 0, disp.qa()
    finally:
        disp.close()


def test_single_evoked_per_condition_errors():
    data, _ = _make_known_evokeds()
    means = {k: mne.grand_average(v) for k, v in data.items()}
    with pytest.raises(ValueError) as exc_info:
        bp.erp.waveform_topomap_bar(means, picks="PO8", windows=(0.11, 0.15))
    msg = str(exc_info.value)
    assert "waveform_topomap_bar" in msg
    assert "waveform_topomap" in msg

    one_each = {k: [v[0]] for k, v in data.items()}
    with pytest.raises(ValueError) as exc_info2:
        bp.erp.waveform_topomap_bar(one_each, picks="PO8", windows=(0.11, 0.15))
    msg2 = str(exc_info2.value)
    assert "waveform_topomap_bar" in msg2
    assert "waveform_topomap" in msg2


def test_window_outside_epoch_errors():
    data, _ = _make_known_evokeds()
    with pytest.raises(ValueError, match="no sample"):
        bp.erp.waveform_topomap_bar(data, picks="PO8", windows=(5.0, 6.0))


def test_bad_channels_behave_as_in_waveform():
    # 1) Bad channel excluded under picks="eeg", combine="mean"
    d1, _ = _make_known_evokeds(bads=["PO8"], bad_scale=1.0)
    d50, _ = _make_known_evokeds(bads=["PO8"], bad_scale=50.0)
    f1 = bp.erp.waveform_topomap_bar(d1, picks="eeg", combine="mean", windows=(0.11, 0.15))
    f50 = bp.erp.waveform_topomap_bar(d50, picks="eeg", combine="mean", windows=(0.11, 0.15))
    try:
        b1 = [p.get_height() for p in _bar_axes(f1)[0].patches if getattr(p, "_brainplot_part", None) == "bar"]
        b50 = [p.get_height() for p in _bar_axes(f50)[0].patches if getattr(p, "_brainplot_part", None) == "bar"]
        np.testing.assert_allclose(b1, b50, rtol=1e-6, atol=1e-6)
    finally:
        f1.close()
        f50.close()

    # 2) Bad channel explicitly named in picks stays as in MNE/waveform
    f_named = bp.erp.waveform_topomap_bar(d1, picks=["PO8"], windows=(0.11, 0.15))
    try:
        bar_ax = _bar_axes(f_named)[0]
        patches = [p for p in bar_ax.patches if getattr(p, "_brainplot_part", None) == "bar"]
        idx_po8 = NAMES.index("PO8")
        times = d1["Face"][0].times
        w_mask = (times >= 0.11 - 1e-9) & (times <= 0.15 + 1e-9)
        for cond, patch in zip(("Face", "Car"), patches):
            exp = float(np.mean([ev.data[idx_po8, w_mask].mean() * 1e6 for ev in d1[cond]]))
            assert patch.get_height() == pytest.approx(exp, rel=1e-5, abs=1e-5)
    finally:
        f_named.close()


def test_table_groups_and_crossed_2x2_and_save_svg_text(tmp_path):
    data, _ = _make_known_evokeds(n_subj=6)
    rows = []
    for cond, evs in data.items():
        for i, ev in enumerate(evs):
            rows.append(
                {"subject": f"sub-{i + 1:02d}", "group": "Young" if i < 3 else "Older", "condition": cond, "evoked": ev}
            )
    table = pd.DataFrame(rows)

    # Table with 2 groups (auto-split by group)
    d_grp = bp.erp.waveform_topomap_bar(table, picks="PO8", windows={"N170": (0.11, 0.15)})
    try:
        assert d_grp.qa()["fail_count"] == 0, d_grp.qa()
    finally:
        d_grp.close()

    # 2x2 crossed design
    crossed = {
        "Face/Intact": data["Face"],
        "Car/Intact": data["Car"],
        "Face/Scrambled": [ev.copy() for ev in data["Face"]],
        "Car/Scrambled": [ev.copy() for ev in data["Car"]],
    }
    d_2x2 = bp.erp.waveform_topomap_bar(crossed, picks="PO8", windows={"N170": (0.11, 0.15)})
    try:
        assert d_2x2.qa()["fail_count"] == 0, d_2x2.qa()
        for ext in ("png", "pdf", "svg"):
            out = tmp_path / f"wtb.{ext}"
            d_2x2.save(out)
            assert out.exists() and out.stat().st_size > 0
        svg_text = (tmp_path / "wtb.svg").read_text(encoding="utf-8")
        assert "<text" in svg_text
    finally:
        d_2x2.close()
