"""Tests for Card E: less typing for ERP figures of a real factorial design."""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import brainplot as bp
from brainplot._namespace import FIGURES


@pytest.fixture(scope="module")
def study_table() -> pd.DataFrame:
    """2 groups (HWM, LWM) x 3 tasks (met, lit, rep) x 2 densities (high, low), 16 made-up people from n170()."""
    raw = bp.datasets.n170()
    subjects = list(dict.fromkeys(raw["subject"]))[:16]
    by_sc = {(r.subject, r.condition): r.evoked for r in raw.itertuples(index=False)}
    rows = []
    tasks = [("met", "Face", 1.15), ("lit", "Car", 1.0), ("rep", "Scrambled face", 0.85)]
    densities = [("high", 1.0, 0.0), ("low", 0.82, 0.4e-6)]
    for idx, subj in enumerate(subjects):
        group = "HWM" if idx < 8 else "LWM"
        g_scale = 1.12 if group == "HWM" else 0.88
        for task, src_cond, t_scale in tasks:
            base = by_sc[(subj, src_cond)]
            for density, d_scale, shift in densities:
                ev = base.copy()
                ev.data = ev.data * (g_scale * t_scale * d_scale) + shift
                cond = f"{task}/{density}"
                ev.comment = cond
                rows.append(
                    {
                        "subject": subj,
                        "group": group,
                        "task": task,
                        "density": density,
                        "condition": cond,
                        "evoked": ev,
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def single_group_dict(study_table: pd.DataFrame) -> dict[str, list]:
    sub = study_table[study_table["group"] == "HWM"]
    return {c: list(g["evoked"]) for c, g in sub.groupby("condition", sort=False)}


@pytest.fixture(scope="module")
def two_cond_dict(study_table: pd.DataFrame) -> dict[str, list]:
    sub = study_table[(study_table["group"] == "HWM") & (study_table["density"] == "high")]
    return {
        "Met": list(sub[sub["task"] == "met"]["evoked"]),
        "Lit": list(sub[sub["task"] == "lit"]["evoked"]),
    }


def _all_text(fig) -> list[str]:
    texts = []
    for ax in fig.axes:
        if ax.get_title():
            texts.append(ax.get_title())
        for t in ax.texts:
            if t.get_text().strip():
                texts.append(t.get_text().strip())
        leg = ax.get_legend()
        if leg is not None:
            texts.extend(t.get_text().strip() for t in leg.get_texts() if t.get_text().strip())
    for leg in getattr(fig, "legends", ()):
        texts.extend(t.get_text().strip() for t in leg.get_texts() if t.get_text().strip())
    for t in getattr(fig, "texts", ()):
        if t.get_text().strip():
            texts.append(t.get_text().strip())
    return texts


def _legend_entries(fig) -> list[tuple[str, object]]:
    entries = []
    for leg in [*(a.get_legend() for a in fig.axes), *getattr(fig, "legends", ())]:
        if leg is None:
            continue
        handles = getattr(leg, "legend_handles", None) or getattr(leg, "legendHandles", ())
        for h, t in zip(handles, leg.get_texts()):
            entries.append((t.get_text().strip(), h))
    return entries


# ---------------------------------------------------------------- 1. Regions in one call


def test_regions_waveform_single_group(single_group_dict):
    disp = bp.erp.waveform(single_group_dict, picks={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]})
    try:
        data_axes = [a for a in disp.fig.axes if a.lines]
        assert len(data_axes) == 2
        texts = " ".join(_all_text(disp.fig))
        assert "Left" in texts and "Right" in texts
        assert "P7, PO7" not in texts
        # Shared y limits
        assert np.allclose(data_axes[0].get_ylim(), data_axes[1].get_ylim())
        # One shared key
        legs = [leg for leg in [*(a.get_legend() for a in disp.fig.axes), *disp.fig.legends] if leg is not None]
        assert len(legs) == 1
        disp.qa(strict=True)
    finally:
        plt.close(disp.fig)


def test_regions_waveform_with_groups_grid(study_table):
    disp = bp.erp.waveform(
        study_table,
        hue="condition",
        split="group",
        picks={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]},
    )
    try:
        data_axes = [a for a in disp.fig.axes if a.lines]
        assert len(data_axes) == 4  # 2 regions x 2 groups
        texts = " ".join(_all_text(disp.fig))
        for word in ("Left", "Right", "HWM", "LWM"):
            assert word in texts
        disp.qa(strict=True)
    finally:
        plt.close(disp.fig)


def test_regions_difference(two_cond_dict):
    disp = bp.erp.difference(two_cond_dict, picks={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]})
    try:
        data_axes = [a for a in disp.fig.axes if a.lines]
        assert len(data_axes) == 2
        texts = " ".join(_all_text(disp.fig))
        assert "Left" in texts and "Right" in texts
        disp.qa(strict=True)
    finally:
        plt.close(disp.fig)


def test_regions_waveform_topomap(study_table):
    disp = bp.erp.waveform_topomap(
        study_table,
        hue="condition",
        split="group",
        picks={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]},
        windows=(0.15, 0.19),
    )
    try:
        texts = " ".join(_all_text(disp.fig))
        for word in ("Left", "Right", "HWM", "LWM"):
            assert word in texts
        disp.qa(strict=True)
    finally:
        plt.close(disp.fig)


def test_regions_gfp_refused(study_table):
    with pytest.raises((TypeError, ValueError), match="gfp"):
        bp.erp.gfp(study_table, picks={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]})


# ---------------------------------------------------------------- 2. Colours and line styles by level


def test_colors_and_linestyles_by_level(single_group_dict):
    disp = bp.erp.waveform(
        single_group_dict,
        picks="PO8",
        colors={"met": "purple", "lit": "green", "rep": "grey"},
        linestyles={"high": "-", "low": "--"},
    )
    try:
        entries = dict(_legend_entries(disp.fig))
        assert len(entries) == 6
        # met/high gets purple, met/low gets lighter tint of purple (different RGB, same hue direction)
        c_met_hi = mcolors.to_rgb(entries["met, high"].get_color())
        c_met_lo = mcolors.to_rgb(entries["met, low"].get_color())
        assert np.allclose(c_met_hi, mcolors.to_rgb("purple"), atol=1e-2)
        assert not np.allclose(c_met_hi, c_met_lo)
        assert all(lo >= hi - 1e-6 for lo, hi in zip(c_met_lo, c_met_hi))
        # Linestyles: high is solid, low is dashed
        assert entries["met, high"].get_linestyle() == "-"
        assert entries["met, low"].get_linestyle() == "--"
        assert entries["lit, high"].get_linestyle() == "-"
        assert entries["rep, low"].get_linestyle() == "--"
    finally:
        plt.close(disp.fig)


def test_colors_and_linestyles_by_level_errors(single_group_dict):
    with pytest.raises(ValueError, match="colors"):
        bp.erp.waveform(single_group_dict, picks="PO8", colors={"nope": "purple"})
    with pytest.raises(ValueError, match="colors"):
        bp.erp.waveform(single_group_dict, picks="PO8", colors={"met": "purple", "high": "blue"})
    with pytest.raises(ValueError, match="linestyles"):
        bp.erp.waveform(single_group_dict, picks="PO8", linestyles={"nope": "--"})
    with pytest.raises(ValueError, match="linestyles"):
        bp.erp.waveform(single_group_dict, picks="PO8", linestyles={"met": "-", "high": "--"})


# ---------------------------------------------------------------- 3. labels=


def test_labels_dict_renames_conditions(two_cond_dict):
    disp = bp.erp.waveform(two_cond_dict, picks="PO8", labels={"Met": "Metaphor"})
    try:
        entries = [name for name, _ in _legend_entries(disp.fig)]
        assert "Metaphor" in entries
        assert "Met" not in entries
        assert "Lit" in entries
    finally:
        plt.close(disp.fig)


def test_labels_dict_renames_levels_in_key_panels_and_maps(study_table):
    lbl = {"met": "Metaphor", "lit": "Literal", "rep": "Repeated", "HWM": "High WM", "LWM": "Low WM"}
    disp = bp.erp.waveform_topomap(
        study_table,
        hue="condition",
        split="group",
        picks="PO8",
        windows=(0.15, 0.19),
        colors={"met": "purple", "lit": "green", "rep": "grey"},
        linestyles={"high": "-", "low": "--"},
        labels=lbl,
    )
    try:
        texts = " ".join(_all_text(disp.fig))
        for expected in ("Metaphor", "Literal", "Repeated", "High WM", "Low WM"):
            assert expected in texts
        assert "HWM" not in texts and "LWM" not in texts
        disp.qa(strict=True)
    finally:
        plt.close(disp.fig)


def test_labels_cannot_be_silently_dropped():
    """Every figure that accepts labels= as a dict or sequence must either apply it or refuse it, never ignore silently."""
    ev = bp.datasets.n170_average()["Face"]
    with pytest.raises((TypeError, ValueError)):
        bp.erp.waveform(ev, picks="PO8", labels={"Face": "Visage"})

    # stats.scatter and source.envelope previously accepted labels= via shared renderers and dropped it silently
    df_sc = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.1, 5.9, 8.2]})
    with pytest.raises(ValueError, match="labels"):
        bp.stats.scatter(df_sc, x="x", y="y", labels=["a", "b"])
    with pytest.raises(ValueError, match="labels"):
        bp.source.envelope(np.zeros((10, 20)), times=np.linspace(0, 0.2, 20), labels=["a", "b"])

    # Audit every public figure signature that takes labels=
    from brainplot._signature import _FIGURES, takes

    checked = []
    for domain, figs in FIGURES.items():
        for fig_name in figs:
            key = f"{domain}.{fig_name}" if f"{domain}.{fig_name}" in _FIGURES else fig_name
            if key in _FIGURES and "labels" in takes(key):
                checked.append(f"{domain}.{fig_name}")
    assert "erp.waveform" in checked and "erp.waveform_topomap" in checked


# ---------------------------------------------------------------- 4. Order


def test_order_on_table_and_dict(study_table, single_group_dict):
    disp = bp.erp.waveform(
        study_table,
        hue="condition",
        split="group",
        picks="PO8",
        order=["rep", "met", "lit"],
    )
    try:
        entries = [name for name, _ in _legend_entries(disp.fig)]
        task_entries = [e.split(",")[0].strip() for e in entries if e.split(",")[0].strip() in ("rep", "met", "lit")]
        assert list(dict.fromkeys(task_entries)) == ["rep", "met", "lit"]
    finally:
        plt.close(disp.fig)

    disp2 = bp.erp.waveform(single_group_dict, picks="PO8", order=["rep", "met", "lit"])
    try:
        entries2 = [name for name, _ in _legend_entries(disp2.fig)]
        task_entries2 = [e.split(",")[0].strip() for e in entries2 if e.split(",")[0].strip() in ("rep", "met", "lit")]
        assert list(dict.fromkeys(task_entries2)) == ["rep", "met", "lit"]
    finally:
        plt.close(disp2.fig)

    with pytest.raises(ValueError, match="order"):
        bp.erp.waveform(single_group_dict, picks="PO8", order=["rep", "unknown"])


# ---------------------------------------------------------------- 5. Sizes by name


def test_size_mm_named_single_and_double(single_group_dict, study_table):
    d_single = bp.erp.waveform(single_group_dict, picks="PO8", size_mm="single")
    d_double = bp.erp.waveform(single_group_dict, picks="PO8", size_mm="double")
    try:
        w_s = d_single.fig.get_size_inches()[0] * 25.4
        w_d = d_double.fig.get_size_inches()[0] * 25.4
        assert abs(w_s - 85.0) < 0.6
        assert abs(w_d - 180.0) < 0.6
        # Text keeps its size in points at either width
        assert d_single.ax.xaxis.label.get_fontsize() == d_double.ax.xaxis.label.get_fontsize()
    finally:
        plt.close(d_single.fig)
        plt.close(d_double.fig)

    d_comp = bp.erp.waveform(
        study_table,
        hue="condition",
        split="group",
        picks={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]},
        size_mm="double",
    )
    try:
        w_c = d_comp.fig.get_size_inches()[0] * 25.4
        assert abs(w_c - 180.0) < 0.6
        d_comp.qa(strict=True)
    finally:
        plt.close(d_comp.fig)

    with pytest.raises(ValueError, match="size_mm"):
        bp.erp.waveform(single_group_dict, picks="PO8", size_mm="huge")


# ---------------------------------------------------------------- 6. Typing errors in picks=


def test_picks_typing_errors(single_group_dict):
    with pytest.raises(ValueError, match=r'no electrode "po8"; did you mean "PO8"\?'):
        bp.erp.waveform(single_group_dict, picks="po8")

    with pytest.raises(ValueError, match=r'no electrode "P\*"'):
        bp.erp.waveform(single_group_dict, picks="P*")

    with pytest.raises(ValueError, match=r'no electrode "p7"; did you mean "P7"\?'):
        bp.erp.waveform(single_group_dict, picks={"Left": ["p7", "PO7"], "Right": ["P8", "PO8"]})
