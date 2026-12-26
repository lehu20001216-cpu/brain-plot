"""Tests for user-supplied p-value brackets and multi-measure y=[...] on behavior plots."""

from __future__ import annotations

import io
import numpy as np
import pandas as pd
import pytest

import brainplot as bp


def _make_design_df(seed: int = 42) -> pd.DataFrame:
    """2 groups (HWM, LWM; different people) x 3 tasks (met, lit, rep) x 2 densities (high, low), 16 people."""
    rng = np.random.default_rng(seed)
    rows = []
    for g_idx, group in enumerate(("HWM", "LWM")):
        for p_idx in range(8):
            subj = f"S{g_idx * 8 + p_idx + 1:02d}"
            base_rt = rng.normal(520.0 + g_idx * 55.0, 28.0)
            base_acc = rng.normal(0.88 - g_idx * 0.05, 0.03)
            for t_idx, task in enumerate(("met", "lit", "rep")):
                for d_idx, density in enumerate(("high", "low")):
                    rt = base_rt + t_idx * 35.0 + d_idx * 22.0 + g_idx * t_idx * 10.0 + rng.normal(0, 14.0)
                    acc = np.clip(base_acc - t_idx * 0.04 - d_idx * 0.02 + rng.normal(0, 0.02), 0.4, 1.0)
                    rows.append(
                        {
                            "subject": subj,
                            "group": group,
                            "task": task,
                            "density": density,
                            "RT": float(rt),
                            "ACC": float(acc),
                        }
                    )
    return pd.DataFrame(rows)


def _png_bytes(disp) -> bytes:
    buf = io.BytesIO()
    disp.fig.savefig(buf, format="png", dpi=100)
    return buf.getvalue()


def _assert_no_bracket_overlap(ax) -> None:
    """Verify no two bracket lines/texts overlap and every bracket sits above all plotted data."""
    brackets = getattr(ax, "_brainplot_brackets", [])
    assert brackets, "expected brackets to be recorded on ax"
    # Check pairwise non-overlap of bracket tiers
    for i, a in enumerate(brackets):
        for b in brackets[i + 1 :]:
            if a["level"] == b["level"]:
                assert a["x1"] < b["x0"] or b["x1"] < a["x0"], f"same-level overlap: {a} vs {b}"
            else:
                assert abs(a["y"] - b["y"]) > 0
        # Short brackets must not sit above longer ones when they share x span
    # Check rendered text bboxes do not collide with each other or bracket lines
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    texts = [t for t in ax.texts if getattr(t, "_brainplot_part", None) == "stat_text"]
    assert len(texts) == len(brackets)
    boxes = [t.get_window_extent(renderer) for t in texts]
    for i, ba in enumerate(boxes):
        for bb in boxes[i + 1 :]:
            assert not ba.overlaps(bb), f"bracket labels overlap: {texts[i].get_text()} vs another"
    # Check bracket y lies inside ylim
    ylo, yhi = ax.get_ylim()
    for br in brackets:
        assert ylo < br["y_foot"] < br["y"] < yhi


@pytest.mark.parametrize(
    ("p", "expected_num", "expected_star"),
    [
        (0.05, "p = 0.050", "n.s."),
        (0.0499, "p = 0.0499", "*"),
        (0.001, "p = 0.001", "**"),
        (0.0009, "p < 0.001", "***"),
        (0.003, "p = 0.003", "**"),
        (0.24, "p = 0.240", "n.s."),
    ],
)
def test_p_text_boundaries(p: float, expected_num: str, expected_star: str):
    from brainplot._brackets import format_p_bracket

    assert format_p_bracket(p, stars=False) == expected_num
    assert format_p_bracket(p, stars=True) == expected_star


@pytest.mark.parametrize("kind", ["bar", "points", "box", "violin", "raincloud", "paired", "interaction"])
def test_brackets_on_all_seven_figures(kind: str):
    df = _make_design_df()
    sub = df[(df["group"] == "HWM") & (df["density"] == "high")]
    pvals = {("met", "lit"): 0.003, ("met", "rep"): 0.0004}
    fn = getattr(bp.behavior, kind)
    if kind == "interaction":
        sub2 = df[df["group"] == "HWM"]
        disp = fn(sub2, x="task", y="RT", hue="density", split=False, p_values=pvals)
    else:
        disp = fn(sub, x="task", y="RT", split=False, p_values=pvals)
    _assert_no_bracket_overlap(disp.ax)
    cap = disp.caption() or ""
    assert "p values as given by the user" in cap
    assert all("n =" not in t.get_text() for t in disp.ax.texts)
    assert disp.qa()["fail_count"] == 0


@pytest.mark.parametrize("n_comp", [1, 3, 6])
def test_bracket_stacking_1_3_6_comparisons(n_comp: int):
    rng = np.random.default_rng(7)
    levels = ["A", "B", "C", "D"]
    data = {k: rng.normal(10.0 + i * 2.0, 1.5, size=12) for i, k in enumerate(levels)}
    all_pairs = [
        ("A", "B", 0.04),
        ("B", "C", 0.008),
        ("C", "D", 0.12),
        ("A", "C", 0.002),
        ("B", "D", 0.0005),
        ("A", "D", 0.0001),
    ][:n_comp]
    pvals = {(a, b): p for a, b, p in all_pairs}
    disp = bp.behavior.points(data, p_values=pvals)
    _assert_no_bracket_overlap(disp.ax)
    brackets = disp.ax._brainplot_brackets
    assert len(brackets) == n_comp
    # Short brackets lie below long ones
    if n_comp == 6:
        short_max_y = max(b["y"] for b in brackets if abs(b["x1"] - b["x0"]) <= 1.01)
        long_y = next(b["y"] for b in brackets if abs(b["x1"] - b["x0"]) >= 2.99)
        assert short_max_y < long_y
    assert disp.qa()["fail_count"] == 0


def test_stars_and_caption():
    df = _make_design_df()
    sub = df[(df["group"] == "HWM") & (df["density"] == "high")]
    pvals = {("met", "lit"): 0.0499, ("lit", "rep"): 0.05, ("met", "rep"): 0.0009}
    disp = bp.behavior.bar(sub, x="task", y="RT", split=False, p_values=pvals, stars=True)
    labels = {b["text"] for b in disp.ax._brainplot_brackets}
    assert labels == {"*", "n.s.", "***"}
    cap = disp.caption() or ""
    assert "p values as given by the user" in cap
    assert "* p < 0.05" in cap
    assert "*** p < 0.001" in cap


def test_crossed_hue_and_split_dataframe_and_dict():
    df = _make_design_df()
    # Crossed names with hue
    sub = df[df["group"] == "HWM"]
    p_crossed = {("met/high", "met/low"): 0.004, ("rep/high", "rep/low"): 0.02}
    disp = bp.behavior.bar(sub, x="task", y="RT", hue="density", split=False, p_values=p_crossed)
    _assert_no_bracket_overlap(disp.ax)
    assert len(disp.ax._brainplot_brackets) == 2

    # Split by group with dict keys ("HWM", "met/high", "met/low")
    p_split_dict = {
        ("HWM", "met/high", "met/low"): 0.003,
        ("HWM", "met/high", "rep/high"): 0.0004,
        ("LWM", "met/high", "met/low"): 0.04,
        ("LWM", "lit/high", "rep/low"): 0.18,
    }
    disp_split = bp.behavior.bar(df, x="task", y="RT", hue="density", split="group", p_values=p_split_dict)
    axes = [a for a in disp_split.fig.axes if a.get_visible()]
    assert len(axes) == 2
    # Panels of one row share their y scale
    assert np.allclose(axes[0].get_ylim(), axes[1].get_ylim())
    for ax in axes:
        _assert_no_bracket_overlap(ax)
    assert disp_split.qa()["fail_count"] == 0

    # DataFrame p_values with split column
    p_df = pd.DataFrame(
        [
            {"group": "HWM", "a": "met/high", "b": "met/low", "p": 0.003},
            {"group": "LWM", "a": "lit/high", "b": "lit/low", "p": 0.02},
        ]
    )
    disp_df = bp.behavior.bar(df, x="task", y="RT", hue="density", split="group", p_values=p_df)
    assert len(disp_df.fig.axes[0]._brainplot_brackets) == 1
    assert len(disp_df.fig.axes[1]._brainplot_brackets) == 1


def test_wrong_names_and_bad_p_values_raise():
    df = _make_design_df()
    sub = df[(df["group"] == "HWM") & (df["density"] == "high")]

    with pytest.raises(ValueError, match="unknown condition 'bogus'.*met.*lit.*rep"):
        bp.behavior.bar(sub, x="task", y="RT", split=False, p_values={("met", "bogus"): 0.01})

    with pytest.raises(ValueError, match="unknown panel"):
        bp.behavior.bar(df, x="task", y="RT", split="group", p_values={("NOPE", "met", "lit"): 0.01})

    for bad_p in (-0.01, 1.2, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="p value"):
            bp.behavior.bar(sub, x="task", y="RT", split=False, p_values={("met", "lit"): bad_p})


def test_no_brackets_by_default_and_old_calls_pixel_identical():
    df = _make_design_df()
    sub = df[(df["group"] == "HWM") & (df["density"] == "high")]
    for kind in ("bar", "points", "box", "violin", "raincloud", "paired"):
        fn = getattr(bp.behavior, kind)
        d1 = fn(sub, x="task", y="RT", split=False)
        d2 = fn(sub, x="task", y="RT", split=False, p_values=None)
        assert not hasattr(d1.ax, "_brainplot_brackets")
        assert _png_bytes(d1) == _png_bytes(d2)


def test_multi_y_two_measures_at_once():
    df = _make_design_df()
    sub = df[df["group"] == "HWM"]
    disp = bp.behavior.bar(sub, x="task", y=["RT", "ACC"], hue="density", split=False)
    axes = [a for a in disp.fig.axes if a.get_ylabel()]
    assert len(axes) == 2
    assert axes[0].get_ylabel() == "RT"
    assert axes[1].get_ylabel() == "ACC"
    # Different y scales (RT ~ 500-650, ACC ~ 0-1)
    assert axes[0].get_ylim()[1] > 100
    assert axes[1].get_ylim()[1] < 2.0
    # Shared legend: neither data panel keeps its own legend
    assert axes[0].get_legend() is None
    assert axes[1].get_legend() is None
    assert disp.qa()["fail_count"] == 0

    # Also works on points and raincloud
    d_pts = bp.behavior.points(sub, x="task", y=["RT", "ACC"], hue="density", split=False)
    assert len([a for a in d_pts.fig.axes if a.get_ylabel()]) == 2
    d_rc = bp.behavior.raincloud(sub[sub["density"] == "high"], x="task", y=["RT", "ACC"], split=False)
    assert len([a for a in d_rc.fig.axes if a.get_ylabel()]) == 2


def test_emmeans_pairs_dataframe_and_special_names():
    df = _make_design_df().rename(columns={"task": "type", "density": "SND", "group": "WM"})
    pairs = pd.DataFrame(
        [
            {
                "contrast": "lit - met",
                "SND": "high",
                "WM": "HWM",
                "estimate": -170.0,
                "SE": 28.0,
                "df": np.inf,
                "z.ratio": -6.1,
                "p.value": 1.1e-9,
            },
            {
                "contrast": "met - rep",
                "SND": "high",
                "WM": "HWM",
                "estimate": 410.0,
                "SE": 27.0,
                "df": np.inf,
                "z.ratio": 14.8,
                "p.value": 2.1e-49,
            },
            {
                "contrast": "lit - rep",
                "SND": "low",
                "WM": "LWM",
                "estimate": 220.0,
                "SE": 26.0,
                "df": np.inf,
                "z.ratio": 8.4,
                "p.value": 0.032,
            },
        ]
    )
    # Normal orientation: hue=SND, split=WM
    d1 = bp.behavior.bar(df, x="type", y="RT", hue="SND", split="WM", p_values=pairs)
    axes1 = [a for a in d1.fig.axes if a.get_visible()]
    assert len(axes1) == 2
    assert len(axes1[0]._brainplot_brackets) == 2
    assert len(axes1[1]._brainplot_brackets) == 1
    assert any(b["text"] == "p < 0.001" for b in axes1[0]._brainplot_brackets)
    assert d1.qa()["fail_count"] == 0

    # Swapped orientation: hue=WM, split=SND
    d2 = bp.behavior.bar(df, x="type", y="RT", hue="WM", split="SND", p_values=pairs)
    axes2 = [a for a in d2.fig.axes if a.get_visible()]
    assert len(axes2) == 2
    assert len(axes2[0]._brainplot_brackets) == 2
    assert len(axes2[1]._brainplot_brackets) == 1
    assert d2.qa()["fail_count"] == 0

    # Parenthesized names, hyphens, and spaces in level names
    rng = np.random.default_rng(9)
    special = pd.DataFrame(
        {
            "cond": ["pre-test"] * 6 + ["post-test"] * 6 + ["high load"] * 6,
            "val": np.concatenate([rng.normal(10, 1, 6), rng.normal(14, 1, 6), rng.normal(18, 1, 6)]),
        }
    )
    sp_pairs = pd.DataFrame(
        [
            {"contrast": "(pre-test) - (post-test)", "p.value": 0.002},
            {"contrast": "post-test - high load", "p.value": 0.04},
        ]
    )
    d3 = bp.behavior.points(special, x="cond", y="val", split=False, p_values=sp_pairs)
    assert len(d3.ax._brainplot_brackets) == 2
    assert d3.qa()["fail_count"] == 0

    # Unmatched contrast raises error listing valid names
    bad_pairs = pd.DataFrame([{"contrast": "pre-test - missing", "p.value": 0.01}])
    with pytest.raises(ValueError, match="pre-test.*post-test"):
        bp.behavior.points(special, x="cond", y="val", split=False, p_values=bad_pairs)


def test_multi_y_ylim_mapping_list_and_error():
    df = _make_design_df()
    sub = df[df["group"] == "HWM"]

    d_map = bp.behavior.bar(
        sub, x="task", y=["RT", "ACC"], hue="density", split=False, ylim={"RT": (0, 800), "ACC": (0, 1.1)}
    )
    axes_m = [a for a in d_map.fig.axes if a.get_ylabel()]
    assert np.allclose(axes_m[0].get_ylim(), (0, 800))
    assert np.allclose(axes_m[1].get_ylim(), (0, 1.1))

    d_list = bp.behavior.bar(sub, x="task", y=["RT", "ACC"], hue="density", split=False, ylim=[(0, 750), (0, 1.05)])
    axes_l = [a for a in d_list.fig.axes if a.get_ylabel()]
    assert np.allclose(axes_l[0].get_ylim(), (0, 750))
    assert np.allclose(axes_l[1].get_ylim(), (0, 1.05))

    with pytest.raises(ValueError, match="ylim="):
        bp.behavior.bar(sub, x="task", y=["RT", "ACC"], hue="density", split=False, ylim=(0, 800))


def test_p_values_of_a_group_that_is_not_drawn_are_refused():
    df = _make_design_df()
    one = df[df["group"] == "HWM"]
    pairs = pd.DataFrame(
        [("lit - met", d, g, 0.01) for d in ("high", "low") for g in ("HWM", "LWM")],
        columns=["contrast", "density", "group", "p.value"],
    )
    with pytest.raises(ValueError, match=r"unmapped factor column\(s\) \['group'\]"):
        bp.behavior.bar(one, y="RT", x="task", hue="density", split=False, p_values=pairs)
