"""Tests for mixed-model prediction tables (bp.stats.sweep) and tidy tables (bp.stats.forest)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import brainplot as bp


def _continuous_ggeffects() -> pd.DataFrame:
    x = np.linspace(0.0, 10.0, 21)
    rows = []
    for group, offset, slope in (("HWM", 500.0, 12.0), ("LWM", 545.0, 18.0)):
        pred = offset + slope * x
        # Asymmetric intervals
        lo = pred - (15.0 + 0.8 * x)
        hi = pred + (22.0 + 1.1 * x)
        for xi, yi, li, ui in zip(x, pred, lo, hi):
            rows.append({"x": xi, "predicted": yi, "conf.low": li, "conf.high": ui, "group": group})
    return pd.DataFrame(rows)


def _categorical_emmeans() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"task": "met", "group": "HWM", "emmean": 525.0, "lower.CL": 505.0, "upper.CL": 552.0},
            {"task": "lit", "group": "HWM", "emmean": 560.0, "lower.CL": 538.0, "upper.CL": 590.0},
            {"task": "rep", "group": "HWM", "emmean": 595.0, "lower.CL": 570.0, "upper.CL": 625.0},
            {"task": "met", "group": "LWM", "emmean": 575.0, "lower.CL": 552.0, "upper.CL": 605.0},
            {"task": "lit", "group": "LWM", "emmean": 620.0, "lower.CL": 596.0, "upper.CL": 650.0},
            {"task": "rep", "group": "LWM", "emmean": 670.0, "lower.CL": 642.0, "upper.CL": 706.0},
        ]
    )


def _tidy_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "effect": "fixed",
                "term": "Group (LWM - HWM)",
                "estimate": 54.2,
                "std.error": 12.1,
                "conf.low": 30.5,
                "conf.high": 77.9,
            },
            {
                "effect": "fixed",
                "term": "Task (lit - met)",
                "estimate": 36.8,
                "std.error": 8.4,
                "conf.low": 20.3,
                "conf.high": 53.3,
            },
            {
                "effect": "fixed",
                "term": "Task (rep - met)",
                "estimate": 72.1,
                "std.error": 9.0,
                "conf.low": 54.5,
                "conf.high": 89.7,
            },
            {
                "effect": "fixed",
                "term": "Density (low - high)",
                "estimate": 21.4,
                "std.error": 6.8,
                "conf.low": 8.1,
                "conf.high": 34.7,
            },
            {
                "effect": "fixed",
                "term": "Group x Task (rep)",
                "estimate": 18.5,
                "std.error": 11.2,
                "conf.low": -3.5,
                "conf.high": 40.5,
            },
        ]
    )


def test_continuous_predictions_ggeffects_and_predict():
    df = _continuous_ggeffects()
    disp = bp.stats.sweep(df, xlabel="Load", ylabel="RT (ms)")
    lines = [ln for ln in disp.ax.lines if getattr(ln, "_brainplot_part", None) == "line"]
    bands = [c for c in disp.ax.collections if getattr(c, "_brainplot_part", None) == "band"]
    assert len(lines) == 2
    assert len(bands) == 2
    # Plotted line values equal the table exactly
    for ln, grp in zip(lines, ("HWM", "LWM")):
        sub = df[df["group"] == grp].sort_values("x")
        assert np.allclose(ln.get_xdata(), sub["x"].to_numpy())
        assert np.allclose(ln.get_ydata(), sub["predicted"].to_numpy())
    cap = (disp.caption() or "").lower()
    assert "model predictions" in cap
    assert "given by the user" in cap
    assert disp.qa()["fail_count"] == 0

    # R predict() column names: fit, lwr, upr
    pred_df = df[df["group"] == "HWM"].rename(columns={"predicted": "fit", "conf.low": "lwr", "conf.high": "upr"})
    pred_df = pred_df.drop(columns=["group"])
    disp2 = bp.stats.sweep(pred_df)
    lines2 = [ln for ln in disp2.ax.lines if getattr(ln, "_brainplot_part", None) == "line"]
    assert len(lines2) == 1
    assert np.allclose(lines2[0].get_ydata(), pred_df["fit"].to_numpy())
    assert disp2.qa()["fail_count"] == 0


def test_categorical_predictions_emmeans_and_asymp():
    df = _categorical_emmeans()
    disp = bp.stats.sweep(df, ylabel="RT (ms)")
    dots = [ln for ln in disp.ax.lines if getattr(ln, "_brainplot_part", None) == "estimate"]
    assert len(dots) == 2
    for ln, grp in zip(dots, ("HWM", "LWM")):
        sub = df[df["group"] == grp]
        assert np.allclose(ln.get_ydata(), sub["emmean"].to_numpy())
    assert [t.get_text() for t in disp.ax.get_xticklabels()] == ["met", "lit", "rep"]
    assert disp.qa()["fail_count"] == 0

    # emmeans asymptotic columns: asymp.LCL, asymp.UCL
    asymp_df = df.rename(columns={"lower.CL": "asymp.LCL", "upper.CL": "asymp.UCL"})
    disp_a = bp.stats.sweep(asymp_df)
    dots_a = [ln for ln in disp_a.ax.lines if getattr(ln, "_brainplot_part", None) == "estimate"]
    assert len(dots_a) == 2
    assert disp_a.qa()["fail_count"] == 0


def test_predictions_with_raw_dots():
    rng = np.random.default_rng(11)
    # Continuous with raw
    df_c = _continuous_ggeffects()
    raw_c = pd.DataFrame(
        {
            "x": np.tile(np.linspace(0, 10, 11), 4),
            "group": np.repeat(["HWM", "LWM"], 22),
            "RT": np.concatenate(
                [
                    500.0 + 12.0 * np.tile(np.linspace(0, 10, 11), 2) + rng.normal(0, 18, 22),
                    545.0 + 18.0 * np.tile(np.linspace(0, 10, 11), 2) + rng.normal(0, 18, 22),
                ]
            ),
        }
    )
    disp_c = bp.stats.sweep(df_c, raw=raw_c, raw_y="RT", xlabel="Load", ylabel="RT (ms)")
    pts_c = [c for c in disp_c.ax.collections if getattr(c, "_brainplot_part", None) == "point"]
    assert len(pts_c) == 2
    assert "raw observations" in (disp_c.caption() or "").lower()
    assert disp_c.qa()["fail_count"] == 0

    # Categorical with raw (auto-detects single numeric column RT)
    df_k = _categorical_emmeans()
    raw_k = pd.DataFrame(
        [
            {"task": t, "group": g, "RT": 530.0 + i * 30.0 + rng.normal(0, 20.0)}
            for g in ("HWM", "LWM")
            for i, t in enumerate(("met", "lit", "rep"))
            for _ in range(8)
        ]
    )
    disp_k = bp.stats.sweep(df_k, raw=raw_k, ylabel="RT (ms)")
    pts_k = [c for c in disp_k.ax.collections if getattr(c, "_brainplot_part", None) == "point"]
    assert len(pts_k) == 6
    assert disp_k.qa()["fail_count"] == 0


def test_prediction_table_errors():
    df = _continuous_ggeffects().head(5).copy()
    bad = df.copy()
    bad.loc[bad.index[0], "conf.low"] = bad.loc[bad.index[0], "predicted"] + 10.0
    with pytest.raises(ValueError, match="surround"):
        bp.stats.sweep(bad)

    with pytest.raises(ValueError, match="no prediction column"):
        bp.stats.sweep(pd.DataFrame({"a": [1, 2], "b": [3, 4]}))

    with pytest.raises(ValueError, match="without its pair"):
        bp.stats.sweep(df.drop(columns=["conf.high"]))


def test_forest_accepts_broom_mixed_tidy_and_emmeans():
    tidy = _tidy_table()
    disp = bp.stats.forest(tidy, xlabel="Estimate (ms)")
    est_line = next(ln for ln in disp.ax.lines if getattr(ln, "_brainplot_part", None) == "estimate")
    assert np.allclose(est_line.get_xdata(), tidy["estimate"].to_numpy())
    assert [t.get_text() for t in disp.ax.get_yticklabels()] == list(tidy["term"])
    assert disp.qa()["fail_count"] == 0

    # emmeans columns also work in forest
    emm = pd.DataFrame(
        {
            "term": ["met", "lit", "rep"],
            "emmean": [10.0, 25.0, 40.0],
            "lower.CL": [5.0, 18.0, 32.0],
            "upper.CL": [16.0, 34.0, 50.0],
        }
    )
    disp_e = bp.stats.forest(emm)
    est_e = next(ln for ln in disp_e.ax.lines if getattr(ln, "_brainplot_part", None) == "estimate")
    assert np.allclose(est_e.get_xdata(), [10.0, 25.0, 40.0])
    assert disp_e.qa()["fail_count"] == 0


def test_predictions_three_factors_auto_split_and_no_lost_rows():
    # 12 rows: type(3) x SND(2) x WM(2) — must draw 12 dots across 2 panels, never drop 6 rows
    rows = []
    for wm_i, wm in enumerate(("HWM", "LWM")):
        for snd_i, snd in enumerate(("high", "low")):
            for t_i, typ in enumerate(("lit", "met", "rep")):
                val = 500.0 + wm_i * 40.0 + snd_i * 25.0 + t_i * 60.0
                rows.append(
                    {
                        "type": typ,
                        "SND": snd,
                        "WM": wm,
                        "emmean": val,
                        "SE": 15.0,
                        "df": np.inf,
                        "asymp.LCL": val - 30.0,
                        "asymp.UCL": val + 30.0,
                    }
                )
    df12 = pd.DataFrame(rows)
    disp = bp.stats.sweep(df12)
    n_dots = sum(
        len(ln.get_ydata())
        for ax in disp.fig.axes
        for ln in ax.lines
        if getattr(ln, "_brainplot_part", None) == "estimate"
    )
    assert n_dots == 12
    assert len([a for a in disp.fig.axes if a.get_visible()]) == 2
    assert disp.qa()["fail_count"] == 0

    # ggeffects with facet column: 12 rows -> 2 panels, 12 dots
    gg12 = df12.rename(
        columns={
            "type": "x",
            "SND": "group",
            "WM": "facet",
            "emmean": "predicted",
            "asymp.LCL": "conf.low",
            "asymp.UCL": "conf.high",
        }
    )
    disp_gg = bp.stats.sweep(gg12)
    n_dots_gg = sum(
        len(ln.get_ydata())
        for ax in disp_gg.fig.axes
        for ln in ax.lines
        if getattr(ln, "_brainplot_part", None) == "estimate"
    )
    assert n_dots_gg == 12
    assert disp_gg.qa()["fail_count"] == 0

    # Forcing split=False with leftover duplicate (x, hue) rows must raise, naming the differing column
    with pytest.raises(ValueError, match="WM"):
        bp.stats.sweep(df12, split=False)

    # Same duplicate guard for continuous x (no zigzag line)
    cont_dup = pd.DataFrame(
        {
            "trial": [1, 2, 3, 1, 2, 3],
            "group": ["HWM"] * 6,
            "extra": ["A", "A", "A", "B", "B", "B"],
            "predicted": [500, 510, 520, 530, 540, 550],
            "conf.low": [480, 490, 500, 510, 520, 530],
            "conf.high": [520, 530, 540, 550, 560, 570],
        }
    )
    with pytest.raises(ValueError, match="extra"):
        bp.stats.sweep(cont_dup, split=False)


def test_forest_omits_intercept_by_default_has_caption_and_odds_reference():
    tidy_with_int = pd.DataFrame(
        [
            {
                "effect": "fixed",
                "term": "(Intercept)",
                "estimate": 717.6,
                "std.error": 42.0,
                "conf.low": 635.0,
                "conf.high": 800.2,
            },
            {
                "effect": "fixed",
                "term": "WMLWM",
                "estimate": 1.1,
                "std.error": 56.0,
                "conf.low": -109.7,
                "conf.high": 111.9,
            },
            {
                "effect": "fixed",
                "term": "typemet",
                "estimate": 169.6,
                "std.error": 28.0,
                "conf.low": 114.9,
                "conf.high": 224.4,
            },
            {
                "effect": "fixed",
                "term": "typerep",
                "estimate": -241.0,
                "std.error": 27.0,
                "conf.low": -294.1,
                "conf.high": -188.0,
            },
        ]
    )
    d_def = bp.stats.forest(tidy_with_int)
    tick_labels = [t.get_text() for t in d_def.ax.get_yticklabels()]
    assert "(Intercept)" not in tick_labels
    assert tick_labels == ["WMLWM", "typemet", "typerep"]
    cap = d_def.caption() or ""
    assert "intercept" in cap.lower()
    assert d_def.qa()["fail_count"] == 0

    # User can keep intercept via explicit labels=
    d_keep = bp.stats.forest(tidy_with_int, labels=list(tidy_with_int["term"]))
    assert [t.get_text() for t in d_keep.ax.get_yticklabels()][0] == "(Intercept)"

    # Odds ratios: reference line at 1 and NOT at 0
    tidy_odds = pd.DataFrame(
        [
            {
                "effect": "fixed",
                "term": "(Intercept)",
                "estimate": 13.5,
                "std.error": 0.23,
                "conf.low": 8.6,
                "conf.high": 21.2,
            },
            {
                "effect": "fixed",
                "term": "WMLWM",
                "estimate": 0.76,
                "std.error": 0.26,
                "conf.low": 0.45,
                "conf.high": 1.28,
            },
            {
                "effect": "fixed",
                "term": "typemet",
                "estimate": 0.43,
                "std.error": 0.23,
                "conf.low": 0.27,
                "conf.high": 0.67,
            },
            {
                "effect": "fixed",
                "term": "typerep",
                "estimate": 5.50,
                "std.error": 0.34,
                "conf.low": 2.82,
                "conf.high": 10.70,
            },
        ]
    )
    d_odds = bp.stats.forest(tidy_odds, reference=1.0, xlabel="Odds ratio")
    ref_lines = [ln for ln in d_odds.ax.lines if getattr(ln, "_brainplot_part", None) == "zero_line"]
    assert len(ref_lines) == 1
    assert np.allclose(ref_lines[0].get_xdata(), [1.0, 1.0])
    assert d_odds.qa()["fail_count"] == 0


def test_prediction_caption_only_names_intervals_when_present():
    no_ci = pd.DataFrame({"x": [1, 2, 3], "predicted": [10.0, 12.0, 15.0]})
    d_no = bp.stats.sweep(no_ci)
    cap_no = (d_no.caption() or "").lower()
    assert "model predictions" in cap_no
    assert "interval" not in cap_no

    with_ci = pd.DataFrame(
        {"x": [1, 2, 3], "emmean": [10.0, 12.0, 15.0], "asymp.LCL": [8.0, 10.0, 13.0], "asymp.UCL": [12.0, 14.0, 17.0]}
    )
    d_yes = bp.stats.sweep(with_ci)
    cap_yes = d_yes.caption() or ""
    assert "asymp.LCL" in cap_yes and "asymp.UCL" in cap_yes
