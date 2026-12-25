"""Consistent parameter names across figures and trial-table support for behavior.quantiles."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import brainplot as bp

RNG = np.random.default_rng(7)


def _trial_df():
    rows = []
    for group in ("HC", "AD"):
        for s in range(1, 5):
            sub = f"{group}-{s:02d}"
            for cond, shift in (("met", 50.0), ("lit", 0.0)):
                for rt in RNG.normal(600.0 + shift, 40.0, 10):
                    rows.append({"subject": sub, "group": group, "condition": cond, "rt": rt})
    return pd.DataFrame(rows)


@pytest.mark.parametrize("domain", ["behavior", "stats"])
@pytest.mark.parametrize("name", ["histogram", "ecdf", "qq"])
def test_distribution_uses_x_and_hue_with_legacy_aliases(domain, name):
    df = _trial_df()
    draw = getattr(getattr(bp, domain), name)

    d_new = draw(df, x="rt", hue="condition")
    with pytest.warns(FutureWarning, match="x="):
        with pytest.warns(FutureWarning, match="hue="):
            d_old = draw(df, value="rt", group="condition")
    assert np.allclose(d_new.ax.dataLim.bounds, d_old.ax.dataLim.bounds)
    d_new.close()
    d_old.close()


@pytest.mark.parametrize("name", ["histogram", "ecdf", "qq"])
def test_distribution_refuses_raincloud_style_x_and_y(name):
    df = _trial_df()
    draw = getattr(bp.behavior, name)
    with pytest.raises(ValueError, match='x="rt", hue="condition"'):
        draw(df, x="condition", y="rt")
    with pytest.raises(ValueError, match='x="rt", hue="condition"'):
        draw(df, x="condition")


@pytest.mark.parametrize("name", ["histogram", "ecdf", "qq"])
def test_distribution_without_hue_draws_one_group(name):
    df = _trial_df()
    draw = getattr(bp.behavior, name)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        d = draw(df, x="rt")
    assert d.ax.get_legend() is None
    if name == "histogram":
        assert len(d.parts["bar"]) > 0
        # One group means every bar shares one item index (0).
        assert {item for item, _ in [(0, b) for b in d.parts["bar"]]} == {0}
    d.close()


def test_distribution_wide_table_asks_for_x():
    wide = pd.DataFrame({"sub": range(20), "met": RNG.normal(800, 50, 20), "lit": RNG.normal(700, 50, 20)})
    with pytest.raises(ValueError, match="x="):
        bp.behavior.histogram(wide)


def test_min_ms_and_min_peak_distance_ms_aliases():
    import inspect

    assert "min_ms" in inspect.signature(bp.microstate.templates_gfp).parameters
    assert "min_ms" in inspect.signature(bp.microstate.templates_butterfly_ribbon).parameters
    assert "min_segment_ms" not in inspect.signature(bp.microstate.templates_gfp).parameters
    assert "min_segment_ms" not in inspect.signature(bp.microstate.templates_butterfly_ribbon).parameters
    assert "min_peak_distance_ms" in inspect.signature(bp.erp.butterfly_topomap).parameters
    assert "min_peak_distance_s" not in inspect.signature(bp.erp.butterfly_topomap).parameters
    assert inspect.signature(bp.erp.butterfly_topomap).parameters["min_peak_distance_ms"].default == 50.0

    face = bp.datasets.n170_average()["Face"].copy().pick("eeg")
    d_ms = bp.erp.butterfly_topomap(face, times="peaks", min_peak_distance_ms=80.0)
    with pytest.warns(FutureWarning, match="min_peak_distance_ms="):
        d_s = bp.erp.butterfly_topomap(face, times="peaks", min_peak_distance_s=0.08)
    assert np.allclose(d_ms.ax.get_xlim(), d_s.ax.get_xlim())
    d_ms.close()
    d_s.close()


def test_quantiles_from_trial_table_matches_manual_percentiles():
    df = _trial_df()
    # Add a NaN to verify NaN dropping.
    df.loc[0, "rt"] = np.nan
    pcts = np.array([10.0, 25.0, 50.0, 75.0, 90.0])

    # Manual calculation by hand
    expected_hc, expected_ad = [], []
    for sub, g_df in df.groupby("subject", sort=False):
        a = g_df.loc[g_df["condition"] == "met", "rt"].dropna().to_numpy(float)
        b = g_df.loc[g_df["condition"] == "lit", "rt"].dropna().to_numpy(float)
        diff = np.percentile(a, pcts) - np.percentile(b, pcts)
        (expected_hc if g_df["group"].iloc[0] == "HC" else expected_ad).append(diff)

    d = bp.behavior.quantiles(
        df, x="condition", y="rt", subject="subject", hue="group", order=["met", "lit"], times=pcts
    )
    lines = d.parts["line"]
    assert len(lines) == 2
    assert np.allclose(lines[0].get_ydata(), np.mean(expected_hc, axis=0))
    assert np.allclose(lines[1].get_ydata(), np.mean(expected_ad, axis=0))
    assert d.ax.get_ylabel() == "met − lit"
    d.close()

    # Refuses missing subject column
    with pytest.raises(ValueError, match="subject="):
        bp.behavior.quantiles(df.drop(columns=["subject"]), x="condition", y="rt")

    # Refuses person missing one condition
    incomplete = df.drop(df[(df["subject"] == "HC-01") & (df["condition"] == "lit")].index)
    with pytest.raises(ValueError, match="HC-01"):
        bp.behavior.quantiles(incomplete, x="condition", y="rt", subject="subject", order=["met", "lit"])

    # Refuses > 2 levels without order=
    three = pd.concat([df, df[df["condition"] == "lit"].assign(condition="other")], ignore_index=True)
    with pytest.raises(ValueError, match="order="):
        bp.behavior.quantiles(three, x="condition", y="rt", subject="subject")


def _by_hand(df, first="met", second="lit"):
    """People x percentiles of a table whose ``subject`` names every person once."""
    pcts = np.arange(10, 100, 10)
    return np.array(
        [
            np.percentile(p.rt[p.condition == first], pcts) - np.percentile(p.rt[p.condition == second], pcts)
            for _, p in df.groupby("subject", sort=False)
        ]
    )


def test_quantiles_keep_people_apart_whose_numbers_start_again_in_each_group():
    df = _trial_df()
    again = df.assign(subject=df["subject"].str[-2:].astype(int))
    with pytest.warns(UserWarning, match="taken as different people"):
        d = bp.behavior.quantiles(again, x="condition", y="rt", hue=False, order=["met", "lit"], split=False)
    assert "n = 8" in d.caption()
    np.testing.assert_allclose(d.parts["line"][0].get_ydata(), _by_hand(df).mean(axis=0))
    d.close()


def test_quantiles_hue_may_vary_within_a_person():
    df = _trial_df().drop(columns="group")
    df["block"] = np.tile(["early", "late"], len(df) // 2)
    d = bp.behavior.quantiles(df, x="condition", y="rt", hue="block", order=["met", "lit"])
    assert [line.get_label() for line in d.parts["line"]] == ["early", "late"]
    for line, block in zip(d.parts["line"], ("early", "late")):
        np.testing.assert_allclose(line.get_ydata(), _by_hand(df[df["block"] == block]).mean(axis=0))
    d.close()


def test_quantiles_take_conditions_that_are_numbers():
    df = _trial_df()
    df["condition"] = (df["condition"] == "met").astype(int)
    d = bp.behavior.quantiles(df, x="condition", y="rt", order=[1, 0], split=False)
    np.testing.assert_allclose(d.parts["line"][0].get_ydata(), _by_hand(df, 1, 0).mean(axis=0))
    d.close()
    d = bp.behavior.quantiles(df, x="condition", y="rt", split="group")
    assert len(d.fig.axes) == 2
    d.close()


def test_distribution_of_the_only_number_column_is_one_group():
    df = _trial_df()[["subject", "rt"]]
    assert len(bp.behavior.ecdf(df).parts["line"]) == 1


@pytest.mark.slow
def test_microstate_combined_argument_order_and_aliases():
    import inspect

    assert list(inspect.signature(bp.microstate.templates_gfp).parameters)[:2] == ["templates", "evoked"]
    assert list(inspect.signature(bp.microstate.templates_butterfly_ribbon).parameters)[:2] == ["templates", "evoked"]
    assert list(inspect.signature(bp.microstate.tanova_gfp_topomap).parameters)[:2] == ["dissimilarity", "evokeds"]

    evokeds = bp.datasets.n170_average()
    face = evokeds["Face"]
    car = evokeds["Car"]
    ms = bp.datasets.n170_microstates()
    tpl = ms["face"][4]
    sets = {"From faces": tpl, "From cars": ms["car"]}
    two = {"Face": face, "Car": car}
    dissim = {"Face − Car": ms["tanova"]["face_car"]}

    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        d_new = bp.microstate.templates_gfp(sets, face, windows=(0.0, 0.4))
        d_tbr = bp.microstate.templates_butterfly_ribbon(tpl, two, windows=(0.0, 0.4))
        d_tn = bp.microstate.tanova_gfp_topomap(dissim, two, windows=[(0.1, 0.2)])
        d_plot = bp.microstate.plot(tpl, kind="templates_butterfly_ribbon", evoked=two, windows=(0.0, 0.4))
    for d in (d_new, d_tbr, d_tn, d_plot):
        d.close()
    with pytest.raises(TypeError, match="already a combined figure"):
        bp.microstate.templates_gfp.panel(sets, face, windows=(0.0, 0.4))

    with pytest.warns(FutureWarning, match="templates, evoked"):
        bp.microstate.templates_gfp(face, sets, windows=(0.0, 0.4)).close()
    with pytest.warns(FutureWarning, match="templates, evoked"):
        bp.microstate.templates_butterfly_ribbon(two, tpl, windows=(0.0, 0.4)).close()
    with pytest.warns(FutureWarning, match="dissimilarity, evokeds"):
        bp.microstate.tanova_gfp_topomap(two, dissim, windows=[(0.1, 0.2)]).close()

    with pytest.warns(FutureWarning, match="templates="):
        bp.microstate.templates_gfp(templates_by_method=sets, evoked=face, windows=(0.0, 0.4)).close()
    with pytest.warns(FutureWarning, match="templates="), pytest.warns(FutureWarning, match="evoked="):
        bp.microstate.templates_butterfly_ribbon(data=two, centers=tpl, windows=(0.0, 0.4)).close()
    with pytest.warns(FutureWarning, match="templates="):
        bp.microstate.plot(two, kind="templates_butterfly_ribbon", centers=tpl, windows=(0.0, 0.4)).close()


def test_microstate_templates_channel_mismatch_suggests_transpose():
    evokeds = bp.datasets.n170_average()
    face = evokeds["Face"]
    tpl = bp.datasets.n170_microstates()["face"][4]
    transposed = tpl.T

    with pytest.raises(ValueError, match=r"try templates\.T"):
        bp.microstate.templates_butterfly_ribbon(transposed, face, windows=(0.0, 0.4))
    with pytest.raises(ValueError, match=r"try templates\.T"):
        bp.microstate.templates_gfp({"A": transposed}, face, windows=(0.0, 0.4))
    with pytest.raises(ValueError, match=r"try templates\.T"):
        bp.microstate.templates(transposed, face.info)

    wrong = np.zeros((4, 10))
    with pytest.raises(ValueError, match="has 10 channels") as exc:
        bp.microstate.templates(wrong, face.info)
    assert "try templates.T" not in str(exc.value)


def test_recording_by_place_and_templates_by_name():
    face, tpl = bp.datasets.n170_average()["Face"], bp.datasets.n170_microstates()["face"][4]
    with pytest.warns(FutureWarning, match="centers= is now templates="):
        bp.microstate.templates_butterfly_ribbon({"Face": face}, centers=tpl).close()
    with pytest.warns(FutureWarning, match="templates_by_method= is now templates="):
        bp.microstate.templates_gfp(face, templates_by_method={"K4": tpl}).close()
    with pytest.raises(TypeError, match="give templates="):
        bp.microstate.templates_gfp(tpl, face)
    with pytest.raises(TypeError, match="MNE Evoked as the second"):
        bp.microstate.templates_butterfly_ribbon(tpl, tpl)
