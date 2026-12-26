"""Figure names: combined figures are spelled with single-figure words, and old names lead to the new ones."""

import warnings
from inspect import unwrap

import numpy as np
import pandas as pd
import pytest

import brainplot as bp
from brainplot._namespace import FIGURES, OLD_FUNCTIONS, OLD_KINDS, QUIET, single_names

T = np.linspace(-0.1, 0.5, 61)
RNG = np.random.default_rng(0)


def unknown_words(name: str) -> set[str]:
    return set(name.split("_")) - single_names()


@pytest.mark.parametrize("name", sorted({n for names in FIGURES.values() for n in names}))
def test_combined_names_use_single_figure_words(name):
    assert not unknown_words(name)


def test_a_made_up_word_is_caught():
    assert unknown_words("waveform_overview") == {"overview"}
    assert "combo" not in single_names() and "joint" not in single_names()


@pytest.mark.parametrize("domain", FIGURES)
def test_every_name_is_a_function(domain):
    module = getattr(bp, domain)
    for name in (*FIGURES[domain], *OLD_KINDS[domain], *OLD_FUNCTIONS.get(domain, {})):
        assert callable(getattr(module, name)), name
    with pytest.raises(AttributeError):
        getattr(module, "no_such_figure")


@pytest.mark.parametrize("domain", OLD_KINDS)
def test_old_kinds_lead_to_an_existing_figure(domain):
    for old, (new, _) in OLD_KINDS[domain].items():
        where, name = new.split(".") if "." in new else (domain, new)
        assert name in unwrap(getattr(bp, where).plot).__globals__[f"_{where.upper()}_KINDS"], old


def test_old_names_draw_and_name_the_new_one():
    y = RNG.normal(size=(6, 61))
    for call, new in (
        (lambda: bp.stats.cluster(y, times=T, ch_names=list("abcdef")), "bp.stats.raster"),
        (lambda: bp.stats.plot(y, kind="cluster", times=T, ch_names=list("abcdef")), "bp.stats.raster"),
        (lambda: bp.plot(T, 0.5 + 0.1 * T, kind="timecourse"), "bp.decoding.decoding"),
        (lambda: bp.erp.image(y, times=T, unit="uV", bottom_erp=False), "bp.erp.erpimage("),
    ):
        with pytest.warns(FutureWarning) as record:
            call().close()
        renamed = [w for w in record if "is now" in str(w.message)]
        assert len(renamed) == 1 and new in str(renamed[0].message)
        assert renamed[0].filename == __file__  # points at the caller's line, not into brainplot


def test_kept_aliases_and_new_names_are_silent():
    assert QUIET == {("erp", "joint"), ("ica", "properties"), ("topo", "auto")}
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        bp.stats.raster(RNG.normal(size=(6, 61)), times=T, ch_names=list("abcdef")).close()


def test_psd_topomap_says_what_to_use():
    for call in (bp.tfr.plot, bp.plot):
        with pytest.raises(ValueError, match="bp.topo.topomap"):
            call(np.ones(4), kind="psd_topomap")


def test_paired_takes_the_same_columns_with_and_without_ci():
    df = pd.DataFrame({"sub": list(range(9)) * 2, "cond": ["A"] * 9 + ["B"] * 9, "rt": RNG.normal(500, 40, 18)})
    for draw in (bp.behavior.paired, bp.plot):
        for extra in ({}, {"ci": True, "subject": "sub"}):
            kw = {"kind": "paired"} if draw is bp.plot else {}
            disp = draw(df, x="cond", y="rt", **kw, **extra)
            assert [t.get_text() for t in disp.ax.get_xticklabels()] == ["A", "B"]
            disp.close()
    bp.behavior.paired(df, group="cond", value="rt").close()


def test_by_is_checked():
    with pytest.raises(ValueError, match="by="):
        bp.erp.waveform(np.ones((2, 61)), times=T, unit="uV", by="time")
    with pytest.raises(ValueError, match="by must be"):
        bp.topo.topomap(np.ones(4), by="electrode")


@pytest.mark.parametrize(
    ("draw", "ylabel"),
    [
        (bp.erp.difference, "Difference (µV)"),
        (bp.erp.gfp, "GFP (µV)"),
        (bp.microstate.tanova, "Map dissimilarity"),
        (lambda data, times: bp.behavior.quantiles(data, times=np.linspace(5, 95, 61)), "Value"),
    ],
)
def test_entries_that_plot_group_curves(draw, ylabel):
    x = RNG.normal(size=(8, 61))
    disp = draw({"A": x, "B": x + 1}, times=T)
    assert disp.ax.get_ylabel() == ylabel
    curves = [line.get_ydata() for line in disp.ax.lines if len(line.get_ydata()) == 61]
    assert any(np.allclose(c, x.mean(0)) for c in curves) and any(np.allclose(c, x.mean(0) + 1) for c in curves)
    disp.close()
