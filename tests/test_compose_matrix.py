"""Every single figure in ``bp.compose``: alone, beside another one, and under pressure.

Each case ends in a figure that passes the checks of ``save``, or in an error that says what to change. All pairs take half
an hour: ``python tests/test_compose_matrix.py``.
"""

import collections
import itertools
from pathlib import Path
from typing import NamedTuple
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import pytest
import test_parts_as_drawn as single

import brainplot as bp
from brainplot._assemble import _PAGE_HEIGHT_MM
from brainplot._compose import SMALLEST_HEAD_MM
from brainplot._guides import measure_head_outline_bbox_px
from brainplot._qa import _visible_texts

T = single.T
PEAK = np.exp(-(((T - 0.15) / 0.05) ** 2))


class _Panels:
    """``bp`` whose figures are not drawn but handed to ``bp.compose``."""

    def __getattr__(self, domain):
        class Domain:
            def __getattr__(self, name):
                return getattr(getattr(bp, domain), name).panel

        return Domain()


def evoked(scale=1.0):
    pattern = np.linspace(-1, 2, 13)[:, None]
    return mne.EvokedArray(scale * 3e-6 * pattern * PEAK, single.info(), tmin=T[0], verbose="error")


def two():
    return {"Face": evoked(), "Car": evoked(0.7)}


def wave(data=None, **options):
    return bp.erp.waveform.panel(data or two(), picks=["O1", "O2"], **options)


def topo(data=None, windows=(0.1, 0.2), **options):
    return bp.topo.topomap.panel(data or two(), windows=windows, **options)


PANELS = {
    **{name: draw for name, draw in single.DRAW.items() if name not in single.COMBINED},
    "waveform": wave,
    "topomap": topo,
}


@pytest.fixture(autouse=True)
def panels(monkeypatch):
    monkeypatch.setattr(single, "bp", _Panels())
    yield
    plt.close("all")


def saved(display, path):
    display.save(path / "figure.png", dpi=100)
    return display


@pytest.mark.slow
@pytest.mark.parametrize("name", PANELS)
def test_a_figure_alone_and_among_others_can_be_saved(name, tmp_path):
    saved(bp.compose([PANELS[name]()]), tmp_path)
    saved(bp.compose([PANELS[name](), wave()], [topo()]), tmp_path)


@pytest.mark.parametrize("name", [n for n in bp._namespace.FIGURES["erp"] if "_" in n])
def test_a_combined_figure_is_no_panel(name):
    with pytest.raises(TypeError, match="give bp.compose its single figures"):
        getattr(bp.erp, name).panel(two())


CASES = {
    "one condition": lambda: [[wave({"Face": evoked()}), topo({"Face": evoked()})]],
    "eight conditions": lambda: [[wave(many := {f"C{i}": evoked(1 + i / 9) for i in range(8)})], [topo(many)]],
    "long names": lambda: [
        [wave(d := {"Upright faces seen for the first time": evoked(), "Cars repeated after a delay": evoked(0.7)})],
        [topo(d)],
    ],
    "nothing but zeros": lambda: [[wave(flat := {"Face": evoked(0.0), "Car": evoked(0.0)}), topo(flat)]],
    "one sample": lambda: [[topo(windows=(0.1, 0.101))]],
    "four in a row": lambda: [[wave() for _ in range(4)]],
    "one column": lambda: [[wave()], [topo()]],
}


@pytest.mark.slow
@pytest.mark.parametrize("name", CASES)
def test_extreme_figures_can_be_saved(name, tmp_path):
    saved(bp.compose(*CASES[name](), max_width_mm=88 if name == "one column" else 180), tmp_path)


def test_too_many_panels_in_a_row_say_what_to_do():
    with pytest.raises(ValueError, match="more rows"):
        bp.compose([wave() for _ in range(7)])


def test_values_of_another_size_keep_their_own_scale(tmp_path):
    small = {"Face": evoked(1e-3), "Car": evoked(0.7e-3)}
    with pytest.warns(UserWarning, match="do not share a scale"):
        d = saved(bp.compose([wave(small), wave()], [topo(small), topo()]), tmp_path)
    slots = d.fig._brainplot_compose_slots
    assert slots["0.1"][0].get_ylim()[1] > 100 * slots["0.0"][0].get_ylim()[1]
    assert len([ax for ax in d.fig.axes if hasattr(ax, "_brainplot_cbar_quantity")]) == 2


def test_rows_end_at_the_same_edges_whatever_they_hold(tmp_path):
    square = PANELS["generalization"]
    d = saved(bp.compose([wave(), wave()], [square(), PANELS["confusion"]()], [square()]), tmp_path)
    d.fig.canvas.draw()
    box = {k: axes[0].get_position() for k, axes in d.fig._brainplot_compose_slots.items()}
    assert box["1.0"].x0 == pytest.approx(box["0.0"].x0, abs=0.01)
    assert box["1.1"].x0 == pytest.approx(box["0.1"].x0, abs=0.01)
    assert 0.35 < (box["2.0"].x0 + box["2.0"].x1) / 2 < 0.65


def test_a_panel_alone_below_several_keeps_its_width_in_the_middle():
    bars = PANELS["bar"]
    d = bp.compose([bars(), bars(), bars()], [bars()])
    d.fig.canvas.draw()
    box = {k: axes[0].get_position() for k, axes in d.fig._brainplot_compose_slots.items()}
    assert box["1.0"].width < 1.6 * box["0.0"].width
    assert (box["1.0"].x0 + box["1.0"].x1) / 2 == pytest.approx(0.5, abs=0.06)
    stack = bp.compose([wave()], [PANELS["tfr"]()])  # one time axis above the other
    stack.fig.canvas.draw()
    (a,), (b, *_) = stack.fig._brainplot_compose_slots.values()
    assert a.get_position().x0 == pytest.approx(b.get_position().x0, abs=0.005)
    assert a.get_position().x1 == pytest.approx(b.get_position().x1, abs=0.005)


def test_two_rows_of_two_panels_have_the_same_columns():
    d = bp.compose([wave(), wave()], [wave(), topo()], [PANELS["tfr"]()])
    d.fig.canvas.draw()
    box = {k: axes[0].get_position() for k, axes in d.fig._brainplot_compose_slots.items()}
    for above, below in (("0.0", "1.0"), ("0.0", "0.1")):
        assert box[above].width == pytest.approx(box[below].width, abs=0.002)
    assert box["1.0"].x0 == pytest.approx(box["0.0"].x0, abs=0.002)
    heads = d.fig._brainplot_compose_slots["1.1"]
    assert box["0.1"].x0 <= heads[0].get_position().x0 and heads[-1].get_position().x1 <= box["0.1"].x1
    assert box["2.0"].width == pytest.approx(box["0.0"].width, abs=0.002)  # alone: as wide as one above


@pytest.mark.slow
def test_windows_go_on_in_the_next_row(tmp_path):
    windows = [(k / 25, k / 25 + 0.03) for k in range(12)]
    d = saved(bp.compose([wave()], [topo(windows=windows)]), tmp_path)
    assert [len(axes) for axes in d.fig._brainplot_compose_slots.values()] == [1, 12, 12]
    assert sum(getattr(t, "_brainplot_letter", False) for ax in d.fig.axes for t in ax.texts) == 2


def test_a_long_title_is_wrapped_clear_of_the_electrode_name(tmp_path):
    d = saved(bp.compose([wave(title="Early posterior negativity over occipito-temporal sites"), wave()]), tmp_path)
    ax = d.fig._brainplot_compose_slots["0.0"][0]
    title = next(t for t in ax.texts if "Early" in t.get_text())
    sites = next(t for t in ax.texts if t.get_text() == "O1, O2")
    assert "\n" in title.get_text()
    assert not title.get_window_extent().overlaps(sites.get_window_extent())


def test_a_figure_higher_than_a_page_says_where_to_split():
    with pytest.warns(UserWarning, match=r"a page holds 240.*rows 1 to 4"):
        bp.compose(*[[wave(), wave()] for _ in range(6)])


def test_figures_of_different_kinds_share_one_key(tmp_path):
    d = saved(bp.compose([PANELS["ecdf"](), PANELS["histogram"]()], [PANELS["looks"](), PANELS["pupil"]()]), tmp_path)
    keys = [ax.get_legend() for ax in d.fig.axes if ax.get_legend()] + d.fig.legends
    assert [t.get_text() for t in keys[0].get_texts()] == ["A", "B"] and len(keys) == 1


# ---------------------------------------------------------------------------
# Pairwise stress table & oracle (Card S1)
# ---------------------------------------------------------------------------

KINDS: tuple[str, ...] = tuple(PANELS.keys())
CONDITIONS: tuple[int, ...] = (1, 2, 6, 12)
NAMESTYLES: tuple[str, ...] = ("short", "long", "chinese")
LAYOUTS: tuple[str, ...] = ("alone", "row_2", "row_4", "rows_2", "rows_3_uneven")
WIDTHS: tuple[int, ...] = (88, 180)

SINGLE_ENTITY_REASONS: dict[str, str] = {
    "butterfly": "single-recording channel butterfly plot without condition series",
    "microstate.gfp": "single-recording microstate-segmented GFP plot without condition series",
    "erpimage": "single-trial matrix plot without condition series",
    "tfr": "single time-frequency spectrogram matrix without condition series",
    "heatmap": "single 2-D value matrix without condition series",
    "null": "single permutation null distribution without condition series",
    "raster": "single channel-by-time statistical raster without condition series",
    "connectivity": "single channel connectivity matrix without condition series",
    "connectogram": "single circular connectogram without condition series",
    "network": "single scalp network graph without condition series",
    "generalization": "single time-by-time decoding matrix without condition series",
    "ribbon": "single microstate sequence ribbon without condition series",
    "share": "single microstate share-over-time plot without condition series",
    "coverage": "single microstate occupancy bar panel (dict inputs use split=, not one panel)",
    "transitions": "single microstate transition matrix without condition series",
    "templates": "single row of microstate template maps without condition series",
    "envelope": "single source min-max envelope without condition series",
    "scanpath": "single eye-tracking scanpath without condition series",
    "fixations": "single eye-tracking fixation density map without condition series",
    "position": "single horizontal/vertical gaze trace pair without condition series",
    "slice": "single 2-D anatomical/statistical brain slice without condition series",
}

EXCLUDED_KIND_CONDITIONS: dict[tuple[str, int], str] = {
    **{(k, c): reason for k, reason in SINGLE_ENTITY_REASONS.items() for c in CONDITIONS if c != 1},
    ("paired", 1): "paired compares within-subject observations across at least 2 conditions",
    ("confusion", 1): "confusion matrix classifies across at least 2 classes",
    ("traces", 12): "source.traces accepts labels= for at most 6 named ROI traces (>6 collapses to unnamed butterfly)",
}

# Styles that deliberately set text smaller than 6 pt today (reported per Part 4).
OWN_SMALL_TEXT_PT: dict[str, float] = {
    "scanpath": 5.5,  # fixation order numbers inside dots (_render/eye.py)
}

_FREQS_SHORT = np.arange(4.0, 10.0)
_FREQS_PSD = np.arange(2.0, 40.0)
_CN_NUMS = ("一", "二", "三", "四", "五", "六", "七", "八", "九", "十", "十一", "十二", "十三")
_CN_STEMS = (
    "正立陌生面孔条件",
    "倒立重复汽车条件",
    "高频语义违背条件",
    "低频句法一致条件",
    "跨通道听觉提示条件",
    "内源空间注意条件",
    "外源情绪干扰条件",
    "工作记忆高负载条件",
    "动作抑制成功条件",
    "奖赏预期正反馈条件",
    "冲突监测不一致条件",
    "新异刺激罕见条件",
    "基线静息对照条件",
)
_LONG_STEMS = (
    "Upright unfamiliar faces first presentation",
    "Inverted repeated cars delayed presentation",
    "High frequency semantic violation sentence",
    "Low frequency syntactic congruent sentence",
    "Crossmodal auditory spatial cueing target",
    "Endogenous sustained visual attention cue",
    "Exogenous emotional distractor interference",
    "High working memory load retention period",
    "Successful response inhibition stop trial",
    "Positive reward prediction error feedback",
    "Incongruent flanker conflict monitoring",
    "Novel unexpected oddball target stimulus",
    "Resting baseline control reference period",
)


class ComposeCase(NamedTuple):
    case_id: str
    kind: str
    conditions: int
    names: str
    layout: str
    max_width_mm: int


def make_condition_names(name_style: str, count: int) -> list[str]:
    if name_style == "short":
        return [f"C{i + 1}" for i in range(count)]
    if name_style == "chinese":
        return [f"{_CN_STEMS[i % len(_CN_STEMS)]}{_CN_NUMS[i % len(_CN_NUMS)]}" for i in range(count)]
    if name_style == "long":
        out = [f"{_LONG_STEMS[i % len(_LONG_STEMS)]} {i + 1}" for i in range(count)]
        assert all(len(s) >= 40 for s in out)
        return out
    raise ValueError(f"Unknown name_style {name_style!r}")


def _seeded_evokeds(names: list[str], seed: int) -> dict[str, mne.EvokedArray]:
    rng = np.random.default_rng(500 + seed * 19)
    info = single.info()
    pattern = np.linspace(0.6, 2.0, 13)[:, None] * np.where(np.arange(13)[:, None] % 2 == 0, 1.0, -0.85)
    out = {}
    for i, name in enumerate(names):
        scale = 0.7 + 0.14 * i
        noise = rng.normal(0.0, 0.12, (13, T.size))
        out[name] = mne.EvokedArray(3e-6 * (scale * pattern * PEAK + noise), info, tmin=T[0], verbose="error")
    return out


def build_stress_panel(kind: str, conditions: int, name_style: str, seed: int = 0):
    """Build one seeded ``Panel`` of ``kind`` with ``conditions`` and ``name_style``."""
    rng = np.random.default_rng(1000 + seed * 37 + conditions * 7)
    cnames = make_condition_names(name_style, max(conditions, 13))
    conds = cnames[:conditions]
    title_kw = {} if name_style == "short" else {"title": cnames[0]}

    if kind == "waveform":
        return bp.erp.waveform.panel(_seeded_evokeds(conds, seed), picks=["O1", "O2"])
    if kind == "topomap":
        return bp.topo.topomap.panel(_seeded_evokeds(conds, seed), windows=(0.1, 0.2))
    if kind == "difference":
        d = {n: rng.normal(size=(8, T.size)) + 0.6 * i for i, n in enumerate(conds)}
        return bp.erp.difference.panel(d, times=T, mask=single.LATE, mask_window=[(0.1, 0.2, "N170")], ci=0.95)
    if kind == "gfp":
        d = {n: np.abs(rng.normal(loc=3.0 + 0.4 * i, scale=0.8, size=(8, T.size))) for i, n in enumerate(conds)}
        return bp.erp.gfp.panel(d, times=T, mask=single.LATE, ci=0.95)
    if kind == "timecourse":
        d = {n: rng.normal(size=(8, T.size)) + 0.5 * i for i, n in enumerate(conds)}
        return bp.stats.timecourse.panel(d, times=T, mask=single.LATE, ci=0.95)
    if kind == "tanova":
        d = {n: np.abs(rng.normal(loc=0.5 + 0.2 * i, scale=0.3, size=(8, T.size))) for i, n in enumerate(conds)}
        return bp.microstate.tanova.panel(d, times=T, mask=single.LATE, baseline=0.0, ci=0.95)
    if kind == "quantiles":
        d = {n: 400 + 30 * i + np.cumsum(np.abs(rng.normal(5, 2, (8, T.size))), axis=1) for i, n in enumerate(conds)}
        return bp.behavior.quantiles.panel(d, times=np.arange(T.size), mask=single.LATE, ci=0.95)
    if kind == "butterfly":
        return bp.erp.butterfly.panel(rng.normal(size=(13, T.size)), times=T, unit="uV", show_gfp=True, **title_kw)
    if kind == "microstate.gfp":
        snames = ["S1", "S2", "S3"] if name_style == "short" else cnames[:3]
        states = np.repeat([snames[0], snames[1], snames[2], snames[1]], [10, 11, 10, 10])
        return bp.microstate.gfp.panel(
            rng.normal(size=(13, T.size)), times=T, unit="uV", labels=states, show_dividers=True, gev=0.8
        )
    if kind == "erpimage":
        return bp.erp.erpimage.panel(
            rng.normal(size=(20, T.size)), times=T, unit="uV", sort_by=np.linspace(0.1, 0.5, 20), **title_kw
        )
    if kind == "tfr":
        return bp.tfr.tfr.panel(
            rng.normal(size=(6, T.size)), times=T, freqs=_FREQS_SHORT, mask=single.IMAGE_MASK, **title_kw
        )
    if kind == "psd":
        mat = 1.0 + rng.random((conditions, _FREQS_PSD.size)) + np.arange(conditions)[:, None] * 0.3
        return bp.tfr.psd.panel(
            _FREQS_PSD, mat, ci=np.full((conditions, _FREQS_PSD.size), 0.1), labels=conds, bands=True, unit="µV²/Hz"
        )
    if kind == "psd fit":
        d = {n: 10.0 / _FREQS_PSD + rng.random(_FREQS_PSD.size) * (i + 1) * 0.4 for i, n in enumerate(conds)}
        return bp.tfr.psd.panel(_FREQS_PSD, d, aperiodic=True)
    if kind in ("raincloud", "box", "violin", "bar", "paired", "histogram", "ecdf", "qq", "scatter"):
        rows = [
            {"sub": s, "cond": c, "y": 5.0 + 0.6 * i + rng.normal(), "x": rng.normal() + 0.2 * i}
            for s in range(12)
            for i, c in enumerate(conds)
        ]
        df = pd.DataFrame(rows)
        if kind == "box":
            df.loc[df.index[:2], "y"] = 18.0
            return bp.behavior.box.panel(df, x="cond", y="y")
        if kind == "raincloud":
            return bp.behavior.raincloud.panel(df, x="cond", y="y")
        if kind == "violin":
            return bp.behavior.violin.panel(df, x="cond", y="y")
        if kind == "bar":
            return bp.behavior.bar.panel(df, x="cond", y="y")
        if kind == "paired":
            return bp.behavior.paired.panel(df, x="cond", y="y", annotate_stats=True)
        if kind == "histogram":
            return bp.behavior.histogram.panel(df, x="y", hue="cond")
        if kind == "ecdf":
            return bp.behavior.ecdf.panel(df, x="y", hue="cond")
        if kind == "qq":
            return bp.behavior.qq.panel(df, x="y", hue="cond", split=False)
        if kind == "scatter":
            return bp.stats.scatter.panel(df, x="x", y="y", hue="cond", annotate_stats=True)
    if kind in ("box by hue", "bar by hue"):
        hues = ["H1", "H2"] if name_style == "short" else [cnames[0], cnames[1]]
        rows = [
            {"sub": s, "cond": c, "half": h, "y": 5.0 + 0.5 * i + 0.4 * j + rng.normal()}
            for j, h in enumerate(hues)
            for s in range(6)
            for i, c in enumerate(conds)
        ]
        df = pd.DataFrame(rows)
        if kind == "box by hue":
            df.loc[df.index[:2], "y"] = 18.0
            return bp.behavior.box.panel(df, x="cond", y="y", hue="half")
        return bp.behavior.bar.panel(df, x="cond", y="y", hue="half")
    if kind == "forest":
        eff = np.linspace(0.15, 0.75, conditions) + rng.normal(0, 0.03, conditions)
        return bp.stats.forest.panel({"effect": eff, "ci": np.full(conditions, 0.12)}, labels=conds)
    if kind == "heatmap":
        rlabs = [f"R{i + 1}" for i in range(4)] if name_style == "short" else cnames[:4]
        clabs = [f"K{i + 1}" for i in range(5)] if name_style == "short" else cnames[4:9]
        return bp.stats.heatmap.panel(rng.normal(size=(4, 5)), mask=single.MASK, row_labels=rlabs, col_labels=clabs)
    if kind == "sweep":
        d = {n: rng.random((6, 5)) + 0.1 * i for i, n in enumerate(conds)}
        return bp.stats.sweep.panel(d, x=[2, 3, 4, 5, 6], threshold=0.5, ci="sd", mark=4)
    if kind == "null":
        return bp.stats.null.panel(rng.exponential(size=300), observed=4.0, **title_kw)
    if kind == "raster":
        chs = single.NAMES[:6] if name_style == "short" else cnames[:6]
        return bp.stats.raster.panel(rng.normal(size=(6, T.size)), times=T, ch_names=chs, mask=single.IMAGE_MASK)
    if kind == "connectivity":
        m = rng.normal(size=(13, 13))
        labs = single.NAMES if name_style == "short" else cnames[:13]
        return bp.stats.connectivity.panel(m + m.T, labels=labs)
    if kind == "connectogram":
        m = rng.normal(size=(13, 13))
        labs = single.NAMES if name_style == "short" else cnames[:13]
        return bp.stats.connectogram.panel(m + m.T, top_k=12, labels=labs)
    if kind == "network":
        m = rng.normal(size=(13, 13))
        return bp.stats.network.panel(m + m.T, info=single.info(), n_edges=8, **title_kw)
    if kind == "decoding":
        mat = 0.5 + rng.random((conditions, T.size)) / 5 + np.arange(conditions)[:, None] * 0.02
        return bp.decoding.decoding.panel(
            T, mat, ci=np.full((conditions, T.size), 0.02), mask=np.stack([single.LATE] * conditions), labels=conds
        )
    if kind == "generalization":
        return bp.decoding.generalization.panel(T, 0.5 + rng.random((T.size, T.size)) / 5, **title_kw)
    if kind == "confusion":
        mat = rng.uniform(0.05, 0.2, (conditions, conditions)) + np.eye(conditions) * 0.65
        mat = mat / mat.sum(axis=1, keepdims=True)
        return bp.decoding.confusion.panel(mat, labels=conds)
    if kind == "ribbon":
        snames = ["S1", "S2", "S3"] if name_style == "short" else cnames[:3]
        states = np.repeat([snames[0], snames[1], snames[2], snames[1]], [10, 11, 10, 10])
        return bp.microstate.ribbon.panel(states, times=T, **title_kw)
    if kind == "ribbon rows":
        n_per = max(2, 6 // conditions)
        n_subs = n_per * conditions
        subs = np.stack([np.roll(single.STATES, k) for k in range(n_subs)])
        grps = [conds[i // n_per] for i in range(n_subs)]
        return bp.microstate.ribbon.panel(subs, times=T, by="subject", groups=grps)
    if kind == "share":
        snames = ["S1", "S2", "S3"] if name_style == "short" else cnames[:3]
        base = np.repeat([snames[0], snames[1], snames[2], snames[1]], [10, 11, 10, 10])
        return bp.microstate.share.panel(np.stack([np.roll(base, k) for k in range(6)]), times=T)
    if kind == "coverage":
        snames = ["S1", "S2", "S3"] if name_style == "short" else cnames[:3]
        states = np.repeat([snames[0], snames[1], snames[2], snames[1]], [10, 11, 10, 10])
        return bp.microstate.coverage.panel(states)
    if kind == "transitions":
        snames = ["S1", "S2", "S3"] if name_style == "short" else cnames[:3]
        states = np.repeat([snames[0], snames[1], snames[2], snames[1]], [10, 11, 10, 10])
        return bp.microstate.transitions.panel(states)
    if kind == "templates":
        snames = ["S1", "S2", "S3"] if name_style == "short" else cnames[:3]
        return bp.microstate.templates.panel(rng.normal(size=(3, 13)), single.info(), labels=snames)
    if kind == "envelope":
        return bp.source.envelope.panel(rng.normal(size=(13, T.size)), times=T, **title_kw)
    if kind == "traces":
        return bp.source.traces.panel(rng.normal(size=(conditions, T.size)), times=T, labels=conds)
    if kind == "scanpath":
        aname = "Text" if name_style == "short" else cnames[0]
        return bp.eye.scanpath.panel(single.FIX, screen=(800, 600), areas={aname: (50, 50, 300, 200)})
    if kind == "fixations":
        aname = "Text" if name_style == "short" else cnames[0]
        return bp.eye.fixations.panel(single.FIX, screen=(800, 600), areas={aname: (50, 50, 300, 200)})
    if kind == "position":
        labs = ["X", "Y"] if name_style == "short" else cnames[:2]
        return bp.eye.position.panel(rng.normal(size=(2, T.size)), times=T, saccades=[(0.1, 0.2)], labels=labs)
    if kind == "saccades":
        rows = []
        for i, c in enumerate(conds):
            amps = np.arange(1.0, 7.0) + rng.uniform(-0.1, 0.1, 6)
            vels = (75.0 + 15.0 * i) * (amps**0.6)
            rows.extend({"amplitude": a, "velocity": v, "cond": c} for a, v in zip(amps, vels))
        return bp.eye.saccades.panel(pd.DataFrame(rows), hue="cond")
    if kind == "pupil":
        d = {n: rng.normal(size=(8, T.size)) + 0.5 * i for i, n in enumerate(conds)}
        return bp.eye.pupil.panel(d, times=T, mask=single.LATE, ci=0.95)
    if kind == "looks":
        d = {n: np.clip(rng.uniform(0.2, 0.45, (8, T.size)) + 0.04 * i, 0.05, 0.95) for i, n in enumerate(conds)}
        return bp.eye.looks.panel(d, times=T, mask=single.LATE, chance=0.4, ci=0.95)
    if kind == "slice":
        return bp.source.slice.panel(rng.normal(size=(12, 14)), **title_kw)
    raise KeyError(f"Unknown panel kind {kind!r}")


def build_case_rows(case: ComposeCase) -> tuple[list[list], list[str]]:
    """Return ``(rows_of_panels, panel_kinds_in_figure)`` for ``case``."""
    k, c, n, lay = case.kind, case.conditions, case.names, case.layout
    if lay == "alone":
        return [[build_stress_panel(k, c, n, seed=0)]], [k]
    if lay == "row_2":
        return [[build_stress_panel(k, c, n, seed=0), build_stress_panel(k, c, n, seed=1)]], [k, k]
    if lay == "row_4":
        return [[build_stress_panel(k, c, n, seed=i) for i in range(4)]], [k] * 4
    if lay == "rows_2":
        return [
            [build_stress_panel(k, c, n, seed=0), build_stress_panel("waveform", c, n, seed=1)],
            [build_stress_panel("topomap", c, n, seed=2), build_stress_panel(k, c, n, seed=3)],
        ], [k, "waveform", "topomap", k]
    if lay == "rows_3_uneven":
        idx = (KINDS.index(k) + 7) % len(KINDS)
        partner = KINDS[idx]
        pc = c if (partner, c) not in EXCLUDED_KIND_CONDITIONS else (2 if partner in ("paired", "confusion") else 1)
        return [
            [
                build_stress_panel(k, c, n, seed=0),
                build_stress_panel(partner, pc, n, seed=1),
                build_stress_panel("waveform", c, n, seed=2),
            ],
            [build_stress_panel(k, c, n, seed=3), build_stress_panel("topomap", c, n, seed=4)],
            [build_stress_panel(k, c, n, seed=5)],
        ], [k, partner, "waveform", k, "topomap", k]
    raise ValueError(f"Unknown layout {lay!r}")


def generate_pairwise_cases() -> list[ComposeCase]:
    """Deterministic greedy pairwise covering array over (kind, conditions, names, layout, width)."""
    candidates = [
        (k, c, n, lay, w)
        for k, c, n, lay, w in itertools.product(KINDS, CONDITIONS, NAMESTYLES, LAYOUTS, WIDTHS)
        if (k, c) not in EXCLUDED_KIND_CONDITIONS
    ]
    cand_pairs = [tuple((i, row[i], j, row[j]) for i in range(5) for j in range(i + 1, 5)) for row in candidates]
    pair_to_cands: dict[tuple[int, object, int, object], list[int]] = {}
    for idx, pairs in enumerate(cand_pairs):
        for p in pairs:
            pair_to_cands.setdefault(p, []).append(idx)
    uncovered = set(pair_to_cands)
    rem = [10] * len(candidates)
    alive = [True] * len(candidates)
    used_cnw: collections.Counter[tuple[int, str, int]] = collections.Counter()
    used_cw: collections.Counter[tuple[int, int]] = collections.Counter()
    used_nw: collections.Counter[tuple[str, int]] = collections.Counter()
    chosen: list[tuple[str, int, str, str, int]] = []
    while uncovered:
        max_rem = max(rem[idx] for idx in range(len(candidates)) if alive[idx])
        best_idx = max(
            (idx for idx in range(len(candidates)) if alive[idx] and rem[idx] == max_rem),
            key=lambda idx: (
                -used_cnw[(candidates[idx][1], candidates[idx][2], candidates[idx][4])],
                -used_cw[(candidates[idx][1], candidates[idx][4])],
                -used_nw[(candidates[idx][2], candidates[idx][4])],
            ),
        )
        alive[best_idx] = False
        best = candidates[best_idx]
        chosen.append(best)
        used_cnw[(best[1], best[2], best[4])] += 1
        used_cw[(best[1], best[4])] += 1
        used_nw[(best[2], best[4])] += 1
        for p in cand_pairs[best_idx]:
            if p in uncovered:
                uncovered.remove(p)
                for c_idx in pair_to_cands[p]:
                    rem[c_idx] -= 1
    return [ComposeCase(f"C{idx:03d}", *row) for idx, row in enumerate(chosen, 1)]


PAIRWISE_CASES: list[ComposeCase] = generate_pairwise_cases()

_BARE_ERROR_PATTERNS = (
    "traceback",
    "broadcast",
    "cannot reshape",
    "shape mismatch",
    "image size of",
    "tight layout",
    "posx and posy",
    "singular matrix",
    "out of bounds",
    "invalid value encountered",
    "array(",
    "division by zero",
)
_CAUSE_WORDS = (
    "needs",
    "exceeds",
    "too narrow",
    "too small",
    "too wide",
    "wider than",
    "cannot",
    "does not",
    "no room",
    "at least",
    "takes",
    "only",
    "has ",
)
_ADVICE_WORDS = (
    "more rows",
    "fewer",
    "reduce",
    "wrap",
    "shorten",
    "size_mm",
    "size=",
    "instead",
    "put ",
    "give ",
    "pass ",
    "use ",
    "draw ",
    "leave it out",
    "split",
)


def is_ordinary_case(case: ComposeCase) -> bool:
    """Two panels with two conditions at 180 mm (or one panel alone at 88/180 mm with 1-2 conditions) must draw."""
    if case.conditions not in (1, 2):
        return False
    if case.max_width_mm == 180 and case.layout in ("alone", "row_2", "rows_2"):
        return case.names in ("short", "chinese") or case.kind not in ("connectogram", "connectivity", "heatmap")
    if case.max_width_mm == 88 and case.layout == "alone" and case.names in ("short", "chinese"):
        return True
    return False


def is_helpful_refusal(exc: BaseException) -> tuple[bool, str]:
    """Check whether ``exc`` is an actionable user-facing refusal naming both cause and remedy."""
    if not isinstance(exc, (ValueError, TypeError)):
        return False, f"unexpected exception type {type(exc).__name__}"
    msg = str(exc).strip()
    low = msg.lower()
    if not msg or len(msg) > 450:
        return False, "empty or overly long error message"
    for pat in _BARE_ERROR_PATTERNS:
        if pat in low:
            return False, f"bare library error ({pat!r})"
    if not any(w in low for w in _CAUSE_WORDS):
        return False, "error does not state cause"
    if not any(w in low for w in _ADVICE_WORDS):
        return False, "error does not state what to write instead"
    return True, "ok"


def evaluate_compose_case(
    case: ComposeCase,
    tmp_dir: Path,
    *,
    snapshot_png: Path | None = None,
) -> dict[str, object]:
    """Run ``case`` through the Card S1 oracle and return its metrics and verdict."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    disp = None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rows, used_kinds = build_case_rows(case)
            disp = bp.compose(*rows, max_width_mm=case.max_width_mm)
    except Exception as exc:
        plt.close("all")
        msg = f"{type(exc).__name__}: {exc}"
        if is_ordinary_case(case):
            return {
                "case_id": case.case_id,
                "kind": case.kind,
                "conditions": case.conditions,
                "names": case.names,
                "layout": case.layout,
                "max_width_mm": case.max_width_mm,
                "result": "failed",
                "message": f"ordinary case refused: {msg}",
                "width_mm": "",
                "height_mm": "",
                "smallest_text_pt": "",
                "smallest_head_mm": "",
            }
        ok, why = is_helpful_refusal(exc)
        return {
            "case_id": case.case_id,
            "kind": case.kind,
            "conditions": case.conditions,
            "names": case.names,
            "layout": case.layout,
            "max_width_mm": case.max_width_mm,
            "result": "refused" if ok else "failed",
            "message": msg if ok else f"bad refusal ({why}): {msg}",
            "width_mm": "",
            "height_mm": "",
            "smallest_text_pt": "",
            "smallest_head_mm": "",
        }

    try:
        fig = disp.fig
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        w_mm = float(fig.get_figwidth() * 25.4)
        h_mm = float(fig.get_figheight() * 25.4)

        texts = _visible_texts(fig)
        min_text_pt = min((float(t.get_fontsize()) for t, _, _ in texts), default=0.0) if texts else None

        cbar_ids = {
            id(ax) for ax in fig.axes if ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None
        }
        heads_mm = []
        for ax in fig.axes:
            if not ax.get_visible() or id(ax) in cbar_ids:
                continue
            hb = measure_head_outline_bbox_px(ax, renderer)
            if hb is not None:
                heads_mm.append(float((hb[2] - hb[0]) * 25.4 / fig.dpi))
        min_head_mm = min(heads_mm) if heads_mm else None

        if snapshot_png is not None:
            snapshot_png.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(snapshot_png, dpi=150)

        faults: list[str] = []
        stem = tmp_dir / case.case_id
        try:
            disp.save(stem, formats=("png", "pdf"), dpi=100, validate_qa=True)
        except Exception as save_exc:
            faults.append(f"save/QA: {type(save_exc).__name__}: {save_exc}")

        if w_mm > case.max_width_mm + 0.25:
            faults.append(f"width {w_mm:.2f} mm > {case.max_width_mm} mm")

        min_allowed_pt = min((OWN_SMALL_TEXT_PT.get(k, 6.0) for k in used_kinds), default=6.0)
        if min_text_pt is not None and min_text_pt < min_allowed_pt - 0.05:
            faults.append(f"smallest text {min_text_pt:.2f} pt < {min_allowed_pt:.1f} pt")

        if min_head_mm is not None and min_head_mm < SMALLEST_HEAD_MM - 0.25:
            faults.append(f"smallest head {min_head_mm:.2f} mm < {SMALLEST_HEAD_MM:.1f} mm")

        warn_texts = [str(w.message) for w in caught]
        if h_mm > _PAGE_HEIGHT_MM + 0.5:
            if not any("a page holds 240" in wt and ("rows 1 to" in wt or "size=" in wt) for wt in warn_texts):
                faults.append(f"height {h_mm:.1f} mm > 240 mm without split advice warning")

        return {
            "case_id": case.case_id,
            "kind": case.kind,
            "conditions": case.conditions,
            "names": case.names,
            "layout": case.layout,
            "max_width_mm": case.max_width_mm,
            "result": "failed" if faults else "drawn",
            "message": "; ".join(faults) if faults else "ok",
            "width_mm": round(w_mm, 2),
            "height_mm": round(h_mm, 2),
            "smallest_text_pt": round(min_text_pt, 2) if min_text_pt is not None else "",
            "smallest_head_mm": round(min_head_mm, 2) if min_head_mm is not None else "",
        }
    finally:
        plt.close("all")


def test_pairwise_table_covers_every_allowed_pair():
    assert PAIRWISE_CASES == generate_pairwise_cases()  # deterministic
    assert set(KINDS) == set(PANELS)
    for pair, reason in EXCLUDED_KIND_CONDITIONS.items():
        assert pair[0] in KINDS and pair[1] in CONDITIONS
        assert isinstance(reason, str) and len(reason) >= 15

    factors = (KINDS, CONDITIONS, NAMESTYLES, LAYOUTS, WIDTHS)
    covered = {(i, row[i + 1], j, row[j + 1]) for row in PAIRWISE_CASES for i in range(5) for j in range(i + 1, 5)}
    for row in PAIRWISE_CASES:
        assert (row.kind, row.conditions) not in EXCLUDED_KIND_CONDITIONS

    for i in range(5):
        for j in range(i + 1, 5):
            for vi in factors[i]:
                for vj in factors[j]:
                    if (i, j) == (0, 1) and (vi, vj) in EXCLUDED_KIND_CONDITIONS:
                        assert (i, vi, j, vj) not in covered
                    else:
                        assert (i, vi, j, vj) in covered, f"Missing pair ({i}={vi!r}, {j}={vj!r})"


@pytest.mark.slow
@pytest.mark.parametrize(
    "case", PAIRWISE_CASES, ids=lambda c: f"{c.case_id}-{c.kind}-c{c.conditions}-{c.names}-{c.layout}-w{c.max_width_mm}"
)
def test_pairwise_compose_pressure(case, tmp_path):
    outcome = evaluate_compose_case(case, tmp_path)
    assert outcome["result"] in ("drawn", "refused"), f"{case}: {outcome['message']}"


# ---------------------------------------------------------------------------
# Metamorphic checks (Card S1 Part 3)
# ---------------------------------------------------------------------------


def _extract_panel_artist_data(axes_list, fig) -> dict[str, object]:
    """Extract artist-level drawn numbers, colours, colour limits, and units from ``axes_list``."""
    from matplotlib import colors as mcolors
    from matplotlib.collections import QuadMesh
    from brainplot._qa import _is_reference_transform

    lines_sig = []
    patches_sig = []
    colls_sig = []
    imgs_sig = []
    units_sig = []

    for ax in axes_list:
        if ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None:
            continue
        for ln in ax.lines:
            if not ln.get_visible() or _is_reference_transform(ln, ax):
                continue
            lines_sig.append(
                (
                    str(ln.get_label() or ""),
                    mcolors.to_hex(ln.get_color()).lower(),
                    np.asarray(ln.get_xdata(), dtype=float).copy(),
                    np.asarray(ln.get_ydata(), dtype=float).copy(),
                )
            )
        for p in ax.patches:
            if p is ax.patch or not p.get_visible() or _is_reference_transform(p, ax):
                continue
            if hasattr(p, "get_xy") and hasattr(p, "get_width") and hasattr(p, "get_height"):
                x0, y0 = p.get_xy()
                geom = np.array([x0, y0, p.get_width(), p.get_height()], dtype=float)
            else:
                geom = np.asarray(p.get_path().vertices, dtype=float).ravel().copy()
            patches_sig.append((mcolors.to_hex(p.get_facecolor(), keep_alpha=False).lower(), geom))
        for coll in ax.collections:
            if not coll.get_visible() or _is_reference_transform(coll, ax):
                continue
            if isinstance(coll, QuadMesh) and coll.get_array() is not None:
                arr = np.ma.filled(np.asarray(coll.get_array(), dtype=float), np.nan).copy()
                colls_sig.append(("quadmesh", tuple(float(v) for v in coll.get_clim()), arr))
                continue
            offs = np.asarray(coll.get_offsets(), dtype=float)
            paths = [np.asarray(pth.vertices, dtype=float).copy() for pth in coll.get_paths()]
            fcs = (
                tuple(mcolors.to_hex(c, keep_alpha=False).lower() for c in np.atleast_2d(coll.get_facecolor())[:4])
                if len(coll.get_facecolor())
                else ()
            )
            if offs.size > 2:
                colls_sig.append(("offsets", fcs, offs.copy()))
            elif paths:
                colls_sig.append(("paths", fcs, np.concatenate(paths, axis=0)))
        for im in ax.images:
            if not im.get_visible() or im.get_array() is None:
                continue
            arr = np.ma.filled(np.asarray(im.get_array(), dtype=float), np.nan).copy()
            clim = tuple(float(v) for v in im.get_clim()) if arr.ndim == 2 else ()
            imgs_sig.append((clim, arr))
        units_sig.append((ax.get_xlabel(), ax.get_ylabel()))

    cbar_units = sorted(
        {
            ax.yaxis.label.get_text()
            for ax in fig.axes
            if (ax.get_label() == "<colorbar>" or getattr(ax, "_colorbar", None) is not None)
            and ax.yaxis.label.get_text()
        }
    )
    return {
        "lines": lines_sig,
        "patches": patches_sig,
        "colls": colls_sig,
        "imgs": imgs_sig,
        "units": units_sig,
        "cbar_units": cbar_units,
    }


def _assert_same_artist_data(sig_a: dict, sig_b: dict, *, context: str = "") -> None:
    assert len(sig_a["lines"]) == len(sig_b["lines"]), f"{context}: line count"
    for (la, ca, xa, ya), (lb, cb, xb, yb) in zip(sig_a["lines"], sig_b["lines"]):
        assert ca == cb, f"{context}: line {la!r} colour {ca} != {cb}"
        np.testing.assert_allclose(xa, xb, atol=1e-7, equal_nan=True, err_msg=f"{context}: line {la!r} xdata")
        np.testing.assert_allclose(ya, yb, atol=1e-7, equal_nan=True, err_msg=f"{context}: line {la!r} ydata")

    assert len(sig_a["patches"]) == len(sig_b["patches"]), f"{context}: patch count"
    for (ca, ga), (cb, gb) in zip(sig_a["patches"], sig_b["patches"]):
        assert ca == cb, f"{context}: patch colour {ca} != {cb}"
        np.testing.assert_allclose(ga, gb, atol=1e-6, equal_nan=True, err_msg=f"{context}: patch geometry")

    assert len(sig_a["colls"]) == len(sig_b["colls"]), f"{context}: collection count"
    for (ka, ca, da), (kb, cb, db) in zip(sig_a["colls"], sig_b["colls"]):
        assert ka == kb and ca == cb, f"{context}: collection {ka}/{ca} != {kb}/{cb}"
        np.testing.assert_allclose(da, db, atol=1e-6, equal_nan=True, err_msg=f"{context}: collection {ka} data")

    assert len(sig_a["imgs"]) == len(sig_b["imgs"]), f"{context}: image count"
    for (cla, aa), (clb, ab) in zip(sig_a["imgs"], sig_b["imgs"]):
        assert cla == pytest.approx(clb, rel=1e-5, abs=1e-7), f"{context}: image clim {cla} != {clb}"
        np.testing.assert_allclose(aa, ab, atol=1e-5, equal_nan=True, err_msg=f"{context}: image array")

    assert sig_a["units"] == sig_b["units"], f"{context}: axis units {sig_a['units']} != {sig_b['units']}"
    if sig_a["cbar_units"] and not sig_b.get("_mixed_cbars"):
        assert set(sig_a["cbar_units"]) <= set(sig_b["cbar_units"]), (
            f"{context}: colorbar units {sig_a['cbar_units']} not in {sig_b['cbar_units']}"
        )


def _draw_kind_alone(name: str):
    old = single.bp
    single.bp = bp
    try:
        if name == "waveform":
            return bp.erp.waveform(two(), picks=["O1", "O2"])
        if name == "topomap":
            return bp.topo.topomap(two(), windows=(0.1, 0.2))
        return single.DRAW[name]()
    finally:
        single.bp = old


def _primary_data_axes(disp) -> list:
    if hasattr(disp.fig, "_brainplot_compose_slots"):
        return disp.fig._brainplot_compose_slots["0.0"]
    return [
        ax
        for ax in disp.fig.axes
        if ax.get_label() != "<colorbar>"
        and getattr(ax, "_colorbar", None) is None
        and not getattr(ax, "_brainplot_spatial_inset", False)
    ]


def _check_metamorphic_kind(name: str) -> None:
    other = "forest" if name == "null" else "null"

    d_alone = _draw_kind_alone(name)
    sig_alone = _extract_panel_artist_data(_primary_data_axes(d_alone), d_alone.fig)
    plt.close("all")

    d_one = bp.compose([PANELS[name]()])
    sig_one = _extract_panel_artist_data(d_one.fig._brainplot_compose_slots["0.0"], d_one.fig)
    plt.close("all")

    d_beside = bp.compose([PANELS[name](), PANELS[other]()])
    d_beside.fig.canvas.draw()
    slots_ab = d_beside.fig._brainplot_compose_slots
    sig_beside = _extract_panel_artist_data(slots_ab["0.0"], d_beside.fig)
    sig_other_ab = _extract_panel_artist_data(slots_ab["0.1"], d_beside.fig)
    x_a_before = slots_ab["0.0"][0].get_position().x0
    x_b_before = slots_ab["0.1"][0].get_position().x0
    assert x_a_before < x_b_before
    plt.close("all")

    d_swap = bp.compose([PANELS[other](), PANELS[name]()])
    d_swap.fig.canvas.draw()
    slots_ba = d_swap.fig._brainplot_compose_slots
    sig_swapped = _extract_panel_artist_data(slots_ba["0.1"], d_swap.fig)
    sig_other_ba = _extract_panel_artist_data(slots_ba["0.0"], d_swap.fig)
    x_b_after = slots_ba["0.0"][0].get_position().x0
    x_a_after = slots_ba["0.1"][0].get_position().x0
    assert x_b_after < x_a_after
    plt.close("all")

    d_below = bp.compose([PANELS[other]()], [PANELS[name]()])
    sig_below = _extract_panel_artist_data(d_below.fig._brainplot_compose_slots["1.0"], d_below.fig)
    plt.close("all")

    # 1. Standalone vs alone in compose, beside another, and below another
    _assert_same_artist_data(sig_alone, sig_one, context=f"{name} alone->compose([p])")
    _assert_same_artist_data(sig_alone, sig_beside, context=f"{name} alone->beside")
    _assert_same_artist_data(sig_alone, sig_below, context=f"{name} alone->below")
    # 2. Adding an unrelated panel leaves data alone
    _assert_same_artist_data(sig_one, sig_beside, context=f"{name} add_unrelated_beside")
    _assert_same_artist_data(sig_one, sig_below, context=f"{name} add_unrelated_below")
    # 3. Swapping two panels moves them and changes nothing else
    _assert_same_artist_data(sig_beside, sig_swapped, context=f"{name} swap_target")
    _assert_same_artist_data(sig_other_ab, sig_other_ba, context=f"{name} swap_partner")


@pytest.mark.slow
@pytest.mark.parametrize("name", KINDS)
def test_metamorphic_panel_invariance_across_compose(name):
    _check_metamorphic_kind(name)


@pytest.mark.slow
def test_metamorphic_spot_check_and_swap():
    for name in ("waveform", "tfr"):
        _check_metamorphic_kind(name)


def _qa_ok(display):
    display.qa(strict=True)
    plt.close("all")
    return display


def _check_p0_volts_map_and_fixed_vlim(_tmp_path):
    arr_v = np.linspace(-3e-6, 4e-6, 13)
    d = bp.compose(
        [
            bp.topo.topomap.panel(arr_v, info=single.info(), unit="V"),
            bp.topo.topomap.panel({"Face": evoked(5.0)}, windows=(0.1, 0.2), vlim=(-2, 2)),
            bp.topo.topomap.panel({"Face": evoked(1.0)}, windows=(0.1, 0.2)),
        ]
    )
    d.qa(strict=True)
    slots = d.fig._brainplot_compose_slots
    assert 3.5 <= slots["0.0"][0].images[0].get_clim()[1] <= 6.0
    assert slots["0.2"][0].images[0].get_clim() == (-4.5, 4.5)
    plt.close("all")


def _check_p0_waveform_unit_isolation(_tmp_path):
    t_curves = {"Face": np.ones((8, T.size)) * 1.2, "Car": np.ones((8, T.size)) * 0.8}
    d = bp.compose(
        [bp.erp.waveform.panel(two(), picks=["O1"]), bp.erp.difference.panel(t_curves, times=T, ylabel="t-value")]
    )
    d.qa(strict=True)
    slots = d.fig._brainplot_compose_slots
    assert slots["0.0"][0].get_ylim() != slots["0.1"][0].get_ylim()


def _check_p1_qq_shared_legend(_tmp_path):
    _qa_ok(bp.compose([build_stress_panel("qq", 2, "short", 0), build_stress_panel("qq", 2, "short", 1)]))


def _check_p1_split_panel_error(_tmp_path):
    crossed = {"A/1": evoked(), "A/2": evoked(0.8), "B/1": evoked(0.9), "B/2": evoked(0.7)}
    with pytest.raises(ValueError, match=r"waveform\.panel.*split=.*bp\.compose") as err:
        bp.compose([bp.erp.waveform.panel(crossed, picks="O1", split=0)])
    assert "ax=" not in str(err.value)


def _check_p1_fixed_overflow_and_templates_spacing(_tmp_path):
    with pytest.raises(ValueError, match="more rows"):
        bp.compose([PANELS["network"]() for _ in range(4)], max_width_mm=88)
    d = bp.compose([build_stress_panel("templates", 1, "chinese", 0), build_stress_panel("templates", 1, "chinese", 1)])
    d.qa(strict=True)
    r = d.fig.canvas.get_renderer()
    heads = [
        (hb[2] - hb[0]) * 25.4 / d.fig.dpi
        for ax in d.fig.axes
        if (hb := measure_head_outline_bbox_px(ax, r)) is not None
    ]
    assert min(heads) >= SMALLEST_HEAD_MM - 0.1


def _check_p1_legends_and_wrapped_title(_tmp_path):
    long2 = {name: evoked(1.0 + 0.2 * i) for i, name in enumerate(make_condition_names("long", 2))}
    title = make_condition_names("long", 1)[0]
    _qa_ok(
        bp.compose(
            [bp.erp.waveform.panel(long2, picks=["O1"]), bp.erp.waveform.panel(long2, picks=["O2"])],
            [bp.source.envelope.panel(np.ones((6, T.size)), times=T, title=title)],
            max_width_mm=88,
        )
    )


def _check_p1_heatmap_contrast_and_crowded_ticks(_tmp_path):
    m = np.array([[-1.07, -1.27, 0.13, 0.81, 0.53], [0.25, -1.29, 1.37, -1.97, -1.71]])
    cn_cols = make_condition_names("chinese", 5)
    _qa_ok(
        bp.compose(
            [bp.stats.heatmap.panel(m), bp.stats.heatmap.panel(m * 0.9)],
            [bp.stats.heatmap.panel(m, col_labels=cn_cols)],
            max_width_mm=88,
        )
    )


FAST_BREAKING_CASES = {
    "p0_volts_map_and_fixed_vlim": _check_p0_volts_map_and_fixed_vlim,
    "p0_waveform_unit_isolation": _check_p0_waveform_unit_isolation,
    "p1_qq_shared_legend": _check_p1_qq_shared_legend,
    "p1_split_panel_error": _check_p1_split_panel_error,
    "p1_fixed_overflow_and_templates_spacing": _check_p1_fixed_overflow_and_templates_spacing,
    "p1_legends_and_wrapped_title": _check_p1_legends_and_wrapped_title,
    "p1_heatmap_contrast_and_crowded_ticks": _check_p1_heatmap_contrast_and_crowded_ticks,
}


@pytest.mark.parametrize("case_name", FAST_BREAKING_CASES)
def test_fast_breaking_cases(case_name, tmp_path):
    FAST_BREAKING_CASES[case_name](tmp_path)


@pytest.mark.slow
def test_metamorphic_scale_sharing_and_isolation_rules():
    # 1. Waveforms of same conditions and same unit share ylim; different y-axis units do not share ylim.
    d_same = bp.compose(
        [
            bp.erp.waveform.panel(two(), picks=["O1"]),
            bp.erp.waveform.panel({"Face": evoked(2.0), "Car": evoked(1.4)}, picks=["O2"]),
        ]
    )
    s_same = d_same.fig._brainplot_compose_slots
    assert s_same["0.0"][0].get_ylim() == s_same["0.1"][0].get_ylim()

    t_curves = {"Face": np.ones((8, T.size)) * 1.2, "Car": np.ones((8, T.size)) * 0.8}
    d_diff_unit = bp.compose(
        [bp.erp.waveform.panel(two(), picks=["O1"]), bp.erp.difference.panel(t_curves, times=T, ylabel="t-value")]
    )
    s_du = d_diff_unit.fig._brainplot_compose_slots
    assert s_du["0.0"][0].get_ylim() != s_du["0.1"][0].get_ylim()

    # 2. Topomap array in Volts gets microvolt vlim matching standalone topomap (not 1e-6 V saturation),
    #    and a panel with explicit vlim= does not pollute its neighbour's automatic vlim.
    arr_v = np.linspace(-3e-6, 4e-6, 13)
    d_v_alone = bp.topo.topomap(arr_v, info=single.info(), unit="V")
    d_v_comp = bp.compose([bp.topo.topomap.panel(arr_v, info=single.info(), unit="V")])
    clim_comp = d_v_comp.fig._brainplot_compose_slots["0.0"][0].images[0].get_clim()
    assert clim_comp[1] > 1.0 and abs(clim_comp[1] - d_v_alone.ax.images[0].get_clim()[1]) < 0.5

    big5 = {"Face": evoked(5.0), "Car": evoked(4.0)}
    d_norm = bp.compose([topo()])
    d_with_fixed = bp.compose([topo(big5, vlim=(-2, 2)), topo()])
    assert (
        d_with_fixed.fig._brainplot_compose_slots["0.1"][0].images[0].get_clim()
        == d_norm.fig._brainplot_compose_slots["0.0"][0].images[0].get_clim()
    )

    # 3. Spectrograms of the same unit within 10x share vlim; different measures (dB vs ITC) stay apart.
    freqs = np.arange(4.0, 10.0)
    a_img = np.linspace(-1.5, 1.5, 6 * T.size).reshape(6, T.size)
    b_img = np.linspace(-3.0, 3.0, 6 * T.size).reshape(6, T.size)
    d_tfr = bp.compose(
        [
            bp.tfr.tfr.panel(a_img, times=T, freqs=freqs, unit="dB"),
            bp.tfr.tfr.panel(b_img, times=T, freqs=freqs, unit="dB"),
        ]
    )
    s_tfr = d_tfr.fig._brainplot_compose_slots
    c0 = (s_tfr["0.0"][0].collections or s_tfr["0.0"][0].images)[0].get_clim()
    c1 = (s_tfr["0.1"][0].collections or s_tfr["0.1"][0].images)[0].get_clim()
    assert c0 == c1 == (-3.0, 3.0)


if __name__ == "__main__":
    import tempfile
    from pathlib import Path

    single.bp = _Panels()
    for a, b in itertools.combinations(PANELS, 2):
        for rows in ([[a, b]], [[a], [b]]):
            try:
                saved(bp.compose(*[[PANELS[n]() for n in row] for row in rows]), Path(tempfile.gettempdir()))
            except Exception as exc:
                print(rows, type(exc).__name__, str(exc)[:300], flush=True)
            plt.close("all")
