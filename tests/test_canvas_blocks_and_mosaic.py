"""Regression tests for two-level canvas building blocks, in-memory mosaic,
significance_mask bars, schema physical units, ingest domain delegation,
and lazy optional dependencies / explicit legacy mode in waveform.py.
"""

from __future__ import annotations

import io
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import brainplot as bp
from brainplot._readers.schema import AnalysisBundle, ElectrodeMontage, PhysicalUnits, Provenance
from brainplot._render.topomap import plot_topomap, plot_topomap_row
from brainplot._render.waveform import (
    _is_legacy_style,
    plot_erp_topo_grid,
    plot_erp_waveform,
    render_erp_topo_grid,
)
from brainplot.ingest import plot_loaded
from brainplot.mosaic import Mosaic, mosaic, subfig_grid

_CHANNELS_7 = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1", "O2"]


def _make_info(ch_names: list[str] = _CHANNELS_7, sfreq: float = 100.0) -> mne.Info:
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info.set_montage(montage)
    return info


def _make_evoked(seed: int = 0) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    info = _make_info()
    times = np.linspace(-0.2, 0.6, 81)
    wave = np.sin(2.0 * np.pi * 2.5 * times) * 4e-6
    data = wave[None, :] + rng.normal(0.0, 0.5e-6, size=(len(_CHANNELS_7), times.size))
    return mne.EvokedArray(data, info, tmin=-0.2, comment="Target")


def _snapshot_fig_state(fig: Figure) -> tuple[tuple[float, float], tuple[float, float, float, float], type | None]:
    size = tuple(float(v) for v in fig.get_size_inches())
    face = tuple(float(v) for v in mcolors.to_rgba(fig.get_facecolor()))
    engine = fig.get_layout_engine()
    return size, face, (type(engine) if engine is not None else None)


def _assert_fig_state_preserved(
    fig: Figure,
    before: tuple[tuple[float, float], tuple[float, float, float, float], type | None],
) -> None:
    size_after, face_after, engine_after = _snapshot_fig_state(fig)
    assert np.allclose(size_after, before[0], atol=1e-6), f"figsize mutated: {before[0]} -> {size_after}"
    assert np.allclose(face_after, before[1], atol=1e-6), f"facecolor mutated: {before[1]} -> {face_after}"
    assert engine_after is before[2], f"layout_engine mutated: {before[2]} -> {engine_after}"


# ===========================================================================
# 1. Non-invasive external canvas contract (ax=, cax=, subfig=)
# ===========================================================================


@pytest.mark.parametrize("layout_engine", [None, "constrained"])
def test_plot_topomap_preserves_external_figure_state(layout_engine: str | None) -> None:
    evoked = _make_evoked()
    fig = Figure(figsize=(7.2, 4.1), dpi=120, facecolor="#F4F0EA", layout=layout_engine)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 0.08, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    subfig = fig.add_subfigure(gs[0, 2])
    before = _snapshot_fig_state(fig)

    out_ax = plot_topomap(evoked, time=0.25, ax=ax, cax=cax)
    assert out_ax is ax
    _assert_fig_state_preserved(fig, before)
    assert len(cax.get_yticks()) >= 2

    out_ax2 = plot_topomap(evoked, time=0.35, subfig=subfig)
    assert out_ax2 in subfig.axes
    _assert_fig_state_preserved(fig, before)


@pytest.mark.parametrize("layout_engine", [None, "constrained"])
def test_plot_topomap_row_preserves_external_figure_state(layout_engine: str | None) -> None:
    evoked = _make_evoked()
    fig = Figure(figsize=(8.5, 4.4), dpi=120, facecolor="#EFECE6", layout=layout_engine)
    FigureCanvasAgg(fig)
    sf_top, sf_bot = fig.subfigures(2, 1)
    row_axes = list(sf_top.subplots(1, 3))
    cax_ext = sf_top.add_axes([0.92, 0.15, 0.02, 0.7]) if layout_engine is None else None
    before = _snapshot_fig_state(fig)

    ret1 = plot_topomap_row(evoked, times=[0.1, 0.25, 0.4], axes=row_axes, cax=cax_ext)
    assert ret1 is fig
    _assert_fig_state_preserved(fig, before)

    ret2 = plot_topomap_row(evoked, times=[0.1, 0.25, 0.4], subfig=sf_bot, group_title="Row")
    assert ret2 is fig
    _assert_fig_state_preserved(fig, before)
    assert len(sf_bot.axes) >= 3


@pytest.mark.parametrize("layout_engine", [None, "constrained"])
def test_render_erp_topo_grid_preserves_external_figure_state(layout_engine: str | None) -> None:
    evoked = _make_evoked()
    means = (evoked.data * 1e6)[None, :, :]

    # External subfig
    fig1 = Figure(figsize=(8.0, 5.5), dpi=120, facecolor="#F5F3EE", layout=layout_engine)
    FigureCanvasAgg(fig1)
    sf1, _ = fig1.subfigures(1, 2)
    before1 = _snapshot_fig_state(fig1)
    ret1, meta1 = render_erp_topo_grid(evoked.info, evoked.times, means, labels=["Target"], subfig=sf1)
    assert ret1 is fig1
    assert len(meta1["channel_axes"]) == len(_CHANNELS_7)
    _assert_fig_state_preserved(fig1, before1)

    # External ax
    fig2 = Figure(figsize=(8.0, 5.5), dpi=120, facecolor="#F5F3EE", layout=layout_engine)
    FigureCanvasAgg(fig2)
    ax_host = fig2.add_subplot(111)
    before2 = _snapshot_fig_state(fig2)
    ret2 = plot_erp_topo_grid(evoked, ax=ax_host)
    assert ret2 is fig2
    _assert_fig_state_preserved(fig2, before2)
    assert len(ax_host.child_axes) >= len(_CHANNELS_7)

    # External fig
    fig3 = Figure(figsize=(7.0, 5.0), dpi=120, facecolor="#F5F3EE", layout=layout_engine)
    FigureCanvasAgg(fig3)
    before3 = _snapshot_fig_state(fig3)
    ret3, _ = render_erp_topo_grid(evoked.info, evoked.times, means, labels=["Target"], fig=fig3)
    assert ret3 is fig3
    _assert_fig_state_preserved(fig3, before3)


@pytest.mark.parametrize("layout_engine", [None, "constrained"])
def test_erp_and_tfr_domain_plot_preserve_external_figure_state(layout_engine: str | None) -> None:
    evoked = _make_evoked()
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.linspace(4.0, 30.0, 12)
    tfr_mat = np.sin(np.outer(np.linspace(0, np.pi, freqs.size), times * 6.0))

    fig = Figure(figsize=(9.5, 5.5), dpi=120, facecolor="#F3F4F6", layout=layout_engine)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2)
    ax_erp = fig.add_subplot(gs[0, 0])
    sf_erp = fig.add_subfigure(gs[0, 1])
    ax_tfr = fig.add_subplot(gs[1, 0])
    sf_tfr = fig.add_subfigure(gs[1, 1])
    before = _snapshot_fig_state(fig)

    d_erp_ax = bp.erp.plot(evoked, picks=["Cz"], ax=ax_erp)
    assert d_erp_ax.fig is fig
    _assert_fig_state_preserved(fig, before)

    d_erp_sf = bp.erp.plot(evoked, picks=["O1"], subfig=sf_erp)
    assert d_erp_sf.fig is fig
    _assert_fig_state_preserved(fig, before)

    d_tfr_ax = bp.tfr.plot(tfr_mat, times=times, freqs=freqs, unit="dB", ax=ax_tfr)
    assert d_tfr_ax.fig is fig
    _assert_fig_state_preserved(fig, before)

    d_tfr_sf = bp.tfr.plot(tfr_mat, times=times, freqs=freqs, unit="dB", subfig=sf_tfr)
    assert d_tfr_sf.fig is fig
    _assert_fig_state_preserved(fig, before)


def test_conflicting_ax_and_subfig_raises() -> None:
    evoked = _make_evoked()
    fig = Figure(figsize=(6, 4))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(121)
    sf = fig.add_subfigure(fig.add_gridspec(1, 2)[0, 1])
    with pytest.raises(ValueError, match="Cannot specify both"):
        plot_topomap(evoked, time=0.2, ax=ax, subfig=sf)
    with pytest.raises(ValueError, match="Cannot specify both"):
        bp.erp.plot(evoked, picks=["Cz"], ax=ax, subfig=sf)
    with pytest.raises(ValueError, match="Cannot specify both"):
        bp.tfr.plot(np.ones((4, 10)), times=np.linspace(0, 1, 10), freqs=[4, 8, 12, 16], ax=ax, subfig=sf)


# ===========================================================================
# 2. In-memory mosaic() composition (ERP + topomap row + TFR)
# ===========================================================================


def test_mosaic_composes_erp_topo_row_and_tfr_without_rcparams_mutation() -> None:
    evoked = _make_evoked()
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.linspace(4.0, 32.0, 14)
    tfr_mat = np.cos(np.outer(np.linspace(0, np.pi, freqs.size), times * 5.0))
    rc_before = dict(matplotlib.rcParams)

    with mosaic(
        [["erp", "tfr"], ["topo", "topo"]],
        figsize=(9.2, 5.8),
        layout_engine="constrained",
        subfigure_keys={"tfr", "topo"},
        height_ratios=[1.2, 0.9],
    ) as m:
        assert isinstance(m, Mosaic)
        assert "erp" in m.axes
        assert {"tfr", "topo"} == set(m.subfigs.keys())

        d_erp = bp.erp.plot(
            evoked,
            picks=["Cz"],
            ax=m.ax("erp"),
            significance_mask=[(0.15, 0.35)],
        )
        d_tfr = bp.tfr.plot(
            tfr_mat,
            times=times,
            freqs=freqs,
            unit="dB",
            subfig=m.subfig("tfr"),
            significance_mask=[(0.10, 0.30)],
        )
        d_topo = bp.topo.plot(
            evoked,
            times=[0.10, 0.25, 0.40],
            subfig=m.subfig("topo"),
        )
        m.label_panels()
        disp = m.to_display()

    assert d_erp.fig is m.fig
    assert d_tfr.fig is m.fig
    assert d_topo.fig is m.fig
    assert disp.fig is m.fig

    # Non-empty artists in every panel
    assert len(m.ax("erp").lines) >= 2
    assert any(len(ax.collections) > 0 for ax in m.subfig("tfr").axes)
    assert any(len(ax.images) > 0 for ax in m.subfig("topo").axes)

    # Renders cleanly to PNG with zero layout crashes
    buf = io.BytesIO()
    m.fig.savefig(buf, format="png", dpi=100)
    assert buf.getvalue()[:8] == b"\x89PNG\r\n\x1a\n"

    # Zero global rcParams mutation
    assert dict(matplotlib.rcParams) == rc_before


def test_mosaic_ascii_and_subfig_grid_and_validation() -> None:
    m_ascii = mosaic("AB\nCC", subfigure_keys="all")
    assert set(m_ascii.subfigs.keys()) == {"A", "B", "C"}
    assert len(m_ascii.axes) == 0

    fig, grid = subfig_grid(2, 2, figsize=(6.0, 5.0))
    assert grid.shape == (2, 2)
    assert fig is grid[0, 0].figure

    with pytest.raises(ValueError, match="contiguous rectangle"):
        mosaic("AA\nAB")
    with pytest.raises(ValueError, match="unknown panel key"):
        mosaic("AB", subfigure_keys={"Z"})


# ===========================================================================
# 3. Lightweight significance_mask bars on ERP & TFR panels
# ===========================================================================


@pytest.mark.parametrize("polarity", ["positive_up", "negative_up"])
def test_erp_significance_mask_boolean_and_intervals(polarity: str) -> None:
    times = np.linspace(-0.2, 0.6, 81)
    wave = np.sin(2.0 * np.pi * 2.0 * times) * 3.0
    bool_mask = (times >= 0.15) & (times <= 0.35)

    disp_bool = bp.erp.plot(wave, times=times, unit="uV", polarity=polarity, significance_mask=bool_mask)
    sig_lines = [ln for ln in disp_bool.ax.lines if getattr(ln, "_brainplot_sig_bar", False)]
    assert len(sig_lines) == 1
    x0, x1 = sig_lines[0].get_xdata()
    masked_t = times[bool_mask]
    assert x0 <= masked_t[0] + 1e-9 and x1 >= masked_t[-1] - 1e-9
    plt.close(disp_bool.fig)

    disp_int = bp.erp.plot(
        wave,
        times=times,
        unit="uV",
        polarity=polarity,
        significance_mask=[(0.05, 0.15), (0.30, 0.45)],
    )
    sig_lines_int = [ln for ln in disp_int.ax.lines if getattr(ln, "_brainplot_sig_bar", False)]
    assert len(sig_lines_int) == 2
    plt.close(disp_int.fig)


def test_tfr_significance_mask_boolean_and_intervals() -> None:
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.linspace(4.0, 30.0, 10)
    mat = np.sin(np.outer(np.linspace(0, np.pi, freqs.size), times * 4.0))
    bool_mask = (times >= 0.10) & (times <= 0.30)

    disp_bool = bp.tfr.plot(mat, times=times, freqs=freqs, unit="dB", significance_mask=bool_mask)
    sig_lines = [ln for ln in disp_bool.ax.lines if getattr(ln, "_brainplot_sig_bar", False)]
    assert len(sig_lines) == 1
    plt.close(disp_bool.fig)

    disp_int = bp.tfr.plot(mat, times=times, freqs=freqs, unit="dB", significance_mask=[(0.0, 0.2), (0.35, 0.5)])
    sig_lines_int = [ln for ln in disp_int.ax.lines if getattr(ln, "_brainplot_sig_bar", False)]
    assert len(sig_lines_int) == 2
    plt.close(disp_int.fig)


def test_significance_mask_validation_errors() -> None:
    times = np.linspace(-0.2, 0.6, 41)
    wave = np.zeros_like(times)
    with pytest.raises(ValueError, match="length"):
        bp.erp.plot(wave, times=times, unit="uV", significance_mask=np.ones(10, dtype=bool))
    with pytest.raises(ValueError, match="t_start <= t_end"):
        bp.erp.plot(wave, times=times, unit="uV", significance_mask=[(0.4, 0.1)])


# ===========================================================================
# 4. schema.py physical units & ingest.py domain delegation
# ===========================================================================


def test_schema_to_tfr_and_microstate_payload_real_physical_units() -> None:
    # TFR power with missing power_unit -> real physical unit (not "a.u.")
    tfr_bundle = AnalysisBundle(
        data=np.ones((4, 6, 20), dtype=np.float64),
        ch_names=["Fz", "Cz", "Pz", "Oz"],
        times_ms=np.linspace(-100.0, 500.0, 20),
        freqs_hz=np.linspace(4.0, 24.0, 6),
        units=PhysicalUnits(power_unit=None),
        provenance=Provenance(source_software="fieldtrip", artifact_type="tfr"),
    )
    tfr_p = tfr_bundle.to_tfr_payload()
    assert tfr_p["unit"] == "uV^2/Hz"
    assert tfr_p["power_unit"] == "uV^2/Hz"
    assert tfr_p["time_unit"] == "ms"
    assert tfr_p["freq_unit"] == "Hz"

    # TFR ITC -> "fraction"
    itc_bundle = AnalysisBundle(
        data=np.full((4, 6, 20), 0.4, dtype=np.float64),
        ch_names=["Fz", "Cz", "Pz", "Oz"],
        times_ms=np.linspace(-100.0, 500.0, 20),
        freqs_hz=np.linspace(4.0, 24.0, 6),
        units=PhysicalUnits(power_unit=None),
        provenance=Provenance(source_software="eeglab", artifact_type="tfr"),
        aux={"measure": "itc"},
    )
    itc_p = itc_bundle.to_tfr_payload()
    assert itc_p["unit"] == "fraction"

    # Microstate segmentation -> real physical voltage & time units
    seg_bundle = AnalysisBundle(
        data=np.array([1, 1, 2, 2, 3, 3], dtype=int),
        ch_names=["Fz", "Cz", "Pz", "Oz"],
        times_ms=np.linspace(0.0, 50.0, 6),
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms"),
        provenance=Provenance(source_software="cartool", artifact_type="segmentation"),
        aux={"gfp": np.linspace(1.0, 2.0, 6), "n_clusters": 3},
    )
    seg_p = seg_bundle.to_microstate_payload()
    assert seg_p["unit"] == "uV"
    assert seg_p["voltage_unit"] == "uV"
    assert seg_p["time_unit"] == "ms"

    # Microstate templates -> real physical voltage & coord units
    tpl_bundle = AnalysisBundle(
        data=np.ones((4, 4), dtype=np.float64),
        ch_names=["Fz", "Cz", "Pz", "Oz"],
        units=PhysicalUnits(voltage_unit="uV", coord_unit="m"),
        provenance=Provenance(source_software="cartool", artifact_type="templates"),
    )
    tpl_p = tpl_bundle.to_microstate_payload()
    assert tpl_p["unit"] == "uV"
    assert tpl_p["voltage_unit"] == "uV"
    assert tpl_p["coord_unit"] == "m"


def test_ingest_delegates_templates_montage_table_to_domain_apis(monkeypatch: pytest.MonkeyPatch) -> None:
    ingest_src = Path(bp.__file__).resolve().parent / "ingest.py"
    assert "plt.subplots" not in ingest_src.read_text(encoding="utf8")

    info = _make_info()
    pos = np.array([ch["loc"][:3] for ch in info["chs"]], dtype=np.float64)
    montage = ElectrodeMontage(ch_names=list(_CHANNELS_7), positions=pos, coord_frame="head", coord_unit="m")

    calls: list[str] = []
    orig_topo_plot = bp.topo.plot
    orig_beh_plot = bp.behavior.plot

    def _spy_topo(*args, **kwargs):
        calls.append("topo")
        return orig_topo_plot(*args, **kwargs)

    def _spy_beh(*args, **kwargs):
        calls.append("behavior")
        return orig_beh_plot(*args, **kwargs)

    monkeypatch.setattr(bp.topo, "plot", _spy_topo)
    monkeypatch.setattr(bp.behavior, "plot", _spy_beh)

    # 1. Templates with montage -> bp.topo.plot(..., kind="row")
    b_tpl = AnalysisBundle(
        data=np.random.default_rng(1).normal(0, 1, (4, len(_CHANNELS_7))),
        ch_names=list(_CHANNELS_7),
        montage=montage,
        provenance=Provenance(source_software="cartool", artifact_type="templates"),
    )
    d_tpl = plot_loaded(b_tpl)
    assert len(d_tpl.axes) == 4
    assert calls[-1] == "topo"
    plt.close(d_tpl.fig)

    # 2. Montage -> bp.topo.plot(..., kind="single", sensors=True, names=True)
    b_mtg = AnalysisBundle(
        data=pos,
        ch_names=list(_CHANNELS_7),
        montage=montage,
        provenance=Provenance(source_software="cartool", artifact_type="montage"),
    )
    d_mtg = plot_loaded(b_mtg)
    assert d_mtg.fig is not None
    assert calls[-1] == "topo"
    plt.close(d_mtg.fig)

    # 3. Table -> bp.behavior.plot(..., kind="bar")
    b_tbl = AnalysisBundle(
        data=np.array([[320.0, 0.95], [350.0, 0.90]], dtype=np.float64),
        ch_names=["rt_ms", "acc"],
        provenance=Provenance(source_software="tabular", artifact_type="table"),
    )
    d_tbl = plot_loaded(b_tbl)
    assert d_tbl.fig is not None
    assert calls[-1] == "behavior"
    plt.close(d_tbl.fig)


# ===========================================================================
# 5. Lazy optional dependencies & explicit style mode in _render/waveform.py
# ===========================================================================


def test_waveform_array_path_does_not_import_mne_or_scipy() -> None:
    code = (
        "import sys, numpy as np\n"
        "from brainplot._render.waveform import plot_erp_waveform\n"
        "t = np.linspace(-0.2, 0.6, 41)\n"
        "ax = plot_erp_waveform(np.sin(2 * np.pi * t), times=t, unit='uV')\n"
        "assert 'mne' not in sys.modules, 'mne was eagerly imported for array ERP!'\n"
        "assert 'scipy' not in sys.modules, 'scipy was eagerly imported for array ERP!'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


def test_waveform_explicit_legacy_style_attribute_and_parameter() -> None:
    @dataclass(frozen=True)
    class _ExplicitStyle:
        name: str
        legacy: bool | None = None
        mode: str | None = None

    # Explicit attribute overrides name string
    assert _is_legacy_style(_ExplicitStyle(name="custom", legacy=True)) is True
    assert _is_legacy_style(_ExplicitStyle(name="legacy", legacy=False)) is False
    assert _is_legacy_style(_ExplicitStyle(name="custom", mode="legacy")) is True
    assert _is_legacy_style(_ExplicitStyle(name="legacy", mode="modern")) is False
    # Explicit parameter overrides attribute
    assert _is_legacy_style(_ExplicitStyle(name="custom", legacy=False), legacy=True) is True
    assert _is_legacy_style(_ExplicitStyle(name="legacy", legacy=True), legacy=False) is False
    # Backwards-compatible fallback when attribute is absent
    assert _is_legacy_style(_ExplicitStyle(name="legacy")) is True
    assert _is_legacy_style(_ExplicitStyle(name="brain-paper")) is False

    # End-to-end call with explicit legacy=True on non-legacy style
    times = np.linspace(-0.2, 0.6, 41)
    ax = plot_erp_waveform(np.sin(2.0 * np.pi * times), times=times, unit="uV", legacy=True)
    assert ax is not None
    plt.close(ax.figure)


# ===========================================================================
# 6. Round-1 blind review regression tests (SubFigure Display, legacy SubFigure,
#    cross-SubFigure ERP image cax, topo kind="psd" subfig, and minor cleanups)
# ===========================================================================


def test_subfigure_hosted_ax_display_wraps_root_figure_and_saves(tmp_path: Path) -> None:
    evoked = _make_evoked()
    info = evoked.info
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.linspace(4.0, 30.0, 10)
    tfr_mat = np.sin(np.outer(np.linspace(0, np.pi, freqs.size), times * 4.0))
    trials = np.sin(2.0 * np.pi * 2.0 * times)[None, :] + np.zeros((10, 1))
    psd_vals = np.linspace(1.0, 0.2, freqs.size)
    band_power = np.linspace(-1.0, 1.0, len(_CHANNELS_7))
    tvals = np.sin(np.outer(np.linspace(0, np.pi, len(_CHANNELS_7)), times * 3.0))

    fig = Figure(figsize=(10.0, 8.0), dpi=100)
    FigureCanvasAgg(fig)
    subfigs = fig.subfigures(3, 3)

    displays = [
        bp.erp.plot(evoked, picks=["Cz"], ax=subfigs[0, 0].add_subplot(111)),
        bp.erp.plot(trials, kind="erpimage", times=times, unit="uV", ax=subfigs[0, 1].add_subplot(111)),
        bp.tfr.plot(tfr_mat, kind="tfr", times=times, freqs=freqs, unit="dB", ax=subfigs[0, 2].add_subplot(111)),
        bp.tfr.plot(
            np.abs(tfr_mat), kind="tfr", measure="itc", times=times, freqs=freqs, ax=subfigs[1, 0].add_subplot(111)
        ),
        bp.tfr.plot(freqs, psd_vals, kind="psd", ax=subfigs[1, 1].add_subplot(111)),
        bp.topo.plot(band_power, info, by="band", ax=subfigs[1, 2].add_subplot(111)),
        bp.stats.plot(tvals, kind="raster", times=times, channels=_CHANNELS_7, ax=subfigs[2, 0].add_subplot(111)),
        bp.topo.plot(evoked, time=0.25, ax=subfigs[2, 1].add_subplot(111)),
        bp.topo.plot(band_power, info, by="band", ax=subfigs[2, 2].add_subplot(111)),
    ]

    for idx, disp in enumerate(displays):
        assert disp.fig is fig, f"Display #{idx} ({disp.kind}) did not wrap root Figure"
        png_bytes = disp._repr_png_()
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    out_png = tmp_path / "subfig_hosted_ax.png"
    # Raw 3x3 subfigure grid intentionally omits colorbars/layout spacing to test root-figure save() plumbing
    displays[0].save(out_png, dpi=100, validate_qa=False)
    assert out_png.exists() and out_png.stat().st_size > 0


def test_erp_waveform_legacy_on_subfigure_and_subfig_ax() -> None:
    times = np.linspace(-0.2, 0.6, 41)
    wave = np.sin(2.0 * np.pi * 2.5 * times) * 3.0

    fig = Figure(figsize=(8.0, 3.6), dpi=100)
    FigureCanvasAgg(fig)
    sf1, sf2 = fig.subfigures(1, 2)
    before = _snapshot_fig_state(fig)

    ax1 = plot_erp_waveform(wave, times=times, unit="uV", subfig=sf1, legacy=True)
    assert ax1 in sf1.axes
    _assert_fig_state_preserved(fig, before)

    ax_hosted = sf2.add_subplot(111)
    disp2 = bp.erp.plot(wave, times=times, unit="uV", ax=ax_hosted, style="legacy")
    assert disp2.fig is fig
    assert disp2.ax is ax_hosted
    _assert_fig_state_preserved(fig, before)
    assert disp2._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"


def test_erp_image_cross_subfigure_cax() -> None:
    times = np.linspace(-0.2, 0.6, 41)
    trials = np.sin(2.0 * np.pi * 2.0 * times)[None, :] + np.linspace(-1.0, 1.0, 12)[:, None]

    # Case 1: subfig=sf + cax on root Figure
    fig1 = Figure(figsize=(7.0, 3.6), dpi=100)
    FigureCanvasAgg(fig1)
    gs1 = fig1.add_gridspec(1, 2, width_ratios=[1.0, 0.06])
    sf1 = fig1.add_subfigure(gs1[0, 0])
    ext_cax1 = fig1.add_subplot(gs1[0, 1])
    before1 = _snapshot_fig_state(fig1)

    disp1 = bp.erp.plot(trials, kind="erpimage_waveform", times=times, unit="uV", subfig=sf1, cax=ext_cax1)
    assert disp1.fig is fig1
    assert len(ext_cax1.get_yticks()) >= 2
    _assert_fig_state_preserved(fig1, before1)

    # Case 2: ax on SubFigure A + cax on SubFigure B
    fig2 = Figure(figsize=(7.0, 3.6), dpi=100)
    FigureCanvasAgg(fig2)
    sf_a, sf_b = fig2.subfigures(1, 2, width_ratios=[1.0, 0.08])
    ax_a = sf_a.add_subplot(111)
    cax_b = sf_b.add_subplot(111)
    before2 = _snapshot_fig_state(fig2)

    disp2 = bp.erp.plot(trials, kind="erpimage", times=times, unit="uV", ax=ax_a, cax=cax_b)
    assert disp2.fig is fig2
    assert len(cax_b.get_yticks()) >= 2
    _assert_fig_state_preserved(fig2, before2)


def test_topo_psd_subfig_and_root_provenance() -> None:
    evoked = _make_evoked()
    info = evoked.info
    band_power = np.linspace(0.5, 2.5, len(_CHANNELS_7))

    class _FakeSpectrum:
        def __init__(self, spec_info: mne.Info) -> None:
            self.info = spec_info
            self.freqs = np.linspace(4.0, 30.0, 14)

        def get_data(self) -> np.ndarray:
            return np.ones((len(_CHANNELS_7), self.freqs.size), dtype=float) * 1.5

    fig = Figure(figsize=(7.0, 3.6), dpi=100)
    FigureCanvasAgg(fig)
    sf1, sf2 = fig.subfigures(1, 2)
    before = _snapshot_fig_state(fig)

    disp_arr = bp.topo.plot(band_power, info, by="band", subfig=sf1, band_label="Alpha")
    assert disp_arr.fig is fig
    assert disp_arr.ax in sf1.axes
    _assert_fig_state_preserved(fig, before)

    disp_spec = bp.topo.plot(_FakeSpectrum(info), by="band", fmin=8.0, fmax=12.0, subfig=sf2)
    assert disp_spec.fig is fig
    assert disp_spec.ax in sf2.axes
    assert hasattr(fig, "_brainplot_provenance")
    assert fig._brainplot_provenance["steps"][0]["step"] == "topo_psd_band_integration"
    assert not hasattr(sf2, "_brainplot_provenance")
    _assert_fig_state_preserved(fig, before)


def test_minor_cleanups_mosaic_labels_ingest_overrides_schema_arbitrary_and_sig_bar_autoscale() -> None:
    # 1. Mosaic.label_panels supports >26 panels (Excel-style a..z, aa, ab / A..Z, AA, AB)
    grid_keys = [[f"p{r}_{c}" for c in range(7)] for r in range(4)]  # 28 panels
    m_low = mosaic(grid_keys, figsize=(10.0, 6.0))
    m_low.label_panels(case="lower")
    texts_low = [m_low.ax(k).texts[0].get_text() for k in m_low.keys()]
    assert texts_low[0] == "a"
    assert texts_low[25] == "z"
    assert texts_low[26] == "aa"
    assert texts_low[27] == "ab"

    m_up = mosaic(grid_keys, figsize=(10.0, 6.0))
    m_up.label_panels(case="upper")
    texts_up = [m_up.ax(k).texts[0].get_text() for k in m_up.keys()]
    assert texts_up[25] == "Z"
    assert texts_up[26] == "AA"
    assert texts_up[27] == "AB"

    # 2. ingest.py montage allows overriding unit/sensors/names/vlim without duplicate kwarg TypeError
    info = _make_info()
    pos = np.array([ch["loc"][:3] for ch in info["chs"]], dtype=np.float64)
    montage = ElectrodeMontage(ch_names=list(_CHANNELS_7), positions=pos, coord_frame="head", coord_unit="m")
    b_mtg = AnalysisBundle(
        data=pos,
        ch_names=list(_CHANNELS_7),
        montage=montage,
        provenance=Provenance(source_software="cartool", artifact_type="montage"),
    )
    d_mtg = plot_loaded(b_mtg, unit="mV", sensors=False, names=False, vlim=(-2.0, 2.0))
    assert d_mtg.fig is not None
    plt.close(d_mtg.fig)

    # 3. schema.py filters 'arbitrary' aux unit to real physical unit
    tfr_bundle = AnalysisBundle(
        data=np.ones((4, 6, 20), dtype=np.float64),
        ch_names=["Fz", "Cz", "Pz", "Oz"],
        times_ms=np.linspace(-100.0, 500.0, 20),
        freqs_hz=np.linspace(4.0, 24.0, 6),
        units=PhysicalUnits(power_unit=None),
        provenance=Provenance(source_software="fieldtrip", artifact_type="tfr"),
        aux={"unit": "arbitrary"},
    )
    assert tfr_bundle.to_tfr_payload()["unit"] == "uV^2/Hz"

    # 4. draw_significance_mask_bar does not perturb y/x autoscale limits
    times = np.linspace(-0.2, 0.6, 21)
    freqs = np.array([10.0])  # 1-frequency TFR
    mat = np.ones((1, times.size), dtype=float)
    disp_base = bp.tfr.plot(mat, times=times, freqs=freqs, unit="dB")
    disp_sig = bp.tfr.plot(mat, times=times, freqs=freqs, unit="dB", significance_mask=[(0.0, 0.3)])
    assert np.allclose(disp_sig.ax.get_xlim(), disp_base.ax.get_xlim())
    assert np.allclose(disp_sig.ax.get_ylim(), disp_base.ax.get_ylim())
    plt.close(disp_base.fig)
    plt.close(disp_sig.fig)
