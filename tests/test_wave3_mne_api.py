"""Wave 3 test suite: MNE-style Python API, Display, Axes-level renderers,
theme isolation, data adapters, lazy optional deps, and docs coverage.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import matplotlib
import mne
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import brainplot as bp
from brainplot import _adapters, _style

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_MANUAL = REPO_ROOT / "docs" / "manual"
MONTAGE_NAME = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def _make_info(n_ch: int = 8) -> mne.Info:
    montage = mne.channels.make_standard_montage(MONTAGE_NAME)
    info = mne.create_info(ch_names=montage.ch_names[:n_ch], sfreq=200.0, ch_types="eeg")
    info.set_montage(montage)
    return info


def _make_evoked(info: mne.Info, seed: int = 0) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    times = np.linspace(-0.2, 0.6, 161)
    wave = 4e-6 * np.exp(-0.5 * ((times - 0.35) / 0.06) ** 2)
    data = wave[None, :] + rng.normal(0.0, 0.4e-6, size=(len(info.ch_names), times.size))
    return mne.EvokedArray(data, info, tmin=-0.2, nave=25, comment="Target", verbose=False)


def _make_epochs(info: mne.Info, n_epochs: int = 10, seed: int = 1) -> mne.EpochsArray:
    rng = np.random.default_rng(seed)
    times = np.linspace(-0.2, 0.6, 161)
    wave = 3e-6 * np.exp(-0.5 * ((times - 0.32) / 0.05) ** 2)
    data = wave[None, None, :] + rng.normal(0.0, 0.8e-6, size=(n_epochs, len(info.ch_names), times.size))
    return mne.EpochsArray(data, info, tmin=-0.2, verbose=False)


# ---------------------------------------------------------------------------
# 1. Polymorphic dual-mode dispatch (in-process Display, zero subprocess)
# ---------------------------------------------------------------------------


def test_polymorphic_direct_mode_no_subprocess():
    info = _make_info(8)
    ev1 = _make_evoked(info, seed=1)
    ev2 = _make_evoked(info, seed=2)
    epochs = _make_epochs(info, n_epochs=8)
    times = np.linspace(-0.2, 0.6, 41)
    freqs = np.linspace(4.0, 30.0, 12)
    rng = np.random.default_rng(42)

    df = pd.DataFrame(
        {
            "group": ["Ctrl"] * 8 + ["Exp"] * 8,
            "rt": np.concatenate([rng.normal(420, 30, 8), rng.normal(380, 25, 8)]),
            "acc": np.concatenate([rng.uniform(0.8, 0.98, 8), rng.uniform(0.85, 0.99, 8)]),
        }
    )

    with patch.object(bp, "_worker", side_effect=AssertionError("Direct mode must not spawn subprocess")):
        # 1. ERP (Evoked & dict of Evoked)
        d_erp = bp.erp({"Standard": [ev1, ev2], "Target": [ev2, ev1]}, picks=info.ch_names[:2], band="se")
        assert isinstance(d_erp, bp.Display) and d_erp.kind == "erp"
        d_erp.close()

        # 2. TFR (AverageTFR & array)
        tfr_obj = mne.time_frequency.AverageTFRArray(
            info=info,
            data=rng.normal(0.0, 1.0, size=(len(info.ch_names), len(freqs), len(times))),
            times=times,
            freqs=freqs,
        )
        d_tfr = bp.tfr(tfr_obj, picks=info.ch_names[:2], reduce="mean", unit="dB")
        assert isinstance(d_tfr, bp.Display) and d_tfr.kind == "tfr"
        d_tfr.close()

        # 3. Microstate (GFP & butterfly)
        d_ms = bp.microstate(ev1, kind="gfp")
        assert isinstance(d_ms, bp.Display) and d_ms.kind == "microstate"
        d_ms.close()
        d_ms_bf = bp.microstate(ev1, kind="butterfly", show_gfp=True)
        assert isinstance(d_ms_bf, bp.Display)
        d_ms_bf.close()

        # 4. Topomap (single & row)
        d_topo = bp.topomap(ev1, time=0.35)
        assert isinstance(d_topo, bp.Display) and d_topo.kind == "topomap"
        d_topo.close()
        d_topo_row = bp.topomap(ev1, times=[0.1, 0.35])
        assert isinstance(d_topo_row, bp.Display) and len(d_topo_row.axes) >= 2
        d_topo_row.close()

        # 5. Cluster
        tvals = rng.normal(0.0, 2.0, size=(4, len(times)))
        d_cl = bp.cluster(tvals, times=times, channels=["Fz", "Cz", "Pz", "Oz"], sig_mask=tvals > 1.5)
        assert isinstance(d_cl, bp.Display) and d_cl.kind == "cluster"
        d_cl.close()

        # 6. ERP image (Epochs)
        d_img = bp.erp_image(epochs, picks=info.ch_names[:2], sort_by=np.arange(len(epochs)), sigma=0.5)
        assert isinstance(d_img, bp.Display) and d_img.kind == "erp_image"
        d_img.close()

        # 7. Source (SourceEstimate & array, no pyvista required)
        stc = mne.SourceEstimate(
            rng.normal(0.0, 1.0, size=(10, len(times))),
            vertices=[np.arange(5), np.arange(5)],
            tmin=float(times[0]),
            tstep=float(times[1] - times[0]),
        )
        d_src = bp.source(stc, kind="envelope")
        assert isinstance(d_src, bp.Display) and d_src.kind == "source"
        d_src.close()

        # 8. Behavior (DataFrame)
        d_beh = bp.behavior(df, x="group", y="rt", kind="raincloud")
        assert isinstance(d_beh, bp.Display) and d_beh.kind == "behavior"
        d_beh.close()

        # 9. PSD (MNE Spectrum & arrays)
        spec = epochs.compute_psd(fmin=1.0, fmax=40.0, verbose=False)
        d_psd = bp.psd(spec, bands=True)
        assert isinstance(d_psd, bp.Display) and d_psd.kind == "psd"
        d_psd.close()
        d_psd2 = bp.psd(freqs, np.exp(-freqs / 10.0))
        assert isinstance(d_psd2, bp.Display)
        d_psd2.close()

        # 10. MVPA (timecourse & temporal generalization)
        scores_1d = 0.5 + 0.2 * np.exp(-0.5 * ((times - 0.25) / 0.08) ** 2)
        d_mvpa = bp.mvpa(times, scores_1d, chance=0.5)
        assert isinstance(d_mvpa, bp.Display) and d_mvpa.kind == "mvpa"
        d_mvpa.close()
        gen_2d = 0.5 + 0.2 * np.exp(-0.5 * (((times[:, None] - times[None, :]) / 0.1) ** 2))
        d_tg = bp.mvpa(times, gen_2d, chance=0.5)
        assert isinstance(d_tg, bp.Display)
        d_tg.close()

        # 11. Connectivity
        mat = rng.uniform(-0.8, 0.8, size=(5, 5))
        mat = 0.5 * (mat + mat.T)
        np.fill_diagonal(mat, 1.0)
        d_conn = bp.conn(mat, labels=["F", "C", "P", "O", "T"], kind="matrix")
        assert isinstance(d_conn, bp.Display) and d_conn.kind == "conn"
        d_conn.close()

        # 12. Distribution
        d_dist = bp.distribution(df, value="rt", group="group", kind="ecdf")
        assert isinstance(d_dist, bp.Display) and d_dist.kind == "distribution"
        d_dist.close()

        # 13. Sequence
        d_seq = bp.sequence(["S1", "S1", "S2", "S3", "S2", "S1"], kind="occupancy")
        assert isinstance(d_seq, bp.Display) and d_seq.kind == "sequence"
        d_seq.close()

        # 14. Stats
        d_stats = bp.stats(df, x="rt", y="acc", kind="scatter")
        assert isinstance(d_stats, bp.Display) and d_stats.kind == "stats"
        d_stats.close()

        # 15. Grammar
        d_gram = bp.grammar(df, x="rt", y="acc", hue="group", geom="point")
        assert isinstance(d_gram, bp.Display) and d_gram.kind == "grammar"
        d_gram.close()

        # 16. Neuro map
        vol = rng.normal(0.0, 1.0, size=(12, 14, 10))
        d_nm = bp.neuro_map(vol, axis=2, threshold=0.2)
        assert isinstance(d_nm, bp.Display) and d_nm.kind == "neuro_map"
        d_nm.close()


# ---------------------------------------------------------------------------
# 2. Axes-level (ax=) rendering across all modalities
# ---------------------------------------------------------------------------


def test_axes_level_rendering_all_modalities():
    info = _make_info(8)
    ev = _make_evoked(info)
    times = np.linspace(-0.1, 0.5, 31)
    freqs = np.linspace(4.0, 30.0, 10)
    rng = np.random.default_rng(7)
    df = pd.DataFrame({"g": ["A"] * 6 + ["B"] * 6, "x": np.arange(12, dtype=float), "y": rng.normal(0, 1, 12)})

    fig, axes = plt.subplots(4, 4, figsize=(12, 10))
    flat = axes.ravel()
    try:
        assert bp.plot_erp_waveform(ev, picks=info.ch_names[:2], ax=flat[0]) is flat[0]
        assert bp.plot_topomap(ev, time=0.3, ax=flat[1]) is flat[1]
        assert bp.plot_butterfly(ev, show_gfp=True, ax=flat[2]) is flat[2]
        assert bp.plot_gfp(ev, ax=flat[3]) is flat[3]
        assert bp.plot_tfr(rng.normal(0, 1, (10, 31)), times=times, freqs=freqs, unit="dB", ax=flat[4]) is flat[4]
        assert (
            bp.plot_cluster_raster(rng.normal(0, 1, (4, 31)), times=times, channels=["F", "C", "P", "O"], ax=flat[5])
            is flat[5]
        )
        assert bp.plot_psd(freqs, np.exp(-freqs / 8.0), bands=True, ax=flat[6]) is flat[6]
        assert bp.plot_mvpa_timecourse(times, 0.5 + 0.1 * np.sin(times * 5), ax=flat[7]) is flat[7]
        assert bp.plot_mvpa_generalization(times, 0.5 + 0.1 * np.eye(31), ax=flat[8]) is flat[8]
        assert bp.plot_erp_image(rng.normal(0, 2, (12, 31)), times=times, unit="uV", ax=flat[9]) is flat[9]
        assert bp.plot_behavior(df, x="g", y="y", kind="box", ax=flat[10]) is flat[10]
        assert bp.plot_conn(np.eye(4) + 0.2, labels=["A", "B", "C", "D"], kind="circle", ax=flat[11]) is flat[11]
        assert bp.plot_distribution(df, value="y", group="g", kind="qq", ax=flat[12]) is flat[12]
        assert bp.plot_sequence(["A", "B", "A", "C", "B"], kind="transitions", ax=flat[13]) is flat[13]
        assert bp.plot_stats([0.3, -0.2, 0.5], ci=[0.1, 0.15, 0.12], kind="forest", ax=flat[14]) is flat[14]
        assert bp.plot_neuro_map(rng.normal(0, 1, (10, 10)), ax=flat[15]) is flat[15]
    finally:
        plt.close(fig)

    # Also check plot_grammar and plot_source with explicit ax=
    fig2, (ax_g, ax_s) = plt.subplots(1, 2)
    try:
        assert bp.plot_grammar(df, x="x", y="y", hue="g", geom="line", ax=ax_g) is ax_g
        assert bp.plot_source(rng.normal(0, 1, (3, 31)), times=times, ax=ax_s) is ax_s
    finally:
        plt.close(fig2)


# ---------------------------------------------------------------------------
# 3. Display methods (add_window, caption, save, Jupyter _repr_png_ / _repr_html_)
# ---------------------------------------------------------------------------


def test_display_methods_and_multiformat_save(tmp_path: Path):
    times = np.linspace(-0.2, 0.6, 81)
    erp_uv = 4.0 * np.exp(-0.5 * ((times - 0.35) / 0.06) ** 2)
    disp = bp.erp(erp_uv, times=times, unit="uV")
    try:
        assert isinstance(disp, bp.Display)
        assert disp.fig is disp.ax.figure
        assert disp.caption() is None
        chained = disp.add_window(0.25, 0.45, label="P3").caption("Synthetic P3 <test>")
        assert chained is disp
        assert disp.caption() == "Synthetic P3 <test>"

        # Rich Jupyter display
        png_bytes = disp._repr_png_()
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        html_out = disp._repr_html_()
        assert "<figure" in html_out and "data:image/png;base64," in html_out
        assert "Synthetic P3 &lt;test&gt;" in html_out

        # Single-path save (PNG)
        p_png = disp.save(tmp_path / "single.png", dpi=150)
        assert isinstance(p_png, Path) and p_png.is_file() and p_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

        # Multi-format save (png, svg, pdf, eps, tiff)
        outputs = disp.save(tmp_path / "multi", dpi=150, formats=["png", "svg", "pdf", "eps", "tiff"])
        assert isinstance(outputs, dict)
        for fmt in ("png", "svg", "pdf", "eps", "tiff"):
            assert fmt in outputs and Path(outputs[fmt]).is_file() and Path(outputs[fmt]).stat().st_size > 0

        # Invalid window raises ValueError
        with pytest.raises(ValueError, match="tmin < tmax"):
            disp.add_window(0.4, 0.2)
    finally:
        disp.close()


# ---------------------------------------------------------------------------
# 4. Isolated theme(...) and house_context(...) rcParams & palette restoration
# ---------------------------------------------------------------------------


def test_theme_and_house_context_isolation():
    bp.set_style("brain-paper")
    rc_before = dict(matplotlib.rcParams)
    ctx_before = bp.active_style_context()
    assert ctx_before == {
        "style": "brain-paper",
        "palette": None,
        "tone": "cool",
        "panel_label_case": "lower",
        "polarity": "positive_up",
        "cmap": "RdBu_r",
        "accessible": False,
        "topomap_sensors": False,
    }

    # theme() must never touch global rcParams and must isolate all style context fields
    with bp.theme(
        "nature",
        palette="contrast",
        tone="warm",
        panel_label_case="upper",
        polarity="negative_up",
        cmap="coolwarm",
        accessible=True,
        topomap_sensors=True,
    ) as st:
        assert st.name == "nature"
        assert bp.active_style_context() == {
            "style": "nature",
            "palette": "contrast",
            "tone": "warm",
            "panel_label_case": "upper",
            "polarity": "negative_up",
            "cmap": "coolwarm",
            "accessible": True,
            "topomap_sensors": True,
        }
        assert dict(matplotlib.rcParams) == rc_before
        # Nested theme with style only resets overrides to that preset's defaults inside nested block
        with bp.theme("cell"):
            assert bp.active_style_context() == {
                "style": "cell",
                "palette": None,
                "tone": "cool",
                "panel_label_case": "lower",
                "polarity": "positive_up",
                "cmap": "RdBu_r",
                "accessible": False,
                "topomap_sensors": False,
            }
        assert bp.active_style_context() == {
            "style": "nature",
            "palette": "contrast",
            "tone": "warm",
            "panel_label_case": "upper",
            "polarity": "negative_up",
            "cmap": "coolwarm",
            "accessible": True,
            "topomap_sensors": True,
        }

    assert bp.active_style_context() == ctx_before
    assert dict(matplotlib.rcParams) == rc_before

    # house_context() must restore rcParams AND all style context fields on exit (even on exception)
    with pytest.raises(RuntimeError, match="boom"):
        with bp.house_context(
            "nature",
            palette="contrast",
            tone="black",
            panel_label_case="upper",
            polarity="negative_up",
            cmap="PuOr_r",
            accessible=True,
            topomap_sensors="o",
        ):
            assert bp.active_style_context() == {
                "style": "nature",
                "palette": "contrast",
                "tone": "black",
                "panel_label_case": "upper",
                "polarity": "negative_up",
                "cmap": "PuOr_r",
                "accessible": True,
                "topomap_sensors": "o",
            }
            raise RuntimeError("boom")

    assert bp.active_style_context() == ctx_before
    assert dict(matplotlib.rcParams) == rc_before
    assert _style._current_palette_name.get() is None


# ---------------------------------------------------------------------------
# 5. Data adapter validation & error messages
# ---------------------------------------------------------------------------


def test_data_adapter_validation_errors():
    assert _adapters.is_spec_input(None) is True
    assert _adapters.is_spec_input([]) is True
    assert _adapters.is_spec_input("spec.json") is True
    assert _adapters.is_spec_input({"data": "folder", "kind": "erp"}) is True
    assert _adapters.is_spec_input(np.array([1.0, 2.0])) is False

    with pytest.raises(ValueError, match="strictly increasing"):
        _adapters.validate_times([0.2, 0.1, 0.3])
    with pytest.raises(ValueError, match="unit"):
        _adapters.validate_unit("nV")
    with pytest.raises(ValueError, match="complex"):
        _adapters.normalize_2d_array(np.array([[1 + 2j, 3.0]]))
    with pytest.raises(TypeError, match="DataFrame"):
        _adapters.normalize_dataframe(12345)
    with pytest.raises(ValueError, match="missing required column"):
        _adapters.normalize_dataframe(pd.DataFrame({"a": [1, 2]}), required_cols=["a", "b"])
    with pytest.raises(ValueError, match="times"):
        bp.erp(np.array([1.0, 2.0, 3.0]), unit="uV")
    with pytest.raises(ValueError, match="square"):
        bp.conn(np.ones((2, 3)))


# ---------------------------------------------------------------------------
# 6. Lazy optional dependency imports
# ---------------------------------------------------------------------------


def test_lazy_imports_on_import_brainplot():
    code = (
        "import sys, brainplot\n"
        "for mod in ('pyvista', 'nilearn', 'nibabel', 'matplotlib.pyplot'):\n"
        "    assert mod not in sys.modules, f'{mod} was eagerly imported'\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr


# ---------------------------------------------------------------------------
# 7. __all__ docstrings and docs coverage
# ---------------------------------------------------------------------------


def test_all_exports_have_docstrings_and_docs():
    docs_text = "\n".join(p.read_text(encoding="utf-8") for p in DOCS_MANUAL.glob("*.rst"))
    for name in bp.__all__:
        obj = getattr(bp, name)
        if callable(obj) or isinstance(obj, type):
            doc = getattr(obj, "__doc__", None)
            assert doc and doc.strip(), f"brainplot.{name} is missing a docstring"
        assert name in docs_text, f"brainplot.{name} is not documented in docs/manual/*.rst"


# ---------------------------------------------------------------------------
# 8. Regression tests for PR #4 review fixes
# ---------------------------------------------------------------------------


def test_topomap_direct_mode_positional_vmax_and_strict_args():
    info = _make_info(8)
    evoked = _make_evoked(info, seed=3)
    values_1d = np.linspace(-2.0, 2.0, len(info.ch_names))

    # Positional mne.Info for 1-D array
    d_arr = bp.topomap(values_1d, info, unit="uV")
    try:
        assert isinstance(d_arr, bp.Display) and d_arr.kind == "topomap"
        assert len(d_arr.ax.images) >= 1
    finally:
        d_arr.close()

    # Positional scalar time for Evoked
    d_pos_t = bp.topomap(evoked, 0.35)
    try:
        assert isinstance(d_pos_t, bp.Display) and d_pos_t.kind == "topomap"
        assert len(d_pos_t.ax.images) >= 1
    finally:
        d_pos_t.close()

    # vmax maps to vlim=(-vmax, vmax) on single topomap and row topomap
    d_vmax = bp.topomap(evoked, time=0.35, vmax=5.0)
    try:
        assert d_vmax.ax.images[0].get_clim() == pytest.approx((-5.0, 5.0))
    finally:
        d_vmax.close()

    d_row = bp.topomap(evoked, times=[0.1, 0.35], vmax=4.0)
    try:
        imgs = [im for ax in d_row.axes for im in ax.images]
        assert len(imgs) >= 2
        for im in imgs:
            assert im.get_clim() == pytest.approx((-4.0, 4.0))
    finally:
        d_row.close()

    # Conflict between vmax and vlim
    with pytest.raises(ValueError, match="vmax.*vlim"):
        bp.topomap(evoked, time=0.35, vmax=5.0, vlim=(-3.0, 3.0))

    # Conflict between time (positional or keyword) and times
    with pytest.raises(ValueError, match="Cannot specify both 'time' and 'times'"):
        bp.topomap(evoked, 0.2, times=[0.1, 0.2])
    with pytest.raises(ValueError, match="Cannot specify both 'time' and 'times'"):
        bp.topomap(evoked, time=0.2, times=[0.1, 0.2])

    # Slide-helper-only parameters rejected in direct mode
    for bad_kw in (
        {"colour": "red"},
        {"sub": "subtitle"},
        {"legacy": True},
        {"sphere": (0.0, 0.0, 0.0, 0.095)},
        {"label": "P3"},
    ):
        with pytest.raises(TypeError, match="Slide-helper-only"):
            bp.topomap(evoked, time=0.35, **bad_kw)

    # Unexpected second positional argument
    with pytest.raises(TypeError, match="Unexpected second positional argument"):
        bp.topomap(evoked, "not-a-time")


def test_stats_forest_dataframe_and_array_validation():
    df_with_labels = pd.DataFrame({"effect": [0.42, -0.35], "ci": [0.15, 0.18], "label": ["N2", "P3"]})
    d1 = bp.stats(df_with_labels, kind="forest")
    try:
        assert [t.get_text() for t in d1.ax.get_yticklabels()] == ["N2", "P3"]
        assert len(d1.ax.containers) == 1
        data_line, _, barlinecols = d1.ax.containers[0]
        assert np.allclose(data_line.get_xdata(), [0.42, -0.35])
        assert np.allclose(data_line.get_ydata(), [0.0, 1.0])
        segs = barlinecols[0].get_segments()
        assert len(segs) == 2
        widths = [abs(seg[1][0] - seg[0][0]) for seg in segs]
        assert widths == pytest.approx([0.30, 0.36])
    finally:
        d1.close()

    df_numeric = pd.DataFrame({"effect": [0.42, -0.35], "ci": [0.15, 0.18]})
    d2 = bp.stats(df_numeric, kind="forest")
    try:
        assert [t.get_text() for t in d2.ax.get_yticklabels()] == ["Effect 1", "Effect 2"]
        data_line, _, barlinecols = d2.ax.containers[0]
        assert len(data_line.get_xdata()) == 2
        segs = barlinecols[0].get_segments()
        widths = [abs(seg[1][0] - seg[0][0]) for seg in segs]
        assert widths == pytest.approx([0.30, 0.36])
    finally:
        d2.close()

    with pytest.raises(ValueError, match="effect"):
        bp.stats(pd.DataFrame({"x": [0.1, 0.2], "y": [0.3, 0.4]}), kind="forest")

    with pytest.raises(ValueError, match="1-D"):
        bp.stats(np.array([[0.1, 0.2], [0.3, 0.4]]), kind="forest")


def test_grammar_grouped_box_and_bar_with_hue():
    from matplotlib.container import BarContainer

    rng = np.random.default_rng(123)
    df = pd.DataFrame(
        {
            "cond": ["Easy"] * 12 + ["Hard"] * 12,
            "group": (["Ctrl"] * 6 + ["Exp"] * 6) * 2,
            "rt": np.concatenate(
                [
                    rng.normal(350, 15, 6),
                    rng.normal(320, 15, 6),
                    rng.normal(460, 20, 6),
                    rng.normal(410, 20, 6),
                ]
            ),
        }
    )

    # geom="box" with hue -> real boxplots (no BarContainer) + legend
    d_box = bp.grammar(df, x="cond", y="rt", hue="group", geom="box")
    try:
        assert not any(isinstance(c, BarContainer) for c in d_box.ax.containers)
        assert len(d_box.ax.patches) == 4  # 2 conditions x 2 hue levels
        leg = d_box.ax.get_legend()
        assert leg is not None
        assert [t.get_text() for t in leg.get_texts()] == ["Ctrl", "Exp"]
        assert [t.get_text() for t in d_box.ax.get_xticklabels()] == ["Easy", "Hard"]
    finally:
        d_box.close()

    # geom="bar" with hue -> dodged aggregated bars (mean +- SEM) + legend
    d_bar = bp.grammar(df, x="cond", y="rt", hue="group", geom="bar")
    try:
        bar_containers = [c for c in d_bar.ax.containers if isinstance(c, BarContainer)]
        assert len(bar_containers) == 2
        # Each hue container has 2 aggregated bars (one per condition), not 12 raw bars
        assert [len(bc.patches) for bc in bar_containers] == [2, 2]
        x_ctrl = [p.get_x() for p in bar_containers[0].patches]
        x_exp = [p.get_x() for p in bar_containers[1].patches]
        assert all(xc < xe for xc, xe in zip(x_ctrl, x_exp))
        expected_ctrl_easy = float(df.loc[(df["cond"] == "Easy") & (df["group"] == "Ctrl"), "rt"].mean())
        assert bar_containers[0].patches[0].get_height() == pytest.approx(expected_ctrl_easy)
        leg = d_bar.ax.get_legend()
        assert leg is not None
        assert [t.get_text() for t in leg.get_texts()] == ["Ctrl", "Exp"]
    finally:
        d_bar.close()


def test_display_add_window_zorder_and_save_single_string_format(tmp_path: Path):
    times = np.linspace(-0.2, 0.6, 41)
    rng = np.random.default_rng(9)

    # On AxesImage plots (erp_image), add_window defaults zorder above image (3)
    d_img = bp.erp_image(rng.normal(0, 1, (10, len(times))), times=times, unit="uV")
    try:
        assert len(d_img.ax.images) >= 1
        d_img.add_window(0.1, 0.3, label="N2")
        assert d_img.ax.patches[-1].get_zorder() >= 3
        d_img.add_window(0.35, 0.5, zorder=7)
        assert d_img.ax.patches[-1].get_zorder() == 7
    finally:
        d_img.close()

    # On pcolormesh (QuadMesh) plots (tfr and 2-D mvpa generalization),
    # add_window defaults zorder strictly above the QuadMesh (>= 3)
    from matplotlib.collections import QuadMesh

    freqs = np.linspace(4.0, 30.0, 12)
    tfr_power = rng.normal(0, 1, (len(freqs), len(times)))
    d_tfr = bp.tfr(tfr_power, times=times, freqs=freqs)
    try:
        meshes = [c for c in d_tfr.ax.collections if isinstance(c, QuadMesh)]
        assert len(meshes) >= 1
        d_tfr.add_window(0.1, 0.3, label="Alpha")
        win_patch = d_tfr.ax.patches[-1]
        assert win_patch.get_zorder() > meshes[0].get_zorder()
        assert win_patch.get_zorder() >= 3
        d_tfr.add_window(0.35, 0.5, zorder=6)
        assert d_tfr.ax.patches[-1].get_zorder() == 6
    finally:
        d_tfr.close()

    mat_2d = 0.5 + 0.1 * rng.normal(0, 1, (len(times), len(times)))
    d_mvpa = bp.mvpa(times, mat_2d)
    try:
        meshes = [c for c in d_mvpa.ax.collections if isinstance(c, QuadMesh)]
        assert len(meshes) >= 1
        d_mvpa.add_window(0.1, 0.3, label="Alpha")
        win_patch = d_mvpa.ax.patches[-1]
        assert win_patch.get_zorder() > meshes[0].get_zorder()
        assert win_patch.get_zorder() >= 3
        d_mvpa.add_window(0.35, 0.5, zorder=6)
        assert d_mvpa.ax.patches[-1].get_zorder() == 6
    finally:
        d_mvpa.close()

    # On non-image line plots, default zorder stays 0; single-string formats="pdf" works cleanly
    d_erp = bp.erp(np.sin(times * 6.0), times=times, unit="uV")
    try:
        d_erp.add_window(0.1, 0.3)
        assert d_erp.ax.patches[-1].get_zorder() == 0
        out = d_erp.save(tmp_path / "single_fmt", dpi=150, formats="pdf")
        assert isinstance(out, dict) and list(out.keys()) == ["pdf"]
        assert Path(out["pdf"]).is_file() and Path(out["pdf"]).stat().st_size > 0
    finally:
        d_erp.close()


def test_psd_and_mvpa_spec_mode_strict_show_validation():
    with patch.object(bp, "_worker", side_effect=AssertionError("Invalid show must fail before spawning worker")):
        with pytest.raises(bp.BrainPlotError, match="show must be a bool or a positive integer"):
            bp.psd({"kind": "psd"}, "invalid_show")
        with pytest.raises(bp.BrainPlotError, match="show must be a bool or a positive integer"):
            bp.psd({"kind": "psd"}, -5)
        with pytest.raises(bp.BrainPlotError, match="show must be a bool or a positive integer"):
            bp.mvpa({"kind": "mvpa"}, "invalid_show")
        with pytest.raises(bp.BrainPlotError, match="show must be a bool or a positive integer"):
            bp.mvpa({"kind": "mvpa"}, -5)
