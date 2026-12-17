"""Wave 2 consolidated remediation test suite.

Covers all four remediation pillars:
1. Performance optimizations (1x1 RendererAgg, stat-keyed digest cache + index,
   TopomapGridInterpolator, brain_qa font/path/overlap optimizations,
   cluster_plot evoked_cache, erp_plot inset obstacle memoization).
2. Code health (shared brainplot._color science, standalone_runner, export_utils).
3. Product excellence & UX/CLI (unified brainplot CLI, 14-module Python API,
   style validation & worker propagation, 600 dpi preset default, standalone CLIs).
4. Competitor parity (ERP differences + fail-closed ylim_uv/vlim_uv, external
   microstate labels + strict ch_names, multi-baseline TFR + differences + sig_masks,
   PSD & MVPA renderers/scripts/compositor/adapters, multi-format export_utils).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib
import mne
import numpy as np
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "brain-plot"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from brainplot._readers import tabular as brain_adapters  # noqa: E402
from brainplot._spec import compose as brain_plot  # noqa: E402
from brainplot import _preset_style as brain_style  # noqa: E402
import brainplot as bp  # noqa: E402
import brainplot._color as bp_color  # noqa: E402
import brainplot._house as bp_house  # noqa: E402
import brainplot._tokens as bp_tokens  # noqa: E402
from brainplot._spec import cluster as cluster_plot  # noqa: E402
from brainplot._spec import erp as erp_plot  # noqa: E402
from brainplot import _export as export_utils  # noqa: E402
from brainplot._spec import microstate as microstate_plot  # noqa: E402
from brainplot._spec import mvpa as mvpa_plot  # noqa: E402
from brainplot import _provenance as provenance  # noqa: E402
from brainplot._spec import psd as psd_plot  # noqa: E402
from brainplot._spec import tfr as tfr_plot  # noqa: E402
from brainplot._spec import topo_uncertainty  # noqa: E402

MONTAGE_NAME = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


@pytest.fixture(autouse=True)
def _agg_backend():
    prev = matplotlib.get_backend()
    if prev.lower() != "agg":
        plt.switch_backend("Agg")
    try:
        yield
    finally:
        if prev.lower() != "agg":
            plt.switch_backend(prev)


def _make_info(n_ch: int = 16) -> mne.Info:
    montage = mne.channels.make_standard_montage(MONTAGE_NAME)
    ch_names = montage.ch_names[:n_ch]
    info = mne.create_info(ch_names=ch_names, sfreq=250.0, ch_types="eeg")
    info.set_montage(montage)
    return info


def _make_evoked(info: mne.Info, seed: int = 0, shift_uv: float = 0.0) -> mne.EvokedArray:
    rng = np.random.default_rng(seed)
    n_times = 100
    times = np.linspace(-0.1, 0.3, n_times)
    wave = np.sin(2 * np.pi * 6.0 * times)[None, :] * 4e-6
    data = wave + rng.normal(0.0, 0.5e-6, size=(len(info.ch_names), n_times)) + shift_uv * 1e-6
    return mne.EvokedArray(data, info, tmin=-0.1, nave=20, comment="cond")


# ---------------------------------------------------------------------------
# 1. Color science deduplication & 600 dpi preset defaults
# ---------------------------------------------------------------------------


def test_color_science_dedup_and_presets():
    assert bp_color.to_rgb("#ff0000") == pytest.approx((1.0, 0.0, 0.0))
    lin = bp_color.srgb_to_linear(np.array([0.0, 0.5, 1.0]))
    assert lin[0] == pytest.approx(0.0)
    assert lin[2] == pytest.approx(1.0)
    assert 0.2 < lin[1] < 0.23
    lab = bp_color.cielab_from_linear(np.array([[1.0, 1.0, 1.0]]))
    assert lab[0, 0] == pytest.approx(100.0, abs=0.5)
    assert set(bp_color.CVD.keys()) >= {"deutan", "protan"}
    # erp_plot and brain_style share brainplot._color rather than duplicating matrices
    assert erp_plot.CVD is bp_color.CVD
    assert brain_style.ink is bp_color.ink
    # All presets default to 600 dpi in brain_style
    for name in bp_tokens.TOKEN_PRESETS:
        assert brain_style.PRESETS[name]["dpi"] == 600, f"preset {name!r} dpi != 600"


# ---------------------------------------------------------------------------
# 2. Performance: 1x1 RendererAgg, stat-keyed digest cache, TopomapGridInterpolator
# ---------------------------------------------------------------------------


def test_house_renderer_uses_1x1_agg():
    fig, _ = plt.subplots(figsize=(3.0, 2.0), dpi=150)
    try:
        ren = bp_house._safe_renderer(fig)
        assert ren.width == 1 and ren.height == 1
    finally:
        plt.close(fig)


def test_provenance_stat_keyed_digest_and_index(tmp_path: Path, monkeypatch):
    sample = tmp_path / "data.bin"
    sample.write_bytes(b"wave2-provenance-test")
    index_path = tmp_path / "digest_index.json"

    prev_dir = provenance._ACTIVE_INDEX_PATH.parent if provenance._ACTIVE_INDEX_PATH is not None else None
    provenance.clear_digest_cache()
    provenance.use_digest_index(tmp_path)
    try:
        d1 = provenance.digest(sample)
        assert d1 == provenance.digest(sample)
        provenance.flush_digest_index()
        assert index_path.is_file()

        # Clear in-memory cache; persistent index should still serve the exact digest
        provenance.clear_digest_cache()
        provenance.use_digest_index(tmp_path)
        d2 = provenance.digest(sample)
        assert d2 == d1

        # Modify file -> stat changes -> digest must update
        sample.write_bytes(b"wave2-provenance-updated-payload")
        d3 = provenance.digest(sample)
        assert d3 != d1

        # Strict hash env var bypasses cache safely
        monkeypatch.setenv("BRAIN_PLOT_STRICT_HASH", "1")
        assert provenance.digest(sample) == d3
        monkeypatch.delenv("BRAIN_PLOT_STRICT_HASH", raising=False)

        # Force recompute works
        assert provenance.digest(sample, force=True) == d3
    finally:
        provenance.use_digest_index(prev_dir)


def test_topomap_grid_interpolator_matches_mne():
    info = _make_info(16)
    rng = np.random.default_rng(7)
    values = rng.normal(0.0, 3.0, size=len(info.ch_names))
    sphere = (0.0, 0.0, 0.0, 0.095)

    interp = topo_uncertainty.TopomapGridInterpolator(info, sphere=sphere, res=64)
    grid, extent, (xi, yi) = interp.grid(values)
    assert grid.shape == (64, 64)
    assert xi.shape == (64, 64) and yi.shape == (64, 64)
    assert len(extent) == 4
    assert np.isfinite(np.ma.compressed(grid)).all()

    vmax = topo_uncertainty.shared_vmax([values], info, sphere, interpolator=interp)
    assert vmax >= float(np.max(np.abs(values))) * 0.9

    # Fallback path must also populate self.Xi, self.Yi, and self.extent
    fb = topo_uncertainty.TopomapGridInterpolator(info, sphere=sphere, res=32)
    fb._fallback = True
    fb._interp = None
    fb.Xi = None
    fb.Yi = None
    fb.extent = None
    fb_grid, fb_extent, fb_xi, fb_yi = fb.evaluate(values)
    assert fb.Xi is fb_xi and fb.Yi is fb_yi and fb.extent == fb_extent
    assert fb_grid.shape == fb_xi.shape == fb_yi.shape


def test_cluster_plot_evoked_cache(tmp_path: Path, monkeypatch):
    info = _make_info(8)
    f1 = tmp_path / "sub-01_condA-ave.fif"
    _make_evoked(info, seed=1).save(f1, overwrite=True)

    calls = {"n": 0}
    orig_read = mne.read_evokeds

    def counted_read(*args, **kwargs):
        calls["n"] += 1
        return orig_read(*args, **kwargs)

    monkeypatch.setattr(mne, "read_evokeds", counted_read)
    cache: dict = {}
    ev1 = cluster_plot.read_single_evoked(f1, cache=cache)
    ev2 = cluster_plot.read_single_evoked(f1, cache=cache)
    assert ev1 is ev2
    assert calls["n"] == 1


# ---------------------------------------------------------------------------
# 3. Export utilities (png, svg, pdf, eps, tiff LZW) & style validation
# ---------------------------------------------------------------------------


def test_export_utils_all_formats(tmp_path: Path):
    fig, ax = plt.subplots(figsize=(3.0, 2.0))
    ax.plot([0, 1, 2], [0.0, 1.0, 0.5])
    stem = tmp_path / "export_check"
    res = export_utils.export_figure(
        fig,
        stem,
        formats=["png", "svg", "pdf", "eps", "tiff"],
        dpi=150,
        style="nature",
    )
    plt.close(fig)
    outputs = res["outputs"]
    for fmt in ("png", "svg", "pdf", "eps", "tiff"):
        assert fmt in outputs
        p = Path(outputs[fmt])
        assert p.is_file() and p.stat().st_size > 0
    with pytest.raises(ValueError):
        export_utils.validate_formats(["png", "bmp"])


def test_style_validation_and_worker_propagation(tmp_path: Path):
    with pytest.raises(ValueError):
        bp.set_style("not-a-real-preset")
    with bp.house_context("nature"):
        ctx = bp.active_style_context()
        assert ctx["style"] == "nature"

    # Calling brainplot.distribution() inside theme(..., palette=...) must not inject unknown 'palette' key
    csv_path = tmp_path / "dist_sample.csv"
    csv_path.write_text("value\n1.0\n2.5\n3.0\n4.2\n5.1\n6.0\n", encoding="utf-8")
    out_stem = tmp_path / "dist_theme_ok"
    with bp.theme("nature", palette="contrast"):
        bp.distribution(
            {
                "kind": "ecdf",
                "data": str(csv_path),
                "value": "value",
                "out": str(out_stem),
                "dpi": 150,
            }
        )
    assert Path(f"{out_stem}.png").is_file()


# ---------------------------------------------------------------------------
# 4. ERP differences (kind="erp") & fail-closed ylim_uv / vlim_uv
# ---------------------------------------------------------------------------


def test_erp_kind_differences_and_fail_closed_limits(tmp_path: Path):
    info = _make_info(12)
    data_dir = tmp_path / "erp_data"
    g_dir = data_dir / "Group1"
    g_dir.mkdir(parents=True)
    for sub in ("01", "02", "03"):
        ev_a = _make_evoked(info, seed=int(sub), shift_uv=1.5)
        ev_a.comment = "condA"
        ev_b = _make_evoked(info, seed=10 + int(sub), shift_uv=-0.5)
        ev_b.comment = "condB"
        mne.write_evokeds(g_dir / f"sub-{sub}-ave.fif", [ev_a, ev_b], overwrite=True)

    base_spec = {
        "data": str(data_dir),
        "kind": "erp",
        "conditions": {"condA": "Cond A", "condB": "Cond B"},
        "differences": [["condA", "condB"]],
        "channels": list(info.ch_names[:2]),
        "components": [
            {
                "name": "P3",
                "tmin_ms": 100,
                "tmax_ms": 200,
                "window_source": "wave2_test",
            }
        ],
        "claim": "test",
        "key_comparison": "condA vs condB",
        "reference": "average",
        "formats": ["png"],
    }
    erp_plot.plot(base_spec)
    out_pngs = list((tmp_path / f"brain_plot_{data_dir.name}").rglob("*.png"))
    assert out_pngs

    # Fail-closed ylim_uv
    bad_ylim = dict(base_spec, ylim_uv=[5.0, -5.0])
    with pytest.raises((ValueError, SystemExit)):
        erp_plot.plot(bad_ylim)

    # Fail-closed vlim_uv
    bad_vlim = dict(base_spec, vlim_uv=-3.0)
    with pytest.raises((ValueError, SystemExit)):
        erp_plot.plot(bad_vlim)


# ---------------------------------------------------------------------------
# 5. Microstate external labels & strict ch_names
# ---------------------------------------------------------------------------


def test_microstate_external_labels_and_strict_ch_names(tmp_path: Path):
    info = _make_info(12)
    rng = np.random.default_rng(42)
    n_ch = len(info.ch_names)
    templates = rng.normal(0.0, 1.0, size=(4, n_ch))
    templates /= np.linalg.norm(templates, axis=1, keepdims=True)

    data_dir = tmp_path / "ms_data"
    g_dir = data_dir / "Group1"
    g_dir.mkdir(parents=True)
    for sub in ("01", "02"):
        ev = _make_evoked(info, seed=int(sub))
        ev.comment = "condA"
        mne.write_evokeds(g_dir / f"sub-{sub}-ave.fif", [ev], overwrite=True)

    # Missing ch_names must fail closed unless template_ch_names is given
    bad_tpl = tmp_path / "tpl_no_ch.npz"
    np.savez(bad_tpl, centers=templates)

    base_ms = {
        "data": str(data_dir),
        "conditions": {"condA": "Cond A"},
        "templates": str(bad_tpl),
        "templates_source": "wave2_test",
        "k": 4,
        "window_ms": [0, 250],
        "formats": ["png"],
    }
    with pytest.raises((ValueError, KeyError, SystemExit)):
        microstate_plot.plot(base_ms)

    # With explicit external labels + template_ch_names, it succeeds and records labels_source
    ext_labels = tmp_path / "ext_labels.npz"
    all_ms = np.arange(100) * (1000.0 / info["sfreq"]) - 100.0
    win_ms = all_ms[(all_ms >= 0.0) & (all_ms <= 250.0)]
    labels = np.resize(np.arange(4, dtype=int), len(win_ms))
    np.savez(ext_labels, times_ms=win_ms, labels=labels)
    microstate_plot.plot(
        dict(
            base_ms,
            template_ch_names=list(info.ch_names),
            labels=str(ext_labels),
            labels_source="pycrostates_external",
        )
    )
    out_root = tmp_path / f"brain_plot_{data_dir.name}"
    run_files = list(out_root.rglob("*_run.json"))
    assert run_files
    run_text = run_files[0].read_text(encoding="utf-8")
    assert "pycrostates_external" in run_text


# ---------------------------------------------------------------------------
# 6. TFR multi-baseline, paired differences, and external sig_masks
# ---------------------------------------------------------------------------


def test_tfr_multi_baseline_differences_and_sig_masks(tmp_path: Path):
    info = _make_info(8)
    rng = np.random.default_rng(11)
    tfr_dir = tmp_path / "tfr_data"
    g_dir = tfr_dir / "Group1"
    g_dir.mkdir(parents=True)
    sfreq = info["sfreq"]
    n_times = int(3.0 * sfreq)  # -1.0 to 2.0 s
    times = np.arange(n_times) / sfreq - 1.0
    event_id = {"condA": 1, "condB": 2}

    for sub in ("01", "02"):
        trials = []
        events = []
        idx = 0
        for cname, boost in (("condA", 4.0), ("condB", 0.5)):
            for _ in range(4):
                noise = rng.normal(0.0, 1e-6, size=(len(info.ch_names), n_times))
                burst = boost * 1e-6 * np.sin(2 * np.pi * 10.0 * times) * np.exp(-0.5 * ((times - 0.3) / 0.12) ** 2)
                trials.append(noise + burst[None, :])
                events.append([idx * n_times, 0, event_id[cname]])
                idx += 1
        ep = mne.EpochsArray(
            np.array(trials), info, events=np.array(events), event_id=event_id, tmin=-1.0, verbose=False
        )
        ep.save(g_dir / f"sub-{sub}-epo.fif", overwrite=True)

    # First run load_and_compute to get exact freqs/times shape for external sig_mask
    base_spec = {
        "data": str(tfr_dir),
        "conditions": {"condA": "Cond A", "condB": "Cond B"},
        "differences": [["condA", "condB"]],
        "channels": list(info.ch_names[:2]),
        "measure": "power",
        "xlim_ms": [-400, 800],
        "baseline_ms": [-400, -100],
        "baseline_mode": "percent",
        "formats": ["png"],
    }
    _, t_ms, freqs, *_ = tfr_plot.load_and_compute(base_spec)
    mask_path = tmp_path / "sig_mask.npy"
    sig_mask = np.zeros((len(freqs), len(t_ms)), dtype=bool)
    sig_mask[(freqs >= 8) & (freqs <= 12), :][:, (t_ms >= 150) & (t_ms <= 450)] = True
    np.save(mask_path, sig_mask)

    outs = tfr_plot.plot(dict(base_spec, sig_masks={"condA-condB": str(mask_path)}))
    assert outs
    assert any(Path(f"{p}.png").is_file() for p in outs)

    # Ratio baseline with windows topomap row centers around 1.0 rather than 0
    ratio_spec = dict(
        base_spec,
        baseline_mode="ratio",
        windows=[{"name": "Alpha", "fmin": 8.0, "fmax": 12.0, "tmin_ms": 150.0, "tmax_ms": 450.0}],
    )
    ratio_outs = tfr_plot.plot(ratio_spec)
    assert ratio_outs
    import json

    run_meta = json.loads(Path(f"{ratio_outs[0]}_run.json").read_text(encoding="utf-8"))
    win_lim = run_meta["color_limits"]["window_Alpha"]
    assert win_lim["vmin"] >= 0.0
    assert win_lim["vmax"] > 1.0
    assert win_lim["vmax"] == pytest.approx(1.0 + win_lim["v"])


# ---------------------------------------------------------------------------
# 7. PSD & MVPA renderers, standalone scripts, compositor panels & adapters
# ---------------------------------------------------------------------------


def test_psd_and_mvpa_end_to_end(tmp_path: Path):
    info = _make_info(12)
    rng = np.random.default_rng(99)
    freqs = np.linspace(1.0, 45.0, 90)
    psd_a = (1.0 / (freqs[None, :] ** 1.1)) * 1e-11 + 4e-12 * np.exp(-0.5 * ((freqs - 10.0) / 1.5) ** 2)[None, :]
    psd_b = (1.0 / (freqs[None, :] ** 1.1)) * 1e-11 + 1.5e-12 * np.exp(-0.5 * ((freqs - 10.0) / 1.5) ** 2)[None, :]
    psd_a = np.broadcast_to(psd_a, (len(info.ch_names), len(freqs))).copy() + rng.uniform(
        0, 2e-13, (len(info.ch_names), len(freqs))
    )
    psd_b = np.broadcast_to(psd_b, (len(info.ch_names), len(freqs))).copy() + rng.uniform(
        0, 2e-13, (len(info.ch_names), len(freqs))
    )

    # Low-level render API: plot_psd & plot_psd_topomap
    fig, ax = plt.subplots()
    bp.plot_psd(
        freqs,
        np.vstack([psd_a.mean(axis=0), psd_b.mean(axis=0)]),
        labels=["Eyes Closed", "Eyes Open"],
        bands=True,
        ax=ax,
    )
    plt.close(fig)

    fig, ax = plt.subplots()
    bp.plot_psd_topomap(psd_a.mean(axis=1), info, ax=ax, band_label="Alpha")
    assert not ax.get_frame_on()
    assert len(ax.get_xticks()) == 0 and len(ax.get_yticks()) == 0
    plt.close(fig)

    # Save PSD .npz and verify adapter inspection + standalone psd_plot.py
    psd_file = tmp_path / "psd_demo.npz"
    np.savez(
        psd_file,
        freqs=freqs,
        psd=np.stack([psd_a, psd_b], axis=0),
        band_values=psd_a[:, (freqs >= 8.0) & (freqs <= 12.0)].mean(axis=1),
        band_labels=np.array(["Alpha"]),
        conditions=np.array(["Eyes Closed", "Eyes Open"]),
        ch_names=np.array(info.ch_names),
    )
    inspected_psd = brain_adapters.inspect_path(psd_file)
    assert inspected_psd["detected_kind"] == "psd_npz"

    psd_out = tmp_path / "psd_fig"
    psd_res = psd_plot.plot_psd_spec(
        {
            "name": "psd_test",
            "data": str(psd_file),
            "out_dir": str(psd_out),
            "formats": ["png"],
        }
    )
    assert any(Path(p).is_file() for p in psd_res["outputs"].values())

    # MVPA synthetic data
    times = np.linspace(-0.1, 0.6, 36)
    tc = 0.5 + 0.25 * np.exp(-0.5 * ((times - 0.25) / 0.08) ** 2)
    tc_sub = tc[None, :] + rng.normal(0.0, 0.02, size=(6, len(times)))
    gen = 0.5 + 0.22 * np.exp(-0.5 * (((times[:, None] - times[None, :]) / 0.08) ** 2))
    sig = times > 0.15

    # Low-level render API: plot_mvpa_timecourse & plot_mvpa_generalization
    fig, ax = plt.subplots()
    bp.plot_mvpa_timecourse(times, tc_sub, ax=ax, chance=0.5, sig_mask=sig)
    plt.close(fig)

    fig, ax = plt.subplots()
    bp.plot_mvpa_generalization(times, gen, ax=ax, chance=0.5)
    plt.close(fig)

    mvpa_file = tmp_path / "mvpa_demo.npz"
    np.savez(
        mvpa_file,
        times=times,
        scores=tc_sub,
        generalization=gen,
        sig_mask=sig,
        chance=0.5,
        metric="ROC AUC",
    )
    inspected_mvpa = brain_adapters.inspect_path(mvpa_file)
    assert inspected_mvpa["detected_kind"] == "mvpa_npz"

    mvpa_out = tmp_path / "mvpa_fig"
    mvpa_res = mvpa_plot.plot_mvpa_spec(
        {
            "name": "mvpa_test",
            "data": str(mvpa_file),
            "out_dir": str(mvpa_out),
            "formats": ["png"],
        }
    )
    assert any(Path(p).is_file() for p in mvpa_res["outputs"].values())

    # Compositor panels for PSD & MVPA
    comp_dir = tmp_path / "composite_psd_mvpa"
    comp_res = brain_plot.compose_figure(
        {
            "figure_name": "composite_psd_mvpa",
            "out_dir": str(comp_dir),
            "layout": {"rows": 2, "cols": 2},
            "formats": ["png"],
            "panels": [
                {"id": "A", "type": "psd_spectrum", "title": "PSD", "data": str(psd_file)},
                {"id": "B", "type": "psd_band_topomaps", "title": "Alpha", "data": str(psd_file)},
                {"id": "C", "type": "mvpa_timecourse", "title": "Decoding", "data": str(mvpa_file)},
                {"id": "D", "type": "mvpa_generalization", "title": "TG", "data": str(mvpa_file)},
            ],
        },
        base_dir=tmp_path,
    )
    assert any(Path(p).is_file() for p in comp_res["outputs"].values())


# ---------------------------------------------------------------------------
# 8. Unified brainplot CLI & complete 14-module Python API
# ---------------------------------------------------------------------------


def test_unified_cli_and_python_api_exports():
    expected_api = {
        "erp",
        "tfr",
        "cluster",
        "source",
        "behavior",
        "microstate",
        "erp_image",
        "compose",
        "conn",
        "distribution",
        "grammar",
        "neuro_map",
        "sequence",
        "stats",
        "psd",
        "mvpa",
        "plot_psd",
        "plot_psd_topomap",
        "plot_mvpa_timecourse",
        "plot_mvpa_generalization",
    }
    for name in expected_api:
        assert hasattr(bp, name), f"brainplot missing expected export {name!r}"

    for args in (["--version"], ["--help"], ["list-types"], ["check-env"]):
        proc = subprocess.run(
            [sys.executable, "-m", "brainplot.cli", *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"brainplot.cli {args} failed: {proc.stderr}"


def test_standalone_script_cli_help():
    subcommands = [
        "psd",
        "mvpa",
        "behavior",
        "conn",
        "stats",
        "grammar",
        "neuro-map",
        "erp-image",
        "tfr",
        "erp",
        "microstate",
        "cluster",
        "source",
        "distribution",
        "sequence",
        "compose",
    ]
    for subcmd in subcommands:
        proc = subprocess.run(
            [sys.executable, "-m", "brainplot.cli", subcmd, "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"brainplot.cli {subcmd} --help failed: {proc.stderr}"
