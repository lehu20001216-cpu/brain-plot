"""Regression tests for style/accessibility context propagation and export QA forwarding."""

from __future__ import annotations

import csv
import importlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from PIL import Image

from brainplot._display import Display
from brainplot._qa import evaluate_figure
from brainplot._spec import cluster as cluster_mod
from brainplot._spec import compose as compose_mod
from brainplot._spec import distribution as dist_mod
from brainplot._spec import erp as erp_mod
from brainplot._spec import microstate as microstate_mod
from brainplot._spec import tfr as tfr_mod
from brainplot._style import resolve_active_style, resolve_style, set_style
from brainplot.cli import main as cli_main

mne.set_log_level("error")

MONTAGE = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def _rgba(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGBA"))


def _make_erp_dataset(root: Path) -> Path:
    ch_names = ["Fz", "Cz", "Pz", "Oz", "F3", "F4", "C3", "C4", "P3", "P4"]
    sfreq = 200.0
    times = np.arange(-0.2, 0.8 + 1 / sfreq, 1 / sfreq)
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(mne.channels.make_standard_montage(MONTAGE))
    rng = np.random.default_rng(7)
    data_dir = root / "erp_data"
    p3 = np.exp(-(((times - 0.38) / 0.08) ** 2))
    for grp, scale in (("Control", 1.0), ("Patient", 0.55)):
        gdir = data_dir / grp
        gdir.mkdir(parents=True, exist_ok=True)
        for s in range(3):
            evokeds = []
            for cond, amp in (("std", 2.0e-6), ("tgt", 6.0e-6)):
                sig = np.zeros((len(ch_names), len(times)))
                for ci, ch in enumerate(ch_names):
                    w = 1.0 if ch in ("Pz", "Cz") else 0.35
                    sig[ci] = scale * amp * w * p3 + rng.normal(0, 0.25e-6, len(times))
                evokeds.append(mne.EvokedArray(sig, info, tmin=times[0], comment=cond, nave=25))
            mne.write_evokeds(gdir / f"{grp[:3].lower()}{s + 1:02d}-ave.fif", evokeds, overwrite=True)
    return data_dir


def _make_tfr_dataset(root: Path) -> Path:
    ch_names = ["Fz", "Cz", "Pz", "Oz"]
    sfreq = 200.0
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(mne.channels.make_standard_montage(MONTAGE))
    times = np.arange(-1.0, 2.0 + 1 / sfreq, 1 / sfreq)
    rng = np.random.default_rng(11)
    env = np.exp(-(((times - 0.4) / 0.09) ** 2))
    data_dir = root / "tfr_data"
    gdir = data_dir / "G1"
    gdir.mkdir(parents=True, exist_ok=True)
    event_id = {"burst": 1, "noise": 2}
    for s in range(2):
        trials = []
        events = []
        idx = 0
        for cname, code in event_id.items():
            for _ in range(8):
                noise = rng.normal(0, 1e-6, (len(ch_names), len(times)))
                sig = np.zeros_like(noise)
                if cname == "burst":
                    sig += 8e-6 * env * np.sin(2 * np.pi * 10.0 * times)
                trials.append(sig + noise)
                events.append([idx * int(sfreq), 0, code])
                idx += 1
        ep = mne.EpochsArray(np.array(trials), info, events=np.array(events), event_id=event_id, tmin=-1.0)
        ep.save(gdir / f"sub-G1s{s + 1:02d}-epo.fif", overwrite=True)
    return data_dir


def _make_cluster_run(root: Path) -> Path:
    ch_names = ["Fz", "Cz", "Pz", "Oz", "C3", "C4"]
    sfreq = 250.0
    t = np.arange(-0.2, 0.8, 1 / sfreq)
    times_ms = np.arange(4, 601, 4, dtype=float)
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(mne.channels.make_standard_montage(MONTAGE))
    signal = np.zeros((len(ch_names), len(t)))
    win = (t >= 0.3) & (t <= 0.5)
    signal[ch_names.index("Cz"), win] = 2.5e-6
    signal[ch_names.index("Pz"), win] = 2.5e-6
    rng = np.random.default_rng(3)
    manifest = []
    for grp in ("TD", "MD"):
        for i in range(1, 3):
            pid = f"{grp.lower()}{i:02d}"
            go = rng.normal(0, 0.1e-6, signal.shape)
            nogo = go + signal + rng.normal(0, 0.1e-6, signal.shape)
            for cond, data in (("GO", go), ("NoGO", nogo)):
                d = root / "cluster_root" / "ev" / cond / grp
                d.mkdir(parents=True, exist_ok=True)
                mne.EvokedArray(data, info, tmin=-0.2, comment=cond).save(d / f"{pid}_{cond}-ave.fif", overwrite=True)
                manifest.append([grp, cond, pid, f"ev/{cond}/{grp}/{pid}_{cond}-ave.fif", 20])
    run = root / "cluster_root" / "stats" / "run1"
    run.mkdir(parents=True, exist_ok=True)
    (run / "run_metadata.json").write_text(
        json.dumps(
            {
                "groups": ["TD", "MD"],
                "conditions": ["GO", "NoGO"],
                "difference_definition": "NoGO minus GO within each participant",
            }
        ),
        encoding="utf-8",
    )

    def _wcsv(p: Path, header: list[str], rows: list[list]):
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    _wcsv(run / "time_axis.csv", ["time_index", "time_ms"], [[i, float(v)] for i, v in enumerate(times_ms)])
    _wcsv(run / "channel_order.csv", ["channel_index", "channel"], [[i, c] for i, c in enumerate(ch_names)])
    _wcsv(run / "input_manifest.csv", ["group", "condition", "participant_id", "file", "nave"], manifest)

    stat = np.full((len(times_ms), len(ch_names)), 0.4)
    mask = np.zeros((len(times_ms), len(ch_names)), dtype=bool)
    sig_rows = (times_ms >= 300) & (times_ms <= 500)
    for ch in ("Cz", "Pz"):
        ci = ch_names.index(ch)
        stat[sig_rows, ci] = 3.5
        mask[sig_rows, ci] = True

    tname = "01_condition_main_effect_all"
    tdir = run / tname
    tdir.mkdir()
    np.save(tdir / "observed_statistic.npy", stat.astype(np.float32))
    np.save(tdir / "significant_cluster_union_mask.npy", mask)
    (tdir / "test_metadata.json").write_text(
        json.dumps(
            {
                "name": "Condition main effect (all)",
                "kind": "condition_pooled",
                "statistic": "t",
                "tail": "two-tailed",
                "cluster_forming_threshold": 2.0,
                "cluster_level_alpha": 0.05,
                "n_permutations": 1000,
                "df1": 3,
                "df2": None,
                "n_significant_clusters": 1,
            }
        ),
        encoding="utf-8",
    )
    _wcsv(
        tdir / "cluster_summary_significant.csv",
        ["cluster_id", "p_cluster", "time_start_ms", "time_end_ms", "channels"],
        [[1, 0.004, 300.0, 500.0, "Cz;Pz"]],
    )
    return run


def _make_microstate_dataset(root: Path) -> tuple[Path, Path]:
    ch_names = ["Fz", "Cz", "Pz", "Oz", "F3", "F4", "C3", "C4", "P3", "P4"]
    sf = 200.0
    rng = np.random.default_rng(5)
    tpl = rng.normal(size=(3, len(ch_names)))
    tpl -= tpl.mean(1, keepdims=True)
    tpl /= np.linalg.norm(tpl, axis=1, keepdims=True)
    info = mne.create_info(ch_names, sf, "eeg")
    info.set_montage(mne.channels.make_standard_montage(MONTAGE))
    times = np.arange(int(-0.2 * sf), int(0.8 * sf) + 1) / sf
    ev_dir = root / "ms_ev"
    ev_dir.mkdir(parents=True, exist_ok=True)
    for s in range(2):
        evokeds = []
        for cond, plan in (
            ("A", [(0, 100, 350), (1, 350, 600), (2, 600, 800)]),
            ("B", [(1, 100, 400), (2, 400, 800)]),
        ):
            x = rng.normal(0, 0.3e-6, (len(ch_names), len(times)))
            for ti, a, b in plan:
                on = (times * 1000 >= a) & (times * 1000 < b)
                x[:, on] = np.outer(tpl[ti], np.full(on.sum(), 7e-6))
            evokeds.append(mne.EvokedArray(x, info, tmin=times[0], comment=cond, nave=20))
        mne.write_evokeds(ev_dir / f"s{s + 1}-ave.fif", evokeds, overwrite=True)
    tpl_path = root / "k03.npz"
    np.savez(tpl_path, centers=tpl, ch_names=np.array(ch_names))
    return ev_dir, root / "k{k:02d}.npz"


def _make_distribution_csv(root: Path) -> Path:
    p = root / "dist.csv"
    rng = np.random.default_rng(9)
    rows = ["subject,condition,value"]
    for i in range(1, 13):
        rows.append(f"S{i:02d},Control,{float(rng.normal(1.0, 0.4)):.4f}")
        rows.append(f"S{i:02d},Patient,{float(rng.normal(2.2, 0.45)):.4f}")
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return p


def _make_compose_spec(root: Path, out_dir: Path) -> Path:
    rng = np.random.default_rng(13)
    erp_path = root / "compose_erp.csv"
    rows = ["time_ms,subject,condition,value"]
    times = np.linspace(-100, 600, 36)
    for s in range(1, 5):
        for cond, amp in (("Standard", 1.5), ("Target", 4.5)):
            for t in times:
                val = amp * np.exp(-(((t - 350.0) / 90.0) ** 2)) + float(rng.normal(0, 0.2))
                rows.append(f"{t:.1f},S{s:02d},{cond},{val:.4f}")
    erp_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    spec = {
        "out_dir": str(out_dir),
        "title": "Compose Style Propagation",
        "layout": {"cols": 2},
        "datasets": {"erp": {"path": str(erp_path)}},
        "panels": [
            {
                "type": "erp_table",
                "dataset": "erp",
                "title": "ERP Wave A",
                "x": "time_ms",
                "y": "value",
                "hue": "condition",
                "subject": "subject",
            },
            {
                "type": "erp_table",
                "dataset": "erp",
                "title": "ERP Wave B",
                "x": "time_ms",
                "y": "value",
                "hue": "condition",
                "subject": "subject",
            },
        ],
    }
    spec_path = root / f"compose_spec_{out_dir.name}.json"
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    return spec_path


# ---------------------------------------------------------------------------
# 1. Preserve active style overrides when resolving a preset name
# ---------------------------------------------------------------------------


def test_resolve_active_style_preserves_overrides_and_keeps_legacy_intact():
    rc_before = dict(matplotlib.rcParams)
    try:
        set_style(
            "brain-paper",
            tone="warm",
            accessible=True,
            palette="okabe_ito",
            polarity="negative_up",
            panel_label_case="upper",
        )
        # Global rcParams must never be mutated by set_style()
        assert dict(matplotlib.rcParams) == rc_before

        resolved = resolve_active_style("brain-paper")
        assert resolved.name == "brain-paper"
        assert resolved.tone == "warm"
        assert resolved.accessible is True
        assert resolved.redundant is True
        assert resolved.colors[0].upper() == "#0072B2"
        assert resolved.polarity == "negative_up"
        assert resolved.panel_label_case == "upper"

        # Explicit call-site override wins over active style
        overridden = resolve_active_style("brain-paper", tone="cool", panel_label_case="lower")
        assert overridden.tone == "cool"
        assert overridden.panel_label_case == "lower"
        assert overridden.accessible is True
        assert overridden.colors == resolved.colors

        # Explicit style="legacy" stays intact without inheriting overrides
        legacy = resolve_active_style("legacy")
        assert legacy == resolve_style("legacy")
    finally:
        set_style("brain-paper")


def test_erp_plot_preserves_active_set_style_overrides_and_legacy(tmp_path):
    data_def = _make_erp_dataset(tmp_path / "d1")
    data_cus = _make_erp_dataset(tmp_path / "d2")
    data_leg = _make_erp_dataset(tmp_path / "d3")
    base_spec = {
        "kind": "erp",
        "conditions": {"std": "Standard", "tgt": "Target"},
        "groups": ["Control", "Patient"],
        "channels": ["Cz", "Pz"],
        "components": [{"name": "P3", "tmin_ms": 300, "tmax_ms": 460}],
        "xlim_ms": [-100, 700],
    }

    try:
        set_style("brain-paper")
        erp_mod.plot({**base_spec, "data": str(data_def)})
        p_def = next((tmp_path / "d1").rglob("*.png"))

        set_style(
            "brain-paper",
            tone="warm",
            accessible=True,
            palette="okabe_ito",
            polarity="negative_up",
            panel_label_case="upper",
        )
        # Active style overrides must be preserved even when spec explicitly names "brain-paper"
        captured_texts: list[str] = []
        captured_linestyles: list[tuple] = []
        orig_savefig = matplotlib.figure.Figure.savefig

        def _spy_savefig(self, fname, *a, **kw):
            if str(fname).endswith(".png"):
                for txt in self.texts:
                    captured_texts.append(txt.get_text())
                for ax in self.axes:
                    for txt in ax.texts:
                        captured_texts.append(txt.get_text())
                    for line in ax.get_lines():
                        captured_linestyles.append((line.get_linestyle(), line.get_color()))
            return orig_savefig(self, fname, *a, **kw)

        with patch.object(matplotlib.figure.Figure, "savefig", _spy_savefig):
            erp_mod.plot({**base_spec, "data": str(data_cus), "style": "brain-paper"})
        p_custom = next((tmp_path / "d2").rglob("*.png"))

        assert p_def.exists() and p_custom.exists()
        assert not np.array_equal(_rgba(p_def), _rgba(p_custom))
        assert "A" in captured_texts and "B" in captured_texts
        assert "a" not in captured_texts
        # Okabe-Ito first color (#0072B2) should appear on curves
        assert any(str(c).upper() == "#0072B2" for _, c in captured_linestyles)

        # Explicit style="legacy" stays intact even while active style has overrides
        legacy_texts: list[str] = []

        def _spy_legacy(self, fname, *a, **kw):
            if str(fname).endswith(".png"):
                for txt in self.texts:
                    legacy_texts.append(txt.get_text())
                for ax in self.axes:
                    for txt in ax.texts:
                        legacy_texts.append(txt.get_text())
            return orig_savefig(self, fname, *a, **kw)

        with patch.object(matplotlib.figure.Figure, "savefig", _spy_legacy):
            erp_mod.plot({**base_spec, "data": str(data_leg), "style": "legacy"})
        p_leg = next((tmp_path / "d3").rglob("*.png"))

        assert p_leg.exists()
        assert "a" in legacy_texts
        assert "A" not in legacy_texts
    finally:
        set_style("brain-paper")


# ---------------------------------------------------------------------------
# 2 & 3. CLI --tone warm --accessible & --panel-label-case upper across plotters
# ---------------------------------------------------------------------------


def _run_cli_fresh(argv: list[str]) -> int:
    try:
        set_style("brain-paper")
        return cli_main(argv)
    finally:
        set_style("brain-paper")


def test_cli_tone_accessible_and_panel_case_across_strict_plotters_and_compose(tmp_path):
    # 1) ERP via CLI
    erp_data_def = _make_erp_dataset(tmp_path / "cli_erp_def")
    erp_data_acc = _make_erp_dataset(tmp_path / "cli_erp_acc")
    erp_spec_def = tmp_path / "erp_def.json"
    erp_spec_acc = tmp_path / "erp_acc.json"
    erp_base = {
        "kind": "erp",
        "conditions": {"std": "Standard", "tgt": "Target"},
        "groups": ["Control", "Patient"],
        "channels": ["Cz", "Pz"],
        "components": [{"name": "P3", "tmin_ms": 300, "tmax_ms": 460}],
        "xlim_ms": [-100, 700],
    }
    erp_spec_def.write_text(json.dumps({**erp_base, "data": str(erp_data_def)}), encoding="utf-8")
    erp_spec_acc.write_text(json.dumps({**erp_base, "data": str(erp_data_acc)}), encoding="utf-8")

    assert _run_cli_fresh(["erp", str(erp_spec_def)]) == 0
    assert (
        _run_cli_fresh(["erp", str(erp_spec_acc), "--tone", "warm", "--accessible", "--panel-label-case", "upper"]) == 0
    )
    erp_png_def = next((tmp_path / "cli_erp_def").rglob("*.png"))
    erp_png_acc = next((tmp_path / "cli_erp_acc").rglob("*.png"))
    assert not np.array_equal(_rgba(erp_png_def), _rgba(erp_png_acc))

    # Strict ERP spec validation still rejects unknown keys
    with pytest.raises(SystemExit):
        erp_mod.plot({**erp_base, "data": str(erp_data_def), "tone": "warm"})

    # 2) TFR via CLI
    tfr_data_def = _make_tfr_dataset(tmp_path / "cli_tfr_def")
    tfr_data_acc = _make_tfr_dataset(tmp_path / "cli_tfr_acc")
    tfr_base = {
        "measure": "power",
        "conditions": {"burst": "Burst", "noise": "Noise"},
        "groups": ["G1"],
        "channels": ["Cz"],
        "freqs": [4, 20, 12],
        "n_cycles": 3,
        "baseline_ms": [-400, -100],
        "baseline_mode": "logratio",
        "xlim_ms": [-300, 800],
        "windows": [{"name": "alpha", "fmin": 8, "fmax": 12, "tmin_ms": 300, "tmax_ms": 500}],
    }
    tfr_spec_def = tmp_path / "tfr_def.json"
    tfr_spec_acc = tmp_path / "tfr_acc.json"
    tfr_spec_def.write_text(json.dumps({**tfr_base, "data": str(tfr_data_def)}), encoding="utf-8")
    tfr_spec_acc.write_text(json.dumps({**tfr_base, "data": str(tfr_data_acc)}), encoding="utf-8")

    assert _run_cli_fresh(["tfr", str(tfr_spec_def)]) == 0
    assert (
        _run_cli_fresh(["tfr", str(tfr_spec_acc), "--tone", "warm", "--accessible", "--panel-label-case", "upper"]) == 0
    )
    tfr_png_def = next((tmp_path / "cli_tfr_def").rglob("*.png"))
    tfr_png_acc = next((tmp_path / "cli_tfr_acc").rglob("*.png"))
    assert not np.array_equal(_rgba(tfr_png_def), _rgba(tfr_png_acc))

    # Strict TFR spec validation still rejects unknown keys
    with pytest.raises(SystemExit):
        tfr_mod.plot({**tfr_base, "data": str(tfr_data_def), "tone": "warm"})

    # 3) Cluster via CLI (columns + waves)
    cl_run_def = _make_cluster_run(tmp_path / "cli_cl_def")
    cl_run_acc = _make_cluster_run(tmp_path / "cli_cl_acc")
    cl_base = {
        "tests": ["01_condition_main_effect_all"],
        "layout": "columns",
    }
    cl_spec_def = tmp_path / "cl_def.json"
    cl_spec_acc = tmp_path / "cl_acc.json"
    cl_spec_def.write_text(json.dumps({**cl_base, "data": str(cl_run_def)}), encoding="utf-8")
    cl_spec_acc.write_text(json.dumps({**cl_base, "data": str(cl_run_acc)}), encoding="utf-8")

    assert _run_cli_fresh(["cluster", str(cl_spec_def)]) == 0
    assert (
        _run_cli_fresh(["cluster", str(cl_spec_acc), "--tone", "warm", "--accessible", "--panel-label-case", "upper"])
        == 0
    )
    cl_pngs_def = sorted((tmp_path / "cli_cl_def").rglob("*.png"))
    cl_pngs_acc = sorted((tmp_path / "cli_cl_acc").rglob("*.png"))
    assert len(cl_pngs_def) == len(cl_pngs_acc) >= 1
    for p1, p2 in zip(cl_pngs_def, cl_pngs_acc):
        assert not np.array_equal(_rgba(p1), _rgba(p2))

    # Strict cluster spec validation still rejects unknown keys
    with pytest.raises(SystemExit):
        cluster_mod.plot({**cl_base, "data": str(cl_run_def), "tone": "warm"})

    # 4) Microstate via CLI
    ms_ev_def, ms_tpl_def = _make_microstate_dataset(tmp_path / "cli_ms_def")
    ms_ev_acc, ms_tpl_acc = _make_microstate_dataset(tmp_path / "cli_ms_acc")
    ms_base = {
        "conditions": {"A": "Go", "B": "NoGo"},
        "k": 3,
        "templates_source": "synthetic",
    }
    ms_spec_def = tmp_path / "ms_def.json"
    ms_spec_acc = tmp_path / "ms_acc.json"
    ms_spec_def.write_text(
        json.dumps({**ms_base, "data": str(ms_ev_def), "templates": str(ms_tpl_def)}), encoding="utf-8"
    )
    ms_spec_acc.write_text(
        json.dumps({**ms_base, "data": str(ms_ev_acc), "templates": str(ms_tpl_acc)}), encoding="utf-8"
    )

    assert _run_cli_fresh(["microstate", str(ms_spec_def)]) == 0
    assert _run_cli_fresh(["microstate", str(ms_spec_acc), "--tone", "warm", "--accessible"]) == 0
    ms_png_def = next((tmp_path / "cli_ms_def").rglob("*.png"))
    ms_png_acc = next((tmp_path / "cli_ms_acc").rglob("*.png"))
    assert not np.array_equal(_rgba(ms_png_def), _rgba(ms_png_acc))

    # Strict microstate spec validation still rejects unknown keys
    with pytest.raises(SystemExit):
        microstate_mod.plot({**ms_base, "data": str(ms_ev_def), "templates": str(ms_tpl_def), "tone": "warm"})

    # 5) Distribution via CLI
    dist_csv = _make_distribution_csv(tmp_path)
    dist_base = {
        "data": str(dist_csv),
        "kind": "ecdf",
        "value": "value",
        "group": "condition",
        "title": "ECDF Style Propagation",
    }
    dist_spec_def = tmp_path / "dist_def.json"
    dist_spec_acc = tmp_path / "dist_acc.json"
    dist_spec_def.write_text(
        json.dumps({**dist_base, "out": str(tmp_path / "cli_dist_def" / "ecdf")}), encoding="utf-8"
    )
    dist_spec_acc.write_text(
        json.dumps({**dist_base, "out": str(tmp_path / "cli_dist_acc" / "ecdf")}), encoding="utf-8"
    )

    assert _run_cli_fresh(["distribution", str(dist_spec_def)]) == 0
    assert _run_cli_fresh(["distribution", str(dist_spec_acc), "--tone", "warm", "--accessible"]) == 0
    dist_png_def = next((tmp_path / "cli_dist_def").rglob("*.png"))
    dist_png_acc = next((tmp_path / "cli_dist_acc").rglob("*.png"))
    assert not np.array_equal(_rgba(dist_png_def), _rgba(dist_png_acc))

    # Strict distribution spec validation still rejects unknown keys
    with pytest.raises(ValueError, match="unknown ecdf spec fields"):
        dist_mod.plot_distribution({**dist_base, "tone": "warm", "out": str(tmp_path / "dist_bad" / "ecdf")})

    # 6) Compose via CLI (including --panel-label-case upper)
    comp_spec_def = _make_compose_spec(tmp_path, tmp_path / "cli_comp_def")
    comp_spec_acc = _make_compose_spec(tmp_path, tmp_path / "cli_comp_acc")

    assert _run_cli_fresh(["compose", str(comp_spec_def)]) == 0
    assert (
        _run_cli_fresh(["compose", str(comp_spec_acc), "--tone", "warm", "--accessible", "--panel-label-case", "upper"])
        == 0
    )
    comp_png_def = next((tmp_path / "cli_comp_def").rglob("*.png"))
    comp_png_acc = next((tmp_path / "cli_comp_acc").rglob("*.png"))
    assert not np.array_equal(_rgba(comp_png_def), _rgba(comp_png_acc))

    # Verify compose panel letters are uppercase when panel_label_case="upper"
    comp_texts: list[str] = []
    orig_savefig = matplotlib.figure.Figure.savefig

    def _spy_comp(self, fname, *a, **kw):
        if str(fname).endswith(".png"):
            for ax in self.axes:
                for txt in ax.texts:
                    comp_texts.append(txt.get_text())
        return orig_savefig(self, fname, *a, **kw)

    try:
        set_style("brain-paper", tone="warm", accessible=True, panel_label_case="upper")
        with patch.object(matplotlib.figure.Figure, "savefig", _spy_comp):
            compose_mod.compose_figure(
                json.loads(comp_spec_acc.read_text(encoding="utf-8")), base_dir=comp_spec_acc.parent
            )
        assert "A" in comp_texts and "B" in comp_texts
        assert "a" not in comp_texts
    finally:
        set_style("brain-paper")


def test_source_plotter_honors_active_tone_and_accessible_context():
    # Verify threshold_cmap and source active style propagation without requiring PyVista/GPU
    fake_pv = types.SimpleNamespace(OFF_SCREEN=True)
    with patch.dict(sys.modules, {"pyvista": fake_pv}):
        source_mod = importlib.import_module("brainplot._spec.source")
        cmap_default = source_mod.threshold_cmap()
        assert cmap_default is source_mod.threshold_cmap("hot")
        assert cmap_default is source_mod.threshold_cmap(cmap_name="hot")
        cmap_acc = source_mod.threshold_cmap(cmap_name="cividis")
        assert cmap_acc is source_mod.threshold_cmap("cividis")
        assert not np.allclose(cmap_default(0.6), cmap_acc(0.6))

        try:
            set_style("brain-paper", tone="warm", accessible=True)
            st = resolve_active_style(None)
            assert st.tone == "warm"
            assert st.accessible is True
        finally:
            set_style("brain-paper")


# ---------------------------------------------------------------------------
# 4. Warn on genuinely inapplicable CLI flags
# ---------------------------------------------------------------------------


def test_cli_warns_on_inapplicable_panel_label_case_and_polarity_flags(tmp_path, capsys):
    dist_csv = _make_distribution_csv(tmp_path)
    dist_spec = tmp_path / "dist_warn.json"
    dist_spec.write_text(
        json.dumps(
            {
                "data": str(dist_csv),
                "kind": "ecdf",
                "value": "value",
                "group": "condition",
                "out": str(tmp_path / "out_dist_warn" / "ecdf"),
            }
        ),
        encoding="utf-8",
    )

    rc = _run_cli_fresh(["distribution", str(dist_spec), "--panel-label-case", "upper", "--polarity", "negative_up"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "--panel-label-case" in captured.err
    assert "distribution" in captured.err
    assert "--polarity" in captured.err

    # Applicable subcommand (erp) must NOT emit inapplicable-flag warnings
    erp_data = _make_erp_dataset(tmp_path / "erp_warn_check")
    erp_spec = tmp_path / "erp_no_warn.json"
    erp_spec.write_text(
        json.dumps(
            {
                "kind": "erp",
                "data": str(erp_data),
                "conditions": {"std": "Standard", "tgt": "Target"},
                "groups": ["Control"],
                "channels": ["Cz"],
                "components": [{"name": "P3", "tmin_ms": 300, "tmax_ms": 460}],
                "xlim_ms": [-100, 700],
            }
        ),
        encoding="utf-8",
    )
    capsys.readouterr()
    rc2 = _run_cli_fresh(["erp", str(erp_spec), "--panel-label-case", "upper", "--polarity", "negative_up"])
    assert rc2 == 0
    captured2 = capsys.readouterr()
    assert "WARNING: --panel-label-case" not in captured2.err
    assert "WARNING: --polarity" not in captured2.err


# ---------------------------------------------------------------------------
# 5. Forward export style and DPI into Display.save(..., validate_qa=True)
# ---------------------------------------------------------------------------


def test_display_save_forwards_export_style_and_dpi_to_qa(tmp_path):
    # A 3.5 in x 2.5 in figure at fig.dpi=100 has only 350px width at fig.dpi,
    # which fails physical_png_size (< 1000px) if fig.dpi is used,
    # but has 2100px width at export dpi=600, which passes physical_png_size.
    fig, ax = plt.subplots(figsize=(3.5, 2.5), dpi=100)
    x = np.linspace(0, 1, 50)
    ax.plot(x, np.sin(2 * np.pi * x), label="Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title("QA Export Forwarding")
    ax.legend(frameon=False)
    fig.tight_layout()

    try:
        # Display.save(..., style="seaborn-paper", dpi=600, bbox_inches=None, validate_qa=True)
        # must forward both preset_name="seaborn-paper" and dpi=600 into evaluate_figure()
        recorded_calls: list[dict] = []
        orig_eval = evaluate_figure

        def _spy_eval(f, **kw):
            recorded_calls.append(dict(kw))
            return orig_eval(f, **kw)

        out_png = tmp_path / "qa_export.png"
        with patch("brainplot._qa.evaluate_figure", _spy_eval):
            saved = Display(fig, ax).save(
                out_png,
                style="seaborn-paper",
                dpi=600,
                bbox_inches=None,
                validate_qa=True,
            )

        assert Path(saved).exists()
        assert len(recorded_calls) == 1
        assert recorded_calls[0]["preset_name"] == "seaborn-paper"
        assert recorded_calls[0]["dpi"] == 600

        # Direct evaluate_figure check on the 600-dpi PNG:
        # without dpi=600 (using fig.dpi=100) physical_png_size fails; with dpi=600 it passes.
        rep_wrong_dpi = evaluate_figure(fig, preset_name="seaborn-paper", png_path=out_png)
        wrong_checks = {c["check_id"]: c for c in rep_wrong_dpi["checks"]}
        assert wrong_checks["physical_png_size"]["severity"] == "FAIL"

        rep_right_dpi = evaluate_figure(fig, preset_name="seaborn-paper", png_path=out_png, dpi=600)
        right_checks = {c["check_id"]: c for c in rep_right_dpi["checks"]}
        assert right_checks["physical_png_size"]["severity"] == "PASS"
        assert "2100x1500" in right_checks["physical_png_size"]["observed"]
    finally:
        plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Regression tests for review follow-up fixes
# ---------------------------------------------------------------------------


def test_topo_uncertainty_honors_tone_accessible_and_panel_label_case(tmp_path):
    data_def = _make_erp_dataset(tmp_path / "tu_def")
    data_warm = _make_erp_dataset(tmp_path / "tu_warm")
    base_spec = {
        "kind": "topo",
        "conditions": {"std": "Standard", "tgt": "Target"},
        "groups": ["Control", "Patient"],
        "components": [{"name": "P3", "channels": ["Cz", "Pz"], "tmin_ms": 300, "tmax_ms": 460}],
        "uncertainty": {"encoding": "adjacent", "metric": "sem"},
    }

    try:
        set_style("brain-paper")
        erp_mod.plot({**base_spec, "data": str(data_def)})
        p_def = next((tmp_path / "tu_def").rglob("*.png"))

        captured_texts: list[str] = []
        captured_cmaps: list[str] = []
        captured_facecolors: list[tuple] = []
        orig_savefig = matplotlib.figure.Figure.savefig

        def _spy_savefig(self, fname, *a, **kw):
            if str(fname).endswith(".png"):
                captured_facecolors.append(self.get_facecolor())
                for txt in self.texts:
                    captured_texts.append(txt.get_text())
                for ax in self.axes:
                    for txt in ax.texts:
                        captured_texts.append(txt.get_text())
                    for im in ax.images:
                        captured_cmaps.append(im.get_cmap().name)
            return orig_savefig(self, fname, *a, **kw)

        set_style("brain-paper", tone="warm", accessible=True, panel_label_case="upper")
        with patch.object(matplotlib.figure.Figure, "savefig", _spy_savefig):
            erp_mod.plot({**base_spec, "data": str(data_warm)})
        p_warm = next((tmp_path / "tu_warm").rglob("*.png"))

        assert p_def.exists() and p_warm.exists()
        assert not np.array_equal(_rgba(p_def), _rgba(p_warm))
        assert "A" in captured_texts and "B" in captured_texts
        assert "a" not in captured_texts
        assert "cividis" in captured_cmaps
        warm_fc = matplotlib.colors.to_rgba(resolve_style("brain-paper", tone="warm").facecolor)
        assert any(np.allclose(fc, warm_fc) for fc in captured_facecolors)
    finally:
        set_style("brain-paper")


def test_cli_no_false_warning_on_topo_uncertainty_and_erp_extra_args(capsys):
    import argparse

    from brainplot import cli as cli_mod

    assert "topo-uncertainty" in cli_mod._PANEL_LABEL_COMMANDS
    # Even if topo-uncertainty is checked as a plotting command, no false --panel-label-case warning is emitted
    with patch.object(cli_mod, "_PLOTTING_COMMANDS", cli_mod._PLOTTING_COMMANDS | {"topo-uncertainty"}):
        cli_mod._warn_inapplicable_style_flags(
            "topo-uncertainty", argparse.Namespace(panel_label_case="upper", polarity=None)
        )
    assert capsys.readouterr().err == ""

    # Extra positional args on `erp explore ...` must still classify as `explore` (warn on --panel-label-case)
    cli_mod._warn_inapplicable_style_flags(
        "erp",
        argparse.Namespace(args=["explore", "spec.json", "extra"], panel_label_case="upper", polarity=None),
    )
    err = capsys.readouterr().err
    assert "--panel-label-case" in err
    assert "erp explore" in err


def test_worker_do_does_not_leak_style_across_sequential_requests(tmp_path):
    import importlib.util

    import brainplot as bp

    worker_path = Path(bp.__file__).resolve().with_name("_worker.py")
    spec_loader = importlib.util.spec_from_file_location("_brainplot_worker_isolation_test", worker_path)
    worker_mod = importlib.util.module_from_spec(spec_loader)
    assert spec_loader is not None and spec_loader.loader is not None
    spec_loader.loader.exec_module(worker_mod)
    _do = worker_mod._do

    dist_csv = _make_distribution_csv(tmp_path)
    out1 = tmp_path / "w_req1" / "ecdf"
    out2 = tmp_path / "w_req2" / "ecdf"
    out3 = tmp_path / "w_req3" / "ecdf"
    base_spec = {
        "data": str(dist_csv),
        "kind": "ecdf",
        "value": "value",
        "group": "condition",
        "title": "Worker Isolation",
    }

    try:
        set_style("brain-paper")
        # Request 1: warm + accessible + upper
        _do(
            {
                "operation": "distribution",
                "spec": {**base_spec, "out": str(out1)},
                "style_context": {"tone": "warm", "accessible": True, "panel_label_case": "upper"},
            }
        )
        p1 = next(out1.parent.rglob("*.png"))
        # Active style must be restored immediately after Request 1 finishes
        st_after_1 = resolve_style()
        assert st_after_1.tone == "cool"
        assert st_after_1.accessible is False
        assert st_after_1.panel_label_case == "lower"

        # Request 2: empty style_context
        _do(
            {
                "operation": "distribution",
                "spec": {**base_spec, "out": str(out2)},
                "style_context": {},
            }
        )
        # Request 3: omitted style_context
        _do(
            {
                "operation": "distribution",
                "spec": {**base_spec, "out": str(out3)},
            }
        )
        p2 = next(out2.parent.rglob("*.png"))
        p3 = next(out3.parent.rglob("*.png"))
        assert not np.array_equal(_rgba(p1), _rgba(p2))
        assert np.array_equal(_rgba(p2), _rgba(p3))

        # Even if a request raises, style context must not leak
        with pytest.raises(ValueError):
            _do(
                {
                    "operation": "distribution",
                    "spec": {**base_spec, "unknown_key": 1, "out": str(tmp_path / "w_err" / "ecdf")},
                    "style_context": {"tone": "warm", "accessible": True},
                }
            )
        st_after_err = resolve_style()
        assert st_after_err.tone == "cool"
        assert st_after_err.accessible is False
    finally:
        set_style("brain-paper")


def test_compose_inherits_active_palette_when_spec_palette_unset(tmp_path):
    spec_def = _make_compose_spec(tmp_path, tmp_path / "comp_pal_def")
    spec_alt = _make_compose_spec(tmp_path, tmp_path / "comp_pal_alt")
    try:
        set_style("brain-paper")
        compose_mod.compose_figure(json.loads(spec_def.read_text(encoding="utf-8")), base_dir=spec_def.parent)
        p_def = next((tmp_path / "comp_pal_def").rglob("*.png"))

        set_style("brain-paper", palette="lancet")
        compose_mod.compose_figure(json.loads(spec_alt.read_text(encoding="utf-8")), base_dir=spec_alt.parent)
        p_alt = next((tmp_path / "comp_pal_alt").rglob("*.png"))

        assert p_def.exists() and p_alt.exists()
        assert not np.array_equal(_rgba(p_def), _rgba(p_alt))
    finally:
        set_style("brain-paper")


def test_erp_kind_topo_honors_tone_warm_and_preserves_cool_default(tmp_path):
    data_cool = _make_erp_dataset(tmp_path / "topo_cool")
    data_warm = _make_erp_dataset(tmp_path / "topo_warm")
    base_spec = {
        "kind": "topo",
        "conditions": {"std": "Standard", "tgt": "Target"},
        "groups": ["Control", "Patient"],
        "components": [{"name": "P3", "channels": ["Cz", "Pz"], "tmin_ms": 300, "tmax_ms": 460}],
    }
    orig_savefig = matplotlib.figure.Figure.savefig

    def _collect_text_colors(data_dir: Path) -> tuple[Path, list[tuple]]:
        colors: list[tuple] = []

        def _spy(self, fname, *a, **kw):
            if str(fname).endswith(".png"):
                for txt in self.texts:
                    colors.append(matplotlib.colors.to_rgba(txt.get_color()))
                for ax in self.axes:
                    for txt in ax.texts:
                        colors.append(matplotlib.colors.to_rgba(txt.get_color()))
            return orig_savefig(self, fname, *a, **kw)

        with patch.object(matplotlib.figure.Figure, "savefig", _spy):
            erp_mod.plot({**base_spec, "data": str(data_dir)})
        return next(data_dir.parent.rglob("*.png")), colors

    try:
        set_style("brain-paper", tone="cool")
        p_cool, cool_colors = _collect_text_colors(data_cool)

        set_style("brain-paper", tone="warm")
        p_warm, warm_colors = _collect_text_colors(data_warm)

        assert p_cool.exists() and p_warm.exists()
        assert not np.array_equal(_rgba(p_cool), _rgba(p_warm))
        warm_ink = matplotlib.colors.to_rgba(resolve_style("brain-paper", tone="warm").ink)
        assert any(np.allclose(c, warm_ink) for c in warm_colors)
        assert not any(np.allclose(c, warm_ink) for c in cool_colors)
    finally:
        set_style("brain-paper")


def test_topo_uncertainty_legacy_preserves_lowercase_panel_labels_when_upper_active(tmp_path):
    orig_savefig = matplotlib.figure.Figure.savefig
    try:
        set_style("brain-paper", panel_label_case="upper")
        for encoding in ("adjacent", "bounds"):
            data_dir = _make_erp_dataset(tmp_path / f"tu_leg_{encoding}")
            spec = {
                "kind": "topo",
                "style": "legacy",
                "data": str(data_dir),
                "conditions": {"std": "Standard", "tgt": "Target"},
                "groups": ["Control", "Patient"],
                "components": [{"name": "P3", "channels": ["Cz", "Pz"], "tmin_ms": 300, "tmax_ms": 460}],
                "uncertainty": {"encoding": encoding, "metric": "sem"},
            }
            captured_texts: list[str] = []

            def _spy(self, fname, *a, **kw):
                if str(fname).endswith(".png"):
                    for txt in self.texts:
                        captured_texts.append(txt.get_text())
                    for ax in self.axes:
                        for txt in ax.texts:
                            captured_texts.append(txt.get_text())
                return orig_savefig(self, fname, *a, **kw)

            with patch.object(matplotlib.figure.Figure, "savefig", _spy):
                erp_mod.plot(spec)

            assert "a" in captured_texts and "b" in captured_texts
            assert "A" not in captured_texts and "B" not in captured_texts
    finally:
        set_style("brain-paper")


def test_cluster_plot_columns_accessible_1channel_region_group_no_crash(tmp_path):
    # Sparse 3-channel montage: 1 Left (C3), 1 Midline (Fz), 1 Right (C4),
    # with significant cluster on the 1-channel Midline group (Fz).
    ch_names = ["Fz", "C3", "C4"]
    sfreq = 250.0
    t = np.arange(-0.2, 0.8, 1 / sfreq)
    times_ms = np.arange(4, 601, 4, dtype=float)
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(mne.channels.make_standard_montage(MONTAGE))
    signal = np.zeros((len(ch_names), len(t)))
    win = (t >= 0.3) & (t <= 0.5)
    signal[ch_names.index("Fz"), win] = 2.5e-6
    rng = np.random.default_rng(19)
    manifest = []
    for grp in ("TD", "MD"):
        for i in range(1, 3):
            pid = f"{grp.lower()}{i:02d}"
            go = rng.normal(0, 0.1e-6, signal.shape)
            nogo = go + signal + rng.normal(0, 0.1e-6, signal.shape)
            for cond, data in (("GO", go), ("NoGO", nogo)):
                d = tmp_path / "sparse_cl" / "ev" / cond / grp
                d.mkdir(parents=True, exist_ok=True)
                mne.EvokedArray(data, info, tmin=-0.2, comment=cond).save(d / f"{pid}_{cond}-ave.fif", overwrite=True)
                manifest.append([grp, cond, pid, f"ev/{cond}/{grp}/{pid}_{cond}-ave.fif", 20])
    run = tmp_path / "sparse_cl" / "stats" / "run1"
    run.mkdir(parents=True, exist_ok=True)
    (run / "run_metadata.json").write_text(
        json.dumps(
            {
                "groups": ["TD", "MD"],
                "conditions": ["GO", "NoGO"],
                "difference_definition": "NoGO minus GO within each participant",
            }
        ),
        encoding="utf-8",
    )

    def _wcsv(p: Path, header: list[str], rows: list[list]):
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(header)
            w.writerows(rows)

    _wcsv(run / "time_axis.csv", ["time_index", "time_ms"], [[i, float(v)] for i, v in enumerate(times_ms)])
    _wcsv(run / "channel_order.csv", ["channel_index", "channel"], [[i, c] for i, c in enumerate(ch_names)])
    _wcsv(run / "input_manifest.csv", ["group", "condition", "participant_id", "file", "nave"], manifest)

    stat = np.full((len(times_ms), len(ch_names)), 0.4)
    mask = np.zeros((len(times_ms), len(ch_names)), dtype=bool)
    sig_rows = (times_ms >= 300) & (times_ms <= 500)
    ci = ch_names.index("Fz")
    stat[sig_rows, ci] = 3.5
    mask[sig_rows, ci] = True

    tname = "01_sparse_single_ch"
    tdir = run / tname
    tdir.mkdir()
    np.save(tdir / "observed_statistic.npy", stat.astype(np.float32))
    np.save(tdir / "significant_cluster_union_mask.npy", mask)
    (tdir / "test_metadata.json").write_text(
        json.dumps(
            {
                "name": "Sparse 1-channel group",
                "kind": "condition_pooled",
                "statistic": "t",
                "tail": "two-tailed",
                "cluster_forming_threshold": 2.0,
                "cluster_level_alpha": 0.05,
                "n_permutations": 1000,
                "df1": 3,
                "df2": None,
                "n_significant_clusters": 1,
            }
        ),
        encoding="utf-8",
    )
    _wcsv(
        tdir / "cluster_summary_significant.csv",
        ["cluster_id", "p_cluster", "time_start_ms", "time_end_ms", "channels"],
        [[1, 0.004, 300.0, 500.0, "Fz"]],
    )

    dashed_lines = 0
    orig_savefig = matplotlib.figure.Figure.savefig

    def _spy(self, fname, *a, **kw):
        nonlocal dashed_lines
        if str(fname).endswith(".png"):
            for ax in self.axes:
                for line in ax.get_lines():
                    if line.get_linestyle() == "--":
                        dashed_lines += 1
        return orig_savefig(self, fname, *a, **kw)

    try:
        set_style("brain-paper", accessible=True)
        with patch.object(matplotlib.figure.Figure, "savefig", _spy):
            cluster_mod.plot({"data": str(run), "tests": [tname], "layout": "columns"})
        pngs = list((tmp_path / "sparse_cl").rglob("*.png"))
        assert len(pngs) >= 1
        assert dashed_lines >= 1
    finally:
        set_style("brain-paper")


def test_compose_accessible_inherits_colorblind_safe_palette_without_explicit_palette(tmp_path):
    spec_def_path = _make_compose_spec(tmp_path, tmp_path / "comp_acc_def")
    spec_acc_path = _make_compose_spec(tmp_path, tmp_path / "comp_acc_on")
    spec_def = json.loads(spec_def_path.read_text(encoding="utf-8"))
    spec_acc = json.loads(spec_acc_path.read_text(encoding="utf-8"))
    # brain-editorial defaults to Lancet (red/green); accessible mode must switch to CVD-safe palette
    spec_def["preset"] = "brain-editorial"
    spec_acc["preset"] = "brain-editorial"

    orig_savefig = matplotlib.figure.Figure.savefig

    def _capture_line_colors(spec: dict, base_dir: Path) -> list[str]:
        cols: list[str] = []

        def _spy(self, fname, *a, **kw):
            if str(fname).endswith(".png"):
                for ax in self.axes:
                    for line in ax.get_lines():
                        cols.append(matplotlib.colors.to_hex(line.get_color()).upper())
            return orig_savefig(self, fname, *a, **kw)

        with patch.object(matplotlib.figure.Figure, "savefig", _spy):
            compose_mod.compose_figure(spec, base_dir=base_dir)
        return cols

    try:
        set_style("brain-paper")
        def_cols = _capture_line_colors(spec_def, spec_def_path.parent)
        p_def = next((tmp_path / "comp_acc_def").rglob("*.png"))

        set_style("brain-paper", accessible=True)
        acc_cols = _capture_line_colors(spec_acc, spec_acc_path.parent)
        p_acc = next((tmp_path / "comp_acc_on").rglob("*.png"))

        assert p_def.exists() and p_acc.exists()
        assert not np.array_equal(_rgba(p_def), _rgba(p_acc))
        assert "#00468B" in def_cols
        assert "#0072B2" in acc_cols
        assert "#00468B" not in acc_cols
    finally:
        set_style("brain-paper")


def test_resolve_active_style_preserves_topomap_sensors_and_topo_grid_respects_active_style():
    import mne
    from brainplot._render.waveform import render_erp_topo_grid

    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=100.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1020"))
    times = np.linspace(-0.1, 0.4, 51)
    means = np.stack(
        [
            np.sin(2 * np.pi * 4 * times)[None, :] * np.ones((3, 1)),
            np.cos(2 * np.pi * 4 * times)[None, :] * np.ones((3, 1)),
        ],
        axis=0,
    )

    try:
        set_style("brain-paper", topomap_sensors="o", tone="warm", accessible=True)
        resolved = resolve_active_style("brain-paper")
        assert resolved.topomap_sensors == "o"
        assert resolved.tone == "warm"
        assert resolved.accessible is True
        assert resolve_active_style("brain-paper", topomap_sensors=False).topomap_sensors is False
        assert resolve_active_style("legacy").topomap_sensors is False

        fig, _meta = render_erp_topo_grid(info, times, means, style="brain-paper")
        try:
            assert matplotlib.colors.to_hex(fig.get_facecolor()).lower() == resolved.facecolor.lower()
            # With accessible=True and 2 series, second condition should use a non-solid dash style
            dash_styles = {
                line.get_linestyle()
                for ax in fig.axes
                for line in ax.get_lines()
                if line.get_label() and not line.get_label().startswith("_")
            }
            assert any(ls != "-" for ls in dash_styles)
        finally:
            plt.close(fig)
    finally:
        set_style("brain-paper")


def test_topomap_sensors_propagation_and_worker_do_isolation(tmp_path, monkeypatch):
    import importlib.util

    import brainplot as bp
    from brainplot._spec import distribution as dist_mod

    worker_path = Path(bp.__file__).resolve().with_name("_worker.py")
    spec_loader = importlib.util.spec_from_file_location("_brainplot_worker_topomap_sensors_test", worker_path)
    assert spec_loader is not None and spec_loader.loader is not None
    worker_mod = importlib.util.module_from_spec(spec_loader)
    spec_loader.loader.exec_module(worker_mod)
    _do = worker_mod._do

    observed: list[tuple[bool | str, bool | str]] = []
    orig_plot = dist_mod.plot_distribution

    def _spy_plot(spec, **kwargs):
        observed.append((resolve_style().topomap_sensors, resolve_active_style("brain-paper").topomap_sensors))
        return orig_plot(spec, **kwargs)

    monkeypatch.setattr(dist_mod, "plot_distribution", _spy_plot)

    dist_csv = _make_distribution_csv(tmp_path)
    base_spec = {
        "data": str(dist_csv),
        "kind": "ecdf",
        "value": "value",
        "group": "condition",
        "title": "Topomap Sensors Worker Isolation",
    }

    try:
        set_style("brain-paper", topomap_sensors=True)
        assert resolve_active_style("brain-paper").topomap_sensors is True
        assert resolve_active_style("brain-paper", topomap_sensors=False).topomap_sensors is False
        assert resolve_active_style("legacy").topomap_sensors is False

        set_style("brain-paper")
        assert resolve_style().topomap_sensors is False

        # Request 1: topomap_sensors=True restored inside _do()'s theme(...) context
        _do(
            {
                "operation": "distribution",
                "spec": {**base_spec, "out": str(tmp_path / "w_ts_1" / "ecdf")},
                "style_context": {"topomap_sensors": True},
            }
        )
        assert observed[-1] == (True, True)
        assert resolve_style().topomap_sensors is False

        # Request 2: empty style_context does not inherit leaked topomap_sensors
        _do(
            {
                "operation": "distribution",
                "spec": {**base_spec, "out": str(tmp_path / "w_ts_2" / "ecdf")},
                "style_context": {},
            }
        )
        assert observed[-1] == (False, False)
        assert resolve_style().topomap_sensors is False

        # Request 3: omitted style_context stays at default False
        _do(
            {
                "operation": "distribution",
                "spec": {**base_spec, "out": str(tmp_path / "w_ts_3" / "ecdf")},
            }
        )
        assert observed[-1] == (False, False)
        assert resolve_style().topomap_sensors is False
    finally:
        set_style("brain-paper")
