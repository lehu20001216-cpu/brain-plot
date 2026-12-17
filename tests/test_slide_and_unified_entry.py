"""Consolidated slide-mode and unified package entry-point tests.

Consolidates test_slide_mode and test_unified_entry: verifies deck-slot sizing,
text floor enforcement, shared state colours, and fresh-process package isolation.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from PIL import Image

import brainplot as bp
import brainplot._spec.erp as ep
import brainplot._spec.microstate as msp

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["S1-P1N1", "S2-N2", "S3-P3", "S4-NoGo late", "S5-Go late"]


def _policy(tmp_path, floor=12.0):
    p = tmp_path / "deck_policy.json"
    p.write_text(json.dumps({"fonts": {"min_fig_pt": floor}, "slots": {"FULL_FIG": {"w": 12.0, "h": 4.65}}}))
    return str(p)


def test_slot_sets_canvas_and_scale(tmp_path):
    spec, slide = ep.slide_setup({"slot": "FULL_FIG", "deck_policy": _policy(tmp_path)}, 5.5)
    assert slide["scale"] == pytest.approx(12 / 5.5)
    assert spec["width_mm"] * slide["scale"] == pytest.approx(12 * 25.4)
    assert ep.slide_setup({"slide_in": [10, 5]}, 5.5)[1]["floor_pt"] == ep.SLIDE_FLOOR_PT
    assert ep.slide_setup({"width_mm": 180}, 5.5) == ({"width_mm": 180}, None)
    with pytest.raises(SystemExit):
        ep.slide_setup({"slot": "NOPE", "deck_policy": _policy(tmp_path)}, 5.5)


def _render_slide(tmp_path, pt):
    spec, slide = ep.slide_setup({"slot": "FULL_FIG", "deck_policy": _policy(tmp_path)}, 5.5)
    fig = plt.figure(figsize=(spec["width_mm"] * ep.MM, spec["height_mm"] * ep.MM))
    fig.text(0.5, 0.5, "label", fontsize=pt)
    out = tmp_path / "f"
    ep.save_figure(fig, out, slide, dpi=100)
    return out, slide


def test_saved_size_is_the_slot_and_text_reaches_the_floor(tmp_path):
    out, slide = _render_slide(tmp_path, 5.5)
    with Image.open(f"{out}.png") as im:
        assert im.size[0] / im.info["dpi"][0] == pytest.approx(12.0, abs=0.02)
        assert im.size[1] / im.info["dpi"][1] == pytest.approx(4.65, abs=0.02)
    svg = Path(f"{out}.svg").read_text(encoding="utf8")
    assert float(re.search(r'<svg\b[^>]*\bwidth="([\d.]+)pt"', svg)[1]) == pytest.approx(12 * 72, rel=1e-3)
    assert slide["min_text_pt"] == pytest.approx(12.0)


def test_text_below_the_floor_stops(tmp_path):
    with pytest.raises(SystemExit):
        _render_slide(tmp_path, 5.0)


def test_by_k_and_states_figures_share_state_colours(tmp_path, monkeypatch):
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz", "C3", "C4"], 500.0, "eeg")
    info.set_montage("colin27_1020")
    rng = np.random.default_rng(1)
    centers = rng.normal(size=(5, 6))
    centers = (centers - centers.mean(1, keepdims=True)) / np.linalg.norm(centers, axis=1, keepdims=True)
    shuffled = [NAMES[i] for i in (2, 0, 1, 4, 3)]
    path = tmp_path / "t_k{k}.npz"
    np.savez(str(path).format(k=5), centers=centers, state_names=np.array(shuffled))
    spec = {"templates": str(path), "k": [5], "conditions": {"go": "Go"}, "window_ms": [0, 90]}
    monkeypatch.setattr(msp, "load_templates", lambda s, k, i: (centers, Path(str(path).format(k=k))))
    monkeypatch.setattr(msp, "cells_of", lambda s, d, m: {"Go": (rng.normal(size=(6, 50)), 10)})
    monkeypatch.setattr(ep, "subset_part", lambda *a: "")
    drawn = {}
    monkeypatch.setattr(msp, "framed_map", lambda *a: drawn.__setitem__(a[11], a[10]))
    fig, *_, facts = msp.plot_by_k(spec, None, info, None, np.arange(50) * 2.0, ep.common_sphere(info))
    plt.close(fig)
    states = msp.state_identity({"templates": str(path).format(k=5)}, 5)
    assert drawn == {states["names"][i]: states["colors"][i] for i in range(5)}
    assert all(drawn[n] == bp.state_colour(n) for n in NAMES)
    assert facts["colour_source"] == "state_names S numbers"


def test_api_matches_channels_by_name():
    info = mne.create_info(["Cz", "Fz"], 500.0, "eeg")
    assert bp.to_info_order(np.array([[1.0, 2.0]]), ["Fz", "Cz"], info).tolist() == [[2.0, 1.0]]
    with pytest.raises(ValueError):
        bp.to_info_order(np.array([[1.0]]), ["Fz"], info)


def test_slide_helpers_and_deprecated_aliases_in_a_fresh_process():
    code = """
import sys
import warnings
import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np

plt.switch_backend("svg")
fig, (ax, other) = plt.subplots(1, 2)
line, = other.plot([0, 1], [1, 2])
old_canvas = fig.canvas
old_rc = dict(matplotlib.rcParams)

import brainplot as bp
assert "erp_plot" not in sys.modules and "microstate_plot" not in sys.modules
assert bp.state_colour("S3-P3") == bp.STATE_COLOURS[2]

names = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1", "O2"]
info = mne.create_info(names, sfreq=100, ch_types="eeg")
info.set_montage("biosemi64")
values = np.arange(7, dtype=float) - 3
np.testing.assert_equal(bp.to_info_order(values[::-1], names[::-1], info), values)
sphere = bp.common_sphere(info)
vmax = bp.shared_vmax([values, values * 2], info, sphere)
assert vmax >= max(abs(values))
assert bp.topomap(ax, values, info, sphere, vmax, bp.state_colour("S3-P3"), label="S3") is ax
assert len(ax.images) == 1 and ax.images[0].get_clim() == (-vmax, vmax)

templates = np.array([[1., -1.], [-1., 1.]]) / np.sqrt(2)
samples = np.repeat(templates.T, 8, axis=1)
np.testing.assert_equal(bp.segment(samples, templates, 100, 0, True), np.repeat([0, 1], 8))
assert plt.get_backend().lower() == "svg"
assert fig.canvas is old_canvas and dict(matplotlib.rcParams) == old_rc
assert other.lines[0] is line
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cli_and_package_point_to_same_implementations():
    code = """
import brainplot._spec.erp as ep
import brainplot._spec.microstate as ms
import brainplot as bp
assert ms.topomap is bp.topomap and ms.segment is bp.segment
assert ms.STATE_COLOURS is bp.STATE_COLOURS
assert ep.common_sphere is bp.common_sphere and ep.TOPO is bp.TOPO
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
