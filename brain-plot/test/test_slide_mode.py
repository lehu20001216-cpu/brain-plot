"""python -m pytest test_slide_mode.py (ADR 0004, 2026-11-29): slide canvas = deck slot, text >= floor, one palette."""

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot_api as bp  # noqa: E402
import erp_plot as ep  # noqa: E402
import microstate_plot as msp  # noqa: E402

NAMES = ["S1-P1N1", "S2-N2", "S3-P3", "S4-NoGo late", "S5-Go late"]


def policy(tmp_path, floor=12.0):
    p = tmp_path / "deck_policy.json"
    p.write_text(json.dumps({"fonts": {"min_fig_pt": floor}, "slots": {"FULL_FIG": {"w": 12.0, "h": 4.65}}}))
    return str(p)


def test_slot_sets_canvas_and_scale(tmp_path):
    spec, slide = ep.slide_setup({"slot": "FULL_FIG", "deck_policy": policy(tmp_path)}, 5.5)
    assert slide["scale"] == pytest.approx(12 / 5.5)
    assert spec["width_mm"] * slide["scale"] == pytest.approx(12 * 25.4)
    assert ep.slide_setup({"slide_in": [10, 5]}, 5.5)[1]["floor_pt"] == ep.SLIDE_FLOOR_PT
    assert ep.slide_setup({"width_mm": 180}, 5.5) == ({"width_mm": 180}, None)
    with pytest.raises(SystemExit):
        ep.slide_setup({"slot": "NOPE", "deck_policy": policy(tmp_path)}, 5.5)


def render(tmp_path, pt):
    spec, slide = ep.slide_setup({"slot": "FULL_FIG", "deck_policy": policy(tmp_path)}, 5.5)
    fig = plt.figure(figsize=(spec["width_mm"] * ep.MM, spec["height_mm"] * ep.MM))
    fig.text(0.5, 0.5, "label", fontsize=pt)
    out = tmp_path / "f"
    ep.save_figure(fig, out, slide, dpi=100)
    return out, slide


def test_saved_size_is_the_slot_and_text_reaches_the_floor(tmp_path):
    out, slide = render(tmp_path, 5.5)
    with Image.open(f"{out}.png") as im:
        assert im.size[0] / im.info["dpi"][0] == pytest.approx(12.0, abs=0.02)  # what ppt_kit calls native width
        assert im.size[1] / im.info["dpi"][1] == pytest.approx(4.65, abs=0.02)
    svg = Path(f"{out}.svg").read_text(encoding="utf8")
    assert float(re.search(r'<svg\b[^>]*\bwidth="([\d.]+)pt"', svg)[1]) == pytest.approx(12 * 72, rel=1e-3)
    assert slide["min_text_pt"] == pytest.approx(12.0)


def test_text_below_the_floor_stops(tmp_path):
    with pytest.raises(SystemExit):
        render(tmp_path, 5.0)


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
