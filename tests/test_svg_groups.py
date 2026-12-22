"""Saved SVG files: text stays text, and panels, legends, colour bars and letters are named groups."""

from collections import Counter
from xml.etree import ElementTree

import matplotlib

matplotlib.use("Agg")
import mne
import numpy as np
import pytest

import brainplot as bp

T = np.linspace(-0.2, 0.6, 81)


@pytest.fixture(scope="module")
def combo():
    info = mne.create_info(["Fz", "Cz", "Pz", "C3", "C4", "O1", "O2"], 100.0, "eeg")
    info.set_montage("biosemi64")
    r = np.random.default_rng(0)
    data = {k: mne.EvokedArray(r.normal(size=(7, T.size)) * 1e-6, info, T[0]) for k in ("Face", "Car w/o wheels")}
    return bp.erp.waveform_topomap(data, picks=["O1"], window=(0.1, 0.2), component="N1")


def saved(d, path):
    d.save(path, formats=("svg",))
    return ElementTree.parse(f"{path}.svg")


def test_every_group_has_one_name(combo, tmp_path):
    ids = [e.get("id") for e in saved(combo, tmp_path / "f").iter() if e.get("id")]
    assert not [k for k, n in Counter(ids).items() if n > 1]
    assert {"panel-a", "panel-b", "letter-a", "letter-b", "panel-a-legend-1", "colorbar-1"} <= set(ids)
    assert {"panel-a-line-Face-1", "panel-a-line-Car-w-o-wheels-1"} <= set(ids)


def test_maps_of_one_panel_are_one_group_and_text_is_text(combo, tmp_path):
    tree = saved(combo, tmp_path / "f")
    maps = next(e for e in tree.iter() if e.get("id") == "panel-b")
    assert [e.get("id") for e in maps] == ["panel-b-axes-1", "panel-b-axes-2"]
    assert "Face" in {"".join(e.itertext()).strip() for e in tree.iter() if e.tag.endswith("}text")}


def test_saving_leaves_the_figure_as_it_was(combo, tmp_path):
    ax = combo.fig.axes[0]
    ax.set_gid("mine")
    assert "mine" in {e.get("id") for e in saved(combo, tmp_path / "f").iter()}
    assert ax.get_gid() == "mine" and combo.fig.axes[1].get_gid() is None
    ax.set_gid(None)
