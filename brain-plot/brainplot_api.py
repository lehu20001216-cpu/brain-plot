"""brain-plot's public interface for figures it does not draw itself (ADR 0004 decision 5): PPT-only layouts such as
jyu-ppt fig_kit's template-set comparison borrow the house maps, palette and segmentation from here instead of
hand-rolling `plot_topomap` or copying colours.

    import sys; sys.path.insert(0, str(Path.home() / ".agents/skills/brain-plot"))
    import brainplot_api as bp
"""
from __future__ import annotations

import re

import numpy as np

import erp_plot as ep
import microstate_plot as msp

STATE_COLOURS = msp.STATE_COLOURS
TOPO = ep.TOPO
common_sphere = ep.common_sphere
topomap = msp.topomap  # topomap(ax, vec, info, sphere, vmax, colour, label="", sub="", ..., label_pt, sub_pt, frame_lw)
segment = msp.segment  # segment(x channels × samples, unit templates, sfreq, min_ms, sensitive) → labels


def state_colour(name: str) -> str:
    """House colour of a numbered state name ("S3-P3" → STATE_COLOURS[2]); the same rule as every brain-plot figure."""
    m = re.match(r"^S([1-9]\d*)(?:-|$)", name)
    if not m or int(m[1]) > len(STATE_COLOURS):
        raise ValueError(f"{name!r}: state names must start with S1..S{len(STATE_COLOURS)}")
    return STATE_COLOURS[int(m[1]) - 1]


def to_info_order(maps: np.ndarray, ch_names, info) -> np.ndarray:
    """Columns of maps (… × channels in ch_names order) reordered to info.ch_names, matched by name."""
    ch_names = [str(c) for c in ch_names]
    missing = [c for c in info.ch_names if c not in ch_names]
    if missing:
        raise ValueError(f"channels in info but not in the maps: {missing}")
    return np.asarray(maps)[..., [ch_names.index(c) for c in info.ch_names]]


def shared_vmax(maps, info, sphere) -> float:
    """One symmetric colour limit for every map drawn together: the largest |value| of the interpolated images."""
    return max(ep.interp_peak(m, info, sphere) for m in maps)
