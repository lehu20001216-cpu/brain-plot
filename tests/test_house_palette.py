"""Red and blue mean the sign of a value, so conditions and microstates must stay away from both."""

import itertools

import numpy as np

import brainplot as bp
from brainplot._color import CVD, cielab_from_linear, linear_rgb
from brainplot._tokens import HOUSE_COLORS


def _lab(color, cvd=None):
    lin = linear_rgb(color)
    return cielab_from_linear(np.clip(CVD[cvd] @ lin, 0, 1) if cvd else lin)


def test_house_colors_avoid_voltage_red_and_blue():
    for color, pole in itertools.product(HOUSE_COLORS, ("#B2182B", "#2166AC")):
        assert np.linalg.norm(_lab(color) - _lab(pole)) > 25, (color, pole)


def test_first_five_house_colors_survive_colour_blindness():
    for (a, b), cvd in itertools.product(itertools.combinations(HOUSE_COLORS[:5], 2), (None, "deutan", "protan")):
        assert np.linalg.norm(_lab(a, cvd) - _lab(b, cvd)) > 30, (a, b, cvd)


def test_same_map_keeps_its_colour_across_solutions():
    maps = np.random.default_rng(0).normal(size=(5, 32))
    small, large = bp.microstate.match_state_colours([maps[[4, 1]], maps])
    assert small == [large[4], large[1]]
    unrelated = np.random.default_rng(1).normal(size=(1, 32))
    (new,), large = bp.microstate.match_state_colours([unrelated, maps])
    assert new not in large
