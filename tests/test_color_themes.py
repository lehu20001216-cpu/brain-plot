"""Colour themes switch the palette, both maps and the microstate colours together, and leave no trace on exit."""

import matplotlib as mpl
import pytest

import brainplot as bp
import brainplot._house  # noqa: F401  (registers the maps, as every renderer does)
from brainplot._slide_helpers import STATE_COLOURS
from brainplot._style import resolve_active_style, resolve_style


def _snapshot():
    maps = [mpl.colormaps[n] for n in ("brainplot_diverging", "brainplot_magnitude", "brainplot_diverging_r")]
    return tuple(STATE_COLOURS), tuple(m(x) for m in maps for x in (0.0, 0.5, 1.0))


@pytest.mark.parametrize("name", list(bp.COLOR_THEMES))
def test_theme_applies_and_restores(name):
    before = _snapshot()
    palette = bp.COLOR_THEMES[name][0]
    with bp.theme(theme=name):
        assert STATE_COLOURS[: len(palette)] == list(palette)
        assert tuple(resolve_active_style().colors[:2]) == palette[:2]
        inside = _snapshot()
        with bp.theme(theme="house"):
            pass
        assert _snapshot() == inside  # a nested theme restores the outer one
    assert _snapshot() == before


def test_house_maps_are_the_plain_ones_and_legacy_ignores_themes():
    assert mpl.colormaps["brainplot_diverging"](0.1) == mpl.colormaps["RdBu_r"](0.1)
    with bp.theme(theme="forest"):
        assert resolve_style("legacy").cmap == "RdBu_r"


def test_unknown_theme_is_refused_and_changes_nothing():
    before = _snapshot()
    with pytest.raises(ValueError, match="Unknown colour theme"):
        with bp.theme(theme="nope"):
            pass
    assert _snapshot() == before
