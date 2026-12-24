"""Colour themes: condition palette, signed (diverging) map and magnitude map, switched together.

Renderers name the maps ``brainplot_diverging`` and ``brainplot_magnitude`` and take microstate colours from
``STATE_COLOURS``; switching a theme re-registers those two maps and refills that list in place, so every figure
drawn afterwards follows it. The ``house`` theme is the plain ``RdBu_r`` / ``Purples`` house style.
"""

from __future__ import annotations

from ._tokens import DIVERGING_CMAP, HOUSE_COLORS, MAGNITUDE_CMAP

# name: (palette, diverging map, magnitude map); a map is a Matplotlib name or colour anchors from low to high.
# Diverging maps are white at zero, except the blue-green-yellow one of lagoon, which is teal there; magnitude maps start at white, except viridis in classic.
COLOR_THEMES: dict[str, tuple[tuple[str, ...], str | tuple[str, ...], str | tuple[str, ...]]] = {
    "house": (HOUSE_COLORS, "RdBu_r", "Purples"),
    "ink": (
        ("#1F2328", "#C2551F", "#3E6E8E", "#8A9099", "#6B4E3D", "#B9BEC5"),
        ("#1E3242", "#3E6E8E", "#A9BFCD", "#F7F7F5", "#EDB595", "#C2551F", "#6E2A0C"),
        "Greys",
    ),
    "ocean": (
        ("#1F5F8B", "#E07A5F", "#3D9A8B", "#F2B134", "#6C5B7B", "#8FB8DE"),
        ("#08395A", "#2B7A9B", "#9CCAD6", "#F7F5F0", "#F2C48D", "#D9822B", "#8C4A12"),
        ("#FFFFFF", "#BFE0EA", "#5FA8C8", "#1F5F8B", "#0B2F4A"),
    ),
    "dusk": (("#6A4C93", "#F28482", "#2A9D8F", "#F6BD60", "#3D405B", "#84A59D"), "PuOr_r", "RdPu"),
    "forest": (
        ("#2D6A4F", "#BC6C25", "#5E548E", "#DDA15E", "#40916C", "#9C6644"),
        "BrBG_r",
        ("#FFFFFF", "#CFE3C8", "#7FB28A", "#2D6A4F", "#163828"),
    ),
    "vivid": (
        ("#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"),
        ("#1F5FA8", "#6FA8DC", "#CFE3F3", "#FFFFFF", "#FAD0C4", "#F2725A", "#C8102E"),
        ("#FFFFFF", "#FDE0A6", "#F28E2B", "#C2185B", "#4A148C"),
    ),
    "pastel": (
        ("#6F9BB5", "#E39A93", "#8DBF95", "#B898CC", "#DDBB72", "#9A9ABD"),
        ("#4F7CAC", "#9DB8D6", "#DCE6F0", "#FAF8F5", "#F2D3C9", "#DE9A8A", "#B35C50"),
        "BuPu",
    ),
    "okabe": (
        ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00"),
        "PuOr_r",
        ("#FFFFFF", "#C9D7E6", "#6C8EB5", "#00224E"),
    ),
    "nordic": (
        ("#5E81AC", "#BF616A", "#A3BE8C", "#D9A441", "#B48EAD", "#88C0D0"),
        ("#3B5B87", "#5E81AC", "#A8BCD4", "#ECEFF4", "#E3B5B9", "#BF616A", "#8C3A42"),
        ("#FFFFFF", "#C6DCE6", "#88C0D0", "#5E81AC", "#3B4252"),
    ),
    "classic": (("#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B"), "RdBu_r", "viridis"),
    "lagoon": (
        ("#0072BD", "#00A03C", "#E8A317", "#D1495B", "#7B4EA3", "#45B5D9"),
        ("#402BB4", "#464DEE", "#387AF8", "#21A1E5", "#14BDBA", "#5BCB77", "#BBC33B", "#F4CA2F", "#F9F419"),
        ("#FFFFFF", "#BFE8DC", "#3DBBA8", "#1F73B8", "#2B1F7A"),
    ),
}
STATE_TAIL = ("#1B1919", "#C9A227", "#7A8A8A")  # after the palette: more states than palette colours


def register_theme_cmaps(name: str) -> None:
    """Point the two registered maps (and their ``_r``) and ``STATE_COLOURS`` at theme ``name``."""
    # shortcut: the registry is process-wide, so threads cannot draw in two themes at once; pass cmaps per call if needed
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    from ._slide_helpers import STATE_COLOURS

    if name not in COLOR_THEMES:
        raise ValueError(f"Unknown colour theme {name!r}; choose one of {', '.join(COLOR_THEMES)}.")
    palette, div, mag = COLOR_THEMES[name]
    for key, spec in ((DIVERGING_CMAP, div), (MAGNITUDE_CMAP, mag)):
        cm = colormaps[spec] if isinstance(spec, str) else LinearSegmentedColormap.from_list(key, spec, N=256)
        for n, c in ((key, cm.copy()), (f"{key}_r", cm.reversed())):
            if n in colormaps:  # unregister first: force=True would warn on every switch
                colormaps.unregister(n)
            colormaps.register(c, name=n)
    STATE_COLOURS[:] = [*palette, *STATE_TAIL]
