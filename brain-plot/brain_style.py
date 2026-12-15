"""Unified style tokens, publication presets, palettes, and cross-panel identity registry for brain-plot."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral

import matplotlib
import numpy as np

from brainplot._house import FONT_ORDER, LANCET, MS_LANCET, register_bundled_fonts

register_bundled_fonts()

MM = 1.0 / 25.4

PALETTES: dict[str, list[str]] = {
    "psy_eeg": ["#2B5B84", "#C85A32", "#6C7A89", "#2E8B7A", "#8E6C88", "#D4A017", "#4A6FA5"],
    "lancet": list(LANCET),
    "okabe_ito": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"],
    "npg": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2"],
    # Darkened, print-safe colours; every swatch has at least 3:1 contrast
    # against white. Redundant dash codes are available via for_preset().
    "contrast": ["#1C2637", "#0069A6", "#B04613", "#087658", "#8A427A", "#785600", "#45678A"],
    "microstate": MS_LANCET
    + [
        "#7A8A8A",
        "#1B1919",
        "#D4A017",
        "#B8860B",
        "#E75480",
        "#2E8B7A",
        "#6B4C9A",
        "#8B5A2B",
        "#5B8FF9",
    ],
    "microstate_legacy": LANCET
    + [
        "#7A8A8A",
        "#1B1919",
        "#D4A017",
        "#B8860B",
        "#E75480",
        "#2E8B7A",
        "#6B4C9A",
        "#8B5A2B",
        "#5B8FF9",
    ],
}

PRESETS: dict[str, dict] = {
    "brain-paper": {
        "width_mm": 183.0,
        "mid_col_mm": 120.0,
        "single_col_mm": 89.0,
        "max_height_mm": 230.0,
        "min_topo_mm": 15.0,
        "font_size": 7.0,
        "title_size": 7.0,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.0,
        "panel_label_case": "lower",
        "axes_linewidth": 0.6,
        "line_linewidth": 1.0,
        "palette": "lancet",
        "dpi": 300,
    },
    "brain-slide": {
        "width_mm": 180.0,
        "single_col_mm": 90.0,
        "max_height_mm": 100.0,
        "min_topo_mm": 12.0,
        "font_size": 7.0,
        "title_size": 7.0,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.0,
        "panel_label_case": "lower",
        "axes_linewidth": 0.6,
        "line_linewidth": 1.1,
        "palette": "lancet",
        "dpi": 300,
    },
    "nature": {
        "width_mm": 183.0,
        "mid_col_mm": 120.0,
        "single_col_mm": 89.0,
        "max_height_mm": 247.0,
        "min_topo_mm": 15.0,
        "font_size": 7.0,
        "title_size": 7.0,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.0,
        "panel_label_case": "lower",
        "axes_linewidth": 0.6,
        "line_linewidth": 0.95,
        "palette": "lancet",
        "dpi": 300,
    },
    "cell": {
        "width_mm": 174.0,
        "mid_col_mm": 114.0,
        "single_col_mm": 85.0,
        "max_height_mm": 230.0,
        "min_topo_mm": 15.0,
        "font_size": 7.0,
        "title_size": 7.0,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.0,
        "panel_label_case": "lower",
        "axes_linewidth": 0.6,
        "line_linewidth": 0.95,
        "palette": "lancet",
        "dpi": 300,
    },
    "neuroimage": {
        "width_mm": 190.0,
        "single_col_mm": 90.0,
        "max_height_mm": 240.0,
        "min_topo_mm": 15.0,
        "font_size": 7.0,
        "title_size": 7.0,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.0,
        "panel_label_case": "lower",
        "axes_linewidth": 0.6,
        "line_linewidth": 1.0,
        "palette": "lancet",
        "dpi": 300,
    },
    "elife": {
        "width_mm": 180.0,
        "single_col_mm": 88.0,
        "max_height_mm": 230.0,
        "min_topo_mm": 15.0,
        "font_size": 7.0,
        "title_size": 7.0,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.0,
        "panel_label_case": "lower",
        "axes_linewidth": 0.6,
        "line_linewidth": 1.0,
        "palette": "lancet",
        "dpi": 300,
    },
    "legacy": {
        "width_mm": 180.0,
        "single_col_mm": 88.0,
        "max_height_mm": 230.0,
        "min_topo_mm": 14.0,
        "font_size": 7.0,
        "title_size": 7.5,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.0,
        "panel_label_case": "upper",
        "axes_linewidth": 0.6,
        "line_linewidth": 0.9,
        "palette": "lancet",
        "font_sans_serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "dpi": 300,
    },
}


# Editorial / accessible / talk inherit v4 house style with targeted overrides.
PRESETS.update(
    {
        "brain-editorial": {
            **PRESETS["brain-paper"],
            "font_size": 7.5,
            "title_size": 8.0,
            "tick_size": 6.5,
            "legend_size": 6.5,
            "panel_label_size": 8.5,
            "line_linewidth": 1.1,
            "ink": "#203043",
            "muted": "#435770",
            "spine": "#203043",
            "guide": "#E1E9F1",
            "title_pad": 6.0,
            "title_weight": "semibold",
            "label_pad": 3.5,
            "tick_length": 2.5,
            "legend_columnspace": 1.2,
            "dpi": 450,
        },
        "brain-accessible": {
            **PRESETS["brain-paper"],
            "font_size": 8.0,
            "title_size": 8.5,
            "tick_size": 7.0,
            "legend_size": 7.0,
            "panel_label_size": 9.0,
            "axes_linewidth": 0.75,
            "line_linewidth": 1.25,
            "palette": "contrast",
            "redundant_series": True,
            "ink": "#171b21",
            "muted": "#243247",
            "spine": "#171b21",
            "guide": "#D6DFEA",
            "title_pad": 6.0,
            "title_weight": "bold",
            "label_pad": 4.0,
            "tick_length": 3.0,
            "legend_columnspace": 1.2,
            "dpi": 450,
        },
        "brain-talk": {
            **PRESETS["brain-slide"],
            "width_mm": 192.0,
            "single_col_mm": 96.0,
            "max_height_mm": 108.0,
            "font_size": 10.5,
            "title_size": 11.5,
            "tick_size": 9.0,
            "legend_size": 9.0,
            "panel_label_size": 11.0,
            "axes_linewidth": 0.8,
            "line_linewidth": 1.8,
            "ink": "#171b21",
            "muted": "#28394E",
            "spine": "#171b21",
            "guide": "#DDE6EE",
            "title_pad": 7.0,
            "title_weight": "bold",
            "label_pad": 4.5,
            "tick_length": 3.0,
            "legend_columnspace": 1.2,
        },
    }
)

# Solid, dashed, dotted and four distinct print-safe dash patterns. Existing
# Matplotlib shorthand is retained for the familiar first four encodings.
LineStyle = str | tuple[float, tuple[float, ...]]
SERIES_DASHES: tuple[LineStyle, ...] = ("-", "--", "-.", ":", (0, (6, 2)), (0, (4, 2, 1, 2, 1, 2)), (0, (2, 2)))
SERIES_MARKERS = ("o", "s", "^", "D", "P", "X", "v")


def get_preset(name: str = "brain-paper") -> dict:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {sorted(PRESETS)}")
    return dict(PRESETS[name])


def rc_params(preset_name: str = "brain-paper") -> dict:
    p = get_preset(preset_name)
    out = {
        "font.family": "sans-serif",
        "font.sans-serif": p.get("font_sans_serif", FONT_ORDER),
        "font.size": p["font_size"],
        "axes.titlesize": p["title_size"],
        "axes.labelsize": p["font_size"],
        "xtick.labelsize": p["tick_size"],
        "ytick.labelsize": p["tick_size"],
        "legend.fontsize": p["legend_size"],
        "legend.frameon": False,
        "axes.linewidth": p["axes_linewidth"],
        "xtick.major.width": p["axes_linewidth"],
        "ytick.major.width": p["axes_linewidth"],
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": p["line_linewidth"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    }
    if "ink" in p:
        out.update(
            {
                "figure.facecolor": "white",
                "axes.facecolor": "white",
                "savefig.facecolor": "white",
                "text.color": p["ink"],
                "axes.labelcolor": p["ink"],
                "axes.titlecolor": p["ink"],
                "axes.edgecolor": p["spine"],
                "xtick.color": p["muted"],
                "ytick.color": p["muted"],
                "grid.color": p["guide"],
                "grid.linewidth": 0.55,
                "axes.axisbelow": True,
                "axes.titlelocation": "left",
                "axes.titleweight": p["title_weight"],
                "axes.titlepad": p["title_pad"],
                "axes.labelpad": p["label_pad"],
                "legend.columnspacing": p["legend_columnspace"],
                "legend.handlelength": 2.4,
                "legend.borderaxespad": 0.5,
                "xtick.major.size": p["tick_length"],
                "ytick.major.size": p["tick_length"],
                "lines.solid_capstyle": "round",
                "svg.hashsalt": preset_name,
            }
        )
    return out


def quiet_grid(ax, axis: str = "y") -> None:
    """Add low-priority major guides on a quantitative axis, never on a map."""
    if axis not in ("x", "y", "both"):
        raise ValueError("axis must be 'x', 'y', or 'both'")
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, which="major")


def linear_rgb(color: str) -> np.ndarray:
    c = np.array(matplotlib.colors.to_rgb(color))
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def ink(color: str) -> str:
    lum = float(np.array([0.2126, 0.7152, 0.0722]) @ linear_rgb(color))
    return "black" if lum > 0.3 else "white"


def contrast_ratio(a: str, b: str) -> float:
    """Return WCAG relative-lightness contrast for two opaque colours."""
    weights = np.array([0.2126, 0.7152, 0.0722])
    x, y = sorted((float(weights @ linear_rgb(a)), float(weights @ linear_rgb(b))))
    return (y + 0.05) / (x + 0.05)


def readable_ink(background: str) -> str:
    """Choose the more legible ink for a filled label or annotation."""
    return max(("black", "white"), key=lambda fg: contrast_ratio(fg, background))


def panel_label(index: int, preset_name: str = "brain-paper") -> str:
    """Return spreadsheet-style panel labels, preserving the first 26 labels."""
    if not isinstance(index, Integral) or isinstance(index, bool) or index < 0:
        raise ValueError("panel index must be a non-negative integer")
    p = get_preset(preset_name)
    base = ord("a") if p["panel_label_case"] == "lower" else ord("A")
    label = ""
    index = int(index) + 1
    while index:
        index, remainder = divmod(index - 1, 26)
        label = chr(base + remainder) + label
    return label


@dataclass
class IdentityRegistry:
    """Locks series colors/linestyles, microstate state colors, and scale_groups across all panels."""

    palette_name: str = "lancet"
    series_styles: dict[str, tuple[str, LineStyle]] = field(default_factory=dict)
    state_colors: dict[str, str] = field(default_factory=dict)
    scale_groups: dict[str, dict] = field(default_factory=dict)

    redundant_series: bool = False
    _series_indices: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    @classmethod
    def for_preset(cls, preset_name: str, *, palette_name: str | None = None) -> IdentityRegistry:
        """Use a preset's identity defaults, retaining an explicit palette override."""
        p = get_preset(preset_name)
        return cls(
            palette_name=palette_name if palette_name is not None else p.get("palette", "lancet"),
            redundant_series=p.get("redundant_series", False),
        )

    def color_for_series(
        self, series_id: str, explicit_color: str | None = None, linestyle: LineStyle | None = None
    ) -> tuple[str, LineStyle]:
        if series_id in self.series_styles:
            return self.series_styles[series_id]
        pal = PALETTES.get(self.palette_name, PALETTES["lancet"])
        index = len(self.series_styles)
        col = explicit_color or pal[index % len(pal)]
        style = (
            linestyle
            if linestyle is not None
            else (SERIES_DASHES[index % len(SERIES_DASHES)] if self.redundant_series else "-")
        )
        self.series_styles[series_id] = (col, style)
        self._series_indices[series_id] = index
        return col, style

    def series_encoding(
        self, series_id: str, explicit_color: str | None = None, linestyle: LineStyle | None = None
    ) -> dict:
        """Return Matplotlib style kwargs, with markers only when opted in."""
        color, style = self.color_for_series(series_id, explicit_color, linestyle)
        out = {"color": color, "linestyle": style}
        if self.redundant_series:
            index = self._series_indices.get(series_id)
            if index is None:
                index = next(i for i, key in enumerate(self.series_styles) if key == series_id)
                self._series_indices[series_id] = index
            out["marker"] = SERIES_MARKERS[index % len(SERIES_MARKERS)]
        return out

    def color_for_state(self, state_id: str, explicit_color: str | None = None) -> str:
        if state_id in self.state_colors:
            return self.state_colors[state_id]
        pal = PALETTES["microstate"]
        col = explicit_color or pal[len(self.state_colors) % len(pal)]
        self.state_colors[state_id] = col
        return col

    def register_scale_values(
        self, group: str, vmin: float, vmax: float, cmap: str = "RdBu_r", symmetric: bool = True
    ) -> dict:
        if group not in self.scale_groups:
            self.scale_groups[group] = {
                "vmin": float(vmin),
                "vmax": float(vmax),
                "cmap": cmap,
                "symmetric": symmetric,
            }
        else:
            cur = self.scale_groups[group]
            cur["vmin"] = min(cur["vmin"], float(vmin))
            cur["vmax"] = max(cur["vmax"], float(vmax))
        if self.scale_groups[group]["symmetric"]:
            lim = max(abs(self.scale_groups[group]["vmin"]), abs(self.scale_groups[group]["vmax"]))
            self.scale_groups[group]["vmin"] = -lim
            self.scale_groups[group]["vmax"] = lim
        return self.scale_groups[group]
