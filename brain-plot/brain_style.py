"""Unified style tokens, publication presets, palettes, and cross-panel identity registry for brain-plot."""
from __future__ import annotations

from dataclasses import dataclass, field
import matplotlib
import numpy as np

MM = 1.0 / 25.4

PALETTES: dict[str, list[str]] = {
    "psy_eeg": ["#2B5B84", "#C85A32", "#6C7A89", "#2E8B7A", "#8E6C88", "#D4A017", "#4A6FA5"],
    "lancet": ["#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A"],
    "okabe_ito": ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"],
    "npg": ["#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2"],
    "microstate": [
        "#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F",
        "#FDAF91", "#AD002A", "#7A8A8A", "#1B1919", "#D4A017",
        "#B8860B", "#E75480", "#2E8B7A", "#6B4C9A", "#8B5A2B", "#5B8FF9",
    ],
}

PRESETS: dict[str, dict] = {
    "brain-paper": {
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
        "line_linewidth": 1.0,
        "dpi": 300,
    },
    "brain-slide": {
        "width_mm": 180.0,
        "single_col_mm": 90.0,
        "max_height_mm": 100.0,
        "min_topo_mm": 12.0,
        "font_size": 7.0,
        "title_size": 7.5,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.0,
        "panel_label_case": "upper",
        "axes_linewidth": 0.6,
        "line_linewidth": 1.1,
        "dpi": 300,
    },
    "nature": {
        "width_mm": 183.0,
        "single_col_mm": 89.0,
        "max_height_mm": 247.0,
        "min_topo_mm": 13.0,
        "font_size": 6.5,
        "title_size": 7.0,
        "tick_size": 5.5,
        "legend_size": 5.5,
        "panel_label_size": 8.0,
        "panel_label_case": "lower",
        "axes_linewidth": 0.55,
        "line_linewidth": 0.95,
        "dpi": 300,
    },
    "neuroimage": {
        "width_mm": 190.0,
        "single_col_mm": 90.0,
        "max_height_mm": 240.0,
        "min_topo_mm": 14.0,
        "font_size": 7.0,
        "title_size": 7.5,
        "tick_size": 6.0,
        "legend_size": 6.0,
        "panel_label_size": 8.5,
        "panel_label_case": "upper",
        "axes_linewidth": 0.6,
        "line_linewidth": 1.0,
        "dpi": 300,
    },
    "elife": {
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
        "line_linewidth": 1.0,
        "dpi": 300,
    },
}


def get_preset(name: str = "brain-paper") -> dict:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {sorted(PRESETS)}")
    return dict(PRESETS[name])


def rc_params(preset_name: str = "brain-paper") -> dict:
    p = get_preset(preset_name)
    return {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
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


def linear_rgb(color: str) -> np.ndarray:
    c = np.array(matplotlib.colors.to_rgb(color))
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def ink(color: str) -> str:
    lum = float(np.array([0.2126, 0.7152, 0.0722]) @ linear_rgb(color))
    return "black" if lum > 0.3 else "white"


def panel_label(index: int, preset_name: str = "brain-paper") -> str:
    p = get_preset(preset_name)
    base = ord("a") if p["panel_label_case"] == "lower" else ord("A")
    return chr(base + index)


@dataclass
class IdentityRegistry:
    """Locks series colors/linestyles, microstate state colors, and scale_groups across all panels."""
    palette_name: str = "lancet"
    series_styles: dict[str, tuple[str, str]] = field(default_factory=dict)
    state_colors: dict[str, str] = field(default_factory=dict)
    scale_groups: dict[str, dict] = field(default_factory=dict)

    def color_for_series(self, series_id: str, explicit_color: str | None = None,
                         linestyle: str = "-") -> tuple[str, str]:
        if series_id in self.series_styles:
            return self.series_styles[series_id]
        pal = PALETTES.get(self.palette_name, PALETTES["lancet"])
        col = explicit_color or pal[len(self.series_styles) % len(pal)]
        self.series_styles[series_id] = (col, linestyle)
        return col, linestyle

    def color_for_state(self, state_id: str, explicit_color: str | None = None) -> str:
        if state_id in self.state_colors:
            return self.state_colors[state_id]
        pal = PALETTES["microstate"]
        col = explicit_color or pal[len(self.state_colors) % len(pal)]
        self.state_colors[state_id] = col
        return col

    def register_scale_values(self, group: str, vmin: float, vmax: float, cmap: str = "RdBu_r",
                              symmetric: bool = True) -> dict:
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
