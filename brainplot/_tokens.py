"""Canonical structured Design Tokens and palettes shared across brainplot and brain-plot scripts.

Pure data definitions — no pyplot, backend selection, or global rcParams mutation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MM = 1.0 / 25.4
FONT_ORDER: tuple[str, ...] = ("Arial", "Helvetica", "Arimo", "Liberation Sans", "DejaVu Sans")

# Print-safe Okabe-Ito 6-color palette (house order: vermilion, blue, bluish green).
OKABE_ITO_PRINT: tuple[str, ...] = ("#D55E00", "#0072B2", "#009E73", "#B86092", "#332288", "#222222")

# House palette. Red and blue are reserved for signed values (voltage, t, dB), so conditions and microstates never
# use them. Any two of the first five stay at least 37 CIELAB units apart, also under deuteranopia and protanopia.
HOUSE_COLORS: tuple[str, ...] = ("#12A594", "#D08400", "#4B2E83", "#7A3B1A", "#9A7FDF", "#6B7785", "#6A8F2F")

# Unsigned magnitudes (ITC, probability, standard error) use one hue that is neither red nor blue.
# The colour theme (brainplot._themes) decides what these two registered maps hold.
DIVERGING_CMAP = "brainplot_diverging"
MAGNITUDE_CMAP = "brainplot_magnitude"

# Two-factor second-factor dash redundancy (group 1 solid, group 2 dashed).
TWO_FACTOR_DASHES: tuple[str, ...] = ("-", "--")

# Seaborn colorblind qualitative palette.
SEABORN_COLORBLIND: tuple[str, ...] = ("#0173B2", "#DE8F05", "#029E73", "#D55E00", "#CC78BC", "#CA9161")

# ggsci Lancet palette (canonical order) and microstate-reordered Lancet (K<=4 avoids adjacent red/green).
LANCET: tuple[str, ...] = ("#00468B", "#ED0000", "#42B540", "#0099B4", "#925E9F", "#FDAF91", "#AD002A")
MS_LANCET: tuple[str, ...] = ("#00468B", "#ED0000", "#0099B4", "#925E9F", "#42B540", "#FDAF91", "#AD002A")

# Multi-condition curve dash redundancy (Item 7A: applied automatically when k >= 4).
MULTI_CONDITION_DASHES: tuple[str | tuple[float, tuple[float, ...]], ...] = (
    "-",
    "--",
    "-.",
    ":",
    (0, (5, 1.5, 1.2, 1.5)),
    (0, (3, 1.2, 1, 1.2, 1, 1.2)),
)

# Microstate segmentation bar hatch patterns (Item 8B: accessibility / grayscale / colorblind mode only).
MICROSTATE_HATCHES: tuple[str, ...] = ("///", "...", "xxx", "---", "+++")

# Supported diverging colormaps (RdBu_r default; coolwarm and PuOr_r cleanly selectable).
DIVERGING_CMAPS: tuple[str, ...] = (DIVERGING_CMAP, "RdBu_r", "coolwarm", "PuOr_r")

_MICROSTATE_TAIL: tuple[str, ...] = (
    "#7A8A8A",
    "#1B1919",
    "#D4A017",
    "#B8860B",
    "#E75480",
    "#2E8B7A",
    "#6B4C9A",
    "#8B5A2B",
    "#5B8FF9",
)

PALETTE_DEFINITIONS: dict[str, tuple[str, ...]] = {
    "brain": HOUSE_COLORS,
    "okabe_ito_print": OKABE_ITO_PRINT,
    "colorblind": SEABORN_COLORBLIND,
    "psy_eeg": ("#2B5B84", "#C85A32", "#6C7A89", "#2E8B7A", "#8E6C88", "#D4A017", "#4A6FA5"),
    "lancet": LANCET,
    "okabe_ito": ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"),
    "npg": ("#E64B35", "#4DBBD5", "#00A087", "#3C5488", "#F39B7F", "#8491B4", "#91D1C2"),
    # Darkened, print-safe colours; every swatch has at least 3:1 contrast against white.
    "contrast": ("#1C2637", "#0069A6", "#B04613", "#087658", "#8A427A", "#785600", "#45678A"),
    # Paul Tol CVD-safe qualitative palettes.
    "tol_bright": ("#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377", "#BBBBBB"),
    "tol_muted": ("#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255"),
    "microstate": HOUSE_COLORS + _MICROSTATE_TAIL,
    "microstate_lancet": MS_LANCET + _MICROSTATE_TAIL,
    "microstate_legacy": LANCET + _MICROSTATE_TAIL,
}


@dataclass(frozen=True)
class VisualToneTokens:
    """Ink, spine, reference-line, and window-shading hierarchy (Items 4A/4B/4C)."""

    name: str
    facecolor: str = "#FFFFFF"
    ink: str = "#1A222C"
    spine: str = "#3F4D5C"
    muted: str = "#3F4D5C"
    guide: str = "#DCE4EC"
    zero_v_color: str = "#8C99A6"
    zero_v_lw: float = 0.6
    zero_h_color: str = "#C5CFD9"
    zero_h_lw: float = 0.5
    window_color: str = "#EEF2F6"
    window_alpha: float = 0.85


VISUAL_TONES: dict[str, VisualToneTokens] = {
    # House default: near-black text, grey axes, so the condition curves carry the most contrast.
    "paper": VisualToneTokens(
        name="paper",
        facecolor="#FFFFFF",
        ink="#1F1F1F",
        spine="#5C5C5C",
        muted="#3D3D3D",
        guide="#E4E4E4",
        zero_v_color="#8A8A8A",
        zero_v_lw=0.5,
        zero_h_color="#BDBDBD",
        zero_h_lw=0.5,
        window_color="#EFEFEF",
        window_alpha=1.0,
    ),
    # 4A (Default) — Cool Minimalist Academic
    "cool": VisualToneTokens(
        name="cool",
        facecolor="#FFFFFF",
        ink="#1A222C",
        spine="#3F4D5C",
        muted="#3F4D5C",
        guide="#DCE4EC",
        zero_v_color="#8C99A6",
        zero_v_lw=0.6,
        zero_h_color="#C5CFD9",
        zero_h_lw=0.5,
        window_color="#EEF2F6",
        window_alpha=0.85,
    ),
    # 4B (Selectable) — Warm Classic Editorial
    "warm": VisualToneTokens(
        name="warm",
        facecolor="#FFFFFF",
        ink="#262320",
        spine="#57504A",
        muted="#57504A",
        guide="#E6E0D8",
        zero_v_color="#9E958C",
        zero_v_lw=0.6,
        zero_h_color="#D5CEC6",
        zero_h_lw=0.5,
        window_color="#F4F1EC",
        window_alpha=0.85,
    ),
    # 4C (Selectable) — Pure Black Classic
    "black": VisualToneTokens(
        name="black",
        facecolor="#FFFFFF",
        ink="#000000",
        spine="#000000",
        muted="#000000",
        guide="#E0E0E0",
        zero_v_color="#666666",
        zero_v_lw=0.6,
        zero_h_color="#999999",
        zero_h_lw=0.5,
        window_color="#ECECEC",
        window_alpha=0.65,
    ),
}

STYLE_ALIASES: dict[str, str] = {
    "default": "brain-paper",
    "seaborn": "seaborn-paper",
    "fieldtrip-classic": "fieldtrip",
}

SELECTABLE_STYLE_PRESETS: tuple[str, ...] = ("brain-paper", "seaborn-paper", "fieldtrip")


def resolve_preset_name(name: str) -> str:
    """Resolve canonical preset name from a preset or alias (e.g. 'default' -> 'brain-paper')."""
    if not isinstance(name, str):
        raise ValueError(f"Unknown preset {name!r}; expected one of {sorted(TOKEN_PRESETS)}")
    return STYLE_ALIASES.get(name, name)


@dataclass(frozen=True)
class TypographyTokens:
    """Font hierarchy and label typography tokens."""

    font_family: str = "sans-serif"
    font_sans_serif: tuple[str, ...] = FONT_ORDER
    font_size: float = 7.0
    title_size: float = 7.0
    tick_size: float = 6.0
    legend_size: float = 6.0
    panel_label_size: float = 8.0
    panel_label_case: str = "lower"
    title_weight: str | None = None


@dataclass(frozen=True)
class StrokeTokens:
    """Linewidth and tick geometry tokens."""

    axes_linewidth: float = 0.65
    line_linewidth: float = 1.15
    grid_linewidth: float = 0.55
    tick_length: float = 2.5
    zero_v_linewidth: float = 0.6
    zero_h_linewidth: float = 0.5
    tfr_zero_linewidth: float = 0.6


@dataclass(frozen=True)
class SpacingTokens:
    """Layout spacing, padding, and minimum subpanel geometry tokens."""

    title_pad: float | None = None
    label_pad: float | None = None
    legend_columnspace: float | None = None
    min_topo_mm: float = 15.0
    w_pad: float = 0.04
    h_pad: float = 0.04
    wspace: float = 0.06
    hspace: float = 0.08


@dataclass(frozen=True)
class LayoutTokens:
    """Content-driven physical layout tokens (mm) shared by renderers and presets.

    Figures size to their content instead of stretching to double-column width.
    """

    # Single time-series panel (ERP waveform, butterfly, GFP, erp_image, TFR)
    ts_panel_w_mm: float = 70.0
    ts_panel_h_mm: float = 42.0
    max_ts_aspect: float = 2.0
    single_panel_fig_w_mm: float = 88.0

    # Topomap diameters (mm)
    topo_single_mm: float = 28.0
    topo_single_fig_w_mm: float = 40.0
    topo_single_fig_h_mm: float = 36.0
    topo_row_min_mm: float = 18.0
    topo_row_max_mm: float = 22.0
    topo_row_mm: float = 20.0
    topo_to_wave_ratio_min: float = 0.25
    topo_to_wave_ratio_max: float = 0.45
    topo_to_wave_ratio: float = 0.40

    # Composite constraints
    combo_gap_v_mm: float = 4.0
    combo_gap_h_mm: float = 5.0
    combo_gap_mm: float = 4.0
    panel_label_extra_mm: float = 3.0
    outer_margin_mm: float = 1.5
    cbar_gap_mm: float = 2.5
    cbar_width_mm: float = 2.0
    max_fig_width_mm: float = 180.0
    min_scale_factor: float = 0.8

    # Microstate template & ribbon natural sizes (mm)
    ms_template_mm: float = 24.0
    ms_ribbon_h_mm: float = 5.0
    ms_ribbon_gap_mm: float = 0.8

    # Behavior plot spacing (mm per condition)
    behavior_cond_step_mm: float = 9.0
    behavior_margin_mm: float = 26.0

    # Canonical figure width tiers (mm)
    width_tiers_mm: tuple[float, ...] = (88.0, 120.0, 180.0)

    # Automated QA thresholds
    check_max_ts_aspect: float = 2.2
    check_max_single_topo_mm: float = 32.0


LAYOUT_TOKENS = LayoutTokens()

# Per-preset natural data-box sizes (mm) measured directly from signed HEAD d1882be (compose-layout-spec v2 R1).
COMPOSE_CELL_MM: dict[str, dict[str, Any]] = {
    "erp_combo_inset": {
        "wave": (38.3, 38.3),
        "inset_head": 8.3,
        "inset_ax": 10.0,
        "cbar_h": 22.0,
        "shared_ylim_floor": -6.0,
    },
    "microstate_states": {
        "gfp": (36.0, 26.0),
        "ribbon": (36.0, 3.6),
        "ribbon_gap": 0.8,
    },
    "topo_table": {
        "topo_head": 18.75,
        "cbar_h_main": 40.0,
        "cbar_h_diff": 37.8,
    },
    "topo_timeseries": {
        "topo_head": 15.8,
        "cbar_h": 14.0,
    },
    "microstate_compare_grid": {
        "gfp": (62.0, 15.0),
        "gfp_narrow": (46.0, 13.0),
        "template": 13.0,
        "template_gap": 1.5,
    },
    "microstate_stacked": {
        "template": 10.0,
        "template_gap": 2.0,
        "templates_w": 46.0,
        "gap": 0.5,
        "gfp": (46.0, 9.0),
        "wave": (46.0, 16.5),
        "r": 2.4,
        "ribbon": (46.0, 3.0),
        "ribbon_gap": 0.8,
    },
    "microstate_rows": {
        "template": 11.5,
        "template_gap": 1.5,
        "templates_w": 51.0,
        "gap": 1.5,
        "gfp": (46.0, 13.0),
        "wave": (46.0, 9.2),
        "ribbon": (46.0, 3.0),
        "ribbon_gap": 0.8,
    },
}


def snap_width_mm(content_width_mm: float, tiers: tuple[float, ...] | None = None) -> float:
    """Return the smallest canonical figure width tier (mm) that fits ``content_width_mm``."""
    use_tiers = tiers if tiers is not None else LAYOUT_TOKENS.width_tiers_mm
    for t in use_tiers:
        if content_width_mm <= t + 1e-6:
            return float(t)
    return float(use_tiers[-1])


@dataclass(frozen=True)
class CanvasTokens:
    """Physical journal canvas dimensions (mm) and export resolution."""

    width_mm: float = 183.0
    single_col_mm: float = 89.0
    mid_col_mm: float | None = 120.0
    max_height_mm: float = 170.0
    dpi: int = 600
    default_formats: tuple[str, ...] = ("png", "svg")

    @property
    def double_col_mm(self) -> float:
        return self.width_mm


@dataclass(frozen=True)
class ColorRoleTokens:
    """Semantic ink, surface, guide, and series encoding role tokens."""

    palette: str = "okabe_ito_print"
    redundant_series: bool = False
    ink: str | None = None
    muted: str | None = None
    spine: str | None = None
    guide: str | None = None
    facecolor: str = "#FFFFFF"
    tone: str = "cool"
    zero_v_color: str = "#8C99A6"
    zero_h_color: str = "#C5CFD9"
    window_color: str = "#EEF2F6"
    window_alpha: float = 0.85
    sem_alpha: float = 0.13
    cmap: str = DIVERGING_CMAP
    tfr_zero_color: str = "#8C99A6"
    grid: bool = False
    polarity: str = "positive_up"
    accessible: bool = False
    topomap_sensors: bool = False


@dataclass(frozen=True)
class DesignTokens:
    """Complete orthogonal design token set for a publication or presentation preset."""

    name: str
    typography: TypographyTokens
    strokes: StrokeTokens
    spacing: SpacingTokens
    canvas: CanvasTokens
    colors: ColorRoleTokens

    def to_preset_dict(self) -> dict:
        """Export backwards-compatible flat preset dictionary."""
        out: dict = {
            "width_mm": self.canvas.width_mm,
            "double_col_mm": self.canvas.double_col_mm,
            "single_col_mm": self.canvas.single_col_mm,
            "max_height_mm": self.canvas.max_height_mm,
            "min_topo_mm": self.spacing.min_topo_mm,
            "font_size": self.typography.font_size,
            "title_size": self.typography.title_size,
            "tick_size": self.typography.tick_size,
            "legend_size": self.typography.legend_size,
            "panel_label_size": self.typography.panel_label_size,
            "panel_label_case": self.typography.panel_label_case,
            "axes_linewidth": self.strokes.axes_linewidth,
            "line_linewidth": self.strokes.line_linewidth,
            "palette": self.colors.palette,
            "tone": self.colors.tone,
            "polarity": self.colors.polarity,
            "cmap": self.colors.cmap,
            "sem_alpha": self.colors.sem_alpha,
            "grid": self.colors.grid,
            "accessible": self.colors.accessible,
            "dpi": self.canvas.dpi,
            "default_formats": list(self.canvas.default_formats),
        }
        if self.canvas.mid_col_mm is not None:
            out["mid_col_mm"] = self.canvas.mid_col_mm
        if self.typography.font_sans_serif != FONT_ORDER:
            out["font_sans_serif"] = list(self.typography.font_sans_serif)
        if self.colors.redundant_series:
            out["redundant_series"] = True
        if self.colors.ink is not None:
            out.update(
                {
                    "ink": self.colors.ink,
                    "muted": self.colors.muted,
                    "spine": self.colors.spine,
                    "guide": self.colors.guide,
                    "zero_v_color": self.colors.zero_v_color,
                    "zero_h_color": self.colors.zero_h_color,
                    "window_color": self.colors.window_color,
                    "window_alpha": self.colors.window_alpha,
                    "title_pad": self.spacing.title_pad,
                    "title_weight": self.typography.title_weight,
                    "label_pad": self.spacing.label_pad,
                    "tick_length": self.strokes.tick_length,
                    "legend_columnspace": self.spacing.legend_columnspace,
                }
            )
        return out

    def to_rc_params(self) -> dict:
        """Build Matplotlib rcParams dict from tokens without mutating global rcParams."""
        out: dict = {
            "font.family": self.typography.font_family,
            "font.sans-serif": list(self.typography.font_sans_serif),
            "font.size": self.typography.font_size,
            "axes.titlesize": self.typography.title_size,
            "axes.labelsize": self.typography.font_size,
            "xtick.labelsize": self.typography.tick_size,
            "ytick.labelsize": self.typography.tick_size,
            "legend.fontsize": self.typography.legend_size,
            "legend.frameon": False,
            "axes.linewidth": self.strokes.axes_linewidth,
            "xtick.major.width": self.strokes.axes_linewidth,
            "ytick.major.width": self.strokes.axes_linewidth,
            "xtick.major.size": self.strokes.tick_length,
            "ytick.major.size": self.strokes.tick_length,
            "lines.linewidth": self.strokes.line_linewidth,
            "lines.solid_capstyle": "round",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": self.colors.grid,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
        if self.colors.ink is not None:
            out.update(
                {
                    "figure.facecolor": self.colors.facecolor,
                    "axes.facecolor": self.colors.facecolor,
                    "savefig.facecolor": self.colors.facecolor,
                    "text.color": self.colors.ink,
                    "axes.labelcolor": self.colors.ink,
                    "axes.titlecolor": self.colors.ink,
                    "axes.edgecolor": self.colors.spine or self.colors.ink,
                    "xtick.color": self.colors.muted or self.colors.ink,
                    "ytick.color": self.colors.muted or self.colors.ink,
                    "grid.color": self.colors.guide or "#DCE4EC",
                    "grid.linewidth": self.strokes.grid_linewidth,
                    "axes.axisbelow": True,
                    "svg.hashsalt": self.name,
                }
            )
            if self.typography.title_weight is not None:
                out["axes.titlelocation"] = "left"
                out["axes.titleweight"] = self.typography.title_weight
            if self.spacing.title_pad is not None:
                out["axes.titlepad"] = self.spacing.title_pad
            if self.spacing.label_pad is not None:
                out["axes.labelpad"] = self.spacing.label_pad
            if self.spacing.legend_columnspace is not None:
                out["legend.columnspacing"] = self.spacing.legend_columnspace
                out["legend.handlelength"] = 2.4
                out["legend.borderaxespad"] = 0.5
        return out


_BLACK = VISUAL_TONES["black"]
_PAPER = VISUAL_TONES["paper"]

TOKEN_PRESETS: dict[str, DesignTokens] = {
    # 1. Upgraded Default (brain-paper / alias 'default')
    "brain-paper": DesignTokens(
        name="brain-paper",
        typography=TypographyTokens(
            font_sans_serif=FONT_ORDER,
            font_size=7.0,
            title_size=7.0,
            tick_size=6.0,
            legend_size=6.0,
            panel_label_size=8.0,
            panel_label_case="lower",
        ),
        strokes=StrokeTokens(
            axes_linewidth=0.5,
            line_linewidth=1.2,
            grid_linewidth=0.55,
            tick_length=2.0,
            zero_v_linewidth=_PAPER.zero_v_lw,
            zero_h_linewidth=_PAPER.zero_h_lw,
            tfr_zero_linewidth=0.6,
        ),
        spacing=SpacingTokens(min_topo_mm=15.0),
        canvas=CanvasTokens(width_mm=183.0, single_col_mm=89.0, mid_col_mm=120.0, max_height_mm=170.0, dpi=600),
        colors=ColorRoleTokens(
            palette="brain",
            ink=_PAPER.ink,
            muted=_PAPER.muted,
            spine=_PAPER.spine,
            guide=_PAPER.guide,
            facecolor=_PAPER.facecolor,
            tone="paper",
            zero_v_color=_PAPER.zero_v_color,
            zero_h_color=_PAPER.zero_h_color,
            window_color=_PAPER.window_color,
            window_alpha=_PAPER.window_alpha,
            sem_alpha=0.13,
            cmap=DIVERGING_CMAP,
            tfr_zero_color=_PAPER.zero_v_color,
            grid=False,
            polarity="positive_up",
            accessible=False,
            topomap_sensors=False,
        ),
    ),
    # 2. Seaborn Publication (seaborn-paper / alias 'seaborn')
    "seaborn-paper": DesignTokens(
        name="seaborn-paper",
        typography=TypographyTokens(
            font_sans_serif=FONT_ORDER,
            font_size=8.0,
            title_size=8.0,
            tick_size=7.5,
            legend_size=7.5,
            panel_label_size=8.5,
            panel_label_case="lower",
        ),
        strokes=StrokeTokens(
            axes_linewidth=1.0,
            line_linewidth=1.25,
            grid_linewidth=0.5,
            tick_length=4.8,
            zero_v_linewidth=0.6,
            zero_h_linewidth=0.6,
            tfr_zero_linewidth=0.6,
        ),
        spacing=SpacingTokens(min_topo_mm=15.0),
        canvas=CanvasTokens(width_mm=183.0, single_col_mm=89.0, mid_col_mm=120.0, max_height_mm=170.0, dpi=600),
        colors=ColorRoleTokens(
            palette="colorblind",
            ink="#262626",
            muted="#262626",
            spine="#262626",
            guide="#E5E7EB",
            facecolor="#FFFFFF",
            tone="cool",
            zero_v_color="#666666",
            zero_h_color="#666666",
            window_color="#E5E7EB",
            window_alpha=0.55,
            sem_alpha=0.18,
            cmap="coolwarm",
            tfr_zero_color="#666666",
            grid=False,
            polarity="positive_up",
            accessible=False,
            topomap_sensors=False,
        ),
    ),
    # 3. FieldTrip Classic Research (fieldtrip / alias 'fieldtrip-classic')
    "fieldtrip": DesignTokens(
        name="fieldtrip",
        typography=TypographyTokens(
            font_sans_serif=FONT_ORDER,
            font_size=7.5,
            title_size=7.5,
            tick_size=7.5,
            legend_size=7.5,
            panel_label_size=8.0,
            panel_label_case="lower",
        ),
        strokes=StrokeTokens(
            axes_linewidth=0.7,
            line_linewidth=1.2,
            grid_linewidth=0.45,
            tick_length=2.5,
            zero_v_linewidth=0.6,
            zero_h_linewidth=0.6,
            tfr_zero_linewidth=0.7,
        ),
        spacing=SpacingTokens(min_topo_mm=15.0),
        canvas=CanvasTokens(width_mm=183.0, single_col_mm=89.0, mid_col_mm=120.0, max_height_mm=170.0, dpi=600),
        colors=ColorRoleTokens(
            palette="okabe_ito",
            ink="#333333",
            muted="#333333",
            spine="#333333",
            guide="#E5E7EB",
            facecolor="#FFFFFF",
            tone="cool",
            zero_v_color="#666666",
            zero_h_color="#666666",
            window_color="#EEF2F6",
            window_alpha=0.75,
            sem_alpha=0.16,
            cmap="viridis",
            tfr_zero_color="#FFFFFF",
            grid=True,
            polarity="positive_up",
            accessible=False,
            topomap_sensors=False,
        ),
    ),
    "brain-slide": DesignTokens(
        name="brain-slide",
        typography=TypographyTokens(),
        strokes=StrokeTokens(axes_linewidth=0.6, line_linewidth=1.1),
        spacing=SpacingTokens(min_topo_mm=12.0),
        canvas=CanvasTokens(width_mm=180.0, single_col_mm=90.0, mid_col_mm=None, max_height_mm=100.0, dpi=600),
        colors=ColorRoleTokens(palette="brain", ink=_PAPER.ink, muted=_PAPER.muted, spine=_PAPER.spine, tone="paper"),
    ),
    "nature": DesignTokens(
        name="nature",
        typography=TypographyTokens(),
        strokes=StrokeTokens(axes_linewidth=0.5, line_linewidth=1.2),
        spacing=SpacingTokens(min_topo_mm=15.0),
        canvas=CanvasTokens(
            width_mm=183.0,
            single_col_mm=89.0,
            mid_col_mm=120.0,
            max_height_mm=170.0,
            dpi=600,
            default_formats=("png", "svg", "pdf"),
        ),
        colors=ColorRoleTokens(
            palette="brain",
            ink=_PAPER.ink,
            muted=_PAPER.muted,
            spine=_PAPER.spine,
            guide=_PAPER.guide,
            tone="paper",
            zero_v_color=_PAPER.zero_v_color,
            zero_h_color=_PAPER.zero_h_color,
            window_color=_PAPER.window_color,
            window_alpha=_PAPER.window_alpha,
            sem_alpha=0.13,
            cmap=DIVERGING_CMAP,
        ),
    ),
    "cell": DesignTokens(
        name="cell",
        typography=TypographyTokens(),
        strokes=StrokeTokens(axes_linewidth=0.5, line_linewidth=1.2),
        spacing=SpacingTokens(min_topo_mm=15.0),
        canvas=CanvasTokens(
            width_mm=174.0,
            single_col_mm=85.0,
            mid_col_mm=114.0,
            max_height_mm=230.0,
            dpi=600,
            default_formats=("png", "svg", "pdf"),
        ),
        colors=ColorRoleTokens(palette="brain", ink=_PAPER.ink, muted=_PAPER.muted, spine=_PAPER.spine, tone="paper"),
    ),
    "neuroimage": DesignTokens(
        name="neuroimage",
        typography=TypographyTokens(),
        strokes=StrokeTokens(axes_linewidth=0.5, line_linewidth=1.2),
        spacing=SpacingTokens(min_topo_mm=15.0),
        canvas=CanvasTokens(
            width_mm=190.0,
            single_col_mm=90.0,
            mid_col_mm=None,
            max_height_mm=240.0,
            dpi=600,
            default_formats=("png", "svg", "eps", "tiff"),
        ),
        colors=ColorRoleTokens(palette="brain", ink=_PAPER.ink, muted=_PAPER.muted, spine=_PAPER.spine, tone="paper"),
    ),
    "elife": DesignTokens(
        name="elife",
        typography=TypographyTokens(),
        strokes=StrokeTokens(axes_linewidth=0.5, line_linewidth=1.2),
        spacing=SpacingTokens(min_topo_mm=15.0),
        canvas=CanvasTokens(
            width_mm=180.0,
            single_col_mm=88.0,
            mid_col_mm=None,
            max_height_mm=230.0,
            dpi=600,
            default_formats=("png", "svg", "pdf"),
        ),
        colors=ColorRoleTokens(palette="brain", ink=_PAPER.ink, muted=_PAPER.muted, spine=_PAPER.spine, tone="paper"),
    ),
    "legacy": DesignTokens(
        name="legacy",
        typography=TypographyTokens(
            font_sans_serif=("Arial", "Helvetica", "DejaVu Sans"),
            title_size=7.0,
            panel_label_case="lower",
        ),
        strokes=StrokeTokens(
            axes_linewidth=0.65,
            line_linewidth=1.0,
            zero_v_linewidth=_BLACK.zero_v_lw,
            zero_h_linewidth=_BLACK.zero_h_lw,
        ),
        spacing=SpacingTokens(min_topo_mm=14.0),
        canvas=CanvasTokens(width_mm=180.0, single_col_mm=88.0, mid_col_mm=None, max_height_mm=230.0, dpi=600),
        colors=ColorRoleTokens(
            cmap="RdBu_r",  # the frozen legacy look ignores colour themes
            palette="okabe_ito_print",
            ink=_BLACK.ink,
            muted=_BLACK.muted,
            spine=_BLACK.spine,
            guide=_BLACK.guide,
            tone="black",
            zero_v_color=_BLACK.zero_v_color,
            zero_h_color=_BLACK.zero_h_color,
            polarity="positive_up",
            sem_alpha=0.13,
            window_color=_BLACK.window_color,
            window_alpha=_BLACK.window_alpha,
        ),
    ),
    "brain-editorial": DesignTokens(
        name="brain-editorial",
        typography=TypographyTokens(
            font_size=7.5,
            title_size=8.0,
            tick_size=6.5,
            legend_size=6.5,
            panel_label_size=8.5,
            title_weight="semibold",
        ),
        strokes=StrokeTokens(axes_linewidth=0.6, line_linewidth=1.1, tick_length=2.5),
        spacing=SpacingTokens(title_pad=6.0, label_pad=3.5, legend_columnspace=1.2, min_topo_mm=15.0),
        canvas=CanvasTokens(width_mm=183.0, single_col_mm=89.0, mid_col_mm=120.0, max_height_mm=170.0, dpi=600),
        colors=ColorRoleTokens(
            palette="lancet",
            ink="#203043",
            muted="#435770",
            spine="#203043",
            guide="#E1E9F1",
        ),
    ),
    "brain-accessible": DesignTokens(
        name="brain-accessible",
        typography=TypographyTokens(
            font_size=8.0,
            title_size=8.5,
            tick_size=7.0,
            legend_size=7.0,
            panel_label_size=9.0,
            title_weight="bold",
        ),
        strokes=StrokeTokens(axes_linewidth=0.75, line_linewidth=1.25, tick_length=3.0),
        spacing=SpacingTokens(title_pad=6.0, label_pad=4.0, legend_columnspace=1.2, min_topo_mm=15.0),
        canvas=CanvasTokens(width_mm=183.0, single_col_mm=89.0, mid_col_mm=120.0, max_height_mm=170.0, dpi=600),
        colors=ColorRoleTokens(
            palette="contrast",
            redundant_series=True,
            ink="#171b21",
            muted="#243247",
            spine="#171b21",
            guide="#D6DFEA",
            accessible=True,
        ),
    ),
    "brain-talk": DesignTokens(
        name="brain-talk",
        typography=TypographyTokens(
            font_size=10.5,
            title_size=11.5,
            tick_size=9.0,
            legend_size=9.0,
            panel_label_size=11.0,
            title_weight="bold",
        ),
        strokes=StrokeTokens(axes_linewidth=0.8, line_linewidth=2.2, tick_length=3.0),
        spacing=SpacingTokens(title_pad=7.0, label_pad=4.5, legend_columnspace=1.2, min_topo_mm=12.0),
        canvas=CanvasTokens(width_mm=192.0, single_col_mm=96.0, mid_col_mm=None, max_height_mm=108.0, dpi=600),
        colors=ColorRoleTokens(
            palette="lancet",
            ink="#171b21",
            muted="#28394E",
            spine="#171b21",
            guide="#DDE6EE",
        ),
    ),
}


def get_tokens(name: str = "brain-paper") -> DesignTokens:
    """Return immutable DesignTokens for a named publication or presentation preset."""
    canonical = resolve_preset_name(name)
    if canonical not in TOKEN_PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {sorted(TOKEN_PRESETS)}")
    return TOKEN_PRESETS[canonical]


def resolve_journal_width_mm(preset_name: str = "brain-paper", columns: str = "double") -> float:
    """Resolve physical width (mm) for 'single', 'mid', or 'double' column layouts."""
    tok = get_tokens(preset_name)
    if columns == "single":
        return tok.canvas.single_col_mm
    if columns == "mid":
        return (
            tok.canvas.mid_col_mm
            if tok.canvas.mid_col_mm is not None
            else round(0.5 * (tok.canvas.single_col_mm + tok.canvas.double_col_mm), 1)
        )
    if columns == "double":
        return tok.canvas.double_col_mm
    raise ValueError(f"Unknown columns {columns!r}; expected 'single', 'mid', or 'double'")
