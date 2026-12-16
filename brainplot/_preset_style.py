"""Unified style tokens, publication presets, palettes, and cross-panel identity registry for brain-plot."""

from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral

import matplotlib
import numpy as np

from brainplot._color import ink as ink, linear_rgb as linear_rgb
from brainplot._house import FONT_ORDER, LANCET as LANCET, MS_LANCET as MS_LANCET, register_bundled_fonts
from brainplot._tokens import (
    CanvasTokens as CanvasTokens,
    ColorRoleTokens as ColorRoleTokens,
    DesignTokens as DesignTokens,
    MM as MM,
    MULTI_CONDITION_DASHES as MULTI_CONDITION_DASHES,
    PALETTE_DEFINITIONS,
    SELECTABLE_STYLE_PRESETS as SELECTABLE_STYLE_PRESETS,
    STYLE_ALIASES as STYLE_ALIASES,
    SpacingTokens as SpacingTokens,
    StrokeTokens as StrokeTokens,
    TOKEN_PRESETS,
    TypographyTokens as TypographyTokens,
    VISUAL_TONES as VISUAL_TONES,
    get_tokens as get_tokens,
    resolve_journal_width_mm as resolve_journal_width_mm,
    resolve_preset_name as resolve_preset_name,
)

register_bundled_fonts()

PALETTES: dict[str, list[str]] = {name: list(colors) for name, colors in PALETTE_DEFINITIONS.items()}

PRESETS: dict[str, dict] = {name: tok.to_preset_dict() for name, tok in TOKEN_PRESETS.items()}

# Solid, dashed, dotted and four distinct print-safe dash patterns. Existing
# Matplotlib shorthand is retained for the familiar first four encodings.
LineStyle = str | tuple[float, tuple[float, ...]]
SERIES_DASHES: tuple[LineStyle, ...] = ("-", "--", "-.", ":", (0, (6, 2)), (0, (4, 2, 1, 2, 1, 2)), (0, (2, 2)))
SERIES_MARKERS = ("o", "s", "^", "D", "P", "X", "v")


def get_preset(name: str = "brain-paper") -> dict:
    canonical = resolve_preset_name(name)
    if canonical not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {sorted(PRESETS)}")
    return dict(PRESETS[canonical])


def rc_params(preset_name: str = "brain-paper") -> dict:
    canonical = resolve_preset_name(preset_name)
    if canonical in TOKEN_PRESETS:
        return TOKEN_PRESETS[canonical].to_rc_params()
    p = get_preset(canonical)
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
        "ps.fonttype": 42,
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


def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)


def relative_luminance(color: str) -> float:
    """Return WCAG 2.x relative luminance in [0, 1]."""
    return float(np.array([0.2126, 0.7152, 0.0722]) @ linear_rgb(color))


def to_grayscale_hex(color: str) -> str:
    """Convert an opaque colour to its perceptually equivalent sRGB grayscale hex."""
    lum = relative_luminance(color)
    gray = float(_linear_to_srgb(np.array([lum]))[0])
    return matplotlib.colors.to_hex((gray, gray, gray))


# Vienot (1999) / Brettel linear-sRGB dichromacy simulation matrices.
_CVD_MATRICES: dict[str, np.ndarray] = {
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=float,
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=float,
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
        dtype=float,
    ),
}


def simulate_cvd(color: str, deficiency: str) -> str:
    """Simulate how an opaque colour appears under protanopia, deuteranopia, or tritanopia."""
    key = str(deficiency).lower()
    if key not in _CVD_MATRICES:
        raise ValueError(f"Unknown CVD deficiency {deficiency!r}; expected one of {sorted(_CVD_MATRICES)}")
    sim_lin = _CVD_MATRICES[key] @ linear_rgb(color)
    return matplotlib.colors.to_hex(tuple(_linear_to_srgb(sim_lin)))


def _rgb_to_lab(color: str) -> np.ndarray:
    """Convert an sRGB colour to CIE L*a*b* (D65 illuminant)."""
    lin = linear_rgb(color)
    xyz = (
        np.array(
            [
                [0.4124564, 0.3575761, 0.1804375],
                [0.2126729, 0.7151522, 0.0721750],
                [0.0193339, 0.1191920, 0.9503041],
            ],
            dtype=float,
        )
        @ lin
    )
    ref = np.array([0.95047, 1.00000, 1.08883], dtype=float)
    t = xyz / ref
    delta = 6.0 / 29.0
    f = np.where(t > delta**3, np.cbrt(t), t / (3.0 * delta**2) + 4.0 / 29.0)
    L = 116.0 * f[1] - 16.0
    a = 500.0 * (f[0] - f[1])
    b = 200.0 * (f[1] - f[2])
    return np.array([L, a, b], dtype=float)


def perceptual_distance(color_a: str, color_b: str) -> float:
    """Return CIELAB Delta-E76 perceptual distance between two opaque colours."""
    return float(np.linalg.norm(_rgb_to_lab(color_a) - _rgb_to_lab(color_b)))


def audit_palette(
    palette: str | list[str] | tuple[str, ...],
    *,
    n_colors: int | None = None,
    background: str = "white",
    min_bg_contrast: float = 3.0,
    min_cvd_delta_e: float = 12.0,
    min_gray_diff: float = 0.05,
    redundant_encoding: bool = False,
) -> dict:
    """Audit a categorical palette for background contrast, CVD distinguishability, and grayscale print safety."""
    if isinstance(palette, str):
        if palette not in PALETTES:
            raise ValueError(f"Unknown palette {palette!r}; expected one of {sorted(PALETTES)}")
        palette_name = palette
        colors = list(PALETTES[palette])
    else:
        palette_name = "custom"
        colors = [matplotlib.colors.to_hex(c) for c in palette]
    if n_colors is not None:
        if n_colors < 1:
            raise ValueError("n_colors must be a positive integer")
        colors = colors[:n_colors]
    if not colors:
        raise ValueError("palette must contain at least one color")

    bg_contrasts = [round(contrast_ratio(c, background), 3) for c in colors]
    low_bg = [
        {"index": i, "color": colors[i], "contrast": bg_contrasts[i]}
        for i in range(len(colors))
        if bg_contrasts[i] < min_bg_contrast
    ]

    min_delta_e: dict[str, float] = {}
    confusable_pairs: dict[str, list[dict]] = {}
    for vision in ("normal", "deuteranopia", "protanopia", "tritanopia"):
        mapped = colors if vision == "normal" else [simulate_cvd(c, vision) for c in colors]
        pair_dists = []
        bad_pairs = []
        for i in range(len(mapped)):
            for j in range(i + 1, len(mapped)):
                de = perceptual_distance(mapped[i], mapped[j])
                pair_dists.append(de)
                if de < min_cvd_delta_e:
                    bad_pairs.append(
                        {
                            "pair": [i, j],
                            "colors": [colors[i], colors[j]],
                            "delta_e": round(de, 2),
                        }
                    )
        min_delta_e[vision] = round(min(pair_dists), 2) if pair_dists else float("inf")
        confusable_pairs[vision] = bad_pairs

    lums = [relative_luminance(c) for c in colors]
    gray_pairs = []
    gray_diffs = []
    for i in range(len(lums)):
        for j in range(i + 1, len(lums)):
            diff = abs(lums[i] - lums[j])
            gray_diffs.append(diff)
            if diff < min_gray_diff:
                gray_pairs.append(
                    {
                        "pair": [i, j],
                        "colors": [colors[i], colors[j]],
                        "luminance_diff": round(diff, 4),
                        "luminance_contrast": round(
                            contrast_ratio(to_grayscale_hex(colors[i]), to_grayscale_hex(colors[j])), 3
                        ),
                    }
                )

    background_safe = len(low_bg) == 0
    cvd_safe = all(len(confusable_pairs[d]) == 0 for d in ("deuteranopia", "protanopia", "tritanopia"))
    grayscale_safe = len(gray_pairs) == 0

    recommendations: list[str] = []
    if not background_safe:
        recommendations.append(
            f"{len(low_bg)} swatch(es) have < {min_bg_contrast:.1f}:1 contrast against {background!r}; consider 'contrast' or 'okabe_ito'."
        )
    if not cvd_safe:
        failing_defs = [d for d in ("deuteranopia", "protanopia", "tritanopia") if confusable_pairs[d]]
        if redundant_encoding:
            recommendations.append(
                f"Color pairs are close under {failing_defs}, mitigated by redundant linestyle/marker encoding."
            )
        else:
            recommendations.append(
                f"Palette has confusable pairs under {failing_defs}; switch to 'okabe_ito'/'contrast' or enable redundant_series=True."
            )
    if not grayscale_safe and not redundant_encoding:
        recommendations.append(
            "Some swatches have similar grayscale luminance; enable redundant_series=True (dashes/markers) for B&W print."
        )

    return {
        "palette": palette_name,
        "colors": colors,
        "n_colors": len(colors),
        "background": background,
        "background_contrasts": bg_contrasts,
        "low_background_contrast": low_bg,
        "background_safe": background_safe,
        "min_delta_e": min_delta_e,
        "confusable_pairs": confusable_pairs,
        "cvd_safe": cvd_safe,
        "grayscale_luminances": [round(x, 4) for x in lums],
        "min_grayscale_diff": round(min(gray_diffs), 4) if gray_diffs else 1.0,
        "grayscale_confusable_pairs": gray_pairs,
        "grayscale_safe": grayscale_safe,
        "redundant_encoding": redundant_encoding,
        "passed": background_safe and (cvd_safe or redundant_encoding),
        "recommendations": recommendations,
    }


def is_cvd_safe(palette: str | list[str] | tuple[str, ...], **kwargs) -> bool:
    """Return True if the palette passes CVD distinguishability checks."""
    return bool(audit_palette(palette, **kwargs)["cvd_safe"])


def contrast_ratio(a: str, b: str) -> float:
    """Return WCAG relative-lightness contrast for two opaque colours."""
    x, y = sorted((relative_luminance(a), relative_luminance(b)))
    return (y + 0.05) / (x + 0.05)


def readable_ink(background: str) -> str:
    """Choose the more legible ink for a filled label or annotation."""
    return max(("black", "white"), key=lambda fg: contrast_ratio(fg, background))


def panel_label(index: int, preset_name: str | None = None, *, case: str | None = None) -> str:
    """Return spreadsheet-style panel labels, preserving the first 26 labels."""
    if not isinstance(index, Integral) or isinstance(index, bool) or index < 0:
        raise ValueError("panel index must be a non-negative integer")
    if case is not None:
        use_case = case
    elif preset_name is not None:
        use_case = get_preset(preset_name)["panel_label_case"]
    else:
        use_case = None
        try:
            from brainplot._style import active_style_context

            use_case = active_style_context().get("panel_label_case")
        except Exception:
            use_case = None
        if use_case is None:
            use_case = get_preset("brain-paper")["panel_label_case"]
    if use_case not in ("lower", "upper"):
        raise ValueError(f"panel_label_case must be 'lower' or 'upper'; got {use_case!r}")
    base = ord("a") if use_case == "lower" else ord("A")
    label = ""
    index = int(index) + 1
    while index:
        index, remainder = divmod(index - 1, 26)
        label = chr(base + remainder) + label
    return label


@dataclass
class IdentityRegistry:
    """Locks series colors/linestyles, microstate state colors, and scale_groups across all panels."""

    palette_name: str = "okabe_ito_print"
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
            palette_name=palette_name if palette_name is not None else p.get("palette", "okabe_ito_print"),
            redundant_series=p.get("redundant_series", False),
        )

    def register_series_batch(self, series_ids) -> list[str]:
        """Deterministically pre-register an ordered sequence of series IDs before drawing panels/facets."""
        registered: list[str] = []
        for sid in series_ids:
            if sid is None:
                continue
            key = str(sid)
            self.color_for_series(key)
            if key not in registered:
                registered.append(key)
        return registered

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

    def collect_legend_handles(self, axes, *, remove_axis_legends: bool = False) -> tuple[list, list[str]]:
        """Collect deduplicated legend (handles, labels) across axes, ordered by registry registration."""
        by_label: dict[str, object] = {}
        seen_order: list[str] = []
        for ax in axes:
            if ax is None:
                continue
            handles, labels = ax.get_legend_handles_labels()
            for h, lbl in zip(handles, labels):
                if not lbl or lbl.startswith("_"):
                    continue
                if lbl not in by_label:
                    by_label[lbl] = h
                    seen_order.append(lbl)
            if remove_axis_legends:
                leg = ax.get_legend()
                if leg is not None:
                    leg.remove()

        reg_order = [k for k in self.series_styles if k in by_label]
        extra = [k for k in seen_order if k not in self.series_styles]
        ordered_labels = reg_order + extra
        return [by_label[lbl] for lbl in ordered_labels], ordered_labels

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
