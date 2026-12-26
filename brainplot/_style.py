"""Context-local style selection, publication presets, and palettes.

Never permanently mutates global ``matplotlib.rcParams``. All active style state
(including ``mode``, local style token overrides, ``topomap_sensors``, and PPT
slide theme) is stored in ``contextvars.ContextVar`` so concurrent threads and
nested contexts remain strictly isolated.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
import json
import math
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Any

from ._aliases import resolve_style_mode_arg
from ._themes import COLOR_THEMES, register_theme_cmaps
from ._tokens import (
    FONT_ORDER,
    LANCET,
    MM,
    MS_LANCET,
    MULTI_CONDITION_DASHES,
    PALETTE_DEFINITIONS,
    SELECTABLE_STYLE_PRESETS,
    STYLE_ALIASES,
    TOKEN_PRESETS,
    VISUAL_TONES,
    CanvasTokens,
    ColorRoleTokens,
    DesignTokens,
    SpacingTokens,
    StrokeTokens,
    TypographyTokens,
    get_tokens,
    resolve_journal_width_mm,
    resolve_preset_name,
)

HOUSE_STYLE = TOKEN_PRESETS["brain-paper"].to_rc_params()

_LANCET = tuple(LANCET)
_PALETTES = dict(PALETTE_DEFINITIONS)

PALETTES: dict[str, list[str]] = {name: list(colors) for name, colors in PALETTE_DEFINITIONS.items()}
PRESETS: dict[str, dict] = {name: tok.to_preset_dict() for name, tok in TOKEN_PRESETS.items()}

# Solid, dashed, dotted and four distinct print-safe dash patterns. Existing
# Matplotlib shorthand is retained for the familiar first four encodings.
LineStyle = str | tuple[float, tuple[float, ...]]
SERIES_DASHES: tuple[LineStyle, ...] = ("-", "--", "-.", ":", (0, (6, 2)), (0, (4, 2, 1, 2, 1, 2)), (0, (2, 2)))
SERIES_MARKERS = ("o", "s", "^", "D", "P", "X", "v")

STYLE_FILE_VERSION = 1
_VALID_MODES: frozenset[str] = frozenset({"house", "fidelity"})
_VALID_SPINES: tuple[str, ...] = ("top", "right", "bottom", "left")
_VALID_PPT_THEMES: frozenset[str] = frozenset({"light", "dark"})

# Coherent high-contrast dark-slide presentation tokens (>12:1 WCAG AAA contrast)
DARK_SLIDE_BG = "#0F172A"
DARK_SLIDE_AXES_BG = "#1E293B"
DARK_SLIDE_INK = "#F1F5F9"
DARK_SLIDE_MUTED = "#CBD5E1"
DARK_SLIDE_SPINE = "#CBD5E1"
DARK_SLIDE_GUIDE = "#334155"
DARK_SLIDE_ZERO_V = "#94A3B8"
DARK_SLIDE_ZERO_H = "#64748B"
DARK_SLIDE_WINDOW = "#1E293B"

_LOCAL_OVERRIDE_KEYS: tuple[str, ...] = (
    "facecolor",
    "axes_facecolor",
    "text_color",
    "linewidth",
    "grid",
    "spines",
)


@dataclass(frozen=True)
class Style:
    """Immutable rendering parameters used by the in-memory and spec APIs."""

    name: str
    colors: tuple
    linewidth: float
    font_size: float
    ink: str
    grid: bool
    redundant: bool = False
    spine: str = "#000000"
    muted: str = "#000000"
    guide: str = "#DCE4EC"
    facecolor: str = "#FFFFFF"
    tone: str = "cool"
    zero_v_color: str = "#8C99A6"
    zero_v_lw: float = 0.6
    zero_h_color: str = "#C5CFD9"
    zero_h_lw: float = 0.5
    window_color: str = "#EEF2F6"
    window_alpha: float = 0.85
    sem_alpha: float = 0.13
    axes_linewidth: float = 0.65
    grid_linewidth: float = 0.55
    tick_length: float = 2.5
    tick_size: float = 6.0
    legend_size: float = 6.0
    title_size: float = 7.0
    panel_label_size: float = 8.0
    panel_label_case: str = "lower"
    polarity: str = "positive_up"
    cmap: str = "brainplot_diverging"
    tfr_zero_color: str = "#8C99A6"
    tfr_zero_lw: float = 0.6
    accessible: bool = False
    topomap_sensors: bool | str = False
    mode: str = "house"
    axes_facecolor: str | None = None
    spines: tuple[str, ...] | None = None
    ppt_theme: str | None = None
    ppt_transparent: bool = False
    butterfly_color: str = "#3a4350"
    font: str | None = None
    topo_steps: int = 10
    topo_contours: str = "dotted"
    font_scale: float = 1.0  # set with font_size=; carries over to the few sizes that have no field of their own
    parts: Mapping[str, Any] = field(default_factory=dict, hash=False)  # looks of figure parts for a whole paper
    looks: Mapping[str, Any] | None = field(
        default=None, hash=False
    )  # the library's own looks as a saved style had them

    def save(self, path: Any) -> Path:
        """Write every value of this style as JSON; :meth:`load` gives the same pictures even if defaults change later."""
        from ._parts import LOOKS

        cmap = self.cmap
        if isinstance(cmap, str):
            from matplotlib import colormaps

            cmap = colormaps[cmap]
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values["looks"] = LOOKS if self.looks is None else self.looks
        values["cmap"] = {"name": cmap.name, "rgba": cmap(range(cmap.N)).tolist()}
        doc = {"brainplot_style": STYLE_FILE_VERSION, "values": values}
        path = Path(path)
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Any) -> Style:
        """Read a style written by :meth:`save`; use it as ``style=`` or with ``bp.theme`` and ``bp.set_style``."""
        from matplotlib.colors import ListedColormap

        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        version = doc.get("brainplot_style") if isinstance(doc, dict) else None
        if version != STYLE_FILE_VERSION:
            raise ValueError(
                f"{path} is not a brainplot style file of version {STYLE_FILE_VERSION} (found {version!r})."
            )
        values = doc["values"]
        names = {f.name for f in fields(cls)}
        if set(values) != names:
            raise ValueError(f"{path}: missing or unknown values {sorted(set(values) ^ names)}.")
        values["cmap"] = ListedColormap(values["cmap"]["rgba"], name=values["cmap"]["name"])
        values["colors"] = tuple(c if isinstance(c, str) else tuple(c) for c in values["colors"])
        values["spines"] = None if values["spines"] is None else tuple(values["spines"])
        return cls(**values)


def _style_from_tokens(name: str, tok: DesignTokens) -> Style:
    ink_col = tok.colors.ink or "black"
    return Style(
        name=name,
        colors=PALETTE_DEFINITIONS.get(tok.colors.palette, _LANCET),
        linewidth=tok.strokes.line_linewidth,
        font_size=tok.typography.font_size,
        ink=ink_col,
        grid=tok.colors.grid,
        redundant=tok.colors.redundant_series,
        spine=tok.colors.spine or ink_col,
        muted=tok.colors.muted or ink_col,
        guide=tok.colors.guide or "#DCE4EC",
        facecolor=tok.colors.facecolor,
        tone=tok.colors.tone,
        zero_v_color=tok.colors.zero_v_color,
        zero_v_lw=tok.strokes.zero_v_linewidth,
        zero_h_color=tok.colors.zero_h_color,
        zero_h_lw=tok.strokes.zero_h_linewidth,
        window_color=tok.colors.window_color,
        window_alpha=tok.colors.window_alpha,
        sem_alpha=tok.colors.sem_alpha,
        axes_linewidth=tok.strokes.axes_linewidth,
        grid_linewidth=tok.strokes.grid_linewidth,
        tick_length=tok.strokes.tick_length,
        tick_size=tok.typography.tick_size,
        legend_size=tok.typography.legend_size,
        title_size=tok.typography.title_size,
        panel_label_size=tok.typography.panel_label_size,
        panel_label_case=tok.typography.panel_label_case,
        polarity=tok.colors.polarity,
        cmap=tok.colors.cmap,
        tfr_zero_color=tok.colors.tfr_zero_color,
        tfr_zero_lw=tok.strokes.tfr_zero_linewidth,
        accessible=tok.colors.accessible,
        topomap_sensors=tok.colors.topomap_sensors,
    )


_PRESETS = {name: _style_from_tokens(name, tok) for name, tok in TOKEN_PRESETS.items()}
# ADR 0002: the house preset draws smooth maps with hairline contours and light butterfly traces
_PRESETS["brain-paper"] = replace(
    _PRESETS["brain-paper"], topo_steps=256, topo_contours="hairline", butterfly_color="#8A95A1"
)
_EMPTY_OVERRIDES: Mapping[str, Any] = MappingProxyType({})
_current: ContextVar[Style] = ContextVar("brainplot_style", default=_PRESETS["brain-paper"])
_current_palette_name: ContextVar[str | tuple[str, ...] | None] = ContextVar("brainplot_palette_name", default=None)
_current_overrides: ContextVar[Mapping[str, Any]] = ContextVar("brainplot_style_overrides", default=_EMPTY_OVERRIDES)
_current_theme: ContextVar[str] = ContextVar("brainplot_color_theme", default="house")


def _theme_palette(theme: str | None, palette):
    """Register ``theme``'s maps; its palette applies unless ``palette`` is given."""
    if theme is None:
        return palette
    register_theme_cmaps(theme)
    return COLOR_THEMES[theme][0] if palette is None else palette


def _normalize_palette_state(palette: str | tuple[str, ...] | list[str] | None) -> str | tuple[str, ...] | None:
    if palette is None:
        return None
    if isinstance(palette, str):
        return palette
    from matplotlib.colors import to_hex

    return tuple(c if isinstance(c, str) else to_hex(c) for c in palette)


def _validate_linewidth(value: Any, name: str = "linewidth") -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite number; got {value!r}")
    try:
        lw = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive finite number; got {value!r}") from exc
    if not math.isfinite(lw) or lw <= 0.0:
        raise ValueError(f"{name} must be a positive finite number; got {value!r}")
    return lw


def _normalize_spines(
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None,
) -> tuple[str, ...] | None:
    if spines is None:
        return None
    if isinstance(spines, dict):
        unknown = [k for k in spines if k not in _VALID_SPINES]
        if unknown:
            raise ValueError(f"unknown spine side(s): {unknown}; expected subset of {_VALID_SPINES}")
        return tuple(side for side in _VALID_SPINES if spines.get(side, side in ("left", "bottom")))
    if isinstance(spines, (tuple, list, set)):
        bad = [s for s in spines if not isinstance(s, str) or s not in _VALID_SPINES]
        if bad:
            raise ValueError(f"unknown spine side(s): {bad}; expected subset of {_VALID_SPINES}")
        wanted = set(spines)
        return tuple(side for side in _VALID_SPINES if side in wanted)
    raise ValueError(f"spines must be a sequence or mapping of spine names from {_VALID_SPINES}; got {spines!r}")


def _validate_color(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty color string; got {value!r}")
    if value.lower() == "none":
        return "none"
    from matplotlib.colors import is_color_like

    if not is_color_like(value):
        raise ValueError(f"invalid {field_name} color: {value!r}")
    return value


def _collect_local_overrides(
    *,
    facecolor: str | None = None,
    axes_facecolor: str | None = None,
    text_color: str | None = None,
    linewidth: float | None = None,
    grid: bool | None = None,
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if facecolor is not None:
        out["facecolor"] = _validate_color(facecolor, "facecolor")
    if axes_facecolor is not None:
        out["axes_facecolor"] = _validate_color(axes_facecolor, "axes_facecolor")
    if text_color is not None:
        out["text_color"] = _validate_color(text_color, "text_color")
    if linewidth is not None:
        out["linewidth"] = _validate_linewidth(linewidth)
    if grid is not None:
        if not isinstance(grid, bool):
            raise ValueError("grid must be a boolean")
        out["grid"] = grid
    if spines is not None:
        out["spines"] = tuple(_normalize_spines(spines) or ())
    return out


def active_style_context() -> dict[str, Any]:
    """Return serializable active style and overrides for subprocess worker propagation."""
    st = _current.get()
    pal = _current_palette_name.get()
    ctx: dict[str, Any] = {
        "style": st.name,
        "palette": list(pal) if isinstance(pal, tuple) else pal,
        "tone": st.tone,
        "panel_label_case": st.panel_label_case,
        "polarity": st.polarity,
        "cmap": st.cmap,
        "accessible": st.accessible,
        "topomap_sensors": st.topomap_sensors,
    }
    if st.parts:
        ctx["parts"] = {k: dict(v) if isinstance(v, Mapping) else v for k, v in st.parts.items()}
    if st.font_scale != 1.0:
        ctx["font_size"] = st.font_size
    if st.mode != "house":
        ctx["mode"] = st.mode
    if st.ppt_theme is not None:
        ctx["ppt"] = {
            "theme": st.ppt_theme,
            "dark": st.ppt_theme == "dark",
            "transparent": bool(st.ppt_transparent),
        }
    overrides = _current_overrides.get()
    if overrides:
        ctx["overrides"] = {k: list(v) if isinstance(v, tuple) else v for k, v in overrides.items()}
    return ctx


def _resolve_palette(palette: Any) -> tuple[str, ...]:
    if isinstance(palette, str):
        try:
            return _PALETTES[palette]
        except KeyError as exc:
            raise ValueError(f"unknown brainplot palette: {palette!r}") from exc
    from collections.abc import Mapping

    from matplotlib.colors import is_color_like

    if isinstance(palette, Mapping):
        raise ValueError(
            "palette= takes a palette name or a sequence of colours; "
            "to colour conditions by name ({condition: colour}), use colors=."
        )
    colors = tuple(palette)
    if not colors or not all(is_color_like(color) for color in colors):
        raise ValueError("palette must be a known name or a non-empty sequence of matplotlib colors")
    return colors


def _apply_overrides(
    base: Style,
    *,
    palette: str | tuple[str, ...] | list[str] | None = None,
    tone: str | None = None,
    visual_tone: str | None = None,
    panel_label_case: str | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    accessible: bool | None = None,
    topomap_sensors: bool | str | None = None,
    style_mode: str | None = None,
    facecolor: str | None = None,
    axes_facecolor: str | None = None,
    text_color: str | None = None,
    linewidth: float | None = None,
    grid: bool | None = None,
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None = None,
    font_size: float | None = None,
    parts: Mapping[str, Any] | None = None,
    ppt_theme: str | None = None,
    ppt_transparent: bool | None = None,
) -> Style:
    out = base
    if palette is not None:
        out = replace(out, colors=_resolve_palette(palette))

    use_tone = tone if tone is not None else visual_tone
    if use_tone is not None:
        if use_tone not in VISUAL_TONES:
            raise ValueError(f"unknown visual tone: {use_tone!r}; choose from {', '.join(VISUAL_TONES)}")
        vt = VISUAL_TONES[use_tone]
        out = replace(
            out,
            tone=vt.name,
            facecolor=vt.facecolor,
            ink=vt.ink,
            spine=vt.spine,
            muted=vt.muted,
            guide=vt.guide,
            zero_v_color=vt.zero_v_color,
            zero_v_lw=vt.zero_v_lw,
            zero_h_color=vt.zero_h_color,
            zero_h_lw=vt.zero_h_lw,
            window_color=vt.window_color,
            window_alpha=vt.window_alpha,
        )

    if panel_label_case is not None:
        if panel_label_case not in ("lower", "upper"):
            raise ValueError(f"panel_label_case must be 'lower' or 'upper'; got {panel_label_case!r}")
        out = replace(out, panel_label_case=panel_label_case)

    if polarity is not None:
        if polarity not in ("positive_up", "negative_up"):
            raise ValueError(f"polarity must be 'positive_up' or 'negative_up'; got {polarity!r}")
        out = replace(out, polarity=polarity)

    if cmap is not None:
        if not isinstance(cmap, str) or not cmap.strip():
            raise ValueError(f"cmap must be a non-empty colormap name; got {cmap!r}")
        out = replace(out, cmap=cmap)

    if accessible is not None:
        if not isinstance(accessible, bool):
            raise ValueError("accessible must be a boolean")
        out = replace(out, accessible=accessible, redundant=out.redundant or accessible)

    if topomap_sensors is not None:
        if not (
            isinstance(topomap_sensors, bool) or (isinstance(topomap_sensors, str) and bool(topomap_sensors.strip()))
        ):
            raise ValueError(f"topomap_sensors must be a boolean or a non-empty marker string; got {topomap_sensors!r}")
        out = replace(out, topomap_sensors=topomap_sensors)

    if style_mode is not None:
        if style_mode not in _VALID_MODES:
            raise ValueError(f"style_mode must be one of {sorted(_VALID_MODES)}; got {style_mode!r}")
        out = replace(out, mode=style_mode)

    if ppt_theme is not None:
        if ppt_theme not in _VALID_PPT_THEMES:
            raise ValueError(f"ppt_theme must be one of {sorted(_VALID_PPT_THEMES)}; got {ppt_theme!r}")
        use_transparent = bool(ppt_transparent) if ppt_transparent is not None else out.ppt_transparent
        if ppt_theme == "dark":
            bg = "none" if use_transparent else DARK_SLIDE_BG
            ax_bg = "none" if use_transparent else DARK_SLIDE_AXES_BG
            out = replace(
                out,
                ppt_theme="dark",
                ppt_transparent=use_transparent,
                facecolor=bg,
                axes_facecolor=ax_bg,
                ink=DARK_SLIDE_INK,
                spine=DARK_SLIDE_SPINE,
                muted=DARK_SLIDE_MUTED,
                guide=DARK_SLIDE_GUIDE,
                zero_v_color=DARK_SLIDE_ZERO_V,
                zero_h_color=DARK_SLIDE_ZERO_H,
                window_color=DARK_SLIDE_WINDOW,
                tfr_zero_color=DARK_SLIDE_ZERO_V,
                butterfly_color=DARK_SLIDE_MUTED,
            )
        else:
            light_ref = _PRESETS.get(out.name, _PRESETS["brain-paper"])
            if out.tone in VISUAL_TONES and (use_tone is not None or out.tone != light_ref.tone):
                vt = VISUAL_TONES[out.tone]
                light_ref = replace(
                    light_ref,
                    tone=vt.name,
                    facecolor=vt.facecolor,
                    ink=vt.ink,
                    spine=vt.spine,
                    muted=vt.muted,
                    guide=vt.guide,
                    zero_v_color=vt.zero_v_color,
                    zero_v_lw=vt.zero_v_lw,
                    zero_h_color=vt.zero_h_color,
                    zero_h_lw=vt.zero_h_lw,
                    window_color=vt.window_color,
                    window_alpha=vt.window_alpha,
                )
            bg = "none" if use_transparent else light_ref.facecolor
            ax_bg = "none" if use_transparent else light_ref.axes_facecolor
            out = replace(
                out,
                ppt_theme="light",
                ppt_transparent=use_transparent,
                facecolor=bg,
                axes_facecolor=ax_bg,
                ink=light_ref.ink,
                spine=light_ref.spine,
                muted=light_ref.muted,
                guide=light_ref.guide,
                zero_v_color=light_ref.zero_v_color,
                zero_h_color=light_ref.zero_h_color,
                window_color=light_ref.window_color,
                tfr_zero_color=light_ref.tfr_zero_color,
                butterfly_color=light_ref.butterfly_color,
            )
    elif ppt_transparent is not None:
        if not isinstance(ppt_transparent, bool):
            raise ValueError("ppt_transparent must be a boolean")
        out = replace(out, ppt_transparent=ppt_transparent)

    if facecolor is not None:
        out = replace(out, facecolor=_validate_color(facecolor, "facecolor"))

    if axes_facecolor is not None:
        out = replace(out, axes_facecolor=_validate_color(axes_facecolor, "axes_facecolor"))

    if text_color is not None:
        tc = _validate_color(text_color, "text_color")
        out = replace(out, ink=tc)

    if linewidth is not None:
        out = replace(out, linewidth=_validate_linewidth(linewidth))

    if grid is not None:
        if not isinstance(grid, bool):
            raise ValueError("grid must be a boolean")
        out = replace(out, grid=grid)

    if spines is not None:
        out = replace(out, spines=_normalize_spines(spines))

    if font_size is not None:  # the other sizes keep their proportion to it
        k = _validate_linewidth(font_size, "font_size") / out.font_size
        sizes = ("tick_size", "legend_size", "title_size", "panel_label_size", "font_scale")
        out = replace(out, font_size=float(font_size), **{n: getattr(out, n) * k for n in sizes})

    if parts is not None:
        from ._parts import check_parts

        merged = dict(out.parts)
        for name, look in check_parts(parts, looks=out.looks).items():
            old = merged.get(name)
            merged[name] = {**(old if isinstance(old, Mapping) else {}), **look} if isinstance(look, Mapping) else look
        out = replace(out, parts=merged)

    return out


def resolve_style(
    style: str | Style | None = None,
    palette: str | tuple[str, ...] | list[str] | None = None,
    *,
    tone: str | None = None,
    visual_tone: str | None = None,
    panel_label_case: str | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    accessible: bool | None = None,
    topomap_sensors: bool | str | None = None,
    style_mode: str | None = None,
    facecolor: str | None = None,
    axes_facecolor: str | None = None,
    text_color: str | None = None,
    linewidth: float | None = None,
    grid: bool | None = None,
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None = None,
    font_size: float | None = None,
    parts: Mapping[str, Any] | None = None,
    ppt_theme: str | None = None,
    ppt_transparent: bool | None = None,
    **legacy_kwargs: Any,
) -> Style:
    """Resolve a style preset or ``Style`` object with optional overrides."""
    if legacy_kwargs:
        style_mode = resolve_style_mode_arg("resolve_style", style_mode, legacy_kwargs)
    if style is None:
        base = _current.get()
    elif isinstance(style, Style):
        base = style
    else:
        try:
            canonical = resolve_preset_name(style)
            base = _PRESETS[canonical]
        except (KeyError, TypeError, ValueError) as exc:
            valid = ", ".join(list(_PRESETS) + sorted(STYLE_ALIASES))
            raise ValueError(f"unknown brainplot style: {style!r}; choose from {valid}") from exc
    return _apply_overrides(
        base,
        palette=palette,
        tone=tone,
        visual_tone=visual_tone,
        panel_label_case=panel_label_case,
        polarity=polarity,
        cmap=cmap,
        accessible=accessible,
        topomap_sensors=topomap_sensors,
        style_mode=style_mode,
        facecolor=facecolor,
        axes_facecolor=axes_facecolor,
        text_color=text_color,
        linewidth=linewidth,
        grid=grid,
        spines=spines,
        font_size=font_size,
        parts=parts,
        ppt_theme=ppt_theme,
        ppt_transparent=ppt_transparent,
    )


def resolve_active_style(
    style: str | Style | None = None,
    palette: str | tuple[str, ...] | list[str] | None = None,
    *,
    tone: str | None = None,
    visual_tone: str | None = None,
    panel_label_case: str | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    accessible: bool | None = None,
    topomap_sensors: bool | str | None = None,
    style_mode: str | None = None,
    facecolor: str | None = None,
    axes_facecolor: str | None = None,
    text_color: str | None = None,
    linewidth: float | None = None,
    grid: bool | None = None,
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None = None,
    font_size: float | None = None,
    parts: Mapping[str, Any] | None = None,
    ppt_theme: str | None = None,
    ppt_transparent: bool | None = None,
    **legacy_kwargs: Any,
) -> Style:
    """Resolve a preset name while preserving active ``set_style()`` overrides unless explicitly overridden."""
    if legacy_kwargs:
        style_mode = resolve_style_mode_arg("resolve_active_style", style_mode, legacy_kwargs)
    current = _current.get()
    cur_overrides = _current_overrides.get()
    if style is None:
        base = current
    elif isinstance(style, Style):
        base = style
    else:
        try:
            canonical = resolve_preset_name(style)
            base = _PRESETS[canonical]
        except (KeyError, TypeError, ValueError) as exc:
            valid = ", ".join(list(_PRESETS) + sorted(STYLE_ALIASES))
            raise ValueError(f"unknown brainplot style: {style!r}; choose from {valid}") from exc

        cur_base = _PRESETS.get(current.name)
        if cur_base is not None:
            inh_palette = None
            if palette is None and (current.colors != cur_base.colors or _current_palette_name.get() is not None):
                inh_palette = current.colors
            inh_tone = (
                current.tone if (tone is None and visual_tone is None and current.tone != cur_base.tone) else None
            )
            inh_case = (
                current.panel_label_case
                if (panel_label_case is None and current.panel_label_case != cur_base.panel_label_case)
                else None
            )
            inh_pol = current.polarity if (polarity is None and current.polarity != cur_base.polarity) else None
            inh_cmap = current.cmap if (cmap is None and current.cmap != cur_base.cmap) else None
            inh_acc = current.accessible if (accessible is None and current.accessible != cur_base.accessible) else None
            inh_topomap_sensors = (
                current.topomap_sensors
                if (topomap_sensors is None and current.topomap_sensors != cur_base.topomap_sensors)
                else None
            )
            inh_mode = current.mode if (style_mode is None and current.mode != cur_base.mode) else None
            inh_ppt_theme = (
                current.ppt_theme if (ppt_theme is None and current.ppt_theme != cur_base.ppt_theme) else None
            )
            inh_ppt_transparent = (
                current.ppt_transparent
                if (ppt_transparent is None and current.ppt_transparent != cur_base.ppt_transparent)
                else None
            )
            inh_facecolor = cur_overrides.get("facecolor") if facecolor is None else None
            inh_axes_facecolor = cur_overrides.get("axes_facecolor") if axes_facecolor is None else None
            inh_text_color = cur_overrides.get("text_color") if text_color is None else None
            inh_linewidth = cur_overrides.get("linewidth") if linewidth is None else None
            inh_grid = cur_overrides.get("grid") if grid is None else None
            inh_spines = cur_overrides.get("spines") if spines is None else None
            base = _apply_overrides(
                base,
                palette=inh_palette,
                tone=inh_tone,
                panel_label_case=inh_case,
                polarity=inh_pol,
                cmap=inh_cmap,
                accessible=inh_acc,
                topomap_sensors=inh_topomap_sensors,
                style_mode=inh_mode,
                facecolor=inh_facecolor,
                axes_facecolor=inh_axes_facecolor,
                text_color=inh_text_color,
                linewidth=inh_linewidth,
                grid=inh_grid,
                spines=inh_spines,
                ppt_theme=inh_ppt_theme,
                ppt_transparent=inh_ppt_transparent,
                parts=current.parts or None,
                font_size=base.font_size * current.font_scale if current.font_scale != 1.0 else None,
            )

    return _apply_overrides(
        base,
        palette=palette,
        tone=tone,
        visual_tone=visual_tone,
        panel_label_case=panel_label_case,
        polarity=polarity,
        cmap=cmap,
        accessible=accessible,
        topomap_sensors=topomap_sensors,
        style_mode=style_mode,
        facecolor=facecolor,
        axes_facecolor=axes_facecolor,
        text_color=text_color,
        linewidth=linewidth,
        grid=grid,
        spines=spines,
        font_size=font_size,
        parts=parts,
        ppt_theme=ppt_theme,
        ppt_transparent=ppt_transparent,
    )


def style_rc_overrides(style: Style) -> dict[str, object]:
    """Return tone- and theme-aware Matplotlib rcParams overrides for use inside ``plt.rc_context``."""
    ax_fc = style.axes_facecolor if style.axes_facecolor is not None else style.facecolor
    leg_fc = "none" if style.ppt_transparent else ax_fc
    out: dict[str, object] = {
        "figure.facecolor": style.facecolor,
        "axes.facecolor": ax_fc,
        "savefig.facecolor": style.facecolor,
        "savefig.transparent": bool(style.ppt_transparent),
        "text.color": style.ink,
        "axes.labelcolor": style.ink,
        "axes.titlecolor": style.ink,
        "axes.edgecolor": style.spine,
        "xtick.color": style.muted,
        "ytick.color": style.muted,
        "grid.color": style.guide,
        "grid.linewidth": style.grid_linewidth,
        "axes.grid": style.grid,
        "lines.linewidth": style.linewidth,
        "legend.labelcolor": style.ink,
        "legend.facecolor": leg_fc,
        "legend.edgecolor": "none",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    if style.spines is not None:
        visible = set(style.spines)
        for side in _VALID_SPINES:
            out[f"axes.spines.{side}"] = side in visible
    return out


def _build_context_rc(active: Style, *, include_house_base: bool = True) -> dict[str, object]:
    rc: dict[str, object] = dict(HOUSE_STYLE) if include_house_base else {}
    rc.update(
        {
            "font.size": active.font_size,
            "axes.titlesize": active.title_size,
            "axes.labelsize": active.font_size,
            "xtick.labelsize": active.tick_size,
            "ytick.labelsize": active.tick_size,
            "legend.fontsize": active.legend_size,
            "axes.linewidth": active.axes_linewidth,
            "xtick.major.width": active.axes_linewidth,
            "ytick.major.width": active.axes_linewidth,
            "xtick.major.size": active.tick_length,
            "ytick.major.size": active.tick_length,
            "lines.solid_capstyle": "round",
        }
    )
    if active.spines is None and include_house_base:
        rc["axes.spines.top"] = False
        rc["axes.spines.right"] = False
        rc["axes.spines.left"] = True
        rc["axes.spines.bottom"] = True
    rc.update(style_rc_overrides(active))
    return rc


def format_panel_label(index: int, *, style: str | Style | None = None, case: str | None = None) -> str:
    """Return spreadsheet-style panel label ('a', 'b', ... or 'A', 'B', ...) honoring active style."""
    if not isinstance(index, Integral) or isinstance(index, bool) or index < 0:
        raise ValueError("panel index must be a non-negative integer")
    use_case = case if case is not None else resolve_style(style).panel_label_case
    if use_case not in ("lower", "upper"):
        raise ValueError(f"panel_label_case must be 'lower' or 'upper'; got {use_case!r}")
    base = ord("a") if use_case == "lower" else ord("A")
    label = ""
    n = int(index) + 1
    while n:
        n, remainder = divmod(n - 1, 26)
        label = chr(base + remainder) + label
    return label


def set_style(
    style: str | Style | None = None,
    *,
    palette: str | tuple[str, ...] | list[str] | None = None,
    tone: str | None = None,
    visual_tone: str | None = None,
    panel_label_case: str | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    accessible: bool | None = None,
    topomap_sensors: bool | str | None = None,
    style_mode: str | None = None,
    facecolor: str | None = None,
    axes_facecolor: str | None = None,
    text_color: str | None = None,
    linewidth: float | None = None,
    grid: bool | None = None,
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None = None,
    font_size: float | None = None,
    parts: Mapping[str, Any] | None = None,
    ppt_theme: str | None = None,
    ppt_transparent: bool | None = None,
    theme: str | None = None,
    **legacy_kwargs: Any,
) -> None:
    """Set the default brainplot style for both in-memory primitives and declarative spec functions.

    Parameters
    ----------
    style : str, Style, or None
        A brainplot preset (``'brain-paper'``/``'default'``, ``'seaborn-paper'``/``'seaborn'``,
        ``'fieldtrip'``/``'fieldtrip-classic'``, etc.). None resets to ``'brain-paper'``.
    palette : str or sequence of colors, optional
        Override the preset's categorical palette, e.g. ``'okabe_ito_print'``, ``'lancet'``,
        ``'okabe_ito'``, or ``'colorblind'``.
    tone, visual_tone : {'cool', 'warm', 'black'}, optional
        Select the visual ink-spine hierarchy preset (4A ``'cool'``, 4B ``'warm'``, 4C ``'black'``).
    panel_label_case : {'lower', 'upper'}, optional
        Multi-panel label case: 5A ``'lower'`` (default ``a, b, c``) or 5B ``'upper'`` (``A, B, C``).
    polarity : {'positive_up', 'negative_up'}, optional
        Default ERP y-axis polarity: 6B ``'positive_up'`` (default) or 6A ``'negative_up'``.
    cmap : str, optional
        Default diverging/heatmap colormap override (e.g. ``'RdBu_r'``, ``'coolwarm'``, ``'PuOr_r'``).
    accessible : bool, optional
        Enable accessibility mode (hatch overlays on microstate bars and redundant curve encoding).
    topomap_sensors : bool or str, optional
        Opt-in topomap sensor marker display (``False`` by default, ``True`` for dots, or a Matplotlib marker string).
    style_mode : {'house', 'fidelity'}, optional
        Style application mode: ``'house'`` (default) or ``'fidelity'`` (local style box overrides).
    facecolor, axes_facecolor, text_color : str, optional
        Local style box color token overrides.
    linewidth : float, optional
        Local style box data line width override.
    grid : bool, optional
        Local style box grid visibility override.
    spines : sequence or mapping, optional
        Local style box visible spine specification.
    ppt_theme : {'light', 'dark'}, optional
        PPT slide theme override.
    ppt_transparent : bool, optional
        Whether PPT canvas exports with transparent background.
    theme : str, optional
        Colour theme from ``brainplot.COLOR_THEMES`` (``'house'`` by default): condition palette, signed map and
        magnitude map switched together. ``palette`` and ``cmap`` still override its parts.
    """
    palette = _theme_palette(theme, palette)
    if legacy_kwargs:
        style_mode = resolve_style_mode_arg("set_style", style_mode, legacy_kwargs)
    if theme is not None:
        _current_theme.set(theme)
    overrides = _collect_local_overrides(
        facecolor=facecolor,
        axes_facecolor=axes_facecolor,
        text_color=text_color,
        linewidth=linewidth,
        grid=grid,
        spines=spines,
    )
    resolved = resolve_style(
        "brain-paper" if style is None else style,
        palette,
        tone=tone,
        visual_tone=visual_tone,
        panel_label_case=panel_label_case,
        polarity=polarity,
        cmap=cmap,
        accessible=accessible,
        topomap_sensors=topomap_sensors,
        style_mode=style_mode,
        facecolor=facecolor,
        axes_facecolor=axes_facecolor,
        text_color=text_color,
        linewidth=linewidth,
        grid=grid,
        spines=spines,
        font_size=font_size,
        parts=parts,
        ppt_theme=ppt_theme,
        ppt_transparent=ppt_transparent,
    )
    _current.set(resolved)
    _current_palette_name.set(_normalize_palette_state(palette))
    _current_overrides.set(MappingProxyType(overrides) if overrides else _EMPTY_OVERRIDES)


_COLOR_OVERRIDE_KEYS: tuple[str, ...] = ("facecolor", "axes_facecolor", "text_color")


@contextmanager
def _scoped_style_context(
    base_arg: str | Style | None,
    *,
    clear_ppt: bool = False,
    strip_color_overrides: bool = False,
    apply_rc: bool = False,
    include_prop_cycle: bool = False,
    **style_kwargs: Any,
):
    explicit_ov = _collect_local_overrides(
        facecolor=style_kwargs.get("facecolor"),
        axes_facecolor=style_kwargs.get("axes_facecolor"),
        text_color=style_kwargs.get("text_color"),
        linewidth=style_kwargs.get("linewidth"),
        grid=style_kwargs.get("grid"),
        spines=style_kwargs.get("spines"),
    )
    palette = style_kwargs.get("palette")
    active = resolve_style(base_arg, **style_kwargs)
    if clear_ppt and (active.ppt_theme is not None or active.ppt_transparent):
        active = replace(active, ppt_theme=None, ppt_transparent=False)

    token = _current.set(active)
    next_pal = (
        _normalize_palette_state(palette)
        if palette is not None
        else (None if base_arg is not None else _current_palette_name.get())
    )
    pal_token = _current_palette_name.set(next_pal)
    if base_arg is not None:
        next_ov = explicit_ov
    elif strip_color_overrides:
        inherited_ov = {k: v for k, v in _current_overrides.get().items() if k not in _COLOR_OVERRIDE_KEYS}
        next_ov = {**inherited_ov, **explicit_ov}
    else:
        next_ov = {**_current_overrides.get(), **explicit_ov}
    ov_token = _current_overrides.set(MappingProxyType(next_ov) if next_ov else _EMPTY_OVERRIDES)

    try:
        if apply_rc:
            import matplotlib as mpl

            from ._house import register_bundled_fonts

            register_bundled_fonts()
            rc = _build_context_rc(active, include_house_base=(active.mode != "fidelity"))
            if include_prop_cycle:
                from cycler import cycler

                rc["axes.prop_cycle"] = cycler(color=list(active.colors))
            with mpl.rc_context(rc):
                yield active
        else:
            yield active
    finally:
        _current.reset(token)
        _current_palette_name.reset(pal_token)
        _current_overrides.reset(ov_token)


@contextmanager
def theme(
    style: str | Style | None = None,
    *,
    palette: str | tuple[str, ...] | list[str] | None = None,
    tone: str | None = None,
    visual_tone: str | None = None,
    panel_label_case: str | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    accessible: bool | None = None,
    topomap_sensors: bool | str | None = None,
    style_mode: str | None = None,
    facecolor: str | None = None,
    axes_facecolor: str | None = None,
    text_color: str | None = None,
    linewidth: float | None = None,
    grid: bool | None = None,
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None = None,
    font_size: float | None = None,
    parts: Mapping[str, Any] | None = None,
    ppt_theme: str | None = None,
    ppt_transparent: bool | None = None,
    theme: str | None = None,
    **legacy_kwargs: Any,
):
    """Temporarily override the brainplot style in a thread-safe ``ContextVar`` scope.

    Never mutates global ``matplotlib.rcParams`` and cleanly restores the active
    style preset, palette name, and local token overrides on exit.
    """
    if legacy_kwargs:
        style_mode = resolve_style_mode_arg("theme", style_mode, legacy_kwargs)
    style_kwargs = {k: v for k, v in locals().items() if k not in ("style", "theme", "legacy_kwargs")}
    if theme is None:
        with _scoped_style_context(style, strip_color_overrides=(ppt_theme is not None), **style_kwargs) as active:
            yield active
        return
    style_kwargs["palette"] = _theme_palette(theme, palette)
    token = _current_theme.set(theme)
    try:
        with _scoped_style_context(style, strip_color_overrides=(ppt_theme is not None), **style_kwargs) as active:
            yield active
    finally:
        _current_theme.reset(token)
        register_theme_cmaps(_current_theme.get())


@contextmanager
def house_context(
    style: str | Style | None = None,
    *,
    palette: str | tuple[str, ...] | list[str] | None = None,
    tone: str | None = None,
    visual_tone: str | None = None,
    panel_label_case: str | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    accessible: bool | None = None,
    topomap_sensors: bool | str | None = None,
    style_mode: str | None = None,
    facecolor: str | None = None,
    axes_facecolor: str | None = None,
    text_color: str | None = None,
    linewidth: float | None = None,
    grid: bool | None = None,
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None = None,
    font_size: float | None = None,
    parts: Mapping[str, Any] | None = None,
    **legacy_kwargs: Any,
):
    """Temporarily configure Matplotlib rcParams and brainplot style in a scoped ``rc_context``.

    Uses ``ContextVar`` + ``matplotlib.rc_context(...)`` so global ``mpl.rcParams``
    is never permanently mutated, and switching from dark PPT mode back to
    house style is 100% reversible.
    """
    if legacy_kwargs:
        style_mode = resolve_style_mode_arg("house_context", style_mode, legacy_kwargs)
    style_kwargs = {k: v for k, v in locals().items() if k not in ("style", "legacy_kwargs")}
    # If entering house_context() while a dark PPT theme is active and no explicit
    # style was passed, re-resolve cleanly from the preset's non-PPT house tokens.
    cur = _current.get()
    base_arg: str | Style | None = cur.name if (style is None and cur.ppt_theme is not None) else style
    with _scoped_style_context(base_arg, clear_ppt=True, apply_rc=True, **style_kwargs) as active:
        yield active


@contextmanager
def ppt_context(
    *,
    dark: bool | None = None,
    dark_slide: bool | None = None,
    transparent: bool = False,
    style: str | Style | None = None,
    palette: str | tuple[str, ...] | list[str] | None = None,
    tone: str | None = None,
    visual_tone: str | None = None,
    panel_label_case: str | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    accessible: bool | None = None,
    topomap_sensors: bool | str | None = None,
    style_mode: str | None = None,
    facecolor: str | None = None,
    axes_facecolor: str | None = None,
    text_color: str | None = None,
    linewidth: float | None = None,
    grid: bool | None = None,
    spines: tuple[str, ...] | list[str] | dict[str, bool] | None = None,
    font_size: float | None = None,
    parts: Mapping[str, Any] | None = None,
    **legacy_kwargs: Any,
):
    """Scoped, thread-safe PPT slide context (light or dark) using ``ContextVar`` + ``rc_context``.

    Ensures coherent figure/axes backgrounds, high-contrast spine/tick/label/legend
    colors on dark slides, editable SVG text (``svg.fonttype = 'none'``), and
    100% reversibility when switching between ``dark=True``, ``dark=False``, and
    :func:`house_context`.
    """
    if legacy_kwargs:
        style_mode = resolve_style_mode_arg("ppt_context", style_mode, legacy_kwargs)
    style_kwargs = {
        k: v for k, v in locals().items() if k not in ("dark", "dark_slide", "transparent", "style", "legacy_kwargs")
    }
    if dark is not None and dark_slide is not None and bool(dark) != bool(dark_slide):
        raise ValueError("Conflicting values for dark and dark_slide")
    is_dark = bool(dark) if dark is not None else bool(dark_slide)
    slide_theme = "dark" if is_dark else "light"

    # Re-resolve from base preset when switching between dark and light so dark tokens never linger.
    cur = _current.get()
    base_arg: str | Style | None = (
        cur.name if (style is None and cur.ppt_theme is not None and cur.ppt_theme != slide_theme) else style
    )
    with _scoped_style_context(
        base_arg,
        ppt_theme=slide_theme,
        ppt_transparent=bool(transparent),
        strip_color_overrides=True,
        apply_rc=True,
        include_prop_cycle=True,
        **style_kwargs,
    ) as active:
        yield active


@contextmanager
def svg_editable_context():
    """Scoped ``rc_context`` ensuring editable SVG/PDF/PS text without mutating global ``rcParams``."""
    import matplotlib as mpl

    with mpl.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42}):
        yield


# ---------------------------------------------------------------------------
# Consolidated publication preset, palette audit, and identity registry API
# ---------------------------------------------------------------------------


def get_preset(name: str = "brain-paper") -> dict:
    canonical = resolve_preset_name(name)
    if canonical not in PRESETS:
        raise ValueError(f"Unknown preset {name!r}; expected one of {sorted(PRESETS)}")
    return dict(PRESETS[canonical])


def rc_params(preset_name: str = "brain-paper") -> dict:
    from ._house import register_bundled_fonts

    register_bundled_fonts()
    canonical = resolve_preset_name(preset_name)
    if canonical in TOKEN_PRESETS:
        return TOKEN_PRESETS[canonical].to_rc_params()
    p = get_preset(canonical)
    out = {
        "font.family": "sans-serif",
        "font.sans-serif": p.get("font_sans_serif", list(FONT_ORDER)),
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


def _linear_to_srgb(lin):
    import numpy as np

    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * (lin ** (1.0 / 2.4)) - 0.055)


def relative_luminance(color: str) -> float:
    """Return WCAG 2.x relative luminance in [0, 1]."""
    import numpy as np

    from ._color import linear_rgb

    return float(np.array([0.2126, 0.7152, 0.0722]) @ linear_rgb(color))


def to_grayscale_hex(color: str) -> str:
    """Convert an opaque colour to its perceptually equivalent sRGB grayscale hex."""
    import matplotlib.colors as mcolors
    import numpy as np

    lum = relative_luminance(color)
    gray = float(_linear_to_srgb(np.array([lum]))[0])
    return mcolors.to_hex((gray, gray, gray))


def _cvd_matrices() -> dict[str, Any]:
    import numpy as np

    # Vienot (1999) / Brettel linear-sRGB dichromacy simulation matrices.
    return {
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
    import matplotlib.colors as mcolors

    from ._color import linear_rgb

    matrices = _cvd_matrices()
    key = str(deficiency).lower()
    if key not in matrices:
        raise ValueError(f"Unknown CVD deficiency {deficiency!r}; expected one of {sorted(matrices)}")
    sim_lin = matrices[key] @ linear_rgb(color)
    return mcolors.to_hex(tuple(_linear_to_srgb(sim_lin)))


def _rgb_to_lab(color: str):
    """Convert an sRGB colour to CIE L*a*b* (D65 illuminant)."""
    import numpy as np

    from ._color import linear_rgb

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
    import numpy as np

    return float(np.linalg.norm(_rgb_to_lab(color_a) - _rgb_to_lab(color_b)))


def contrast_ratio(a: str, b: str) -> float:
    """Return WCAG relative-lightness contrast for two opaque colours."""
    x, y = sorted((relative_luminance(a), relative_luminance(b)))
    return (y + 0.05) / (x + 0.05)


def readable_ink(background: str) -> str:
    """Choose the more legible ink for a filled label or annotation."""
    return max(("black", "white"), key=lambda fg: contrast_ratio(fg, background))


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
    import matplotlib.colors as mcolors

    if isinstance(palette, str):
        if palette not in PALETTES:
            raise ValueError(f"Unknown palette {palette!r}; expected one of {sorted(PALETTES)}")
        palette_name = palette
        colors = list(PALETTES[palette])
    else:
        palette_name = "custom"
        colors = [mcolors.to_hex(c) for c in palette]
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


def panel_label(index: int, preset_name: str | None = None, *, case: str | None = None) -> str:
    """Return spreadsheet-style panel labels, honoring active style context or explicit preset."""
    if case is not None:
        return format_panel_label(index, case=case)
    if preset_name is not None:
        return format_panel_label(index, case=get_preset(preset_name)["panel_label_case"])
    return format_panel_label(index)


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
        if isinstance(self.palette_name, (list, tuple)):
            pal = list(self.palette_name) or PALETTES["lancet"]
        else:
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
        self, group: str, vmin: float, vmax: float, cmap: str = "brainplot_diverging", symmetric: bool = True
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


__all__ = [
    "CanvasTokens",
    "ColorRoleTokens",
    "DARK_SLIDE_AXES_BG",
    "DARK_SLIDE_BG",
    "DARK_SLIDE_GUIDE",
    "DARK_SLIDE_INK",
    "DARK_SLIDE_MUTED",
    "DARK_SLIDE_SPINE",
    "DARK_SLIDE_WINDOW",
    "DARK_SLIDE_ZERO_H",
    "DARK_SLIDE_ZERO_V",
    "DesignTokens",
    "FONT_ORDER",
    "HOUSE_STYLE",
    "IdentityRegistry",
    "LANCET",
    "LineStyle",
    "MM",
    "MS_LANCET",
    "MULTI_CONDITION_DASHES",
    "PALETTES",
    "PRESETS",
    "SELECTABLE_STYLE_PRESETS",
    "SERIES_DASHES",
    "SERIES_MARKERS",
    "STYLE_ALIASES",
    "SpacingTokens",
    "StrokeTokens",
    "Style",
    "TypographyTokens",
    "VISUAL_TONES",
    "active_style_context",
    "audit_palette",
    "contrast_ratio",
    "format_panel_label",
    "get_preset",
    "get_tokens",
    "house_context",
    "is_cvd_safe",
    "panel_label",
    "perceptual_distance",
    "ppt_context",
    "quiet_grid",
    "rc_params",
    "readable_ink",
    "relative_luminance",
    "resolve_active_style",
    "resolve_journal_width_mm",
    "resolve_preset_name",
    "resolve_style",
    "set_style",
    "simulate_cvd",
    "style_rc_overrides",
    "svg_editable_context",
    "theme",
    "to_grayscale_hex",
]
