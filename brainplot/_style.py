"""Context-local style selection. Never writes to matplotlib.rcParams."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace

from ._tokens import (
    LANCET,
    PALETTE_DEFINITIONS,
    SELECTABLE_STYLE_PRESETS,
    STYLE_ALIASES,
    TOKEN_PRESETS,
    VISUAL_TONES,
    resolve_preset_name,
)

HOUSE_STYLE = TOKEN_PRESETS["brain-paper"].to_rc_params()

_LANCET = tuple(LANCET)
_CONTRAST = PALETTE_DEFINITIONS["contrast"]
_PALETTES = dict(PALETTE_DEFINITIONS)


@dataclass(frozen=True)
class Style:
    """Immutable rendering parameters used by the in-memory API."""

    name: str
    colors: tuple
    linewidth: float
    font_size: float
    ink: str
    grid: bool
    redundant: bool = False
    spine: str = "#3F4D5C"
    muted: str = "#3F4D5C"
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
    cmap: str = "RdBu_r"
    tfr_zero_color: str = "#8C99A6"
    tfr_zero_lw: float = 0.6
    accessible: bool = False
    topomap_sensors: bool | str = False


def _style_from_tokens(name: str, tok) -> Style:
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
_current = ContextVar("brainplot_style", default=_PRESETS["brain-paper"])
_current_palette_name: ContextVar[str | None] = ContextVar("brainplot_palette_name", default=None)


def active_style_context() -> dict[str, str | bool | None]:
    """Return serializable active style and overrides for subprocess worker propagation."""
    st = _current.get()
    return {
        "style": st.name,
        "palette": _current_palette_name.get(),
        "tone": st.tone,
        "panel_label_case": st.panel_label_case,
        "polarity": st.polarity,
        "cmap": st.cmap,
        "accessible": st.accessible,
        "topomap_sensors": st.topomap_sensors,
    }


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
) -> Style:
    out = base
    if palette is not None:
        from matplotlib.colors import is_color_like

        if isinstance(palette, str):
            try:
                colors = _PALETTES[palette]
            except KeyError as exc:
                raise ValueError(f"unknown brainplot palette: {palette!r}") from exc
        else:
            colors = tuple(palette)
            if not colors or not all(is_color_like(color) for color in colors):
                raise ValueError("palette must be a known name or a non-empty sequence of matplotlib colors")
        out = replace(out, colors=colors)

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
) -> Style:
    """Resolve a style preset or ``Style`` object with optional overrides."""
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
) -> Style:
    """Resolve a preset name while preserving active ``set_style()`` overrides unless explicitly overridden.

    When ``style`` is ``'legacy'``, legacy styling is kept intact unless explicit call-site
    overrides are passed.
    """
    current = _current.get()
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

        if canonical != "legacy":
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
                inh_acc = (
                    current.accessible if (accessible is None and current.accessible != cur_base.accessible) else None
                )
                inh_topomap_sensors = (
                    current.topomap_sensors
                    if (topomap_sensors is None and current.topomap_sensors != cur_base.topomap_sensors)
                    else None
                )
                base = _apply_overrides(
                    base,
                    palette=inh_palette,
                    tone=inh_tone,
                    panel_label_case=inh_case,
                    polarity=inh_pol,
                    cmap=inh_cmap,
                    accessible=inh_acc,
                    topomap_sensors=inh_topomap_sensors,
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
    )


def style_rc_overrides(style: Style) -> dict[str, object]:
    """Return tone-aware Matplotlib rcParams overrides for use inside ``plt.rc_context``."""
    return {
        "figure.facecolor": style.facecolor,
        "axes.facecolor": style.facecolor,
        "savefig.facecolor": style.facecolor,
        "text.color": style.ink,
        "axes.labelcolor": style.ink,
        "axes.titlecolor": style.ink,
        "axes.edgecolor": style.spine,
        "xtick.color": style.muted,
        "ytick.color": style.muted,
        "grid.color": style.guide,
    }


def format_panel_label(index: int, *, style: str | Style | None = None, case: str | None = None) -> str:
    """Return spreadsheet-style panel label ('a', 'b', ... or 'A', 'B', ...) honoring active style."""
    from numbers import Integral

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
    """
    _current.set(
        resolve_style(
            "brain-paper" if style is None else style,
            palette,
            tone=tone,
            visual_tone=visual_tone,
            panel_label_case=panel_label_case,
            polarity=polarity,
            cmap=cmap,
            accessible=accessible,
            topomap_sensors=topomap_sensors,
        )
    )
    _current_palette_name.set(palette if isinstance(palette, str) else None)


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
):
    """Temporarily override the brainplot style for in-memory primitives and declarative spec calls.

    Never mutates global ``matplotlib.rcParams`` and cleanly restores both the active
    style preset and palette name on exit.
    """
    active = resolve_style(
        style,
        palette,
        tone=tone,
        visual_tone=visual_tone,
        panel_label_case=panel_label_case,
        polarity=polarity,
        cmap=cmap,
        accessible=accessible,
        topomap_sensors=topomap_sensors,
    )
    token = _current.set(active)
    next_pal = palette if isinstance(palette, str) else (None if style is not None else _current_palette_name.get())
    pal_token = _current_palette_name.set(next_pal)
    try:
        yield active
    finally:
        _current.reset(token)
        _current_palette_name.reset(pal_token)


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
):
    """Temporarily configure Matplotlib rcParams and brainplot style for user text (suptitle, set_title, legends).

    Restores ``matplotlib.rcParams``, active style, and active palette name cleanly on exit.
    """
    import matplotlib as mpl

    active = resolve_style(
        style,
        palette,
        tone=tone,
        visual_tone=visual_tone,
        panel_label_case=panel_label_case,
        polarity=polarity,
        cmap=cmap,
        accessible=accessible,
        topomap_sensors=topomap_sensors,
    )
    token = _current.set(active)
    next_pal = palette if isinstance(palette, str) else (None if style is not None else _current_palette_name.get())
    pal_token = _current_palette_name.set(next_pal)
    old_rc = mpl.rcParams.copy()
    try:
        mpl.rcParams.update(HOUSE_STYLE)
        mpl.rcParams["figure.facecolor"] = active.facecolor
        mpl.rcParams["axes.facecolor"] = active.facecolor
        mpl.rcParams["savefig.facecolor"] = active.facecolor
        mpl.rcParams["font.size"] = active.font_size
        mpl.rcParams["axes.titlesize"] = active.title_size
        mpl.rcParams["axes.labelsize"] = active.font_size
        mpl.rcParams["xtick.labelsize"] = active.tick_size
        mpl.rcParams["ytick.labelsize"] = active.tick_size
        mpl.rcParams["legend.fontsize"] = active.legend_size
        mpl.rcParams["axes.linewidth"] = active.axes_linewidth
        mpl.rcParams["xtick.major.width"] = active.axes_linewidth
        mpl.rcParams["ytick.major.width"] = active.axes_linewidth
        mpl.rcParams["xtick.major.size"] = active.tick_length
        mpl.rcParams["ytick.major.size"] = active.tick_length
        mpl.rcParams["lines.linewidth"] = active.linewidth
        mpl.rcParams["lines.solid_capstyle"] = "round"
        mpl.rcParams["axes.edgecolor"] = active.spine
        mpl.rcParams["xtick.color"] = active.muted
        mpl.rcParams["ytick.color"] = active.muted
        mpl.rcParams["text.color"] = active.ink
        mpl.rcParams["axes.labelcolor"] = active.ink
        mpl.rcParams["axes.titlecolor"] = active.ink
        mpl.rcParams["axes.grid"] = active.grid
        mpl.rcParams["grid.color"] = active.guide
        mpl.rcParams["grid.linewidth"] = active.grid_linewidth
        yield active
    finally:
        mpl.rcParams.clear()
        mpl.rcParams.update(old_rc)
        _current.reset(token)
        _current_palette_name.reset(pal_token)


__all__ = [
    "SELECTABLE_STYLE_PRESETS",
    "STYLE_ALIASES",
    "Style",
    "VISUAL_TONES",
    "active_style_context",
    "format_panel_label",
    "house_context",
    "resolve_active_style",
    "resolve_style",
    "set_style",
    "style_rc_overrides",
    "theme",
]
