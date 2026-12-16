"""Context-local style selection. Never writes to matplotlib.rcParams."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from ._house import LANCET, STYLE as HOUSE_STYLE
from ._tokens import PALETTE_DEFINITIONS, TOKEN_PRESETS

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


_PRESETS = {
    name: Style(
        name=name,
        colors=PALETTE_DEFINITIONS.get(tok.colors.palette, _LANCET),
        linewidth=tok.strokes.line_linewidth,
        font_size=tok.typography.font_size,
        ink=tok.colors.ink or "black",
        grid=False,
        redundant=tok.colors.redundant_series,
    )
    for name, tok in TOKEN_PRESETS.items()
}
_current = ContextVar("brainplot_style", default=_PRESETS["brain-paper"])
_current_palette_name: ContextVar[str | None] = ContextVar("brainplot_palette_name", default=None)


def active_style_context() -> dict[str, str | None]:
    """Return serializable active style and palette override for subprocess worker propagation."""
    st = _current.get()
    return {
        "style": st.name,
        "palette": _current_palette_name.get(),
    }


def resolve_style(style: str | Style | None = None, palette: str | tuple[str, ...] | list[str] | None = None) -> Style:
    """Resolve a style preset or ``Style`` object with an optional palette override."""
    if style is None:
        base = _current.get()
    elif isinstance(style, Style):
        base = style
    else:
        try:
            base = _PRESETS[style]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"unknown brainplot style: {style!r}; choose from {', '.join(_PRESETS)}") from exc
    if palette is None:
        return base
    from dataclasses import replace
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
    return replace(base, colors=colors)


def set_style(style: str | Style | None = None, *, palette: str | tuple[str, ...] | list[str] | None = None) -> None:
    """Set the default brainplot style for both in-memory primitives and declarative spec functions.

    Parameters
    ----------
    style : str, Style, or None
        A brainplot preset. None resets to brain-paper.
    palette : str or sequence of colors, optional
        Override the preset's categorical palette, e.g. 'lancet' or 'contrast'.

    Returns
    -------
    None
        Global Matplotlib rcParams are unaffected; declarative spec calls forward the
        active style as their default unless overridden in the spec itself.
    """
    _current.set(resolve_style("brain-paper" if style is None else style, palette))
    _current_palette_name.set(palette if isinstance(palette, str) else None)


@contextmanager
def theme(style: str | Style | None = None, *, palette: str | tuple[str, ...] | list[str] | None = None):
    """Temporarily override the brainplot style for in-memory primitives and declarative spec calls.

    Never mutates global ``matplotlib.rcParams`` and cleanly restores both the active
    style preset and palette name on exit.

    Parameters
    ----------
    style : str, Style, or None
        Preset name; None retains the current preset.
    palette : str or sequence of colors, optional
        Categorical color override.

    Yields
    ------
    Style
        The active style. Nested themes restore the previous style and palette on exit.
    """
    active = resolve_style(style, palette)
    token = _current.set(active)
    next_pal = palette if isinstance(palette, str) else (None if style is not None else _current_palette_name.get())
    pal_token = _current_palette_name.set(next_pal)
    try:
        yield active
    finally:
        _current.reset(token)
        _current_palette_name.reset(pal_token)


@contextmanager
def house_context(style: str | Style | None = None, *, palette: str | tuple[str, ...] | list[str] | None = None):
    """Temporarily configure Matplotlib rcParams and brainplot style for user text (suptitle, set_title, legends).

    Restores ``matplotlib.rcParams``, active style, and active palette name cleanly on exit.

    Parameters
    ----------
    style : str, Style, or None
        Preset name; None retains the current preset.
    palette : str or sequence of colors, optional
        Categorical color override.

    Yields
    ------
    Style
        The active style inside the context.
    """
    import matplotlib as mpl

    active = resolve_style(style, palette)
    token = _current.set(active)
    next_pal = palette if isinstance(palette, str) else (None if style is not None else _current_palette_name.get())
    pal_token = _current_palette_name.set(next_pal)
    old_rc = mpl.rcParams.copy()
    try:
        mpl.rcParams.update(HOUSE_STYLE)
        mpl.rcParams["font.size"] = active.font_size
        mpl.rcParams["axes.titlesize"] = active.font_size
        mpl.rcParams["axes.labelsize"] = active.font_size
        mpl.rcParams["lines.linewidth"] = active.linewidth
        mpl.rcParams["axes.edgecolor"] = active.ink
        mpl.rcParams["xtick.color"] = active.ink
        mpl.rcParams["ytick.color"] = active.ink
        mpl.rcParams["text.color"] = active.ink
        yield active
    finally:
        mpl.rcParams.clear()
        mpl.rcParams.update(old_rc)
        _current.reset(token)
        _current_palette_name.reset(pal_token)
