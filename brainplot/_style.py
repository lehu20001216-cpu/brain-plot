"""Context-local style selection. Never writes to matplotlib.rcParams."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from ._house import LANCET, STYLE as HOUSE_STYLE

_LANCET = tuple(LANCET)
_CONTRAST = ("#1C2637", "#0069A6", "#B04613", "#087658", "#8A427A", "#785600", "#45678A")
_PALETTES = {"lancet": _LANCET, "contrast": _CONTRAST,
             "okabe_ito": ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000")}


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
    "brain-paper": Style("brain-paper", _LANCET, HOUSE_STYLE["lines.linewidth"],
                         HOUSE_STYLE["font.size"], "black", False),
    "brain-editorial": Style("brain-editorial", _LANCET, 1.0, 8.0, "#203043", False),
    "brain-accessible": Style("brain-accessible", _CONTRAST, 1.2, 8.0, "#171b21", False, True),
    "brain-talk": Style("brain-talk", _LANCET, 2.2, 11.0, "#171b21", False),
    "brain-slide": Style("brain-slide", _LANCET, 1.4, 9.0, "#171b21", False),
    "nature": Style("nature", _LANCET, 0.95, 7.0, "black", False),
    "cell": Style("cell", _LANCET, 0.95, 7.0, "black", False),
    "legacy": Style("legacy", _LANCET, 0.9, 7.0, "black", False),
}
_current = ContextVar("brainplot_style", default=_PRESETS["brain-paper"])


def resolve_style(style=None, palette=None):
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


def set_style(style=None, *, palette=None):
    """Set the in-memory brainplot default for the current context.

    Parameters
    ----------
    style : str or None
        A brainplot preset. None resets to brain-paper.
    palette : str or sequence of colors, optional
        Override the preset's categorical palette, e.g. 'lancet'.

    Returns
    -------
    None
        Matplotlib defaults and declarative spec output are unaffected.
    """
    _current.set(resolve_style("brain-paper" if style is None else style, palette))


@contextmanager
def theme(style=None, *, palette=None):
    """Temporarily override the in-memory brainplot style.

    Parameters
    ----------
    style : str or None
        Preset name; None retains the current preset.
    palette : str or sequence of colors, optional
        Categorical color override.

    Yields
    ------
    Style
        The active style. Nested themes restore the previous style on exit.
    """
    active = resolve_style(style, palette)
    token = _current.set(active)
    try:
        yield active
    finally:
        _current.reset(token)


@contextmanager
def house_context(style=None, *, palette=None):
    """Temporarily configure Matplotlib rcParams and brainplot style for user text (suptitle, set_title, legends).

    Restores both rcParams and brainplot's active ContextVar on exit.
    """
    import matplotlib as mpl
    active = resolve_style(style, palette)
    token = _current.set(active)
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
