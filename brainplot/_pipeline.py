"""Shared ergonomic rendering pipeline for all 8 brainplot domain namespaces.

Handles:
1. Context-local style overrides (``style``, ``palette``, ``tone``, ``mode``, etc.)
   using ``ContextVar`` + ``matplotlib.rc_context`` so global ``rcParams`` is strictly
   restored even on exception.
2. Post-plot ergonomic options (``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``,
   ``caption``, ``save``).
3. Unified ``ax=`` / ``subfig=`` / ``cax=`` preparation and root Figure resolution.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from contextlib import contextmanager
from typing import Any

from ._display import Display, _resolve_root_figure
from ._parts import call_figure, call_scope, check_call, notes, take_flat
from ._restyle import restyle
from ._style import (
    Style,
    _build_context_rc,
    resolve_style,
    theme,
)

__all__ = [
    "POST_PLOT_KEYS",
    "STYLE_OVERRIDE_KEYS",
    "apply_post_plot_options",
    "collect_post_plot_options",
    "draw_combined",
    "extract_style_overrides",
    "prepare_axes_and_cax",
    "root_figure",
    "scoped_style",
    "stamp_figure_style_metadata",
]

STYLE_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "style",
        "palette",
        "tone",
        "visual_tone",
        "panel_label_case",
        "polarity",
        "cmap",
        "accessible",
        "topomap_sensors",
        "mode",
        "facecolor",
        "axes_facecolor",
        "text_color",
        "linewidth",
        "grid",
        "spines",
        "ppt_theme",
        "ppt_transparent",
        "font_size",
        "parts",
        "size_mm",
    }
)

POST_PLOT_KEYS: tuple[str, ...] = (
    "title",
    "xlabel",
    "ylabel",
    "xlim",
    "ylim",
    "caption",
    "save",
)


def root_figure(obj: Any) -> Any:
    """Resolve the root ``matplotlib.figure.Figure`` for any Axes, SubFigure, or Figure."""
    return _resolve_root_figure(obj)


def extract_style_overrides(
    kwargs: dict[str, Any],
    *,
    keep: frozenset[str] = frozenset(),
    figure: str | None = None,
    takes: Iterable[str] = (),
    variant: str | None = None,
) -> dict[str, Any]:
    """Pop recognized style-override keys from *kwargs* (except those in *keep*).

    *variant* names the entry of the parts table when one figure has several.
    With *figure*, its flat part arguments (``line_width=2``) are read as well, and whatever is neither one of them nor
    in *takes* is refused.
    """
    overrides: dict[str, Any] = {}
    if figure is not None:
        overrides["parts"] = take_flat(
            kwargs, figure, {*takes, *STYLE_OVERRIDE_KEYS, "subfig", "cax", "compose"} if takes else ()
        )
        overrides["figure"] = variant or figure
    for key in STYLE_OVERRIDE_KEYS:
        if key in keep:
            continue
        if key in kwargs:
            val = kwargs.pop(key)
            if val is not None:
                overrides[key] = val
    return overrides


@contextmanager
def scoped_style(style_overrides: dict[str, Any] | None = None):
    """Apply style overrides in a strictly scoped ``ContextVar`` + ``matplotlib.rc_context``.

    Always restores both the ``ContextVar`` style stack and global ``matplotlib.rcParams``
    even if an exception is raised inside the block.
    """
    import matplotlib as mpl

    overrides = {k: v for k, v in (style_overrides or {}).items() if v is not None}
    call = {k: overrides.pop(k, None) for k in ("parts", "size_mm", "figure")}
    with call_scope(call.pop("parts"), overrides, **call):
        if overrides:
            with theme(**overrides) as active:
                rc = _build_context_rc(active, include_house_base=(active.mode != "fidelity"))
                with mpl.rc_context(rc):
                    yield active
        else:
            active = resolve_style()
            rc = _build_context_rc(active, include_house_base=(active.mode != "fidelity"))
            with mpl.rc_context(rc):
                yield active


def stamp_figure_style_metadata(fig: Any, active: Style | None = None) -> None:
    """Stamp active QA mode and dark-slide metadata onto *fig* without clobbering explicit flags."""
    if fig is None:
        return
    st = active if active is not None else resolve_style()
    if st.mode != "house" and getattr(fig, "_brainplot_qa_mode", None) is None:
        fig._brainplot_qa_mode = st.mode
    if st.ppt_theme == "dark":
        fig._brainplot_ppt_dark_slide = True
        if st.ppt_transparent:
            fig.patch.set_facecolor("none")
            fig.patch.set_alpha(0.0)
        elif hasattr(fig, "patch"):
            fig.patch.set_facecolor(st.facecolor)


def collect_post_plot_options(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Pop common post-plot ergonomic options from *kwargs*."""
    opts: dict[str, Any] = {}
    for key in POST_PLOT_KEYS:
        if key in kwargs:
            val = kwargs.pop(key)
            if val is not None:
                opts[key] = val
    return opts


def apply_post_plot_options(
    disp: Display,
    opts: dict[str, Any] | None,
    *,
    active: Style | None = None,
) -> Display:
    """Apply ``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``, ``caption``, and ``save`` to *disp*."""
    st = active if active is not None else resolve_style()
    stamp_figure_style_metadata(disp.fig, st)
    if st.mode != "house" and "mode" not in disp.meta:
        disp.meta["mode"] = st.mode
    restyle(call_figure(), st)
    check_call()  # before anything is saved
    if disp.caption() is None and notes():
        disp.caption(" ".join(notes()))
    from ._render._axes import key_height_pt, settle_keys

    opts, target_ax = opts or {}, disp.ax
    if "xlim" in opts:
        lo, hi = opts["xlim"]
        target_ax.set_xlim(lo, hi)
        unit = target_ax.get_xlabel()
        if unit in ("Time (ms)", "Time (s)") and lo < hi:  # the ticks were chosen for the samples, not for these limits
            from ._house import x_ticks
            from ._render._axes import set_tick_fonts

            ms = unit == "Time (ms)"
            at, names, _ = x_ticks(target_ax, target_ax.figure, lo, hi, zero=True, scale=1000, ms_labels=ms)
            target_ax.set_xticks(at, names)
            set_tick_fonts(target_ax)
    if "ylim" in opts:
        lo, hi = opts["ylim"]
        if target_ax.yaxis_inverted() and lo < hi:  # limits do not turn an axis that points down
            lo, hi = hi, lo
        target_ax.set_ylim(lo, hi)
    settle_keys(grow=0.0 if "ylim" in opts else 0.3)
    if "title" in opts:
        key = key_height_pt(target_ax)
        target_ax.set_title(str(opts["title"]), pad=key + 4 if key else None)
    if "xlabel" in opts:
        target_ax.set_xlabel(str(opts["xlabel"]))
    if "ylabel" in opts:
        target_ax.set_ylabel(str(opts["ylabel"]))
    if "caption" in opts:
        disp.caption(str(opts["caption"]))
    if "save" in opts:
        save_target = opts["save"]
        if isinstance(save_target, dict):
            disp.save(**save_target)
        elif save_target:
            disp.save(save_target)
    return disp


def draw_combined(figure: str, draw: Callable[..., Display], *data: Any, **kwargs: Any) -> Display:
    """Draw a combined figure put together from single ones; its part arguments reach every panel that has the part."""
    from ._signature import takes

    known = takes(figure)
    post_opts = collect_post_plot_options(kwargs)
    own = STYLE_OVERRIDE_KEYS & set(known) - {"style"}  # means something else there, as grid= of the conditions
    style_ov = extract_style_overrides(kwargs, keep=own, figure=figure, takes=known)
    with scoped_style(style_ov) as active:
        return apply_post_plot_options(draw(*data, **kwargs), post_opts, active=active)


def prepare_axes_and_cax(
    kwargs: dict[str, Any],
    *,
    with_cax: bool = False,
) -> tuple[Any | None, bool]:
    """Normalize ``ax=``, ``subfig=``, and ``cax=`` in *kwargs*.

    Returns
    -------
    tuple[Axes | None, bool]
        ``(external_cax, own_fig)`` where ``external_cax`` is a colorbar Axes that lives
        in a sibling SubFigure of the same root Figure (popped from *kwargs* so low-level
        renderers don't reject it), and ``own_fig`` is True when neither ``ax``, ``subfig``,
        nor ``cax`` was provided by the caller.
    """
    subfig = kwargs.pop("subfig", None)
    own_fig = subfig is None and kwargs.get("ax") is None and kwargs.get("cax") is None

    if subfig is not None:
        from matplotlib.figure import SubFigure

        if kwargs.get("ax") is not None:
            raise ValueError("Cannot specify both 'ax' and 'subfig'.")
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        if with_cax and kwargs.get("cax") is None:
            ax_sub, cax_sub = subfig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 0.055]})
            kwargs["ax"] = ax_sub
            kwargs["cax"] = cax_sub
        else:
            kwargs["ax"] = subfig.add_subplot(111)

    external_cax = None
    if kwargs.get("ax") is not None and kwargs.get("cax") is not None:
        from matplotlib.axes import Axes

        cand_ax = kwargs["ax"]
        cand_cax = kwargs["cax"]
        if not isinstance(cand_cax, Axes) or cand_cax is cand_ax:
            raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")
        if cand_cax.figure is not cand_ax.figure:
            if root_figure(cand_cax) is not root_figure(cand_ax):
                raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")
            external_cax = kwargs.pop("cax")

    return external_cax, own_fig
