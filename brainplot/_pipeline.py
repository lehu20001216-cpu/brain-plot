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
        "invert_y",
        "cmap",
        "accessible",
        "topomap_sensors",
        "style_mode",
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
    style_args = tuple(overrides)
    if "invert_y" in overrides:
        inv = overrides.pop("invert_y")
        if not isinstance(inv, bool):
            raise ValueError(f"invert_y must be a boolean (True or False); got {inv!r}.")
        overrides["polarity"] = "negative_up" if inv else "positive_up"
    with call_scope(call.pop("parts"), style_args, **call):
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


def _parse_axis_limits(value: Any, name: str) -> tuple[float, float]:
    """Validate an ``xlim`` / ``ylim`` pair, refusing MNE-style dicts with a clear hint."""
    from collections.abc import Mapping

    if isinstance(value, Mapping):
        sample = next(iter(value.values()), None)
        hint = (
            f" Use {name}=({sample[0]!r}, {sample[1]!r})."
            if isinstance(sample, (list, tuple)) and len(sample) == 2
            else ""
        )
        raise ValueError(f"{name} must be a (min, max) pair of numbers, not a dict (got {value!r}).{hint}")
    try:
        lo_raw, hi_raw = value
        lo, hi = float(lo_raw), float(hi_raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a (min, max) pair of finite numbers; got {value!r}.") from exc
    if not (lo == lo and hi == hi and abs(lo) < float("inf") and abs(hi) < float("inf")):
        raise ValueError(f"{name} must be a (min, max) pair of finite numbers; got {value!r}.")
    return lo, hi


_TIME_XLABELS = ("Time (ms)", "Time (s)", "Test time (ms)", "Test time (s)")


def _is_colorbar_ax(ax: Any) -> bool:
    return hasattr(ax, "_colorbar") or ax.get_label() == "<colorbar>"


def _time_axes_context(disp: Display, target_ax: Any) -> tuple[list[Any], Any, str | None]:
    """Identify the reference time axis and all axes sharing the time axis for ``xlim``."""
    fig = disp.fig
    all_fig_axes = list(getattr(fig, "axes", ())) if fig is not None else []
    data_axes = [a for a in all_fig_axes if not _is_colorbar_ax(a)]
    labeled = [a for a in data_axes if a.get_xlabel() in _TIME_XLABELS]
    if target_ax.get_xlabel() in _TIME_XLABELS:
        ref_ax = target_ax
    elif labeled:
        ref_ax = labeled[0]
    else:
        ref_ax = target_ax
    unit = ref_ax.get_xlabel() if ref_ax.get_xlabel() in _TIME_XLABELS else None

    axes_to_update: list[Any] = [target_ax]
    seen = {id(target_ax)}

    def _add(cand: Any) -> None:
        if id(cand) not in seen and not _is_colorbar_ax(cand):
            seen.add(id(cand))
            axes_to_update.append(cand)

    try:
        for sib in target_ax.get_shared_x_axes().get_siblings(target_ax):
            if sib in data_axes:
                _add(sib)
    except Exception:
        pass

    for a in getattr(target_ax, "_brainplot_same_time", ()):
        _add(a)
    fig_name = call_figure()
    if fig_name in ("erpimage_waveform", "waveform_tfr"):
        for a in data_axes:
            _add(a)
    elif unit is not None and ref_ax is not target_ax and not target_ax.get_xlabel() and len(data_axes) == 2:
        _add(ref_ax)

    return axes_to_update, ref_ax, unit


def _check_xlim_seconds(target_ax: Any, lo: float, hi: float, *, unit: str | None = None) -> None:
    """Reject ``xlim`` values that are clearly in milliseconds (>20x the data time span in seconds)."""
    from ._aliases import current_caller

    label = unit if unit is not None else target_ax.get_xlabel()
    if label not in _TIME_XLABELS:
        return
    cur_lo, cur_hi = sorted(target_ax.get_xlim())
    data_span = abs(cur_hi - cur_lo)
    req_span = abs(hi - lo)
    if data_span > 0 and req_span > 20.0 * data_span:
        caller = current_caller.get() or call_figure()
        prefix = f"bp.{caller}: " if caller and "." in caller else (f"{caller}: " if caller else "")
        raise ValueError(
            f"{prefix}xlim=({lo:g}, {hi:g}) spans {req_span:g} s, more than 20x the data time span ({data_span:g} s). "
            f"xlim is in seconds (even when ticks are shown in ms); use xlim=({lo / 1000:g}, {hi / 1000:g})."
        )


def _remind_points_outside_ylim(disp: Display, ax: Any, lo: float, hi: float) -> None:
    """Warn and note in the caption when ``ylim=`` hides plotted single-value points."""
    import numpy as np

    own = {ax, *ax.get_shared_y_axes().get_siblings(ax)}  # bp.compose has other panels on the same figure
    point_artists = [art for art in disp.parts.get("point", ()) if art.axes in own]
    ys: list[np.ndarray] = []
    for art in point_artists:
        if hasattr(art, "get_offsets"):
            offs = np.asarray(art.get_offsets(), dtype=float)
            if offs.ndim == 2 and offs.shape[1] == 2 and offs.size:
                ys.append(offs[:, 1])
        elif hasattr(art, "get_ydata"):
            yd = np.asarray(art.get_ydata(), dtype=float)
            if yd.size:
                ys.append(yd)
    if not ys:
        return
    vals = np.concatenate(ys)
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return
    outside = int(np.sum((vals < lo) | (vals > hi)))
    if outside:
        from ._parts import remind

        msg = f"{outside} of {int(vals.size)} values lie outside ylim."
        remind(msg)
        disp.caption(" ".join(filter(None, [disp.caption(), msg])))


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
        lo, hi = _parse_axis_limits(opts["xlim"], "xlim")
        axes_to_update, ref_ax, time_unit = _time_axes_context(disp, target_ax)
        _check_xlim_seconds(ref_ax, lo, hi, unit=time_unit)
        for ax_i in axes_to_update:
            ax_i.set_xlim(lo, hi)
            if time_unit in ("Time (ms)", "Time (s)") and lo < hi:
                from ._house import x_ticks
                from ._render._axes import set_tick_fonts

                ms = time_unit == "Time (ms)"
                at, names, _ = x_ticks(ax_i, ax_i.figure, lo, hi, zero=True, scale=1000, ms_labels=ms)
                if ax_i.get_xlabel() in ("Time (ms)", "Time (s)"):
                    ax_i.set_xticks(at, names)
                    set_tick_fonts(ax_i)
                else:
                    ax_i.set_xticks(at)
    if "ylim" in opts:
        lo, hi = _parse_axis_limits(opts["ylim"], "ylim")
        if target_ax.yaxis_inverted() and lo < hi:  # limits do not turn an axis that points down
            lo, hi = hi, lo
        target_ax.set_ylim(lo, hi)
        if call_figure() == "bar" and (min(lo, hi) > 0 or max(lo, hi) < 0):
            from ._parts import remind

            msg = "ylim leaves out 0, so bar lengths no longer compare."
            remind(msg)
            disp.caption(" ".join(filter(None, [disp.caption(), msg])))
        if call_figure() in ("points", "interaction", "raincloud", "bar", "paired"):  # these draw every value
            _remind_points_outside_ylim(disp, target_ax, min(lo, hi), max(lo, hi))
    settle_keys(grow=0.0 if "ylim" in opts else 0.3)
    if "title" in opts:
        key = key_height_pt(target_ax)
        target_ax.set_title(str(opts["title"]), pad=key + 4 if key else None)
        from ._render._axes import house_families

        target_ax.title.set_fontfamily(house_families())
    if "xlabel" in opts:
        target_ax.set_xlabel(str(opts["xlabel"]))
        from ._render._axes import house_families

        target_ax.xaxis.label.set_fontfamily(house_families())
    if "ylabel" in opts:
        target_ax.set_ylabel(str(opts["ylabel"]))
        from ._render._axes import house_families

        target_ax.yaxis.label.set_fontfamily(house_families())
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
