"""EEG microstate domain namespace (``brainplot.microstate`` / ``bp.microstate``).

Single figures: ``templates``, ``gfp`` (state-coloured), ``ribbon``, ``share``, ``coverage``, ``transitions``,
``tanova``. Combined: ``templates_butterfly_ribbon``, ``templates_gfp``,
``tanova_gfp_topomap``::

    import brainplot as bp

    disp = bp.microstate.gfp(evoked)
    disp = bp.microstate.ribbon(state_labels, times=times)
    disp = bp.microstate.coverage(state_labels)
    labels = bp.microstate.segment(data, templates, sfreq=160.0, min_ms=20.0, sensitive=False)
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial, wraps
import inspect
from typing import Any

from ._display import Display
from ._inputs import check_channels
from ._namespace import figure_getattr, validate_kind
from ._parts import size_in
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    draw_combined,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)
from ._slide_helpers import STATE_COLOURS, match_state_colours, segment, state_colour, state_palette  # noqa: F401
from .compute import (
    align_templates,
    backfit_microstates as backfit,
    compare_microstate_approaches as compare_approaches,
    ensure_average_ref,
)

__all__ = [
    "plot",
    "segment",
    "state_colour",
    "align_templates",
    "backfit",
    "compare_approaches",
]

_MICROSTATE_KINDS = (
    "gfp",
    "ribbon",
    "coverage",
    "transitions",
    "share",
    "tanova",
    "templates",
    "templates_butterfly_ribbon",
)


def plot(
    data: Any,
    *,
    kind: str = "gfp",
    ax: Any = None,
    subfig: Any = None,
    style: Any = None,
    compose: bool = False,
    **kwargs: Any,
) -> Display:
    """Plot any microstate figure; ``kind`` is the figure's name.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | np.ndarray | Sequence[str]
        MNE object, multichannel array, or 1-D state label sequence.
    kind : str, default 'gfp'
        ``'gfp'``, ``'ribbon'`` (states over time; ``by='subject'`` for one thin row per subject), ``'share'``
        (percent of subjects per state over time), ``'coverage'`` (percent of time per state), ``'transitions'``,
        ``'tanova'`` (map dissimilarity over time, ``{name: curve}`` with ``times``), ``'templates'`` or
        ``'templates_butterfly_ribbon'``. ``'share'`` and ``by='subject'`` take ``(n_subjects, n_times)`` labels.
    ax, subfig : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the underlying renderer plus post-plot options.

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    kind = validate_kind(kind, _MICROSTATE_KINDS, "microstate", kwargs)
    by = kwargs.pop("by", None)
    if by not in (None, "subject") or (by and kind != "ribbon"):
        raise ValueError(f"by={by!r} is not available for kind={kind!r}; use kind='ribbon' with by='subject'.")

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if style is not None:
        kwargs["style"] = style

    if kind == "erp.butterfly":
        from . import erp

        return erp.plot(data, kind="butterfly", **kwargs)
    if kind == "tanova":
        return _plot_tanova(data, kwargs)

    if kind == "transitions" and "cmap" in kwargs:
        kwargs.setdefault("image_cmap", kwargs.pop("cmap"))
    if kind == "templates_butterfly_ribbon":
        return _draw_templates_butterfly_ribbon(data, **kwargs)
    post_opts = collect_post_plot_options(kwargs)
    figure = "microstate.gfp" if kind == "gfp" else kind
    style_ov = extract_style_overrides(kwargs, figure=figure)

    with scoped_style(style_ov) as active:
        if kind != "templates":
            prepare_axes_and_cax(kwargs, with_cax=False)

        if kind == "share" or by == "subject":
            from ._render import summary

            draw = summary.plot_state_raster if by == "subject" else summary.plot_state_share
            own_fig = kwargs.get("ax") is None
            ax_out = draw(data, **kwargs)
            if own_fig:  # beside templates the coloured frames are the key; alone the panel needs its own
                summary.state_key(ax_out, data, kwargs.get("state_order"), kwargs.get("colors"), active)
            disp = Display(root_figure(ax_out), ax_out, kind="microstate")
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("coverage", "transitions", "ribbon"):
            from ._render.modalities import plot_sequence

            ax_seq = plot_sequence(data, kind="occupancy" if kind == "coverage" else kind, compose=compose, **kwargs)
            nat_size = None
            if compose and kind == "ribbon":
                import numpy as _np
                from ._tokens import LAYOUT_TOKENS

                raw_arr = _np.asarray(data, dtype=object)
                n_rows = raw_arr.shape[0] if raw_arr.ndim == 2 else 1
                nat_size = (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ms_ribbon_h_mm * n_rows)
            disp = Display(root_figure(ax_seq), ax_seq, kind="sequence", natural_size_mm=nat_size)
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind == "gfp":
            import numpy as np

            from ._render.microstate import plot_gfp

            gfp_templates = kwargs.pop("templates", None)
            n_states = kwargs.pop("n_states", None)
            average_ref = bool(kwargs.pop("average_ref", False))
            force_ref = bool(kwargs.pop("force_ref", False))
            smoothing = _smoothing(kwargs)
            polarity_sensitive = bool(kwargs.pop("polarity_sensitive", False))
            sfreq_arg = kwargs.pop("sfreq", None)

            prov_steps: list[dict[str, Any]] = []
            if average_ref:
                plot_data, ref_prov = ensure_average_ref(data, force=force_ref, return_provenance=True)
                prov_steps.extend(ref_prov["steps"])
            else:
                plot_data = data

            bf_res = None
            if gfp_templates is not None or n_states is not None:
                if gfp_templates is None:
                    raise ValueError(
                        "brainplot does not fit microstate templates from scratch; "
                        "pass pre-fitted templates= from Cartool, EEGLAB, or MNE/Pycrostates."
                    )
                mod = (type(plot_data).__module__ or "").split(".", 1)[0]
                if mod == "mne" and hasattr(plot_data, "data") and hasattr(plot_data, "info"):
                    eeg_arr = np.asarray(plot_data.data, dtype=float)
                    sf = float(sfreq_arg if sfreq_arg is not None else plot_data.info["sfreq"])
                else:
                    eeg_arr = np.asarray(plot_data, dtype=float)
                    t_arg = kwargs.get("times")
                    if sfreq_arg is not None:
                        sf = float(sfreq_arg)
                    elif t_arg is not None and len(t_arg) >= 2:
                        t_sec = np.asarray(t_arg, dtype=float)
                        sf = 1.0 / max(float(np.median(np.diff(t_sec))), 1e-6)
                    else:
                        sf = 160.0
                bf_res = backfit(
                    eeg_arr,
                    gfp_templates,
                    sfreq=sf,
                    polarity_sensitive=polarity_sensitive,
                    **smoothing,
                    average_ref=True,
                    force_ref=force_ref,
                )
                prov_steps.extend(bf_res["provenance"]["steps"])
                labels_arr = np.array(
                    ["Unassigned" if int(v) < 0 else f"S{int(v) + 1}" for v in bf_res["labels"]],
                    dtype=object,
                )
                kwargs["labels"] = labels_arr

            own_fig = kwargs.get("ax") is None and not compose
            ax_gfp = plot_gfp(plot_data, compose=compose, **kwargs)
            if own_fig and ax_gfp.get_legend_handles_labels()[0]:
                from ._render._axes import legend_above

                legend_above(ax_gfp, active, handlelength=0.9, handleheight=0.9, handletextpad=0.4, columnspacing=1.2)
            if bf_res is not None:
                ax_gfp._brainplot_backfit = bf_res
            rfig = root_figure(ax_gfp)
            if prov_steps:
                rfig._brainplot_provenance = {"steps": prov_steps}
            nat_size = None
            if compose:
                from ._tokens import LAYOUT_TOKENS

                nat_size = (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)
            disp = Display(rfig, ax_gfp, kind="microstate", natural_size_mm=nat_size)
            return apply_post_plot_options(disp, post_opts, active=active)

        disp = _templates(data, compose=compose, **kwargs)
        return apply_post_plot_options(disp, post_opts, active=active)


def _smoothing(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The settings that smooth the labels, taken out of ``kwargs``; None means the default."""
    given = {k: kwargs.pop(k, None) for k in ("min_ms", "smooth_window", "smooth_lambda")}
    return {"min_ms": 20.0, "smooth_window": 3, "smooth_lambda": 5.0} | {
        k: v for k, v in given.items() if v is not None
    }


def _draw_templates(centers: Any, info: Any = None, **kwargs: Any) -> Display:
    """Plot a row of microstate template maps; see ``bp.microstate.plot(..., kind="templates")``."""
    return plot(centers, kind="templates", info=info, **kwargs)


def _templates(
    centers: Any,
    info: Any = None,
    *,
    labels: Any = None,
    colors: Any = None,
    sub_labels: Any = None,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    ax: Any = None,
    subfig: Any = None,
    frame_lw: float = 0.9,
    reference: Any = None,
    correlation: bool = False,
    polarity: str = "sensitive",
    compose: bool = False,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot a row of microstate template topomaps with colored rounded frames and ``S`` labels.

    ``{name: centers}``, such as solutions with 3, 4, 5 and 6 states, gives a row per solution. The same map then has the
    same number and colour in all rows.

    Parameters
    ----------
    centers : array-like, shape (K, n_channels), or mapping of them
        Pre-fitted microstate template maps ordered as ``info['ch_names']``.
    info : mne.Info
        Sensor metadata with head-frame montage positions.
    labels : sequence of str | None, optional
        State names shown above each frame; defaults to ``S1..SK``.
    colors : sequence | mapping | None, optional
        Border and label colour per state, in order or by name; by default the house colour of its number.
    sub_labels : sequence of str | None, optional
        Optional short text lines drawn below each framed template map.
    vlim : tuple of float | None, optional
        Symmetric color limit ``(-vmax, vmax)``; auto-computed over all maps when None.
    cmap : str | None, optional
        Diverging colormap; defaults to the active style cmap (``RdBu_r``).
    ax : sequence of Axes | None, optional
        Optional row of K Matplotlib Axes.
    subfig : matplotlib.figure.SubFigure | None, optional
        Optional target SubFigure slot inside ``bp.mosaic``.
    frame_lw : float, default 0.9
        Rounded border line width in points.
    reference : array-like, shape (K, n_channels), optional
        For several solutions: templates that number the states. Without it the smallest solution
        numbers its states first, and larger ones add theirs.
    correlation : bool
        Write the correlation with ``reference`` below each map.
    polarity : {"sensitive", "insensitive"}
        For several solutions: whether a map and its inverse are different states.
    style : str | Style | None, optional
        Optional style preset override.

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the template row figure.
    """
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure

    from ._house import MM
    from ._slide_helpers import (
        check_templates_channels,
        common_sphere,
        shared_vmax,
        topomap as slide_topomap,
        without_bads,
    )
    from ._style import resolve_style

    if info is None:
        raise ValueError("bp.microstate.templates() requires info= (mne.Info).")
    if isinstance(centers, Mapping):
        given = {"labels": labels, "colors": colors, "sub_labels": sub_labels, "ax": ax, "subfig": subfig}
        if lost := [n for n, v in given.items() if v is not None]:
            raise ValueError(f"{', '.join(lost)} has no effect on several solutions; reference= numbers their states.")
        look = {"cmap": cmap, "frame_lw": frame_lw, "vlim": vlim, "style": style}
        return _template_rows(centers, info, reference, correlation, polarity == "sensitive", **look)
    if reference is not None or correlation:
        raise ValueError("reference= and correlation= are for several solutions; give {name: centers}.")
    mat = check_templates_channels(centers, len(info["ch_names"]), what="templates", against="info")
    mat, info = without_bads(mat, info)
    check_channels(mat.T, info["ch_names"], "Templates")
    k = mat.shape[0]
    active = resolve_style(style)
    use_cmap = cmap if cmap is not None else active.cmap
    use_labels = list(labels) if labels is not None else [f"S{i + 1}" for i in range(k)]
    if len(use_labels) != k:
        raise ValueError(f"labels length ({len(use_labels)}) must match number of templates ({k}).")
    use_colors = state_palette(use_labels, colors, active)
    use_subs = list(sub_labels) if sub_labels is not None else [""] * k
    if len(use_subs) != k:
        raise ValueError(f"sub_labels length ({len(use_subs)}) must match number of templates ({k}).")

    sphere = common_sphere(info)
    if vlim is not None:
        vmax = float(max(abs(vlim[0]), abs(vlim[1])))
    else:
        vmax = max(float(np.max(np.abs(mat))), float(shared_vmax(mat, info, sphere)), 1e-6)

    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")

    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        fig = root_figure(subfig)
        row_axes = list(subfig.subplots(1, k, squeeze=False)[0])
        subfig._brainplot_map_axes = row_axes
    elif ax is not None:
        row_axes = list(ax)
        if len(row_axes) != k:
            raise ValueError(f"ax length ({len(row_axes)}) must match number of templates ({k}).")
        fig = root_figure(row_axes[0])
    else:
        from ._tokens import LAYOUT_TOKENS, snap_width_mm

        has_sub = any(bool(s) for s in use_subs)
        topo_s = LAYOUT_TOKENS.topo_row_mm
        gap_mm = 2.5
        side_mm = 4.0
        w_mm = snap_width_mm(k * topo_s + max(0, k - 1) * gap_mm + 2 * side_mm)
        h_mm = 38.0 if has_sub else 34.0
        fig_size = size_in((w_mm * MM, h_mm * MM))
        w_mm, h_mm = fig_size[0] / MM, fig_size[1] / MM
        fig = Figure(figsize=fig_size, dpi=300, facecolor=active.facecolor)
        FigureCanvasAgg(fig)
        top_mm = 6.5
        bot_mm = 7.5 if has_sub else 3.0
        s_mm = min(LAYOUT_TOKENS.topo_row_max_mm, (w_mm - 2 * side_mm - (k - 1) * gap_mm) / k, h_mm - top_mm - bot_mm)
        x_start = 0.5 * (w_mm - (k * s_mm + (k - 1) * gap_mm))
        y_mm = bot_mm + 0.5 * (h_mm - top_mm - bot_mm - s_mm)
        row_axes = [
            fig.add_axes([(x_start + i * (s_mm + gap_mm)) / w_mm, y_mm / h_mm, s_mm / w_mm, s_mm / h_mm])
            for i in range(k)
        ]

    for i, ax_i in enumerate(row_axes):
        slide_topomap(
            ax_i,
            mat[i],
            info,
            sphere,
            vmax,
            use_colors[i],
            label=use_labels[i],
            sub=use_subs[i],
            cmap=use_cmap,
            label_pt=active.title_size,
            sub_pt=active.tick_size,
            frame_lw=frame_lw,
            item=i,
        )
    nat_size = None
    if compose:
        from ._tokens import LAYOUT_TOKENS

        d_t = LAYOUT_TOKENS.ms_template_mm
        nat_size = (k * d_t + max(0, k - 1) * 3.5, d_t)
    return Display(fig, row_axes, kind="microstate_templates", natural_size_mm=nat_size)


def _template_rows(
    solutions: Mapping[Any, Any], info: Any, reference: Any, correlation: bool, sensitive: bool, **look: Any
) -> Display:
    """A row of template maps per solution, its name on the left."""
    from ._compose import templates_panel_spec
    from ._page import compose_mosaic
    from ._parts import tag
    from ._render._axes import house_font
    from ._render.presets import number_states, r_text
    from ._slide_helpers import common_sphere, shared_vmax, without_bads
    from ._style import resolve_style
    from ._tokens import COMPOSE_CELL_MM

    if not solutions:
        raise ValueError("centers= needs at least one solution.")
    active = resolve_style(look["style"])
    kept = {name: without_bads(maps, info) for name, maps in solutions.items()}
    reference = None if reference is None else without_bads(reference, info)[0]
    solutions, info = {name: maps for name, (maps, _) in kept.items()}, next(iter(kept.values()))[1]
    rows = number_states(solutions, reference, sensitive)
    if look["vlim"] is None:
        vmax = max(float(shared_vmax(c, info, common_sphere(info))) for c, _, _ in rows.values())
        look["vlim"] = (-vmax, vmax)

    def row(axes: Any, name: Any) -> Display:
        maps, number, r = rows[name]
        out = _templates(
            maps,
            info,
            labels=[f"S{i + 1}" for i in number],
            sub_labels=r_text(r, correlation),
            ax=axes,
            **look,
        )
        font = {"fontproperties": house_font(active.title_size), "color": active.ink}
        text = f"K = {name}" if isinstance(name, int) else str(name)
        at = {"xycoords": "axes fraction", "xytext": (-7, 0), "textcoords": "offset points", "annotation_clip": False}
        tag("name", axes[0].annotate(text, (0, 0.5), ha="right", va="center", **at, **font), item=len(maps))
        return out

    d_map = COMPOSE_CELL_MM["microstate_rows"]["template"]
    specs = {
        str(i): templates_panel_spec(
            partial(row, name=n), n_templates=len(rows[n][0]), diameter_mm=d_map, gap_mm=2.0, label_panel=False
        )
        for i, n in enumerate(rows)
    }
    return compose_mosaic([[k] for k in specs], specs, style=look["style"], kind="microstate_templates")


def _recording_last(draw: Callable[..., Display]) -> Callable[..., Display]:
    """Let the recording alone be given by place, as in ``templates_gfp(evoked, templates=...)``."""
    first = next(iter(inspect.signature(draw).parameters))

    @wraps(draw)
    def ordered(*args: Any, **kwargs: Any) -> Display:
        if len(args) == 1 and first in kwargs:
            args = (kwargs.pop(first), *args)
        return draw(*args, **kwargs)

    return ordered


@_recording_last
def _draw_templates_butterfly_ribbon(templates: Any, evoked: Any, **kwargs: Any) -> Display:
    from ._render.presets import plot_microstate_states

    return draw_combined("templates_butterfly_ribbon", plot_microstate_states, templates, evoked, **kwargs)


@_recording_last
def _draw_templates_gfp(templates: Any, evoked: Any, **kwargs: Any) -> Display:
    from ._render.presets import plot_microstate_compare_grid

    return draw_combined("templates_gfp", plot_microstate_compare_grid, templates, evoked, **kwargs)


def _plot_tanova(data: Any, kwargs: dict[str, Any]) -> Display:
    from . import stats
    from ._parts import remind

    p_msg = _tanova_p_warning(data)
    if p_msg:
        remind(p_msg)
    disp = stats.plot(data, kind="timecourse", **{"ylabel": "Map dissimilarity", "baseline": None, **kwargs})
    if p_msg and "caption" not in kwargs and p_msg not in (disp.caption() or ""):
        disp.caption(" ".join(filter(None, [disp.caption(), p_msg])))
    return disp


def _tanova_p_warning(data: Any) -> str | None:
    """Warn if a TANOVA curve looks like p values rather than map dissimilarity."""
    import numpy as np

    series = data if isinstance(data, Mapping) else {"": data}
    found = []
    for name, values in series.items():
        arr = np.asarray(values, dtype=float)
        fin = arr[np.isfinite(arr)]
        if (
            fin.size
            and float(fin.min()) >= 0.0
            and float(fin.max()) <= 1.0
            and float(fin.min()) < 0.05
            and float(fin.max()) > 0.9
        ):
            found.append(str(name))
    if not found:
        return None
    who = ", ".join(filter(None, found)) or "The curve"
    return f"{who} looks like p values, not map dissimilarity: between 0 and 1, from below 0.05 to above 0.9."


@_recording_last
def _draw_tanova_gfp_topomap(dissimilarity: Any, evokeds: Any, **kwargs: Any) -> Display:
    from ._render.presets import plot_tanova_combo

    return draw_combined("tanova_gfp_topomap", plot_tanova_combo, dissimilarity, evokeds, **kwargs)


__getattr__ = figure_getattr(__name__)
