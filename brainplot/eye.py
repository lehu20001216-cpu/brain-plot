"""Eye-movement domain namespace (``brainplot.eye`` / ``bp.eye``).

Draws event tables and averages that EyeLink, Tobii or SMI software, or your own script, has already made; it does not
detect fixations or saccades::

    import brainplot as bp

    disp = bp.eye.scanpath(fixations, screen=(1920, 1080), background=image)
    disp = bp.eye.fixations(fixations, screen=(1920, 1080), sigma=40)
    disp = bp.eye.pupil({"Dark": dark, "Light": light}, times=times, ylabel="Pupil size change (mm)")
    disp = bp.eye.regions(reading, x="region", y="gaze_ms", hue="condition")
"""

from __future__ import annotations

from typing import Any

from ._display import Display
from ._namespace import FIGURES, figure_getattr, validate_kind
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)

__all__ = ["plot"]

_EYE_KINDS = FIGURES["eye"]


def plot(
    data: Any,
    *,
    kind: str = "scanpath",
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot eye movements.

    Parameters
    ----------
    data : pandas.DataFrame | Mapping | array-like
        Event table, or averages over time.
    kind : str, default 'scanpath'
        ``'scanpath'`` (fixations in order), ``'fixations'`` (map of viewing time), ``'position'`` (gaze over time),
        ``'saccades'`` (main sequence), ``'pupil'`` (pupil size over time, ``{name: (n_subjects, n_times)}``),
        ``'looks'`` (proportion of looks to each area over time), ``'dwell'`` (viewing time per area: each person, mean
        and 95% CI; columns ``x``, ``y``, ``hue``) or ``'regions'`` (reading measure per text region and condition).
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the figure, plus ``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``, ``caption``, ``save``.

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    kind = validate_kind(kind, _EYE_KINDS, "eye", kwargs)
    kwargs |= {k: v for k, v in {"ax": ax, "subfig": subfig, "cax": cax, "style": style}.items() if v is not None}
    if kind == "pupil":
        from . import stats

        return stats.plot(data, kind="timecourse", **{"ylabel": "Pupil size (a.u.)", **kwargs})
    if kind in ("dwell", "regions"):
        from . import behavior

        if kind == "dwell":
            return behavior.plot(data, kind="points", **{"ylabel": "Dwell time (ms)", **kwargs})
        return behavior.plot(
            data, kind="interaction", **{"show_points": False, "ylabel": "Reading time (ms)", **kwargs}
        )

    from ._compose import mappable_guides
    from ._render import eye
    from ._render._axes import own_colorbar, style_colorbar

    kwargs.pop("compose", None)  # accepted so every panel is called alike
    post_opts = collect_post_plot_options(kwargs)
    has_map = kind == "fixations"
    overrides = extract_style_overrides(kwargs, keep=frozenset({"cmap"} if has_map else ()), figure=kind)
    with scoped_style(overrides) as active:
        external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=has_map)
        ax_out = getattr(eye, f"plot_{kind}")(data, **kwargs)
        guides = []
        if has_map:
            image = ax_out.images[-1]
            if external_cax is not None:
                bar = root_figure(ax_out).colorbar(image, cax=external_cax)
                style_colorbar(bar, vlim=image.get_clim(), label="s")
            elif own_fig:
                bar = own_colorbar(ax_out, image, vlim=image.get_clim(), label="s")
            if external_cax is not None or own_fig:
                bar.solids.set_alpha(1)
            guides = mappable_guides([image], "s", "Viewing time")
        disp = Display(root_figure(ax_out), ax_out, kind="eye", guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


__getattr__ = figure_getattr(__name__)
