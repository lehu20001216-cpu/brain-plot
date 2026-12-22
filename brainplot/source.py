"""Source-space & neuroimaging domain namespace (``brainplot.source`` / ``bp.source``).

Supports in-process 2-D source time-courses/envelopes (no ``pyvista`` required)
and volumetric neuroimaging slices (``kind="neuro_map"``)::

    import brainplot as bp

    disp = bp.source.plot(stc, kind="envelope")
    disp = bp.source.plot(volume_3d, kind="neuro_map", axis=2, threshold=0.2)
"""

from __future__ import annotations

from typing import Any

from ._display import Display
from ._namespace import validate_kind
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)

__all__ = ["plot", "cortical", "wave"]

_SOURCE_KINDS = ("envelope", "timecourse", "traces", "neuro_map", "slice", "ortho", "glass_brain", "3d", "cortical")


def plot(
    data: Any,
    *,
    kind: str = "envelope",
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot source-space activations, 3-D cortical maps, or volumetric neuroimaging slices.

    Parameters
    ----------
    data : mne.SourceEstimate | nibabel.Nifti1Image | array-like
        - ``SourceEstimate`` or 1-D/2-D array for in-process 2-D rendering (no ``pyvista`` needed).
        - ``SourceEstimate`` for ``kind='3d'`` / ``'cortical'`` (requires ``brainplot[source]``).
        - 2-D/3-D array or NIfTI image for ``kind='neuro_map'`` / ``'slice'`` / ``'ortho'`` / ``'glass_brain'``.
    kind : {'envelope', 'timecourse', 'traces', 'neuro_map', 'slice', 'ortho', 'glass_brain', '3d', 'cortical'}, default 'envelope'
        Plot type within the source/neuroimaging domain.
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the underlying renderer plus post-plot options
        (``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``, ``caption``, ``save``).

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    validate_kind(kind, _SOURCE_KINDS, "source")

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    kwargs.pop("compose", None)  # accepted so every panel is called alike
    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}))

    with scoped_style(style_ov) as active:
        if kind in ("ortho", "glass_brain"):
            from ._render.modalities import plot_glass_brain_map, plot_ortho_map

            kwargs.pop("cax", None)
            title_opt = post_opts.pop("title", None)
            if title_opt is not None:
                kwargs["title"] = str(title_opt)
            renderer_fn = plot_ortho_map if kind == "ortho" else plot_glass_brain_map
            ax_out = renderer_fn(data, style=style, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind=kind)
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("3d", "cortical"):
            from ._render.source_3d import plot_source_3d

            title_opt = post_opts.pop("title", None)
            ax_out = plot_source_3d(data, style=style, **kwargs)
            rfig = root_figure(ax_out)
            if title_opt is not None:
                from ._render._axes import house_font

                rfig.suptitle(
                    str(title_opt),
                    color=active.ink,
                    fontproperties=house_font(8.5, legacy=(active.name == "legacy")),
                    fontweight="bold",
                )
            from ._compose import mappable_guides

            sm = getattr(ax_out, "_brainplot_mappable", None)
            disp = Display(
                rfig,
                ax_out,
                kind="3d",
                guides=mappable_guides(
                    [sm] if sm is not None else [], str(kwargs.get("colorbar_label", "Source amplitude"))
                ),
            )
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind in ("neuro_map", "slice"):
            from ._render._axes import style_colorbar
            from ._render.modalities import plot_neuro_map

            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)
            ax_out = plot_neuro_map(data, **kwargs)
            if ax_out.images:
                if external_cax is not None:
                    cb = root_figure(ax_out).colorbar(ax_out.images[0], cax=external_cax)
                    style_colorbar(cb, vlim=ax_out.images[0].get_clim(), label="Intensity")
                elif own_fig:
                    cb = ax_out.figure.colorbar(ax_out.images[0], ax=ax_out, fraction=0.055, pad=0.04)
                    style_colorbar(cb, vlim=ax_out.images[0].get_clim(), label="Intensity")
            disp = Display(root_figure(ax_out), ax_out, kind="neuro_map")
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.modalities import plot_source

        prepare_axes_and_cax(kwargs, with_cax=False)
        src_kind = "timecourse" if kind == "traces" else kind
        ax_out = plot_source(data, kind=src_kind, **kwargs)
        disp = Display(root_figure(ax_out), ax_out, kind="source")
        return apply_post_plot_options(disp, post_opts, active=active)


def cortical(data: Any, **kwargs: Any) -> Display:
    """Convenience alias for ``bp.source.plot(data, kind='3d', ...)``."""
    return plot(data, kind="3d", **kwargs)


def wave(stc: Any, evoked: Any, **kwargs: Any) -> Display:
    """Plot source-space envelope (left) + sensor-space ERP waveform (right) via mosaic."""
    from ._render.presets import plot_source_wave

    return plot_source_wave(stc, evoked, **kwargs)
