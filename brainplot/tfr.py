"""Time-frequency & spectral domain namespace (``brainplot.tfr`` / ``bp.tfr``).

Single figures: ``tfr`` (power, or ITC with ``measure="itc"``) and ``psd``. Combined: ``tfr_topomap``,
``waveform_tfr``. Band-power maps are :func:`brainplot.topo.topomap`::

    import brainplot as bp

    disp = bp.tfr.tfr(tfr_obj, unit="dB")
    disp = bp.tfr.tfr(tfr_obj, by="electrode")
    disp = bp.tfr.psd(spectrum, bands=True)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ._adapters import extract_spectrum
from ._display import Display
from ._namespace import figure_getattr, validate_kind
from ._parts import tag
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    draw_combined,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)

__all__ = ["plot"]

_TFR_KINDS = ("tfr", "psd", "tfr_topomap")


def _plot_psd_direct(data: Any, psd_values: Any = None, **kwargs: Any) -> Any:
    from ._render.spectral import plot_psd

    if hasattr(data, "freqs") and hasattr(data, "get_data"):
        picks = kwargs.pop("picks", None)
        average_channels = kwargs.pop("average_channels", not bool(kwargs.get("spatial_colors", False)))
        freqs, values, sem, spec_info = extract_spectrum(data, picks=picks, average_channels=average_channels)
        if sem is not None and "sem" not in kwargs:
            kwargs["sem"] = sem
        if spec_info is not None and "info" not in kwargs:
            kwargs["info"] = spec_info
        return plot_psd(freqs, values, **kwargs)
    if psd_values is not None and not isinstance(psd_values, bool):
        return plot_psd(data, psd_values, **kwargs)
    if kwargs.get("freqs") is not None:
        freqs = kwargs.pop("freqs")
        if isinstance(data, Mapping):  # one spectrum per condition
            from ._render.group_panels import named_curves

            kwargs.setdefault("band", "ci95")
            curves = named_curves(data, kwargs["band"])
            data, kwargs = curves.pop("means"), {**curves, **kwargs}
        return plot_psd(freqs, data, **kwargs)

    raise ValueError(
        "Direct bp.tfr.plot(..., kind='psd') requires a precomputed MNE Spectrum, "
        "(freqs, psd), or (psd, freqs=freqs). Compute PSD upstream in MNE/FieldTrip/EEGLAB."
    )


def plot(
    data: Any,
    values: Any = None,
    *,
    kind: str = "tfr",
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot time-frequency maps, time-frequency maps with scalp maps, or power spectra.

    Parameters
    ----------
    data : AverageTFR | EpochsTFR | Spectrum | np.ndarray
        Precomputed MNE spectral/TFR object or NumPy array.
        For ``'psd'`` also ``{condition: (n_subjects, n_freqs)}`` with ``freqs=``: mean and 95% CI (``band``).
    values : array-like | mne.Info | None, optional
        PSD values when ``data`` is ``freqs``.
    kind : {'tfr', 'psd', 'tfr_topomap'}, default 'tfr'
        - ``'tfr'``: time × frequency; ``measure='itc'`` for inter-trial coherence, ``by='electrode'`` places one
          per scalp position.
        - ``'psd'``: power spectrum; ``aperiodic=True`` draws the 1/f fit and the power above it.
        - ``'tfr_topomap'``: time × frequency with scalp maps at chosen points.
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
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
    kind = validate_kind(kind, _TFR_KINDS, "tfr", kwargs)
    by = kwargs.pop("by", None)
    if by not in (None, "electrode") or (by and kind != "tfr"):
        raise ValueError(f"by={by!r} is not available for kind={kind!r}; use kind='tfr' with by='electrode'.")

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    if kind == "stats.raster":
        from . import stats

        return stats.plot(data, kind="raster", **kwargs)

    quantity = kwargs.pop("quantity", None)  # keeps this colour scale apart from others with the same unit
    kwargs.pop("compose", None)  # with ax= no colorbar is drawn anyway; accepted so every panel is called alike
    post_opts = collect_post_plot_options(kwargs)
    single = by is None
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}), figure=kind if single else None)

    with scoped_style(style_ov) as active:
        aperiodic = kind == "psd" and bool(kwargs.pop("aperiodic", False))
        if kind == "psd" and not aperiodic:
            prepare_axes_and_cax(kwargs, with_cax=False)
            ax_psd = _plot_psd_direct(data, values, **kwargs)
            disp = Display(root_figure(ax_psd), ax_psd, kind="psd")
            return apply_post_plot_options(disp, post_opts, active=active)

        if aperiodic:
            from ._render.group_panels import plot_aperiodic

            prepare_axes_and_cax(kwargs, with_cax=False)
            ax_ap = plot_aperiodic(data, values, **kwargs)
            return apply_post_plot_options(Display(root_figure(ax_ap), ax_ap, kind="psd"), post_opts, active=active)

        from .compute import apply_tfr_baseline

        baseline = kwargs.pop("baseline", None)
        baseline_mode = kwargs.pop("baseline_mode", "logratio")
        force = bool(kwargs.pop("force", False))
        prov_steps: list[dict[str, Any]] = []

        plot_data = data
        mod = (type(data).__module__ or "").split(".", 1)[0]
        if mod == "mne" and "Epochs" in type(data).__name__ and not hasattr(data, "freqs"):
            raise ValueError(
                "bp.tfr.plot() expects precomputed time-frequency data (e.g. AverageTFR, EpochsTFR, "
                "or a 2-D/3-D array with freqs= and times=). Compute TFR upstream in MNE/FieldTrip/EEGLAB/BESA."
            )

        measure = kwargs.get("measure", "power")
        if baseline is not None and measure == "power":
            plot_data, bl_prov = apply_tfr_baseline(
                plot_data,
                times=kwargs.get("times"),
                baseline=baseline,
                mode=baseline_mode,
                force=force,
                return_provenance=True,
            )
            prov_steps.extend(bl_prov["steps"])

        if kind == "tfr_topomap":
            from ._render.spectral import plot_tfr_joint

            joint_title = post_opts.pop("title", None)
            subfig_arg = kwargs.get("subfig")
            fig = plot_tfr_joint(plot_data, title=joint_title, **kwargs)
            meta_host = subfig_arg if subfig_arg is not None else fig
            tfr_ax = getattr(meta_host, "_brainplot_tfr_ax", None)
            all_axes = list(subfig_arg.axes) if subfig_arg is not None else list(fig.axes)
            axes_arg = [tfr_ax, *[a for a in all_axes if a is not tfr_ax]] if tfr_ax is not None else all_axes
            if prov_steps:
                fig._brainplot_provenance = {"steps": prov_steps}
            disp = Display(fig, axes_arg, kind="tfr_joint")
            return apply_post_plot_options(disp, post_opts, active=active)

        if by == "electrode":
            from ._render.spectral import plot_tfr_topo_grid

            grid_title = post_opts.pop("title", None)
            subfig_arg = kwargs.get("subfig")
            ax_arg = kwargs.get("ax")
            fig = plot_tfr_topo_grid(plot_data, title=grid_title, **kwargs)
            if prov_steps:
                fig._brainplot_provenance = {"steps": prov_steps}
            axes_out = (
                list(subfig_arg.axes)
                if subfig_arg is not None
                else ([ax_arg] if ax_arg is not None else list(fig.axes))
            )
            disp = Display(fig, axes_out, kind="tfr_topo_grid")
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._house import MM
        from ._render._axes import own_colorbar, style_colorbar
        from ._render.spectral import _tfr_colorbar_label, plot_tfr

        significance_mask = kwargs.pop("significance_mask", None)
        kwargs.setdefault("measure", "power")
        external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=(active.name != "legacy"))

        ax_tfr = plot_tfr(plot_data, **kwargs)
        if significance_mask is not None:
            import numpy as np

            from ._render.waveform import draw_significance_mask_bar

            t_for_sig = kwargs.get("times")
            if t_for_sig is None and hasattr(plot_data, "times"):
                t_for_sig = np.asarray(plot_data.times, dtype=float)
            bars = draw_significance_mask_bar(
                ax_tfr,
                t_for_sig,
                significance_mask,
                color=active.ink if active.name != "legacy" else "#1E293B",
                lw=2.6,
                y_frac=0.04,
                zorder=6.0,
            )
            tag("significance", *bars)

        label = _tfr_colorbar_label(kwargs["measure"], kwargs.get("unit"))
        if external_cax is not None and ax_tfr.collections:
            cb = root_figure(ax_tfr).colorbar(ax_tfr.collections[0], cax=external_cax)
            style_colorbar(cb, vlim=None if active.name == "legacy" else ax_tfr.collections[0].get_clim(), label=label)
        elif own_fig and active.name != "legacy" and ax_tfr.collections:
            w_in, h_in = ax_tfr.figure.get_size_inches()
            ax_tfr.figure.set_size_inches(max(w_in, 82.0 * MM), max(h_in, 54.0 * MM), forward=True)
            ax_tfr.figure.set_layout_engine("constrained")
            own_colorbar(ax_tfr, ax_tfr.collections[0], vlim=ax_tfr.collections[0].get_clim(), label=label)

        rfig = root_figure(ax_tfr)
        if prov_steps:
            rfig._brainplot_provenance = {"steps": prov_steps}
        from ._compose import mappable_guides

        unit_lbl = "ITC" if kwargs.get("measure") == "itc" else str(kwargs.get("unit") or "Power")
        guides = mappable_guides(ax_tfr.collections, unit_lbl, quantity)
        disp = Display(rfig, ax_tfr, kind="tfr", guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


def _draw_psd(data: Any, psd_values: Any = None, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.tfr.plot(data, psd_values, kind='psd', ...)``."""
    return plot(data, psd_values, kind="psd", **kwargs)


def _draw_waveform_tfr(evoked: Any, tfr: Any, **kwargs: Any) -> Display:
    from ._render.presets import plot_erp_tfr

    return draw_combined("waveform_tfr", plot_erp_tfr, evoked, tfr, **kwargs)


__getattr__ = figure_getattr(__name__)
