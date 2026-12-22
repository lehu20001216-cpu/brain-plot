"""Time-frequency & spectral domain namespace (``brainplot.tfr`` / ``bp.tfr``).

Covers time-frequency power, inter-trial coherence (ITC), and power spectral
density (PSD) curves. Cluster rasters route to :mod:`brainplot.stats` and
band-power topomaps route to :mod:`brainplot.topo`::

    import brainplot as bp

    disp = bp.tfr.plot(tfr_obj, kind="power", unit="dB")
    disp = bp.tfr.plot(spectrum, kind="psd", bands=True)
"""

from __future__ import annotations

from typing import Any

from ._adapters import extract_spectrum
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

__all__ = ["plot", "power", "itc", "psd", "joint", "topo_grid", "erp_tfr"]

_TFR_KINDS = ("power", "itc", "psd", "psd_topomap", "cluster", "joint", "topo_grid", "aperiodic")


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
    if "freqs" in kwargs and kwargs["freqs"] is not None:
        freqs = kwargs.pop("freqs")
        return plot_psd(freqs, data, **kwargs)

    raise ValueError(
        "Direct bp.tfr.plot(..., kind='psd') requires a precomputed MNE Spectrum, "
        "(freqs, psd), or (psd, freqs=freqs). Compute PSD upstream in MNE/FieldTrip/EEGLAB."
    )


def plot(
    data: Any,
    values: Any = None,
    *,
    kind: str = "power",
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot time-frequency power, ITC, joint TFR+topomaps, scalp TFR topo grid, or PSD spectra.

    Parameters
    ----------
    data : AverageTFR | EpochsTFR | Spectrum | np.ndarray
        Precomputed MNE spectral/TFR object or NumPy array.
    values : array-like | mne.Info | None, optional
        Optional second positional argument (PSD values when ``data`` is ``freqs``,
        or ``mne.Info`` for ``kind='psd_topomap'``).
    kind : {'power', 'itc', 'psd', 'psd_topomap', 'cluster', 'joint', 'topo_grid', 'aperiodic'}, default 'power'
        Plot type within the spectral/time-frequency domain. ``'psd_topomap'``
        delegates cleanly to :func:`brainplot.topo.plot`; ``'cluster'`` delegates
        cleanly to :func:`brainplot.stats.plot`.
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
    validate_kind(kind, _TFR_KINDS, "tfr")

    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    # Route cross-domain kinds to their owning domain without duplication
    if kind == "psd_topomap":
        from . import topo

        return topo.plot(data, values, kind="psd", **kwargs)
    if kind == "cluster":
        from . import stats

        return stats.plot(data, kind="cluster", **kwargs)

    quantity = kwargs.pop("quantity", None)  # keeps this colour scale apart from others with the same unit
    kwargs.pop("compose", None)  # with ax= no colorbar is drawn anyway; accepted so every panel is called alike
    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}))

    with scoped_style(style_ov) as active:
        if kind == "psd":
            prepare_axes_and_cax(kwargs, with_cax=False)
            ax_psd = _plot_psd_direct(data, values, **kwargs)
            disp = Display(root_figure(ax_psd), ax_psd, kind="psd")
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind == "aperiodic":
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

        measure = kwargs.get("measure", "itc" if kind == "itc" else "power")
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

        if kind == "joint":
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

        if kind == "topo_grid":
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

        # kind in ("power", "itc")
        from ._house import MM
        from ._render._axes import style_colorbar
        from ._render.spectral import _tfr_colorbar_label, plot_tfr

        significance_mask = kwargs.pop("significance_mask", None)
        kwargs.setdefault("measure", kind)
        external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=(active.name != "legacy"))

        ax_tfr = plot_tfr(plot_data, **kwargs)
        if significance_mask is not None:
            import numpy as np

            from ._render.waveform import draw_significance_mask_bar

            t_for_sig = kwargs.get("times")
            if t_for_sig is None and hasattr(plot_data, "times"):
                t_for_sig = np.asarray(plot_data.times, dtype=float)
            draw_significance_mask_bar(
                ax_tfr,
                t_for_sig,
                significance_mask,
                color=active.ink if active.name != "legacy" else "#1E293B",
                lw=2.6,
                y_frac=0.04,
                zorder=6.0,
            )

        label = _tfr_colorbar_label(kwargs.get("measure", kind), kwargs.get("unit"))
        if external_cax is not None and ax_tfr.collections:
            cb = root_figure(ax_tfr).colorbar(ax_tfr.collections[0], cax=external_cax)
            style_colorbar(cb, vlim=None if active.name == "legacy" else ax_tfr.collections[0].get_clim(), label=label)
        elif own_fig and active.name != "legacy" and ax_tfr.collections:
            w_in, h_in = ax_tfr.figure.get_size_inches()
            ax_tfr.figure.set_size_inches(max(w_in, 82.0 * MM), max(h_in, 54.0 * MM), forward=True)
            ax_tfr.figure.set_layout_engine("constrained")
            cb = ax_tfr.figure.colorbar(ax_tfr.collections[0], ax=ax_tfr, fraction=0.055, pad=0.04)
            style_colorbar(cb, vlim=ax_tfr.collections[0].get_clim(), label=label)

        rfig = root_figure(ax_tfr)
        if prov_steps:
            rfig._brainplot_provenance = {"steps": prov_steps}
        from ._compose import mappable_guides

        unit_lbl = "ITC" if kwargs.get("measure") == "itc" else str(kwargs.get("unit") or "Power")
        guides = mappable_guides(ax_tfr.collections, unit_lbl, quantity)
        disp = Display(rfig, ax_tfr, kind="tfr", guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


def power(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.tfr.plot(data, kind='power', ...)``."""
    return plot(data, kind="power", **kwargs)


def itc(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.tfr.plot(data, kind='itc', ...)``."""
    return plot(data, kind="itc", **kwargs)


def psd(data: Any, psd_values: Any = None, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.tfr.plot(data, psd_values, kind='psd', ...)``."""
    return plot(data, psd_values, kind="psd", **kwargs)


def joint(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.tfr.plot(data, kind='joint', ...)``."""
    return plot(data, kind="joint", **kwargs)


def topo_grid(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.tfr.plot(data, kind='topo_grid', ...)``."""
    return plot(data, kind="topo_grid", **kwargs)


def erp_tfr(evoked: Any, tfr: Any, **kwargs: Any) -> Display:
    """Plot stacked ERP waveform + TFR power spectrogram sharing time axis via mosaic."""
    from ._render.presets import plot_erp_tfr

    return plot_erp_tfr(evoked, tfr, **kwargs)
