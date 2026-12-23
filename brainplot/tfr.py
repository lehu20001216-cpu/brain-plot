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

from ._adapters import extract_spectrum, spectrum_unit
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
    from ._masks import validate_combine
    from ._render.spectral import plot_psd

    if hasattr(data, "freqs") and hasattr(data, "get_data"):
        picks = kwargs.pop("picks", None)
        combine = kwargs.pop("combine", None)
        validate_combine(combine, allow_false=True)
        average_channels = (not bool(kwargs.get("spatial_colors", False))) if combine is None else (combine == "mean")
        freqs, values, sem, spec_info = extract_spectrum(data, picks=picks, average_channels=average_channels)
        if sem is not None and "ci" not in kwargs:
            kwargs["ci"] = sem
        if spec_info is not None and "info" not in kwargs:
            kwargs["info"] = spec_info
        if "unit" not in kwargs and spec_info is not None:
            kwargs["unit"] = spectrum_unit(spec_info, db=bool(kwargs.get("db", True)))
        return plot_psd(freqs, values, **kwargs)
    if psd_values is not None and not isinstance(psd_values, bool):
        return plot_psd(data, psd_values, **kwargs)
    if kwargs.get("freqs") is not None:
        freqs = kwargs.pop("freqs")
        if isinstance(data, Mapping):  # one spectrum per condition
            from ._render.group_panels import named_curves

            ci_req = kwargs.pop("ci", None)
            curves = named_curves(data, ci_req)
            data, kwargs = curves.pop("means"), {**curves, **kwargs}
        return plot_psd(freqs, data, **kwargs)

    raise ValueError(
        "Direct bp.tfr.plot(..., kind='psd') requires a precomputed MNE Spectrum, "
        "(freqs, psd), or (psd, freqs=freqs). Compute PSD upstream in MNE/FieldTrip/EEGLAB."
    )


def _pop_1d_tfr_mask(plot_data: Any, kwargs: dict[str, Any]) -> Any:
    """Pop ``mask`` from *kwargs* when it represents a 1-D time bar / intervals rather than a 2-D TFR mask."""
    import numpy as np

    mask_arg = kwargs.get("mask")
    if mask_arg is None:
        return None
    t_check = kwargs.get("times")
    if t_check is None and hasattr(plot_data, "times"):
        t_check = np.asarray(plot_data.times, dtype=float)
    n_t = len(t_check) if t_check is not None else None
    is_1d = isinstance(mask_arg, np.ndarray) and mask_arg.ndim == 1
    if not is_1d and isinstance(mask_arg, (list, tuple)) and len(mask_arg) > 0:
        first = mask_arg[0]
        if isinstance(first, (bool, np.bool_)):
            is_1d = True
        elif (
            isinstance(first, (tuple, list))
            and len(first) == 2
            and all(isinstance(v, (int, float, np.integer, np.floating)) for v in first)
        ):
            is_1d = True
        elif (
            len(mask_arg) == 2
            and all(isinstance(v, (int, float, np.integer, np.floating)) for v in mask_arg)
            and n_t != 2
        ):
            is_1d = True
    return kwargs.pop("mask") if is_1d else None


def _pop_tfr_baseline_mode(kind: str, kwargs: dict[str, Any], baseline: Any, measure: str) -> str:
    """Pop and validate TFR ``mode=`` (baseline correction mode), refusing it without ``baseline=``."""
    from ._aliases import TFR_BASELINE_MODES

    mode_given = "mode" in kwargs and kwargs["mode"] is not None
    bl_mode = kwargs.pop("mode", None)
    if measure == "itc" and (baseline is not None or mode_given):
        raise ValueError(
            f"{kind}: ITC is drawn as raw values from 0 to 1 without baseline correction; "
            "leave out baseline= and mode=, or baseline-correct it in MNE first and plot it as a power map."
        )
    if bl_mode is None:
        return "logratio"
    bl_mode_key = str(bl_mode).strip().lower()
    if bl_mode_key not in TFR_BASELINE_MODES:
        valid = ", ".join(repr(m) for m in TFR_BASELINE_MODES)
        raise ValueError(
            f"{kind}: unknown mode={bl_mode!r}; expected one of {valid}. To change the style mode, use style_mode=."
        )
    if mode_given and baseline is None and measure == "power":
        raise ValueError(
            f"{kind}: mode={bl_mode_key!r} requires baseline=(start, end) in seconds (for example, baseline=(-0.2, 0))."
        )
    return bl_mode_key


def _plot_aperiodic_direct(data: Any, values: Any, **kwargs: Any) -> Any:
    """Draw a 1/f PSD fit from an MNE Spectrum/EpochsSpectrum or raw (freqs, power) inputs."""
    from ._render.group_panels import plot_aperiodic

    if hasattr(data, "freqs") and hasattr(data, "get_data"):
        picks = kwargs.pop("picks", None)
        freqs, vals, _sem, spec_info = extract_spectrum(data, picks=picks, average_channels=True)
        if "unit" not in kwargs and spec_info is not None:
            kwargs["unit"] = spectrum_unit(spec_info, db=False)
        return plot_aperiodic(freqs, vals, **kwargs)
    return plot_aperiodic(data, values, **kwargs)


def _apply_tfr_cbar_label(container: Any, measure: str, bl_mode: str | None, lbl_unit: str | None) -> None:
    """Override the colorbar label on a TFR joint/grid figure when baseline mode supplies it."""
    if not (bl_mode and lbl_unit is None):
        return
    cax = getattr(container, "_brainplot_cbar_ax", None)
    if cax is not None:
        from ._render.spectral import _tfr_colorbar_label

        # set_ylabel would move the label back to the middle of the bar
        cax.yaxis.label.set_text(_tfr_colorbar_label(measure, None, baseline_mode=bl_mode))


def _tfr_display_unit(unit: Any, quantity: Any) -> str | None:
    return unit or (quantity if isinstance(quantity, str) and quantity.lower() != "power" else None)


def _tfr_baseline_label_mode(bl_mode: str, baseline: Any, measure: str) -> str | None:
    return bl_mode if (baseline is not None and measure == "power") else None


def _tfr_guide_unit(measure: str, lbl_unit: str | None, label: str) -> str:
    return "ITC" if measure == "itc" else (str(lbl_unit) if lbl_unit else label)


def _draw_tfr_time_bar(ax_tfr: Any, plot_data: Any, mask: Any, active: Any, kwargs: Mapping[str, Any]) -> None:
    import numpy as np

    from ._render.waveform import draw_significance_mask_bar

    t_for_sig = kwargs.get("times")
    if t_for_sig is None and hasattr(plot_data, "times"):
        t_for_sig = np.asarray(plot_data.times, dtype=float)
    bars = draw_significance_mask_bar(
        ax_tfr,
        t_for_sig,
        mask,
        alpha=float(kwargs.get("alpha", 0.05)),
        color=active.ink,
        lw=2.6,
        y_frac=0.04,
        zorder=6.0,
    )
    tag("significance", *bars)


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
        For ``'psd'`` also ``{condition: (n_subjects, n_freqs)}`` with ``freqs=``: the mean (``ci=0.95`` adds its interval).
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
            prepare_axes_and_cax(kwargs, with_cax=False)
            ax_ap = _plot_aperiodic_direct(data, values, **kwargs)
            return apply_post_plot_options(Display(root_figure(ax_ap), ax_ap, kind="psd"), post_opts, active=active)

        from .compute import apply_tfr_baseline

        baseline = kwargs.pop("baseline", None)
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
        bl_mode = _pop_tfr_baseline_mode(kind, kwargs, baseline, measure)
        if baseline is not None and measure == "power":
            plot_data, bl_prov = apply_tfr_baseline(
                plot_data,
                times=kwargs.get("times"),
                baseline=baseline,
                mode=bl_mode,
                force=force,
                return_provenance=True,
            )
            prov_steps.extend(bl_prov["steps"])

        bl_lbl_mode = _tfr_baseline_label_mode(bl_mode, baseline, measure)
        lbl_unit = _tfr_display_unit(kwargs.get("unit"), quantity)

        if kind == "tfr_topomap":
            from ._render.spectral import plot_tfr_joint

            joint_title = post_opts.pop("title", None)
            subfig_arg = kwargs.get("subfig")
            fig = plot_tfr_joint(plot_data, title=joint_title, **kwargs)
            _apply_tfr_cbar_label(subfig_arg or fig, measure, bl_lbl_mode, lbl_unit)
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
            _apply_tfr_cbar_label(subfig_arg or ax_arg or fig, measure, bl_lbl_mode, lbl_unit)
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

        time_bar_mask = _pop_1d_tfr_mask(plot_data, kwargs)
        kwargs.setdefault("measure", "power")
        external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)

        ax_tfr = plot_tfr(plot_data, **kwargs)
        if time_bar_mask is not None:
            _draw_tfr_time_bar(ax_tfr, plot_data, time_bar_mask, active, kwargs)

        label = _tfr_colorbar_label(kwargs["measure"], lbl_unit, baseline_mode=bl_lbl_mode)
        if external_cax is not None and ax_tfr.collections:
            cb = root_figure(ax_tfr).colorbar(ax_tfr.collections[0], cax=external_cax)
            style_colorbar(cb, vlim=ax_tfr.collections[0].get_clim(), label=label)
        elif own_fig and ax_tfr.collections:
            w_in, h_in = ax_tfr.figure.get_size_inches()
            ax_tfr.figure.set_size_inches(max(w_in, 82.0 * MM), max(h_in, 54.0 * MM), forward=True)
            ax_tfr.figure.set_layout_engine("constrained")
            own_colorbar(ax_tfr, ax_tfr.collections[0], vlim=ax_tfr.collections[0].get_clim(), label=label)

        rfig = root_figure(ax_tfr)
        if prov_steps:
            rfig._brainplot_provenance = {"steps": prov_steps}
        from ._guides import mappable_guides

        unit_lbl = _tfr_guide_unit(kwargs.get("measure", "power"), lbl_unit, label)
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
