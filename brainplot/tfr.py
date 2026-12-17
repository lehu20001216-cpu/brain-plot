"""Time-frequency & spectral domain namespace (``brainplot.tfr`` / ``bp.tfr``).

Consolidates time-frequency power, inter-trial coherence (ITC), power spectral
density (PSD), band-power topomaps, and time-frequency/sensor cluster rasters::

    import brainplot as bp

    disp = bp.tfr.plot(tfr_obj, kind="power", unit="dB")
    disp = bp.tfr.plot(spectrum, kind="psd", bands=True)
    disp = bp.tfr.plot(tvals, kind="cluster", times=times, channels=ch_names)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._adapters import extract_spectrum, is_spec_input
from ._display import Display
from ._namespace import make_callable_namespace, validate_kind

__all__ = ["plot", "power", "itc", "psd", "cluster"]

_TFR_KINDS = ("power", "itc", "psd", "psd_topomap", "cluster")


def _root_figure(obj: Any) -> Any:
    fig = getattr(obj, "figure", obj)
    while getattr(fig, "figure", None) is not None and fig.figure is not fig:
        fig = fig.figure
    return fig


def _prepare_subfig_axes(subfig: Any, kwargs: dict[str, Any], *, with_cax: bool = False) -> Any:
    """Allocate axes inside a SubFigure without mutating the parent Figure."""
    from matplotlib.figure import SubFigure

    if kwargs.get("ax") is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")
    if not isinstance(subfig, SubFigure):
        raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
    if with_cax and kwargs.get("cax") is None:
        from ._style import resolve_style

        if resolve_style(kwargs.get("style")).name != "legacy":
            ax_sub, cax_sub = subfig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 0.055]})
            kwargs["ax"] = ax_sub
            kwargs["cax"] = cax_sub
            return ax_sub
    ax_sub = subfig.add_subplot(111)
    kwargs["ax"] = ax_sub
    return ax_sub


def _plot_psd_direct(data: Any, psd_values: Any = None, **kwargs: Any) -> Any:
    from ._render.spectral import plot_psd

    if hasattr(data, "freqs") and hasattr(data, "get_data"):
        picks = kwargs.pop("picks", None)
        average_channels = kwargs.pop("average_channels", True)
        freqs, values, sem, _ = extract_spectrum(data, picks=picks, average_channels=average_channels)
        if sem is not None and "sem" not in kwargs:
            kwargs["sem"] = sem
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
    show: bool | int = True,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot time-frequency power, ITC, PSD spectra, band topomaps, or cluster rasters.

    Parameters
    ----------
    data : AverageTFR | EpochsTFR | Spectrum | array-like | str | Path | dict
        MNE spectral/TFR object, NumPy array, or declarative JSON spec path/dict.
    values : array-like | mne.Info | bool | int | None, optional
        Optional second positional argument:
        - For ``kind='psd'``: PSD values when ``data`` is ``freqs``.
        - For ``kind='psd_topomap'``: ``mne.Info`` when ``data`` is a 1-D channel array.
        - In declarative spec mode: optional ``show`` flag for compatibility.
    kind : {'power', 'itc', 'psd', 'psd_topomap', 'cluster'}, default 'power'
        Plot type within the time-frequency/spectral domain.
    show : bool | int, default True
        Display PNGs inline in notebooks (declarative spec mode).
    **kwargs
        Forwarded to the underlying renderer (e.g. ``times``, ``freqs``, ``unit``,
        ``bands``, ``sig_mask``, ``channels``, ``ax``, ``cax``, ``style``).

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _TFR_KINDS, "tfr")

    if kind == "psd":
        if is_spec_input(data):
            use_show = show if values is None else values
            return _bp._plot("psd", data, use_show)
        subfig = kwargs.pop("subfig", None)
        if subfig is not None:
            _prepare_subfig_axes(subfig, kwargs, with_cax=False)
        ax = _plot_psd_direct(data, values, **kwargs)
        if subfig is not None:
            return Display(_root_figure(ax), ax, kind="psd")
        return _bp._wrap_display(ax, kind="psd")

    if kind == "psd_topomap":
        from ._render.spectral import plot_psd_topomap

        info = kwargs.pop("info", values)
        if info is None:
            raise ValueError("bp.tfr.plot(..., kind='psd_topomap') requires info= (mne.Info).")
        subfig = kwargs.pop("subfig", None)
        if subfig is not None:
            _prepare_subfig_axes(subfig, kwargs, with_cax=False)
        ax = plot_psd_topomap(data, info, **kwargs)
        if subfig is not None:
            return Display(_root_figure(ax), ax, kind="psd_topomap")
        return _bp._wrap_display(ax, kind="psd_topomap")

    if kind == "cluster":
        if is_spec_input(data):
            use_show = show if values is None else values
            return _bp._plot("cluster", data, use_show)
        from ._render.spectral import plot_cluster_raster

        subfig = kwargs.pop("subfig", None)
        if subfig is not None:
            _prepare_subfig_axes(subfig, kwargs, with_cax=True)
        own_fig = subfig is None and kwargs.get("ax") is None and kwargs.get("cax") is None
        external_cax = None
        if kwargs.get("ax") is not None and kwargs.get("cax") is not None:
            if kwargs["cax"].figure is not kwargs["ax"].figure:
                if _root_figure(kwargs["cax"]) is not _root_figure(kwargs["ax"]):
                    raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")
                external_cax = kwargs.pop("cax")
        ax = plot_cluster_raster(data, **kwargs)
        from ._style import resolve_style

        active_style = resolve_style(kwargs.get("style"))
        if external_cax is not None and ax.images:
            from ._render._axes import style_colorbar

            stat_lbl = kwargs.get("statistic", "t")
            cb = _root_figure(ax).colorbar(ax.images[0], cax=external_cax)
            style_colorbar(
                cb, vlim=None if active_style.name == "legacy" else ax.images[0].get_clim(), label=str(stat_lbl)
            )
        elif own_fig and active_style.name != "legacy" and ax.images:
            from ._render._axes import style_colorbar

            stat_lbl = kwargs.get("statistic", "t")
            cb = ax.figure.colorbar(ax.images[0], ax=ax, fraction=0.055, pad=0.04)
            style_colorbar(cb, vlim=ax.images[0].get_clim(), label=str(stat_lbl))
        if subfig is not None:
            return Display(_root_figure(ax), ax, kind="cluster")
        return _bp._wrap_display(ax, kind="cluster")

    # kind in ("power", "itc")
    if is_spec_input(data):
        use_show = show if values is None else values
        return _bp._plot("tfr", data, use_show)

    from ._render.spectral import plot_tfr
    from .compute import apply_tfr_baseline

    baseline = kwargs.pop("baseline", None)
    baseline_mode = kwargs.pop("baseline_mode", "logratio")
    force = bool(kwargs.pop("force", False))
    significance_mask = kwargs.pop("significance_mask", None)
    subfig = kwargs.pop("subfig", None)
    prov_steps: list[dict[str, Any]] = []

    plot_data = data
    mod = (type(data).__module__ or "").split(".", 1)[0]
    if mod == "mne" and "Epochs" in type(data).__name__ and not hasattr(data, "freqs"):
        raise ValueError(
            "bp.tfr.plot() expects precomputed time-frequency data (e.g. AverageTFR, EpochsTFR, "
            "or a 2-D array with freqs= and times=). Compute TFR upstream in MNE/FieldTrip/EEGLAB/BESA."
        )
    if baseline is not None and kind == "power":
        plot_data, bl_prov = apply_tfr_baseline(
            plot_data,
            times=kwargs.get("times"),
            baseline=baseline,
            mode=baseline_mode,
            force=force,
            return_provenance=True,
        )
        prov_steps.extend(bl_prov["steps"])

    kwargs.setdefault("measure", kind)
    if subfig is not None:
        _prepare_subfig_axes(subfig, kwargs, with_cax=True)
    own_fig = subfig is None and kwargs.get("ax") is None and kwargs.get("cax") is None
    external_cax = None
    if kwargs.get("ax") is not None and kwargs.get("cax") is not None:
        if kwargs["cax"].figure is not kwargs["ax"].figure:
            if _root_figure(kwargs["cax"]) is not _root_figure(kwargs["ax"]):
                raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")
            external_cax = kwargs.pop("cax")

    ax = plot_tfr(plot_data, **kwargs)
    from ._style import resolve_style

    active_style = resolve_style(kwargs.get("style"))
    if significance_mask is not None:
        import numpy as np

        from ._render.waveform import draw_significance_mask_bar

        t_for_sig = kwargs.get("times")
        if t_for_sig is None and hasattr(plot_data, "times"):
            t_for_sig = np.asarray(plot_data.times, dtype=float)
        draw_significance_mask_bar(
            ax,
            t_for_sig,
            significance_mask,
            color=active_style.ink if active_style.name != "legacy" else "#1E293B",
            lw=2.6,
            y_frac=0.04,
            zorder=6.0,
        )
    if external_cax is not None and ax.collections:
        from ._render._axes import style_colorbar

        unit = kwargs.get("unit")
        label = "ITC" if kwargs.get("measure") == "itc" else (f"Power ({unit})" if unit else "Power")
        cb = _root_figure(ax).colorbar(ax.collections[0], cax=external_cax)
        style_colorbar(cb, vlim=None if active_style.name == "legacy" else ax.collections[0].get_clim(), label=label)
    elif own_fig and active_style.name != "legacy" and ax.collections:
        from ._house import MM
        from ._render._axes import style_colorbar

        w_in, h_in = ax.figure.get_size_inches()
        ax.figure.set_size_inches(max(w_in, 82.0 * MM), max(h_in, 54.0 * MM), forward=True)
        ax.figure.set_layout_engine("constrained")
        unit = kwargs.get("unit")
        label = "ITC" if kwargs.get("measure") == "itc" else (f"Power ({unit})" if unit else "Power")
        cb = ax.figure.colorbar(ax.collections[0], ax=ax, fraction=0.055, pad=0.04)
        style_colorbar(cb, vlim=ax.collections[0].get_clim(), label=label)
    root_fig = _root_figure(ax)
    if prov_steps:
        root_fig._brainplot_provenance = {"steps": prov_steps}
    if subfig is not None:
        return Display(root_fig, ax, kind="tfr")
    return _bp._wrap_display(ax, kind="tfr")


def power(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.tfr.plot(data, kind='power', ...)``."""
    return plot(data, kind="power", show=show, **kwargs)


def itc(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.tfr.plot(data, kind='itc', ...)``."""
    return plot(data, kind="itc", show=show, **kwargs)


def psd(data: Any, psd_values: Any = None, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.tfr.plot(data, psd_values, kind='psd', ...)``."""
    return plot(data, psd_values, kind="psd", show=show, **kwargs)


def cluster(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.tfr.plot(data, kind='cluster', ...)``."""
    return plot(data, kind="cluster", show=show, **kwargs)


def _legacy_call(spec_or_data: Any, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    return plot(spec_or_data, kind="power", show=show, **kwargs)


make_callable_namespace(__name__, _legacy_call, old_name="brainplot.tfr(...)", new_target="brainplot.tfr.plot(...)")
