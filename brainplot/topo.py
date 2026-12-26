"""Scalp topography domain namespace (``brainplot.topo`` / ``bp.topo``).

There is one figure here, ``topomap``; what you pass decides how the maps are laid out::

    import brainplot as bp

    disp = bp.topo.topomap(evoked, times=0.35)
    disp = bp.topo.topomap(evoked, times=[0.10, 0.25, 0.40])
    disp = bp.topo.topomap({"A": evoked_a, "B": evoked_b}, components=[("N400", 0.3, 0.5)])
    disp = bp.topo.topomap(spectrum, bands={"Alpha": (8, 13)})
    disp = bp.topo.topomap(mean_uv, info=info, uncertainty=se_uv, unit="uV")
"""

from __future__ import annotations

from typing import Any

from ._display import Display
from ._inputs import measurement_mask
from ._namespace import figure_getattr, validate_kind
from ._parts import size_in
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)
from ._signature import takes
from ._slide_helpers import TOPO, common_sphere, shared_vmax, to_info_order, without_bads  # noqa: F401
from ._slide_helpers import topomap as _template
from ._tokens import MAGNITUDE_CMAP

__all__ = [
    "plot",
    "common_sphere",
    "to_info_order",
    "shared_vmax",
]

_TOPO_KINDS = ("topomap", "electrodes")


def _plot_uncertainty_direct(
    data: Any,
    uncertainty: Any,
    *,
    info: Any = None,
    unit: str | None = None,
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    uncertainty_label: str = "SE",
    style: str | None = None,
    **kwargs: Any,
) -> Display:
    """Render an adjacent mean + uncertainty (SE/SD) scalp topography pair with calibrated colorbars."""
    import numpy as np
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure

    from ._render._axes import house_font, style_colorbar
    from ._render.topomap import plot_topomap
    from ._style import resolve_style

    if info is None:
        if hasattr(data, "info"):
            info = data.info
        else:
            raise ValueError("bp.topo.topomap() with uncertainty requires info= (mne.Info).")
    if uncertainty is None:
        raise ValueError("bp.topo.topomap() with uncertainty requires uncertainty= (per-channel SE/SD array).")

    unc_arr = np.asarray(uncertainty, dtype=float)
    if unc_arr.ndim != 1 or unc_arr.size != len(info["ch_names"]):
        raise ValueError(
            f"uncertainty must be a 1-D array matching info channels ({len(info['ch_names'])}); got {unc_arr.shape}."
        )
    if not np.isfinite(unc_arr).all() or np.any(unc_arr < 0):
        raise ValueError("uncertainty values must be finite and non-negative.")

    active = resolve_style(style)
    axes = kwargs.pop("ax", None)
    subfig = kwargs.pop("subfig", None)
    if axes is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")
    own_fig = axes is None and subfig is None
    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        ax_mean, ax_unc = subfig.subplots(1, 2)
        fig = root_figure(subfig)
    elif axes is not None:
        ax_mean, ax_unc = axes
        fig = root_figure(ax_mean)
    else:
        fig = Figure(figsize=size_in((3.4, 1.6)), dpi=300, facecolor=active.facecolor, layout="constrained")
        FigureCanvasAgg(fig)
        ax_mean, ax_unc = fig.subplots(1, 2)

    plot_topomap(
        data,
        info=None if hasattr(data, "info") else info,
        unit=unit,
        vlim=vlim,
        cmap=cmap,
        ax=ax_mean,
        style=style,
        **kwargs,
    )
    ax_mean.set_title("Mean", fontproperties=house_font(active.title_size), color=active.ink, pad=4)

    vmax_u = float(without_bads(unc_arr, info)[0].max()) or 1.0
    plot_topomap(
        unc_arr,
        info=info,
        unit=unit or "uV",
        vlim=(0.0, vmax_u),
        cmap=MAGNITUDE_CMAP,
        ax=ax_unc,
        style=style,
        ch_type=kwargs.get("ch_type"),
    )
    ax_unc.set_title(
        f"Uncertainty ({uncertainty_label})", fontproperties=house_font(active.title_size), color=active.ink, pad=4
    )

    if own_fig or subfig is not None:
        if ax_mean.images:
            cb_m = fig.colorbar(ax_mean.images[0], ax=ax_mean, shrink=0.72, fraction=0.06, pad=0.04)
            style_colorbar(cb_m, vlim=ax_mean.images[0].get_clim(), label="µV" if unit in (None, "uV") else unit)
        if ax_unc.images:
            cb_u = fig.colorbar(ax_unc.images[0], ax=ax_unc, shrink=0.72, fraction=0.06, pad=0.04)
            style_colorbar(cb_u, vlim=(0.0, vmax_u), label=uncertainty_label)

    return Display(fig, [ax_mean, ax_unc], kind="topo_uncertainty")


def _in_microvolts(data: Any, uncertainty: Any, kwargs: dict[str, Any]) -> tuple[Any, Any]:
    """Values given in V or mV as µV, the unit of the maps, so that their colour limits are in it too."""
    import numpy as np

    from ._inputs import parse_eeg_unit
    from ._masks import check_volts_array

    unit = kwargs.get("unit")
    if unit not in ("V", "mV"):
        return data, uncertainty
    scale = parse_eeg_unit(unit)[0]
    if not hasattr(data, "info"):  # an Evoked is in volts whatever the unit
        data = np.asarray(data, dtype=float)
        check_volts_array(data, unit, caller="bp.topo.topomap")
        data = data * scale
    kwargs["unit"] = "uV"
    return data, None if uncertainty is None else np.asarray(uncertainty, dtype=float) * scale


def _people_by_channels(evokeds: Any, times: Any) -> Any:
    """One row of µV per person, at one time, over a ``(start, end)`` or over everything."""
    import numpy as np

    if len(evokeds) < 2:
        raise ValueError("error= and method= show the spread over people; give the averages of two people or more.")
    if any(ev.ch_names != evokeds[0].ch_names for ev in evokeds):
        raise ValueError("The averages must have the same channels in the same order.")
    rows = []
    for ev in evokeds:
        t = np.asarray(ev.times, dtype=float)
        if times is None:
            at = np.ones(t.size, dtype=bool)
        elif np.isscalar(times):
            at = [int(np.argmin(np.abs(t - float(times))))]
        else:
            at = measurement_mask(t, min(times), max(times))
        rows.append(np.asarray(ev.data[:, at], dtype=float).mean(axis=1) * 1e6)
    return np.array(rows)


def plot(
    data: Any,
    second: Any = None,
    *,
    kind: str = "topomap",
    uncertainty: Any = None,
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    compose: bool = False,
    diameter_mm: float | None = None,
    quantity: str | None = None,
    **kwargs: Any,
) -> Display:
    """Plot scalp maps: one, a row over time, a condition × component table, one per band, or a mean with its error.

    Parameters
    ----------
    data : mne.Evoked | array-like | matplotlib.axes.Axes
        MNE ``Evoked``, 1-D/2-D channel array, ``{condition: Evoked}`` with ``components``, or an
        ``Axes`` to draw one framed map on, followed by ``vec, info, sphere, vmax, colour``.
    second : mne.Info | float | None, optional
        Optional positional ``mne.Info`` (for arrays) or scalar ``times`` in seconds (for ``Evoked``).
    kind : {'topomap'}, default 'topomap'
        The only figure of this domain.
    by : {'time', 'band'} | None, optional
        Lay the maps out by time or show band power; follows from ``times``, ``bands`` or a Spectrum when left out.
    components : sequence | None, optional
        ``[(name, tmin, tmax), ...]`` for one map per condition and component.
    windows : (start, end) | list of (start, end) | None, optional
        Seconds; the mean map of an ``Evoked``, or one per condition of ``{condition: Evoked}``, on one scale.
        ``difference=True`` adds first minus second, or with more conditions each minus the first; ``mask`` then marks
        electrodes on the last map. For crossed factors subtract two levels first with ``bp.difference``.
    uncertainty : array-like | None, optional
        Per-channel SE or SD drawn beside the mean. For subjects × channels data pass ``error='se'`` or ``'sd'``
        instead. ``method``: ``'adjacent'`` (mean beside SE; the default for papers), ``'ci'`` (lower limit, mean,
        upper limit), ``'markers'`` (ring size = SE), ``'range'`` or ``'corners'`` (two-dimensional colour),
        ``'hop'`` (bootstrap mean maps; with ``gif=`` a path, an animation is written there and the path returned).
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to the underlying topomap renderer plus post-plot options.

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    old_kind, kind = kind, validate_kind(kind, _TOPO_KINDS, "topo", kwargs)
    if kind == "electrodes":
        rois = kwargs.pop("rois", second)
        return _draw_electrodes(data, rois, ax=ax, subfig=subfig, style=style, compose=compose, **kwargs)
    by, gif = kwargs.pop("by", None), kwargs.pop("gif", None)
    if by not in (None, "time", "band"):
        raise ValueError(f"by must be 'time', 'band' or None; got {by!r}.")
    if gif is not None:
        if kwargs.pop("method", None) != "hop":
            raise ValueError(
                "gif= needs method='hop'; for maps moving through time use bp.erp.waveform_topomap(gif=...)."
            )
        return _hop_gif(data, gif, info=kwargs.pop("info", second), style=style, **kwargs)

    kwargs.update({k: v for k, v in {"ax": ax, "subfig": subfig, "cax": cax}.items() if v is not None})
    if style is not None:
        kwargs["style"] = style

    from matplotlib.axes import Axes
    import numpy as np

    t_arg = kwargs.get("times")
    is_scalar_time = isinstance(t_arg, (int, float, np.integer, np.floating)) and not isinstance(
        t_arg, (bool, np.bool_)
    )

    if isinstance(data, Axes):
        resolved = "template"
    elif kwargs.get("components") is not None:
        resolved = "table"
    elif uncertainty is not None or "error" in kwargs or "method" in kwargs:
        resolved = "uncertainty"
    elif by == "band":
        resolved = "psd"
    elif by == "time" or (t_arg is not None and not is_scalar_time and old_kind != "single"):
        resolved = "row"
    elif "band_label" in kwargs or "bands" in kwargs or (hasattr(data, "freqs") and hasattr(data, "get_data")):
        resolved = "psd"
    else:
        resolved = "single"

    post_opts = collect_post_plot_options(kwargs)
    figure = "topomap" if resolved in ("single", "row") else None
    style_ov = extract_style_overrides(
        kwargs, keep=frozenset({"cmap"}), figure=figure, takes=takes(figure) if figure else ()
    )

    with scoped_style(style_ov) as active:
        if resolved == "template":
            ax_out = _template(data, second, **kwargs)
            disp = Display(root_figure(ax_out), ax_out, kind="topomap")
            return apply_post_plot_options(disp, post_opts, active=active)

        if resolved == "uncertainty":
            import numpy as np

            if second is not None:
                import mne

                if isinstance(second, mne.Info) and "info" not in kwargs:
                    kwargs["info"] = second
                elif isinstance(second, (int, float, np.integer, np.floating)) and not isinstance(
                    second, (bool, np.bool_)
                ):
                    kwargs.setdefault("times", float(second))

            one = [data] if hasattr(data, "nave") else data
            from_people = uncertainty is None and isinstance(one, (list, tuple)) and hasattr((*one, None)[0], "nave")
            if from_people:
                kwargs.setdefault("info", one[0].info)
                data, kwargs["unit"] = _people_by_channels(one, kwargs.pop("times", None)), "uV"
            data, uncertainty = _in_microvolts(data, uncertainty, kwargs)
            method = str(kwargs.pop("method", "adjacent"))
            error_mode = str(kwargs.pop("error", "se")).strip().lower()
            if error_mode not in ("se", "sd") or (error_mode == "sd" and method != "adjacent"):
                raise ValueError(f"error must be 'se', or 'sd' with method='adjacent'; got {error_mode!r}.")
            if method != "adjacent":
                from ._render.topo_uncertainty import draw

                kwargs.pop("compose", None)
                fig, map_axes = draw(data, uncertainty, method=method, **kwargs)
                disp = Display(fig, map_axes[0], kind="topo_uncertainty")
                return apply_post_plot_options(disp, post_opts, active=active)

            prov_steps: list[dict[str, Any]] = []
            if uncertainty is None:
                arr = np.asarray(data, dtype=float)
                if arr.ndim == 2 and arr.shape[0] >= 2:
                    data = arr.mean(axis=0)
                    sd = arr.std(axis=0, ddof=1)
                    uncertainty = sd / np.sqrt(arr.shape[0]) if error_mode == "se" else sd
                    kwargs.setdefault("uncertainty_label", error_mode.upper())
                    prov_steps.append(
                        {
                            "step": f"topo_uncertainty_from_{'evoked' if from_people else 'array'}",
                            "status": "applied",
                            "params": {"n_subjects": int(arr.shape[0]), "error": error_mode},
                        }
                    )

            disp = _plot_uncertainty_direct(data, uncertainty, **kwargs)
            from ._caption import note_topomap

            note_topomap(
                data,
                info=kwargs.get("info"),
                uncertainty_label=str(kwargs.get("uncertainty_label", error_mode.upper())),
                steps=prov_steps,
            )
            if prov_steps:
                disp.fig._brainplot_provenance = {"steps": prov_steps}
            return apply_post_plot_options(disp, post_opts, active=active)

        if resolved == "psd":
            import numpy as np

            from ._adapters import extract_spectrum
            from ._render._axes import style_colorbar
            from ._render.spectral import _normalize_psd_bands, plot_psd_topomap, plot_psd_topomap_row

            fmin = kwargs.pop("fmin", None)
            fmax = kwargs.pop("fmax", None)
            bands = kwargs.pop("bands", None)
            normalize = bool(kwargs.pop("normalize", False))
            db = bool(kwargs.pop("db", False))
            picks = kwargs.pop("picks", None)
            band_label = kwargs.get("band_label")
            is_spectrum = hasattr(data, "freqs") and hasattr(data, "get_data")

            if bands is not None:
                if is_spectrum:
                    freqs_arr, psd_vals, _sem, spec_info = extract_spectrum(data, picks=picks, average_channels=False)
                    info = kwargs.pop("info", spec_info if spec_info is not None else second)
                else:
                    freqs_arr = kwargs.pop("freqs", None)
                    info = kwargs.pop("info", second)
                    psd_vals = np.asarray(data, dtype=float)
                if info is None:
                    raise ValueError("bp.topo.topomap(..., bands=...) requires info= (mne.Info).")
                if freqs_arr is None:
                    raise ValueError("bp.topo.topomap(..., bands=...) requires freqs= for array inputs.")
                if not is_spectrum and picks is not None:
                    from ._render.topomap import _picked_info

                    if psd_vals.ndim != 2 or psd_vals.shape[0] != len(info["ch_names"]):
                        raise ValueError(
                            f"psd_2d must have shape (n_channels, n_freqs) matching info ({len(info['ch_names'])}); "
                            f"got {psd_vals.shape}."
                        )
                    info, pick_idx, _ = _picked_info(info, picks, None)
                    psd_vals = psd_vals[pick_idx]
                band_items = _normalize_psd_bands(bands)
                row_title = post_opts.pop("title", None) if len(band_items) > 1 else None
                fig, row_axes = plot_psd_topomap_row(
                    freqs_arr,
                    psd_vals,
                    info,
                    bands=band_items,
                    normalize=normalize,
                    db=db,
                    **kwargs,
                )
                if row_title:
                    from ._render._axes import house_font

                    target_container = kwargs.get("subfig") or fig
                    target_container.suptitle(
                        str(row_title),
                        fontproperties=house_font(active.title_size + 0.5),
                        color=active.ink,
                    )
                fig._brainplot_provenance = {
                    "steps": [
                        {
                            "step": "topo_psd_multiband_integration",
                            "status": "applied",
                            "params": {
                                "bands": [(n, lo, hi) for n, lo, hi in band_items],
                                "normalize": normalize,
                                "db": db,
                            },
                        }
                    ]
                }
                disp = Display(fig, list(row_axes), kind="psd_topomap")
                from ._caption import note_topomap

                note_topomap(data, info=info, bands=band_items)
                return apply_post_plot_options(disp, post_opts, active=active)

            external_cax, _own_fig = prepare_axes_and_cax(kwargs, with_cax=True)

            if is_spectrum:
                freqs_arr, psd_vals, _sem, spec_info = extract_spectrum(data, picks=picks, average_channels=False)
                info = kwargs.pop("info", spec_info if spec_info is not None else second)
                if info is None:
                    raise ValueError("bp.topo.topomap(..., by='band') requires info= (mne.Info).")
                lo_f = float(freqs_arr[0]) if fmin is None else float(fmin)
                hi_f = float(freqs_arr[-1]) if fmax is None else float(fmax)
                fmask = (freqs_arr >= lo_f - 1e-12) & (freqs_arr <= hi_f + 1e-12)
                if not np.any(fmask):
                    raise ValueError(f"No frequency bins found in [{lo_f}, {hi_f}] Hz.")
                if normalize:
                    tot = np.sum(psd_vals, axis=-1)
                    tot = np.where(np.abs(tot) > 1e-30, tot, 1.0)
                    band_power = np.sum(psd_vals[:, fmask], axis=-1) / tot
                else:
                    band_power = np.mean(psd_vals[:, fmask], axis=-1)
                if db:
                    band_power = 10.0 * np.log10(np.maximum(band_power, 1e-30))
                if "band_label" not in kwargs and (fmin is not None or fmax is not None):
                    band_label = f"{lo_f:g}–{hi_f:g} Hz"
                    kwargs["band_label"] = band_label
                ax_psd = plot_psd_topomap(band_power, info, normalize=normalize, db=db, **kwargs)
                rfig = root_figure(ax_psd)
                rfig._brainplot_provenance = {
                    "steps": [
                        {
                            "step": "topo_psd_band_integration",
                            "status": "applied",
                            "params": {"fmin": lo_f, "fmax": hi_f, "normalize": normalize, "db": db},
                        }
                    ]
                }
            else:
                info = kwargs.pop("info", second)
                if info is None:
                    raise ValueError("bp.topo.topomap(..., by='band') requires info= (mne.Info).")
                if picks is not None:
                    from ._render.topomap import _picked_info

                    arr_psd = np.asarray(data, dtype=float)
                    if arr_psd.ndim not in (1, 2) or arr_psd.shape[0] != len(info["ch_names"]):
                        raise ValueError(
                            f"psd array must have first dimension matching info ({len(info['ch_names'])}); "
                            f"got {arr_psd.shape}."
                        )
                    info, pick_idx, _ = _picked_info(info, picks, None)
                    data = arr_psd[pick_idx]
                ax_psd = plot_psd_topomap(data, info, normalize=normalize, db=db, **kwargs)
                rfig = root_figure(ax_psd)

            if external_cax is not None and ax_psd.images:
                cbar_lbl = (
                    "Power (dB)"
                    if db
                    else ("Rel. Power" if normalize else (str(band_label) if band_label else "Power"))
                )
                cb = rfig.colorbar(ax_psd.images[-1], cax=external_cax)
                style_colorbar(cb, vlim=ax_psd.images[-1].get_clim(), label=cbar_lbl)

            disp = Display(rfig, ax_psd, kind="psd_topomap")
            from ._caption import note_topomap

            note_topomap(data, info=info, band_label=band_label, power=True)
            return apply_post_plot_options(disp, post_opts, active=active)

        # Normalize optional second positional argument (mne.Info or scalar time)
        if second is not None:
            import mne
            import numpy as np

            if isinstance(second, mne.Info):
                if "info" in kwargs:
                    raise TypeError("Cannot specify 'info' both positionally and by keyword.")
                kwargs["info"] = second
            elif isinstance(second, (int, float, np.integer, np.floating)) and not isinstance(second, (bool, np.bool_)):
                if "times" in kwargs:
                    raise TypeError("Cannot specify 'times' both positionally and by keyword.")
                kwargs["times"] = float(second)
            else:
                raise TypeError(
                    f"Unexpected second positional argument {second!r} in bp.topo.plot(); "
                    "pass an mne.Info or scalar time in seconds."
                )

        if resolved == "table":
            from ._render.presets import plot_topo_table

            disp = plot_topo_table(data, **kwargs)
            return apply_post_plot_options(disp, post_opts, active=active)

        if resolved == "row":
            from ._render.topomap import plot_topomap_row

            subfig_arg = kwargs.get("subfig")
            fig = plot_topomap_row(data, **kwargs)
            from ._caption import note_topomap

            note_topomap(data, info=kwargs.get("info"), times=kwargs.get("times"), windows=kwargs.get("windows"))
            if subfig_arg is not None:
                row_axes = getattr(subfig_arg, "_brainplot_map_axes", list(subfig_arg.axes))
                disp = Display(fig, list(row_axes), kind="topomap")
            else:
                disp = Display(fig, list(fig.axes), kind="topomap")
            return apply_post_plot_options(disp, post_opts, active=active)

        from ._render.topomap import plot_topomap

        ax_single = plot_topomap(data, compose=compose, **kwargs)
        from ._caption import note_topomap

        note_topomap(
            data,
            info=kwargs.get("info"),
            times=kwargs.get("times"),
            windows=kwargs.get("windows"),
            quantity=quantity,
        )
        nat_size = None
        guides = None
        if compose:
            from ._guides import ColorGuide
            from ._tokens import LAYOUT_TOKENS

            d = float(LAYOUT_TOKENS.topo_row_mm if diameter_mm is None else diameter_mm)
            nat_size = (d, d)
            guides = []
            if getattr(ax_single, "images", None):
                im = ax_single.images[0]
                unit_lbl = str(getattr(ax_single, "_brainplot_cbar_unit", "µV"))
                guides.append(
                    ColorGuide(cmap=im.get_cmap(), norm=im.norm, unit=unit_lbl, quantity=quantity or unit_lbl)
                )
        disp = Display(root_figure(ax_single), ax_single, kind="topomap", natural_size_mm=nat_size, guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


def _hop_gif(data: Any, path: Any, info: Any = None, **kwargs: Any) -> Any:
    """Write an animated hypothetical outcome plot (one bootstrap mean map per frame) and return its path."""
    from ._render.topo_uncertainty import hop_gif as write

    data, _ = _in_microvolts(data, None, kwargs)
    return write(data, path, info=info, **kwargs)


def _animate(data: Any, path: Any, **kwargs: Any) -> Any:
    """Write a GIF of the scalp map moving through time above its waveform and return the path.

    ``data`` is one Evoked (map above butterfly) or ``{name: Evoked}`` (one map per condition above their GFP curves).
    ``picks`` puts the ERP of those electrodes below instead, with ``ci`` and ``windows`` as in ``bp.erp.plot``.
    ``times`` are in seconds, every 20 ms by default; ``average`` is the window around each time.
    """
    from ._render.topo_animate import animate as write

    return write(data, path, **kwargs)


def _table(data: Any, components: Any, **kwargs: Any) -> Display:
    return plot(data, components=components, **kwargs)


def _timeseries(data: Any, times: Any, **kwargs: Any) -> Display:
    return plot(data, times=times, **kwargs)


def _draw_electrodes(
    info: Any,
    rois: Any = None,
    names: bool | str = True,
    *,
    ax: Any = None,
    subfig: Any = None,
    style: Any = None,
    compose: bool = False,
    **kwargs: Any,
) -> Display:
    """Plot scalp electrode positions and optional coloured ROI groups.

    Parameters
    ----------
    info : mne.Info | Evoked | Epochs | Raw | list of Evoked | mne.channels.DigMontage
        Object carrying sensor positions (EEG channels only; EOG/non-EEG channels are excluded).
    rois : dict[str, list[str]] | list[str] | None, optional
        Named ROI groups (drawn as filled circles in house colours with a legend) or a single
        unnamed list of channel names.
    names : bool | {'rois'}, default True
        ``True`` labels all electrodes (falling back to ROI names when too dense to fit legibly),
        ``False`` hides labels, ``'rois'`` labels only ROI electrodes.
    ax, subfig : matplotlib Axes / SubFigure, optional
        Optional target container for composition.
    style : str | Style | None, optional
        Optional style preset override.
    """
    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if style is not None:
        kwargs["style"] = style

    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs)

    with scoped_style(style_ov) as active:
        prepare_axes_and_cax(kwargs, with_cax=False)
        from ._render.electrodes import plot_electrodes

        ax_out = plot_electrodes(info, rois=rois, names=names, compose=compose, **kwargs)
        disp = Display(root_figure(ax_out), ax_out, kind="electrodes")
        return apply_post_plot_options(disp, post_opts, active=active)


__getattr__ = figure_getattr(__name__)
