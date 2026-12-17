"""Scalp topography domain namespace (``brainplot.topo`` / ``bp.topo``).

Covers single scalp topomaps, multi-timepoint topomap rows, spectral band
topomaps, uncertainty-encoded topomaps (mean + SE/SD), and framed slide
template maps::

    import brainplot as bp

    disp = bp.topo.plot(evoked, time=0.35)
    disp = bp.topo.plot(evoked, times=[0.10, 0.25, 0.40], kind="row")
    disp = bp.topo.plot(mean_uv, info=info, uncertainty=se_uv, kind="uncertainty", unit="uV")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._adapters import is_spec_input
from ._display import Display
from ._namespace import validate_kind
from ._slide_helpers import TOPO, common_sphere, shared_vmax, to_info_order
from ._slide_helpers import topomap as template

__all__ = [
    "plot",
    "template",
    "TOPO",
    "common_sphere",
    "to_info_order",
    "shared_vmax",
]

_TOPO_KINDS = ("auto", "single", "row", "psd", "uncertainty", "template")


def _root_figure(obj: Any) -> Any:
    fig = getattr(obj, "figure", obj)
    while getattr(fig, "figure", None) is not None and fig.figure is not fig:
        fig = fig.figure
    return fig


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
    """Render an adjacent mean + uncertainty (SE/SD) scalp topography pair in-process."""
    import matplotlib.pyplot as plt
    import numpy as np

    from ._render._axes import house_font
    from ._render.topomap import plot_topomap

    if info is None:
        if hasattr(data, "info"):
            info = data.info
        else:
            raise ValueError("bp.topo.plot(..., kind='uncertainty') requires info= (mne.Info).")
    if uncertainty is None:
        raise ValueError("bp.topo.plot(..., kind='uncertainty') requires uncertainty= (per-channel SE/SD array).")

    unc_arr = np.asarray(uncertainty, dtype=float)
    if unc_arr.ndim != 1 or unc_arr.size != len(info["ch_names"]):
        raise ValueError(
            f"uncertainty must be a 1-D array matching info channels ({len(info['ch_names'])}); got {unc_arr.shape}."
        )
    if not np.isfinite(unc_arr).all() or np.any(unc_arr < 0):
        raise ValueError("uncertainty values must be finite and non-negative.")

    axes = kwargs.pop("axes", None)
    subfig = kwargs.pop("subfig", None)
    if axes is not None and subfig is not None:
        raise ValueError("Cannot specify both 'axes' and 'subfig'.")
    if subfig is not None:
        from matplotlib.figure import SubFigure

        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        ax_mean, ax_unc = subfig.subplots(1, 2)
        fig = _root_figure(subfig)
    elif axes is not None:
        ax_mean, ax_unc = axes
        fig = _root_figure(ax_mean)
    else:
        fig, (ax_mean, ax_unc) = plt.subplots(1, 2, figsize=(4.8, 2.3), dpi=150, layout="constrained")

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
    ax_mean.set_title("Mean", fontproperties=house_font(8.0), pad=4)

    vmax_u = float(np.max(unc_arr)) if float(np.max(unc_arr)) > 0 else 1.0
    plot_topomap(
        unc_arr,
        info=info,
        unit=unit or "uV",
        vlim=(0.0, vmax_u),
        cmap="YlOrRd",
        ax=ax_unc,
        style=style,
    )
    ax_unc.set_title(f"Uncertainty ({uncertainty_label})", fontproperties=house_font(8.0), pad=4)
    return Display(fig, [ax_mean, ax_unc], kind="topo_uncertainty")


def plot(
    data: Any,
    second: Any = None,
    *,
    kind: str = "auto",
    show: bool | int = True,
    uncertainty: Any = None,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot scalp topographies (single map, time-series row, PSD band map, or uncertainty map).

    Parameters
    ----------
    data : mne.Evoked | array-like | matplotlib.axes.Axes | str | Path | dict
        - MNE ``Evoked`` or 1-D/2-D channel array for direct in-process rendering.
        - JSON spec path or spec ``dict`` for declarative ``erp`` topomap specs
          (including full ``uncertainty`` encodings: ``adjacent``, ``bounds``, ``bivariate``, ``hops``).
    second : mne.Info | float | None, optional
        Optional positional ``mne.Info`` (for arrays) or scalar ``time`` in seconds (for ``Evoked``).
    kind : {'auto', 'single', 'row', 'psd', 'uncertainty', 'template'}, default 'auto'
        Topomap plot variant:

        - ``'auto'``: chooses ``'uncertainty'`` if ``uncertainty`` is passed, ``'row'`` if
          ``times`` is passed, ``'psd'`` if ``band_label`` is passed, else ``'single'``.
        - ``'single'``: single scalp map (:func:`brainplot._render.topomap.plot_topomap`).
        - ``'row'``: multi-timepoint row with shared colorbar (:func:`brainplot._render.topomap.plot_topomap_row`).
        - ``'psd'``: frequency-band power topomap (:func:`brainplot._render.spectral.plot_psd_topomap`).
        - ``'uncertainty'``: adjacent mean + SE/SD scalp maps (direct mode) or declarative
          uncertainty encoding spec (spec mode).
        - ``'template'``: framed microstate template topomap on an explicit ``Axes``.
    show : bool | int, default True
        Display PNGs inline in notebooks (declarative spec mode).
    uncertainty : array-like | None, optional
        Per-channel uncertainty (SE or SD) array for ``kind='uncertainty'`` in direct mode.
    **kwargs
        Forwarded to the underlying topomap renderer.

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _TOPO_KINDS, "topo")

    if is_spec_input(data):
        return _bp._plot("erp", data, show)

    resolved = kind
    if resolved == "auto":
        if uncertainty is not None:
            resolved = "uncertainty"
        elif "times" in kwargs and kwargs["times"] is not None:
            resolved = "row"
        elif "band_label" in kwargs:
            resolved = "psd"
        else:
            resolved = "single"

    if resolved == "template":
        ax = template(data, second, **kwargs)
        return Display(_root_figure(ax), ax, kind="topomap")

    if resolved == "uncertainty":
        import numpy as np

        if second is not None:
            import mne

            if isinstance(second, mne.Info) and "info" not in kwargs:
                kwargs["info"] = second
            elif isinstance(second, (int, float, np.integer, np.floating)) and not isinstance(second, (bool, np.bool_)):
                kwargs.setdefault("time", float(second))

        error_mode = str(kwargs.pop("error", "se")).strip().lower()
        if error_mode not in ("se", "sd"):
            raise ValueError(f"error must be 'se' or 'sd'; got {error_mode!r}.")

        prov_steps: list[dict[str, Any]] = []
        if uncertainty is None:
            if (
                isinstance(data, (list, tuple))
                and len(data) >= 2
                and (type(data[0]).__module__ or "").startswith("mne")
                and "Evoked" in type(data[0]).__name__
            ):
                info_obj = kwargs.setdefault("info", data[0].info)
                t_val = kwargs.pop("time", None)
                t_win = kwargs.pop("times", None)
                ev_vecs = []
                for ev in data:
                    if t_win is not None:
                        t_arr = np.asarray(ev.times, dtype=float)
                        mask = (t_arr >= float(min(t_win)) - 1e-12) & (t_arr <= float(max(t_win)) + 1e-12)
                        vec = np.asarray(ev.data[:, mask], dtype=float).mean(axis=1)
                    elif t_val is not None:
                        t_idx = int(np.argmin(np.abs(np.asarray(ev.times, dtype=float) - float(t_val))))
                        vec = np.asarray(ev.data[:, t_idx], dtype=float)
                    else:
                        vec = np.asarray(ev.data, dtype=float).mean(axis=1)
                    ev_vecs.append(vec * 1e6)  # V -> uV
                mat = np.asarray(ev_vecs, dtype=float)  # (n_subj, n_ch)
                data = mat.mean(axis=0)
                sd = mat.std(axis=0, ddof=1)
                uncertainty = sd / np.sqrt(mat.shape[0]) if error_mode == "se" else sd
                kwargs.setdefault("unit", "uV")
                kwargs.setdefault("uncertainty_label", error_mode.upper())
                prov_steps.append(
                    {
                        "step": "topo_uncertainty_from_evoked",
                        "status": "applied",
                        "params": {"n_subjects": int(mat.shape[0]), "error": error_mode},
                    }
                )
                del info_obj
            else:
                arr = np.asarray(data, dtype=float)
                if arr.ndim == 2 and arr.shape[0] >= 2:
                    data = arr.mean(axis=0)
                    sd = arr.std(axis=0, ddof=1)
                    uncertainty = sd / np.sqrt(arr.shape[0]) if error_mode == "se" else sd
                    kwargs.setdefault("uncertainty_label", error_mode.upper())
                    prov_steps.append(
                        {
                            "step": "topo_uncertainty_from_array",
                            "status": "applied",
                            "params": {"n_subjects": int(arr.shape[0]), "error": error_mode},
                        }
                    )

        disp = _plot_uncertainty_direct(data, uncertainty, **kwargs)
        if prov_steps:
            disp.fig._brainplot_provenance = {"steps": prov_steps}
        return disp

    if resolved == "psd":
        import numpy as np

        from ._render.spectral import plot_psd_topomap

        fmin = kwargs.pop("fmin", None)
        fmax = kwargs.pop("fmax", None)
        subfig = kwargs.pop("subfig", None)
        if subfig is not None:
            from matplotlib.figure import SubFigure

            if kwargs.get("ax") is not None:
                raise ValueError("Cannot specify both 'ax' and 'subfig'.")
            if not isinstance(subfig, SubFigure):
                raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
            kwargs["ax"] = subfig.add_subplot(111)
        if hasattr(data, "freqs") and hasattr(data, "get_data") and hasattr(data, "info"):
            info = kwargs.pop("info", data.info)
            freqs_arr = np.asarray(data.freqs, dtype=float)
            psd_vals = np.asarray(data.get_data(), dtype=float)
            if psd_vals.ndim == 3:
                psd_vals = psd_vals.mean(axis=0)  # (n_ch, n_freqs)
            lo_f = float(freqs_arr[0]) if fmin is None else float(fmin)
            hi_f = float(freqs_arr[-1]) if fmax is None else float(fmax)
            fmask = (freqs_arr >= lo_f - 1e-12) & (freqs_arr <= hi_f + 1e-12)
            if not np.any(fmask):
                raise ValueError(f"No frequency bins found in [{lo_f}, {hi_f}] Hz.")
            band_power = np.mean(psd_vals[:, fmask], axis=-1)
            if "band_label" not in kwargs and (fmin is not None or fmax is not None):
                kwargs["band_label"] = f"{lo_f:g}–{hi_f:g} Hz"
            ax = plot_psd_topomap(band_power, info, **kwargs)
            root_fig = _root_figure(ax)
            root_fig._brainplot_provenance = {
                "steps": [
                    {
                        "step": "topo_psd_band_integration",
                        "status": "applied",
                        "params": {"fmin": lo_f, "fmax": hi_f},
                    }
                ]
            }
            return Display(root_fig, ax, kind="psd_topomap")

        info = kwargs.pop("info", second)
        if info is None:
            raise ValueError("bp.topo.plot(..., kind='psd') requires info= (mne.Info).")
        ax = plot_psd_topomap(data, info, **kwargs)
        return Display(_root_figure(ax), ax, kind="psd_topomap")

    # Normalize optional second positional argument (mne.Info or scalar time)
    if second is not None:
        import mne
        import numpy as np

        if isinstance(second, mne.Info):
            if "info" in kwargs:
                raise TypeError("Cannot specify 'info' both positionally and by keyword.")
            kwargs["info"] = second
        elif isinstance(second, (int, float, np.integer, np.floating)) and not isinstance(second, (bool, np.bool_)):
            if "time" in kwargs:
                raise TypeError("Cannot specify 'time' both positionally and by keyword.")
            kwargs["time"] = float(second)
        else:
            raise TypeError(
                f"Unexpected second positional argument {second!r} in bp.topo.plot(); "
                "pass an mne.Info or scalar time in seconds."
            )

    if "vmax" in kwargs and kwargs["vmax"] is not None:
        vmax = kwargs.pop("vmax")
        if "vlim" in kwargs and kwargs["vlim"] is not None:
            raise ValueError("Cannot specify both 'vmax' and 'vlim'")
        v = float(vmax)
        kwargs["vlim"] = (-v, v)

    if resolved == "row":
        if "time" in kwargs and kwargs["time"] is not None:
            raise ValueError("Cannot specify both 'time' and 'times'")
        kwargs.pop("time", None)
        from ._render.topomap import plot_topomap_row

        subfig_arg = kwargs.get("subfig")
        fig = plot_topomap_row(data, **kwargs)
        if subfig_arg is not None:
            row_axes = getattr(subfig_arg, "_brainplot_map_axes", list(subfig_arg.axes))
            return Display(fig, list(row_axes), kind="topomap")
        return Display(fig, list(fig.axes), kind="topomap")

    from ._render.topomap import plot_topomap

    ax = plot_topomap(data, **kwargs)
    return Display(_root_figure(ax), ax, kind="topomap")
