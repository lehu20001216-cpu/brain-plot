"""ERP domain namespace (``brainplot.erp`` / ``bp.erp``).

Provides grand-average waveforms, single-trial ERP images, 2-D scalp topographic
waveform grids, and joint butterfly + peak topomap figures under a single clean API::

    import brainplot as bp

    disp = bp.erp.plot(evoked, picks=["Cz", "Pz"])
    disp = bp.erp.joint(evoked)
    disp = bp.erp.image(epochs, picks=["Pz"])
    disp = bp.erp.topo_grid(evoked)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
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

__all__ = ["plot", "waveform", "image", "topo_grid", "joint"]

_ERP_KINDS = ("waveform", "image", "topo_grid", "joint", "combo")


def plot(
    data: Any,
    *,
    kind: str = "waveform",
    picks: str | Sequence[str] | None = None,
    times: Any = None,
    unit: str | None = None,
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot ERP waveforms, single-trial ERP images, scalp topo grids, or joint butterfly + topomaps.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | Mapping | np.ndarray
        Preprocessed MNE object, condition mapping, or NumPy array.
    kind : {'waveform', 'image', 'topo_grid', 'joint', 'combo'}, default 'waveform'
        Plot type within the ERP domain:

        - ``'waveform'``: grand-average / condition ERP waveforms.
        - ``'image'``: single-trial ERP image (trials × time heatmap).
        - ``'topo_grid'``: 2-D scalp topographic layout of multi-channel ERP waveforms.
        - ``'joint'`` / ``'combo'``: butterfly + GFP trace with peak scalp topomaps and callout lines.
    picks : str | sequence of str | None, optional
        Channel selection forwarded to MNE objects.
    times : array-like | None, optional
        Time vector in seconds (for arrays) or topomap latencies in seconds (for ``kind='joint'``).
    unit : str | None, optional
        Voltage unit for array inputs (``'V'``, ``'mV'``, ``'uV'``).
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Additional renderer options (e.g. ``band``, ``windows``, ``polarity``,
        ``sort_by``, ``sigma``, ``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``,
        ``caption``, ``save``).

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    validate_kind(kind, _ERP_KINDS, "erp")

    if picks is not None:
        kwargs["picks"] = picks
    if times is not None:
        kwargs["times"] = times
    if unit is not None:
        kwargs["unit"] = unit
    if ax is not None:
        kwargs["ax"] = ax
    if subfig is not None:
        kwargs["subfig"] = subfig
    if cax is not None:
        kwargs["cax"] = cax
    if style is not None:
        kwargs["style"] = style

    if kind in ("joint", "combo"):
        post_opts = collect_post_plot_options(kwargs)
        joint_title = post_opts.pop("title", None)
        style_ov = extract_style_overrides(kwargs, keep=frozenset({"polarity", "cmap"}))
        with scoped_style(style_ov) as active:
            from ._render.joint import plot_erp_joint

            fig = plot_erp_joint(data, title=joint_title, **kwargs)
            bf_ax = getattr(fig, "_brainplot_butterfly_ax", None)
            all_axes = list(fig.axes)
            axes_arg = [bf_ax, *[a for a in all_axes if a is not bf_ax]] if bf_ax is not None else all_axes
            disp = Display(fig, axes_arg, kind="erp_joint")
            return apply_post_plot_options(disp, post_opts, active=active)

    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"polarity", "cmap"}))

    with scoped_style(style_ov) as active:
        if kind == "image":
            from ._render._axes import style_colorbar
            from ._render.modalities import plot_erp_image

            external_cax, own_fig = prepare_axes_and_cax(kwargs, with_cax=True)
            ax_out = plot_erp_image(data, **kwargs)
            if external_cax is not None and ax_out.images:
                im = ax_out.images[0]
                bar = root_figure(ax_out).colorbar(im, cax=external_cax)
                style_colorbar(bar, vlim=im.get_clim(), label="µV")
            elif own_fig and active.name != "legacy" and ax_out.images:
                im = ax_out.images[0]
                bar = root_figure(ax_out).colorbar(im, ax=ax_out, fraction=0.055, pad=0.04)
                style_colorbar(bar, vlim=im.get_clim(), label="µV")
            disp = Display(root_figure(ax_out), ax_out, kind="erp_image")
            return apply_post_plot_options(disp, post_opts, active=active)

        if kind == "topo_grid":
            from ._render.waveform import plot_erp_topo_grid
            from .compute import ensure_average_ref

            average_ref = bool(kwargs.pop("average_ref", False))
            force = bool(kwargs.pop("force", False))
            subfig_arg = kwargs.get("subfig")
            ax_arg = kwargs.get("ax")
            prov_steps: list[dict[str, Any]] = []

            def _align_topo_ref(item: Any) -> Any:
                if isinstance(item, list):
                    return [_align_topo_ref(sub) for sub in item]
                out, prov = ensure_average_ref(item, force=force, return_provenance=True)
                prov_steps.extend(prov["steps"])
                return out

            plot_data = data
            if average_ref:
                if isinstance(data, Mapping):
                    plot_data = {k: _align_topo_ref(v) for k, v in data.items()}
                else:
                    plot_data = _align_topo_ref(data)
            fig = plot_erp_topo_grid(plot_data, **kwargs)
            if prov_steps:
                fig._brainplot_provenance = {"steps": prov_steps}
            axes_out = (
                list(subfig_arg.axes)
                if subfig_arg is not None
                else ([ax_arg] if ax_arg is not None else list(fig.axes))
            )
            disp = Display(fig, axes_out, kind="erp")
            return apply_post_plot_options(disp, post_opts, active=active)

        # kind == "waveform"
        import numpy as np

        from ._render.waveform import plot_erp_waveform
        from .compute import compute_paired_or_onesample_stats, ensure_average_ref

        average_ref = bool(kwargs.pop("average_ref", False))
        force = bool(kwargs.pop("force", False))
        stat_test = kwargs.pop("stat_test", None)
        alpha = float(kwargs.pop("alpha", 0.05))
        prov_steps_wf: list[dict[str, Any]] = []

        def _align_ref_item(item: Any) -> Any:
            if isinstance(item, list):
                return [_align_ref_item(sub) for sub in item]
            out, prov = ensure_average_ref(item, force=force, return_provenance=True)
            prov_steps_wf.extend(prov["steps"])
            return out

        plot_data = data
        if average_ref:
            if isinstance(data, Mapping):
                plot_data = {k: _align_ref_item(v) for k, v in data.items()}
            else:
                plot_data = _align_ref_item(data)

        stat_result = None
        stat_times = None
        if stat_test is not None:
            if not isinstance(plot_data, Mapping) or len(plot_data) != 2:
                raise ValueError(
                    "stat_test in bp.erp.plot() requires a 2-condition dict of subject Evoked lists or 2-D arrays."
                )
            cond_names = list(plot_data.keys())
            cond_vals = [plot_data[c] for c in cond_names]
            picks_arg = kwargs.get("picks")

            def _extract_subject_traces(val: Any) -> tuple[np.ndarray, np.ndarray | None]:
                if isinstance(val, list) and val and (type(val[0]).__module__ or "").startswith("mne"):
                    traces = []
                    ts = None
                    for ev in val:
                        ev_p = ev.copy().pick(picks_arg) if picks_arg is not None else ev
                        traces.append(np.asarray(ev_p.data, dtype=float).mean(axis=0))
                        if ts is None:
                            ts = np.asarray(ev_p.times, dtype=float)
                    return np.asarray(traces, dtype=float), ts
                arr = np.asarray(val, dtype=float)
                if arr.ndim != 2:
                    raise ValueError(
                        "Each condition for stat_test must be a list of Evoked or a 2-D (n_subj, n_times) array."
                    )
                return arr, (np.asarray(kwargs["times"], dtype=float) if "times" in kwargs else None)

            arr_a, ts_a = _extract_subject_traces(cond_vals[0])
            arr_b, _ = _extract_subject_traces(cond_vals[1])
            stat_times = ts_a
            method_key = "fdr" if str(stat_test).strip().lower() == "fdr" else "none"
            stat_result = compute_paired_or_onesample_stats(arr_a, arr_b, method=method_key, alpha=alpha)
            prov_steps_wf.append(
                {
                    "step": "erp_stat_test",
                    "status": "applied",
                    "params": {"method": method_key, "alpha": alpha},
                }
            )

            if not (
                isinstance(cond_vals[0], list)
                and cond_vals[0]
                and (type(cond_vals[0][0]).__module__ or "").startswith("mne")
            ):
                means = np.vstack([arr_a.mean(axis=0), arr_b.mean(axis=0)])
                if kwargs.get("band") is None and arr_a.shape[0] >= 2 and arr_b.shape[0] >= 2:
                    sems = np.vstack(
                        [
                            arr_a.std(axis=0, ddof=1) / np.sqrt(arr_a.shape[0]),
                            arr_b.std(axis=0, ddof=1) / np.sqrt(arr_b.shape[0]),
                        ]
                    )
                    kwargs["band"] = sems
                kwargs.setdefault("labels", cond_names)
                kwargs.setdefault("unit", "uV")
                plot_data = means

        prepare_axes_and_cax(kwargs, with_cax=False)
        ax_wf = plot_erp_waveform(plot_data, **kwargs)
        if stat_result is not None and stat_times is not None:
            sig_mask = np.asarray(stat_result["sig_mask"], dtype=bool)
            if sig_mask.any():
                ymin, ymax = ax_wf.get_ylim()
                y_bar = ymin + 0.04 * (ymax - ymin)
                dt = float(stat_times[1] - stat_times[0]) if stat_times.size > 1 else 0.01
                idx = np.flatnonzero(sig_mask)
                splits = np.where(np.diff(idx) > 1)[0] + 1
                for run in np.split(idx, splits):
                    ax_wf.plot(
                        [stat_times[run[0]] - 0.5 * dt, stat_times[run[-1]] + 0.5 * dt],
                        [y_bar, y_bar],
                        color=active.ink,
                        lw=2.4,
                        solid_capstyle="butt",
                        zorder=5,
                    )
            ax_wf._brainplot_stats = stat_result
        rfig = root_figure(ax_wf)
        if prov_steps_wf:
            rfig._brainplot_provenance = {"steps": prov_steps_wf}
        disp = Display(rfig, ax_wf, kind="erp")
        return apply_post_plot_options(disp, post_opts, active=active)


def waveform(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.erp.plot(data, kind='waveform', ...)``."""
    return plot(data, kind="waveform", **kwargs)


def image(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.erp.plot(data, kind='image', ...)``."""
    return plot(data, kind="image", **kwargs)


def topo_grid(data: Any, **kwargs: Any) -> Display:
    """Convenience wrapper for ``bp.erp.plot(data, kind='topo_grid', ...)``."""
    return plot(data, kind="topo_grid", **kwargs)


def joint(
    data: Any,
    *,
    times: Sequence[float] | float | str | None = None,
    picks: str | Sequence[str] | None = None,
    n_peaks: int = 3,
    show_gfp: bool = True,
    **kwargs: Any,
) -> Display:
    """Plot an ERP butterfly + GFP trace with peak scalp topomaps and callout leader lines.

    Parameters
    ----------
    data : mne.Evoked | np.ndarray
        Preprocessed ``mne.Evoked`` or 2-D ``(n_channels, n_times)`` array (with ``info``,
        ``times``, and ``unit``).
    times : sequence of float | float | 'peaks' | None, optional
        Topomap latencies in seconds (auto-detects GFP peaks when ``None``).
    picks : str | sequence of str | None, optional
        Optional channel selection.
    n_peaks : int, default 3
        Number of GFP peaks to auto-detect when ``times`` is None.
    show_gfp : bool, default True
        Overlay the GFP envelope on the butterfly trace.
    **kwargs
        Additional options forwarded to :func:`brainplot._render.joint.plot_erp_joint`
        and post-plot options (``title``, ``caption``, ``save``, ``style``, etc.).

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the joint ERP figure.
    """
    return plot(data, kind="joint", times=times, picks=picks, n_peaks=n_peaks, show_gfp=show_gfp, **kwargs)
