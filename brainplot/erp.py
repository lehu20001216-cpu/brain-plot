"""ERP domain namespace (``brainplot.erp`` / ``bp.erp``).

Provides waveform plotting, single-trial ERP images, exploratory overviews,
candidate window discovery, and dataset inspection under a single domain API::

    import brainplot as bp

    disp = bp.erp.plot(evoked, picks=["Cz", "Pz"])
    disp = bp.erp.plot(epochs, kind="image", picks=["Pz"])
    pngs = bp.erp.explore("explore.json")
    windows = bp.erp.find_windows("spec.json")
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._adapters import is_spec_input
from ._display import Display
from ._namespace import make_callable_namespace, validate_kind

__all__ = ["plot", "waveform", "image", "topo_grid", "explore", "find_windows", "inspect"]

_ERP_KINDS = ("waveform", "image", "explore", "combo", "topo_grid")


def _root_figure(obj: Any) -> Any:
    fig = getattr(obj, "figure", obj)
    while getattr(fig, "figure", None) is not None and fig.figure is not fig:
        fig = fig.figure
    return fig


def plot(
    data: Any,
    *,
    kind: str = "waveform",
    show: bool | int = True,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot ERP waveforms, single-trial ERP images, or declarative ERP specs.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | Mapping | array-like | str | Path | dict
        - **Direct in-process mode**: ``mne.Evoked``, ``mne.BaseEpochs``, condition
          mapping, or NumPy array. Returns a :class:`brainplot.Display`.
        - **Declarative publication mode**: JSON spec path or spec ``dict``.
          Returns a ``list[Path]`` of rendered PNG files.
    kind : {'waveform', 'image', 'explore', 'combo', 'topo_grid'}, default 'waveform'
        Plot type within the ERP domain:

        - ``'waveform'``: grand-average / condition ERP waveforms.
        - ``'image'``: single-trial ERP image (trials × time heatmap).
        - ``'topo_grid'``: 2D scalp topographic layout of multi-channel ERP waveforms.
        - ``'explore'``: exploratory channel overview (declarative spec mode).
        - ``'combo'``: declarative ERP + topography combo spec (in direct mode,
          renders a waveform and attaches topomap metadata when ``times`` is omitted).
    show : bool | int, default True
        In declarative spec mode, display PNGs inline in Jupyter (an ``int`` sets width in px).
    **kwargs
        Forwarded to the underlying renderer (e.g. ``picks``, ``times``, ``unit``,
        ``band``, ``windows``, ``polarity``, ``sort_by``, ``sigma``, ``ax``, ``style``).

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _ERP_KINDS, "erp")

    if kind == "explore":
        if not is_spec_input(data):
            raise ValueError("bp.erp.plot(..., kind='explore') expects a declarative spec path or dict.")
        return _bp._plot("erp_explore", data, show)

    if kind == "image":
        if is_spec_input(data):
            return _bp._plot("erp_image", data, show)
        from ._render.modalities import plot_erp_image

        subfig = kwargs.pop("subfig", None)
        if subfig is not None:
            from matplotlib.figure import SubFigure

            if kwargs.get("ax") is not None:
                raise ValueError("Cannot specify both 'ax' and 'subfig'.")
            if not isinstance(subfig, SubFigure):
                raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
            if kwargs.get("cax") is None:
                ax_img, cax_img = subfig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 0.055]})
                kwargs["ax"] = ax_img
                kwargs["cax"] = cax_img
            else:
                kwargs["ax"] = subfig.add_subplot(111)
        external_cax = None
        if kwargs.get("ax") is not None and kwargs.get("cax") is not None:
            from matplotlib.axes import Axes

            cand_ax = kwargs["ax"]
            cand_cax = kwargs["cax"]
            if not isinstance(cand_cax, Axes) or cand_cax is cand_ax:
                raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")
            if cand_cax.figure is not cand_ax.figure:
                if _root_figure(cand_cax) is not _root_figure(cand_ax):
                    raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")
                external_cax = kwargs.pop("cax")
        ax = plot_erp_image(data, **kwargs)
        if external_cax is not None and ax.images:
            from ._render._axes import style_colorbar

            im = ax.images[0]
            bar = _root_figure(ax).colorbar(im, cax=external_cax)
            style_colorbar(bar, vlim=im.get_clim(), label="µV")
        return Display(_root_figure(ax), ax, kind="erp_image")

    if kind == "topo_grid":
        if is_spec_input(data):
            if isinstance(data, dict):
                spec_data = dict(data)
            else:
                from ._spec.erp import read_spec

                spec_data = dict(read_spec(data))
            spec_data.setdefault("kind", "erp")
            spec_data.setdefault("layout", "topo_grid")
            spec_data.setdefault("channels", "all")
            return _bp._plot("erp", spec_data, show)
        from collections.abc import Mapping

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
            list(subfig_arg.axes) if subfig_arg is not None else ([ax_arg] if ax_arg is not None else list(fig.axes))
        )
        return Display(fig, axes_out, kind="erp")

    if is_spec_input(data):
        return _bp._plot("erp", data, show)

    from collections.abc import Mapping

    import numpy as np

    from ._render.waveform import plot_erp_waveform
    from .compute import compute_paired_or_onesample_stats, ensure_average_ref

    average_ref = bool(kwargs.pop("average_ref", False))
    force = bool(kwargs.pop("force", False))
    stat_test = kwargs.pop("stat_test", None)
    alpha = float(kwargs.pop("alpha", 0.05))
    prov_steps: list[dict[str, Any]] = []

    def _align_ref_item(item: Any) -> Any:
        if isinstance(item, list):
            return [_align_ref_item(sub) for sub in item]
        out, prov = ensure_average_ref(
            item,
            force=force,
            return_provenance=True,
        )
        prov_steps.extend(prov["steps"])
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
        picks = kwargs.get("picks")

        def _extract_subject_traces(val: Any) -> tuple[np.ndarray, np.ndarray | None]:
            if isinstance(val, list) and val and (type(val[0]).__module__ or "").startswith("mne"):
                traces = []
                ts = None
                for ev in val:
                    ev_p = ev.copy().pick(picks) if picks is not None else ev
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
        prov_steps.append(
            {
                "step": "erp_stat_test",
                "status": "applied",
                "params": {"method": method_key, "alpha": alpha},
            }
        )

        # If input was a dict of 2-D arrays (not MNE Evoked lists), convert to means + SE for plot_erp_waveform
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

    ax = plot_erp_waveform(plot_data, **kwargs)
    if stat_result is not None and stat_times is not None:
        sig_mask = np.asarray(stat_result["sig_mask"], dtype=bool)
        if sig_mask.any():
            ymin, ymax = ax.get_ylim()
            # Respect negative-up or positive-up polarity by placing bar near bottom visual edge
            y_bar = ymin + 0.04 * (ymax - ymin)
            dt = float(stat_times[1] - stat_times[0]) if stat_times.size > 1 else 0.01
            idx = np.flatnonzero(sig_mask)
            splits = np.where(np.diff(idx) > 1)[0] + 1
            for run in np.split(idx, splits):
                ax.plot(
                    [stat_times[run[0]] - 0.5 * dt, stat_times[run[-1]] + 0.5 * dt],
                    [y_bar, y_bar],
                    color="#1E293B",
                    lw=2.4,
                    solid_capstyle="butt",
                    zorder=5,
                )
        ax._brainplot_stats = stat_result
    root_fig = _root_figure(ax)
    if prov_steps:
        root_fig._brainplot_provenance = {"steps": prov_steps}
    return Display(root_fig, ax, kind="erp")


def waveform(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.erp.plot(data, kind='waveform', ...)``."""
    return plot(data, kind="waveform", show=show, **kwargs)


def image(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.erp.plot(data, kind='image', ...)``."""
    return plot(data, kind="image", show=show, **kwargs)


def topo_grid(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.erp.plot(data, kind='topo_grid', ...)``."""
    return plot(data, kind="topo_grid", show=show, **kwargs)


def explore(
    spec: str | os.PathLike[str] | dict[str, Any],
    show: bool | int = True,
    *,
    layout: str | None = None,
) -> list[Path]:
    """Render an exploratory 3 × 3 waveform grid (or 2D ``'topo_grid'``) and condition × component map overview.

    Parameters
    ----------
    spec : str | Path | dict
        Path to an ERP spec JSON or spec dictionary.
    show : bool | int, default True
        Display rendered PNGs inline in notebooks.
    layout : {'grid', 'topo_grid'} | None, optional
        Override the waveform overview layout (defaults to ``'grid'`` 3 × 3).

    Returns
    -------
    list[Path]
        Paths to the rendered PNG files.
    """
    import brainplot as _bp

    if layout is not None:
        if isinstance(spec, dict):
            spec = {**spec, "layout": layout}
        else:
            from ._spec.erp import read_spec

            loaded = dict(read_spec(spec))
            loaded["layout"] = layout
            spec = loaded
    return _bp._plot("erp_explore", spec, show)


def find_windows(spec: str | os.PathLike[str] | dict[str, Any]) -> list[dict[str, Any]]:
    """Suggest heuristic candidate ERP component windows (``brainplot erp windows``).

    Parameters
    ----------
    spec : str | Path | dict
        Path to an ERP spec JSON or spec dictionary.

    Returns
    -------
    list[dict[str, Any]]
        Candidate component windows as dictionaries (suggestions only).
    """
    import brainplot as _bp

    return _bp._run_erp_windows(spec)


def inspect(data_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Inspect an EEG data folder before writing a spec (``brainplot erp inspect``).

    Parameters
    ----------
    data_dir : str | os.PathLike
        Directory containing subject ``*-epo.fif``, ``*-ave.fif``, or ``*.set`` files.

    Returns
    -------
    dict[str, Any]
        Summary of groups, subject counts, conditions, channels, montage, and sampling rate.
    """
    import brainplot as _bp

    return _bp.inspect(data_dir)


def _legacy_call(spec_or_data: Any, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    return plot(spec_or_data, kind="waveform", show=show, **kwargs)


make_callable_namespace(__name__, _legacy_call, old_name="brainplot.erp(...)", new_target="brainplot.erp.plot(...)")
