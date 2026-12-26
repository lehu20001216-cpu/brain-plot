"""ERP domain namespace (``brainplot.erp`` / ``bp.erp``).

Single figures: ``waveform``, ``difference``, ``butterfly``, ``gfp``, ``erpimage``. Combined figures are named by the
single figures they hold: ``waveform_topomap``, ``butterfly_topomap``, ``erpimage_waveform``::

    import brainplot as bp

    disp = bp.erp.waveform(evoked, picks=["Cz", "Pz"])
    disp = bp.erp.waveform(evoked, by="electrode")
    disp = bp.erp.butterfly_topomap(evoked)
    disp = bp.erp.erpimage_waveform(epochs, picks=["Pz"])
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

from ._display import Display
from ._house import MM
from ._namespace import FIGURES, figure_getattr, validate_kind
from ._parts import size_in
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    draw_combined,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)
from ._signature import takes

__all__ = ["plot"]

_ERP_KINDS = FIGURES["erp"]


def image_kind(kwargs: Mapping[str, Any]) -> str:
    """The heatmap alone when it is asked to fill one Axes or to leave the average out, else heatmap + waveform."""
    return "erpimage" if kwargs.get("ax") is not None or not kwargs.get("bottom_erp", True) else "erpimage_waveform"


def _apply_average_ref(data: Any, *, force: bool) -> tuple[Any, list[dict[str, Any]]]:
    """Align average reference across a single recording, list, or mapping."""
    from .compute import ensure_average_ref

    prov_steps: list[dict[str, Any]] = []

    def _align(item: Any) -> Any:
        if isinstance(item, list):
            return [_align(sub) for sub in item]
        out, prov = ensure_average_ref(item, force=force, return_provenance=True)
        prov_steps.extend(prov["steps"])
        return out

    if isinstance(data, Mapping):
        return {k: _align(v) for k, v in data.items()}, prov_steps
    return _align(data), prov_steps


def _compute_waveform_stat_test(
    plot_data: Any, *, stat_method: str, alpha: float, kwargs: dict[str, Any], morey: float = 1.0
) -> tuple[Any, dict[str, Any], Any, dict[str, Any]]:
    """Run paired/one-sample waveform stats and prepare array summary inputs when needed.

    ``morey``: the factor by which ``within=`` stretched the spread of ``plot_data``; the test takes it out again.
    """
    import numpy as np

    from .compute import compute_paired_or_onesample_stats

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
            raise ValueError("Each condition for stat_test must be a list of Evoked or a 2-D (n_subj, n_times) array.")
        return arr, (np.asarray(kwargs["times"], dtype=float) if "times" in kwargs else None)

    arr_a, ts_a = _extract_subject_traces(cond_vals[0])
    arr_b, _ = _extract_subject_traces(cond_vals[1])
    own_a, own_b = (a.mean(axis=0) + (a - a.mean(axis=0)) / morey for a in (arr_a, arr_b))
    stat_result = compute_paired_or_onesample_stats(own_a, own_b, method=stat_method, alpha=alpha)
    prov_step = {"step": "erp_stat_test", "status": "applied", "params": {"method": stat_method, "alpha": alpha}}

    if not (
        isinstance(cond_vals[0], list) and cond_vals[0] and (type(cond_vals[0][0]).__module__ or "").startswith("mne")
    ):
        means = np.vstack([arr_a.mean(axis=0), arr_b.mean(axis=0)])
        if kwargs.get("ci") is None and arr_a.shape[0] >= 2 and arr_b.shape[0] >= 2:
            sems = np.vstack(
                [
                    arr_a.std(axis=0, ddof=1) / np.sqrt(arr_a.shape[0]),
                    arr_b.std(axis=0, ddof=1) / np.sqrt(arr_b.shape[0]),
                ]
            )
            kwargs["ci"] = sems
        kwargs.setdefault("labels", cond_names)
        kwargs.setdefault("unit", "uV")
        plot_data = means
    return plot_data, stat_result, ts_a, prov_step


def _draw_stat_sig_bars(ax_wf: Any, stat_result: dict[str, Any], stat_times: Any, active: Any) -> None:
    import numpy as np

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


def _level(alpha: Any) -> float:
    return 0.05 if alpha is None else float(alpha)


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
    compose: bool = False,
    **kwargs: Any,
) -> Display:
    """Plot any ERP figure; ``kind`` is the figure's name.

    Parameters
    ----------
    data : mne.Evoked | mne.BaseEpochs | Mapping | np.ndarray
        Preprocessed MNE object, condition mapping, or NumPy array.
    kind : str, default 'waveform'
        - ``'waveform'``: grand-average / condition ERP waveforms; ``by='electrode'`` places one per scalp position.
        - ``'difference'``: difference waves, ``{name: (n_subjects, n_times)}`` with ``times``.
        - ``'butterfly'``: every channel as one trace.
        - ``'gfp'``: global field power of one Evoked (state colours optional), or one curve per name for
          ``{name: (n_subjects, n_times)}``.
        - ``'erpimage'``: single trials × time heatmap.
        - ``'erpimage_waveform'``: that heatmap above the average waveform.
        - ``'waveform_topomap'``: waveforms beside their scalp maps.
        - ``'waveform_topomap_bar'``: waveforms, scalp maps, and per-component amplitude bars.
        - ``'butterfly_topomap'``: butterfly + GFP with scalp maps at the peaks (``'joint'`` works too).
    picks : str | sequence of str | None, optional
        Channel selection forwarded to MNE objects.
    times : array-like | None, optional
        Time vector in seconds (for arrays) or topomap latencies in seconds (for ``kind='butterfly_topomap'``).
    unit : str | None, optional
        Voltage unit for array inputs (``'V'``, ``'mV'``, ``'uV'``).
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Additional renderer options (e.g. ``ci``, ``windows``, ``invert_y``,
        ``sort_by``, ``sigma``, ``title``, ``xlabel``, ``ylabel``, ``xlim``, ``ylim``,
        ``caption``, ``save``).

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    is_combo_mapping = isinstance(data, Mapping) and (
        "map_placement" in kwargs
        or "window" in kwargs
        or "windows" in kwargs
        or (bool(data) and isinstance(next(iter(data.values())), Mapping))
    )
    old_means = {"image": image_kind({"ax": ax, **kwargs})}
    if not is_combo_mapping:
        old_means["combo"] = "butterfly_topomap"
    kind = validate_kind(kind, _ERP_KINDS, "erp", kwargs, old_means=old_means)
    by = kwargs.pop("by", None)
    if by not in (None, "electrode") or (by and kind != "waveform"):
        raise ValueError(f"by={by!r} is not available for kind={kind!r}; use kind='waveform' with by='electrode'.")
    if kind in ("erpimage_waveform", "butterfly_topomap") and not ax is subfig is cax is None:
        singles = " and ".join(kind.split("_"))
        raise ValueError(f"{kind} makes its own figure; to fill axes of yours, draw {singles} into them.")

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

    if kind == "difference":
        return _draw_difference(data, compose=compose, **kwargs)
    if kind == "gfp" and isinstance(data, Mapping):
        return _draw_gfp_mapping(data, **kwargs)

    if kind == "gfp":
        from . import microstate

        return microstate.plot(data, kind="gfp", **kwargs)

    if kind == "butterfly":
        from ._render.microstate import plot_butterfly

        kwargs.pop("compose", None)  # accepted so every panel is called alike
        post_opts = collect_post_plot_options(kwargs)
        with scoped_style(extract_style_overrides(kwargs, figure="butterfly")) as active:
            prepare_axes_and_cax(kwargs, with_cax=False)
            ax_bf = plot_butterfly(data, **kwargs)
            if active.polarity == "negative_up":
                ax_bf.invert_yaxis()
            from ._caption import note_butterfly

            note_butterfly(data, kwargs, active, maps=False)
            disp = Display(root_figure(ax_bf), ax_bf, kind="microstate")
            return apply_post_plot_options(disp, post_opts, active=active)

    if kind in ("erpimage", "erpimage_waveform") and isinstance(kwargs.get("sort_by"), str):
        data = _sort_by_column(data, kwargs)

    if kind == "erpimage_waveform":
        from ._render.presets import plot_erpimage_waveform

        draw = partial(plot_erpimage_waveform, xlabel=kwargs.pop("xlabel", None))  # names the axis below both panels
        return draw_combined(kind, draw, data, **kwargs)

    if kind == "waveform_topomap":
        return _waveform_topomap(data, **kwargs)

    if kind == "waveform_topomap_bar":
        return _waveform_topomap_bar(data, **kwargs)

    if kind == "butterfly_topomap":
        post_opts = collect_post_plot_options(kwargs)
        joint_title = post_opts.pop("title", None)
        style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}), figure=kind, takes=takes(kind))
        with scoped_style(style_ov) as active:
            from ._render.joint import plot_erp_joint

            fig = plot_erp_joint(data, title=joint_title, ylim=post_opts.pop("ylim", None), **kwargs)
            from ._caption import note_butterfly

            note_butterfly(data, kwargs, active, maps=True)
            disp = Display(fig, fig._brainplot_joint_axes, kind="erp_joint")
            return apply_post_plot_options(disp, post_opts, active=active)

    morey = kwargs.pop("_morey", 1.0)
    post_opts = collect_post_plot_options(kwargs)
    figure = kind if by is None else None
    if kwargs.get("colorbar") is False:
        kwargs["show_colorbar"] = False  # the layout leaves no room for it
    style_ov = extract_style_overrides(
        kwargs,
        keep=frozenset({"cmap"}),
        figure=figure,
        takes=takes(figure) if figure == "waveform" else (),
    )

    with scoped_style(style_ov) as active:
        if kind == "erpimage":
            kwargs.pop("bottom_erp", None)  # of the old kind="image"
            from ._guides import mappable_guides
            from ._render._axes import style_colorbar
            from ._render.modalities import plot_erp_image

            colorbar = bool(kwargs.pop("colorbar", True) and kwargs.pop("show_colorbar", True))
            if not any(kwargs.get(k) is not None for k in ("ax", "subfig", "cax")):
                kwargs |= _image_axes(colorbar)
            external_cax, _ = prepare_axes_and_cax(kwargs, with_cax=colorbar)
            ax_img = plot_erp_image(data, **kwargs)
            from ._caption import note_erp_image

            note_erp_image(data, kwargs)
            ax_img._brainplot_colorbar_optional = not colorbar
            unit_name = "a.u." if unit in ("a.u.", "au") else "µV"
            image = ax_img.images[0]
            if external_cax is not None:
                bar = root_figure(ax_img).colorbar(image, cax=external_cax)
                style_colorbar(bar, vlim=image.get_clim(), label=unit_name)
            guides = mappable_guides(ax_img.images, unit_name)
            disp = Display(root_figure(ax_img), ax_img, kind="erp_image", guides=guides)
            return apply_post_plot_options(disp, post_opts, active=active)

        if by == "electrode":
            from ._render.waveform import plot_erp_topo_grid

            average_ref = bool(kwargs.pop("average_ref", False))
            force = bool(kwargs.pop("force", False))
            subfig_arg = kwargs.get("subfig")
            ax_arg = kwargs.get("ax")
            plot_data, prov_steps = _apply_average_ref(data, force=force) if average_ref else (data, [])
            shared = {k: post_opts.pop(k) for k in ("title", "xlim", "ylim") if k in post_opts}
            fig = plot_erp_topo_grid(plot_data, **shared, **kwargs)
            from ._caption import note_curves

            note_curves(None, data, kwargs, active, average_ref=average_ref, by_electrode=True)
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
        from ._render.waveform import plot_erp_waveform
        from .compute import resolve_stat_test

        average_ref = bool(kwargs.pop("average_ref", False))
        force = bool(kwargs.pop("force", False))
        stat_method = resolve_stat_test(kwargs.pop("stat_test", None))
        alpha = _level(kwargs.pop("alpha", None))
        plot_data, prov_steps_wf = _apply_average_ref(data, force=force) if average_ref else (data, [])

        stat_result = stat_times = None
        if stat_method is not None:
            plot_data, stat_result, stat_times, prov_step = _compute_waveform_stat_test(
                plot_data, stat_method=stat_method, alpha=alpha, kwargs=kwargs, morey=morey
            )
            prov_steps_wf.append(prov_step)

        prepare_axes_and_cax(kwargs, with_cax=False)
        if post_opts.get("ylim") is not None:
            kwargs["ylim"] = post_opts["ylim"]  # ticks must follow the requested range, not this panel's data
        ax_wf = plot_erp_waveform(plot_data, compose=compose, alpha=alpha, **kwargs)
        from ._caption import note_curves

        note_curves(ax_wf, data, kwargs, active, average_ref=average_ref, stat_method=stat_method, alpha=alpha)
        if stat_result is not None and stat_times is not None:
            _draw_stat_sig_bars(ax_wf, stat_result, stat_times, active)
        rfig = root_figure(ax_wf)
        if prov_steps_wf:
            rfig._brainplot_provenance = {"steps": prov_steps_wf}
        nat_size = None
        guides = None
        if compose:
            from ._guides import extract_legend_guide
            from ._tokens import LAYOUT_TOKENS

            nat_size = (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)
            lg = extract_legend_guide(ax_wf)
            guides = [lg] if lg is not None else []
        disp = Display(rfig, ax_wf, kind="erp", natural_size_mm=nat_size, guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


def joint(data: Any, **kwargs: Any) -> Display:
    """The name MNE users look for: :func:`butterfly_topomap`."""
    return plot(data, kind="butterfly_topomap", **kwargs)


def _subtract_evoked(ev_a: Any, ev_b: Any, name_a: str, name_b: str, *, subj_idx: int | None = None) -> Any:
    """Return a copy of *ev_a* with ``ev_a.data - ev_b.data``, checking channels, times, and bads match."""
    import numpy as np

    where = f" (subject {subj_idx})" if subj_idx is not None else ""
    if list(ev_a.ch_names) != list(ev_b.ch_names):
        if set(ev_a.ch_names) == set(ev_b.ch_names):
            raise ValueError(
                f"bp.erp.difference(): channel order of {name_a!r} and {name_b!r}{where} does not match; "
                f"reorder with ev.reorder_channels({list(ev_a.ch_names)!r})."
            )
        only_a = sorted(set(ev_a.ch_names) - set(ev_b.ch_names))
        only_b = sorted(set(ev_b.ch_names) - set(ev_a.ch_names))
        raise ValueError(
            f"bp.erp.difference(): channels of {name_a!r} and {name_b!r}{where} do not match "
            f"(only in {name_a!r}: {only_a}, only in {name_b!r}: {only_b})."
        )
    if ev_a.times.shape != ev_b.times.shape or not np.allclose(ev_a.times, ev_b.times, atol=1e-9):
        raise ValueError(
            f"bp.erp.difference(): time grids of {name_a!r} and {name_b!r}{where} do not match "
            f"({name_a!r}: {ev_a.times[0]:g}..{ev_a.times[-1]:g} s, {ev_a.times.size} samples; "
            f"{name_b!r}: {ev_b.times[0]:g}..{ev_b.times[-1]:g} s, {ev_b.times.size} samples)."
        )
    bads_a = set(ev_a.info.get("bads") or [])
    bads_b = set(ev_b.info.get("bads") or [])
    if bads_a != bads_b:
        diff_bads = sorted(bads_a ^ bads_b)
        raise ValueError(
            f"bp.erp.difference(): bad channels of {name_a!r} and {name_b!r}{where} do not match "
            f"({name_a!r}: {sorted(bads_a)}, {name_b!r}: {sorted(bads_b)}; differing: {diff_bads}). "
            "Interpolate bad channels or align info['bads'] in both conditions."
        )
    diff = ev_a.copy()
    diff.data = np.asarray(ev_a.data, dtype=float) - np.asarray(ev_b.data, dtype=float)
    return diff


def _is_mne_obj(obj: Any) -> bool:
    return (type(obj).__module__ or "").split(".", 1)[0] == "mne"


def _draw_difference(data: Any, *, compose: bool = False, **kwargs: Any) -> Display:
    """Draw difference waves from MNE Evoked(s), a 2-condition Evoked dict, a difference table, or raw arrays."""
    from ._inputs import check_flat_evoked_dict
    from ._masks import check_volts_array

    from_table, roi_label = bool(kwargs.pop("_from_table", False)), kwargs.pop("roi_label", True)
    check_flat_evoked_dict(data, "bp.erp.difference")
    first_val = next(iter(data.values()), None) if isinstance(data, Mapping) else data
    first_item = first_val[0] if isinstance(first_val, list) and first_val else first_val
    is_mne = _is_mne_obj(first_item)

    if is_mne:
        diff_label: str | None = None
        plot_data = data
        if from_table and isinstance(data, list) and data and _is_mne_obj(data[0]):
            plot_data = {getattr(data[0], "comment", "") or "Difference": data}
        elif isinstance(data, Mapping) and not from_table:
            if len(data) != 2:
                names = list(data)
                raise ValueError(
                    f"bp.erp.difference() with a dict of Evoked objects expects 2 conditions (first minus second); "
                    f"got {len(data)} ({names}).\n"
                    '  Pass two conditions: bp.erp.difference({"Face": ev_a, "Car": ev_b}, picks="Pz")\n'
                    '  Or from a table: bp.erp.difference(bp.difference(table, condition=("Face", "Car")), picks="Pz")'
                )
            (name_a, val_a), (name_b, val_b) = list(data.items())
            diff_label = f"{name_a} − {name_b}"
            if isinstance(val_a, list) and isinstance(val_b, list):
                if len(val_a) != len(val_b):
                    raise ValueError(
                        f"bp.erp.difference(): {name_a!r} has {len(val_a)} subjects and {name_b!r} has {len(val_b)}."
                    )
                plot_data = {
                    diff_label: [
                        _subtract_evoked(a, b, name_a, name_b, subj_idx=i) for i, (a, b) in enumerate(zip(val_a, val_b))
                    ]
                }
            else:
                plot_data = _subtract_evoked(val_a, val_b, name_a, name_b)

        post_opts = collect_post_plot_options(kwargs)
        post_opts.setdefault("ylabel", "Difference (µV)")
        style_ov = extract_style_overrides(
            kwargs, keep=frozenset({"cmap"}), figure="difference", takes=takes("difference")
        )
        with scoped_style(style_ov) as active:
            from ._parts import part_looks
            from ._render._axes import styled_legend
            from ._render.waveform import plot_erp_waveform

            prepare_axes_and_cax(kwargs, with_cax=False)
            if post_opts.get("ylim") is not None:
                kwargs["ylim"] = post_opts["ylim"]
            if diff_label is not None and not isinstance(plot_data, Mapping):
                kwargs.setdefault("labels", [diff_label])
            ax_wf = plot_erp_waveform(plot_data, compose=compose, roi_label=roi_label, **kwargs)
            from ._caption import note_curves

            named = {"labels": [diff_label]} if diff_label is not None else {}
            note_curves(ax_wf, plot_data, kwargs, active, is_difference=True, **named)
            if diff_label is not None and not compose and ax_wf.get_legend() is None:
                key = part_looks("waveform", active)("legend")
                if key is not None:
                    styled_legend(ax_wf, active, key, labelspacing=0.25)
            rfig = root_figure(ax_wf)
            nat_size = None
            guides = None
            if compose:
                from ._guides import extract_legend_guide
                from ._tokens import LAYOUT_TOKENS

                nat_size = (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)
                lg = extract_legend_guide(ax_wf)
                guides = [lg] if lg is not None else []
            disp = Display(rfig, ax_wf, kind="erp", natural_size_mm=nat_size, guides=guides)
            return apply_post_plot_options(disp, post_opts, active=active)

    unit = kwargs.pop("unit", None)
    data = check_volts_array(data, unit, caller="bp.erp.difference")
    kwargs.setdefault("ylabel", "Difference (µV)")
    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}), figure="difference", takes=takes("difference"))
    with scoped_style(style_ov) as active:
        from ._render.group_panels import plot_timecourse

        prepare_axes_and_cax(kwargs, with_cax=False)
        ax_out = plot_timecourse(data, **kwargs)
        from ._caption import note_curves

        note_curves(ax_out, data, kwargs, active, is_difference=True)
        rfig = root_figure(ax_out)
        nat_size = None
        guides = None
        if compose:
            from ._guides import extract_legend_guide
            from ._tokens import LAYOUT_TOKENS

            nat_size = (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)
            lg = extract_legend_guide(ax_out)
            guides = [lg] if lg is not None else []
        disp = Display(rfig, ax_out, kind="stats", natural_size_mm=nat_size, guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


def _draw_gfp_mapping(data: Mapping[str, Any], **kwargs: Any) -> Display:
    """Draw one GFP curve per condition for a mapping of Evokeds or precomputed GFP arrays."""
    unit, adjusted = kwargs.pop("unit", None), kwargs.pop("_within_curves", {})
    data_curves, times = _gfp_curves(data, kwargs.get("times"), unit=unit)
    data_curves |= adjusted
    kwargs["times"] = times
    kwargs.setdefault("ylabel", "GFP (µV)")
    kwargs.pop("compose", None)
    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}), figure="gfp")
    with scoped_style(style_ov) as active:
        from ._render.group_panels import plot_timecourse

        prepare_axes_and_cax(kwargs, with_cax=False)
        ax_out = plot_timecourse(data_curves, **kwargs)
        from ._caption import note_curves

        note_curves(ax_out, data, kwargs, active, is_gfp=True)
        disp = Display(root_figure(ax_out), ax_out, kind="stats")
        return apply_post_plot_options(disp, post_opts, active=active)


def _gfp_curves(data: Mapping[str, Any], times: Any, *, unit: str | None = None) -> tuple[dict[str, Any], Any]:
    """GFP in µV of each ``Evoked``, or one row per subject of a list of them; curves pass through."""
    import numpy as np

    from ._masks import check_volts_array
    from ._render.microstate import _amplitudes

    out = {}
    for name, value in data.items():
        group = value if isinstance(value, (list, tuple)) else [value]
        if not all(hasattr(ev, "info") for ev in group):
            out[name] = check_volts_array(value, unit, caller="bp.erp.gfp")
            continue
        curves = []
        for ev in group:
            times, amplitude = _amplitudes(ev, None, None, None, None, None, allow_trace=False)
            if len(amplitude) < 2:
                raise ValueError(f"GFP is the spread over channels and needs at least two; {name!r} has one.")
            curves.append(amplitude.std(axis=0))
        out[name] = np.array(curves) if group is value else curves[0]
    return out, times


def _waveform_topomap(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    combine: str | None = None,
    windows: Sequence[tuple[Any, ...]] | tuple[float, float] | None = None,
    component: str | None = None,
    mask_window: Any = None,
    mask_title: Any = None,
    map_placement: str | None = None,
    overlay: str | None = None,
    cond_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    linestyles: Sequence[Any] | Mapping[str, Any] | None = None,
    xlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    gif: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot ERP waveforms beside their scalp maps (condition × group).

    Parameters
    ----------
    data : Mapping
        ``{group: {cond_key: mne.Evoked}}`` or single-group ``{cond_key: mne.Evoked}``.
    picks : str | sequence of str | None, optional
        ROI channel name(s) averaged for the waveform panels.
    combine : {"mean", None}, optional
        Explicitly average all EEG channels when ``picks`` is omitted or selects a channel type.
    windows : tuple or sequence of tuples | None, optional
        Times of the maps: ``(tmin, tmax)`` or ``[(tmin, tmax, name), ...]`` in seconds; without it 50 ms around the
        higher of the two most prominent peaks of the global field power. Several windows make a table
        of maps on one scale: a column per window in the order given, a row per condition.
    component : str | None, optional
        Component label (e.g. ``'N400'``) placed above the maps.
    mask_window, mask_title : optional
        Shade this time window, or several, in the waveforms and name it. Nothing is shaded without them.
    map_placement : {'side', 'below', 'inset'} | None, optional
        ``'side'`` places the maps beside each waveform, ``'below'`` in rows under it with the same left and right
        edge. By default up to six maps of a waveform go beside it, more go below. ``'inset'`` places group topomaps inside each condition waveform panel avoiding curves.
    overlay : {'conditions', 'groups'} | None, optional
        Which factor is overlaid as curves within each panel.
    cond_labels, group_labels : Mapping | None, optional
        Display names for condition keys and group keys.
    colors, linestyles : sequence | Mapping | None, optional
        One value per curve of a panel, in order or by name.
    grid : sequence of sequence of str | None, optional
        Panel key arrangement for ``map_placement='inset'``.
    gif : path | None, optional
        Write an animation instead and return its path: the maps move through time above the waveform of ``picks``.
        ``data`` is then one Evoked or ``{name: Evoked}``; without ``picks`` the lower panel is the butterfly plot of
        the Evoked, or one GFP curve per name. Takes ``times``, ``average``, ``ci``, ``vlim``, ``ms_per_frame``, ``dpi``.
    parts : dict, optional
        Looks of one panel by figure name, ``{"waveform": {"line": {"width": 2}}, "topomap.2": {"head": False}}``;
        ``.2`` is the second map drawn. Arguments such as ``head_width=1`` go to every panel that has the part.
    """
    if gif is not None:
        still = {
            "component": component,
            "mask_window": mask_window,
            "mask_title": mask_title,
            "overlay": overlay,
            "cond_labels": cond_labels,
            "group_labels": group_labels,
            "grid": grid,
            "linestyles": linestyles,
            "xlim": xlim,
        }
        unused = [name for name, value in still.items() if value is not None]
        if unused:
            raise TypeError(f"gif= does not take {', '.join(unused)}.")
        from ._render.topo_animate import animate

        return animate(data, gif, picks=picks, windows=windows, colors=colors, cmap=cmap, style=style, **kwargs)
    from ._render.presets import plot_erp_combo

    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, figure="waveform_topomap", takes=takes("waveform_topomap"))
    with scoped_style(style_ov) as active:
        disp = plot_erp_combo(
            data,
            picks=picks,
            combine=combine,
            windows=windows,
            component=component,
            mask_window=mask_window,
            mask_title=mask_title,
            map_placement=map_placement,
            overlay=overlay,
            cond_labels=cond_labels,
            group_labels=group_labels,
            grid=grid,
            colors=colors,
            linestyles=linestyles,
            xlim=xlim,
            cmap=cmap,
            style=style,
        )
        return apply_post_plot_options(disp, post_opts, active=active)


def _waveform_topomap_bar(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    combine: str | None = None,
    windows: Mapping[str, tuple[float, float]] | Sequence[tuple[Any, ...]] | tuple[float, float] | None = None,
    component: str | None = None,
    mask_window: Any = None,
    mask_title: Any = None,
    overlay: str | None = None,
    cond_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    linestyles: Sequence[Any] | Mapping[str, Any] | None = None,
    xlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot ERP waveforms, per-component scalp maps, and component-amplitude bar charts.

    Parameters
    ----------
    data : DataFrame | Mapping
        Table of per-person averages (``bp.load``), ``{cond_key: [mne.Evoked, ...]}``,
        or ``{group: {cond_key: [mne.Evoked, ...]}}``. At least two people per condition are required.
    picks : str | sequence of str | None, optional
        ROI channel name(s) averaged for the waveform and bar amplitudes.
    combine : {"mean", None}, optional
        Explicitly average all EEG channels when ``picks`` is omitted or selects a channel type.
    windows : tuple | sequence of tuples | Mapping | None, optional
        Component time windows in seconds: ``(tmin, tmax)``, ``[(tmin, tmax, name), ...]``,
        or ``{name: (tmin, tmax)}``. Without it, 50 ms around the main GFP peak is chosen.
    component : str | None, optional
        Component label (e.g. ``'N170'``) when ``windows`` is an unnamed tuple.
    mask_window, mask_title : optional
        Shade this time window, or several, in the waveform and name it. Nothing is shaded without them.
    overlay : {'conditions', 'groups'} | None, optional
        Which factor is overlaid as curves within each waveform panel.
    cond_labels, group_labels : Mapping | None, optional
        Display names for condition keys and group keys.
    colors, linestyles : sequence | Mapping | None, optional
        One value per curve and matching bar series, in order or by name.
    xlim : tuple of float | None, optional
        Time axis limits in seconds.
    cmap : str | None, optional
        Colormap for the scalp maps.
    style : str | Style | None, optional
        Optional style preset override.
    parts : dict, optional
        Looks of one panel by figure name, ``{"waveform": {"line": {"width": 2}}, "bar": {"point": False}}``.
    """
    from ._render.presets import plot_erp_combo_bar

    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, figure="waveform_topomap_bar", takes=takes("waveform_topomap_bar"))
    with scoped_style(style_ov) as active:
        disp = plot_erp_combo_bar(
            data,
            picks=picks,
            combine=combine,
            windows=windows,
            component=component,
            mask_window=mask_window,
            mask_title=mask_title,
            overlay=overlay,
            cond_labels=cond_labels,
            group_labels=group_labels,
            colors=colors,
            linestyles=linestyles,
            xlim=xlim,
            cmap=cmap,
            style=style,
        )
        return apply_post_plot_options(disp, post_opts, active=active)


def _image_axes(colorbar: bool) -> dict[str, Any]:
    """Axes of a figure of its own, with those of the colour bar."""
    from ._guides import canvas
    from ._style import resolve_style
    from ._tokens import LAYOUT_TOKENS

    width, height = (v / MM for v in size_in((LAYOUT_TOKENS.single_panel_fig_w_mm * MM, 48.0 * MM)))
    fig = canvas(width, height, resolve_style(None).facecolor)
    low, high = 0.19, 0.71
    ax = fig.add_axes((0.14, low, 0.69 if colorbar else 0.80, high))
    return {"ax": ax, **({"cax": fig.add_axes((0.85, low + 0.15 * high, 0.022, 0.7 * high))} if colorbar else {})}


def _sort_by_column(epochs: Any, kwargs: dict[str, Any]) -> Any:
    """Read ``sort_by="RT"`` from the metadata (ms or s) and leave out the trials that have no value."""
    import numpy as np

    column = kwargs["sort_by"]
    metadata = getattr(epochs, "metadata", None)
    if metadata is None or column not in metadata:
        found = "no metadata" if metadata is None else f"columns: {', '.join(map(str, metadata.columns))}"
        raise ValueError(f"sort_by={column!r} must name a column of epochs.metadata ({found}).")
    values = np.asarray(metadata[column], dtype=float)
    keep = np.isfinite(values)
    if keep.any() and np.median(np.abs(values[keep])) > 10.0:  # no reaction time takes ten seconds
        values = values / 1000.0
    kwargs["sort_by"] = values[keep]
    if kwargs.get("overlay_times") is not None:
        kwargs["overlay_times"] = np.asarray(kwargs["overlay_times"], dtype=float)[keep]
    return epochs[keep]


def _rt_image(epochs: Any, **kwargs: Any) -> Display:
    return plot(epochs, kind="erpimage_waveform", **{"sort_by": "RT", **kwargs})


__getattr__ = figure_getattr(__name__)
