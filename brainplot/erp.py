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
from typing import Any

from ._display import Display
from ._namespace import FIGURES, figure_getattr, validate_kind
from ._parts import size_in, tag
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    prepare_axes_and_cax,
    root_figure,
    scoped_style,
)
from ._signature import takes

__all__ = ["plot", "joint"]

_ERP_KINDS = FIGURES["erp"]


def image_kind(kwargs: Mapping[str, Any]) -> str:
    """The heatmap alone when it is asked to fill one Axes or to leave the average out, else heatmap + waveform."""
    return "erpimage" if kwargs.get("ax") is not None or not kwargs.get("bottom_erp", True) else "erpimage_waveform"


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
        Additional renderer options (e.g. ``band``, ``windows``, ``polarity``,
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
    if kind == "erpimage_waveform" and ax is not None:
        raise ValueError("erpimage_waveform holds two panels and cannot use one ax; use erpimage, or pass subfig=.")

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

    if kind == "difference" or (kind == "gfp" and isinstance(data, Mapping)):
        from . import stats

        if kind == "gfp":
            data, kwargs["times"] = _gfp_curves(data, kwargs.get("times"))
        kwargs.setdefault("ylabel", "Difference (µV)" if kind == "difference" else "GFP (µV)")
        return stats.plot(data, kind="timecourse", **kwargs)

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
            disp = Display(root_figure(ax_bf), ax_bf, kind="microstate")
            return apply_post_plot_options(disp, post_opts, active=active)

    if kind in ("erpimage", "erpimage_waveform") and isinstance(kwargs.get("sort_by"), str):
        data = _sort_by_column(data, kwargs)

    if kind == "waveform_topomap":
        return _waveform_topomap(data, **kwargs)

    if kind == "butterfly_topomap":
        post_opts = collect_post_plot_options(kwargs)
        joint_title = post_opts.pop("title", None)
        style_ov = extract_style_overrides(kwargs, keep=frozenset({"polarity", "cmap"}), figure=kind, takes=takes(kind))
        with scoped_style(style_ov) as active:
            from ._render.joint import plot_erp_joint

            fig = plot_erp_joint(data, title=joint_title, **kwargs)
            bf_ax = getattr(fig, "_brainplot_butterfly_ax", None)
            all_axes = list(fig.axes)
            axes_arg = [bf_ax, *[a for a in all_axes if a is not bf_ax]] if bf_ax is not None else all_axes
            disp = Display(fig, axes_arg, kind="erp_joint")
            return apply_post_plot_options(disp, post_opts, active=active)

    post_opts = collect_post_plot_options(kwargs)
    figure = kind if by is None else None
    if kwargs.get("colorbar") is False:
        kwargs["show_colorbar"] = False  # the layout leaves no room for it
    style_ov = extract_style_overrides(
        kwargs,
        keep=frozenset({"polarity", "cmap"}),
        figure=figure,
        takes=takes(figure) if figure == "waveform" else (),
    )

    with scoped_style(style_ov) as active:
        if kind in ("erpimage", "erpimage_waveform"):
            import numpy as np
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure, SubFigure

            from ._adapters import extract_epochs_matrix
            from ._house import MM
            from ._render._axes import apply_style, house_font, style_colorbar, time_axis
            from ._render.modalities import plot_erp_image

            bottom_erp = bool(kwargs.pop("bottom_erp", True)) and kind == "erpimage_waveform"
            erp_split = str(kwargs.pop("erp_split", "all")).strip().lower()
            if erp_split not in ("all", "extremes"):
                raise ValueError(f"erp_split must be 'all' or 'extremes'; got {erp_split!r}.")
            colorbar = bool(kwargs.pop("colorbar", True)) and kwargs.pop("show_colorbar", True)
            show_ci = bool(kwargs.pop("show_ci", True))
            pol_override = kwargs.pop("polarity", None)
            if pol_override is not None and kind == "erpimage":
                raise ValueError("polarity cannot change an erpimage figure; leave it out.")
            if pol_override is not None and pol_override not in ("positive_up", "negative_up"):
                raise ValueError(f"polarity must be 'positive_up' or 'negative_up'; got {pol_override!r}.")
            use_polarity = pol_override or active.polarity

            # Explicit single-Axes contract: draw only inside caller's ax, no sibling axes
            if kwargs.get("ax") is not None:
                external_cax, _own_fig = prepare_axes_and_cax(kwargs, with_cax=False)
                ax_out = plot_erp_image(data, **kwargs)
                if external_cax is not None and ax_out.images:
                    im = ax_out.images[0]
                    bar = root_figure(ax_out).colorbar(im, cax=external_cax)
                    style_colorbar(bar, vlim=im.get_clim(), label="µV")
                from ._compose import mappable_guides

                unit_lbl = "a.u." if kwargs.get("unit") in ("a.u.", "au") else "µV"
                disp = Display(
                    root_figure(ax_out), ax_out, kind="erp_image", guides=mappable_guides(ax_out.images, unit_lbl)
                )
                return apply_post_plot_options(disp, post_opts, active=active)

            # Standalone or subfig without explicit ax=
            subfig_arg = kwargs.pop("subfig", None)
            caller_cax = kwargs.pop("cax", None)
            if subfig_arg is not None and not isinstance(subfig_arg, SubFigure):
                raise TypeError("subfig must be a matplotlib.figure.SubFigure.")

            own_fig = subfig_arg is None
            if own_fig:
                from ._tokens import LAYOUT_TOKENS

                w_mm = LAYOUT_TOKENS.single_panel_fig_w_mm
                h_mm = 84.0 if bottom_erp else 58.0
                fig = Figure(figsize=size_in((w_mm * MM, h_mm * MM)), dpi=300, facecolor=active.facecolor)
                FigureCanvasAgg(fig)
                container = fig
                rfig = fig
            else:
                container = subfig_arg
                rfig = root_figure(subfig_arg)

            if caller_cax is not None:
                from matplotlib.axes import Axes

                if not isinstance(caller_cax, Axes) or root_figure(caller_cax) is not rfig:
                    raise ValueError("cax must be a separate Matplotlib Axes in the same Figure.")

            need_auto_cax = bool(colorbar and caller_cax is None and active.name != "legacy")
            if bottom_erp:
                if need_auto_cax:
                    gs = container.add_gridspec(
                        2,
                        2,
                        height_ratios=[1.5, 1.0],
                        width_ratios=[1.0, 0.031],
                        hspace=0.14,
                        wspace=0.06,
                        **(
                            {
                                "left": 0.14,
                                "right": 0.87,
                                "top": 0.88 if post_opts.get("title") else 0.95,
                                "bottom": 0.115,
                            }
                            if own_fig
                            else {}
                        ),
                    )
                    ax_img = container.add_subplot(gs[0, 0])
                    ax_erp = container.add_subplot(gs[1, 0], sharex=ax_img)
                    cax_slot = container.add_subplot(gs[0, 1])
                else:
                    gs = container.add_gridspec(
                        2,
                        1,
                        height_ratios=[1.5, 1.0],
                        hspace=0.14,
                        **(
                            {
                                "left": 0.14,
                                "right": 0.94,
                                "top": 0.88 if post_opts.get("title") else 0.95,
                                "bottom": 0.115,
                            }
                            if own_fig
                            else {}
                        ),
                    )
                    ax_img = container.add_subplot(gs[0, 0])
                    ax_erp = container.add_subplot(gs[1, 0], sharex=ax_img)
                    cax_slot = caller_cax
            else:
                if need_auto_cax:
                    gs = container.add_gridspec(
                        1,
                        2,
                        width_ratios=[1.0, 0.031],
                        wspace=0.05,
                        **({"left": 0.14, "right": 0.87, "top": 0.90, "bottom": 0.16} if own_fig else {}),
                    )
                    ax_img = container.add_subplot(gs[0, 0])
                    cax_slot = container.add_subplot(gs[0, 1])
                else:
                    gs = container.add_gridspec(
                        1,
                        1,
                        **({"left": 0.14, "right": 0.94, "top": 0.90, "bottom": 0.16} if own_fig else {}),
                    )
                    ax_img = container.add_subplot(gs[0, 0])
                    cax_slot = caller_cax
                ax_erp = None

            # Render heatmap into ax_img (pass cax only if in same container, else attach via root_figure)
            same_fig_cax = cax_slot if (cax_slot is not None and cax_slot.figure is ax_img.figure) else None
            ext_cax = cax_slot if (cax_slot is not None and cax_slot.figure is not ax_img.figure) else None
            img_kwargs = dict(kwargs)
            img_kwargs["ax"] = ax_img
            if same_fig_cax is not None:
                img_kwargs["cax"] = same_fig_cax
            plot_erp_image(data, **img_kwargs)
            if not colorbar and caller_cax is None:
                ax_img._brainplot_colorbar_optional = True

            if ext_cax is not None and ax_img.images:
                im = ax_img.images[0]
                bar = rfig.colorbar(im, cax=ext_cax)
                cbar_lbl = "a.u." if kwargs.get("unit") in ("a.u.", "au") else "µV"
                style_colorbar(bar, vlim=im.get_clim(), label=cbar_lbl)

            axes_dict: dict[str, Any] = {"image": ax_img}
            if ax_erp is not None:
                # Hide redundant x-axis labels on upper heatmap
                ax_img.tick_params(axis="x", labelbottom=False)
                ax_img.set_xlabel("")

                mat_trials, t_sec = extract_epochs_matrix(
                    data,
                    times=kwargs.get("times"),
                    picks=kwargs.get("picks"),
                    unit=kwargs.get("unit"),
                )
                sort_vals = kwargs.get("sort_by")
                if sort_vals is not None:
                    mat_trials = mat_trials[np.argsort(np.asarray(sort_vals, dtype=float).ravel())]

                time_unit_img = kwargs.get("time_unit", "ms")
                is_legacy = active.name == "legacy"
                apply_style(ax_erp, active, mode="erp")
                if t_sec[0] <= 0.0 <= t_sec[-1]:
                    tag(
                        "event_line",
                        ax_erp.axvline(0.0, color=active.zero_v_color, lw=active.zero_v_lw, ls="--", zorder=1),
                    )
                tag("zero_line", ax_erp.axhline(0.0, color=active.zero_h_color, lw=active.zero_h_lw, zorder=1))

                n_tr = mat_trials.shape[0]
                if erp_split == "extremes" and n_tr >= 5:
                    k_ext = max(1, int(round(0.20 * n_tr)))
                    fast_mat = mat_trials[:k_ext]
                    slow_mat = mat_trials[-k_ext:]
                    groups_erp = [
                        ("Fast 20%", fast_mat, active.colors[0]),
                        ("Slow 20%", slow_mat, active.colors[1 % len(active.colors)]),
                    ]
                    for i, (g_lbl, g_mat, g_col) in enumerate(groups_erp):
                        mu = np.mean(g_mat, axis=0)
                        curve = ax_erp.plot(t_sec, mu, color=g_col, lw=active.linewidth, label=g_lbl, zorder=3)
                        tag("line", *curve, item=i)
                        if show_ci and g_mat.shape[0] >= 2:
                            se = np.std(g_mat, axis=0, ddof=1) / np.sqrt(g_mat.shape[0])
                            area = ax_erp.fill_between(
                                t_sec, mu - se, mu + se, color=g_col, alpha=active.sem_alpha, lw=0, zorder=2
                            )
                            tag("band", area, item=i)
                    ylo, yhi = ax_erp.get_ylim()
                    yspan = max(yhi - ylo, 1e-6)
                    if use_polarity == "negative_up":
                        ax_erp.set_ylim(ylo - 0.36 * yspan, yhi + 0.05 * yspan)
                    else:
                        ax_erp.set_ylim(ylo - 0.05 * yspan, yhi + 0.36 * yspan)
                    key = ax_erp.legend(
                        frameon=False,
                        prop=house_font(max(5.5, active.legend_size - 0.5)),
                        loc="upper right",
                        ncol=2,
                        handlelength=1.3,
                        columnspacing=0.9,
                        borderaxespad=0.25,
                    )
                    tag("legend", key)
                else:
                    mu = np.mean(mat_trials, axis=0)
                    col_erp = active.colors[0]
                    tag("line", *ax_erp.plot(t_sec, mu, color=col_erp, lw=active.linewidth, zorder=3))
                    if show_ci and n_tr >= 2:
                        se = np.std(mat_trials, axis=0, ddof=1) / np.sqrt(n_tr)
                        area = ax_erp.fill_between(
                            t_sec, mu - se, mu + se, color=col_erp, alpha=active.sem_alpha, lw=0, zorder=2
                        )
                        tag("band", area)

                if use_polarity == "negative_up":
                    ax_erp.invert_yaxis()
                time_axis(ax_erp, t_sec, time_unit_img, mode="erp", legacy=is_legacy, style=active)
                erp_unit_lbl = "a.u." if kwargs.get("unit") in ("a.u.", "au") else "µV"
                ax_erp.set_ylabel(
                    f"Amplitude ({erp_unit_lbl})", fontproperties=house_font(legacy=is_legacy), color=active.ink
                )
                axes_dict["erp"] = ax_erp

            if cax_slot is not None:
                axes_dict["cbar"] = cax_slot

            # Forward xlabel to bottom ERP axes if bottom_erp is enabled
            erp_xlabel = post_opts.pop("xlabel", None) if ax_erp is not None else None
            disp = Display(rfig, axes_dict, kind="erp_image")
            disp = apply_post_plot_options(disp, post_opts, active=active)
            if erp_xlabel is not None and ax_erp is not None:
                ax_erp.set_xlabel(str(erp_xlabel))
            return disp

        if by == "electrode":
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
            shared = {k: post_opts.pop(k) for k in ("title", "xlim", "ylim") if k in post_opts}
            fig = plot_erp_topo_grid(plot_data, **shared, **kwargs)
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
        if post_opts.get("ylim") is not None:
            kwargs["ylim"] = post_opts["ylim"]  # ticks must follow the requested range, not this panel's data
        ax_wf = plot_erp_waveform(plot_data, compose=compose, **kwargs)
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
        nat_size = None
        guides = None
        if compose:
            from ._compose import extract_legend_guide
            from ._tokens import LAYOUT_TOKENS

            nat_size = (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)
            lg = extract_legend_guide(ax_wf)
            guides = [lg] if lg is not None else []
        disp = Display(rfig, ax_wf, kind="erp", natural_size_mm=nat_size, guides=guides)
        return apply_post_plot_options(disp, post_opts, active=active)


def joint(data: Any, **kwargs: Any) -> Display:
    """The name MNE users look for: :func:`butterfly_topomap`."""
    return plot(data, kind="butterfly_topomap", **kwargs)


def _gfp_curves(data: Mapping[str, Any], times: Any) -> tuple[dict[str, Any], Any]:
    """GFP in µV of each ``Evoked``, or one row per subject of a list of them; curves pass through."""
    import numpy as np

    from ._render.microstate import _amplitudes

    out = {}
    for name, value in data.items():
        group = value if isinstance(value, (list, tuple)) else [value]
        if not all(hasattr(ev, "info") for ev in group):
            out[name] = value
            continue
        curves = []
        for ev in group:
            times, amplitude = _amplitudes(ev, None, None, None, None, None, allow_trace=False)
            curves.append(amplitude.std(axis=0))
        out[name] = np.array(curves) if group is value else curves[0]
    return out, times


def _waveform_topomap(
    data: Any,
    *,
    picks: Sequence[str] | str | None = None,
    window: tuple[float, float] | None = None,
    windows: Sequence[tuple[Any, ...]] | None = None,
    component: str | None = None,
    map_placement: str | None = None,
    overlay: str | None = None,
    cond_labels: Mapping[str, str] | None = None,
    group_labels: Mapping[str, str] | None = None,
    grid: Sequence[Sequence[str]] | None = None,
    colors: Sequence[str] | None = None,
    linestyles: Sequence[str] | None = None,
    xlim: tuple[float, float] | None = None,
    polarity: str | None = None,
    cmap: str | None = None,
    axes_style: str | None = None,
    figsize: tuple[float, float] | None = None,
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
    window : tuple of float | None, optional
        Component window ``(tmin, tmax)`` in seconds (or ms if > 10).
    windows : sequence of tuple | None, optional
        ``[(tmin, tmax, name)]``. Several windows make a table of maps on one scale: a column per window in the
        order given, a row per condition.
    component : str | None, optional
        Component label (e.g. ``'N400'``) placed above the window band / panel.
    map_placement : {'side', 'below', 'inset'} | None, optional
        ``'side'`` places the maps beside each waveform, ``'below'`` in rows under it with the same left and right
        edge. By default up to four maps of one window go beside, and up to four windows of two conditions; more
        go below. ``'inset'`` places group topomaps inside each condition waveform panel avoiding curves.
    overlay : {'conditions', 'groups'} | None, optional
        Which factor is overlaid as curves within each panel.
    cond_labels, group_labels : Mapping | None, optional
        Display names for condition keys and group keys.
    grid : sequence of sequence of str | None, optional
        Panel key arrangement for ``map_placement='inset'``.
    axes_style : {'cross', 'box'} | None, optional
        Axis geometry override (``'cross'`` for legacy cross-axes, ``'box'`` for L-axes).
    gif : path | None, optional
        Write an animation instead and return its path: the maps move through time above the waveform of ``picks``.
        ``data`` is then one Evoked or ``{name: Evoked}``; without ``picks`` the lower panel is the butterfly plot of
        the Evoked, or one GFP curve per name. Takes ``times``, ``average``, ``band``, ``vlim``, ``ms_per_frame``, ``dpi``.
    parts : dict, optional
        Looks of one panel by figure name, ``{"waveform": {"line": {"width": 2}}, "topomap.2": {"head": False}}``;
        ``.2`` is the second map drawn. Arguments such as ``head_width=1`` go to every panel that has the part.
    """
    if gif is not None:
        still = {
            "window": window,
            "component": component,
            "overlay": overlay,
            "cond_labels": cond_labels,
            "group_labels": group_labels,
            "grid": grid,
            "linestyles": linestyles,
            "xlim": xlim,
            "polarity": polarity,
            "axes_style": axes_style,
            "figsize": figsize,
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
            window=window,
            windows=windows,
            component=component,
            map_placement=map_placement,
            overlay=overlay,
            cond_labels=cond_labels,
            group_labels=group_labels,
            grid=grid,
            colors=colors,
            linestyles=linestyles,
            xlim=xlim,
            polarity=polarity,
            cmap=cmap,
            axes_style=axes_style,
            figsize=figsize,
            style=style,
        )
        return apply_post_plot_options(disp, post_opts, active=active)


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
    kwargs.setdefault("sigma", 3.0)
    return epochs[keep]


def _rt_image(epochs: Any, **kwargs: Any) -> Display:
    return plot(epochs, kind="erpimage_waveform", **{"sort_by": "RT", **kwargs})


__getattr__ = figure_getattr(__name__)
