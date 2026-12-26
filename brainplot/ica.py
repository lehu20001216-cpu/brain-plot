"""ICA component inspection domain namespace (``brainplot.ica`` / ``bp.ica``).

Provides publication-ready static ICA diagnostics matching MNE-Python and EEGLAB
workflows in the ``brainplot`` house style:

- ``bp.ica.topomap(ica)`` — multi-component scalp topomap grid with distinct
  styling for ``ica.exclude`` components.
- ``bp.ica.topomap_erpimage_psd_variance(ica, inst, picks=[0])`` (or ``bp.ica.properties``) — four-panel diagnostic property sheet
  (scalp topomap, single-trial epoch image + average trace, PSD curve, epoch variance)
  composed via ``bp.mosaic``.
- ``bp.ica.plot(ica, inst=None, kind="auto")`` — unified entry point.

Note: ICA fitting and signal rejection stay upstream in MNE or EEGLAB.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from ._display import Display
from ._docs import figure_doc
from ._house import MM
from ._namespace import FIGURES, figure_getattr, validate_kind
from ._parts import size_in
from ._signature import takes
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    root_figure,
    scoped_style,
)

__all__ = ["plot", "topomap"]

_ICA_KINDS = ("auto", *FIGURES["ica"])


def _validate_ica_object(ica: Any) -> None:
    if not (hasattr(ica, "get_components") and hasattr(ica, "info")):
        raise TypeError(f"Expected an MNE ICA object with 'get_components()' and 'info'; got {type(ica).__name__!r}.")
    if getattr(ica, "unmixing_matrix_", None) is None and getattr(ica, "n_components_", None) is None:
        raise ValueError("ICA object must be fitted before plotting (fit it upstream in MNE).")


def _resolve_ica_picks(ica: Any, picks: int | Sequence[int] | None, *, default_first: bool = False) -> list[int]:
    n_comp = int(getattr(ica, "n_components_", 0) or np.asarray(ica.get_components()).shape[1])
    if n_comp <= 0:
        raise ValueError("ICA object contains no components to plot.")
    if picks is None:
        return [0] if default_first else list(range(n_comp))
    if isinstance(picks, (int, np.integer)) and not isinstance(picks, (bool, np.bool_)):
        idx_list = [int(picks)]
    else:
        idx_list = [int(p) for p in picks]
    if not idx_list:
        raise ValueError("picks must contain at least one component index.")
    for idx in idx_list:
        if not 0 <= idx < n_comp:
            raise ValueError(f"ICA component index {idx} is out of range [0, {n_comp - 1}].")
    return idx_list


def _extract_ica_info(ica: Any) -> Any:
    import mne

    info = ica.info
    ica_ch_names = list(getattr(ica, "ch_names", info["ch_names"]))
    if list(info["ch_names"]) != ica_ch_names:
        sel = [info["ch_names"].index(ch) for ch in ica_ch_names if ch in info["ch_names"]]
        if len(sel) == len(ica_ch_names):
            info = mne.pick_info(info, sel, copy=True)
    return info


def _excluded_set(ica: Any) -> set[int]:
    raw = getattr(ica, "exclude", None) or []
    return {int(i) for i in raw}


def plot(
    ica: Any,
    inst: Any = None,
    *,
    kind: str = "auto",
    picks: int | Sequence[int] | None = None,
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Plot ICA component topomap grids or four-panel component property sheets.

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        Fitted MNE ICA instance.
    inst : mne.Epochs | mne.io.Raw | None, optional
        Signal the four-panel sheet is computed from.
    kind : {'auto', 'topomap', 'topomap_erpimage_psd_variance'}, default 'auto'
        ``'auto'`` draws the four-panel sheet when *inst* is supplied, else one scalp map per component.
        ``'properties'`` is another name for the sheet.
    picks : int | sequence of int | None, optional
        Component index or indices to plot.
    ax, subfig, cax : matplotlib Axes / SubFigure, optional
        Optional target containers of the scalp maps, for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style preset override.
    **kwargs
        Forwarded to :func:`topomap` or :func:`topomap_erpimage_psd_variance`, plus post-plot options.

    Returns
    -------
    Display
        :class:`brainplot.Display` handle wrapping the rendered figure.
    """
    kind = validate_kind(kind, _ICA_KINDS, "ica", kwargs)
    kwargs.pop("compose", None)  # accepted so every panel is called alike
    if kind == "topomap_erpimage_psd_variance" or (kind == "auto" and inst is not None):
        if not ax is subfig is cax is None:
            raise ValueError("the four-panel sheet makes its own figure; leave out ax=, subfig= and cax=.")
        return _draw_topomap_erpimage_psd_variance(ica, inst=inst, picks=picks, style=style, **kwargs)
    return topomap(ica, picks=picks, ax=ax, subfig=subfig, cax=cax, style=style, **kwargs)


def _draw_ica_grid_on_ax(
    host_ax: Any,
    values: np.ndarray,
    pick_indices: list[int],
    draw_one: Any,
    *,
    ncols: int,
    nrows: int | None,
) -> Any:
    """Draw a small grid of ICA component topomaps inside a caller-supplied host ``Axes``."""
    n_sel = len(pick_indices)
    use_ncols = max(1, min(int(ncols), n_sel))
    use_nrows = int(nrows) if nrows is not None else int(math.ceil(n_sel / use_ncols))
    if use_nrows * use_ncols < n_sel:
        raise ValueError(f"Grid {use_nrows}x{use_ncols} cannot fit {n_sel} ICA components.")
    w_slot = 0.94 / use_ncols
    h_slot = 0.88 / use_nrows
    grid_axes = []
    for i in range(n_sel):
        r, c = divmod(i, use_ncols)
        x0 = 0.03 + c * w_slot
        y0 = 0.06 + (use_nrows - 1 - r) * h_slot
        sub_ax = host_ax.inset_axes([x0, y0, w_slot * 0.92, h_slot * 0.86])
        draw_one(sub_ax, values[i], pick_indices[i])
        grid_axes.append(sub_ax)
    host_ax.set_axis_off()
    return grid_axes[0]


def topomap(
    ica: Any,
    *,
    picks: int | Sequence[int] | None = None,
    ncols: int = 5,
    nrows: int | None = None,
    vlim: tuple[float, float] | None = None,
    cmap: Any = None,
    sensors: Any = None,
    ax: Any = None,
    subfig: Any = None,
    cax: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Render a multi-component ICA scalp topomap grid in the brainplot house style.

    Components listed in ``ica.exclude`` are visually distinguished with muted
    typography, an ``(excluded)`` tag, and dimmed/dashed styling.

    The size of a component is arbitrary, so each map is scaled to its own largest weight; ``vlim`` keeps the raw weights.
    """
    from ._handoff import loaded_for_figure

    (ica,), kwargs = loaded_for_figure((ica,), kwargs, "ica", "topomap")
    _validate_ica_object(ica)
    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")

    from ._aliases import mne_hint, resolve_aliases

    resolve_aliases("ica.topomap", kwargs, caller="topomap")
    kwargs.pop("compose", None)  # accepted so bp.compose can call topomap.panel uniformly
    if style is not None:
        kwargs["style"] = style
    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}))
    if kwargs:
        bad = next(iter(kwargs))
        hint = mne_hint("ica.topomap", bad, kwargs[bad], ())
        if hint:
            raise TypeError(f"topomap(){hint}")
        raise TypeError(f"topomap() got an unexpected keyword argument {bad!r}")

    pick_indices = _resolve_ica_picks(ica, picks, default_first=False)
    excluded = _excluded_set(ica)
    info = _extract_ica_info(ica)
    all_comps = np.asarray(ica.get_components(), dtype=float)  # (n_ch, n_comp)
    selected_maps = all_comps[:, pick_indices].T  # (n_sel, n_ch)

    with scoped_style(style_ov) as active:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure, SubFigure

        from ._render._axes import apply_style, house_font, style_colorbar
        from ._render.topomap import _house_maps, _picked_info, _resolve_sensor_kwargs, draw_topomap

        picked, idx_ch, ch_type = _picked_info(info, None, None)
        if len(picked["ch_names"]) < 2:
            raise ValueError(f"ICA topomap plotting requires at least 2 channels; got {len(picked['ch_names'])}.")
        values = selected_maps[:, idx_ch]
        if vlim is None:
            values = values / np.maximum(np.abs(values).max(axis=1, keepdims=True), 1e-30)
            vlim = (-1.0, 1.0)
        use_cmap = active.cmap if cmap is None else cmap
        house = _house_maps(vlim, values, picked, ch_type, use_cmap)
        house.update(
            _resolve_sensor_kwargs(
                picked,
                idx_ch,
                len(info["ch_names"]),
                sensors=sensors,
                names=None,
                mask_params=None,
                default_sensors=active.topomap_sensors,
            )
        )

        def _draw_one(target_ax: Any, vals: np.ndarray, comp_idx: int):
            spec = apply_style(target_ax, style, mode="topomap")
            is_excl = comp_idx in excluded
            im, _ = draw_topomap(vals, picked, axes=target_ax, ch_type=ch_type, **house)
            lbl = f"ICA{comp_idx:03d}"
            if is_excl:
                im.set_alpha(0.45)
                lbl = f"ICA{comp_idx:03d} (excl)"
                for side in ("left", "right", "top", "bottom"):
                    target_ax.spines[side].set_visible(True)
                    target_ax.spines[side].set_linestyle("--")
                    target_ax.spines[side].set_linewidth(0.7)
                    target_ax.spines[side].set_edgecolor("#888888")
                target_ax.set_title(
                    lbl,
                    color="#777777",
                    fontproperties=house_font(6.8),
                    fontstyle="italic",
                    pad=2,
                )
            else:
                target_ax.set_title(
                    lbl,
                    color=spec.ink,
                    fontproperties=house_font(7.0),
                    pad=2,
                )
            return im

        n_sel = len(pick_indices)
        if ax is not None:
            fig = root_figure(ax)
            if n_sel == 1:
                im = _draw_one(ax, values[0], pick_indices[0])
                if cax is not None:
                    cb = fig.colorbar(im, cax=cax)
                    style_colorbar(cb, vlim=house["vlim"], label="a.u.")
                primary_ax = ax
            else:
                primary_ax = _draw_ica_grid_on_ax(ax, values, pick_indices, _draw_one, ncols=ncols, nrows=nrows)
        else:
            use_ncols = max(1, min(int(ncols), n_sel))
            use_nrows = int(nrows) if nrows is not None else int(math.ceil(n_sel / use_ncols))
            if use_nrows * use_ncols < n_sel:
                raise ValueError(f"Grid {use_nrows}x{use_ncols} cannot fit {n_sel} ICA components.")

            has_title = "title" in post_opts and n_sel > 1
            wide = high = 1.0  # part of the canvas the maps take
            if subfig is not None:
                if not isinstance(subfig, SubFigure):
                    raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
                container = subfig
                fig = root_figure(subfig)
            else:
                fig_w_mm = max(72.0, use_ncols * 34.0 + 18.0)
                fig_h_mm = max(54.0 if has_title else 46.0, use_nrows * 36.0 + (20.0 if has_title else 12.0))
                size = size_in((fig_w_mm * MM, fig_h_mm * MM))
                wide, high = size[0] / fig_w_mm, size[1] / fig_h_mm
                wide, high = min(wide, high) / wide, min(wide, high) / high  # round maps leave the rest empty
                fig = Figure(figsize=size, dpi=150, facecolor=active.facecolor)
                FigureCanvasAgg(fig)
                container = fig

            gs = container.add_gridspec(
                use_nrows,
                use_ncols + 1,
                width_ratios=[1.0] * use_ncols + [0.10],
                wspace=0.14,
                hspace=0.28,
                left=0.5 - 0.47 * wide,
                right=0.5 + 0.42 * wide,
                top=0.5 + (0.28 if has_title else 0.38) * high,
                bottom=0.5 - 0.44 * high,
            )
            grid_axes = []
            last_im = None
            for i in range(use_nrows * use_ncols):
                r, c = divmod(i, use_ncols)
                ax_i = container.add_subplot(gs[r, c])
                if i < n_sel:
                    last_im = _draw_one(ax_i, values[i], pick_indices[i])
                    grid_axes.append(ax_i)
                else:
                    ax_i.axis("off")

            if cax is None:
                slot = container.add_subplot(gs[:, -1])
                slot.axis("off")
                tall = min(1.0, 0.8 / use_nrows)  # as tall as one head, not as the figure
                active_cax = slot.inset_axes([0.0, 0.5 - tall / 2, 1.0, tall])
            else:
                active_cax = cax
            if last_im is not None:
                cb = fig.colorbar(last_im, cax=active_cax)
                style_colorbar(cb, vlim=house["vlim"], label="a.u.")
            primary_ax = grid_axes[0]

        fig._brainplot_provenance = {
            "steps": [
                {
                    "step": "ica_components",
                    "status": "applied",
                    "params": {
                        "picks": pick_indices,
                        "exclude": sorted(excluded),
                    },
                }
            ]
        }
        guides = None
        if ax is not None and getattr(primary_ax, "images", None):
            from ._guides import ColorGuide

            im_g = primary_ax.images[0]
            guides = [ColorGuide(cmap=im_g.get_cmap(), norm=im_g.norm, unit="a.u.", quantity="a.u.")]
        disp = Display(fig, primary_ax, kind="ica_components", guides=guides)
        if "title" in post_opts and n_sel > 1:
            fig.suptitle(
                str(post_opts.pop("title")),
                color=active.ink,
                fontproperties=house_font(8.5),
                fontweight="bold",
            )
        return apply_post_plot_options(disp, post_opts, active=active)


from ._panels import panel_maker as _panel_maker

topomap.panel = _panel_maker("ica.topomap", topomap)
topomap.__doc__ = figure_doc("ica.topomap", "")


def _extract_component_epochs(ica: Any, inst: Any, comp_idx: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract (comp_epochs[n_ep, n_t], times_s, sfreq) from Epochs or Raw via ``ica.get_sources``."""
    import mne

    if not isinstance(inst, (mne.BaseEpochs, mne.io.BaseRaw)):
        raise TypeError(
            "topomap_erpimage_psd_variance() needs mne.Epochs or mne.io.Raw to show single-trial activity, "
            f"PSD, and variance; got {type(inst).__name__}."
        )
    sources = ica.get_sources(inst)
    sfreq = float(inst.info["sfreq"])
    src_data = np.asarray(sources.get_data(copy=True), dtype=float)
    if src_data.ndim == 3:
        # mne.Epochs: (n_epochs, n_components, n_times)
        return src_data[:, comp_idx, :], np.asarray(inst.times, dtype=float), sfreq
    if src_data.ndim == 2:
        # mne.io.Raw: (n_components, n_times) -> segment into 2-second pseudo-epochs
        vec = src_data[comp_idx]
        seg_len = max(32, min(int(round(2.0 * sfreq)), vec.size))
        n_seg = max(1, vec.size // seg_len)
        trimmed = vec[: n_seg * seg_len].reshape(n_seg, seg_len)
        times = np.arange(seg_len, dtype=float) / sfreq
        return trimmed, times, sfreq
    raise ValueError(f"Unsupported ICA source data shape {src_data.shape} from inst={type(inst).__name__!r}.")


def _draw_topomap_erpimage_psd_variance(
    ica: Any,
    inst: Any = None,
    *,
    picks: int | Sequence[int] | None = None,
    psd_fmin: float = 0.0,
    psd_fmax: float | None = None,
    cmap: Any = None,
    sensors: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Render a four-panel ICA component diagnostic property sheet.

    Panels:
    1. Top-left: component scalp topography (``bp.topo.plot``)
    2. Top-right: single-trial epoch image (``bp.erp.erpimage``)
    3. Bottom-left: component power spectral density (``bp.tfr.psd``)
    4. Bottom-right: per-epoch component variance

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        Fitted MNE ICA instance.
    inst : mne.Epochs | mne.io.Raw
        Required epoched or continuous signal instance for trial activity, PSD, and variance.
    picks : int | None, optional
        The component to inspect (defaults to ``0``).
    psd_fmin : float, default 0.0
        Lower frequency bound in Hz for the PSD panel.
    psd_fmax : float | None, optional
        Upper frequency bound in Hz for the PSD panel (defaults to ``min(45.0, sfreq / 2)``).
    """
    _validate_ica_object(ica)
    if inst is None:
        raise ValueError(
            "bp.ica.properties() requires inst= (an mne.Epochs or mne.io.Raw instance) "
            "to compute single-trial activity, PSD, and epoch variance."
        )

    if style is not None:
        kwargs["style"] = style
    post_opts = collect_post_plot_options(kwargs)
    figure = "topomap_erpimage_psd_variance"
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}), figure=figure, takes=takes(figure))

    comp_idx, *more = _resolve_ica_picks(ica, picks, default_first=True)
    if more:
        raise ValueError(f"This figure shows one component; got picks={picks!r}. Call it once for each of them.")
    if useless := [k for k in ("ylim", "xlabel", "ylabel") if k in post_opts]:
        raise ValueError(f"{useless[0]}= has no single axis here: the figure has four panels. Use disp.fig.axes.")
    xlim = {"xlim": post_opts.pop("xlim")} if "xlim" in post_opts else {}
    excluded = _excluded_set(ica)
    is_excl = comp_idx in excluded

    info = _extract_ica_info(ica)
    comp_map = np.asarray(ica.get_components(), dtype=float)[:, comp_idx]
    comp_epochs, times_s, sfreq = _extract_component_epochs(ica, inst, comp_idx)
    # ICA activations have an arbitrary offset and scale; standardise so the image is never one flat colour.
    comp_sd = float(np.std(comp_epochs))
    comp_epochs = (comp_epochs - np.mean(comp_epochs)) / (comp_sd if comp_sd > 0 else 1.0)
    img_lim = float(np.ceil(np.percentile(np.abs(comp_epochs), 99))) or 1.0

    from scipy.signal import welch

    from . import erp, tfr, topo
    from ._assemble import compose
    from ._panels import panel_maker
    from ._render._axes import apply_style, house_font, set_tick_fonts

    nperseg = min(comp_epochs.shape[1], max(16, int(round(sfreq))))
    freqs, psd_ep = welch(comp_epochs, fs=sfreq, nperseg=nperseg, axis=-1)
    psd_mean = np.mean(psd_ep, axis=0)
    fmax_eff = float(psd_fmax) if psd_fmax is not None else min(45.0, 0.5 * sfreq)
    fmask = (freqs >= float(psd_fmin)) & (freqs <= fmax_eff)
    if np.count_nonzero(fmask) >= 2:
        freqs = freqs[fmask]
        psd_mean = psd_mean[fmask]
    psd_db = 10.0 * np.log10(np.maximum(psd_mean, 1e-20))
    epoch_var = np.var(comp_epochs, axis=1)

    def draw_variance(ax: Any, **_: Any) -> None:
        apply_style(ax, None, mode="erp")
        col, at = active.colors[0], np.arange(1, epoch_var.size + 1)
        ax.scatter(at, epoch_var, s=12, color=col, alpha=0.8, linewidths=0, zorder=3)
        ax.plot(at, epoch_var, color=col, lw=0.75, alpha=0.45, zorder=2)
        ax.set_xlabel("Epoch", fontproperties=house_font())
        ax.set_ylabel("Variance (a.u.)", fontproperties=house_font())
        set_tick_fonts(ax)

    maps = {k: v for k, v in (("cmap", cmap), ("sensors", sensors)) if v is not None}
    name = f"ICA{comp_idx:03d}" + (" (excluded)" if is_excl else "")
    with scoped_style(style_ov) as active:
        disp = compose(
            [
                topo.topomap.panel(comp_map, info=info, unit="a.u.", title=name, **maps),
                erp.erpimage.panel(
                    comp_epochs, times=times_s, unit="a.u.", vlim=(-img_lim, img_lim), title="Epoch activity", **xlim
                ),
            ],
            [
                tfr.psd.panel(freqs, psd_db, db=False, ylabel="Power (dB)", title="Spectrum"),
                panel_maker("ica.variance", draw_variance)(title="Epoch variance"),
            ],
        )
        params = {"pick": comp_idx, "excluded": is_excl, "n_epochs": int(comp_epochs.shape[0])}
        disp.fig._brainplot_provenance = {"steps": [{"step": "ica_properties", "status": "applied", "params": params}]}
        topo_clim = disp.fig.axes[0].images[0].get_clim() if disp.fig.axes and disp.fig.axes[0].images else None
        if topo_clim is not None:
            t_lo, t_hi = (f"{v:.2g}".replace("-", "−") for v in topo_clim)
            scale_note = (
                f"Topomap colour scale: {t_lo} to {t_hi} a.u.; "
                f"epoch activity colour scale: −{img_lim:g} to {img_lim:g} a.u."
            )
            post_opts.setdefault("caption", scale_note)
        disp = Display(disp.fig, disp.ax, kind="ica_properties")
        return apply_post_plot_options(disp, post_opts, active=active)


def properties(ica: Any, inst: Any = None, **kwargs: Any) -> Display:
    """The name MNE users look for: :func:`topomap_erpimage_psd_variance`."""
    return _draw_topomap_erpimage_psd_variance(ica, inst, **kwargs)


__getattr__ = figure_getattr(__name__)
