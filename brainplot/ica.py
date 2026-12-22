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
from ._house import MM
from ._namespace import FIGURES, figure_getattr, validate_kind
from ._pipeline import (
    apply_post_plot_options,
    collect_post_plot_options,
    extract_style_overrides,
    root_figure,
    scoped_style,
)

__all__ = ["plot", "topomap", "topomap_erpimage_psd_variance", "properties"]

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
        Optional target containers for composition inside ``bp.mosaic``.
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
        return topomap_erpimage_psd_variance(ica, inst=inst, picks=picks, subfig=subfig, style=style, **kwargs)
    return topomap(ica, picks=picks, ax=ax, subfig=subfig, cax=cax, style=style, **kwargs)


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
    _validate_ica_object(ica)
    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")

    if style is not None:
        kwargs["style"] = style
    post_opts = collect_post_plot_options(kwargs)
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}))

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
        is_legacy = active.name == "legacy"

        def _draw_one(target_ax: Any, vals: np.ndarray, comp_idx: int):
            spec = apply_style(target_ax, style, mode="topomap")
            is_excl = comp_idx in excluded
            im, _ = draw_topomap(vals, picked, axes=target_ax, ch_type=ch_type, legacy=is_legacy, **house)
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
                    fontproperties=house_font(6.8, legacy=is_legacy),
                    fontstyle="italic",
                    pad=2,
                )
            else:
                target_ax.set_title(
                    lbl,
                    color=spec.ink,
                    fontproperties=house_font(7.0, legacy=is_legacy),
                    pad=2,
                )
            return im

        n_sel = len(pick_indices)
        if ax is not None:
            if n_sel != 1:
                raise ValueError(
                    f"Passing ax= to bp.ica.topomap() requires exactly 1 component pick; got {n_sel}. "
                    "Use subfig= for multi-component grids."
                )
            im = _draw_one(ax, values[0], pick_indices[0])
            fig = root_figure(ax)
            if cax is not None:
                cb = fig.colorbar(im, cax=cax)
                style_colorbar(cb, vlim=house["vlim"], label="a.u.")
            primary_ax = ax
        else:
            use_ncols = max(1, min(int(ncols), n_sel))
            use_nrows = int(nrows) if nrows is not None else int(math.ceil(n_sel / use_ncols))
            if use_nrows * use_ncols < n_sel:
                raise ValueError(f"Grid {use_nrows}x{use_ncols} cannot fit {n_sel} ICA components.")

            has_title = "title" in post_opts and n_sel > 1
            if subfig is not None:
                if not isinstance(subfig, SubFigure):
                    raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
                container = subfig
                fig = root_figure(subfig)
            else:
                fig_w_mm = max(72.0, use_ncols * 34.0 + 18.0)
                fig_h_mm = max(54.0 if has_title else 46.0, use_nrows * 36.0 + (20.0 if has_title else 12.0))
                fig = Figure(figsize=(fig_w_mm * MM, fig_h_mm * MM), dpi=150, facecolor=active.facecolor)
                FigureCanvasAgg(fig)
                container = fig

            gs = container.add_gridspec(
                use_nrows,
                use_ncols + 1,
                width_ratios=[1.0] * use_ncols + [0.10],
                wspace=0.14,
                hspace=0.28,
                left=0.03,
                right=0.92,
                top=0.78 if has_title else 0.88,
                bottom=0.06,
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
        disp = Display(fig, primary_ax, kind="ica_components")
        if "title" in post_opts and n_sel > 1:
            fig.suptitle(
                str(post_opts.pop("title")),
                color=active.ink,
                fontproperties=house_font(8.5, legacy=is_legacy),
                fontweight="bold",
            )
        return apply_post_plot_options(disp, post_opts, active=active)


def _extract_component_epochs(ica: Any, inst: Any, comp_idx: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Extract (comp_epochs[n_ep, n_t], times_s, sfreq) from Epochs or Raw via ``ica.get_sources``."""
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


def topomap_erpimage_psd_variance(
    ica: Any,
    inst: Any = None,
    *,
    picks: int | Sequence[int] | None = None,
    psd_fmin: float = 0.0,
    psd_fmax: float | None = None,
    cmap: Any = None,
    sensors: Any = None,
    subfig: Any = None,
    style: Any = None,
    **kwargs: Any,
) -> Display:
    """Render a four-panel ICA component diagnostic property sheet using ``bp.mosaic``.

    Panels:
    1. Top-left: component scalp topography (``bp.topo.plot``)
    2. Top-right: single-trial epoch image with bottom average trace (``bp.erp.erpimage``)
    3. Bottom-left: component power spectral density (``bp.tfr.psd``)
    4. Bottom-right: per-epoch component variance

    Parameters
    ----------
    ica : mne.preprocessing.ICA
        Fitted MNE ICA instance.
    inst : mne.Epochs | mne.io.Raw
        Required epoched or continuous signal instance for trial activity, PSD, and variance.
    picks : int | sequence of int | None, optional
        Component index to inspect (defaults to ``0``).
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
    style_ov = extract_style_overrides(kwargs, keep=frozenset({"cmap"}))

    pick_indices = _resolve_ica_picks(ica, picks, default_first=True)
    comp_idx = pick_indices[0]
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

    with scoped_style(style_ov) as active:
        from . import erp, mosaic, tfr, topo
        from ._render._axes import apply_style, house_font, set_tick_fonts

        is_legacy = active.name == "legacy"

        if subfig is not None:
            from matplotlib.figure import SubFigure

            if not isinstance(subfig, SubFigure):
                raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
            gs = subfig.add_gridspec(2, 2, wspace=0.34, hspace=0.38)
            topo_sub = subfig.add_subfigure(gs[0, 0])
            img_sub = subfig.add_subfigure(gs[0, 1])
            psd_ax = subfig.add_subplot(gs[1, 0])
            var_ax = subfig.add_subplot(gs[1, 1])
            fig = root_figure(subfig)
        else:
            m = mosaic.mosaic(
                [["topo", "image"], ["psd", "variance"]],
                subfigure_keys=["topo", "image"],
                figsize=(140.0 * MM, 104.0 * MM),
                wspace=0.32,
                hspace=0.34,
                style=style,
            )
            topo_sub = m["topo"]
            img_sub = m["image"]
            psd_ax = m.ax("psd")
            var_ax = m.ax("variance")
            fig = m.fig

        # Panel 1: Scalp topomap
        topo_disp = topo.plot(
            comp_map,
            info=info,
            unit="a.u.",
            subfig=topo_sub,
            cmap=cmap,
            sensors=sensors,
        )
        comp_title = f"ICA{comp_idx:03d}" + (" (excluded)" if is_excl else "")
        topo_disp.ax.set_title(
            comp_title,
            color="#777777" if is_excl else active.ink,
            fontproperties=house_font(active.title_size, legacy=is_legacy),
            fontstyle="italic" if is_excl else "normal",
            pad=3,
        )

        # Panel 2: Single-trial ERP image
        img_disp = erp.erpimage(
            comp_epochs,
            times=times_s,
            unit="a.u.",
            subfig=img_sub,
            colorbar=True,
            vlim=(-img_lim, img_lim),
            show_ci=False,
        )
        img_disp.ax.set_title(
            "Epoch activity", fontproperties=house_font(active.title_size, legacy=is_legacy), color=active.ink, pad=2
        )

        # Panel 3: Power spectral density
        tfr.psd(freqs, psd_db, ax=psd_ax, ylabel="Power (dB)")
        psd_ax.set_title(
            "Spectrum", fontproperties=house_font(active.title_size, legacy=is_legacy), color=active.ink, pad=3
        )

        # Panel 4: Epoch variance
        apply_style(var_ax, style, mode="erp")
        ep_idx = np.arange(1, epoch_var.size + 1)
        col = active.colors[0]
        var_ax.scatter(ep_idx, epoch_var, s=12, color=col, alpha=0.8, linewidths=0, zorder=3)
        var_ax.plot(ep_idx, epoch_var, color=col, lw=0.75, alpha=0.45, zorder=2)
        var_ax.set_xlabel("Epoch", fontproperties=house_font(legacy=is_legacy))
        var_ax.set_ylabel("Variance (a.u.)", fontproperties=house_font(legacy=is_legacy))
        var_ax.set_title(
            "Epoch variance", fontproperties=house_font(active.title_size, legacy=is_legacy), color=active.ink, pad=3
        )
        set_tick_fonts(var_ax, legacy=is_legacy)

        fig._brainplot_provenance = {
            "steps": [
                {
                    "step": "ica_properties",
                    "status": "applied",
                    "params": {
                        "pick": comp_idx,
                        "excluded": is_excl,
                        "n_epochs": int(comp_epochs.shape[0]),
                    },
                }
            ]
        }

        if "title" in post_opts:
            fig.suptitle(
                str(post_opts.pop("title")),
                color=active.ink,
                fontproperties=house_font(8.5, legacy=is_legacy),
                fontweight="bold",
            )
        disp = Display(fig, topo_disp.ax, kind="ica_properties")
        return apply_post_plot_options(disp, post_opts, active=active)


properties = topomap_erpimage_psd_variance  # the name MNE users look for


__getattr__ = figure_getattr(__name__)
