"""Sensor topography primitives shared by the library and legacy renderers."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from brainplot._house import ERP_CMAP, MM, TOPO, common_sphere
from brainplot._inputs import require_voltage, scale_eeg, seconds
from brainplot._parts import LOOKS, note, part_looks, size_in, tag
from brainplot._style import resolve_active_style
from brainplot._render._axes import apply_style, house_font, new_ax, own_colorbar, style_colorbar


def _root_figure(obj):
    """Return the root Matplotlib Figure for an Axes, SubFigure, or Figure."""
    fig = getattr(obj, "figure", obj)
    while getattr(fig, "figure", None) is not None and fig.figure is not fig:
        fig = fig.figure
    return fig


TOPO_BANDS = 10  # colour steps from one end of the scale to the other; even, so zero falls on an edge


def banded_cmap(cmap, n: int | None = None):
    """``cmap`` cut into ``n`` flat steps (the active style's number by default), the same in a map and its colour bar."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    from .._style import resolve_active_style

    n = resolve_active_style().topo_steps if n is None else n
    cm = colormaps[cmap] if isinstance(cmap, str) else cmap
    return cm if cm.N <= 32 else ListedColormap(cm(np.linspace(0, 1, n)), name=f"{cm.name}_{n}")


def _style_topomap_contours(cn) -> None:
    """Hairline dotted contours on the edges between colour steps; plain black lines when the style asks for them."""
    from .._style import resolve_active_style

    if cn is None or not hasattr(cn, "levels"):
        return
    mode = resolve_active_style().topo_contours
    if mode == "solid":
        cn.set(edgecolor="black", linewidth=0.45, linestyle="solid")
        return
    if mode == "hairline":
        cn.set(edgecolor=(0.10, 0.12, 0.15, 0.30), linewidth=0.3, linestyle="solid")
        return
    try:
        cn.set_edgecolor((0.12, 0.12, 0.12, 0.7))
        cn.set_linewidth(0.3)
        cn.set_linestyle([(0, (1.0, 2.2))] * len(cn.levels))
    except Exception:
        pass


def _style_head_outline(ax, look=None) -> None:
    from matplotlib.collections import PathCollection

    head = LOOKS["topomap"]["head"] if look is None else look("head")
    dot = LOOKS["topomap"]["sensor"]

    for ln in ax.lines:
        if ln.get_linestyle() != "None" and ln.get_linewidth() > 0:  # sensor and mask markers have no line
            ln.set(visible=False) if head is None else ln.set(**head)
            tag("head", ln)
    for dots in ax.collections:
        if isinstance(dots, PathCollection):  # MNE draws every electrode as a hollow ring
            use = dot if look is None else look("sensor", show=True)
            dots.set(facecolor=use["color"], linewidth=0, sizes=[use["size"] ** 2], alpha=use["alpha"])
            tag("sensor", dots)


def _validate_topomap_min_channels(values, pos=None) -> None:
    """Reject < 2 channels before calling mne.viz.plot_topomap (which leaks IndexError)."""
    vals_arr = np.atleast_1d(np.asarray(values, dtype=float))
    if vals_arr.size < 2:
        ch_desc = (
            list(pos["ch_names"]) if pos is not None and hasattr(pos, "__getitem__") and "ch_names" in pos else None
        )
        suffix = f" ({ch_desc})" if ch_desc else ""
        raise ValueError(
            f"Scalp topomap interpolation requires at least 2 channels with sensor positions "
            f"(got {vals_arr.size}{suffix}). Use bp.erp.plot(...) for single-channel data or supply >= 2 channels."
        )


def draw_topomap(values, pos, *, axes, show=False, legacy=False, look=None, **kwargs):
    """Draw a prepared map using MNE; callers supply the axis and render settings, ``look`` the looks of the parts."""
    from mne.viz import plot_topomap

    from .._style import resolve_active_style

    _validate_topomap_min_channels(values, pos)
    vlim = kwargs.get("vlim")
    if not legacy and vlim is not None and None not in vlim:
        kwargs["cmap"] = banded_cmap(kwargs.get("cmap") or ERP_CMAP)
        kwargs.setdefault("res", 256)  # 64 pixels leave stairs on the edges between steps
        if resolve_active_style().topo_contours == "none":
            kwargs["contours"] = 0
        elif np.size(kwargs.get("contours", 1)) > 1 or kwargs.get("contours", 1):
            n = kwargs["cmap"].N if kwargs["cmap"].N <= 32 else 8  # a smooth map needs only a few lines
            kwargs["contours"] = np.linspace(*map(float, vlim), min(n, 16) + 1)[1:-1]
    if look is not None:
        surface, lines = look("image"), look("contour")
        if surface is None:
            raise ValueError("the image of a topomap cannot be switched off; it is the figure.")
        if lines is None:
            kwargs["contours"] = 0
    before = set(axes.lines)
    im, cn = plot_topomap(values, pos, axes=axes, show=show, **kwargs)
    axes._brainplot_is_topomap = True
    tag("image", im)
    if cn is not None:
        tag("contour", cn)
    tag("significance", *(ln for ln in axes.lines if ln not in before and ln.get_linestyle() == "None"))
    tag("label", *axes.texts)
    if not legacy:
        _style_topomap_contours(cn)
        if look is not None:
            if surface["alpha"] is not None:
                im.set_alpha(surface["alpha"])
            for prop, value in (lines or {}).items():
                if value is not None:
                    cn.set(**{"edgecolor" if prop == "color" else prop: value})  # color would fill the rings
        _style_head_outline(axes, look)
        # Align top edge of aspect='equal' topomaps with adjacent rectangular subplots so row titles align.
        axes.set_anchor("N")
    return im, cn


def _picked_info(info, picks, ch_type):
    import mne

    if not isinstance(info, mne.Info):
        raise ValueError("An mne.Info with sensor positions is required for topomaps.")
    names = info["ch_names"]
    good = [i for i, name in enumerate(names) if name not in info["bads"]]
    channel_types = info.get_channel_types()
    if picks is None:
        idx = [i for i in good if ch_type is None or channel_types[i] == ch_type]
    else:
        if isinstance(picks, (str, int, np.integer)):
            picks = [picks]
        idx = []
        for pick in picks:
            if isinstance(pick, str) and pick in names:
                idx.append(names.index(pick))
            elif isinstance(pick, (int, np.integer)) and not isinstance(pick, (bool, np.bool_)):
                if not 0 <= pick < len(names):
                    raise ValueError(f"Unknown channel index: {pick!r}")
                idx.append(int(pick))
            else:
                raise ValueError(f"Unknown channel: {pick!r}")
        if len(set(idx)) != len(idx):
            raise ValueError("picks must not contain duplicate channels.")
        if any(i not in good for i in idx):
            raise ValueError("picks includes channels marked bad in info.")
    if not idx:
        raise ValueError("No channels match picks or ch_type.")
    selected_types = {channel_types[i] for i in idx}
    if len(selected_types) != 1 or (ch_type is not None and selected_types != {ch_type}):
        raise ValueError("Topomaps require one channel type; use ch_type or picks to select it.")
    return mne.pick_info(info, idx, copy=True), idx, selected_types.pop()


_DIMENSIONLESS_UNITS = frozenset({"t", "F", "a.u.", "dB"})


def _factor(unit, kind, is_evoked):
    if is_evoked and unit is not None:
        raise ValueError("unit applies only to arrays; Evoked already stores data in SI units.")
    if not is_evoked and unit in _DIMENSIONLESS_UNITS:
        return 1.0
    if kind in {"eeg", "ecog", "seeg", "dbs"}:
        if is_evoked:
            return 1e6
        if unit is None:
            raise ValueError("Set unit='V', unit='mV' or unit='µV' for EEG arrays; times 单位为秒.")
        return scale_eeg(unit)
    native = {"mag": "T", "grad": "T/m"}
    if not is_evoked and (kind not in native or unit != native[kind]):
        raise ValueError(f"Specify the native SI unit for {kind!r} maps (mag='T', grad='T/m').")
    return 1.0


def _window_average(value):
    if value is None:
        return 0.0
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("average must be a non-negative width in seconds; times 单位为秒.")
    try:
        width = float(value)
    except (TypeError, ValueError):
        raise ValueError("average must be a non-negative width in seconds; times 单位为秒.") from None
    if not np.isfinite(width) or width < 0:
        raise ValueError("average must be a non-negative width in seconds; times 单位为秒.")
    return width


def _maps(data, info, picks, ch_type, unit, centers, average, mask, highlight_channels=None):
    import mne

    if mask is not None and highlight_channels is not None:
        raise ValueError("Cannot specify both 'mask' and 'highlight_channels'; pass one or the other.")
    is_evoked = isinstance(data, mne.Evoked)
    if is_evoked and info is not None:
        raise ValueError("Do not supply info alongside an Evoked; use its own info.")
    info = data.info if is_evoked else info
    picked, idx, kind = _picked_info(info, picks, ch_type)
    if len(picked["ch_names"]) < 2:
        raise ValueError(
            f"Scalp topomap interpolation requires at least 2 channels with sensor positions "
            f"(got {len(picked['ch_names'])}: {list(picked['ch_names'])}). "
            "Use bp.erp.plot(...) for single-channel data or supply >= 2 channels."
        )
    n_channels = len(info["ch_names"])
    if is_evoked and kind in {"eeg", "ecog", "seeg", "dbs"}:
        require_voltage(picked)
    scale = _factor(unit, kind, is_evoked)
    if is_evoked:
        if centers is None:
            raise ValueError("Specify a time or times for Evoked input; times 单位为秒 (times are in seconds).")
        t = np.asarray(data.times)
        if np.any(centers < t[0] - 1e-10) or np.any(centers > t[-1] + 1e-10):
            raise ValueError(f"times 单位为秒 (times are in seconds) and must fall within [{t[0]:g}, {t[-1]:g}] s.")
        width = _window_average(average)
        selected = data.data[idx]
        rows = []
        for center in centers:
            nearest = int(np.argmin(np.abs(t - center)))
            if width:
                inside = np.abs(t - center) <= width / 2 + 1e-10
                if not inside.any():
                    raise ValueError(
                        "An averaging window contains no samples; times 单位为秒 (times are in seconds), as is average."
                    )
                rows.append(selected[:, inside].mean(axis=1))
            else:
                rows.append(selected[:, nearest])
        values = np.asarray(rows, dtype=float)
    else:
        if average is not None:
            raise ValueError("average selects a window for Evoked input; array maps are already prepared.")
        if np.iscomplexobj(data):
            raise ValueError("Topomap data must be real.")
        raw = np.asarray(data, dtype=float)
        if raw.ndim == 1:
            raw = raw[np.newaxis, :]
        if raw.ndim != 2 or not len(raw) or raw.shape[1] != n_channels:
            raise ValueError("Map data require shape (n_channels,) or (n_maps, n_channels) matching info.")
        if centers is not None and len(centers) != len(raw):
            raise ValueError("The number of times (times 单位为秒) must match the number of array maps.")
        values = raw[:, idx]
    # MNE receives prepared values and private channel metadata only.
    values = values * scale
    if not np.isfinite(values).all():
        raise ValueError("Topomap data must be finite.")
    masks = [None] * len(values)
    if highlight_channels is not None:
        if isinstance(highlight_channels, str):
            hl_list = [highlight_channels]
        else:
            try:
                hl_list = list(highlight_channels)
            except TypeError as exc:
                raise ValueError("highlight_channels must be a channel name or sequence of channel names.") from exc
        if any(not isinstance(ch, str) or not ch.strip() for ch in hl_list):
            raise ValueError("highlight_channels entries must be non-empty channel name strings.")
        picked_names = list(picked["ch_names"])
        picked_set = set(picked_names)
        missing = [ch for ch in hl_list if ch not in picked_set]
        if missing:
            raise ValueError(f"Unknown channel(s) in highlight_channels: {missing!r}")
        hl_set = set(hl_list)
        hl_mask = np.array([ch in hl_set for ch in picked_names], dtype=bool)
        masks = [hl_mask] * len(values)
    elif mask is not None:
        supplied = np.asarray(mask)
        if supplied.dtype.kind != "b":
            raise ValueError("mask must contain boolean values.")
        if supplied.shape == (n_channels,):
            masks = [supplied[idx]] * len(values)
        elif supplied.shape == (len(values), n_channels):
            masks = list(supplied[:, idx])
        else:
            raise ValueError("mask must have shape (n_channels,) or (n_maps, n_channels) matching info.")
    return values, picked, kind, masks, idx, n_channels


# MNE joins masked sensors with a line unless told otherwise.


def _mask_mark(look) -> dict:
    return {
        "marker": look["marker"],
        "markerfacecolor": look["color"],
        "markeredgecolor": look["edgecolor"],
        "markeredgewidth": look["linewidth"],
        "markersize": look["size"],
        "linewidth": 0,
    }


_MASK_MARK = _mask_mark(LOOKS["topomap"]["significance"])
_MASK_MARK_LEGACY = {**_MASK_MARK, "markerfacecolor": "#111111", "markeredgewidth": 0.3, "markersize": 2.2}


def _resolve_sensor_kwargs(
    picked, idx, n_channels, *, sensors, names, mask_params, default_sensors, legacy=False, look=None, marked=False
):
    use_sensors = default_sensors if sensors is None else sensors
    if not (isinstance(use_sensors, bool) or (isinstance(use_sensors, str) and bool(use_sensors.strip()))):
        raise ValueError(f"sensors must be a boolean or a non-empty marker string; got {use_sensors!r}")

    merged_mask_params = dict(_MASK_MARK_LEGACY if legacy else _MASK_MARK)
    if look is not None and not legacy:
        if look("sensor", show=bool(use_sensors)) is None:
            use_sensors = False
        elif not use_sensors:
            use_sensors = True
        mark = look("significance") if marked else None
        if mark is not None:
            merged_mask_params = _mask_mark(mark)
    if mask_params is not None:
        if not isinstance(mask_params, Mapping):
            raise ValueError("mask_params must be a dictionary of Matplotlib marker keyword arguments.")
        merged_mask_params.update(mask_params)

    resolved_names = None
    if names is True:
        resolved_names = list(picked["ch_names"])
    elif names is not None and names is not False:
        if isinstance(names, str):
            raise ValueError("names must be a boolean or a sequence of channel label strings.")
        try:
            name_list = list(names)
        except TypeError as exc:
            raise ValueError("names must be a boolean or a sequence of channel label strings.") from exc
        if any(not isinstance(s, str) for s in name_list):
            raise ValueError("names must contain only strings.")
        if len(name_list) == len(picked["ch_names"]):
            resolved_names = name_list
        elif len(name_list) == n_channels:
            resolved_names = [name_list[i] for i in idx]
        else:
            raise ValueError(
                f"names length ({len(name_list)}) must match picked channels ({len(picked['ch_names'])}) "
                f"or input info channels ({n_channels})."
            )

    extra = {"sensors": use_sensors, "mask_params": merged_mask_params}
    if resolved_names is not None:
        extra["names"] = resolved_names
    return extra


def _house_maps(vlim, values, picked, kind, cmap):
    lo, hi = (None, None) if vlim is None else vlim
    if (lo is not None and not np.isfinite(lo)) or (hi is not None and not np.isfinite(hi)):
        raise ValueError("vlim endpoints must be finite or None.")
    sphere = common_sphere(picked)
    if lo is None or hi is None:
        # Match the spec: cubic interpolation can overshoot the largest
        # sensor value, so measure the displayed field, not just the input.
        from brainplot._slide_helpers import TopomapGridInterpolator, shared_vmax

        interpolator = TopomapGridInterpolator(
            picked,
            sphere,
            image_interp=TOPO["image_interp"],
            extrapolate=TOPO["extrapolate"],
            ch_type=kind,
        )
        power = max(
            float(np.max(np.abs(values))),
            shared_vmax(
                values,
                picked,
                sphere,
                image_interp=TOPO["image_interp"],
                interpolator=interpolator,
                ch_type=kind,
            ),
        )
        lo = -max(power, 1e-6) if lo is None else lo
        hi = max(power, 1e-6) if hi is None else hi
    if lo >= hi:
        raise ValueError("vlim must be ordered as (min, max), with min < max.")
    return dict(
        vlim=(lo, hi),
        cmap=ERP_CMAP if cmap is None else cmap,
        contours=np.linspace(lo, hi, TOPO["contours"] + 1),
        sphere=sphere,
        extrapolate=TOPO["extrapolate"],
        image_interp=TOPO["image_interp"],
        sensors=False,
        mask_params=dict(_MASK_MARK),
    )


def _time_centers(times):
    if times is None:
        return None
    # Values are sampling requests, not a time series; repeats and explicit ordering are allowed.
    try:
        arr = np.asarray(times)
    except (TypeError, ValueError) as exc:
        raise ValueError("times must be a 1D sequence; times 单位为秒 (times are in seconds).") from exc
    if arr.ndim != 1 or not arr.size:
        raise ValueError("times must be a non-empty 1D array of map centers; times 单位为秒 (times are in seconds).")
    return np.array([seconds([value], size=1, name="times")[0] for value in arr], dtype=float)


def plot_topomap(
    data,
    *,
    info=None,
    time=None,
    average=None,
    picks=None,
    ch_type=None,
    unit=None,
    vlim=None,
    mask=None,
    cmap=None,
    sensors=None,
    names=None,
    mask_params=None,
    highlight_channels=None,
    label=None,
    label_loc=None,
    label_size=None,
    label_weight=None,
    row_label=None,
    compose=False,
    ax=None,
    cax=None,
    subfig=None,
    colorbar=None,
    style=None,
):
    """Draw one sensor topography on a Matplotlib Axes.

    Parameters
    ----------
    data : mne.Evoked or array-like, shape (n_channels,)
        Evoked containing sensor locations, or prepared values ordered as ``info``.
    info : mne.Info | None
        Channel and montage metadata. Required for arrays, not accepted for Evoked.
    time : float | None
        Requested center in seconds (times 单位为秒), required for Evoked.
        Unless averaging, the nearest sample is used. For a prepared array,
        the center is optional and only sets the title, displayed in ms.
    average : float | None
        Width in seconds of a window centered on ``time``; available sample values
        in the window are averaged. If None or zero, use the nearest sample.
    picks : str, int, sequence of str or int, or None, optional
        Channels to draw. By default use unmarked channels of the chosen type.
    ch_type : str | None
        Sensor type. Required if otherwise the selection mixes channel types.
    unit : str | None
        Required for arrays: V, mV or µV for EEG, T for magnetometers, T/m for
        gradiometers. Evoked uses its native SI units. EEG is shown in µV.
    vlim : tuple of float | None
        Color limits in displayed units. With None, use a symmetric scale
        covering the interpolated field, as in the ERP spec.
    mask : array-like of bool | None
        Sensor significance mask aligned to the input channel order.
    cmap : str or matplotlib.colors.Colormap | None
        Color map override. None uses the ERP spec's diverging colormap.
    ax : matplotlib.axes.Axes | None
        Axes to draw on; otherwise create one. Existing data are not cleared.
    cax : matplotlib.axes.Axes | None
        Optional separate colorbar Axes in the same root Figure.
    subfig : matplotlib.figure.SubFigure | None
        Optional SubFigure slot to populate without mutating the parent Figure's
        size, facecolor, or layout engine.
    style : str or brainplot.Style | None
        brain-plot style override. It does not configure Matplotlib globally.

    Returns
    -------
    matplotlib.axes.Axes
        The created or supplied Axes.

    Examples
    --------
    >>> import mne
    >>> import brainplot as bp
    >>> channels = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1", "O2"]
    >>> info = mne.create_info(channels, sfreq=100, ch_types="eeg")
    >>> _ = info.set_montage("biosemi64")
    >>> ax = bp.plot_topomap([-2, -1, 1, 3, 1, 2, 2], info=info,
    ...                      time=0.3, unit="uV")
    """
    centers = None if time is None else _time_centers([time])
    values, picked, kind, masks, idx, n_channels = _maps(
        data, info, picks, ch_type, unit, centers, average, mask, highlight_channels=highlight_channels
    )
    if len(values) != 1:
        raise ValueError("plot_topomap requires exactly one map; use plot_topomap_row for multiple maps.")
    from .._style import resolve_style

    active_style = resolve_style(style)
    look = part_looks("topomap", active_style) if active_style.name != "legacy" else None
    use_cmap = active_style.cmap if cmap is None else cmap
    if look is not None:
        use_cmap = (look("image", cmap=cmap) or {"cmap": use_cmap})["cmap"]
    house = _house_maps(vlim, values, picked, kind, use_cmap)
    house.update(
        _resolve_sensor_kwargs(
            picked,
            idx,
            n_channels,
            sensors=sensors,
            names=names,
            mask_params=mask_params,
            default_sensors=active_style.topomap_sensors,
            legacy=active_style.name == "legacy",
            look=look,
            marked=any(m is not None and np.any(m) for m in masks),
        )
    )
    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")
    if cax is not None and ax is None and subfig is None:
        raise ValueError("Supply 'ax' or 'subfig' when passing an explicit colorbar 'cax'.")

    from matplotlib.axes import Axes
    from matplotlib.figure import SubFigure

    own_fig = ax is None and subfig is None
    auto_subfig_cax = None
    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        if cax is None and active_style.name != "legacy":
            ax, auto_subfig_cax = subfig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 0.08]})
        else:
            ax = subfig.add_subplot(111)
    else:
        ax = new_ax(ax, mode="topomap", style=style)

    active_cax = cax if cax is not None else auto_subfig_cax
    if cax is not None:
        if not isinstance(cax, Axes) or cax is ax or _root_figure(cax) is not _root_figure(ax):
            raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")

    spec = apply_style(ax, style, mode="topomap")
    cbar_unit = (
        str(unit)
        if unit in _DIMENSIONLESS_UNITS
        else {"eeg": "µV", "ecog": "µV", "seeg": "µV", "dbs": "µV", "mag": "T", "grad": "T/m"}.get(kind, "")
    )
    im, _cn = draw_topomap(
        values[0],
        picked,
        axes=ax,
        ch_type=kind,
        mask=_shown_mask(look, masks[0]),
        legacy=(spec.name == "legacy"),
        look=look,
        **house,
    )
    _note_range(values, house["vlim"], cbar_unit, masks)
    if cbar_unit:
        ax._brainplot_cbar_unit = cbar_unit
    bar = None
    if look is not None and not compose and (active_cax is not None or own_fig):
        bar = look("colorbar", show=colorbar)
        if bar is None and active_cax is not None:
            active_cax.set_visible(False)
            active_cax = None
    elif colorbar is not None:
        raise ValueError("colorbar= has no effect here: this map draws no colour bar of its own.")
    if active_cax is not None and not compose:
        cb = _root_figure(ax).colorbar(im, cax=active_cax)
        style_colorbar(
            cb,
            vlim=None if spec.name == "legacy" else house["vlim"],
            label=cbar_unit if bar is None else bar["label"] or cbar_unit,
            size=6 if bar is None else bar["font_size"],
        )
        tag("colorbar", cb.ax)
    elif own_fig and not compose and spec.name != "legacy":
        from .._house import MM
        from .._tokens import LAYOUT_TOKENS

        size = LAYOUT_TOKENS.topo_single_fig_w_mm * MM, LAYOUT_TOKENS.topo_single_fig_h_mm * MM
        ax.figure.set_size_inches(*size_in(size), forward=True)
        ax.figure.set_layout_engine("constrained")
        if bar is not None:
            cb = own_colorbar(
                ax,
                im,
                vlim=house["vlim"],
                label=bar["label"] or cbar_unit,
                shrink=0.72 if bar["length"] is None else bar["length"],
                size=bar["font_size"],
            )
            tag("colorbar", cb.ax)
    elif own_fig and spec.name == "legacy":
        from .._house import MM
        from .._tokens import LAYOUT_TOKENS

        ax.figure.set_size_inches(
            LAYOUT_TOKENS.topo_single_fig_h_mm * MM,
            LAYOUT_TOKENS.topo_single_fig_h_mm * MM,
            forward=True,
        )
    has_label = label is not None and str(label) != ""
    named = {"color": spec.ink, "font_size": spec.tick_size, "font_weight": None, "loc": None}
    if look is not None and (has_label or centers is not None):
        time_only = None if has_label else {"font_size": max(6.5, spec.tick_size)}
        named = look("label", base=time_only, font_size=label_size, font_weight=label_weight, loc=label_loc)
    elif look is None:
        named.update(font_size=label_size or spec.tick_size, font_weight=label_weight, loc=label_loc)
    if named is None:
        pass
    elif has_label:
        where = named["loc"] or "below"
        if where not in _LABEL_SPOTS:
            raise ValueError(f"label_loc must be 'below', 'above', or 'left'; got {where!r}.")
        x, y, ha, va = _LABEL_SPOTS[where]
        weight = {} if named["font_weight"] is None else {"fontweight": named["font_weight"]}
        fp = house_font(float(named["font_size"]), legacy=(spec.name == "legacy"))
        text = ax.text(
            x, y, str(label), transform=ax.transAxes, ha=ha, va=va, color=named["color"], fontproperties=fp, **weight
        )
        tag("label", text)
    elif centers is not None:
        lbl = f"{centers[0] * 1000:g} ms"
        if spec.name == "legacy":
            ax.set_title(lbl, color=spec.ink, fontproperties=house_font(6.5))
        else:
            where = named["loc"] or "below"
            if where not in _LABEL_SPOTS:
                raise ValueError(f"label loc must be 'below', 'above', or 'left'; got {where!r}.")
            kw = {"color": named["color"], "fontproperties": house_font(named["font_size"])}
            if named["font_weight"] is not None:
                kw["fontweight"] = named["font_weight"]
            if where == "below":
                text = ax.set_xlabel(lbl, labelpad=2, **kw)
            else:
                x, y, ha, va = _LABEL_SPOTS[where]
                text = ax.text(x, y, lbl, transform=ax.transAxes, ha=ha, va=va, **kw)
            tag("label", text)
    if row_label is not None and str(row_label) != "":
        use_fs = spec.tick_size if label_size is None else float(label_size)
        fp_row = house_font(use_fs, legacy=(spec.name == "legacy"))
        ax.text(
            -0.10,
            0.5,
            str(row_label),
            transform=ax.transAxes,
            ha="right",
            va="center",
            color=spec.ink,
            fontproperties=fp_row,
        )
    return ax


_LABEL_SPOTS = {
    "below": (0.5, -0.06, "center", "top"),
    "above": (0.5, 1.04, "center", "bottom"),
    "left": (-0.10, 0.5, "right", "center"),
}


def _shown_mask(look, mask):
    """The significance mask, unless that part is off."""
    return mask if mask is None or look is None or look("significance") is not None else None


def _note_range(values, vlim, unit, masks) -> None:
    """Say in the caption what the colours span, whether maps share it, and what it cuts off."""
    lo, hi = (f"{v:.3g}".replace("-", "−") for v in vlim)
    shared = ", the same for all maps" if len(values) > 1 else ""
    note(f"Colour scale: {lo} to {hi}{' ' + unit if unit else ''}{shared}.")
    if np.min(values) < vlim[0] - 1e-9 or np.max(values) > vlim[1] + 1e-9:
        note("Values beyond the scale take the end colours.")
    if any(m is not None and np.any(m) for m in masks):
        note("Marked electrodes: significant by the author's test.")


def level_with_head(row, cax, length=None):
    """The automatic bar beside a row of maps, moved level with the head circles instead of the boxes with the nose."""
    from .._compose import head_center_frac

    mid = head_center_frac(row[-1]) if cax in row[-1].child_axes else None
    if mid is None:
        return cax
    cax.remove()
    length = 0.84 if length is None else length
    return row[-1].inset_axes([1.12, mid - length / 2, 0.12, length])


def _row_axes(axes, n_maps, cax, legacy=False, subfig=None):
    from matplotlib.axes import Axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure

    if axes is not None and subfig is not None:
        raise ValueError("Cannot specify both 'axes' and 'subfig'.")

    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        root_fig = _root_figure(subfig)
        if cax is None:
            grid_axes = list(
                subfig.subplots(
                    1,
                    n_maps + 1,
                    squeeze=False,
                    gridspec_kw={"width_ratios": [1.0] * n_maps + [0.09]},
                )[0]
            )
            row = grid_axes[:n_maps]
            auto_cax = grid_axes[-1]
            subfig._brainplot_map_axes = row
            return root_fig, row, auto_cax
        row = list(subfig.subplots(1, n_maps, squeeze=False)[0])
        if cax is not None and (not isinstance(cax, Axes) or _root_figure(cax) is not root_fig or cax in row):
            raise ValueError("cax must be a separate Matplotlib Axes in the same Figure.")
        subfig._brainplot_map_axes = row
        return root_fig, row, cax

    if axes is None:
        if cax is not None:
            raise ValueError("Supply both axes and cax when using an existing colorbar Axes.")
        from .._tokens import LAYOUT_TOKENS, snap_width_mm

        topo_s = LAYOUT_TOKENS.topo_row_mm
        w_mm = snap_width_mm(topo_s * n_maps + 3.0 * max(0, n_maps - 1) + 18.0)
        h_mm = topo_s + 16.0
        w_mm, h_mm = (v / MM for v in size_in((w_mm * MM, h_mm * MM)))
        fig = Figure(figsize=(w_mm * MM, h_mm * MM), dpi=300, facecolor=resolve_active_style().facecolor)
        FigureCanvasAgg(fig)
        left_mm, right_mm, top_mm, bottom_mm = 3.0, 20.0, 9.0, 7.5
        gap_mm = 2.0
        slot_w = (w_mm - left_mm - right_mm - (n_maps - 1) * gap_mm) / n_maps
        slot_h = h_mm - top_mm - bottom_mm
        size_mm = min(slot_w, slot_h)
        y0_mm = bottom_mm + 0.5 * (slot_h - size_mm)
        row = [
            fig.add_axes(
                [
                    (left_mm + i * (slot_w + gap_mm) + 0.5 * (slot_w - size_mm)) / w_mm,
                    y0_mm / h_mm,
                    size_mm / w_mm,
                    size_mm / h_mm,
                ]
            )
            for i in range(n_maps)
        ]
        # Keep the shared colorbar as an inset child axis on the rightmost head
        # so len(fig.axes) == n_maps and d.axes[-1].child_axes[0] stays valid.
        auto_cax = row[-1].inset_axes([1.12, 0.08, 0.12, 0.84])
        return fig, row, auto_cax
    arr = np.asarray(axes, dtype=object)
    if arr.ndim == 0:
        arr = arr[np.newaxis]
    if arr.ndim == 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 1 or len(arr) != n_maps or not all(isinstance(ax, Axes) for ax in arr):
        raise ValueError(f"axes must be one row of {n_maps} Matplotlib Axes.")
    row = list(arr)
    fig = _root_figure(row[0])
    if len({id(ax) for ax in row}) != n_maps or any(_root_figure(ax) is not fig for ax in row):
        raise ValueError("Supplied axes must be distinct and belong to the same Figure.")
    if cax is not None and (not isinstance(cax, Axes) or _root_figure(cax) is not fig or cax in row):
        raise ValueError("cax must be a separate Matplotlib Axes in the same Figure.")
    return fig, row, cax


def plot_topomap_row(
    data,
    *,
    info=None,
    times=None,
    average=None,
    picks=None,
    ch_type=None,
    unit=None,
    vlim=None,
    labels=None,
    mask=None,
    cmap=None,
    sensors=None,
    names=None,
    mask_params=None,
    highlight_channels=None,
    axes=None,
    cax=None,
    subfig=None,
    group_title=None,
    colorbar=None,
    style=None,
):
    """Draw a row of sensor topographies with a common color scale.

    Parameters
    ----------
    data : mne.Evoked or array-like, shape (n_maps, n_channels)
        Evoked from which maps are extracted, or already prepared maps ordered
        as ``info``. One 1D array can also be given.
    info : mne.Info | None
        Channel and montage metadata. Required for arrays, not accepted for Evoked.
    times : array-like of float | None
        Map centers; times are in seconds (times 单位为秒). Required for Evoked where order
        determines panel order. For prepared arrays, these are optional centers
        used only in titles (displayed in ms unless ``labels`` overrides them).
    average : float | None
        Evoked averaging-window width in seconds; None or zero uses the closest sample.
    picks : str, int, sequence of str or int, or None, optional
        Channel selector. Defaults to unmarked channels of the selected type.
    ch_type : str | None
        Sensor type. Required if otherwise the selection mixes channel types.
    unit : str | None
        Required for arrays: V, mV or µV for EEG, T for magnetometers, T/m for
        gradiometers. Evoked uses its native SI units. EEG is shown in µV.
    vlim : tuple of float | None
        Common color limits in displayed units; defaults derived from all maps.
    labels : sequence of str | None
        An optional title per map; otherwise use the requested time if supplied.
    mask : array-like of bool | None
        A shared sensor mask, or one per map, aligned to the input channel order.
    cmap : str or matplotlib.colors.Colormap | None
        Color map override. None uses the ERP spec's diverging colormap.
    axes : matplotlib.axes.Axes, sequence of matplotlib.axes.Axes, or None
        One row of distinct Axes in the same Figure (one Axes for a single
        map), or None to create a Figure.
    cax : matplotlib.axes.Axes | None
        Separate colorbar Axes in the same Figure. No automatic colorbar layout.
    subfig : matplotlib.figure.SubFigure | None
        Optional SubFigure slot to populate without mutating the parent Figure's
        size, facecolor, or layout engine.
    style : str or brainplot.Style | None
        brain-plot style override. It does not configure Matplotlib globally.

    Returns
    -------
    matplotlib.figure.Figure
        The created Figure, or the Figure containing the supplied Axes.

    Examples
    --------
    >>> import mne
    >>> import brainplot as bp
    >>> channels = ["Fp1", "Fp2", "C3", "Cz", "C4", "O1", "O2"]
    >>> info = mne.create_info(channels, sfreq=100, ch_types="eeg")
    >>> _ = info.set_montage("biosemi64")
    >>> maps = [[-2, -1, 1, 3, 1, 2, 2], [1, 1, -2, 2, 3, -1, 2]]
    >>> fig = bp.plot_topomap_row(maps, info=info, times=[0.1, 0.3],
    ...                           unit="uV")
    """
    centers = _time_centers(times)
    values, picked, kind, masks, idx, n_channels = _maps(
        data, info, picks, ch_type, unit, centers, average, mask, highlight_channels=highlight_channels
    )
    if labels is None:
        labels = [f"{t * 1000:g} ms" for t in centers] if centers is not None else [None] * len(values)
    elif isinstance(labels, str) or len(labels) != len(values):
        raise ValueError("labels must have one title per map.")
    from .._style import resolve_style

    active_style = resolve_style(style)
    look = part_looks("topomap", active_style) if active_style.name != "legacy" else None
    use_cmap = active_style.cmap if cmap is None else cmap
    if look is not None:
        use_cmap = (look("image", cmap=cmap) or {"cmap": use_cmap})["cmap"]
    if vlim is None and len(values) >= 4 and active_style.name != "legacy":
        from .._compose import shared_topo_scale

        vlim, use_cmap = shared_topo_scale(values, picked, use_cmap, ch_type=kind)
    house = _house_maps(vlim, values, picked, kind, use_cmap)
    house.update(
        _resolve_sensor_kwargs(
            picked,
            idx,
            n_channels,
            sensors=sensors,
            names=names,
            mask_params=mask_params,
            default_sensors=active_style.topomap_sensors,
            legacy=active_style.name == "legacy",
            look=look,
            marked=any(m is not None and np.any(m) for m in masks),
        )
    )
    is_legacy = active_style.name == "legacy"
    unit_lbl = None
    if unit in _DIMENSIONLESS_UNITS:
        unit_lbl = str(unit)
    elif kind in {"eeg", "ecog", "seeg", "dbs"}:
        unit_lbl = "µV"
    elif kind in {"mag", "grad"}:
        unit_lbl = "T" if kind == "mag" else "T/m"
    fig, row, active_cax = _row_axes(axes, len(values), cax, legacy=is_legacy, subfig=subfig)
    for ax, val, name, marked in zip(row, values, labels, masks):
        spec = apply_style(ax, style, mode="topomap")
        im, _ = draw_topomap(
            val, picked, axes=ax, ch_type=kind, mask=_shown_mask(look, marked), legacy=is_legacy, look=look, **house
        )
        if unit_lbl is not None:
            ax._brainplot_cbar_unit = unit_lbl
        named = {"color": spec.ink, "font_size": spec.tick_size, "font_weight": None, "loc": None}
        if name is not None and look is not None:
            named = look("label")
        if name is not None and named is not None:
            where = named["loc"] or "below"  # house rule: names sit below the head
            if where not in ("below", "above"):
                raise ValueError(f"label loc must be 'below' or 'above' in a row of maps; got {where!r}.")
            x, y, ha, va = _LABEL_SPOTS[where]
            text = ax.text(
                x,
                y,
                name,
                transform=ax.transAxes,
                ha=ha,
                va=va,
                color=named["color"],
                fontproperties=house_font(named["font_size"], legacy=is_legacy),
            )
            if named["font_weight"] is not None:
                text.set_fontweight(named["font_weight"])
            tag("label", text)
    if group_title and not is_legacy:
        title_target = subfig if subfig is not None else fig
        title_target.suptitle(
            group_title, color=active_style.ink, fontproperties=house_font(active_style.title_size), fontweight="bold"
        )
    _note_range(values, house["vlim"], unit_lbl, masks)
    own = {"font_size": 6, "length": None, "label": None}
    if active_cax is not None and look is not None:
        own = look("colorbar", show=colorbar)
    elif colorbar is not None:
        raise ValueError("colorbar= has no effect here: these maps draw no colour bar of their own.")
    if active_cax is not None and own is None:
        active_cax.set_visible(False)
    elif active_cax is not None:
        bar = fig.colorbar(im, cax=active_cax if is_legacy else level_with_head(row, active_cax, own["length"]))
        style_colorbar(bar, vlim=house["vlim"], label=own["label"] or unit_lbl, size=own["font_size"])
        tag("colorbar", bar.ax)
    return fig
