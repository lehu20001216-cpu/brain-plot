"""Sensor topography primitives shared by every scalp map."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from brainplot._aliases import current_caller
from brainplot._house import ERP_CMAP, MM, TOPO, common_sphere
from brainplot._inputs import check_channels, check_mne_volts, parse_eeg_unit, require_voltage, seconds
from brainplot._masks import check_volts_array
from brainplot._parts import LOOKS, note, part_looks, size_in, tag
from brainplot._style import resolve_active_style
from brainplot._slide_helpers import scalp_channels
from brainplot._render._axes import apply_style, house_font, new_ax, own_colorbar, style_colorbar

from .._inputs import measurement_mask


def _root_figure(obj):
    """Return the root Matplotlib Figure for an Axes, SubFigure, or Figure."""
    fig = getattr(obj, "figure", obj)
    while getattr(fig, "figure", None) is not None and fig.figure is not fig:
        fig = fig.figure
    return fig


def map_steps() -> int:
    """Flat colours in a map: ``bp.theme(parts={"image": {"steps": 10}})``, else the number of the active style."""
    from .._style import resolve_active_style

    active = resolve_active_style()
    paper = active.parts.get("image")
    return (paper.get("steps") if isinstance(paper, dict) else None) or active.topo_steps


def banded_cmap(cmap, n: int | None = None):
    """``cmap`` cut into ``n`` flat steps (``map_steps`` by default), the same in a map and its colour bar."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    n = map_steps() if n is None else n
    cm = colormaps[cmap] if isinstance(cmap, str) else cmap
    return cm if cm.N <= 32 else ListedColormap(cm(np.linspace(0, 1, n)), name=f"{cm.name}_{n}")


def _style_topomap_contours(cn, stepped: bool = False) -> None:
    """Faint contours: dotted on the edges between flat colours, solid on a smooth map; or black if the style says so."""
    from .._style import resolve_active_style

    if cn is None or not hasattr(cn, "levels"):
        return
    mode = resolve_active_style().topo_contours
    if mode == "solid":
        cn.set(edgecolor="black", linewidth=0.45, linestyle="solid")
        return
    if mode == "hairline" and not stepped:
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
            ln.set(visible=False) if head is None else ln.set(color=head["color"], linewidth=head["width"])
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


_CONTOUR = {"color": "edgecolor", "width": "linewidth", "style": "linestyle", "alpha": "alpha"}


def draw_topomap(values, pos, *, axes, show=False, look=None, **kwargs):
    """Draw a prepared map using MNE; callers supply the axis and render settings, ``look`` the looks of the parts."""
    from mne.viz import plot_topomap

    from .._slide_helpers import centred
    from .._style import resolve_active_style

    _validate_topomap_min_channels(values, pos)
    vlim, stepped = kwargs.get("vlim"), False
    if vlim is not None and None not in vlim:
        surface = look("image") if look is not None else None
        kwargs["cmap"] = banded_cmap(kwargs.get("cmap") or ERP_CMAP, surface["steps"] if surface else None)
        stepped = kwargs["cmap"].N <= 32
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
    if "sphere" in kwargs:
        pos, kwargs["sphere"] = centred(pos, kwargs["sphere"])
    im, cn = plot_topomap(values, pos, axes=axes, show=show, **kwargs)
    axes._brainplot_is_topomap = True
    tag("image", im)
    if cn is not None:
        tag("contour", cn)
    tag("significance", *(ln for ln in axes.lines if ln not in before and ln.get_linestyle() == "None"))
    tag("name", *axes.texts)
    _style_topomap_contours(cn, stepped)
    if look is not None:
        if surface["alpha"] is not None:
            im.set_alpha(surface["alpha"])
        for prop, value in (lines or {}).items():
            if value is not None:
                cn.set(**{_CONTOUR[prop]: value})  # color would fill the rings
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
        shown = set(scalp_channels(info))
        idx = [i for i in good if (i in shown if ch_type is None else channel_types[i] == ch_type)]
    else:
        if isinstance(picks, str) and picks not in names and picks in channel_types:
            picks = [i for i in good if channel_types[i] == picks]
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
_PLAIN_VOLTAGE_UNITS = frozenset({"V", "mV", "uV", "µV", "μV"})


def _factor_and_label(unit, kind, is_evoked):
    if kind in {"eeg", "ecog", "seeg", "dbs"}:
        if not is_evoked and unit is None:
            raise ValueError("Set unit='V', unit='mV', or unit='uV' for EEG arrays.")
        return parse_eeg_unit(unit, is_evoked=is_evoked)
    if unit is not None and unit not in _PLAIN_VOLTAGE_UNITS:
        if not isinstance(unit, str) or not unit.strip():
            raise ValueError(f"unit must be a non-empty string; got {unit!r}.")
        return 1.0, unit, False
    native = {"mag": "T", "grad": "T/m"}
    if not is_evoked and (kind not in native or unit != native[kind]):
        raise ValueError(f"Specify the native SI unit for {kind!r} maps (mag='T', grad='T/m').")
    return 1.0, native.get(kind, ""), True


def _factor(unit, kind, is_evoked):
    return _factor_and_label(unit, kind, is_evoked)[0]


def _window_average(value):
    if value is None:
        return 0.0
    if isinstance(value, (bool, np.bool_)):
        raise ValueError("average must be a non-negative width in seconds.")
    try:
        width = float(value)
    except (TypeError, ValueError):
        raise ValueError("average must be a non-negative width in seconds.") from None
    if not np.isfinite(width) or width < 0:
        raise ValueError("average must be a non-negative width in seconds.")
    return width


def _resolve_topomap_masks(mask, is_evoked, n_channels, n_maps, idx, data_times, nearest_idx):
    supplied = np.asarray(mask)
    if supplied.dtype.kind != "b":
        raise ValueError("mask must contain boolean values.")
    is_ch_vec = supplied.shape == (n_channels,)
    is_map_by_ch = supplied.shape == (n_maps, n_channels)
    is_ch_by_t = is_evoked and supplied.shape == (n_channels, len(data_times))
    if is_map_by_ch and is_ch_by_t:
        raise ValueError(
            f"mask shape {supplied.shape} is ambiguous: it matches both (n_maps, n_channels) "
            f"and MNE's (n_channels, n_times); pass a 1-D (n_channels,) mask or use distinct counts."
        )
    if is_ch_vec:
        return [supplied[idx]] * n_maps
    if is_map_by_ch:
        return list(supplied[:, idx])
    if is_ch_by_t:
        # Match MNE mne/viz/topomap.py:3529-3536: slice mask at nearest sample time_idx even with average=.
        return [supplied[idx, ti] for ti in nearest_idx]
    extra = " or (n_channels, n_times)" if is_evoked else ""
    raise ValueError(f"mask must have shape (n_channels,), (n_maps, n_channels){extra} matching info.")


def check_map_volts(values, kind, unit, is_evoked):
    """Refuse EEG maps in µV where volts belong, and the other way round."""
    if kind not in {"eeg", "ecog", "seeg", "dbs"}:
        return
    who = f"bp.{current_caller.get() or 'topo.topomap'}"
    _, _, is_voltage = parse_eeg_unit(unit, is_evoked=is_evoked)
    if not is_voltage:
        return
    if is_evoked:
        check_mne_volts(values, who)
    elif unit in _PLAIN_VOLTAGE_UNITS:
        check_volts_array(values, unit, caller=who)


def _maps(data, info, picks, ch_type, unit, centers, average, mask, highlight_channels=None, check=True):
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
    scale, _, _ = _factor_and_label(unit, kind, is_evoked)
    nearest_idx: list[int] = []
    if is_evoked:
        if centers is None:
            raise ValueError("Specify times= (in seconds) for Evoked input.")
        t = np.asarray(data.times)
        if np.any(centers < t[0] - 1e-10) or np.any(centers > t[-1] + 1e-10):
            raise ValueError(f"times must be in seconds and fall within [{t[0]:g}, {t[-1]:g}] s.")
        width = _window_average(average)
        selected = data.data[idx]
        rows = []
        for center in centers:
            nearest = int(np.argmin(np.abs(t - center)))
            nearest_idx.append(nearest)
            if width:
                inside = measurement_mask(t, center - width / 2, center + width / 2)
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
            raise ValueError("The number of times must match the number of array maps.")
        values = raw[:, idx]
    # MNE receives prepared values and private channel metadata only.
    if check:
        check_map_volts(values, kind, unit, is_evoked)
    values = values * scale
    check_channels(values.T, [info["ch_names"][i] for i in idx], "Scalp map")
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
        masks = _resolve_topomap_masks(
            mask, is_evoked, n_channels, len(values), idx, data.times if is_evoked else (), nearest_idx
        )
    return values, picked, kind, masks, idx, n_channels


# MNE joins masked sensors with a line unless told otherwise.


def _mask_mark(look) -> dict:
    return {
        "marker": look["marker"],
        "markerfacecolor": look["color"],
        "markeredgecolor": look["edge_color"],
        "markeredgewidth": look["edge_width"],
        "markersize": look["size"],
        "linewidth": 0,
    }


_MASK_MARK = _mask_mark(LOOKS["topomap"]["significance"])


def _resolve_sensor_kwargs(
    picked, idx, n_channels, *, sensors, names, mask_params, default_sensors, look=None, marked=False
):
    use_sensors = default_sensors if sensors is None else sensors
    if not (isinstance(use_sensors, bool) or (isinstance(use_sensors, str) and bool(use_sensors.strip()))):
        raise ValueError(f"sensors must be a boolean or a non-empty marker string; got {use_sensors!r}")

    merged_mask_params = dict(_MASK_MARK)
    if look is not None:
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
    if isinstance(times, (int, float, np.integer, np.floating)) and not isinstance(times, (bool, np.bool_)):
        return np.array([seconds([float(times)], size=1, name="times")[0]], dtype=float)
    # Values are sampling requests, not a time series; repeats and explicit ordering are allowed.
    try:
        arr = np.asarray(times)
    except (TypeError, ValueError) as exc:
        raise ValueError("times must be a number or 1D sequence of map centers in seconds.") from exc
    if arr.ndim != 1 or not arr.size:
        raise ValueError("times must be a number or non-empty 1D array of map centers in seconds.")
    return np.array([seconds([value], size=1, name="times")[0] for value in arr], dtype=float)


def _prepare_topomap_axes(ax, subfig, cax, style):
    """Validate and create or reuse the target topomap Axes and optional colorbar Axes."""
    from matplotlib.axes import Axes
    from matplotlib.figure import SubFigure

    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")
    if cax is not None and ax is None and subfig is None:
        raise ValueError("Supply 'ax' or 'subfig' when passing an explicit colorbar 'cax'.")

    own_fig = ax is None and subfig is None
    auto_subfig_cax = None
    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        if cax is None:
            ax, auto_subfig_cax = subfig.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 0.08]})
        else:
            ax = subfig.add_subplot(111)
    else:
        ax = new_ax(ax, mode="topomap", style=style)

    active_cax = cax if cax is not None else auto_subfig_cax
    if cax is not None:
        if not isinstance(cax, Axes) or cax is ax or _root_figure(cax) is not _root_figure(ax):
            raise ValueError("cax must be a separate Matplotlib Axes in the same Figure as ax.")
    return ax, active_cax, own_fig


def _attach_topomap_colorbar(ax, im, *, active_cax, own_fig, styled, look, vlim, cbar_unit, compose):
    """Attach the standalone or supplied colorbar and size an owned figure."""
    if compose:
        return
    bar = None
    if styled is not None and (active_cax is not None or own_fig):
        bar = look("colorbar")
        if bar is None and active_cax is not None:
            active_cax.set_visible(False)
            active_cax = None
    if active_cax is not None:
        cb = _root_figure(ax).colorbar(im, cax=active_cax)
        style_colorbar(
            cb,
            vlim=vlim,
            label=cbar_unit if bar is None else bar["label"] or cbar_unit,
            size=6 if bar is None else bar["size"],
        )
        tag("colorbar", cb.ax)
    elif own_fig:
        from .._house import MM
        from .._tokens import LAYOUT_TOKENS

        shown_bar_label = cbar_unit if bar is None else bar["label"] or cbar_unit
        extra_w_mm = max(0.0, (len(str(shown_bar_label)) - 4) * 1.6) if shown_bar_label else 0.0
        size = (LAYOUT_TOKENS.topo_single_fig_w_mm + extra_w_mm) * MM, LAYOUT_TOKENS.topo_single_fig_h_mm * MM
        ax.figure.set_size_inches(*size_in(size), forward=True)
        ax.figure.set_layout_engine("constrained")
        if bar is not None:
            cb = own_colorbar(
                ax,
                im,
                vlim=vlim,
                label=bar["label"] or cbar_unit,
                shrink=0.72 if bar["length"] is None else bar["length"],
                size=bar["size"],
            )
            tag("colorbar", cb.ax)


def plot_topomap(
    data,
    *,
    info=None,
    times=None,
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
    row_label=None,
    row_middle_mm=None,
    compose=False,
    ax=None,
    cax=None,
    subfig=None,
    style=None,
):
    """Draw one sensor topography on a Matplotlib Axes.

    Parameters
    ----------
    data : mne.Evoked or array-like, shape (n_channels,)
        Evoked containing sensor locations, or prepared values ordered as ``info``.
    info : mne.Info | None
        Channel and montage metadata. Required for arrays, not accepted for Evoked.
    times : float | None
        Requested center in seconds, required for Evoked.
        Unless averaging, the nearest sample is used. For a prepared array,
        the center is optional and only sets the title, displayed in ms.
    average : float | None
        Width in seconds of a window centered on ``times``; available sample values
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
    ...                      times=0.3, unit="uV")
    """
    centers = None if times is None else _time_centers(times)
    values, picked, kind, masks, idx, n_channels = _maps(
        data,
        info,
        picks,
        ch_type,
        unit,
        centers,
        average,
        mask,
        highlight_channels=highlight_channels,
        check=not compose,  # a figure of panels has checked the data these maps are means of
    )
    if len(values) != 1:
        raise ValueError("plot_topomap requires exactly one map; use plot_topomap_row for multiple maps.")
    from .._style import resolve_style

    active_style = resolve_style(style)
    look = part_looks("topomap", active_style)
    styled = look  # the old look has fixed parts but for the names
    use_cmap = active_style.cmap if cmap is None else cmap
    if styled is not None:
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
            look=styled,
            marked=any(m is not None and np.any(m) for m in masks),
        )
    )
    ax, active_cax, own_fig = _prepare_topomap_axes(ax, subfig, cax, style)

    import mne

    spec = apply_style(ax, style, mode="topomap")
    _, cbar_unit, _ = _factor_and_label(unit, kind, isinstance(data, mne.Evoked))
    im, _cn = draw_topomap(
        values[0],
        picked,
        axes=ax,
        ch_type=kind,
        mask=_shown_mask(styled, masks[0]),
        look=styled,
        **house,
    )
    ax._brainplot_source_data = [
        {
            "condition": str(label or ""),
            "electrode": str(ch),
            "time_ms": float(centers[0] * 1000.0) if centers is not None else "",
            "value": float(val_i),
            "unit": cbar_unit,
        }
        for ch, val_i in zip(picked["ch_names"], np.asarray(values[0], dtype=float))
    ]
    _note_range(values, house["vlim"], cbar_unit, masks)
    if cbar_unit:
        ax._brainplot_cbar_unit = cbar_unit
    _attach_topomap_colorbar(
        ax,
        im,
        active_cax=active_cax,
        own_fig=own_fig,
        styled=styled,
        look=look,
        vlim=house["vlim"],
        cbar_unit=cbar_unit,
        compose=compose,
    )
    if label is not None and str(label) != "":
        _write_name(ax, look, str(label))
    elif centers is not None:
        _write_name(ax, look, f"{centers[0] * 1000:g} ms", base={"size": max(6.5, spec.tick_size)}, on_axis=True)
    if row_label is not None and str(row_label) != "":
        _write_name(ax, look, str(row_label), loc="left", of_row=True, row_middle_mm=row_middle_mm)
    return ax


_LABEL_SPOTS = {
    "below": (0.5, -0.06, "center", "top"),
    "above": (0.5, 1.04, "center", "bottom"),
    "left": (-0.10, 0.5, "right", "center"),
}


def _write_name(ax, look, text, *, base=None, loc=None, on_axis=False, of_row=False, row_middle_mm=None) -> None:
    """The name of a map, below the head unless ``name_loc`` moves it. ``of_row``: the name of a whole row, left of it,
    or below its middle, ``row_middle_mm`` right of this head."""
    named = look("name", base=base)
    if named is None:
        return
    where = loc or named["loc"] or "below"
    if where not in _LABEL_SPOTS:
        raise ValueError(f"name_loc must be one of {', '.join(map(repr, _LABEL_SPOTS))}; got {where!r}.")
    font = {"color": named["color"], "fontproperties": house_font(float(named["size"]))}
    if named["weight"] is not None and not of_row:
        font["fontweight"] = named["weight"]
    if row_middle_mm is not None:
        x, y, ha, va = _LABEL_SPOTS["below"]
        at = {"xycoords": "axes fraction", "xytext": (row_middle_mm / 25.4 * 72, 0), "textcoords": "offset points"}
        artist = ax.annotate(text, (x, y), ha=ha, va=va, annotation_clip=False, **at, **font)
    elif on_axis and where == "below":
        artist = ax.set_xlabel(text, labelpad=2, **font)
    else:
        x, y, ha, va = _LABEL_SPOTS[where]
        artist = ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, **font)
    tag("name", artist)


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
    from .._guides import head_center_frac

    mid = head_center_frac(row[-1]) if cax in row[-1].child_axes else None
    if mid is None:
        return cax
    cax.remove()
    length = 0.84 if length is None else length
    return row[-1].inset_axes([1.12, mid - length / 2, 0.12, length])


def _row_axes(axes, n_maps, cax, subfig=None, *, unit_lbl=None):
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
        extra_r = max(0.0, (len(str(unit_lbl)) - 4) * 1.6) if unit_lbl else 0.0
        w_mm = snap_width_mm(topo_s * n_maps + 3.0 * max(0, n_maps - 1) + 18.0 + extra_r)
        h_mm = topo_s + 16.0
        w_mm, h_mm = (v / MM for v in size_in((w_mm * MM, h_mm * MM)))
        fig = Figure(figsize=(w_mm * MM, h_mm * MM), dpi=300, facecolor=resolve_active_style().facecolor)
        FigureCanvasAgg(fig)
        left_mm, right_mm, top_mm, bottom_mm = 3.0, 20.0 + extra_r, 9.0, 7.5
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
    ax=None,
    cax=None,
    subfig=None,
    group_title=None,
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
        Map centers; times are in seconds. Required for Evoked where order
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
    ax : matplotlib.axes.Axes, sequence of matplotlib.axes.Axes, or None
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
    look = part_looks("topomap", active_style)
    styled = look  # the old look has fixed parts but for the names
    use_cmap = active_style.cmap if cmap is None else cmap
    if styled is not None:
        use_cmap = (look("image", cmap=cmap) or {"cmap": use_cmap})["cmap"]
    if vlim is None and len(values) >= 4:
        from .._guides import shared_topo_scale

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
            look=styled,
            marked=any(m is not None and np.any(m) for m in masks),
        )
    )
    import mne

    _, unit_lbl, _ = _factor_and_label(unit, kind, isinstance(data, mne.Evoked))
    unit_lbl = unit_lbl or None
    fig, row, active_cax = _row_axes(ax, len(values), cax, subfig=subfig, unit_lbl=unit_lbl)
    for i, (ax, val, name, marked) in enumerate(zip(row, values, labels, masks)):
        apply_style(ax, style, mode="topomap")
        im, _ = draw_topomap(val, picked, axes=ax, ch_type=kind, mask=_shown_mask(styled, marked), look=styled, **house)
        ax._brainplot_source_data = [
            {
                "condition": str(name or ""),
                "electrode": str(ch),
                "time_ms": float(centers[i] * 1000.0) if centers is not None else "",
                "value": float(v),
                "unit": unit_lbl or "",
            }
            for ch, v in zip(picked["ch_names"], np.asarray(val, dtype=float))
        ]
        if unit_lbl is not None:
            ax._brainplot_cbar_unit = unit_lbl
        if name is not None:
            _write_name(ax, look, name)
    if group_title:
        title_target = subfig if subfig is not None else fig
        title_target.suptitle(
            group_title, color=active_style.ink, fontproperties=house_font(active_style.title_size), fontweight="bold"
        )
    _note_range(values, house["vlim"], unit_lbl, masks)
    own = look("colorbar") if active_cax is not None else None
    if active_cax is not None and own is None:
        active_cax.set_visible(False)
    elif active_cax is not None:
        bar = fig.colorbar(im, cax=level_with_head(row, active_cax, own["length"]))
        style_colorbar(bar, vlim=house["vlim"], label=own["label"] or unit_lbl, size=own["size"])
        tag("colorbar", bar.ax)
    return fig
