"""Draw prepared microstate results without fitting or altering them."""
import numpy as np
from matplotlib.patches import Rectangle

from .._inputs import seconds
from .._slide_helpers import STATE_COLOURS, common_sphere, runs, shared_vmax, state_colour, topomap
from ._axes import apply_style, check_time_unit, house_families, new_ax, time_axis
from .topomap import _picked_info, _row_axes


def _state_styles(count, names):
    if isinstance(names, str):
        raise ValueError("state_names needs a sequence with one name per state")
    names = [f"S{i + 1}" for i in range(count)] if names is None else list(names)
    if len(names) != count or any(not isinstance(n, str) or not n.strip() for n in names) or len(set(names)) != count:
        raise ValueError("state_names needs one unique, nonempty string per state")
    colors = []
    for i, name in enumerate(names):
        try:
            colors.append(state_colour(name))
        except ValueError:
            colors.append(STATE_COLOURS[i])
    return names, colors


def plot_microstate_templates(data, *, info, state_names=None, vmax=None, axes=None):
    """Draw prepared microstate templates on a shared symmetric scale.

    Parameters
    ----------
    data : array-like, shape (n_states, n_channels)
        Real template weights in Info channel order. This function does not
        fit, normalize or cluster them.
    info : mne.Info
        Channel and montage metadata. Marked bad channels are not drawn.
    state_names : sequence of str or None, optional
        Display name per row. Numbered names, e.g. S3-P3, use that state's
        house color even when rows are reordered.
    vmax : float or None, optional
        Positive symmetric limit in template units. By default, use the
        largest interpolated amplitude across all maps.
    axes : sequence of matplotlib.axes.Axes or None, optional
        One row of target axes. If omitted, create a standalone Figure.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the drawn templates.

    Examples
    --------
    >>> import mne
    >>> import brainplot as bp
    >>> info = mne.create_info(["Fp1", "Fp2", "Cz", "O1", "O2"], 250, "eeg")
    >>> _ = info.set_montage("biosemi64")
    >>> fig = bp.plot_microstate_templates([[1, 1, 0, -1, -1]], info=info)
    """
    raw = np.asarray(data)
    if np.iscomplexobj(raw):
        raise ValueError("Template weights must be real.")
    maps = np.asarray(raw, dtype=float)
    if maps.ndim != 2 or not (1 <= len(maps) <= len(STATE_COLOURS)) or not np.isfinite(maps).all():
        raise ValueError("Expected finite template weights with one row per state.")
    picked, idx, _ = _picked_info(info, None, "eeg")
    if maps.shape[1] != len(info["ch_names"]):
        raise ValueError("Template columns must match Info channel order.")
    maps = maps[:, idx]
    names, colors = _state_styles(len(maps), state_names)
    sphere = common_sphere(picked)
    if vmax is None:
        vmax = shared_vmax(maps, picked, sphere)
    if not np.isfinite(vmax) or vmax <= 0:
        raise ValueError("vmax must be positive; templates must not be all zero.")
    fig, row = _row_axes(axes, len(maps), None)
    for ax, values, name, color in zip(row, maps, names, colors):
        count = len(ax.texts)
        topomap(ax, values, picked, sphere, vmax, color, label=name)
        for label in ax.texts[count:]:
            label.set_fontfamily(house_families())
    return fig


def plot_segmentation(labels, *, times, state_names=None, ax=None, time_unit="ms"):
    """Draw a ribbon from precomputed microstate segmentation labels.

    Parameters
    ----------
    labels : array-like of int, shape (n_times,)
        Zero-based state per sample; -1 is an unlabeled gap. This function
        does not fit states, smooth labels or merge short runs.
    times : array-like of float, shape (n_times,)
        At least two strictly increasing sample centers, in seconds
        (times 单位为秒). Boundaries lie halfway between neighboring samples.
    state_names : sequence of str or None, optional
        Display names in state-ID order. Used to match template border colors.
    ax : matplotlib.axes.Axes or None, optional
        Target axes; a standalone axes is created if omitted.
    time_unit : {"ms", "s"}, optional
        Display milliseconds (default) or seconds without changing coordinates.

    Returns
    -------
    matplotlib.axes.Axes
        Axes containing the ribbon.

    Examples
    --------
    >>> import brainplot as bp
    >>> ax = bp.plot_segmentation([0, 0, 1, 1], times=[0, .1, .2, .3])
    """
    check_time_unit(time_unit)
    ids = np.asarray(labels)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(ids) < 2:
        raise ValueError("labels must be at least two integer state IDs; times 单位为秒.")
    times = seconds(times, size=len(ids))
    max_id = int(ids.max())
    if int(ids.min()) < -1 or max_id >= len(STATE_COLOURS):
        raise ValueError("State IDs must be in the house palette's range, or -1 for gaps.")
    if state_names is not None:
        if isinstance(state_names, str):
            raise ValueError("state_names needs one name per state")
        state_names = list(state_names)
        if not (max_id < len(state_names) <= len(STATE_COLOURS)):
            raise ValueError("state_names must cover all state IDs, with at most ten names.")
    count = len(state_names) if state_names is not None else max_id + 1
    names, colors = _state_styles(count, state_names)
    edges = np.r_[times[0] - np.diff(times)[0] / 2,
                  (times[:-1] + times[1:]) / 2, times[-1] + np.diff(times)[-1] / 2]
    ax = new_ax(ax)
    apply_style(ax, mode="microstate")
    for start, stop, state in runs(ids):
        if state >= 0:
            lo, hi = edges[start], edges[stop]
            ax.add_patch(Rectangle((lo, 0), hi - lo, 1, color=colors[state], lw=0, label=names[state]))
    time_axis(ax, edges[[0, -1]], time_unit)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    return ax
