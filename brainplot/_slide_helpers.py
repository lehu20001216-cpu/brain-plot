"""Shared slide helpers (no pyplot, backend selection, or global rc settings).

The CLI imports the same functions as the public package. Keep this module
independent from the script entry points so importing it in notebooks is safe.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from functools import lru_cache
import heapq
from numbers import Number
import re
from typing import Any

import numpy as np

from ._parts import tag, with_colors
from ._tokens import HOUSE_COLORS

TOPO = dict(contours=8, extrapolate="head", image_interp="cubic")  # recorded in every caption; sphere: common_sphere()

STATE_COLOURS = [*HOUSE_COLORS, "#1B1919", "#C9A227", "#7A8A8A"]  # no red or blue: those mean voltage sign

UNASSIGNED_COLOUR = "#CBD5E1"


def _has_state(labels: Any) -> np.ndarray:
    """False where a sample was given to no state: ``-1`` in Pycrostates, ``None``, or ``'Unassigned'``."""
    lab = np.asarray(labels, dtype=object)
    return np.array([v is not None and str(v) not in ("-1", "-1.0", "Unassigned", "") for v in lab.flat]).reshape(
        lab.shape
    )


def labelled(labels: Any) -> Any:
    """The labels without the samples that belong to no state."""
    return np.asarray(labels, dtype=object)[_has_state(labels)]


def default_state_order(labels: Any) -> list[Any]:
    """State order when none is given, whichever state comes first in the data: S1, S2, ... or sorted names.

    Numbered labels include missing numbers, so S5 keeps its place even when S3 never occurs.
    """
    present = list(dict.fromkeys(labelled(labels).tolist()))
    parsed = [re.fullmatch(r"([^\d]*)([1-9]\d?)", s) if isinstance(s, str) else None for s in present]
    if present and all(parsed) and len({m[1] for m in parsed}) == 1:
        return [f"{parsed[0][1]}{i}" for i in range(1, max(int(m[2]) for m in parsed) + 1)]
    return sorted(present, key=lambda s: (0, s, "") if isinstance(s, Number) else (1, 0, str(s)))


def _state_number(name: Any) -> int | None:
    """0 for ``S1`` or ``A``, 1 for ``S2`` or ``B``; None for a name without a number."""
    if not isinstance(name, str):
        return None
    if m := re.fullmatch(r"\D*([1-9]\d?)(?:-.*)?", name):
        return int(m[1]) - 1
    return ord(name) - ord("A") if re.fullmatch("[A-Z]", name) else None


def state_palette(states: Sequence[Any], colors: Any, active: Any) -> list[Any]:
    """One colour per state: ``colors`` in order or by name, else the house colour of its number.

    Every microstate figure asks here, so a state has one colour in all of them, also where another state is missing.
    """
    from ._style import _PRESETS

    number = [_state_number(s) for s in states]
    if None in number or len(set(number)) < len(number):
        number = list(range(len(states)))
    preset = _PRESETS.get(active.name)
    base = STATE_COLOURS if preset is None or active.colors == preset.colors else active.colors  # a palette was chosen
    own = replace(active, colors=tuple(base[i % len(base)] for i in number))
    return list(with_colors(own, colors, states).colors)


@lru_cache(maxsize=1)
def _ideal_front_back() -> dict[str, float]:
    """How far forward (m) each named 10-10 electrode is drawn on a round head whose centre is Cz."""
    import mne
    from mne.channels.layout import _find_topomap_coords

    montage = mne.channels.make_standard_montage("biosemi64")
    info = mne.create_info(montage.ch_names, 1.0, "eeg").set_montage(montage)
    xy = _find_topomap_coords(info, picks=np.arange(len(info.ch_names)), sphere=np.array([0, 0, 0, 0.095]))
    return {name.upper(): float(y) for name, y in zip(info.ch_names, xy[:, 1])}


def _head_centre_y(info) -> float:
    """How far forward (m) the head's centre lies: positions measured on a real head have their origin between the
    ears, behind Cz, so without this every electrode is drawn too far up. 0 without at least four 10-10 names."""
    from mne.channels.layout import _find_topomap_coords

    ideal = _ideal_front_back()
    picks = [i for i, name in enumerate(info["ch_names"]) if name.upper() in ideal]
    want = np.array([ideal[info["ch_names"][i].upper()] for i in picks])
    if len(picks) < 4 or np.ptp(want) < 0.05:
        return 0.0
    y0 = 0.0
    for _ in range(4):  # moving the centre changes the projection a little
        xy = _find_topomap_coords(info, picks=picks, sphere=np.array([0, y0, 0, 0.095]))
        y0 += float(np.polyfit(want, xy[:, 1] - y0, 1)[1])
    return y0 if 0.002 < abs(y0) < 0.04 else 0.0  # already centred, or names that do not fit the positions


_OFF_SCALP = frozenset(
    "eog ecg emg stim misc resp bio syst exci ias gof chpi temperature gsr ref_meg eyegaze pupil".split()
)


def scalp_channels(info):
    """Places in ``info`` of the channels a map can show: no eye, muscle or trigger channels."""
    kinds = info.get_channel_types()
    return [i for i, kind in enumerate(kinds) if kind not in _OFF_SCALP] or list(range(len(kinds)))


def common_sphere(info):
    """One explicit head sphere (x, y, z, r in m) for every map: centred so that Cz lies in the middle of the head,
    radius = 1.01 × the outermost projected electrode (MNE clips the image at that radius), so the coloured disc never
    extends beyond the drawn head. (A sphere fitted to the electrodes moved the origin up ~4 cm and pushed electrodes
    outside the outline.)"""
    from mne import pick_info
    from mne.channels.layout import _find_topomap_coords

    info = pick_info(info, scalp_channels(info))
    places = np.array([ch["loc"][:3] for ch in info["chs"]])
    if len(lost := np.flatnonzero(~np.isfinite(places).all(axis=1) | ~places.any(axis=1))):
        names = ", ".join(info["ch_names"][i] for i in lost[:8]) + (" and more" if len(lost) > 8 else "")
        raise ValueError(
            f"No electrode position for {names}. Leave these channels out, or take info from a file that has the "
            'positions (bp.load("my.set").info), or add them with info.set_montage(...).'
        )
    y0 = _head_centre_y(info)
    pos = _find_topomap_coords(info, picks=np.arange(len(info.ch_names)), sphere=np.array([0, y0, 0, 0.095]))
    return [0.0, y0, 0.0, max(0.095, float(np.linalg.norm(pos - [0, y0], axis=1).max()) * 1.01)]


def centred(info, sphere):
    """``info`` and ``sphere`` moved together so that the head is drawn around (0, 0): MNE clips the image as if the
    centre were there. Every map goes to MNE through here."""
    if np.ndim(sphere) != 1 or len(sphere) != 4 or not any(sphere[:2]) or not hasattr(info, "get_channel_types"):
        return info, sphere  # a radius, MNE's own word, or plain positions
    if "eeg" not in info.get_channel_types(unique=True):
        return info, sphere  # MEG positions belong to the helmet, not the head
    info = info.copy()
    for ch in info["chs"]:
        ch["loc"] = ch["loc"].copy()
        ch["loc"][:2] -= np.asarray(sphere[:2], dtype=float)
    return info, [0.0, 0.0, *sphere[2:]]


class TopomapGridInterpolator:
    """Reusable figure-free 2D topomap grid interpolator for a fixed (info, sphere, extrapolate, image_interp, res)."""

    def __init__(
        self,
        info,
        sphere,
        image_interp: str | None = None,
        *,
        extrapolate: str | None = None,
        res: int = 64,
        border: str = "mean",
        ch_type: str | None = None,
    ):
        self.info, self.sphere = info, sphere = centred(info, sphere)
        self.extrapolate = extrapolate or TOPO["extrapolate"]
        self.image_interp = image_interp or TOPO["image_interp"]
        self.res = int(res)
        self.border = border
        self.ch_type = ch_type
        self._fallback = False
        self.extent = None
        self.Xi = None
        self.Yi = None
        self._interp = None
        self._pos = None
        self._outlines = None
        try:
            from mne.viz.topomap import _get_pos_outlines, _setup_interp

            pos, outlines = _get_pos_outlines(info, None, sphere)
            extent, Xi, Yi, interp = _setup_interp(pos, self.res, self.image_interp, self.extrapolate, outlines, border)
            interp.set_locations(Xi, Yi)
            self._pos = pos
            self._outlines = outlines
            self.extent = tuple(float(x) for x in extent)
            self.Xi = Xi
            self.Yi = Yi
            self._interp = interp
        except Exception:
            self._fallback = True

    def evaluate(self, vec) -> tuple[np.ma.MaskedArray, tuple[float, float, float, float], np.ndarray, np.ndarray]:
        """Return (masked_grid, extent, Xi, Yi) matching mne.viz.plot_topomap without allocating a Figure."""
        from ._render.topomap import _validate_topomap_min_channels

        _validate_topomap_min_channels(vec, self.info)
        if not self._fallback and self._interp is not None:
            data = np.asarray(vec, dtype=float)
            Zi = self._interp.set_values(data)()
            grid = np.ma.masked_invalid(np.asarray(Zi, dtype=float))
            return grid, self.extent, self.Xi, self.Yi
        # Automatic fallback to mne.viz.plot_topomap if private MNE internals are unavailable
        from matplotlib.figure import Figure
        from mne.viz import plot_topomap

        fig = Figure()
        try:
            ax = fig.subplots()
            plot_kw = dict(
                axes=ax,
                show=False,
                contours=0,
                sensors=False,
                extrapolate=self.extrapolate,
                image_interp=self.image_interp,
                sphere=self.sphere,
                res=self.res,
                border=self.border,
            )
            if self.ch_type is not None:
                plot_kw["ch_type"] = self.ch_type
            im, _ = plot_topomap(vec, self.info, **plot_kw)
            grid = np.ma.masked_invalid(np.ma.array(im.get_array(), dtype=float))
            extent = tuple(float(x) for x in im.get_extent())
        finally:
            fig.clear()
        xi = np.linspace(extent[0], extent[1], grid.shape[1])
        yi = np.linspace(extent[2], extent[3], grid.shape[0])
        Xi, Yi = np.meshgrid(xi, yi)
        self.extent = extent
        self.Xi, self.Yi = Xi, Yi
        return grid, extent, Xi, Yi

    def grid(self, vec):
        grid, extent, Xi, Yi = self.evaluate(vec)
        return grid, extent, (Xi, Yi)

    def peak(self, vec) -> float:
        grid, _, _, _ = self.evaluate(vec)
        return float(np.ma.abs(grid).max()) if np.ma.count(grid) else 0.0


def runs(lab):
    """(start, stop, state) of each run of equal labels."""
    arr = np.asarray(lab)
    if arr.size == 0:
        return []
    edges = np.flatnonzero(np.diff(arr)) + 1
    starts, stops = np.r_[0, edges], np.r_[edges, len(arr)]
    return [(int(a), int(b), int(arr[a])) for a, b in zip(starts, stops)]


def _build_run_list(lab: np.ndarray) -> tuple[list[int], list[int], list[int], list[int], list[int], list[bool]]:
    """Extract initial equal-label runs once in O(N) into a doubly-linked run list."""
    n = lab.size
    if n == 0:
        return [], [], [], [], [], []
    edges = np.flatnonzero(np.diff(lab)) + 1
    starts_arr = np.r_[0, edges]
    stops_arr = np.r_[edges, n]
    states_arr = lab[starts_arr]
    starts = starts_arr.tolist()
    stops = stops_arr.tolist()
    states = states_arr.tolist()
    m = len(starts)
    prev_run = list(range(-1, m - 1))
    next_run = list(range(1, m))
    next_run.append(-1)
    alive = [True] * m
    return prev_run, next_run, starts, stops, states, alive


def _choose_best_neighbor(
    sim: np.ndarray,
    a: int,
    b: int,
    left_run: int,
    right_run: int,
    states: list[int],
) -> int:
    """Select the neighboring state with higher mean similarity (ties keep left neighbor)."""
    if left_run == -1:
        return states[right_run]
    if right_run == -1:
        return states[left_run]
    left_state = states[left_run]
    right_state = states[right_run]
    if left_state == right_state:
        return left_state
    left_score = float(sim[a:b, left_state].mean())
    right_score = float(sim[a:b, right_state].mean())
    return right_state if right_score > left_score else left_state


def _splice_run(
    r: int,
    best_state: int,
    head: int,
    prev_run: list[int],
    next_run: list[int],
    starts: list[int],
    stops: list[int],
    states: list[int],
    alive: list[bool],
) -> tuple[int, int, int]:
    """Splice run ``r`` into its winning neighbor in O(1), coalescing 3-way when both match."""
    left = prev_run[r]
    right = next_run[r]
    left_matches = left != -1 and states[left] == best_state
    right_matches = right != -1 and states[right] == best_state

    if left_matches and right_matches:
        stops[left] = stops[right]
        rr = next_run[right]
        next_run[left] = rr
        if rr != -1:
            prev_run[rr] = left
        alive[r] = False
        alive[right] = False
        return left, head, -2

    if left_matches:
        stops[left] = stops[r]
        next_run[left] = right
        if right != -1:
            prev_run[right] = left
        alive[r] = False
        return left, head, -1

    starts[right] = starts[r]
    prev_run[right] = left
    if left != -1:
        next_run[left] = right
    else:
        head = right
    alive[r] = False
    return right, head, -1


def _reconstruct_labels(
    n: int,
    head: int,
    next_run: list[int],
    starts: list[int],
    stops: list[int],
    states: list[int],
) -> np.ndarray:
    """Reconstruct output label array in a single O(N) pass over surviving runs."""
    out = np.empty(n, dtype=int)
    cur = head
    while cur != -1:
        out[starts[cur] : stops[cur]] = states[cur]
        cur = next_run[cur]
    return out


def _merge_short_runs(
    labels: np.ndarray,
    sim: np.ndarray,
    min_samples: int,
) -> tuple[np.ndarray, int]:
    """Shared O(N log N) shortest-first short-segment merge engine."""
    lab = np.asarray(labels, dtype=int)
    if min_samples <= 1 or lab.size <= 1:
        return lab.copy(), 0

    prev_run, next_run, starts, stops, states, alive = _build_run_list(lab)
    m = len(starts)
    if m <= 1:
        return lab.copy(), 0

    versions = [0] * m
    heap: list[tuple[int, int, int, int]] = []
    for r in range(m):
        length = stops[r] - starts[r]
        if length < min_samples:
            heap.append((length, starts[r], r, 0))
    heapq.heapify(heap)

    head = 0
    n_live = m
    n_merged = 0
    while heap and n_live > 1:
        _, _, r, ver = heapq.heappop(heap)
        if not alive[r] or versions[r] != ver:
            continue
        left = prev_run[r]
        right = next_run[r]
        if left == -1 and right == -1:
            break
        best_state = _choose_best_neighbor(sim, starts[r], stops[r], left, right, states)
        target, head, delta_live = _splice_run(r, best_state, head, prev_run, next_run, starts, stops, states, alive)
        n_live += delta_live
        n_merged += 1
        versions[target] += 1
        new_len = stops[target] - starts[target]
        if new_len < min_samples:
            heapq.heappush(heap, (new_len, starts[target], target, versions[target]))

    return _reconstruct_labels(lab.size, head, next_run, starts, stops, states), n_merged


def merge_short(lab, sim, min_samples):
    """Runs shorter than min_samples take the adjacent state that fits them better (shortest-first)."""
    merged, _ = _merge_short_runs(lab, sim, min_samples)
    return merged


def _unit_average_ref(maps: np.ndarray) -> np.ndarray:
    """Average-reference along the last axis and unit-normalize each map."""
    arr = np.asarray(maps, dtype=float)
    arr = arr - arr.mean(axis=-1, keepdims=True)
    norms = np.maximum(np.linalg.norm(arr, axis=-1, keepdims=True), 1e-12)
    return arr / norms


def match_state_colours(template_sets, *, sensitive=True, min_corr=0.7):
    """One colour list per template set, so the same map keeps its colour in every set.

    The set with the most states takes ``STATE_COLOURS`` in order. In every other set a state borrows the colour of
    its best one-to-one spatial match there; below ``min_corr`` it gets a colour that no state of the largest set uses.
    """
    from scipy.optimize import linear_sum_assignment

    units = [_unit_average_ref(c) for c in template_sets]
    ref = max(units, key=len)
    out = []
    for c in units:
        corr = c @ ref.T if sensitive else np.abs(c @ ref.T)
        match = dict(zip(*linear_sum_assignment(-corr)))
        spare = iter(range(len(ref), len(ref) + len(c)))
        idx = [match[i] if corr[i, match[i]] >= min_corr else next(spare) for i in range(len(c))]
        out.append([STATE_COLOURS[i % len(STATE_COLOURS)] for i in idx])
    return out


def check_templates_channels(
    templates: Any,
    n_channels: int,
    *,
    what: str = "templates",
    against: str = "the recording",
) -> np.ndarray:
    """Ensure *templates* has shape ``(states, channels)``; suggest ``.T`` when transposed fits."""
    if hasattr(templates, "cluster_centers_"):
        raise TypeError(f"{what} must be an array; pass the cluster_centers_ of this {type(templates).__name__}.")
    mat = np.asarray(templates, dtype=float)
    if mat.ndim == 1:
        mat = mat[np.newaxis, :]
    if mat.ndim != 2:
        raise ValueError(
            f"{what} must have shape (states, channels) with {n_channels} channels; got shape {mat.shape}."
        )
    if mat.shape[1] != n_channels:
        hint = f"; try {what}.T." if mat.shape[0] == n_channels else "."
        raise ValueError(
            f"{what} has {mat.shape[1]} channels but {against} has {n_channels}; "
            f"got shape {mat.shape}, expected (states, channels){hint}"
        )
    return mat


def segment(
    x,
    centers,
    sfreq,
    min_ms,
    sensitive,
    *,
    smooth_window: int = 0,
    smooth_lambda: float = 5.0,
    average_ref: bool = False,
):
    """Back-fit unit-normalized, average-referenced samples to the best template.

    The helper defaults to the slide workflow's shortest-first merge with
    ``smooth_window=0`` for backwards compatibility. Pass ``smooth_window > 0``
    (e.g., ``3``) and ``smooth_lambda`` (e.g., ``5.0``) to enable Cartool/Besag
    iterative window smoothing prior to short-segment elimination.
    """
    u = x.T - x.T.mean(1, keepdims=True)
    u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    c = check_templates_channels(centers, x.shape[0], what="templates", against="the recording")
    if average_ref:
        c = c - c.mean(axis=1, keepdims=True)
        c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    sim = u @ c.T
    sim = sim if sensitive else np.abs(sim)
    min_samples = max(1, int(round(min_ms / 1000 * sfreq)))
    lab = sim.argmax(1).astype(int)
    if int(smooth_window) > 0 and float(smooth_lambda) > 0.0:
        from .compute import _cartool_window_smooth

        lab, _ = _cartool_window_smooth(lab, sim, smooth_window=int(smooth_window), smooth_lambda=float(smooth_lambda))
    return merge_short(lab, sim, min_samples)


def topomap(
    ax_or_data,
    vec=None,
    info=None,
    sphere=None,
    vmax=None,
    colour=None,
    label="",
    sub="",
    cmap="brainplot_diverging",
    label_pt=None,
    sub_pt=None,
    item=0,
    frame_lw=0.9,
    **kwargs,
):
    """Draw a scalp topography (polymorphic MNE-style entry point and slide helper).

    Dual-mode dispatch:
    - **Slide-helper mode** (first argument is a ``matplotlib.axes.Axes``):
      ``topomap(ax, vec, info, sphere, vmax, colour, label="", sub="", ...)``
      draws one framed template map on ``ax`` and returns ``ax``.
    - **MNE-style direct mode** (first argument is ``mne.Evoked`` or an array):
      draws a single topomap (via :func:`plot_topomap`) or a row of topomaps
      (when ``times=...`` is passed, via :func:`plot_topomap_row`) in-process
      and returns a :class:`brainplot.Display`.
    """
    from matplotlib.axes import Axes

    if not isinstance(ax_or_data, Axes):
        import mne

        from ._display import Display
        from ._render.topomap import plot_topomap, plot_topomap_row

        unsupported = []
        if colour is not None:
            unsupported.append("colour")
        if sub not in ("", None):
            unsupported.append("sub")
        if sphere is not None:
            unsupported.append("sphere")
        if label not in ("", None):
            unsupported.append("label")
        if label_pt is not None:
            unsupported.append("label_pt")
        if sub_pt is not None:
            unsupported.append("sub_pt")
        if frame_lw != 0.9:
            unsupported.append("frame_lw")
        if unsupported:
            args_str = ", ".join(repr(name) for name in unsupported)
            raise TypeError(
                f"Slide-helper-only argument(s) {args_str} are not supported in direct topomap() mode; "
                "pass a matplotlib Axes as the first argument to use slide-helper mode."
            )

        if vec is not None:
            if isinstance(vec, mne.Info):
                if info is not None or "info" in kwargs:
                    raise TypeError("Cannot specify 'info' both positionally and by keyword in topomap().")
                kwargs["info"] = vec
            elif isinstance(vec, (int, float, np.integer, np.floating)) and not isinstance(vec, (bool, np.bool_)):
                if "time" in kwargs:
                    raise TypeError("Cannot specify 'time' both positionally and by keyword in topomap().")
                kwargs["time"] = float(vec)
            else:
                raise TypeError(
                    f"Unexpected second positional argument {vec!r} in direct topomap(); "
                    "pass an mne.Info (for array data) or a scalar time in seconds (for Evoked)."
                )

        if info is not None and "info" not in kwargs:
            kwargs["info"] = info
        if vmax is not None:
            if "vlim" in kwargs and kwargs["vlim"] is not None:
                raise ValueError("Cannot specify both 'vmax' and 'vlim'")
            if isinstance(vmax, (bool, np.bool_)):
                raise TypeError("vmax must be a real number.")
            v = float(vmax)
            kwargs["vlim"] = (-v, v)
        if cmap != "brainplot_diverging" and "cmap" not in kwargs:
            kwargs["cmap"] = cmap
        if "times" in kwargs and kwargs["times"] is not None:
            if "time" in kwargs and kwargs["time"] is not None:
                raise ValueError("Cannot specify both 'time' and 'times'")
            kwargs.pop("time", None)
            fig = plot_topomap_row(ax_or_data, **kwargs)
            return Display(fig, list(fig.axes), kind="topomap")
        target_ax = plot_topomap(ax_or_data, **kwargs)
        return Display(target_ax.figure, target_ax, kind="topomap")

    ax = ax_or_data
    from mne.viz import plot_topomap

    from ._render.topomap import (
        _style_head_outline,
        _style_topomap_contours,
        _validate_topomap_min_channels,
        banded_cmap,
        map_steps,
    )

    _validate_topomap_min_channels(vec, info)
    info, sphere = centred(info, sphere)
    im, cn = plot_topomap(
        vec,
        info,
        axes=ax,
        show=False,
        cmap=banded_cmap(cmap),
        vlim=(-vmax, vmax),
        contours=np.linspace(-vmax, vmax, map_steps() + 1 if map_steps() <= 32 else 9)[1:-1],
        res=256,
        sensors=False,
        extrapolate=TOPO["extrapolate"],
        image_interp=TOPO["image_interp"],
        sphere=sphere,
    )
    ax._brainplot_is_topomap = True
    ax._brainplot_colorbar_optional = True
    _style_topomap_contours(cn, map_steps() <= 32)
    _style_head_outline(ax)
    tag("image", im)
    tag("contour", cn)
    from ._render._axes import house_font
    from ._tokens import get_tokens

    tok = get_tokens()
    use_label_pt = tok.typography.title_size if label_pt is None else label_pt
    use_sub_pt = tok.typography.tick_size if sub_pt is None else sub_pt
    if label:
        name = ax.text(
            0.5,
            1.04,
            label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontproperties=house_font(use_label_pt),
            fontweight="bold",
            color=colour,
        )
        tag("name", name, item=item)
    if sub:
        ax.text(
            0.5,
            -0.05,
            sub,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontproperties=house_font(use_sub_pt),
            color=tok.colors.ink or "#000000",
            linespacing=1.15,
        )
    return ax


def state_colour(name: str) -> str:
    """House colour of a numbered state name ("S3-P3" → STATE_COLOURS[2]); the same rule as every brain-plot figure."""
    m = re.match(r"^S([1-9]\d*)(?:-|$)", name)
    if not m or int(m[1]) > len(STATE_COLOURS):
        raise ValueError(f"{name!r}: state names must start with S1..S{len(STATE_COLOURS)}")
    return STATE_COLOURS[int(m[1]) - 1]


def to_info_order(maps: np.ndarray, ch_names, info) -> np.ndarray:
    """Columns of maps (… × channels in ch_names order) reordered to info.ch_names, matched by name."""
    ch_names = [str(c) for c in ch_names]
    missing = [c for c in info.ch_names if c not in ch_names]
    if missing:
        raise ValueError(f"channels in info but not in the maps: {missing}")
    return np.asarray(maps)[..., [ch_names.index(c) for c in info.ch_names]]


def without_bads(maps, info):
    """``maps`` (… × channels in info order) and ``info`` without the channels that no map shows: bad or off the scalp."""
    maps, bads = np.asarray(maps, dtype=float), set(info["bads"])
    good = [i for i in scalp_channels(info) if info["ch_names"][i] not in bads]
    if len(good) == len(info["ch_names"]) or maps.shape[-1] != len(info["ch_names"]):
        return maps, info
    if not good:
        raise ValueError("Every channel is marked bad in info['bads'].")
    from mne import pick_info

    return maps[..., good], pick_info(info, good, copy=True)


def shared_vmax(maps, info, sphere, image_interp=None, *, interpolator=None, ch_type: str | None = None) -> float:
    """One symmetric colour limit for every map drawn together: the largest ``|value|`` of the interpolated images."""
    maps_list = list(maps)
    if not maps_list:
        return 0.0
    maps_list, info = without_bads(maps_list, info)
    interp = interpolator or TopomapGridInterpolator(info, sphere, image_interp=image_interp, ch_type=ch_type)
    return max(interp.peak(m) for m in maps_list)
