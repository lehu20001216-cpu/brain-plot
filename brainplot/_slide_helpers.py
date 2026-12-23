"""Shared slide helpers (no pyplot, backend selection, or global rc settings).

The CLI imports the same functions as the public package. Keep this module
independent from the script entry points so importing it in notebooks is safe.
"""

from __future__ import annotations

import heapq
import re

import numpy as np

from ._parts import tag
from ._tokens import HOUSE_COLORS

TOPO = dict(contours=8, extrapolate="head", image_interp="cubic")  # recorded in every caption; sphere: common_sphere()

STATE_COLOURS = [*HOUSE_COLORS, "#1B1919", "#C9A227", "#7A8A8A"]  # no red or blue: those mean voltage sign
STATE_COLOURS_LEGACY = [
    "#00468B",
    "#ED0000",
    "#42B540",
    "#0099B4",
    "#925E9F",
    "#FDAF91",
    "#AD002A",
    "#7A8A8A",
    "#1B1919",
    "#D4A017",
]

SOFT = "#5a626d"
UNASSIGNED_COLOUR = "#CBD5E1"


def common_sphere(info):
    """One explicit head sphere (x, y, z, r in m) for every map: MNE's default origin, radius = 1.01 × the outermost
    projected electrode (MNE clips the image at that radius), so the coloured disc never extends beyond the drawn
    head. (A sphere fitted to the electrodes moved the origin up ~4 cm and pushed electrodes outside the outline.)"""
    from mne.channels.layout import _find_topomap_coords

    pos = _find_topomap_coords(info, picks=np.arange(len(info.ch_names)), sphere=np.array([0, 0, 0, 0.095]))
    return [0.0, 0.0, 0.0, max(0.095, float(np.linalg.norm(pos, axis=1).max()) * 1.01)]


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
        self.info = info
        self.sphere = sphere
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


def topomap_grid(vec, info, sphere, *, extrapolate=None, image_interp=None, res: int = 64, interpolator=None):
    """Compute clipped (grid, extent, Xi, Yi) for a scalp topomap without creating a Matplotlib Figure."""
    interp = interpolator or TopomapGridInterpolator(
        info,
        sphere,
        extrapolate=extrapolate,
        image_interp=image_interp,
        res=res,
    )
    return interp.evaluate(vec)


def interp_peak(vec, info, sphere, image_interp=None, *, interpolator=None):
    """Largest |value| of the interpolated topomap image; cubic interpolation can overshoot the sensor values."""
    interp = interpolator or TopomapGridInterpolator(info, sphere, image_interp=image_interp)
    return interp.peak(vec)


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


def _merge_legacy(lab, sim, min_samples):
    """Runs shorter than min_samples take the adjacent state that fits them better (reference method)."""
    arr = np.asarray(lab, dtype=int)
    if min_samples <= 1 or arr.size <= 1:
        return arr.copy()

    prev_run, next_run, starts, stops, states, alive = _build_run_list(arr)
    m = len(starts)
    if m <= 1:
        return arr.copy()

    head = 0
    n_live = m
    for _ in range(max(10, arr.size)):
        if n_live <= 1:
            break
        short: list[tuple[int, int, int]] = []
        cur = head
        while cur != -1:
            if stops[cur] - starts[cur] < min_samples:
                short.append((cur, starts[cur], states[cur]))
            cur = next_run[cur]
        if not short:
            break
        changed = False
        for r, a, s in short:
            if n_live <= 1:
                break
            if not alive[r] or starts[r] != a or states[r] != s or (stops[r] - starts[r]) >= min_samples:
                continue
            left = prev_run[r]
            right = next_run[r]
            if left == -1 and right == -1:
                continue
            best_state = _choose_best_neighbor(sim, starts[r], stops[r], left, right, states)
            _, head, delta_live = _splice_run(r, best_state, head, prev_run, next_run, starts, stops, states, alive)
            n_live += delta_live
            changed = True
        if not changed:
            break
    return _reconstruct_labels(arr.size, head, next_run, starts, stops, states)


def match_state_colours(template_sets, *, sensitive=True, min_corr=0.7):
    """One colour list per template set, so the same map keeps its colour in every set.

    The set with the most states takes ``STATE_COLOURS`` in order. In every other set a state borrows the colour of
    its best one-to-one spatial match there; below ``min_corr`` it gets a colour that no state of the largest set uses.
    """
    from scipy.optimize import linear_sum_assignment

    units = []
    for c in template_sets:
        c = np.asarray(c, dtype=float)
        c = c - c.mean(axis=1, keepdims=True)
        units.append(c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12))
    ref = max(units, key=len)
    out = []
    for c in units:
        corr = c @ ref.T if sensitive else np.abs(c @ ref.T)
        match = dict(zip(*linear_sum_assignment(-corr)))
        spare = iter(range(len(ref), len(ref) + len(c)))
        idx = [match[i] if corr[i, match[i]] >= min_corr else next(spare) for i in range(len(c))]
        out.append([STATE_COLOURS[i % len(STATE_COLOURS)] for i in idx])
    return out


def segment(
    x,
    centers,
    sfreq,
    min_ms,
    sensitive,
    *,
    shortest_first=True,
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
    c = np.asarray(centers, dtype=float)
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
    merge = merge_short if shortest_first else _merge_legacy
    return merge(lab, sim, min_samples)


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
    legacy=False,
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
        if legacy:
            unsupported.append("legacy")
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
    from matplotlib.patches import FancyBboxPatch
    from mne.viz import plot_topomap

    from ._render.topomap import (
        _style_head_outline,
        _style_topomap_contours,
        _validate_topomap_min_channels,
        banded_cmap,
        map_steps,
    )

    _validate_topomap_min_channels(vec, info)
    im, cn = plot_topomap(
        vec,
        info,
        axes=ax,
        show=False,
        cmap=cmap if legacy else banded_cmap(cmap),
        vlim=(-vmax, vmax),
        contours=4 if legacy else np.linspace(-vmax, vmax, map_steps() + 1 if map_steps() <= 32 else 9)[1:-1],
        res=64 if legacy else 256,
        sensors=False,
        extrapolate=TOPO["extrapolate"],
        image_interp=TOPO["image_interp"],
        sphere=sphere,
    )
    ax._brainplot_is_topomap = True
    ax._brainplot_colorbar_optional = True
    if not legacy:
        _style_topomap_contours(cn, map_steps() <= 32)
        _style_head_outline(ax)
    tag("image", im)
    tag("contour", cn)
    if legacy:  # room for the frame
        x0, x1, y0, y1 = *ax.get_xlim(), *ax.get_ylim()
        ax.set_xlim(x0 - 0.08 * (x1 - x0), x1 + 0.08 * (x1 - x0))
        ax.set_ylim(y0 - 0.08 * (y1 - y0), y1 + 0.08 * (y1 - y0))
    from ._render._axes import house_font
    from ._tokens import get_tokens

    tok = get_tokens()
    use_label_pt = tok.typography.title_size if label_pt is None else label_pt
    use_sub_pt = tok.typography.tick_size if sub_pt is None else sub_pt
    if legacy:  # the house style names each template by its coloured label alone
        frame = ax.add_patch(
            FancyBboxPatch(
                (0, 0),
                1,
                1,
                boxstyle="round,pad=0,rounding_size=0.08",
                transform=ax.transAxes,
                fill=False,
                ec=colour,
                lw=frame_lw,
                clip_on=False,
            )
        )
        tag("divider", frame)
    if label:
        name = ax.text(
            0.5,
            1.04,
            label,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontproperties=house_font(use_label_pt, legacy=legacy),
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
            fontproperties=house_font(use_sub_pt, legacy=legacy),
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


def shared_vmax(maps, info, sphere, image_interp=None, *, interpolator=None, ch_type: str | None = None) -> float:
    """One symmetric colour limit for every map drawn together: the largest ``|value|`` of the interpolated images."""
    maps_list = list(maps)
    if not maps_list:
        return 0.0
    interp = interpolator or TopomapGridInterpolator(info, sphere, image_interp=image_interp, ch_type=ch_type)
    return max(interp.peak(m) for m in maps_list)
