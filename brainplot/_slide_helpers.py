"""Shared slide helpers (no pyplot, backend selection, or global rc settings).

The CLI imports the same functions as the public package. Keep this module
independent from the script entry points so importing it in notebooks is safe.
"""

from __future__ import annotations

import re

import numpy as np


TOPO = dict(contours=8, extrapolate="head", image_interp="cubic")  # recorded in every caption; sphere: common_sphere()

STATE_COLOURS = [
    "#00468B",
    "#ED0000",
    "#0099B4",
    "#925E9F",
    "#42B540",
    "#FDAF91",
    "#AD002A",
    "#7A8A8A",
    "#1B1919",
    "#D4A017",
]  # v4 microstate order: K<=4 avoids red+green adjacency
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
    ):
        self.info = info
        self.sphere = sphere
        self.extrapolate = extrapolate or TOPO["extrapolate"]
        self.image_interp = image_interp or TOPO["image_interp"]
        self.res = int(res)
        self.border = border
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
        if not self._fallback and self._interp is not None:
            data = np.asarray(vec, dtype=float)
            Zi = self._interp.set_values(data)()
            grid = np.ma.masked_invalid(np.asarray(Zi, dtype=float))
            return grid, self.extent, self.Xi, self.Yi
        # Automatic fallback to mne.viz.plot_topomap if private MNE internals are unavailable
        from matplotlib.figure import Figure
        from mne.viz import plot_topomap

        ax = Figure().subplots()
        im, _ = plot_topomap(
            vec,
            self.info,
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
        grid = np.ma.masked_invalid(np.ma.array(im.get_array(), dtype=float))
        extent = tuple(float(x) for x in im.get_extent())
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
    edges = np.flatnonzero(np.diff(lab)) + 1
    starts, stops = np.r_[0, edges], np.r_[edges, len(lab)]
    return [(int(a), int(b), int(lab[a])) for a, b in zip(starts, stops)]


def merge_short(lab, sim, min_samples):
    """Runs shorter than min_samples take the adjacent state that fits them better (shortest-first)."""
    lab = lab.copy()
    if min_samples <= 1:
        return lab
    while True:
        rs = runs(lab)
        if len(rs) <= 1:
            break
        short = [(b - a, i, a, b) for i, (a, b, _) in enumerate(rs) if b - a < min_samples]
        if not short:
            break
        short.sort(key=lambda item: (item[0], item[2]))
        _, i, a, b = short[0]
        nb = [rs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(rs)]
        if not nb:
            break
        lab[a:b] = max(nb, key=lambda t: float(sim[a:b, t].mean()))
    return lab


def _merge_legacy(lab, sim, min_samples):
    """Runs shorter than min_samples take the adjacent state that fits them better (reference method)."""
    lab = lab.copy()
    for _ in range(max(10, len(lab))):
        short = [r for r in runs(lab) if r[1] - r[0] < min_samples]
        if not short or min_samples <= 1:
            break
        changed = False
        for a, _, s in short:
            rs = runs(lab)  # earlier replacements can merge runs
            i = next((i for i, r in enumerate(rs) if r[0] == a and r[2] == s), None)
            if i is None or rs[i][1] - rs[i][0] >= min_samples:
                continue
            nb = [rs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(rs)]
            if nb:
                a, b = rs[i][:2]
                lab[a:b] = max(nb, key=lambda t: sim[a:b, t].mean())
                changed = True
        if not changed:
            break
    return lab


def segment(
    x,
    centers,
    sfreq,
    min_ms,
    sensitive,
    *,
    shortest_first=True,
    corr_threshold: float | None = None,
    average_ref: bool = False,
):
    """Back-fit unit-normalized, average-referenced samples to the best template.

    The helper defaults to the slide workflow's shortest-first merge.
    Untouched high-level specs can retain the legacy chronological pass.
    When ``corr_threshold`` is provided, samples whose best spatial correlation
    falls below ``corr_threshold`` are marked ``-1`` (Unassigned) and preserved
    during temporal smoothing.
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
    if corr_threshold is None:
        merge = merge_short if shortest_first else _merge_legacy
        return merge(sim.argmax(1), sim, min_samples)

    best_idx = sim.argmax(1).astype(int)
    best_corr = sim[np.arange(sim.shape[0]), best_idx]
    raw_labels = np.where(best_corr >= float(corr_threshold), best_idx, -1)
    if min_samples <= 1 or raw_labels.size <= 1:
        return raw_labels

    lab = raw_labels.copy()
    if shortest_first:
        while True:
            rs = runs(lab)
            if len(rs) <= 1:
                break
            short = [(b - a, i, a, b, s) for i, (a, b, s) in enumerate(rs) if s >= 0 and (b - a) < min_samples]
            if not short:
                break
            short.sort(key=lambda item: (item[0], item[2]))
            merged_any = False
            for _, i, a, b, _ in short:
                nb_valid = [rs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(rs) and rs[j][2] >= 0]
                if nb_valid:
                    lab[a:b] = max(nb_valid, key=lambda t: float(sim[a:b, t].mean()))
                    merged_any = True
                    break
            if not merged_any:
                break
        return lab

    for _ in range(max(10, len(lab))):
        short = [r for r in runs(lab) if r[2] >= 0 and r[1] - r[0] < min_samples]
        if not short:
            break
        changed = False
        for a, _, s in short:
            rs = runs(lab)
            i = next((idx for idx, r in enumerate(rs) if r[0] == a and r[2] == s), None)
            if i is None or rs[i][1] - rs[i][0] >= min_samples:
                continue
            nb_valid = [rs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(rs) and rs[j][2] >= 0]
            if nb_valid:
                ra, rb = rs[i][:2]
                lab[ra:rb] = max(nb_valid, key=lambda t: float(sim[ra:rb, t].mean()))
                changed = True
        if not changed:
            break
    return lab


def topomap(
    ax_or_data,
    vec=None,
    info=None,
    sphere=None,
    vmax=None,
    colour=None,
    label="",
    sub="",
    cmap="RdBu_r",
    label_pt=7.0,
    sub_pt=5.5,
    frame_lw=0.6,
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
        if label_pt != 7.0:
            unsupported.append("label_pt")
        if sub_pt != 5.5:
            unsupported.append("sub_pt")
        if frame_lw != 0.6:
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
        if cmap != "RdBu_r" and "cmap" not in kwargs:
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
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from mne.viz import plot_topomap

    im, cn = plot_topomap(
        vec,
        info,
        axes=ax,
        show=False,
        cmap=cmap,
        vlim=(-vmax, vmax),
        contours=4,
        sensors=False,
        extrapolate=TOPO["extrapolate"],
        image_interp=TOPO["image_interp"],
        sphere=sphere,
    )
    if not legacy and cn is not None and hasattr(cn, "levels"):
        try:
            cn.set_edgecolor("black")
            cn.set_linewidth(0.3)
            if hasattr(cn, "set_linestyle"):
                cn.set_linestyle(["dashed" if float(lv) < 0 else "solid" for lv in cn.levels])
        except Exception:
            pass
    x0, x1, y0, y1 = *ax.get_xlim(), *ax.get_ylim()
    ax.set_xlim(x0 - 0.08 * (x1 - x0), x1 + 0.08 * (x1 - x0))
    ax.set_ylim(y0 - 0.08 * (y1 - y0), y1 + 0.08 * (y1 - y0))
    if legacy:
        ax.add_patch(
            FancyBboxPatch(
                (0, 0),
                1,
                1,
                boxstyle="round,pad=0,rounding_size=0.08",
                transform=ax.transAxes,
                fill=False,
                ec=colour,
                lw=1.2,
                clip_on=False,
            )
        )
        if label:
            ax.text(
                0.5,
                1.04,
                label,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=label_pt,
                fontweight="bold",
                color=colour,
            )
    else:
        ax.add_patch(
            Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec="#94a3b8", lw=frame_lw, clip_on=False)
        )
        ax.add_patch(Rectangle((0.25, 1.01), 0.50, 0.045, transform=ax.transAxes, fc=colour, ec="none", clip_on=False))
        if label:
            ax.text(
                0.5,
                1.07,
                label,
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                fontsize=label_pt,
                fontweight="bold",
                color="#171b21",
            )
    if sub:
        ax.text(
            0.5,
            -0.05,
            sub,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=sub_pt,
            color=SOFT,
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


def shared_vmax(maps, info, sphere, image_interp=None, *, interpolator=None) -> float:
    """One symmetric colour limit for every map drawn together: the largest ``|value|`` of the interpolated images."""
    maps_list = list(maps)
    if not maps_list:
        return 0.0
    interp = interpolator or TopomapGridInterpolator(info, sphere, image_interp=image_interp)
    return max(interp.peak(m) for m in maps_list)
