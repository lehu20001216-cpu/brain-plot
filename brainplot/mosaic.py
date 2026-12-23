"""In-memory multi-panel mosaic figure builder (``brainplot.mosaic``).

Provides two-level canvas composition using named ``Axes`` and ``SubFigure``
slots without mutating global ``matplotlib.rcParams`` or colliding with
per-panel layout engines::

    from brainplot.mosaic import mosaic
    import brainplot as bp

    with mosaic([["erp", "tfr"], ["topo", "topo"]], subfigure_keys={"topo", "tfr"}) as m:
        bp.erp.plot(evoked, ax=m["erp"])
        bp.tfr.plot(tfr_arr, times=t, freqs=f, subfig=m["tfr"])
        bp.topo.plot(evoked, times=[0.1, 0.25, 0.4], subfig=m["topo"])
        m.label_panels()
        disp = m.to_display()
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._compose import (
    ColorGuide,
    LegendGuide,
    PanelSpec,
    compose_mosaic,
    panel_spec,
    shared_rounded_vlim,
    shared_topo_scale,
    stack_panel_spec,
    templates_panel_spec,
    topo_grid_panel_spec,
    topo_maps_panel_spec,
    topo_panel_spec,
)
from ._display import Display
from ._house import MM
from ._style import _scoped_style_context, resolve_style

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, SubFigure

__all__ = [
    "Mosaic",
    "mosaic",
    "compose_mosaic",
    "LegendGuide",
    "ColorGuide",
    "PanelSpec",
    "panel_spec",
    "topo_panel_spec",
    "topo_grid_panel_spec",
    "topo_maps_panel_spec",
    "templates_panel_spec",
    "stack_panel_spec",
    "shared_rounded_vlim",
    "shared_topo_scale",
    "subfig_grid",
    "inset_grid_shape",
    "inset_topomap_slot",
    "place_inset_topomaps",
]


# ---------- Public inset topomap collision-avoidance helpers ----------
_INSET_MAX_MM = 28.0
_INSET_MIN_MM = 7.0
_INSET_MAX_SHARE = 0.27
_INSET_LABEL_MM = 2.6
_INSET_COL_GAP_MM = 1.0
_INSET_SHARE_W = 0.72
_INSET_SHARE_H = 0.70
_INSET_RES_MM = 0.5
_INSET_CLEAR_MM = 0.8
_INSET_MAP_GAP_MM = 3.0


def inset_grid_shape(n_maps: int) -> tuple[int, int]:
    """Return compact ``(nrow, ncol)`` layout for ``n_maps`` inset topomaps."""
    n = max(1, int(n_maps))
    nrow = int(np.ceil(n / 4))
    return nrow, int(np.ceil(n / nrow))


def _inset_group_mm(side_mm: float, shape: tuple[int, int], label_width_mm: float = 0.0) -> tuple[float, float]:
    nrow, ncol = shape
    return (
        ncol * max(side_mm, label_width_mm) + (ncol - 1) * _INSET_COL_GAP_MM,
        nrow * side_mm + (nrow - 1) * _INSET_MAP_GAP_MM + _INSET_LABEL_MM,
    )


def _inset_max_side_mm(shape: tuple[int, int], pw_mm: float, ph_mm: float, label_width_mm: float = 0.0) -> float:
    nrow, ncol = shape
    col = (_INSET_SHARE_W * pw_mm - (ncol - 1) * _INSET_COL_GAP_MM) / ncol
    if col < label_width_mm:
        return 0.0
    return min(
        _INSET_MAX_MM,
        max(_INSET_MIN_MM, _INSET_MAX_SHARE * pw_mm),
        col,
        (_INSET_SHARE_H * ph_mm - _INSET_LABEL_MM - (nrow - 1) * _INSET_MAP_GAP_MM) / nrow,
    )


def _inset_obstacles(
    pw_mm: float,
    ph_mm: float,
    x: np.ndarray,
    series: Sequence[tuple[np.ndarray, np.ndarray]],
    lo: float,
    hi: float,
    ylim: Sequence[float],
    negative_up: bool,
    box: bool = False,
) -> np.ndarray:
    from scipy.ndimage import maximum_filter1d, minimum_filter1d

    r = _INSET_RES_MM
    nx, ny = max(1, int(np.ceil(pw_mm / r))), max(1, int(np.ceil(ph_mm / r)))
    xm, ym = (np.arange(nx) + 0.5) * r, (np.arange(ny) + 0.5) * r
    xd = lo + xm / pw_mm * (hi - lo)
    span = ylim[1] - ylim[0]

    def to_mm(v):
        f = (np.asarray(v) - ylim[0]) / span
        return (1.0 - f if negative_up else f) * ph_mm

    a = to_mm(np.min([np.interp(xd, x, m - e) for m, e in series], axis=0))
    b = to_mm(np.max([np.interp(xd, x, m + e) for m, e in series], axis=0))
    low, high = np.minimum(a, b), np.maximum(a, b)
    x_of = lambda ms_v: (ms_v - lo) / (hi - lo) * pw_mm
    y0 = float(to_mm(0.0))
    k = int(round(2 * _INSET_CLEAR_MM / r)) | 1
    if box:
        pad = _INSET_CLEAR_MM
        low = minimum_filter1d(low - pad, k)
        high = maximum_filter1d(high + pad, k)
        occ = (ym[None, :] >= low[:, None]) & (ym[None, :] <= high[:, None])
        occ |= (np.abs(ym - y0) <= _INSET_CLEAR_MM)[None, :]
        x0 = x_of(0.0)
        occ[np.abs(xm - x0) <= _INSET_CLEAR_MM, :] = True
    else:
        step = 200 if hi - lo >= 600 else 100 if hi - lo >= 300 else 50
        near_tick = np.zeros(nx, dtype=bool)
        for v in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step):
            if v != 0:
                near_tick |= np.abs(xm - x_of(v)) <= 3.6
        pad = _INSET_CLEAR_MM + np.where(near_tick & (low <= y0) & (high >= y0), 3.2, 0.0)
        low = minimum_filter1d(low - pad, k)
        high = maximum_filter1d(high + pad, k)
        occ = (ym[None, :] >= low[:, None]) & (ym[None, :] <= high[:, None])
        occ |= (np.abs(ym - y0) <= 3.4)[None, :]
        x0 = x_of(0.0)
        occ[(xm >= x0 - 5.5) & (xm <= x0 + 1.5), :] = True
        occ[np.ix_((xm >= x0 - 0.5) & (xm <= x0 + 6.5), ym >= ph_mm - 4.4)] = True
    return occ


def _inset_free_slot(
    occ: np.ndarray, pw_mm: float, ph_mm: float, gw_mm: float, gh_mm: float
) -> tuple[float, float] | None:
    r, c = _INSET_RES_MM, int(np.ceil(_INSET_CLEAR_MM / _INSET_RES_MM))
    nx, ny = occ.shape
    ii = np.zeros((nx + 1, ny + 1), dtype=int)
    ii[1:, 1:] = occ.cumsum(0).cumsum(1)
    wi, hi_ = int(np.ceil(gw_mm / r)), int(np.ceil(gh_mm / r))
    m = int(np.ceil(0.8 / r))
    if nx - wi - m + 1 <= m or ny - hi_ - m + 1 <= m:
        return None
    I, J = np.meshgrid(np.arange(m, nx - wi - m + 1), np.arange(m, ny - hi_ - m + 1), indexing="ij")
    if I.size == 0:
        return None
    x0 = np.clip(I - c, 0, nx)
    y0 = np.clip(J - c, 0, ny)
    x1 = np.clip(I + wi + c, 0, nx)
    y1 = np.clip(J + hi_ + c, 0, ny)
    free = (ii[x1, y1] - ii[x0, y1] - ii[x1, y0] + ii[x0, y0]) == 0
    if not free.any():
        return None
    xa, ya = I * r, J * r
    cost = np.abs(xa + gw_mm / 2 - 0.78 * pw_mm) / pw_mm + 0.3 * np.abs(ya + gh_mm / 2 - 0.15 * ph_mm) / ph_mm
    i, j = np.unravel_index(np.argmin(np.where(free, cost, np.inf)), cost.shape)
    return float(I[i, j] * r), float(J[i, j] * r)


def inset_topomap_slot(
    pw_mm: float,
    ph_mm: float,
    times: Sequence[float],
    series: Sequence[tuple[np.ndarray, np.ndarray | None]],
    lo: float,
    hi: float,
    ylim: list[float],
    *,
    negative_up: bool = False,
    layout: tuple[int, int] | None = None,
    label_width_mm: float = 0.0,
    side_mm: float | None = None,
    cap: float | None = None,
    box: bool = False,
) -> tuple[float, tuple[float, float]] | None:
    """Find a collision-free ``(side_mm, (left_mm, bottom_mm))`` slot inside a waveform panel."""
    x_arr = np.asarray(times, dtype=float)
    ser = [
        (np.asarray(m, dtype=float), np.zeros_like(m, dtype=float) if e is None else np.asarray(e, dtype=float))
        for m, e in series
    ]
    lay = layout if layout is not None else inset_grid_shape(len(ser))
    top = _inset_max_side_mm(lay, pw_mm, ph_mm, label_width_mm)
    sizes = (
        [float(side_mm)] if side_mm is not None else list(np.arange(np.floor(2 * top) / 2, _INSET_MIN_MM - 1e-9, -0.5))
    )
    for sz in sizes:
        yl = list(ylim)
        for _ in range(30):
            occ = _inset_obstacles(pw_mm, ph_mm, x_arr, ser, lo, hi, yl, negative_up, box=box)
            slot = _inset_free_slot(occ, pw_mm, ph_mm, *_inset_group_mm(sz, lay, label_width_mm))
            if slot is not None:
                ylim[:] = yl
                return float(sz), slot
            if cap is None or yl[1] - yl[0] > cap:
                break
            yl[0] -= 0.12 * (yl[1] - yl[0])
    return None


def place_inset_topomaps(
    parent_ax: Axes,
    maps: Sequence[Any],
    info: Any,
    *,
    labels: Sequence[str] | None = None,
    unit: str = "µV",
    vlim: tuple[float, float] | None = None,
    cmap: str | None = None,
    times: Sequence[float] | None = None,
    series: Sequence[tuple[np.ndarray, np.ndarray | None]] | None = None,
    negative_up: bool = False,
    side_mm: float | None = None,
    label_width_mm: float = 0.0,
    label_size: float | None = None,
    box: bool = False,
    compose: bool = False,
    style: Any = None,
) -> list[Axes]:
    """Place a collision-free grid of inset topomaps inside ``parent_ax`` using ``bp.topo.plot``."""
    from . import topo as _topo

    active = resolve_style(style)
    fig = parent_ax.figure
    fw_mm, fh_mm = (float(v) / MM for v in fig.get_size_inches())
    pos = parent_ax.get_position()
    x0_mm, y0_mm = pos.x0 * fw_mm, pos.y0 * fh_mm
    pw_mm, ph_mm = pos.width * fw_mm, pos.height * fh_mm

    n_maps = len(maps)
    lay = inset_grid_shape(n_maps)
    nrow_t, ncol_t = lay
    use_labels = list(labels) if labels is not None else [None] * n_maps
    use_label_size = max(5.5, active.tick_size - 0.5) if label_size is None else float(label_size)

    if label_width_mm <= 0.0 and any(use_labels):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        tmp = Figure()
        FigureCanvasAgg(tmp)
        ren = tmp.canvas.get_renderer()
        label_width_mm = max(
            tmp.text(0, 0, str(txt), fontsize=active.tick_size).get_window_extent(ren).width * 25.4 / tmp.dpi
            for txt in use_labels
            if txt
        )

    got = None
    if times is not None and series is not None:
        lo, hi = sorted(parent_ax.get_xlim())
        # _inset_obstacles uses millisecond heuristics for tick avoidance.
        t_arr = np.asarray(times, dtype=float)
        if abs(hi - lo) <= 10.0:
            lo_ms, hi_ms = lo * 1000.0, hi * 1000.0
            t_ms = t_arr * 1000.0
        else:
            lo_ms, hi_ms = lo, hi
            t_ms = t_arr
        yl = list(sorted(parent_ax.get_ylim()))
        got = inset_topomap_slot(
            pw_mm,
            ph_mm,
            t_ms,
            series,
            lo_ms,
            hi_ms,
            yl,
            negative_up=negative_up,
            layout=lay,
            label_width_mm=label_width_mm,
            side_mm=side_mm,
            box=box,
        )
    if got is not None:
        sz_mm, slot = got
    else:
        sz_mm = (
            float(side_mm)
            if side_mm is not None
            else max(_INSET_MIN_MM, min(14.0, _inset_max_side_mm(lay, pw_mm, ph_mm, label_width_mm)))
        )
        gw_mm, _ = _inset_group_mm(sz_mm, lay, label_width_mm)
        slot = (pw_mm - gw_mm - 1.5, 2.0)

    # R3: Ensure inset group avoids component labels, axvspan window patches, and data curves.
    if times is not None and series is not None and len(parent_ax.texts) + len(parent_ax.patches) > 0:
        fig.canvas.draw()
        ren_p = fig.canvas.get_renderer()
        ab_p = parent_ax.get_window_extent(ren_p)
        px_to_mm_x = fw_mm / max(float(fig.get_size_inches()[0] * fig.dpi), 1e-6)
        px_to_mm_y = fh_mm / max(float(fig.get_size_inches()[1] * fig.dpi), 1e-6)
        obs_boxes_mm: list[tuple[float, float, float, float]] = []
        # Text obstacles inside axes (skip hidden / empty)
        for t in parent_ax.texts:
            if not t.get_visible() or not t.get_text().strip():
                continue
            tb = t.get_window_extent(ren_p)
            if tb.x1 < ab_p.x0 or tb.x0 > ab_p.x1 or tb.y1 < ab_p.y0 or tb.y0 > ab_p.y1:
                continue
            obs_boxes_mm.append(
                (
                    (tb.x0 - ab_p.x0) * px_to_mm_x,
                    (tb.y0 - ab_p.y0) * px_to_mm_y,
                    (tb.x1 - ab_p.x0) * px_to_mm_x,
                    (tb.y1 - ab_p.y0) * px_to_mm_y,
                )
            )
        # Data curve obstacles (sample points in mm relative to parent_ax bottom-left)
        curve_pts_mm: list[np.ndarray] = []
        for ln in parent_ax.lines:
            lbl = ln.get_label() or ""
            if not ln.get_visible() or len(ln.get_xdata()) < 3 or lbl.startswith("_"):
                continue
            xy_px = parent_ax.transData.transform(ln.get_xydata())
            xy_px = xy_px[np.isfinite(xy_px).all(axis=1)]
            if xy_px.size:
                curve_pts_mm.append(
                    np.column_stack(
                        (
                            (xy_px[:, 0] - ab_p.x0) * px_to_mm_x,
                            (xy_px[:, 1] - ab_p.y0) * px_to_mm_y,
                        )
                    )
                )
        gw_cur, gh_cur = _inset_group_mm(sz_mm, lay, label_width_mm)

        def _is_clear(cx: float, cy: float) -> bool:
            gx0, gy0, gx1, gy1 = cx, cy, cx + gw_cur, cy + gh_cur
            if gx0 < 0.8 or gy0 < 0.8 or gx1 > pw_mm - 0.8 or gy1 > ph_mm - 0.8:
                return False
            for ox0, oy0, ox1, oy1 in obs_boxes_mm:
                if gx0 < ox1 + 0.6 and gx1 > ox0 - 0.6 and gy0 < oy1 + 0.6 and gy1 > oy0 - 0.6:
                    return False
            for pts in curve_pts_mm:
                if (
                    (pts[:, 0] >= gx0 - 0.6)
                    & (pts[:, 0] <= gx1 + 0.6)
                    & (pts[:, 1] >= gy0 - 0.6)
                    & (pts[:, 1] <= gy1 + 0.6)
                ).any():
                    return False
            return True

        corner = (pw_mm - gw_cur - 1.2, 1.2)
        if _is_clear(*corner):
            slot = corner
        if not _is_clear(slot[0], slot[1]):
            best_pos = None
            best_cost = float("inf")
            for cy in np.arange(1.2, max(1.3, ph_mm - gh_cur - 1.2), 0.7):
                for cx in np.arange(1.2, max(1.3, pw_mm - gw_cur - 1.2), 0.7):
                    if _is_clear(float(cx), float(cy)):
                        # Prefer bottom-right free corner (matches signed inset layout)
                        cost = abs(cx + gw_cur - (pw_mm - 1.2)) + 1.2 * abs(cy - 1.2)
                        if cost < best_cost:
                            best_cost = cost
                            best_pos = (float(cx), float(cy))
            if best_pos is not None:
                slot = best_pos

    left_in, bot_in = x0_mm + slot[0], y0_mm + slot[1]
    created: list[Axes] = []
    for j, (vec, lab) in enumerate(zip(maps, use_labels)):
        rr, cc = j // ncol_t, j % ncol_t
        mx_in = (
            left_in + cc * (max(sz_mm, label_width_mm) + _INSET_COL_GAP_MM) + (max(sz_mm, label_width_mm) - sz_mm) / 2.0
        )
        my_in = bot_in + _INSET_LABEL_MM + (nrow_t - 1 - rr) * (sz_mm + _INSET_MAP_GAP_MM)
        tax = fig.add_axes([mx_in / fw_mm, my_in / fh_mm, sz_mm / fw_mm, sz_mm / fh_mm])
        tax._brainplot_is_inset = True  # it may lie over the waveform
        _topo.plot(
            vec,
            info=info,
            unit=unit,
            vlim=vlim,
            cmap=cmap,
            label=lab,
            **({} if lab in (None, "") else {"name_size": use_label_size}),
            ax=tax,
            compose=compose,
            style=style,
        )
        tax._brainplot_topo_inset = True
        tax._brainplot_is_topomap = True
        tax._brainplot_cbar_unit = unit
        created.append(tax)
    return created


def _parse_layout(layout: str | Sequence[Sequence[Any]], *, empty_sentinel: Any = ".") -> list[list[Any]]:
    """Normalize an ASCII mosaic string or 2-D sequence into a rectangular grid of keys."""
    if isinstance(layout, str):
        raw = layout.strip()
        if not raw:
            raise ValueError("mosaic layout string must not be empty.")
        if ";" in raw and "\n" not in raw:
            rows = [list(part.strip()) for part in raw.split(";") if part.strip()]
        else:
            rows = [list(line.strip()) for line in raw.splitlines() if line.strip()]
    else:
        rows = [list(row) for row in layout]

    if not rows or not rows[0]:
        raise ValueError("mosaic layout must contain at least one row and one column.")
    ncols = len(rows[0])
    if any(len(r) != ncols for r in rows):
        raise ValueError("mosaic layout rows must all have the same number of columns.")

    # Validate that every non-sentinel key occupies a single contiguous rectangle.
    positions: dict[Any, list[tuple[int, int]]] = {}
    for r_idx, row in enumerate(rows):
        for c_idx, key in enumerate(row):
            if key == empty_sentinel or key is None:
                continue
            positions.setdefault(key, []).append((r_idx, c_idx))

    if not positions:
        raise ValueError("mosaic layout must contain at least one non-empty panel key.")

    for key, coords in positions.items():
        rs = [r for r, _ in coords]
        cs = [c for _, c in coords]
        r0, r1 = min(rs), max(rs)
        c0, c1 = min(cs), max(cs)
        expected = (r1 - r0 + 1) * (c1 - c0 + 1)
        if len(coords) != expected or len(set(coords)) != expected:
            raise ValueError(f"mosaic panel {key!r} must form a single contiguous rectangle; got cells {coords!r}.")
    return rows


def _extract_spans(grid: list[list[Any]], *, empty_sentinel: Any = ".") -> dict[Any, tuple[slice, slice]]:
    """Compute (row_slice, col_slice) spans in insertion order for each non-empty panel key."""
    bounds: dict[Any, list[int]] = {}
    for r_idx, row in enumerate(grid):
        for c_idx, key in enumerate(row):
            if key == empty_sentinel or key is None:
                continue
            if key not in bounds:
                bounds[key] = [r_idx, r_idx, c_idx, c_idx]
            else:
                b = bounds[key]
                b[0] = min(b[0], r_idx)
                b[1] = max(b[1], r_idx)
                b[2] = min(b[2], c_idx)
                b[3] = max(b[3], c_idx)
    return {key: (slice(b[0], b[1] + 1), slice(b[2], b[3] + 1)) for key, b in bounds.items()}


def _index_to_panel_label(idx: int, *, upper: bool = False) -> str:
    """Convert 0-based panel index to Excel-style letters (a..z, aa..az, ... or A..Z, AA..AZ, ...)."""
    base = ord("A") if upper else ord("a")
    chars: list[str] = []
    n = idx
    while True:
        n, rem = divmod(n, 26)
        chars.append(chr(base + rem))
        if n == 0:
            break
        n -= 1
    return "".join(reversed(chars))


class Mosaic:
    """Composable multi-panel Figure container holding named ``Axes`` and ``SubFigure`` slots."""

    def __init__(
        self,
        fig: Figure,
        slots: dict[Any, Axes | SubFigure],
        *,
        layout: list[list[Any]],
        style: Any = None,
    ) -> None:
        self.fig: Figure = fig
        self.slots: dict[Any, Axes | SubFigure] = dict(slots)
        self.layout: list[list[Any]] = [list(row) for row in layout]
        self._style = style
        self._style_ctx_stack: list[Any] = []

    @property
    def axes(self) -> dict[Any, Axes]:
        """Return a mapping of slot keys that hold ``matplotlib.axes.Axes``."""
        from matplotlib.axes import Axes

        return {k: v for k, v in self.slots.items() if isinstance(v, Axes)}

    @property
    def subfigs(self) -> dict[Any, SubFigure]:
        """Return a mapping of slot keys that hold ``matplotlib.figure.SubFigure``."""
        from matplotlib.figure import SubFigure

        return {k: v for k, v in self.slots.items() if isinstance(v, SubFigure)}

    def __getitem__(self, key: Any) -> Axes | SubFigure:
        return self.slots[key]

    def __contains__(self, key: object) -> bool:
        return key in self.slots

    def __iter__(self) -> Iterator[Any]:
        return iter(self.slots)

    def __len__(self) -> int:
        return len(self.slots)

    def keys(self):
        return self.slots.keys()

    def ax(self, key: Any) -> Axes:
        """Return the ``Axes`` for slot ``key`` (raising ``TypeError`` if the slot is a ``SubFigure``)."""
        from matplotlib.axes import Axes

        slot = self.slots[key]
        if not isinstance(slot, Axes):
            raise TypeError(
                f"Slot {key!r} is a SubFigure, not an Axes; pass subfig=m[{key!r}] or call m.subfig({key!r})."
            )
        return slot

    def subfig(self, key: Any) -> SubFigure:
        """Return the ``SubFigure`` for slot ``key`` (raising ``TypeError`` if the slot is an ``Axes``)."""
        from matplotlib.figure import SubFigure

        slot = self.slots[key]
        if not isinstance(slot, SubFigure):
            raise TypeError(f"Slot {key!r} is an Axes, not a SubFigure; pass ax=m[{key!r}] or call m.ax({key!r}).")
        return slot

    def label_panels(
        self,
        labels: Mapping[Any, str] | Sequence[str] | None = None,
        *,
        panel_keys: Sequence[Any] | None = None,
        case: str | None = None,
        x: float = -0.02,
        y: float = 1.02,
        style: Any = None,
    ) -> Mosaic:
        """Annotate each slot with publication panel labels (e.g. ``a``, ``b``, ``c``).

        Pass ``panel_keys`` to label only the lead slot of each composite panel
        group (for example, butterfly axes without labeling their paired ribbons).
        """
        from matplotlib.axes import Axes

        from ._render._axes import house_font

        if panel_keys is not None:
            slot_keys = [k for k in panel_keys if k in self.slots]
        else:
            slot_keys = [
                k
                for k in self.slots.keys()
                if not (
                    isinstance(self.slots[k], Axes)
                    and (
                        bool(getattr(self.slots[k], "_colorbar", None))
                        or (self.slots[k].get_label() or "") == "<colorbar>"
                        or str(k).startswith("cbar")
                    )
                )
            ]
        if labels is None and len(slot_keys) <= 1:
            return self

        active = resolve_style(style if style is not None else self._style)
        use_case = (case or active.panel_label_case or "lower").strip().lower()
        if labels is None:
            upper = use_case == "upper"
            label_map = {k: _index_to_panel_label(idx, upper=upper) for idx, k in enumerate(slot_keys)}
        elif isinstance(labels, Mapping):
            label_map = {k: str(v) for k, v in labels.items()}
        else:
            seq = [str(v) for v in labels]
            if len(seq) != len(slot_keys):
                raise ValueError(f"labels length ({len(seq)}) must match number of mosaic slots ({len(slot_keys)}).")
            label_map = dict(zip(slot_keys, seq))

        fp = house_font(active.panel_label_size, legacy=(active.name == "legacy"))
        for key, text in label_map.items():
            if key not in self.slots:
                continue
            slot = self.slots[key]
            if isinstance(slot, Axes):
                use_y = y
                if slot.get_title() and y < 1.08:
                    use_y = 1.09
                letter = slot.text(
                    x,
                    use_y,
                    text,
                    transform=slot.transAxes,
                    ha="left",
                    va="bottom",
                    color=active.ink,
                    fontproperties=fp,
                    fontweight="bold",
                )
                letter._brainplot_letter = True
            else:
                child_axes = [a for a in getattr(slot, "axes", ()) if a.get_visible()]
                if child_axes:
                    # Anchor panel label to the top-left child data axis (Prototype B2a)
                    data_axes = [
                        a
                        for a in child_axes
                        if not getattr(a, "_colorbar", None) and (a.get_label() or "") != "<colorbar>"
                    ]
                    candidates = data_axes or child_axes
                    top_left = min(
                        candidates,
                        key=lambda a: (-round(float(a.get_position().y1), 4), round(float(a.get_position().x0), 4)),
                    )
                    use_y = y
                    if top_left.get_title() and y < 1.08:
                        use_y = 1.09
                    letter = top_left.text(
                        x,
                        use_y,
                        text,
                        transform=top_left.transAxes,
                        ha="left",
                        va="bottom",
                        color=active.ink,
                        fontproperties=fp,
                        fontweight="bold",
                    )
                    letter._brainplot_letter = True
                else:
                    letter = slot.text(
                        0.01,
                        0.99,
                        text,
                        ha="left",
                        va="top",
                        color=active.ink,
                        fontproperties=fp,
                        fontweight="bold",
                    )
                    letter._brainplot_letter = True
        return self

    def inset_topomaps(
        self,
        slot_key_or_ax: Any,
        maps: Sequence[Any],
        info: Any,
        **kwargs: Any,
    ) -> list[Axes]:
        """Place collision-free inset topomaps inside a mosaic waveform slot."""
        target = (
            self.ax(slot_key_or_ax)
            if isinstance(slot_key_or_ax, str) and slot_key_or_ax in self.slots
            else slot_key_or_ax
        )
        kwargs.setdefault("style", self._style)
        return place_inset_topomaps(target, maps, info, **kwargs)

    def apply_rules(
        self,
        *,
        merge_legends: bool = True,
        merge_colorbars: bool = True,
        clear_titles: bool = True,
        label_panels: bool = True,
        panel_keys: Sequence[Any] | None = None,
        share_vlim: bool = False,
        cbar_axes: Mapping[Any, Axes] | Axes | None = None,
        cbar_title: str | None = None,
        cbar_height_frac: float | None = None,
        cbar_gap_mm: float | None = None,
        cbar_mappable: Any = None,
        cbar_vlim: tuple[float, float] | None = None,
        legend_loc: str = "lower center",
        legend_bbox: tuple[float, float] = (0.5, 0.01),
        legend_ncol: int | None = None,
        merge_single_legend: bool = False,
        style: Any = None,
    ) -> dict[str, Any]:
        """Enforce deterministic house composition rules across all mosaic slots.

        Rules applied purely in code (no AI):
        - **Legends**: when two or more child axes carry identical legend entries
          (label, color, linestyle), remove the per-axis legends and draw one
          shared figure-level legend at a fixed position.
        - **Colorbars**: when multiple topomap axes share the same physical unit
          and ``vlim``, remove duplicate colorbars for that group and retain or
          place a single shared vertical colorbar on the right edge.
        - **Titles**: clear child panel titles (unless marked with
          ``_brainplot_keep_title = True``).
        - **Panel labels**: bold lowercase labels sized from tokens; omitted for
          single-panel figures.
        - **Typography**: legend, colorbar, and panel label sizes come strictly
          from the active style tokens.
        """
        from matplotlib import colors as mcolors

        from ._render._axes import house_font, style_colorbar

        active = resolve_style(style if style is not None else self._style)
        is_legacy = active.name == "legacy"
        report: dict[str, Any] = {
            "legend_merged": False,
            "shared_colorbars": 0,
            "colorbars_removed": 0,
            "titles_cleared": 0,
            "panel_labels_applied": False,
        }

        def _is_colorbar_ax(ax: Any) -> bool:
            return bool(getattr(ax, "_colorbar", None)) or (ax.get_label() or "") == "<colorbar>"

        def _legend_signature(leg: Any) -> tuple[tuple[str, str | None, str | None], ...]:
            handles = getattr(leg, "legend_handles", None)
            if handles is None:
                handles = getattr(leg, "legendHandles", ())
            texts = [t.get_text() for t in leg.get_texts()]
            sig = []
            for h, txt in zip(handles, texts):
                col = None
                ls = None
                if hasattr(h, "get_color"):
                    try:
                        col = mcolors.to_hex(h.get_color())
                    except Exception:
                        col = str(h.get_color())
                elif hasattr(h, "get_facecolor"):
                    try:
                        fc = h.get_facecolor()
                        col = mcolors.to_hex(fc[0] if np.ndim(fc) > 1 else fc)
                    except Exception:
                        col = None
                if hasattr(h, "get_linestyle"):
                    try:
                        ls = str(h.get_linestyle())
                    except Exception:
                        ls = None
                sig.append((txt, col, ls))
            return tuple(sig)

        data_axes = [a for a in self.fig.axes if not _is_colorbar_ax(a)]

        # 1. Clear child panel titles
        if clear_titles:
            for ax in data_axes:
                if getattr(ax, "_brainplot_keep_title", False):
                    continue
                if ax.get_title():
                    ax.set_title("")
                    report["titles_cleared"] += 1

        # 2. Merge identical legends into one shared figure legend
        if merge_legends:
            axes_with_leg = [(ax, ax.get_legend()) for ax in data_axes if ax.get_legend() is not None]
            should_merge = len(axes_with_leg) >= 2 or (merge_single_legend and len(axes_with_leg) == 1)
            if should_merge:
                sigs = [_legend_signature(leg) for _, leg in axes_with_leg]
                if sigs[0] and (len(sigs) == 1 or all(s == sigs[0] for s in sigs[1:])):
                    first_ax = axes_with_leg[0][0]
                    handles, labels = first_ax.get_legend_handles_labels()
                    for _, leg in axes_with_leg:
                        leg.remove()
                    ncol = legend_ncol if legend_ncol is not None else min(len(labels), 6)
                    fp_leg = house_font(active.legend_size, legacy=is_legacy)
                    self.fig.legend(
                        handles,
                        labels,
                        loc=legend_loc,
                        bbox_to_anchor=legend_bbox,
                        ncol=ncol,
                        frameon=False,
                        prop=fp_leg,
                        columnspacing=1.2,
                        handlelength=1.4,
                        labelspacing=0.3,
                        borderaxespad=0.0,
                    )
                    report["legend_merged"] = True

        # 2b. Optional cross-panel shared vlim for topomaps grouped by physical unit
        if share_vlim:
            by_unit: dict[str, list[Any]] = {}
            for ax in data_axes:
                if not getattr(ax, "_brainplot_is_topomap", False) or not ax.images:
                    continue
                unit = str(getattr(ax, "_brainplot_cbar_unit", "µV"))
                by_unit.setdefault(unit, []).append(ax)
            for unit, topo_axes in by_unit.items():
                if len(topo_axes) < 2:
                    continue
                vmax_u = max(max(abs(float(v)) for v in a.images[0].get_clim()) for a in topo_axes)
                for a in topo_axes:
                    a.images[0].set_clim(-vmax_u, vmax_u)

        # 3. Merge duplicate colorbars for topomaps sharing the same (unit, vlim)
        if merge_colorbars:
            cb_axes = [a for a in self.fig.axes if _is_colorbar_ax(a)]
            # Group topomap axes with images by (unit_label, vmin, vmax)
            groups: dict[tuple[str, float, float], list[Any]] = {}
            for ax in data_axes:
                if not getattr(ax, "_brainplot_is_topomap", False) or not ax.images:
                    continue
                im = ax.images[0]
                vmin, vmax = im.get_clim()
                unit = str(getattr(ax, "_brainplot_cbar_unit", "µV"))
                key = (unit, round(float(vmin), 6), round(float(vmax), 6))
                groups.setdefault(key, []).append(ax)

            # Map colorbar mappable -> colorbar axes
            for (unit, vmin, vmax), topo_axes in groups.items():
                if len(topo_axes) < 2 and cbar_axes is None:
                    continue
                # Find any colorbars associated with these mappables
                matching_cbs: list[Any] = []
                group_mappables = {id(a.images[0]) for a in topo_axes}
                for cb_ax in list(cb_axes):
                    cb_obj = getattr(cb_ax, "_colorbar", None)
                    if cb_obj is not None and id(cb_obj.mappable) in group_mappables:
                        matching_cbs.append(cb_ax)
                if len(matching_cbs) >= 2:
                    for cb_ax in matching_cbs[1:]:
                        cb_ax.remove()
                        cb_axes.remove(cb_ax)
                        report["colorbars_removed"] += 1
                    report["shared_colorbars"] += 1
                elif len(matching_cbs) == 1:
                    report["shared_colorbars"] += 1
                elif len(matching_cbs) == 0 and cbar_axes is not None and topo_axes:
                    target_cax = None
                    if isinstance(cbar_axes, Mapping):
                        target_cax = cbar_axes.get((unit, round(vmin, 6), round(vmax, 6)))
                        if target_cax is None:
                            target_cax = cbar_axes.get(unit)
                        if target_cax is None and len(groups) == 1:
                            target_cax = cbar_axes.get("default")
                    elif len(groups) == 1:
                        target_cax = cbar_axes
                    if target_cax is not None:
                        if (
                            cbar_height_frac is not None and 0.0 < float(cbar_height_frac) < 1.0
                        ) or cbar_gap_mm is not None:
                            self.fig.canvas.draw()
                            if cbar_gap_mm is not None and topo_axes:
                                fw_mm = float(self.fig.get_size_inches()[0]) / MM
                                fw_px = float(self.fig.get_size_inches()[0] * self.fig.dpi)
                                ren = self.fig.canvas.get_renderer()
                                # Use root-canvas coordinates so SubFigure-nested topomaps map accurately.
                                max_x1 = max(float(a.get_window_extent(ren).x1) / fw_px for a in topo_axes)
                                cp = target_cax.get_position()
                                new_w = max(cp.width, 2.4 / fw_mm)
                                new_x0 = min(max_x1 + float(cbar_gap_mm) / fw_mm, 1.0 - new_w - 0.025)
                            else:
                                cp = target_cax.get_position()
                                new_w = cp.width
                                new_x0 = cp.x0
                            new_h = (
                                cp.height * float(cbar_height_frac)
                                if (cbar_height_frac is not None and 0.0 < float(cbar_height_frac) < 1.0)
                                else cp.height
                            )
                            new_y0 = cp.y0 + 0.5 * (cp.height - new_h)
                            if self.fig.get_layout_engine() is not None:
                                self.fig.set_layout_engine("none")
                            target_cax.set_position([new_x0, new_y0, new_w, new_h])
                        cb = self.fig.colorbar(topo_axes[-1].images[0], cax=target_cax)
                        style_colorbar(cb, size=active.tick_size, vlim=(vmin, vmax), label=None)
                        use_hdr = unit if cbar_title is None else cbar_title
                        if use_hdr:
                            cb.ax.set_title(
                                use_hdr,
                                fontproperties=house_font(active.tick_size, legacy=is_legacy),
                                pad=2.5,
                                color=active.ink,
                            )
                        cb.outline.set_linewidth(0.4)
                        cb.outline.set_edgecolor(active.ink)
                        cb.ax.tick_params(
                            labelsize=active.tick_size,
                            width=0.4,
                            length=2.0,
                            colors=active.ink,
                        )
                        cb_axes.append(target_cax)
                        report["shared_colorbars"] += 1

            # Explicit single mappable colorbar fallback (for cluster_summary, erp_rt_image)
            if cbar_mappable is not None and cbar_axes is not None and not isinstance(cbar_axes, Mapping):
                target_cax = cbar_axes
                if cbar_height_frac is not None and 0.0 < float(cbar_height_frac) < 1.0:
                    self.fig.canvas.draw()
                    cp = target_cax.get_position()
                    new_h = cp.height * float(cbar_height_frac)
                    target_cax.set_position([cp.x0, cp.y0 + 0.5 * (cp.height - new_h), cp.width, new_h])
                use_vlim = cbar_vlim if cbar_vlim is not None else cbar_mappable.get_clim()
                cb = self.fig.colorbar(cbar_mappable, cax=target_cax)
                style_colorbar(cb, size=active.tick_size, vlim=use_vlim, label=None)
                if cbar_title:
                    cb.ax.set_title(
                        cbar_title,
                        fontproperties=house_font(active.tick_size, legacy=is_legacy),
                        pad=2.5,
                        color=active.ink,
                    )
                cb.outline.set_linewidth(0.4)
                cb.outline.set_edgecolor(active.ink)
                cb.ax.tick_params(
                    labelsize=active.tick_size,
                    width=0.4,
                    length=2.0,
                    colors=active.ink,
                )
                cb_axes.append(target_cax)
                report["shared_colorbars"] += 1

            # Ensure all remaining colorbars use token tick size and pure black ink
            for cb_ax in cb_axes:
                cb_obj = getattr(cb_ax, "_colorbar", None)
                if cb_obj is not None:
                    cb_ax.tick_params(
                        labelsize=active.tick_size,
                        colors=active.ink,
                        width=max(0.4, active.axes_linewidth * 0.65),
                        length=2.0,
                    )
                    if hasattr(cb_obj, "outline"):
                        cb_obj.outline.set_linewidth(0.4)
                        cb_obj.outline.set_edgecolor(active.ink)

        # 4. Panel labels (lowercase bold from tokens; skipped for single slot)
        if label_panels and len(self.slots) > 1:
            self.label_panels(panel_keys=panel_keys, case="lower", style=active)
            report["panel_labels_applied"] = True

        return report

    def to_display(
        self,
        *,
        kind: str = "mosaic",
        caption: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Display:
        """Wrap the composed root Figure and all populated Axes in a :class:`brainplot.Display`."""
        all_axes = list(self.fig.axes)
        return Display(self.fig, all_axes, kind=kind, caption=caption, meta=meta)

    def save(self, path: Any, **kwargs: Any) -> Any:
        """Export the composed mosaic figure via :meth:`brainplot.Display.save`."""
        return self.to_display().save(path, **kwargs)

    def __enter__(self) -> Mosaic:
        active = resolve_style(self._style)
        ctx = _scoped_style_context(
            active,
            apply_rc=True,
            include_prop_cycle=(active.ppt_theme is not None),
        )
        ctx.__enter__()
        self._style_ctx_stack.append(ctx)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._style_ctx_stack:
            ctx = self._style_ctx_stack.pop()
            ctx.__exit__(exc_type, exc, tb)
        return None


def mosaic(
    layout: str | Sequence[Sequence[Any]],
    *,
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
    facecolor: str | None = None,
    layout_engine: str | None = "constrained",
    subfigure_keys: Iterable[Any] | str | bool | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    empty_sentinel: Any = ".",
    style: Any = None,
    **kwargs: Any,
) -> Mosaic:
    """Create an in-memory multi-panel :class:`Mosaic` without mutating global Matplotlib state.

    Parameters
    ----------
    layout : str | Sequence[Sequence[Hashable]]
        ASCII mosaic string (e.g. ``"AB\\nCC"`` or ``"AB;CC"``) or 2-D grid of
        slot keys (e.g. ``[["erp", "tfr"], ["topo", "topo"]]``).
    figsize : tuple[float, float] | None, optional
        Figure size in inches ``(width, height)``. When omitted, scales cleanly
        from the grid dimensions using journal-friendly physical proportions.
    dpi : int, default 300
        Figure resolution in dots per inch.
    facecolor : str | None, optional
        Root figure background color; defaults to the active brainplot style facecolor.
    layout_engine : {'constrained', 'compressed', 'tight', 'none'} | None, default 'constrained'
        Matplotlib layout engine applied once to the root Figure at creation time.
    subfigure_keys : Iterable[Hashable] | 'all' | bool | None, optional
        Keys that should be allocated as ``SubFigure`` slots (for multi-axes
        renderers such as ``plot_topomap_row``, ``bp.tfr.plot``, or ``topo_grid``).
        Pass ``'all'`` or ``True`` to allocate every slot as a ``SubFigure``.
    width_ratios, height_ratios : Sequence[float] | None, optional
        Optional relative column widths and row heights passed to ``GridSpec``.
    wspace, hspace : float | None, optional
        Optional horizontal/vertical spacing between grid cells.
    empty_sentinel : Any, default '.'
        Key representing an empty cell in ``layout``.
    style : str | brainplot.Style | None, optional
        Optional brainplot style preset for default facecolor and panel labels.
    **kwargs
        Additional keyword arguments forwarded to ``matplotlib.figure.Figure``.

    Returns
    -------
    Mosaic
        Composable container with ``.fig``, ``.slots``, ``.axes``, ``.subfigs``,
        indexing ``m[key]``, ``.label_panels()``, and ``.to_display()``.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    grid = _parse_layout(layout, empty_sentinel=empty_sentinel)
    nrows = len(grid)
    ncols = len(grid[0])
    spans = _extract_spans(grid, empty_sentinel=empty_sentinel)

    active = resolve_style(style)
    if figsize is None:
        w_mm = min(183.0, max(89.0, 78.0 * ncols))
        h_mm = min(220.0, max(60.0, 56.0 * nrows))
        figsize = (w_mm * MM, h_mm * MM)
    if facecolor is not None:
        bg = facecolor
    elif active.ppt_theme == "dark" and active.ppt_transparent:
        bg = "none"
    else:
        bg = active.facecolor

    fig_kw = dict(kwargs)
    if layout_engine is not None and "layout" not in fig_kw:
        fig_kw["layout"] = layout_engine

    if subfigure_keys is True or (isinstance(subfigure_keys, str) and subfigure_keys.strip().lower() == "all"):
        subfig_set = set(spans.keys())
    elif subfigure_keys is None or subfigure_keys is False:
        subfig_set = set()
    elif isinstance(subfigure_keys, str):
        subfig_set = {subfigure_keys}
    else:
        subfig_set = set(subfigure_keys)

    unknown = subfig_set - set(spans.keys())
    if unknown:
        raise ValueError(f"subfigure_keys contains unknown panel key(s): {sorted(unknown)!r}")

    gs_kw: dict[str, Any] = {}
    if width_ratios is not None:
        gs_kw["width_ratios"] = list(width_ratios)
    if height_ratios is not None:
        gs_kw["height_ratios"] = list(height_ratios)
    if wspace is not None:
        gs_kw["wspace"] = wspace
    if hspace is not None:
        gs_kw["hspace"] = hspace

    with _scoped_style_context(active, apply_rc=True, include_prop_cycle=(active.ppt_theme is not None)):
        fig = Figure(figsize=figsize, dpi=dpi, facecolor=bg, **fig_kw)
        FigureCanvasAgg(fig)
        if active.mode != "house":
            fig._brainplot_qa_mode = active.mode
        if active.ppt_theme == "dark":
            fig._brainplot_ppt_dark_slide = True
            if active.ppt_transparent:
                fig.patch.set_facecolor("none")
                fig.patch.set_alpha(0.0)

        gs = fig.add_gridspec(nrows, ncols, **gs_kw)

        slots: dict[Any, Axes | SubFigure] = {}
        for key, (r_slice, c_slice) in spans.items():
            if key in subfig_set:
                sf = fig.add_subfigure(gs[r_slice, c_slice], facecolor=bg)
                if active.mode != "house":
                    sf._brainplot_qa_mode = active.mode
                if active.ppt_theme == "dark":
                    sf._brainplot_ppt_dark_slide = True
                    if active.ppt_transparent:
                        sf.patch.set_facecolor("none")
                        sf.patch.set_alpha(0.0)
                slots[key] = sf
            else:
                ax_slot = fig.add_subplot(gs[r_slice, c_slice])
                if active.ppt_theme == "dark":
                    if active.ppt_transparent:
                        ax_slot.patch.set_facecolor("none")
                        ax_slot.patch.set_alpha(0.0)
                    else:
                        ax_slot.set_facecolor(active.axes_facecolor)
                slots[key] = ax_slot

    return Mosaic(fig, slots, layout=grid, style=active)


def subfig_grid(
    nrows: int,
    ncols: int,
    *,
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
    facecolor: str | None = None,
    layout_engine: str | None = "constrained",
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    style: Any = None,
    **kwargs: Any,
) -> tuple[Figure, np.ndarray]:
    """Build a uniform ``(nrows, ncols)`` grid of ``SubFigure`` slots on a new Figure."""
    if nrows < 1 or ncols < 1:
        raise ValueError(f"nrows and ncols must be positive integers; got ({nrows}, {ncols}).")
    grid_keys = [[(r, c) for c in range(ncols)] for r in range(nrows)]
    m = mosaic(
        grid_keys,
        figsize=figsize,
        dpi=dpi,
        facecolor=facecolor,
        layout_engine=layout_engine,
        subfigure_keys="all",
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        wspace=wspace,
        hspace=hspace,
        style=style,
        **kwargs,
    )
    arr = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            arr[r, c] = m[(r, c)]
    return m.fig, arr


def _install_callable_module() -> None:
    import sys
    import types

    class _CallableMosaicModule(types.ModuleType):
        """Module subclass allowing ``bp.mosaic(...)`` calls without colliding with submodule imports."""

        def __call__(self, *args: Any, **kwargs: Any) -> Mosaic:
            return mosaic(*args, **kwargs)

    mod = sys.modules.get(__name__)
    if mod is not None and not isinstance(mod, _CallableMosaicModule):
        mod.__class__ = _CallableMosaicModule


_install_callable_module()
