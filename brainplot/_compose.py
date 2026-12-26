"""Panels of a multi-panel figure: what draws them, how large they are, and what stands around their data box."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
import inspect
from typing import Any

import numpy as np

from ._guides import Guide, canvas, deco_mm, measure_head_outline_bbox_px, scale_for
from ._parts import trial
from ._style import resolve_style
from ._tokens import LAYOUT_TOKENS


@dataclass
class PanelSpec:
    """Declarative specification for a panel inside :func:`compose_mosaic`."""

    draw: Callable[[Any], Any]
    natural_size_mm: tuple[float, float] | None = None
    label_panel: bool = True
    panel_label: str | None = None
    kind: str = "single"  # 'single', 'grid', 'templates', 'stack', 'topo_single'
    meta: dict[str, Any] = field(default_factory=dict)


def wrong_arguments(draw: Callable[..., Any], args: Sequence[Any]) -> str:
    """What is wrong with the arguments given by place, or an empty string."""
    by_place = [p.name for p in inspect.signature(draw).parameters.values() if p.kind is p.POSITIONAL_OR_KEYWORD]
    if len(args) <= len(by_place) or any(
        p.kind is p.VAR_POSITIONAL for p in inspect.signature(draw).parameters.values()
    ):
        return ""
    return f" takes {len(by_place)} argument(s) by place ({', '.join(by_place)}); got {len(args)}. Name the others."


def _host_is_empty(host: Any) -> bool:
    """Return True when the supplied host Axes (or sequence of Axes) received no artists."""
    axes = [host] if hasattr(host, "lines") else list(host) if isinstance(host, Sequence) else []
    return bool(axes) and all(
        not (
            a.lines
            or a.collections
            or a.images
            or a.patches
            or a.texts
            or getattr(a, "child_axes", None)
            or getattr(a, "containers", None)
        )
        for a in axes
    )


def _checked_draw(fn: Callable[[Any], Any], ax: Any, label: str) -> Any:
    out = fn(ax)
    if out is not None and hasattr(out, "fig"):
        host = ax[0] if isinstance(ax, Sequence) and not hasattr(ax, "figure") and ax else ax
        host_fig = getattr(host, "figure", None)
        if host_fig is not None and out.fig is not host_fig and _host_is_empty(ax):
            raise RuntimeError(f"{label} drew into a different Figure instead of the supplied panel Axes.")
    return out


def _in_panel(draw: Callable[..., Any], target: str = "ax") -> Callable[[Any], Any]:
    """``draw(ax)`` as it is; a ``bp`` figure gets ``ax=`` and ``compose=True``, as does anything that takes ``compose``."""
    try:
        params = inspect.signature(draw).parameters.values()
    except ValueError:  # partial() with arguments the function does not take; its message prints all the data
        wrong = wrong_arguments(draw.func, draw.args)
        try:
            inspect.signature(draw.func).bind_partial(*draw.args, **draw.keywords)
        except TypeError as exc:
            wrong = wrong or f": {exc}"
        raise TypeError(f"{draw.func.__name__}{wrong}") from None
    label = getattr(getattr(draw, "func", draw), "__name__", repr(draw))
    named = (p.name == "compose" or p.kind is p.KEYWORD_ONLY and p.name == target for p in params)
    if any(named) or any(p.kind is p.VAR_KEYWORD for p in params):
        return lambda ax: _checked_draw(lambda a: draw(**{target: a}, compose=True), ax, label)
    return lambda ax: _checked_draw(draw, ax, label)


def panel_spec(
    draw: Callable[..., Any],
    natural_size_mm: tuple[float, float] | None = None,
    *,
    label_panel: bool = True,
    panel_label: str | None = None,
    title: str | None = None,
) -> PanelSpec:
    """Create a declarative single-axes :class:`PanelSpec`; ``title`` names the panel beside its letter.

    ``draw`` is a function of one Axes, or a plot function with its data filled in:
    ``panel_spec(partial(bp.erp.plot, conditions, picks=["Pz"]), (66, 40))``.
    """
    draw = _in_panel(draw)
    meta: dict[str, Any] = {}

    def draw_titled(ax):
        from ._render._axes import wrapped_name

        out = draw(ax)
        active = resolve_style(None)
        look = {"size": active.title_size, "color": active.ink, "row_up": meta.get("row_up", 0.0)}
        meta["letter_up"] = wrapped_name(ax, title, **look)
        return out

    return PanelSpec(
        draw=draw_titled if title else draw,
        meta=meta,
        natural_size_mm=natural_size_mm,
        label_panel=label_panel,
        panel_label=panel_label,
        kind="single",
    )


def topo_panel_spec(
    draw: Callable[[Any], Any],
    *,
    diameter_mm: float | None = None,
    label_panel: bool = False,
    panel_label: str | None = None,
    quantity: str = "",
) -> PanelSpec:
    """Create a declarative single-topomap :class:`PanelSpec` sized by head outline diameter."""
    d = float(LAYOUT_TOKENS.topo_row_mm if diameter_mm is None else diameter_mm)
    return PanelSpec(
        draw=_in_panel(draw),
        natural_size_mm=(d, d),
        label_panel=label_panel,
        panel_label=panel_label,
        kind="topo_single",
        meta={"diameter_mm": d, "quantity": quantity},
    )


def topo_grid_panel_spec(
    draw_fns: Sequence[Callable[[Any], Any]],
    *,
    nrow: int,
    ncol: int,
    diameter_mm: float | None = None,
    col_gap_mm: float | None = None,
    row_gap_mm: float = 5.0,
    group_header: str | None = None,
    flush: bool = False,
    middle: bool = False,
    label_panel: bool = True,
    panel_label: str | None = None,
) -> PanelSpec:
    """Create a declarative grid of topomaps (e.g. 2x3 side maps in ERP combo).

    ``flush`` sets the outer heads, not their wider axes, on the panel edges; ``middle`` centres the grid in its row.
    Without ``col_gap_mm`` a single row spreads to the width of the panel above or below it.
    """
    d = float(LAYOUT_TOKENS.ts_panel_h_mm * LAYOUT_TOKENS.topo_to_wave_ratio if diameter_mm is None else diameter_mm)
    spread = col_gap_mm is None and nrow == 1
    col_gap_mm = 3.0 if col_gap_mm is None else col_gap_mm
    return PanelSpec(
        draw=lambda _ax: None,
        natural_size_mm=(
            ncol * d + max(0, ncol - 1) * col_gap_mm,
            nrow * d + max(0, nrow - 1) * row_gap_mm,
        ),
        label_panel=label_panel,
        panel_label=panel_label,
        kind="grid",
        meta={
            "draw_fns": [_in_panel(f) for f in draw_fns],
            "nrow": int(nrow),
            "ncol": int(ncol),
            "diameter_mm": d,
            "gap_mm": float(col_gap_mm),
            "row_gap_mm": float(row_gap_mm),
            "flush": flush,
            "spread": spread,
            "middle": middle,
            "title": group_header,
        },
    )


def topo_maps_panel_spec(
    maps: Sequence[np.ndarray],
    info: Any,
    *,
    labels: Sequence[str | None] | None = None,
    masks: Sequence[Any] | None = None,
    vlim: tuple[float, float] | None = None,
    cmap: Any = None,
    unit: str = "µV",
    quantity: str | None = None,
    nrow: int = 1,
    diameter_mm: float | None = None,
    name_size: float = 5.5,
    columns: Sequence[str] = (),
    row_names_below: bool = False,
    style: Any = None,
    parts: Mapping[str, Any] | None = None,
    **grid: Any,
) -> PanelSpec:
    """Scalp maps on one shared colour scale, each named below; ``masks`` mark significant electrodes.

    Without ``vlim`` the maps set the scale themselves. To share it with other panels, take ``vlim, cmap`` from
    :func:`shared_topo_scale`. ``quantity`` tells scales with the same unit apart (``cbar:<quantity>`` in the layout).
    ``columns`` makes a table: these names stand above its columns, and ``labels`` name the rows, at their left or
    below them (``row_names_below``).
    ``grid`` goes to :func:`topo_grid_panel_spec` (``group_header``, ``label_panel``, gaps).
    """
    from ._render.topomap import _factor, _picked_info
    from .topo import plot

    n = len(maps)
    bold = {"name_size": resolve_style(style).title_size, "name_weight": "bold"}
    if columns:
        looks = [
            {"label": column, "name_loc": "above"} if row == 0 else {}
            for row in range(n // len(columns))
            for column in columns
        ]
        for look, name in zip(looks[:: len(columns)], labels or ()):
            look |= {"row_label": name} if name else {}
            if row_names_below:
                look["row_middle_mm"] = 0.5 * (len(columns) - 1) * (diameter_mm + grid["col_gap_mm"])
        looks = [look | bold if look else look for look in looks]
        labels, nrow = None, n // len(columns)
    labels = [None] * n if labels is None else labels
    masks = [None] * n if masks is None else masks
    if not n or len(labels) != n or len(masks) != n:
        raise ValueError(f"Need one label and one mask for each map; got {n}, {len(labels)} and {len(masks)}.")
    if not columns:
        looks = [{} if name in (None, "") else {"label": name, "name_size": name_size} for name in labels]
    if vlim is None:
        shown = _factor(unit, _picked_info(info, None, None)[2], False)  # EEG arrays in V are drawn in µV
        vlim, cmap = scale_for([shown * np.asarray(v, dtype=float) for v in maps], info, cmap, style)
    common: dict[str, Any] = dict(
        info=info, unit=unit, quantity=quantity, vlim=vlim, cmap=cmap, diameter_mm=diameter_mm, style=style
    )
    if parts is not None:
        common["parts"] = parts
    for opt in ("sensors", "ch_type", "mask_params", "highlight_channels"):
        if opt in grid:
            common[opt] = grid.pop(opt)
    draw = [partial(plot, v, mask=m, **look, **common) for v, look, m in zip(maps, looks, masks)]
    spec = topo_grid_panel_spec(draw, nrow=nrow, ncol=-(-n // nrow), diameter_mm=diameter_mm, **grid)
    if columns and (
        grid.get("flush") or grid.get("group_header")
    ):  # the name of the first column starts left of the panel edge, where the letter is
        spec.meta["letter_up"] = 1.25 * max(c.count("\n") + 1 for c in columns) * bold["name_size"]
    return spec


def templates_panel_spec(
    draw_fn: Callable[[Sequence[Any]], Any],
    *,
    n_templates: int,
    diameter_mm: float | None = None,
    gap_mm: float | None = None,
    title: str | None = None,
    label_panel: bool = True,
    panel_label: str | None = None,
) -> PanelSpec:
    """Create a declarative row of microstate template topomaps (24 mm including colored frame).

    Without ``gap_mm`` the row spreads to the width of the panels above or below it. ``title`` stands above the names of
    the maps.
    """
    spread = gap_mm is None
    gap_mm = 3.5 if gap_mm is None else gap_mm
    d = float(LAYOUT_TOKENS.ms_template_mm if diameter_mm is None else diameter_mm)
    return PanelSpec(
        draw=_in_panel(draw_fn, "ax"),
        natural_size_mm=(n_templates * d + max(0, n_templates - 1) * gap_mm, d),
        label_panel=label_panel,
        panel_label=panel_label,
        kind="templates",
        meta={
            "n_templates": int(n_templates),
            "diameter_mm": d,
            "gap_mm": float(gap_mm),
            "spread": spread,
            "title": title,
        },
    )


def stack_panel_spec(
    top_draw: Callable[[Any], Any],
    bottom_draw: Callable[[Any], Any],
    *,
    top_size_mm: tuple[float, float] | None = None,
    bottom_size_mm: tuple[float, float] | None = None,
    gap_mm: float | None = None,
    title: str | None = None,
    label_panel: bool = True,
    panel_label: str | None = None,
) -> PanelSpec:
    """Create a declarative stacked panel (e.g. butterfly/GFP + tight ribbon sharing 1 letter)."""
    ts = top_size_mm or (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)
    bs = bottom_size_mm or (ts[0], LAYOUT_TOKENS.ms_ribbon_h_mm)
    g = float(LAYOUT_TOKENS.ms_ribbon_gap_mm if gap_mm is None else gap_mm)
    top_draw, bottom_draw = _in_panel(top_draw), _in_panel(bottom_draw)
    return PanelSpec(
        draw=top_draw,
        natural_size_mm=(max(ts[0], bs[0]), ts[1] + g + bs[1]),
        label_panel=label_panel,
        panel_label=panel_label,
        kind="stack",
        meta={
            "top_draw": top_draw,
            "bottom_draw": bottom_draw,
            "top_size_mm": ts,
            "bottom_size_mm": bs,
            "gap_mm": g,
            "title": title,
        },
    )


@dataclass
class Measured:
    """A panel at its natural size: its data box, what stands around it, and where its axes are inside; all in mm."""

    spec: PanelSpec
    data_w_mm: float
    data_h_mm: float
    left_mm: float = 0.0
    right_mm: float = 0.0
    top_mm: float = 0.0
    bottom_mm: float = 0.0
    guides: list[Guide] = field(default_factory=list)
    axes: list[Any] = field(default_factory=list)  # those of the last drawing
    # a panel of scalp maps
    head_mm: float = 0.0
    side_mm: float = 0.0  # of the axes of one map, which also hold the nose
    columns: int = 1
    step_x: float = 0.0
    step_y: float = 0.0
    inset_mm: float = 0.0  # from the edge of the outer axes to the edge of the panel
    over_mm: float = 0.0  # the axes above and below the head, where the data box ends at the heads
    under_mm: float = 0.0
    # set by the page
    x0_mm: float | None = None
    letter_mm: float | None = None  # from the first axes to the letter, where that is not the edge of the panel
    min_w_mm: float = 0.0  # minimum data-box width needed by a non-wrapping above-axes key

    @property
    def hang_mm(self) -> float:
        """How far the lowest heads reach below the data box, down to the end of the text below the plots beside."""
        return self.spec.meta.get("hang_mm", 0.0)

    def boxes(self) -> list[tuple[float, float, float, float]]:
        """Left, bottom, width and height of each axes, from the lower left corner of the data box."""
        meta, kind = self.spec.meta, self.spec.kind
        if kind == "single":
            return [(0.0, 0.0, self.data_w_mm, self.data_h_mm)]
        if kind == "stack":
            (top_w, top_h), (low_w, low_h) = meta["top_size_mm"], meta["bottom_size_mm"]
            wide = self.data_w_mm / max(top_w, low_w)
            high = self.data_h_mm / (low_h + meta["gap_mm"] + top_h)
            up = high * (low_h + meta["gap_mm"])
            return [(0.0, up, wide * top_w, high * top_h), (0.0, 0.0, wide * low_w, high * low_h)]
        low = self.under_mm + self.hang_mm
        rows, n = meta.get("nrow", 1), meta.get("n_templates") or len(meta.get("draw_fns", [None]))
        at = (divmod(i, self.columns) for i in range(n))
        return [
            (c * self.step_x - self.inset_mm, (rows - 1 - r) * self.step_y - low, self.side_mm, self.side_mm)
            for r, c in at
        ]

    def resized(self, wide: float, high: float) -> Measured:
        """The panel with a data box this many times as wide and high; scalp maps stay round and keep their gaps."""
        if self.spec.kind in ("single", "stack"):
            return replace(self, data_w_mm=wide * self.data_w_mm, data_h_mm=high * self.data_h_mm)
        least = min(1.0, SMALLEST_HEAD_MM / self.head_mm)
        f, rows = max(least, min(wide, high)), self.spec.meta.get("nrow", 1)
        level = self.spec.meta.get("level")  # as high as the plots beside them: the gaps take the rest
        if level and rows == 1:
            f = high
        elif level:
            between = self.step_y - self.head_mm
            f = min(
                max(least, wide), (high * self.data_h_mm + self.hang_mm - (rows - 1) * between) / (rows * self.head_mm)
            )
        grown = (f - 1.0) * self.side_mm
        out = replace(
            self,
            head_mm=f * self.head_mm,
            side_mm=f * self.side_mm,
            step_x=max(self.step_x + grown, self.spec.meta.get("least_step_mm", 0.0)),  # names must not touch
            step_y=self.step_y + grown,
            inset_mm=f * self.inset_mm,
            over_mm=f * self.over_mm,
            under_mm=f * self.under_mm,
        )
        out.data_w_mm += (self.columns - 1) * (out.step_x - self.step_x) + grown - 2 * (out.inset_mm - self.inset_mm)
        if level and rows > 1:
            out.data_h_mm = high * self.data_h_mm
            out.step_y = (out.data_h_mm + self.hang_mm - out.head_mm) / (rows - 1)
        else:
            out.data_h_mm += rows * grown - (out.over_mm + out.under_mm - self.over_mm - self.under_mm)
        return out

    def draw(self, add_axes: Callable[..., Any], active: Any, *, right: float = 0.0, up: float = 0.0) -> None:
        """Draw into new axes; ``right`` and ``up`` move the name of the panel by points."""
        from ._render._axes import panel_name

        meta, kind = self.spec.meta, self.spec.kind
        axes = self.axes = [add_axes(*box) for box in self.boxes()]
        if kind == "templates":
            out = [self.spec.draw(axes)]
        elif kind == "stack":
            out = [meta["top_draw"](axes[0]), meta["bottom_draw"](axes[1])]
        elif kind == "grid":
            out = [draw(ax) for draw, ax in zip(meta["draw_fns"], axes)]
        else:
            out = [self.spec.draw(axes[0])]
        self.guides = [g for drawn in out for g in getattr(drawn, "guides", None) or ()]
        if title := meta.get("title"):
            if kind == "templates":  # above the names of the maps
                named = any(getattr(t, "_brainplot_part", None) == "name" for ax in axes for t in ax.texts)
                meta["letter_up"] = 1.6 * active.title_size if named else 0.0
                up = max(up, meta["letter_up"])
            panel_name(axes[0], title, size=active.title_size, color=active.ink, right=right, up=up)


SMALLEST_HEAD_MM = 12.0
_PAD_MM = {"single": 35.0, "stack": 28.0, "templates": 20.0}


def measure(spec: PanelSpec, style: Any = None, by: Sequence[float] = (1.0, 1.0)) -> Measured:
    """Draw the panel on a canvas of its own to see what stands around its data box, and what it asks for.

    ``by`` makes the box that many times as wide and high as it is by nature.
    """
    m = _at_natural_size(spec).resized(*by)
    pad, wide = _PAD_MM.get(spec.kind, 25.0), m.data_w_mm + 2 * m.inset_mm
    width, height, left = wide + 2 * pad, m.data_h_mm + 2 * pad, pad + m.inset_mm
    fig = canvas(width, height)
    m.draw(
        lambda x, y, w, h: fig.add_axes([(left + x) / width, (pad + y) / height, w / width, h / height]),
        resolve_style(style),
    )
    fig.canvas.draw()
    m.left_mm, m.right_mm, m.top_mm, m.bottom_mm = deco_mm(list(fig.axes), (pad, pad, wide, m.data_h_mm))
    if spec.kind == "single" and m.axes:
        from ._render._axes import key_height_pt

        leg = m.axes[0].get_legend()
        if leg is not None and key_height_pt(m.axes[0]) > 0:
            n_rows = -(-len(leg.get_texts()) // max(1, int(getattr(leg, "_ncols", 1))))
            if n_rows > 4:
                m.top_mm += 0.25 * (n_rows - 4)
            leg_w = leg.get_window_extent(fig.canvas.get_renderer()).width * 25.4 / float(fig.dpi)
            m.min_w_mm = float(leg_w)
    m.left_mm, m.right_mm = m.left_mm + m.inset_mm, m.right_mm + m.inset_mm
    if spec.kind == "templates" and spec.label_panel:
        m.left_mm = max(m.left_mm, 1.5)  # the letter stands left of the first map
    return m


def _at_natural_size(spec: PanelSpec) -> Measured:
    meta = spec.meta
    if spec.kind in ("single", "stack"):
        width, height = spec.natural_size_mm or _size_of_a_drawing(spec)
        return Measured(spec, float(width), float(height))
    d = float(meta["diameter_mm"])
    if spec.kind == "templates":
        n, step = meta["n_templates"], d + meta["gap_mm"]
        return Measured(spec, (n - 1) * step + d, d, head_mm=d, side_mm=d, columns=n, step_x=step)
    side, over, under = _axes_around(meta["draw_fns"][0] if spec.kind == "grid" else spec.draw, d)
    if spec.kind == "topo_single":
        return Measured(spec, side, side, head_mm=d, side_mm=side)
    # The pitch follows the heads, not their wider axes
    step_x = max(d + 1.5, side + max(0.0, meta["gap_mm"] - (side - d)))
    step_y = d + meta["row_gap_mm"]
    if not meta.get("level"):
        step_y, over, under = max(step_y, side + 2.5), 0.0, 0.0
    inset = 0.5 * (side - d) if meta["flush"] else 0.0
    return Measured(
        spec,
        (meta["ncol"] - 1) * step_x + side - 2 * inset,
        (meta["nrow"] - 1) * step_y + side - over - under - meta.get("hang_mm", 0.0),
        head_mm=d,
        side_mm=side,
        columns=meta["ncol"],
        step_x=step_x,
        step_y=step_y,
        inset_mm=inset,
        over_mm=over,
        under_mm=under,
    )


def _size_of_a_drawing(spec: PanelSpec) -> tuple[float, float]:
    with trial():
        drawn = spec.draw(canvas(100.0, 70.0).add_axes([0.15, 0.2, 0.7, 0.6]))
    return getattr(drawn, "natural_size_mm", None) or (LAYOUT_TOKENS.ts_panel_w_mm, LAYOUT_TOKENS.ts_panel_h_mm)


def _axes_around(draw: Callable[[Any], Any], head_mm: float) -> tuple[float, float, float]:
    """Side of the square axes that show a head of this diameter, and what of them is above and below it."""
    fig = canvas(40.0, 40.0)
    ax = fig.add_axes([0.2, 0.2, 0.6, 0.6])
    with trial():
        draw(ax)
    fig.canvas.draw()
    head, box = measure_head_outline_bbox_px(ax, None), ax.get_window_extent()
    share = 0.83 if head is None else min((head[2] - head[0]) / box.width, (head[3] - head[1]) / box.height, 1.0)
    side = head_mm / max(share, 0.5)
    if head is None:
        return side, 0.0, 0.0
    low, high = 0.2 * fig.bbox.height, 0.8 * fig.bbox.height
    return side, side * (high - head[3]) / (high - low), side * (head[1] - low) / (high - low)
