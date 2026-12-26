"""The page of a multi-panel figure: measure the panels, choose their keys and bars, place everything in millimetres."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import ceil
from typing import Any, NamedTuple

from ._compose import Measured, PanelSpec, measure, panel_spec
from ._design import key_columns
from ._display import Display
from ._guides import (
    ColorGuide,
    Guide,
    LegendGuide,
    canvas,
    draw_bar,
    by_factor,
    draw_key,
    key_handles,
    measure_bar_mm,
    measure_head_outline_bbox_px,
    measure_key_mm,
)
from ._parts import asked_size_mm, shared_colorbar, shared_legend, trial
from ._restyle import apply_look
from ._style import resolve_style
from ._tokens import LAYOUT_TOKENS

_EMPTY = (".", None)
_KEY_GAP_MM = 3.0  # a key stands closer to its panels than these to each other
# Widest gap between maps of one row, in map diameters; templates have some room around the head already
_MAX_SPREAD = {"grid": 0.5, "templates": 0.25}
_NARROWEST = 0.35  # of its natural width, for a panel in a full row
_LOWEST_BAR = 7.0  # mm; room for three numbers
_WIDE = 1.6  # a plot in equal columns is this many times as wide as high, while the page has room
_SMALLEST_GAP = 1.5  # mm between panels that cannot get narrower
_MUCH_ROOM = 0.2  # of the width: a panel alone in its row with more than this left goes to the middle
_PT = 72 / 25.4  # points in a millimetre
_SMALLEST, _LARGEST = 0.4, 8.0  # data boxes with size_mm=, of their natural size


def compose_mosaic(
    layout: str | Sequence[Sequence[Any]],
    panels: Mapping[Any, PanelSpec | Callable[[Any], Any]],
    *,
    panel_gap_mm: float | None = None,
    max_width_mm: float | None = None,
    legend_ncol: int | None = None,
    cbar_titles: Mapping[str, str] | None = None,
    cbar_height_by_group: Mapping[str, float] | None = None,
    extra_guides: Sequence[Guide] = (),
    inset_fn: Callable[[Any, dict[Any, Any]], Any] | None = None,
    label_panels: bool = True,
    outer_labels: str = "",
    legend_inside: bool = False,
    keys: Mapping[str, tuple[LegendGuide, Sequence[Any]]] | None = None,
    justify: Collection[Any] | None = None,
    beside_bar: Mapping[Any, Any] | None = None,
    style: Any = None,
    kind: str = "mosaic",
) -> Display:
    """Panels on a grid, each at its natural size, with the keys and colour bars they share in slots of their own.

    Data boxes in a column share their left edge, those in a row their top edge. The content sets the width; a figure
    wider than ``max_width_mm`` is made smaller by at most a fifth, without its text, and refused beyond that. ``layout``
    also holds the slots ``legend``, ``legend:<name>``, ``cbar`` and ``cbar:<name>``; each different look of the
    conditions gets one key, each colour scale one bar.

    - ``outer_labels`` (``"x"``, ``"y"`` or ``"xy"``) names the axes the panels share: only the lowest panel of a
      column and the leftmost of a row then keep those labels.
    - ``legend_inside``: a key that one panel alone needs goes into a free corner of that panel and its slot is
      dropped; with no corner free it stays in its slot.
    - ``keys`` gives the key of each legend slot and the panels it is for, instead of one per look; as ``legend_inside``.
    - ``justify`` names the panels that may become wider or narrower so that all rows end at the same edges; rows then
      no longer share columns, and a bar ``cbar:<panel>`` belongs to the panel of that name (used by ``bp.compose``).
    """
    page = _Page(layout, panels, style, panel_gap_mm, max_width_mm, outer_labels, label_panels)
    page.choose_bars(extra_guides, justify)
    page.choose_keys(keys, extra_guides, legend_inside)
    page.measure_guides(legend_ncol, cbar_titles or {}, cbar_height_by_group or {})
    page.place(justify, beside_bar or {})
    page.spread_rows_of_maps()
    fig = page.draw_panels()
    if inset_fn is not None:
        inset_fn(fig, page.first_axes)
    if not all(page.draw_key_inside(page.first_axes[k], g) for k, g in page.inside.items()):
        # the trial did not show what is in the way: below the panels then
        return compose_mosaic(**{**_asked(locals()), "keys": {s: (g, ()) for s, (g, _) in page.wanted.items()}})
    page.draw_keys()
    page.draw_bars()
    page.finish()
    return Display(fig, list(fig.axes), kind=kind)


def _asked(values: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if k not in ("page", "fig")}


def _is_key(slot: Any) -> bool:
    return isinstance(slot, str) and (slot == "legend" or slot.startswith("legend:"))


def _is_bar(slot: Any) -> bool:
    return isinstance(slot, str) and (slot == "cbar" or slot.startswith("cbar:"))


def _owner(slot: str) -> str:
    return slot.partition(":")[2]


def _meet(a: slice, b: slice) -> bool:
    return a.start < b.stop and a.stop > b.start


def _bar_guides(guides: Iterable[Any]) -> list[ColorGuide]:
    return [g for g in guides if isinstance(g, ColorGuide)]


def _different(guides: Iterable[Any], what: Callable[[Any], Any]) -> list[Any]:
    """The first guide of each scale or look."""
    first: dict[Any, Any] = {}
    for g in guides:
        first.setdefault(what(g), g)
    return list(first.values())


class _Room(NamedTuple):
    """What a key or a bar takes, in mm."""

    width: float
    height: float
    right: float = 0.0
    top: float = 0.0
    bottom: float = 0.0


@dataclass
class _Track:
    """A row or a column of the grid: what stands before the data boxes, the boxes, and what stands after them."""

    before: float = 0.0
    data: float = 0.0
    after: float = 0.0
    start: float = 0.0  # from the left or the top edge of the figure
    gap: float = 0.0  # to the next one

    @property
    def total(self) -> float:
        return self.before + self.data + self.after

    def hold(self, before: float, data: float, after: float) -> None:
        self.before, self.data, self.after = max(self.before, before), max(self.data, data), max(self.after, after)


class _Page:
    def __init__(
        self,
        layout: Any,
        panels: Mapping[Any, Any],
        style: Any,
        gap_mm: float | None,
        max_width_mm: float | None,
        outer_labels: str,
        letters: bool,
    ) -> None:
        from .mosaic import _extract_spans, _parse_layout

        self.style, self.active = style, resolve_style(style)
        self.margin = float(LAYOUT_TOKENS.outer_margin_mm)
        self.gap = float(LAYOUT_TOKENS.combo_gap_mm if gap_mm is None else gap_mm)
        self.max_w = float(LAYOUT_TOKENS.max_fig_width_mm if max_width_mm is None else max_width_mm)
        self._find_spans = _extract_spans
        self._set_grid(_parse_layout(layout))
        specs = {k: panels[k] for k in self.spans if k in panels and not _is_key(k) and not _is_bar(k)}
        specs = {k: s if isinstance(s, PanelSpec) else panel_spec(s) for k, s in specs.items()}
        self.specs = _outer_labels(specs, self.spans, outer_labels)
        with trial():
            self.measured = {k: measure(spec, style) for k, spec in self.specs.items()}
        self.natural_w = {k: m.data_w_mm for k, m in self.measured.items()}
        self.narrow: dict[tuple[Any, int], Measured] = {}
        self.lettered = [k for k, s in specs.items() if s.label_panel] if letters and len(specs) > 1 else []
        self.bar_x: dict[Any, float] = {}
        self.justified = False

    def _set_grid(self, grid: list[list[Any]]) -> None:
        self.grid, self.spans = grid, self._find_spans(grid)
        self.key_slots = [k for k in self.spans if _is_key(k)]
        self.bar_slots = [k for k in self.spans if _is_bar(k)]

    # ------------------------------------------------------------ keys and bars

    def choose_bars(self, extra: Sequence[Guide], justify: Any) -> None:
        """The scale each bar slot shows: the one it names, else that of the panels in its rows, else by order."""
        self.bar_look = shared_colorbar() if self.bar_slots else {}
        self.bars: dict[Any, ColorGuide] = {}
        if self.bar_look is None:
            return
        if justify is not None:
            self.bars = {slot: _bar_guides(self.measured[_owner(slot)].guides)[0] for slot in self.bar_slots}
            return
        scales = _different(
            _bar_guides([*(g for m in self.measured.values() for g in m.guides), *extra]), lambda g: g.dedup_key
        )
        for i, slot in enumerate(self.bar_slots):
            named = [g for g in scales if _owner(slot) and _owner(slot) in (g.quantity, g.unit)]
            beside = [
                g
                for k, m in self.measured.items()
                if _meet(self.spans[k][0], self.spans[slot][0])
                for g in _bar_guides(m.guides)
            ]
            if guide := [*named, *beside, *scales[i:]][:1]:
                self.bars[slot] = guide[0]

    def choose_keys(
        self, keys: Mapping[str, tuple[LegendGuide, Sequence[Any]]] | None, extra: Any, inside: bool
    ) -> None:
        """The key of each slot, or the panel it goes into."""
        from ._render._axes import KEY_CORNERS

        inside = inside or keys is not None
        if keys is None:
            asked = [(g, k) for k, m in self.measured.items() for g in m.guides] + [(g, None) for g in extra]
            asked = [(g, k) for g, k in asked if isinstance(g, LegendGuide)]
            looks = _different((g for g, _ in asked), lambda g: g.entries)
            held = [[k for g, k in asked if g.entries == look.entries] if inside else [] for look in looks]
            keys = dict(zip(self.key_slots, zip(looks, held)))
        self.wanted = keys
        self.keys = {slot: guide for slot, (guide, _) in keys.items()}
        self.inside: dict[Any, LegendGuide] = {}
        self.key_look = shared_legend(self.active) if self.keys else None
        loc = self.key_look.pop("loc") if self.key_look else None
        alone = {
            held[0]: slot
            for slot, (_, held) in keys.items()
            if len(held) == 1 and held[0] is not None and self.specs[held[0]].kind == "single"
        }
        if loc not in ((None, "above", *KEY_CORNERS) if alone else (None,)):
            raise ValueError(
                f"the key of this figure has its own place; legend_loc={loc!r} has no effect here."
                + f" It can be one of {('above', *KEY_CORNERS)}." * bool(alone)
            )
        if self.key_look is None:
            self.keys = {}
        self.corners = [loc] if loc else KEY_CORNERS
        if self.key_look and loc != "above":
            for k, slot in alone.items():
                if self.draw_key_inside(self.measured[k].axes[0], self.keys[slot]):
                    self.inside[k] = self.keys.pop(slot)
        self.keys = {slot: by_factor(guide) for slot, guide in self.keys.items()}
        if inside:  # rows of slots left without a key are dropped
            self._set_grid(
                [row for row in self.grid if any(k in self.keys or not _is_key(k) and k not in _EMPTY for k in row)]
            )

    def draw_key_inside(self, ax: Any, guide: LegendGuide) -> bool:
        from ._render._axes import house_font, key_inside

        look = {"prop": house_font(self.key_look["size"]), "labelcolor": self.key_look["color"]}
        names = [e[0] for e in guide.entries]
        ncol = self.key_look["ncol"]
        return key_inside(ax, key_handles(guide), names, ncol=ncol, corners=self.corners, **look) is not None

    def measure_guides(self, ncol: int | None, titles: Mapping[str, str], heights: Mapping[str, float]) -> None:
        self.titles, self.heights = titles, heights
        self.rooms: dict[Any, _Room] = {}
        self.key_columns: dict[Any, int] = {}
        for slot, guide in self.keys.items():
            cols = self.spans[slot][1]
            above = max(
                sum(
                    m.data_w_mm
                    for k, m in self.measured.items()
                    if self.spans[k][0].start <= r < self.spans[k][0].stop
                    and cols.start <= self.spans[k][1].start < cols.stop
                )
                for r in range(len(self.grid))
            )
            limit_w = min(above, self.max_w - 2 * self.margin)
            fixed = self.key_look["ncol"] or ncol
            for n in [fixed] if fixed else [c for c in key_columns(range(len(guide.entries))) if c <= 8]:
                width, height = measure_key_mm(guide, style=self.style, ncol=n, size=self.key_look["size"])
                self.rooms[slot], self.key_columns[slot] = _Room(width, height), int(n)
                if width <= limit_w:  # no wider than its panels or max_width_mm
                    break
        self.bar_heights = {slot: self._bar_height(slot, guide) for slot, guide in self.bars.items()}
        for slot, guide in self.bars.items():
            height = self.bar_heights[slot]
            width, *around = measure_bar_mm(guide, bar_height_mm=height, title=titles.get(slot), style=self.style)
            self.rooms[slot] = _Room(width, height, *around)

    def _served(self, slot: Any, guide: ColorGuide) -> list[Any]:
        """The panels beside a bar that are on its scale."""
        return [
            k
            for k, m in self.measured.items()
            if _meet(self.spans[k][0], self.spans[slot][0])
            and any(g.dedup_key == guide.dedup_key for g in _bar_guides(m.guides))
        ]

    def _bar_height(self, slot: Any, guide: ColorGuide) -> float:
        if slot in self.heights:
            return float(self.heights[slot])
        served = [self.measured[k] for k in self._served(slot, guide)]
        if not served:
            return 20.0
        tallest = [m.head_mm or m.data_h_mm for m in served]
        if served[0].data_h_mm > tallest[0] * 1.2:  # several rows of heads
            return served[0].data_h_mm * 0.85
        rows = self.spans[slot][0]
        if len(served) > 1 and rows.stop - rows.start > 1:
            return min(45.0, max(m.data_h_mm for m in served) * 1.2)
        return max(tallest) * 0.9

    # ------------------------------------------------------------ places

    def place(self, flexible: Collection[Any] | None, beside_bar: Mapping[Any, Any]) -> None:
        """Everything at its natural size, or as large as the ``size_mm=`` of the call leaves room for."""

        def lay_out() -> None:
            self.size_grid()
            if flexible is not None:
                self.justify(flexible, beside_bar)

        if (size := asked_size_mm()) is None:
            lay_out()
            self.scale_to_fit()
        else:
            self._fill(size, lay_out)

    def _fill(self, size: tuple[float, float | None], lay_out: Callable[[], None]) -> None:
        """Stretch the data boxes until the page matches *size*; text and gaps stay in points/mm."""
        self.scale, self.max_w = 1.0, float("inf")
        natural, rooms, heights = self.measured, self.rooms, self.bar_heights
        served = {s: self._served(s, g) for s, g in self.bars.items()}
        width_only = size[1] is None

        def extent(by: list[float]) -> tuple[float, float]:
            self.measured = {k: m.resized(*by) for k, m in natural.items()}
            heads = {
                s: min((self.measured[k].head_mm / (natural[k].head_mm or 1.0) for k in served[s]), default=0.0)
                for s in heights
            }
            self.bar_heights = {s: max(h * (heads[s] or by[1]), min(h, _LOWEST_BAR)) for s, h in heights.items()}
            self.rooms = rooms | {s: rooms[s]._replace(height=h) for s, h in self.bar_heights.items()}
            lay_out()
            return self.width, self.height

        by = [1.0, 1.0]
        for fitted in (False, False, True):  # twice: the room for the ticks changes the box again
            least = extent([_SMALLEST, _SMALLEST])
            if width_only:
                if least[0] > size[0]:
                    raise ValueError(
                        f"size_mm={size[0]:g} mm is too narrow: this figure needs at least {ceil(least[0])} mm."
                    )
                low, high = _SMALLEST, _LARGEST
                for _ in range(18):
                    mid = 0.5 * (low + high)
                    low, high = (mid, high) if extent([mid, mid])[0] <= size[0] else (low, mid)
                by = [low, low]
            else:
                if least[0] > size[0] or least[1] > size[1]:
                    wide, high_mm = (ceil(max(pair)) for pair in zip(least, size, strict=True))
                    raise ValueError(
                        f"size_mm=({size[0]:g}, {size[1]:g}) is too small: "
                        f"this figure needs at least size_mm=({wide}, {high_mm})."
                    )
                for side in (0, 1) * 4:  # the maps, always round, tie width and height together
                    low, high = _SMALLEST, _LARGEST
                    for _ in range(16):
                        by[side] = 0.5 * (low + high)
                        fits = extent(by)[side] <= size[side]
                        if side:  # heads as high as the plots beside them need more width too
                            fits = fits and extent([_SMALLEST, by[1]])[0] <= size[0]
                        low, high = (by[side], high) if fits else (low, by[side])
                    by[side] = low
            if not fitted:  # a larger box has other ticks, and these need other room
                with trial():
                    now = {k: measure(spec, self.style, by) for k, spec in self.specs.items()}
                around = ("left_mm", "right_mm", "top_mm", "bottom_mm")
                natural = {k: replace(m, **{a: getattr(now[k], a) for a in around}) for k, m in natural.items()}
        extent(by)
        target_h = self.height if width_only else float(size[1])
        right, down = (0.5 * (size[0] - self.width), 0.5 * (target_h - self.height))
        for tracks, more in ((self.cols, right), (self.rows, down)):
            for track in tracks:
                track.start += more
        self.measured = {
            k: m if m.x0_mm is None else replace(m, x0_mm=m.x0_mm + right) for k, m in self.measured.items()
        }
        self.bar_x = {slot: x + right for slot, x in self.bar_x.items()}
        self.heights = {s: self.bar_heights[s] for s in self.heights if s in self.bar_heights}
        self.width, self.height = size[0], target_h

    def size_grid(self) -> None:
        """Rows as high and columns as wide as what they hold; what spans several stretches the last of them."""
        self.rows = [_Track() for _ in self.grid]
        self.cols = [_Track() for _ in self.grid[0]]
        need = {}
        for k, m in self.measured.items():
            extra_up = float(self.specs[k].meta.get("room_up", 0.0)) / _PT
            letter = (float(LAYOUT_TOKENS.panel_label_extra_mm) if k in self.lettered else 0.0) + extra_up
            need[k] = (m.left_mm, m.data_w_mm, m.right_mm), (m.top_mm + letter, m.data_h_mm, m.bottom_mm)
        for k, (across, down) in need.items():
            self._hold(self.rows, self.spans[k][0], down)
            self._hold(self.cols, self.spans[k][1], across)
        for slot, room in self.rooms.items():
            rows, cols = self.spans[slot]
            self._hold(self.rows, rows, (room.top, room.height, room.bottom))
            if _is_bar(slot):
                self._hold(self.cols, cols, (0.0, room.width, room.right))
            elif cols.stop - cols.start == 1:
                # A key may use the whole column, axis labels included; widen only if it still does not fit
                col = self.cols[cols.start]
                col.after += max(0.0, room.width - col.total)
        for c, col in enumerate(self.cols[:-1]):
            if any(_is_bar(row[c + 1]) for row in self.grid):
                col.gap = float(LAYOUT_TOKENS.cbar_gap_mm)
            else:
                col.gap = _KEY_GAP_MM if self._only_key(c) or self._only_key(c + 1) else self.gap
        for r, row in enumerate(self.rows[:-1]):
            below = [k for k in self.grid[r + 1] if k not in _EMPTY]
            row.gap = _KEY_GAP_MM if below and all(map(_is_key, below)) else self.gap
        for k, (across, down) in need.items():
            for tracks, span, wanted in ((self.rows, self.spans[k][0], down), (self.cols, self.spans[k][1], across)):
                inside = tracks[span]
                if len(inside) > 1:
                    has = sum(t.total for t in inside) + sum(t.gap for t in inside[:-1])
                    inside[-1].data += max(0.0, sum(wanted) - has)
        for tracks in (self.rows, self.cols):
            at = self.margin
            for track in tracks:
                track.start = at
                at += track.total + track.gap
        self.width, self.height = (t[-1].start + t[-1].total + self.margin for t in (self.cols, self.rows))

    @staticmethod
    def _hold(tracks: list[_Track], span: slice, need: tuple[float, float, float]) -> None:
        if span.stop - span.start == 1:
            tracks[span.start].hold(*need)

    def _only_key(self, c: int) -> bool:
        cells = [row[c] for row in self.grid if row[c] != "."]
        return bool(cells) and all(map(_is_key, cells))

    def justify(self, flexible: Collection[Any], beside_bar: Mapping[Any, Any]) -> None:
        self.justified = True
        natural = dict(self.measured)

        def rows() -> None:
            self.width, self.bar_x = _justify_rows(
                self.grid, self.measured, self.rooms, flexible, beside_bar, self.margin, self.gap, self.max_w
            )

        rows()
        wrapped = {}
        for k in (k for k in flexible if k in natural and self.measured[k].data_w_mm < natural[k].data_w_mm - 0.5):
            now, was = self._drawn_as_wide_as(k, round(self.measured[k].data_w_mm)), natural[k]
            sides = {a: getattr(now, a) for a in ("top_mm", "bottom_mm", "left_mm", "right_mm")}
            if any(v > getattr(was, a) + 1.5 for a, v in sides.items()):
                sides = {a: max(getattr(was, a), v) for a, v in sides.items()}
                wrapped[k] = replace(was, **sides, min_w_mm=max(was.min_w_mm, now.min_w_mm))
        if wrapped:
            self.measured = natural | wrapped
            self.size_grid()
            rows()

    def _drawn_as_wide_as(self, k: Any, width: int) -> Measured:
        """Panel ``k`` with a data box of ``width`` mm: narrow panels wrap their text, which then needs other room."""
        if (k, width) not in self.narrow:
            with trial():
                self.narrow[k, width] = measure(self.specs[k], self.style, (width / self.natural_w[k], 1.0))
        return self.narrow[k, width]

    def scale_to_fit(self) -> None:
        self.scale = min(1.0, self.max_w / self.width) if self.width > self.max_w + 1e-6 else 1.0
        if self.scale < float(LAYOUT_TOKENS.min_scale_factor):
            raise ValueError(
                f"Composed figure natural width ({self.width:.1f} mm) exceeds {self.max_w:.0f} mm "
                f"(scale s={self.scale:.2f} < {LAYOUT_TOKENS.min_scale_factor:.2f}). "
                "Wrap panels onto more rows or reduce panel count."
            )

    def _data_span(self, k: Any) -> tuple[float, float]:
        first, last = self.cols[self.spans[k][1].start], self.cols[self.spans[k][1].stop - 1]
        return first.start + first.before, last.start + last.before + last.data

    def spread_rows_of_maps(self) -> None:
        """Set the outer heads of a row of maps flush with the data boxes of the panels in the same columns.

        Beside another row of maps the heads keep half a gap at both ends, so the two rows stay two groups.
        """
        spreads = [k for k, s in self.specs.items() if s.meta.get("spread")]
        plots = [self.spans[k][1] for k, s in self.specs.items() if s.kind in ("single", "stack")]
        for k in spreads:
            m, kind, (rows, cols) = self.measured[k], self.specs[k].kind, self.spans[k]
            n, d = m.columns, m.head_mm
            if n < 2 or not any(c.start >= cols.start and c.stop <= cols.stop for c in plots):
                continue
            x0, x1 = self._data_span(k)
            wide = (x1 - x0 - n * d) / (n - 1)
            beside = [self._data_span(j) for j in spreads if j != k and self.spans[j][0] == rows]
            inset = 0.0
            if any(max(x0 - right, left - x1) < 1.5 * wide for left, right in beside):
                wide = (x1 - x0) / n - d
                inset = 0.5 * wide
            if kind == "templates" and wide > _MAX_SPREAD[kind] * d and not beside:
                self.measured[k] = _in_the_middle(replace(m, x0_mm=x0), x0 + m.data_w_mm, x1)
            elif float(self.specs[k].meta["gap_mm"]) < wide <= _MAX_SPREAD[kind] * d:
                edge = 0.5 * (m.side_mm - d)  # from the axes to the head
                self.measured[k] = replace(m, step_x=d + wide, x0_mm=x0 + inset, inset_mm=edge)

    # ------------------------------------------------------------ drawing

    def _box(self, x: float, y: float, w: float, h: float) -> list[float]:
        """Millimetres from the lower left corner as a part of the figure."""
        return [x / self.width, y / self.height, w / self.width, h / self.height]

    def _lower(self, k: Any) -> float:
        """How far a panel in the middle of its row, with the names above it, is below the top of the row."""
        meta = self.specs[k].meta
        if not meta.get("middle"):
            return 0.0
        free = 0.5 * (self.rows[self.spans[k][0].start].data - self.measured[k].data_h_mm)
        return free + min(free, 0.5 * meta.get("letter_up", 0.0) / _PT / self.scale)

    def _letter_right(self, k: Any) -> float:
        """Points from the axes edge to the panel edge, where letters and names line up."""
        m = self.measured[k]
        return self.scale * (m.inset_mm if m.letter_mm is None else m.letter_mm) * _PT

    def _letter_up(self, k: Any) -> float:
        """Points from the top of the first axes to the letter, above the usual distance.

        Letters and names of a row stand on one line, that of the highest.
        """
        row = self.spans[k][0].start
        beside = [j for j in self.specs if self.spans[j][0].start == row]
        low = {j: self.scale * (self._lower(j) - self.measured[j].over_mm) * _PT for j in beside}
        up = max(self.specs[j].meta.get("letter_up", 0.0) - below for j, below in low.items())
        return max(up, 0.0) + low[k]

    def _left(self, k: Any) -> float:
        m, cols = self.measured[k], self.spans[k][1]
        if m.x0_mm is not None:
            return m.x0_mm
        tracks = self.cols[cols]
        if len(tracks) == 1:
            return tracks[0].start + tracks[0].before
        room = tracks[-1].start + tracks[-1].total - tracks[0].start
        return tracks[0].start + max(m.left_mm, 0.5 * (room - m.data_w_mm))

    def draw_panels(self) -> Any:
        self.fig = canvas(self.scale * self.width, self.scale * self.height, self.active.facecolor)
        self.fig._brainplot_compose_scale = self.scale
        for k, spec in self.specs.items():
            if spec.kind == "single":
                spec.meta["row_up"] = self._letter_up(k)
        for k, m in self.measured.items():
            row = self.rows[self.spans[k][0].start]
            x, y = self._left(k), self.height - row.start - row.before - self._lower(k) - m.data_h_mm
            m.draw(
                lambda bx, by, w, h: self.fig.add_axes(self._box(x + bx, y + by, w, h)),
                self.active,
                right=self._letter_right(k),
                up=self._letter_up(k),
            )
        self.first_axes = {k: m.axes[0] for k, m in self.measured.items()}
        self._mark_named_states()
        return self.fig

    def _mark_named_states(self) -> None:
        """Named template maps are the key of the states in the other panels."""
        maps = [m.axes for k, m in self.measured.items() if self.specs[k].kind == "templates"]
        states = {t.get_text() for axes in maps for ax in axes for t in ax.texts}
        for ax in self.fig.axes if states else ():
            names = [n for n in ax.get_legend_handles_labels()[1] if not n.startswith("_")]
            if set(names) <= states:
                ax._brainplot_inline_legend_labels = tuple(names)

    def _middle(self, slot: Any) -> float:
        """Height of the middle of the rows of a slot."""
        rows = self.rows[self.spans[slot][0]]
        return self.height - 0.5 * (rows[0].start + rows[-1].start + rows[-1].total)

    def draw_keys(self) -> None:
        for slot, guide in self.keys.items():
            cols = self.cols[self.spans[slot][1]]
            x = 0.5 if self.justified else 0.5 * (cols[0].start + cols[-1].start + cols[-1].total) / self.width
            look = {"size": self.key_look["size"], "color": self.key_look["color"]}
            draw_key(self.fig, guide, (x, self._middle(slot) / self.height), ncol=self.key_columns[slot], **look)

    def draw_bars(self) -> None:
        for slot, guide in self.bars.items():
            x = self.bar_x.get(slot, self.cols[self.spans[slot][1].start].start)
            for y, height in self._bar_places(slot, guide):
                cax = self.fig.add_axes(self._box(x, y, float(LAYOUT_TOKENS.cbar_width_mm), height))
                draw_bar(self.fig, cax, guide, self.titles.get(slot), self.active)
                if self.bar_look:
                    apply_look(cax, self.bar_look, "colorbar")

    def _bar_places(self, slot: Any, guide: ColorGuide) -> list[tuple[float, float]]:
        """Lower end and height of each bar: beside the drawn heads (their axes also hold the nose) or images it is for.

        In ``bp.compose`` every row of heads has a bar.
        """
        self.fig.canvas.draw()  # equal-aspect boxes settle only after a draw
        height = self.bar_heights[slot]
        axes = [ax for k in self._served(slot, guide) for ax in self.measured[k].axes]
        heads = [measure_head_outline_bbox_px(ax, None) for ax in axes]
        ends = [(h[1], h[3]) for h in heads if h is not None]
        if self.justified and self.specs[_owner(slot)].kind == "single":
            box = self.first_axes[_owner(slot)].get_window_extent()
            ends = [(box.y0, box.y1)]
        elif not ends:
            ends = [(b.y0, b.y1) for b in (ax.get_window_extent() for ax in axes)]
        if not ends:
            return [(self._middle(slot) - 0.5 * height, height)]
        mm = 25.4 / float(self.fig.dpi) / self.scale
        if self.justified and any(h is not None for h in heads):
            rows: list[tuple[float, float]] = []
            for low, high in sorted(ends):
                if not rows or low >= rows[-1][1]:
                    rows.append((low, high))
            return [(0.5 * mm * (low + high) - 0.5 * height, height) for low, high in rows]
        low, high = min(e[0] for e in ends) * mm, max(e[1] for e in ends) * mm
        return [(0.5 * (low + high) - 0.5 * height, height) if slot in self.heights else (low, high - low)]

    def finish(self) -> None:
        """No titles above the axes, and a letter for each panel."""
        from ._render._axes import house_font, shift_key
        from .mosaic import _index_to_panel_label

        for ax in self.fig.axes:
            is_bar = bool(getattr(ax, "_colorbar", None)) or (ax.get_label() or "") == "<colorbar>"
            if ax.get_title() and not is_bar and not getattr(ax, "_brainplot_keep_title", False):
                ax.set_title("")
        size, upper = self.active.panel_label_size, self.active.panel_label_case == "upper"
        for i, k in enumerate(self.lettered):
            ax, spec = self.first_axes[k], self.specs[k]
            shift_key(ax, right=0.8 * size)
            # Fixed offset from the data box, so letters in one row or column line up whatever the panel size.
            letter = ax.annotate(
                spec.panel_label or _index_to_panel_label(i, upper=upper),
                (0.0, 1.0),
                xycoords="axes fraction",
                xytext=(-4.0 + self._letter_right(k), 4.0 + self._letter_up(k)),
                textcoords="offset points",
                annotation_clip=False,
                ha="left",
                va="bottom",
                color=self.active.ink,
                fontproperties=house_font(size),
                fontweight="bold",
            )
            letter._brainplot_letter = True
        self.fig._brainplot_compose_slots = {k: list(m.axes) for k, m in self.measured.items()}


def _outer_labels(
    specs: Mapping[Any, PanelSpec], spans: Mapping[Any, tuple[slice, slice]], axes: str
) -> dict[Any, PanelSpec]:
    """Drop the x labels of panels with another panel below them, and the y labels of panels with one to their left."""

    def inner(draw, x, y):
        def f(ax):
            out = draw(ax)
            if x:
                ax.set_xlabel("")
                ax.tick_params(labelbottom=False)
            if y:
                ax.set_ylabel("")
                ax.tick_params(labelleft=False)
            return out

        return f

    out = dict(specs)
    single = [k for k, s in specs.items() if s.kind == "single"]
    for k in single:
        rows, cols = spans[k]
        x = "x" in axes and any(spans[j][1] == cols and spans[j][0].start >= rows.stop for j in single)
        y = "y" in axes and any(spans[j][0] == rows and spans[j][1].stop <= cols.start for j in single)
        if x or y:
            out[k] = replace(specs[k], draw=inner(specs[k].draw, x, y))
    return out


def _justify_rows(
    grid: Sequence[Sequence[Any]],
    measured: dict[Any, Measured],
    rooms: Mapping[Any, _Room],
    flexible: Collection[Any],
    beside_bar: Mapping[Any, Any],
    margin: float,
    gap: float,
    max_w: float,
) -> tuple[float, dict[Any, float]]:
    """Give all rows the same left and right edge; the places and widths of the panels go into ``measured``.

    Rows of equally many panels have the same columns, all of one width. Where a panel does not fit into them, each row
    shares out its own room. A panel alone in its row is as wide as one of the others, in the middle.

    Returns the width of the figure and the left edge of each colour bar. A panel in ``beside_bar`` leaves as much room
    as that bar takes in another row.
    """
    rows = [[k for k in row if k in measured or k in rooms and _is_bar(k)] for row in grid]
    rows = [[c for k in row for c in ([k, (beside_bar[k],)] if beside_bar.get(k) in rooms else [k])] for row in rows]
    rooms = {**rooms, **{(bar,): rooms[bar] for bar in beside_bar.values() if bar in rooms}}
    cells = _cells([r for r in rows if r], measured, rooms)
    natural = [sum(c.left + measured[c.k].data_w_mm + c.right + gap for c in row) - gap for row in cells]
    page = _Rows(measured, flexible, margin, gap)
    groups = [[row for row in cells if len(row) == n] for n in sorted({len(row) for row in cells}, reverse=True)]
    natural += [page.columns(rows, page.wished)[0] for rows in groups if len(rows) > 1]
    width = min(max_w, max(2 * margin + max(natural), _widest_key(rooms, margin, max_w)))
    page.room = width - 2 * margin
    for alike in groups:  # a panel alone comes last: it follows the others
        n = len(alike[0])
        if len(alike) > 1 and n > 1 and page.same_columns(alike):
            continue
        for row in alike:
            i = cells.index(row) + 1
            if n > 1 or not page.as_wide_as_others(row[0], cells):
                page.share_out(row, i)
    return width, page.bars


def _aligned_sides(rows: Sequence[Sequence[tuple[float, float, float]]]) -> tuple[dict[Any, float], dict[Any, float]]:
    """The room left and right of every box, equal at the edges of the figure and in rows of equally many cells."""
    out = []
    for side, outermost in ((0, lambda row: 0), (2, lambda row: len(row) - 1)):
        room = {(r, i): cell[side] for r, row in enumerate(rows) for i, cell in enumerate(row)}
        groups: dict[Any, list[tuple[int, int]]] = {}
        for r, i in room:
            groups.setdefault("edge" if i == outermost(rows[r]) else (len(rows[r]), i), []).append((r, i))
        for cells in groups.values():
            room.update(dict.fromkeys(cells, max(room[c] for c in cells)))
        out.append(room)
    return out[0], out[1]


class _Cell(NamedTuple):
    """A panel in its row with the room it needs at both sides; its colour bars follow at these distances."""

    k: Any
    left: float
    right: float
    bars: dict[Any, float]


def _cells(
    rows: Sequence[Sequence[Any]], measured: Mapping[Any, Measured], rooms: Mapping[Any, _Room]
) -> list[list[_Cell]]:
    def sides(k: Any) -> tuple[float, float, float]:
        if k in measured:
            return measured[k].left_mm, measured[k].data_w_mm, measured[k].right_mm
        return 0.0, rooms[k].width, rooms[k].right

    left, right = _aligned_sides([[sides(k) for k in row] for row in rows])
    out: list[list[_Cell]] = []
    for r, row in enumerate(rows):
        out.append([])
        for i, k in enumerate(row):
            if k in measured:
                out[-1].append(_Cell(k, left[r, i], right[r, i], {}))
            elif out[-1]:
                cell = out[-1][-1]
                at = cell.right + float(LAYOUT_TOKENS.cbar_gap_mm) + left[r, i]
                cell.bars[k] = at
                out[-1][-1] = cell._replace(right=at + rooms[k].width + right[r, i])
    return [row for row in out if row]


class _Rows:
    """Places in rows that begin at ``start`` and have ``room`` mm; ``flexible`` panels take any width."""

    def __init__(self, measured: dict[Any, Measured], flexible: Collection[Any], start: float, gap: float) -> None:
        self.measured, self.flexible, self.start, self.gap = measured, flexible, start, gap
        self.room = 0.0
        self.bars: dict[Any, float] = {}

    def put(self, cell: _Cell, m: Measured, x: float, wide: float) -> None:
        """The panel of ``cell`` at ``x`` with a data box of ``wide`` mm, its bars behind it."""
        self.measured[cell.k] = replace(m, x0_mm=x, data_w_mm=wide)
        self.bars |= {k: x + wide + at for k, at in cell.bars.items()}

    def least(self, cell: _Cell) -> float:
        """The smallest width of a data box; a key above it must not be cut off."""
        m = self.measured[cell.k]
        if cell.k not in self.flexible:
            return m.data_w_mm
        after = min(cell.bars.values(), default=cell.right)
        return max(_NARROWEST * m.data_w_mm, m.min_w_mm + 0.5 - after if m.min_w_mm > 0 else 0.0)

    def wished(self, cell: _Cell) -> float:
        """The width of a data box that is not narrowed for the sake of the maps in its column."""
        m = self.measured[cell.k]
        return max(self.least(cell), min(m.data_w_mm, _WIDE * m.data_h_mm))

    def columns(
        self, rows: Sequence[Sequence[_Cell]], width: Callable[[_Cell], float]
    ) -> tuple[float, list[float], list[float]]:
        """The room for columns of one width, that of the widest panel, and what each needs at its left and right."""
        columns = list(zip(*rows))
        left = [max(c.left for c in column) for column in columns]
        found = []
        for inside in ({c.k for row in rows for c in row if self.measured[c.k].spec.kind != "single"}, set()):
            right = [max(0.0 if c.k in inside else c.right for c in column) for column in columns]
            wide = max(width(c) + (c.right if c.k in inside else 0.0) for row in rows for c in row)
            around = sum(left) + sum(right) + (len(columns) - 1) * self.gap
            found.append((around + len(columns) * wide, left, right))
        return min(found, key=lambda f: f[0])

    def same_columns(self, rows: Sequence[Sequence[_Cell]]) -> bool:
        """Columns of one width, if every panel fits; the bar of scalp maps may stand inside their cell."""
        for width in (self.wished, self.least):
            needed, left, right = self.columns(rows, width)
            if needed <= self.room + 0.01:
                break
        else:
            return False
        wide = (self.room - sum(left) - sum(right) - (len(left) - 1) * self.gap) / len(left)
        x = self.start
        for column, before, after in zip(zip(*rows), left, right):
            for c in column:
                self.in_cell(c, x + before, wide, after)
            x += before + wide + after + self.gap
        return True

    def in_cell(self, c: _Cell, x: float, wide: float, after: float) -> None:
        """Flexible panels fill the cell, others stand at its left; scalp maps in the middle, their letter at the left."""
        m = self.measured[c.k]
        if m.spec.kind == "single":
            self.put(c, m, x, wide if c.k in self.flexible else m.data_w_mm)
            return
        own = min(c.right, wide + after - m.data_w_mm)
        _widen_gaps(self.measured, [c.k], wide - m.data_w_mm - own)
        m = replace(self.measured[c.k], x0_mm=x)
        end = x + m.data_w_mm + own
        m = _in_the_middle(m, end, max(end, x + wide))
        self.put(c, m, m.x0_mm, m.data_w_mm)

    def as_wide_as_others(self, cell: _Cell, rows: Sequence[Sequence[_Cell]]) -> bool:
        """A panel alone, with several in another row, as wide as one of these and in the middle, if room is left."""
        others = [self.measured[c.k].data_w_mm for row in rows if len(row) > 1 for c in row if c.k in self.flexible]
        if not others or cell.k not in self.flexible:
            return False
        m = self.measured[cell.k]
        wide = max(m.data_w_mm, *others)
        spare = self.room - cell.left - wide - cell.right
        if spare > _MUCH_ROOM * self.room:
            self.put(cell, m, self.start + cell.left + 0.5 * spare, wide)
        return spare > _MUCH_ROOM * self.room

    def share_out(self, row: Sequence[_Cell], number: int) -> None:
        """A row from edge to edge: flexible panels take what is left, else the gaps, first those between heads."""
        room = self.room - sum(c.left + c.right for c in row) - (len(row) - 1) * self.gap
        wide = {c.k: self.measured[c.k].data_w_mm for c in row}
        stretch = [c for c in row if c.k in self.flexible]
        spare = room - sum(wide.values())
        if stretch:
            wide |= _shared(wide, {c.k: self.least(c) for c in stretch}, spare + sum(wide[c.k] for c in stretch))
            fits = sum(wide.values()) <= room + 0.01
        else:
            fits = -spare <= (len(row) - 1) * max(0.0, self.gap - _SMALLEST_GAP) + 0.5
            _widen_gaps(self.measured, list(wide), spare)
            wide = {k: self.measured[k].data_w_mm for k in wide}
        if not fits:
            raise ValueError(
                f"Row {number} needs {self.room - spare + 2 * self.start:.0f} mm and has "
                f"{self.room + 2 * self.start:.0f}; put its panels on more rows, or give fewer."
            )
        between = (room - sum(wide.values())) / max(1, len(row) - 1)
        x = self.start
        for c in row:
            self.put(c, self.measured[c.k], x + c.left, wide[c.k])
            x += c.left + wide[c.k] + c.right + self.gap + between
        if len(row) == 1 and not stretch:
            (c,), m = row, self.measured[row[0].k]
            if m.spec.kind == "templates" or between > _MUCH_ROOM * (self.room + 2 * self.start):
                edge = self.start + self.room
                m = _in_the_middle(m, edge - between, edge)
                self.put(c, m, m.x0_mm, m.data_w_mm)


def _shared(wide: Mapping[Any, float], least: Mapping[Any, float], room: float) -> dict[Any, float]:
    """``room`` in proportion to the widths ``wide``; a panel that would get less than its ``least`` keeps that."""
    held: dict[Any, float] = {}
    while free := [k for k in least if k not in held]:
        share = (room - sum(held.values())) / sum(wide[k] for k in free)
        if not (small := {k: least[k] for k in free if share * wide[k] < least[k]}):
            return held | {k: share * wide[k] for k in free}
        held |= small
    return held


def _widest_key(rooms: Mapping[Any, _Room], margin: float, max_w: float) -> float:
    """The width the widest key needs, with its margins."""
    widest = max((2 * margin + room.width for slot, room in rooms.items() if _is_key(slot)), default=0.0)
    if widest > max_w + 0.5:
        raise ValueError(
            f"The legend needs {widest:.0f} mm and has {max_w:.0f}; shorten condition names or increase max_width_mm."
        )
    return widest


def _widen_gaps(measured: dict[Any, Measured], maps: Sequence[Any], spare: float) -> None:
    """Share ``spare`` among the gaps between the heads of a row, up to the widest gap allowed."""
    gaps = {k: measured[k].columns - 1 for k in maps if measured[k].columns > 1}
    for k, n in gaps.items():
        m = measured[k]
        most = _MAX_SPREAD["templates" if m.spec.kind == "templates" else "grid"]
        wider = max(0.0, min(spare / sum(gaps.values()), (1 + most) * m.head_mm - m.step_x))
        measured[k] = replace(m, data_w_mm=m.data_w_mm + n * wider, step_x=m.step_x + wider)


def _in_the_middle(m: Measured, end: float, edge: float) -> Measured:
    """A panel that ends at ``end`` in the middle of the room up to ``edge``; the letter of maps stays at the left."""
    aside = 0.5 * (edge - end)
    letter = None if m.spec.kind == "single" else m.inset_mm - aside
    return replace(m, x0_mm=m.x0_mm + aside, letter_mm=letter)
