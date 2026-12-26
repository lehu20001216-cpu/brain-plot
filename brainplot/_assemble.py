"""``bp.compose``: a figure from single figures, written as they are written alone, laid out by the house rules."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any
import re
import warnings

from matplotlib import colormaps
import numpy as np

from ._compose import SMALLEST_HEAD_MM, measure
from ._guides import ColorGuide, LegendGuide, extract_legend_guide, measure_bar_mm, shared_rounded_vlim
from ._page import compose_mosaic
from ._panels import BLOCK_HEAD_MM, HEIGHT_MM, ROW_GAP_MM, TEMPLATE_BOX, Maps, Panel, Templates, Waveform
from ._parts import asked_size_mm, call_scope, trial
from ._style import resolve_style
from ._tokens import LAYOUT_TOKENS

_HEAD, _LARGEST_HEAD = 26.0, HEIGHT_MM  # mm
_WIDEST_GAP = 0.6  # between rows of heads, in heads
_LONGEST_HANG = 9.0  # mm; below longer text of a plot a table of maps ends earlier
_LOWEST_PLOT = 22.0  # mm; beside a single row of smaller heads a plot keeps its height
_PAGE_HEIGHT_MM = 240.0
_INSET_FRAME = {1: (110.0, 58.0), 2: (76.0, 48.0)}  # mm, of waveforms with maps inside, by panels in their row
_ALIKE = 10.0  # panels share a scale unless one holds values this many times larger


def compose(
    *rows: Sequence[Panel],
    style: Any = None,
    max_width_mm: float = 180.0,
    size_mm: tuple[float, float] | None = None,
):
    """Put single figures together, one list per row: ``bp.compose([bp.erp.waveform.panel(...), ...], [...])``.

    Panels in one row are equally high. Maps beside a plot get there with smaller heads and wider gaps between their
    rows; where the heads would be too small, the plot becomes higher. Rows of equally many panels have the same columns,
    all of one width, where every panel fits; other rows reach from the left edge to the right one. A panel alone in its
    row, with several in another, is as wide as one of those and stands in the middle. Letters follow reading order.

    What panels have in common is found and drawn once: scalp maps share one colour scale and one head size, and each row
    of them has one bar; waveforms of the same conditions share the voltage axis; conditions shown by several panels have
    one key below, those of one panel are named inside it. Panels whose values differ more than tenfold keep their own
    scale. A waveform shades only the windows of its own ``mask_window=``.

    Beside a plot up to three maps stand below each other. ``topomap.panel(data, windows=[...])`` with several windows is
    a table: a row per condition, a column per window, in as many rows as the width needs. Waveforms with maps in their
    frame (``inset=``) stay wide: more than two in a row go on in further rows.

    The panels set the size of the figure; ``size_mm=(width, height)`` stretches them to a page of exactly that size.
    """
    if size_mm is not None:
        with call_scope(size_mm=size_mm):
            return compose(*rows, style=style, max_width_mm=max_width_mm)
    if asked := asked_size_mm():
        max_width_mm = min(max_width_mm, asked[0])
    figure = _Figure(_checked(rows), resolve_style(style), style, max_width_mm)
    figure.share_before_drawing()
    figure.try_out()
    figure.share_what_was_drawn()
    out = figure.draw()
    if figure.room_for_heads_differs(out.fig):
        out = figure.draw()
    if notes := [*figure.notes, *_too_high(out.fig, figure.grid)]:
        warnings.warn("bp.compose: " + " ".join(notes), stacklevel=2)
    return out


def _checked(rows: Sequence[Any]) -> list[list[Panel]]:
    given = [[row] if isinstance(row, Panel) else list(row) for row in rows]
    wrong = [p for row in given for p in row if not isinstance(p, Panel)]
    if wrong or not given or not all(given):
        raise TypeError(
            "bp.compose takes one list of panels per row, such as [bp.erp.waveform.panel(...)]"
            + (f"; got {type(wrong[0]).__name__}." if wrong else ".")
        )
    return given


class _Figure:
    """The panels by place (``"row.column"``) and what each takes over from the others."""

    def __init__(self, given: list[list[Panel]], active: Any, style: Any, max_width_mm: float) -> None:
        self.active, self.style, self.max_width_mm = active, style, max_width_mm
        rows: list[list[Panel]] = []
        for row in given:
            alone = len(row) == 1 and isinstance(row[0], Maps)
            if alone:
                rows += [[p] for p in row[0].broken_into_rows(max_width_mm)]
            elif len(row) > 2 and all(isinstance(p, Waveform) and p.inset for p in row):
                n = 1 if len(row) % 2 else 2  # rows of equal length
                rows += [row[i : i + n] for i in range(0, len(row), n)]
            else:
                rows.append(row)
        self.grid = [[f"{r}.{i}" for i in range(len(row))] for r, row in enumerate(rows)]
        self.panels = {k: p for keys, row in zip(self.grid, rows) for k, p in zip(keys, row)}
        self.maps = {k: p for k, p in self.panels.items() if isinstance(p, Maps)}
        self.templates = {k: p for k, p in self.panels.items() if isinstance(p, Templates)}
        self.found: dict[str, dict[str, Any]] = {k: {} for k in self.panels}  # arguments that follow from the others
        self.sizes = {k: (p.width_mm, HEIGHT_MM) for k, p in self.panels.items()}
        self.sizes |= {k: (0.0, TEMPLATE_BOX * BLOCK_HEAD_MM) for k in self.templates}
        self.gaps: dict[str, float] = {}  # between the rows of heads beside a plot
        self.hangs: dict[str, float] = {}  # from the x axis of that plot down to the lowest heads
        self.inside = {k: p.inset for k, p in self.panels.items() if isinstance(p, Waveform) and p.inset}
        self.insets = {k: {"bar": False, "key": False, "largest": _HEAD} for k in self.panels}
        for keys in self.grid:
            if self.inside.keys() & set(keys):  # a plot beside one with maps inside is as high
                width, height = _INSET_FRAME[min(len(keys), 2)]
                self.sizes |= {k: (width if k in self.inside else self.panels[k].width_mm, height) for k in keys}
        self.notes: list[str] = []
        self.keys: list[tuple[LegendGuide, list[str]]] = []
        # maps with plots in their row; rows of maps alone may be larger
        self.flanked = {k for keys in self.grid if not self._only_maps(keys) for k in keys if k in self.maps}

    def _only_maps(self, keys: Iterable[str]) -> bool:
        return set(keys) <= set(self.maps)

    def _place(self, k: str) -> str:
        row, column = k.split(".")
        return f"row {int(row) + 1}, panel {int(column) + 1}"

    def map_rows(self, k: str) -> int:
        return self.maps[k].rows(beside_plots=k in self.flanked)

    def spec(self, k: str, head: float = _HEAD) -> Any:
        maps = {}
        if k in self.maps:
            maps = {"rows": self.map_rows(k), "flush": k not in self.flanked or self.map_rows(k) == 1}
            maps |= {"level_gap_mm": self.gaps.get(k), "hang_mm": self.hangs.get(k, 0.0)}
        if isinstance(self.panels[k], Waveform):
            maps = {"inset": self.insets[k]}
        return self.panels[k].spec(self.found[k], size=self.sizes[k], head=head, style=self.style, **maps)

    # ------------------------------------------------------------ what panels have in common

    def share_before_drawing(self) -> None:
        """The colour scale of the maps and the colours of the states."""
        if self.templates:  # the named maps are the key of the states; without states in colour their names stay black
            for k, p in self.panels.items():
                if p.names_states:
                    self.found[k]["legend"] = False
            if not any(p.shows_states for p in self.panels.values()):
                for k, p in self.templates.items():
                    self.found[k]["colors"] = [self.active.ink] * len(p.names)
        all_maps = self.maps | self.inside
        for k in self.inside:
            if "vlim" in self.inside[k].options:
                self.insets[k]["vlim"] = self.inside[k].options["vlim"]
                self.insets[k]["bar"] = True
        every = {k: p for k, p in all_maps.items() if "vlim" not in p.options}
        for same in self._alike({k: p.largest for k, p in every.items()}, lambda k: every[k].unit):
            vlim = shared_rounded_vlim(
                [m for k in same for m in every[k].maps], every[same[0]].info, least=every[same[0]].least
            )
            for k in same:
                (self.insets if k in self.inside else self.found)[k]["vlim"] = vlim
                self.insets[k]["bar"] = k in self.inside

    def try_out(self) -> None:
        """Draw every panel once, to see its shape, its scales and the conditions it names."""
        with trial():
            self.measured = {k: measure(self.spec(k), self.style) for k in self.panels}
            self.axes = {k: m.axes[0] for k, m in self.measured.items() if m.spec.kind == "single"}
            fixed = {k for k, ax in self.axes.items() if ax.get_aspect() != "auto"}
            for k in fixed:  # the box is as large as what it shows
                if self.panels[k].size is None:
                    box = self.axes[k].get_window_extent()
                    self.sizes[k] = tuple(25.4 * v / self.axes[k].figure.dpi for v in (box.width, box.height))
                    self.measured[k] = measure(self.spec(k), self.style)
        for k in self.inside:  # as large as each frame allows, then all as the smallest
            self.insets[k]["largest"] = min(self.axes[j]._brainplot_head for j in self.inside)
        self.flexible = {k for k in self.axes if k not in fixed and self.panels[k].size is None}
        self.colours = {k: g for k, m in self.measured.items() for g in m.guides if isinstance(g, ColorGuide)}

    def share_what_was_drawn(self) -> None:
        """The voltage axes and keys of panels with the same conditions, and the power scale of spectrograms."""
        named = {}
        for k, ax in self.axes.items():
            guide = extract_legend_guide(ax)
            by_maps = guide and any({e[0] for e in guide.entries} <= set(p.names) for p in self.templates.values())
            if guide and not by_maps and (len(guide.entries) > 1 or ax.get_legend() is not None):
                named[k] = guide
        self._share_limits(
            "ylim",
            {k: self.axes[k].get_ylim() for k in named},
            lambda k: (
                _look_of(named[k]),
                self.axes[k].get_ylabel(),
                self.axes[k].get_ylim()[0] > self.axes[k].get_ylim()[1],
            ),
        )
        norms = {k: (g.norm.vmin, g.norm.vmax) for k, g in self.colours.items()}
        self._share_limits("vlim", norms, lambda k: self.colours[k].unit)
        self._share_keys({k: g for k, g in named.items() if self.panels[k].options.get("legend") is not False})

    def _share_limits(self, name: str, limits: dict[str, Any], group: Callable[[str], Hashable]) -> None:
        mine = {
            k: sorted(v)
            for k, v in limits.items()
            if self.panels[k].shares == name and name not in self.panels[k].options
        }
        for same in self._alike({k: max(map(abs, v)) for k, v in mine.items()}, group):
            if len(same) > 1:
                for k in same:
                    self.found[k][name] = (min(mine[j][0] for j in same), max(mine[j][1] for j in same))

    def _alike(self, sizes: Mapping[str, float], group: Callable[[str], Hashable]) -> list[list[str]]:
        """The panels of each group, apart where the values of one are far larger than those of another."""
        groups: dict[Hashable, list[str]] = {}
        for k in sizes:
            groups.setdefault(group(k), []).append(k)
        out = []
        for same in groups.values():
            while same:
                largest = max(same, key=sizes.__getitem__)
                near = [k for k in same if sizes[k] * _ALIKE >= sizes[largest]]
                out.append(near)
                same = [k for k in same if k not in near]
                if same:
                    self.notes.append(
                        f"The values in {self._place(same[0])} are {sizes[largest] / (sizes[same[0]] or 1):.2g} "
                        f"times smaller than those in {self._place(largest)}, so the two do not share a scale. "
                        "Check the units if you expected the same."
                    )
        return out

    def room_for_heads_differs(self, fig: Any) -> bool:
        """Panels on one voltage axis that made different room for their maps: all of them then take the widest axis."""
        groups: dict[Any, list[str]] = {}
        for k in self.inside:
            if "ylim" in self.found[k]:
                groups.setdefault(self.found[k]["ylim"], []).append(k)
        differs = False
        for same in groups.values():
            drawn = [fig._brainplot_compose_slots[k][0].get_ylim() for k in same]
            widest = (min(v[0] for v in drawn), max(v[1] for v in drawn))
            differs |= not np.allclose(drawn, widest)
            for k in same:
                self.found[k]["ylim"] = widest
        return differs

    def _share_keys(self, named: dict[str, LegendGuide]) -> None:
        """One key for the panels that show the same names in the same look; a panel alone keeps its own."""
        groups: list[tuple[LegendGuide, list[str]]] = []
        for k, guide in named.items():
            ax, names = self.axes[k], {e[0] for e in guide.entries}
            own = ax.get_legend() is not None
            if names <= set(getattr(ax, "_brainplot_inline_legend_labels", ())) and not own:
                continue  # named beside their curves
            if own and any(o.startswith("legend") for o in self.panels[k].options):
                continue
            for i, (shown, members) in enumerate(groups):
                alike = _look_of(guide) <= _look_of(shown) or _look_of(shown) <= _look_of(guide)
                if alike and all(_same_lines(guide, named[m]) for m in members):
                    # lines tell more than the squares of bars
                    fuller = max(shown, guide, key=lambda g: (len(g.entries), sum(e[2] != "None" for e in g.entries)))
                    groups[i] = (fuller, [*members, k])
                    break
            else:
                groups.append((guide, [k]))
        for guide, members in groups:
            own = [k for k in members if self.axes[k].get_legend() is not None]
            if len(members) == 1 and own:
                continue
            for k in own:
                self.found[k]["legend"] = False
            self.keys.append((guide, members))
        if len(self.keys) > 1:  # with maps in the frame a corner is seldom free: conditions of one panel go below it
            for key in [key for key in self.keys if len(key[1]) == 1 and key[1][0] in self.inside]:
                self.insets[key[1][0]]["key"] = True
                self.keys.remove(key)

    # ------------------------------------------------------------ the page

    def _level(self) -> float:
        """The size of all heads, as large as every row allows; plots beside maps become as high as these."""
        if not self.flanked:
            return self._fitting_head(self._head_of_rows_alone())
        mixed = [keys for keys in self.grid if self.flanked & set(keys)]
        largest = [_LARGEST_HEAD]
        for keys in mixed:
            tables = [k for k in keys if k in self.maps and self.maps[k].is_table and self.map_rows(k) > 1]
            self.hangs |= dict.fromkeys(tables, self._text_below(keys))
            largest += [(self._ideal(keys) + hang - (n - 1) * gap) / n for n, gap, hang in self._blocks(keys)]
        heads = [self._fitting_head(min(largest), equal_cells=equal) for equal in (False, True)]

        def off(head: float) -> float:
            """How far the rows are from their ideal height, where maps and plots can be equally high at all."""
            return sum(abs((self._height(keys, head) or 0.0) - self._ideal(keys)) for keys in mixed)

        head = min(heads, key=off)
        highest = max((self._height(keys, head) or 0.0 for keys in mixed if not self._fixed(keys)), default=0.0)
        for keys in mixed:  # equally high where the maps allow it
            height = self._height(keys, head, highest) or self._ideal(keys)  # else the maps stand in the middle
            for k, (n, gap, hang) in zip([k for k in keys if k in self.maps], self._blocks(keys)):
                self.gaps[k] = min(max(gap, (height + hang - n * head) / max(1, n - 1)), max(gap, _WIDEST_GAP * head))
            for k in set(keys) & set(self.axes):
                w, h = self.sizes[k]
                self.sizes[k] = (w if k in self.flexible else w * height / h, height)
        return head

    def _ideal(self, keys: Iterable[str]) -> float:
        """The height of a row for its plots alone."""
        return max((self.panels[k].size or self.sizes[k])[1] for k in keys if k not in self.maps)

    def _blocks(self, keys: Iterable[str]) -> list[tuple[int, float, float]]:
        """Rows of heads, least gap between them and hang of every panel of maps."""
        return [(self.map_rows(k), ROW_GAP_MM, self.hangs.get(k, 0.0)) for k in keys if k in self.maps]

    def _text_below(self, keys: Sequence[str]) -> float:
        """From the x axis of the plots in a row down to the end of its tick labels.

        A key below the figure stands under one straight edge: the row above it ends with the name of the axis.
        """
        above_key = keys == self.grid[-1] and any(len(members) > 1 for _, members in self.keys)
        ends = [0.0]
        for k in set(keys) & set(self.axes):
            ax = self.axes[k]
            texts = [*ax.get_xticklabels(), *([ax.xaxis.label] if above_key else [])]
            low = [t.get_window_extent().y0 for t in texts if t.get_visible() and t.get_text()]
            ends += [25.4 * (ax.bbox.y0 - y) / ax.figure.dpi for y in low if ax.axison]
        return min(max(ends), _LONGEST_HANG)

    def _fixed(self, keys: Iterable[str]) -> bool:
        return any(k in self.inside or self.panels[k].size for k in keys)

    def _height(self, keys: Iterable[str], head: float, wish: float = 0.0) -> float | None:
        """The height of a row with maps of this size and plots, as near to its ideal, or a higher wish, as they allow."""
        blocks = self._blocks(keys)
        least = max(n * head + (n - 1) * gap - hang for n, gap, hang in blocks)
        most = min(n * head + (n - 1) * max(gap, _WIDEST_GAP * head) - hang for n, gap, hang in blocks)
        fixed = self._fixed(keys)
        height = min(max(self._ideal(keys), least, 0.0 if fixed else wish), max(most, least))
        return height if height >= (self._ideal(keys) if fixed else _LOWEST_PLOT) - 0.01 else None

    def _head_of_rows_alone(self) -> float:
        """Heads in rows of their own: the waveforms lead, but the maps reach from edge to edge of them."""
        if max((self.map_rows(k) for k in self.maps), default=1) == 1 and self._only_maps(self.panels):
            return _HEAD
        most = max((self._heads(keys) for keys in self.grid if self._only_maps(keys)), default=0)
        plots = [(sum(self.measured[k].data_w_mm for k in r), len(r)) for r in self.grid if not self._only_maps(r)]
        if not most or not plots:
            return BLOCK_HEAD_MM
        if most == 1:  # one map alone fills its place
            return _HEAD
        width, beside = max(plots)
        fill = width / (1.5 * most - 0.5)  # with the widest gaps a row then ends below the edge of the plots
        return fill if BLOCK_HEAD_MM < fill < (_HEAD if beside > 1 else 1.2 * BLOCK_HEAD_MM) else BLOCK_HEAD_MM

    def _heads(self, keys: Iterable[str]) -> float:
        """Heads side by side in a row."""
        maps = sum(-(-len(self.maps[k].maps) // self.map_rows(k)) for k in keys if k in self.maps)
        return maps + sum(TEMPLATE_BOX * len(self.templates[k].names) for k in keys if k in self.templates)

    def _fitting_head(self, largest: float, *, equal_cells: bool = False) -> float:
        """At most ``largest``, so that the fullest row holds its other panels at three quarters of their width.

        With ``equal_cells`` a block of maps is no wider than the plots beside it, which then get narrower.
        """
        gap = LAYOUT_TOKENS.combo_gap_mm
        bars = [measure_bar_mm(g, bar_height_mm=0.6 * largest, style=self.style) for g in self.colours.values()]
        bar = max((LAYOUT_TOKENS.cbar_gap_mm + w + right for w, right, *_ in bars), default=0.0)
        scale = self._colour_scale
        any_end_bar = any(scale(keys[-1]) is not None for keys in self.grid)
        left = max(self.measured[keys[0]].left_mm for keys in self.grid)
        right = max(self.measured[keys[-1]].right_mm for keys in self.grid)
        room = [largest]
        for keys in self.grid:
            if not (n := self._heads(keys)):
                continue
            columns = list(zip(*([self.measured[k] for k in row] for row in self.grid if len(row) == len(keys))))
            beside = sum(max(m.right_mm for m in a) + max(m.left_mm for m in b) for a, b in zip(columns, columns[1:]))
            n_bars = sum(scale(k) not in (None, scale(after)) for k, after in zip(keys, [*keys[1:], None]))
            n_bars = max(1, n_bars + (any_end_bar and scale(keys[-1]) is None))
            around = 2 * LAYOUT_TOKENS.outer_margin_mm + left + beside + right + n_bars * bar
            free = self.max_width_mm - around - (len(keys) + n_bars - 2) * gap
            if equal_cells:
                most = max((-(-len(self.maps[k].maps) // self.map_rows(k)) for k in keys if k in self.maps), default=1)
                room.append((free / len(keys) - (most - 1) * ROW_GAP_MM) / most)
            else:
                boxes = (self.measured[k].data_w_mm * (0.75 if k in self.flexible else 1.0) for k in keys)
                room.append(_HEAD + (free - sum(boxes)) / n)
        return max(SMALLEST_HEAD_MM, min(room))

    def _name_axes_once(self, specs: dict[str, Any]) -> None:
        """A name stands once below a stack of panels, and once beside neighbours on one axis."""

        def scale_y(k: str) -> Any:
            return self.panels[k].figure, self.axes[k].get_ylabel(), self.found[k].get("ylim", self.axes[k].get_ylim())

        for r, keys in enumerate(self.grid):
            under = self.grid[r + 1] if r + 1 < len(self.grid) else []
            under = under if len(under) == len(keys) else [None] * len(keys)
            for k, below, before in zip(keys, under, [None, *keys]):
                if k not in self.axes:
                    continue
                if below in self.axes and self.axes[k].get_xlabel() == self.axes[below].get_xlabel():
                    specs[k] = replace(specs[k], draw=_without_name(specs[k].draw, "x"))
                if before in self.axes and scale_y(k) == scale_y(before):
                    specs[k] = replace(specs[k], draw=_without_name(specs[k].draw, "y"))

    def _colour_scale(self, k: str | None) -> Any:
        if k not in self.colours:
            return None
        guide, mine = self.colours[k], {**self.found[k], **self.panels[k].options}
        limits = tuple(mine.get("vlim") or (guide.norm.vmin, guide.norm.vmax))
        return guide.unit, guide.label, guide.quantity or guide.unit, _colours_of(guide.cmap), limits

    def _maps_caption(self, k: str, colour_scale: Any) -> str:
        from ._caption import _join_names, extract_mne_meta, format_time_windows
        from ._house import format_tick_value

        panel = self.panels[k]
        names = [n for n in panel.names if n]
        spans = panel.spans
        noun = "Scalp topographies" if len(panel.maps) > 1 else "Scalp topography"
        parts = [noun]
        if names:
            parts.append(f"for {_join_names(names)}")
        if spans:
            win_txt = format_time_windows(spans)
            if win_txt:
                parts.append(f"averaged over {win_txt}")
        elif panel.title:
            parts.append(f"for {panel.title}")
        sentences = [" ".join(parts) + "."]
        if colour_scale is not None:
            unit, *_, vlim = colour_scale
            lo, hi = format_tick_value(vlim[0]), format_tick_value(vlim[1])
            shared = ", the same for all maps" if len(panel.maps) > 1 else ""
            sentences.append(f"Colour scale: {lo} to {hi}{' ' + unit if unit else ''}{shared}.")
        if panel.options.get("mask") is not None:
            sentences.append("Marked electrodes: significant by the author's test.")
        sentences.extend(extract_mne_meta(panel.args[0], info=panel.info))
        return " ".join(sentences)

    def _assemble_caption(self, panel_caps: Mapping[str, str], placed: Mapping[str, Sequence[Any]]) -> str:
        from ._caption import format_time_windows

        _SHARED_PREFIXES = (
            "Baseline:",
            "Band-pass filter:",
            "High-pass filter:",
            "Low-pass filter:",
            "Average reference.",
            "Every person counts once",
            "n = ",
        )
        order = list(dict.fromkeys(k for row in self.grid for k in row if k in self.panels))
        panel_parts: list[str] = []
        shared_meta: list[str] = []

        for k in order:
            raw = panel_caps.get(k, "")
            panel = self.panels[k]
            inset = getattr(panel, "inset", None)
            if inset is not None and inset.spans:
                win_txt = format_time_windows(inset.spans)
                if win_txt:
                    raw = f"{raw} Inset scalp topographies averaged over {win_txt}.".strip()
            if not raw:
                continue
            sents = [s.strip() for s in re.findall(r".+?[.](?= |$)", raw) if s.strip()]
            local: list[str] = []
            for s in sents:
                if s.startswith(_SHARED_PREFIXES):
                    if s not in shared_meta:
                        shared_meta.append(s)
                else:
                    local.append(s)
            if not local:
                continue
            axes = placed.get(k, ())
            letter_obj = next((t for a in axes for t in a.texts if hasattr(t, "_brainplot_letter")), None)
            letter = letter_obj.get_text().strip() if letter_obj is not None else ""
            body = " ".join(local)
            panel_parts.append(f"({letter}) {body}" if letter else body)

        about = list(dict.fromkeys(p.about for p in self.panels.values() if p.about))
        if about:
            # Drop duplicate n = sentences from shared_meta when panel.about carries the table counts.
            shared_meta = [s for s in shared_meta if not s.startswith("n = ")]
        combined = [*panel_parts, *shared_meta, *about]
        return " ".join(dict.fromkeys(s for s in combined if s))

    def draw(self) -> Any:
        head = self._level()
        specs = {k: self.spec(k, head) for k in self.panels}
        self._name_axes_once(specs)
        # Neighbours on one colour scale have one bar, after the last of them
        scale = self._colour_scale
        bars = {
            k for keys in self.grid for k, after in zip(keys, [*keys[1:], None]) if scale(k) not in (None, scale(after))
        }
        ends = [keys[-1] for keys in self.grid]
        outer = next((f"cbar:{k}" for k in ends if k in bars), None)  # those at the right end stand outside all rows
        layout = [[c for k in keys for c in ([k, f"cbar:{k}"] if k in bars else [k])] for keys in self.grid]
        cells = max(map(len, layout))
        layout = [[*row, *["."] * (cells - len(row))] for row in layout]
        keys = {f"legend:{i}": key for i, key in enumerate(self.keys)}

        def bar_height(k: str) -> float:
            """Shorter than the heads of a row; every row of maps has its own bar."""
            return 0.6 * head if k in self.maps else 0.7 * specs[k].natural_size_mm[1]

        panel_caps: dict[str, str] = {}
        for k, spec in list(specs.items()):
            if spec.kind != "grid":
                orig = spec.draw

                def _wrap_draw(ax: Any, _orig: Any = orig, _k: str = k) -> Any:
                    res = _orig(ax)
                    if hasattr(res, "caption") and res.caption():
                        panel_caps[_k] = str(res.caption())
                    return res

                specs[k] = replace(spec, draw=_wrap_draw)
            elif k in self.maps:
                panel_caps[k] = self._maps_caption(k, scale(k))

        out = compose_mosaic(
            [*layout, *([slot] * cells for slot in keys)],
            specs,
            style=self.active,
            max_width_mm=self.max_width_mm,
            cbar_height_by_group={f"cbar:{k}": bar_height(k) for k in self.panels if k in bars},
            justify=self.flexible,
            keys=keys,
            beside_bar={k: outer for k in ends if outer and k not in bars},
        )
        placed = out.fig._brainplot_compose_slots
        combined_cap = self._assemble_caption(panel_caps, placed)
        if combined_cap:
            out.caption(combined_cap)
        first = [placed[row[0]][0] for row in self.grid if row[0] in self.axes]
        left = min((ax.get_position().x0 for ax in first), default=0)
        _level_names(out.fig, [ax for ax in first if ax.get_position().x0 - left < 0.01], "y")  # not one in the middle
        for row in self.grid:
            _level_names(out.fig, [placed[k][0] for k in row if k in self.axes], "x")
        return out


def _look_of(guide: LegendGuide) -> frozenset[tuple[str, str]]:
    """The names of a key with their colours; line width and marker may differ between figures."""
    return frozenset(e[:2] for e in guide.entries)


def _colours_of(cmap: Any) -> tuple[Any, ...]:
    """What tells two colour maps apart, but not a smooth one from the same one cut into steps.

    shortcut: name and ends; maps of one name that differ only in the middle pass for one, compare them there if met.
    """
    cmap = colormaps[cmap] if isinstance(cmap, str) else cmap
    return re.sub("_[0-9]+$", "", cmap.name), cmap(0.0), cmap(1.0)


def _same_lines(a: LegendGuide, b: LegendGuide) -> bool:
    """Whether no name has one line style here and another there; bars and dots have none."""
    styles = {e[0]: e[2] for e in a.entries}
    return all("None" in (styles.get(e[0], e[2]), e[2]) or styles.get(e[0], e[2]) == e[2] for e in b.entries)


def _without_name(draw: Any, axis: str):
    def f(ax):
        out = draw(ax)
        ax.set(**{f"{axis}label": ""})
        return out

    return f


def _level_names(fig: Any, axes: Sequence[Any], axis: str) -> None:
    """Put the names of the ``axis`` ("x" or "y") of ``axes`` on one line, that of the one farthest out."""
    names = [a for a in (getattr(ax, f"{axis}axis") for ax in axes) if a.label.get_text()]
    at = [getattr(a.label.get_window_extent(fig.canvas.get_renderer()), "x0" if axis == "y" else "y0") for a in names]
    for a, v in zip(names, at):
        a.labelpad += (v - min(at)) * 72 / fig.dpi


def _too_high(fig: Any, grid: list[list[str]]) -> list[str]:
    height = 25.4 * fig.get_figheight()
    if height <= _PAGE_HEIGHT_MM:
        return []
    slots = fig._brainplot_compose_slots
    lowest = [(1 - min(ax.get_position().y0 for k in keys for ax in slots[k])) * height for keys in grid]
    fit = max(1, int(np.searchsorted(lowest, _PAGE_HEIGHT_MM - 10)))  # the names of the last axis need 10 mm
    how = f"Two figures fit: rows 1 to {fit}, and the others." if fit < len(grid) else "Give its panels size=."
    return [f"The figure is {height:.0f} mm high, a page holds {_PAGE_HEIGHT_MM:.0f}. {how}"]
