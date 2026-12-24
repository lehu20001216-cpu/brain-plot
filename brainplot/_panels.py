"""Panels of ``bp.compose``: a single figure that is not drawn yet, and what it says about its place in a figure."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
import math
from typing import Any, ClassVar

import numpy as np

from ._design import factors_of, shown
from ._inputs import averaged, check_channels
from ._people import for_figure, holds_evokeds
from ._style import resolve_style

HEIGHT_MM = 34.0  # of every data box
ROW_GAP_MM = 5.0
BLOCK_HEAD_MM = (HEIGHT_MM - ROW_GAP_MM) / 2  # two rows of maps are as high as the waveform beside them
TEMPLATE_BOX = 1.2  # side of the axes of a microstate template, in heads: the ears are inside
TABLE_COLUMN_MM = 18.0  # least width of a column of maps, with its name


@dataclass(frozen=True)
class Panel:
    """A figure not drawn yet: ``bp.erp.waveform.panel(data, picks="Pz")``."""

    figure: str
    draw: Any
    args: tuple[Any, ...]
    options: dict[str, Any]
    title: str | None = None
    size: tuple[float, float] | None = None
    continues: bool = False  # goes on from the panel above it, so it has no letter
    about: str = ""  # who is in it, for the caption

    width_mm: ClassVar[float] = 50.0
    shares: ClassVar[str | None] = None  # "ylim" with panels of the same conditions, "vlim" with those of the same unit
    shades_windows: ClassVar[bool] = False
    names_states: ClassVar[bool] = False  # has a key of the microstates, which template maps make needless

    @property
    def spans(self) -> list[tuple[Any, ...]]:
        """Time windows whose maps the panel shows."""
        return []

    @property
    def shows_states(self) -> bool:
        """Draws microstates in their colours."""
        return "labels" in self.options

    def spec(self, found: Mapping[str, Any], *, size: tuple[float, float], **_: Any) -> Any:
        """The panel for ``compose_mosaic``; ``found`` are the arguments that follow from the other panels."""
        from ._compose import panel_spec

        draw = partial(self.draw, *self.args, **{**found, **self.options})
        return panel_spec(draw, self.size or size, title=self.title)


@dataclass(frozen=True)
class Waveform(Panel):
    inset: Maps | None = None  # scalp maps in the empty part of the frame

    width_mm, shares, shades_windows = 62.0, "ylim", True

    def spec(self, found: Mapping[str, Any], *, inset: Mapping[str, Any], **look: Any) -> Any:
        """``inset`` has the scale of the maps, the largest head, and whether bar and key are drawn here."""
        spec = super().spec(found, **look)
        if self.inset is None:
            return spec
        from ._inset import with_key_below, with_maps_inside

        maps, n = self.inset, len(self.inset.spans)
        draw = with_maps_inside(
            spec.draw,
            [maps.maps[i::n] for i in range(n)],
            ["  ".join(name) for name in maps.span_names()],
            maps.names,
            inset["bar"],
            inset["largest"],
            info=maps.info,
            unit=maps.unit,
            vlim=inset["vlim"],
        )
        return replace(spec, draw=with_key_below(draw) if inset["key"] else draw)


class Spectrogram(Panel):
    width_mm, shares = 46.0, "vlim"


class Points(Panel):
    width_mm = 40.0


class States(Panel):
    shows_states = True


class Shares(States):
    names_states = True


@dataclass(frozen=True)
class Maps(Panel):
    """Scalp maps of one or several time windows, a map per condition."""

    extra: dict[str, Any] = field(default_factory=dict)  # windows=, difference=

    @cached_property
    def spans(self) -> list[tuple[Any, ...]]:
        window = self.extra.get("windows")
        if window is None:
            t = self.extra.get("times")
            if t is not None and np.isscalar(t):
                tf = float(t)
                return [(tf, tf)]
            return []
        return [tuple(window)] if np.isscalar(window[0]) else [tuple(w) for w in window]

    @cached_property
    def _read(self) -> tuple[list[np.ndarray], Any, list[str]]:
        data, spans, info = self.args[0], self.spans, self.options.get("info")
        data = dict(data) if isinstance(data, Mapping) else {"": data}
        if len(spans) > 1 and self.options.get("mask") is not None:
            raise ValueError("mask= marks electrodes of one window; give the panel one windows=(start, end).")
        if all(hasattr(v, "times") for v in data.values()):
            if not spans:
                raise ValueError("a topomap panel of Evoked data needs windows=(start, end) or times= in seconds.")
            info = next(iter(data.values())).info
            for name, ev in data.items():
                maps_ev = []
                for w in spans:
                    samples = (ev.times >= w[0] - 1e-9) & (ev.times <= w[1] + 1e-9)
                    if not samples.any():
                        if w[0] == w[1] and ev.times[0] - 1e-9 <= w[0] <= ev.times[-1] + 1e-9:
                            idx = int(np.argmin(np.abs(ev.times - w[0])))
                            maps_ev.append(ev.data[:, idx] * 1e6)
                            continue
                        raise ValueError(f"windows={w} holds no sample.")
                    maps_ev.append(ev.data[:, samples].mean(1) * 1e6)
                data[name] = maps_ev
        elif info is None:
            raise ValueError("a topomap panel of arrays needs info=, the mne.Info of the channels.")
        elif len(spans) > 1:
            raise ValueError("arrays hold one map per condition; several windows need Evoked data.")
        else:
            data = {name: [np.asarray(v, dtype=float)] for name, v in data.items()}
        good = [i for i, ch in enumerate(info["ch_names"]) if ch not in info["bads"]]
        for name, row in data.items():
            check_channels(np.stack(row, axis=1)[good], [info["ch_names"][i] for i in good], f"Scalp map {name!r}")
        rows, names = list(data.values()), list(data)
        if self.extra.get("difference"):
            if len(rows) < 2 or factors_of(names):
                raise ValueError(f"difference=True needs conditions of one factor, two or more; got {names}.")
            # two: first minus second; more: each minus the first, which is the reference
            pairs = [(0, 1)] if len(rows) == 2 else [(i, 0) for i in range(1, len(rows))]
            rows += [[a - b for a, b in zip(rows[i], rows[j])] for i, j in pairs]
            names += [f"{names[i]} − {names[j]}" for i, j in pairs]
        return [m for row in rows for m in row], info, shown(names)

    @property
    def maps(self) -> list[np.ndarray]:
        """A row per condition with one map per window."""
        return self._read[0]

    @property
    def info(self) -> Any:
        return self._read[1]

    @property
    def names(self) -> list[str]:
        return self._read[2]

    @property
    def unit(self) -> str:
        return self.options.get("unit", "µV")

    @property
    def largest(self) -> float:
        """The largest value on show."""
        good = [ch not in self.info["bads"] for ch in self.info["ch_names"]]
        return max(float(np.abs(m[good]).max()) for m in self.maps)

    def rows(self, *, beside_plots: bool, only_row: bool) -> int:
        """One row for a few maps, else as many full ones as the conditions call for."""
        if len(self.spans) > 1:
            return len(self.names)
        if "nrow" in self.options:
            return self.options["nrow"]
        if beside_plots and only_row and len(self.names) == 2:
            return 2
        return 1 if len(self.names) <= (3 if beside_plots else 5) else map_rows(self.names)

    def broken_into_rows(self, max_width_mm: float) -> list[Maps]:
        """The panel; with more windows than fit side by side, one panel for each row of them."""
        spans, most = self.spans, max(1, int(max_width_mm / TABLE_COLUMN_MM) - 2)
        if len(spans) <= most:
            return [self]
        n = math.ceil(len(spans) / math.ceil(len(spans) / most))
        parts = [replace(self, extra={**self.extra, "windows": spans[i : i + n]}) for i in range(0, len(spans), n)]
        return [parts[0], *(replace(p, title=None, continues=True) for p in parts[1:])]

    def spec(self, found: Mapping[str, Any], *, head: float, rows: int, flush: bool, style: Any, **_: Any) -> Any:
        from ._compose import topo_maps_panel_spec
        from ._guides import name_width_mm

        active = resolve_style(style)
        look: dict[str, Any] = {
            "nrow": rows,
            "row_gap_mm": ROW_GAP_MM,
            "flush": flush,
            "middle": True,
            "name_size": active.tick_size,
            "label_panel": not self.continues,
        }
        widest, title, above = name_width_mm(self.names, active.tick_size), self.title, self.span_names()
        if len(above) > 1:
            look["columns"] = ["\n".join(lines) for lines in above]
            widest = name_width_mm([line for lines in above for line in lines], active.title_size)
        elif above and title is None and not self.continues:
            title = "  ".join(above[0])
        look["col_gap_mm"] = max(5.0, widest + 1.0 - head)  # names must not touch
        look |= {"diameter_mm": head, **found, **self.options}
        look["masks"] = [None] * (len(self.maps) - 1) + [look.pop("mask", None)]
        look.pop("info", None)
        return topo_maps_panel_spec(self.maps, self.info, labels=self.names, group_header=title, style=style, **look)

    def span_names(self) -> list[list[str]]:
        return [
            [*name, f"{1000 * start:g} ms" if start == stop else f"{1000 * start:g}–{1000 * stop:g} ms"]
            for start, stop, *name in self.spans
        ]


class Templates(Panel):
    """One row of microstate maps, which name the states of the whole figure."""

    @cached_property
    def names(self) -> list[str]:
        if self.title is not None:
            raise ValueError("title= has no effect on a templates panel; its maps carry their names, set with labels=.")
        centers = self.args[0] if self.args else self.options["centers"]
        if isinstance(centers, Mapping):
            raise TypeError(
                "a templates panel takes one set of templates; bp.microstate.templates draws several as rows."
            )
        return list(self.options.get("labels") or (f"S{i + 1}" for i in range(len(np.atleast_2d(centers)))))

    def spec(self, found: Mapping[str, Any], *, head: float, **_: Any) -> Any:
        from ._compose import templates_panel_spec

        return templates_panel_spec(
            partial(self.draw, *self.args, **{**found, **self.options}),
            n_templates=len(self.names),
            diameter_mm=TEMPLATE_BOX * min(head, BLOCK_HEAD_MM),  # a key, not the subject of the figure
            gap_mm=3.0,
        )


_KINDS: dict[str, type[Panel]] = {
    "erp.waveform": Waveform,
    "erp.difference": Waveform,
    "topo.topomap": Maps,
    "tfr.tfr": Spectrogram,
    "behavior.points": Points,
    "microstate.templates": Templates,
    "microstate.ribbon": States,
    "microstate.coverage": States,
    "microstate.share": Shares,
}


def panel_maker(figure: str, draw: Callable[..., Any]) -> Callable[..., Panel]:
    """What ``bp.<domain>.<figure>.panel`` is; ``figure`` is ``"<domain>.<figure>"``."""
    from ._aliases import canonical_figure, resolve_aliases
    from ._compose import wrong_arguments
    from ._namespace import loaded_as_evoked

    domain, name = figure.split(".")
    kind = _KINDS.get(figure, Panel)
    if "_" in name:

        def refuse(*args: Any, **options: Any) -> Panel:
            singles = ", ".join(f"{word}.panel(...)" for word in name.split("_"))
            raise TypeError(f"{name} is already a combined figure; give bp.compose its single figures: {singles}.")

        return refuse

    def panel(*args: Any, title: str | None = None, size: tuple[float, float] | None = None, **options: Any) -> Panel:
        if wrong := wrong_arguments(draw, args):
            raise TypeError(f"{name}.panel{wrong}")
        resolve_aliases(canonical_figure(domain, name), options, caller=f"{name}.panel")
        args = loaded_as_evoked(args)
        own = {}
        if args and holds_evokeds(args[0]):
            data, options, own["about"] = for_figure(args[0], name, options)
            args = (data, *args[1:])
        if kind is Maps:
            args = tuple(averaged(a) for a in args[:1]) + args[1:]
            own["extra"] = {k: options.pop(k) for k in ("windows", "difference", "times") if k in options}
        if kind is Waveform and (window := options.pop("inset", None)) is not None:
            means = averaged(args[0])
            if not all(hasattr(v, "info") for v in (means.values() if isinstance(means, Mapping) else [means])):
                raise ValueError("inset= needs Evoked data: the scalp maps show all channels.")
            own["inset"] = Maps("topomap", None, (means,), {}, extra={"windows": window})
        return kind(name, draw, args, options, title, size, **own)

    panel.__doc__ = f"""The figure as a panel for ``bp.compose``; the arguments are those of ``{name}``.

    ``title`` stands beside the panel letter, ``size=(width, height)`` in mm fixes the data box."""
    if kind is Waveform:
        panel.__doc__ += """ ``inset=(start, end)`` or a list of
    such windows, in seconds, puts the scalp maps of every condition inside the frame, where the curves leave it empty."""
    return panel


def full_rows(n: int) -> int:
    """Rows for ``n`` equal panels with no empty cell, never taller than wide: 4 is 2 by 2, 6 is 2 by 3, 5 one row."""
    return max(r for r in range(1, math.isqrt(n) + 1) if n % r == 0)


def map_rows(names: Sequence[str]) -> int:
    """Rows for one map per condition: with crossed factors one row per level of the first, if that is not too tall."""
    parts = factors_of(names)
    n_first = len({p[0] for p in parts}) if parts else 0
    crossed = n_first and len(parts) % n_first == 0 and n_first <= len(parts) // n_first
    return n_first if crossed else full_rows(len(names))
