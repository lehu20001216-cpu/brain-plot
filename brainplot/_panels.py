"""Panels of ``bp.compose``: a single figure that is not drawn yet, and what it says about its place in a figure."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
import math
from typing import Any, ClassVar

import numpy as np

from ._auto import eeg_defaults, say, without_auto
from ._design import factors_of, shown
from ._inputs import averaged, check_channels
from ._people import check_averages, for_figure, holds_evokeds
from ._style import resolve_style

HEIGHT_MM = 34.0  # of every data box
ROW_GAP_MM = 5.0
_NAME_GAP_MM = 1.6  # between the names of two maps side by side
BLOCK_HEAD_MM = (HEIGHT_MM - ROW_GAP_MM) / 2  # two rows of maps are as high as the waveform beside them
TEMPLATE_BOX = 1.2  # side of the axes of a microstate template, in heads: the ears are inside
_PAGE_MAPS = 8  # heads side by side on a page, with the names of their rows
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
    lettered: bool = True
    row_names_below: bool = False  # beside other tables, where names at the left would push them apart
    about: str = ""  # who is in it, for the caption

    width_mm: ClassVar[float] = 50.0
    shares: ClassVar[str | None] = None  # "ylim" with panels of the same conditions, "vlim" with those of the same unit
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

    width_mm, shares = 62.0, "ylim"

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


class Electrodes(Panel):
    width_mm = 42.0


class States(Panel):
    shows_states = True


class Shares(States):
    names_states = True


_MAPS_PANEL_ALLOWED = frozenset(
    {
        "info",
        "vlim",
        "cmap",
        "unit",
        "quantity",
        "nrow",
        "diameter_mm",
        "name_size",
        "style",
        "parts",
        "mask",
        "sensors",
        "ch_type",
        "mask_params",
        "highlight_channels",
        "col_gap_mm",
        "row_gap_mm",
        "flush",
        "middle",
        "label_panel",
        "group_header",
        "palette",
        "tone",
        "style_mode",
        "font_size",
        "label",
        "row_label",
        "names",
    }
)


def _is_tfr_mapping(data: Any) -> bool:
    vals = data.values() if isinstance(data, Mapping) else [data]
    vals = list(vals)
    return bool(vals) and all(hasattr(v, "times") and hasattr(v, "freqs") for v in vals)


def _band_items(extra: Mapping[str, Any]) -> list[tuple[str, float, float]] | None:
    bands = extra.get("bands")
    if bands is None:
        return None
    from ._render.spectral import _normalize_psd_bands

    return _normalize_psd_bands(bands)


def _read_tfr_maps(
    data: Mapping[str, Any], spans: Sequence[tuple[Any, ...]], extra: Mapping[str, Any]
) -> tuple[dict[str, list[np.ndarray]], Any]:
    """Slice ``(n_channels,)`` band-power maps from TFR objects across time windows and frequency bands."""
    if not spans:
        raise ValueError("a topomap panel of TFR data needs windows=(start, end) or times= in seconds.")
    bands = _band_items(extra)
    if bands is None:
        raise ValueError(
            'a topomap panel of TFR data needs bands={"Theta": (4, 8)} in addition to windows=(start, end).'
        )
    info = next(iter(data.values())).info
    out: dict[str, list[np.ndarray]] = {}
    for name, tfr_obj in data.items():
        raw = np.asarray(tfr_obj.data, dtype=float)
        if raw.ndim == 4:
            raw = raw.mean(axis=0)
        times = np.asarray(tfr_obj.times, dtype=float)
        freqs = np.asarray(tfr_obj.freqs, dtype=float)
        maps_tfr: list[np.ndarray] = []
        for w in spans:
            samples = (times >= w[0] - 1e-9) & (times <= w[1] + 1e-9)
            if not samples.any():
                if w[0] == w[1] and times[0] - 1e-9 <= w[0] <= times[-1] + 1e-9:
                    idx = int(np.argmin(np.abs(times - w[0])))
                    t_slice = raw[:, :, idx : idx + 1]
                else:
                    from ._inputs import seconds_hint

                    hint = seconds_hint(w, times)
                    raise ValueError(f"windows={w} holds no sample (data span {times[0]:g} to {times[-1]:g} s).{hint}")
            else:
                t_slice = raw[:, :, samples]
            for b_name, fmin, fmax in bands:
                fmask = (freqs >= fmin - 1e-12) & (freqs <= fmax + 1e-12)
                if not fmask.any():
                    raise ValueError(
                        f"band {b_name!r} ({fmin:g}–{fmax:g} Hz) holds no frequency bin "
                        f"(data span {freqs[0]:g} to {freqs[-1]:g} Hz)."
                    )
                maps_tfr.append(np.nanmean(t_slice[:, fmask, :], axis=(1, 2)))
        out[name] = maps_tfr
    return out, info


def _prepare_maps_panel(
    args: tuple[Any, ...], options: dict[str, Any], *, from_table: bool
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Apply ordering/renaming and validate options for ``topomap.panel``."""
    from ._design import _in_order, _renamed

    say(options.pop("_chosen", {}), options.pop("_unseen", ()))
    options.pop("_checked", None)
    if from_table:
        options.pop("split", None)
    elif "split" in options:
        raise ValueError(
            "topomap.panel does not take split= on a mapping; pass one topomap.panel(...) per level to bp.compose."
        )
    if args:
        first = averaged(args[0])
        first = _in_order(first, options, "bp.topo.topomap.panel")
        first = _renamed(first, options, "bp.topo.topomap.panel")
        args = (first, *args[1:])
    extra = {k: options.pop(k) for k in ("windows", "difference", "times", "bands", "average") if k in options}
    bad = sorted(k for k in options if k not in _MAPS_PANEL_ALLOWED)
    if bad:
        raise TypeError(
            f"topomap.panel does not take {bad[0]!r}; draw bp.topo.topomap(..., {bad[0]}=...) as a single figure "
            f"or omit {bad[0]!r}."
        )
    return args, extra


@dataclass(frozen=True)
class Maps(Panel):
    """Scalp maps of one or several time windows, a map per condition."""

    extra: dict[str, Any] = field(default_factory=dict)  # windows=, difference=, times=, bands=, average=

    @cached_property
    def spans(self) -> list[tuple[Any, ...]]:
        window = self.extra.get("windows")
        if window is None:
            t = self.extra.get("times")
            if t is not None and np.isscalar(t):
                tf = float(t)
                avg = self.extra.get("average")
                if avg is not None:
                    half = float(avg) / 2.0
                    return [(tf - half, tf + half)]
                return [(tf, tf)]
            return []
        from ._masks import normalize_windows

        return normalize_windows(window) or []

    @cached_property
    def _read(self) -> tuple[list[np.ndarray], Any, list[str]]:
        data, spans, info = self.args[0], self.spans, self.options.get("info")
        from mne import pick_types

        from ._render.topomap import check_map_volts

        data = dict(data) if isinstance(data, Mapping) else {"": data}
        if len(spans) > 1 and self.options.get("mask") is not None:
            raise ValueError("mask= marks electrodes of one window; give the panel one windows=(start, end).")
        if all(hasattr(v, "times") and hasattr(v, "freqs") for v in data.values()):
            data, info = _read_tfr_maps(data, spans, self.extra)
        elif all(hasattr(v, "times") for v in data.values()):
            if not spans:
                raise ValueError("a topomap panel of Evoked data needs windows=(start, end) or times= in seconds.")
            info = next(iter(data.values())).info
            from ._inputs import parse_eeg_unit

            ev_unit = self.options.get("unit")
            ev_scale, _, _ = parse_eeg_unit(ev_unit, is_evoked=True)
            for name, ev in data.items():
                check_map_volts(ev.data[pick_types(ev.info, eeg=True)], "eeg", ev_unit, True)
                maps_ev = []
                for w in spans:
                    samples = (ev.times >= w[0] - 1e-9) & (ev.times <= w[1] + 1e-9)
                    if not samples.any():
                        if w[0] == w[1] and ev.times[0] - 1e-9 <= w[0] <= ev.times[-1] + 1e-9:
                            idx = int(np.argmin(np.abs(ev.times - w[0])))
                            maps_ev.append(ev.data[:, idx] * ev_scale)
                            continue
                        from ._inputs import seconds_hint

                        hint = seconds_hint(w, ev.times)
                        raise ValueError(
                            f"windows={w} holds no sample (data span {ev.times[0]:g} to {ev.times[-1]:g} s).{hint}"
                        )
                    maps_ev.append(ev.data[:, samples].mean(1) * ev_scale)
                data[name] = maps_ev
        elif info is None:
            raise ValueError("a topomap panel of arrays needs info=, the mne.Info of the channels.")
        elif len(spans) > 1:
            raise ValueError("arrays hold one map per condition; several windows need Evoked data.")
        else:
            from ._inputs import parse_eeg_unit

            data = {name: [np.asarray(v, dtype=float)] for name, v in data.items()}
            has_eeg = bool(len(pick_types(info, eeg=True, ecog=True, seeg=True, dbs=True)))
            if has_eeg:
                for maps in data.values():
                    check_map_volts(maps, "eeg", self.options.get("unit"), False)
                arr_scale, _, is_voltage = parse_eeg_unit(self.options.get("unit"), is_evoked=False)
                if is_voltage and arr_scale != 1.0:
                    data = {name: [m * arr_scale for m in maps] for name, maps in data.items()}
        good = [i for i, ch in enumerate(info["ch_names"]) if ch not in info["bads"]]
        for name, row in data.items():
            check_channels(np.stack(row, axis=1)[good], [info["ch_names"][i] for i in good], f"Scalp map {name!r}")
        rows, names = list(data.values()), list(data)
        if self.extra.get("difference"):
            if len(rows) < 2 or factors_of(names):
                raise ValueError(
                    f"difference=True needs conditions of one factor, two or more; got {names}. For crossed factors "
                    "subtract two levels first: bp.difference(table, column=(first, second))."
                )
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
        if self.extra.get("bands") is not None or _is_tfr_mapping(self.args[0]):
            return str(self.options.get("unit") or "Power")
        raw = self.options.get("unit", "µV")
        if raw in ("V", "mV", "uV", "µV", "μV"):
            from mne import pick_types

            if len(pick_types(self.info, eeg=True, ecog=True, seeg=True, dbs=True)):
                return "µV"
        return raw

    @property
    def least(self) -> float:
        """Smaller limits than this would show rounding errors; power in V² is that small by nature."""
        return 1e-20 if self.unit == "Power" else 1e-6

    @property
    def largest(self) -> float:
        """The largest value on show."""
        good = [ch not in self.info["bads"] for ch in self.info["ch_names"]]
        return max(float(np.abs(m[good]).max()) for m in self.maps)

    @property
    def crossed(self) -> tuple[list[str], list[str], list[int]] | None:
        """Names of columns and rows of two crossed factors in one window, and the place of every map; else None."""
        names = list(self.args[0]) if isinstance(self.args[0], Mapping) else []
        parts = factors_of(names) if names else None
        if parts is None or "nrow" in self.options:
            return None
        pairs = [(p[0], ", ".join(p[1:])) for p in parts]
        columns, rows = (list(dict.fromkeys(f)) for f in zip(*pairs))
        if len(columns) < len(rows):
            pairs, columns, rows = [(b, a) for a, b in pairs], rows, columns
        if len(pairs) != len(columns) * len(rows):
            return None
        return columns, rows, [pairs.index((c, r)) for r in rows for c in columns]

    def per_window(self) -> list[Maps]:
        """One panel for each window if the conditions cross two factors, which need both rows and columns."""
        if len(self.spans) < 2 or self.crossed is None:
            return [self]
        return [
            replace(
                self,
                title=", ".join([*filter(None, [self.title]), "  ".join(name)]),
                extra={**self.extra, "windows": span},
            )
            for span, name in zip(self.spans, self.span_names())
        ]

    @property
    def n_columns(self) -> int:
        n_cells = len(self.span_names())
        if n_cells > 1:
            return n_cells
        return len(self.crossed[0]) if self.crossed else len(self.names)

    @property
    def is_table(self) -> bool:
        return len(self.span_names()) > 1 or self.crossed is not None

    def rows(self, *, beside_plots: bool) -> int:
        """One row for a few maps, one column beside plots, else as many full rows as the conditions call for."""
        if len(self.span_names()) > 1:
            return len(self.names)
        if self.crossed:
            return len(self.crossed[1])
        if "nrow" in self.options:
            return self.options["nrow"]
        if beside_plots and len(self.names) <= 3:  # one below the other they are as high as the plot
            return len(self.names)
        return 1 if len(self.names) <= 5 and not beside_plots else map_rows(self.names)

    def broken_into_rows(self, max_width_mm: float) -> list[Maps]:
        """The panel; with more windows than fit side by side, one panel for each row of them."""
        spans, most = self.spans, max(1, int(max_width_mm / TABLE_COLUMN_MM) - 2)
        if len(spans) <= most:
            return [self]
        n = math.ceil(len(spans) / math.ceil(len(spans) / most))
        parts = [replace(self, extra={**self.extra, "windows": spans[i : i + n]}) for i in range(0, len(spans), n)]
        return [parts[0], *(replace(p, title=None, continues=True) for p in parts[1:])]

    def spec(
        self,
        found: Mapping[str, Any],
        *,
        head: float,
        rows: int,
        flush: bool,
        style: Any,
        level_gap_mm: float | None = None,
        hang_mm: float = 0.0,
        **_: Any,
    ) -> Any:
        """``level_gap_mm`` between the rows of heads makes the block end at its head circles, as high as a plot.

        The lowest of them stand ``hang_mm`` below the axis of that plot.
        """
        from ._compose import topo_maps_panel_spec
        from ._guides import name_width_mm

        active = resolve_style(style)
        look: dict[str, Any] = {
            "nrow": rows,
            "row_gap_mm": ROW_GAP_MM if level_gap_mm is None else level_gap_mm,
            "flush": flush,
            "middle": True,
            "name_size": active.tick_size,
            "label_panel": self.lettered and not self.continues,
        }
        maps, names = self.maps, self.names
        widest, title, above = name_width_mm(names, active.tick_size), self.title, self.span_names()
        if len(above) < 2 and self.crossed:
            look["columns"], names, order = self.crossed
            look["row_names_below"] = self.row_names_below
            maps = [maps[i] for i in order]
            widest = name_width_mm(look["columns"], active.title_size)
        if len(above) > 1:
            look["columns"] = ["\n".join(lines) for lines in above]
            widest = name_width_mm([line for lines in above for line in lines], active.title_size)
        elif above and title is None and not self.continues:
            title = "  ".join(above[0])
        look["col_gap_mm"] = max(5.0, widest + _NAME_GAP_MM - head)  # names must not touch
        look |= {"diameter_mm": head, "unit": self.unit, **found, **self.options}
        if look.get("unit") in ("V", "mV") and self.unit == "µV":
            look["unit"] = "uV"  # voltage maps are already scaled to µV in _read
        look["masks"] = [None] * (len(self.maps) - 1) + [look.pop("mask", None)]
        look.pop("info", None)
        spec = topo_maps_panel_spec(maps, self.info, labels=names, group_header=title, style=style, **look)
        spec.meta |= {"level": level_gap_mm is not None, "hang_mm": hang_mm, "least_step_mm": widest + _NAME_GAP_MM}
        return spec

    def span_names(self) -> list[list[str]]:
        bands = _band_items(self.extra)
        out: list[list[str]] = []
        for start, stop, *name in self.spans:
            t_lbl = f"{1000 * start:g} ms" if start == stop else f"{1000 * start:g}–{1000 * stop:g} ms"
            if bands is None:
                out.append([*name, t_lbl])
            else:
                for b_name, _fmin, _fmax in bands:
                    out.append([*name, b_name, t_lbl])
        return out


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

    def spec(self, found: Mapping[str, Any], *, head: float, style: Any = None, **_: Any) -> Any:
        from ._compose import templates_panel_spec
        from ._guides import name_width_mm

        active = resolve_style(style)
        d = TEMPLATE_BOX * min(head, BLOCK_HEAD_MM)  # a key, not the subject of the figure
        if head < BLOCK_HEAD_MM:
            d = max(16.9, d)
        widest = name_width_mm(self.names, active.title_size)
        spec = templates_panel_spec(
            partial(self.draw, *self.args, **{**found, **self.options}),
            n_templates=len(self.names),
            diameter_mm=d,
            gap_mm=max(3.0, widest + 1.5 - d),
        )
        if widest > 0.65 * d:
            spec.meta["letter_up"] = spec.meta["room_up"] = 1.45 * active.title_size  # letter above wide names
        return spec


_KINDS: dict[str, type[Panel]] = {
    "erp.waveform": Waveform,
    "erp.difference": Waveform,
    "topo.topomap": Maps,
    "tfr.tfr": Spectrogram,
    "behavior.points": Points,
    "topo.electrodes": Electrodes,
    "microstate.templates": Templates,
    "microstate.ribbon": States,
    "microstate.coverage": States,
    "microstate.share": Shares,
}


def panel_maker(figure: str, draw: Callable[..., Any]) -> Callable[..., Panel]:
    """What ``bp.<domain>.<figure>.panel`` is; ``figure`` is ``"<domain>.<figure>"``."""
    from ._aliases import canonical_figure, resolve_aliases
    from ._compose import wrong_arguments
    from ._handoff import loaded_for_figure
    from ._signature import entry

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
        args, options = loaded_for_figure(args, options, domain, name)
        without_auto(name, options)
        own = {}
        from_table = bool(args and holds_evokeds(args[0]))
        if from_table:
            data, options, own["about"] = for_figure(args[0], name, options, whole=False)
            args = (data, *args[1:])
        elif args:
            eeg_defaults(name, args[0], options, whole=False)
            if entry(domain, name) and check_averages(args[0], options):
                options["_checked"] = True
        if kind is Maps:
            args, own["extra"] = _prepare_maps_panel(args, options, from_table=from_table)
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


def map_blocks(panels: Sequence[Maps]) -> list[list[Maps]]:
    """Rows of ``bp.compose`` for blocks of maps: groups side by side, windows below each other, as the page allows.

    The maps of one group have one letter.
    """
    split = [[replace(w, lettered=i == 0) for i, w in enumerate(p.per_window())] for p in panels]
    if len(split) == 1 and len(split[0]) > 1:
        split = [[replace(w, row_names_below=True) for w in split[0]]]
    rows = split if len(split) == 1 else [list(row) for row in zip(*split)]
    most = max(1, _PAGE_MAPS // max(p.n_columns for row in rows for p in row))
    return [row[i : i + most] for row in rows for i in range(0, len(row), most)]


def full_rows(n: int) -> int:
    """Rows for ``n`` equal panels with no empty cell, never taller than wide: 4 is 2 by 2, 6 is 2 by 3, 5 one row."""
    return max(r for r in range(1, math.isqrt(n) + 1) if n % r == 0)


def map_rows(names: Sequence[str]) -> int:
    """Rows for one map per condition: with crossed factors one row per level of the first, if that is not too tall."""
    parts = factors_of(names)
    n_first = len({p[0] for p in parts}) if parts else 0
    crossed = n_first and len(parts) % n_first == 0 and n_first <= len(parts) // n_first
    return n_first if crossed else full_rows(len(names))
