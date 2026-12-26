"""What a figure draws when the caller only gives data: electrodes, time windows, and which column goes where.

Windows come from the mean over every condition and person, never from a difference, and each choice is printed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = [
    "AUTO",
    "OF_VALUES",
    "UNSET",
    "auto_picks",
    "auto_windows",
    "channels_of",
    "eeg_defaults",
    "is_off",
    "say",
    "table_roles",
    "wants_windows",
    "without_auto",
]

UNSET = object()


def is_off(value: Any) -> bool:
    """Whether an explicit ``split=`` / ``hue=`` value disables the role (``None``, ``False``, or empty)."""
    return value is None or value is False or (isinstance(value, (tuple, list)) and len(value) == 0)


MIDLINE = ("Fz", "Cz", "Pz")
# arguments that follow from the data; "auto" is their default in help()
AUTO = {
    "waveform": ("picks", "hue", "split"),
    "difference": ("picks", "hue", "split"),
    "gfp": ("hue", "split"),
    "butterfly": ("split",),
    "topomap": ("windows", "split"),
    "waveform_topomap": ("picks", "windows", "hue", "split"),
    "waveform_topomap_bar": ("picks", "windows", "hue", "split"),
    "tanova_gfp_topomap": ("windows",),
    "raster_topomap": ("windows",),
    "topomap_waveform": ("picks",),
    "butterfly_topomap": ("times",),
    "tfr_topomap": ("timefreqs",),
    **dict.fromkeys(("erpimage", "erpimage_waveform", "tfr", "waveform_tfr", "envelope_waveform"), ("picks",)),
    **dict.fromkeys(("points", "interaction"), ("x", "y", "hue", "split")),
    **dict.fromkeys(("raincloud", "box", "violin", "bar", "paired"), ("x", "y", "split")),
    **dict.fromkeys(("histogram", "ecdf", "qq"), ("x", "hue", "split")),
    "quantiles": ("x", "y", "hue", "split"),
}
OF_VALUES = tuple(figure for figure, names in AUTO.items() if "x" in names)  # take a table with a column of numbers
_HALF_S = 0.025  # half of an automatic window
_APART_S = 0.1  # two automatic windows closer than this show the same thing


def say(chosen: Mapping[str, Any], unseen: Iterable[Any] = ()) -> None:
    """Print once per figure what was chosen, by the names of the arguments, and the columns it averages over."""
    from ._parts import _trial

    if _trial.get():
        return
    chosen = dict(chosen)
    if taken := chosen.pop("_difference", None):
        print(f"Drawn: {taken}. bp.difference(table, ...) takes another difference.")
    if chosen:
        print(f"Chosen for you: {', '.join(f'{k}={v!r}' for k, v in chosen.items())}. Write any of them to change it.")
    if unseen := list(unseen):
        print(f"Not shown, averaged over: {', '.join(map(str, unseen))}.")


def without_auto(figure: str | None, *several: dict[str, Any]) -> dict[str, Any]:
    """Take out of each the arguments that say ``"auto"``, which is the same as not writing them; the first."""
    for options in several:
        for name in AUTO.get(figure or "", ()):
            if isinstance(options.get(name), str) and options[name] == "auto":
                del options[name]
    return several[0]


_WHERE = ("ax", "subfig", "axes")
_OTHER_MAPS = ("times", "windows", "by", "components", "bands", "band_label", "uncertainty", "error", "method", "gif")


def _open(options: Mapping[str, Any], names: Iterable[str]) -> bool:
    return all(options.get(k) is None for k in names)


def wants_windows(options: Mapping[str, Any]) -> bool:
    """Whether a ``topomap`` of MNE averages was told nothing about when."""
    return _open(options, _OTHER_MAPS)


def _is_array(mask: Any) -> bool:
    """A mask with a value per sample; windows and the output of an MNE cluster test (a tuple) are not."""
    return not isinstance(mask, tuple) and np.ndim(mask) > 0


def eeg_defaults(figure: str, data: Any, options: dict[str, Any], *, whole: bool = True) -> None:
    """Fill ``picks`` and ``windows`` of ``options`` where the caller left them open; ``_chosen`` says what was filled.

    A figure of its own gets a panel for each electrode (``_apart``); one panel of a figure shows a single electrode.
    """
    names = channels_of(data) if {"picks", "windows"} & {*AUTO.get(figure, ())} else []
    if len(names) < 2 or options.get("gif") is not None:
        return
    whole = whole and _open(options, _WHERE) and not options.get("compose")
    chosen: dict[str, Any] = {}
    if "picks" in AUTO[figure] and _open(options, ("picks", "combine", "by")):
        arrays = np.ndim(options.get("ci")) > 0 or _is_array(options.get("mask"))
        chosen["picks"] = auto_picks(data, one=figure not in ("waveform", "difference") or not whole or arrays)
        options["_apart"] = len(chosen["picks"]) > 1
    if figure in ("waveform_topomap", "waveform_topomap_bar") and options.get("windows") is None:
        chosen["windows"] = auto_windows(data, 1)[0]
    if figure == "topomap" and wants_windows(options):
        if _open(options, _WHERE):
            chosen["windows"] = auto_windows(data)
        else:
            ((start, stop),) = auto_windows(data, 1)
            chosen["times"] = round((start + stop) / 2, 3)
            if options.get("average") is None:
                chosen["average"] = round(stop - start, 3)
    options.update(chosen)
    options["_chosen"] = {**options.get("_chosen", {}), **chosen}


def _instances(data: Any) -> list[Any]:
    if isinstance(data, Mapping):
        return [i for v in data.values() for i in _instances(v)]
    if isinstance(data, (list, tuple)):
        return [i for v in data for i in _instances(v)]
    return [data]


def channels_of(data: Any) -> list[str]:
    """Good EEG channels that all the MNE objects in ``data`` have; none for anything else."""
    found = _instances(data)
    if not found or not all(hasattr(i, "ch_names") and hasattr(i, "times") for i in found):
        return []
    first = found[0]
    names = [c for c, kind in zip(first.ch_names, first.get_channel_types()) if kind == "eeg"]
    for i in found:
        names = [c for c in names if c in i.ch_names and c not in i.info["bads"]]
    return names


def auto_picks(data: Any, *, one: bool = False) -> list[str]:
    """Fz, Cz and Pz (or the one farthest back); without them the channel with the largest mean response."""
    names = channels_of(data)
    there = [c for c in MIDLINE if c in names]
    if not there and names:
        there = [names[int(np.argmax(_overall(data, names)[0].std(axis=1)))]]
    return there[-1:] if one else there


def _channels_by_time(instance: Any) -> np.ndarray:
    """Mean over trials and frequencies."""
    x = np.asarray(instance.data if hasattr(instance, "freqs") else instance.get_data())
    x = x.mean(axis=-2) if hasattr(instance, "freqs") else x
    return x.mean(axis=0) if x.ndim == 3 else x


def _overall(data: Any, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Mean over every condition, each counted once, and its times."""
    means = []
    for cell in data.values() if isinstance(data, Mapping) else [data]:
        if isinstance(cell, Mapping):
            means.append(_overall(cell, names)[0])
            continue
        own = [i.copy().pick(list(names)) for i in _instances(cell)]
        means.append(np.mean([_channels_by_time(i) for i in own], axis=0))
    return np.mean(means, axis=0), np.asarray(_instances(data)[0].times)


def auto_windows(data: Any, n: int = 2) -> list[tuple[float, float]]:
    """50 ms around the two most prominent peaks after time zero of the global field power of the overall mean.

    ``n=1`` keeps the higher of the two: the more prominent one is often an early, small deflection.
    """
    from scipy.signal import find_peaks, peak_prominences

    mean, times = _overall(data, channels_of(data))
    after = times >= 0 if (times >= 0).sum() > 2 else np.ones(len(times), bool)
    gfp, t = mean[:, after].std(axis=0), times[after]
    peaks = find_peaks(gfp)[0]
    peaks = peaks[(t[peaks] >= t[0] + _HALF_S) & (t[peaks] <= t[-1] - _HALF_S)]  # a whole window fits around it
    order = peaks[np.argsort(peak_prominences(gfp, peaks)[0])[::-1]] if len(peaks) else [int(np.argmax(gfp))]
    kept: list[int] = []
    for p in order:
        if len(kept) < 2 and all(abs(t[p] - t[k]) >= _APART_S for k in kept):
            kept.append(p)
    middles = sorted(float(t[p]) for p in sorted(kept, key=lambda p: -gfp[p])[:n])
    lo, hi = float(t[0]), float(t[-1])
    return [(round(max(lo, k - _HALF_S), 3), round(min(hi, k + _HALF_S), 3)) for k in middles]


# ---------------------------------------------------------------- tables of values

# say who the people are, not which group the study compares: never chosen, always reported
_TRAITS = {"sex", "gender", "hand", "handedness", "education", "language", "site"}


def _same_split(table: Any, a: Any, b: Any) -> bool:
    """Whether two columns say the same in other words, such as ``WM`` and ``WM (n = 29)``."""
    return len(table[[a, b]].drop_duplicates()) == table[a].nunique() == table[b].nunique()


def _factors(table: Any, who: Any, but: Sequence[Any], known: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """Columns with 2 to 12 values that say something new: those that vary within a person, and the others."""
    from ._people import _SUBJECT

    found: list[Any] = []
    for c in table.columns:
        if c == who or c in but or str(c).lower() in _SUBJECT or not 2 <= table[c].nunique() <= 12:
            continue
        if not any(_same_split(table, c, o) for o in [*known, *found]):
            found.append(c)
    per = table.groupby(who, observed=True) if who is not None else None
    within = [c for c in found if per is None or (per[c].nunique() > 1).any()]
    return within, sorted((c for c in found if c not in within), key=lambda c: str(c).lower() != "group")


def table_roles(
    table: Any, given: Mapping[str, Any], who: Any, figure: str = "points"
) -> tuple[dict[str, Any], list[Any]]:
    """``x``, ``y``, ``hue`` and ``split`` that the caller left open, and the factors the figure cannot show.

    What varies within a person goes on the axis and into colours, side by side; groups of people get a panel each.
    """
    from pandas.api.types import is_bool_dtype, is_numeric_dtype

    ways, value_arg = AUTO[figure], "y" if "y" in AUTO[figure] else "x"
    used = [v for k in ("x", "y", "hue", "split") for v in _listed(given.get(k))]
    known = [c for c in used if isinstance(c, str) and c in table.columns]
    numeric = [c for c in table.columns if is_numeric_dtype(table[c]) and not is_bool_dtype(table[c])]
    out: dict[str, Any] = {}
    if given.get(value_arg) is None and (value := _value_column(table, [c for c in numeric if c not in used], who)):
        out[value_arg] = value
    within, between = _factors(table, who, [*used, *numeric], known)
    if value_arg != "x" and given.get("x") is None:
        here = within or between
        two = (
            [c for c in within if table[c].nunique() == 2] if figure == "quantiles" else []
        )  # one level minus the other
        same = [c for c in table.columns if c != who and c not in (*used, *numeric) and table[c].nunique() == 1]
        if first := [*two, *here, *same]:
            out["x"] = first[0]
            within, between = [c for c in within if c != first[0]], [c for c in between if c != first[0]]
    traits = [c for c in between if str(c).lower() in _TRAITS]
    between = [c for c in between if c not in traits]
    pool = within if within or figure != "interaction" else between  # lines of an interaction may be two groups
    hue_open = "hue" not in given or given["hue"] is UNSET
    if "hue" in ways and hue_open and pool:
        if value_arg == "x" or given.get("x") is None or given.get("colors") is None:  # else the colours are those of x
            out["hue"] = pool.pop(0)
    split_open = "split" not in given or given["split"] is UNSET
    if split_open:
        chosen = [*between[:1], *within][:2]
        between, within = [c for c in between if c not in chosen], [c for c in within if c not in chosen]
        if chosen:
            out["split"] = chosen[0] if len(chosen) == 1 else tuple(chosen)
    roles = {k: out[k] for k in ("x", "y", "hue", "split") if k in out}
    return roles, [*within, *between, *traits, *_coded(table, who, {**given, **out}, value_arg, numeric)]


def _coded(table: Any, who: Any, roles: Mapping[str, Any], value_arg: str, numeric: Sequence[Any]) -> list[Any]:
    """Columns of a few whole numbers, such as a condition written 0 and 1, that the figure averages over."""
    from ._people import _SUBJECT

    value, listed = roles.get(value_arg), [v for k in ("x", "y", "hue", "split") for v in _listed(roles.get(k))]
    shown = [c for c in listed if isinstance(c, str) and c in table.columns and c != value]
    numeric = [c for c in numeric if c not in (who, value, *shown)]
    cell = [table[c] for c in dict.fromkeys([*([] if who is None else [who]), *shown])] or (lambda _: 0)
    out = []
    for c in numeric:
        levels = table[c].dropna()
        if str(c).lower() in _SUBJECT or not 2 <= levels.nunique() <= 6 or (levels % 1).any():
            continue
        if any(len(table[[c, s]].drop_duplicates()) == table[s].nunique() for s in shown):
            continue  # says no more than a column on show
        two_groups = who is not None and levels.nunique() == 2 and table.groupby(who)[c].nunique().max() == 1
        if two_groups or table[c].groupby(cell, observed=True).nunique().max() > 1:
            out.append(c)
    return out


def _value_column(table: Any, numeric: Sequence[Any], who: Any) -> Any:
    """The first column of measurements: numbers with decimals before counts, never the numbers of the people."""
    from pandas.api.types import is_float_dtype

    people = [c for c in numeric if c == who or (who is not None and _same_split(table, c, who))]
    values = [c for c in numeric if c not in people]
    return next((c for c in values if is_float_dtype(table[c])), values[0] if values else None)


def _listed(value: Any) -> Iterable[Any]:
    return (
        value
        if isinstance(value, (list, tuple))
        else []
        if value is None or value is UNSET or value is False
        else [value]
    )
