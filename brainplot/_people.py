"""Averages of many people as one table: a row per person and condition, with the ``mne.Evoked`` in a column.

``bp.read_evokeds`` puts the table together, and the figures take it with the names of its columns: ``hue="condition"``
is the colour, ``split="group"`` a panel each, ``condition="Target"`` keeps those rows. Nothing is guessed: a column with
several values that is not named, a person without a group or with other channels is an error that says which.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from itertools import product
import os
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np

from ._inputs import mean_evoked
from ._readers.validation import IngestionValidationError

__all__ = [
    "NOTE",
    "difference",
    "drawn_from",
    "for_figure",
    "holds_evokeds",
    "one_name_each",
    "one_person",
    "read_evokeds",
]

NOTE = "brainplot_note"
PERSON = "_brainplot_person"  # column that names every person, when one column of the table does not
_SUBJECT = ("subject", "sub", "participant", "participant_id", "id")
_ENDINGS = (r"[-_]ave\.fif(\.gz)?$", r"[-_]epo\.fif(\.gz)?$", r"\.set$")  # averages first, then epochs
_CURVES = ("waveform", "difference", "gfp")  # one curve per person
_MAPS = ("topomap", "butterfly", "waveform_topomap", "butterfly_topomap")  # the mean over people


def _listed(names: Iterable[Any], most: int = 8) -> str:
    names = [str(n) for n in names]
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more


# ---------------------------------------------------------------- reading


def read_evokeds(path: str | os.PathLike[str], groups: Any = None, *, exclude: Iterable[Any] = ()) -> Any:
    """Read everybody's averages into one table: ``subject``, ``group``, ``condition``, ``evoked``.

    The table is an ordinary ``pandas.DataFrame``; add columns to it, or build one yourself.

    Parameters
    ----------
    path : path
        A folder with a file per person (``-ave.fif``, else ``-epo.fif`` or epoched ``.set``, averaged per event), or a
        path that says what its parts mean: ``"data/{group}/{subject}-ave.fif"``, ``"{subject}_{condition}-ave.fif"``.
        Every name in braces becomes a column.
    groups : mapping | path | DataFrame | None, optional
        Who is in which group: ``{"HC": range(1, 23), "AD": ["sub-23", ...]}``, or a table with a row per person such
        as ``participants.tsv``, all of whose columns are kept. ``1`` finds ``sub-01``.
    exclude : iterable, optional
        People to leave out.
    """
    import pandas as pd

    people = None if groups is None else _people(groups)
    known = [] if people is None else list(people["subject"])
    files = _by_template(str(path)) if "{" in str(path) else _by_folder(Path(path))
    skip = {_plain(p) for p in exclude}
    if unknown := skip - {_plain(p) for p in [*(f["subject"] for f in files.values()), *known]}:
        raise ValueError(f"exclude: nobody is called {_listed(sorted(unknown))}.")
    files = {f: parts for f, parts in files.items() if _plain(parts["subject"]) not in skip}
    if not files:
        raise ValueError(f"{path}: everybody is excluded.")
    rows = [{**parts, **has} for f, parts in files.items() for has in _averages_in(f, parts)]
    table = _numbered_per_group(pd.DataFrame(rows))
    if people is not None:
        table = _with_people(table, people[[_plain(p) not in skip for p in people["subject"]]])
    columns = [c for c in table.columns if c not in ("subject", "condition", "evoked", "_file")]
    keys = ["subject", *columns, "condition"]
    if (again := table.duplicated(keys)).any():
        row = table[again].iloc[0]
        both = table[(table[keys] == row[keys]).all(axis=1)]["_file"]
        raise ValueError(
            f"{row['subject']} has {row['condition']!r} twice: {_listed(dict.fromkeys(both))}. Say what the parts of the "
            'path mean, such as "data/{group}/{subject}-ave.fif" or "{subject}/{session}/erp-ave.fif".'
        )
    table = table[[*keys, "evoked"]].reset_index(drop=True)
    print(_summary(table))
    return table


def _summary(table: Any) -> str:
    who = table.drop_duplicates("subject")
    counts = who["group"].value_counts(sort=False) if "group" in table else {}
    head = ", ".join(f"{g} {n}" for g, n in counts.items()) or f"{len(who)} people"
    conditions = list(dict.fromkeys(table["condition"]))
    out = f"{head}; condition: {_listed(conditions)}"
    for c in conditions:
        has = set(table["subject"][table["condition"] == c])
        if without := [p for p in who["subject"] if p not in has]:
            out += f"; no {c}: {_listed(without)}"
    return out


def _plain(person: Any) -> str:
    """``sub-01``, ``01`` and ``1`` are the same person."""
    name = re.sub(r"^sub-", "", str(person).strip(), flags=re.IGNORECASE)
    return str(int(name)) if name.isdigit() else name


def _people(groups: Any) -> Any:
    """A table with a row per person and a column ``subject``."""
    import pandas as pd

    if isinstance(groups, Mapping):
        pairs = [(str(p), g) for g, who in groups.items() for p in who]
        table = pd.DataFrame(pairs, columns=["subject", "group"])
    else:
        table = groups.copy() if hasattr(groups, "columns") else _read_table(Path(groups))
        who = _subject_column(table)
        if who is None:
            raise ValueError(f"The table of people needs a column subject or participant_id; it has {list(table)}.")
        table = table.rename(columns={who: "subject"})
        table["subject"] = table["subject"].astype(str)
    if (again := table["subject"].map(_plain).duplicated(keep=False)).any():
        twice = [" and ".join(map(str, row)) for row in table[again].iloc[:, :2].itertuples(index=False)]
        raise ValueError(f"The same person twice in groups=: {_listed(twice)}.")
    return table


def _read_table(path: Path) -> Any:
    import pandas as pd

    excel = path.suffix.lower() in (".xlsx", ".xls")
    read = pd.read_excel if excel else pd.read_csv
    how = {} if excel else {"sep": "\t" if path.suffix.lower() == ".tsv" else ","}
    return read(path, dtype=dict.fromkeys(_SUBJECT, str), **how)  # 01 stays 01


def _subject_column(table: Any) -> str | None:
    low = {str(c).lower(): c for c in table.columns}
    return next((low[c] for c in _SUBJECT if c in low), None)


def _with_people(table: Any, people: Any) -> Any:
    """What ``people`` says of each person beside the averages, in the order of ``people``."""
    table, people = (t.assign(_key=t["subject"].map(_plain)) for t in (table, people))
    if (without := ~table["_key"].isin(people["_key"])).any():
        names = _listed(table["subject"][without].unique())
        raise ValueError(f"In no group: {names}. Add them to groups=, or leave them out with exclude=[...].")
    if (without := ~people["_key"].isin(table["_key"])).any():
        raise ValueError(f"No file for {_listed(people['subject'][without])}. Leave them out with exclude=[...].")
    people = people.drop(columns="subject")
    if both := [c for c in people if c in table and c != "_key"]:
        raise ValueError(f"Both the path and groups= give {_listed(both)}.")
    return people.merge(table, on="_key").drop(columns="_key")


def _numbered_per_group(table: Any) -> Any:
    """Numbers that start again in each ``{group}`` of the path are different people."""
    if "group" in table:
        first = table[["subject", "group"]].drop_duplicates()
        if (again := first["subject"][first["subject"].duplicated()].unique()).size:
            print(f"In several groups, so taken as different people: {_listed(again)}.")
            table["subject"] = table["group"] + " " + table["subject"]
    names: dict[str, str] = {}
    for p in table["subject"]:
        if names.setdefault(_plain(p), p) != p:
            raise ValueError(f"{names[_plain(p)]} and {p} look like the same person; rename one of the files.")
    return table


# ---------------------------------------------------------------- files


def _by_template(path: str) -> dict[Path, dict[str, str]]:
    """``"data/{group}/{subject}-ave.fif"``: the files, and what the parts of their paths say."""
    path = path.replace("\\", "/")
    steps = path.split("/")
    fixed = next(i for i, step in enumerate(steps) if "{" in step)
    root, wanted = Path("/".join(steps[:fixed]) + "/" if fixed else "."), "/".join(steps[fixed:])
    pattern, names = "", []
    for text, name in re.findall(r"([^{]*)(?:\{(\w+)\})?", wanted):
        pattern += re.escape(text).replace(r"\*", "[^/]*")
        if name:
            pattern += f"(?P={name})" if name in names else f"(?P<{name}>[^/]+?)"
            names.append(name)
    if "subject" not in names:
        raise ValueError(f'{path}: the path must say who it is, such as "data/{{group}}/{{subject}}-ave.fif".')
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder.")
    there = [p for p in sorted(root.rglob("*")) if p.is_file()]
    found = {p: re.fullmatch(pattern, p.relative_to(root).as_posix()) for p in there}
    out = {p: m.groupdict() for p, m in found.items() if m}
    if not out:
        seen = f"; there is {there[0].relative_to(root).as_posix()}" if there else ""
        raise ValueError(f"No file below {root} is called {wanted}{seen}.")
    return out


def _by_folder(root: Path) -> dict[Path, dict[str, str]]:
    """All averages below the folder, without any all epochs."""
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder.")
    there = [p for p in sorted(root.rglob("*")) if p.is_file() and not p.name.startswith(".")]
    for ending in _ENDINGS:
        if found := [p for p in there if re.search(ending, p.name, flags=re.IGNORECASE)]:
            return {p: {"subject": _person_of(p, root)} for p in found}
    raise ValueError(f"{root} holds no averages (-ave.fif) and no epochs (-epo.fif, .set).")


def _person_of(path: Path, root: Path) -> str:
    """``sub-…`` in the path, else the name of the file."""
    where = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
    if entity := re.findall(r"(?<![A-Za-z0-9])sub-[A-Za-z0-9]+", where):
        return entity[-1]
    return re.sub(r"([-_](ave|epo|raw|eeg|tfr|psd|spectrum|ica))?(\.[a-z0-9]+)(\.gz)?$", "", path.name, flags=re.I)


def one_person(files: Sequence[Path], root: Path) -> None:
    """Refuse a folder of several people, which would be read as the first of them only."""
    whose = [_person_of(f, root) for f in files]
    if not all(p.lower().startswith("sub-") for p in whose):  # the same number in two folders is two recordings
        whose = [(f.parent / p).relative_to(root).as_posix() for f, p in zip(files, whose)]
    if len(people := list(dict.fromkeys(whose))) > 1:
        raise IngestionValidationError(
            f"{root} holds {len(people)} recordings ({_listed(people, 6)}); bp.load reads one. Choose it with subject= "
            "or pattern=, or read everybody's averages with bp.read_evokeds(folder)."
        )


def _averages_in(path: Path, parts: Mapping[str, str]) -> Iterator[dict[str, Any]]:
    """Condition and average of each row that a file gives."""
    import mne

    if re.search(_ENDINGS[0], path.name, flags=re.IGNORECASE):
        found = [ev for ev in mne.read_evokeds(path, verbose="error") if ev.kind == "average"]
        rows = [(ev.comment or "condition", ev) for ev in found]
    else:
        from ._readers.eeg_io import read_epochs_any

        try:
            epochs = read_epochs_any(path)
        except Exception as exc:
            raise ValueError(f"{path}: not readable as epochs: {exc}") from exc
        rows = [(name, epochs[name].average()) for name in epochs.event_id if len(epochs[name])]
    if "condition" in parts:
        if len(rows) != 1:
            raise ValueError(f"{path} holds {len(rows)} averages, so {{condition}} in the path cannot name them.")
        rows = [(parts["condition"], rows[0][1])]
    for condition, ev in rows:
        yield {"condition": condition, "evoked": ev, "_file": path.as_posix()}


# ---------------------------------------------------------------- the table


def one_name_each(data: Any, kwargs: dict[str, Any], *, joined: bool = False) -> Any:
    """The table with a name for every person: numbers that start again in each group are not the same people.

    ``subject=["group", "id"]`` names people by several columns; a column called ``group`` is used without asking.
    ``joined`` is for figures that join the values of one person.
    """
    from ._render.modalities import subject_column

    who, columns = kwargs.get("subject"), list(data.columns)
    if isinstance(who, (list, tuple)):
        if missing := [c for c in who if c not in columns]:
            raise ValueError(f"Column {missing[0]!r} not found; available: {columns}.")
        parts, note = list(who), None
    else:
        who = subject_column(data, who)
        group = next((c for c in columns if str(c).lower() == "group" and c != who), None)
        if group is None:
            return data
        if who is None:
            if joined and (kwargs.get("x") or kwargs.get("group")) == group:
                raise ValueError("paired joins the values of one person; without subject= nobody is in two groups.")
            return data
        if not data[[who, group]].drop_duplicates()[who].duplicated().any():
            return data
        parts = [group, who]
        note = f"The same {who} in several levels of {group} is taken as different people."
        warnings.warn(
            f"{note} If they are the same people, call the column something other than {group!r}.", stacklevel=4
        )
    out = data.copy()
    out[PERSON] = [" ".join(map(str, row)) for row in zip(*(data[c] for c in parts))]
    kwargs["subject"] = PERSON
    if note:
        out.attrs[NOTE] = note
    return out


def _evoked_column(table: Any) -> str | None:
    if not (hasattr(table, "columns") and hasattr(table, "groupby") and len(table)):
        return None
    return next((c for c in table.columns if table[c].dtype == object and hasattr(table[c].iloc[0], "nave")), None)


def holds_evokeds(data: Any) -> bool:
    """Whether it is a table with a column of ``mne.Evoked``."""
    return _evoked_column(data) is not None


def difference(table: Any, **columns: Sequence[str]) -> Any:
    """First minus second within each person: ``bp.difference(t, condition=("Target", "Standard"))``.

    A table like the one given, so it goes into the same figures; drawn with ``hue="group"`` it shows whether groups
    differ in the effect. People who lack one of the two are left out, and captions name them.
    """
    value = _evoked_column(table)
    if value is None:
        raise TypeError("difference takes a table with a column of mne.Evoked, such as the one of bp.read_evokeds.")
    if len(columns) != 1 or isinstance(two := next(iter(columns.values())), str) or len(two) != 2:
        raise TypeError('difference takes one column and two of its values, such as condition=("Target", "Standard").')
    column, (first, second) = next(iter(columns)), two
    table, options = _chosen(table, {column: [first, second]}), {}
    table = one_name_each(table, options)
    who = options.get("subject") or _named_subject(table)
    keys = [c for c in table.columns if c not in (column, value)]
    rows, lacking = [], {}
    for _, own in table.groupby(keys, sort=False, dropna=False, observed=True):
        person, has = own[who].iloc[0], dict(zip(own[column], own[value]))
        if len(has) < len(own):
            raise ValueError(f"{person} has {own[column].mode().iloc[0]!r} several times.")
        if len(has) < 2:
            lacking[person] = f"no {second if first in has else first}"
            continue
        a, b = _alike([(person, first, has[first]), (person, second, has[second])], None)
        a = a.copy()
        a.data, a.comment = a.data - b.data, f"{first} − {second}"
        rows.append({**own.iloc[0].to_dict(), column: a.comment, value: a})
    if not rows:
        varying = _varying(table, who, [column, value])
        why = f"; {_listed(varying)} differ between its rows" if varying else ""
        raise ValueError(f"Nobody has both {first!r} and {second!r}{why}.")
    out = type(table)(rows, columns=table.columns)
    out.attrs = {**table.attrs, NOTE: " ".join(filter(None, [table.attrs.get(NOTE), _without(lacking)]))}
    return out


def _named_subject(table: Any) -> str:
    who = _subject_column(table)
    if who is None:
        raise ValueError(f"No column names the people; say which with subject=. Columns: {list(table.columns)}.")
    return who


def _without(lacking: Mapping[str, str]) -> str:
    why: dict[str, list[str]] = {}
    for person, reason in lacking.items():
        why.setdefault(reason, []).append(person)
    return " ".join(f"Left out ({reason}): {', '.join(who)}." for reason, who in why.items())


def _varying(table: Any, who: str, but: Sequence[str]) -> list[str]:
    """Columns with several values within one person."""
    rest = [c for c in table.columns if c not in (who, *but)]
    return [c for c in rest if (table.groupby(who)[c].nunique(dropna=False) > 1).any()]


def _chosen(table: Any, wanted: Mapping[str, Any]) -> Any:
    """The rows with these values, and the values in the order given."""
    import pandas as pd

    for column, values in wanted.items():
        if column not in table.columns:
            raise ValueError(f"The table has no column {column!r}; it has {list(table.columns)}.")
        values = list(values) if isinstance(values, (list, tuple)) else [values]
        there = list(dict.fromkeys(table[column]))
        if unknown := [v for v in values if v not in there]:
            raise ValueError(f"{column}={unknown[0]!r}: the table has {there}.")
        table = table[table[column].isin(values)].copy()
        table[column] = pd.Categorical(table[column], values)
    return table


# ---------------------------------------------------------------- the same channels and samples


def _grid(ev: Any) -> tuple[float, float, int]:
    return round(float(ev.info["sfreq"]), 6), round(float(ev.times[0]), 6), len(ev.times)


def _grid_text(grid: tuple[float, float, int]) -> str:
    sfreq, start, n = grid
    return f"{sfreq:g} Hz, {1000 * start:.0f} to {1000 * (start + (n - 1) / sfreq):.0f} ms"


def _alike(averages: Sequence[tuple[str, str, Any]], picks: Any) -> list[Any]:
    """``[(person, condition, Evoked)]`` with the channels most of them have, in one order; who differs is named."""
    evokeds = [ev for *_, ev in averages]
    grid = Counter(map(_grid, evokeds)).most_common(1)[0][0]
    names = list(Counter(tuple(ev.ch_names) for ev in evokeds).most_common(1)[0][0])
    asked = [picks] if isinstance(picks, str) else list(picks or [])
    if any(p in names for p in asked):  # else a channel type
        names = asked
    odd = []
    for person, condition, ev in averages:
        where = f"{person}, {condition}" if condition else person
        if (own := _grid(ev)) != grid:
            odd.append(f"{where}: {_grid_text(own)}, the others {_grid_text(grid)}")
        if lacks := [ch for ch in names if ch not in ev.ch_names]:
            odd.append(f"{where}: no channel {_listed(lacks)}")
        if bad := [ch for ch in names if ch in ev.info["bads"]]:
            odd.append(f"{where}: bad channel {_listed(bad)}")
    if odd:
        raise ValueError(
            f"{'; '.join(odd[:6])}{f'; and {len(odd) - 6} more' if len(odd) > 6 else ''}. Repair them in MNE "
            "(evoked.interpolate_bads(), evoked.resample(...), evoked.crop(...)), choose picks= that everybody has, or "
            "leave the person out."
        )
    return [ev if ev.ch_names == names else ev.copy().reorder_channels(names) for ev in evokeds]


# ---------------------------------------------------------------- into the figures


def for_figure(table: Any, figure: str, options: dict[str, Any]) -> tuple[Any, dict[str, Any], str]:
    """The table as ``{"HC/Target": [Evoked, ...]}``, the arguments that go with it, and what the caption says.

    An argument named like a column, and unlike those of the figure, chooses rows.
    """
    from ._signature import arguments

    options = dict(options)
    if figure not in (*_CURVES, *_MAPS):
        raise TypeError(f"{figure} does not take a table of averages; these do: {', '.join((*_CURVES, *_MAPS))}.")
    if options.get("stat_test") is not None:
        raise ValueError("stat_test= pairs rows of two lists; with a table of people test with your own model.")
    known = arguments(figure)
    table = _chosen(table, {c: options.pop(c) for c in list(options) if c in table.columns and c not in known})
    table = one_name_each(table, options)
    who, value = options.pop("subject", None) or _named_subject(table), _evoked_column(table)
    hue, split, within = (_columns(table, options.pop(a, None), a) for a in ("hue", "split", "within"))
    if hue and figure not in (*_CURVES, "waveform_topomap"):
        raise ValueError(f"{figure} has no colour for hue=; split={hue[0]!r} draws one each.")
    used = [*hue, *(c for c in split if c not in hue)]
    _check_named(table, who, used, value)
    table, lacking = _complete(table, who, used, within) if within else (table, {})
    levels = {c: _levels(table[c], c) for c in used}
    cells = {}
    for cell in product(*levels.values()):
        rows = table[np.logical_and.reduce([table[c] == v for c, v in zip(used, cell)])] if used else table
        if len(rows):
            cells[cell] = dict(zip(rows[who], rows[value]))
    names = {cell: "/".join(levels[c][v] for c, v in zip(used, cell)) or _only_name(table) for cell in cells}
    flat = [(p, names[cell], ev) for cell, has in cells.items() for p, ev in has.items()]
    same = iter(
        _alike(flat, options.get("picks") if figure in ("waveform", "difference") and "inset" not in options else None)
    )
    data: Any = {names[cell]: [next(same) for _ in has] for cell, has in cells.items()}
    if figure == "difference":
        options["_from_table"] = True
    if figure in _MAPS:
        data = {name: mean_evoked(evs, name) for name, evs in data.items()}
        if len(data) == 1 and figure != "waveform_topomap":
            data = next(iter(data.values()))
    places, at = {}, 0  # of the columns in the names, where a level may hold several factors: "Face/Intact"
    for c in used:
        n = next(iter(levels[c].values())).count("/") + 1
        places[c] = tuple(range(at, at + n))
        at += n
    if split and not (figure == "topomap" and options.get("windows") is not None):  # maps of a window name every cell
        options["split"] = tuple(i for c in split for i in places[c])
    if within:
        options["within"] = tuple(i for c in within for i in places[c])
    about = ["Every person counts once in a mean.", _n_text(cells, used, levels), _without(lacking)]
    return data, options, " ".join(filter(None, [table.attrs.get(NOTE), *about]))


def _columns(table: Any, wanted: Any, arg: str) -> list[str]:
    wanted = [] if wanted is None else [wanted] if isinstance(wanted, (str, bool)) else list(wanted)
    for c in wanted:
        if c not in table.columns:
            raise ValueError(f"{arg}={c!r}: name a column of the table, which has {list(table.columns)}.")
    return wanted


def _only_name(table: Any) -> str:
    return str(table["condition"].iloc[0]) if "condition" in table and table["condition"].nunique() == 1 else "mean"


def _levels(column: Any, name: str) -> dict[Any, str]:
    """The values in their order and how the figure names them; ``/`` separates factors only if every value has it."""
    if column.isna().any():
        raise ValueError(f"{int(column.isna().sum())} rows have no {name}; leave them out or fill them in.")
    order = getattr(column, "cat", None)
    there = [v for v in order.categories if (column == v).any()] if order is not None else list(dict.fromkeys(column))
    factors = len({str(v).count("/") for v in there}) == 1
    return {v: str(v) if factors else str(v).replace("/", "∕") for v in there}


def _check_named(table: Any, who: str, used: Sequence[str], value: str) -> None:
    """Refuse a mean over what nobody said: several rows of one person, or several groups."""
    if table.duplicated([who, *used]).any():
        over = _varying(table, who, [*used, value])
        if not over:
            row = table[table.duplicated([who, *used])].iloc[0]
            raise ValueError(f"{row[who]} has several rows for {_listed(row[c] for c in used) or 'one curve'}.")
    else:
        over = [c for c in table if str(c).lower() == "group" and c not in used and table[c].nunique() > 1]
    if over:
        c = over[0]
        one = next(iter(dict.fromkeys(table[c])))
        raise ValueError(
            f"{c} has {table[c].nunique()} values ({_listed(dict.fromkeys(table[c]), 4)}): draw them with hue={c!r} or "
            f"split={c!r}, or keep one with {c}={one!r}."
        )


def _complete(table: Any, who: str, used: Sequence[str], within: Sequence[str]) -> tuple[Any, dict[str, str]]:
    """Only people with every level of the ``within`` columns, always in the same order, and what the others lack."""
    if unused := [c for c in within if c not in used]:
        raise ValueError(f"within={unused[0]!r} must also be in hue= or split=.")
    between = [c for c in used if c not in within]
    lacking = {}
    for _, block in table.groupby(between, observed=True) if between else [(None, table)]:
        levels = block[within].drop_duplicates()
        for person, own in block.groupby(who, observed=True):
            if len(own) < len(levels):
                missing = levels.merge(own[within], how="left", indicator=True).query("_merge == 'left_only'")
                lacking[person] = "no " + _listed(" ".join(map(str, row[:-1])) for row in missing.values)
        if len(levels) < 2 or block[who].isin(lacking).all():
            raise ValueError(f"within={within[0]!r}: nobody has several values of it, so nothing varies within people.")
    return table[~table[who].isin(lacking)].sort_values(who, kind="stable"), lacking


def _n_text(cells: Mapping[tuple, Mapping[str, Any]], used: Sequence[str], levels: Mapping[str, dict]) -> str:
    """n of every curve; once for all if they are the same people, by one column if that says who it is."""
    people = {cell: frozenset(has) for cell, has in cells.items()}
    if len(set(people.values())) == 1:
        return f"n = {len(next(iter(people.values())))}."
    for i, c in enumerate(used):
        by: dict[Any, set] = {}
        for cell, who in people.items():
            by.setdefault(cell[i], set()).add(who)
        if all(len(sets) == 1 for sets in by.values()):
            return f"n = {'; '.join(f'{len(next(iter(s)))} ({levels[c][v]})' for v, s in by.items())}."
    named = (f"{len(who)} ({', '.join(levels[c][v] for c, v in zip(used, cell))})" for cell, who in people.items())
    return f"n = {'; '.join(named)}."


def drawn_from(table: Any, figure: str, draw: Callable[..., Any], rest: Sequence[Any], options: dict[str, Any]) -> Any:
    """The figure of a table of averages, its caption with the people."""
    save, own = options.pop("save", None), options.pop("caption", None)
    data, options, about = for_figure(table, figure, options)
    disp = draw(data, *rest, **options)
    if not hasattr(disp, "caption"):  # an animation gives the path of its file
        return disp
    said = [s for s in re.findall(r".+?[.](?= |$)", disp.caption() or "") if not re.match(r"\s*([^.:]+: )?n = ", s)]
    disp.caption(own or " ".join([*(s.strip() for s in said), about]))
    if save is not None:
        from ._pipeline import apply_post_plot_options

        apply_post_plot_options(disp, {"save": save})
    return disp
