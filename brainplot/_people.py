"""Averages of many people as one table: a row per person and condition, with the ``mne.Evoked`` in a column.

``bp.load`` puts the table together, and the figures take it with the names of its columns: ``hue="condition"``
is the colour, ``split="group"`` a panel each, ``condition="Target"`` keeps those rows. Without them conditions get colours
and groups a panel each. A person without a group or with other channels is an error that says which.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import product
import os
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np

from ._inputs import mean_evoked
from ._namespace import caller_level
from ._readers.validation import IngestionValidationError

__all__ = [
    "NOTE",
    "amplitude",
    "contra_ipsi",
    "difference",
    "drawn_from",
    "for_figure",
    "holds_evokeds",
    "one_name_each",
    "one_person",
    "read_evokeds",
    "average",
]

NOTE = "brainplot_note"
_COMPARED = "brainplot_compared"  # the processing of these averages was compared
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


def read_evokeds(
    path: str | os.PathLike[str], groups: Any = None, *, exclude: Iterable[Any] = (), keep_marked: bool = False
) -> Any:
    """Read everybody's averages into one table: ``subject``, ``group``, ``condition``, ``evoked``.

    The table is an ordinary ``pandas.DataFrame``; add columns to it, or build one yourself.

    Parameters
    ----------
    path : path
        A folder with a file per person (``-ave.fif``, else ``-epo.fif`` or epoched ``.set``, averaged per event), one
        such file, or a path that says what its parts mean: ``"data/{group}/{subject}-ave.fif"``,
        ``"{subject}_{condition}-ave.fif"``. Every name in braces becomes a column.
    groups : mapping | path | DataFrame | None, optional
        Who is in which group: ``{"HC": range(1, 23), "AD": ["sub-23", ...]}``, or a table with a row per person such
        as ``participants.tsv``, all of whose columns are kept. ``1`` finds ``sub-01``.
    exclude : iterable, optional
        People to leave out.
    keep_marked : bool
        Average also the epochs that EEGLAB or ERPLAB marked for rejection but left in the ``.set`` file.
    """
    warnings.warn(
        "bp.read_evokeds is deprecated. Use bp.load(path), then bp.average(data) for epochs.",
        DeprecationWarning,
        stacklevel=2,
    )
    files = _by_template(str(path)) if "{" in str(path) else _by_folder(Path(path))
    table = _read_people(path, files, groups, exclude, dict(keep_marked=keep_marked))
    return table if "evoked" in table else average(table)


def average(data: Any) -> Any:
    """Average each person's epochs separately by event type.

    Parameters
    ----------
    data : pandas.DataFrame
        Table from bp.load with a subject and an epochs column.

    Returns
    -------
    pandas.DataFrame
        One evoked per person and condition, preserving row order and other columns.
        A condition without trials is left out and named. As in MNE, EOG channels are not averaged.

    Examples
    --------
    >>> import brainplot as bp
    >>> import mne, pandas as pd, numpy as np
    >>> info = mne.create_info(["Cz"], 100, "eeg")
    >>> ep = mne.EpochsArray(np.zeros((2, 1, 10)), info, verbose=False)
    >>> data = pd.DataFrame({"subject": ["01"], "epochs": [ep]})
    >>> bp.average(data).evoked.iloc[0].nave
    1 person; condition: 1
    2
    """
    import mne
    import pandas as pd

    if isinstance(data, mne.BaseEpochs):
        raise TypeError("For one person use epochs.average(by_event_type=True).")
    if holds_evokeds(data):
        raise TypeError("These are already averages. Pass data directly to bp.erp.waveform(data).")
    if not isinstance(data, pd.DataFrame) or not {"subject", "epochs"} <= set(data):
        raise TypeError("Use bp.average(data) with a table of epochs from bp.load.")
    rows = []
    wanted = []
    for row in data.to_dict("records"):
        ep = row.pop("epochs")
        if not len(ep):
            raise ValueError(f"{row['subject']} has no epochs left; leave this person out with exclude=.")
        bins = [c for c in ep.metadata if c.startswith("ERPLAB: ")] if ep.metadata is not None else []
        if "condition" in row:
            averages = [ep.average()]
            averages[0].comment = row["condition"]
        else:
            # by number: average(by_event_type=True) would count Face/Happy as Face too
            which = (
                {c.removeprefix("ERPLAB: "): ep.metadata[c].to_numpy() for c in bins}
                if bins
                else {name: ep.events[:, 2] == code for name, code in ep.event_id.items()}
            )
            wanted.extend(which)
            averages = []
            for name, mask in which.items():
                if mask.any():
                    averages.append(ep[mask].average())
                    averages[-1].comment = name
        averages = [ev for ev in averages if ev.nave]
        rows.extend({**row, "condition": ev.comment, "evoked": ev} for ev in averages)
    table = pd.DataFrame(rows)
    print(_summary(table, named_people=True, wanted=wanted))
    return table


def _read_people(path, files, groups, exclude, options):
    import pandas as pd
    from ._load import _one, _level

    people = None if groups is None else _people(groups)
    known = [] if people is None else list(people["subject"])
    skip = {_plain(p) for p in exclude}
    if unknown := skip - {_plain(p) for p in [*(f["subject"] for f in files.values()), *known]}:
        raise ValueError(f"exclude: nobody is called {_listed(sorted(unknown))}.")
    files = {f: parts for f, parts in files.items() if _plain(parts["subject"]) not in skip}
    if not files:
        raise ValueError(f"{path}: everybody is excluded.")
    quiet = options.get("quiet", False)
    rows = []
    first = next(iter(files))
    has_set = any(f.suffix.lower() == ".set" for f in files)
    kind = None
    for f, parts in files.items():
        own = options
        if has_set and f.suffix.lower() != ".set":
            own = {**options, "keep_marked": False}  # only the .set files of a mixed folder hold marks
        data = _one(f, **{**own, "quiet": True})
        current = _level(data)
        if kind and current != kind:
            raise ValueError(f"Mixed levels: {first} holds {kind}, {f} holds {current}.")
        kind = current
        meta = {**parts, "_file": str(f)}
        if kind == "evoked":
            data = [ev for ev in data if ev.kind == "average"]  # not the standard errors beside them
            if "condition" in parts and len(data) != 1:
                raise ValueError(f"{f} holds {len(data)} averages, so {{condition}} in the path cannot name them.")
            for ev in data:
                ev.comment = parts.get("condition", ev.comment or "condition")
                rows.append({**meta, "condition": ev.comment, "evoked": ev})
        elif kind in ("epochs", "raw"):
            rows.append({**meta, kind: data})
        else:
            raise ValueError(f"{f}: expected raw, epochs or averages, got {kind}.")
    table = _numbered_per_group(pd.DataFrame(rows))
    if people is not None:
        table = _with_people(table, people[[_plain(p) not in skip for p in people["subject"]]])
    columns = [c for c in table.columns if c not in ("subject", "condition", kind, "_file")]
    keys = ["subject", *columns] + (["condition"] if "condition" in table else [])
    if (again := table.duplicated(keys)).any():
        row = table[again].iloc[0]
        both = table[(table[keys] == row[keys]).all(axis=1)]["_file"]
        raise ValueError(
            f"{row['subject']} has {row.get('condition', kind)!r} twice: {_listed(dict.fromkeys(both))}. Say what the parts of the "
            'path mean, such as "data/{group}/{subject}-ave.fif" or "{subject}/{session}/erp-ave.fif".'
        )
    table = table[[*keys, kind]].reset_index(drop=True)
    summary = (
        _summary(table, named_people=("{" in str(path) or groups is not None))
        if "condition" in table
        else f"{table.subject.nunique()} people; {kind}"
    )
    if kind == "epochs":
        marked = sum(ep.drop_log.count(("EEGLAB",)) for ep in table.epochs)
        if marked:
            summary += f"; {marked} of {marked + sum(map(len, table.epochs))} epochs are marked for rejection and left out (keep_marked=True keeps them)"
    if not quiet:
        print(summary)
    return table


def _summary(table: Any, *, named_people: bool = False, wanted: Iterable[str] = ()) -> str:
    who = table.drop_duplicates("subject")
    counts = who["group"].value_counts(sort=False) if "group" in table else {}
    n = len(who)
    is_people = named_people or all(str(s).lower().startswith("sub-") for s in who["subject"])
    unit = ("person" if n == 1 else "people") if is_people else ("file" if n == 1 else "files")
    head = ", ".join(f"{g} {c}" for g, c in counts.items()) or f"{n} {unit}"
    conditions = list(dict.fromkeys(table["condition"]))
    out = f"{head}; condition: {_listed(repr(c) if ',' in str(c) else c for c in conditions)}"
    for c in dict.fromkeys([*conditions, *wanted]):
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
    """All averages below the folder, or one file itself."""
    if root.is_file():
        return {root: {"subject": _person_of(root, None)}}
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder.")
    there = [p for p in sorted(root.rglob("*")) if p.is_file() and not p.name.startswith(".")]
    for ending in _ENDINGS:
        if found := [p for p in there if re.search(ending, p.name, flags=re.IGNORECASE)]:
            return {p: {"subject": _person_of(p, root)} for p in found}
    raise ValueError(f"{root} holds no averages (-ave.fif) and no epochs (-epo.fif, .set).")


def _person_of(path: Path, root: Path | None) -> str:
    """``sub-…`` in the path, else the name of the file."""
    where = (
        path.as_posix()
        if root is None
        else (path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name)
    )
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
            "or pattern=, or read everybody's averages with bp.load(folder)."
        )


# ---------------------------------------------------------------- the table


def one_name_each(data: Any, kwargs: dict[str, Any], *, joined: bool = False) -> Any:
    """The table with a name for every person: numbers that start again in each group are not the same people.

    ``subject=["group", "id"]`` names people by several columns; a column called ``group`` is used without asking.
    ``joined`` is for figures that join the values of one person.
    """
    from ._namespace import caller_level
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
            f"{note} If they are the same people, call the column something other than {group!r}.",
            stacklevel=caller_level(),
        )
    out = data.copy()
    rows = [tuple(map(str, row)) for row in zip(*(data[c] for c in parts))]
    names = {row: " ".join(row) for row in rows}
    if len(set(names.values())) < len(names):  # "New York" + "1" and "New" + "York 1"
        names = {row: repr(row) for row in rows}
    out[PERSON] = [names[row] for row in rows]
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


def _is_evoked(obj: Any) -> bool:
    return (type(obj).__module__ or "").split(".", 1)[0] == "mne" and "Evoked" in type(obj).__name__


def _normalize_lateral_pairs(picks: Any) -> list[tuple[str, str]]:
    """Validate ``picks`` as a ``(left, right)`` electrode pair or a sequence of such pairs."""
    if isinstance(picks, (str, bytes)) or not isinstance(picks, Sequence) or not picks:
        raise TypeError(
            f"bp.contra_ipsi(): picks must be a (left, right) pair such as ('PO7', 'PO8') or a list of pairs; got {picks!r}."
        )
    raw = [picks] if len(picks) == 2 and all(isinstance(x, str) for x in picks) else list(picks)
    pairs: list[tuple[str, str]] = []
    for item in raw:
        if (
            isinstance(item, (str, bytes))
            or not isinstance(item, Sequence)
            or len(item) != 2
            or not all(isinstance(ch, str) and ch for ch in item)
        ):
            raise TypeError(f"bp.contra_ipsi(): each pair in picks must be two electrode names; got {item!r}.")
        left_ch, right_ch = item
        if left_ch == right_ch or (left_ch, right_ch) in pairs:
            raise ValueError(f"bp.contra_ipsi(): invalid or duplicate pair ({left_ch!r}, {right_ch!r}).")
        m_l, m_r = re.search(r"(\d+)$", left_ch), re.search(r"(\d+)$", right_ch)
        n_l, n_r = (int(m_l.group(1)) if m_l else None), (int(m_r.group(1)) if m_r else None)
        if (n_l is not None and n_l % 2 == 0) or (n_r is not None and n_r % 2 == 1):
            hint = (
                f"write ({right_ch!r}, {left_ch!r})"
                if (n_l is not None and n_r is not None and n_l % 2 == 0 and n_r % 2 == 1)
                else "put odd (left) first and even (right) second"
            )
            raise ValueError(
                f"bp.contra_ipsi(): pair ({left_ch!r}, {right_ch!r}) is in the wrong order (odd = left, even = right); {hint}."
            )
        pairs.append((left_ch, right_ch))
    return pairs


def contra_ipsi(
    left: Any,
    right: Any,
    picks: tuple[str, str] | Sequence[tuple[str, str]] = ("PO7", "PO8"),
) -> dict[str, Any]:
    """Contralateral and ipsilateral averages from left- and right-sided stimuli or responses.

    For lateralised components such as N2pc, SPCN, CDA and LRP. Returns ``{"Contralateral": ..., "Ipsilateral": ...}``
    as one :class:`mne.Evoked` each (for single-Evoked input) or a list of one per person (for any iterable such as a
    list, tuple, array, or :class:`pandas.Series`). When passing columns cut from a table, ``left`` and ``right`` must
    be in the same person order; brainplot cannot verify subject identity from a bare Series. Each pair becomes one
    channel named ``"left/right"`` (e.g. ``"PO7/PO8"``) with no scalp position.

    Parameters
    ----------
    left : mne.Evoked | iterable of mne.Evoked
        Average(s) for the stimulus (or responding hand) on the left.
    right : mne.Evoked | iterable of mne.Evoked
        Average(s) for the stimulus (or responding hand) on the right, in the same person order as ``left``.
    picks : (str, str) | sequence of (str, str), default ("PO7", "PO8")
        One ``(left_electrode, right_electrode)`` pair or a list of pairs. Odd numbers are left, even numbers right.

    Returns
    -------
    dict[str, mne.Evoked | list[mne.Evoked]]
        ``{"Contralateral": ..., "Ipsilateral": ...}`` preserving ``baseline`` and filter cut-offs when all inputs agree.
    """
    import mne

    pairs = _normalize_lateral_pairs(picks)
    is_iter = lambda x: isinstance(x, Iterable) and not isinstance(x, (str, bytes, Mapping))
    if _is_evoked(left) and _is_evoked(right):
        single, left_list, right_list = True, [left], [right]
    elif is_iter(left) and is_iter(right):
        single, left_list, right_list = False, list(left), list(right)
        if not left_list or len(left_list) != len(right_list):
            raise ValueError(
                f"bp.contra_ipsi(): left has {len(left_list)} subjects and right has {len(right_list)}; "
                "pass non-empty iterables of the same length in the same person order."
            )
        if not all(_is_evoked(ev) for ev in (*left_list, *right_list)):
            raise TypeError("bp.contra_ipsi(): every element of left and right must be an mne.Evoked.")
    else:
        raise TypeError(
            "bp.contra_ipsi(): left and right must both be mne.Evoked or both be iterables of mne.Evoked "
            f"(e.g. list or pandas Series); got {type(left).__name__} and {type(right).__name__}."
        )

    ref = left_list[0]
    ref_chs, ref_times = list(ref.ch_names), np.asarray(ref.times, dtype=float)
    needed = list(dict.fromkeys(ch for pair in pairs for ch in pair))
    if missing := [ch for ch in needed if ch not in ref_chs]:
        raise ValueError(
            f"bp.contra_ipsi(): electrode(s) {_listed(missing)} not found; available channels: {_listed(ref_chs)}."
        )

    all_evs = (*left_list, *right_list)
    for ev in all_evs:
        if list(ev.ch_names) != ref_chs:
            raise ValueError("bp.contra_ipsi(): channels or channel order differ across inputs; align channels first.")
        ev_t = np.asarray(ev.times, dtype=float)
        if ev_t.shape != ref_times.shape or not np.allclose(ev_t, ref_times, rtol=0, atol=1e-9):
            raise ValueError("bp.contra_ipsi(): time grids differ across inputs; resample or crop to one grid.")
        if bad := [ch for ch in needed if ch in (ev.info.get("bads") or ())]:
            raise ValueError(
                f"bp.contra_ipsi(): picked electrode(s) {_listed(bad)} are marked bad; run ev.interpolate_bads() first."
            )

    info = mne.create_info([f"{l}/{r}" for l, r in pairs], float(ref.info["sfreq"]), "eeg", verbose="ERROR")
    for key in ("highpass", "lowpass"):
        vals = {ev.info.get(key) for ev in all_evs}
        if len(vals) == 1 and (val := next(iter(vals))) is not None:
            with info._unlock():
                info[key] = val
    baselines = {getattr(ev, "baseline", None) for ev in all_evs}
    common_baseline = next(iter(baselines)) if len(baselines) == 1 else None

    l_idx = [ref_chs.index(l) for l, _ in pairs]
    r_idx = [ref_chs.index(r) for _, r in pairs]
    contra_out, ipsi_out = [], []
    for ev_l, ev_r in zip(left_list, right_list):
        d_l, d_r = np.asarray(ev_l.data, dtype=float), np.asarray(ev_r.data, dtype=float)
        nave = max(1, int(round(float(getattr(ev_l, "nave", 1)) + float(getattr(ev_r, "nave", 1)))))
        for out_list, arr, label in (
            (contra_out, 0.5 * (d_l[r_idx] + d_r[l_idx]), "Contralateral"),
            (ipsi_out, 0.5 * (d_l[l_idx] + d_r[r_idx]), "Ipsilateral"),
        ):
            ev_new = mne.EvokedArray(
                arr, info.copy(), tmin=float(ref_times[0]), comment=label, nave=nave, verbose="ERROR"
            )
            if common_baseline is not None:
                ev_new.baseline = common_baseline
            out_list.append(ev_new)

    return (
        {"Contralateral": contra_out[0], "Ipsilateral": ipsi_out[0]}
        if single
        else {"Contralateral": contra_out, "Ipsilateral": ipsi_out}
    )


def amplitude(table: Any, window: tuple[float, float], picks: str | Sequence[str]) -> Any:
    """Mean EEG amplitude in µV for each person and condition.

    Parameters
    ----------
    table : pandas.DataFrame
        One Evoked per person and condition, as returned by
        :func:`load` or :func:`difference`.
    window : tuple of float
        Start and end in seconds. MNE crop includes the nearest sample at
        both ends, using each recording's own sampling rate. A window that
        reaches a sample or more past the data of anybody is refused.
    picks : str or list of str
        EEG electrodes to average, the same for everybody. Marked bad
        electrodes are refused.

    Returns
    -------
    pandas.DataFrame
        A new table in the original order with the Evoked column replaced
        by ``amplitude``. Other columns and the index are unchanged.

    Examples
    --------
    >>> import brainplot as bp
    >>> table = bp.datasets.n170()
    >>> gap = bp.difference(table, condition=("Face", "Car"))
    >>> scores = bp.amplitude(gap, (0.11, 0.15), ["PO7", "PO8", "P7", "P8"])
    """
    from ._masks import validate_picks
    from .compute import _resolve_time_mask

    value = _evoked_column(table)
    if value is None or "condition" not in table:
        raise TypeError("amplitude takes a table with a condition and an Evoked per person, as in bp.load.")
    if "amplitude" in table:
        raise ValueError("The table already has an amplitude column.")
    options = {}
    people = one_name_each(table, options)
    who = options.get("subject") or _named_subject(people)
    if people.duplicated([who, "condition"]).any():
        raise ValueError("Select just one Evoked per person and condition.")
    if picks is None or not len(picks):
        raise ValueError("picks must name at least one EEG electrode.")
    scores = []
    used = {}
    for person, ev in zip(people[who], people[value]):
        validate_picks(ev, picks, caller="bp.amplitude")
        mask, start, end = _resolve_time_mask(ev.times, window, allow_none=False, name="window")
        if max(ev.times[0] - start, end - ev.times[-1]) * ev.info["sfreq"] > 1 - 1e-6:
            raise ValueError(
                f"{person}: the data run from {ev.times[0]:.4g} to {ev.times[-1]:.4g} s, "
                f"the window from {start:g} to {end:g} s. Use a window that everybody's data cover."
            )
        times = ev.times[mask]
        selected = ev.copy().crop(times[0], times[-1]).pick(picks, exclude=[])
        if selected.info["bads"]:
            raise ValueError(f"{person}: marked bad electrode(s): {_listed(selected.info['bads'])}.")
        if set(selected.get_channel_types()) != {"eeg"}:
            raise ValueError(f"{person}: picks must contain only EEG electrodes.")
        if not np.isfinite(selected.data).all():
            raise ValueError(f"{person}: non-finite data in the selected electrodes and window.")
        scores.append(selected.get_data(units="uV").mean())
        used.setdefault(person, []).append(selected.ch_names)
    everything = dict.fromkeys(ch for rows in used.values() for names in rows for ch in names)
    lacks = {p: [ch for ch in everything if any(ch not in names for names in rows)] for p, rows in used.items()}
    if lacks := [f"{p} lacks {_listed(chs)}" for p, chs in lacks.items() if chs]:
        raise ValueError(
            f"picks={picks!r} is not the same electrodes for everybody: {'; '.join(lacks)}. "
            "Name electrodes that everybody has, or interpolate the missing ones first."
        )
    result = table.rename(columns={value: "amplitude"})
    result["amplitude"] = scores
    return result


def difference(table: Any, **columns: Sequence[str]) -> Any:
    """First minus second within each person: ``bp.difference(t, condition=("Target", "Standard"))``.

    A table like the one given, so it goes into the same figures; drawn with ``hue="group"`` it shows whether groups
    differ in the effect. People who lack one of the two are left out, and captions name them.
    """
    value = _evoked_column(table)
    if value is None:
        raise TypeError("difference takes a table with a column of mne.Evoked, such as the one of bp.load.")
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
    # the differences keep only the settings of the first condition
    averages = [(str(p), str(c), ev) for p, c, ev in zip(table[who], table[column], table[value])]
    said = _doubts(_unlike(averages))
    out.attrs = {**table.attrs, _COMPARED: True}
    out.attrs[NOTE] = " ".join(filter(None, [table.attrs.get(NOTE), said, _without(lacking)]))
    return out


def _with_difference(table: Any, options: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """The table with the difference taken, and ``options`` that name it."""
    table, taken = _take_difference(table)
    if taken is None:
        return table, options
    label = f"{taken} (µV)" if len(taken) <= 28 else "Difference (µV)"
    return table, {"ylabel": label, "_chosen": {"_difference": taken}, **options}


def _take_difference(table: Any) -> tuple[Any, str | None]:
    """First minus second of the two conditions, or of the factor with two levels; a table of differences as it is."""
    from ._design import factors_of

    if "condition" not in table or any(
        " − " in str(v) for c in table if table[c].dtype.kind in "OSUT" for v in table[c].unique()
    ):
        return table, None
    names = list(dict.fromkeys(table["condition"].astype(str)))
    if len(names) == 2:
        levels = [n.split("/") for n in names]
        own = [[p for p in a if p not in b] or a for a, b in (levels, levels[::-1])]  # "Face/Old", "Face/Young"
        return difference(table, condition=names), " − ".join("/".join(p) for p in own)
    parts = dict(zip(names, factors_of(names) or ()))
    two = [i for i, levels in enumerate(zip(*parts.values())) if len(set(levels)) == 2]
    if len(names) < 2:
        warnings.warn(
            f"erp.difference got one condition, {names[0]!r}, and draws it as it is: it has to be a difference already.",
            stacklevel=caller_level(),
        )
        return table, None
    if not two:
        raise ValueError(
            f"erp.difference shows one condition minus another; the table has {len(names)}. Choose two with "
            f"bp.difference(table, condition=({names[0]!r}, {names[1]!r}))."
        )
    pair = list(dict.fromkeys(p[two[-1]] for p in parts.values()))
    rest = {n: "/".join(v for i, v in enumerate(p) if i != two[-1]) for n, p in parts.items()}
    apart = table.assign(
        condition=table["condition"].astype(str).map(rest),
        _level=table["condition"].astype(str).map({n: p[two[-1]] for n, p in parts.items()}),
    )
    return difference(apart, _level=pair).drop(columns="_level"), " − ".join(pair)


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


_FLAT_V = 1e-12  # peak to peak, in volts; no living electrode is as quiet


def _processing(ev: Any) -> dict[str, str]:
    """What the file says about filter, baseline and reference; averages that differ in it should not be averaged."""
    info = ev.info
    low, high = float(info["highpass"] or 0), float(info["lowpass"] or np.inf)
    return {
        "high-pass filter": f"{low:g} Hz" if low else "none",
        "low-pass filter": f"{high:g} Hz" if high < info["sfreq"] / 2 - 1e-6 else "none",
        "baseline": "none" if ev.baseline is None else "{:.0f} to {:.0f} ms".format(*(1000 * b for b in ev.baseline)),
        "reference": "set in MNE" if info["custom_ref_applied"] else "as recorded",
    }


def _some(names: Iterable[str]) -> str:
    names = list(dict.fromkeys(names))
    return "; ".join(names[:3]) + (f"; and {len(names) - 3} more" if len(names) > 3 else "")


def _unlike(averages: Sequence[tuple[str, str, Any]], table: Any = None) -> list[str]:
    """A sentence for each processing step that is not the same in all ``(person, condition, Evoked)`` of ``table``."""
    if table is not None and table.attrs.get(_COMPARED):
        return []
    where = [", ".join(filter(None, (person, condition))) for person, condition, _ in averages]
    steps, said = [_processing(ev) for *_, ev in averages], []
    for step in steps[0] if steps else ():
        most = Counter(s[step] for s in steps).most_common(1)[0][0]
        if odd := [f"{w}: {s[step]}" for w, s in zip(where, steps) if s[step] != most]:
            said.append(f"The {step} is not the same in all averages: {most}, but {_some(odd)}.")
    return said


def _flat(averages: Sequence[tuple[str, str, Any]], picks: Any) -> list[str]:
    """A sentence naming the channels that do not change over time, of those drawn."""
    found: dict[str, list[str]] = {}
    for person, condition, ev in averages:
        asked = {p for v in (picks.values() if isinstance(picks, Mapping) else [picks]) for p in np.ravel(v)}
        drawn = asked & set(ev.ch_names) or set(ev.ch_names)
        for name, span in zip(ev.ch_names, np.ptp(ev.data, axis=1)):
            if span < _FLAT_V and name in drawn - set(ev.info["bads"]):
                found.setdefault(name, []).append(", ".join(filter(None, (person, condition))))
    alike: dict[tuple[str, ...], list[str]] = {}
    for name, where in found.items():
        alike.setdefault(tuple(where), []).append(name)
    return [
        f"{_listed(names)} {'is' if len(names) == 1 else 'are'} flat{f' in {_some(where)}' if any(where) else ''}: "
        "the reference, or a dead electrode to interpolate."
        for where, names in alike.items()
    ]


def _doubts(said: Sequence[str]) -> str:
    """Warn about each sentence at the caller; together they go into the caption."""
    for sentence in said:
        warnings.warn(sentence, stacklevel=caller_level())
    return " ".join(said)


def check_averages(data: Any, options: dict[str, Any]) -> bool:
    """Warn about flat channels and unlike processing in ``Evoked`` or ``{condition: [Evoked, ...]}``.

    Not for what was checked before (``_checked``), nor inside a figure being drawn. Says whether it found averages.
    """
    from ._parts import drawing

    averages = []
    for name, value in data.items() if isinstance(data, Mapping) else [("", data)]:
        several = isinstance(value, (list, tuple))
        for i, ev in enumerate(value if several else [value], start=1):
            if _is_evoked(ev):
                averages.append((f"number {i}" if several else "", str(name), ev))
    if not options.pop("_checked", False) and not drawing():
        _doubts([*_unlike(averages), *_flat(averages, options.get("picks"))])
    return bool(averages)


def _alike(averages: Sequence[tuple[str, str, Any]], picks: Any, *, caller: str = "bp.erp.waveform") -> list[Any]:
    """``[(person, condition, Evoked)]`` with the channels most of them have, in one order; who differs is named."""
    from ._masks import validate_picks

    evokeds = [ev for *_, ev in averages]
    if picks is not None and evokeds:
        validate_picks(evokeds[0], picks, caller=caller)
    grid = Counter(map(_grid, evokeds)).most_common(1)[0][0]
    names = list(Counter(tuple(ev.ch_names) for ev in evokeds).most_common(1)[0][0])
    if isinstance(picks, Mapping):
        asked = [ch for v in picks.values() for ch in ([v] if isinstance(v, str) else list(v))]
    else:
        asked = [picks] if isinstance(picks, str) else list(picks or [])
    if any(p in names for p in asked):  # else a channel type
        names = list(dict.fromkeys(asked))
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


def _pop_role_columns(table: Any, options: dict[str, Any]) -> tuple[list[str], list[str], list[str], bool, bool]:
    """Pop ``hue``, ``split``, ``within`` from *options*, tracking explicit no-split / no-hue requests."""
    from ._auto import is_off

    hue_raw = options.pop("hue", "auto")
    split_raw = options.pop("split", "auto")
    within_raw = options.pop("within", None)
    hue_off = hue_raw != "auto" and is_off(hue_raw)
    split_off = split_raw != "auto" and is_off(split_raw)
    hue = [] if (hue_raw == "auto" or hue_off) else _columns(table, hue_raw, "hue")
    split = [] if (split_raw == "auto" or split_off) else _columns(table, split_raw, "split")
    within = _columns(table, within_raw, "within")
    return hue, split, within, split_off, hue_off


def for_figure(
    table: Any, figure: str, options: dict[str, Any], *, whole: bool = True
) -> tuple[Any, dict[str, Any], str]:
    """The table as ``{"HC/Target": [Evoked, ...]}``, the arguments that go with it, and what the caption says.

    An argument named like a column, and unlike those of the figure, chooses rows. ``whole`` is False for one panel of
    a figure, which cannot be split.
    """
    from ._signature import arguments

    options = dict(options)
    if figure not in (*_CURVES, *_MAPS, "waveform_topomap_bar"):
        raise TypeError(
            f"{figure} does not take a table of averages; these do: {', '.join((*_CURVES, *_MAPS, 'waveform_topomap_bar'))}."
        )
    if options.get("stat_test") is not None:
        raise ValueError("stat_test= pairs rows of two lists; with a table of people test with your own model.")
    known = arguments(figure) | {"order", "labels"}
    table = _chosen(table, {c: options.pop(c) for c in list(options) if c in table.columns and c not in known})
    if figure == "difference":
        table, options = _with_difference(table, options)
    table = one_name_each(table, options)
    who, value = options.pop("subject", None) or _named_subject(table), _evoked_column(table)
    hue, split, within, split_off, hue_off = _pop_role_columns(table, options)
    ways = ("hue", "split") if figure in (*_CURVES, "waveform_topomap", "waveform_topomap_bar") else ("split",)
    if hue and "hue" not in ways:
        raise ValueError(f"{figure} has no colour for hue=; split={hue[0]!r} draws one each.")
    used = _chosen_by_itself(table, who, value, figure, options, hue, split, ways, whole, split_off, hue_off)
    _check_named(table, who, used, value, ways, split_off=split_off)
    table, lacking = _complete(table, who, used, within) if within else (table, {})
    levels = {c: _levels(table[c], c) for c in used}
    cells = {}
    for cell in product(*levels.values()):
        rows = table[np.logical_and.reduce([table[c] == v for c, v in zip(used, cell)])] if used else table
        if len(rows):
            cells[cell] = dict(zip(rows[who], rows[value]))
    names = {cell: "/".join(levels[c][v] for c, v in zip(used, cell)) or _only_name(table) for cell in cells}
    flat = [(p, names[cell], ev) for cell, has in cells.items() for p, ev in has.items()]
    said = _doubts([*_unlike(flat, table), *_flat(flat, options.get("picks"))])
    options["_checked"] = True
    same = iter(
        _alike(
            flat,
            options.get("picks") if figure in ("waveform", "difference") and "inset" not in options else None,
            caller=f"bp.erp.{figure}",
        )
    )
    data: Any = {names[cell]: [next(same) for _ in has] for cell, has in cells.items()}
    if figure == "difference":
        options["_from_table"] = True
    if figure in _MAPS:
        if not {"error", "method"} & set(options):  # the spread over people needs every one of them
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
    return data, options, " ".join(filter(None, [table.attrs.get(NOTE), said, *about]))


def _chosen_by_itself(
    table, who, value, figure, options, hue, split, ways, whole, split_off=False, hue_off=False
) -> list[str]:
    """Fill ``hue``, ``split``, ``picks`` and ``windows`` where they are open; the columns the figure shows."""
    from ._auto import eeg_defaults

    whole = whole and options.get("ax") is None and options.get("subfig") is None
    filled = _fill(
        table,
        who,
        value,
        hue,
        split,
        ways if whole or figure == "topomap" else ways[:1],
        split_off=split_off,
        hue_off=hue_off,
    )
    eeg_defaults(figure, list(table[value]), options, whole=whole)
    if filled:
        options["_chosen"] = {**filled, **options.get("_chosen", {})}
    used = [*hue, *(c for c in split if c not in hue)]
    options["_unseen"] = _unseen(table, who, used, value)
    return used


def _fill(
    table: Any,
    who: str,
    value: str,
    hue: list[str],
    split: list[str],
    ways: Sequence[str],
    *,
    split_off: bool = False,
    hue_off: bool = False,
) -> dict[str, str | tuple[str, ...]]:
    """Put the columns nobody named into ``hue`` and ``split``: conditions into colours, groups into panels."""
    before = {"hue": len(hue), "split": len(split)}
    open_hue = "hue" in ways and not hue and not hue_off
    open_split = "split" in ways and not split and not split_off
    if not (open_hue or open_split):
        return {}
    group = [c for c in table if str(c).lower() == "group" and c not in (*hue, *split) and table[c].nunique() > 1]
    if open_split:
        split += group
    conditions = hue if open_hue else split
    if table.duplicated([who, *hue, *split]).any():
        within = _varying(table, who, [*hue, *split, value])
        for c in sorted(within, key=lambda c: str(c).lower() != "condition"):
            if len(conditions) < 2 and table.duplicated([who, *hue, *split]).any():
                conditions.append(c)
    if open_hue and not open_split and not split_off:
        hue += [c for c in group if c not in hue]
    filled = {"hue": hue, "split": split}
    return {k: v[0] if len(v) == 1 else tuple(v) for k, v in filled.items() if len(v) > before[k]}


def _unseen(table: Any, who: str, used: Sequence[str], value: str) -> list[str]:
    """Columns that divide the people into a few groups which the figure does not show."""
    seen: list[str] = [c for c in used if c in table]
    out = []
    for c in table.columns:
        if c in (who, value, *used) or table[c].dtype.kind in "iufc" or not 2 <= table[c].nunique() <= 6:
            continue
        if any(len(table[[c, s]].drop_duplicates()) == table[s].nunique() for s in seen):
            continue  # says no more than a column on show
        out.append(c)
    return out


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


def _check_named(
    table: Any, who: str, used: Sequence[str], value: str, ways: Sequence[str], *, split_off: bool = False
) -> None:
    """Refuse a mean over what nobody said: several rows of one person, or several groups."""
    if table.duplicated([who, *used]).any():
        over = _varying(table, who, [*used, value])
        if not over:
            row = table[table.duplicated([who, *used])].iloc[0]
            raise ValueError(f"{row[who]} has several rows for {_listed(row[c] for c in used) or 'one curve'}.")
    elif not split_off:
        over = [c for c in table if str(c).lower() == "group" and c not in used and table[c].nunique() > 1]
    else:
        over = []
    if over:
        c = over[0]
        one = next(iter(dict.fromkeys(table[c])))
        raise ValueError(
            f"{c} has {table[c].nunique()} values ({_listed(dict.fromkeys(table[c]), 4)}): draw them with "
            f"{' or '.join(f'{way}={c!r}' for way in ways)}, or keep one with {c}={one!r}."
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
