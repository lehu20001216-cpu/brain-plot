"""``bp.study``: the averages of every person, who they are, and which group they belong to.

What varies between people and what varies within them follows from the data: a person has one group and, as a rule,
every condition. Figures take a study in place of ``{"HC/Target": [evoked, ...]}`` and are drawn the same way.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import copy
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from ._inputs import mean_evoked
from ._readers.validation import IngestionValidationError

__all__ = ["Study", "drawn_from", "one_person", "person_of", "study"]

_ENDINGS = (r"[-_]ave\.fif(\.gz)?$", r"[-_]epo\.fif(\.gz)?$", r"\.set$")  # averages first, then epochs
_ID_COLUMNS = ("participant_id", "subject", "sub", "participant", "id")
# What a figure needs of a study: one curve per person, or the mean over people
_CURVES = {"waveform", "gfp", "difference"}
_MEANS = {"topomap", "butterfly", "waveform_topomap", "butterfly_topomap"}


def study(
    data: str | os.PathLike[str] | Mapping[Any, Any],
    people: Any = None,
    *,
    by: str | None = None,
    groups: Sequence[str] | None = None,
    conditions: Sequence[str] | None = None,
    exclude: Iterable[Any] = (),
) -> Study:
    """Read everybody's averages, say who is in which group, and print what was found.

    ``bp.erp.waveform(bp.study("evoked", "participants.tsv"), picks="Pz", split="group")`` draws one panel per group.

    Parameters
    ----------
    data : path | mapping
        A folder with the files of every person (``-ave.fif``, else ``-epo.fif`` or epoched ``.set``, averaged per
        event), or ``{person: Evoked}``, ``{person: [Evoked, ...]}``, ``{person: {condition: Evoked}}``.
    people : path | DataFrame | mapping | None, optional
        A row per person with a column of names (``participant_id``) and one of groups, or ``{person: group}``. Left out:
        the ``participants.tsv`` of the folder, else one folder per group.
    by : str | None, optional
        The column that holds the groups; ``"group"`` when the table has one.
    groups, conditions : sequence of str | None, optional
        Which ones, in the order in which they are drawn. The first group is the reference of differences.
    exclude : iterable, optional
        People to leave out; captions say so.
    """
    folder = Path(data) if isinstance(data, (str, os.PathLike)) else None
    if folder is not None and people is None and (folder / "participants.tsv").is_file():
        people = folder / "participants.tsv"
    table, by = _people_table(people, by)
    if folder is not None:
        averages, group_of, notes = _read_folder(folder, table)
        by = by or ("group" if group_of else None)
    else:
        averages, group_of, notes = {str(k): _by_condition(v, str(k)) for k, v in data.items()}, {}, []
    left_out: dict[str, str] = {}
    if table is not None:
        names = {_plain(p): p for p in table}
        unknown = [p for p in averages if _plain(p) not in names]
        if unknown:
            raise ValueError(f"No row in the table of people for {_listed(unknown)}.")
        group_of = {p: table[names[_plain(p)]] for p in averages} if by else {}
        absent = [p for p in table if _plain(p) not in {_plain(q) for q in averages}]
        if absent:
            notes.append(f"In the table but without data: {_listed(absent)}.")
    for person in map(str, exclude):
        found = next((p for p in averages if _plain(p) == _plain(person)), None)
        if found is None:
            raise ValueError(f"exclude: nobody is called {person!r}; people: {_listed(averages)}.")
        left_out[found] = "excluded"
    left_out |= {p: f"no {by}" for p, g in group_of.items() if g is None and p not in left_out}
    everybody = {p: v for p, v in averages.items() if p not in left_out}
    out = Study(everybody, group_of, by, left_out, notes)
    out = out.only(groups=groups, conditions=conditions)
    print(out)
    return out


class Study:
    """Averages by person and condition; make one with :func:`brainplot.study`."""

    def __init__(
        self,
        averages: dict[str, dict[str, Any]],
        group_of: dict[str, str],
        by: str | None,
        left_out: dict[str, str],
        notes: list[str],
    ) -> None:
        if not averages:
            raise ValueError("The study holds nobody.")
        self._averages, self._group_of, self.by = averages, group_of, by
        self._left_out, self._notes = left_out, notes
        self.people = list(averages)
        self.conditions = list(dict.fromkeys(c for has in averages.values() for c in has))
        self.groups = list(dict.fromkeys(group_of[p] for p in averages)) if group_of else []
        if slashed := [g for g in self.groups if "/" in g]:
            raise ValueError(f"A group name must not contain '/', which separates factors; got {slashed}.")

    # ------------------------------------------------------------ choosing

    def only(self, *, groups: Sequence[str] | None = None, conditions: Sequence[str] | None = None) -> Study:
        """The same people with fewer groups or conditions, in the order given."""
        out = copy(self)
        groups, conditions = ([v] if isinstance(v, str) else v for v in (groups, conditions))
        if groups is not None:
            out.groups = _chosen(groups, self.groups, "group")
            out.people = [p for g in out.groups for p in self.people if self._group_of[p] == g]
            out._left_out = {
                p: why for p, why in self._left_out.items() if self._group_of.get(p) in (None, *out.groups)
            }
        if conditions is not None:
            out.conditions = _chosen(conditions, self.conditions, "condition")
            without = [p for p in out.people if not any(c in self._averages[p] for c in out.conditions)]
            out.people = [p for p in out.people if p not in without]
            out._left_out = out._left_out | {p: "no " + " or ".join(out.conditions) for p in without}
        if not out.people:
            raise ValueError(f"Nobody in {out.groups} has {' or '.join(out.conditions)}.")
        return out

    def difference(self, first: str, second: str) -> Study:
        """``first`` minus ``second`` within each person: compare it between groups to show an interaction."""
        _chosen([first, second], self.conditions, "condition")
        name, averages, lacking = f"{first} − {second}", {}, {}
        for p in self.people:
            has = self._averages[p]
            if first in has and second in has:
                a, b = _alike({f"{p}, {c}": has[c] for c in (first, second)}, None)
                a = a.copy()
                a.data, a.comment = a.data - b.data, name
                averages[p] = {name: a}
            else:
                lacking[p] = f"no {second if first in has else first}"
        if not averages:
            raise ValueError(f"Nobody has both {first!r} and {second!r}, so there is no difference within people.")
        return Study(averages, self._group_of, self.by, self._left_out | lacking, self._notes)

    # ------------------------------------------------------------ what was read

    def _members(self, group: str | None = None) -> list[str]:
        return [p for p in self.people if group is None or self._group_of[p] == group]

    @property
    def _repeated(self) -> bool:
        """Whether people have several of the conditions; otherwise the conditions differ between people."""
        return any(sum(c in self._averages[p] for c in self.conditions) > 1 for p in self.people)

    def __repr__(self) -> str:
        head = f"{len(self.people)} people, {len(self.conditions)} condition{'s' * (len(self.conditions) != 1)}"
        lines = [f"Study: {head}"]
        if self.groups:
            lines.append(f"  {self.by} (between people): " + _counts({g: len(self._members(g)) for g in self.groups}))
        else:
            lines.append("  no groups")
        how = "within" if self._repeated or len(self.conditions) == 1 else "between"
        lines.append(f"  condition ({how} people): " + ", ".join(self.conditions))
        if how == "within":
            for c in self.conditions:
                if without := [p for p in self.people if c not in self._averages[p]]:
                    lines.append(f"  no {c}: {_listed(without)}")
        first = {p: next(iter(self._averages[p].values())) for p in self.people}
        grid, names, odd = _odd_ones(first, None)
        lines.append(f"  {len(names)} channels, {_grid_text(grid)}")
        lines += [f"  differs: {o}" for o in odd]
        lines += [f"  left out: {p} ({why})" for p, why in self._left_out.items()]
        return "\n".join([*lines, *(f"  {n}" for n in self._notes)])

    # ------------------------------------------------------------ what a figure gets

    def for_figure(self, figure: str, options: Mapping[str, Any]) -> tuple[Any, dict[str, Any], str]:
        """The data as the figure takes them, its arguments, and what the caption says about the people."""
        options = dict(options)
        if figure not in _CURVES | _MEANS:
            raise TypeError(
                f"{figure} does not take a study, which holds averages over trials; those that do: "
                f"{', '.join(sorted(_CURVES | _MEANS))}."
            )
        if options.get("stat_test") is not None:
            raise ValueError("stat_test= pairs the people of two conditions by row; test a study with your own model.")
        if figure == "difference":
            return self._difference_curves(options)
        people, lacking = self._complete()
        cells = self._cells(people)
        picks = options.get("picks") if figure == "waveform" else None
        cells = self._aligned(cells, picks)
        self._name_factors(figure, options)
        if figure in _MEANS:
            data: Any = {name: mean_evoked(list(who.values()), name) for name, who in cells.items()}
        else:
            data = {name: list(who.values()) for name, who in cells.items()}
        if len(data) == 1 and figure in {"butterfly", "butterfly_topomap", "topomap"}:
            data = next(iter(data.values()))
        if figure == "waveform_topomap" and len(data) == 1:
            data = {self.conditions[0]: next(iter(data.values()))}
        return data, options, self._note(cells, lacking)

    def _complete(self) -> tuple[list[str], dict[str, str]]:
        """Who has every condition on show, and what the others lack."""
        if not self._repeated:
            return self.people, {}
        lacking = {
            p: "no " + " or ".join(c for c in self.conditions if c not in self._averages[p])
            for p in self.people
            if any(c not in self._averages[p] for c in self.conditions)
        }
        people = [p for p in self.people if p not in lacking]
        if not people:
            raise ValueError(f"Nobody has all of {self.conditions}; choose some with .only(conditions=[...]).")
        return people, lacking

    def _cells(self, people: list[str]) -> dict[str, dict[str, Any]]:
        """``{"HC/Target": {person: Evoked}}``; a factor of one level is not named."""
        out: dict[str, dict[str, Any]] = {}
        for g in self.groups or [None]:
            for c in self.conditions:
                who = {p: self._averages[p][c] for p in self._members(g) if p in people and c in self._averages[p]}
                parts = [v for v, several in ((g, len(self.groups) > 1), (c, len(self.conditions) > 1)) if several]
                if not who and self._repeated:
                    raise ValueError(
                        f"Nobody in {g!r} has every condition; leave that group out with .only(groups=...)."
                    )
                if who:
                    out["/".join(parts) or c] = who
        return out

    def _aligned(self, cells: dict[str, dict[str, Any]], picks: Any) -> dict[str, dict[str, Any]]:
        """The same channels in the same order and the same samples for everybody, or an error that says who differs."""
        flat = {(cell, p): ev for cell, who in cells.items() for p, ev in who.items()}
        same = dict(zip(flat, _alike({f"{p}, {cell}": ev for (cell, p), ev in flat.items()}, picks)))
        return {cell: {p: same[cell, p] for p in who} for cell, who in cells.items()}

    def _name_factors(self, figure: str, options: dict[str, Any]) -> None:
        """``split="group"`` and the error bars in terms of the names in :meth:`_cells`."""
        own = options.pop("factors", None)
        n = len(self.conditions[0].split("/")) if len(self.conditions) > 1 else 0
        within = list(own or (["condition"] if n == 1 else [f"condition {i + 1}" for i in range(n)]))
        between = [self.by] if len(self.groups) > 1 else []
        names, split = [*between, *within], options.get("split")
        if split is not None:
            wanted = [split] if isinstance(split, (str, int)) else list(split)
            unknown = [w for w in wanted if isinstance(w, str) and w not in names]
            if unknown:
                raise ValueError(f"split={unknown[0]!r}: this study can be split by {names}.")
            wanted = [names.index(w) if isinstance(w, str) else w for w in wanted]
            options["split"], options["factors"] = tuple(wanted), names
        else:
            wanted = []
        if options.get("within") is not None and not self._repeated:
            raise ValueError("within=: nobody has several of these conditions, so nothing varies within people.")
        # conditions side by side in a panel are compared within people; groups, or conditions apart, are not
        compared = [i for i in range(len(between), len(names)) if i not in wanted]
        apart = not between or 0 in wanted
        asked = options.get("within") is True
        if figure == "waveform" and self._repeated and options.get("within") in (None, True) and compared:
            if asked or (isinstance(options.get("band"), str) and apart):
                options["within"] = tuple(range(len(between), len(names)))

    def _difference_curves(self, options: dict[str, Any]) -> tuple[Any, dict[str, Any], str]:
        """µV per person and sample of the only difference there is, one block of rows per group."""
        if len(self.conditions) == 2:
            return self.difference(*self.conditions)._difference_curves(options)
        if len(self.conditions) != 1 or " − " not in self.conditions[0]:
            raise ValueError(
                f"Say which difference: study.difference(first, second) of the conditions {self.conditions}."
            )
        picks = options.pop("picks", None)
        cells = self._aligned(self._cells(self.people), picks)
        times = next(iter(next(iter(cells.values())).values())).times
        data = {name: np.stack([ev.data.mean(axis=0) * 1e6 for ev in who.values()]) for name, who in cells.items()}
        return data, {**options, "times": times}, self._note(cells, {})

    def _note(self, cells: Mapping[str, Mapping[str, Any]], lacking: dict[str, str]) -> str:
        """n, how the mean is taken, and who is not in it."""
        n = {name: len(who) for name, who in cells.items()}
        if self._repeated and len(self.groups) > 1:
            n = {name.split("/")[0]: v for name, v in n.items()}
        elif self._repeated or len(n) == 1:
            n = {"": next(iter(n.values()))}
        out = f"Every person counts once in a mean. n = {_counts(n, '; ', '{v} ({k})')}."
        for why, who in _turned(self._left_out | lacking).items():
            out += f" Left out ({why}): {_listed(who, most=len(who))}."
        return out


# ---------------------------------------------------------------- words


def _counts(counts: Mapping[str, int], between: str = ", ", form: str = "{k} {v}") -> str:
    return between.join(form.format(k=k, v=v) if k else str(v) for k, v in counts.items())


def _listed(names: Iterable[Any], most: int = 8) -> str:
    names = [str(n) for n in names]
    more = f" and {len(names) - most} more" if len(names) > most else ""
    return ", ".join(names[:most]) + more


def _turned(reasons: Mapping[str, str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for person, why in reasons.items():
        out.setdefault(why, []).append(person)
    return out


def _chosen(wanted: Sequence[str], there: Sequence[str], what: str) -> list[str]:
    wanted = [str(w) for w in wanted]
    if unknown := [w for w in wanted if w not in there]:
        raise ValueError(f"No {what} is called {unknown[0]!r}; there are {list(there)}.")
    if len(set(wanted)) < len(wanted):
        raise ValueError(f"The same {what} twice in {wanted}.")
    return wanted


# ---------------------------------------------------------------- the same channels and samples


def _grid(ev: Any) -> tuple[float, float, int]:
    return round(float(ev.info["sfreq"]), 6), round(float(ev.times[0]), 6), len(ev.times)


def _grid_text(grid: tuple[float, float, int]) -> str:
    sfreq, start, n = grid
    return f"{sfreq:g} Hz, {1000 * start:.0f} to {1000 * (start + (n - 1) / sfreq):.0f} ms"


def _odd_ones(averages: Mapping[str, Any], picks: Any) -> tuple[tuple[float, float, int], list[str], list[str]]:
    """The samples and channels most of them have, and a line for each that differs."""
    grid = Counter(map(_grid, averages.values())).most_common(1)[0][0]
    sets = Counter(frozenset(ev.ch_names) for ev in averages.values()).most_common(1)[0][0]
    names = [ch for ch in next(ev for ev in averages.values() if set(ev.ch_names) == sets).ch_names]
    if picks is not None:
        picks = [picks] if isinstance(picks, str) else list(picks)
        if all(isinstance(p, str) for p in picks) and any(p in names for p in picks):  # not a channel type
            names = picks
    odd = []
    for who, ev in averages.items():
        if (own := _grid(ev)) != grid:
            odd.append(f"{who}: {_grid_text(own)}, the others {_grid_text(grid)}")
        if lacks := [ch for ch in names if ch not in ev.ch_names]:
            odd.append(f"{who}: no channel {_listed(lacks)}")
        if bad := [ch for ch in names if ch in ev.info["bads"]]:
            odd.append(f"{who}: bad channel {_listed(bad)}")
    return grid, names, odd


def _alike(averages: Mapping[str, Any], picks: Any) -> list[Any]:
    """Everybody with the same channels in the same order; refuse differences by the name of the person."""
    _, names, odd = _odd_ones(averages, picks)
    if odd:
        raise ValueError(
            f"{'; '.join(odd[:6])}{f'; and {len(odd) - 6} more' if len(odd) > 6 else ''}. Repair them in MNE "
            "(evoked.interpolate_bads(), evoked.resample(...), evoked.crop(...)), choose picks= that everybody has, or "
            "leave people out with bp.study(..., exclude=[...])."
        )
    return [ev if ev.ch_names == names else ev.copy().reorder_channels(names) for ev in averages.values()]


# ---------------------------------------------------------------- people


def _plain(person: Any) -> str:
    """``sub-01``, ``01`` and ``1`` are the same person."""
    name = re.sub(r"^sub-", "", str(person).strip(), flags=re.IGNORECASE)
    return str(int(name)) if name.isdigit() else name


def _people_table(people: Any, by: str | None) -> tuple[dict[str, str | None] | None, str | None]:
    """``{person: group}`` and the name of the column of groups; None for a group means n/a."""
    if people is None:
        return None, by
    if isinstance(people, Mapping):
        return {str(p): None if _missing(g) else str(g) for p, g in people.items()}, by or "group"
    import pandas as pd

    if isinstance(people, (str, os.PathLike)):
        path = Path(people)
        if path.suffix.lower() in (".xlsx", ".xls"):
            people = pd.read_excel(path, dtype=str)
        else:
            people = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else ",", dtype=str)
    low = {str(c).lower(): c for c in people.columns}
    who = next((low[c] for c in _ID_COLUMNS if c in low), None)
    if who is None:
        raise ValueError(f"The table of people needs a column participant_id; it has {list(people.columns)}.")
    if by is None:
        by = low.get("group")
    elif by not in people.columns:
        raise ValueError(f"by={by!r} is no column of the table of people; it has {list(people.columns)}.")
    keys = people[who].map(_plain)
    if keys.duplicated().any():
        raise ValueError(
            f"The table of people has several rows for {_listed(people[who][keys.duplicated()].unique())}."
        )
    if by is None:
        others = [str(c) for c in people.columns if c != who]
        if others:
            print(f"No column is called group, so nobody has one; by= takes one of {others}.")
        return dict.fromkeys(people[who].astype(str)), None
    order = getattr(people[by], "cat", None)
    if order is not None:
        people = people.sort_values(by, kind="stable")
    return {str(p): None if _missing(g) else str(g) for p, g in zip(people[who], people[by])}, str(by)


def _missing(value: Any) -> bool:
    return value is None or value != value or str(value).strip().lower() in ("", "n/a", "nan", "<na>")


def person_of(path: Path, root: Path) -> str:
    """Whose file it is: the BIDS entity ``sub-…``, else the file name without its ending."""
    relative = path.relative_to(root).as_posix() if path.is_relative_to(root) else path.name
    if entity := re.findall(r"(?<![A-Za-z0-9])sub-[A-Za-z0-9]+", relative):
        return entity[-1]
    return re.sub(r"([-_](ave|epo|raw|eeg|tfr|psd|spectrum|ica))?(\.[a-z0-9]+)(\.gz)?$", "", path.name, flags=re.I)


def one_person(files: list[Path], root: Path) -> None:
    """Refuse a folder of several people, which would be read as the first of them only."""
    whose = _people_in_folders(files, root)[0]
    if len(people := list(dict.fromkeys(whose[f] for f in files))) > 1:
        names = ", ".join(people[:6]) + (f" and {len(people) - 6} more" if len(people) > 6 else "")
        raise IngestionValidationError(
            f"{root} holds {len(people)} recordings ({names}); bp.load reads one. Choose it with subject= or pattern=, "
            "or read everybody's averages with bp.study(folder)."
        )


def _person_in_table(path: Path, root: Path, table: Mapping[str, Any]) -> str:
    """The person of the table whose name stands in the path."""
    if (own := person_of(path, root)) in table or _plain(own) in {_plain(p) for p in table}:
        return own
    where = path.relative_to(root).as_posix()
    found = [p for p in table if re.search(rf"(?<![A-Za-z0-9]){re.escape(p)}(?![A-Za-z0-9])", where)]
    longest = [p for p in found if len(p) == max(map(len, found))]
    if len(longest) > 1:
        raise ValueError(f"{where} names several people of the table: {_listed(longest)}.")
    return longest[0] if longest else own


# ---------------------------------------------------------------- files


def _files(root: Path) -> list[Path]:
    """All averages below the folder; without any, all epochs."""
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder.")
    there = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.startswith("."))
    for ending in _ENDINGS:
        if found := [p for p in there if re.search(ending, p.name, flags=re.IGNORECASE)]:
            return found
    raise ValueError(f"{root} holds no averages (-ave.fif) and no epochs (-epo.fif, .set).")


def _read_folder(root: Path, table: Mapping[str, Any] | None) -> tuple[dict[str, dict[str, Any]], dict, list[str]]:
    files, notes = _files(root), []
    if table is not None:
        whose = {f: _person_in_table(f, root, table) for f in files}
        folders: dict[Path, str] = {}
    else:
        whose, folders, notes = _people_in_folders(files, root)
    averages: dict[str, dict[str, Any]] = {}
    source: dict[tuple[str, str], Path] = {}
    for f in files:
        for condition, ev in _averages_in(f):
            person = whose[f]
            if (person, condition) in source:
                raise ValueError(
                    f"{person} has {condition!r} twice: {source[person, condition].relative_to(root)} and "
                    f"{f.relative_to(root)}. Average the sessions first, or give {{person: {{condition: Evoked}}}}."
                )
            source[person, condition] = f
            averages.setdefault(person, {})[condition] = ev
    return averages, {whose[f]: g for f, g in folders.items()}, notes


def _people_in_folders(files: list[Path], root: Path) -> tuple[dict[Path, str], dict[Path, str], list[str]]:
    """Whose each file is, and the group when there is a folder per group: one that holds several people."""
    whose = {f: person_of(f, root) for f in files}
    top = {f: f.relative_to(root).parts[0] for f in files if len(f.relative_to(root).parts) > 1}
    in_folder: dict[str, set[str]] = {}
    for f, folder in top.items():
        in_folder.setdefault(folder, set()).add(whose[f])
    if not in_folder or all(set(who) == {folder} for folder, who in in_folder.items()):
        return whose, {}, []
    if max(map(len, in_folder.values())) == 1:  # a folder per person
        names = {p for who in in_folder.values() for p in who}
        named = len(names) == len(in_folder) or all(p.lower().startswith("sub-") for p in names)  # else S01/erp-ave.fif
        return whose if named else {f: top.get(f, whose[f]) for f in files}, {}, []
    if outside := [f.name for f in files if f not in top]:
        raise ValueError(f"Files in no group folder: {_listed(outside)}. Move them, or give a table of people.")
    seen = Counter(p for who in in_folder.values() for p in who)
    if not (again := [p for p, n in seen.items() if n > 1]):
        return whose, top, []
    note = (
        f"{_listed(again)} in several folders: taken as different people. If the folders are conditions, "
        "give {person: {condition: Evoked}} instead."
    )
    return {f: f"{top[f]} {p}" for f, p in whose.items()}, top, [note]


def _averages_in(path: Path) -> Iterator[tuple[str, Any]]:
    """Conditions and averages of one file."""
    import mne

    if re.search(_ENDINGS[0], path.name, flags=re.IGNORECASE):
        found = [ev for ev in mne.read_evokeds(path, verbose="error") if ev.kind == "average"]
        yield from _by_condition(found, path.name).items()
        return
    from ._readers.eeg_io import read_epochs_any

    try:
        epochs = read_epochs_any(path)
    except Exception as exc:
        raise ValueError(f"{path}: not readable as epochs: {exc}") from exc
    for name in epochs.event_id:
        if len(epochs[name]):
            yield name, epochs[name].average()


def _by_condition(value: Any, who: str) -> dict[str, Any]:
    """``{condition: Evoked}`` of one person."""
    import mne

    if isinstance(value, Mapping):
        out = {str(k): v for k, v in value.items()}
    else:
        several = list(value) if isinstance(value, (list, tuple)) else [value]
        names = [str(getattr(v, "comment", None) or "condition") for v in several]
        if len(set(names)) < len(names):
            raise ValueError(f"{who}: several averages are called {Counter(names).most_common(1)[0][0]!r}.")
        out = dict(zip(names, several))
    if wrong := [v for v in out.values() if not isinstance(v, mne.Evoked)]:
        raise TypeError(f"{who}: a study holds one mne.Evoked per condition; got {type(wrong[0]).__name__}.")
    return out


# ---------------------------------------------------------------- into the figures


def drawn_from(data: Study, figure: str, draw: Callable[..., Any], rest: Sequence[Any], options: dict[str, Any]) -> Any:
    """The figure of a study, its caption with the people."""
    save, own = options.pop("save", None), options.pop("caption", None)
    data, options, about = data.for_figure(figure, options)
    disp = draw(data, *rest, **options)
    if not hasattr(disp, "caption"):  # an animation gives the path of its file
        return disp
    said = [s for s in re.findall(r".+?[.](?= |$)", disp.caption() or "") if not re.match(r"\s*([^.:]+: )?n = ", s)]
    disp.caption(own or " ".join([*(s.strip() for s in said), about]))
    if save is not None:
        from ._pipeline import apply_post_plot_options

        apply_post_plot_options(disp, {"save": save})
    return disp
