"""Centralized safe EEG I/O helpers for MNE ``*-epo.fif`` and epoched EEGLAB ``*.set`` files.

No other module in ``brainplot`` should call ``mne.read_epochs`` or ``mne.io.read_info``
directly. Centralizing these readers ensures EEGLAB ``.set`` time-locking event
disambiguation (avoiding MNE's ``a/b`` multi-event tag merging) and safe query
evaluation via :mod:`brainplot._safe_query`.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from pathlib import Path
import re
from typing import Any

import numpy as np

from .. import _safe_query as safe_query

__all__ = [
    "eeglab_epoch_conditions",
    "eeglab_locking_types",
    "is_epochs",
    "marked_epochs",
    "parse_erplab_bin_descriptions",
    "parse_erplab_bins",
    "query_epochs",
    "read_epochs_any",
    "read_info_any",
]

_ERPLAB_BIN_RE = re.compile(r"^B(\d+(?:,\d+)*)\(")
_ERPLAB_NAMEBIN_RE = re.compile(r"(\d+)")


def _field_or_key(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _scalar_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf8", errors="replace").strip()
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return ""
        if val.size == 1:
            return _scalar_str(val.item())
    return str(val).strip()


def parse_erplab_bins(event_label: str) -> list[int]:
    """Return sorted ERPLAB bin numbers for labels like ``'B2(71)'`` or ``'B1,3(12)'``, else ``[]``."""
    m = _ERPLAB_BIN_RE.match(str(event_label).strip())
    if not m:
        return []
    return [int(x) for x in m.group(1).split(",") if x.isdigit()]


def parse_erplab_bin_descriptions(eeg: Any) -> dict[int, str]:
    """Extract ``{bin_number: trimmed_description}`` from ``EEG.EVENTLIST.bdf`` when present."""
    el = _field_or_key(eeg, "EVENTLIST")
    if el is None:
        return {}
    bdf = _field_or_key(el, "bdf")
    if bdf is None:
        return {}
    if isinstance(bdf, dict):
        namebin = bdf.get("namebin")
        desc = bdf.get("description")
        if isinstance(namebin, (list, tuple, np.ndarray)) and isinstance(desc, (list, tuple, np.ndarray)):
            items = list(zip(namebin, desc))
            out: dict[int, str] = {}
            for idx, (nb, ds) in enumerate(items, start=1):
                d_str = _scalar_str(ds)
                if not d_str:
                    continue
                m = _ERPLAB_NAMEBIN_RE.search(_scalar_str(nb))
                bnum = int(m.group(1)) if m else idx
                out[bnum] = d_str
            return out
        d_str = _scalar_str(desc)
        if not d_str:
            return {}
        m = _ERPLAB_NAMEBIN_RE.search(_scalar_str(namebin))
        return {int(m.group(1)) if m else 1: d_str}
    arr = list(bdf.ravel()) if isinstance(bdf, np.ndarray) else list(bdf) if isinstance(bdf, (list, tuple)) else [bdf]
    out = {}
    for idx, entry in enumerate(arr, start=1):
        d_str = _scalar_str(_field_or_key(entry, "description"))
        if not d_str:
            continue
        m = _ERPLAB_NAMEBIN_RE.search(_scalar_str(_field_or_key(entry, "namebin")))
        bnum = int(m.group(1)) if m else idx
        out[bnum] = d_str
    return out


def _iter_epoch_events(epoch: Any) -> list[tuple[list[str], np.ndarray]]:
    """Normalize ``EEG.epoch`` from pymatreader dict or scipy mat_struct into ``[(types, latencies), ...]``."""
    if isinstance(epoch, dict):
        raw_types = epoch.get("eventtype")
        raw_lats = epoch.get("eventlatency")
        if raw_types is None or raw_lats is None:
            return []
        types_seq = list(raw_types) if isinstance(raw_types, (list, tuple, np.ndarray)) else [raw_types]
        lats_seq = list(raw_lats) if isinstance(raw_lats, (list, tuple, np.ndarray)) else [raw_lats]
        out: list[tuple[list[str], np.ndarray]] = []
        for t_item, l_item in zip(types_seq, lats_seq):
            t_list = (
                [_scalar_str(t_item)]
                if isinstance(t_item, (str, bytes, int, float, np.number))
                else [_scalar_str(x) for x in np.asarray(t_item, dtype=object).ravel()]
            )
            l_arr = np.atleast_1d(np.asarray(l_item, dtype=np.float64)).ravel()
            out.append((t_list, l_arr))
        return out
    arr = (
        list(epoch.ravel())
        if isinstance(epoch, np.ndarray)
        else list(epoch)
        if isinstance(epoch, (list, tuple))
        else [epoch]
    )
    out = []
    for item in arr:
        raw_t = _field_or_key(item, "eventtype")
        raw_l = _field_or_key(item, "eventlatency")
        if raw_t is None or raw_l is None:
            continue
        t_list = (
            [_scalar_str(raw_t)]
            if isinstance(raw_t, (str, bytes, int, float, np.number))
            else [_scalar_str(x) for x in np.asarray(raw_t, dtype=object).ravel()]
        )
        l_arr = np.atleast_1d(np.asarray(raw_l, dtype=np.float64)).ravel()
        out.append((t_list, l_arr))
    return out


def eeglab_epoch_conditions(eeg: Any, *, path: str | Path = "") -> tuple[list[list[str]], list[str]]:
    """Return ``(per_epoch_condition_names, condition_names_in_order)`` from an EEGLAB ``EEG`` struct/dict.

    Resolves the latency-0 event for every epoch. If events match ERPLAB bin syntax
    (``B2(71)``, ``B1,3(12)``), maps each bin number to its trimmed ``EVENTLIST.bdf``
    description (or ``B<n>`` fallback); an epoch in multiple bins returns all of them.
    Bins that share a description keep their number in the name.
    """
    epoch = _field_or_key(eeg, "epoch")
    if epoch is None:
        return [], []
    events = _iter_epoch_events(epoch)
    if not events:
        return [], []
    name = Path(path).name if path else "EEGLAB .set"
    locking: list[str] = []
    for t_list, l_arr in events:
        if l_arr.size == 0 or not t_list:
            continue
        idx = int(np.argmin(np.abs(l_arr)))
        if abs(l_arr[idx]) > 1.0:
            raise ValueError(
                f"{name}: an epoch has no event at latency 0 (nearest {l_arr[idx]:g} ms); "
                "the time-locking event is missing."
            )
        locking.append(t_list[idx])
    if not locking:
        return [], []
    bin_lists = [parse_erplab_bins(lbl) for lbl in locking]
    descs = parse_erplab_bin_descriptions(eeg)
    shared = {d for d, n in Counter(descs.values()).items() if n > 1}
    names = {
        b: f"{descs[b]} (B{b})" if descs.get(b) in shared else descs.get(b, f"B{b}")
        for b in sorted({b for bins in bin_lists for b in bins})
    }
    per_epoch = [[names[b] for b in bins] or [lbl] for lbl, bins in zip(locking, bin_lists)]
    return per_epoch, list(dict.fromkeys([*names.values(), *(n for row in per_epoch for n in row)]))


def marked_epochs(eeg: Any, n: int) -> np.ndarray:
    """Which of the ``n`` epochs EEGLAB or ERPLAB marked for rejection (``EEG.reject``) but left in the file."""
    out = np.zeros(n, dtype=bool)
    reject = _field_or_key(eeg, "reject")
    for how in ("manual", "thresh", "const", "jp", "kurt", "freq", "global"):
        marks = np.asarray(_field_or_key(reject, f"rej{how}", []))
        if marks.size == n and marks.dtype.kind in "biuf":
            out |= marks.ravel() > 0
    return out


def is_epochs(path: str | Path) -> bool:
    """Return True if *path* is an epochs file (MNE ``*-epo.fif`` or epoched EEGLAB ``*.set``)."""
    p = Path(path)
    return p.name.lower().endswith("-epo.fif") or p.suffix.lower() == ".set"


def eeglab_locking_types(path: str | Path) -> list[str]:
    """Extract the time-locking event type (at latency 0 ms) per epoch of an EEGLAB ``.set`` file.

    MNE names an epoch holding multiple events as ``a/b`` and its ``/`` tag matching
    causes conditions to overlap, so we resolve the exact latency-0 event directly
    from ``EEG.epoch``.
    """
    from pymatreader import read_mat

    p = Path(path)
    m = read_mat(str(p))
    eeg = m["EEG"] if "EEG" in m else m
    epoch = eeg.get("epoch")
    if not epoch:
        raise ValueError(f"{p.name}: not an epoched EEGLAB file (no EEG.epoch); epoch the data in EEGLAB first.")
    out: list[str] = []
    for types, lats in zip(epoch["eventtype"], epoch["eventlatency"]):
        type_list = [types] if isinstance(types, (str, int, float)) else list(types)
        lat_arr = np.atleast_1d(np.asarray(lats, dtype=float))
        idx = int(np.argmin(np.abs(lat_arr)))
        if abs(lat_arr[idx]) > 1.0:
            raise ValueError(
                f"{p.name}: an epoch has no event at latency 0 (nearest {lat_arr[idx]:g} ms); "
                "the time-locking event is missing."
            )
        out.append(str(type_list[idx]))
    return out


def read_info_any(path: str | Path) -> Any:
    """Read measurement ``mne.Info`` from a FIFF or EEGLAB ``.set`` file."""
    import mne

    p = Path(path)
    if p.suffix.lower() == ".set":
        return read_epochs_any(p).info
    return mne.io.read_info(p, verbose="error")


def read_epochs_any(path: str | Path, **kwargs: Any) -> Any:
    """Read MNE ``Epochs`` from ``*-epo.fif`` or epoched EEGLAB ``*.set``.

    For ``.set`` files, conditions are normalized to the exact time-locking event
    type at latency 0 ms.
    """
    import mne

    p = Path(path)
    if p.suffix.lower() != ".set":
        return mne.read_epochs(p, **kwargs)
    labels = eeglab_locking_types(p)
    epochs = mne.read_epochs_eeglab(p, verbose="error")
    if len(labels) != len(epochs):
        raise ValueError(f"{p.name}: {len(labels)} epochs in EEG.epoch but {len(epochs)} read by MNE.")
    ids = {name: i + 1 for i, name in enumerate(sorted(set(labels)))}
    epochs.events[:, 2] = [ids[x] for x in labels]
    epochs.event_id = ids
    return epochs


def query_epochs(
    epochs: Any,
    path: str | Path,
    conditions: Sequence[str],
    query: str | None = None,
) -> Any:
    """Filter *epochs* using an event key or validated metadata query, ensuring all *conditions* remain."""
    p = Path(path)
    if query:
        if isinstance(query, str) and query in epochs.event_id:
            try:
                epochs = epochs[query]
            except KeyError as exc:
                raise ValueError(f"{p.name}: query {query!r} leaves no trials.") from exc
        else:
            safe_query.validate_query(query)
            if epochs.metadata is None:
                raise ValueError(f"{p.name}: query {query!r} requires epochs.metadata, which is None.")
            mask = safe_query.eval_query_mask(epochs.metadata, query)
            if not mask.any():
                raise ValueError(f"{p.name}: query {query!r} leaves no trials.")
            epochs = epochs[mask.to_numpy(dtype=bool)]
    empty = [c for c in conditions if not (epochs.events[:, 2] == epochs.event_id.get(c, -1)).any()]
    if empty:
        raise ValueError(f"{p.name}: no trials left for condition(s) {empty} (query={query!r}).")
    return epochs
