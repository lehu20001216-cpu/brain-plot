"""Centralized safe EEG I/O helpers for MNE ``*-epo.fif`` and epoched EEGLAB ``*.set`` files.

No other module in ``brainplot`` should call ``mne.read_epochs`` or ``mne.io.read_info``
directly. Centralizing these readers ensures EEGLAB ``.set`` time-locking event
disambiguation (avoiding MNE's ``a/b`` multi-event tag merging) and safe query
evaluation via :mod:`brainplot._safe_query`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .. import _safe_query as safe_query

__all__ = [
    "eeglab_locking_types",
    "is_epochs",
    "query_epochs",
    "read_epochs_any",
    "read_info_any",
]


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
