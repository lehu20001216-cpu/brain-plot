"""Recorded example data: the N170 of ERP CORE, 39 people who see faces, cars and scrambled versions of both.

Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021). ERP CORE: An open resource for human
event-related potential research. NeuroImage, 225, 117465. https://osf.io/thsqg/, CC BY 4.0. 28 channels at 256 Hz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["n170", "n170_average", "n170_speeds", "n170_trials"]

_DATA = Path(__file__).parent / "_data"
_CONDITIONS = ("Face", "Car", "Scrambled face", "Scrambled car")
_UNIT = 1e-8  # volts per stored step


def _info(times: np.ndarray, names: np.ndarray) -> Any:
    import mne

    info = mne.create_info([str(c) for c in names], 1 / np.diff(times).mean(), "eeg", verbose="ERROR")
    builtin = mne.channels.get_builtin_montages()
    montage = "colin27_1005" if "colin27_1005" in builtin else "standard_1005"
    return info.set_montage(montage, match_case=False, verbose="ERROR")


def _stored(name: str) -> dict[str, np.ndarray]:
    with np.load(_DATA / name) as file:
        return {k: file[k] for k in file.files if not k.startswith(("P3", "N400", "ERN"))}


def n170() -> Any:
    """Averages of every person, as :func:`brainplot.read_evokeds` returns them.

    Returns
    -------
    table : pandas.DataFrame
        A row per person and condition: ``subject``, ``sex``, ``condition``, ``evoked``. The conditions are ``Face``,
        ``Car``, ``Scrambled face`` and ``Scrambled car``; ``sex`` is a factor between people.
    """
    import mne
    import pandas as pd

    stored = _stored("erpcore.npz")
    times, info = stored["N170_t"], _info(stored["N170_t"], stored["names"])
    sex = pd.read_csv(_DATA / "erpcore_participants.tsv", sep="\t").set_index("participant_id")["sex"]
    people = [f"sub-{s:03d}" for s in range(1, 41) if s != 16]  # sub-016 kept two face trials only
    rows = [
        (person, sex[person], name, mne.EvokedArray(x * _UNIT, info, tmin=times[0], comment=name, verbose="ERROR"))
        for i, name in enumerate(_CONDITIONS)
        for person, x in zip(people, stored["N170"][:, i], strict=True)
    ]
    return pd.DataFrame(rows, columns=["subject", "sex", "condition", "evoked"])


def n170_average() -> dict[str, Any]:
    """Averages over people.

    Returns
    -------
    evokeds : dict
        An ``mne.Evoked`` each for ``Face``, ``Car``, ``Scrambled face`` and ``Scrambled car``.
    """
    import mne

    return {name: mne.grand_average(list(own.evoked)) for name, own in n170().groupby("condition", sort=False)}


def n170_speeds() -> dict[str, Any]:
    """Faces in six steps of response time, averaged over people.

    Returns
    -------
    evokeds : dict
        An ``mne.Evoked`` per step, named by the mean response time of the step.
    """
    import mne

    stored, times = _stored("erpcore_trials.npz"), _stored("erpcore.npz")
    info, times = _info(times["N170_t"], times["names"]), times["N170_t"]
    return {
        f"{1000 * rt:.0f} ms": mne.EvokedArray(x * _UNIT, info, tmin=times[0], verbose="ERROR")
        for rt, x in zip(stored["step_response"], stored["steps"], strict=True)
    }


def n170_trials() -> tuple[Any, np.ndarray]:
    """Face trials of one person, below 20 Hz like the averages.

    Returns
    -------
    trials : mne.Epochs
        73 trials with a correct response.
    response_times : numpy.ndarray
        The response time of each trial, in seconds.
    """
    import mne

    stored, times = _stored("erpcore_trials.npz"), _stored("erpcore.npz")
    info, times = _info(times["N170_t"], times["names"]), times["N170_t"]
    trials = mne.EpochsArray(stored["trials"] * _UNIT, info, tmin=times[0], verbose="ERROR")
    return trials.filter(None, 20, verbose="ERROR"), stored["response"]
