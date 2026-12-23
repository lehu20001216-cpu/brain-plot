"""Data for the figure pages: ERP CORE N170 (39 people see faces, cars and scrambled versions of both).

Averages are real; anything a figure needs that the averages lack (single trials, reaction times, noisy averages) is
simulated from them. Kappenman et al. (2021), CC BY 4.0, https://osf.io/thsqg/
"""

from pathlib import Path

import mne
import numpy as np

import brainplot as bp

mne.set_log_level("ERROR")
_FILE = np.load(Path(__file__).resolve().parents[2] / "examples" / "data" / "erpcore.npz")

times = _FILE["N170_t"]
info = mne.create_info([str(c) for c in _FILE["names"]], 1 / np.diff(times).mean(), "eeg")
info.set_montage("colin27_1005", match_case=False)
roi = ["PO7", "PO8", "P7", "P8"]
_VOLTS = _FILE["N170"] * 1e-8  # people × condition × channel × time


def _evoked(x):
    return mne.EvokedArray(x, info, tmin=times[0])


# One Evoked per person and condition, and the average over people
people = {
    name: [_evoked(x) for x in _VOLTS[:, i]]
    for i, name in enumerate(["Face", "Car", "Scrambled face", "Scrambled car"])
}
average = {name: mne.grand_average(evs) for name, evs in people.items()}
faces, cars = average["Face"], average["Car"]
two = {"Face": faces, "Car": cars}
crossed = {
    "Face/Intact": faces,
    "Car/Intact": cars,
    "Face/Scrambled": average["Scrambled face"],
    "Car/Scrambled": average["Scrambled car"],
}
# Six levels between a face and a scrambled car
delays = {
    f"{ms} ms": _evoked((1 - k / 5) * faces.data + k / 5 * average["Scrambled car"].data)
    for k, ms in enumerate([0, 50, 100, 200, 400, 800])
}


def noisy(evoked, sd, seed=0):
    """The recording with slow noise of ``sd`` µV added, as in an average of few trials."""
    x = np.random.default_rng(seed).normal(size=evoked.data.shape).cumsum(axis=1)
    x -= np.linspace(0, 1, x.shape[1]) * x[:, -1:]
    return _evoked(evoked.data + sd * 1e-6 * x / x.std())


# Simulated single trials, slower responses with a later wave
_rng = np.random.default_rng(1)
reaction_times = np.sort(_rng.gamma(9, 0.03, 80) + 0.22)
trials = mne.EpochsArray(
    np.array([noisy(faces, 4, seed=i).data * (1.3 - rt) for i, rt in enumerate(reaction_times)]),
    info,
    tmin=times[0],
)


def cluster(evoked, k, tmin=0.0, tmax=0.6):
    """``k`` microstate templates of a recording: k-means on its maps, by spatial correlation."""
    x = evoked.copy().crop(tmin, tmax).data.T
    x = x - x.mean(axis=1, keepdims=True)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    best, templates = -1.0, None
    for seed in range(20):
        centers = unit[np.random.default_rng(seed).choice(len(unit), k, replace=False)]
        for _ in range(50):
            state = (unit @ centers.T).argmax(axis=1)
            sums = np.array([x[state == s].sum(axis=0) if (state == s).any() else centers[s] for s in range(k)])
            centers = sums / np.linalg.norm(sums, axis=1, keepdims=True)
        fit = (unit @ centers.T).max(axis=1) @ np.linalg.norm(x, axis=1)
        if fit > best:
            best, templates = fit, centers
    first = [(unit @ templates.T).argmax(axis=1).tolist().index(s) for s in range(k)]
    return templates[np.argsort(first)]  # in order of appearance


templates = cluster(faces, 4)
state_names = ["S1", "S2", "S3", "S4"]
state_times = faces.copy().crop(0.0, 0.6).times


def states(evoked):
    """The microstate of every sample from 0 to 600 ms."""
    x = evoked.copy().crop(0.0, 0.6).data * 1e6
    number = bp.microstate.segment(x, templates, info["sfreq"], min_ms=30.0, sensitive=True)
    return np.array(state_names)[np.asarray(number, dtype=int)]


# People × time
state_rows = {name: np.array([states(ev) for ev in people[name]]) for name in two}
