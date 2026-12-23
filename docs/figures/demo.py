"""Data for the figure pages: ERP CORE N170 (39 people see faces, cars and scrambled versions of both).

Everything here is recorded data. Kappenman et al. (2021), CC BY 4.0, https://osf.io/thsqg/
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd

import brainplot as bp

mne.set_log_level("ERROR")
_DATA = Path(__file__).resolve().parents[2] / "examples" / "data"
_FILE = np.load(_DATA / "erpcore.npz")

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
# The same averages as a table, with the sex each person reported: a factor between people
_sex = pd.read_csv(_DATA / "erpcore_participants.tsv", sep="\t").set_index("participant_id")["sex"]
_names = [f"sub-{s:03d}" for s in range(1, 41) if s != 16]  # sub-016 kept two face trials only
table = pd.DataFrame(
    [(p, _sex[p], name, ev) for name, evs in people.items() for p, ev in zip(_names, evs)],
    columns=["subject", "sex", "condition", "evoked"],
)
average = {name: mne.grand_average(evs) for name, evs in people.items()}
faces, cars = average["Face"], average["Car"]
two = {"Face": faces, "Car": cars}
crossed = {
    "Face/Intact": faces,
    "Car/Intact": cars,
    "Face/Scrambled": average["Scrambled face"],
    "Car/Scrambled": average["Scrambled car"],
}
_ONE = np.load(_DATA / "erpcore_trials.npz")
# Faces in six steps of response time, named by the mean of the step
speeds = {f"{1000 * rt:.0f} ms": _evoked(x * 1e-8) for rt, x in zip(_ONE["step_response"], _ONE["steps"])}
# The face trials of one person, low-pass as the averages, and the response time of each in seconds
trials = mne.EpochsArray(_ONE["trials"] * 1e-8, info, tmin=times[0]).filter(None, 20)
response_times = _ONE["response"]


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
