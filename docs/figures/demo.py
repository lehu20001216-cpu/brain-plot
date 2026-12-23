"""What the microstate pages share: templates and states, computed from ``bp.datasets``."""

import mne
import numpy as np

import brainplot as bp

mne.set_log_level("ERROR")

table = bp.datasets.n170()
people = {
    name: list(own.evoked)
    for name, own in table.groupby("condition", sort=False)
}
average = bp.datasets.n170_average()
faces, cars = average["Face"], average["Car"]
two = {"Face": faces, "Car": cars}
info, times = faces.info, faces.times
speeds = bp.datasets.n170_speeds()
trials, _ = bp.datasets.n170_trials()


def cluster(evoked, k, tmin=0.0, tmax=0.6):
    """``k`` microstate templates of a recording: k-means on its maps, by spatial correlation."""
    x = evoked.copy().crop(tmin, tmax).data.T
    x = x - x.mean(axis=1, keepdims=True)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    best, templates = -1.0, None
    for seed in range(20):
        centers = unit[
            np.random.default_rng(seed).choice(len(unit), k, replace=False)
        ]
        for _ in range(50):
            state = (unit @ centers.T).argmax(axis=1)
            sums = np.array(
                [
                    x[state == s].sum(axis=0)
                    if (state == s).any()
                    else centers[s]
                    for s in range(k)
                ]
            )
            centers = sums / np.linalg.norm(sums, axis=1, keepdims=True)
        fit = (unit @ centers.T).max(axis=1) @ np.linalg.norm(x, axis=1)
        if fit > best:
            best, templates = fit, centers
    first = [
        (unit @ templates.T).argmax(axis=1).tolist().index(s) for s in range(k)
    ]
    return templates[np.argsort(first)]  # in order of appearance


templates = cluster(faces, 4)
state_names = ["S1", "S2", "S3", "S4"]
state_times = faces.copy().crop(0.0, 0.6).times


def states(evoked):
    """The microstate of every sample from 0 to 600 ms."""
    x = evoked.copy().crop(0.0, 0.6).data * 1e6
    number = bp.microstate.segment(
        x, templates, info["sfreq"], min_ms=30.0, sensitive=True
    )
    return np.array(state_names)[np.asarray(number, dtype=int)]


# People × time
state_rows = {
    name: np.array([states(ev) for ev in people[name]]) for name in two
}
