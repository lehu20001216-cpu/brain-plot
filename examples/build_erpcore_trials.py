"""Build brainplot/_data/erpcore_trials.npz from ERP CORE N170 (Kappenman et al., 2021; CC BY 4.0).

``python build_erpcore_trials.py DIR`` with the DIR of ``build_erpcore_fixture.py``. It holds two things the averages lack:
the face trials of one participant with their response times, and the average response of all participants to faces in
six steps of response time. Values are stored as 0.01 µV integers.
"""

from __future__ import annotations

from pathlib import Path
import sys

from build_erpcore_fixture import TOO_FEW, epochs
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "brainplot" / "_data" / "erpcore_trials.npz"
PARTICIPANT = 4
STEPS = 6


def faces(folder, s):
    """Face trials with a correct response in µV, response times in seconds, and the time axis."""
    x, code, times, response = epochs(folder, s)
    use = (code == 1) & np.isfinite(response)
    return x[use], response[use], times


def main(folder):
    trials, response, times = faces(folder, PARTICIPANT)
    steps, step_response = [], []
    for s in (s for s in range(1, 41) if s not in TOO_FEW["N170"]):
        x, rt, _ = faces(folder, s)
        parts = np.array_split(np.argsort(rt), STEPS)
        steps.append([x[p].mean(0) for p in parts])
        step_response.append([rt[p].mean() for p in parts])
        print(s, len(rt), flush=True)
    np.savez_compressed(
        OUT,
        trials=np.round(trials * 100).astype(np.int16),
        response=response,
        steps=np.round(np.mean(steps, axis=0) * 100).astype(np.int16),
        step_response=np.mean(step_response, axis=0),
        times=times,
    )
    print(OUT, OUT.stat().st_size // 1024, "KB", trials.shape, np.mean(step_response, axis=0).round(3))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
