"""Run every ERP regression assertion without the bundled EEGLAB recording.

Requires the same dependencies as test_erp_plot.py, including eeglabio and
pymatreader. The generated inputs reproduce the file-layout and timing cases
in Part B, but do not validate interoperability with MATLAB-authored bytes.
"""

import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import mne
import numpy as np
from eeglabio.epochs import export_set
from scipy.io import loadmat, savemat


def generate(root):
    """Create three embedded SETs, one SET/FDT pair and a trial-count table."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    channels = ["Fz", "Cz", "Pz", "Oz", "C3", "C4"]
    fs, n_times = 128, 129
    zero = 26
    tmin = -zero / fs
    info = mne.create_info(channels, fs, "eeg")
    # Keep the fixture independent of the MNE version at the montage rename.
    montage = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
    info.set_montage(montage)
    xyz = np.array([ch["loc"][:3] for ch in info["chs"]])
    with (root / "counts.csv").open("w", encoding="utf-8", newline="") as fp:
        counts = csv.writer(fp)
        counts.writerow(("subject", "type_at_latency_0", "n_epochs"))
        for i, n_rt in enumerate((8, 11, 9, 12), 1):
            path = root / ("G1" if i <= 2 else "G2") / f"sub{i:02}.set"
            path.parent.mkdir(exist_ok=True)
            sizes = (n_rt, 20 - n_rt)
            counts.writerows((path.stem, kind, n) for kind, n in zip(("rt", "square"), sizes))
            voltages = np.random.default_rng(i).normal(0, 2e-6, (20, len(channels), n_times))
            trial_starts = np.arange(20) * n_times
            events = np.c_[trial_starts, np.zeros(20, int), np.repeat([1, 2], sizes)]
            # Every epoch contains the opposite event 62.5 ms after its true
            # time-lock so an event-anywhere count cannot pass Part B.
            neighbors = ["square" if code == 1 else "rt" for code in events[:, 2]]
            onsets = (trial_starts + zero + 8) / fs
            export_set(
                path,
                voltages,
                fs,
                events,
                tmin,
                tmin + (n_times - 1) / fs,
                channels,
                event_id={"rt": 1, "square": 2},
                ch_locs=xyz,
                annotations=[neighbors, onsets, np.zeros(len(onsets))],
            )
            if i == 2:
                # The MAT header points at a sibling little-endian float32
                # FDT in EEGLAB's channels × times × trials order (Fortran order).
                header = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
                fdt = path.with_suffix(".fdt")
                header["data"].astype("<f4").ravel(order="F").tofile(fdt)
                header["data"] = fdt.name
                savemat(path, {"EEG": header}, do_compression=True)


def main():
    test = Path(__file__).with_name("test_erp_plot.py")
    with tempfile.TemporaryDirectory(prefix="brainplot-erp-synthetic-") as directory:
        root = Path(directory)
        fixtures = root / "eeglab"
        generate(fixtures)
        env = dict(os.environ, BRAINPLOT_TEST_EEGLAB_FIXTURE=str(fixtures))
        subprocess.run([sys.executable, str(test)], check=True, env=env)


if __name__ == "__main__":
    main()
