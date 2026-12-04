"""Render a synthetic 64-sensor preview of the new microstate plotters."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    target = parser.parse_args().output
    montage = mne.channels.make_standard_montage("biosemi64")
    info = mne.create_info(montage.ch_names, 250, "eeg")
    info.set_montage(montage)
    xyz = np.array([info["chs"][i]["loc"][:3] for i in range(len(info.ch_names))])
    maps = np.array([xyz[:, 1], xyz[:, 0], xyz[:, 2] - xyz[:, 2].mean()])
    names = ["S1-Early", "S2-N2", "S3-P3"]
    times = np.arange(-50, 151) / 250
    labels = np.select([times < 0, times < .13, times < .26, times < .47], [-1, 0, 1, 2], default=0)

    fig = plt.figure(figsize=(7, 3.1), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(6, 1))
    row = [fig.add_subplot(grid[0, j]) for j in range(3)]
    ribbon = fig.add_subplot(grid[1, :])
    bp.plot_microstate_templates(maps, info=info, state_names=names, axes=row)
    bp.plot_segmentation(labels, times=times, state_names=names, ax=ribbon)
    fig.savefig(target, dpi=180)


if __name__ == "__main__":
    main()
