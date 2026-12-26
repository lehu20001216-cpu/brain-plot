"""What bp.plot draws for a loaded recording when no kind is given."""

import matplotlib
import mne
import numpy as np
import pytest

import brainplot as bp

matplotlib.use("Agg")


def _recording(tmp_path, n_channels, seconds):
    info = mne.create_info([f"E{i}" for i in range(n_channels)], 100.0, "eeg")
    data = np.random.default_rng(0).normal(size=(n_channels, int(seconds * 100))) * 1e-6
    path = tmp_path / "rec-ave.fif"
    mne.EvokedArray(data, info, comment="example", verbose="ERROR").save(path, overwrite=True, verbose="ERROR")
    return bp.load(path)


def _coloured_lines(fig):
    return {matplotlib.colors.to_hex(line.get_color()) for line in fig.axes[0].lines if len(line.get_xdata()) > 50}


def test_many_unnamed_channels_become_a_butterfly(tmp_path):
    fig = bp.plot(_recording(tmp_path, 20, 1.0)).fig
    assert _coloured_lines(fig) == {"#000000"}  # the global field power; the channels are grey
    assert max(len(c.get_segments()) for c in fig.axes[0].collections if hasattr(c, "get_segments")) == 20
    assert len(_coloured_lines(bp.plot(_recording(tmp_path, 4, 1.0)).fig)) == 4


@pytest.mark.parametrize("kind", ["butterfly", "gfp"])
def test_long_recordings_keep_time_labels_apart(tmp_path, kind):
    ax = bp.plot(_recording(tmp_path, 20, 40.0), kind=kind).fig.axes[0]
    ax.figure.canvas.draw()
    boxes = [label.get_window_extent() for label in ax.get_xticklabels() if label.get_text()]
    assert len(boxes) > 1 and all(a.x1 < b.x0 for a, b in zip(boxes, boxes[1:]))


def test_loaded_files_of_several_formats_make_one_figure(tmp_path):
    info = mne.create_info(["Fz", "Cz", "Pz", "Oz", "PO7", "PO8"], 100.0, "eeg")
    builtin = mne.channels.get_builtin_montages()
    info.set_montage("colin27_1005" if "colin27_1005" in builtin else "standard_1005")
    evoked = mne.EvokedArray(np.random.default_rng(0).normal(size=(6, 100)) * 1e-6, info, tmin=-0.25)
    evoked.save(tmp_path / "a-ave.fif", verbose="ERROR")
    epochs = mne.EpochsArray(np.repeat(evoked.data[None], 3, 0), info, tmin=-0.25, verbose="ERROR")
    epochs.save(tmp_path / "b-epo.fif", verbose="ERROR")
    data = {"A": bp.load(tmp_path / "a-ave.fif")[0], "B": bp.load(tmp_path / "b-epo.fif").average()}
    fig = bp.compose([bp.erp.waveform.panel(data, picks="Pz"), bp.topo.topomap.panel(data, windows=(0.1, 0.2))]).fig
    curves = [line.get_ydata() for ax in fig.axes for line in ax.lines if len(line.get_xdata()) == 100]
    assert len(curves) == 2 and all(np.allclose(c, evoked.data[2] * 1e6, atol=1e-3) for c in curves)
    assert bp.erp.waveform(data, picks="Pz").fig.axes
