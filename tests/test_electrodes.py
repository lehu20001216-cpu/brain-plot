"""Tests for bp.topo.electrodes (scalp electrode positions and ROI maps)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import mne
import numpy as np
import pytest

matplotlib.use("Agg")

import brainplot as bp


def _montage_info(name: str, *, add_eog: bool = False, bads: list[str] | None = None) -> mne.Info:
    mon = mne.channels.make_standard_montage(name)
    ch_names = list(mon.ch_names)
    ch_types = ["eeg"] * len(ch_names)
    if add_eog:
        ch_names += ["VEOG", "HEOG"]
        ch_types += ["eog", "eog"]
    info = mne.create_info(ch_names, 256.0, ch_types)
    info.set_montage(mon, on_missing="ignore")
    if bads:
        info["bads"] = list(bads)
    return info


def _assert_labels_inside_circles_and_no_touch(disp) -> None:
    """Measure every label text box and every circle: each label lies inside its own circle and no two circles touch."""
    disp.fig.canvas.draw()
    renderer = disp.fig.canvas.get_renderer()
    for ax in disp.fig.axes:
        if not hasattr(ax, "_brainplot_electrode_pos"):
            continue
        pos = ax._brainplot_electrode_pos
        radii = ax._brainplot_electrode_radii
        # 1) No two circles touch
        n = len(pos)
        for i in range(n):
            for j in range(i + 1, n):
                dist = float(np.hypot(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1]))
                assert dist > radii[i] + radii[j], (
                    f"Electrode circles {ax._brainplot_electrode_names[i]} and {ax._brainplot_electrode_names[j]} touch "
                    f"(dist={dist:.5f}, r_sum={radii[i] + radii[j]:.5f})"
                )
        # 2) Every drawn label's text box lies strictly inside its own circle
        inv = ax.transData.inverted()
        label_texts = [t for t in ax.texts if getattr(t, "_brainplot_electrode_label", False) and t.get_visible()]
        for t in label_texts:
            idx = t._brainplot_electrode_index
            cx, cy = float(pos[idx, 0]), float(pos[idx, 1])
            r = float(radii[idx])
            bb = t.get_window_extent(renderer)
            corners = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y0), (bb.x0, bb.y1), (bb.x1, bb.y1)])
            dists = np.hypot(corners[:, 0] - cx, corners[:, 1] - cy)
            assert np.all(dists <= r * 1.02), (
                f"Label {t.get_text()!r} extends outside its circle (max_dist={dists.max():.5f}, r={r:.5f})"
            )


def test_electrodes_positions_match_topomap():
    ev = bp.datasets.n170_average()["Face"]
    d_elec = bp.topo.electrodes(ev, names=False)
    d_topo = bp.topo.topomap(ev, times=0.13)

    # Compare projected electrode coordinates from electrodes() vs MNE's topomap projection
    from mne.viz.topomap import _prepare_topomap_plot
    from brainplot._slide_helpers import centred, common_sphere

    eeg_info = ev.copy().pick("eeg").info
    eeg_info, sphere = centred(eeg_info, common_sphere(eeg_info))
    _, expected_pos, *_ = _prepare_topomap_plot(eeg_info, "eeg", sphere=sphere)
    drawn_pos = d_elec.ax._brainplot_electrode_pos
    assert drawn_pos.shape == expected_pos.shape
    assert np.allclose(drawn_pos, expected_pos, atol=1e-9)
    assert d_elec.qa()["fail_count"] == 0
    d_elec.close()
    d_topo.close()


@pytest.mark.parametrize("montage", ["colin27_1005", "biosemi64"])
def test_every_map_has_cz_in_the_middle_of_the_head(montage):
    """Positions measured on a real head have their origin behind Cz; no map may show that as a shift to the front."""
    names = mne.channels.make_standard_montage("biosemi64").ch_names
    info = mne.create_info(names, 100.0, "eeg").set_montage(montage)
    d = bp.topo.electrodes(info)
    pos, radius = d.ax._brainplot_electrode_pos, d.ax._brainplot_head_radius
    y = dict(zip(names, pos[:, 1] / radius))
    assert np.allclose(d.ax._brainplot_head_center, 0, atol=1e-3)
    assert abs(y["Cz"]) < 0.06 and abs(y["Fpz"] + y["Oz"]) < 0.06
    assert np.hypot(*pos.T).max() < radius
    d.close()

    ev = mne.EvokedArray(np.ones((64, 3)) * 1e-6, info)
    t = bp.topo.topomap(ev, windows=(0, 0.02))
    ax = next(a for a in t.fig.axes if getattr(a, "_brainplot_is_topomap", False))
    (x0, x1, y0, y1), head = (
        ax.images[0].get_extent(),
        max(ax.lines, key=lambda ln: np.ptp(ln.get_ydata()) if len(ln.get_ydata()) > 50 else 0),
    )
    assert abs(y0 + y1) < 1e-3 and abs(x0 + x1) < 1e-3  # the coloured disc and the outline share the centre
    assert abs(head.get_ydata().max() + head.get_ydata().min()) < 1e-3
    t.close()


def test_electrodes_accepts_info_evoked_epochs_raw_list_and_montage():
    ev = bp.datasets.n170_average()["Face"]
    mon = mne.channels.make_standard_montage("biosemi32")
    raw = mne.io.RawArray(np.zeros((len(ev.ch_names), 10)), ev.info, verbose="ERROR")
    epochs = mne.EpochsArray(np.zeros((2, len(ev.ch_names), 10)), ev.info, verbose="ERROR")

    for obj in (ev.info, ev, [ev, ev], raw, epochs, mon):
        d = bp.topo.electrodes(obj, names=False)
        assert d.qa()["fail_count"] == 0
        d.close()


@pytest.mark.parametrize("montage", ["biosemi32", "biosemi64", "biosemi128"])
def test_electrodes_no_overlaps_at_32_64_128(montage, capsys):
    info = _montage_info(montage)
    rois = None
    if montage == "biosemi128":
        rois = {"Cluster A": ["A1", "A2", "A3"], "Cluster B": ["B1", "B2", "B3"]}
    elif montage == "biosemi64":
        rois = {"Frontal": ["F3", "Fz", "F4"], "Parietal": ["P3", "Pz", "P4"]}
    else:
        rois = {"Frontal": ["F3", "Fz", "F4"], "Parietal": ["P3", "Pz", "P4"]}

    d = bp.topo.electrodes(info, rois=rois, names=True)
    _assert_labels_inside_circles_and_no_touch(d)
    assert d.qa()["fail_count"] == 0
    n_labels = sum(1 for t in d.ax.texts if getattr(t, "_brainplot_electrode_label", False))
    out = capsys.readouterr().out
    if montage == "biosemi32":
        assert n_labels == 32
    elif montage == "biosemi64":
        assert n_labels == 64
    elif montage == "biosemi128":
        assert "size_mm=" in out and "names='rois'" in out
    d.close()


def test_electrodes_rois_colors_and_list_mode_and_names_modes():
    info = _montage_info("biosemi32")
    rois = {"Frontal": ["F3", "Fz", "F4"], "Parietal": ["P3", "Pz", "P4"]}

    d_dict = bp.topo.electrodes(info, rois=rois, names="rois")
    shown = [t.get_text() for t in d_dict.ax.texts if getattr(t, "_brainplot_electrode_label", False)]
    assert set(shown) == {"F3", "Fz", "F4", "P3", "Pz", "P4"}
    assert d_dict.ax.get_legend() is not None
    # Check colors come from house palette (no red/blue reserved for signs)
    from brainplot._tokens import HOUSE_COLORS
    from matplotlib.colors import to_hex

    roi_colors = d_dict.ax._brainplot_roi_colors
    assert to_hex(roi_colors["Frontal"]).lower() == HOUSE_COLORS[0].lower()
    assert to_hex(roi_colors["Parietal"]).lower() == HOUSE_COLORS[1].lower()
    assert d_dict.qa()["fail_count"] == 0
    d_dict.close()

    # List instead of dict = one unnamed group
    d_list = bp.topo.electrodes(info, rois=["F3", "Fz", "F4"], names="rois")
    shown_list = [t.get_text() for t in d_list.ax.texts if getattr(t, "_brainplot_electrode_label", False)]
    assert set(shown_list) == {"F3", "Fz", "F4"}
    assert d_list.ax.get_legend() is None
    assert d_list.qa()["fail_count"] == 0
    d_list.close()

    # names=False hides all electrode names
    d_none = bp.topo.electrodes(info, rois=rois, names=False)
    shown_none = [t.get_text() for t in d_none.ax.texts if getattr(t, "_brainplot_electrode_label", False)]
    assert shown_none == []
    assert d_none.qa()["fail_count"] == 0
    d_none.close()


def test_electrodes_bad_channels_and_eog_excluded(capsys):
    info = _montage_info("biosemi32", add_eog=True, bads=["Fp1"])
    d = bp.topo.electrodes(info, rois={"Frontal": ["F3", "Fz", "F4"]})
    out = capsys.readouterr().out
    assert "Fp1" in out
    # EOG channels are left out
    all_ch = d.ax._brainplot_electrode_names
    assert "VEOG" not in all_ch and "HEOG" not in all_ch
    # Bad channel is drawn as a grey cross (marker='x')
    bad_artists = [c for c in d.ax.collections if getattr(c, "_brainplot_bad_sensors", False)]
    assert len(bad_artists) == 1
    assert d.qa()["fail_count"] == 0
    d.close()


def test_electrodes_errors_unknown_and_duplicate_roi():
    info = _montage_info("biosemi32")
    with pytest.raises(ValueError, match=r"electrodes.*NO_SUCH_CH"):
        bp.topo.electrodes(info, rois={"Frontal": ["F3", "NO_SUCH_CH"]})
    with pytest.raises(ValueError, match=r"electrodes.*Fz"):
        bp.topo.electrodes(info, rois={"Frontal": ["F3", "Fz"], "Midline": ["Fz", "Cz"]})
    with pytest.raises(ValueError, match="electrodes"):
        bp.topo.electrodes(info, names="invalid")


def test_electrodes_svg_export_and_compose(tmp_path: Path):
    ev = bp.datasets.n170_average()
    rois = {"Occipito-temporal": ["PO7", "PO8", "P7", "P8"]}
    d = bp.topo.electrodes(ev["Face"], rois=rois)
    svg = tmp_path / "electrodes.svg"
    pdf = tmp_path / "electrodes.pdf"
    png = tmp_path / "electrodes.png"
    d.save(svg)
    d.save(pdf)
    d.save(png)
    assert png.stat().st_size > 0 and pdf.stat().st_size > 0
    assert "<text" in svg.read_text(encoding="utf-8")
    d.close()

    # Compose electrodes left and ERP waveform right
    comp = bp.compose(
        [
            bp.topo.electrodes.panel(ev["Face"], rois=rois, title="Sensor ROI"),
            bp.erp.waveform.panel(
                {"Face": ev["Face"], "Car": ev["Car"]},
                picks=["PO7", "PO8", "P7", "P8"],
                combine="mean",
                title="N170",
            ),
        ]
    )
    _assert_labels_inside_circles_and_no_touch(comp)
    assert comp.qa()["fail_count"] == 0
    comp.close()
