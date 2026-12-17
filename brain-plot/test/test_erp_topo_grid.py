"""Unit and layout tests for the shared 2D topographic ERP waveform grid (Part 2)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot._spec import erp as erp_spec

CH_19 = [
    "Fp1",
    "Fp2",
    "F7",
    "F3",
    "Fz",
    "F4",
    "F8",
    "T7",
    "C3",
    "Cz",
    "C4",
    "T8",
    "P7",
    "P3",
    "Pz",
    "P4",
    "P8",
    "O1",
    "O2",
]


def _make_montage_info(montage_name: str, ch_names: list[str] | None = None, *, extra_eog: bool = False) -> mne.Info:
    montage = mne.channels.make_standard_montage(montage_name)
    names = list(montage.ch_names if ch_names is None else ch_names)
    types = ["eeg"] * len(names)
    if extra_eog:
        names.append("EOG1")
        types.append("eog")
    info = mne.create_info(names, sfreq=200.0, ch_types=types)
    info.set_montage(montage, on_missing="ignore")
    return info


def _make_evoked_dict(
    montage_name: str,
    ch_names: list[str] | None = None,
    *,
    n_subj: int = 3,
    extra_eog: bool = False,
    bads: list[str] | None = None,
) -> dict[str, list[mne.EvokedArray]]:
    info = _make_montage_info(montage_name, ch_names, extra_eog=extra_eog)
    if bads:
        info["bads"] = list(bads)
    n_ch = len(info["ch_names"])
    times = np.linspace(-0.2, 0.6, 161)
    rng = np.random.default_rng(123)
    out: dict[str, list[mne.EvokedArray]] = {}
    for ci, cname in enumerate(["Standard", "Target"]):
        evs = []
        for _ in range(n_subj):
            wave = (1.5 + 2.0 * ci) * np.exp(-0.5 * ((times - 0.35) / 0.06) ** 2)
            data = (
                np.linspace(0.6, 1.3, n_ch)[:, None] * wave[None, :] + rng.normal(0, 0.4, (n_ch, times.size))
            ) * 1e-6
            evs.append(mne.EvokedArray(data, info.copy(), tmin=-0.2, comment=cname, verbose=False))
        out[cname] = evs
    return out


def _assert_clean_topo_grid(fig, expected_n_ch: int) -> None:
    fig.canvas.draw()
    ch_axes = [a for a in fig.axes if getattr(a, "_brainplot_topo_inset", False)]
    assert len(ch_axes) == expected_n_ch

    # 1. Zero pairwise overlap among channel inset boxes
    rects = [a.get_position() for a in ch_axes]
    for i in range(len(rects)):
        for j in range(i + 1, len(rects)):
            r1, r2 = rects[i], rects[j]
            separated = r1.x1 <= r2.x0 + 1e-9 or r2.x1 <= r1.x0 + 1e-9 or r1.y1 <= r2.y0 + 1e-9 or r2.y1 <= r1.y0 + 1e-9
            assert separated, f"Inset boxes {i} and {j} overlap: {r1} vs {r2}"

    # 2. All channel insets share identical x-limits and y-limits
    xlims = {tuple(round(v, 6) for v in a.get_xlim()) for a in ch_axes}
    ylims = {tuple(round(v, 6) for v in a.get_ylim()) for a in ch_axes}
    assert len(xlims) == 1
    assert len(ylims) == 1

    # 3. All channel labels remain strictly inside figure bounds
    renderer = fig.canvas.get_renderer()
    fw, fh = fig.bbox.width, fig.bbox.height
    for ax in ch_axes:
        assert ax.texts, "Each channel inset must have a channel name label"
        for txt in ax.texts:
            bb = txt.get_window_extent(renderer)
            assert bb.x0 >= -0.5 and bb.y0 >= -0.5 and bb.x1 <= fw + 0.5 and bb.y1 <= fh + 0.5

    # 4. Shared scale reference axis exists and matches shared y-limits
    scale_axes = [a for a in fig.axes if getattr(a, "_brainplot_topo_scale", False)]
    assert len(scale_axes) == 1
    assert tuple(round(v, 6) for v in scale_axes[0].get_ylim()) == next(iter(ylims))

    # 5. Zero layout QA issues
    assert erp_spec.layout_issues(fig) == []


@pytest.mark.parametrize(
    ("montage_name", "ch_names", "expected_n"),
    [
        ("standard_1020", CH_19, 19),
        ("biosemi32", None, 32),
        ("biosemi64", None, 64),
    ],
)
def test_direct_topo_grid_across_montages(montage_name, ch_names, expected_n):
    ev_dict = _make_evoked_dict(montage_name, ch_names, n_subj=3)
    disp = bp.erp.plot(
        ev_dict,
        kind="topo_grid",
        band="se",
        windows=[(0.30, 0.45, "P300")],
        title=f"Direct {expected_n}ch",
    )
    try:
        assert isinstance(disp, bp.Display)
        assert disp.kind == "erp"
        _assert_clean_topo_grid(disp.fig, expected_n)
    finally:
        disp.close()


def test_topo_grid_alias_ci95_polarity_and_filtering():
    ev_dict = _make_evoked_dict("standard_1020", CH_19, n_subj=3, extra_eog=True, bads=["Fp2"])
    disp = bp.erp.topo_grid(ev_dict, band="ci95", polarity="negative_up")
    try:
        ch_axes = [a for a in disp.fig.axes if getattr(a, "_brainplot_topo_inset", False)]
        # Excludes EOG1 and bad channel Fp2 -> 18 good EEG channels
        assert len(ch_axes) == len(CH_19) - 1
        assert all(a.yaxis_inverted() for a in ch_axes)
        _assert_clean_topo_grid(disp.fig, len(CH_19) - 1)
    finally:
        disp.close()


def test_topo_grid_missing_montage_raises_actionable_error():
    info = mne.create_info(["Fz", "Cz", "Pz"], sfreq=100.0, ch_types="eeg")
    ev = mne.EvokedArray(np.zeros((3, 51)), info, tmin=-0.1, verbose=False)
    with pytest.raises(ValueError, match="set_montage"):
        bp.erp.plot(ev, kind="topo_grid")


def _write_synthetic_ave_dataset(root: Path, montage_name: str, ch_names: list[str] | None = None) -> Path:
    data_dir = root / "synth_erp"
    data_dir.mkdir(parents=True, exist_ok=True)
    ev_dict = _make_evoked_dict(montage_name, ch_names, n_subj=3)
    for s_idx in range(3):
        ev_list = [ev_dict["Standard"][s_idx], ev_dict["Target"][s_idx]]
        mne.write_evokeds(data_dir / f"sub-{s_idx + 1:02d}-ave.fif", ev_list, overwrite=True, verbose=False)
    return data_dir


@pytest.mark.parametrize(
    ("montage_name", "ch_names", "expected_n"),
    [
        ("standard_1020", CH_19, 19),
        ("biosemi32", None, 32),
        ("biosemi64", None, 64),
    ],
)
def test_declarative_erp_topo_grid_and_explore(montage_name, ch_names, expected_n):
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = _write_synthetic_ave_dataset(Path(tmp), montage_name, ch_names)
        spec = {
            "data": str(data_dir),
            "conditions": {"Standard": "Standard", "Target": "Target"},
            "kind": "erp",
            "layout": "topo_grid",
            "channels": "all",
            "overlay": "conditions",
            "error": "sem",
            "components": [{"name": "P300", "tmin_ms": 280, "tmax_ms": 420}],
            "width_mm": 180,
            "height_mm": 135,
            "formats": ["png"],
        }
        pngs = bp.erp.plot(spec, show=False)
        assert len(pngs) == 1
        png = pngs[0]
        assert png.is_file()
        cap = png.with_name(f"{png.stem}_caption.md")
        run = png.with_name(f"{png.stem}_run.json")
        assert cap.is_file() and run.is_file()
        cap_txt = cap.read_text(encoding="utf-8")
        assert "2D scalp topographic layout" in cap_txt
        assert "SEM" in cap_txt
        run_data = json.loads(run.read_text(encoding="utf-8"))
        assert run_data["layout_issues"] == []
        assert len(run_data["channels"]) == expected_n

        # Also verify bp.erp.explore(..., layout="topo_grid")
        explore_spec = {
            "data": str(data_dir),
            "conditions": {"Standard": "Standard", "Target": "Target"},
            "formats": ["png"],
        }
        explore_pngs = bp.erp.explore(explore_spec, show=False, layout="topo_grid")
        assert len(explore_pngs) == 1
        assert explore_pngs[0].is_file()
        assert "ERP-topo-grid" in explore_pngs[0].name
    plt.close("all")


def test_explore_topo_grid_with_explicit_channels_and_validation():
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = _write_synthetic_ave_dataset(Path(tmp), "standard_1020", CH_19)
        base = {
            "data": str(data_dir),
            "conditions": {"Standard": "Standard", "Target": "Target"},
            "formats": ["png"],
        }
        pngs_all = bp.erp.explore({**base, "channels": "all"}, show=False, layout="topo_grid")
        assert len(pngs_all) == 1
        assert pngs_all[0].is_file()
        assert "ERP-topo-grid_all_" in pngs_all[0].name

        pngs_sub = bp.erp.explore({**base, "channels": ["Fz", "Cz", "Pz"]}, show=False, layout="topo_grid")
        assert len(pngs_sub) == 1
        assert pngs_sub[0].is_file()
        assert "ERP-topo-grid_3ch_" in pngs_sub[0].name

        # Invalid channels for topo_grid (duplicate names or 2D grid rows) rejected by check_explore
        with pytest.raises(SystemExit):
            erp_spec.check_explore({**base, "layout": "topo_grid", "channels": ["Fz", "Fz"]})
        with pytest.raises(SystemExit):
            erp_spec.check_explore({**base, "layout": "topo_grid", "channels": [["Fz", "Cz"]]})
    plt.close("all")


def test_plot_erp_topo_grid_numpy_array_valid_and_mismatch():
    from brainplot._render.waveform import plot_erp_topo_grid

    info = _make_montage_info("standard_1020", CH_19)
    times = np.linspace(-0.2, 0.6, 81)
    rng = np.random.default_rng(7)
    arr_2d = rng.normal(0.0, 1.5, (len(CH_19), times.size))
    fig = plot_erp_topo_grid(arr_2d, times=times, info=info, unit="uV", labels="CondA")
    try:
        _assert_clean_topo_grid(fig, len(CH_19))
    finally:
        plt.close(fig)

    arr_3d = rng.normal(0.0, 1.5, (2, len(CH_19), times.size))
    fig3 = plot_erp_topo_grid(arr_3d, times=times, info=info, unit="uV", labels=["A", "B"])
    try:
        _assert_clean_topo_grid(fig3, len(CH_19))
    finally:
        plt.close(fig3)

    # Mismatched channel count when picks is None raises clear ValueError
    bad_arr = rng.normal(0.0, 1.5, (len(CH_19) - 2, times.size))
    with pytest.raises(ValueError, match="channel count"):
        plot_erp_topo_grid(bad_arr, times=times, info=info, unit="uV")


def test_topo_grid_json_spec_file_path():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_dir = _write_synthetic_ave_dataset(root, "standard_1020", CH_19)
        spec_path = root / "topo_grid_spec.json"
        # Intentionally omit kind/layout/channels and use a relative data path to verify read_spec + setdefault
        spec_payload = {
            "data": data_dir.name,
            "conditions": {"Standard": "Standard", "Target": "Target"},
            "overlay": "conditions",
            "formats": ["png"],
        }
        spec_path.write_text(json.dumps(spec_payload), encoding="utf-8")

        pngs_alias = bp.erp.topo_grid(spec_path, show=False)
        assert len(pngs_alias) == 1
        assert pngs_alias[0].is_file()
        assert "ERP-topo-grid_all_" in pngs_alias[0].name

        pngs_plot = bp.erp.plot(str(spec_path), kind="topo_grid", show=False)
        assert len(pngs_plot) == 1
        assert pngs_plot[0].is_file()
        assert "ERP-topo-grid_all_" in pngs_plot[0].name
    plt.close("all")


def test_topo_grid_single_channel():
    ev_dict = _make_evoked_dict("standard_1020", ["Cz"], n_subj=3)
    disp = bp.erp.topo_grid(ev_dict, band="se", title="Single channel")
    try:
        _assert_clean_topo_grid(disp.fig, 1)
    finally:
        disp.close()
