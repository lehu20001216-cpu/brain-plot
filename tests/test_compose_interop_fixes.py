"""Regression tests for compose interoperability, MNE cluster 4-tuple intake, and signature/parts honesty."""

from __future__ import annotations

import inspect

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pytest

import brainplot as bp
from brainplot._compose import _in_panel
from brainplot._namespace import FIGURES
from brainplot._qa import evaluate_figure


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def _tier1_fails(fig) -> list:
    report = evaluate_figure(fig)
    checks = report["checks"] if isinstance(report, dict) else report.checks
    out = []
    for c in checks:
        sev = c["severity"] if isinstance(c, dict) else c.severity
        if sev == "FAIL":
            cid = c["check_id"] if isinstance(c, dict) else c.check_id
            obs = c["observed"] if isinstance(c, dict) else c.observed
            out.append((cid, obs))
    return out


def _make_info() -> mne.Info:
    ch_names = ["Fp1", "Fp2", "F3", "Fz", "F4", "C3", "Cz", "C4", "P3", "Pz", "P4", "O1", "O2"]
    info = mne.create_info(ch_names=ch_names, sfreq=100.0, ch_types="eeg")
    info.set_montage("colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020")
    return info


def _make_evoked(info: mne.Info | None = None) -> mne.Evoked:
    use_info = info or _make_info()
    times = np.linspace(-0.1, 0.5, 61)
    rng = np.random.default_rng(7)
    data = rng.normal(0.0, 2e-6, size=(len(use_info["ch_names"]), times.size))
    data[-4:, 30:45] += 5e-6
    return mne.EvokedArray(data, use_info.copy(), tmin=-0.1, verbose="error")


def _make_ica() -> mne.preprocessing.ICA:
    info = _make_info()
    rng = np.random.default_rng(123)
    n_epochs, n_ch, n_times = 10, len(info["ch_names"]), 60
    t = np.arange(n_times) / 100.0
    s0 = np.sin(2 * np.pi * 10.0 * t)[None, :] + 0.1 * rng.normal(size=(n_epochs, n_times))
    s1 = np.cos(2 * np.pi * 6.0 * t)[None, :] + 0.1 * rng.normal(size=(n_epochs, n_times))
    mixing = rng.normal(0.0, 1e-5, size=(n_ch, 2))
    data = np.einsum("cn,ent->ect", mixing, np.stack([s0, s1], axis=1)) + rng.normal(
        0.0, 1e-6, size=(n_epochs, n_ch, n_times)
    )
    events = np.column_stack(
        [np.arange(n_epochs) * n_times, np.zeros(n_epochs, dtype=int), np.ones(n_epochs, dtype=int)]
    )
    epochs = mne.EpochsArray(data, info, events=events, tmin=-0.1, verbose="error")
    ica = mne.preprocessing.ICA(n_components=3, random_state=42, max_iter=200, verbose="error")
    ica.fit(epochs, verbose="error")
    return ica


def _make_volume() -> tuple[np.ndarray, np.ndarray]:
    vol = np.zeros((20, 24, 20), dtype=float)
    vol[8:13, 10:15, 8:13] = 5.0
    aff = np.diag([4.0, 4.0, 4.0, 1.0])
    aff[:3, 3] = [-40, -48, -32]
    return vol, aff


# ============================================================================
# Blocker 1: compose silent blank panels, ortho/glassbrain colorbar, ica.topomap.panel
# ============================================================================


def test_stats_topomap_draws_into_supplied_host_ax_single_and_multi():
    ev = _make_evoked()
    t_vals = np.random.default_rng(1).normal(0.0, 1.0, size=(len(ev.ch_names), ev.times.size))
    mask = np.zeros_like(t_vals, dtype=bool)
    mask[-3:, 25:35] = True
    t_vals[-3:, 25:35] += 4.0

    # Single map directly in host ax
    fig, ax = plt.subplots()
    disp = bp.stats.topomap(t_vals, times=ev.times, info=ev.info, mask=mask, windows=(0.15, 0.25), ax=ax)
    assert disp.fig is fig
    assert ax.images, "single stats.topomap must draw onto supplied host ax"

    # Multi-map in compose
    d = bp.compose(
        [
            bp.stats.topomap.panel(t_vals, times=ev.times, info=ev.info, mask=mask, n_maps=2),
            bp.erp.waveform.panel(ev, picks="Pz"),
        ]
    )
    assert _tier1_fails(d.fig) == []


def test_in_panel_rejects_renderer_that_creates_new_figure_leaving_host_empty():
    fig_host, ax_host = plt.subplots()

    def rogue_renderer(*, ax=None, compose=False):
        other_fig, other_ax = plt.subplots()
        other_ax.plot([0, 1], [0, 1])
        return bp.Display(other_fig, other_ax, kind="rogue")

    wrapped = _in_panel(rogue_renderer)
    with pytest.raises(RuntimeError, match="different Figure"):
        wrapped(ax_host)
    assert fig_host is ax_host.figure


def test_ica_topomap_panel_single_and_multi_in_compose():
    ica = _make_ica()
    ev = _make_evoked()
    assert hasattr(bp.ica.topomap, "panel")

    d1 = bp.compose(
        [
            bp.ica.topomap.panel(ica, picks=0),
            bp.erp.waveform.panel(ev, picks="Pz"),
        ]
    )
    assert _tier1_fails(d1.fig) == []

    d2 = bp.compose(
        [
            bp.ica.topomap.panel(ica, picks=[0, 1]),
            bp.erp.waveform.panel(ev, picks="Pz"),
        ]
    )
    assert _tier1_fails(d2.fig) == []


@pytest.mark.parametrize("kind", ["ortho", "glassbrain"])
def test_nilearn_compose_has_no_text_colorbar_overlap(kind: str):
    ev = _make_evoked()
    vol, aff = _make_volume()
    fn = bp.source.ortho.panel if kind == "ortho" else bp.source.glassbrain.panel
    d = bp.compose(
        [
            fn(vol, affine=aff),
            bp.erp.waveform.panel(ev, picks="Pz"),
        ]
    )
    fails = _tier1_fails(d.fig)
    assert not any(cid == "text_colorbar_overlap" for cid, _ in fails), fails
    assert fails == [], fails


# ============================================================================
# Blocker 2: native MNE cluster 4-tuple intake and orientation alignment
# ============================================================================


def test_stats_raster_and_topomap_accept_mne_cluster_four_tuple():
    mne.set_log_level("ERROR")
    tbl = bp.datasets.n170()
    ev = bp.datasets.n170_average()["Face"]
    x_face = np.stack([e.data.T for e in tbl[tbl.condition == "Face"].evoked])
    x_car = np.stack([e.data.T for e in tbl[tbl.condition == "Car"].evoked])
    adj, _ = mne.channels.find_ch_adjacency(ev.info, "eeg")
    res = mne.stats.spatio_temporal_cluster_1samp_test(
        x_face - x_car, n_permutations=20, adjacency=adj, seed=1, verbose=False
    )

    d_raster = bp.stats.raster(res, times=ev.times, info=ev.info)
    assert isinstance(d_raster, bp.Display)
    assert d_raster.ax.images

    d_topo = bp.stats.topomap(res, times=ev.times, info=ev.info)
    assert isinstance(d_topo, bp.Display)
    assert d_topo.fig.axes

    # Explicit F statistic still works with 4-tuple
    f_res = (np.abs(res[0]) ** 2, res[1], res[2], res[3])
    d_f = bp.stats.topomap(f_res, times=ev.times, info=ev.info, statistic="F")
    assert d_f.fig.axes[0].images[0].get_clim()[0] == pytest.approx(0.0)


def test_stats_raster_auto_orients_n_times_by_n_channels():
    ev = _make_evoked()
    t_vals_ch_t = np.random.default_rng(3).normal(size=(len(ev.ch_names), ev.times.size))
    d_ch_t = bp.stats.raster(t_vals_ch_t, times=ev.times, info=ev.info)
    d_t_ch = bp.stats.raster(t_vals_ch_t.T, times=ev.times, info=ev.info)
    assert d_ch_t.ax.images[0].get_array().shape == d_t_ch.ax.images[0].get_array().shape


# ============================================================================
# Blocker 3: parameter orthogonality and honest signatures
# ============================================================================


def test_topo_topomap_panel_accepts_scalar_times_and_parts_forwarding():
    ev = _make_evoked()
    d_standalone = bp.topo.topomap(ev, windows=(0.1, 0.2), parts={"image": {"cmap": "viridis"}})
    assert isinstance(d_standalone, bp.Display)

    p_parts = bp.topo.topomap.panel(ev, windows=(0.1, 0.2), parts={"image": {"cmap": "viridis"}})
    d_parts = bp.compose([p_parts, bp.erp.waveform.panel(ev, picks="Pz")])
    assert d_parts.fig.axes

    p_scalar = bp.topo.topomap.panel(ev, times=0.1)
    d_scalar = bp.compose([p_scalar, bp.erp.waveform.panel(ev, picks="Pz")])
    assert d_scalar.fig.axes


def test_compose_preserves_and_distinguishes_colorbar_label_parts():
    tfr = np.ones((5, 20))
    t = np.linspace(-0.1, 0.5, 20)
    f = np.arange(4.0, 9.0)
    d = bp.compose(
        [
            bp.tfr.tfr.panel(tfr, times=t, freqs=f, unit="dB", parts={"colorbar": {"label": "Power A"}}),
            bp.tfr.tfr.panel(tfr * 2, times=t, freqs=f, unit="dB", parts={"colorbar": {"label": "Power B"}}),
        ]
    )
    bars = [ax for ax in d.fig.axes if hasattr(ax, "_brainplot_cbar_quantity")]
    labels = [ax.get_ylabel() or ax.yaxis.label.get_text() for ax in bars]
    assert "Power A" in labels and "Power B" in labels, labels
    assert len(bars) == 2


def test_combined_figures_do_not_declare_ax_in_public_signature():
    combined = [(dom, name) for dom, names in FIGURES.items() for name in names if "_" in name]
    assert len(combined) == 11
    offenders = [
        f"{dom}.{name}"
        for dom, name in combined
        if "ax" in inspect.signature(getattr(getattr(bp, dom), name)).parameters
    ]
    assert offenders == [], f"Combined figures falsely declare ax=: {offenders}"
