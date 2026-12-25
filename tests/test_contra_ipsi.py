"""Tests for bp.contra_ipsi() and its integration with bp.erp.waveform / bp.erp.difference."""

from __future__ import annotations

import mne
import numpy as np
import pytest

import brainplot as bp


def _make_evoked(
    values_uv: dict[str, float | np.ndarray],
    *,
    ch_names: list[str] | None = None,
    sfreq: float = 250.0,
    tmin: float = -0.1,
    n_times: int = 125,
    bads: list[str] | None = None,
) -> mne.EvokedArray:
    names = list(ch_names) if ch_names is not None else ["PO7", "PO8", "P7", "P8", "Cz"]
    data = np.zeros((len(names), n_times), dtype=float)
    for ch, val in values_uv.items():
        data[names.index(ch)] = np.asarray(val, dtype=float) * 1e-6
    info = mne.create_info(names, sfreq, "eeg", verbose="ERROR")
    if bads:
        info["bads"] = list(bads)
    return mne.EvokedArray(data, info, tmin=tmin, verbose="ERROR")


def test_contra_ipsi_known_answer_single_evoked():
    """-2 uV only at contralateral electrode, 0 at ipsilateral -> contra=-2, ipsi=0, diff=-2."""
    left = _make_evoked({"PO8": -2.0, "PO7": 0.0})
    right = _make_evoked({"PO7": -2.0, "PO8": 0.0})
    left_before = left.data.copy()
    right_before = right.data.copy()

    res = bp.contra_ipsi(left, right, picks=("PO7", "PO8"))

    assert list(res.keys()) == ["Contralateral", "Ipsilateral"]
    contra, ipsi = res["Contralateral"], res["Ipsilateral"]
    assert isinstance(contra, mne.Evoked)
    assert isinstance(ipsi, mne.Evoked)
    assert contra.ch_names == ["PO7/PO8"]
    assert ipsi.ch_names == ["PO7/PO8"]
    assert np.allclose(contra.data * 1e6, -2.0)
    assert np.allclose(ipsi.data * 1e6, 0.0)
    assert np.allclose((contra.data - ipsi.data) * 1e6, -2.0)
    assert np.allclose(contra.times, left.times)
    # No channel position because PO7/PO8 is not one scalp location.
    for ev in (contra, ipsi):
        loc = ev.info["chs"][0]["loc"][:3]
        assert (not np.isfinite(loc).any()) or np.allclose(loc, 0.0)
    # Input Evokeds are not mutated.
    assert np.array_equal(left.data, left_before)
    assert np.array_equal(right.data, right_before)

    # Goes straight into waveform and difference with the pair name as picks.
    d_wf = bp.erp.waveform(res, picks="PO7/PO8")
    assert d_wf.qa()["fail_count"] == 0
    d_diff = bp.erp.difference(res, picks="PO7/PO8")
    assert np.allclose(d_diff.ax.lines[0].get_ydata(), -2.0, atol=1e-5)


def test_contra_ipsi_asymmetric_amplitudes_and_multiple_pairs():
    """Different amplitudes on the two sides and multiple electrode pairs."""
    left = _make_evoked({"PO8": -3.0, "PO7": 1.0, "P8": -4.0, "P7": 2.0})
    right = _make_evoked({"PO7": -1.0, "PO8": 0.5, "P7": -2.0, "P8": 0.0})

    res = bp.contra_ipsi(left, right, picks=[("PO7", "PO8"), ("P7", "P8")])
    contra, ipsi = res["Contralateral"], res["Ipsilateral"]

    assert contra.ch_names == ["PO7/PO8", "P7/P8"]
    assert ipsi.ch_names == ["PO7/PO8", "P7/P8"]
    # PO7/PO8: contra = mean(-3, -1) = -2.0; ipsi = mean(1, 0.5) = 0.75
    assert np.allclose(contra.data[0] * 1e6, -2.0)
    assert np.allclose(ipsi.data[0] * 1e6, 0.75)
    # P7/P8: contra = mean(-4, -2) = -3.0; ipsi = mean(2, 0) = 1.0
    assert np.allclose(contra.data[1] * 1e6, -3.0)
    assert np.allclose(ipsi.data[1] * 1e6, 1.0)


def test_contra_ipsi_subject_lists_and_plots(tmp_path):
    """List of per-subject Evokeds returns lists and plots cleanly in waveform and difference."""
    rng = np.random.default_rng(7)
    t = np.linspace(-0.1, 0.4, 126)
    n2pc = -2.0 * np.exp(-0.5 * ((t - 0.24) / 0.03) ** 2)
    base = 1.5 * np.exp(-0.5 * ((t - 0.12) / 0.025) ** 2)

    left_list, right_list = [], []
    for _ in range(10):
        noise_l = rng.normal(0, 0.3, size=(2, t.size))
        noise_r = rng.normal(0, 0.3, size=(2, t.size))
        left_list.append(
            _make_evoked(
                {"PO7": base + noise_l[0], "PO8": base + n2pc + noise_l[1]},
                n_times=t.size,
            )
        )
        right_list.append(
            _make_evoked(
                {"PO7": base + n2pc + noise_r[0], "PO8": base + noise_r[1]},
                n_times=t.size,
            )
        )

    ci_data = bp.contra_ipsi(left_list, right_list, picks=("PO7", "PO8"))
    assert isinstance(ci_data["Contralateral"], list)
    assert isinstance(ci_data["Ipsilateral"], list)
    assert len(ci_data["Contralateral"]) == 10
    assert len(ci_data["Ipsilateral"]) == 10

    disp_wf = bp.erp.waveform(ci_data, picks="PO7/PO8", ci=0.95)
    assert disp_wf.qa()["fail_count"] == 0
    for ext in ("png", "pdf", "svg"):
        out = tmp_path / f"contra_ipsi_wf.{ext}"
        disp_wf.save(out)
        assert out.is_file() and out.stat().st_size > 0
    svg_text = (tmp_path / "contra_ipsi_wf.svg").read_text(encoding="utf-8")
    assert "<text" in svg_text

    disp_diff = bp.erp.difference(ci_data, picks="PO7/PO8", ci=0.95)
    assert disp_diff.qa()["fail_count"] == 0
    diff_line = disp_diff.ax.lines[0].get_ydata()
    expected_diff = np.mean(
        [(c.data[0] - i.data[0]) * 1e6 for c, i in zip(ci_data["Contralateral"], ci_data["Ipsilateral"])],
        axis=0,
    )
    assert np.allclose(diff_line, expected_diff, atol=1e-5)


def test_contra_ipsi_errors():
    """All error cases name bp.contra_ipsi and explain what is wrong."""
    ev_l = _make_evoked({"PO8": -2.0})
    ev_r = _make_evoked({"PO7": -2.0})

    # Unequal numbers of people
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi([ev_l, ev_l], [ev_r])

    # Different times
    ev_short = _make_evoked({"PO7": -2.0}, n_times=100)
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_l, ev_short)

    # Different channels
    ev_other_ch = _make_evoked({"PO7": -2.0}, ch_names=["PO7", "PO8", "O1", "O2"])
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_l, ev_other_ch)

    # Electrode not present
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_l, ev_r, picks=("C3", "C4"))

    # Pair in wrong order (even before odd)
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_l, ev_r, picks=("PO8", "PO7"))

    # Both odd or both even
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_l, ev_r, picks=("PO7", "P7"))
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_l, ev_r, picks=("PO8", "P8"))

    # Mixed single Evoked and list
    with pytest.raises(TypeError, match="bp.contra_ipsi"):
        bp.contra_ipsi([ev_l], ev_r)

    # Empty lists
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi([], [])

    # Bad channel in picked pair
    ev_bad = _make_evoked({"PO8": -2.0}, bads=["PO8"])
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_bad, ev_r)

    # Duplicate pair or identical electrode
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_l, ev_r, picks=[("PO7", "PO8"), ("PO7", "PO8")])
    with pytest.raises(ValueError, match="bp.contra_ipsi"):
        bp.contra_ipsi(ev_l, ev_r, picks=("PO7", "PO7"))


def test_contra_ipsi_series_and_iterables():
    """Accept pandas Series, tuples, and arrays cut from a table."""
    import pandas as pd

    left_evs = [_make_evoked({"PO8": -2.0 * (i + 1), "PO7": 0.0}) for i in range(3)]
    right_evs = [_make_evoked({"PO7": -2.0 * (i + 1), "PO8": 0.0}) for i in range(3)]
    table = pd.DataFrame(
        {
            "subject": ["s1", "s2", "s3", "s1", "s2", "s3"],
            "side": ["left", "left", "left", "right", "right", "right"],
            "evoked": left_evs + right_evs,
        }
    )

    res_series = bp.contra_ipsi(table.evoked[table.side == "left"], table.evoked[table.side == "right"])
    assert len(res_series["Contralateral"]) == 3
    for i, ev in enumerate(res_series["Contralateral"]):
        assert np.allclose(ev.data * 1e6, -2.0 * (i + 1))

    res_tuple = bp.contra_ipsi(tuple(left_evs), np.array(right_evs, dtype=object))
    assert len(res_tuple["Ipsilateral"]) == 3
    assert np.allclose(res_tuple["Ipsilateral"][0].data, 0.0)


def test_contra_ipsi_preserves_baseline_and_filters():
    """Preserve ev.baseline (without re-subtracting) and info highpass/lowpass when inputs agree."""
    left = _make_evoked({"PO8": -2.0, "PO7": 1.0})
    right = _make_evoked({"PO7": -2.0, "PO8": 1.0})
    for ev in (left, right):
        ev.baseline = (-0.1, 0.0)
        with ev.info._unlock():
            ev.info["highpass"] = 0.1
            ev.info["lowpass"] = 30.0

    res = bp.contra_ipsi(left, right)
    for ev in (res["Contralateral"], res["Ipsilateral"]):
        assert ev.baseline == (-0.1, 0.0)
        assert ev.info["highpass"] == pytest.approx(0.1)
        assert ev.info["lowpass"] == pytest.approx(30.0)
    # Values must not be baseline-subtracted again.
    assert np.allclose(res["Contralateral"].data * 1e6, -2.0)
    assert np.allclose(res["Ipsilateral"].data * 1e6, 1.0)

    # Disagreeing baselines drop baseline cleanly.
    right2 = right.copy()
    right2.baseline = (-0.05, 0.0)
    res2 = bp.contra_ipsi(left, right2)
    assert res2["Contralateral"].baseline is None


def test_custom_units_and_heatmap_roundoff():
    """Custom display units on Evoked topomap/waveform and non-negative heatmap round-off."""
    ev = bp.datasets.n170_average()["Face"]
    d_wf = bp.erp.waveform(ev, picks="PO8", unit="µV / SD")
    assert d_wf.qa()["fail_count"] == 0
    assert d_wf.ax.get_ylabel() == "µV / SD"
    assert np.allclose(d_wf.ax.lines[0].get_ydata(), ev.get_data(picks="PO8")[0] * 1e6, atol=1e-4)

    d_topo = bp.topo.topomap(ev, windows=[(0.11, 0.15), (0.25, 0.35)], unit="µV / SD")
    assert d_topo.qa()["fail_count"] == 0
    assert any(ax.get_ylabel() == "µV / SD" for ax in d_topo.fig.axes)

    au_ev = mne.EvokedArray(ev.data * 1e6, ev.info, tmin=ev.times[0], verbose="ERROR")
    d_au_wf = bp.erp.waveform(au_ev, picks="PO8", unit="a.u.")
    assert d_au_wf.qa()["fail_count"] == 0
    assert d_au_wf.ax.get_ylabel() == "a.u."
    assert np.allclose(d_au_wf.ax.lines[0].get_ydata(), au_ev.get_data(picks="PO8")[0], atol=1e-4)

    d_long = bp.topo.topomap(
        {"Estimated": au_ev, "True": au_ev}, windows=[(0.11, 0.15), (0.25, 0.35)], unit="Weight (a.u.)"
    )
    assert d_long.qa()["fail_count"] == 0

    mat = np.array([[-2.2e-16, 0.41], [0.41, 0.0]])
    d_hm = bp.stats.heatmap(mat, row_labels=["A", "B"], col_labels=["A", "B"], square=True)
    assert d_hm.qa()["fail_count"] == 0
    assert d_hm.ax.images[0].get_clim()[0] == 0.0
    assert "−0.00" not in [t.get_text() for t in d_hm.ax.texts]
