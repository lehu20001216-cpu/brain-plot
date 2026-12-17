"""Synthetic regression checks for the December figure audit."""

import sys
from pathlib import Path

import mne
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "brain-plot"), str(ROOT / "examples")]
import brainplot as bp
import brainplot._spec.erp as ep
import brainplot._spec.cluster as cl


def test_01_cluster_spacing(tmp_path):
    import test_cluster as tc

    folder = tc.make_synthetic_run(tmp_path)
    times = tc.TIMES_MS.copy()
    times[100:] += 1
    tc.write_csv(folder / "time_axis.csv", ["time_index", "time_ms"], enumerate(times))
    with pytest.raises(SystemExit, match=r"99.*100.*3.*ms"):
        cl.read_run(dict(data=str(folder), tests=[tc.T01]))
    with pytest.raises(ValueError, match=r"99.*100.*0.003.*seconds"):
        bp.plot_cluster_raster(np.zeros((1, len(times))), times=times / 1000, channels=["Cz"])


def test_02_single_sample_coverage():
    t = np.arange(11) / 100
    labels = ["S1"] * 5 + ["S2"] + ["S1"] * 5
    ax = bp.plot_gfp(np.ones(11), times=t, unit="uV", labels=labels)
    spans = {
        c.get_label(): [[p.vertices[:, 0].min(), p.vertices[:, 0].max()] for p in c.get_paths()] for c in ax.collections
    }
    np.testing.assert_allclose(spans["S2"], [[0.045, 0.055]])
    np.testing.assert_allclose(spans["S1"], [[0.0, 0.045], [0.055, 0.1]])
    ax = bp.plot_gfp([1, 2, 1], times=[0, 0.01, 0.04], unit="uV", labels=["A", None, "B"])
    limits = [[p.vertices[:, 0].min(), p.vertices[:, 0].max()] for c in ax.collections for p in c.get_paths()]
    np.testing.assert_allclose(limits, [[0, 0.005], [0.025, 0.04]])


def test_03_evoked_units():
    info = mne.create_info(["Cz", "Pz", "Fz", "Oz"], 100, "eeg")
    from test_cluster import MONTAGE

    info.set_montage(MONTAGE)
    ev = mne.EvokedArray(np.arange(12).reshape(4, 3) * 1e-6, info)
    ev.info["chs"][0]["unit"] = mne.io.constants.FIFF.FIFF_UNIT_T
    for func, kw in [
        (bp.plot_erp_waveform, {}),
        (bp.plot_gfp, {}),
        (bp.plot_butterfly, {}),
        (bp.plot_topomap, {"time": 0.01}),
        (bp.plot_topomap_row, {"times": [0.01, 0.02]}),
    ]:
        with pytest.raises(ValueError, match="Cz.*112.*volts"):
            func(ev, **kw)
    good = bp.plot_erp_waveform(ev, picks=["Pz"])
    np.testing.assert_allclose(good.lines[0].get_ydata(), [3, 4, 5])


@pytest.mark.parametrize("metric", ["sem", "sd", "ci95"])
def test_04_hops_no_metric(metric):
    import brainplot._spec.topo_uncertainty as tu

    spec = dict(kind="topo", uncertainty=dict(encoding="hops", metric=metric))
    with pytest.raises(SystemExit, match="metric.*adjacent.*bounds"):
        tu.validate_uncertainty_spec(spec, ep.die)
    config = tu.validate_uncertainty_spec(dict(kind="topo", uncertainty={"encoding": "hops"}), ep.die)
    assert "metric" not in config
    assert "mean" in tu.uncertainty_name_part(config)
    assert tu.uncertainty_name_part({"encoding": "adjacent"}).endswith("-sem")


def _small_spec(tmp_path):
    import test_topo_uncertainty as fixture

    data = tmp_path / "data"
    fixture._make_dataset(data, n_subj=2)
    return fixture._base_topo_spec(data, kind="combo", width_mm=180, height_mm=120)


def _capture(monkeypatch):
    captured = []
    original = ep.save_figure

    def save(fig, out, slide, *args, **kwargs):
        captured.append((fig, out))
        original(fig, out, slide, 90)

    monkeypatch.setattr(ep, "save_figure", save)
    return captured


def test_05_effective_axes(tmp_path, monkeypatch):
    import json
    from PIL import Image

    spec = _small_spec(tmp_path)
    captures = _capture(monkeypatch)
    images = []
    for option in ({"axes": "cross"}, {"axes": "box"}, {}):
        ep.plot(dict(spec, **option))
        fig, out = captures[-1]
        ax = fig.axes[0]
        expected = option.get("axes", "box")
        assert ax.spines["left"].get_position()[0] == ("data" if expected == "cross" else "outward")
        rec = json.loads(Path(str(out) + "_run.json").read_text("utf8"))
        assert rec["axes_effective"] == expected
        assert rec["spec"].get("axes") == option.get("axes")
        images.append(np.asarray(Image.open(str(out) + ".png")))
    assert not np.array_equal(images[0], images[1])
    np.testing.assert_array_equal(images[1], images[2])
    ep.plot(dict(spec, kind="erp", layout="grid", channels=[["Fz", "Cz"]], components=[]))
    assert all(ax.spines["left"].get_position()[0] == "outward" for ax in captures[-1][0].axes)


def _table(tmp_path, rows, **selection):
    import brainplot._spec.compose as renderer

    path = tmp_path / "synthetic.csv"
    path.write_text("subject_id,group,condition,time_ms,channel,value\n" + rows, encoding="utf8")
    panel = dict(type="erp_table", dataset="x", **selection)
    spec = dict(spec_version="2.0", panels=[panel], datasets={"x": {"path": path.name}}, out_dir=str(tmp_path / "out"))
    return renderer.compose_figure(spec, base_dir=tmp_path)


_TABLE = "1,G,A,0,Cz,0\n2,G,A,0,Cz,2\n3,G,A,0,Cz,4\n1,G,A,100,Cz,0\n2,G,A,100,Cz,2\n"


def test_12_incomplete_erp_table(tmp_path, monkeypatch):
    import brainplot._spec.compose as renderer

    records = []
    original = renderer.draw_waveform_trace

    def capture(*args, **kwargs):
        records.append(kwargs["band"])
        return original(*args, **kwargs)

    monkeypatch.setattr(renderer, "draw_waveform_trace", capture)
    with pytest.raises(ValueError, match="incomplete|non-finite"):
        _table(tmp_path, _TABLE)
    with pytest.raises(ValueError, match="non-finite"):
        _table(tmp_path, _TABLE + "3,G,A,100,Cz,NaN\n")
    _table(tmp_path, _TABLE + "3,G,A,100,Cz,4\n")
    low, high = records[-1]
    np.testing.assert_allclose(low, np.full(2, 2 - 2 / np.sqrt(3)))
    np.testing.assert_allclose(high, np.full(2, 2 + 2 / np.sqrt(3)))


def _npz_panel(tmp_path, kind, **arrays):
    import brainplot._spec.compose as renderer

    path = tmp_path / "synthetic.npz"
    np.savez(path, **arrays)
    panel = dict(type=kind, dataset="x")
    spec = dict(spec_version="2.0", panels=[panel], datasets={"x": {"path": path.name}}, out_dir=str(tmp_path / "out"))
    return renderer.compose_figure(spec, base_dir=tmp_path)


def test_13_tfr_select_measure(tmp_path, monkeypatch):
    import brainplot._spec.compose as renderer

    seen = []
    real = renderer.draw_tfr_mesh

    def capture(ax, times, freqs, values, **kwargs):
        seen.append(values)
        return real(ax, times, freqs, values, **kwargs)

    monkeypatch.setattr(renderer, "draw_tfr_mesh", capture)
    data = dict(
        freqs=[5.0, 10.0],
        times_ms=[-50.0, 0.0, 50.0],
        ch_names=["Cz"],
        power=np.full((1, 2, 3), 8.0),
        itc=np.full((1, 2, 3), 0.4),
    )
    _npz_panel(tmp_path, "tfr", measure="itc", **data)
    np.testing.assert_array_equal(seen[-1], np.full((2, 3), 0.4))
    with pytest.raises(ValueError, match="measure"):
        _npz_panel(tmp_path, "tfr", **data)
    data.pop("itc")
    with pytest.raises(ValueError, match="measure"):
        _npz_panel(tmp_path, "tfr", measure="itc", **data)
    data["power"][0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        _npz_panel(tmp_path, "tfr", measure="power", **data)


def test_14_explicit_microstate_time(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    centers = np.array([[0, 1, -1], [1, -1, 0]])
    base = dict(centers=centers, evoked=np.ones((3, 200)))
    with pytest.raises(ValueError, match="times_ms"):
        _npz_panel(tmp_path, "microstate_3in1", **base)
    for bad in ([0, 1], np.zeros(200)):
        with pytest.raises(ValueError, match="times_ms"):
            _npz_panel(tmp_path, "microstate_3in1", times_ms=bad, **base)
    original = Axes.fill_between
    spans = []

    def capture(self, *args, **kwargs):
        poly = original(self, *args, **kwargs)
        if kwargs.get("label") == "MS2":
            x = poly.get_paths()[0].vertices[:, 0]
            spans.append((x.min(), x.max()))
        return poly

    monkeypatch.setattr(Axes, "fill_between", capture)
    _npz_panel(
        tmp_path,
        "microstate_3in1",
        centers=centers,
        times_ms=np.arange(11) * 10,
        evoked=centers[[0] * 5 + [1] + [0] * 5].T,
    )
    assert spans and all(span == (45.0, 55.0) for span in spans)


@pytest.mark.parametrize(
    "selection", [{"channel": "Pz"}, {"groups": ["G", "Y"]}, {"conditions": ["A", "B"]}, {"conditions": []}]
)
def test_15_missing_series(tmp_path, selection):
    with pytest.raises(ValueError, match="ERP selection"):
        _table(tmp_path, _TABLE + "3,G,A,100,Cz,4\n", **selection)


def test_06_left_title_and_legend(tmp_path, monkeypatch):
    spec = _small_spec(tmp_path)
    spec.update(
        height_mm=100,
        conditions={
            "Go": "Correct rejection after repeated standard stimuli",
            "Odd": "Correct hit following an infrequent target stimulus",
        },
    )
    captures = _capture(monkeypatch)
    ep.plot(spec)
    fig, _ = captures[0]
    ep.renderer(fig)
    fig.canvas.draw()
    ax = fig.axes[0]
    title = next(t for t in ax.get_children() if getattr(t, "get_text", lambda: "")().startswith("Correct rejection"))
    assert title in ep.drawn_texts(fig)
    box = ax.get_legend().get_window_extent()
    assert not title.get_window_extent().overlaps(box)
    assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    assert box.y0 > ax.get_window_extent().y1


def test_07_owned_canvas_bounds():
    import matplotlib.pyplot as plt

    t = np.arange(11) / 100
    values = np.ones(11)
    with plt.rc_context(plt.rcParamsDefault):
        examples = [
            bp.plot_erp_waveform(values, times=t, unit="uV"),
            bp.plot_butterfly(np.stack([values, -values]), times=t, unit="uV", show_gfp=True),
            bp.plot_gfp(values, times=t, unit="uV"),
            bp.plot_cluster_raster(np.stack([values, -values]), times=t, channels=["Cz", "Pz"]),
        ]
        for ax in examples:
            fig = ax.figure
            fig.canvas.draw()
            bb = ax.xaxis.label.get_window_extent(fig.canvas.get_renderer())
            assert bb.y0 >= 0, (ax.get_xlabel(), bb)
            assert bb.x0 >= 0 and bb.x1 <= fig.bbox.width
        fig, ax = plt.subplots()
        bounds = ax.get_position().bounds
        bp.plot_gfp(values, times=t, unit="uV", ax=ax)
        assert ax.get_position().bounds == bounds
        plt.close(fig)


@pytest.mark.parametrize("extra", [{"baseline_mode": "logratio"}, {"baseline_ms": [0, 100]}])
def test_09_itc_baseline(extra):
    import brainplot._spec.tfr as tf

    spec = dict(data="synthetic", channels=["Cz"], conditions={"A": "A"}, measure="itc")
    tf.check_spec(spec)
    with pytest.raises(SystemExit, match="ITC.*baseline"):
        tf.check_spec(dict(spec, **extra))


def test_08_frequency_cache(tmp_path, monkeypatch):
    import test_tfr as tt
    import brainplot._spec.tfr as tf

    root = tmp_path / "synthetic"
    tt.make_synthetic_dataset(root)
    spec = dict(
        data=str(root),
        groups=["G1"],
        conditions={"burst": "Burst"},
        channels=["Cz"],
        measure="power",
        freqs=[5.0, 10.0],
        xlim_ms=[-500, 1500],
        baseline_ms=[-500, -200],
    )
    first = tf.load_and_compute(spec)[0]["G1", "burst"]
    spec["freqs"] = [5.0, 10.00004]
    warm = tf.load_and_compute(spec)[0]["G1", "burst"]
    monkeypatch.setattr(ep, "out_root", lambda _: tmp_path / "fresh")
    cold = tf.load_and_compute(spec)[0]["G1", "burst"]
    assert np.max(np.abs(first - cold)) > 1e-8
    np.testing.assert_array_equal(warm, cold)


def test_10_documented_examples(tmp_path):
    import json
    import re

    spec = (ROOT / "brain-plot/references/spec.md").read_text("utf8")
    row = next(line for line in spec.splitlines() if line.startswith("| `axes` |"))
    assert json.loads(row.split("|")[2].strip(" `")) == ep.effective_axes({})
    examples = re.findall(r"^\| `(differences|uncertainty)` \| .*?Example: `(.+?)`", spec, re.M)
    assert len(examples) == 2
    for key, example in examples:
        config = _small_spec(tmp_path / key)
        config.update(kind="topo", conditions={"A": "A", "B": "B"})
        config[key] = json.loads(example)
        ep.check_spec(config)
    rules = (ROOT / "docs/rules.md").read_text("utf8")
    for number in ("L6", "L7", "L11", "T1"):
        line = next(row for row in rules.splitlines() if row.startswith(f"| {number} |"))
        assert "v4" in line and "2026-12-12" in line


def test_11_grid_output_contract(tmp_path):
    cases = (ROOT / "brain-plot/evals/cases.md").read_text("utf8")
    row = next(line for line in cases.splitlines() if line.startswith("| 11 |"))
    path = row.split("files under `")[1].split("`")[0].replace("<data folder name>", "study")
    assert tmp_path / path == ep.out_root({"data": str(tmp_path / "study")}) / "ERP"


def test_16_hdf5_measure(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import brainplot._readers.tabular as adapters
    from matplotlib.colorbar import Colorbar
    import brainplot._spec.compose as renderer

    path = tmp_path / "synthetic-tfr.h5"
    tfr = SimpleNamespace(
        data=np.full((1, 2, 3), 0.4),
        freqs=np.array([5.0, 10.0]),
        times=np.array([-0.05, 0.0, 0.05]),
        ch_names=["Cz"],
        _data_type="Inter-trial coherence",
    )
    monkeypatch.setattr(mne.time_frequency, "read_tfrs", lambda _: [tfr])
    assert adapters.load_tfr_precomputed(path)["measure"] == "itc"
    labels = []
    original = Colorbar.set_label

    def capture(self, label, *args, **kwargs):
        labels.append(label)
        original(self, label, *args, **kwargs)

    monkeypatch.setattr(Colorbar, "set_label", capture)
    import matplotlib.pyplot as plt

    for kind, expected in [("Inter-trial coherence", "ITC"), ("Average Power Estimates", "Power")]:
        tfr._data_type = kind
        fig, ax = plt.subplots()
        renderer._draw_tfr_panel(ax, {}, path, None)
        assert labels[-1] == expected
        plt.close(fig)
    tfr._data_type = "Complex"
    with pytest.raises(ValueError, match="TFR"):
        adapters.load_tfr_precomputed(path)
    monkeypatch.setattr(mne.time_frequency, "read_tfrs", lambda _: [tfr, tfr])
    with pytest.raises(ValueError, match="one TFR"):
        adapters.load_tfr_precomputed(path)


def _epoch_file(tmp_path):
    import test_topo_uncertainty as fixture

    tmp_path.mkdir(exist_ok=True)
    info = mne.create_info(fixture.CH, 250, "eeg")
    info.set_montage(fixture.MONTAGE)
    events = np.array([[j * 751, 0, 1 + j % 2] for j in range(8)])
    samples = np.random.default_rng(42).normal(size=(8, len(fixture.CH), 301)) * 1e-6
    epochs = mne.EpochsArray(samples, info, events=events, event_id={"A": 1, "B": 2}, tmin=-0.2, verbose=False)
    path = tmp_path / "S0-epo.fif"
    epochs.save(path, verbose=False)
    return path, epochs


def test_17_custom_source_cache(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    stubbed_pyvista = "pyvista" not in sys.modules and importlib.util.find_spec("pyvista") is None
    if stubbed_pyvista:
        monkeypatch.setitem(sys.modules, "pyvista", SimpleNamespace(OFF_SCREEN=True))
        sys.modules.pop("source_plot", None)
    try:
        import brainplot._spec.source as source

        path, _ = _epoch_file(tmp_path / "data")
        spec = dict(
            data=str(path.parent),
            conditions={"A": "Alpha", "B": "Beta"},
            subjects=["S0"],
            windows=[dict(name="P", tmin_ms=100, tmax_ms=200)],
        )
        calls = []

        def apply(evoked, inverse, **kw):
            calls.append(inverse)
            return SimpleNamespace(data=np.abs(evoked.data[:4]) * 1e6 * inverse, times=evoked.times)

        monkeypatch.setattr(mne.minimum_norm, "make_inverse_operator", lambda *a, **kw: a[1]["gain"])
        monkeypatch.setattr(mne.minimum_norm, "apply_inverse", apply)
        src = [dict(vertno=[1, 2]), dict(vertno=[3, 4])]
        bem = {}
        fwd = {"gain": 1}

        def load():
            return source.load_and_compute(spec, subjects_dir=tmp_path, src=src, bem=bem, fwd=fwd)[0]

        first = load()
        calls.clear()
        fwd["gain"] = 2
        np.testing.assert_allclose(load(), 2 * first)
        assert calls == [2, 2]
        calls.clear()
        load()
        assert not calls
        src[0]["vertno"][0] = 0
        load()
        bem["id"] = 2
        load()
        assert calls == [2, 2, 2, 2]
    finally:
        if stubbed_pyvista:
            sys.modules.pop("source_plot", None)


def test_18_compare_epoch_info(tmp_path):
    import brainplot._spec.microstate as micro

    path, epochs = _epoch_file(tmp_path)
    actual, meta = micro.load_info_only(path)
    assert actual.ch_names == epochs.ch_names
    assert meta["contract"]["n_channels"] == 16
    for ch, expected in zip(actual["chs"], epochs.info["chs"]):
        np.testing.assert_allclose(ch["loc"][:3], expected["loc"][:3], atol=1e-8)


def test_19_tall_legend(tmp_path, monkeypatch):
    import test_topo_uncertainty as fixture

    data = tmp_path / "data"
    conds = {f"c{i}": f"Cond {i}" for i in range(1, 8)}
    fixture._make_dataset(data, groups=["G1"], n_subj=2, conds=conds)
    captured = _capture(monkeypatch)
    ep.plot(
        dict(
            data=str(data),
            groups=["G1"],
            conditions=conds,
            overlay="conditions",
            kind="erp",
            channels=["Pz"],
            components=[],
        )
    )
    fig = captured[-1][0]
    ax = fig.axes[0]
    for dpi in (100, 600):
        fig.set_dpi(dpi)
        fig.canvas.draw()
        legend = ax.get_legend()
        assert len(legend.get_texts()) == len(conds)
        box = legend.get_window_extent()
        assert ax.bbox.y1 < box.y0 < box.y1 < fig.bbox.y1
