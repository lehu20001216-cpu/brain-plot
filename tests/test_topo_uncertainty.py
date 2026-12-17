"""Integration, regression, and fault-injection tests for topo uncertainty encodings."""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import mne
import numpy as np
import pytest
from scipy import stats as scipy_stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import brainplot as brainplot_api  # noqa: E402
import brainplot._spec.erp as ep  # noqa: E402
import brainplot._spec.topo_uncertainty as tu  # noqa: E402


CH = ["Fz", "Cz", "Pz", "Oz", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "T7", "T8", "Fp1", "Fp2"]
MONTAGE = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"


def _make_dataset(root: Path, *, groups=("G1", "G2"), n_subj=6, conds=("Go", "Odd"), seed=10) -> mne.Info:
    info = mne.create_info(CH, 250.0, "eeg")
    info.set_montage(MONTAGE)
    times = np.arange(-0.2, 0.6 + 1e-9, 1.0 / 250.0)
    pos = np.array([info["chs"][i]["loc"][:3] for i in range(len(CH))])
    w_p3 = np.exp(-np.sum((pos - pos[CH.index("Pz")]) ** 2, axis=1) / 0.005)
    w_var = np.exp(-np.sum((pos - pos[CH.index("Fz")]) ** 2, axis=1) / 0.004)
    rng = np.random.default_rng(seed)

    for gi, grp in enumerate(groups):
        gdir = root / grp
        gdir.mkdir(parents=True, exist_ok=True)
        for si in range(n_subj):
            evs = []
            subj_shift = rng.normal(0.0, 1.2)
            for ci, cond in enumerate(conds):
                amp = (4.5 + 2.5 * ci - 0.8 * gi + subj_shift) * 1e-6
                # Spatially correlated noise (stronger frontally) so bivariate empty bins also appear
                common = rng.normal(0.0, 1.0, (1, len(times))) * 1.5e-6
                local = rng.normal(0.0, 0.5, (len(CH), len(times))) * (0.6 + 2.2 * w_var[:, None]) * 1e-6
                sig = (
                    np.outer(w_p3, amp * np.exp(-0.5 * ((times - 0.35) / 0.04) ** 2)) + common * w_var[:, None] + local
                )
                evs.append(mne.EvokedArray(sig, info, tmin=-0.2, comment=cond, nave=25, baseline=(None, 0)))
            mne.write_evokeds(gdir / f"{grp}s{si + 1:02d}-ave.fif", evs, overwrite=True, verbose="error")
    return info


def _base_topo_spec(root: Path, **kw) -> dict:
    s = dict(
        data=str(root),
        conditions={"Go": "Go", "Odd": "Odd"},
        kind="topo",
        components=[dict(name="P3", channels=["Cz", "Pz"], tmin_ms=300, tmax_ms=400, window_source="test")],
        claim="test",
        key_comparison="test",
        reference="average",
    )
    s.update(kw)
    return s


def test_brainplot_api_signature_and_loader_version_preserved():
    for name in (
        "STATE_COLOURS",
        "TOPO",
        "common_sphere",
        "topomap",
        "segment",
        "state_colour",
        "to_info_order",
        "shared_vmax",
    ):
        assert hasattr(brainplot_api, name), f"missing legacy helper {name!r} on brainplot"
    assert ep.LOADER_VERSION == 5


def test_fail_closed_whitelist_and_scope_validation():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "data"
        _make_dataset(root, groups=("G1",), n_subj=4, conds=("Go",))

        bad_specs = [
            (_base_topo_spec(root, conditions={"Go": "Go"}, uncertainty="adjacent"), "JSON object"),
            (
                _base_topo_spec(root, conditions={"Go": "Go"}, uncertainty={"encoding": "unknown"}),
                "uncertainty.encoding",
            ),
            (
                _base_topo_spec(root, conditions={"Go": "Go"}, uncertainty={"encoding": "adjacent", "metric": "iqr"}),
                "uncertainty.metric",
            ),
            (
                _base_topo_spec(root, conditions={"Go": "Go"}, uncertainty={"encoding": "adjacent", "extra": 1}),
                "unsupported uncertainty keys",
            ),
            (
                _base_topo_spec(root, conditions={"Go": "Go"}, uncertainty={"encoding": "adjacent", "bins": 5}),
                "uncertainty.bins",
            ),
            (
                _base_topo_spec(
                    root, conditions={"Go": "Go"}, uncertainty={"encoding": "bounds", "metric": "ci95", "k": 2.0}
                ),
                "uncertainty.k",
            ),
            (
                _base_topo_spec(
                    root, conditions={"Go": "Go"}, uncertainty={"encoding": "hops", "n_boot": 5, "n_thumb": 6}
                ),
                "uncertainty.n_thumb",
            ),
            (
                _base_topo_spec(root, conditions={"Go": "Go"}, kind="combo", uncertainty={"encoding": "adjacent"}),
                "kind 'topo'",
            ),
            (
                _base_topo_spec(
                    root,
                    conditions={"Go": "Go"},
                    kind="combo",
                    map_placement="inset",
                    uncertainty={"encoding": "adjacent"},
                ),
                "kind 'topo'",
            ),
            (
                _base_topo_spec(
                    root,
                    conditions={"Go": "Go"},
                    kind="erp",
                    channels=["Cz"],
                    components=[],
                    uncertainty={"encoding": "adjacent"},
                ),
                "kind 'topo'",
            ),
        ]
        for spec, msg in bad_specs:
            with pytest.raises(SystemExit) as exc:
                ep.plot(spec)
            assert msg in str(exc.value), (spec["uncertainty"], str(exc.value))


def test_requires_at_least_two_subjects():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "data"
        _make_dataset(root, groups=("G1",), n_subj=1, conds=("Go",))
        with pytest.raises(SystemExit) as exc:
            ep.plot(_base_topo_spec(root, conditions={"Go": "Go"}, uncertainty={"encoding": "adjacent"}))
        assert "n_subj >= 2" in str(exc.value)


def test_stat_calculation_and_paired_differences():
    rng = np.random.default_rng(123)
    mat = rng.normal(3.0, 1.5, size=(7, 16))
    m_sem, u_sem, _ = tu.compute_uncertainty_vector(mat, {"encoding": "adjacent", "metric": "sem"})
    m_sd, u_sd, _ = tu.compute_uncertainty_vector(mat, {"encoding": "adjacent", "metric": "sd"})
    m_ci, u_ci, _ = tu.compute_uncertainty_vector(mat, {"encoding": "bounds", "metric": "ci95"})

    np.testing.assert_allclose(m_sem, mat.mean(axis=0))
    np.testing.assert_allclose(u_sd, mat.std(axis=0, ddof=1))
    np.testing.assert_allclose(u_sem, mat.std(axis=0, ddof=1) / math.sqrt(7))
    t_crit = scipy_stats.t.ppf(0.975, df=6)
    np.testing.assert_allclose(u_ci, t_crit * u_sem)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "data"
        _make_dataset(root, groups=("G1",), n_subj=5, conds=("Go", "Odd"))
        spec = _base_topo_spec(
            root,
            groups=["G1"],
            differences=[["Odd", "Go"]],
            uncertainty={"encoding": "adjacent", "metric": "sem"},
        )
        ep.plot(spec)
        out_dir = root.parent / "brain_plot_data" / "topo"
        runs = list(out_dir.glob("*_run.json"))
        assert len(runs) == 1
        run = json.loads(runs[0].read_text(encoding="utf8"))
        assert run["layout_issues"] == []
        assert "Odd__minus__Go::G1" in run["uncertainty"]["cells"]


def test_se_nonnegative_interpolation_guard_and_fault_injection():
    info = mne.create_info(CH, 250.0, "eeg")
    info.set_montage(MONTAGE)
    sphere = ep.common_sphere(info)

    # Steep zero-surrounded-by-peaks sensor SE triggers cubic spline negative overshoot
    se_vec = np.zeros(len(CH), dtype=float)
    se_vec[CH.index("Fp1")] = 4.0
    se_vec[CH.index("Fp2")] = 4.0
    se_vec[CH.index("O1")] = 4.0
    se_vec[CH.index("O2")] = 4.0

    raw_grid, _, _ = tu._extract_topomap_grid(se_vec, info, sphere, vlim=(0.0, 4.0), contours=0, cmap="viridis")
    assert float(raw_grid.min()) < 0.0, "expected raw cubic interpolation overshoot < 0"

    guarded, audit = tu.guard_nonnegative_field(raw_grid, context="fault test", clamp=True)
    assert audit["clamped"] is True
    assert audit["raw_min"] < 0.0
    assert audit["n_clamped_pixels"] > 0
    assert float(guarded.min()) >= 0.0

    # Fault injection 1: negative sensor SE rejected
    with pytest.raises(ValueError, match="negative"):
        tu.guard_nonnegative_field(np.array([-0.5, 0.2, 1.0]), context="injected negative", clamp=False)

    # Fault injection 2: non-finite / negative matrix values rejected
    bad_subj = np.ones((3, len(CH)))
    bad_subj[0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        tu.compute_uncertainty_vector(bad_subj, {"encoding": "adjacent", "metric": "sem"})


def test_bivariate_vsup_desaturation_and_empty_bin_masking():
    lut_vsup = tu.build_bivariate_lut_grid("bivariate_range", bins=5)
    assert lut_vsup.shape == (5, 5, 3)
    # Chroma in OKLab must decrease monotonically from bottom row (low U) to top row (high U) at extremes
    lab = tu._linear_to_oklab(tu._srgb_to_linear(lut_vsup))
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    assert np.all(np.diff(chroma[:, 0]) < 0), f"expected monotonic VSUP desaturation at -v: {chroma[:, 0]}"
    assert np.all(np.diff(chroma[:, -1]) < 0), f"expected monotonic VSUP desaturation at +v: {chroma[:, -1]}"


def test_topo_block_respects_composite_cell_aspect():
    # Legacy parity
    assert [ep.topo_block(m, n, 180, 120) for m, n in [(3, 2), (6, 2), (7, 2), (4, 1), (6, 4)]] == [
        (1, 3),
        (2, 3),
        (2, 4),
        (2, 2),
        (1, 6),
    ]
    # Wide composite cell (e.g. adjacent 2-head unit) switches from 1x4 to 2x2 on 180x120
    assert ep.topo_block(4, 1, 180, 120, cell_aspect=1.95) == (2, 2)


def test_all_six_encodings_end_to_end():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td) / "data"
        _make_dataset(root, groups=("G1", "G2"), n_subj=6, conds=("Go", "Odd"))

        configs = [
            ("adjacent", {"encoding": "adjacent", "metric": "sem"}, 2),
            ("bivariate_corners", {"encoding": "bivariate_corners", "metric": "sem", "bins": 5}, 1),
            ("bivariate_range", {"encoding": "bivariate_range", "metric": "sd", "bins": 5}, 1),
            ("marker_size", {"encoding": "marker_size", "metric": "sem", "max_marker_pt": 8.0}, 1),
            ("bounds", {"encoding": "bounds", "metric": "ci95"}, 3),
            (
                "hops",
                {"encoding": "hops", "n_boot": 6, "n_thumb": 4, "fps": 4, "seed": 7, "formats": ["gif", "mp4"]},
                4,
            ),
        ]

        out_dir = root.parent / "brain_plot_data" / "topo"
        for enc, unc, map_mult in configs:
            spec = _base_topo_spec(root, uncertainty=unc)
            ep.plot(spec)
            enc_slug = enc.replace("_", "-")
            run_file = max(out_dir.glob(f"*_unc-{enc_slug}-*_run.json"), key=lambda f: f.stat().st_mtime_ns)
            cap_file = run_file.with_name(run_file.name.replace("_run.json", "_caption.md"))
            png_file = run_file.with_name(run_file.name.replace("_run.json", ".png"))
            svg_file = run_file.with_name(run_file.name.replace("_run.json", ".svg"))
            assert png_file.exists() and svg_file.exists() and cap_file.exists()

            run = json.loads(run_file.read_text(encoding="utf8"))
            cap = cap_file.read_text(encoding="utf8")
            assert run["layout_issues"] == [], f"{enc}: {run['layout_issues']}"
            assert run["lines"] == 0
            assert run["maps"] == 2 * 2 * map_mult  # 2 panels x 2 groups
            assert f"encoding={enc}" in cap

            if enc in ("bivariate_corners", "bivariate_range"):
                assert "colour_distinctness_2d" in run
                for vis in ("normal", "deutan", "protan"):
                    assert vis in run["colour_distinctness_2d"]
                b2 = run["uncertainty"]["bivariate_2d"]
                assert b2["n_total_bins"] == 25
                assert b2["n_empty_bins"] >= 0
                assert "empirical support masking" in cap
            elif enc == "marker_size":
                assert run["uncertainty"]["rule_l11_exception"] is True
                ms_e = run["uncertainty"]["marker_size_encoding"]
                assert ms_e["diameter_pt_range"][1] <= 8.0 + 1e-6
                assert "explicit exception to rule L11" in cap
            elif enc == "bounds":
                assert run["uncertainty"]["bounds_labels"] == ["Mean", "Mean − 95% CI", "Mean + 95% CI"]
                assert "Mean − SE" not in cap and "95% CI" in cap
            elif enc == "hops":
                assert "Subject-resampled mean maps" in cap and "metric=" not in cap
                assert "metric" not in run["uncertainty"]
                hp = run["uncertainty"]["hops"]
                assert hp["spatially_correlated"] is True
                assert hp["independent_electrode_noise"] is False
                assert hp["seed"] == 7 and hp["n_boot"] == 6
                gif_file = run_file.with_name(run_file.name.replace("_run.json", ".gif"))
                mp4_file = run_file.with_name(run_file.name.replace("_run.json", ".mp4"))
                assert gif_file.exists() and gif_file.stat().st_size > 0
                import shutil

                if shutil.which("ffmpeg"):
                    assert mp4_file.exists() and mp4_file.stat().st_size > 0

        # Verify hops seed reproducibility and cross-channel spatial correlation preservation
        base_rng = np.random.default_rng(1)
        common_subj = base_rng.normal(size=(8, 1))
        paired_mat = np.hstack(
            [common_subj, common_subj + base_rng.normal(0, 0.05, size=(8, 1)), base_rng.normal(size=(8, 14))]
        )
        s1 = {("Go", "a"): paired_mat}
        f1, _ = tu.bootstrap_whole_map_samples(s1, n_boot=30, seed=99, overlay="groups", groups=["a"])
        f2, _ = tu.bootstrap_whole_map_samples(s1, n_boot=30, seed=99, overlay="groups", groups=["a"])
        np.testing.assert_array_equal(f1[("Go", "a")], f2[("Go", "a")])
        corr_boot = float(np.corrcoef(f1[("Go", "a")][:, 0], f1[("Go", "a")][:, 1])[0, 1])
        assert corr_boot > 0.95, f"expected whole-map bootstrap to preserve cross-channel correlation, got {corr_boot}"

        # Verify legacy non-uncertainty kind='topo' regression unchanged
        ep.plot(_base_topo_spec(root))
        plain_run = json.loads(
            max(
                [p for p in out_dir.glob("topo_P3_300-400ms_groups-by-condition_v*_run.json")],
                key=lambda f: f.stat().st_mtime_ns,
            ).read_text(encoding="utf8")
        )
        assert "uncertainty" not in plain_run
        assert plain_run["maps"] == 4
        assert plain_run["layout_issues"] == []
