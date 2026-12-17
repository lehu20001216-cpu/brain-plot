"""End-to-end verification of Brain-Plot V3 universal architecture (P0 + P1 + P2)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainplot._readers import tabular as brain_adapters  # noqa: E402
from brainplot._spec import compose as brain_plot  # noqa: E402


def _make_nifti(path: Path) -> None:
    from nilearn import datasets

    mni = datasets.load_mni152_template(resolution=2)
    shape = mni.shape
    grid = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    # Two synthetic bilateral activation blobs inside MNI brain mask
    cx, cy, cz = shape[0] // 2, shape[1] // 2, shape[2] // 2
    vol = (
        5.5 * np.exp(-((grid[0] - (cx - 12)) ** 2 + (grid[1] - (cy + 8)) ** 2 + (grid[2] - (cz + 6)) ** 2) / 36.0)
        + 5.0 * np.exp(-((grid[0] - (cx + 12)) ** 2 + (grid[1] - (cy + 8)) ** 2 + (grid[2] - (cz + 6)) ** 2) / 36.0)
        - 4.8 * np.exp(-((grid[0] - cx) ** 2 + (grid[1] - (cy - 18)) ** 2 + (grid[2] - (cz + 8)) ** 2) / 32.0)
    )
    nib.save(nib.Nifti1Image(vol.astype(np.float32), mni.affine), str(path))


def run_tests() -> None:
    rng = np.random.default_rng(2026)
    out_prev_dir = Path(__file__).resolve().parent / "out" / "behavior_showcase"
    out_prev_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)

        # 1. BIDS directory + Excel + NIfTI inspect_path
        bids_dir = td / "my_bids"
        (bids_dir / "sub-01" / "eeg").mkdir(parents=True)
        (bids_dir / "sub-02" / "func").mkdir(parents=True)
        (bids_dir / "dataset_description.json").write_text('{"Name":"Demo","BIDSVersion":"1.8.0"}', encoding="utf8")
        pd.DataFrame({"participant_id": ["sub-01", "sub-02"], "group": ["Ctrl", "Exp"]}).to_csv(
            bids_dir / "participants.tsv", sep="\t", index=False
        )
        b_info = brain_adapters.inspect_path(bids_dir)
        assert b_info["detected_kind"] == "bids_dataset"
        assert b_info["n_subjects"] == 2
        assert set(b_info["modalities"]) == {"eeg", "func"}

        # 2. Excel (.xlsx) factorial data for Facet Raincloud + stat_brackets
        xlsx_path = td / "behavior.xlsx"
        rows_b = []
        for task in ["Go", "NoGo"]:
            for grp in ["Control", "Patient"]:
                base = 420.0 + (35.0 if task == "NoGo" else 0.0) + (45.0 if grp == "Patient" else 0.0)
                for s in range(18):
                    rows_b.append(
                        {"subj": f"S{s:02d}", "task_type": task, "grp": grp, "latency": base + rng.normal(0, 22)}
                    )
        pd.DataFrame(rows_b).to_excel(xlsx_path, index=False)
        assert brain_adapters.inspect_path(xlsx_path)["detected_kind"] == "stats_table"

        # 3. Psychometric data
        psy_path = td / "psychometric.csv"
        cohs = [-0.4, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.4]
        rows_p = []
        for cond, shift, slope in [("Attend", -0.03, 0.08), ("Ignore", 0.04, 0.11)]:
            for c in cohs:
                p_right = 1.0 / (1.0 + np.exp(-(c - shift) / slope))
                for _ in range(30):
                    rows_p.append({"coherence": c, "choice": int(rng.random() < p_right), "condition": cond})
        pd.DataFrame(rows_p).to_csv(psy_path, index=False)

        # 4. ROC data
        roc_path = td / "roc.csv"
        y_true = np.array([0] * 80 + [1] * 80)
        rows_r = []
        for mod, sep in [("EEG + Pupil", 1.85), ("EEG Only", 1.15)]:
            scores = y_true * sep + rng.normal(0, 1.0, size=len(y_true))
            for yt, sc in zip(y_true, scores):
                rows_r.append({"y_true": int(yt), "score": float(sc), "model": mod})
        pd.DataFrame(rows_r).to_csv(roc_path, index=False)

        # 5. Pupil / continuous timeseries data
        ts_path = td / "pupil.csv"
        t_grid = np.linspace(-200, 1400, 81)
        rows_t = []
        for sid in range(12):
            for cond, amp in [("High Load", 0.55), ("Low Load", 0.22)]:
                resp = amp * np.exp(-0.5 * ((t_grid - 650) / 220) ** 2) + rng.normal(0, 0.07, size=len(t_grid))
                for tv, rv in zip(t_grid, resp):
                    rows_t.append(
                        {"subject_id": f"S{sid:02d}", "time_ms": float(tv), "pupil_mm": float(rv), "load": cond}
                    )
        pd.DataFrame(rows_t).to_csv(ts_path, index=False)

        # Compose Figure 1: V3 Psychology & Physiology Showcase
        spec1 = {
            "spec_version": "2.0",
            "name": "fig_v3_psych_behavior_showcase",
            "preset": "brain-paper",
            "width_mm": 180,
            "height_mm": 140,
            "title": "Brain-Plot V3: Universal Psychology, Psychophysics & Physiology",
            "claim": "Unified grammar engine handles Excel facets, psychometric curves, ROC, and pupillometry.",
            "out_dir": str(td / "out1"),
            "layout": {"rows": 2, "cols": 2},
            "datasets": {
                "beh": {"path": str(xlsx_path)},
                "psy": {"path": str(psy_path)},
                "roc": {"path": str(roc_path)},
                "pupil": {"path": str(ts_path)},
            },
            "panels": [
                {
                    "type": "grammar",
                    "dataset": "beh",
                    "geom": "raincloud",
                    "mapping": {"grp": "group", "latency": "rt_ms"},
                    "x": "group",
                    "y": "rt_ms",
                    "facet_col": "task_type",
                    "ylabel": "Reaction Time (ms)",
                    "xlabel": "Group",
                    "stat_brackets": [{"x0": "Control", "x1": "Patient", "text": "***"}],
                    "row": 0,
                    "col": 0,
                },
                {
                    "type": "psychometric",
                    "dataset": "psy",
                    "x": "coherence",
                    "y": "choice",
                    "hue": "condition",
                    "xlabel": "Motion Coherence",
                    "ylabel": "P(Rightward)",
                    "title": "Psychometric Fit (PSE)",
                    "row": 0,
                    "col": 1,
                },
                {
                    "type": "roc",
                    "dataset": "roc",
                    "x": "score",
                    "y": "y_true",
                    "hue": "model",
                    "xlabel": "False Positive Rate",
                    "ylabel": "True Positive Rate",
                    "title": "Decoding ROC",
                    "row": 1,
                    "col": 0,
                },
                {
                    "type": "timeseries",
                    "dataset": "pupil",
                    "x": "time_ms",
                    "y": "pupil_mm",
                    "hue": "load",
                    "subject_col": "subject_id",
                    "xlabel": "Time from cue (ms)",
                    "ylabel": "Pupil Δ (mm)",
                    "title": "Pupil Dilation + Zoom",
                    "shaded_windows": [{"x0": 400, "x1": 900, "color": "#CBD5E1", "alpha": 0.25}],
                    "ref_lines": [{"axis": "x", "value": 0, "ls": "--", "color": "#171b21"}],
                    "inset_zoom": {"xlim": [500, 820], "ylim": [0.15, 0.65], "bounds": [0.04, 0.54, 0.38, 0.38]},
                    "row": 1,
                    "col": 1,
                },
            ],
        }
        assert brain_plot.validate_contract(spec1, base_dir=td) == []
        rec1 = brain_plot.compose_figure(spec1, base_dir=td)
        shutil.copyfile(rec1["outputs"]["png"], out_prev_dir / "fig_v3_psych_behavior_showcase.png")
        assert rec1["qa"]["fail_count"] == 0, rec1["qa"]

        # 6. NIfTI volume + Connectome + Non-RT Covariate ERPimage
        nii_path = td / "stat_z.nii.gz"
        _make_nifti(nii_path)
        assert brain_adapters.inspect_path(nii_path)["detected_kind"] == "nifti_volume"

        conn_path = td / "conn.csv"
        rois = ["PFC_L", "PFC_R", "ACC", "Insula_L", "Insula_R", "Parietal_L"]
        coords = [[-40, 32, 24], [40, 32, 24], [0, 24, 34], [-34, 16, 4], [34, 16, 4], [-38, -52, 42]]
        mat_c = np.array(
            [
                [0.0, 0.65, 0.52, 0.30, 0.15, 0.45],
                [0.65, 0.0, 0.48, 0.12, 0.35, 0.20],
                [0.52, 0.48, 0.0, 0.58, 0.54, 0.32],
                [0.30, 0.12, 0.58, 0.0, 0.62, 0.18],
                [0.15, 0.35, 0.54, 0.62, 0.0, 0.22],
                [0.45, 0.20, 0.32, 0.18, 0.22, 0.0],
            ]
        )
        pd.DataFrame(mat_c, index=rois, columns=rois).to_csv(conn_path)

        # Synthetic Epochs sorted by confidence (non-RT covariate with negative/zero values)
        epo_path = td / "conf_epo.fif"
        times = np.linspace(-0.2, 0.8, 101)
        info = mne.create_info(ch_names=["Cz", "Pz"], sfreq=100.0, ch_types="eeg")
        confs = np.linspace(-1.0, 1.0, 40)
        dat_e = np.zeros((40, 2, len(times)))
        for i, cf in enumerate(confs):
            amp = 10e-6 * (1.0 + 0.6 * cf)
            dat_e[i, 0] = amp * np.exp(-0.5 * ((times - 0.38) / 0.06) ** 2) + rng.normal(0, 1.5e-6, len(times))
            dat_e[i, 1] = dat_e[i, 0] * 0.9
        ev = np.column_stack([np.arange(40) * 200, np.zeros(40, int), np.ones(40, int)])
        ep = mne.EpochsArray(dat_e, info, events=ev, tmin=-0.2, verbose="error")
        ep.metadata = pd.DataFrame({"confidence": confs, "subject_id": ["S01"] * 40})
        ep.save(epo_path, overwrite=True, verbose="error")

        spec2 = {
            "spec_version": "2.0",
            "name": "fig_v3_neuroimaging_showcase",
            "preset": "brain-paper",
            "width_mm": 180,
            "height_mm": 135,
            "title": "Brain-Plot V3: fMRI Slices, Glass Brain, Connectome & Covariate ERPimage",
            "claim": "Multimodal neuroimaging and non-RT covariate ERPimage compose cleanly.",
            "time_locked_to": "stimulus onset",
            "out_dir": str(td / "out2"),
            "layout": {"rows": 2, "cols": 2},
            "datasets": {
                "nii": {"path": str(nii_path)},
                "conn": {"path": str(conn_path)},
                "epo": {"path": str(epo_path)},
            },
            "panels": [
                {
                    "type": "brain_slice",
                    "dataset": "nii",
                    "threshold": 2.0,
                    "display_mode": "ortho",
                    "title": "fMRI Z-Map (Ortho Slices)",
                    "row": 0,
                    "col": 0,
                },
                {
                    "type": "brain_glass",
                    "dataset": "nii",
                    "threshold": 2.0,
                    "display_mode": "lyrz",
                    "title": "Glass Brain Projection",
                    "row": 0,
                    "col": 1,
                },
                {
                    "type": "brain_connectome",
                    "dataset": "conn",
                    "node_coords": coords,
                    "edge_threshold": "60%",
                    "title": "Functional Connectome",
                    "row": 1,
                    "col": 0,
                },
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Cz"],
                    "sort_col": "confidence",
                    "allow_nonpositive_sort": True,
                    "show_rt_curve": False,
                    "bottom_erp": True,
                    "smooth_sigma": 2.0,
                    "ylabel": "Trials (conf.)",
                    "title": "Covariate-Sorted ERPimage (Confidence)",
                    "row": 1,
                    "col": 1,
                },
            ],
        }
        assert brain_plot.validate_contract(spec2, base_dir=td) == []
        rec2 = brain_plot.compose_figure(spec2, base_dir=td)
        shutil.copyfile(rec2["outputs"]["png"], out_prev_dir / "fig_v3_neuroimaging_showcase.png")
        assert rec2["qa"]["fail_count"] == 0, rec2["qa"]

        print(
            "V3 universal tests: BIDS, Excel facets, psychometric, ROC, pupil+zoom, NIfTI, connectome, covariate ERPimage OK"
        )


if __name__ == "__main__":
    run_tests()
