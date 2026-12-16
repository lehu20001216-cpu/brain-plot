"""Build a compact, CI-safe offline fixture from the real PhysioNet EEGBCI dataset.

Dataset provenance
------------------
* **Name**: EEG Motor Movement/Imagery Dataset (PhysioNet EEGBCI v1.0.0)
* **Authors**: Schalk, G., McFarland, D. J., Hinterberger, T., Birbaumer, N., & Wolpaw, J. R. (2004).
  *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System.* IEEE Trans. Biomed. Eng., 51(6), 1034-1043.
* **Source**: https://physionet.org/content/eegmmidb/1.0.0/ (via ``mne.datasets.eegbci``)
* **License**: Open Data Commons Attribution License v1.0 (ODC-By 1.0)

Usage
-----
Run this script once (requires network access to PhysioNet) to regenerate
``examples/data/eegbci_real_fixture.npz``::

    python examples/build_real_eeg_fixture.py

The resulting ``.npz`` file stores only plain numeric/Unicode arrays and is
always loaded with ``np.load(..., allow_pickle=False)`` for CI safety.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import mne
import numpy as np
from mne.datasets import eegbci
from scipy import stats as scipy_stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "examples" / "data" / "eegbci_real_fixture.npz"
SUBJECTS = [1, 2, 3, 4]


def _load_clean_raw(subject: int, runs: list[int], cache_dir: str) -> mne.io.BaseRaw:
    paths = eegbci.load_data(subjects=subject, runs=runs, path=cache_dir, update_path=False, verbose="error")
    raws = [mne.io.read_raw_edf(p, preload=True, verbose="error") for p in paths]
    raw = mne.concatenate_raws(raws, verbose="error")
    eegbci.standardize(raw)
    montage = mne.channels.make_standard_montage("standard_1005")
    raw.set_montage(montage, on_missing="ignore", verbose="error")
    raw.set_eeg_reference("average", projection=False, verbose="error")
    return raw


def _fit_microstates_kmeans(data_ch_t: np.ndarray, k: int = 4, seed: int = 42) -> np.ndarray:
    """Fit polarity-invariant k-means microstate templates on GFP peaks of real EEG."""
    rng = np.random.default_rng(seed)
    gfp = np.std(data_ch_t, axis=0)
    # Local GFP maxima above median GFP
    peaks = np.where((gfp[1:-1] > gfp[:-2]) & (gfp[1:-1] > gfp[2:]) & (gfp[1:-1] > np.median(gfp)))[0] + 1
    if peaks.size < k * 4:
        peaks = np.arange(0, data_ch_t.shape[1], max(1, data_ch_t.shape[1] // 200))
    vecs = data_ch_t[:, peaks].T  # (n_peaks, n_ch)
    vecs = vecs - vecs.mean(axis=1, keepdims=True)
    vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)

    centers = vecs[rng.choice(len(vecs), size=k, replace=False)].copy()
    for _ in range(30):
        sim = np.abs(vecs @ centers.T)
        labels = sim.argmax(axis=1)
        new_centers = np.zeros_like(centers)
        for ci in range(k):
            mask = labels == ci
            if not np.any(mask):
                new_centers[ci] = centers[ci]
                continue
            sub = vecs[mask]
            # Polarity-invariant principal direction via SVD
            _, _, vt = np.linalg.svd(sub, full_matrices=False)
            v = vt[0]
            # Deterministic sign: positive at posterior/occipital channels
            if v[-1] < 0:
                v = -v
            new_centers[ci] = v / max(np.linalg.norm(v), 1e-12)
        if np.allclose(np.abs((centers * new_centers).sum(axis=1)), 1.0, atol=1e-5):
            centers = new_centers
            break
        centers = new_centers
    return centers


def build_fixture(out_path: Path = OUT_PATH) -> Path:
    """Download real PhysioNet EEGBCI recordings and save a compact offline .npz fixture."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="eegbci-download-") as cache_dir:
        # 1. Resting-state Eyes Open (R01) vs Eyes Closed (R02) across 4 real subjects
        psd_eo_list, psd_ec_list = [], []
        alpha_eo_ch, alpha_ec_ch = [], []
        subj_alpha_eo_db, subj_alpha_ec_db = [], []
        ms_ec_seg = None
        ms_eo_seg = None
        ms_templates = None
        ch_names = None
        sfreq = 160.0
        psd_freqs = None

        for si, subj in enumerate(SUBJECTS):
            raw_eo = _load_clean_raw(subj, [1], cache_dir)
            raw_ec = _load_clean_raw(subj, [2], cache_dir)
            raw_eo.filter(1.0, 40.0, verbose="error")
            raw_ec.filter(1.0, 40.0, verbose="error")
            if ch_names is None:
                ch_names = list(raw_eo.ch_names)
                sfreq = float(raw_eo.info["sfreq"])

            sp_eo = raw_eo.compute_psd(method="welch", fmin=1.0, fmax=40.0, n_fft=512, verbose="error")
            sp_ec = raw_ec.compute_psd(method="welch", fmin=1.0, fmax=40.0, n_fft=512, verbose="error")
            psd_freqs = sp_eo.freqs.astype(np.float32)
            d_eo = sp_eo.get_data()  # (n_ch, n_freqs)
            d_ec = sp_ec.get_data()
            psd_eo_list.append(d_eo)
            psd_ec_list.append(d_ec)

            alpha_mask = (psd_freqs >= 8.0) & (psd_freqs <= 12.5)
            alpha_eo_ch.append(d_eo[:, alpha_mask].mean(axis=1))
            alpha_ec_ch.append(d_ec[:, alpha_mask].mean(axis=1))

            occ_idx = [ch_names.index(c) for c in ("O1", "Oz", "O2", "POz", "Pz") if c in ch_names]
            subj_alpha_eo_db.append(float(10.0 * np.log10(np.maximum(d_eo[occ_idx][:, alpha_mask].mean(), 1e-20))))
            subj_alpha_ec_db.append(float(10.0 * np.log10(np.maximum(d_ec[occ_idx][:, alpha_mask].mean(), 1e-20))))

            if si == 0:
                # Extract clean 0.8s resting EEG segments (129 samples at 160 Hz) for real microstates
                raw_ec_ms = raw_ec.copy().filter(2.0, 20.0, verbose="error")
                raw_eo_ms = raw_eo.copy().filter(2.0, 20.0, verbose="error")
                all_ec = raw_ec_ms.get_data()  # (64, T)
                all_eo = raw_eo_ms.get_data()
                ms_templates = _fit_microstates_kmeans(all_ec[:, 160 * 5 : 160 * 35], k=4, seed=42)
                ms_ec_seg = all_ec[:, 160 * 10 : 160 * 10 + 129]  # 0..800 ms
                ms_eo_seg = all_eo[:, 160 * 10 : 160 * 10 + 129]

        # 2. Motor Imagery runs (R04, R08, R12: Left vs Right Fist Imagery) across 4 real subjects
        ev_rest_list, ev_left_list, ev_right_list = [], [], []
        tfr_left_list, tfr_right_list = [], []
        itc_left_list = []
        single_trials_pz = None
        erp_times = None
        tfr_times = None
        tfr_freqs = np.arange(4.0, 34.0, 1.5)
        subj_mi_erd_c3, subj_mi_erd_c4 = [], []
        decoding_scores_subj = []
        decoding_gen_subj = []
        decoding_times = None
        conn_roi_names = ["Fz", "F3", "F4", "Cz", "C3", "C4", "Pz", "Oz"]
        conn_mats = []

        for si, subj in enumerate(SUBJECTS):
            raw_mi = _load_clean_raw(subj, [4, 8, 12], cache_dir)
            raw_mi.filter(1.0, 40.0, verbose="error")
            events, event_id = mne.events_from_annotations(raw_mi, verbose="error")

            # ERP epochs (-0.2 to +0.8 s, baseline -0.2..0 s)
            epochs_erp = mne.Epochs(
                raw_mi,
                events,
                event_id=event_id,
                tmin=-0.2,
                tmax=0.8,
                baseline=(-0.2, 0.0),
                preload=True,
                verbose="error",
            )
            erp_times = epochs_erp.times.astype(np.float32)
            ev_rest_list.append(epochs_erp["T0"].average().data)
            ev_left_list.append(epochs_erp["T1"].average().data)
            ev_right_list.append(epochs_erp["T2"].average().data)

            if si == 0:
                # Single-trial epochs at Pz/CPz for ERP image (Left + Right imagery trials)
                ep_task = epochs_erp[["T1", "T2"]].copy().pick(["Pz", "CPz", "Cz"])
                single_trials_pz = ep_task.get_data().mean(axis=1).astype(np.float32)  # (n_trials, n_times)

            # TFR epochs (-0.4 to +2.0 s) over sensorimotor channels
            epochs_tfr = mne.Epochs(
                raw_mi,
                events,
                event_id=event_id,
                tmin=-0.4,
                tmax=2.0,
                baseline=None,
                preload=True,
                verbose="error",
            )
            tfr_picks = [ch_names.index(c) for c in ("C3", "Cz", "C4", "CP3", "CP4") if c in ch_names]
            n_cycles = np.maximum(2.0, tfr_freqs / 3.0)
            pow_l, itc_l = epochs_tfr["T1"].compute_tfr(
                method="morlet",
                freqs=tfr_freqs,
                n_cycles=n_cycles,
                picks=tfr_picks,
                return_itc=True,
                average=True,
                decim=2,
                verbose="error",
            )
            pow_r = epochs_tfr["T2"].compute_tfr(
                method="morlet",
                freqs=tfr_freqs,
                n_cycles=n_cycles,
                picks=tfr_picks,
                return_itc=False,
                average=True,
                decim=2,
                verbose="error",
            )
            pow_l.apply_baseline((-0.4, -0.05), mode="logratio", verbose="error")
            pow_r.apply_baseline((-0.4, -0.05), mode="logratio", verbose="error")
            # Convert log10-ratio to dB (10 * log10)
            tfr_left_list.append(10.0 * pow_l.data)
            tfr_right_list.append(10.0 * pow_r.data)
            itc_left_list.append(itc_l.data)
            tfr_times = pow_l.times.astype(np.float32)

            # Subject mu-band (8-13 Hz) ERD at C3 and C4 during 0.5..1.5 s
            mu_f = (tfr_freqs >= 8.0) & (tfr_freqs <= 13.0)
            mu_t = (tfr_times >= 0.5) & (tfr_times <= 1.5)
            c3_local = 0  # C3 is first in tfr_picks
            c4_local = 2  # C4 is third in tfr_picks
            subj_mi_erd_c3.append(float((10.0 * pow_r.data[c3_local])[np.ix_(mu_f, mu_t)].mean()))
            subj_mi_erd_c4.append(float((10.0 * pow_l.data[c4_local])[np.ix_(mu_f, mu_t)].mean()))

            # Time-resolved decoding & temporal generalization (Motor Imagery T1+T2 vs Rest T0)
            ep_dec = epochs_erp.copy().resample(40.0, verbose="error")
            decoding_times = ep_dec.times.astype(np.float32)
            X_rest = ep_dec["T0"].get_data()
            X_task = ep_dec[["T1", "T2"]].get_data()
            n_min = min(len(X_rest), len(X_task))
            X = np.concatenate([X_rest[:n_min], X_task[:n_min]], axis=0)
            y = np.array([0] * n_min + [1] * n_min)
            n_t = X.shape[2]
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42 + subj)
            gen_mat = np.zeros((n_t, n_t), dtype=float)
            for tr_idx, te_idx in cv.split(X, y):
                X_tr, y_tr = X[tr_idx], y[tr_idx]
                X_te, y_te = X[te_idx], y[te_idx]
                for ti in range(n_t):
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=300))
                    clf.fit(X_tr[:, :, ti], y_tr)
                    for tj in range(n_t):
                        gen_mat[ti, tj] += clf.score(X_te[:, :, tj], y_te)
            gen_mat /= 5.0
            decoding_gen_subj.append(gen_mat)
            decoding_scores_subj.append(np.diag(gen_mat))

            # Alpha-band functional connectivity across 8 canonical ROI electrodes
            raw_alpha = raw_mi.copy().pick(conn_roi_names).filter(8.0, 13.0, verbose="error")
            env = np.abs(raw_alpha.apply_hilbert(envelope=True, verbose="error").get_data())
            corr = np.corrcoef(env)
            np.fill_diagonal(corr, 1.0)
            conn_mats.append(corr)

        # Aggregate across subjects
        ev_rest_arr = np.asarray(ev_rest_list, dtype=np.float32)  # (4, 64, n_erp_t)
        ev_left_arr = np.asarray(ev_left_list, dtype=np.float32)
        ev_right_arr = np.asarray(ev_right_list, dtype=np.float32)

        # Channel x time paired t-statistics (Motor Imagery vs Rest) on 12 canonical channels
        cluster_chs = ["Fz", "F3", "F4", "FCz", "Cz", "C3", "C4", "CPz", "Pz", "P3", "P4", "Oz"]
        cluster_idx = [ch_names.index(c) for c in cluster_chs]
        ev_task_arr = 0.5 * (ev_left_arr + ev_right_arr)
        t_res = scipy_stats.ttest_rel(ev_task_arr[:, cluster_idx, :], ev_rest_arr[:, cluster_idx, :], axis=0)
        cluster_tvals = np.nan_to_num(t_res.statistic, nan=0.0).astype(np.float32)
        cluster_pvals = np.nan_to_num(t_res.pvalue, nan=1.0).astype(np.float32)

        # Uncertainty topomap: mean & SE across subjects of (Imagery - Rest) in 300-450 ms window
        win = (erp_times >= 0.30) & (erp_times <= 0.45)
        diff_win = (ev_task_arr[:, :, win] - ev_rest_arr[:, :, win]).mean(axis=2) * 1e6  # (4, 64) uV
        topo_diff_mean_uv = diff_win.mean(axis=0).astype(np.float32)
        topo_diff_se_uv = (diff_win.std(axis=0, ddof=1) / np.sqrt(diff_win.shape[0])).astype(np.float32)

        # Real sensor-to-cortical-ROI projection (6 bilateral/midline cortical ROIs)
        roi_groups = {
            "Frontal-L": ["F3", "F5", "FC3"],
            "Frontal-R": ["F4", "F6", "FC4"],
            "Motor-L": ["C3", "C1", "CP3"],
            "Motor-R": ["C4", "C2", "CP4"],
            "Parietal": ["Pz", "P1", "P2"],
            "Occipital": ["Oz", "O1", "O2"],
        }
        grand_task = ev_task_arr.mean(axis=0) * 1e6  # (64, n_erp_t) uV
        source_roi_names = list(roi_groups.keys())
        source_roi_tc = np.asarray(
            [grand_task[[ch_names.index(c) for c in chs if c in ch_names]].mean(axis=0) for chs in roi_groups.values()],
            dtype=np.float32,
        )

        np.savez_compressed(
            out_path,
            # Provenance
            dataset_name=np.array("PhysioNet EEG Motor Movement/Imagery (EEGBCI v1.0.0)"),
            dataset_license=np.array("ODC-By 1.0"),
            subjects=np.asarray(SUBJECTS, dtype=np.int32),
            sfreq=np.float32(sfreq),
            ch_names=np.asarray(ch_names, dtype="<U8"),
            # Resting PSD & Alpha topomap
            psd_freqs=psd_freqs,
            psd_eo=np.asarray(psd_eo_list, dtype=np.float32),
            psd_ec=np.asarray(psd_ec_list, dtype=np.float32),
            alpha_diff_topo=(np.mean(alpha_ec_ch, axis=0) - np.mean(alpha_eo_ch, axis=0)).astype(np.float32),
            # Resting microstates
            ms_times=np.arange(129, dtype=np.float32) / np.float32(sfreq),
            ms_ec=ms_ec_seg.astype(np.float32),
            ms_eo=ms_eo_seg.astype(np.float32),
            ms_templates=ms_templates.astype(np.float32),
            # Motor Imagery ERPs & single-trial ERP image
            erp_times=erp_times,
            ev_rest=ev_rest_arr,
            ev_left=ev_left_arr,
            ev_right=ev_right_arr,
            single_trials_pz=single_trials_pz,
            # Motor Imagery TFR & ITC
            tfr_ch_names=np.asarray(["C3", "Cz", "C4", "CP3", "CP4"], dtype="<U8"),
            tfr_freqs=tfr_freqs.astype(np.float32),
            tfr_times=tfr_times,
            tfr_left_db=np.asarray(tfr_left_list, dtype=np.float32),
            tfr_right_db=np.asarray(tfr_right_list, dtype=np.float32),
            itc_left=np.asarray(itc_left_list, dtype=np.float32),
            # MVPA decoding
            decoding_times=decoding_times,
            decoding_scores=np.asarray(decoding_scores_subj, dtype=np.float32),
            decoding_gen=np.asarray(decoding_gen_subj, dtype=np.float32),
            # Cluster stats & uncertainty topomap
            cluster_chs=np.asarray(cluster_chs, dtype="<U8"),
            cluster_tvals=cluster_tvals,
            cluster_pvals=cluster_pvals,
            topo_diff_mean_uv=topo_diff_mean_uv,
            topo_diff_se_uv=topo_diff_se_uv,
            # Connectivity & cortical ROI time-courses
            conn_roi_names=np.asarray(conn_roi_names, dtype="<U8"),
            conn_matrix=np.mean(conn_mats, axis=0).astype(np.float32),
            source_roi_names=np.asarray(source_roi_names, dtype="<U16"),
            source_roi_tc=source_roi_tc,
            # Subject-level real EEG summary metrics
            subj_alpha_eo_db=np.asarray(subj_alpha_eo_db, dtype=np.float32),
            subj_alpha_ec_db=np.asarray(subj_alpha_ec_db, dtype=np.float32),
            subj_mi_erd_c3=np.asarray(subj_mi_erd_c3, dtype=np.float32),
            subj_mi_erd_c4=np.asarray(subj_mi_erd_c4, dtype=np.float32),
        )
    return out_path


if __name__ == "__main__":
    p = build_fixture()
    print(f"Wrote real EEGBCI fixture: {p} ({p.stat().st_size / 1024:.1f} KB)")
