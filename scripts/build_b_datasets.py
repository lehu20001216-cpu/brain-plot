"""Compute real ERP CORE decoding and source-estimate datasets for Group B docs pages.

Round 2 updates:
- N170 window corrected to 110-150 ms (Kappenman et al. 2021, Table 2).
- Decoding significance computed via 200 within-subject label-swap permutations
  using the maximum mean AUC across time points (family-wise error control).
- Volumetric source estimate uses a 7 mm grid and reports the peak MNI coordinate.
- Cortical ``aparc`` ROI label indices (``fusiform-rh`` and four distinct ROIs)
  are stored so ``source.traces`` does not depend on local FreeSurfer files.
"""

from __future__ import annotations

from pathlib import Path

from joblib import Parallel, delayed
import mne
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import brainplot as bp

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "brainplot" / "_data"

N170_TMIN = 0.11
N170_TMAX = 0.15
N_PERMUTATIONS = 200


def _fold_mean_auc(x: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Mean ROC AUC across precomputed subject-grouped folds for every time point."""
    n_t = x.shape[2]
    out = np.zeros(n_t, dtype=np.float64)
    for ti in range(n_t):
        xt = x[:, :, ti]
        fold_aucs = 0.0
        for tr, te in splits:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", max_iter=200))
            clf.fit(xt[tr], y[tr])
            prob = clf.predict_proba(xt[te])[:, 1]
            fold_aucs += roc_auc_score(y[te], prob)
        out[ti] = fold_aucs / len(splits)
    return out


def _perm_max_auc(
    x: np.ndarray,
    y_pair: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> float:
    """One within-subject label-swap permutation: return max mean AUC over all time points."""
    rng = np.random.default_rng(seed)
    # x is stacked as (n_subj, 2, n_ch, n_t) flattened to (2*n_subj, n_ch, n_t)
    # Swap each subject's two labels independently with probability 0.5.
    n_subj = y_pair.shape[0]
    flips = rng.integers(0, 2, size=n_subj)
    y_perm = np.where(flips[:, None] == 1, y_pair[:, ::-1], y_pair).ravel()
    return float(_fold_mean_auc(x, y_perm, splits).max())


def _run_contrast_decoding(table, cond_a: str, cond_b: str, idx_t: np.ndarray, seed_base: int):
    # Ensure exact subject-paired ordering: row 2*s is cond_a, row 2*s+1 is cond_b.
    subjects = sorted(table.subject.unique())
    by_key = {(r.subject, r.condition): r.evoked for r in table.itertuples(index=False)}
    x_list, y_pair, g_list = [], [], []
    for s_i, subj in enumerate(subjects):
        x_list.append(by_key[(subj, cond_a)].data[:, idx_t] * 1e6)
        x_list.append(by_key[(subj, cond_b)].data[:, idx_t] * 1e6)
        y_pair.append([1, 0])
        g_list.extend([s_i, s_i])
    x = np.stack(x_list, axis=0)
    y_pair_arr = np.asarray(y_pair, dtype=int)
    y = y_pair_arr.ravel()
    groups = np.asarray(g_list, dtype=int)

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(x, y, groups))

    # Per-fold observed scores
    n_t = len(idx_t)
    scores = np.zeros((len(splits), n_t), dtype=np.float32)
    for fold, (tr, te) in enumerate(splits):
        for ti in range(n_t):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", max_iter=200))
            clf.fit(x[tr, :, ti], y[tr])
            prob = clf.predict_proba(x[te, :, ti])[:, 1]
            scores[fold, ti] = roc_auc_score(y[te], prob)

    obs_mean = scores.mean(axis=0).astype(np.float64)

    # Max-statistic within-subject label-swap permutations (6 workers max)
    null_max = np.asarray(
        Parallel(n_jobs=6)(delayed(_perm_max_auc)(x, y_pair_arr, splits, seed_base + p) for p in range(N_PERMUTATIONS)),
        dtype=np.float32,
    )
    p_corr = np.array([(np.sum(null_max >= v) + 1.0) / (N_PERMUTATIONS + 1.0) for v in obs_mean], dtype=np.float32)
    sig_mask = (p_corr < 0.05).astype(bool)
    return scores, obs_mean, null_max, p_corr, sig_mask, x, y, splits


def build_decoding() -> Path:
    mne.set_log_level("ERROR")
    table = bp.datasets.n170()
    ev_ref = table.evoked.iloc[0]
    times_full = ev_ref.times

    keep_t = (times_full >= -0.20) & (times_full <= 0.60)
    idx_t = np.flatnonzero(keep_t)[::4]
    times = times_full[idx_t].astype(np.float32)

    fc_scores, fc_mean, fc_null, fc_p, fc_sig, x_fc, y_fc, splits_fc = _run_contrast_decoding(
        table, "Face", "Car", idx_t, seed_base=1000
    )
    sc_scores, sc_mean, sc_null, sc_p, sc_sig, *_ = _run_contrast_decoding(
        table, "Scrambled face", "Scrambled car", idx_t, seed_base=2000
    )

    # Temporal generalization matrix (Face vs Car, 5-fold GroupKFold mean)
    gen = np.zeros((len(times), len(times)), dtype=np.float64)
    for tr, te in splits_fc:
        for t_tr in range(len(times)):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", max_iter=200))
            clf.fit(x_fc[tr, :, t_tr], y_fc[tr])
            for t_te in range(len(times)):
                prob = clf.predict_proba(x_fc[te, :, t_te])[:, 1]
                gen[t_tr, t_te] += roc_auc_score(y_fc[te], prob)
    gen = (gen / len(splits_fc)).astype(np.float32)

    # 4-class confusion matrix on mean amplitude in the N170 window (110-150 ms)
    labels = np.array(["Face", "Car", "Scrambled face", "Scrambled car"])
    win = (times_full >= N170_TMIN) & (times_full <= N170_TMAX)
    x4 = np.stack([ev.data[:, win].mean(axis=1) for ev in table.evoked], axis=0) * 1e6
    y4 = np.array([int(np.flatnonzero(labels == c)[0]) for c in table.condition], dtype=int)
    g4 = table.subject.to_numpy()
    preds = np.zeros_like(y4)
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(x4, y4, g4):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500))
        clf.fit(x4[tr], y4[tr])
        preds[te] = clf.predict(x4[te])
    cm = confusion_matrix(y4, preds, labels=[0, 1, 2, 3], normalize="true").astype(np.float32)

    out = OUT_DIR / "erpcore_decoding.npz"
    np.savez_compressed(
        out,
        times=times,
        face_car_auc=fc_scores,
        face_car_null_max=fc_null,
        face_car_p=fc_p,
        face_car_sig=fc_sig,
        scrambled_auc=sc_scores,
        scrambled_null_max=sc_null,
        scrambled_p=sc_p,
        scrambled_sig=sc_sig,
        generalization=gen,
        confusion=cm,
        confusion_labels=labels,
        n_subjects=np.array(table.subject.nunique(), dtype=np.int32),
        n_folds=np.array(5, dtype=np.int32),
        n_permutations=np.array(N_PERMUTATIONS, dtype=np.int32),
    )
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
    print(f"  times={len(times)} [{times[0]:.3f}, {times[-1]:.3f}] s")
    print(
        f"  Face vs Car: max mean AUC={fc_mean.max():.3f} at {times[fc_mean.argmax()] * 1000:.0f} ms, "
        f"95% null={np.quantile(fc_null, 0.95):.3f}, sig_t={fc_sig.sum()}"
    )
    print(
        f"  Scrambled:   max mean AUC={sc_mean.max():.3f} at {times[sc_mean.argmax()] * 1000:.0f} ms, "
        f"95% null={np.quantile(sc_null, 0.95):.3f}, sig_t={sc_sig.sum()}"
    )
    print(f"  gen range=[{gen.min():.3f}, {gen.max():.3f}]")
    print(f"  confusion diag (110-150 ms)={np.diag(cm).round(3)}")
    return out


def _make_noise_cov(table) -> mne.Covariance:
    """Empirical sensor covariance estimated from pre-stimulus baseline samples (-200 to 0 ms)."""
    base_chunks = [ev.data[:, ev.times < 0.0] for ev in table.evoked]
    mat = np.concatenate(base_chunks, axis=1)
    cov_data = np.cov(mat)
    reg = 0.05 * np.trace(cov_data) / cov_data.shape[0]
    cov_data = cov_data + reg * np.eye(cov_data.shape[0])
    info = table.evoked.iloc[0].info
    return mne.Covariance(cov_data, info["ch_names"], [], [], nfree=mat.shape[1])


def build_source() -> Path:
    import nibabel as nib

    mne.set_log_level("ERROR")
    table = bp.datasets.n170()
    evokeds = bp.datasets.n170_average()
    diff = mne.combine_evoked([evokeds["Face"], evokeds["Car"]], weights=[1.0, -1.0])
    diff.set_eeg_reference("average", projection=True, verbose="ERROR")
    diff.apply_proj()

    diff_c = diff.copy().crop(-0.10, 0.50)
    idx_t = np.arange(0, len(diff_c.times), 5)
    sfreq_new = diff_c.info["sfreq"] / 5.0
    info_sub = diff_c.info.copy()
    with info_sub._unlock():
        info_sub["sfreq"] = sfreq_new
    diff_sub = mne.EvokedArray(diff_c.data[:, idx_t], info_sub, tmin=float(diff_c.times[idx_t[0]]), verbose="ERROR")
    diff_sub.set_eeg_reference("average", projection=True, verbose="ERROR")
    diff_sub.apply_proj()

    subjects_dir = mne.datasets.fetch_fsaverage(verbose="ERROR").parent
    fs_bem_dir = subjects_dir / "fsaverage" / "bem"
    trans = str(fs_bem_dir / "fsaverage-trans.fif")
    bem = str(fs_bem_dir / "fsaverage-5120-5120-5120-bem-sol.fif")

    noise_cov = _make_noise_cov(table)

    # 1) Surface source estimate on oct5 (~1026 vertices/hemi)
    src_surf = mne.setup_source_space(
        "fsaverage", spacing="oct5", add_dist=False, subjects_dir=str(subjects_dir), verbose="ERROR"
    )
    fwd_surf = mne.make_forward_solution(
        diff_sub.info, trans=trans, src=src_surf, bem=bem, eeg=True, meg=False, mindist=5.0, n_jobs=1, verbose="ERROR"
    )
    inv_surf = mne.minimum_norm.make_inverse_operator(diff_sub.info, fwd_surf, noise_cov, verbose="ERROR")
    stc = mne.minimum_norm.apply_inverse(diff_sub, inv_surf, lambda2=1.0 / 9.0, method="dSPM", verbose="ERROR")

    # Extract fsaverage aparc ROI vertex indices for source.traces
    labels_aparc = {
        lab.name: lab
        for lab in mne.read_labels_from_annot(
            "fsaverage", parc="aparc", subjects_dir=str(subjects_dir), verbose="ERROR"
        )
    }
    n_lh = len(stc.vertices[0])
    rh_verts = stc.vertices[1]
    fus_lab = labels_aparc["fusiform-rh"]
    fus_mask = np.isin(rh_verts, fus_lab.vertices)
    fus_idx = (n_lh + np.flatnonzero(fus_mask)).astype(np.int32)

    roi_names = ["fusiform-rh", "lateraloccipital-rh", "superiorparietal-rh", "rostralmiddlefrontal-rh"]
    win_s = (stc.times >= N170_TMIN) & (stc.times <= N170_TMAX)
    roi_idx_list = []
    for rname in roi_names:
        lab = labels_aparc[rname]
        local_idx = n_lh + np.flatnonzero(np.isin(rh_verts, lab.vertices))
        peak_local = int(local_idx[np.argmax(stc.data[local_idx][:, win_s].mean(axis=1))])
        roi_idx_list.append(peak_local)
    roi_trace_indices = np.asarray(roi_idx_list, dtype=np.int32)

    # 2) Volume source estimate on a 7 mm grid in the N170 window (110-150 ms)
    src_vol = mne.setup_volume_source_space(
        "fsaverage", pos=7.0, bem=bem, subjects_dir=str(subjects_dir), verbose="ERROR"
    )
    fwd_vol = mne.make_forward_solution(
        diff_sub.info, trans=trans, src=src_vol, bem=bem, eeg=True, meg=False, mindist=5.0, n_jobs=1, verbose="ERROR"
    )
    inv_vol = mne.minimum_norm.make_inverse_operator(diff_sub.info, fwd_vol, noise_cov, verbose="ERROR")
    stc_vol = mne.minimum_norm.apply_inverse(diff_sub, inv_vol, lambda2=1.0 / 9.0, method="dSPM", verbose="ERROR")

    win_v = (stc_vol.times >= N170_TMIN) & (stc_vol.times <= N170_TMAX)
    stc_vol_win = mne.VolSourceEstimate(
        stc_vol.data[:, win_v].mean(axis=1, keepdims=True),
        stc_vol.vertices,
        tmin=N170_TMIN,
        tstep=N170_TMAX - N170_TMIN,
        subject="fsaverage",
    )
    img = stc_vol_win.as_volume(src_vol, dest="mni", mri_resolution=False, format="nifti1")
    vol_data = np.asarray(img.get_fdata()[..., 0], dtype=np.float32)
    vol_affine = np.asarray(img.affine, dtype=np.float32)

    peak_ijk = np.unravel_index(int(np.argmax(vol_data)), vol_data.shape)
    peak_mni = nib.affines.apply_affine(vol_affine, peak_ijk).astype(np.float32)

    out = OUT_DIR / "erpcore_source.npz"
    np.savez_compressed(
        out,
        data=stc.data.astype(np.float32),
        lh_vertices=stc.vertices[0].astype(np.int32),
        rh_vertices=stc.vertices[1].astype(np.int32),
        tmin=np.array(stc.tmin, dtype=np.float64),
        tstep=np.array(stc.tstep, dtype=np.float64),
        vol_data=vol_data,
        vol_affine=vol_affine,
        vol_peak_mni=peak_mni,
        fusiform_rh_idx=fus_idx,
        fusiform_rh_name=np.array("fusiform-rh"),
        roi_trace_indices=roi_trace_indices,
        roi_trace_names=np.array(roi_names),
    )
    print(f"Wrote {out} ({out.stat().st_size / 1024:.1f} KB)")
    print(f"  stc shape={stc.data.shape}, fusiform-rh vertices={len(fus_idx)}")
    print(f"  times=[{stc.times[0]:.3f}, {stc.times[-1]:.3f}] s (step {stc.tstep * 1000:.1f} ms)")
    print(f"  stc max={stc.data.max():.2f} at {stc.times[stc.data.max(0).argmax()] * 1000:.0f} ms")
    print(f"  vol_data shape={vol_data.shape}, nonzero={(vol_data != 0).sum()}, max={vol_data.max():.2f}")
    print(f"  vol peak MNI (mm): [{peak_mni[0]:.1f}, {peak_mni[1]:.1f}, {peak_mni[2]:.1f}]")
    print(f"  ROI peak vertices: {list(zip(roi_names, roi_trace_indices.tolist()))}")
    return out


if __name__ == "__main__":
    p1 = build_decoding()
    p2 = build_source()
    total_mb = (p1.stat().st_size + p2.stat().st_size) / (1024 * 1024)
    print(f"Total new data: {total_mb:.2f} MB (limit 3.00 MB)")
