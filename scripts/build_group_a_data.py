"""Build precomputed example datasets for Group A (microstate templates, TANOVA, and ICA).

All outputs are derived solely from the bundled ERP CORE N170 recordings via ``brainplot.datasets``.
Run from the repository root::

    python scripts/build_group_a_data.py
"""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np

import brainplot as bp

mne.set_log_level("ERROR")

OUT_DIR = Path(__file__).resolve().parents[1] / "brainplot" / "_data"
N_PERM = 2000


def cluster(evoked: mne.Evoked, k: int, tmin: float = 0.0, tmax: float = 0.6) -> np.ndarray:
    """Fit ``k`` polarity-sensitive microstate templates by spatial-correlation k-means."""
    x = evoked.copy().crop(tmin, tmax).data.T
    x = x - x.mean(axis=1, keepdims=True)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    best, templates = -1.0, None
    for seed in range(20):
        centers = unit[np.random.default_rng(seed).choice(len(unit), k, replace=False)]
        for _ in range(50):
            state = (unit @ centers.T).argmax(axis=1)
            sums = np.array([x[state == s].sum(axis=0) if (state == s).any() else centers[s] for s in range(k)])
            centers = sums / np.linalg.norm(sums, axis=1, keepdims=True)
        fit = float((unit @ centers.T).max(axis=1) @ np.linalg.norm(x, axis=1))
        if fit > best:
            best, templates = fit, centers
    assert templates is not None
    assigned = (unit @ templates.T).argmax(axis=1).tolist()
    first = [assigned.index(s) for s in range(k)]
    return templates[np.argsort(first)].astype(np.float32)


def gmd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Global map dissimilarity between two ``(n_ch, n_times)`` arrays."""
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    a_std = np.maximum(a.std(axis=0, keepdims=True), 1e-30)
    b_std = np.maximum(b.std(axis=0, keepdims=True), 1e-30)
    return np.sqrt(((a / a_std - b / b_std) ** 2).mean(axis=0))


def tanova_perm(
    a_subj: np.ndarray, b_subj: np.ndarray, n_perm: int = N_PERM, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Paired within-subject permutation TANOVA across subjects.

    Returns ``(observed_gmd, p_values)`` where ``p_values`` is the upper-tail permutation p-value
    (``(1 + count(perm >= obs)) / (1 + n_perm)``).
    """
    n_subj = a_subj.shape[0]
    obs = gmd(a_subj.mean(axis=0), b_subj.mean(axis=0))
    rng = np.random.default_rng(seed)
    exceed = np.zeros_like(obs, dtype=np.int64)
    # Sum over all subjects is invariant under swaps; we only track signed difference.
    sum_all = a_subj.sum(axis=0) + b_subj.sum(axis=0)
    diff = a_subj - b_subj  # (n_subj, n_ch, n_times)
    for _ in range(n_perm):
        signs = rng.choice((-1.0, 1.0), size=(n_subj, 1, 1))
        d_perm = np.tensordot(signs[:, 0, 0], diff, axes=(0, 0))
        m_a = 0.5 * (sum_all + d_perm) / n_subj
        m_b = 0.5 * (sum_all - d_perm) / n_subj
        exceed += gmd(m_a, m_b) >= obs
    p_vals = (1.0 + exceed) / (1.0 + n_perm)
    return obs.astype(np.float32), p_vals.astype(np.float32)


def build_microstates() -> Path:
    table = bp.datasets.n170()
    by_cond = {name: list(own.evoked) for name, own in table.groupby("condition", sort=False)}
    avg = bp.datasets.n170_average()
    speeds = bp.datasets.n170_speeds()
    trials, _ = bp.datasets.n170_trials()

    face_arr = np.stack([ev.data for ev in by_cond["Face"]], axis=0)
    car_arr = np.stack([ev.data for ev in by_cond["Car"]], axis=0)
    sface_arr = np.stack([ev.data for ev in by_cond["Scrambled face"]], axis=0)
    scar_arr = np.stack([ev.data for ev in by_cond["Scrambled car"]], axis=0)

    fc_gmd, fc_p = tanova_perm(face_arr, car_arr, n_perm=N_PERM, seed=0)
    sc_gmd, sc_p = tanova_perm(sface_arr, scar_arr, n_perm=N_PERM, seed=1)

    trial_counts = np.array([10, 30, 73], dtype=np.int32)
    trial_templates = np.stack([cluster(trials[: int(n)].average(), 4) for n in trial_counts], axis=0)
    speed_templates = np.stack([cluster(ev, 4) for ev in speeds.values()], axis=0)

    out = OUT_DIR / "n170_microstates.npz"
    np.savez_compressed(
        out,
        face_k3=cluster(avg["Face"], 3),
        face_k4=cluster(avg["Face"], 4),
        face_k5=cluster(avg["Face"], 5),
        face_k6=cluster(avg["Face"], 6),
        car_k4=cluster(avg["Car"], 4),
        speed_names=np.array(list(speeds.keys())),
        speed_k4=speed_templates,
        trial_counts=trial_counts,
        trial_k4=trial_templates,
        tanova_times=avg["Face"].times.astype(np.float64),
        tanova_fc_gmd=fc_gmd,
        tanova_fc_p=fc_p,
        tanova_sc_gmd=sc_gmd,
        tanova_sc_p=sc_p,
        tanova_n_perm=np.array(N_PERM, dtype=np.int32),
        tanova_n_subjects=np.array(face_arr.shape[0], dtype=np.int32),
    )
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    print(f"  TANOVA Face vs Car: p<0.05 samples = {(fc_p < 0.05).sum()}/{len(fc_p)}, min p = {fc_p.min():.4f}")
    print(f"  TANOVA Scrambled:   p<0.05 samples = {(sc_p < 0.05).sum()}/{len(sc_p)}, min p = {sc_p.min():.4f}")
    return out


def build_ica() -> Path:
    trials, _ = bp.datasets.n170_trials()
    ica = mne.preprocessing.ICA(n_components=12, random_state=42, max_iter=300, method="fastica")
    ica.fit(trials)
    out = OUT_DIR / "n170_ica-ica.fif"
    ica.save(out, overwrite=True, verbose="ERROR")
    print(f"Wrote {out} ({out.stat().st_size:,} bytes)")
    return out


if __name__ == "__main__":
    build_microstates()
    build_ica()
