"""
Score against a setting
=======================

Global explained variance (GEV) of spatial k-means clustering on the grand
average Face ERP (0-600 ms) for K = 2 to 7.
"""

import numpy as np

import brainplot as bp

ev = bp.datasets.n170_average()["Face"].copy().crop(0.0, 0.6)
x = ev.data.T
x = x - x.mean(axis=1, keepdims=True)
norm = np.linalg.norm(x, axis=1)
unit = x / norm[:, None]
gfp2 = (x**2).sum(axis=1)


def gev_for_k(k: int, seed: int) -> float:
    centers = unit[
        np.random.default_rng(seed).choice(len(unit), k, replace=False)
    ]
    for _ in range(30):
        state = (unit @ centers.T).argmax(axis=1)
        sums = np.array(
            [
                x[state == s].sum(axis=0) if (state == s).any() else centers[s]
                for s in range(k)
            ]
        )
        centers = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    corr2 = (unit @ centers.T).max(axis=1) ** 2
    return float((gfp2 * corr2).sum() / gfp2.sum())


ks = np.arange(2, 8)
gev = np.array([[gev_for_k(int(k), seed) for k in ks] for seed in range(6)])

bp.stats.sweep(
    gev, x=ks, ci="sd", mark=4, xlabel="K", ylabel="Explained variance"
)
