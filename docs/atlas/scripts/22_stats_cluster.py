"""22 — Cluster-permutation t-map raster (bp.stats.plot, kind='cluster')."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()
    tvals = d["cluster_tvals"].astype(float)
    pvals = d["cluster_pvals"].astype(float)
    chs = list(d["cluster_chs"].tolist())
    raw_t = d["erp_times"].astype(float)
    times = np.linspace(float(raw_t[0]), float(raw_t[-1]), raw_t.size)

    disp = bp.stats.plot(
        tvals,
        kind="cluster",
        times=times,
        channels=chs,
        sig_mask=pvals < 0.05,
        title="EEGBCI 12-Channel Motor Imagery Cluster t-Map (p < 0.05)",
    )
    disp.fig.set_size_inches(*cd.double_col_figsize(78.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
