"""23 — Cluster-permutation scalp topomap series (bp.stats.cluster_topomap)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()
    chs = tuple(d["cluster_chs"].tolist())
    info = cd.make_eegbci_info(chs)
    tvals = d["cluster_tvals"].astype(float)
    pvals = d["cluster_pvals"].astype(float)
    times = d["erp_times"].astype(float)

    disp = bp.stats.cluster_topomap(
        tvals,
        info=info,
        times=times,
        sig_mask=pvals < 0.05,
        windows=[(0.10, 0.25), (0.25, 0.40), (0.40, 0.55)],
        title="EEGBCI Cluster-Permutation Scalp Topomaps (p < 0.05)",
        figsize=cd.double_col_figsize(66.0),
    )
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
