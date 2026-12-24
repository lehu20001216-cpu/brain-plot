"""12 — Power Spectral Density with frequency-band shading (bp.tfr.plot, kind='psd')."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    psd = cd.load_psd_data()
    occ_idx = [psd["ch_names"].index(ch) for ch in ("O1", "Oz", "O2")]
    # Mean across occipital channels per subject -> (4, 125)
    ec = psd["psd_ec"][:, occ_idx, :].mean(axis=1)
    eo = psd["psd_eo"][:, occ_idx, :].mean(axis=1)
    means = np.vstack([ec.mean(axis=0), eo.mean(axis=0)])
    sems = np.vstack(
        [
            ec.std(axis=0, ddof=1) / np.sqrt(ec.shape[0]),
            eo.std(axis=0, ddof=1) / np.sqrt(eo.shape[0]),
        ]
    )

    disp = bp.tfr.plot(
        psd["freqs"],
        means,
        sem=sems,
        labels=["Eyes Closed", "Eyes Open"],
        kind="psd",
        bands=True,
        fmax=30.0,
        title="EEGBCI Occipital PSD: Eyes Closed vs Open (N=4)",
    )
    disp.ax.legend(loc="lower left", frameon=False)
    disp.fig.set_size_inches(*cd.single_col_figsize(72.0))
    disp.fig.set_layout_engine("constrained")
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
