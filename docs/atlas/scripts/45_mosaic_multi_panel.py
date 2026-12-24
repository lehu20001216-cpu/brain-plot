"""45 — Multi-panel publication figure via bp.mosaic (ERP + Topomap + PSD)."""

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
    psd = cd.load_psd_data()
    times = d["erp_times"].astype(float)
    cz_idx = list(d["ch_names"].tolist()).index("Cz")
    conds = {
        "Left MI": d["ev_left"][:, cz_idx, :] * 1e6,
        "Right MI": d["ev_right"][:, cz_idx, :] * 1e6,
    }
    occ_idx = [psd["ch_names"].index(ch) for ch in ("O1", "Oz", "O2")]
    ec = psd["psd_ec"][:, occ_idx, :].mean(axis=1)
    eo = psd["psd_eo"][:, occ_idx, :].mean(axis=1)
    psd_means = np.vstack([ec.mean(axis=0), eo.mean(axis=0)])
    psd_sems = np.vstack(
        [
            ec.std(axis=0, ddof=1) / np.sqrt(ec.shape[0]),
            eo.std(axis=0, ddof=1) / np.sqrt(eo.shape[0]),
        ]
    )

    m = bp.mosaic.mosaic(
        [["erp", "topo"], ["psd", "psd"]],
        figsize=cd.double_col_figsize(118.0),
        subfigure_keys={"topo"},
        width_ratios=[1.45, 1.0],
        height_ratios=[1.0, 0.95],
    )
    bp.erp.plot(
        conds,
        kind="waveform",
        times=times,
        unit="uV",
        ax=m["erp"],
        title="Motor Imagery ERP (Cz)",
    )
    bp.topo.plot(
        d["topo_diff_mean_uv"].astype(float),
        psd["info"],
        kind="single",
        unit="uV",
        subfig=m["topo"],
        title="Left − Right MI (uV)",
    )
    bp.tfr.plot(
        psd["freqs"],
        psd_means,
        sem=psd_sems,
        labels=["Eyes Closed", "Eyes Open"],
        kind="psd",
        bands=True,
        fmax=30.0,
        ax=m["psd"],
        title="Occipital PSD (Berger Effect)",
    )
    m["psd"].legend(loc="lower left", frameon=False)
    m.label_panels()
    disp = m.to_display()
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
