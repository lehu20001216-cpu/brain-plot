"""48 — Dark-slide PPT presentation figure (bp.ppt.ppt_context, dark_slide=True)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    psd = cd.load_psd_data()
    occ_idx = [psd["ch_names"].index(ch) for ch in ("O1", "Oz", "O2")]
    ec = psd["psd_ec"][:, occ_idx, :].mean(axis=1)
    eo = psd["psd_eo"][:, occ_idx, :].mean(axis=1)
    means = np.vstack([ec.mean(axis=0), eo.mean(axis=0)])
    sems = np.vstack(
        [
            ec.std(axis=0, ddof=1) / np.sqrt(ec.shape[0]),
            eo.std(axis=0, ddof=1) / np.sqrt(eo.shape[0]),
        ]
    )

    with bp.ppt.ppt_context(
        size="16:9", dark_slide=True, transparent=False
    ) as layout:
        # Ensure savefig exports the dark navy canvas instead of white
        plt.rcParams["savefig.facecolor"] = "#0F172A"
        fig, ax = plt.subplots(figsize=layout.figsize, facecolor="#0F172A")
        ax.set_facecolor("#0F172A")
        bp.tfr.plot(
            psd["freqs"],
            means,
            sem=sems,
            labels=["Eyes Closed", "Eyes Open"],
            kind="psd",
            bands=True,
            fmax=30.0,
            ax=ax,
            title="Occipital Alpha Berger Effect — Dark Slide",
        )
        ax.legend(loc="lower left", frameon=False)
        bp.ppt.declutter_axes(ax, layout)
        bp.ppt.apply_ppt_figure(fig, layout)
        fig.patch.set_facecolor("#0F172A")
        fig.patch.set_alpha(1.0)
        try:
            bp.ppt.save_ppt_figure(
                fig, out, transparent=False, dpi=cd.DPI_PPT, validate_qa=True
            )
        finally:
            plt.close(fig)
    return out


if __name__ == "__main__":
    main()
