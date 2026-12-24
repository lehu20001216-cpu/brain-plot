"""47 — Light/transparent PPT presentation figure (bp.ppt.ppt_context)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()
    times = d["erp_times"].astype(float)
    cz_idx = list(d["ch_names"].tolist()).index("Cz")
    conds = {
        "Left MI": d["ev_left"][:, cz_idx, :] * 1e6,
        "Right MI": d["ev_right"][:, cz_idx, :] * 1e6,
    }

    with bp.ppt.ppt_context(size="16:9", transparent=False) as layout:
        fig, ax = plt.subplots(figsize=layout.figsize)
        bp.erp.plot(
            conds,
            kind="waveform",
            times=times,
            unit="uV",
            ax=ax,
            title="Motor Imagery ERP — Light Slide",
        )
        bp.ppt.declutter_axes(ax, layout)
        bp.ppt.apply_ppt_figure(fig, layout)
        try:
            bp.ppt.save_ppt_figure(
                fig, out, transparent=False, dpi=cd.DPI_PPT, validate_qa=True
            )
        finally:
            plt.close(fig)
    return out


if __name__ == "__main__":
    main()
