"""01 — ERP multi-condition waveform with SEM shading (bp.erp.plot, kind='waveform')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()
    times = d["erp_times"].astype(float)
    cz_idx = list(d["ch_names"].tolist()).index("Cz")
    # Convert real Volts -> microvolts across N=4 EEGBCI subjects
    conds = {
        "Left MI": d["ev_left"][:, cz_idx, :] * 1e6,
        "Right MI": d["ev_right"][:, cz_idx, :] * 1e6,
        "Rest": d["ev_rest"][:, cz_idx, :] * 1e6,
    }

    disp = bp.erp.plot(
        conds,
        kind="waveform",
        times=times,
        unit="uV",
        title="EEGBCI Motor Imagery ERP at Cz (N=4)",
    )
    disp.add_window(0.25, 0.45, label="P3 / MI")
    disp.fig.set_size_inches(*cd.single_col_figsize(66.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
