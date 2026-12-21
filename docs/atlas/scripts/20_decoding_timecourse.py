"""20 — Time-resolved MVPA decoding timecourse (bp.decoding.plot, kind='timecourse')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()

    disp = bp.decoding.plot(
        d["decoding_times"].astype(float),
        d["decoding_scores"].astype(float),
        kind="timecourse",
        chance=0.5,
        metric="ROC-AUC",
        title="EEGBCI Left vs Right MI Decoding Timecourse (N=4)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(74.0))
    disp.fig.set_layout_engine("constrained")
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
