"""30 — Source-space individual ROI traces (bp.source.plot, kind='traces')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()

    disp = bp.source.plot(
        d["source_roi_tc"].astype(float),
        kind="traces",
        times=d["erp_times"].astype(float),
        labels=list(d["source_roi_names"].tolist()),
        title="EEGBCI 6-ROI Source-Space Time-Course Traces",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(68.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
