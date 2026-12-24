"""46 — SubFigure grid with independent colorbars (bp.mosaic.subfig_grid)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    tfr_power, _ = cd.load_tfr_objects()
    d = cd.load_eegbci_raw_dict()

    fig, sfs = bp.mosaic.subfig_grid(1, 2, figsize=cd.double_col_figsize(76.0))
    bp.tfr.plot(
        tfr_power,
        kind="power",
        picks="C4",
        unit="dB",
        subfig=sfs[0, 0],
        title="A. Left MI ERSP (C4)",
    )
    bp.decoding.plot(
        d["decoding_times"].astype(float),
        d["decoding_scores"].astype(float),
        kind="timecourse",
        chance=0.5,
        metric="ROC-AUC",
        subfig=sfs[0, 1],
        title="B. Left vs Right MI Decoding",
    )
    disp = bp.Display(fig, list(fig.axes), kind="mosaic")
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
