"""21 — Temporal generalization matrix (bp.decoding.plot, kind='generalization')."""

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
        d["decoding_gen"].astype(float),
        kind="generalization",
        chance=0.5,
        metric="ROC-AUC",
        title="EEGBCI Temporal Generalization Matrix (N=4)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(76.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
