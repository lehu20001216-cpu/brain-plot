"""13 — Joint TFR + scalp topomap callouts (bp.tfr.joint)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    tfr_power, _ = cd.load_tfr_objects()

    disp = bp.tfr.joint(
        tfr_power,
        timefreqs=[(0.5, 10.0), (1.2, 18.0)],
        title="EEGBCI Left MI Joint TFR + Mu/Beta Topomaps",
        figsize=cd.double_col_figsize(92.0),
    )
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
