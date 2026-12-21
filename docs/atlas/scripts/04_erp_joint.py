"""04 — ERP joint butterfly + GFP + peak topomap callouts (bp.erp.joint)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    ev_left = cd.load_evoked_conditions()["Left MI"]

    disp = bp.erp.joint(
        ev_left,
        times=[0.12, 0.28, 0.45],
        show_gfp=True,
        title="EEGBCI 64-Ch Left MI Joint Butterfly + Peak Topomaps",
        figsize=cd.double_col_figsize(92.0),
    )
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
