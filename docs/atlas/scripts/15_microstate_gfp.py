"""15 — Microstate GFP with backfitted state segmentation (bp.microstate.plot, kind='gfp')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    ms = cd.load_microstate_data()

    disp = bp.microstate.plot(
        ms["ms_ec"],
        kind="gfp",
        times=ms["ms_times"],
        unit="V",
        templates=ms["templates"],
        sfreq=ms["sfreq"],
        title="EEGBCI Eyes-Closed GFP with Backfitted Microstates",
    )
    disp.ax.legend(loc="upper right", frameon=False, ncol=4)
    disp.fig.set_size_inches(*cd.single_col_figsize(72.0))
    disp.fig.set_layout_engine("constrained")
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
