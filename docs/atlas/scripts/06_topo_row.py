"""06 — Time-series scalp topomap row (bp.topo.plot, kind='row')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    ev_left = cd.load_evoked_conditions()["Left MI"]

    disp = bp.topo.plot(
        ev_left,
        times=[0.10, 0.25, 0.40, 0.55],
        kind="row",
    )
    disp.fig.suptitle(
        "EEGBCI Left MI Scalp Topography Evolution (0.10–0.55 s)", y=0.98
    )
    disp.fig.set_size_inches(*cd.double_col_figsize(66.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
