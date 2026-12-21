"""02 — Single-trial ERP image sorted by peak latency (bp.erp.plot, kind='image')."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    trials_uv, times = cd.load_single_trials_pz()
    # Sort real single trials by post-stimulus peak latency (0.15–0.60 s)
    win = (times >= 0.15) & (times <= 0.60)
    peak_lat = times[win][np.argmax(trials_uv[:, win], axis=1)]

    disp = bp.erp.plot(
        trials_uv,
        kind="image",
        times=times,
        sort_by=peak_lat,
        sigma=1.5,
        unit="uV",
        title="EEGBCI Single-Trial ERP Image at Pz (45 Trials)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(72.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
