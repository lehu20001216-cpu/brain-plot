"""16 — Multichannel EEG butterfly plot (bp.microstate.plot, kind='butterfly')."""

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
        ms["ms_ec"] * 1e6,
        kind="butterfly",
        times=ms["ms_times"],
        unit="uV",
        title="EEGBCI Eyes-Closed 64-Ch Butterfly Trace",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(66.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
