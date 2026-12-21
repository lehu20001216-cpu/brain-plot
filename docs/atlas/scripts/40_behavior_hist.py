"""40 — Histogram with KDE overlay (bp.behavior.plot, kind='hist')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    df = cd.load_channel_paired_dataframe()

    disp = bp.behavior.plot(
        df["alpha_diff_db"].to_numpy(),
        kind="hist",
        xlabel="EC − EO Alpha Difference (dB)",
        title="EEGBCI 64-Ch Berger Effect Distribution (Hist)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(68.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
