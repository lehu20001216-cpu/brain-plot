"""36 — Regional boxplot (bp.behavior.plot, kind='box')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    df = cd.load_channel_band_dataframe()
    df_ec = df[df["condition"] == "Eyes Closed"].copy()

    disp = bp.behavior.plot(
        df_ec,
        kind="box",
        x="region",
        y="alpha_db",
        ylabel="Eyes-Closed Alpha Power (dB)",
        title="EEGBCI Eyes-Closed Alpha Power by Scalp Region",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(68.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
