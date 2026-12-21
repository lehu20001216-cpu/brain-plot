"""25 — Correlation scatter plot with regression line (bp.stats.plot, kind='scatter')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    df = cd.load_channel_paired_dataframe()

    disp = bp.stats.plot(
        df,
        kind="scatter",
        x="alpha_eo_db",
        y="alpha_ec_db",
        xlabel="Eyes-Open Alpha (dB)",
        ylabel="Eyes-Closed Alpha (dB)",
        title="EEGBCI 64-Channel Alpha Power: EC vs EO",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(68.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
