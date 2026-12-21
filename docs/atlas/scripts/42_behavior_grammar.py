"""42 — Grammar-of-graphics scatter by scalp region (bp.behavior.plot, kind='grammar')."""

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
        df,
        kind="grammar",
        x="alpha_ec_db",
        y="beta_ec_db",
        hue="region",
        geom="point",
        xlabel="Eyes-Closed Alpha (dB)",
        ylabel="Eyes-Closed Beta (dB)",
        title="EEGBCI Alpha vs Beta Power by Scalp Region",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(68.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
