"""26 — Effect-size forest plot with 95% CIs (bp.stats.plot, kind='forest')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    df = cd.load_band_effect_sizes_df()
    ci_half = (df["ci_high"] - df["ci_low"]).to_numpy() / 2.0

    disp = bp.stats.plot(
        df["estimate"].to_numpy(),
        kind="forest",
        ci=ci_half,
        labels=df["label"].tolist(),
        xlabel="EC − EO Power Difference (dB, 95% CI)",
        title="EEGBCI Band-Wise Berger Effect Forest Plot (64 Ch)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(68.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
