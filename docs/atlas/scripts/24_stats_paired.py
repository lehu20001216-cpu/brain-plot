"""24 — Paired comparison slopegraph (bp.stats.plot, kind='paired')."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()
    df = pd.DataFrame(
        {
            "subject": [f"S{int(s):02d}" for s in d["subjects"]],
            "Eyes Open": d["subj_alpha_eo_db"].astype(float),
            "Eyes Closed": d["subj_alpha_ec_db"].astype(float),
        }
    )

    disp = bp.stats.plot(
        df,
        kind="paired",
        x="Eyes Open",
        y="Eyes Closed",
        ylabel="Occipital Alpha Power (dB)",
        title="EEGBCI Berger Effect: Paired Alpha Power (N=4)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(68.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
