"""43 — ICA component scalp topomap grid (bp.ica.components)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    ica, _ = cd.load_real_ica_and_epochs()

    disp = bp.ica.components(
        ica,
        picks=list(range(8)),
        ncols=4,
        title="EEGBCI 64-Ch FastICA Spatial Components (IC000–IC007)",
    )
    disp.fig.set_size_inches(*cd.double_col_figsize(84.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
