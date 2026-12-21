"""44 — ICA four-panel component diagnostic property sheet (bp.ica.properties)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    ica, epochs = cd.load_real_ica_and_epochs()

    disp = bp.ica.properties(
        ica,
        epochs,
        picks=0,
        psd_fmin=1.0,
        psd_fmax=40.0,
        title="EEGBCI FastICA IC000 Diagnostic Property Sheet",
        figsize=cd.double_col_figsize(106.0),
    )
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
