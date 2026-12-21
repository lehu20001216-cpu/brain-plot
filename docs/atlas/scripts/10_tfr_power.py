"""10 — Time-frequency power ERSP spectrogram (bp.tfr.plot, kind='power')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    tfr_power, _ = cd.load_tfr_objects()

    disp = bp.tfr.plot(
        tfr_power,
        kind="power",
        picks="C4",
        unit="dB",
        title="EEGBCI Left MI ERSP at Contralateral C4 (dB)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(68.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
