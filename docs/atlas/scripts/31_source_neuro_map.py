"""31 — Volumetric neuroimaging axial slice (bp.source.plot, kind='neuro_map')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    _, motor_img = cd.load_nilearn_volumes()

    disp = bp.source.plot(
        motor_img,
        kind="neuro_map",
        axis=2,
        threshold=2.5,
        title="Nilearn Motor Activation Axial Slice (|Z| > 2.5)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(72.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
