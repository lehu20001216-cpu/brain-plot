"""32 — Orthogonal 3-plane neuroimaging slices (bp.source.plot, kind='ortho')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    mni_bg, motor_img = cd.load_nilearn_volumes()

    disp = bp.source.plot(
        motor_img,
        kind="ortho",
        bg_img=mni_bg,
        threshold=3.0,
        title="Nilearn Motor Activation on MNI152 (3-Plane Ortho)",
    )
    disp.fig.set_size_inches(*cd.double_col_figsize(72.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
