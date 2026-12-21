"""03 — ERP scalp topographic waveform grid (bp.erp.plot, kind='topo_grid')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    evokeds = cd.load_evoked_conditions()
    picks_19 = [
        "Fp1",
        "Fp2",
        "F7",
        "F3",
        "Fz",
        "F4",
        "F8",
        "T7",
        "C3",
        "Cz",
        "C4",
        "T8",
        "P7",
        "P3",
        "Pz",
        "P4",
        "P8",
        "O1",
        "O2",
    ]
    ev_left = evokeds["Left MI"].copy().pick(picks_19)
    ev_right = evokeds["Right MI"].copy().pick(picks_19)

    disp = bp.erp.plot(
        {"Left MI": ev_left, "Right MI": ev_right},
        kind="topo_grid",
        title="EEGBCI 19-Channel ERP Topographic Grid (Left vs Right MI)",
        figsize=cd.double_col_figsize(110.0),
    )
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
