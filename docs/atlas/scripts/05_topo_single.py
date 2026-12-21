"""05 — Single scalp topography map (bp.topo.plot, kind='single')."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()
    info = cd.make_eegbci_info()

    disp = bp.topo.plot(
        d["topo_diff_mean_uv"].astype(float),
        info,
        kind="single",
        unit="uV",
        title="EEGBCI Left − Right MI Scalp Topomap (uV)",
    )
    disp.fig.set_size_inches(*cd.single_col_figsize(72.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
