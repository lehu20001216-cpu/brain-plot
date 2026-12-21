"""09 — Canonical microstate template topomaps (bp.topo.template)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    ms = cd.load_microstate_data()
    names = ["Class A", "Class B", "Class C", "Class D"]
    keys = ["S1", "S2", "S3", "S4"]
    sphere = bp.topo.common_sphere(ms["info"])
    vmax = bp.topo.shared_vmax(ms["templates"], ms["info"], sphere)
    m = bp.mosaic.mosaic([keys], figsize=cd.double_col_figsize(64.0))
    for key, vec, label in zip(keys, ms["templates"], names):
        bp.topo.template(
            m[key],
            vec,
            ms["info"],
            sphere=sphere,
            vmax=vmax,
            label=label,
            colour=bp.microstate.state_colour(key),
        )
    disp = m.to_display()
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
