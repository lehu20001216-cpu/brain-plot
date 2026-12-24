"""07 — Canonical frequency-band PSD topomaps (bp.topo.plot, kind='psd')."""

from __future__ import annotations

import sys
from pathlib import Path

import mne

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    psd = cd.load_psd_data()
    spec = mne.time_frequency.SpectrumArray(
        psd["psd_ec"].mean(axis=0), psd["info"], psd["freqs"]
    )

    disp = bp.topo.plot(
        spec,
        kind="psd",
        bands={
            "Delta": (1.0, 4.0),
            "Theta": (4.0, 8.0),
            "Alpha": (8.0, 12.0),
            "Beta": (13.0, 30.0),
        },
    )
    disp.fig.set_size_inches(*cd.double_col_figsize(72.0))
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
