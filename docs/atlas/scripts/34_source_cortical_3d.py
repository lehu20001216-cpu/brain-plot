"""34 — 3-D cortical surface source map (bp.source.cortical / kind='3d')."""

from __future__ import annotations

import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import brainplot as bp
import common_data as cd


def main() -> Path:
    out = cd.output_path_for(__file__)
    d = cd.load_eegbci_raw_dict()
    # Map real 6-ROI EEGBCI source timecourses onto fsaverage vertices (requires pyvista + fsaverage)
    tc = d["source_roi_tc"].astype(float)
    stc = mne.SourceEstimate(
        tc,
        vertices=[np.arange(3), np.arange(3)],
        tmin=float(d["erp_times"][0]),
        tstep=float(d["erp_times"][1] - d["erp_times"][0]),
        subject="fsaverage",
    )
    fs_dir = Path(mne.datasets.fetch_fsaverage(verbose=False)).parent

    disp = bp.source.cortical(
        stc,
        subjects_dir=fs_dir,
        hemi="both",
        views="lateral",
        title="EEGBCI 3-D Cortical Source Map (fsaverage)",
    )
    try:
        disp.save(out, dpi=cd.DPI_PUB, validate_qa=True)
    finally:
        disp.close()
    return out


if __name__ == "__main__":
    main()
