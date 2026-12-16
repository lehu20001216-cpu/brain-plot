"""Offline-first loader for the real PhysioNet EEGBCI open-source EEG fixture.

Loads ``examples/data/eegbci_real_fixture.npz`` using ``allow_pickle=False`` so
tests, Sphinx-Gallery builds, and manual PDF builds run deterministically offline
without flaky network downloads. If the fixture is missing locally, run
``python examples/build_real_eeg_fixture.py`` to regenerate it from MNE.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mne
import numpy as np

FIXTURE_PATH = Path(__file__).resolve().parent / "data" / "eegbci_real_fixture.npz"


def load_real_eeg_fixture(path: Path | None = None) -> dict[str, Any]:
    """Load the compact real PhysioNet EEGBCI fixture (``allow_pickle=False``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing real 64-channel ``mne.Info``, ``EvokedArray`` lists
        (Rest, Left Imagery, Right Imagery), single-trial ``EpochsArray``,
        resting Eyes Closed / Eyes Open PSD arrays, real microstate segments and
        templates, motor-imagery TFR/ITC arrays, MVPA decoding curves and temporal
        generalization matrices, sensor-space cluster t-stats, uncertainty topomap
        arrays, functional connectivity matrix, and cortical ROI time-courses.
    """
    src = FIXTURE_PATH if path is None else Path(path)
    if not src.is_file():
        raise FileNotFoundError(
            f"Real EEG fixture not found at {src}. Run `python examples/build_real_eeg_fixture.py` to generate it."
        )

    with np.load(src, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}

    ch_names = [str(c) for c in raw["ch_names"]]
    sfreq = float(raw["sfreq"])
    montage_name = "colin27_1005" if "colin27_1005" in mne.channels.get_builtin_montages() else "standard_1005"
    montage = mne.channels.make_standard_montage(montage_name)
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage, on_missing="ignore", verbose="error")

    tfr_ch_names = [str(c) for c in raw["tfr_ch_names"]]
    tfr_info = mne.create_info(ch_names=tfr_ch_names, sfreq=sfreq / 2.0, ch_types="eeg")
    tfr_info.set_montage(montage, on_missing="ignore", verbose="error")

    erp_raw = raw["erp_times"].astype(float)
    erp_times = np.linspace(float(erp_raw[0]), float(erp_raw[-1]), len(erp_raw))
    tmin_erp = float(erp_times[0])

    ev_rest = [
        mne.EvokedArray(arr.astype(float), info, tmin=tmin_erp, comment="Rest", verbose=False) for arr in raw["ev_rest"]
    ]
    ev_left = [
        mne.EvokedArray(arr.astype(float), info, tmin=tmin_erp, comment="Left Imagery", verbose=False)
        for arr in raw["ev_left"]
    ]
    ev_right = [
        mne.EvokedArray(arr.astype(float), info, tmin=tmin_erp, comment="Right Imagery", verbose=False)
        for arr in raw["ev_right"]
    ]

    grand_rest = mne.grand_average(ev_rest, interpolate_bads=False, drop_bads=False)
    grand_left = mne.grand_average(ev_left, interpolate_bads=False, drop_bads=False)
    grand_right = mne.grand_average(ev_right, interpolate_bads=False, drop_bads=False)

    ms_raw = raw["ms_times"].astype(float)
    ms_times = np.linspace(float(ms_raw[0]), float(ms_raw[-1]), len(ms_raw))
    ev_ms_ec = mne.EvokedArray(
        raw["ms_ec"].astype(float), info, tmin=float(ms_times[0]), comment="Eyes Closed", verbose=False
    )
    ev_ms_eo = mne.EvokedArray(
        raw["ms_eo"].astype(float), info, tmin=float(ms_times[0]), comment="Eyes Open", verbose=False
    )

    tfr_freqs = np.linspace(float(raw["tfr_freqs"][0]), float(raw["tfr_freqs"][-1]), len(raw["tfr_freqs"]))
    tfr_raw = raw["tfr_times"].astype(float)
    tfr_times = np.linspace(float(tfr_raw[0]), float(tfr_raw[-1]), len(tfr_raw))
    dec_raw = raw["decoding_times"].astype(float)
    decoding_times = np.linspace(float(dec_raw[0]), float(dec_raw[-1]), len(dec_raw))
    tfr_left_avg = mne.time_frequency.AverageTFRArray(
        info=tfr_info,
        data=raw["tfr_left_db"].mean(axis=0).astype(float),
        times=tfr_times,
        freqs=tfr_freqs,
        comment="Left Imagery",
    )
    tfr_right_avg = mne.time_frequency.AverageTFRArray(
        info=tfr_info,
        data=raw["tfr_right_db"].mean(axis=0).astype(float),
        times=tfr_times,
        freqs=tfr_freqs,
        comment="Right Imagery",
    )

    stc_rois = mne.SourceEstimate(
        data=raw["source_roi_tc"].astype(float),
        vertices=[np.arange(3), np.arange(3)],
        tmin=tmin_erp,
        tstep=float(erp_times[1] - erp_times[0]),
    )

    return {
        "dataset_name": str(raw["dataset_name"]),
        "dataset_license": str(raw["dataset_license"]),
        "subjects": [int(s) for s in raw["subjects"]],
        "sfreq": sfreq,
        "info": info,
        "tfr_info": tfr_info,
        "ch_names": ch_names,
        # ERPs
        "erp_times": erp_times,
        "ev_rest": ev_rest,
        "ev_left": ev_left,
        "ev_right": ev_right,
        "grand_rest": grand_rest,
        "grand_left": grand_left,
        "grand_right": grand_right,
        "single_trials_pz_uv": raw["single_trials_pz"].astype(float) * 1e6,
        # Resting PSD & Alpha topomap
        "psd_freqs": raw["psd_freqs"].astype(float),
        "psd_eo": raw["psd_eo"].astype(float),
        "psd_ec": raw["psd_ec"].astype(float),
        "alpha_diff_topo": raw["alpha_diff_topo"].astype(float),
        # Microstates
        "ms_times": ms_times,
        "ev_ms_ec": ev_ms_ec,
        "ev_ms_eo": ev_ms_eo,
        "ms_templates": raw["ms_templates"].astype(float),
        # TFR & ITC
        "tfr_freqs": tfr_freqs,
        "tfr_times": tfr_times,
        "tfr_left": tfr_left_avg,
        "tfr_right": tfr_right_avg,
        "tfr_left_db": raw["tfr_left_db"].astype(float),
        "tfr_right_db": raw["tfr_right_db"].astype(float),
        "itc_left": raw["itc_left"].astype(float),
        # MVPA decoding
        "decoding_times": decoding_times,
        "decoding_scores": raw["decoding_scores"].astype(float),
        "decoding_gen": raw["decoding_gen"].astype(float),
        # Cluster stats & uncertainty topomap
        "cluster_chs": [str(c) for c in raw["cluster_chs"]],
        "cluster_tvals": raw["cluster_tvals"].astype(float),
        "cluster_pvals": raw["cluster_pvals"].astype(float),
        "topo_diff_mean_uv": raw["topo_diff_mean_uv"].astype(float),
        "topo_diff_se_uv": raw["topo_diff_se_uv"].astype(float),
        # Connectivity & cortical ROIs
        "conn_roi_names": [str(c) for c in raw["conn_roi_names"]],
        "conn_matrix": raw["conn_matrix"].astype(float),
        "source_roi_names": [str(c) for c in raw["source_roi_names"]],
        "source_roi_tc": raw["source_roi_tc"].astype(float),
        "stc_rois": stc_rois,
        # Subject metrics
        "subj_alpha_eo_db": raw["subj_alpha_eo_db"].astype(float),
        "subj_alpha_ec_db": raw["subj_alpha_ec_db"].astype(float),
        "subj_mi_erd_c3": raw["subj_mi_erd_c3"].astype(float),
        "subj_mi_erd_c4": raw["subj_mi_erd_c4"].astype(float),
    }
