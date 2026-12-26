"""Recorded example data: the N170 of ERP CORE, 39 people who see faces, cars and scrambled versions of both.

Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021). ERP CORE: An open resource for human
event-related potential research. NeuroImage, 225, 117465. https://osf.io/thsqg/, CC BY 4.0. 28 channels at 256 Hz.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "n170",
    "n170_average",
    "n170_speeds",
    "n170_trials",
    "n170_response_times",
    "n170_microstates",
    "n170_ica",
    "n170_decoding",
    "n170_source",
]

_DATA = Path(__file__).parent / "_data"
_CONDITIONS = ("Face", "Car", "Scrambled face", "Scrambled car")
_UNIT = 1e-8  # volts per stored step


def _info(times: np.ndarray, names: np.ndarray) -> Any:
    import mne

    info = mne.create_info([str(c) for c in names], 1 / np.diff(times).mean(), "eeg", verbose="ERROR")
    builtin = mne.channels.get_builtin_montages()
    montage = "colin27_1005" if "colin27_1005" in builtin else "standard_1005"
    return info.set_montage(montage, match_case=False, verbose="ERROR")


def _stored(name: str) -> dict[str, np.ndarray]:
    with np.load(_DATA / name) as file:
        return {k: file[k] for k in file.files if not k.startswith(("P3", "N400", "ERN"))}


def n170() -> Any:
    """Averages of every person, as :func:`brainplot.load` and :func:`brainplot.average` return them.

    Returns
    -------
    table : pandas.DataFrame
        A row per person and condition: ``subject``, ``sex``, ``condition``, ``evoked``. The conditions are ``Face``,
        ``Car``, ``Scrambled face`` and ``Scrambled car``; ``sex`` is a factor between people.
    """
    import mne
    import pandas as pd

    stored = _stored("erpcore.npz")
    times, info = stored["N170_t"], _info(stored["N170_t"], stored["names"])
    sex = pd.read_csv(_DATA / "erpcore_participants.tsv", sep="\t").set_index("participant_id")["sex"]
    people = [f"sub-{s:03d}" for s in range(1, 41) if s != 16]  # sub-016 kept two face trials only
    rows = [
        (person, sex[person], name, mne.EvokedArray(x * _UNIT, info, tmin=times[0], comment=name, verbose="ERROR"))
        for i, name in enumerate(_CONDITIONS)
        for person, x in zip(people, stored["N170"][:, i], strict=True)
    ]
    return pd.DataFrame(rows, columns=["subject", "sex", "condition", "evoked"])


def n170_average() -> dict[str, Any]:
    """Averages over people.

    Returns
    -------
    evokeds : dict
        An ``mne.Evoked`` each for ``Face``, ``Car``, ``Scrambled face`` and ``Scrambled car``.
    """
    import mne

    with mne.utils.use_log_level("ERROR"):  # else a line on every condition
        return {name: mne.grand_average(list(own.evoked)) for name, own in n170().groupby("condition", sort=False)}


def n170_speeds() -> dict[str, Any]:
    """Faces in six steps of response time, averaged over people.

    Returns
    -------
    evokeds : dict
        An ``mne.Evoked`` per step, named by the mean response time of the step.
    """
    import mne

    stored, times = _stored("erpcore_trials.npz"), _stored("erpcore.npz")
    info, times = _info(times["N170_t"], times["names"]), times["N170_t"]
    return {
        f"{1000 * rt:.0f} ms": mne.EvokedArray(x * _UNIT, info, tmin=times[0], verbose="ERROR")
        for rt, x in zip(stored["step_response"], stored["steps"], strict=True)
    }


def n170_trials() -> tuple[Any, np.ndarray]:
    """Face trials of one person, below 20 Hz like the averages.

    Returns
    -------
    trials : mne.Epochs
        73 trials with a correct response.
    response_times : numpy.ndarray
        The response time of each trial, in seconds.
    """
    import mne

    stored, times = _stored("erpcore_trials.npz"), _stored("erpcore.npz")
    info, times = _info(times["N170_t"], times["names"]), times["N170_t"]
    trials = mne.EpochsArray(stored["trials"] * _UNIT, info, tmin=times[0], verbose="ERROR")
    return trials.filter(None, 20, verbose="ERROR"), stored["response"]


def n170_response_times() -> Any:
    """Mean response time of every person in each condition.

    Returns
    -------
    table : pandas.DataFrame
        A row per person and condition: ``subject``, ``condition``, ``response_time``, the mean over trials with a correct
        response in milliseconds. The conditions cross object and image: ``Face/Intact``, ``Car/Intact``,
        ``Face/Scrambled`` and ``Car/Scrambled``.
    """
    import pandas as pd

    return pd.read_csv(_DATA / "erpcore_response_times.csv")


def n170_microstates() -> dict[str, Any]:
    """Precomputed microstate templates and TANOVA permutation results from ERP CORE N170.

    Computed by ``scripts/build_group_a_data.py`` from :func:`n170`, :func:`n170_average`, :func:`n170_speeds`
    and :func:`n170_trials`. Templates are fitted with polarity-sensitive spatial-correlation k-means (20 restarts,
    50 iterations, 0 to 0.6 s, ordered by first appearance). TANOVA uses 2000 paired within-subject sign-flip
    permutations of global map dissimilarity across all 39 participants.

    Returns
    -------
    data : dict
        Keys: ``info`` (``mne.Info``), ``times`` (0 to 0.6 s sample times), ``face`` (dict mapping ``K`` in 3..6 to
        ``(K, 28)`` template arrays), ``car`` (``(4, 28)`` array for the Car average), ``speeds`` (dict mapping
        response-time step names to ``(4, 28)`` arrays), ``trials`` (dict mapping trial counts 10, 30, 73 to
        ``(4, 28)`` arrays), and ``tanova`` (dict with ``times``, ``face_car``, ``face_car_p``, ``scrambled``,
        ``scrambled_p``, ``n_perm`` and ``n_subjects``).
    """
    stored_avg = _stored("erpcore.npz")
    info = _info(stored_avg["N170_t"], stored_avg["names"])
    times_all = stored_avg["N170_t"]
    import mne

    dummy = mne.EvokedArray(np.zeros((len(info["ch_names"]), len(times_all))), info, tmin=times_all[0], verbose="ERROR")
    crop_times = dummy.copy().crop(0.0, 0.6).times
    with np.load(_DATA / "n170_microstates.npz") as f:
        return {
            "info": info,
            "times": crop_times,
            "face": {k: f[f"face_k{k}"].astype(float) for k in (3, 4, 5, 6)},
            "car": f["car_k4"].astype(float),
            "speeds": {str(name): arr.astype(float) for name, arr in zip(f["speed_names"], f["speed_k4"], strict=True)},
            "trials": {int(n): arr.astype(float) for n, arr in zip(f["trial_counts"], f["trial_k4"], strict=True)},
            "tanova": {
                "times": f["tanova_times"].astype(float),
                "face_car": f["tanova_fc_gmd"].astype(float),
                "face_car_p": f["tanova_fc_p"].astype(float),
                "scrambled": f["tanova_sc_gmd"].astype(float),
                "scrambled_p": f["tanova_sc_p"].astype(float),
                "n_perm": int(f["tanova_n_perm"]),
                "n_subjects": int(f["tanova_n_subjects"]),
            },
        }


def n170_ica() -> Any:
    """Fitted 12-component FastICA decomposition of the single-subject :func:`n170_trials` epochs.

    Computed by ``scripts/build_group_a_data.py`` with ``mne.preprocessing.ICA(n_components=12, random_state=42,
    max_iter=300, method='fastica')`` on the 73 low-pass-filtered (20 Hz) Face epochs of one ERP CORE N170
    participant. No components are excluded by default.

    Returns
    -------
    ica : mne.preprocessing.ICA
        Fitted ICA object matching the channel order and montage of :func:`n170_trials`.
    """
    import mne

    return mne.preprocessing.read_ica(_DATA / "n170_ica-ica.fif", verbose="ERROR")


def n170_decoding() -> dict[str, Any]:
    """Cross-subject N170 decoding scores computed from :func:`n170`.

    Computed by ``scripts/build_b_datasets.py`` with standardized logistic regression
    and 5-fold ``GroupKFold`` grouped by subject across the 39 participants.
    Significance masks come from 200 within-subject label-swap permutations using
    the maximum mean AUC across all time points to control the family-wise error
    rate (p < 0.05).

    Returns
    -------
    scores : dict
        Keys: ``times`` (seconds, shape ``(52,)``), ``face_car`` and ``scrambled``
        (per-fold ROC AUC, shape ``(5, 52)``), ``face_car_sig`` and ``scrambled_sig``
        (boolean permutation masks, shape ``(52,)``), ``face_car_p`` and
        ``scrambled_p`` (max-statistic permutation p-values, shape ``(52,)``),
        ``generalization`` (mean Face vs Car train-by-test ROC AUC, shape ``(52, 52)``),
        ``confusion`` (row-normalized 4-class confusion matrix on mean 110-150 ms
        amplitude, shape ``(4, 4)``), ``labels`` (the four class names), and
        ``n_permutations`` (int).
    """
    with np.load(_DATA / "erpcore_decoding.npz", allow_pickle=False) as file:
        return {
            "times": file["times"].astype(float),
            "face_car": file["face_car_auc"].astype(float),
            "face_car_sig": file["face_car_sig"].astype(bool),
            "face_car_p": file["face_car_p"].astype(float),
            "scrambled": file["scrambled_auc"].astype(float),
            "scrambled_sig": file["scrambled_sig"].astype(bool),
            "scrambled_p": file["scrambled_p"].astype(float),
            "generalization": file["generalization"].astype(float),
            "confusion": file["confusion"].astype(float),
            "labels": [str(s) for s in file["confusion_labels"]],
            "n_permutations": int(file["n_permutations"]),
        }


def n170_source() -> dict[str, Any]:
    """Cortical and volumetric dSPM source estimates for Face minus Car.

    Computed by ``scripts/build_b_datasets.py`` on the ``fsaverage`` template from
    the 39-subject grand-average Face minus Car difference with baseline sensor
    covariance estimated from all subjects' pre-stimulus samples. The volumetric
    estimate uses a 7 mm grid averaged over 110-150 ms (Kappenman et al. 2021,
    Table 2) and is resampled to 2 mm spacing on load for smooth display.

    Returns
    -------
    source : dict
        Keys: ``surface`` (``mne.SourceEstimate`` on ``fsaverage``, ``oct5`` spacing,
        -0.10 to 0.50 s), ``volume`` (``nibabel.Nifti1Image``, mean over 110-150 ms in
        MNI space, linearly interpolated from the stored 7 mm grid to about 2 mm voxels),
        ``fusiform`` (rows of ``surface.data`` in the right fusiform gyrus) and ``peaks``
        (region name to the row of its peak vertex).
    """
    import mne
    import nibabel as nib
    from scipy.ndimage import zoom

    with np.load(_DATA / "erpcore_source.npz", allow_pickle=False) as file:
        stc = mne.SourceEstimate(
            file["data"].astype(float),
            vertices=[file["lh_vertices"].astype(int), file["rh_vertices"].astype(int)],
            tmin=float(file["tmin"]),
            tstep=float(file["tstep"]),
            subject="fsaverage",
        )
        fusiform = file["fusiform_rh_idx"].astype(int)
        peaks = {
            str(name): int(row) for name, row in zip(file["roi_trace_names"], file["roi_trace_indices"], strict=True)
        }
        raw_vol = file["vol_data"].astype(np.float32)
        raw_aff = file["vol_affine"].astype(float)
    fine = zoom(raw_vol, np.linalg.norm(raw_aff[:3, :3], axis=0) / 2.0, order=1)
    # zoom keeps the first and last voxel centres in place, so the step follows from the two shapes
    raw_aff[:3, :3] *= (np.array(raw_vol.shape) - 1) / (np.array(fine.shape) - 1)
    return {"surface": stc, "volume": nib.Nifti1Image(fine, raw_aff), "fusiform": fusiform, "peaks": peaks}
