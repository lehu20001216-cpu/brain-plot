"""Universal Multi-Software Analysis Output Reader for ``brainplot``.

Public entrypoint enabling researchers to inspect, load, and plot externally
computed analysis outputs from **Cartool**, **FieldTrip**, **EEGLAB**, and **BESA**
without manual conversion or recomputation::

    from brainplot.ingest import inspect_path, load_analysis, plot_loaded

    report = inspect_path("path/to/export")
    bundle = load_analysis("path/to/export")
    disp = plot_loaded(bundle)
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

from ._display import Display
from ._inspect import (
    InspectionReport,
    _find_all_bids_eeg_files,
    _find_companions,
    _find_mne_files_in_dir,
    _group_mne_files,
    _normalize_filter,
    _select_fieldtrip_directory_files,
    inspect_path,
)
from ._readers.besa import read_besa
from ._readers.bids import read_bids_eeg
from ._readers.cartool import read_cartool
from ._readers.eeg_io import read_epochs_any
from ._readers.eeglab import read_eeglab
from ._readers.fieldtrip import read_fieldtrip
from ._readers.schema import (
    AnalysisBundle,
    ElectrodeMontage,
    PhysicalUnits,
    Provenance,
    convert_voltage,
    make_source_list,
)
from ._readers.validation import (
    IngestionValidationError,
    validate_channel_names,
    validate_finite,
    validate_sfreq,
    validate_time_axis,
)
from ._namespace import FIGURES
from ._people import one_person

__all__ = [
    "AnalysisBundle",
    "ElectrodeMontage",
    "IngestionValidationError",
    "InspectionReport",
    "PhysicalUnits",
    "Provenance",
    "inspect_path",
    "load_analysis",
    "plot_loaded",
    "read_besa",
    "read_bids_eeg",
    "read_cartool",
    "read_eeglab",
    "read_fieldtrip",
    "read_mne",
    "read_nifti",
    "read_tabular",
]


def _extract_mne_montage(info: Any, ch_names: list[str]) -> ElectrodeMontage | None:
    """Build an ElectrodeMontage from an MNE Info if all channels have finite non-zero 3-D positions."""
    try:
        pos = np.array([ch["loc"][:3] for ch in info["chs"]], dtype=np.float64)
        if pos.shape == (len(ch_names), 3) and np.isfinite(pos).all() and np.any(np.abs(pos) > 0):
            return ElectrodeMontage(ch_names=ch_names, positions=pos, coord_frame="head", coord_unit="m")
    except Exception:
        pass
    return None


def _bads(*sources: Any) -> list[str]:
    """Channels marked bad in any of these; a bundle has one list for all its conditions."""
    return sorted({ch for s in sources if s is not None for ch in getattr(s, "info", s)["bads"]})


def _bundle_from_mne_raw(
    raw: Any,
    p: Path,
    *,
    companions: list[str],
    fmt: str,
) -> AnalysisBundle:
    """Convert an MNE ``BaseRaw`` object into a validated ``AnalysisBundle``."""
    raw_data = raw.get_data()
    ch_names = validate_channel_names(raw.ch_names, expected_count=raw_data.shape[0], path=p)
    sfreq = validate_sfreq(raw.info["sfreq"], p)
    times_ms = validate_time_axis(
        np.asarray(raw.times, dtype=np.float64) * 1000.0, raw_data.shape[1], sfreq=sfreq, path=p
    )
    data_uv, tr = convert_voltage(raw_data, "V", "uV")
    validate_finite(data_uv, f".{fmt} waveforms", p)
    transforms = [tr] if tr else []
    return AnalysisBundle(
        data=data_uv,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms"),
        montage=_extract_mne_montage(raw.info, ch_names),
        provenance=Provenance(
            source_software="mne",
            artifact_type="waveforms",
            source_files=make_source_list(p),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=tuple(raw_data.shape),
            extra={"format": fmt},
        ),
        aux={"bads": _bads(raw.info)},
    )


def _filter_mne_dir_candidates(
    root: Path,
    candidates: list[Path],
    *,
    group: str | None = None,
    subject: str | None = None,
    pattern: str | None = None,
) -> tuple[list[Path], list[str], str | None]:
    """Filter discovered MNE directory files by optional *group*, *subject*, and *pattern*."""
    groups, _ = _group_mne_files(root, candidates)
    filtered = list(candidates)

    if group is not None and str(group).strip():
        g_norm = str(group).strip().lower()
        by_grp: list[Path] = []
        for f in filtered:
            try:
                rel = f.relative_to(root)
            except ValueError:
                continue
            if len(rel.parts) >= 2 and rel.parts[0].lower() == g_norm:
                by_grp.append(f)
        if not by_grp:
            raise IngestionValidationError(f"{root}: no MNE files matched group={group!r}. Available groups: {groups}.")
        filtered = by_grp

    if subject is not None and str(subject).strip():
        whole = re.compile(rf"(?<![a-z0-9]){re.escape(str(subject).strip())}(?![a-z0-9])", re.IGNORECASE)
        by_sub = [f for f in filtered if whole.search(f.name)]
        if not by_sub:
            avail = [f.name for f in filtered[:8]]
            raise IngestionValidationError(
                f"{root}: no MNE files matched subject={subject!r}. Available files: {avail}."
            )
        filtered = by_sub

    if pattern is not None and str(pattern).strip():
        pat = str(pattern).strip()
        by_pat: list[Path] = []
        for f in filtered:
            rel_str = f.relative_to(root).as_posix() if f.is_relative_to(root) else f.name
            if fnmatch.fnmatch(f.name, pat) or fnmatch.fnmatch(rel_str, pat):
                by_pat.append(f)
        if not by_pat:
            avail = [f.name for f in filtered[:8]]
            raise IngestionValidationError(
                f"{root}: no MNE files matched pattern={pattern!r}. Available files: {avail}."
            )
        filtered = by_pat

    selected_group: str | None = None
    if filtered:
        try:
            rel0 = filtered[0].relative_to(root)
            if len(rel0.parts) >= 2:
                selected_group = rel0.parts[0]
        except ValueError:
            pass
    return filtered, groups, selected_group


def _epoch_conditions(epochs: Any) -> tuple[dict[str, np.ndarray] | None, dict[str, list[int]]]:
    """Mean in µV and epoch numbers of every condition that has epochs."""
    where = {str(name): np.flatnonzero(epochs.events[:, 2] == code).tolist() for name, code in epochs.event_id.items()}
    where = {name: i for name, i in where.items() if i}
    means = {name: convert_voltage(epochs[i].average(picks="all").data, "V", "uV")[0] for name, i in where.items()}
    return means or None, where


def _read_mne_native(p: Path) -> Any:
    import mne

    name_low = p.name.lower()
    suf = p.suffix.lower()
    try:
        if name_low.endswith((".fif", ".fif.gz")):
            kind = mne.what(p)
            if kind == "epochs":
                return read_epochs_any(p, preload=True, verbose="error")
            if kind == "evoked":
                return mne.read_evokeds(p, verbose="error")
            if kind == "ica":
                return mne.preprocessing.read_ica(p, verbose="error")
            if kind == "raw":
                return mne.io.read_raw_fif(p, preload=False, verbose="error")
        if suf in (".vhdr", ".edf", ".bdf"):
            return mne.io.read_raw(p, preload=False, verbose="error")
        if name_low.endswith(("-psd.h5", "-spectrum.h5")):
            return mne.time_frequency.read_spectrum(p)
        if name_low.endswith("-tfr.h5"):
            tfr = mne.time_frequency.read_tfrs(p, verbose="error")
            return tfr[0] if isinstance(tfr, list) and len(tfr) == 1 else tfr
        if suf == ".stc":
            return mne.read_source_estimate(str(p))
    except Exception as exc:
        raise IngestionValidationError(f"{p}: failed to read MNE file: {exc}") from exc
    return None


def _dispatch_software_reader(
    resolved_sw: str,
    p: Path,
    *,
    report: Any,
    discovered_bids_files: list[Path] | None,
    coords_path: str | Path | None,
    header_path: str | Path | None,
    fdt_path: str | Path | None,
    native: bool,
    kwargs: dict[str, Any],
) -> Any:
    keep_marked = kwargs.pop("keep_marked", None)
    if resolved_sw == "cartool":
        return read_cartool(p, coords_path=coords_path, header_path=header_path, **kwargs)
    if resolved_sw == "fieldtrip":
        if p.is_dir():
            if report is not None and "primary_file" in report.details:
                target = Path(report.details["primary_file"])
                if coords_path is None and report.details.get("coords_file") is not None:
                    coords_path = Path(report.details["coords_file"])
            else:
                mats = sorted(p.glob("*.mat"))
                if not mats:
                    raise IngestionValidationError(f"{p}: no .mat files found for FieldTrip directory load.")
                target, auto_coords, _, _ = _select_fieldtrip_directory_files(mats)
                if coords_path is None and auto_coords is not None:
                    coords_path = auto_coords
            return read_fieldtrip(target, coords_path=coords_path, **kwargs)
        return read_fieldtrip(p, coords_path=coords_path, **kwargs)
    if resolved_sw == "eeglab":
        if keep_marked is not None:
            kwargs["keep_marked"] = keep_marked
        return read_eeglab(p, fdt_path=fdt_path, native=native, **kwargs)
    if resolved_sw == "besa":
        return read_besa(p, coords_path=coords_path, **kwargs)
    if resolved_sw == "bids":
        if discovered_bids_files is None and report is not None and "eeg_files" in report.details:
            discovered_bids_files = [Path(f) for f in report.details["eeg_files"]]
        if keep_marked is not None:
            kwargs["keep_marked"] = keep_marked
        return read_bids_eeg(p, _discovered_files=discovered_bids_files, **kwargs)
    if resolved_sw == "mne":
        if native and p.is_file() and (native_obj := _read_mne_native(p)) is not None:
            return native_obj
        discovered_mne: list[Path] | None = None
        if p.is_dir() and report is not None:
            if "all_files" in report.details:
                discovered_mne = [Path(f) for f in report.details["all_files"]]
            elif "primary_file" in report.details:
                discovered_mne = [Path(report.details["primary_file"])]
        return read_mne(p, _discovered_files=discovered_mne, **kwargs)
    if resolved_sw == "nifti":
        return read_nifti(p, **kwargs)
    if resolved_sw == "tabular":
        return read_tabular(p, **kwargs)
    raise IngestionValidationError(
        f"{p}: unsupported or unrecognized software {resolved_sw!r}. "
        "Supported universal readers: 'bids', 'cartool', 'fieldtrip', 'eeglab', 'besa', 'mne', 'nifti', 'tabular'."
    )


def read_mne(
    path: str | Path,
    *,
    group: str | None = None,
    subject: str | None = None,
    pattern: str | None = None,
    _discovered_files: list[Path] | None = None,
    **kwargs: Any,
) -> AnalysisBundle:
    """Load an MNE or native EEG/MEG file or nested group folder into an :class:`brainplot.AnalysisBundle`.

    Supported formats: ``*-ave.fif``, ``*-epo.fif``, ``*-raw.fif`` / ``*_eeg.fif`` /
    raw ``*.fif``, ``*-tfr.h5``, ``*-psd.h5`` / ``*-spectrum.h5``, BrainVision
    (``.vhdr``), EDF (``.edf``), BDF (``.bdf``), and SourceEstimate (``.stc``,
    auto-pairing ``-lh.stc`` / ``-rh.stc``).
    """
    import mne

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    dir_meta: dict[str, Any] | None = None
    if p.is_dir():
        if _discovered_files is not None:
            candidates = list(_discovered_files)
        else:
            candidates = _find_mne_files_in_dir(p, recursive=False)
            if not candidates:
                candidates = _find_mne_files_in_dir(p, recursive=True)
        if not candidates:
            raise IngestionValidationError(
                f"{p}: no MNE (*-ave.fif, *-epo.fif, *-raw.fif, *-tfr.h5, *-psd.h5, *.vhdr, *.edf, *.bdf, *.stc) files found."
            )
        matched, groups, selected_group = _filter_mne_dir_candidates(
            p, candidates, group=group, subject=subject, pattern=pattern
        )
        one_person(matched, p)
        dir_meta = {
            "directory_root": str(p),
            "matched_files": [str(f) for f in matched],
        }
        if groups:
            dir_meta["groups"] = groups
        if selected_group is not None:
            dir_meta["selected_group"] = selected_group
        p = matched[0]

    def _attach_dir_meta(bundle: AnalysisBundle) -> AnalysisBundle:
        if dir_meta is not None:
            bundle.aux.update(dir_meta)
        return bundle

    name_low = p.name.lower()
    suf = p.suffix.lower()

    # --- Raw continuous recordings: BrainVision (.vhdr), EDF (.edf), BDF (.bdf) ---
    if suf in (".vhdr", ".edf", ".bdf"):
        try:
            if suf == ".vhdr":
                raw = mne.io.read_raw_brainvision(p, preload=True, verbose="error")
                companions = _find_companions(p, (".eeg", ".vmrk"))
            elif suf == ".edf":
                raw = mne.io.read_raw_edf(p, preload=True, verbose="error")
                companions = []
            else:
                raw = mne.io.read_raw_bdf(p, preload=True, verbose="error")
                companions = []
        except Exception as exc:
            raise IngestionValidationError(f"{p}: failed to read {suf} recording via MNE: {exc}") from exc
        return _attach_dir_meta(_bundle_from_mne_raw(raw, p, companions=companions, fmt=suf.lstrip(".")))

    # --- Raw FIF recordings (*-raw.fif, *_raw.fif, *_eeg.fif) ---
    if name_low.endswith(("-raw.fif", "_raw.fif", "_eeg.fif")):
        try:
            raw = mne.io.read_raw_fif(p, preload=True, verbose="error")
        except Exception as exc:
            if name_low.endswith(("-raw.fif", "_raw.fif")):
                raise IngestionValidationError(f"{p}: failed to read raw FIF recording via MNE: {exc}") from exc
            raw = None
        if raw is not None:
            return _attach_dir_meta(_bundle_from_mne_raw(raw, p, companions=[], fmt="fif"))

    # --- SourceEstimate (.stc, auto-pairing -lh.stc / -rh.stc) ---
    if suf == ".stc":
        companions = []
        if name_low.endswith("-lh.stc"):
            other = p.with_name(p.name[:-7] + "-rh.stc")
            if other.is_file():
                companions.append(str(other))
        elif name_low.endswith("-rh.stc"):
            other = p.with_name(p.name[:-7] + "-lh.stc")
            if other.is_file():
                companions.append(str(other))
        try:
            stc = mne.read_source_estimate(str(p))
        except Exception as exc:
            raise IngestionValidationError(f"{p}: failed to read MNE SourceEstimate: {exc}") from exc
        arr = validate_finite(np.asarray(stc.data, dtype=np.float64), "source estimate data", p)
        times_ms = validate_time_axis(np.asarray(stc.times, dtype=np.float64) * 1000.0, arr.shape[1], path=p)
        sfreq = float(1.0 / float(stc.tstep)) if float(stc.tstep) > 0 else None
        ch_names = [f"V{i}" for i in range(arr.shape[0])]
        return _attach_dir_meta(
            AnalysisBundle(
                data=arr,
                ch_names=ch_names,
                times_ms=times_ms,
                sfreq=sfreq,
                units=PhysicalUnits(time_unit="ms"),
                provenance=Provenance(
                    source_software="mne",
                    artifact_type="source",
                    source_files=make_source_list(p),
                    companion_files=companions,
                    recomputed=False,
                    original_shape=tuple(arr.shape),
                ),
                aux={
                    "vertices": [np.asarray(v).tolist() for v in stc.vertices],
                    "tstep": float(stc.tstep),
                    "subject": stc.subject,
                    "stc": stc,
                },
            )
        )

    # --- MNE Spectrum HDF5 (*-psd.h5 / *-spectrum.h5) ---
    if name_low.endswith("-psd.h5") or name_low.endswith("-spectrum.h5"):
        try:
            spec = mne.time_frequency.read_spectrum(p)
        except Exception as exc:
            raise IngestionValidationError(f"{p}: failed to read MNE Spectrum HDF5 file: {exc}") from exc
        raw_psd = validate_finite(np.asarray(spec.get_data(), dtype=np.float64), "spectrum data", p)
        psd_2d = raw_psd.mean(axis=0) if raw_psd.ndim == 3 else raw_psd
        if psd_2d.ndim != 2:
            raise IngestionValidationError(f"{p}: expected 2-D/3-D spectrum data, got shape {raw_psd.shape}.")
        ch_names = validate_channel_names(spec.ch_names, expected_count=psd_2d.shape[0], path=p)
        freqs = validate_finite(np.asarray(spec.freqs, dtype=np.float64), "spectrum frequencies", p)
        return _attach_dir_meta(
            AnalysisBundle(
                data=psd_2d,
                ch_names=ch_names,
                freqs_hz=freqs,
                sfreq=float(spec.info["sfreq"]) if spec.info.get("sfreq") else None,
                units=PhysicalUnits(power_unit="V^2/Hz"),
                montage=_extract_mne_montage(spec.info, ch_names),
                provenance=Provenance(
                    source_software="mne",
                    artifact_type="tfr",
                    source_files=make_source_list(p),
                    recomputed=False,
                    original_shape=tuple(raw_psd.shape),
                ),
                aux={
                    "measure": "psd",
                    "label": "PSD",
                    "psd_2d": psd_2d,
                    "spectrum": spec,
                    "bads": _bads(spec.info),
                },
            )
        )

    if name_low.endswith("-tfr.h5"):
        from ._readers import tabular

        try:
            res = tabular.load_tfr_precomputed(p)
        except Exception as exc:
            raise IngestionValidationError(f"{p}: failed to read MNE TFR file: {exc}") from exc
        arr = validate_finite(np.asarray(res["data"], dtype=np.float64), "tfr data", p)
        ch_names = validate_channel_names(res["ch_names"], expected_count=arr.shape[0], path=p)
        freqs = np.asarray(res["freqs"], dtype=np.float64)
        times_ms = validate_time_axis(res["times_ms"], arr.shape[2], path=p)
        sfreq = (
            float(1000.0 / float(np.median(np.diff(times_ms))))
            if times_ms.size >= 2 and float(np.median(np.diff(times_ms))) > 0
            else None
        )
        tfr_info = res.get("info")
        return _attach_dir_meta(
            AnalysisBundle(
                data=arr,
                ch_names=ch_names,
                times_ms=times_ms,
                freqs_hz=freqs,
                sfreq=sfreq,
                units=PhysicalUnits(power_unit=str(res["label"])),
                montage=_extract_mne_montage(tfr_info, ch_names) if tfr_info is not None else None,
                provenance=Provenance(
                    source_software="mne",
                    artifact_type="tfr",
                    source_files=make_source_list(p),
                    recomputed=False,
                    original_shape=tuple(arr.shape),
                ),
                aux={
                    "measure": str(res["measure"]),
                    "label": str(res["label"]),
                    "bads": _bads(tfr_info),
                },
            )
        )

    if (
        name_low.endswith("-ica.fif")
        or name_low.endswith("-ica.fif.gz")
        or name_low.endswith("_ica.fif")
        or name_low.endswith("_ica.fif.gz")
    ):
        try:
            ica = mne.preprocessing.read_ica(p, verbose="error")
        except Exception as exc:
            raise IngestionValidationError(f"{p}: failed to read MNE ICA file: {exc}") from exc
        comps = np.asarray(ica.get_components(), dtype=np.float64)
        ch_names = validate_channel_names(list(ica.ch_names), expected_count=comps.shape[0], path=p)
        return _attach_dir_meta(
            AnalysisBundle(
                data=comps,
                ch_names=ch_names,
                times_ms=None,
                sfreq=float(ica.info["sfreq"]) if "sfreq" in ica.info else None,
                units=PhysicalUnits(voltage_unit="a.u.", time_unit="ms"),
                montage=_extract_mne_montage(ica.info, ch_names),
                provenance=Provenance(
                    source_software="mne",
                    artifact_type="ica",
                    source_files=make_source_list(p),
                    transforms=[],
                    recomputed=False,
                    original_shape=tuple(comps.shape),
                ),
                aux={
                    "ica": ica,
                    "n_components": int(getattr(ica, "n_components_", comps.shape[1])),
                    "exclude": [int(i) for i in (getattr(ica, "exclude", None) or [])],
                },
            )
        )

    if name_low.endswith("-ave.fif") or (p.suffix.lower() == ".fif" and not name_low.endswith("-epo.fif")):
        try:
            evokeds = mne.read_evokeds(p, verbose="error")
        except Exception as exc:
            if name_low.endswith("-ave.fif"):
                raise IngestionValidationError(f"{p}: failed to read MNE evoked file: {exc}") from exc
            evokeds = None
        if evokeds is not None:
            if not evokeds:
                if name_low.endswith("-ave.fif"):
                    raise IngestionValidationError(f"{p}: MNE evoked file contains no Evoked objects.")
                evokeds = None
        if evokeds is not None:
            ev0 = evokeds[0]
            ch_names = validate_channel_names(ev0.ch_names, expected_count=ev0.data.shape[0], path=p)
            sfreq = validate_sfreq(ev0.info["sfreq"], p)
            times_ms = validate_time_axis(
                np.asarray(ev0.times, dtype=np.float64) * 1000.0, ev0.data.shape[1], sfreq=sfreq, path=p
            )
            data_uv, tr = convert_voltage(ev0.data, "V", "uV")
            validate_finite(data_uv, "evoked waveforms", p)
            transforms = [tr] if tr else []
            conditions: dict[str, np.ndarray] | None = None
            if len(evokeds) > 1:
                conditions = {}
                for idx, ev in enumerate(evokeds):
                    key = str(ev.comment or f"condition_{idx + 1}")
                    if key in conditions:
                        key = f"{key}_{idx + 1}"
                    arr_c, _ = convert_voltage(ev.data, "V", "uV")
                    validate_finite(arr_c, f"evoked condition {key!r}", p)
                    conditions[key] = arr_c
            return _attach_dir_meta(
                AnalysisBundle(
                    data=data_uv,
                    ch_names=ch_names,
                    times_ms=times_ms,
                    sfreq=sfreq,
                    units=PhysicalUnits(voltage_unit="uV", time_unit="ms"),
                    montage=_extract_mne_montage(ev0.info, ch_names),
                    conditions=conditions,
                    provenance=Provenance(
                        source_software="mne",
                        artifact_type="waveforms",
                        source_files=make_source_list(p),
                        transforms=transforms,
                        recomputed=False,
                        original_shape=tuple(ev0.data.shape),
                    ),
                    aux={
                        "comment": str(ev0.comment),
                        "nave": int(ev0.nave),
                        "bads": _bads(*evokeds),
                    },
                )
            )

    if name_low.endswith("-epo.fif") or p.suffix.lower() == ".fif":
        try:
            epochs = read_epochs_any(p, preload=True)
        except Exception as exc:
            if name_low.endswith("-epo.fif"):
                raise IngestionValidationError(f"{p}: failed to read MNE epochs file: {exc}") from exc
            epochs = None
        if epochs is not None:
            raw_data = epochs.get_data(copy=True)
            if raw_data.ndim != 3 or raw_data.shape[0] == 0:
                raise IngestionValidationError(f"{p}: MNE epochs data must be non-empty 3-D, got {raw_data.shape}.")
            ch_names = validate_channel_names(epochs.ch_names, expected_count=raw_data.shape[1], path=p)
            sfreq = validate_sfreq(epochs.info["sfreq"], p)
            times_ms = validate_time_axis(
                np.asarray(epochs.times, dtype=np.float64) * 1000.0, raw_data.shape[2], sfreq=sfreq, path=p
            )
            data_uv, tr = convert_voltage(raw_data, "V", "uV")
            validate_finite(data_uv, "epochs data", p)
            transforms = [tr] if tr else []
            conditions, condition_indices = _epoch_conditions(epochs)
            return _attach_dir_meta(
                AnalysisBundle(
                    data=data_uv,
                    ch_names=ch_names,
                    times_ms=times_ms,
                    sfreq=sfreq,
                    units=PhysicalUnits(voltage_unit="uV", time_unit="ms"),
                    montage=_extract_mne_montage(epochs.info, ch_names),
                    conditions=conditions,
                    provenance=Provenance(
                        source_software="mne",
                        artifact_type="epochs",
                        source_files=make_source_list(p),
                        transforms=transforms,
                        recomputed=False,
                        original_shape=tuple(raw_data.shape),
                    ),
                    aux={
                        "event_id": dict(epochs.event_id),
                        "epochs": epochs,
                        "condition_indices": condition_indices,
                        "bads": _bads(epochs.info),
                    },
                )
            )

        # Fallback for generic .fif files containing raw continuous data
        try:
            raw = mne.io.read_raw_fif(p, preload=True, verbose="error")
        except Exception as exc:
            raise IngestionValidationError(
                f"{p}: failed to read MNE FIF file as evoked, epochs, or raw: {exc}"
            ) from exc
        return _attach_dir_meta(_bundle_from_mne_raw(raw, p, companions=[], fmt="fif"))

    raise IngestionValidationError(
        f"{p}: unsupported MNE file {p.name!r}. Supported MNE formats: "
        "'*-ave.fif', '*-epo.fif', '*-raw.fif', '*_eeg.fif', '*-tfr.h5', '*-psd.h5', '*.vhdr', '*.edf', '*.bdf', '*.stc'."
    )


def read_tabular(
    path: str | Path, *, sheet: str | int | None = 0, time_unit: str | None = None, **kwargs: Any
) -> AnalysisBundle:
    """Load a standard tabular file (``.csv``, ``.tsv``, ``.xlsx``, ``.xls``) into an :class:`brainplot.AnalysisBundle`."""
    import pandas as pd

    from ._readers import tabular

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")
    try:
        df = tabular.load_stats_table(p, sheet=sheet)
    except Exception as exc:
        raise IngestionValidationError(f"{p}: failed to read tabular file: {exc}") from exc

    cols = [str(c) for c in df.columns]
    low_map = {c.strip().lower(): c for c in cols}
    time_col = next((low_map[k] for k in ("time_ms", "time_s", "time", "latency_ms", "latency") if k in low_map), None)
    val_col = next((low_map[k] for k in ("value", "amplitude", "amp", "voltage", "erp") if k in low_map), None)
    ch_col = next((low_map[k] for k in ("channel", "ch", "electrode", "roi", "sensor") if k in low_map), None)
    cond_col = next((low_map[k] for k in ("condition", "cond", "task") if k in low_map), None)

    def _to_ms(raw_times: np.ndarray, col_name: str) -> tuple[np.ndarray, list[str]]:
        t_low = col_name.strip().lower()
        if time_unit is not None:
            unit = time_unit.strip().lower()
        elif t_low.endswith(("_s", "_sec")):
            unit = "s"
        elif t_low.endswith("_ms"):
            unit = "ms"
        else:
            uniq = np.sort(np.unique(raw_times))
            step = float(np.median(np.abs(np.diff(uniq)))) if uniq.size >= 2 else float("inf")
            unit = "s" if (step < 0.25 and bool(np.all(np.abs(raw_times) < 20.0))) else "ms"
        if unit in ("s", "sec", "secs", "second", "seconds"):
            return raw_times * 1000.0, ["time_unit:s->ms(*1000)"]
        return raw_times, []

    # Case 1: Tidy ERP table (time + value columns)
    if time_col is not None and val_col is not None:
        try:
            t_num = pd.to_numeric(df[time_col], errors="raise").to_numpy(dtype=np.float64)
            v_num = pd.to_numeric(df[val_col], errors="raise").to_numpy(dtype=np.float64)
        except Exception as exc:
            raise IngestionValidationError(f"{p}: non-numeric values in {time_col!r}/{val_col!r}: {exc}") from exc
        validate_finite(t_num, f"column {time_col!r}", p)
        validate_finite(v_num, f"column {val_col!r}", p)

        work = df.copy()
        work[time_col] = t_num
        work[val_col] = v_num
        if ch_col is None:
            ch_col = "__channel__"
            work[ch_col] = "ROI"
        if work[ch_col].isna().any():
            raise IngestionValidationError(f"{p}: missing channel labels in column {ch_col!r}.")

        uniq_t_raw = np.sort(np.unique(t_num))
        times_ms, transforms = _to_ms(uniq_t_raw, time_col)
        times_ms = validate_time_axis(times_ms, uniq_t_raw.size, path=p)
        channels = validate_channel_names(list(dict.fromkeys(work[ch_col].astype(str))), path=p)
        sfreq = (
            float(1000.0 / float(np.median(np.diff(times_ms))))
            if times_ms.size >= 2 and float(np.median(np.diff(times_ms))) > 0
            else None
        )

        def _pivot_wave(sub: pd.DataFrame) -> np.ndarray:
            piv = sub.pivot_table(index=ch_col, columns=time_col, values=val_col, aggfunc="mean")
            piv = piv.reindex(index=channels, columns=uniq_t_raw)
            arr = piv.to_numpy(dtype=np.float64)
            validate_finite(arr, "pivoted ERP table", p)
            return arr

        conditions: dict[str, np.ndarray] | None = None
        if cond_col is not None and work[cond_col].nunique(dropna=True) > 1:
            conditions = {}
            for cond_name, sub in work.groupby(cond_col, sort=False):
                conditions[str(cond_name)] = _pivot_wave(sub)
            primary = next(iter(conditions.values()))
        else:
            primary = _pivot_wave(work)

        return AnalysisBundle(
            data=primary,
            ch_names=channels,
            times_ms=times_ms,
            sfreq=sfreq,
            units=PhysicalUnits(voltage_unit="uV", time_unit="ms"),
            conditions=conditions,
            provenance=Provenance(
                source_software="tabular",
                artifact_type="waveforms",
                source_files=make_source_list(p),
                transforms=transforms,
                recomputed=False,
                original_shape=tuple(df.shape),
            ),
            aux={"dataframe": df, "table_layout": "tidy_erp"},
        )

    # Case 2: Wide ERP / time-series table (time column + numeric channel columns)
    if time_col is not None:
        ch_cols = [c for c in cols if c != time_col and pd.api.types.is_numeric_dtype(df[c])]
        if ch_cols:
            try:
                t_raw = pd.to_numeric(df[time_col], errors="raise").to_numpy(dtype=np.float64)
            except Exception as exc:
                raise IngestionValidationError(f"{p}: non-numeric time column {time_col!r}: {exc}") from exc
            validate_finite(t_raw, f"column {time_col!r}", p)
            times_ms, transforms = _to_ms(t_raw, time_col)
            times_ms = validate_time_axis(times_ms, t_raw.size, path=p)
            ch_names = validate_channel_names(ch_cols, path=p)
            arr = df[ch_cols].to_numpy(dtype=np.float64).T
            validate_finite(arr, "wide ERP table", p)
            sfreq = (
                float(1000.0 / float(np.median(np.diff(times_ms))))
                if times_ms.size >= 2 and float(np.median(np.diff(times_ms))) > 0
                else None
            )
            return AnalysisBundle(
                data=arr,
                ch_names=ch_names,
                times_ms=times_ms,
                sfreq=sfreq,
                units=PhysicalUnits(voltage_unit="uV", time_unit="ms"),
                provenance=Provenance(
                    source_software="tabular",
                    artifact_type="waveforms",
                    source_files=make_source_list(p),
                    transforms=transforms,
                    recomputed=False,
                    original_shape=tuple(df.shape),
                ),
                aux={"dataframe": df, "table_layout": "wide_erp"},
            )

    # Case 3: Generic numeric/statistical table (keeps NaN / '.' missing values as NaN and preserves text columns)
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        raise IngestionValidationError(f"{p}: tabular file contains no numeric columns to load.")
    arr = df[num_cols].to_numpy(dtype=np.float64)
    return AnalysisBundle(
        data=arr,
        ch_names=validate_channel_names(num_cols, path=p),
        provenance=Provenance(
            source_software="tabular",
            artifact_type="table",
            source_files=make_source_list(p),
            recomputed=False,
            original_shape=tuple(df.shape),
        ),
        aux={"dataframe": df, "columns": cols, "table_layout": "generic"},
    )


def read_nifti(path: str | Path, **kwargs: Any) -> AnalysisBundle:
    """Load a NIfTI volumetric file (``.nii`` / ``.nii.gz``) into an :class:`brainplot.AnalysisBundle`."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"NIfTI file not found: {p}")
    try:
        import nibabel as nib
    except ModuleNotFoundError as exc:
        raise ImportError(
            "Loading NIfTI (.nii/.nii.gz) files requires nibabel (install with `pip install brainplot[neuro]`)."
        ) from exc
    try:
        img = nib.load(str(p))
        data = np.asarray(img.get_fdata(), dtype=np.float64)
    except Exception as exc:
        raise IngestionValidationError(f"{p}: failed to load NIfTI volume: {exc}") from exc
    if data.ndim < 2:
        raise IngestionValidationError(f"{p}: NIfTI volume must be at least 2-D, got shape {data.shape}.")
    affine = np.asarray(img.affine, dtype=np.float64)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    sform_code = 0
    try:
        _, sform_code = img.header.get_sform(coded=True)
    except Exception:
        sform_code = 0
    space_map = {1: "scanner", 2: "aligned", 3: "talairach", 4: "mni152"}
    coord_space = space_map.get(int(sform_code), "unknown")
    return AnalysisBundle(
        data=data,
        ch_names=[],
        times_ms=None,
        sfreq=None,
        units=PhysicalUnits(voltage_unit="a.u.", time_unit="ms"),
        provenance=Provenance(
            source_software="nifti",
            artifact_type="nifti_volume",
            source_files=make_source_list(p),
            recomputed=False,
            original_shape=tuple(data.shape),
        ),
        aux={
            "nifti_img": img,
            "affine": affine,
            "zooms": zooms,
            "coord_space": coord_space,
        },
    )


def load_analysis(
    path: str | Path,
    *,
    software: str | None = None,
    coords_path: str | Path | None = None,
    header_path: str | Path | None = None,
    fdt_path: str | Path | None = None,
    **kwargs: Any,
) -> AnalysisBundle:
    """Load an external analysis output into a lossless :class:`brainplot.AnalysisBundle`.

    Supports **EEGLAB** (``.set``, ``.fdt``, ``.study``, ``.daterp``, ``.datersp``,
    ``.datspec``), **MNE** (``-ave.fif``, ``-epo.fif``, ``-raw.fif``, ``-tfr.h5``,
    ``-psd.h5``, ``-ica.fif``, ``.stc``, ``.vhdr``, ``.edf``, ``.bdf``),
    **BIDS-EEG** directories, **FieldTrip** (``timelock``, ``raw`` epochs, ``freq``,
    ``stat``, ``source``, ``elec``), **Cartool**, **BESA**, **NIfTI** (``.nii`` /
    ``.nii.gz``), and **tabular** files (``.csv``, ``.tsv``, ``.xlsx``, ``.xls``).

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a file or directory to load.
    software : str or None, optional
        Override automatic format detection (one of ``'bids'``, ``'cartool'``,
        ``'fieldtrip'``, ``'eeglab'``, ``'besa'``, ``'mne'``, ``'nifti'``,
        ``'tabular'``).
    coords_path : str or pathlib.Path or None, optional
        Companion electrode-coordinate file (e.g. ``.xyz``, ``.elp``, FieldTrip
        ``elec.mat``) for formats that store positions separately.
    header_path : str or pathlib.Path or None, optional
        Companion header file (e.g. Cartool ``.eph``) when ``path`` lacks timing.
    fdt_path : str or pathlib.Path or None, optional
        Explicit companion ``.fdt`` binary for EEGLAB ``.set`` files.
    **kwargs
        Reader-specific options forwarded to the selected loader:

        - ``sheet`` (``str | int``): worksheet name or index for Excel tables.
        - ``time_unit`` (``'ms' | 's'``): explicit time-column unit for tables
          (when omitted, columns named ``time`` without a unit are inferred as
          seconds if median step < 0.25 and all ``|t| < 20``).
        - ``group``, ``subject``, ``pattern`` (``str``): filters when loading a
          single recording from an MNE or BIDS directory.
        - ``var_name`` (``str``): variable name inside a FieldTrip ``.mat`` file.
        - ``prefer_trial`` (``bool``): read FieldTrip ``timelock.trial`` instead
          of ``timelock.avg`` when both are present.
        - ``voltage_unit`` (``str``): input voltage unit (default ``'uV'``).
        - ``keep_marked`` (``bool``): keep the epochs that EEGLAB or ERPLAB marked for
          rejection but left in the ``.set`` file (default ``False``).

    Returns
    -------
    AnalysisBundle
        Standardized container whose ``artifact_type`` determines its shape,
        units, and compatible plotting functions:

        - ``'waveforms'`` — ``(n_channels, n_times)`` in µV / ms. Accepted by
          ``bp.erp.*`` (except ``erpimage*``), ``bp.topo.topomap``, and
          ``bp.microstate.gfp``.
        - ``'epochs'`` — ``(n_epochs, n_channels, n_times)`` in µV / ms, with
          per-condition averages in ``bundle.conditions`` (ERPLAB bins grouped
          by bin number using ``EVENTLIST.bdf`` descriptions when present).
          Accepted by ``bp.erp.erpimage``, ``bp.erp.erpimage_waveform``,
          ``bp.ica.topomap_erpimage_psd_variance``, and all waveform figures.
        - ``'tfr'`` — ``(n_channels, n_freqs, n_times)`` or spectrum
          (``aux['measure'] == 'psd'``). Accepted by ``bp.tfr.tfr``,
          ``bp.tfr.tfr_topomap``, ``bp.tfr.waveform_tfr``, and ``bp.tfr.psd``.
        - ``'stats'`` — ``(n_channels, n_times)`` statistic matrix with
          ``mask``/``prob``/``clusters`` in ``aux``. Accepted by
          ``bp.stats.raster``, ``bp.stats.topomap``, and ``bp.stats.raster_topomap``.
        - ``'source'`` — ``(n_sources, n_times)`` or ``(n_sources,)``. Accepted
          by ``bp.source.cortex``, ``bp.source.traces``, ``bp.source.envelope``,
          and ``bp.source.envelope_waveform``.
        - ``'nifti_volume'`` — 3-D volume image. Accepted by ``bp.source.ortho``,
          ``bp.source.slice``, and ``bp.source.glassbrain``.
        - ``'ica'`` — fitted MNE ``ICA`` object. Accepted by ``bp.ica.topomap``
          and ``bp.ica.topomap_erpimage_psd_variance``.
        - ``'templates'`` / ``'segmentation'`` — microstate maps or state labels.
          Accepted by ``bp.microstate.*``.
        - ``'table'`` — generic table (missing values including ``'.'`` kept as
          ``NaN``, text columns preserved in ``bundle.aux['dataframe']``).
          Accepted by ``bp.behavior.*``, ``bp.stats.scatter``,
          ``bp.stats.connectivity``, ``bp.stats.connectogram``,
          ``bp.stats.network``, and ``bp.eye.*`` except ``looks``.

        A ``.set`` file in which MICROSTATELAB stored templates has them in ``bundle.templates``,
        ``{number of states: (n_states, n_channels)}``; ``bundle.info`` is the matching ``mne.Info``.

        Use ``bundle.pick("Cond A", "Cond B")`` to select a subset of named
        conditions from a multi-condition bundle.

    Examples
    --------
    Load an epoched EEGLAB ``.set`` file and plot one curve per condition::

        epochs = bp.load("sub-01_N170.set")
        bp.erp.waveform(epochs.average(by_event_type=True), picks=["PO7", "PO8"])

    Load averages across a folder of people with :func:`brainplot.load`::

        people = bp.load("data/{group}/{subject}-ave.fif")
        bp.erp.waveform(people, hue="condition", split="group", picks=["PO7", "PO8"])

    Load a behavioral or statistical CSV table and pass it to a domain figure::

        tab = bp.load("n170_amplitudes.csv")
        bp.behavior.bar(tab, x="condition", y="n170_uv")
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    report: InspectionReport | None = None
    discovered_bids_files: list[Path] | None = None
    if software is not None:
        resolved_sw = software.strip().lower()
    else:
        # Fast path for filtered BIDS directory loads: avoid full-tree enumeration when
        # subject/session filters are supplied on a BIDS root/subdir.
        if p.is_dir() and ("subject" in kwargs or "session" in kwargs):
            has_bids_marker = (
                (p / "dataset_description.json").is_file() or p.name.startswith(("sub-", "ses-")) or p.name == "eeg"
            )
            if not has_bids_marker:
                try:
                    with os.scandir(p) as it:
                        has_bids_marker = any(
                            e.is_dir() and (e.name.startswith(("sub-", "ses-")) or e.name == "eeg") for e in it
                        )
                except OSError:
                    has_bids_marker = False
            if has_bids_marker:
                sub_f = _normalize_filter(kwargs.get("subject"), "sub")
                ses_f = _normalize_filter(kwargs.get("session"), "ses")
                pruned = _find_all_bids_eeg_files(p, subject=sub_f, session=ses_f)
                if pruned:
                    discovered_bids_files = pruned
                    resolved_sw = "bids"
                else:
                    report = inspect_path(p)
                    resolved_sw = report.software
            else:
                report = inspect_path(p)
                resolved_sw = report.software
        else:
            report = inspect_path(p)
            resolved_sw = report.software
    native = kwargs.pop("_native", False)
    return _dispatch_software_reader(
        resolved_sw,
        p,
        report=report,
        discovered_bids_files=discovered_bids_files,
        coords_path=coords_path,
        header_path=header_path,
        fdt_path=fdt_path,
        native=native,
        kwargs=kwargs,
    )


def _apply_ppt_sizing(disp: Any, ppt: bool) -> Any:
    if not ppt:
        return disp
    # Dynamically hook into brainplot.ppt if available on this branch (PR #8 exports
    # compute_ppt_layout + apply_ppt_figure(fig, layout))
    try:
        from . import ppt as ppt_mod  # type: ignore[attr-defined]

        if hasattr(ppt_mod, "apply_ppt_figure"):
            fig = getattr(disp, "fig", None)
            target = fig if fig is not None else disp
            if hasattr(ppt_mod, "compute_ppt_layout"):
                layout = None
                for layout_args in ((), (1, 1), (target,)):
                    try:
                        layout = ppt_mod.compute_ppt_layout(*layout_args)
                        break
                    except TypeError:
                        continue
                if layout is not None:
                    try:
                        res = ppt_mod.apply_ppt_figure(target, layout)
                        return res if isinstance(res, Display) else disp
                    except TypeError:
                        pass
            res = ppt_mod.apply_ppt_figure(target)
            return res if isinstance(res, Display) else disp
        if hasattr(ppt_mod, "apply_ppt_style"):
            return ppt_mod.apply_ppt_style(disp)
    except Exception:
        pass
    fig = getattr(disp, "fig", None)
    if fig is not None:
        fig.set_size_inches(13.333, 7.5, forward=True)
    return disp


def _validate_builtin_plugin_payload(plugin: str, payload: dict[str, Any]) -> None:
    """Validate required fields for built-in Slide 14 / Slide 15 comparison plugins."""
    missing: list[str] = []

    times_ms = payload.get("times_ms")
    if times_ms is None or np.asarray(times_ms).ndim != 1 or np.asarray(times_ms).size < 2:
        missing.append("times_ms")

    has_info = payload.get("info") is not None
    has_ch_names = bool(payload.get("ch_names"))
    if not has_info and not has_ch_names:
        missing.append("info/ch_names")

    has_subjects_data = payload.get("subjects_data") is not None
    approaches = payload.get("approaches")
    has_approaches = isinstance(approaches, (list, tuple)) and len(approaches) > 0

    if not has_subjects_data:
        if not has_approaches:
            missing.append("approaches")
            if payload.get("templates") is None:
                missing.append("templates")
            if plugin == "templates_gfp":
                if payload.get("gfp") is None:
                    missing.append("gfp")
                if payload.get("labels") is None:
                    missing.append("segmentation")
            elif plugin == "templates_ribbon_share":
                if payload.get("subject_sequences") is None:
                    missing.append("subject_sequences")
                if payload.get("share") is None:
                    missing.append("share")
        else:
            req_keys = (
                ("templates", "gfp", "segmentation")
                if plugin == "templates_gfp"
                else ("templates", "subject_sequences", "share")
            )
            for key in req_keys:
                if any(not isinstance(app, dict) or app.get(key) is None for app in approaches):
                    missing.append(key)

    if missing:
        fields_str = ", ".join(missing)
        raise IngestionValidationError(
            f"Plugin {plugin!r} requires missing field(s): {fields_str}. "
            "Provide a complete microstate bundle (with templates, channel info/montage, and approach data), "
            "or for standalone segmentation bundles use bp.plot(bundle, kind='gfp') or bp.plot(bundle, kind='ribbon')."
        )


_MAX_WAVEFORM_LEGEND_CHANNELS = 8


def _default_erp_kind(bundle: AnalysisBundle, kwargs: dict[str, Any]) -> str:
    """Channels nobody asked for by name, too many for a legend, are one butterfly rather than a colour each."""
    many = np.asarray(bundle.data).shape[-2:-1] > (_MAX_WAVEFORM_LEGEND_CHANNELS,)
    return "butterfly" if many and not {"picks", "by", "labels", "colors"} & kwargs.keys() else "waveform"


_ERP_KINDS = {
    **dict.fromkeys(("topo", "topomap", "single", "row"), ("topo", "topomap")),
    "image": ("erp", "erpimage_waveform"),
    **{k: ("erp", k) for k in (*FIGURES["erp"], "joint", "combo", "topo_grid")},
}


def _spectrum_scale(bundle: AnalysisBundle) -> dict[str, Any]:
    """``unit`` and ``db`` of a loaded spectrum: EEGLAB saves dB, the others power."""
    unit = bundle.units.power_unit
    in_db = str(unit).lower().startswith("db")
    return {"db": not in_db, "unit": None if unit == "power" else unit}


def _plot_erp_bundle(bp: Any, bundle: AnalysisBundle, kind: str | None, ppt: bool, kwargs: dict[str, Any]) -> Display:
    """Averages and epochs; without ``kind=`` every condition is one curve."""
    if bundle.times_ms is None and bundle.artifact_type == "waveforms":
        raise IngestionValidationError(
            "Cannot plot waveforms without a time axis (times_ms is missing). "
            "Pass sfreq= when loading (e.g. load_analysis(path, sfreq=250.0)) or pair a header file such as .eph."
        )
    if kind is None and bundle.conditions and len(bundle.conditions) >= 2:
        kind = "waveform" if "picks" in kwargs else "gfp"
    if kind in _ERP_KINDS:
        domain, figure = _ERP_KINDS[kind]
        return _apply_ppt_sizing(getattr(getattr(bp, domain), figure)(bundle, **kwargs), ppt)
    chosen = kind or _default_erp_kind(bundle, kwargs)
    return _dispatch_erp_bundle(bp, bundle, bundle.to_erp_payload(), chosen, ppt, kwargs)


def _dispatch_erp_bundle(
    bp: Any,
    bundle: AnalysisBundle,
    payload: dict[str, Any],
    chosen: str,
    ppt: bool,
    kwargs: dict[str, Any],
) -> Display:
    """Dispatch waveforms/epochs bundle to ``bp.erp.plot`` with info forwarding and safe legend capping."""
    call_kw = dict(kwargs)
    by_electrode = chosen == "waveform" and call_kw.get("by") == "electrode"
    if by_electrode or chosen in ("butterfly_topomap", "joint", "combo", "topo_grid"):
        if chosen in ("butterfly_topomap", "joint", "combo") and "times" in call_kw and bundle.montage is not None:
            evoked = bundle.to_mne_evoked()
            disp = bp.erp.plot(evoked, kind=chosen, **call_kw)
            return _apply_ppt_sizing(disp, ppt)
        if "info" not in call_kw and payload.get("info") is not None:
            call_kw["info"] = payload["info"]
        call_kw.setdefault("times", payload["times"])
        disp = bp.erp.plot(
            payload["data"],
            kind=chosen,
            unit=payload["unit"],
            **call_kw,
        )
        return _apply_ppt_sizing(disp, ppt)

    data_arr = np.asarray(payload["data"])
    ch_names = payload.get("ch_names") or []
    if chosen == "waveform":
        if "picks" in call_kw:
            if "info" not in call_kw and payload.get("info") is not None:
                call_kw["info"] = payload["info"]
        elif (
            "labels" not in call_kw
            and data_arr.ndim == 2
            and len(ch_names) == data_arr.shape[0]
            and len(ch_names) <= _MAX_WAVEFORM_LEGEND_CHANNELS
        ):
            call_kw["labels"] = list(ch_names)
    disp = bp.erp.plot(
        payload["data"],
        kind=chosen,
        times=payload["times"],
        unit=payload["unit"],
        **call_kw,
    )
    return _apply_ppt_sizing(disp, ppt)


def plot_loaded(
    bundle: AnalysisBundle,
    *,
    kind: str | None = None,
    plugin: str | None = None,
    ppt: bool = False,
    **kwargs: Any,
) -> Display:
    """Route a loaded :class:`brainplot.AnalysisBundle` directly into ``brainplot``'s plotting modules or plugins."""
    import brainplot as bp

    if plugin is not None:
        from . import plugins as plugins_mod

        if hasattr(plugins_mod, "get_plugin"):
            try:
                plugin = plugins_mod.get_plugin(plugin).name  # an old name becomes the current one
            except KeyError as exc:
                registered = (
                    [p.name for p in plugins_mod.list_plugins()] if hasattr(plugins_mod, "list_plugins") else []
                )
                raise IngestionValidationError(f"Unknown plugin {plugin!r}; registered plugins: {registered}.") from exc

        plugin_fn = getattr(plugins_mod, "render_plugin", None) or getattr(plugins_mod, "run_plugin", None)
        if plugin_fn is None:
            raise IngestionValidationError(f"Plugin renderer is unavailable for plugin {plugin!r}.")

        payload = bundle.to_plugin_payload(plugin)
        if plugin in ("templates_gfp", "templates_ribbon_share"):
            _validate_builtin_plugin_payload(plugin, payload)

        result = plugin_fn(plugin, payload, ppt=ppt, **kwargs)
        target_fig = getattr(result, "fig", result)
        if ppt and not getattr(target_fig, "_brainplot_ppt_free_aspect", False):
            return _apply_ppt_sizing(result, ppt)
        return result

    art = bundle.artifact_type

    if art in ("waveforms", "epochs"):
        return _plot_erp_bundle(bp, bundle, kind, ppt, kwargs)

    if art == "tfr":
        ch = kwargs.pop("channel", None)
        payload = bundle.to_tfr_payload(channel=ch)
        chosen = kind or ("psd" if payload["measure"] == "psd" else "tfr")
        if chosen == "psd":
            psd_vals = bundle.aux.get("psd_2d")
            y = psd_vals.mean(axis=0) if psd_vals is not None else payload["data_2d"].mean(axis=-1)
            disp = bp.tfr.plot(payload["freqs"], y, **{"kind": "psd", **_spectrum_scale(bundle), **kwargs})
            return _apply_ppt_sizing(disp, ppt)
        if chosen in ("tfr_topomap", "joint", "topo_grid") or kwargs.get("by") == "electrode":
            tfr_arr = np.asarray(payload["data"], dtype=np.float64)
            if tfr_arr.ndim == 4:
                tfr_arr = tfr_arr.mean(axis=0)
            tfr_kw = dict(kwargs)
            if "info" not in tfr_kw and payload.get("info") is not None:
                tfr_kw["info"] = payload["info"]
            disp = bp.tfr.plot(
                tfr_arr,
                kind=chosen,
                times=payload["times"],
                freqs=payload["freqs"],
                unit=payload["unit"],
                **tfr_kw,
            )
            return _apply_ppt_sizing(disp, ppt)
        disp = bp.tfr.plot(
            payload["data_2d"],
            kind=chosen,
            times=payload["times"],
            freqs=payload["freqs"],
            unit=payload["unit"],
            **kwargs,
        )
        return _apply_ppt_sizing(disp, ppt)

    if art == "stats":
        payload = bundle.to_stats_payload()
        chosen = kind or "raster"
        stat_kw = dict(kwargs)
        if chosen in ("topomap", "cluster_topomap"):
            for meta_key in ("info", "prob", "cluster_ids", "posclusters", "negclusters", "clusters", "conditions"):
                if payload.get(meta_key) is not None and meta_key not in stat_kw:
                    stat_kw[meta_key] = payload[meta_key]
        disp = bp.stats.plot(
            payload["values"],
            kind=chosen,
            times=payload["times"],
            ch_names=payload["channels"],
            mask=payload["sig_mask"],
            statistic=payload["statistic"],
            **stat_kw,
        )
        return _apply_ppt_sizing(disp, ppt)

    if art == "nifti_volume":
        from importlib.util import find_spec

        img = bundle.aux.get("nifti_img")
        if img is None:
            img = bundle.data
            if "affine" not in kwargs and bundle.aux.get("affine") is not None:
                kwargs["affine"] = bundle.aux["affine"]
        chosen = kind or ("ortho" if find_spec("nilearn") is not None else "slice")
        disp = bp.source.plot(img, kind=chosen, **kwargs)
        return _apply_ppt_sizing(disp, ppt)

    if art == "ica":
        ica_obj = bundle.aux.get("ica")
        if ica_obj is None:
            raise IngestionValidationError("Cannot plot ICA bundle: missing 'ica' object in bundle.aux.")
        disp = bp.ica.plot(ica_obj, kind=kind or "auto", **kwargs)
        return _apply_ppt_sizing(disp, ppt)

    if art == "source":
        payload = bundle.to_source_payload()
        arr = np.asarray(payload["data"], dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
            times = np.array([0.0])
        else:
            times = payload["times"] if payload["times"] is not None else np.arange(arr.shape[1], dtype=float)
        if not np.all(np.isfinite(arr)):
            inside = payload.get("inside")
            if inside is not None:
                inside_arr = np.asarray(inside).ravel()
                if inside_arr.shape[0] == arr.shape[0] and (
                    inside_arr.dtype == bool
                    or (np.issubdtype(inside_arr.dtype, np.number) and np.all(np.isin(inside_arr, (0, 1))))
                ):
                    arr = arr[inside_arr.astype(bool)]
            if arr.shape[0] > 0:
                all_nan_rows = np.all(np.isnan(arr), axis=1)
                if np.any(all_nan_rows):
                    arr = arr[~all_nan_rows]
            if arr.shape[0] == 0:
                raise IngestionValidationError(
                    "Cannot plot source data: no finite inside-brain voxels remain after filtering out NaN rows."
                )
            if not np.all(np.isfinite(arr)):
                raise IngestionValidationError(
                    "Cannot plot source data: non-finite values remain in inside-brain source voxels."
                )
        disp = bp.source.plot(arr, kind=kind or "envelope", times=times, **kwargs)
        return _apply_ppt_sizing(disp, ppt)

    if art == "templates":
        payload = bundle.to_microstate_payload()
        centers = payload["centers"]
        state_names = payload["state_names"]
        info = payload["info"]
        if bundle.montage is not None and info is not None:
            topo_kw = dict(kwargs)
            topo_kw.setdefault("labels", state_names)
            topo_kw.setdefault("unit", payload["unit"])
            disp = bp.topo.plot(
                centers,
                info=info,
                by="time",
                **topo_kw,
            )
            return _apply_ppt_sizing(disp, ppt)
        grouped = {sname: centers[idx] for idx, sname in enumerate(state_names)}
        disp = bp.behavior.plot(grouped, kind="bar", x="State", y=f"Amplitude ({payload['unit']})", **kwargs)
        return _apply_ppt_sizing(disp, ppt)

    if art == "segmentation":
        payload = bundle.to_microstate_payload()
        chosen = kind or "ribbon"
        if chosen == "gfp" and payload["gfp"] is not None:
            times = payload["times"] if payload["times"] is not None else np.arange(len(payload["gfp"]), dtype=float)
            disp = bp.microstate.plot(payload["gfp"], kind="gfp", times=times, unit=payload["unit"], **kwargs)
            return _apply_ppt_sizing(disp, ppt)
        labels = [f"S{int(v)}" if int(v) > 0 else "U" for v in payload["labels"]]
        disp = bp.microstate.plot(labels, kind=chosen, times=payload["times"], **kwargs)
        return _apply_ppt_sizing(disp, ppt)

    if art == "montage":
        info = bundle._build_mne_info()
        title = kwargs.pop("title", f"{bundle.software.upper()} Electrode Montage ({len(bundle.ch_names)} ch)")
        if info is not None:
            try:
                topo_kw = dict(kwargs)
                topo_kw.setdefault("unit", "uV")
                topo_kw.setdefault("sensors", True)
                topo_kw.setdefault("names", True)
                topo_kw.setdefault("vlim", (-1.0, 1.0))
                disp = bp.topo.plot(
                    np.zeros(len(bundle.ch_names), dtype=float),
                    info=info,
                    **topo_kw,
                )
                if title:
                    disp.ax.set_title(title)
                return _apply_ppt_sizing(disp, ppt)
            except (ValueError, RuntimeError):
                pass
        pos = np.asarray(bundle.data, dtype=np.float64)
        disp = bp.stats.plot({"x": pos[:, 0], "y": pos[:, 1]}, x="x", y="y", kind="scatter", **kwargs)
        from ._tokens import get_tokens

        ch_fs = get_tokens().typography.font_size
        for i, ch in enumerate(bundle.ch_names):
            disp.ax.text(pos[i, 0], pos[i, 1], f" {ch}", fontsize=ch_fs)
        disp.ax.set_aspect("equal")
        if title:
            disp.ax.set_title(title)
        return _apply_ppt_sizing(disp, ppt)

    if art == "table":
        title = kwargs.pop("title", "Tabular Summary")
        figsize = kwargs.pop("figsize", None)
        df = bundle.aux.get("dataframe")
        if df is not None and ("x" in kwargs or "y" in kwargs):
            disp = bp.behavior.plot(df, kind=kind or "bar", **kwargs)
        else:
            numbers = list(bundle.ch_names)
            cols = list(df.columns) if df is not None else numbers
            words = [c for c in cols if c not in numbers]
            x_hint = min(words, key=lambda c: df[c].nunique()) if words else numbers[0]
            y_hint = next((c for c in numbers if c != x_hint), x_hint)
            raise ValueError(
                f"bp.plot(table) needs explicit columns (table has {cols}). "
                f'Call e.g. bp.behavior.bar(table, x="{x_hint}", y="{y_hint}").'
            )
        if figsize is not None and kwargs.get("ax") is None and kwargs.get("subfig") is None:
            disp.fig.set_size_inches(float(figsize[0]), float(figsize[1]), forward=True)
        if title:
            disp.ax.set_title(title)
        return _apply_ppt_sizing(disp, ppt)

    raise IngestionValidationError(f"Unsupported artifact_type {art!r} in plot_loaded().")
