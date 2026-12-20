"""EEGLAB analysis output reader (``.set``, ``.fdt``, ``.study``, ``.daterp``, ``.datersp``, ``.datspec``).

Supports:
- ``.set`` MATLAB files with either embedded ``data`` or externalized ``.fdt`` float32
  Fortran-order companion binaries (auto-resolved relative to ``.set`` or via ``fdt_path``).
- Full metadata parsing: ``nbchan``, ``pnts``, ``trials``, ``srate``, ``xmin``/``xmax``/``times``,
  and ``chanlocs`` (``labels``, ``X``/``Y``/``Z``, ``theta``/``radius``).
- Continuous 2-D ``(n_channels, n_times)`` and epoched 3-D ``(n_epochs, n_channels, n_times)``
  datasets (with lossless averaged ERP view via ``bundle.to_erp_payload()``).
- Precomputed EEGLAB STUDY files: ``.daterp``, ``.datersp``, ``.datspec``, and ``.study``.
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import numpy as np
from scipy.io import loadmat, whosmat

from .fieldtrip import (
    _field_names,
    _get_field,
    _h5_read_string_dataset,
    _has_field,
    _is_hdf5_mat,
    _mat_str,
    _normalize_matlab_class,
    load_mat_file,
)
from .schema import (
    AnalysisBundle,
    ElectrodeMontage,
    PhysicalUnits,
    Provenance,
    convert_coords_to_m,
    convert_time_to_ms,
    convert_voltage,
    make_source_list,
)
from .validation import (
    IngestionValidationError,
    validate_channel_count,
    validate_channel_names,
    validate_fdt_size,
    validate_finite,
    validate_sfreq,
    validate_time_axis,
)

_EEGLAB_HEAD_RADIUS_M = 0.095


def _scalar_int(val: Any, name: str, path: Path) -> int:
    try:
        v = int(np.asarray(val).item())
    except Exception as exc:
        raise IngestionValidationError(f"{path}: invalid integer field {name!r}: {val!r}.") from exc
    if v <= 0:
        raise IngestionValidationError(f"{path}: {name} must be > 0, got {v}.")
    return v


def _scalar_float(val: Any, name: str, path: Path) -> float:
    try:
        v = float(np.asarray(val).item())
    except Exception as exc:
        raise IngestionValidationError(f"{path}: invalid float field {name!r}: {val!r}.") from exc
    if not np.isfinite(v):
        raise IngestionValidationError(f"{path}: {name} must be finite, got {v!r}.")
    return v


def _parse_chanlocs(
    chanlocs: Any,
    nbchan: int,
    path: Path,
) -> tuple[list[str], ElectrodeMontage | None, list[str]]:
    """Parse EEGLAB chanlocs struct array into channel names and calibrated ElectrodeMontage."""
    if chanlocs is None:
        return [f"E{i + 1}" for i in range(nbchan)], None, []

    if isinstance(chanlocs, np.ndarray):
        items = list(chanlocs.ravel())
    elif isinstance(chanlocs, (list, tuple)):
        items = list(chanlocs)
    else:
        items = [chanlocs]

    if len(items) == 0:
        return [f"E{i + 1}" for i in range(nbchan)], None, []

    validate_channel_count(len(items), nbchan, "EEGLAB chanlocs vs nbchan", path)

    labels: list[str] = []
    xyz_rows: list[list[float]] = []
    has_xyz = True
    polar_rows: list[tuple[float, float]] = []
    has_polar = True

    for idx, ch in enumerate(items):
        lbl = _mat_str(_get_field(ch, "labels", "")) if _has_field(ch, "labels") else ""
        if not lbl:
            raise IngestionValidationError(f"{path}: EEGLAB chanlocs[{idx}] has empty 'labels'.")
        labels.append(lbl)

        # Try 3-D Cartesian (X, Y, Z)
        if _has_field(ch, "X") and _has_field(ch, "Y") and _has_field(ch, "Z"):
            try:
                x = float(np.asarray(_get_field(ch, "X")).item())
                y = float(np.asarray(_get_field(ch, "Y")).item())
                z = float(np.asarray(_get_field(ch, "Z")).item())
                if np.isfinite([x, y, z]).all():
                    xyz_rows.append([x, y, z])
                else:
                    has_xyz = False
            except Exception:
                has_xyz = False
        else:
            has_xyz = False

        # Try 2-D polar (theta, radius)
        if _has_field(ch, "theta") and _has_field(ch, "radius"):
            try:
                th = float(np.asarray(_get_field(ch, "theta")).item())
                rad = float(np.asarray(_get_field(ch, "radius")).item())
                if np.isfinite([th, rad]).all():
                    polar_rows.append((th, rad))
                else:
                    has_polar = False
            except Exception:
                has_polar = False
        else:
            has_polar = False

    ch_names = validate_channel_names(labels, expected_count=nbchan, context="EEGLAB chanlocs.labels", path=path)
    transforms: list[str] = []

    if has_xyz and len(xyz_rows) == nbchan:
        raw_xyz = np.asarray(xyz_rows, dtype=np.float64)
        # EEGLAB X=nose, Y=left, Z=up -> MNE head frame X=right (-Y), Y=nose (X), Z=up (Z)
        head_xyz = np.column_stack([-raw_xyz[:, 1], raw_xyz[:, 0], raw_xyz[:, 2]])
        transforms.append("coord_frame:eeglab_ALS->mne_head_RAS")
        max_norm = float(np.linalg.norm(head_xyz, axis=1).max())
        if max_norm > 1.0:
            pos_m, c_tr = convert_coords_to_m(head_xyz, "mm")
            if c_tr:
                transforms.append(f"{c_tr}(inferred_from_norm={max_norm:g})")
        else:
            pos_m = head_xyz
        montage = ElectrodeMontage(
            ch_names=ch_names,
            positions=pos_m,
            coord_frame="head",
            coord_unit="m",
            is_3d=True,
            sphere_radius_m=float(np.linalg.norm(pos_m, axis=1).max()) if pos_m.size else None,
        )
        return ch_names, montage, transforms

    if has_polar and len(polar_rows) == nbchan:
        # EEGLAB polar: theta in degrees clockwise from nose (+Y), radius in [0, ~0.5]
        pts = []
        for th_deg, rad in polar_rows:
            th = np.deg2rad(th_deg)
            x = rad * np.sin(th) * (_EEGLAB_HEAD_RADIUS_M / 0.5)
            y = rad * np.cos(th) * (_EEGLAB_HEAD_RADIUS_M / 0.5)
            pts.append([x, y])
        pos_2d = np.asarray(pts, dtype=np.float64)
        transforms.append("coord_frame:eeglab_polar->projected_2d_m")
        montage = ElectrodeMontage(
            ch_names=ch_names,
            positions=pos_2d,
            coord_frame="head_2d",
            coord_unit="m",
            is_3d=False,
            sphere_radius_m=_EEGLAB_HEAD_RADIUS_M,
        )
        return ch_names, montage, transforms

    return ch_names, None, transforms


_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")


def _is_contained_in_dir(candidate: Path, base_dir: Path) -> bool:
    """Return True iff *candidate* resolves inside *base_dir* (blocking escaping symlinks)."""
    try:
        return candidate.resolve().is_relative_to(base_dir)
    except (OSError, ValueError):
        return False


def _resolve_fdt_path(set_path: Path, ref_name: str, fdt_path: str | Path | None) -> Path:
    """Resolve companion .fdt path confined to ``set_path.parent``, with sibling fallback for stale absolute paths."""
    if fdt_path is not None:
        return Path(fdt_path)

    base_dir = set_path.parent.resolve()
    ref_str = str(ref_name).strip()
    if not ref_str:
        raise IngestionValidationError(f"{set_path}: empty companion .fdt reference in EEG.data.")

    norm = ref_str.replace("\\", "/")
    is_abs = Path(ref_str).is_absolute() or norm.startswith("/") or bool(_WIN_DRIVE_RE.match(ref_str))
    parts = [seg for seg in norm.split("/") if seg]
    has_traversal = ".." in parts

    if has_traversal:
        raise IngestionValidationError(
            f"{set_path}: companion .fdt reference {ref_name!r} contains disallowed parent traversal ('..')."
        )

    if not is_abs and parts:
        direct = set_path.parent.joinpath(*parts)
        if direct.exists() or direct.is_symlink():
            if not _is_contained_in_dir(direct, base_dir):
                raise IngestionValidationError(
                    f"{set_path}: companion .fdt path {ref_name!r} resolves outside dataset directory {base_dir}."
                )
            if direct.is_file():
                return direct

    # Sibling-basename fallback (supports stale POSIX/Windows absolute paths from another machine)
    basename = norm.rsplit("/", 1)[-1]
    if not basename or basename in (".", "..") or ":" in basename:
        raise IngestionValidationError(
            f"{set_path}: companion .fdt reference {ref_name!r} resolves outside dataset directory {base_dir}."
        )

    sibling = set_path.parent / basename
    if sibling.exists() or sibling.is_symlink():
        if not _is_contained_in_dir(sibling, base_dir):
            raise IngestionValidationError(
                f"{set_path}: companion .fdt path {ref_name!r} resolves outside dataset directory {base_dir}."
            )
        if sibling.is_file():
            return sibling

    if is_abs:
        raise IngestionValidationError(
            f"{set_path}: companion .fdt path {ref_name!r} points outside dataset directory {base_dir} "
            f"and no sibling {basename!r} was found in {set_path.parent}."
        )

    return sibling


def sniff_eeglab_set(path: str | Path) -> dict[str, Any]:
    """Lightweight EEGLAB ``.set`` metadata sniffer that avoids reading external ``.fdt`` binaries."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"EEGLAB path does not exist: {p}")

    fdt_ref: str | None = None
    if _is_hdf5_mat(p):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                f"{p} is a MATLAB v7.3 (HDF5) .set file, which requires 'h5py'. Install it with `pip install h5py`."
            ) from exc
        with h5py.File(p, "r") as fh:
            eeg_grp = fh["EEG"] if ("EEG" in fh and isinstance(fh["EEG"], h5py.Group)) else fh
            keys = {k for k in eeg_grp.keys() if not k.startswith("#")}
            required = {"nbchan", "pnts", "srate"}
            missing = required - keys
            if missing:
                raise IngestionValidationError(
                    f"{p}: EEGLAB .set file is missing required field(s): {sorted(missing)}."
                )
            nbchan = _scalar_int(np.asarray(eeg_grp["nbchan"][()]), "nbchan", p)
            pnts = _scalar_int(np.asarray(eeg_grp["pnts"][()]), "pnts", p)
            trials = _scalar_int(np.asarray(eeg_grp["trials"][()]), "trials", p) if "trials" in keys else 1
            sfreq = validate_sfreq(_scalar_float(np.asarray(eeg_grp["srate"][()]), "srate", p), p)
            if "data" in keys:
                ds = eeg_grp["data"]
                if isinstance(ds, h5py.Dataset) and (
                    _normalize_matlab_class(ds.attrs.get("MATLAB_class")) == "char" or ds.dtype.kind in ("S", "U", "O")
                ):
                    fdt_ref = _h5_read_string_dataset(ds)
    else:
        eeg: Any = None
        try:
            entries = whosmat(p)
        except Exception:
            entries = []
        var_map = {name: mclass for name, _, mclass in entries if not name.startswith("__")}
        if var_map and "EEG" not in var_map:
            # Flat `-struct` `.set` file (native EEGLAB save format): load only metadata variables
            required = {"nbchan", "pnts", "srate"}
            missing = required - set(var_map)
            if missing:
                raise IngestionValidationError(
                    f"{p}: EEGLAB .set file is missing required field(s): {sorted(missing)}."
                )
            vars_to_load = [k for k in ("nbchan", "pnts", "trials", "srate") if k in var_map]
            if var_map.get("data") == "char":
                vars_to_load.append("data")
            eeg = loadmat(p, variable_names=vars_to_load, squeeze_me=True, struct_as_record=False)
        else:
            mat = load_mat_file(p)
            eeg = mat["EEG"] if "EEG" in mat and _field_names(mat["EEG"]) else mat
            fields = _field_names(eeg)
            required = {"nbchan", "pnts", "srate"}
            missing = required - fields
            if missing:
                raise IngestionValidationError(
                    f"{p}: EEGLAB .set file is missing required field(s): {sorted(missing)}."
                )

        nbchan = _scalar_int(_get_field(eeg, "nbchan"), "nbchan", p)
        pnts = _scalar_int(_get_field(eeg, "pnts"), "pnts", p)
        trials = _scalar_int(_get_field(eeg, "trials", 1), "trials", p) if _has_field(eeg, "trials") else 1
        sfreq = validate_sfreq(_scalar_float(_get_field(eeg, "srate"), "srate", p), p)
        if _has_field(eeg, "data"):
            raw_data = _get_field(eeg, "data")
            if isinstance(raw_data, (str, bytes)) or (
                isinstance(raw_data, np.ndarray) and raw_data.dtype.kind in ("U", "S")
            ):
                fdt_ref = _mat_str(raw_data)

    companions: list[str] = []
    if fdt_ref:
        try:
            resolved_fdt = _resolve_fdt_path(p, fdt_ref, None)
        except IngestionValidationError:
            resolved_fdt = None
        if resolved_fdt is not None and resolved_fdt.is_file():
            companions.append(str(resolved_fdt))

    return {
        "software": "eeglab",
        "artifact_type": "epochs" if trials > 1 else "waveforms",
        "n_channels": nbchan,
        "n_times": pnts,
        "trials": trials,
        "sfreq": sfreq,
        "companion_files": companions,
    }


def _read_set(
    path: Path,
    *,
    fdt_path: str | Path | None = None,
    voltage_unit: str = "uV",
) -> AnalysisBundle:
    mat = load_mat_file(path)
    eeg = mat["EEG"] if "EEG" in mat and _field_names(mat["EEG"]) else mat
    fields = _field_names(eeg)
    required = {"nbchan", "pnts", "srate"}
    missing = required - fields
    if missing:
        raise IngestionValidationError(f"{path}: EEGLAB .set file is missing required field(s): {sorted(missing)}.")

    nbchan = _scalar_int(_get_field(eeg, "nbchan"), "nbchan", path)
    pnts = _scalar_int(_get_field(eeg, "pnts"), "pnts", path)
    trials = _scalar_int(_get_field(eeg, "trials", 1), "trials", path) if _has_field(eeg, "trials") else 1
    sfreq = validate_sfreq(_scalar_float(_get_field(eeg, "srate"), "srate", path), path)

    transforms: list[str] = []
    companions: list[str] = []

    ch_names, montage, ch_tr = _parse_chanlocs(
        _get_field(eeg, "chanlocs") if _has_field(eeg, "chanlocs") else None,
        nbchan,
        path,
    )
    transforms.extend(ch_tr)

    # Time axis: EEGLAB `times` is in ms; `xmin` is in seconds.
    # Continuous EEGLAB .set files routinely store empty `EEG.times = []`.
    raw_times_field = _get_field(eeg, "times") if _has_field(eeg, "times") else None
    raw_t = (
        np.asarray(raw_times_field, dtype=np.float64).ravel()
        if raw_times_field is not None
        else np.array([], dtype=np.float64)
    )
    if raw_t.size > 0:
        if raw_t.size == pnts:
            times_ms = validate_time_axis(raw_t, pnts, sfreq=sfreq, path=path)
        else:
            raise IngestionValidationError(f"{path}: EEGLAB times length ({raw_t.size}) disagrees with pnts ({pnts}).")
    else:
        xmin_s = _scalar_float(_get_field(eeg, "xmin", 0.0), "xmin", path) if _has_field(eeg, "xmin") else 0.0
        xmin_ms, t_tr = convert_time_to_ms(np.array([xmin_s]), "s")
        if t_tr:
            transforms.append(t_tr)
        times_ms = float(xmin_ms[0]) + np.arange(pnts, dtype=np.float64) * (1000.0 / sfreq)
        validate_time_axis(times_ms, pnts, sfreq=sfreq, path=path)

    # Data: embedded array OR externalized .fdt companion binary
    if not _has_field(eeg, "data"):
        raise IngestionValidationError(f"{path}: EEGLAB .set file has no 'data' field.")
    raw_data = _get_field(eeg, "data")

    if isinstance(raw_data, (str, bytes)) or (isinstance(raw_data, np.ndarray) and raw_data.dtype.kind in ("U", "S")):
        ref_name = _mat_str(raw_data)
        resolved_fdt = _resolve_fdt_path(path, ref_name, fdt_path)
        validate_fdt_size(resolved_fdt, nbchan, pnts, trials)
        companions.append(str(resolved_fdt))
        flat = np.fromfile(resolved_fdt, dtype="<f4")
        if trials == 1:
            arr = flat.reshape((nbchan, pnts), order="F").astype(np.float64)
            orig_shape = (nbchan, pnts)
        else:
            arr = flat.reshape((nbchan, pnts, trials), order="F").astype(np.float64)
            orig_shape = (nbchan, pnts, trials)
        transforms.append("binary_read:fdt_float32_fortran")
    else:
        arr = np.asarray(raw_data, dtype=np.float64)
        orig_shape = arr.shape
        if trials == 1:
            expected_2d = (nbchan, pnts)
            squeezed_2d = tuple(d for d in expected_2d if d != 1)
            if arr.shape == expected_2d:
                pass
            elif arr.shape == squeezed_2d:
                arr = arr.reshape(expected_2d)
            else:
                raise IngestionValidationError(
                    f"{path}: embedded EEGLAB data shape {arr.shape} disagrees with (nbchan={nbchan}, pnts={pnts})."
                )
        else:
            expected_3d = (nbchan, pnts, trials)
            squeezed_3d = tuple(d for d in expected_3d if d != 1)
            if arr.shape == expected_3d:
                pass
            elif arr.shape == squeezed_3d:
                arr = arr.reshape(expected_3d)
            else:
                raise IngestionValidationError(
                    f"{path}: embedded EEGLAB epoched data shape {arr.shape} disagrees with "
                    f"(nbchan={nbchan}, pnts={pnts}, trials={trials})."
                )

    validate_finite(arr, "EEGLAB data", path)
    scaled, v_tr = convert_voltage(arr, voltage_unit, "uV")
    if v_tr:
        transforms.append(v_tr)

    if trials > 1:
        # Canonical epoched shape: (n_epochs, n_channels, n_times)
        canonical = np.transpose(scaled, (2, 0, 1)).copy()
        transforms.append("transpose:chan_time_trial->trial_chan_time")
        artifact_type = "epochs"
        orig_dimord = "chan_time_trial"
    else:
        canonical = scaled
        artifact_type = "waveforms"
        orig_dimord = "chan_time"

    return AnalysisBundle(
        data=canonical,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        montage=montage,
        aux={
            "setname": _mat_str(_get_field(eeg, "setname", "")) if _has_field(eeg, "setname") else "",
            "trials": trials,
            "nbchan": nbchan,
            "pnts": pnts,
        },
        provenance=Provenance(
            source_software="eeglab",
            artifact_type=artifact_type,
            source_files=make_source_list(path),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=orig_shape,
            original_dimord=orig_dimord,
        ),
    )


def _extract_study_chanlabels(mat: dict[str, Any], n_ch: int, path: Path) -> list[str]:
    for key in ("chanlabels", "labels", "label"):
        if key in mat and mat[key] is not None:
            raw = mat[key]
            items = (
                [_mat_str(raw)]
                if isinstance(raw, (str, bytes))
                else [_mat_str(x) for x in np.asarray(raw, dtype=object).ravel()]
            )
            return validate_channel_names(items, expected_count=n_ch, context=f"EEGLAB {key}", path=path)
    return [f"E{i + 1}" for i in range(n_ch)]


def _read_daterp(path: Path, *, voltage_unit: str = "uV") -> AnalysisBundle:
    """Read an EEGLAB STUDY precomputed ``.daterp`` file."""
    mat = load_mat_file(path)
    if "times" not in mat:
        raise IngestionValidationError(f"{path}: EEGLAB .daterp file is missing 'times'.")
    times_ms = np.asarray(mat["times"], dtype=np.float64).ravel()

    # EEGLAB .daterp stores either `chan1`, `chan2`, ... arrays or an `erp` matrix
    chan_keys = sorted(
        (k for k in mat.keys() if k.lower().startswith("chan") and k[4:].isdigit()),
        key=lambda s: int(s[4:]),
    )
    transforms: list[str] = []
    if chan_keys:
        rows = []
        for ck in chan_keys:
            v = np.asarray(mat[ck], dtype=np.float64)
            if v.ndim == 2:
                # Multiple trials/subjects per channel: average along non-time axis only if needed,
                # or preserve 1-D if already precomputed ERP
                v = v.mean(axis=1) if v.shape[0] == times_ms.size else v.mean(axis=0)
            v = v.ravel()
            if v.size != times_ms.size:
                raise IngestionValidationError(
                    f"{path}: .daterp {ck} length ({v.size}) disagrees with times ({times_ms.size})."
                )
            rows.append(v)
        data = np.vstack(rows)
        orig_shape = data.shape
    elif "erp" in mat:
        data = np.asarray(mat["erp"], dtype=np.float64)
        orig_shape = data.shape
        if data.ndim == 1:
            data = data.reshape(1, -1)
        elif data.ndim != 2:
            raise IngestionValidationError(f"{path}: .daterp 'erp' must be 2-D, got {data.shape}.")
        if data.shape[1] != times_ms.size and data.shape[0] == times_ms.size:
            data = data.T.copy()
            transforms.append("transpose:time_chan->chan_time")
        if data.shape[1] != times_ms.size:
            raise IngestionValidationError(
                f"{path}: .daterp 'erp' shape {data.shape} disagrees with times length ({times_ms.size})."
            )
    else:
        raise IngestionValidationError(f"{path}: .daterp file contains neither 'chan1..N' nor 'erp' arrays.")

    validate_finite(data, "EEGLAB .daterp data", path)
    validate_time_axis(times_ms, data.shape[1], path=path)
    ch_names = _extract_study_chanlabels(mat, data.shape[0], path)
    sfreq = 1000.0 / float(np.median(np.diff(times_ms))) if times_ms.size >= 2 else None
    scaled, v_tr = convert_voltage(data, voltage_unit, "uV")
    if v_tr:
        transforms.append(v_tr)

    aux: dict[str, Any] = {}
    for meta_key in ("condition", "group", "subject", "datatype"):
        if meta_key in mat:
            aux[meta_key] = _mat_str(mat[meta_key])

    return AnalysisBundle(
        data=scaled,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        aux=aux,
        provenance=Provenance(
            source_software="eeglab",
            artifact_type="waveforms",
            source_files=make_source_list(path),
            companion_files=[],
            transforms=transforms,
            recomputed=False,
            original_shape=orig_shape,
            original_dimord="chan_time",
            extra={"study_filetype": "daterp"},
        ),
    )


def _read_datersp(path: Path) -> AnalysisBundle:
    """Read an EEGLAB STUDY precomputed ``.datersp`` time-frequency file."""
    mat = load_mat_file(path)
    if "times" not in mat or "freqs" not in mat:
        raise IngestionValidationError(f"{path}: EEGLAB .datersp file requires 'times' and 'freqs'.")
    times_ms = np.asarray(mat["times"], dtype=np.float64).ravel()
    freqs_hz = np.asarray(mat["freqs"], dtype=np.float64).ravel()
    validate_finite(freqs_hz, "EEGLAB .datersp freqs", path)

    chan_keys = sorted(
        (k for k in mat.keys() if k.lower().startswith("chan") and k.lower().endswith("_ersp")),
        key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or "0"),
    )
    if chan_keys:
        cubes = []
        for ck in chan_keys:
            m = np.asarray(mat[ck], dtype=np.float64)
            if m.shape != (freqs_hz.size, times_ms.size):
                raise IngestionValidationError(
                    f"{path}: .datersp {ck} shape {m.shape} disagrees with (freqs={freqs_hz.size}, times={times_ms.size})."
                )
            cubes.append(m)
        data = np.stack(cubes, axis=0)
    elif "ersp" in mat:
        data = np.asarray(mat["ersp"], dtype=np.float64)
        if data.ndim == 2:
            data = data[np.newaxis, :, :]
        if data.ndim != 3 or data.shape[1:] != (freqs_hz.size, times_ms.size):
            raise IngestionValidationError(
                f"{path}: .datersp 'ersp' shape {data.shape} disagrees with (n_ch, {freqs_hz.size}, {times_ms.size})."
            )
    else:
        raise IngestionValidationError(f"{path}: .datersp file contains neither 'chan*_ersp' nor 'ersp'.")

    validate_finite(data, "EEGLAB .datersp data", path, allow_nan=True)
    validate_time_axis(times_ms, data.shape[2], path=path)
    ch_names = _extract_study_chanlabels(mat, data.shape[0], path)
    return AnalysisBundle(
        data=data,
        ch_names=ch_names,
        times_ms=times_ms,
        freqs_hz=freqs_hz,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m", power_unit="dB"),
        aux={"measure": "power"},
        provenance=Provenance(
            source_software="eeglab",
            artifact_type="tfr",
            source_files=make_source_list(path),
            companion_files=[],
            transforms=[],
            recomputed=False,
            original_shape=data.shape,
            original_dimord="chan_freq_time",
            extra={"study_filetype": "datersp"},
        ),
    )


def _read_datspec(path: Path) -> AnalysisBundle:
    """Read an EEGLAB STUDY precomputed ``.datspec`` spectrum file."""
    mat = load_mat_file(path)
    if "freqs" not in mat:
        raise IngestionValidationError(f"{path}: EEGLAB .datspec file requires 'freqs'.")
    freqs_hz = np.asarray(mat["freqs"], dtype=np.float64).ravel()
    validate_finite(freqs_hz, "EEGLAB .datspec freqs", path)

    chan_keys = sorted(
        (k for k in mat.keys() if k.lower().startswith("chan") and k[4:].isdigit()),
        key=lambda s: int(s[4:]),
    )
    if chan_keys:
        rows = [np.asarray(mat[ck], dtype=np.float64).ravel() for ck in chan_keys]
        if any(r.size != freqs_hz.size for r in rows):
            raise IngestionValidationError(f"{path}: .datspec channel spectrum length disagrees with freqs.")
        data = np.vstack(rows)
    elif "spec" in mat:
        data = np.asarray(mat["spec"], dtype=np.float64)
        if data.ndim == 1:
            data = data.reshape(1, -1)
        if data.ndim != 2 or data.shape[1] != freqs_hz.size:
            raise IngestionValidationError(f"{path}: .datspec 'spec' shape {data.shape} disagrees with freqs.")
    else:
        raise IngestionValidationError(f"{path}: .datspec file contains neither 'chan1..N' nor 'spec'.")

    validate_finite(data, "EEGLAB .datspec data", path)
    ch_names = _extract_study_chanlabels(mat, data.shape[0], path)
    return AnalysisBundle(
        data=data[:, :, np.newaxis],
        ch_names=ch_names,
        times_ms=np.array([0.0]),
        freqs_hz=freqs_hz,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m", power_unit="dB"),
        aux={"measure": "psd", "psd_2d": data},
        provenance=Provenance(
            source_software="eeglab",
            artifact_type="tfr",
            source_files=make_source_list(path),
            companion_files=[],
            transforms=[],
            recomputed=False,
            original_shape=data.shape,
            original_dimord="chan_freq",
            extra={"study_filetype": "datspec"},
        ),
    )


def _read_study(path: Path, *, voltage_unit: str = "uV") -> AnalysisBundle:
    """Read an EEGLAB ``.study`` metadata file and pair with sibling ``.daterp``/``.datersp``/``.set``."""
    mat = load_mat_file(path)
    study = mat["STUDY"] if "STUDY" in mat else mat
    study_name = _mat_str(_get_field(study, "name", path.stem)) if _has_field(study, "name") else path.stem
    daterps = sorted(path.parent.glob("*.daterp"))
    if daterps:
        bundle = _read_daterp(daterps[0], voltage_unit=voltage_unit)
        bundle.provenance.source_files.insert(0, str(path))
        bundle.provenance.extra["study_name"] = study_name
        if len(daterps) > 1:
            conds: dict[str, np.ndarray] = {}
            for dp in daterps:
                sub = _read_daterp(dp, voltage_unit=voltage_unit)
                cname = sub.aux.get("condition") or dp.stem
                conds[str(cname)] = sub.data
                if str(dp) not in bundle.provenance.companion_files and str(dp) not in bundle.provenance.source_files:
                    bundle.provenance.companion_files.append(str(dp))
            bundle.conditions = conds
        return bundle
    datersps = sorted(path.parent.glob("*.datersp"))
    if datersps:
        bundle = _read_datersp(datersps[0])
        bundle.provenance.source_files.insert(0, str(path))
        bundle.provenance.extra["study_name"] = study_name
        return bundle
    sets = sorted(path.parent.glob("*.set"))
    if sets:
        bundle = _read_set(sets[0], voltage_unit=voltage_unit)
        bundle.provenance.source_files.insert(0, str(path))
        bundle.provenance.extra["study_name"] = study_name
        return bundle
    raise IngestionValidationError(
        f"{path}: EEGLAB .study file found no companion .daterp, .datersp, or .set files in {path.parent}."
    )


def read_eeglab(
    path: str | Path,
    *,
    fdt_path: str | Path | None = None,
    voltage_unit: str = "uV",
) -> AnalysisBundle:
    """Unified EEGLAB reader for ``.set``, ``.daterp``, ``.datersp``, ``.datspec``, ``.study``, or directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"EEGLAB path does not exist: {p}")

    if p.is_dir():
        for pattern in ("*.study", "*.daterp", "*.datersp", "*.datspec", "*.set"):
            found = sorted(p.glob(pattern))
            if found:
                p = found[0]
                break
        else:
            raise IngestionValidationError(
                f"{p}: directory contains no recognized EEGLAB files (.set/.study/.daterp/.datersp/.datspec)."
            )

    suf = p.suffix.lower()
    if suf == ".set":
        return _read_set(p, fdt_path=fdt_path, voltage_unit=voltage_unit)
    if suf == ".daterp":
        return _read_daterp(p, voltage_unit=voltage_unit)
    if suf == ".datersp":
        return _read_datersp(p)
    if suf == ".datspec":
        return _read_datspec(p)
    if suf == ".study":
        return _read_study(p, voltage_unit=voltage_unit)
    raise IngestionValidationError(f"{p}: unsupported EEGLAB file extension {suf!r}.")
