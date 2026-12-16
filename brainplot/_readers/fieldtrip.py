"""FieldTrip MATLAB ``.mat`` analysis output reader.

Supports MATLAB v5 ``.mat`` files via ``scipy.io.loadmat`` and MATLAB v7.3 (HDF5)
``.mat`` files via ``h5py`` (raising an actionable ``ImportError`` when a v7.3 file
is encountered without ``h5py`` installed).

Recognized FieldTrip structures:
- ``timelock`` / ERP (``avg`` or ``trial``, ``time``, ``label``, ``fsample``, ``var``, ``dof``)
- ``freq`` / TFR (``powspctrm``, ``freq``, ``time``, ``label``, ``dimord``)
- ``source`` (``avg.pow`` / ``pow``, ``pos``, ``inside``, optional ``time``)
- ``stat`` (``stat``, ``prob``, ``mask``, ``posclusters``/``negclusters``,
  ``posclusterslabelmat``/``negclusterslabelmat``, ``time``, ``label``, ``dimord``)
- ``elec`` / ``grad`` / ``layout`` (``elecpos``/``chanpos``/``pos``, ``label``, ``unit``)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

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
    validate_channel_alignment,
    validate_channel_count,
    validate_channel_names,
    validate_dimord,
    validate_finite,
    validate_sfreq,
    validate_time_axis,
)

_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"


def _is_hdf5_mat(path: Path) -> bool:
    with open(path, "rb") as fh:
        head = fh.read(128)
    return head.startswith(_HDF5_MAGIC) or b"MATLAB 7.3 MAT-file" in head


def _normalize_matlab_class(raw: Any) -> str:
    if isinstance(raw, (bytes, np.bytes_)):
        return raw.decode("utf8", errors="replace").strip()
    if isinstance(raw, np.ndarray) and raw.size == 1:
        return _normalize_matlab_class(raw.item())
    return str(raw).strip() if raw is not None else ""


def _h5_to_python(obj: Any, root: Any) -> Any:
    """Recursively convert an h5py Group/Dataset into plain dicts/arrays/strings."""
    import h5py

    if isinstance(obj, h5py.Group):
        return {k: _h5_to_python(obj[k], root) for k in obj.keys() if not k.startswith("#")}
    if isinstance(obj, h5py.Dataset):
        val = obj[()]
        if obj.dtype == h5py.ref_dtype:
            flat = np.asarray(val).ravel()
            return [_h5_to_python(root[ref], root) for ref in flat]
        if _normalize_matlab_class(obj.attrs.get("MATLAB_class")) == "char":
            arr = np.asarray(val)
            if arr.ndim == 2:
                return "".join(chr(int(c)) for c in arr.T.ravel() if int(c) != 0).strip()
            return "".join(chr(int(c)) for c in arr.ravel() if int(c) != 0).strip()
        arr = np.asarray(val)
        if arr.ndim >= 2:
            # MATLAB HDF5 stores arrays in column-major order (reversed axes in h5py)
            arr = arr.T
        if arr.size == 1:
            return arr.item()
        return arr
    return obj


def load_mat_file(path: str | Path) -> dict[str, Any]:
    """Load MATLAB v5 via scipy.io.loadmat or v7.3 via h5py (graceful actionable error if missing)."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: MATLAB .mat file not found.")
    if _is_hdf5_mat(p):
        try:
            import h5py
        except ImportError as exc:
            raise ImportError(
                f"{p} is a MATLAB v7.3 (HDF5) .mat file, which requires 'h5py'. "
                "Install it with `pip install h5py` or re-save the FieldTrip struct with `save(..., '-v7')`."
            ) from exc
        with h5py.File(p, "r") as fh:
            return {k: _h5_to_python(fh[k], fh) for k in fh.keys() if not k.startswith("#")}
    try:
        raw = loadmat(p, squeeze_me=True, struct_as_record=False)
    except NotImplementedError as exc:
        raise ImportError(
            f"{p} appears to be a MATLAB v7.3 (HDF5) .mat file. Install 'h5py' (`pip install h5py`) to read it."
        ) from exc
    except Exception as exc:
        raise IngestionValidationError(f"{p}: failed to parse MATLAB .mat file: {exc}") from exc
    return {k: v for k, v in raw.items() if not k.startswith("__")}


def _has_field(obj: Any, name: str) -> bool:
    if isinstance(obj, dict):
        return name in obj
    return hasattr(obj, name)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _field_names(obj: Any) -> set[str]:
    if isinstance(obj, dict):
        return set(obj.keys())
    if hasattr(obj, "_fieldnames"):
        return set(obj._fieldnames)
    return set()


def _mat_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf8", errors="replace").strip()
    if isinstance(val, np.ndarray) and val.size == 1:
        return _mat_str(val.item())
    return str(val).strip()


def _mat_str_list(val: Any, *, context: str, path: Path) -> list[str]:
    if val is None:
        raise IngestionValidationError(f"{path}: missing {context}.")
    if isinstance(val, (str, bytes)):
        return validate_channel_names([_mat_str(val)], context=context, path=path)
    arr = np.asarray(val, dtype=object).ravel()
    names = [_mat_str(item) for item in arr]
    return validate_channel_names(names, context=context, path=path)


def _mat_1d_float(val: Any, name: str, path: Path) -> np.ndarray:
    arr = np.asarray(val, dtype=np.float64)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim > 1:
        arr = arr.squeeze()
        if arr.ndim != 1:
            raise IngestionValidationError(f"{path}: {name} must be 1-D, got shape {arr.shape}.")
    validate_finite(arr, name, path)
    return arr


def _extract_struct(mat_dict: dict[str, Any], path: Path, var_name: str | None = None) -> tuple[str, Any]:
    if not mat_dict:
        raise IngestionValidationError(f"{path}: MATLAB .mat file contains no variables.")
    if var_name is not None:
        if var_name not in mat_dict:
            raise IngestionValidationError(
                f"{path}: variable {var_name!r} not found in .mat file (available: {sorted(mat_dict)})."
            )
        return var_name, mat_dict[var_name]

    # Prefer the first struct-like variable matching FieldTrip fields
    ft_keys = {"avg", "trial", "powspctrm", "stat", "pos", "elecpos", "chanpos", "label", "dimord"}
    candidates = []
    for k, v in mat_dict.items():
        fields = _field_names(v)
        if fields & ft_keys:
            candidates.append((len(fields & ft_keys), k, v))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, name, obj = candidates[0]
        return name, obj

    # Top-level flat fields saved with `save(..., '-struct', 'ft_obj')`
    if set(mat_dict.keys()) & ft_keys:
        return "<root>", mat_dict

    raise IngestionValidationError(
        f"{path}: no recognizable FieldTrip structure found (variables: {sorted(mat_dict)})."
    )


def _parse_elec_struct(
    elec: Any,
    path: Path,
    *,
    default_unit: str = "m",
) -> tuple[ElectrodeMontage, list[str]]:
    fields = _field_names(elec)
    pos_key = next((k for k in ("elecpos", "chanpos", "pos", "pnt") if k in fields), None)
    if pos_key is None or "label" not in fields:
        raise IngestionValidationError(
            f"{path}: FieldTrip sensor struct requires 'label' and one of 'elecpos'/'chanpos'/'pos'."
        )
    labels = _mat_str_list(_get_field(elec, "label"), context="FieldTrip elec.label", path=path)
    pos = np.asarray(_get_field(elec, pos_key), dtype=np.float64)
    if len(labels) == 1 and pos.ndim == 1 and pos.shape[0] in (2, 3):
        pos = pos.reshape(1, -1)
    if pos.ndim != 2 or pos.shape[1] not in (2, 3):
        raise IngestionValidationError(
            f"{path}: FieldTrip {pos_key} must have shape (n_channels, 2|3), got {tuple(pos.shape)}."
        )
    validate_channel_count(pos.shape[0], len(labels), f"FieldTrip {pos_key} vs label", path)
    validate_finite(pos, f"FieldTrip {pos_key}", path)

    raw_unit = _mat_str(_get_field(elec, "unit", default_unit)) if _has_field(elec, "unit") else default_unit
    pos_m, tr = convert_coords_to_m(pos, raw_unit)
    transforms = [tr] if tr else []
    coord_frame = _mat_str(_get_field(elec, "coordsys", "head")) if _has_field(elec, "coordsys") else "head"
    radius_m = float(np.linalg.norm(pos_m, axis=1).max()) if pos_m.size else None
    return (
        ElectrodeMontage(
            ch_names=labels,
            positions=pos_m,
            coord_frame=coord_frame,
            coord_unit="m",
            is_3d=pos_m.shape[1] == 3,
            sphere_radius_m=radius_m,
        ),
        transforms,
    )


def _extract_clusters(raw_clusters: Any) -> list[dict[str, Any]]:
    if raw_clusters is None:
        return []
    items = raw_clusters if isinstance(raw_clusters, (list, tuple, np.ndarray)) else [raw_clusters]
    out: list[dict[str, Any]] = []
    for item in np.asarray(items, dtype=object).ravel():
        fields = _field_names(item)
        if not fields:
            continue
        entry: dict[str, Any] = {}
        for k in ("prob", "clusterstat", "stddev", "cirange"):
            if k in fields:
                val = _get_field(item, k)
                try:
                    entry[k] = float(np.asarray(val).item())
                except Exception:
                    entry[k] = val
        if entry:
            out.append(entry)
    return out


def _restore_squeezed_dimord_axes(
    arr: np.ndarray,
    dims: list[str],
    dim_sizes: dict[str, int],
) -> np.ndarray:
    """Restore singleton axes dropped by scipy.io.loadmat(squeeze_me=True) when metadata is exact."""
    if arr.ndim >= len(dims):
        return arr
    singleton_indices = [i for i, d in enumerate(dims) if dim_sizes.get(d) == 1]
    if not singleton_indices:
        return arr
    kept_dims = [d for i, d in enumerate(dims) if i not in singleton_indices]
    if arr.ndim != len(kept_dims):
        return arr
    for axis_len, d in zip(arr.shape, kept_dims):
        if d in dim_sizes and axis_len != dim_sizes[d]:
            return arr
    restored = arr
    for idx in singleton_indices:
        restored = np.expand_dims(restored, axis=idx)
    return restored


def _align_axes(
    arr: np.ndarray,
    dims: list[str],
    target_order: list[str],
    *,
    path: Path,
) -> tuple[np.ndarray, str | None]:
    """Align array axes strictly according to FieldTrip dimord without guessing."""
    # Map rpt/subj synonyms to a common 'rpt' slot when matching
    alias = {"subj": "rpt", "rpttap": "rpt"}
    norm_dims = [alias.get(d, d) for d in dims]
    if set(norm_dims) != set(target_order):
        raise IngestionValidationError(
            f"{path}: FieldTrip dimord {'_'.join(dims)!r} does not match expected axes {target_order}."
        )
    perm = [norm_dims.index(ax) for ax in target_order]
    if perm == list(range(len(perm))):
        return arr, None
    return np.transpose(arr, perm).copy(), f"transpose:{'_'.join(dims)}->{'_'.join(target_order)}"


def _detect_ft_type(struct: Any) -> str:
    fields = _field_names(struct)
    if "stat" in fields:
        return "stat"
    if "powspctrm" in fields and "freq" in fields:
        return "freq"
    if "pos" in fields and (
        "pow" in fields or (_has_field(struct, "avg") and _has_field(_get_field(struct, "avg"), "pow"))
    ):
        return "source"
    if ("avg" in fields or "trial" in fields) and "time" in fields and "label" in fields:
        return "timelock"
    if ({"elecpos", "chanpos", "pos", "pnt"} & fields) and "label" in fields:
        return "elec"
    return "unknown"


def sniff_fieldtrip_mat(path: str | Path) -> dict[str, Any]:
    """Lightweight FieldTrip .mat sniffer used by ``inspect_path``."""
    p = Path(path)
    if _is_hdf5_mat(p):
        try:
            mat = load_mat_file(p)
        except ImportError:
            return {"software": "fieldtrip", "artifact_type": "unknown", "mat_version": "v7.3_hdf5"}
    else:
        mat = load_mat_file(p)
    var_name, struct = _extract_struct(mat, p)
    ft_type = _detect_ft_type(struct)
    artifact_map = {
        "timelock": "waveforms" if _has_field(struct, "avg") else "epochs",
        "freq": "tfr",
        "source": "source",
        "stat": "stats",
        "elec": "montage",
    }
    return {
        "software": "fieldtrip",
        "var_name": var_name,
        "ft_type": ft_type,
        "artifact_type": artifact_map.get(ft_type, "unknown"),
        "dimord": _mat_str(_get_field(struct, "dimord")) if _has_field(struct, "dimord") else None,
    }


def read_fieldtrip(
    path: str | Path,
    *,
    var_name: str | None = None,
    coords_path: str | Path | None = None,
    voltage_unit: str = "uV",
    prefer_trial: bool = False,
) -> AnalysisBundle:
    """Read a FieldTrip ``.mat`` structure (timelock, freq, source, stat, or elec/grad)."""
    p = Path(path)
    mat = load_mat_file(p)
    vname, struct = _extract_struct(mat, p, var_name=var_name)
    ft_type = _detect_ft_type(struct)
    if ft_type == "unknown":
        raise IngestionValidationError(
            f"{p}: variable {vname!r} does not match a supported FieldTrip structure "
            "(timelock, freq, source, stat, or elec/grad)."
        )

    transforms: list[str] = []
    companions: list[str] = []
    montage: ElectrodeMontage | None = None

    # Embedded elec/grad struct if present
    for sensor_key in ("elec", "grad"):
        if _has_field(struct, sensor_key) and ft_type != "elec":
            emb_montage, emb_tr = _parse_elec_struct(_get_field(struct, sensor_key), p)
            montage = emb_montage
            transforms.extend(emb_tr)
            break

    # Explicit companion elec .mat file
    if coords_path is not None:
        cp = Path(coords_path)
        cmat = load_mat_file(cp)
        _, cstruct = _extract_struct(cmat, cp)
        montage, comp_tr = _parse_elec_struct(cstruct, cp)
        transforms.extend(comp_tr)
        companions.append(str(cp))

    # --- 1. Sensor montage (elec / grad / layout) ---
    if ft_type == "elec":
        elec_montage, elec_tr = _parse_elec_struct(struct, p)
        transforms.extend(elec_tr)
        return AnalysisBundle(
            data=elec_montage.positions.copy(),
            ch_names=list(elec_montage.ch_names),
            times_ms=None,
            sfreq=None,
            units=PhysicalUnits(voltage_unit=voltage_unit, time_unit="ms", coord_unit="m"),
            montage=elec_montage,
            provenance=Provenance(
                source_software="fieldtrip",
                artifact_type="montage",
                source_files=make_source_list(p),
                companion_files=companions,
                transforms=transforms,
                recomputed=False,
                original_shape=elec_montage.positions.shape,
                extra={"var_name": vname, "ft_type": ft_type},
            ),
        )

    # --- 2. Source estimate (source) ---
    if ft_type == "source":
        pos = np.asarray(_get_field(struct, "pos"), dtype=np.float64)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise IngestionValidationError(
                f"{p}: FieldTrip source.pos must have shape (n_sources, 3), got {pos.shape}."
            )
        validate_finite(pos, "source.pos", p)
        unit_str = _mat_str(_get_field(struct, "unit", "m")) if _has_field(struct, "unit") else "m"
        pos_m, coord_tr = convert_coords_to_m(pos, unit_str)
        if coord_tr:
            transforms.append(coord_tr)

        raw_pow = (
            _get_field(_get_field(struct, "avg"), "pow")
            if _has_field(struct, "avg") and _has_field(_get_field(struct, "avg"), "pow")
            else _get_field(struct, "pow")
        )
        pow_arr = np.asarray(raw_pow, dtype=np.float64)
        validate_finite(pow_arr, "source.pow", p, allow_nan=True)
        orig_shape = pow_arr.shape
        if pow_arr.ndim == 1:
            if pow_arr.shape[0] != pos_m.shape[0]:
                raise IngestionValidationError(
                    f"{p}: source.pow length ({pow_arr.shape[0]}) disagrees with source.pos rows ({pos_m.shape[0]})."
                )
        elif pow_arr.ndim == 2:
            if pow_arr.shape[0] != pos_m.shape[0]:
                raise IngestionValidationError(
                    f"{p}: source.pow rows ({pow_arr.shape[0]}) disagree with source.pos rows ({pos_m.shape[0]})."
                )
        else:
            raise IngestionValidationError(f"{p}: unsupported source.pow dimensionality {pow_arr.ndim}.")

        times_ms: np.ndarray | None = None
        if _has_field(struct, "time"):
            t_raw = _mat_1d_float(_get_field(struct, "time"), "source.time", p)
            times_ms, t_tr = convert_time_to_ms(t_raw, "s")
            if t_tr:
                transforms.append(t_tr)
            if pow_arr.ndim == 2:
                validate_time_axis(times_ms, pow_arr.shape[1], path=p)

        inside = np.asarray(_get_field(struct, "inside"), dtype=bool).ravel() if _has_field(struct, "inside") else None
        return AnalysisBundle(
            data=pow_arr,
            ch_names=[],
            times_ms=times_ms,
            sfreq=None,
            units=PhysicalUnits(voltage_unit=voltage_unit, time_unit="ms", coord_unit="m"),
            aux={"pos": pos_m, "inside": inside},
            provenance=Provenance(
                source_software="fieldtrip",
                artifact_type="source",
                source_files=make_source_list(p),
                companion_files=companions,
                transforms=transforms,
                recomputed=False,
                original_shape=orig_shape,
                original_dimord=_mat_str(_get_field(struct, "dimord")) if _has_field(struct, "dimord") else None,
                extra={"var_name": vname, "ft_type": ft_type},
            ),
        )

    # All remaining types (timelock, freq, stat) require `label`
    ch_names = _mat_str_list(_get_field(struct, "label"), context="FieldTrip label", path=p)
    if montage is not None:
        validate_channel_alignment(ch_names, montage.ch_names, p, coords_path or p)

    has_time = _has_field(struct, "time") and _get_field(struct, "time") is not None
    times_ms: np.ndarray | None = None
    if has_time:
        t_sec = _mat_1d_float(_get_field(struct, "time"), "FieldTrip time", p)
        times_ms, t_tr = convert_time_to_ms(t_sec, "s")
        if t_tr:
            transforms.append(t_tr)
    elif ft_type != "freq":
        raise IngestionValidationError(f"{p}: FieldTrip {ft_type} struct is missing required 'time' field.")

    sfreq: float | None = None
    if _has_field(struct, "fsample"):
        sfreq = validate_sfreq(float(np.asarray(_get_field(struct, "fsample")).item()), p)
    elif times_ms is not None and times_ms.size >= 2:
        dt = float(np.median(np.diff(times_ms)))
        if dt > 0:
            sfreq = 1000.0 / dt

    # --- 3. Timelock / ERP ---
    if ft_type == "timelock":
        assert times_ms is not None
        use_trial = (prefer_trial and _has_field(struct, "trial")) or not _has_field(struct, "avg")
        field_key = "trial" if use_trial else "avg"
        arr = np.asarray(_get_field(struct, field_key), dtype=np.float64)
        validate_finite(arr, f"timelock.{field_key}", p)
        orig_shape = arr.shape
        dimord = (
            _mat_str(_get_field(struct, "dimord"))
            if _has_field(struct, "dimord")
            else ("rpt_chan_time" if arr.ndim == 3 else "chan_time")
        )
        raw_dims = [d.strip().lower() for d in dimord.strip().split("_") if d.strip()]
        effective_dimord = dimord
        effective_dims = raw_dims
        # Standard ft_timelockanalysis(keeptrials='yes') stores both 2-D `avg` and 3-D `trial`
        # with dimord='rpt_chan_time' (or subj/rpttap). Strip the repetition axis for `avg` only
        # when `trial` is actually present in the struct.
        if field_key == "avg" and _has_field(struct, "trial") and len(raw_dims) == 3 and arr.ndim <= 2:
            rep_dims = [d for d in raw_dims if d in ("rpt", "subj", "rpttap")]
            if len(rep_dims) == 1:
                effective_dims = [d for d in raw_dims if d not in ("rpt", "subj", "rpttap")]
                effective_dimord = "_".join(effective_dims)

        if field_key == "avg" and any(d in ("rpt", "subj", "rpttap") for d in effective_dims):
            raise IngestionValidationError(
                f"{p}: FieldTrip timelock.avg cannot have repetition dimord {dimord!r} without a 'trial' field."
            )

        arr = _restore_squeezed_dimord_axes(arr, effective_dims, {"chan": len(ch_names), "time": times_ms.size})
        pre_transpose_shape = arr.shape
        dims = validate_dimord(arr, effective_dimord, p)
        target = ["rpt", "chan", "time"] if arr.ndim == 3 else ["chan", "time"]
        aligned, tr = _align_axes(arr, dims, target, path=p)
        if tr:
            transforms.append(tr)

        ch_axis = 1 if aligned.ndim == 3 else 0
        t_axis = 2 if aligned.ndim == 3 else 1
        validate_channel_count(aligned.shape[ch_axis], len(ch_names), f"timelock.{field_key} vs label", p)
        validate_time_axis(times_ms, aligned.shape[t_axis], sfreq=sfreq, path=p)

        scaled, v_tr = convert_voltage(aligned, voltage_unit, "uV")
        if v_tr:
            transforms.append(v_tr)

        aux: dict[str, Any] = {}
        for aux_key in ("var", "dof"):
            if _has_field(struct, aux_key):
                aux_arr = np.asarray(_get_field(struct, aux_key), dtype=np.float64)
                if aligned.ndim == 2:
                    aux_arr = _restore_squeezed_dimord_axes(
                        aux_arr, dims, {"chan": len(ch_names), "time": times_ms.size}
                    )
                    if aux_arr.shape == pre_transpose_shape and tr is not None:
                        aux_arr, _ = _align_axes(aux_arr, dims, target, path=p)
                else:
                    dims_2d = [d for d in dims if d not in ("rpt", "subj", "rpttap")]
                    if len(dims_2d) == 2:
                        aux_arr = _restore_squeezed_dimord_axes(
                            aux_arr, dims_2d, {"chan": len(ch_names), "time": times_ms.size}
                        )
                        if (
                            aux_arr.ndim == 2
                            and dims_2d == ["time", "chan"]
                            and aux_arr.shape == (times_ms.size, len(ch_names))
                        ):
                            aux_arr, _ = _align_axes(aux_arr, dims_2d, ["chan", "time"], path=p)
                aux[aux_key] = aux_arr

        return AnalysisBundle(
            data=scaled,
            ch_names=ch_names,
            times_ms=times_ms,
            sfreq=sfreq,
            units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
            montage=montage,
            aux=aux,
            provenance=Provenance(
                source_software="fieldtrip",
                artifact_type="epochs" if aligned.ndim == 3 else "waveforms",
                source_files=make_source_list(p),
                companion_files=companions,
                transforms=transforms,
                recomputed=False,
                original_shape=orig_shape,
                original_dimord=dimord,
                extra={"var_name": vname, "ft_type": ft_type, "field": field_key},
            ),
        )

    # --- 4. Freq / TFR or PSD ---
    if ft_type == "freq":
        arr = np.asarray(_get_field(struct, "powspctrm"), dtype=np.float64)
        validate_finite(arr, "freq.powspctrm", p, allow_nan=True)
        orig_shape = arr.shape
        freqs_hz = _mat_1d_float(_get_field(struct, "freq"), "freq.freq", p)
        if not _has_field(struct, "dimord"):
            raise IngestionValidationError(f"{p}: FieldTrip freq struct requires explicit 'dimord'.")
        dimord = _mat_str(_get_field(struct, "dimord"))
        raw_dims = [d.strip().lower() for d in dimord.strip().split("_") if d.strip()]

        # PSD without time axis (e.g., chan_freq, freq_chan, rpt_chan_freq)
        if "time" not in raw_dims:
            arr = _restore_squeezed_dimord_axes(arr, raw_dims, {"chan": len(ch_names), "freq": freqs_hz.size})
            dims = validate_dimord(arr, dimord, p)
            target = ["rpt", "chan", "freq"] if arr.ndim == 3 else ["chan", "freq"]
            aligned, tr = _align_axes(arr, dims, target, path=p)
            if tr:
                transforms.append(tr)
            ch_axis = 1 if aligned.ndim == 3 else 0
            f_axis = 2 if aligned.ndim == 3 else 1
            validate_channel_count(aligned.shape[ch_axis], len(ch_names), "freq.powspctrm vs label", p)
            if aligned.shape[f_axis] != freqs_hz.size:
                raise IngestionValidationError(
                    f"{p}: freq.powspctrm frequency axis ({aligned.shape[f_axis]}) "
                    f"disagrees with freq ({freqs_hz.size})."
                )
            psd_2d = aligned.mean(axis=0) if aligned.ndim == 3 else aligned
            return AnalysisBundle(
                data=aligned[..., np.newaxis],
                ch_names=ch_names,
                times_ms=np.array([0.0]),
                freqs_hz=freqs_hz,
                sfreq=sfreq,
                units=PhysicalUnits(voltage_unit=voltage_unit, time_unit="ms", coord_unit="m", power_unit="power"),
                montage=montage,
                aux={"measure": "psd", "psd_2d": psd_2d},
                provenance=Provenance(
                    source_software="fieldtrip",
                    artifact_type="tfr",
                    source_files=make_source_list(p),
                    companion_files=companions,
                    transforms=transforms,
                    recomputed=False,
                    original_shape=orig_shape,
                    original_dimord=dimord,
                    extra={"var_name": vname, "ft_type": ft_type},
                ),
            )

        if times_ms is None:
            raise IngestionValidationError(
                f"{p}: FieldTrip freq struct with dimord {dimord!r} is missing required 'time' field."
            )
        arr = _restore_squeezed_dimord_axes(
            arr, raw_dims, {"chan": len(ch_names), "freq": freqs_hz.size, "time": times_ms.size}
        )
        dims = validate_dimord(arr, dimord, p)
        target = ["rpt", "chan", "freq", "time"] if arr.ndim == 4 else ["chan", "freq", "time"]
        aligned, tr = _align_axes(arr, dims, target, path=p)
        if tr:
            transforms.append(tr)

        ch_axis = 1 if aligned.ndim == 4 else 0
        f_axis = 2 if aligned.ndim == 4 else 1
        t_axis = 3 if aligned.ndim == 4 else 2
        validate_channel_count(aligned.shape[ch_axis], len(ch_names), "freq.powspctrm vs label", p)
        if aligned.shape[f_axis] != freqs_hz.size:
            raise IngestionValidationError(
                f"{p}: freq.powspctrm frequency axis ({aligned.shape[f_axis]}) disagrees with freq ({freqs_hz.size})."
            )
        validate_time_axis(times_ms, aligned.shape[t_axis], path=p)

        return AnalysisBundle(
            data=aligned,
            ch_names=ch_names,
            times_ms=times_ms,
            freqs_hz=freqs_hz,
            sfreq=sfreq,
            units=PhysicalUnits(voltage_unit=voltage_unit, time_unit="ms", coord_unit="m", power_unit="power"),
            montage=montage,
            aux={"measure": "power"},
            provenance=Provenance(
                source_software="fieldtrip",
                artifact_type="tfr",
                source_files=make_source_list(p),
                companion_files=companions,
                transforms=transforms,
                recomputed=False,
                original_shape=orig_shape,
                original_dimord=dimord,
                extra={"var_name": vname, "ft_type": ft_type},
            ),
        )

    # --- 5. Stat (cluster permutation / t-map / F-map) ---
    assert times_ms is not None
    arr = np.asarray(_get_field(struct, "stat"), dtype=np.float64)
    validate_finite(arr, "stat.stat", p, allow_nan=True)
    orig_shape = arr.shape
    dimord = _mat_str(_get_field(struct, "dimord")) if _has_field(struct, "dimord") else "chan_time"
    raw_dims = [d.strip().lower() for d in dimord.strip().split("_") if d.strip()]
    arr = _restore_squeezed_dimord_axes(arr, raw_dims, {"chan": len(ch_names), "time": times_ms.size})
    pre_transpose_shape = arr.shape
    dims = validate_dimord(arr, dimord, p)
    aligned, tr = _align_axes(arr, dims, ["chan", "time"], path=p)
    if tr:
        transforms.append(tr)
    validate_channel_count(aligned.shape[0], len(ch_names), "stat.stat vs label", p)
    validate_time_axis(times_ms, aligned.shape[1], sfreq=sfreq, path=p)

    def _align_optional_2d(key: str, dtype: Any) -> np.ndarray | None:
        if not _has_field(struct, key):
            return None
        val = np.asarray(_get_field(struct, key), dtype=dtype)
        val = _restore_squeezed_dimord_axes(val, dims, {"chan": len(ch_names), "time": times_ms.size})
        if val.shape == pre_transpose_shape and tr is not None:
            val, _ = _align_axes(val, dims, ["chan", "time"], path=p)
        if val.shape != aligned.shape:
            raise IngestionValidationError(
                f"{p}: stat.{key} shape {val.shape} disagrees with stat.stat shape {aligned.shape}."
            )
        return val

    prob = _align_optional_2d("prob", np.float64)
    sig_mask = _align_optional_2d("mask", bool)
    pos_lmat = _align_optional_2d("posclusterslabelmat", int)
    neg_lmat = _align_optional_2d("negclusterslabelmat", int)
    posclusters = _extract_clusters(_get_field(struct, "posclusters")) if _has_field(struct, "posclusters") else []
    negclusters = _extract_clusters(_get_field(struct, "negclusters")) if _has_field(struct, "negclusters") else []

    aux_stat: dict[str, Any] = {
        "prob": prob,
        "sig_mask": sig_mask,
        "posclusters": posclusters,
        "negclusters": negclusters,
        "posclusterslabelmat": pos_lmat,
        "negclusterslabelmat": neg_lmat,
        "statistic": _mat_str(_get_field(struct, "statistic", "t")) if _has_field(struct, "statistic") else "t",
    }
    return AnalysisBundle(
        data=aligned,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=sfreq,
        units=PhysicalUnits(voltage_unit=voltage_unit, time_unit="ms", coord_unit="m", stat_unit=aux_stat["statistic"]),
        montage=montage,
        aux=aux_stat,
        provenance=Provenance(
            source_software="fieldtrip",
            artifact_type="stats",
            source_files=make_source_list(p),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=orig_shape,
            original_dimord=dimord,
            extra={"var_name": vname, "ft_type": ft_type},
        ),
    )
