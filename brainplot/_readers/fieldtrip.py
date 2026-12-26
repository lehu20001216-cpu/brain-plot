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

import math
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat, whosmat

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
_FT_CANDIDATE_KEYS = frozenset({"avg", "trial", "powspctrm", "stat", "pos", "elecpos", "chanpos", "label", "dimord"})
_MAT_V5_HEADER_LIMIT = 65536
_MI_INT8 = 1
_MI_UINT8 = 2
_MI_UINT16 = 4
_MI_INT32 = 5
_MI_UINT32 = 6
_MI_MATRIX = 14
_MI_COMPRESSED = 15
_MI_UTF8 = 16
_MI_UTF16 = 17
_MX_STRUCT_CLASS = 2
_MX_CHAR_CLASS = 4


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
        if obj.attrs.get("MATLAB_empty"):
            return np.empty(0)  # what is stored is the size, such as [0, 0]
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


def _as_real_float64(
    val: Any,
    name: str,
    path: Path,
    *,
    allow_nan: bool = False,
) -> np.ndarray:
    """Validate that a FieldTrip array is real/finite before converting to float64."""
    raw = np.asarray(val)
    if raw.dtype.names and set(raw.dtype.names) >= {"real", "imag"}:
        raw = raw["real"] + 1j * raw["imag"]
    validate_finite(raw, name, path, allow_nan=allow_nan)
    return raw.astype(np.float64, copy=False)


_ALS_COORDSYS = frozenset({"ctf", "4d", "bti", "als"})


def _normalize_ft_coordsys(pos_m: np.ndarray, coordsys: str) -> tuple[np.ndarray, str, str | None]:
    """Rotate FieldTrip ALS/CTF/MEG coordinates (+X anterior, +Y left, +Z up) 90° to MNE head RAS (+X right, +Y anterior, +Z up)."""
    key = coordsys.strip().lower()
    if key in _ALS_COORDSYS:
        rot = pos_m.copy()
        rot[:, 0] = -pos_m[:, 1]
        rot[:, 1] = pos_m[:, 0]
        return rot, "head", f"coord_frame:{key}->head(rot_z_90)"
    return pos_m, coordsys, None


def _mat_1d_float(val: Any, name: str, path: Path) -> np.ndarray:
    arr = _as_real_float64(val, name, path)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    elif arr.ndim > 1:
        arr = arr.squeeze()
        if arr.ndim != 1:
            raise IngestionValidationError(f"{path}: {name} must be 1-D, got shape {arr.shape}.")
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
    candidates = []
    for k, v in mat_dict.items():
        fields = _field_names(v)
        if fields & _FT_CANDIDATE_KEYS:
            candidates.append((len(fields & _FT_CANDIDATE_KEYS), k, v))
    if candidates:
        candidates.sort(key=lambda item: item[0], reverse=True)
        _, name, obj = candidates[0]
        return name, obj

    # Top-level flat fields saved with `save(..., '-struct', 'ft_obj')`
    if set(mat_dict.keys()) & _FT_CANDIDATE_KEYS:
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
    pos = _as_real_float64(_get_field(elec, pos_key), f"FieldTrip {pos_key}", path)
    if len(labels) == 1 and pos.ndim == 1 and pos.shape[0] in (2, 3):
        pos = pos.reshape(1, -1)
    if pos.ndim != 2 or pos.shape[1] not in (2, 3):
        raise IngestionValidationError(
            f"{path}: FieldTrip {pos_key} must have shape (n_channels, 2|3), got {tuple(pos.shape)}."
        )
    validate_channel_count(pos.shape[0], len(labels), f"FieldTrip {pos_key} vs label", path)

    raw_unit = _mat_str(_get_field(elec, "unit", default_unit)) if _has_field(elec, "unit") else default_unit
    pos_m, tr = convert_coords_to_m(pos, raw_unit)
    transforms = [tr] if tr else []
    raw_frame = _mat_str(_get_field(elec, "coordsys", "head")) if _has_field(elec, "coordsys") else "head"
    pos_m, coord_frame, rot_tr = _normalize_ft_coordsys(pos_m, raw_frame)
    if rot_tr:
        transforms.append(rot_tr)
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


def _detect_ft_type_from_fields(fields: set[str], *, has_avg_pow: bool = False) -> str:
    if "stat" in fields:
        return "stat"
    if "powspctrm" in fields and "freq" in fields:
        return "freq"
    if "pos" in fields and ("pow" in fields or has_avg_pow):
        return "source"
    if ("avg" in fields or "trial" in fields) and "time" in fields and "label" in fields:
        return "timelock"
    if ({"elecpos", "chanpos", "pos", "pnt"} & fields) and "label" in fields:
        return "elec"
    return "unknown"


def _detect_ft_type(struct: Any) -> str:
    fields = _field_names(struct)
    has_avg_pow = (
        "pos" in fields
        and "pow" not in fields
        and _has_field(struct, "avg")
        and _has_field(_get_field(struct, "avg"), "pow")
    )
    return _detect_ft_type_from_fields(fields, has_avg_pow=has_avg_pow)


def _build_sniff_result(
    var_name: str,
    fields: set[str],
    *,
    has_avg_pow: bool = False,
    dimord: str | None = None,
) -> dict[str, Any]:
    ft_type = _detect_ft_type_from_fields(fields, has_avg_pow=has_avg_pow)
    artifact_map = {
        "timelock": "waveforms" if "avg" in fields else "epochs",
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
        "dimord": dimord,
    }


def _h5_read_string_dataset(ds: Any) -> str | None:
    """Read a single small string/char HDF5 dataset without touching numeric arrays."""
    import h5py

    if not isinstance(ds, h5py.Dataset):
        return None
    val = ds[()]
    if _normalize_matlab_class(ds.attrs.get("MATLAB_class")) == "char":
        arr = np.asarray(val)
        if arr.ndim == 2:
            return "".join(chr(int(c)) for c in arr.T.ravel() if int(c) != 0).strip()
        return "".join(chr(int(c)) for c in arr.ravel() if int(c) != 0).strip()
    return _mat_str(val)


def _sniff_fieldtrip_hdf5(p: Path) -> dict[str, Any]:
    """Inspect a MATLAB v7.3 (HDF5) .mat file by reading only group keys and optional dimord."""
    try:
        import h5py
    except ImportError:
        return {"software": "fieldtrip", "artifact_type": "unknown", "mat_version": "v7.3_hdf5"}

    try:
        with h5py.File(p, "r") as fh:
            top_keys = [k for k in fh.keys() if not k.startswith("#")]
            if not top_keys:
                raise IngestionValidationError(f"{p}: MATLAB .mat file contains no variables.")

            candidates: list[tuple[int, str, Any, set[str]]] = []
            for k in top_keys:
                obj = fh[k]
                if isinstance(obj, h5py.Group):
                    fields = {fk for fk in obj.keys() if not fk.startswith("#")}
                    overlap = fields & _FT_CANDIDATE_KEYS
                    if overlap:
                        candidates.append((len(overlap), k, obj, fields))

            if candidates:
                candidates.sort(key=lambda item: item[0], reverse=True)
                _, var_name, target_group, fields = candidates[0]
            elif set(top_keys) & _FT_CANDIDATE_KEYS:
                var_name = "<root>"
                target_group = fh
                fields = set(top_keys)
            else:
                raise IngestionValidationError(
                    f"{p}: no recognizable FieldTrip structure found (variables: {sorted(top_keys)})."
                )

            has_avg_pow = False
            if "pos" in fields and "pow" not in fields and "avg" in fields:
                avg_obj = target_group["avg"]
                has_avg_pow = isinstance(avg_obj, h5py.Group) and "pow" in avg_obj

            dimord = _h5_read_string_dataset(target_group["dimord"]) if "dimord" in fields else None
            return _build_sniff_result(var_name, fields, has_avg_pow=has_avg_pow, dimord=dimord)
    except IngestionValidationError:
        raise
    except Exception as exc:
        raise IngestionValidationError(f"{p}: failed to parse MATLAB .mat file: {exc}") from exc


def _read_mat_v5_tag(buf: bytes | memoryview, pos: int, endian: str) -> tuple[int, int, int, int] | None:
    """Parse a MATLAB v5 data element tag -> (dtype, payload_start, payload_end, next_pos)."""
    if pos + 8 > len(buf):
        return None
    w0, w1 = struct.unpack_from(endian + "II", buf, pos)
    small_nbytes = (w0 >> 16) & 0xFFFF
    if small_nbytes != 0:
        dtype = w0 & 0xFFFF
        if small_nbytes > 4:
            return None
        return dtype, pos + 4, pos + 4 + small_nbytes, pos + 8
    dtype = w0
    nbytes = w1
    payload_start = pos + 8
    payload_end = payload_start + nbytes
    pad = (8 - (nbytes % 8)) % 8
    return dtype, payload_start, payload_end, payload_end + pad


def _parse_mat_v5_char_matrix(buf: bytes | memoryview, pos: int, end: int, endian: str) -> str | None:
    """Extract a scalar string from a MATLAB v5 mxCHAR_CLASS miMATRIX payload."""
    if end > len(buf):
        return None
    # 1. Array flags
    tag = _read_mat_v5_tag(buf, pos, endian)
    if tag is None or tag[2] > end or tag[2] - tag[1] < 4:
        return None
    flags_class = struct.unpack_from(endian + "I", buf, tag[1])[0]
    if (flags_class & 0xFF) != _MX_CHAR_CLASS:
        return None
    # 2. Dimensions
    tag = _read_mat_v5_tag(buf, tag[3], endian)
    if tag is None or tag[2] > end:
        return None
    # 3. Array name
    tag = _read_mat_v5_tag(buf, tag[3], endian)
    if tag is None or tag[2] > end:
        return None
    # 4. Character data
    tag = _read_mat_v5_tag(buf, tag[3], endian)
    if tag is None or tag[2] > end:
        return None
    dtype, pstart, pend, _ = tag
    raw = bytes(buf[pstart:pend])
    if dtype in (_MI_INT8, _MI_UINT8, _MI_UTF8):
        return raw.decode("utf8", errors="replace").replace("\x00", "").strip()
    if dtype in (_MI_UINT16, _MI_UTF16):
        enc = "utf-16-le" if endian == "<" else "utf-16-be"
        return raw.decode(enc, errors="replace").replace("\x00", "").strip()
    return None


def _parse_mat_v5_struct_header(
    buf: bytes | memoryview,
    start: int,
    endian: str,
    *,
    fh: Any = None,
    file_base_offset: int | None = None,
    matrix_end_offset: int | None = None,
) -> tuple[str, list[str], str | None, bool, bool] | None:
    """Parse a MATLAB v5 mxSTRUCT_CLASS header -> (var_name, field_names, dimord, has_avg_pow, avg_pow_unknown)."""
    # 1. Array flags
    tag = _read_mat_v5_tag(buf, start, endian)
    if tag is None or tag[2] > len(buf) or tag[2] - tag[1] < 4:
        return None
    flags_class = struct.unpack_from(endian + "I", buf, tag[1])[0]
    if (flags_class & 0xFF) != _MX_STRUCT_CLASS:
        return None

    # 2. Dimensions
    tag = _read_mat_v5_tag(buf, tag[3], endian)
    if tag is None or tag[2] > len(buf) or (tag[2] - tag[1]) % 4 != 0:
        return None
    n_dims = (tag[2] - tag[1]) // 4
    dims = struct.unpack_from(f"{endian}{n_dims}i", buf, tag[1]) if n_dims else ()
    n_elems = math.prod(dims) if dims else 0

    # 3. Array name
    tag = _read_mat_v5_tag(buf, tag[3], endian)
    if tag is None or tag[2] > len(buf):
        return None
    var_name = bytes(buf[tag[1] : tag[2]]).decode("utf8", errors="replace").strip("\x00")

    # 4. Field name length
    tag = _read_mat_v5_tag(buf, tag[3], endian)
    if tag is None or tag[2] > len(buf) or tag[2] - tag[1] < 4:
        return None
    fn_len = struct.unpack_from(endian + "i", buf, tag[1])[0]
    if fn_len <= 0:
        return None

    # 5. Field names
    tag = _read_mat_v5_tag(buf, tag[3], endian)
    if tag is None or tag[2] > len(buf):
        return None
    names_raw = bytes(buf[tag[1] : tag[2]])
    if len(names_raw) % fn_len != 0:
        return None
    field_names = [
        names_raw[i : i + fn_len].split(b"\x00", 1)[0].decode("utf8", errors="replace")
        for i in range(0, len(names_raw), fn_len)
    ]

    field_set = set(field_names)
    need_dimord = "dimord" in field_set
    need_avg_pow = "pos" in field_set and "pow" not in field_set and "avg" in field_set
    dimord: str | None = None
    has_avg_pow = False
    avg_pow_unknown = need_avg_pow

    if n_elems == 1 and (need_dimord or need_avg_pow):
        cur = tag[3]
        for fname in field_names:
            if not need_dimord and not need_avg_pow:
                break
            if cur + 8 <= len(buf):
                ftag = _read_mat_v5_tag(buf, cur, endian)
                if ftag is None or ftag[0] != _MI_MATRIX:
                    break
                _, pstart, pend, next_cur = ftag
                if fname == "dimord" and need_dimord and pend <= len(buf):
                    dimord = _parse_mat_v5_char_matrix(buf, pstart, pend, endian)
                    need_dimord = False
                elif fname == "avg" and need_avg_pow and pstart < len(buf):
                    sub = _parse_mat_v5_struct_header(buf, pstart, endian)
                    if sub is not None:
                        has_avg_pow = "pow" in sub[1]
                        avg_pow_unknown = False
                        need_avg_pow = False
                cur = next_cur
            elif fh is not None and file_base_offset is not None and matrix_end_offset is not None:
                # Uncompressed top-level miMATRIX: seek directly over large numeric fields in O(1)
                abs_pos = file_base_offset + cur
                if abs_pos + 8 > matrix_end_offset:
                    break
                fh.seek(abs_pos)
                hdr = fh.read(8)
                if len(hdr) < 8:
                    break
                ftag = _read_mat_v5_tag(hdr, 0, endian)
                if ftag is None or ftag[0] != _MI_MATRIX:
                    break
                field_nbytes = ftag[2] - ftag[1]
                pad = (8 - (field_nbytes % 8)) % 8
                if fname == "dimord" and need_dimord and field_nbytes <= _MAT_V5_HEADER_LIMIT:
                    payload = fh.read(field_nbytes)
                    dimord = _parse_mat_v5_char_matrix(payload, 0, len(payload), endian)
                    need_dimord = False
                elif fname == "avg" and need_avg_pow:
                    payload = fh.read(min(field_nbytes, _MAT_V5_HEADER_LIMIT))
                    sub = _parse_mat_v5_struct_header(payload, 0, endian)
                    if sub is not None:
                        has_avg_pow = "pow" in sub[1]
                        avg_pow_unknown = False
                        need_avg_pow = False
                cur += 8 + field_nbytes + pad
            else:
                break

    return var_name, field_names, dimord, has_avg_pow, avg_pow_unknown


def _decompress_mat_v5_prefix(fh: Any, compressed_nbytes: int, max_out: int) -> bytes:
    """Decompress at most ``max_out`` bytes from a MATLAB v5 miCOMPRESSED element."""
    decomp = zlib.decompressobj()
    out = bytearray()
    remaining = compressed_nbytes
    while remaining > 0 and len(out) < max_out and not decomp.eof:
        chunk = fh.read(min(remaining, 4096))
        if not chunk:
            break
        remaining -= len(chunk)
        piece = decomp.decompress(chunk, max_out - len(out))
        if piece:
            out.extend(piece)
    return bytes(out)


def _sniff_fieldtrip_v5(p: Path) -> dict[str, Any] | None:
    """Inspect MATLAB v5 .mat files via bounded header decompression and ``scipy.io.whosmat``.

    Returns ``None`` if the file layout is unrecognized so the caller can safely fall back to ``load_mat_file``.
    """
    with open(p, "rb") as fh:
        header = fh.read(128)
        if len(header) < 128:
            return None
        endian_tag = header[126:128]
        if endian_tag == b"IM":
            endian = "<"
        elif endian_tag == b"MI":
            endian = ">"
        else:
            return None

        struct_candidates: list[tuple[int, str, set[str], str | None, bool, bool]] = []
        top_element_count = 0
        file_size = p.stat().st_size
        pos = 128
        while pos + 8 <= file_size:
            fh.seek(pos)
            tag_bytes = fh.read(8)
            if len(tag_bytes) < 8:
                break
            dtype, nbytes = struct.unpack(endian + "II", tag_bytes)
            if nbytes == 0 and dtype == 0:
                break
            elem_start = pos + 8
            top_element_count += 1

            if dtype == _MI_COMPRESSED:
                next_pos = elem_start + nbytes
                if next_pos > file_size:
                    return None
                try:
                    prefix = _decompress_mat_v5_prefix(fh, nbytes, _MAT_V5_HEADER_LIMIT)
                except zlib.error:
                    return None
                mtag = _read_mat_v5_tag(prefix, 0, endian)
                if mtag is not None and mtag[0] == _MI_MATRIX:
                    parsed = _parse_mat_v5_struct_header(prefix, mtag[1], endian)
                    if parsed is not None:
                        vname, fnames, dimord, has_avg_pow, avg_pow_unknown = parsed
                        fset = set(fnames)
                        overlap = fset & _FT_CANDIDATE_KEYS
                        if overlap:
                            struct_candidates.append((len(overlap), vname, fset, dimord, has_avg_pow, avg_pow_unknown))
                pos = next_pos
            elif dtype == _MI_MATRIX:
                pad = (8 - (nbytes % 8)) % 8
                next_pos = elem_start + nbytes + pad
                if elem_start + nbytes > file_size:
                    return None
                prefix = fh.read(min(nbytes, _MAT_V5_HEADER_LIMIT))
                parsed = _parse_mat_v5_struct_header(
                    prefix,
                    0,
                    endian,
                    fh=fh,
                    file_base_offset=elem_start,
                    matrix_end_offset=elem_start + nbytes,
                )
                if parsed is not None:
                    vname, fnames, dimord, has_avg_pow, avg_pow_unknown = parsed
                    fset = set(fnames)
                    overlap = fset & _FT_CANDIDATE_KEYS
                    if overlap:
                        struct_candidates.append((len(overlap), vname, fset, dimord, has_avg_pow, avg_pow_unknown))
                pos = next_pos
            else:
                pad = (8 - (nbytes % 8)) % 8
                pos = elem_start + nbytes + pad

    if struct_candidates:
        struct_candidates.sort(key=lambda item: item[0], reverse=True)
        _, var_name, fields, dimord, has_avg_pow, avg_pow_unknown = struct_candidates[0]
        if avg_pow_unknown:
            return None
        return _build_sniff_result(var_name, fields, has_avg_pow=has_avg_pow, dimord=dimord)

    # Flat `-struct` save (or non-FieldTrip v5 file): inspect top-level variable names via whosmat
    try:
        entries = whosmat(p)
    except Exception:
        return None
    if not entries:
        if top_element_count == 0:
            raise IngestionValidationError(f"{p}: MATLAB .mat file contains no variables.")
        return None

    top_names = [name for name, _, _ in entries if not name.startswith("__")]
    if not top_names:
        raise IngestionValidationError(f"{p}: MATLAB .mat file contains no variables.")
    top_set = set(top_names)
    if top_set & _FT_CANDIDATE_KEYS:
        var_classes = {name: mclass for name, _, mclass in entries}
        has_avg_pow = False
        if "pos" in top_set and "pow" not in top_set and "avg" in top_set:
            if var_classes.get("avg") == "struct":
                return None
        dimord: str | None = None
        if "dimord" in top_set:
            try:
                raw_dim = loadmat(p, variable_names=["dimord"], squeeze_me=True, struct_as_record=False)
                if "dimord" in raw_dim:
                    dimord = _mat_str(raw_dim["dimord"])
            except Exception:
                return None
        return _build_sniff_result("<root>", top_set, has_avg_pow=has_avg_pow, dimord=dimord)

    raise IngestionValidationError(f"{p}: no recognizable FieldTrip structure found (variables: {sorted(top_names)}).")


def sniff_fieldtrip_mat(path: str | Path) -> dict[str, Any]:
    """Lightweight FieldTrip .mat sniffer used by ``inspect_path``."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: MATLAB .mat file not found.")
    if _is_hdf5_mat(p):
        return _sniff_fieldtrip_hdf5(p)

    fast_info = _sniff_fieldtrip_v5(p)
    if fast_info is not None:
        return fast_info

    # Safe fallback for unrecognized MATLAB layouts (e.g. MAT v4 or deep nested source.avg.pow)
    mat = load_mat_file(p)
    var_name, struct = _extract_struct(mat, p)
    fields = _field_names(struct)
    has_avg_pow = (
        "pos" in fields
        and "pow" not in fields
        and _has_field(struct, "avg")
        and _has_field(_get_field(struct, "avg"), "pow")
    )
    dimord = _mat_str(_get_field(struct, "dimord")) if _has_field(struct, "dimord") else None
    return _build_sniff_result(var_name, fields, has_avg_pow=has_avg_pow, dimord=dimord)


def _is_cell(value: Any) -> bool:
    return isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.dtype == object)


def _read_raw_epochs(
    struct: Any,
    p: Path,
    ch_names: list[str],
    montage: ElectrodeMontage | None,
    companions: list[str],
    transforms: list[str],
    voltage_unit: str,
    vname: str,
) -> AnalysisBundle:
    """FieldTrip raw epochs: ``trial`` and ``time`` are cell arrays with one entry per trial."""
    trials = [_as_real_float64(x, f"raw.trial[{i}]", p) for i, x in enumerate(_cells(_get_field(struct, "trial")))]
    if not trials:
        raise IngestionValidationError(f"{p}: FieldTrip raw 'trial' cell array is empty.")
    for i, trial in enumerate(trials):
        if trial.ndim != 2:
            raise IngestionValidationError(
                f"{p}: FieldTrip raw.trial[{i}] must be 2-D (chan x time), got shape {trial.shape}."
            )
        validate_channel_count(trial.shape[0], len(ch_names), f"raw.trial[{i}] vs label", p)
    lengths = sorted({trial.shape[1] for trial in trials})
    if len(lengths) > 1:
        raise IngestionValidationError(
            f"{p}: FieldTrip raw epochs have unequal trial lengths ({lengths}); "
            "cannot stack into a uniform (n_trials, n_channels, n_times) array."
        )
    time = _get_field(struct, "time")
    if time is None:
        raise IngestionValidationError(f"{p}: FieldTrip raw struct is missing required 'time' field.")
    axes = [_mat_1d_float(t, f"raw.time[{i}]", p) for i, t in enumerate(_cells(time) if _is_cell(time) else [time])]
    if _is_cell(time) and len(axes) != len(trials):
        raise IngestionValidationError(f"{p}: FieldTrip raw.time has {len(axes)} entries, expected {len(trials)}.")
    times_ms, t_tr = convert_time_to_ms(axes[0], "s")
    stacked = np.stack(trials)
    validate_time_axis(times_ms, stacked.shape[2], sfreq=None, path=p)
    step = float(np.median(np.diff(axes[0]))) if axes[0].size > 1 else 0.0
    if any(t.shape != axes[0].shape or np.abs(t - axes[0]).max() > step / 2 for t in axes):
        raise IngestionValidationError(
            f"{p}: the trials of this FieldTrip raw struct have different time axes, so they cannot be averaged; "
            "cut them to the same times around the event with ft_redefinetrial."
        )
    scaled, v_tr = convert_voltage(stacked, voltage_unit, "uV")
    return AnalysisBundle(
        data=scaled,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=1 / step if step else None,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        montage=montage,
        aux={},
        provenance=Provenance(
            source_software="fieldtrip",
            artifact_type="epochs",
            source_files=make_source_list(p),
            companion_files=companions,
            transforms=[*transforms, *(tr for tr in (t_tr, v_tr) if tr)],
            recomputed=False,
            original_shape=stacked.shape,
            original_dimord="rpt_chan_time",
            extra={"var_name": vname, "ft_type": "raw"},
        ),
    )


def _cells(value: Any) -> list[Any]:
    return list(value.ravel()) if isinstance(value, np.ndarray) else list(value)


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
        pos = _as_real_float64(_get_field(struct, "pos"), "source.pos", p)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise IngestionValidationError(
                f"{p}: FieldTrip source.pos must have shape (n_sources, 3), got {pos.shape}."
            )
        unit_str = _mat_str(_get_field(struct, "unit", "m")) if _has_field(struct, "unit") else "m"
        pos_m, coord_tr = convert_coords_to_m(pos, unit_str)
        if coord_tr:
            transforms.append(coord_tr)
        if _has_field(struct, "coordsys"):
            pos_m, _, rot_tr = _normalize_ft_coordsys(pos_m, _mat_str(_get_field(struct, "coordsys")))
            if rot_tr:
                transforms.append(rot_tr)

        raw_pow = (
            _get_field(_get_field(struct, "avg"), "pow")
            if _has_field(struct, "avg") and _has_field(_get_field(struct, "avg"), "pow")
            else _get_field(struct, "pow")
        )
        pow_arr = _as_real_float64(raw_pow, "source.pow", p, allow_nan=True)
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

    if _is_cell(_get_field(struct, "trial")):
        return _read_raw_epochs(struct, p, ch_names, montage, companions, transforms, voltage_unit, vname)

    has_time = _get_field(struct, "time") is not None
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
        arr = _as_real_float64(_get_field(struct, field_key), f"timelock.{field_key}", p)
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
        arr = _as_real_float64(_get_field(struct, "powspctrm"), "freq.powspctrm", p, allow_nan=True)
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
    arr = _as_real_float64(_get_field(struct, "stat"), "stat.stat", p, allow_nan=True)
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
