"""Cartool analysis output reader (``.ep``, ``.eph``, ``.seg``, ``.xyz``, ``.els``).

Supports:
- ``.ep``: plain ASCII ``(n_timeframes, n_channels)`` matrix with optional ``.xyz``/``.els``
  companion and explicit ``sfreq`` / ``tmin_ms`` or paired ``.eph``.
- ``.eph``: headered ASCII with ``n_channels n_timeframes sfreq`` on line 1; detects
  template maps (``sfreq == 0`` or ``is_templates=True``) vs averaged waveforms.
- ``.seg``: Cartool segmentation/back-fitting output preserving external GFP,
  Dissimilarity, state labels, and correlation/GEV losslessly (``recomputed=False``).
- ``.xyz`` & ``.els``: companion electrode coordinate files with unit calibration to meters.
- Directory auto-pairing: ``read_cartool(dir_path)`` pairs data + coordinate files cleanly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .schema import (
    AnalysisBundle,
    ElectrodeMontage,
    PhysicalUnits,
    Provenance,
    convert_coords_to_m,
    convert_voltage,
    make_source_list,
)
from .validation import (
    IngestionValidationError,
    parse_ascii_matrix,
    validate_channel_alignment,
    validate_channel_count,
    validate_channel_names,
    validate_finite,
    validate_sfreq,
    validate_time_axis,
)


def _calibrate_cartool_coords(
    coords: np.ndarray,
    *,
    coord_unit: str | None,
    hint_radius: float | None = None,
) -> tuple[np.ndarray, list[str], float | None]:
    """Calibrate Cartool coordinates to meters while recording any unit transform."""
    transforms: list[str] = []
    if coord_unit is not None:
        pos_m, tr = convert_coords_to_m(coords, coord_unit)
        if tr:
            transforms.append(tr)
        radius_m = float(np.linalg.norm(pos_m, axis=1).max()) if pos_m.size else None
        return pos_m, transforms, radius_m

    max_norm = float(np.linalg.norm(coords, axis=1).max()) if coords.size else 0.0
    ref_scale = hint_radius if (hint_radius is not None and hint_radius > 0) else max_norm
    if ref_scale > 1.0:
        # Cartool .xyz/.els commonly store coordinates in millimetres (~85-100 mm head radius)
        pos_m, tr = convert_coords_to_m(coords, "mm")
        if tr:
            transforms.append(f"{tr}(inferred_from_radius={ref_scale:g})")
        return pos_m, transforms, float(np.linalg.norm(pos_m, axis=1).max()) if pos_m.size else None
    return np.asarray(coords, dtype=np.float64), transforms, max_norm if max_norm > 0 else None


def read_xyz(path: str | Path, *, coord_unit: str | None = None) -> tuple[ElectrodeMontage, list[str]]:
    """Read a Cartool ``.xyz`` electrode coordinate file (``n_electrodes radius`` + ``x y z name``)."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: Cartool .xyz file not found.")
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise IngestionValidationError(f"{p}: Cartool .xyz file is empty or missing electrode rows.")

    header_parts = lines[0].split()
    if len(header_parts) < 2:
        raise IngestionValidationError(
            f"{p}: invalid Cartool .xyz header {lines[0]!r}; expected '<n_electrodes> <radius>'."
        )
    try:
        n_elec = int(header_parts[0])
        radius = float(header_parts[1])
    except ValueError as exc:
        raise IngestionValidationError(f"{p}: invalid numeric values in .xyz header {lines[0]!r}.") from exc
    if n_elec <= 0:
        raise IngestionValidationError(f"{p}: .xyz header n_electrodes must be > 0, got {n_elec}.")

    body = lines[1:]
    if len(body) != n_elec:
        raise IngestionValidationError(
            f"{p}: .xyz header declares {n_elec} electrodes, but file contains {len(body)} row(s)."
        )

    coords: list[list[float]] = []
    names: list[str] = []
    for idx, line in enumerate(body, start=2):
        parts = line.split()
        if len(parts) < 4:
            raise IngestionValidationError(
                f"{p}: .xyz row {idx} has {len(parts)} token(s), expected '<x> <y> <z> <name>'."
            )
        try:
            xyz = [float(parts[0]), float(parts[1]), float(parts[2])]
        except ValueError as exc:
            raise IngestionValidationError(f"{p}: .xyz row {idx} has non-numeric coordinates: {line!r}.") from exc
        coords.append(xyz)
        names.append(parts[3])

    arr = np.asarray(coords, dtype=np.float64)
    validate_finite(arr, ".xyz coordinates", p)
    ch_names = validate_channel_names(names, expected_count=n_elec, context=".xyz channel names", path=p)
    pos_m, transforms, radius_m = _calibrate_cartool_coords(arr, coord_unit=coord_unit, hint_radius=radius)
    montage = ElectrodeMontage(
        ch_names=ch_names,
        positions=pos_m,
        coord_frame="head",
        coord_unit="m",
        is_3d=True,
        sphere_radius_m=radius_m,
    )
    return montage, transforms


def read_els(path: str | Path, *, coord_unit: str | None = None) -> tuple[ElectrodeMontage, list[str]]:
    """Read a Cartool ``.els`` multi-cluster electrode setup file (``ES01`` header)."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: Cartool .els file not found.")
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 4:
        raise IngestionValidationError(f"{p}: Cartool .els file is truncated.")
    if not lines[0].upper().startswith("ES01"):
        raise IngestionValidationError(f"{p}: Cartool .els file must begin with 'ES01', got {lines[0]!r}.")

    try:
        total_elec = int(lines[1])
        n_clusters = int(lines[2])
    except ValueError as exc:
        raise IngestionValidationError(f"{p}: invalid .els header counts on lines 2-3.") from exc
    if total_elec <= 0 or n_clusters <= 0:
        raise IngestionValidationError(
            f"{p}: .els header requires positive electrode ({total_elec}) and cluster ({n_clusters}) counts."
        )

    cursor = 3
    coords: list[list[float]] = []
    names: list[str] = []
    for c_idx in range(n_clusters):
        if cursor + 3 > len(lines):
            raise IngestionValidationError(f"{p}: .els cluster {c_idx + 1} header is truncated.")
        _cluster_name = lines[cursor]
        try:
            cluster_count = int(lines[cursor + 1])
            _cluster_type = int(lines[cursor + 2])
        except ValueError as exc:
            raise IngestionValidationError(
                f"{p}: invalid count/type in .els cluster {c_idx + 1} ({_cluster_name!r})."
            ) from exc
        cursor += 3
        if cursor + cluster_count > len(lines):
            raise IngestionValidationError(
                f"{p}: .els cluster {c_idx + 1} declares {cluster_count} electrodes, "
                f"but only {len(lines) - cursor} line(s) remain."
            )
        for e_idx in range(cluster_count):
            parts = lines[cursor + e_idx].split()
            if len(parts) < 3:
                raise IngestionValidationError(
                    f"{p}: .els electrode row {cursor + e_idx + 1} has fewer than 3 coordinate values."
                )
            try:
                xyz = [float(parts[0]), float(parts[1]), float(parts[2])]
            except ValueError as exc:
                raise IngestionValidationError(
                    f"{p}: .els electrode row {cursor + e_idx + 1} has non-numeric coordinates."
                ) from exc
            name = parts[3] if len(parts) >= 4 else f"E{len(names) + 1}"
            coords.append(xyz)
            names.append(name)
        cursor += cluster_count

    if len(coords) != total_elec:
        raise IngestionValidationError(
            f"{p}: .els header declares {total_elec} total electrodes, but clusters sum to {len(coords)}."
        )

    arr = np.asarray(coords, dtype=np.float64)
    validate_finite(arr, ".els coordinates", p)
    ch_names = validate_channel_names(names, expected_count=total_elec, context=".els channel names", path=p)
    pos_m, transforms, radius_m = _calibrate_cartool_coords(arr, coord_unit=coord_unit)
    montage = ElectrodeMontage(
        ch_names=ch_names,
        positions=pos_m,
        coord_frame="head",
        coord_unit="m",
        is_3d=True,
        sphere_radius_m=radius_m,
    )
    return montage, transforms


def _load_cartool_coords(
    coords_path: str | Path | None,
    *,
    coord_unit: str | None = None,
) -> tuple[ElectrodeMontage | None, list[str], list[str]]:
    if coords_path is None:
        return None, [], []
    cp = Path(coords_path)
    suf = cp.suffix.lower()
    if suf == ".xyz":
        montage, transforms = read_xyz(cp, coord_unit=coord_unit)
    elif suf == ".els":
        montage, transforms = read_els(cp, coord_unit=coord_unit)
    else:
        raise IngestionValidationError(f"{cp}: unsupported Cartool companion coordinate extension {suf!r}.")
    return montage, transforms, [str(cp)]


def _parse_eph_header(first_line: str, path: Path) -> tuple[int, int, float]:
    parts = first_line.strip().split()
    if len(parts) < 3:
        raise IngestionValidationError(
            f"{path}: invalid Cartool .eph header {first_line!r}; expected '<n_channels> <n_timeframes> <sfreq>'."
        )
    try:
        n_ch = int(parts[0])
        n_tf = int(parts[1])
        sfreq = float(parts[2])
    except ValueError as exc:
        raise IngestionValidationError(f"{path}: non-numeric Cartool .eph header {first_line!r}.") from exc
    if n_ch <= 0 or n_tf <= 0:
        raise IngestionValidationError(f"{path}: .eph header requires positive dimensions, got ({n_ch}, {n_tf}).")
    if not np.isfinite(sfreq) or sfreq < 0:
        raise IngestionValidationError(f"{path}: .eph header sfreq must be finite and >= 0, got {sfreq!r}.")
    return n_ch, n_tf, sfreq


def read_ep(
    path: str | Path,
    *,
    coords_path: str | Path | None = None,
    header_path: str | Path | None = None,
    sfreq: float | None = None,
    tmin_ms: float = 0.0,
    voltage_unit: str = "uV",
    coord_unit: str | None = None,
    is_templates: bool = False,
) -> AnalysisBundle:
    """Read a Cartool plain ASCII ``.ep`` file (rows = timeframes/maps, cols = channels)."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: Cartool .ep file not found.")

    lines = p.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    raw = parse_ascii_matrix(lines, path=p, context="Cartool .ep matrix")
    n_rows, n_cols = raw.shape
    transforms: list[str] = []
    companions: list[str] = []

    if header_path is not None:
        hp = Path(header_path)
        if not hp.is_file():
            raise IngestionValidationError(f"{hp}: companion .eph header file not found.")
        h_lines = [ln for ln in hp.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
        if not h_lines:
            raise IngestionValidationError(f"{hp}: companion .eph header file is empty.")
        h_ch, h_tf, h_sfreq = _parse_eph_header(h_lines[0], hp)
        validate_channel_count(n_cols, h_ch, "paired .ep vs .eph header", p)
        if n_rows != h_tf:
            raise IngestionValidationError(
                f"{p}: .ep has {n_rows} rows, but companion .eph header {hp} declares {h_tf} timeframes."
            )
        if sfreq is None and h_sfreq > 0:
            sfreq = h_sfreq
        companions.append(str(hp))

    montage, coord_tr, coord_files = _load_cartool_coords(coords_path, coord_unit=coord_unit)
    transforms.extend(coord_tr)
    companions.extend(coord_files)

    if montage is not None:
        validate_channel_count(n_cols, len(montage.ch_names), ".ep columns vs coordinate file", p)
        ch_names = list(montage.ch_names)
    else:
        ch_names = [f"E{i + 1}" for i in range(n_cols)]

    scaled, v_tr = convert_voltage(raw, voltage_unit, "uV")
    if v_tr:
        transforms.append(v_tr)

    if is_templates:
        # Canonical templates shape: (n_states, n_channels)
        state_names = [f"S{i + 1}" for i in range(n_rows)]
        return AnalysisBundle(
            data=scaled,
            ch_names=ch_names,
            times_ms=None,
            sfreq=float(sfreq) if (sfreq is not None and sfreq > 0) else None,
            units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
            montage=montage,
            state_names=state_names,
            provenance=Provenance(
                source_software="cartool",
                artifact_type="templates",
                source_files=make_source_list(p),
                companion_files=companions,
                transforms=transforms,
                recomputed=False,
                original_shape=(n_rows, n_cols),
                original_dimord="map_chan",
            ),
        )

    # Waveforms: transpose (n_timeframes, n_channels) -> canonical (n_channels, n_times)
    data_ch_time = scaled.T.copy()
    transforms.append("transpose:time_chan->chan_time")
    times_ms: np.ndarray | None = None
    validated_sfreq: float | None = None
    if sfreq is not None:
        validated_sfreq = validate_sfreq(sfreq, p)
        times_ms = float(tmin_ms) + np.arange(n_rows, dtype=np.float64) * (1000.0 / validated_sfreq)
        validate_time_axis(times_ms, n_rows, sfreq=validated_sfreq, path=p)

    return AnalysisBundle(
        data=data_ch_time,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=validated_sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        montage=montage,
        provenance=Provenance(
            source_software="cartool",
            artifact_type="waveforms",
            source_files=make_source_list(p),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=(n_rows, n_cols),
            original_dimord="time_chan",
        ),
    )


def read_eph(
    path: str | Path,
    *,
    coords_path: str | Path | None = None,
    tmin_ms: float = 0.0,
    voltage_unit: str = "uV",
    coord_unit: str | None = None,
    is_templates: bool | None = None,
) -> AnalysisBundle:
    """Read a Cartool headered ASCII ``.eph`` file (templates or averaged waveforms)."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: Cartool .eph file not found.")
    all_lines = p.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    non_empty = [ln for ln in all_lines if ln.strip()]
    if len(non_empty) < 2:
        raise IngestionValidationError(f"{p}: Cartool .eph file has no data rows after header.")

    n_ch, n_tf, sfreq = _parse_eph_header(non_empty[0], p)
    raw = parse_ascii_matrix(
        non_empty[1:],
        expected_rows=n_tf,
        expected_cols=n_ch,
        path=p,
        context="Cartool .eph matrix",
    )

    montage, coord_tr, coord_files = _load_cartool_coords(coords_path, coord_unit=coord_unit)
    transforms: list[str] = list(coord_tr)
    if montage is not None:
        validate_channel_count(n_ch, len(montage.ch_names), ".eph header vs coordinate file", p)
        ch_names = list(montage.ch_names)
    else:
        ch_names = [f"E{i + 1}" for i in range(n_ch)]

    scaled, v_tr = convert_voltage(raw, voltage_unit, "uV")
    if v_tr:
        transforms.append(v_tr)

    # Detect templates vs waveforms: Cartool sets sfreq == 0 for template/cluster map .eph files
    detected_templates = (sfreq == 0.0) if is_templates is None else bool(is_templates)
    if detected_templates:
        state_names = [f"S{i + 1}" for i in range(n_tf)]
        return AnalysisBundle(
            data=scaled,
            ch_names=ch_names,
            times_ms=None,
            sfreq=None,
            units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
            montage=montage,
            state_names=state_names,
            provenance=Provenance(
                source_software="cartool",
                artifact_type="templates",
                source_files=make_source_list(p),
                companion_files=coord_files,
                transforms=transforms,
                recomputed=False,
                original_shape=(n_tf, n_ch),
                original_dimord="map_chan",
                extra={"eph_header_sfreq": sfreq},
            ),
        )

    validated_sfreq = validate_sfreq(sfreq, p)
    data_ch_time = scaled.T.copy()
    transforms.append("transpose:time_chan->chan_time")
    times_ms = float(tmin_ms) + np.arange(n_tf, dtype=np.float64) * (1000.0 / validated_sfreq)
    validate_time_axis(times_ms, n_tf, sfreq=validated_sfreq, path=p)

    return AnalysisBundle(
        data=data_ch_time,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=validated_sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        montage=montage,
        provenance=Provenance(
            source_software="cartool",
            artifact_type="waveforms",
            source_files=make_source_list(p),
            companion_files=coord_files,
            transforms=transforms,
            recomputed=False,
            original_shape=(n_tf, n_ch),
            original_dimord="time_chan",
        ),
    )


def read_seg(
    path: str | Path,
    *,
    sfreq: float | None = None,
    tmin_ms: float = 0.0,
    file_index: int = 0,
) -> AnalysisBundle:
    """Read a Cartool ``.seg`` segmentation/back-fitting output file losslessly."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: Cartool .seg file not found.")
    non_empty = [ln.strip() for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if len(non_empty) < 3:
        raise IngestionValidationError(f"{p}: Cartool .seg file is truncated (needs header, columns, and rows).")

    hdr = non_empty[0].split()
    if len(hdr) < 3:
        raise IngestionValidationError(
            f"{p}: invalid Cartool .seg header {non_empty[0]!r}; expected '<n_clusters> <n_files> <n_timeframes>'."
        )
    try:
        n_clusters = int(hdr[0])
        n_files = int(hdr[1])
        n_tf = int(hdr[2])
    except ValueError as exc:
        raise IngestionValidationError(f"{p}: non-numeric Cartool .seg header {non_empty[0]!r}.") from exc
    if n_clusters <= 0 or n_files <= 0 or n_tf <= 0:
        raise IngestionValidationError(
            f"{p}: .seg header counts must be > 0, got n_clusters={n_clusters}, n_files={n_files}, n_tf={n_tf}."
        )
    if not (0 <= file_index < n_files):
        raise IngestionValidationError(f"{p}: file_index={file_index} out of range for n_files={n_files}.")

    col_names = non_empty[1].split()
    if len(col_names) < n_files * 3 or len(col_names) % n_files != 0:
        raise IngestionValidationError(
            f"{p}: .seg column header has {len(col_names)} column(s), incompatible with n_files={n_files}."
        )
    cols_per_file = len(col_names) // n_files

    mat = parse_ascii_matrix(
        non_empty[2:],
        expected_rows=n_tf,
        expected_cols=len(col_names),
        path=p,
        context="Cartool .seg table",
    )

    per_file: list[dict[str, np.ndarray]] = []
    for f_i in range(n_files):
        start = f_i * cols_per_file
        stop = start + cols_per_file
        sub_cols = col_names[start:stop]
        sub_mat = mat[:, start:stop]
        entry: dict[str, np.ndarray] = {}
        for c_i, cname in enumerate(sub_cols):
            low = cname.lower()
            if "gfp" in low:
                entry["gfp"] = sub_mat[:, c_i].copy()
            elif "dis" in low:
                entry["dissimilarity"] = sub_mat[:, c_i].copy()
            elif "seg" in low or "map" in low or "label" in low or "clus" in low:
                raw_lab = sub_mat[:, c_i]
                if not np.allclose(raw_lab, np.round(raw_lab), atol=1e-6):
                    raise IngestionValidationError(
                        f"{p}: .seg label column {cname!r} contains non-integer state indices."
                    )
                labels = np.round(raw_lab).astype(int)
                if labels.min() < 0 or labels.max() > n_clusters:
                    raise IngestionValidationError(
                        f"{p}: .seg label values [{int(labels.min())}, {int(labels.max())}] "
                        f"exceed header n_clusters={n_clusters}."
                    )
                entry["labels"] = labels
            elif "gev" in low:
                entry["gev"] = sub_mat[:, c_i].copy()
            elif "cor" in low:
                entry["correlation"] = sub_mat[:, c_i].copy()
            else:
                entry[cname] = sub_mat[:, c_i].copy()

        # Positional fallback if column headers were generic
        if "labels" not in entry and cols_per_file >= 3:
            raw_lab = sub_mat[:, 2]
            if not np.allclose(raw_lab, np.round(raw_lab), atol=1e-6):
                raise IngestionValidationError(f"{p}: .seg column 3 contains non-integer state labels.")
            labels = np.round(raw_lab).astype(int)
            if labels.min() < 0 or labels.max() > n_clusters:
                raise IngestionValidationError(
                    f"{p}: .seg labels [{int(labels.min())}, {int(labels.max())}] exceed n_clusters={n_clusters}."
                )
            entry["labels"] = labels
        if "gfp" not in entry:
            entry["gfp"] = sub_mat[:, 0].copy()
        if "dissimilarity" not in entry and cols_per_file >= 2:
            entry["dissimilarity"] = sub_mat[:, 1].copy()
        if "correlation" not in entry and "gev" not in entry and cols_per_file >= 4:
            entry["correlation"] = sub_mat[:, 3].copy()
        per_file.append(entry)

    selected = per_file[file_index]
    times_ms: np.ndarray | None = None
    validated_sfreq: float | None = None
    if sfreq is not None:
        validated_sfreq = validate_sfreq(sfreq, p)
        times_ms = float(tmin_ms) + np.arange(n_tf, dtype=np.float64) * (1000.0 / validated_sfreq)
        validate_time_axis(times_ms, n_tf, sfreq=validated_sfreq, path=p)

    state_names = [f"S{i + 1}" for i in range(n_clusters)]
    aux: dict[str, Any] = {
        "n_clusters": n_clusters,
        "n_files": n_files,
        "file_index": file_index,
        "columns": col_names,
        "gfp": selected.get("gfp"),
        "dissimilarity": selected.get("dissimilarity"),
        "correlation": selected.get("correlation"),
        "gev": selected.get("gev"),
        "per_file": per_file,
    }
    return AnalysisBundle(
        data=selected["labels"],
        ch_names=[],
        times_ms=times_ms,
        sfreq=validated_sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        state_names=state_names,
        aux=aux,
        provenance=Provenance(
            source_software="cartool",
            artifact_type="segmentation",
            source_files=make_source_list(p),
            companion_files=[],
            transforms=[],
            recomputed=False,
            original_shape=mat.shape,
            original_dimord="time_metrics",
        ),
    )


def read_sef(
    path: str | Path,
    *,
    coords_path: str | Path | None = None,
    tmin_ms: float = 0.0,
    voltage_unit: str = "uV",
    coord_unit: str | None = None,
) -> AnalysisBundle:
    """Read a Cartool binary Simple EEG Format (``.sef``, magic ``SE01``) file."""
    import struct

    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: Cartool .sef file not found.")
    raw = p.read_bytes()
    header_size = 34  # 4s + 3i + f + 7h
    if len(raw) < header_size:
        raise IngestionValidationError(f"{p}: Cartool .sef file is truncated ({len(raw)} bytes < 34-byte header).")
    magic, n_ch, n_aux, n_tf, sfreq_raw, yr, mo, dy, hr, mn, sec, ms = struct.unpack_from("<4siiif7h", raw, 0)
    if magic != b"SE01":
        raise IngestionValidationError(f"{p}: invalid Cartool .sef magic {magic!r}; expected b'SE01'.")
    if n_ch <= 0 or n_tf <= 0:
        raise IngestionValidationError(f"{p}: invalid Cartool .sef dimensions n_ch={n_ch}, n_tf={n_tf}.")
    if n_aux < 0 or n_aux > n_ch:
        raise IngestionValidationError(f"{p}: invalid Cartool .sef n_aux={n_aux} for n_ch={n_ch}.")

    sfreq_val = validate_sfreq(float(sfreq_raw), p)
    names_offset = header_size
    names_bytes = n_ch * 8
    data_offset = names_offset + names_bytes
    expected_bytes = data_offset + n_tf * n_ch * 4
    if len(raw) != expected_bytes:
        raise IngestionValidationError(
            f"{p}: Cartool .sef byte size mismatch; expected exactly {expected_bytes} bytes "
            f"(34-byte header + {names_bytes} name bytes + {n_tf}x{n_ch}x4 payload), got {len(raw)}."
        )

    raw_names = [
        raw[names_offset + i * 8 : names_offset + (i + 1) * 8]
        .split(b"\x00", 1)[0]
        .decode("ascii", errors="replace")
        .strip()
        or f"E{i + 1}"
        for i in range(n_ch)
    ]
    ch_names = validate_channel_names(raw_names, expected_count=n_ch, context=".sef channel names", path=p)

    # Cartool .sef stores float32 samples in (n_timeframes, n_channels) order
    mat_tc = (
        np.frombuffer(raw, dtype="<f4", count=n_tf * n_ch, offset=data_offset).reshape((n_tf, n_ch)).astype(np.float64)
    )
    validate_finite(mat_tc, ".sef signal matrix", p)

    transforms: list[str] = ["transpose:time_chan->chan_time"]
    data_ct = mat_tc.T
    data_uv, v_tr = convert_voltage(data_ct, voltage_unit, "uV")
    if v_tr:
        transforms.append(v_tr)

    montage, c_tr, coord_files = _load_cartool_coords(coords_path, coord_unit=coord_unit)
    companions: list[str] = []
    if montage is not None:
        cp = Path(coords_path)  # type: ignore[arg-type]
        if n_aux > 0 and len(montage.ch_names) == n_ch - n_aux:
            validate_channel_alignment(ch_names[: n_ch - n_aux], montage.ch_names, p, cp)
        else:
            validate_channel_alignment(ch_names, montage.ch_names, p, cp)
        transforms.extend(c_tr)
        companions.extend(coord_files)

    times_ms = validate_time_axis(
        float(tmin_ms) + np.arange(n_tf, dtype=np.float64) * (1000.0 / sfreq_val),
        n_tf,
        sfreq=sfreq_val,
        path=p,
    )
    return AnalysisBundle(
        data=data_uv,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=sfreq_val,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        montage=montage,
        provenance=Provenance(
            source_software="cartool",
            artifact_type="waveforms",
            source_files=make_source_list(p),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=mat_tc.shape,
            original_dimord="time_chan",
        ),
        aux={
            "n_aux_channels": int(n_aux),
            "timestamp": (int(yr), int(mo), int(dy), int(hr), int(mn), int(sec), int(ms)),
        },
    )


def _auto_find_cartool_coords(directory: Path, stem: str) -> Path | None:
    for ext in (".xyz", ".els"):
        exact = directory / f"{stem}{ext}"
        if exact.is_file():
            return exact
    candidates = sorted(directory.glob("*.xyz")) + sorted(directory.glob("*.els"))
    if len(candidates) == 1:
        return candidates[0]
    return None


def read_cartool(
    path: str | Path,
    *,
    coords_path: str | Path | None = None,
    header_path: str | Path | None = None,
    sfreq: float | None = None,
    tmin_ms: float = 0.0,
    voltage_unit: str = "uV",
    coord_unit: str | None = None,
    is_templates: bool | None = None,
    file_index: int = 0,
) -> AnalysisBundle:
    """Unified Cartool reader for ``.ep``, ``.eph``, ``.sef``, ``.seg``, ``.xyz``, ``.els``, or a directory."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Cartool path does not exist: {p}")

    if p.is_dir():
        ephs = sorted(p.glob("*.eph"))
        sefs = sorted(p.glob("*.sef"))
        eps = sorted(p.glob("*.ep"))
        segs = sorted(p.glob("*.seg"))
        coords = coords_path or _auto_find_cartool_coords(p, "")
        if ephs:
            primary = ephs[0]
            return read_eph(
                primary,
                coords_path=coords,
                tmin_ms=tmin_ms,
                voltage_unit=voltage_unit,
                coord_unit=coord_unit,
                is_templates=is_templates,
            )
        if sefs:
            return read_sef(
                sefs[0],
                coords_path=coords,
                tmin_ms=tmin_ms,
                voltage_unit=voltage_unit,
                coord_unit=coord_unit,
            )
        if eps:
            primary = eps[0]
            return read_ep(
                primary,
                coords_path=coords,
                header_path=header_path,
                sfreq=sfreq,
                tmin_ms=tmin_ms,
                voltage_unit=voltage_unit,
                coord_unit=coord_unit,
                is_templates=bool(is_templates) if is_templates is not None else False,
            )
        if segs:
            return read_seg(segs[0], sfreq=sfreq, tmin_ms=tmin_ms, file_index=file_index)
        xyzs = sorted(p.glob("*.xyz")) + sorted(p.glob("*.els"))
        if xyzs:
            p = xyzs[0]
        else:
            raise IngestionValidationError(
                f"{p}: directory contains no recognized Cartool files (.eph/.sef/.ep/.seg/.xyz/.els)."
            )

    suf = p.suffix.lower()
    if suf == ".sef":
        resolved_coords = coords_path if coords_path is not None else _auto_find_cartool_coords(p.parent, p.stem)
        return read_sef(
            p,
            coords_path=resolved_coords,
            tmin_ms=tmin_ms,
            voltage_unit=voltage_unit,
            coord_unit=coord_unit,
        )
    if suf == ".ep":
        resolved_coords = coords_path if coords_path is not None else _auto_find_cartool_coords(p.parent, p.stem)
        return read_ep(
            p,
            coords_path=resolved_coords,
            header_path=header_path,
            sfreq=sfreq,
            tmin_ms=tmin_ms,
            voltage_unit=voltage_unit,
            coord_unit=coord_unit,
            is_templates=bool(is_templates) if is_templates is not None else False,
        )
    if suf == ".eph":
        resolved_coords = coords_path if coords_path is not None else _auto_find_cartool_coords(p.parent, p.stem)
        return read_eph(
            p,
            coords_path=resolved_coords,
            tmin_ms=tmin_ms,
            voltage_unit=voltage_unit,
            coord_unit=coord_unit,
            is_templates=is_templates,
        )
    if suf == ".seg":
        return read_seg(p, sfreq=sfreq, tmin_ms=tmin_ms, file_index=file_index)
    if suf in (".xyz", ".els"):
        montage, transforms = (
            read_xyz(p, coord_unit=coord_unit) if suf == ".xyz" else read_els(p, coord_unit=coord_unit)
        )
        return AnalysisBundle(
            data=montage.positions.copy(),
            ch_names=list(montage.ch_names),
            times_ms=None,
            sfreq=None,
            units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
            montage=montage,
            provenance=Provenance(
                source_software="cartool",
                artifact_type="montage",
                source_files=make_source_list(p),
                companion_files=[],
                transforms=transforms,
                recomputed=False,
                original_shape=montage.positions.shape,
            ),
        )
    raise IngestionValidationError(f"{p}: unsupported Cartool extension {suf!r}.")
