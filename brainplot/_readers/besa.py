"""BESA analysis output reader (``.avr``, ``.mul``, ``.tfc``, ``.elp``, and BESA Statistics cluster projects).

Supports:
- ``.avr``: BESA averaged waveform ASCII (``Npts=... TSB=... DI=... SB=... SC=... Nchan=...``),
  applying ``TSB``, ``DI``, and ``SB`` time/amplitude calibration losslessly.
- ``.mul``: BESA multiplexed ASCII (``TimePoints=... Channels=... BeginSweep[ms]=...
  SamplingInterval[ms]=... Bins/uV=...``), transposing time×channel to canonical channel×time.
- ``.tfc``: BESA text time-frequency export (frequency/time header + channel×freq×time data).
- ``.elp``: BESA electrode coordinate files (spherical ``EEG <name> <theta> <phi>`` and
  Cartesian ``EEG <name> <x> <y> <z>``).
- BESA Statistics cluster projects (unifying ``brain-plot/besa_to_run.py`` capabilities):
  reads ``*_Results.dat`` / ``.bsa``, cluster summary CSV, ``channels.elp``, and optional
  per-condition ``.avr``/``.mul`` files with strict cross-file zero-guess validation.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from .schema import (
    AnalysisBundle,
    ElectrodeMontage,
    PhysicalUnits,
    Provenance,
    convert_coords_to_m,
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

SPHERE_RADIUS_M = 0.095  # BESA spherical .elp mapped to 9.5 cm MNE head sphere


def read_elp(path: str | Path, *, coord_unit: str | None = None) -> tuple[ElectrodeMontage, list[str]]:
    """Read a BESA ``.elp`` electrode coordinate file (spherical or Cartesian)."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: BESA .elp file not found.")
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    names: list[str] = []
    spherical: dict[str, tuple[float, float]] = {}
    cartesian: list[list[float]] = []
    mode: str | None = None

    for idx, line in enumerate(lines, start=1):
        fields = line.split()
        if not fields or fields[0] not in ("EEG", "MEG", "POL"):
            continue
        if len(fields) == 4:
            if mode == "cartesian":
                raise IngestionValidationError(f"{p}: mixed spherical and Cartesian rows in .elp at line {idx}.")
            mode = "spherical"
            try:
                theta, phi = float(fields[2]), float(fields[3])
            except ValueError as exc:
                raise IngestionValidationError(f"{p}: non-numeric .elp angles on line {idx}: {line!r}.") from exc
            names.append(fields[1])
            spherical[fields[1]] = (theta, phi)
        elif len(fields) >= 5:
            if mode == "spherical":
                raise IngestionValidationError(f"{p}: mixed spherical and Cartesian rows in .elp at line {idx}.")
            mode = "cartesian"
            try:
                xyz = [float(fields[2]), float(fields[3]), float(fields[4])]
            except ValueError as exc:
                raise IngestionValidationError(
                    f"{p}: non-numeric .elp Cartesian coords on line {idx}: {line!r}."
                ) from exc
            names.append(fields[1])
            cartesian.append(xyz)
        else:
            raise IngestionValidationError(f"{p}: malformed BESA .elp row on line {idx}: {line!r}.")

    if not names:
        raise IngestionValidationError(f"{p}: BESA .elp file contains no 'EEG <name> ...' rows.")

    ch_names = validate_channel_names(names, context="BESA .elp channels", path=p)
    transforms: list[str] = []

    if mode == "spherical":
        pos = np.zeros((len(ch_names), 3), dtype=np.float64)
        for i, name in enumerate(ch_names):
            theta, phi = spherical[name]
            if theta < 0:
                theta, phi = -theta, phi + 180.0
            t_rad, p_rad = np.deg2rad(theta), np.deg2rad(phi)
            pos[i] = SPHERE_RADIUS_M * np.array(
                [np.sin(t_rad) * np.cos(p_rad), np.sin(t_rad) * np.sin(p_rad), np.cos(t_rad)]
            )
        transforms.append(f"coord_frame:besa_spherical->mne_head_m(r={SPHERE_RADIUS_M})")
        montage = ElectrodeMontage(
            ch_names=ch_names,
            positions=pos,
            coord_frame="head",
            coord_unit="m",
            is_3d=True,
            sphere_radius_m=SPHERE_RADIUS_M,
            raw_angles=spherical,
        )
        return montage, transforms

    raw_xyz = np.asarray(cartesian, dtype=np.float64)
    validate_finite(raw_xyz, "BESA .elp Cartesian coordinates", p)
    if coord_unit is not None:
        pos_m, c_tr = convert_coords_to_m(raw_xyz, coord_unit)
        if c_tr:
            transforms.append(c_tr)
    else:
        max_norm = float(np.linalg.norm(raw_xyz, axis=1).max())
        if max_norm > 1.0:
            pos_m, c_tr = convert_coords_to_m(raw_xyz, "mm")
            if c_tr:
                transforms.append(f"{c_tr}(inferred_from_norm={max_norm:g})")
        else:
            pos_m = raw_xyz
    montage = ElectrodeMontage(
        ch_names=ch_names,
        positions=pos_m,
        coord_frame="head",
        coord_unit="m",
        is_3d=True,
        sphere_radius_m=float(np.linalg.norm(pos_m, axis=1).max()) if pos_m.size else None,
    )
    return montage, transforms


def _looks_like_numeric_row(line: str) -> bool:
    tokens = line.strip().split()
    if not tokens:
        return False
    try:
        for tok in tokens:
            float(tok)
        return True
    except ValueError:
        return False


def _auto_find_elp(directory: Path, stem: str) -> Path | None:
    for candidate in (directory / f"{stem}.elp", directory / "channels.elp"):
        if candidate.is_file():
            return candidate
    elps = sorted(directory.glob("*.elp"))
    if len(elps) == 1:
        return elps[0]
    return None


def read_avr(
    path: str | Path,
    *,
    coords_path: str | Path | None = None,
) -> AnalysisBundle:
    """Read a BESA ``.avr`` averaged waveform ASCII file."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: BESA .avr file not found.")
    lines = [ln for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 2:
        raise IngestionValidationError(f"{p}: BESA .avr file is truncated.")

    header = lines[0]
    m_npts = re.search(r"\bNpts=\s*(\d+)", header)
    m_tsb = re.search(r"\bTSB=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_di = re.search(r"\bDI=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_nchan = re.search(r"\bNchan=\s*(\d+)", header)
    m_sb = re.search(r"\bSB=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_sc = re.search(r"\bSC=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    if not (m_npts and m_tsb and m_di and m_nchan):
        raise IngestionValidationError(
            f"{p}: line 1 is not a valid BESA .avr header (requires Npts, TSB, DI, Nchan): {header!r}"
        )

    npts = int(m_npts.group(1))
    tsb_ms = float(m_tsb.group(1))
    di_ms = float(m_di.group(1))
    nchan = int(m_nchan.group(1))
    sb = float(m_sb.group(1)) if m_sb else 1.0
    sc = float(m_sc.group(1)) if m_sc else None
    if di_ms <= 0:
        raise IngestionValidationError(f"{p}: BESA .avr DI must be > 0 ms, got {di_ms!r}.")
    if sb == 0:
        raise IngestionValidationError(f"{p}: BESA .avr SB (bins/uV) must be non-zero.")

    sfreq = validate_sfreq(1000.0 / di_ms, p)

    # Optional channel name line on line 2
    if _looks_like_numeric_row(lines[1]):
        file_ch_names: list[str] | None = None
        data_lines = lines[1:]
    else:
        file_ch_names = validate_channel_names(
            lines[1].split(), expected_count=nchan, context=".avr channel line", path=p
        )
        data_lines = lines[2:]

    # BESA .avr stores rows = channels, cols = time samples
    raw = parse_ascii_matrix(
        data_lines,
        expected_rows=nchan,
        expected_cols=npts,
        path=p,
        context="BESA .avr matrix",
    )

    transforms: list[str] = []
    companions: list[str] = []
    montage: ElectrodeMontage | None = None
    if coords_path is not None:
        montage, elp_tr = read_elp(coords_path)
        transforms.extend(elp_tr)
        companions.append(str(coords_path))

    if file_ch_names is not None and montage is not None:
        validate_channel_alignment(file_ch_names, montage.ch_names, p, coords_path or p)
        ch_names = file_ch_names
    elif file_ch_names is not None:
        ch_names = file_ch_names
    elif montage is not None:
        validate_channel_count(nchan, len(montage.ch_names), ".avr Nchan vs .elp", p)
        ch_names = list(montage.ch_names)
    else:
        ch_names = [f"E{i + 1}" for i in range(nchan)]

    data_uv = raw / sb if sb != 1.0 else raw
    if sb != 1.0:
        transforms.append(f"besa_avr_sb_scale:/{sb:g}->uV")

    times_ms = tsb_ms + np.arange(npts, dtype=np.float64) * di_ms
    validate_time_axis(times_ms, npts, sfreq=sfreq, path=p)

    return AnalysisBundle(
        data=data_uv,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        montage=montage,
        aux={"tsb_ms": tsb_ms, "di_ms": di_ms, "sb": sb, "sc": sc, "raw_header": header},
        provenance=Provenance(
            source_software="besa",
            artifact_type="waveforms",
            source_files=make_source_list(p),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=raw.shape,
            original_dimord="chan_time",
        ),
    )


def read_mul(
    path: str | Path,
    *,
    coords_path: str | Path | None = None,
) -> AnalysisBundle:
    """Read a BESA ``.mul`` multiplexed ASCII file (time × channels -> canonical channel × time)."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: BESA .mul file not found.")
    lines = [ln for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 3:
        raise IngestionValidationError(f"{p}: BESA .mul file is truncated.")

    header = lines[0]
    m_tp = re.search(r"TimePoints=\s*(\d+)", header)
    m_ch = re.search(r"Channels=\s*(\d+)", header)
    m_begin = re.search(r"BeginSweep\[ms\]=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_si = re.search(r"SamplingInterval\[ms\]=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_bins = re.search(r"Bins/uV=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    if not (m_tp and m_ch and m_begin and m_si):
        raise IngestionValidationError(
            f"{p}: line 1 is not a valid BESA .mul header "
            f"(requires TimePoints, Channels, BeginSweep[ms], SamplingInterval[ms]): {header!r}"
        )

    n_tp = int(m_tp.group(1))
    n_ch = int(m_ch.group(1))
    begin_ms = float(m_begin.group(1))
    si_ms = float(m_si.group(1))
    bins_per_uv = float(m_bins.group(1)) if m_bins else 1.0
    if si_ms <= 0:
        raise IngestionValidationError(f"{p}: BESA .mul SamplingInterval[ms] must be > 0, got {si_ms!r}.")
    if bins_per_uv == 0:
        raise IngestionValidationError(f"{p}: BESA .mul Bins/uV must be non-zero.")

    sfreq = validate_sfreq(1000.0 / si_ms, p)
    ch_names = validate_channel_names(lines[1].split(), expected_count=n_ch, context=".mul channel line", path=p)

    # BESA .mul stores rows = time points, cols = channels
    raw = parse_ascii_matrix(
        lines[2:],
        expected_rows=n_tp,
        expected_cols=n_ch,
        path=p,
        context="BESA .mul matrix",
    )

    transforms: list[str] = []
    companions: list[str] = []
    montage: ElectrodeMontage | None = None
    if coords_path is not None:
        montage, elp_tr = read_elp(coords_path)
        transforms.extend(elp_tr)
        companions.append(str(coords_path))
        validate_channel_alignment(ch_names, montage.ch_names, p, coords_path)

    data_uv = raw / bins_per_uv if bins_per_uv != 1.0 else raw
    if bins_per_uv != 1.0:
        transforms.append(f"besa_mul_bins_scale:/{bins_per_uv:g}->uV")

    canonical = data_uv.T.copy()
    transforms.append("transpose:time_chan->chan_time")
    times_ms = begin_ms + np.arange(n_tp, dtype=np.float64) * si_ms
    validate_time_axis(times_ms, n_tp, sfreq=sfreq, path=p)

    return AnalysisBundle(
        data=canonical,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
        montage=montage,
        aux={
            "begin_sweep_ms": begin_ms,
            "sampling_interval_ms": si_ms,
            "bins_per_uv": bins_per_uv,
            "raw_header": header,
        },
        provenance=Provenance(
            source_software="besa",
            artifact_type="waveforms",
            source_files=make_source_list(p),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=raw.shape,
            original_dimord="time_chan",
        ),
    )


def read_tfc(
    path: str | Path,
    *,
    coords_path: str | Path | None = None,
) -> AnalysisBundle:
    """Read a BESA ``.tfc`` text time-frequency export."""
    p = Path(path)
    if not p.is_file():
        raise IngestionValidationError(f"{p}: BESA .tfc file not found.")
    lines = [ln for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
    if len(lines) < 3:
        raise IngestionValidationError(f"{p}: BESA .tfc file is truncated.")

    header = lines[0]
    m_nt = re.search(r"NumberTimeSamples=\s*(\d+)", header)
    m_t0 = re.search(r"TimeStartInMS=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_dt = re.search(r"TimeIntervalInMS=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_nf = re.search(r"NumberFrequencies=\s*(\d+)", header)
    m_f0 = re.search(r"FreqStartInHz=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_df = re.search(r"FreqIntervalInHz=\s*([+-]?[\d.]+(?:[eE][+-]?\d+)?)", header)
    m_nc = re.search(r"NumberChannels=\s*(\d+)", header)
    if not (m_nt and m_t0 and m_dt and m_nf and m_f0 and m_df and m_nc):
        raise IngestionValidationError(
            f"{p}: line 1 is not a valid BESA .tfc header (requires NumberTimeSamples, TimeStartInMS, "
            f"TimeIntervalInMS, NumberFrequencies, FreqStartInHz, FreqIntervalInHz, NumberChannels): {header!r}"
        )

    n_t = int(m_nt.group(1))
    t0_ms = float(m_t0.group(1))
    dt_ms = float(m_dt.group(1))
    n_f = int(m_nf.group(1))
    f0_hz = float(m_f0.group(1))
    df_hz = float(m_df.group(1))
    n_ch = int(m_nc.group(1))
    if dt_ms <= 0 or df_hz <= 0:
        raise IngestionValidationError(f"{p}: BESA .tfc requires positive time ({dt_ms}) and freq ({df_hz}) intervals.")

    ch_names = validate_channel_names(lines[1].split(), expected_count=n_ch, context=".tfc channel line", path=p)

    # Expect n_ch * n_f rows of n_t columns (channel-major blocks of freq × time)
    mat = parse_ascii_matrix(
        lines[2:],
        expected_rows=n_ch * n_f,
        expected_cols=n_t,
        path=p,
        context="BESA .tfc matrix",
    )
    cube = mat.reshape((n_ch, n_f, n_t))
    times_ms = t0_ms + np.arange(n_t, dtype=np.float64) * dt_ms
    freqs_hz = f0_hz + np.arange(n_f, dtype=np.float64) * df_hz
    sfreq = validate_sfreq(1000.0 / dt_ms, p)
    validate_time_axis(times_ms, n_t, sfreq=sfreq, path=p)

    transforms: list[str] = []
    companions: list[str] = []
    montage: ElectrodeMontage | None = None
    if coords_path is not None:
        montage, elp_tr = read_elp(coords_path)
        transforms.extend(elp_tr)
        companions.append(str(coords_path))
        validate_channel_alignment(ch_names, montage.ch_names, p, coords_path)

    return AnalysisBundle(
        data=cube,
        ch_names=ch_names,
        times_ms=times_ms,
        freqs_hz=freqs_hz,
        sfreq=sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m", power_unit="power"),
        montage=montage,
        aux={"measure": "power", "raw_header": header},
        provenance=Provenance(
            source_software="besa",
            artifact_type="tfr",
            source_files=make_source_list(p),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=mat.shape,
            original_dimord="chan_freq_time",
        ),
    )


# ---------------------------------------------------------------------------
# BESA Statistics cluster project reader (unifies brain-plot/besa_to_run.py)
# ---------------------------------------------------------------------------


def _parse_besa_xml_block(txt: str, tag: str, path: Path) -> np.ndarray:
    m = re.search(rf"<{tag}>\s*<(Matrix|Array)([^>]*)>(.*?)</\1>", txt, re.S)
    if not m:
        raise IngestionValidationError(f"{path}: <{tag}> block not found in BESA Statistics results file.")
    dims = re.search(r'DimsSizes="([\d;]+)"', m.group(2))
    raw_tokens = [v.strip() for v in m.group(3).replace("\n", ";").split(";") if v.strip()]
    try:
        vals = np.array([float(v) for v in raw_tokens], dtype=np.float64)
    except ValueError as exc:
        raise IngestionValidationError(f"{path}: non-numeric value in <{tag}> block: {exc}") from exc
    if dims:
        shape = tuple(int(d) for d in dims.group(1).split(";"))
        expected = int(np.prod(shape))
        if vals.size != expected:
            raise IngestionValidationError(
                f"{path}: <{tag}> has {vals.size} value(s), expected {expected} for DimsSizes={shape}."
            )
        return vals.reshape(shape)
    return vals


def _read_besa_results_dat(path: Path) -> dict[str, np.ndarray]:
    txt = path.read_text(encoding="utf-8-sig", errors="replace")
    t_map = _parse_besa_xml_block(txt, "TValues", path)
    ids = np.round(_parse_besa_xml_block(txt, "ClusterIDs", path)).astype(int)
    cluster_p = _parse_besa_xml_block(txt, "ClusterProbabilities", path)
    cluster_val = _parse_besa_xml_block(txt, "ClusterValues", path)
    validate_finite(t_map, "BESA TValues", path)
    validate_finite(cluster_p, "BESA ClusterProbabilities", path)
    validate_finite(cluster_val, "BESA ClusterValues", path)
    if t_map.shape != ids.shape:
        raise IngestionValidationError(
            f"{path}: TValues shape {t_map.shape} disagrees with ClusterIDs shape {ids.shape}."
        )
    if ids.max() >= 0 and len(cluster_p) != int(ids.max()) + 1:
        raise IngestionValidationError(
            f"{path}: ClusterProbabilities holds {len(cluster_p)} values, "
            f"but ClusterIDs references {int(ids.max()) + 1} clusters."
        )
    return {"t": t_map, "ids": ids, "cluster_p": cluster_p, "cluster_value": cluster_val}


def _read_besa_summary_csv(path: Path) -> dict[str, Any]:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    start = next((i for i, line in enumerate(lines) if line.split(";")[0].strip() == "Cluster ID"), None)
    if start is None:
        raise IngestionValidationError(f"{path}: no BESA cluster table ('Cluster ID;...') found.")
    settings: dict[str, str] = {}
    for line in lines[:start]:
        key, sep, value = line.partition(" = ")
        if sep:
            settings[key.strip()] = value.strip()

    header = [h.strip() for h in lines[start].split(";")]
    mean_cols = [h for h in header if h.startswith("Mean for ")]
    rows: list[dict[str, Any]] = []
    i = start + 1
    while i < len(lines) and lines[i].strip():
        fields = [f.strip() for f in lines[i].split(";")]
        if len(fields) != len(header):
            raise IngestionValidationError(
                f"{path}: cluster row {i + 1} has {len(fields)} field(s), header has {len(header)}."
            )
        row = dict(zip(header, fields))
        m_num = re.fullmatch(r"Cluster (\d+)", row["Cluster ID"])
        if not m_num:
            raise IngestionValidationError(f"{path}: cluster row {i + 1} has unexpected ID {row['Cluster ID']!r}.")
        entry: dict[str, Any] = {
            "number": int(m_num.group(1)),
            "p_value": float(row["p-value"]),
            "cluster_value": float(row["Cluster value"]),
            "start": float(row["Start Time"]),
            "end": float(row["End Time"]),
            "max_t": float(row["maximum t-value"]),
            "max_latency": float(row["latency at maximum"]),
            "max_channel": row["channel at maximum"],
            "means": {mc[len("Mean for ") :]: float(row[mc]) for mc in mean_cols},
        }
        rows.append(entry)
        i += 1

    if [r["number"] for r in rows] != list(range(1, len(rows) + 1)):
        raise IngestionValidationError(f"{path}: cluster numbers are not contiguous 1..K.")

    channels: dict[int, list[str]] = {}
    for line in lines[i:]:
        if not line.strip():
            continue
        fields = [f.strip() for f in line.split(";")]
        m_num = re.fullmatch(r"Cluster (\d+)", fields[0])
        if not m_num:
            raise IngestionValidationError(f"{path}: channel list row {fields[0]!r} does not start with 'Cluster <k>'.")
        channels[int(m_num.group(1))] = [f for f in fields[1:] if f]

    if channels and sorted(channels) != [r["number"] for r in rows]:
        raise IngestionValidationError(
            f"{path}: cluster table numbers {[r['number'] for r in rows]} disagree with channel lists {sorted(channels)}."
        )
    return {"settings": settings, "rows": rows, "channels": channels}


def read_besa_cluster_project(
    path: str | Path,
    *,
    results_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    coords_path: str | Path | None = None,
    alpha: float = 0.05,
) -> AnalysisBundle:
    """Read a BESA Statistics cluster project (``*_Results.dat``/``.bsa`` + summary CSV + ``.elp``)."""
    root = Path(path)
    if root.is_file():
        res_file = Path(results_path) if results_path else root
        search_dir = root.parent
    else:
        search_dir = root
        if results_path is not None:
            res_file = Path(results_path)
        else:
            candidates = sorted(search_dir.rglob("*Results.dat")) + sorted(search_dir.rglob("*.bsa"))
            if not candidates:
                candidates = sorted(search_dir.rglob("*.dat"))
            if not candidates:
                raise IngestionValidationError(f"{root}: no BESA Statistics results file (*Results.dat / .bsa) found.")
            res_file = candidates[0]

    if summary_path is not None:
        sum_file: Path | None = Path(summary_path)
    else:
        csvs = sorted(search_dir.rglob("*summary*.csv")) or sorted(search_dir.rglob("*.csv"))
        sum_file = csvs[0] if csvs else None

    if coords_path is not None:
        elp_file: Path | None = Path(coords_path)
    else:
        elps = sorted(search_dir.rglob("*.elp"))
        elp_file = elps[0] if elps else None

    res = _read_besa_results_dat(res_file)
    t_map, ids = res["t"], res["ids"]
    n_ch, n_t = t_map.shape

    transforms: list[str] = []
    companions: list[str] = []
    montage: ElectrodeMontage | None = None
    if elp_file is not None:
        montage, elp_tr = read_elp(elp_file)
        transforms.extend(elp_tr)
        companions.append(str(elp_file))
        validate_channel_count(n_ch, len(montage.ch_names), "BESA Results.dat vs .elp", res_file)
        ch_names = list(montage.ch_names)
    else:
        ch_names = [f"E{i + 1}" for i in range(n_ch)]

    summ: dict[str, Any] | None = None
    times_ms: np.ndarray
    sfreq: float | None = None
    if sum_file is not None:
        summ = _read_besa_summary_csv(sum_file)
        companions.append(str(sum_file))
        settings = summ["settings"]
        if "Start time" not in settings or "End time" not in settings:
            raise IngestionValidationError(f"{sum_file}: missing 'Start time' or 'End time' in BESA summary settings.")
        start_ms = float(settings["Start time"])
        end_ms = float(settings["End time"])
        times_ms = np.linspace(start_ms, end_ms, n_t)
        if n_t >= 2:
            sfreq = 1000.0 / float(times_ms[1] - times_ms[0])
        validate_time_axis(times_ms, n_t, sfreq=sfreq, path=sum_file)

        # Cross-verify summary clusters against Results.dat (strict zero-guess check)
        for row in summ["rows"]:
            k = row["number"]
            if k - 1 >= len(res["cluster_p"]):
                raise IngestionValidationError(
                    f"{sum_file}: cluster {k} exceeds ClusterProbabilities length ({len(res['cluster_p'])})."
                )
            if abs(res["cluster_p"][k - 1] - row["p_value"]) > 1e-6 or not np.isclose(
                res["cluster_value"][k - 1], row["cluster_value"], rtol=1e-4
            ):
                raise IngestionValidationError(
                    f"{res_file} vs {sum_file}: cluster {k} p-value/mass disagrees "
                    f"(dat: p={res['cluster_p'][k - 1]:g}, mass={res['cluster_value'][k - 1]:g}; "
                    f"csv: p={row['p_value']:g}, mass={row['cluster_value']:g})."
                )
            if summ["channels"] and k in summ["channels"]:
                m = ids == (k - 1)
                found_ch = {ch_names[ci] for ci in np.flatnonzero(m.any(axis=1))}
                if found_ch != set(summ["channels"][k]):
                    raise IngestionValidationError(
                        f"{res_file} vs {sum_file}: cluster {k} channels disagree "
                        f"(dat={sorted(found_ch)}, csv={sorted(summ['channels'][k])})."
                    )
    else:
        times_ms = np.arange(n_t, dtype=np.float64)

    sig_cluster_ids = [int(idx) for idx, pval in enumerate(res["cluster_p"]) if float(pval) < alpha]
    sig_mask = np.isin(ids, sig_cluster_ids) if sig_cluster_ids else np.zeros_like(ids, dtype=bool)

    return AnalysisBundle(
        data=t_map,
        ch_names=ch_names,
        times_ms=times_ms,
        sfreq=sfreq,
        units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m", stat_unit="t"),
        montage=montage,
        aux={
            "sig_mask": sig_mask,
            "cluster_ids": ids,
            "cluster_p": res["cluster_p"],
            "cluster_values": res["cluster_value"],
            "clusters": summ["rows"] if summ else [],
            "cluster_channels": summ["channels"] if summ else {},
            "settings": summ["settings"] if summ else {},
            "alpha": alpha,
            "statistic": "t",
        },
        provenance=Provenance(
            source_software="besa",
            artifact_type="stats",
            source_files=make_source_list(res_file),
            companion_files=companions,
            transforms=transforms,
            recomputed=False,
            original_shape=t_map.shape,
            original_dimord="chan_time",
        ),
    )


def read_besa(
    path: str | Path,
    *,
    coords_path: str | Path | None = None,
    results_path: str | Path | None = None,
    summary_path: str | Path | None = None,
    coord_unit: str | None = None,
    alpha: float = 0.05,
) -> AnalysisBundle:
    """Unified BESA reader for ``.avr``, ``.mul``, ``.tfc``, ``.elp``, ``.dat``/``.bsa``, or project dir."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"BESA path does not exist: {p}")

    if p.is_dir():
        # BESA Statistics cluster project directory takes priority when *Results.dat or .bsa is present
        if results_path is not None or list(p.rglob("*Results.dat")) or list(p.rglob("*.bsa")):
            return read_besa_cluster_project(
                p,
                results_path=results_path,
                summary_path=summary_path,
                coords_path=coords_path,
                alpha=alpha,
            )
        elp = coords_path or _auto_find_elp(p, "")
        for ext, fn in ((".tfc", read_tfc), (".avr", read_avr), (".mul", read_mul)):
            found = sorted(p.glob(f"*{ext}"))
            if found:
                return fn(found[0], coords_path=elp)
        if elp is not None:
            p = Path(elp)
        else:
            raise IngestionValidationError(
                f"{p}: directory contains no recognized BESA files (.avr/.mul/.tfc/.elp/*Results.dat/.bsa)."
            )

    suf = p.suffix.lower()
    if suf == ".avr":
        elp = coords_path if coords_path is not None else _auto_find_elp(p.parent, p.stem)
        return read_avr(p, coords_path=elp)
    if suf == ".mul":
        elp = coords_path if coords_path is not None else _auto_find_elp(p.parent, p.stem)
        return read_mul(p, coords_path=elp)
    if suf == ".tfc":
        elp = coords_path if coords_path is not None else _auto_find_elp(p.parent, p.stem)
        return read_tfc(p, coords_path=elp)
    if suf == ".elp":
        montage, transforms = read_elp(p, coord_unit=coord_unit)
        return AnalysisBundle(
            data=montage.positions.copy(),
            ch_names=list(montage.ch_names),
            times_ms=None,
            sfreq=None,
            units=PhysicalUnits(voltage_unit="uV", time_unit="ms", coord_unit="m"),
            montage=montage,
            provenance=Provenance(
                source_software="besa",
                artifact_type="montage",
                source_files=make_source_list(p),
                companion_files=[],
                transforms=transforms,
                recomputed=False,
                original_shape=montage.positions.shape,
            ),
        )
    if suf in (".dat", ".bsa"):
        return read_besa_cluster_project(
            p,
            results_path=results_path,
            summary_path=summary_path,
            coords_path=coords_path,
            alpha=alpha,
        )
    raise IngestionValidationError(f"{p}: unsupported BESA extension {suf!r}.")
