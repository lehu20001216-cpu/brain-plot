"""Zero-dependency BIDS-EEG directory reader for ``brainplot``.

Supports standard BIDS-EEG dataset roots (``dataset_description.json`` +
``sub-*/[ses-*/]eeg/*_eeg.{vhdr,edf,bdf,set,fif}``) as well as subject/session/eeg
subdirectories without requiring ``mne-bids``.

Implements the strict BIDS Inheritance Principle for sidecar discovery
(``*_electrodes.tsv``, ``*_coordsystem.json``, ``*_channels.tsv``):
a candidate sidecar matches an EEG recording only if every entity in the
sidecar (excluding ``space``) matches the recording's entities identically.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .schema import (
    AnalysisBundle,
    ElectrodeMontage,
    convert_coords_to_m,
)
from .validation import IngestionValidationError, validate_channel_names

__all__ = [
    "is_bids_eeg_dir",
    "inspect_bids_eeg",
    "read_bids_eeg",
    "_find_bids_sidecar",
    "_parse_bids_entities",
]

_BIDS_EEG_EXTS: tuple[str, ...] = (".vhdr", ".edf", ".bdf", ".set", ".fif")
_ENTITY_RE = re.compile(r"^([a-zA-Z0-9]+)-([a-zA-Z0-9]+)$")


def _parse_bids_entities(name_or_stem: str) -> dict[str, str]:
    """Extract BIDS ``key-value`` entities from a filename or stem."""
    stem = name_or_stem
    for ext in (".tsv", ".json", ".vhdr", ".edf", ".bdf", ".set", ".fif", ".eeg", ".vmrk"):
        if stem.lower().endswith(ext):
            stem = stem[: -len(ext)]
            break
    entities: dict[str, str] = {}
    for token in stem.split("_"):
        m = _ENTITY_RE.match(token)
        if m:
            entities[m.group(1)] = m.group(2)
    return entities


def _normalize_filter(value: str | int | None, prefix: str) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    pref = f"{prefix}-"
    if s.startswith(pref):
        s = s[len(pref) :]
    return s


def _entity_matches(actual: str | None, expected: str | None, *, numeric_run: bool = False) -> bool:
    if expected is None:
        return True
    if actual is None:
        return False
    if actual == expected:
        return True
    if numeric_run and actual.isdigit() and expected.isdigit():
        return int(actual) == int(expected)
    return False


def _find_all_bids_eeg_files(root: Path) -> list[Path]:
    """Recursively find all ``*_eeg.<ext>`` files under *root*, sorted deterministically."""
    found: list[Path] = []
    for ext in _BIDS_EEG_EXTS:
        found.extend(root.rglob(f"*_eeg{ext}"))
    # Exclude hidden/derivatives noise only if top-level sub-* recordings exist
    dedup = sorted({p.resolve(): p for p in found if p.is_file()}.values(), key=lambda x: str(x))
    return dedup


def is_bids_eeg_dir(path: str | Path) -> bool:
    """Return True if *path* is a BIDS-EEG root or subject/session/eeg directory."""
    p = Path(path)
    if not p.is_dir():
        return False
    has_desc = (p / "dataset_description.json").is_file()
    eeg_files = _find_all_bids_eeg_files(p)
    if not eeg_files:
        return False
    if has_desc:
        return True
    # Also recognize sub-* / ses-* / eeg subdirectories containing *_eeg.* files
    name = p.name
    if name.startswith("sub-") or name.startswith("ses-") or name == "eeg":
        return True
    return any(f.parent.name == "eeg" and "sub-" in f.name for f in eeg_files)


def _find_bids_root(start: Path, fallback_root: Path) -> Path:
    """Walk upward from *start* to locate ``dataset_description.json`` if present."""
    cur = start.resolve()
    fb = fallback_root.resolve()
    for parent in (cur, *cur.parents):
        if (parent / "dataset_description.json").is_file():
            return parent
        if parent == fb:
            break
    return fb


def _matches_entities(cand_entities: dict[str, str], eeg_entities: dict[str, str]) -> tuple[bool, int]:
    """Strict BIDS Inheritance Principle subset check.

    Every entity present in the candidate sidecar (other than ``space``) MUST
    be present with the exact same value in the EEG recording's entities.
    Returns ``(True, n_matched_entities)`` on match or ``(False, -1)`` on mismatch.
    """
    score = 0
    for k, v in cand_entities.items():
        if k == "space":
            continue
        if eeg_entities.get(k) != v:
            return False, -1
        score += 1
    return True, score


def _find_bids_sidecar(eeg_file: Path, suffix: str, *, root: Path) -> Path | None:
    """Locate the highest-precedence BIDS sidecar matching *eeg_file* up to *root*.

    Parameters
    ----------
    eeg_file : Path
        Target ``*_eeg.<ext>`` recording file.
    suffix : str
        Sidecar suffix such as ``"_electrodes.tsv"``, ``"_coordsystem.json"``,
        or ``"_channels.tsv"``.
    root : Path
        BIDS dataset root directory (search stops at *root*).
    """
    eeg_entities = _parse_bids_entities(eeg_file.name)
    root_resolved = root.resolve()
    cur = eeg_file.parent.resolve()

    depth = 0
    while True:
        candidates = sorted(cur.glob(f"*{suffix}"))
        best_path: Path | None = None
        best_score = -1
        for cand in candidates:
            if not cand.is_file():
                continue
            cand_entities = _parse_bids_entities(cand.name)
            ok, score = _matches_entities(cand_entities, eeg_entities)
            if ok and score > best_score:
                best_score = score
                best_path = cand
        if best_path is not None:
            return best_path
        if cur == root_resolved or cur.parent == cur:
            break
        cur = cur.parent
        depth += 1
        if depth > 10:
            break
    return None


def _read_bids_electrodes(
    electrodes_tsv: Path,
    coordsystem_json: Path | None = None,
) -> tuple[ElectrodeMontage | None, list[str], list[str], dict[str, Any]]:
    """Parse ``*_electrodes.tsv`` (+ optional ``*_coordsystem.json``) into an ElectrodeMontage."""
    companions = [str(electrodes_tsv)]
    transforms: list[str] = []
    meta: dict[str, Any] = {}

    coord_unit = "m"
    coord_system = "head"
    if coordsystem_json is not None and coordsystem_json.is_file():
        companions.append(str(coordsystem_json))
        try:
            cs_data = json.loads(coordsystem_json.read_text(encoding="utf-8"))
        except Exception as exc:
            raise IngestionValidationError(f"{coordsystem_json}: invalid JSON in coordsystem sidecar: {exc}") from exc
        raw_unit = str(cs_data.get("EEGCoordinateUnits", "")).strip()
        if raw_unit and raw_unit.lower() != "n/a":
            coord_unit = raw_unit
        raw_sys = str(cs_data.get("EEGCoordinateSystem", "")).strip()
        if raw_sys and raw_sys.lower() != "n/a":
            meta["EEGCoordinateSystem"] = raw_sys
        meta["EEGCoordinateUnits"] = coord_unit

    names: list[str] = []
    coords: list[list[float]] = []
    with open(electrodes_tsv, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            return None, companions, transforms, meta
        fields = {f.strip().lower(): f for f in reader.fieldnames if f}
        name_col = fields.get("name")
        x_col, y_col, z_col = fields.get("x"), fields.get("y"), fields.get("z")
        if not (name_col and x_col and y_col and z_col):
            raise IngestionValidationError(
                f"{electrodes_tsv}: electrodes.tsv must contain 'name', 'x', 'y', 'z' columns."
            )
        for row in reader:
            ch = str(row.get(name_col, "")).strip()
            if not ch:
                continue
            try:
                xv = float(row[x_col])
                yv = float(row[y_col])
                zv = float(row[z_col])
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(xv) and np.isfinite(yv) and np.isfinite(zv)):
                continue
            names.append(ch)
            coords.append([xv, yv, zv])

    if not names:
        return None, companions, transforms, meta

    pos_raw = np.asarray(coords, dtype=np.float64)
    pos_m, tr = convert_coords_to_m(pos_raw, coord_unit)
    if tr:
        transforms.append(tr)
    montage = ElectrodeMontage(
        ch_names=validate_channel_names(names, path=electrodes_tsv),
        positions=pos_m,
        coord_frame=coord_system,
        coord_unit="m",
    )
    return montage, companions, transforms, meta


def _read_bids_channels(channels_tsv: Path) -> tuple[list[str], list[str]]:
    """Parse ``*_channels.tsv`` and return ``(bad_channels, companion_files)``."""
    bads: list[str] = []
    with open(channels_tsv, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            return bads, [str(channels_tsv)]
        fields = {f.strip().lower(): f for f in reader.fieldnames if f}
        name_col = fields.get("name")
        status_col = fields.get("status")
        if name_col and status_col:
            for row in reader:
                status = str(row.get(status_col, "")).strip().lower()
                if status == "bad":
                    ch = str(row.get(name_col, "")).strip()
                    if ch:
                        bads.append(ch)
    return bads, [str(channels_tsv)]


def inspect_bids_eeg(path: str | Path) -> dict[str, Any]:
    """Summarize subjects, sessions, tasks, runs, and EEG recordings in a BIDS-EEG directory."""
    p = Path(path)
    eeg_files = _find_all_bids_eeg_files(p)
    subjects: list[str] = []
    sessions: list[str] = []
    tasks: list[str] = []
    runs: list[str] = []
    for f in eeg_files:
        ent = _parse_bids_entities(f.name)
        if "sub" in ent and ent["sub"] not in subjects:
            subjects.append(ent["sub"])
        if "ses" in ent and ent["ses"] not in sessions:
            sessions.append(ent["ses"])
        if "task" in ent and ent["task"] not in tasks:
            tasks.append(ent["task"])
        if "run" in ent and ent["run"] not in runs:
            runs.append(ent["run"])

    dataset_name: str | None = None
    desc_path = p / "dataset_description.json"
    if desc_path.is_file():
        try:
            dataset_name = json.loads(desc_path.read_text(encoding="utf-8")).get("Name")
        except Exception:
            dataset_name = None

    return {
        "dataset_name": dataset_name,
        "subjects": subjects,
        "sessions": sessions,
        "tasks": tasks,
        "runs": runs,
        "n_recordings": len(eeg_files),
        "eeg_files": [str(f) for f in eeg_files],
        "primary_file": str(eeg_files[0]) if eeg_files else None,
    }


def read_bids_eeg(
    path: str | Path,
    *,
    subject: str | None = None,
    session: str | None = None,
    task: str | None = None,
    run: str | int | None = None,
    **kwargs: Any,
) -> AnalysisBundle:
    """Load a BIDS-EEG recording with inherited electrode montage and channel status.

    Parameters
    ----------
    path : str | Path
        Path to a BIDS dataset root or ``sub-*`` / ``ses-*`` / ``eeg`` directory.
    subject, session, task, run : str | int | None, optional
        BIDS entity filters (prefixes like ``'sub-'`` or ``'task-'`` are optional).
    **kwargs
        Forwarded to the underlying format reader (``read_mne`` or ``read_eeglab``).

    Returns
    -------
    AnalysisBundle
        Loaded waveforms/epochs bundle with ``provenance.source_software = 'bids'``,
        calibrated ``montage`` (if ``*_electrodes.tsv`` exists), and
        ``aux['bad_channels']`` (from ``*_channels.tsv``).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")
    if not p.is_dir():
        raise IngestionValidationError(f"{p}: read_bids_eeg() expects a BIDS directory.")

    sub_f = _normalize_filter(subject, "sub")
    ses_f = _normalize_filter(session, "ses")
    task_f = _normalize_filter(task, "task")
    run_f = _normalize_filter(run, "run")

    all_files = _find_all_bids_eeg_files(p)
    if not all_files:
        raise IngestionValidationError(f"{p}: no BIDS *_eeg.* recordings found.")

    matched: list[Path] = []
    for f in all_files:
        ent = _parse_bids_entities(f.name)
        if not _entity_matches(ent.get("sub"), sub_f):
            continue
        if not _entity_matches(ent.get("ses"), ses_f):
            continue
        if not _entity_matches(ent.get("task"), task_f):
            continue
        if not _entity_matches(ent.get("run"), run_f, numeric_run=True):
            continue
        matched.append(f)

    if not matched:
        avail = [f.name for f in all_files[:8]]
        raise IngestionValidationError(
            f"{p}: no BIDS EEG recording matched filters "
            f"(subject={subject!r}, session={session!r}, task={task!r}, run={run!r}). "
            f"Available recordings: {avail}."
        )

    eeg_file = matched[0]
    bids_root = _find_bids_root(eeg_file.parent, p)
    eeg_entities = _parse_bids_entities(eeg_file.name)

    if eeg_file.suffix.lower() == ".set":
        from .eeglab import read_eeglab

        bundle = read_eeglab(eeg_file, **kwargs)
    else:
        from ..ingest import read_mne

        bundle = read_mne(eeg_file, **kwargs)

    # Sidecar discovery via strict BIDS Inheritance Principle
    companions = list(bundle.provenance.companion_files)
    transforms = list(bundle.provenance.transforms)

    elec_tsv = _find_bids_sidecar(eeg_file, "_electrodes.tsv", root=bids_root)
    coord_json = _find_bids_sidecar(eeg_file, "_coordsystem.json", root=bids_root)
    if elec_tsv is not None:
        montage, elec_comp, elec_tr, coord_meta = _read_bids_electrodes(elec_tsv, coord_json)
        companions.extend(elec_comp)
        transforms.extend(elec_tr)
        if coord_meta:
            bundle.aux["bids_coordsystem"] = coord_meta
        if montage is not None:
            # Align montage order to bundle.ch_names when all recording channels exist in electrodes.tsv
            pos_map = montage.to_pos_dict()
            if all(ch in pos_map for ch in bundle.ch_names):
                aligned_pos = np.vstack([pos_map[ch] for ch in bundle.ch_names])
                bundle.montage = ElectrodeMontage(
                    ch_names=list(bundle.ch_names),
                    positions=aligned_pos,
                    coord_frame=montage.coord_frame,
                    coord_unit="m",
                )
            else:
                bundle.montage = montage

    ch_tsv = _find_bids_sidecar(eeg_file, "_channels.tsv", root=bids_root)
    bad_channels: list[str] = []
    if ch_tsv is not None:
        bad_channels, ch_comp = _read_bids_channels(ch_tsv)
        companions.extend(ch_comp)

    bundle.aux["bad_channels"] = bad_channels
    bundle.aux["bids_entities"] = eeg_entities
    bundle.aux["bids_root"] = str(bids_root)
    bundle.aux["bids_recording"] = str(eeg_file)

    underlying_sw = bundle.provenance.source_software
    bundle.provenance.source_software = "bids"
    bundle.provenance.companion_files = list(dict.fromkeys(companions))
    bundle.provenance.transforms = transforms
    bundle.provenance.extra["underlying_software"] = underlying_sw
    bundle.provenance.extra["bids_entities"] = eeg_entities
    return bundle
