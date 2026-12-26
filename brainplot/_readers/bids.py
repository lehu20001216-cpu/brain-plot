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
from pathlib import Path
from typing import Any

import numpy as np

from .._inspect import (
    _entity_matches,
    _find_all_bids_eeg_files,
    _normalize_filter,
    _parse_bids_entities,
    inspect_bids_eeg,
    is_bids_eeg_dir,
)
from .._people import one_person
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


def read_bids_eeg(
    path: str | Path,
    *,
    subject: str | None = None,
    session: str | None = None,
    task: str | None = None,
    run: str | int | None = None,
    _discovered_files: list[Path] | None = None,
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

    all_files = (
        list(_discovered_files)
        if _discovered_files is not None
        else _find_all_bids_eeg_files(p, subject=sub_f, session=ses_f)
    )
    if not all_files:
        if sub_f is not None or ses_f is not None:
            raise IngestionValidationError(
                f"{p}: no BIDS EEG recording matched filters "
                f"(subject={subject!r}, session={session!r}, task={task!r}, run={run!r})."
            )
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

    if kwargs.pop("native", False):
        from .._load import _one
        from .._people import _read_people

        groups = kwargs.pop("groups", None)
        exclude = kwargs.pop("exclude", ())
        kwargs.pop("software", None)
        kwargs["bids_root"] = p
        if len(matched) == 1 and groups is None and not exclude:
            return _one(matched[0], **kwargs)
        files = {}
        for f in matched:
            entities = _parse_bids_entities(f.name)
            if "sub" not in entities:
                raise ValueError(f"{f}: missing BIDS subject.")
            files[f] = {
                "subject": "sub-" + entities["sub"],
                **{("session" if k == "ses" else k): v for k, v in entities.items() if k in ("ses", "task", "run")},
            }
        return _read_people(p, files, groups, exclude, kwargs)
    one_person(matched, p)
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


def apply_sidecars(data, eeg_file, root):
    """Attach inherited BIDS electrode positions and bad channels to MNE objects."""
    import mne

    root = _find_bids_root(eeg_file.parent, root)
    electrodes = _find_bids_sidecar(eeg_file, "_electrodes.tsv", root=root)
    channels = _find_bids_sidecar(eeg_file, "_channels.tsv", root=root)
    bads = _read_bids_channels(channels)[0] if channels else []
    coords = _find_bids_sidecar(eeg_file, "_coordsystem.json", root=root)
    montage = _read_bids_electrodes(electrodes, coords)[0] if electrodes else None
    for inst in data if isinstance(data, list) else [data]:
        if montage:
            inst.set_montage(
                mne.channels.make_dig_montage(ch_pos=montage.to_pos_dict(), coord_frame="head"), on_missing="ignore"
            )
        inst.info["bads"] = [c for c in inst.ch_names if c in inst.info["bads"] or c in bads]
