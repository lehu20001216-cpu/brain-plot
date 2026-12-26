"""Stdlib-only fast file and directory inspection for ``brainplot inspect``.

Designed to run with zero scientific-stack imports (no ``numpy``, ``scipy``,
``pandas``, ``matplotlib``, or ``mne`` at module load) so CLI and Python
triage stay fast. Format-specific binary/tabular sniffers (EEGLAB ``.set``,
FieldTrip ``.mat``, and legacy tabular/NPZ inspection) are lazy-imported only
inside their matching branches.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import struct
from typing import Any

__all__ = [
    "InspectionReport",
    "inspect_path",
    "is_bids_eeg_dir",
    "inspect_bids_eeg",
    "_BIDS_EEG_EXTS",
    "_ENTITY_RE",
    "_parse_bids_entities",
    "_normalize_filter",
    "_entity_matches",
    "_iter_bids_eeg_files",
    "_find_all_bids_eeg_files",
    "_find_companions",
    "_find_mne_files_in_dir",
    "_select_fieldtrip_directory_files",
]

_BIDS_EEG_EXTS: tuple[str, ...] = (".vhdr", ".edf", ".bdf", ".set", ".fif")
_BIDS_EEG_SUFFIXES: tuple[str, ...] = tuple(f"_eeg{ext}" for ext in _BIDS_EEG_EXTS)
_BIDS_PRUNE_DIRS: frozenset[str] = frozenset({"derivatives", "sourcedata", "code", "stimuli"})
_ENTITY_RE = re.compile(r"^([a-zA-Z0-9]+)-([a-zA-Z0-9]+)$")


@dataclass
class InspectionReport:
    """Structured triage report returned by :func:`inspect_path`."""

    path: str
    software: str
    artifact_type: str
    companion_files: list[str] = field(default_factory=list)
    n_channels: int | None = None
    n_times: int | None = None
    n_freqs: int | None = None
    n_states: int | None = None
    sfreq: float | None = None
    time_range_ms: tuple[float, float] | None = None
    recommended_modules: list[str] = field(default_factory=list)
    recommended_plugins: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "software": self.software,
            "artifact_type": self.artifact_type,
            "companion_files": list(self.companion_files),
            "n_channels": self.n_channels,
            "n_times": self.n_times,
            "n_freqs": self.n_freqs,
            "n_states": self.n_states,
            "sfreq": self.sfreq,
            "time_range_ms": list(self.time_range_ms) if self.time_range_ms is not None else None,
            "recommended_modules": list(self.recommended_modules),
            "recommended_plugins": list(self.recommended_plugins),
            "details": dict(self.details),
        }


def _recommendations_for(artifact_type: str) -> tuple[list[str], list[str]]:
    mapping: dict[str, tuple[list[str], list[str]]] = {
        "waveforms": (["brainplot.erp", "brainplot.topo", "brainplot.microstate"], ["brainplot.ppt"]),
        "epochs": (["brainplot.erp", "brainplot.topo", "brainplot.tfr"], ["brainplot.ppt"]),
        "tfr": (["brainplot.tfr"], ["brainplot.ppt"]),
        "templates": (["brainplot.microstate", "brainplot.topo"], ["brainplot.ppt"]),
        "segmentation": (["brainplot.microstate"], ["brainplot.ppt"]),
        "stats": (["brainplot.stats", "brainplot.topo"], ["brainplot.ppt"]),
        "source": (["brainplot.source"], ["brainplot.ppt"]),
        "nifti_volume": (["brainplot.source"], ["brainplot.ppt"]),
        "ica": (["brainplot.ica", "brainplot.topo"], ["brainplot.ppt"]),
        "montage": (["brainplot.topo"], []),
    }
    mapping["raw"] = ([], [])
    mapping["evoked"] = mapping["waveforms"]
    return mapping.get(artifact_type, (["brainplot.erp"], []))


# ---------------------------------------------------------------------------
# Stdlib-only BIDS-EEG entity parsing & single-pass pruned traversal
# ---------------------------------------------------------------------------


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


def _iter_bids_eeg_files(
    root: Path,
    *,
    subject: str | None = None,
    session: str | None = None,
) -> Iterator[Path]:
    """Yield ``*_eeg.<ext>`` files under *root* in a single pruned ``os.walk`` pass.

    When *subject* or *session* filters are supplied and matching ``sub-*`` /
    ``ses-*`` subdirectories exist, descends directly into those branches without
    visiting unrelated subjects or ``derivatives`` / ``sourcedata``.
    """
    sub_f = _normalize_filter(subject, "sub")
    ses_f = _normalize_filter(session, "ses")

    start_dir = root
    if sub_f is not None and start_dir.name != f"sub-{sub_f}":
        sub_cand = start_dir / f"sub-{sub_f}"
        if sub_cand.is_dir():
            start_dir = sub_cand
    if ses_f is not None and start_dir.name != f"ses-{ses_f}":
        ses_cand = start_dir / f"ses-{ses_f}"
        if ses_cand.is_dir():
            start_dir = ses_cand

    start_str = str(start_dir)
    for dirpath, dirnames, filenames in os.walk(start_str):
        is_start = dirpath == start_str
        # Always prune hidden directories
        pruned = [d for d in dirnames if not d.startswith(".")]
        # Prune derivatives/sourcedata/code/stimuli at BIDS root when standard sub-* dirs exist
        if is_start and any(d.startswith("sub-") for d in pruned):
            pruned = [d for d in pruned if d not in _BIDS_PRUNE_DIRS]
        # Prune non-matching sub-* / ses-* branches when filters are active
        if sub_f is not None and any(d.startswith("sub-") for d in pruned):
            target_sub = f"sub-{sub_f}"
            pruned = [d for d in pruned if not d.startswith("sub-") or d == target_sub]
        if ses_f is not None and any(d.startswith("ses-") for d in pruned):
            target_ses = f"ses-{ses_f}"
            pruned = [d for d in pruned if not d.startswith("ses-") or d == target_ses]
        pruned.sort()
        dirnames[:] = pruned

        if filenames:
            base = Path(dirpath)
            for fname in sorted(filenames):
                if fname.lower().endswith(_BIDS_EEG_SUFFIXES):
                    yield base / fname


def _find_all_bids_eeg_files(
    root: Path,
    *,
    subject: str | None = None,
    session: str | None = None,
) -> list[Path]:
    """Find all ``*_eeg.<ext>`` files under *root* in a single pruned walk, sorted deterministically."""
    found: list[Path] = list(_iter_bids_eeg_files(root, subject=subject, session=session))
    if not found:
        return []
    seen: set[str] = set()
    dedup: list[Path] = []
    for p in found:
        key = str(p)
        if key not in seen:
            seen.add(key)
            dedup.append(p)
    dedup.sort(key=str)
    return dedup


def is_bids_eeg_dir(path: str | Path) -> bool:
    """Return True if *path* is a BIDS-EEG root or subject/session/eeg directory (early-exit)."""
    p = Path(path)
    if not p.is_dir():
        return False
    has_desc = (p / "dataset_description.json").is_file()
    name = p.name
    is_bids_subdir = name.startswith("sub-") or name.startswith("ses-") or name == "eeg"
    for f in _iter_bids_eeg_files(p):
        if has_desc or is_bids_subdir:
            return True
        if f.parent.name == "eeg" and "sub-" in f.name:
            return True
    return False


def inspect_bids_eeg(path: str | Path, *, _eeg_files: list[Path] | None = None) -> dict[str, Any]:
    """Summarize subjects, sessions, tasks, runs, and EEG recordings in a BIDS-EEG directory."""
    p = Path(path)
    eeg_files = _eeg_files if _eeg_files is not None else _find_all_bids_eeg_files(p)
    subjects: list[str] = []
    sessions: list[str] = []
    tasks: list[str] = []
    runs: list[str] = []
    seen_sub: set[str] = set()
    seen_ses: set[str] = set()
    seen_task: set[str] = set()
    seen_run: set[str] = set()
    for f in eeg_files:
        ent = _parse_bids_entities(f.name)
        sub = ent.get("sub")
        if sub is not None and sub not in seen_sub:
            seen_sub.add(sub)
            subjects.append(sub)
        ses = ent.get("ses")
        if ses is not None and ses not in seen_ses:
            seen_ses.add(ses)
            sessions.append(ses)
        task = ent.get("task")
        if task is not None and task not in seen_task:
            seen_task.add(task)
            tasks.append(task)
        run = ent.get("run")
        if run is not None and run not in seen_run:
            seen_run.add(run)
            runs.append(run)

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


# ---------------------------------------------------------------------------
# Stdlib-only MNE directory discovery (shallow & recursive group-aware)
# ---------------------------------------------------------------------------


def _classify_mne_file(name_low: str) -> int | None:
    """Return priority rank (0..9) for MNE/neurophysiology filenames, or None if unrelated."""
    if name_low.endswith("-ave.fif"):
        return 0
    if name_low.endswith("-epo.fif"):
        return 1
    if name_low.endswith("-tfr.h5"):
        return 2
    if name_low.endswith("-psd.h5"):
        return 3
    if name_low.endswith("-spectrum.h5"):
        return 4
    if name_low.endswith(".vhdr"):
        return 5
    if name_low.endswith(".edf"):
        return 6
    if name_low.endswith(".bdf"):
        return 7
    if name_low.endswith(".stc"):
        return 8
    if name_low.endswith((".fif", "-ica.fif.gz", "_ica.fif.gz")):
        return 9
    return None


def _find_mne_files_in_dir(root: Path, *, recursive: bool = True) -> list[Path]:
    """Discover MNE files under *root* in a single pass, ordered by format priority then path."""
    ranked: list[tuple[int, str, Path]] = []
    if not recursive:
        try:
            with os.scandir(root) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    rank = _classify_mne_file(entry.name.lower())
                    if rank is not None:
                        p = Path(entry.path)
                        ranked.append((rank, str(p), p))
        except OSError:
            return []
    else:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            base = Path(dirpath)
            for fname in filenames:
                rank = _classify_mne_file(fname.lower())
                if rank is not None:
                    p = base / fname
                    ranked.append((rank, str(p), p))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in ranked]


def _group_mne_files(root: Path, mne_files: list[Path]) -> tuple[list[str], dict[str, list[str]]]:
    """Group nested MNE files by their first-level subdirectory under *root*."""
    by_group: dict[str, list[str]] = {}
    for f in mne_files:
        try:
            rel = f.relative_to(root)
        except ValueError:
            continue
        if len(rel.parts) >= 2:
            grp = rel.parts[0]
            by_group.setdefault(grp, []).append(str(f))
    groups = sorted(by_group.keys())
    return groups, {g: by_group[g] for g in groups}


# ---------------------------------------------------------------------------
# Lightweight single-file & directory fingerprinting
# ---------------------------------------------------------------------------


def _delegate_legacy_inspect(p: Path) -> InspectionReport:
    """Delegate tabular, NPZ, and generic MNE formats to ``brainplot._readers.tabular``."""
    from ._readers import tabular

    try:
        raw: dict[str, Any] = tabular.inspect_path(p)
    except Exception as exc:
        raw = {"path": str(p), "detected_kind": "unknown", "error": str(exc), "recommended_modules": []}

    kind = str(raw.get("detected_kind", "unknown"))
    suf = p.suffix.lower() if p.is_file() else ""
    name_low = p.name.lower() if p.is_file() else ""
    if kind == "nifti_volume" or suf == ".nii" or name_low.endswith(".nii.gz"):
        software = "nifti"
    elif suf == ".npz" or kind.endswith("_npz") or kind == "microstate_templates":
        software = "brainplot_npz"
    elif suf in (".fif", ".stc", ".edf", ".bdf", ".vhdr", ".snirf") or kind in (
        "mne_or_neuro_recording",
        "tfr_h5",
        "source_stc",
    ):
        software = "mne"
    elif (
        suf in (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet", ".json", ".sav")
        and (suf != ".txt" or kind != "unknown")
    ) or "table" in kind:
        software = "tabular"
    else:
        software = "unknown"

    art_map = {
        "microstate_templates": "templates",
        "tfr_npz": "tfr",
        "tfr_h5": "tfr",
        "psd_npz": "tfr",
        "source_stc": "source",
        "cluster_run": "stats",
        "erp_table": "waveforms",
        "mne_or_neuro_recording": "epochs",
    }
    artifact_type = art_map.get(kind, kind)
    mods = list(raw.get("recommended_modules", []))
    matched_plugins = list(raw.get("matched_plugins", []))
    return InspectionReport(
        path=str(p),
        software=software,
        artifact_type=artifact_type,
        recommended_modules=mods,
        recommended_plugins=matched_plugins,
        details={"legacy_inspect": raw},
    )


def _sniff_text_head(path: Path, n_lines: int = 4) -> list[str]:
    lines: list[str] = []
    with open(path, encoding="utf8", errors="replace") as fh:
        for _ in range(n_lines * 3):
            ln = fh.readline()
            if not ln:
                break
            if ln.strip():
                lines.append(ln.strip())
                if len(lines) >= n_lines:
                    break
    return lines


def _find_companions(p: Path, extensions: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    for ext in extensions:
        exact = p.parent / f"{p.stem}{ext}"
        if exact.is_file() and exact != p:
            found.append(str(exact))
        else:
            siblings = [s for s in sorted(p.parent.glob(f"*{ext}")) if s != p]
            if len(siblings) == 1:
                found.append(str(siblings[0]))
    return found


def _inspect_single_file(p: Path) -> InspectionReport:
    suf = p.suffix.lower()

    # --- Cartool ---
    if suf in (".ep", ".eph", ".sef", ".seg", ".xyz", ".els"):
        head = [] if suf == ".sef" else _sniff_text_head(p, 3)
        companions = _find_companions(p, (".xyz", ".els", ".eph")) if suf in (".ep", ".eph", ".sef") else []
        n_ch = n_t = n_states = None
        sfreq = None
        if suf == ".sef":
            artifact = "waveforms"
            with open(p, "rb") as fh:
                raw_hdr = fh.read(34)
            if len(raw_hdr) >= 20 and raw_hdr[:4] == b"SE01":
                _, n_ch_v, _, n_tf_v, sfreq_v = struct.unpack_from("<4siiif", raw_hdr, 0)
                n_ch, n_t, sfreq = int(n_ch_v), int(n_tf_v), float(sfreq_v)
        elif suf == ".eph" and head:
            parts = head[0].split()
            if len(parts) >= 3:
                try:
                    n_ch, n_t, sfreq_raw = int(parts[0]), int(parts[1]), float(parts[2])
                    if sfreq_raw == 0.0:
                        artifact = "templates"
                        n_states = n_t
                        n_t = None
                    else:
                        artifact = "waveforms"
                        sfreq = sfreq_raw
                except ValueError:
                    artifact = "waveforms"
            else:
                artifact = "waveforms"
        elif suf == ".ep":
            artifact = "waveforms"
            if head:
                n_ch = len(head[0].split())
        elif suf == ".seg":
            artifact = "segmentation"
            if head:
                parts = head[0].split()
                if len(parts) >= 3:
                    try:
                        n_states, _, n_t = int(parts[0]), int(parts[1]), int(parts[2])
                    except ValueError:
                        pass
        else:
            artifact = "montage"
            if suf == ".xyz" and head:
                try:
                    n_ch = int(head[0].split()[0])
                except (ValueError, IndexError):
                    pass
            elif suf == ".els" and len(head) >= 2:
                try:
                    n_ch = int(head[1])
                except ValueError:
                    pass
        mods, plugins = _recommendations_for(artifact)
        return InspectionReport(
            path=str(p),
            software="cartool",
            artifact_type=artifact,
            companion_files=companions,
            n_channels=n_ch,
            n_times=n_t,
            n_states=n_states,
            sfreq=sfreq,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )

    # --- BESA ---
    if suf in (".avr", ".mul", ".tfc", ".elp", ".bsa") or (
        suf == ".dat" and "<TValues>" in "\n".join(_sniff_text_head(p, 8))
    ):
        head = _sniff_text_head(p, 4)
        companions = []
        n_ch = n_t = n_f = None
        sfreq = None
        time_range = None
        if suf == ".avr" and head:
            artifact = "waveforms"
            companions = _find_companions(p, (".elp",))
            m_npts = re.search(r"Npts=\s*(\d+)", head[0])
            m_nch = re.search(r"Nchan=\s*(\d+)", head[0])
            m_tsb = re.search(r"TSB=\s*([+-]?[\d.]+)", head[0])
            m_di = re.search(r"DI=\s*([+-]?[\d.]+)", head[0])
            if m_nch:
                n_ch = int(m_nch.group(1))
            if m_npts:
                n_t = int(m_npts.group(1))
            if m_di and float(m_di.group(1)) > 0:
                di = float(m_di.group(1))
                sfreq = 1000.0 / di
                if m_tsb and n_t:
                    tsb = float(m_tsb.group(1))
                    time_range = (tsb, tsb + (n_t - 1) * di)
        elif suf == ".mul" and head:
            artifact = "waveforms"
            companions = _find_companions(p, (".elp",))
            m_tp = re.search(r"TimePoints=\s*(\d+)", head[0])
            m_ch = re.search(r"Channels=\s*(\d+)", head[0])
            m_si = re.search(r"SamplingInterval\[ms\]=\s*([+-]?[\d.]+)", head[0])
            if m_ch:
                n_ch = int(m_ch.group(1))
            if m_tp:
                n_t = int(m_tp.group(1))
            if m_si and float(m_si.group(1)) > 0:
                sfreq = 1000.0 / float(m_si.group(1))
        elif suf == ".tfc" and head:
            artifact = "tfr"
            companions = _find_companions(p, (".elp",))
            m_nt = re.search(r"NumberTimeSamples=\s*(\d+)", head[0])
            m_nf = re.search(r"NumberFrequencies=\s*(\d+)", head[0])
            m_nc = re.search(r"NumberChannels=\s*(\d+)", head[0])
            if m_nc:
                n_ch = int(m_nc.group(1))
            if m_nt:
                n_t = int(m_nt.group(1))
            if m_nf:
                n_f = int(m_nf.group(1))
        elif suf == ".elp":
            artifact = "montage"
        else:
            artifact = "stats"
            companions = _find_companions(p, (".elp", ".csv"))
        mods, plugins = _recommendations_for(artifact)
        return InspectionReport(
            path=str(p),
            software="besa",
            artifact_type=artifact,
            companion_files=companions,
            n_channels=n_ch,
            n_times=n_t,
            n_freqs=n_f,
            sfreq=sfreq,
            time_range_ms=time_range,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )

    # --- EEGLAB (lazy-imports scipy/numpy sniffer only for .set) ---
    if suf in (".set", ".erp", ".daterp", ".datersp", ".datspec", ".study"):
        companions = _find_companions(p, (".fdt",)) if suf == ".set" else []
        art_map = {
            ".set": "epochs",
            ".erp": "evoked",
            ".daterp": "waveforms",
            ".datersp": "tfr",
            ".datspec": "tfr",
            ".study": "study",
        }
        artifact = art_map[suf]
        n_ch = n_t = None
        sfreq = None
        if suf == ".set":
            try:
                from ._readers.eeglab import sniff_eeglab_set

                info = sniff_eeglab_set(p)
                artifact = str(info["artifact_type"])
                n_ch = info["n_channels"]
                n_t = info["n_times"]
                sfreq = info["sfreq"]
                companions = list(info["companion_files"])
            except Exception:
                pass
        mods, plugins = _recommendations_for(artifact)
        return InspectionReport(
            path=str(p),
            software="eeglab",
            artifact_type=artifact,
            companion_files=companions,
            n_channels=n_ch,
            n_times=n_t,
            sfreq=sfreq,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )

    # --- FieldTrip (.mat) (lazy-imports scipy/numpy sniffer) ---
    if suf == ".mat":
        from ._readers.fieldtrip import sniff_fieldtrip_mat

        info = sniff_fieldtrip_mat(p)
        artifact = str(info.get("artifact_type", "unknown"))
        mods, plugins = _recommendations_for(artifact)
        return InspectionReport(
            path=str(p),
            software="fieldtrip",
            artifact_type=artifact,
            recommended_modules=mods,
            recommended_plugins=plugins,
            details=info,
        )

    # --- Native MNE / Neurophysiology formats ---
    name_low = p.name.lower()
    if suf in (".vhdr", ".edf", ".bdf"):
        companions = _find_companions(p, (".eeg", ".vmrk")) if suf == ".vhdr" else []
        mods, plugins = _recommendations_for("raw")
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type="raw",
            companion_files=companions,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )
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
        mods, plugins = _recommendations_for("source")
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type="source",
            companion_files=companions,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )
    if name_low.endswith("-psd.h5") or name_low.endswith("-spectrum.h5"):
        mods, plugins = _recommendations_for("tfr")
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type="tfr",
            recommended_modules=mods,
            recommended_plugins=plugins,
            details={"measure": "psd"},
        )
    if name_low.endswith("-tfr.h5"):
        mods, plugins = _recommendations_for("tfr")
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type="tfr",
            recommended_modules=mods,
            recommended_plugins=plugins,
        )
    if name_low.endswith(".nii") or name_low.endswith(".nii.gz"):
        mods, plugins = _recommendations_for("nifti_volume")
        return InspectionReport(
            path=str(p),
            software="nifti",
            artifact_type="nifti_volume",
            recommended_modules=mods,
            recommended_plugins=plugins,
        )
    if (
        name_low.endswith("-ica.fif")
        or name_low.endswith("-ica.fif.gz")
        or name_low.endswith("_ica.fif")
        or name_low.endswith("_ica.fif.gz")
    ):
        mods, plugins = _recommendations_for("ica")
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type="ica",
            recommended_modules=mods,
            recommended_plugins=plugins,
        )
    if name_low.endswith(("-ave.fif", "-raw.fif", "_raw.fif", "_eeg.fif")):
        art = {"-ave.fif": "waveforms"}.get(name_low[-8:], "raw")
        mods, plugins = _recommendations_for(art)
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type=art,
            recommended_modules=mods,
            recommended_plugins=plugins,
        )
    if name_low.endswith("-epo.fif"):
        mods, plugins = _recommendations_for("epochs")
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type="epochs",
            recommended_modules=mods,
            recommended_plugins=plugins,
        )

    return _delegate_legacy_inspect(p)


def _select_fieldtrip_directory_files(
    mats: list[Path],
) -> tuple[Path, Path | None, list[Path], dict[str, Any] | None]:
    """Prioritize data structs (timelock/freq/stat/source) over montage structs (elec/grad/layout)."""
    from ._readers.fieldtrip import sniff_fieldtrip_mat

    data_mats: list[Path] = []
    elec_mats: list[Path] = []
    other_mats: list[Path] = []
    sniffed: dict[Path, dict[str, Any]] = {}
    for cand in mats:
        try:
            info = sniff_fieldtrip_mat(cand)
            sniffed[cand] = info
            ft_type = info.get("ft_type")
        except Exception:
            ft_type = "unknown"
        if ft_type in ("timelock", "freq", "stat", "source"):
            data_mats.append(cand)
        elif ft_type == "elec":
            elec_mats.append(cand)
        else:
            other_mats.append(cand)
    primary = data_mats[0] if data_mats else (other_mats[0] if other_mats else elec_mats[0])
    coords = elec_mats[0] if (elec_mats and elec_mats[0] != primary) else None
    companions = [m for m in mats if m != primary]
    return primary, coords, companions, sniffed.get(primary)


def _inspect_directory(p: Path) -> InspectionReport:
    """Single-pass shallow-first directory inspection (at most one recursive ``os.walk``)."""
    top_files: list[Path] = []
    top_dirs: list[Path] = []
    with os.scandir(p) as it:
        for entry in it:
            if entry.name.startswith("."):
                continue
            if entry.is_file():
                top_files.append(Path(entry.path))
            elif entry.is_dir():
                top_dirs.append(Path(entry.path))
    top_files.sort(key=str)
    top_dirs.sort(key=str)

    top_file_names = {f.name for f in top_files}
    has_desc = "dataset_description.json" in top_file_names
    dir_name = p.name
    is_bids_subdir = dir_name.startswith(("sub-", "ses-")) or dir_name == "eeg"
    has_bids_marker = (
        has_desc
        or is_bids_subdir
        or any(d.name.startswith(("sub-", "ses-")) or d.name == "eeg" for d in top_dirs)
        or any(f.name.lower().endswith(_BIDS_EEG_SUFFIXES) for f in top_files)
    )

    # 1. BIDS-EEG directory (checked first so BIDS roots containing .vhdr/.edf/.bdf/.set/.fif resolve as BIDS)
    if has_bids_marker:
        eeg_files = _find_all_bids_eeg_files(p)
        if eeg_files and (
            has_desc or is_bids_subdir or any(f.parent.name == "eeg" and "sub-" in f.name for f in eeg_files)
        ):
            bids_info = inspect_bids_eeg(p, _eeg_files=eeg_files)
            mods, plugins = _recommendations_for("waveforms")
            return InspectionReport(
                path=str(p),
                software="bids",
                artifact_type="waveforms",
                recommended_modules=mods,
                recommended_plugins=plugins,
                details=bids_info,
            )

    # 2. Shallow top-level format checks (zero recursion!)
    top_by_ext: dict[str, list[Path]] = {}
    top_mne_ranked: list[tuple[int, str, Path]] = []
    top_besa_results: list[Path] = []
    for f in top_files:
        name = f.name
        low = name.lower()
        ext = f.suffix.lower()
        top_by_ext.setdefault(ext, []).append(f)
        if name.endswith("Results.dat") or ext == ".bsa":
            top_besa_results.append(f)
        rank = _classify_mne_file(low)
        if rank is not None:
            top_mne_ranked.append((rank, str(f), f))

    # Top-level BESA Statistics cluster results
    if top_besa_results:
        top_besa_results.sort(key=lambda x: (0 if x.name.endswith("Results.dat") else 1, str(x)))
        companions = [str(f) for f in top_by_ext.get(".elp", []) + top_by_ext.get(".csv", [])]
        if top_dirs:
            for dirpath, dirnames, filenames in os.walk(p):
                if dirpath == str(p):
                    dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                    continue
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                base = Path(dirpath)
                for fname in sorted(filenames):
                    low_f = fname.lower()
                    if low_f.endswith((".elp", ".csv")):
                        companions.append(str(base / fname))
            companions.sort(key=lambda s: (0 if s.lower().endswith(".elp") else 1, s))
        mods, plugins = _recommendations_for("stats")
        return InspectionReport(
            path=str(p),
            software="besa",
            artifact_type="stats",
            companion_files=companions,
            recommended_modules=mods,
            recommended_plugins=plugins,
            details={"primary_results": str(top_besa_results[0])},
        )

    # Cartool directory (shallow)
    cartool_data = (
        top_by_ext.get(".eph", []) + top_by_ext.get(".sef", []) + top_by_ext.get(".ep", []) + top_by_ext.get(".seg", [])
    )
    if cartool_data:
        primary_report = _inspect_single_file(cartool_data[0])
        coords = top_by_ext.get(".xyz", []) + top_by_ext.get(".els", [])
        primary_report.path = str(p)
        primary_report.companion_files = [str(c) for c in coords]
        primary_report.details["primary_file"] = str(cartool_data[0])
        return primary_report

    # EEGLAB directory (shallow)
    eeglab_files = (
        top_by_ext.get(".study", [])
        + top_by_ext.get(".erp", [])
        + top_by_ext.get(".daterp", [])
        + top_by_ext.get(".datersp", [])
        + top_by_ext.get(".set", [])
    )
    if eeglab_files:
        primary_report = _inspect_single_file(eeglab_files[0])
        primary_report.path = str(p)
        primary_report.details["primary_file"] = str(eeglab_files[0])
        return primary_report

    # BESA waveform/TFR directory (shallow)
    besa_files = top_by_ext.get(".tfc", []) + top_by_ext.get(".avr", []) + top_by_ext.get(".mul", [])
    if besa_files:
        primary_report = _inspect_single_file(besa_files[0])
        elps = top_by_ext.get(".elp", [])
        primary_report.path = str(p)
        primary_report.companion_files = [str(e) for e in elps]
        primary_report.details["primary_file"] = str(besa_files[0])
        return primary_report

    # FieldTrip directory (shallow — never descends into archived subdirs!)
    mats = top_by_ext.get(".mat", [])
    if mats:
        primary, coords, companions_ft, primary_info = _select_fieldtrip_directory_files(mats)
        if primary_info is None:
            from ._readers.fieldtrip import sniff_fieldtrip_mat

            primary_info = sniff_fieldtrip_mat(primary)
        artifact = str(primary_info.get("artifact_type", "unknown"))
        mods, plugins = _recommendations_for(artifact)
        details = dict(primary_info)
        details["primary_file"] = str(primary)
        if coords is not None:
            details["coords_file"] = str(coords)
        return InspectionReport(
            path=str(p),
            software="fieldtrip",
            artifact_type=artifact,
            companion_files=[str(m) for m in companions_ft] if companions_ft else [],
            recommended_modules=mods,
            recommended_plugins=plugins,
            details=details,
        )

    # Native MNE directory (shallow)
    if top_mne_ranked:
        top_mne_ranked.sort(key=lambda item: (item[0], item[1]))
        mne_files = [item[2] for item in top_mne_ranked]
        primary_report = _inspect_single_file(mne_files[0])
        primary_report.path = str(p)
        primary_report.details["primary_file"] = str(mne_files[0])
        if len(mne_files) > 1:
            primary_report.details["all_files"] = [str(f) for f in mne_files]
        return primary_report

    # Non-EEG BIDS dataset or cluster_run (delegates cleanly without extra generic walk)
    if has_desc or ("participants.tsv" in top_file_names and any(d.name.startswith("sub-") for d in top_dirs)):
        return _delegate_legacy_inspect(p)
    if "run_metadata.json" in top_file_names and "time_axis.csv" in top_file_names:
        return _delegate_legacy_inspect(p)

    # 3. Single-pass recursive scan for nested BESA cluster projects, nested MNE group folders,
    #    non-standard nested BIDS, or generic directory counts (at most ONE os.walk!).
    besa_results_dat: list[Path] = []
    besa_results_bsa: list[Path] = []
    besa_elps: list[Path] = []
    besa_csvs: list[Path] = []
    nested_bids_eeg: list[Path] = []
    nested_mne_ranked: list[tuple[int, str, Path]] = []
    counts = {
        "epo_fif": 0,
        "ave_fif": 0,
        "eeglab_set": 0,
        "tfr_h5": 0,
        "stc": 0,
        "csv": 0,
        "npz": 0,
    }

    for dirpath, dirnames, filenames in os.walk(p):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        base = Path(dirpath)
        parent_is_eeg = base.name == "eeg"
        for fname in sorted(filenames):
            low = fname.lower()
            fpath = base / fname
            if fname.endswith("Results.dat"):
                besa_results_dat.append(fpath)
            elif low.endswith(".bsa"):
                besa_results_bsa.append(fpath)
            if low.endswith(".elp"):
                besa_elps.append(fpath)
            elif low.endswith(".csv"):
                besa_csvs.append(fpath)
                counts["csv"] += 1
            elif low.endswith(".set"):
                counts["eeglab_set"] += 1
            elif low.endswith(".npz"):
                counts["npz"] += 1

            if parent_is_eeg and "sub-" in fname and low.endswith(_BIDS_EEG_SUFFIXES):
                nested_bids_eeg.append(fpath)

            rank = _classify_mne_file(low)
            if rank is not None:
                nested_mne_ranked.append((rank, str(fpath), fpath))
                if rank == 0:
                    counts["ave_fif"] += 1
                elif rank == 1:
                    counts["epo_fif"] += 1
                elif rank == 2:
                    counts["tfr_h5"] += 1
                elif rank == 8:
                    counts["stc"] += 1

    if nested_bids_eeg:
        nested_bids_eeg.sort(key=str)
        bids_info = inspect_bids_eeg(p, _eeg_files=nested_bids_eeg)
        mods, plugins = _recommendations_for("waveforms")
        return InspectionReport(
            path=str(p),
            software="bids",
            artifact_type="waveforms",
            recommended_modules=mods,
            recommended_plugins=plugins,
            details=bids_info,
        )

    besa_results = sorted(besa_results_dat, key=str) + sorted(besa_results_bsa, key=str)
    if besa_results:
        companions = [str(f) for f in sorted(besa_elps, key=str) + sorted(besa_csvs, key=str)]
        mods, plugins = _recommendations_for("stats")
        return InspectionReport(
            path=str(p),
            software="besa",
            artifact_type="stats",
            companion_files=companions,
            recommended_modules=mods,
            recommended_plugins=plugins,
            details={"primary_results": str(besa_results[0])},
        )

    if nested_mne_ranked:
        nested_mne_ranked.sort(key=lambda item: (item[0], item[1]))
        mne_files = [item[2] for item in nested_mne_ranked]
        groups, files_by_group = _group_mne_files(p, mne_files)
        primary_report = _inspect_single_file(mne_files[0])
        primary_report.path = str(p)
        primary_report.details["primary_file"] = str(mne_files[0])
        primary_report.details["all_files"] = [str(f) for f in mne_files]
        primary_report.details["n_files"] = len(mne_files)
        primary_report.details["nested"] = True
        if groups:
            primary_report.details["groups"] = groups
            primary_report.details["files_by_group"] = files_by_group
        return primary_report

    # Generic directory fallback constructed directly from the single os.walk pass (zero pandas/numpy import)
    mods_generic: list[str] = []
    if counts["epo_fif"] or counts["ave_fif"] or counts["eeglab_set"]:
        mods_generic.append("brainplot.erp")
    if counts["epo_fif"] or counts["tfr_h5"]:
        mods_generic.append("brainplot.tfr")
    if counts["epo_fif"] or counts["stc"]:
        mods_generic.append("brainplot.source")
    if counts["npz"]:
        mods_generic.append("brainplot.microstate / brainplot.stats")
    if counts["csv"]:
        mods_generic.append("brainplot.stats / brainplot.behavior")
    raw_dir = {
        "path": str(p),
        "detected_kind": "directory",
        "counts": counts,
        "recommended_modules": mods_generic,
    }
    return InspectionReport(
        path=str(p),
        software="unknown",
        artifact_type="directory",
        recommended_modules=mods_generic,
        recommended_plugins=[],
        details={"legacy_inspect": raw_dir},
    )


def inspect_path(path: str | Path) -> InspectionReport:
    """Fingerprint a file or directory to identify software, artifact type, companions, and plotting targets."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")
    if p.is_file():
        return _inspect_single_file(p)
    return _inspect_directory(p)
