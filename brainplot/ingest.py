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

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ._display import Display
from ._readers.besa import read_besa
from ._readers.bids import inspect_bids_eeg, is_bids_eeg_dir, read_bids_eeg
from ._readers.cartool import read_cartool
from ._readers.eeg_io import read_epochs_any
from ._readers.eeglab import read_eeglab, sniff_eeglab_set
from ._readers.fieldtrip import read_fieldtrip, sniff_fieldtrip_mat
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
    "read_tabular",
]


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
    return mapping.get(artifact_type, (["brainplot.erp"], []))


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
            import struct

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
        companions: list[str] = []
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

    # --- EEGLAB ---
    if suf in (".set", ".daterp", ".datersp", ".datspec", ".study"):
        companions = _find_companions(p, (".fdt",)) if suf == ".set" else []
        art_map = {
            ".set": "epochs",
            ".daterp": "waveforms",
            ".datersp": "tfr",
            ".datspec": "tfr",
            ".study": "waveforms",
        }
        artifact = art_map[suf]
        n_ch = n_t = None
        sfreq = None
        if suf == ".set":
            try:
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

    # --- FieldTrip (.mat) ---
    if suf == ".mat":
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
        mods, plugins = _recommendations_for("waveforms")
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type="waveforms",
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
    if name_low.endswith("-ave.fif"):
        mods, plugins = _recommendations_for("waveforms")
        return InspectionReport(
            path=str(p),
            software="mne",
            artifact_type="waveforms",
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
    # BIDS-EEG directory (checked first so BIDS roots containing .vhdr/.edf/.bdf/.set/.fif resolve as BIDS)
    if is_bids_eeg_dir(p):
        bids_info = inspect_bids_eeg(p)
        mods, plugins = _recommendations_for("waveforms")
        return InspectionReport(
            path=str(p),
            software="bids",
            artifact_type="waveforms",
            recommended_modules=mods,
            recommended_plugins=plugins,
            details=bids_info,
        )

    # BESA Statistics cluster project
    besa_results = sorted(p.rglob("*Results.dat")) + sorted(p.rglob("*.bsa"))
    if besa_results:
        companions = [str(f) for f in sorted(p.rglob("*.elp")) + sorted(p.rglob("*.csv"))]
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

    # Cartool directory
    cartool_data = sorted(p.glob("*.eph")) + sorted(p.glob("*.sef")) + sorted(p.glob("*.ep")) + sorted(p.glob("*.seg"))
    if cartool_data:
        primary_report = _inspect_single_file(cartool_data[0])
        coords = sorted(p.glob("*.xyz")) + sorted(p.glob("*.els"))
        primary_report.path = str(p)
        primary_report.companion_files = [str(c) for c in coords]
        primary_report.details["primary_file"] = str(cartool_data[0])
        return primary_report

    # EEGLAB directory
    eeglab_files = (
        sorted(p.glob("*.study")) + sorted(p.glob("*.daterp")) + sorted(p.glob("*.datersp")) + sorted(p.glob("*.set"))
    )
    if eeglab_files:
        primary_report = _inspect_single_file(eeglab_files[0])
        primary_report.path = str(p)
        primary_report.details["primary_file"] = str(eeglab_files[0])
        return primary_report

    # BESA waveform/TFR directory
    besa_files = sorted(p.glob("*.tfc")) + sorted(p.glob("*.avr")) + sorted(p.glob("*.mul"))
    if besa_files:
        primary_report = _inspect_single_file(besa_files[0])
        elps = sorted(p.glob("*.elp"))
        primary_report.path = str(p)
        primary_report.companion_files = [str(e) for e in elps]
        primary_report.details["primary_file"] = str(besa_files[0])
        return primary_report

    # FieldTrip directory
    mats = sorted(p.glob("*.mat"))
    if mats:
        primary, coords, companions, primary_info = _select_fieldtrip_directory_files(mats)
        if primary_info is None:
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
            companion_files=[str(m) for m in companions] if companions else [],
            recommended_modules=mods,
            recommended_plugins=plugins,
            details=details,
        )

    # Native MNE directory (*-ave.fif, *-epo.fif, *-tfr.h5, *-psd.h5, *.vhdr, *.edf, *.bdf, *.stc, *.fif)
    mne_files = (
        sorted(p.glob("*-ave.fif"))
        + sorted(p.glob("*-epo.fif"))
        + sorted(p.glob("*-tfr.h5"))
        + sorted(p.glob("*-psd.h5"))
        + sorted(p.glob("*-spectrum.h5"))
        + sorted(p.glob("*.vhdr"))
        + sorted(p.glob("*.edf"))
        + sorted(p.glob("*.bdf"))
        + sorted(p.glob("*.stc"))
        + [f for f in sorted(p.glob("*.fif")) if not f.name.lower().endswith(("-ave.fif", "-epo.fif"))]
    )
    if mne_files:
        primary_report = _inspect_single_file(mne_files[0])
        primary_report.path = str(p)
        primary_report.details["primary_file"] = str(mne_files[0])
        if len(mne_files) > 1:
            primary_report.details["all_files"] = [str(f) for f in mne_files]
        return primary_report

    return _delegate_legacy_inspect(p)


def inspect_path(path: str | Path) -> InspectionReport:
    """Fingerprint a file or directory to identify software, artifact type, companions, and plotting targets."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")
    if p.is_file():
        return _inspect_single_file(p)
    return _inspect_directory(p)


def _extract_mne_montage(info: Any, ch_names: list[str]) -> ElectrodeMontage | None:
    """Build an ElectrodeMontage from an MNE Info if all channels have finite non-zero 3-D positions."""
    try:
        pos = np.array([ch["loc"][:3] for ch in info["chs"]], dtype=np.float64)
        if pos.shape == (len(ch_names), 3) and np.isfinite(pos).all() and np.any(np.abs(pos) > 0):
            return ElectrodeMontage(ch_names=ch_names, positions=pos, coord_frame="head", coord_unit="m")
    except Exception:
        pass
    return None


def read_mne(path: str | Path, **kwargs: Any) -> AnalysisBundle:
    """Load an MNE or native EEG/MEG file into an :class:`AnalysisBundle`.

    Supported formats: ``*-ave.fif``, ``*-epo.fif``, ``*-tfr.h5``, ``*-psd.h5`` /
    ``*-spectrum.h5``, BrainVision (``.vhdr``), EDF (``.edf``), BDF (``.bdf``),
    and SourceEstimate (``.stc``, auto-pairing ``-lh.stc`` / ``-rh.stc``).
    """
    import mne

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")
    if p.is_dir():
        candidates = (
            sorted(p.glob("*-ave.fif"))
            + sorted(p.glob("*-epo.fif"))
            + sorted(p.glob("*-tfr.h5"))
            + sorted(p.glob("*-psd.h5"))
            + sorted(p.glob("*-spectrum.h5"))
            + sorted(p.glob("*.vhdr"))
            + sorted(p.glob("*.edf"))
            + sorted(p.glob("*.bdf"))
            + sorted(p.glob("*.stc"))
            + [f for f in sorted(p.glob("*.fif")) if not f.name.lower().endswith(("-ave.fif", "-epo.fif"))]
        )
        if not candidates:
            raise IngestionValidationError(
                f"{p}: no MNE (*-ave.fif, *-epo.fif, *-tfr.h5, *-psd.h5, *.vhdr, *.edf, *.bdf, *.stc) files found."
            )
        p = candidates[0]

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
        raw_data = raw.get_data()
        ch_names = validate_channel_names(raw.ch_names, expected_count=raw_data.shape[0], path=p)
        sfreq = validate_sfreq(raw.info["sfreq"], p)
        times_ms = validate_time_axis(
            np.asarray(raw.times, dtype=np.float64) * 1000.0, raw_data.shape[1], sfreq=sfreq, path=p
        )
        data_uv, tr = convert_voltage(raw_data, "V", "uV")
        validate_finite(data_uv, f"{suf} waveforms", p)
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
                extra={"format": suf.lstrip(".")},
            ),
            aux={"bads": list(raw.info.get("bads", []))},
        )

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
        return AnalysisBundle(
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
            },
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
        return AnalysisBundle(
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
            aux={"measure": "psd", "label": "PSD", "psd_2d": psd_2d},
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
        return AnalysisBundle(
            data=arr,
            ch_names=ch_names,
            times_ms=times_ms,
            freqs_hz=freqs,
            sfreq=sfreq,
            units=PhysicalUnits(power_unit=str(res["label"])),
            provenance=Provenance(
                source_software="mne",
                artifact_type="tfr",
                source_files=make_source_list(p),
                recomputed=False,
                original_shape=tuple(arr.shape),
            ),
            aux={"measure": str(res["measure"]), "label": str(res["label"])},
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
        return AnalysisBundle(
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

    if name_low.endswith("-ave.fif") or (p.suffix.lower() == ".fif" and not name_low.endswith("-epo.fif")):
        try:
            evokeds = mne.read_evokeds(p, verbose="error")
        except Exception as exc:
            if name_low.endswith("-ave.fif"):
                raise IngestionValidationError(f"{p}: failed to read MNE evoked file: {exc}") from exc
            evokeds = None
        if evokeds is not None:
            if not evokeds:
                raise IngestionValidationError(f"{p}: MNE evoked file contains no Evoked objects.")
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
            return AnalysisBundle(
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
                aux={"comment": str(ev0.comment), "nave": int(ev0.nave)},
            )

    if name_low.endswith("-epo.fif") or p.suffix.lower() == ".fif":
        try:
            epochs = read_epochs_any(p, preload=True)
        except Exception as exc:
            raise IngestionValidationError(f"{p}: failed to read MNE epochs file: {exc}") from exc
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
        return AnalysisBundle(
            data=data_uv,
            ch_names=ch_names,
            times_ms=times_ms,
            sfreq=sfreq,
            units=PhysicalUnits(voltage_unit="uV", time_unit="ms"),
            montage=_extract_mne_montage(epochs.info, ch_names),
            provenance=Provenance(
                source_software="mne",
                artifact_type="epochs",
                source_files=make_source_list(p),
                transforms=transforms,
                recomputed=False,
                original_shape=tuple(raw_data.shape),
            ),
            aux={"event_id": dict(epochs.event_id)},
        )

    raise IngestionValidationError(
        f"{p}: unsupported MNE file {p.name!r}. Supported MNE formats: "
        "'*-ave.fif', '*-epo.fif', '*-tfr.h5', '*-psd.h5', '*.vhdr', '*.edf', '*.bdf', '*.stc'."
    )


def read_tabular(
    path: str | Path, *, sheet: str | int | None = 0, time_unit: str | None = None, **kwargs: Any
) -> AnalysisBundle:
    """Load a standard tabular file (``.csv``, ``.tsv``, ``.xlsx``, ``.xls``) into an :class:`AnalysisBundle`."""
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
        unit = time_unit.strip().lower() if time_unit is not None else ("s" if t_low.endswith(("_s", "_sec")) else "ms")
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

    # Case 3: Generic numeric/statistical table
    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        raise IngestionValidationError(f"{p}: tabular file contains no numeric columns to load.")
    arr = df[num_cols].to_numpy(dtype=np.float64)
    validate_finite(arr, "tabular numeric columns", p)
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
    """Load a NIfTI volumetric file (``.nii`` / ``.nii.gz``) into an :class:`AnalysisBundle`."""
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
    """Load an external analysis output (Cartool, FieldTrip, EEGLAB, BESA, MNE, or tabular) into an :class:`AnalysisBundle`."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    report: InspectionReport | None = None
    if software is not None:
        resolved_sw = software.strip().lower()
    else:
        report = inspect_path(p)
        resolved_sw = report.software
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
        return read_eeglab(p, fdt_path=fdt_path, **kwargs)
    if resolved_sw == "besa":
        return read_besa(p, coords_path=coords_path, **kwargs)
    if resolved_sw == "bids":
        return read_bids_eeg(p, **kwargs)
    if resolved_sw == "mne":
        return read_mne(p, **kwargs)
    if resolved_sw == "nifti":
        return read_nifti(p, **kwargs)
    if resolved_sw == "tabular":
        return read_tabular(p, **kwargs)

    raise IngestionValidationError(
        f"{p}: unsupported or unrecognized software {resolved_sw!r}. "
        "Supported universal readers: 'bids', 'cartool', 'fieldtrip', 'eeglab', 'besa', 'mne', 'nifti', 'tabular'."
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
            if plugin == "microstate_approach_gfp":
                if payload.get("gfp") is None:
                    missing.append("gfp")
                if payload.get("labels") is None:
                    missing.append("segmentation")
            elif plugin == "microstate_approach_share":
                if payload.get("subject_sequences") is None:
                    missing.append("subject_sequences")
                if payload.get("share") is None:
                    missing.append("share")
        else:
            req_keys = (
                ("templates", "gfp", "segmentation")
                if plugin == "microstate_approach_gfp"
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


def plot_loaded(
    bundle: AnalysisBundle,
    *,
    kind: str | None = None,
    plugin: str | None = None,
    ppt: bool = False,
    **kwargs: Any,
) -> Display:
    """Route a loaded :class:`AnalysisBundle` directly into ``brainplot``'s plotting modules or plugins."""
    import brainplot as bp

    if plugin is not None:
        from . import plugins as plugins_mod

        if hasattr(plugins_mod, "get_plugin"):
            try:
                plugins_mod.get_plugin(plugin)
            except KeyError as exc:
                registered = (
                    [p.name for p in plugins_mod.list_plugins()] if hasattr(plugins_mod, "list_plugins") else []
                )
                raise IngestionValidationError(f"Unknown plugin {plugin!r}; registered plugins: {registered}.") from exc

        plugin_fn = getattr(plugins_mod, "render_plugin", None) or getattr(plugins_mod, "run_plugin", None)
        if plugin_fn is None:
            raise IngestionValidationError(f"Plugin renderer is unavailable for plugin {plugin!r}.")

        payload = bundle.to_plugin_payload(plugin)
        if plugin in ("microstate_approach_gfp", "microstate_approach_share"):
            _validate_builtin_plugin_payload(plugin, payload)

        result = plugin_fn(plugin, payload, ppt=ppt, **kwargs)
        target_fig = getattr(result, "fig", result)
        if ppt and not getattr(target_fig, "_brainplot_ppt_free_aspect", False):
            return _apply_ppt_sizing(result, ppt)
        return result

    art = bundle.artifact_type

    if art == "waveforms":
        payload = bundle.to_erp_payload()
        if payload["times"] is None:
            raise IngestionValidationError(
                "Cannot plot waveforms without a time axis (times_ms is missing). "
                "Pass sfreq= when loading (e.g. load_analysis(path, sfreq=250.0)) or pair a header file such as .eph."
            )
        chosen = kind or "waveform"
        if chosen in ("gfp", "butterfly"):
            disp = bp.microstate.plot(
                payload["data"],
                kind=chosen,
                times=payload["times"],
                unit=payload["unit"],
                **kwargs,
            )
            return _apply_ppt_sizing(disp, ppt)
        if chosen in ("topo", "topomap", "single", "row"):
            info = payload["info"]
            if info is None or bundle.montage is None:
                raise IngestionValidationError("Topomap plotting requires electrode coordinates (montage).")
            evoked = bundle.to_mne_evoked()
            t_kw = kwargs.pop("time", None)
            if t_kw is None and "times" not in kwargs:
                t_kw = float(evoked.times[len(evoked.times) // 2])
            disp = (
                bp.topo.plot(evoked, time=t_kw, **kwargs) if "times" not in kwargs else bp.topo.plot(evoked, **kwargs)
            )
            return _apply_ppt_sizing(disp, ppt)
        data_arr = np.asarray(payload["data"])
        ch_names = payload.get("ch_names") or []
        if (
            chosen == "waveform"
            and "labels" not in kwargs
            and data_arr.ndim == 2
            and len(ch_names) == data_arr.shape[0]
        ):
            kwargs["labels"] = list(ch_names)
        disp = bp.erp.plot(
            payload["data"],
            kind=chosen,
            times=payload["times"],
            unit=payload["unit"],
            **kwargs,
        )
        return _apply_ppt_sizing(disp, ppt)

    if art == "epochs":
        payload = bundle.to_erp_payload()
        chosen = kind or "waveform"
        if chosen == "image":
            # ERP image expects (n_trials, n_times); average across channels if 3-D
            ch_idx = kwargs.pop("channel_index", 0)
            mat = bundle.data[:, ch_idx, :]
            disp = bp.erp.plot(mat, kind="image", times=payload["times"], unit=payload["unit"], **kwargs)
            return _apply_ppt_sizing(disp, ppt)
        data_arr = np.asarray(payload["data"])
        ch_names = payload.get("ch_names") or []
        if (
            chosen == "waveform"
            and "labels" not in kwargs
            and data_arr.ndim == 2
            and len(ch_names) == data_arr.shape[0]
        ):
            kwargs["labels"] = list(ch_names)
        disp = bp.erp.plot(
            payload["data"],
            kind=chosen,
            times=payload["times"],
            unit=payload["unit"],
            **kwargs,
        )
        return _apply_ppt_sizing(disp, ppt)

    if art == "tfr":
        ch = kwargs.pop("channel", None)
        payload = bundle.to_tfr_payload(channel=ch)
        chosen = kind or ("psd" if payload["measure"] == "psd" else "power")
        if chosen == "psd":
            psd_vals = bundle.aux.get("psd_2d")
            y = psd_vals.mean(axis=0) if psd_vals is not None else payload["data_2d"].mean(axis=-1)
            disp = bp.tfr.plot(payload["freqs"], y, kind="psd", **kwargs)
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
        chosen = kind or "cluster"
        stat_kw = dict(kwargs)
        if chosen == "cluster_topomap":
            for meta_key in ("info", "prob", "cluster_ids", "posclusters", "negclusters", "clusters", "conditions"):
                if payload.get(meta_key) is not None and meta_key not in stat_kw:
                    stat_kw[meta_key] = payload[meta_key]
        disp = bp.stats.plot(
            payload["values"],
            kind=chosen,
            times=payload["times"],
            channels=payload["channels"],
            sig_mask=payload["sig_mask"],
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
        chosen = kind or ("ortho" if find_spec("nilearn") is not None else "neuro_map")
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
                kind="row",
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
                    kind="single",
                    **topo_kw,
                )
                if title:
                    disp.ax.set_title(title)
                return _apply_ppt_sizing(disp, ppt)
            except (ValueError, RuntimeError):
                pass
        pos = np.asarray(bundle.data, dtype=np.float64)
        disp = bp.stats.plot({"x": pos[:, 0], "y": pos[:, 1]}, x="x", y="y", kind="scatter", **kwargs)
        for i, ch in enumerate(bundle.ch_names):
            disp.ax.text(pos[i, 0], pos[i, 1], f" {ch}", fontsize=7)
        disp.ax.set_aspect("equal")
        if title:
            disp.ax.set_title(title)
        return _apply_ppt_sizing(disp, ppt)

    if art == "table":
        arr = np.asarray(bundle.data, dtype=np.float64)
        title = kwargs.pop("title", "Tabular Summary")
        figsize = kwargs.pop("figsize", None)
        df = bundle.aux.get("dataframe")
        if df is not None and ("x" in kwargs or "y" in kwargs):
            disp = bp.behavior.plot(df, kind=kind or "bar", **kwargs)
        else:
            grouped_cols = {ch: arr[:, i] for i, ch in enumerate(bundle.ch_names)}
            disp = bp.behavior.plot(grouped_cols, kind=kind or "bar", x="", y="Mean value", **kwargs)
        if figsize is not None and kwargs.get("ax") is None and kwargs.get("subfig") is None:
            disp.fig.set_size_inches(float(figsize[0]), float(figsize[1]), forward=True)
        if title:
            disp.ax.set_title(title)
        return _apply_ppt_sizing(disp, ppt)

    raise IngestionValidationError(f"Unsupported artifact_type {art!r} in plot_loaded().")
