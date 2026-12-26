"""Standardized internal data container, provenance, and lossless calibration helpers.

All external analysis outputs (Cartool, FieldTrip, EEGLAB, BESA) are normalized into
an :class:`AnalysisBundle` with canonical axis ordering and explicit unit/coordinate
metadata while guaranteeing **lossless pass-through** (``provenance.recomputed = False``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
import textwrap
from typing import Any

import numpy as np

from .validation import IngestionValidationError, validate_channel_names, validate_finite

# Voltage scale factors to microvolts (µV)
_VOLTAGE_TO_UV: dict[str, float] = {
    "v": 1e6,
    "volt": 1e6,
    "volts": 1e6,
    "mv": 1e3,
    "millivolt": 1e3,
    "millivolts": 1e3,
    "uv": 1.0,
    "µv": 1.0,
    "μv": 1.0,
    "microvolt": 1.0,
    "microvolts": 1.0,
    "nv": 1e-3,
    "nanovolt": 1e-3,
    "nanovolts": 1e-3,
}

# Coordinate scale factors to meters (m)
_COORD_TO_M: dict[str, float] = {
    "m": 1.0,
    "meter": 1.0,
    "meters": 1.0,
    "dm": 0.1,
    "cm": 0.01,
    "centimeter": 0.01,
    "centimeters": 0.01,
    "mm": 0.001,
    "millimeter": 0.001,
    "millimeters": 0.001,
}

# Time scale factors to milliseconds (ms)
_TIME_TO_MS: dict[str, float] = {
    "s": 1000.0,
    "sec": 1000.0,
    "secs": 1000.0,
    "second": 1000.0,
    "seconds": 1000.0,
    "ms": 1.0,
    "msec": 1.0,
    "millisecond": 1.0,
    "milliseconds": 1.0,
}


def convert_voltage(
    arr: np.ndarray,
    from_unit: str,
    to_unit: str = "uV",
) -> tuple[np.ndarray, str | None]:
    """Convert voltage array explicitly without altering relative waveform structure."""
    src_key = from_unit.strip().lower()
    dst_key = to_unit.strip().lower()
    if src_key not in _VOLTAGE_TO_UV:
        raise IngestionValidationError(f"Unsupported source voltage unit: {from_unit!r}.")
    if dst_key not in _VOLTAGE_TO_UV:
        raise IngestionValidationError(f"Unsupported target voltage unit: {to_unit!r}.")
    factor = _VOLTAGE_TO_UV[src_key] / _VOLTAGE_TO_UV[dst_key]
    data = np.asarray(arr, dtype=np.float64)
    if factor == 1.0:
        return data, None
    return data * factor, f"voltage_unit:{from_unit}->{to_unit}(*{factor:g})"


def convert_time_to_ms(times: np.ndarray | Sequence[float], from_unit: str) -> tuple[np.ndarray, str | None]:
    """Convert a 1-D time vector to milliseconds."""
    key = from_unit.strip().lower()
    if key not in _TIME_TO_MS:
        raise IngestionValidationError(f"Unsupported time unit: {from_unit!r}.")
    factor = _TIME_TO_MS[key]
    arr = np.asarray(times, dtype=np.float64)
    if factor == 1.0:
        return arr, None
    return arr * factor, f"time_unit:{from_unit}->ms(*{factor:g})"


def convert_coords_to_m(
    coords: np.ndarray,
    from_unit: str,
) -> tuple[np.ndarray, str | None]:
    """Convert electrode/source coordinates to meters."""
    key = from_unit.strip().lower()
    if key not in _COORD_TO_M:
        raise IngestionValidationError(f"Unsupported coordinate unit: {from_unit!r}.")
    factor = _COORD_TO_M[key]
    arr = np.asarray(coords, dtype=np.float64)
    if factor == 1.0:
        return arr, None
    return arr * factor, f"coord_unit:{from_unit}->m(*{factor:g})"


@dataclass(frozen=True)
class PhysicalUnits:
    """Explicit physical units attached to an :class:`AnalysisBundle`."""

    voltage_unit: str = "uV"
    time_unit: str = "ms"
    coord_unit: str = "m"
    power_unit: str | None = None
    stat_unit: str | None = None


@dataclass
class ElectrodeMontage:
    """Calibrated electrode positions (3-D meters or 2-D projected) with coordinate frame label."""

    ch_names: list[str]
    positions: np.ndarray  # shape (n_channels, 3) in meters (or (n_channels, 2) if 2-D projected)
    coord_frame: str = "head"
    coord_unit: str = "m"
    is_3d: bool = True
    sphere_radius_m: float | None = None
    raw_angles: dict[str, tuple[float, float]] | None = None

    def __post_init__(self) -> None:
        self.ch_names = validate_channel_names(self.ch_names, context="montage channels")
        pos = np.asarray(self.positions, dtype=np.float64)
        if pos.ndim != 2 or pos.shape[0] != len(self.ch_names) or pos.shape[1] not in (2, 3):
            raise IngestionValidationError(
                f"ElectrodeMontage positions must have shape ({len(self.ch_names)}, 2|3), got {tuple(pos.shape)}."
            )
        validate_finite(pos, "montage positions")
        self.positions = pos
        self.is_3d = pos.shape[1] == 3

    def to_pos_dict(self) -> dict[str, np.ndarray]:
        """Return mapping channel_name -> 3-D coordinate array in meters."""
        if self.is_3d:
            return {ch: self.positions[i].copy() for i, ch in enumerate(self.ch_names)}
        # Lift 2-D projected coordinates into z=0 plane for MNE DigMontage compatibility
        return {
            ch: np.array([self.positions[i, 0], self.positions[i, 1], 0.0], dtype=np.float64)
            for i, ch in enumerate(self.ch_names)
        }

    def to_mne_info(self, sfreq: float = 250.0) -> Any:
        """Build an ``mne.Info`` carrying this electrode montage (requires ``mne``)."""
        import mne

        info = mne.create_info(ch_names=list(self.ch_names), sfreq=float(sfreq), ch_types="eeg")
        montage = mne.channels.make_dig_montage(ch_pos=self.to_pos_dict(), coord_frame="head")
        info.set_montage(montage, on_missing="raise")
        return info


@dataclass
class Provenance:
    """Rich provenance record documenting source software, files, and lossless transforms."""

    source_software: str  # "cartool" | "fieldtrip" | "eeglab" | "besa" | "mne" | ...
    artifact_type: str  # "waveforms" | "epochs" | "tfr" | "templates" | "segmentation" | "stats" | "source" | "montage"
    source_files: list[str] = field(default_factory=list)
    companion_files: list[str] = field(default_factory=list)
    transforms: list[str] = field(default_factory=list)
    recomputed: bool = False
    original_shape: tuple[int, ...] | None = None
    original_dimord: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_software": self.source_software,
            "artifact_type": self.artifact_type,
            "source_files": list(self.source_files),
            "companion_files": list(self.companion_files),
            "transforms": list(self.transforms),
            "recomputed": self.recomputed,
            "original_shape": list(self.original_shape) if self.original_shape is not None else None,
            "original_dimord": self.original_dimord,
            "extra": dict(self.extra),
        }


_CH_TYPES = frozenset("eeg eog ecg emg meg grad mag stim misc seeg ecog dbs resp bio eyegaze pupil".split())


def channel_type(name: Any, given: str = "") -> str:
    """MNE type of a channel from the type its file gives, else from its name."""
    given = given.strip().lower()
    if given in _CH_TYPES:
        return given
    words = f"{given} {name}".lower().replace("ekg", "ecg")
    return next((t for t in ("eog", "ecg", "emg") if t in words), "eeg")


@dataclass(repr=False)
class AnalysisBundle:
    """Standardized lossless container for externally computed EEG/MEG analysis outputs.

    Canonical array orientations by ``provenance.artifact_type``:

    - ``waveforms``: ``(n_channels, n_times)``
    - ``epochs``: ``(n_epochs, n_channels, n_times)``
    - ``tfr``: ``(n_channels, n_freqs, n_times)`` (or ``(n_epochs, n_channels, n_freqs, n_times)``)
    - ``templates``: ``(n_states, n_channels)``
    - ``segmentation``: ``(n_timeframes,)`` integer state labels (plus ``gfp``, ``dissimilarity``, ``gev`` in ``aux``)
    - ``stats``: ``(n_channels, n_times)`` statistic matrix (plus ``prob``, ``sig_mask``, ``clusters`` in ``aux``)
    - ``source``: ``(n_sources, n_times)`` or ``(n_sources,)`` (plus ``pos``, ``inside`` in ``aux``)
    - ``montage``: ``(n_channels, 3)`` or ``(n_channels, 2)`` coordinates
    """

    data: np.ndarray
    ch_names: list[str]
    provenance: Provenance
    times_ms: np.ndarray | None = None
    freqs_hz: np.ndarray | None = None
    sfreq: float | None = None
    units: PhysicalUnits = field(default_factory=PhysicalUnits)
    montage: ElectrodeMontage | None = None
    conditions: dict[str, np.ndarray] | None = None
    state_names: list[str] | None = None
    aux: dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        """What to check before drawing: size, time, channels by type, conditions, largest value."""
        count = self.aux.get("condition_indices") or {}
        rows = [("", f"{self.software} {self.artifact_type}, {' × '.join(map(str, np.shape(self.data)))}")]
        if self.times_ms is not None and len(self.times_ms):
            rate = f", {self.sfreq:g} Hz" if self.sfreq else ""
            rows.append(("times", f"{self.times_ms[0]:.0f} to {self.times_ms[-1]:.0f} ms{rate}"))
        if self.freqs_hz is not None and len(self.freqs_hz):
            rows.append(("freqs", f"{self.freqs_hz[0]:g} to {self.freqs_hz[-1]:g} Hz"))
        if self.artifact_type == "table":
            rows.append(("columns", ", ".join(map(str, self.aux.get("dataframe", self.ch_names)))))
        elif self.ch_names:
            types = self._infer_ch_types()
            for kind in dict.fromkeys(types):
                names = [c for c, t in zip(self.ch_names, types) if t == kind]
                rows.append((kind, f"{len(names)}: {', '.join(names)}"))
            placed = len(set(self.montage.ch_names) & set(self.ch_names)) if self.montage is not None else 0
            rows.append(("positions", f"{placed} of {len(self.ch_names)} channels"))
        if self.templates:
            rows.append(("templates", f"{', '.join(map(str, self.templates))} states"))
        if self.conditions:
            names = [f"{c} ({len(count[c])} epochs)" if c in count else c for c in self.conditions]
            rows.append(("conditions", "; ".join(names)))
        if marked := self.aux.get("marked"):
            rows.append(("left out", f"{marked} epochs marked for rejection"))
        if self.artifact_type in ("waveforms", "epochs") and (eeg := [t == "eeg" for t in self._infer_ch_types()]):
            peak = np.nanmax(np.abs(self.data[..., eeg, :]), initial=0.0)
            rows.append(("largest", f"{peak:.3g} {self.units.voltage_unit} in eeg".replace("uV", "µV")))
        return "\n".join(textwrap.fill(f"{k:<11}{v}" if k else v, 100, subsequent_indent=" " * 11) for k, v in rows)

    @property
    def artifact_type(self) -> str:
        return self.provenance.artifact_type

    @property
    def info(self) -> Any:
        """``mne.Info`` with the names, types and positions of the channels."""
        return self._build_mne_info()

    @property
    def templates(self) -> dict[int, np.ndarray]:
        """Microstate templates in the file, ``{number of states: (n_states, n_channels)}``."""
        if self.artifact_type == "templates":
            return {len(self.data): self.data}
        return self.aux.get("templates", {})

    @property
    def software(self) -> str:
        return self.provenance.source_software

    @property
    def times_s(self) -> np.ndarray | None:
        return None if self.times_ms is None else np.asarray(self.times_ms, dtype=np.float64) / 1000.0

    @property
    def n_channels(self) -> int:
        return len(self.ch_names)

    @property
    def n_times(self) -> int:
        return 0 if self.times_ms is None else int(self.times_ms.size)

    @property
    def waveforms(self) -> np.ndarray:
        """Return 2-D ``(n_channels, n_times)`` waveforms for waveform or epoch bundles."""
        if self.artifact_type == "waveforms":
            return np.asarray(self.data, dtype=np.float64)
        if self.artifact_type == "epochs":
            return np.asarray(self.data, dtype=np.float64).mean(axis=0)
        raise IngestionValidationError(
            f"waveforms property requires artifact_type 'waveforms' or 'epochs', got {self.artifact_type!r}."
        )

    def _infer_ch_types(self) -> list[str]:
        stored = self.aux.get("ch_types")
        if isinstance(stored, (list, tuple)) and len(stored) == len(self.ch_names):
            return [str(t).strip().lower() or "eeg" for t in stored]
        return [channel_type(ch) for ch in self.ch_names]

    def _build_mne_info(self) -> Any | None:
        if not self.ch_names:
            if self.montage is not None:
                try:
                    return self.montage.to_mne_info(sfreq=self.sfreq or 250.0)
                except Exception:
                    return None
            return None
        try:
            import mne

            info = mne.create_info(
                ch_names=list(self.ch_names),
                sfreq=float(self.sfreq or 250.0),
                ch_types=self._infer_ch_types(),
            )
            if self.montage is not None:
                dig = mne.channels.make_dig_montage(ch_pos=self.montage.to_pos_dict(), coord_frame="head")
                info.set_montage(dig, on_missing="ignore")
            marked = {*self.aux.get("bads", ()), *self.aux.get("bad_channels", ())}
            info["bads"] = [ch for ch in self.ch_names if ch in marked]
            return info
        except Exception:
            return None

    def pick(self, *names: str) -> AnalysisBundle:
        """Return a new :class:`AnalysisBundle` keeping only the requested condition(s).

        Parameters
        ----------
        *names : str
            One or more condition names present in ``self.conditions``.

        Returns
        -------
        AnalysisBundle
            Shallow copy of this bundle with ``conditions`` filtered to *names* and
            ``data`` set to the first selected condition.

        Raises
        ------
        ValueError
            If the bundle has no named conditions, no names are passed, or any name is unknown.
        """
        if not self.conditions:
            raise ValueError("This bundle has no named conditions to pick from.")
        available = list(self.conditions.keys())
        if not names:
            raise ValueError(f"Specify at least one condition name to pick; available: {available}.")
        unknown = [n for n in names if n not in self.conditions]
        if unknown:
            raise ValueError(f"Unknown condition(s) {unknown!r}; available conditions: {available}.")
        picked = {n: self.conditions[n] for n in names}
        new_aux = dict(self.aux)
        new_data: np.ndarray = picked[names[0]]
        cond_idx = self.aux.get("condition_indices")
        if self.artifact_type == "epochs" and isinstance(cond_idx, dict) and all(n in cond_idx for n in names):
            keep = sorted({int(i) for n in names for i in cond_idx[n]})
            remap = {old: new for new, old in enumerate(keep)}
            new_data = np.asarray(self.data)[keep].copy()
            new_aux["condition_indices"] = {n: [remap[int(i)] for i in cond_idx[n]] for n in names}
            if (ep := self.aux.get("epochs")) is not None:
                new_aux["epochs"] = ep[keep]
        return AnalysisBundle(
            data=new_data,
            ch_names=list(self.ch_names),
            provenance=self.provenance,
            times_ms=self.times_ms,
            freqs_hz=self.freqs_hz,
            sfreq=self.sfreq,
            units=self.units,
            montage=self.montage,
            conditions=picked,
            state_names=list(self.state_names) if self.state_names is not None else None,
            aux=new_aux,
        )

    def to_mne_evoked(self, condition: str | None = None) -> Any:
        """Convert waveform/averaged-epoch bundle to an ``mne.EvokedArray`` (volts, lossless scaling)."""
        import mne

        if condition is not None:
            if not self.conditions or condition not in self.conditions:
                raise IngestionValidationError(
                    f"Condition {condition!r} not found in bundle (available: {list(self.conditions or {})})."
                )
            arr = np.asarray(self.conditions[condition], dtype=np.float64)
            comment = condition
        elif self.artifact_type == "waveforms":
            arr = np.asarray(self.data, dtype=np.float64)
            comment = str(self.aux.get("comment", self.software))
        elif self.artifact_type == "epochs":
            arr = np.asarray(self.data, dtype=np.float64).mean(axis=0)
            comment = str(self.aux.get("comment", f"{self.software}_avg"))
        else:
            raise IngestionValidationError(
                f"to_mne_evoked() requires artifact_type 'waveforms' or 'epochs', got {self.artifact_type!r}."
            )
        if arr.ndim != 2:
            raise IngestionValidationError(f"Expected 2-D (n_channels, n_times) waveform array, got {arr.shape}.")
        if self.times_ms is None or self.times_ms.size != arr.shape[1]:
            raise IngestionValidationError("Cannot build mne.EvokedArray without a valid times_ms axis.")
        sfreq = self.sfreq
        if sfreq is None:
            if self.times_ms.size >= 2:
                dt_ms = float(np.median(np.diff(self.times_ms)))
                sfreq = 1000.0 / dt_ms
            else:
                raise IngestionValidationError("Cannot build mne.EvokedArray without sfreq or >=2 time points.")
        data_v, _ = convert_voltage(arr, self.units.voltage_unit, "V")
        info = self._build_mne_info()
        if info is None:
            info = mne.create_info(ch_names=list(self.ch_names), sfreq=float(sfreq), ch_types="eeg")
        tmin = float(self.times_ms[0]) / 1000.0
        nave = int(self.data.shape[0]) if self.artifact_type == "epochs" else int(self.aux.get("nave", 1))
        return mne.EvokedArray(data_v, info, tmin=tmin, nave=nave, comment=comment)

    def to_erp_payload(self, condition: str | None = None) -> dict[str, Any]:
        """Export lossless ERP payload compatible with ``brainplot.erp`` and ``brainplot.topo``."""
        if condition is not None:
            if not self.conditions or condition not in self.conditions:
                raise IngestionValidationError(f"Condition {condition!r} not in bundle.conditions.")
            wave = np.asarray(self.conditions[condition], dtype=np.float64)
        elif self.artifact_type == "waveforms":
            wave = np.asarray(self.data, dtype=np.float64)
        elif self.artifact_type == "epochs":
            wave = np.asarray(self.data, dtype=np.float64).mean(axis=0)
        elif self.conditions:
            first_key = next(iter(self.conditions))
            wave = np.asarray(self.conditions[first_key], dtype=np.float64)
        else:
            raise IngestionValidationError(
                f"to_erp_payload() is not supported for artifact_type={self.artifact_type!r}."
            )
        return {
            "data": wave,
            "times": self.times_s,
            "times_ms": self.times_ms,
            "ch_names": list(self.ch_names),
            "sfreq": self.sfreq,
            "unit": self.units.voltage_unit,
            "info": self._build_mne_info(),
            "conditions": self.conditions,
            "epochs": self.data if self.artifact_type == "epochs" else None,
            "provenance": self.provenance.to_dict(),
            "recomputed": self.provenance.recomputed,
        }

    def to_tfr_payload(self, channel: str | int | None = None) -> dict[str, Any]:
        """Export lossless TFR payload compatible with ``brainplot.tfr``."""
        if self.artifact_type != "tfr":
            raise IngestionValidationError(
                f"to_tfr_payload() requires artifact_type='tfr', got {self.artifact_type!r}."
            )
        arr = np.asarray(self.data, dtype=np.float64)
        # Reduce 4D (n_epochs, n_channels, n_freqs, n_times) -> 3D (n_channels, n_freqs, n_times) for display view only
        cube = arr.mean(axis=0) if arr.ndim == 4 else arr
        if cube.ndim == 2:
            data_2d = cube
        elif channel is not None:
            idx = self.ch_names.index(channel) if isinstance(channel, str) else int(channel)
            data_2d = cube[idx]
        else:
            data_2d = cube.mean(axis=0)
        measure = str(self.aux.get("measure", "power"))
        raw_unit = self.units.power_unit
        if not raw_unit or raw_unit.strip().lower() in ("a.u.", "au", "arbitrary"):
            aux_unit = self.aux.get("unit") or self.aux.get("label")
            if measure == "itc":
                resolved_unit = "fraction"
            elif (
                isinstance(aux_unit, str)
                and aux_unit.strip()
                and aux_unit.strip().lower() not in ("a.u.", "au", "arbitrary")
            ):
                resolved_unit = aux_unit.strip()
            else:
                resolved_unit = "uV^2/Hz"
        else:
            resolved_unit = raw_unit
        return {
            "data": arr,
            "data_2d": data_2d,
            "times": self.times_s,
            "times_ms": self.times_ms,
            "freqs": self.freqs_hz,
            "ch_names": list(self.ch_names),
            "unit": resolved_unit,
            "power_unit": resolved_unit,
            "time_unit": self.units.time_unit or "ms",
            "freq_unit": "Hz",
            "measure": measure,
            "info": self._build_mne_info(),
            "provenance": self.provenance.to_dict(),
            "recomputed": self.provenance.recomputed,
        }

    def to_microstate_payload(self) -> dict[str, Any]:
        """Export lossless microstate payload (templates, external segmentation, or GFP/butterfly waveforms)."""
        v_unit = self.units.voltage_unit or "uV"
        t_unit = self.units.time_unit or "ms"
        c_unit = self.units.coord_unit or "m"
        if self.artifact_type == "templates":
            state_names = self.state_names or [f"S{i + 1}" for i in range(self.data.shape[0])]
            return {
                "kind": "templates",
                "centers": np.asarray(self.data, dtype=np.float64),
                "state_names": list(state_names),
                "ch_names": list(self.ch_names),
                "info": self._build_mne_info(),
                "sfreq": self.sfreq,
                "unit": v_unit,
                "voltage_unit": v_unit,
                "coord_unit": c_unit,
                "provenance": self.provenance.to_dict(),
                "recomputed": self.provenance.recomputed,
            }
        if self.artifact_type == "segmentation":
            labels = np.asarray(self.data, dtype=int)
            n_states = int(self.aux.get("n_clusters", max(int(labels.max()) if labels.size else 0, 0)))
            state_names = self.state_names or [f"S{i + 1}" for i in range(max(n_states, 1))]
            return {
                "kind": "segmentation",
                "labels": labels,
                "state_names": list(state_names),
                "gfp": self.aux.get("gfp"),
                "dissimilarity": self.aux.get("dissimilarity"),
                "correlation": self.aux.get("correlation"),
                "gev": self.aux.get("gev"),
                "times": self.times_s,
                "times_ms": self.times_ms,
                "sfreq": self.sfreq,
                "unit": v_unit,
                "voltage_unit": v_unit,
                "time_unit": t_unit,
                "provenance": self.provenance.to_dict(),
                "recomputed": self.provenance.recomputed,
            }
        if self.artifact_type in ("waveforms", "epochs"):
            erp = self.to_erp_payload()
            return {
                "kind": "waveforms",
                "data": erp["data"],
                "times": erp["times"],
                "times_ms": erp["times_ms"],
                "ch_names": erp["ch_names"],
                "unit": erp["unit"] or v_unit,
                "voltage_unit": erp["unit"] or v_unit,
                "time_unit": t_unit,
                "info": erp["info"],
                "sfreq": erp["sfreq"],
                "provenance": self.provenance.to_dict(),
                "recomputed": self.provenance.recomputed,
            }
        raise IngestionValidationError(
            f"to_microstate_payload() is not supported for artifact_type={self.artifact_type!r}."
        )

    def to_stats_payload(self) -> dict[str, Any]:
        """Export lossless statistical raster / cluster payload compatible with ``brainplot.stats``."""
        if self.artifact_type != "stats":
            raise IngestionValidationError(
                f"to_stats_payload() requires artifact_type='stats', got {self.artifact_type!r}."
            )
        return {
            "values": np.asarray(self.data, dtype=np.float64),
            "times": self.times_s,
            "times_ms": self.times_ms,
            "channels": list(self.ch_names),
            "sig_mask": self.aux.get("sig_mask"),
            "prob": self.aux.get("prob"),
            "cluster_ids": self.aux.get("cluster_ids"),
            "posclusters": self.aux.get("posclusters"),
            "negclusters": self.aux.get("negclusters"),
            "clusters": self.aux.get("clusters"),
            "statistic": str(self.aux.get("statistic", "t")),
            "info": self._build_mne_info(),
            "conditions": self.conditions,
            "provenance": self.provenance.to_dict(),
            "recomputed": self.provenance.recomputed,
        }

    def to_source_payload(self) -> dict[str, Any]:
        """Export lossless source-estimate payload compatible with ``brainplot.source``."""
        if self.artifact_type != "source":
            raise IngestionValidationError(
                f"to_source_payload() requires artifact_type='source', got {self.artifact_type!r}."
            )
        return {
            "data": np.asarray(self.data, dtype=np.float64),
            "times": self.times_s,
            "times_ms": self.times_ms,
            "pos": self.aux.get("pos"),
            "inside": self.aux.get("inside"),
            "coord_unit": self.units.coord_unit,
            "provenance": self.provenance.to_dict(),
            "recomputed": self.provenance.recomputed,
        }

    def _resolve_topomap_info(self) -> Any | None:
        """Return an ``mne.Info`` only when usable sensor locations are attached."""
        if self.montage is not None:
            try:
                return self.montage.to_mne_info(sfreq=self.sfreq or 250.0)
            except Exception:
                return None
        aux_info = self.aux.get("info")
        if aux_info is not None:
            try:
                chs = aux_info["chs"]
                if chs and any(np.any(np.abs(np.asarray(ch["loc"][:3], dtype=float)) > 0) for ch in chs):
                    return aux_info
            except Exception:
                pass
        return None

    def to_montage_payload(self) -> dict[str, Any]:
        """Export lossless electrode montage payload."""
        if self.artifact_type != "montage":
            raise IngestionValidationError(
                f"to_montage_payload() requires artifact_type='montage', got {self.artifact_type!r}."
            )
        pos = np.asarray(self.data, dtype=np.float64)
        return {
            "positions": pos,
            "ch_names": list(self.ch_names),
            "coord_frame": self.montage.coord_frame if self.montage is not None else "head",
            "coord_unit": self.units.coord_unit,
            "is_3d": bool(self.montage.is_3d) if self.montage is not None else (pos.ndim == 2 and pos.shape[1] == 3),
            "info": self._build_mne_info(),
            "montage": self.montage,
            "provenance": self.provenance.to_dict(),
            "recomputed": self.provenance.recomputed,
        }

    def to_plugin_payload(self, plugin: str | None = None) -> dict[str, Any]:
        """Export an artifact-aware payload dictionary for a built-in or custom plugin.

        Dispatches Slide 14/15 built-in plugins to :meth:`to_slide14_payload` and
        :meth:`to_slide15_payload`, and dispatches all other plugins cleanly by
        ``self.artifact_type`` while preserving lossless provenance.
        """
        if plugin in ("templates_gfp", "microstate_approach_gfp"):
            payload = self.to_slide14_payload()
        elif plugin in ("templates_ribbon_share", "microstate_approach_share"):
            payload = self.to_slide15_payload()
        elif self.artifact_type in ("waveforms", "epochs"):
            payload = self.to_erp_payload()
        elif self.artifact_type in ("templates", "segmentation"):
            payload = self.to_microstate_payload()
        elif self.artifact_type == "tfr":
            payload = self.to_tfr_payload()
        elif self.artifact_type == "stats":
            payload = self.to_stats_payload()
        elif self.artifact_type == "source":
            payload = self.to_source_payload()
        elif self.artifact_type == "montage":
            payload = self.to_montage_payload()
        elif self.artifact_type == "table":
            payload = {
                "data": np.asarray(self.data, dtype=np.float64),
                "columns": list(self.aux.get("columns", self.ch_names)),
                "ch_names": list(self.ch_names),
                "dataframe": self.aux.get("dataframe"),
                "table_layout": self.aux.get("table_layout", "generic"),
                "provenance": self.provenance.to_dict(),
                "recomputed": self.provenance.recomputed,
            }
        else:
            raise IngestionValidationError(
                f"to_plugin_payload() is not supported for artifact_type={self.artifact_type!r}."
            )
        payload.setdefault("artifact_type", self.artifact_type)
        payload.setdefault("provenance", self.provenance.to_dict())
        payload.setdefault("recomputed", self.provenance.recomputed)
        return payload

    def to_slide14_payload(self) -> dict[str, Any]:
        """Export payload for Slide 14 GFP / approach comparison plugin (``templates_gfp``)."""
        ms = self.to_microstate_payload()
        gfp = ms.get("gfp")
        if gfp is None and self.aux.get("gfp") is not None:
            gfp = np.asarray(self.aux["gfp"], dtype=np.float64)
        if gfp is None and ms["kind"] == "waveforms":
            gfp = np.std(ms["data"], axis=0, ddof=0)

        labels = ms.get("labels")
        if labels is None:
            raw_labels = self.aux.get("labels", self.aux.get("segmentation"))
            if raw_labels is not None:
                labels = np.asarray(raw_labels, dtype=int)

        templates = ms.get("centers")
        if templates is None and self.aux.get("templates") is not None:
            templates = np.asarray(self.aux["templates"], dtype=np.float64)

        info = self._resolve_topomap_info()
        ch_names = list(self.ch_names) if self.ch_names else list(self.aux.get("ch_names") or [])

        approaches: list[dict[str, Any]] | None = None
        if self.aux.get("approaches") is not None:
            approaches = [dict(a) for a in self.aux["approaches"]]
        elif templates is not None and gfp is not None and labels is not None:
            tpl_arr = np.asarray(templates, dtype=np.float64)
            n_states = int(tpl_arr.shape[0])
            seg_zero = _normalize_zero_based_labels(np.asarray(labels, dtype=int), n_states)
            app: dict[str, Any] = {
                "title": str(self.aux.get("approach_title", f"{self.software.upper()} Microstates")),
                "templates": tpl_arr,
                "gfp": np.asarray(gfp, dtype=np.float64),
                "segmentation": seg_zero,
            }
            if self.aux.get("approach_subtitle"):
                app["subtitle"] = str(self.aux["approach_subtitle"])
            gev_raw = ms.get("gev", self.aux.get("gev"))
            if gev_raw is not None:
                gev_arr = np.asarray(gev_raw, dtype=np.float64)
                app["gev"] = float(np.mean(gev_arr)) if gev_arr.ndim > 0 else float(gev_arr)
            corrs_raw = self.aux.get("correlations")
            if corrs_raw is not None:
                corrs_arr = np.asarray(corrs_raw, dtype=np.float64)
                if corrs_arr.ndim == 1 and corrs_arr.shape[0] == n_states:
                    app["correlations"] = corrs_arr
            approaches = [app]

        n_states_resolved = (
            int(np.asarray(approaches[0]["templates"]).shape[0])
            if approaches and isinstance(approaches[0], dict) and approaches[0].get("templates") is not None
            else (int(np.asarray(templates).shape[0]) if templates is not None else 0)
        )
        state_names = self.state_names or self.aux.get("state_names") or ms.get("state_names")
        if n_states_resolved > 0 and (not state_names or len(state_names) < n_states_resolved):
            state_names = [f"S{i + 1}" for i in range(n_states_resolved)]
        elif state_names is not None:
            state_names = list(state_names)

        payload: dict[str, Any] = {
            "plugin": "templates_gfp",
            "times_ms": self.times_ms,
            "times": self.times_s,
            "gfp": gfp,
            "labels": labels,
            "state_names": state_names,
            "templates": templates,
            "conditions": self.conditions,
            "provenance": self.provenance.to_dict(),
            "recomputed": self.provenance.recomputed,
        }
        if info is not None:
            payload["info"] = info
        if ch_names:
            payload["ch_names"] = ch_names
        if self.sfreq is not None:
            payload["sfreq"] = self.sfreq
        if approaches is not None:
            payload["approaches"] = approaches
        if self.aux.get("subjects_data") is not None:
            payload["subjects_data"] = self.aux["subjects_data"]
        for opt_key in ("title", "footnote", "sphere", "state_colors", "montage", "k_states"):
            if self.aux.get(opt_key) is not None:
                payload[opt_key] = self.aux[opt_key]
        return payload

    def to_slide15_payload(self) -> dict[str, Any]:
        """Export payload for Slide 15 microstate share/occupancy plugin (``templates_ribbon_share``)."""
        ms = self.to_microstate_payload()
        labels = ms.get("labels")
        if labels is None:
            raw_labels = self.aux.get("labels", self.aux.get("segmentation"))
            if raw_labels is not None:
                labels = np.asarray(raw_labels, dtype=int)

        templates = ms.get("centers")
        if templates is None and self.aux.get("templates") is not None:
            templates = np.asarray(self.aux["templates"], dtype=np.float64)

        state_names = ms.get("state_names")
        if state_names is None and templates is not None:
            state_names = [f"S{i + 1}" for i in range(np.asarray(templates).shape[0])]

        occupancy: dict[str, float] | None = None
        if labels is not None and len(labels) > 0:
            arr = np.asarray(labels, dtype=int)
            valid = arr[arr > 0] if (arr == 0).any() and (arr > 0).any() else arr
            total = max(int(valid.size), 1)
            unique_ids = sorted(int(v) for v in np.unique(valid))
            occupancy = {}
            for uid in unique_ids:
                idx = uid - 1 if (uid >= 1 and state_names and uid <= len(state_names)) else uid
                name = state_names[idx] if (state_names and 0 <= idx < len(state_names)) else f"S{uid}"
                occupancy[name] = float(np.sum(valid == uid)) / total

        info = self._resolve_topomap_info()
        ch_names = list(self.ch_names) if self.ch_names else list(self.aux.get("ch_names") or [])

        n_states = (
            int(np.asarray(templates).shape[0]) if templates is not None else (len(state_names) if state_names else 0)
        )
        subject_sequences: np.ndarray | None = None
        if self.aux.get("subject_sequences") is not None:
            raw_seq = np.asarray(self.aux["subject_sequences"], dtype=int)
            if raw_seq.ndim == 1:
                raw_seq = raw_seq[np.newaxis, :]
            subject_sequences = _normalize_zero_based_labels(raw_seq, n_states) if n_states > 0 else raw_seq
        elif labels is not None and len(labels) > 0 and n_states > 0:
            seg_zero = _normalize_zero_based_labels(np.asarray(labels, dtype=int), n_states)
            subject_sequences = seg_zero[np.newaxis, :]

        share: np.ndarray | None = None
        if self.aux.get("share") is not None:
            share = np.asarray(self.aux["share"], dtype=np.float64)
        elif subject_sequences is not None and n_states > 0:
            share = _compute_state_share(subject_sequences, n_states)

        approaches: list[dict[str, Any]] | None = None
        if self.aux.get("approaches") is not None:
            approaches = [dict(a) for a in self.aux["approaches"]]
            if subject_sequences is None and approaches and "subject_sequences" in approaches[0]:
                subject_sequences = np.asarray(approaches[0]["subject_sequences"], dtype=int)
            if share is None and approaches and "share" in approaches[0]:
                share = np.asarray(approaches[0]["share"], dtype=np.float64)
        elif templates is not None and subject_sequences is not None and share is not None:
            approaches = [
                {
                    "title": str(self.aux.get("approach_title", f"{self.software.upper()} Microstates")),
                    "templates": np.asarray(templates, dtype=np.float64),
                    "subject_sequences": subject_sequences,
                    "share": share,
                }
            ]

        n_states_resolved = (
            int(np.asarray(approaches[0]["templates"]).shape[0])
            if approaches and isinstance(approaches[0], dict) and approaches[0].get("templates") is not None
            else n_states
        )
        state_names = self.state_names or self.aux.get("state_names") or state_names
        if n_states_resolved > 0 and (not state_names or len(state_names) < n_states_resolved):
            state_names = [f"S{i + 1}" for i in range(n_states_resolved)]
        elif state_names is not None:
            state_names = list(state_names)

        payload: dict[str, Any] = {
            "plugin": "templates_ribbon_share",
            "labels": labels,
            "state_names": state_names,
            "templates": templates,
            "occupancy": occupancy,
            "gev": ms.get("gev"),
            "times_ms": self.times_ms,
            "conditions": self.conditions,
            "provenance": self.provenance.to_dict(),
            "recomputed": self.provenance.recomputed,
        }
        if info is not None:
            payload["info"] = info
        if ch_names:
            payload["ch_names"] = ch_names
        if self.sfreq is not None:
            payload["sfreq"] = self.sfreq
        if subject_sequences is not None:
            payload["subject_sequences"] = subject_sequences
        if share is not None:
            payload["share"] = share
        if approaches is not None:
            payload["approaches"] = approaches
        if self.aux.get("subjects_data") is not None:
            payload["subjects_data"] = self.aux["subjects_data"]
        for opt_key in ("title", "footnote", "sphere", "state_colors", "montage", "subject_order", "k_states"):
            if self.aux.get(opt_key) is not None:
                payload[opt_key] = self.aux[opt_key]
        return payload

    def to_cartool_backfit_payload(self) -> dict[str, Any]:
        """Export external Cartool templates (or waveforms) for handoff to ``brainplot.microstate.segment``."""
        if self.artifact_type != "templates":
            raise IngestionValidationError(
                f"to_cartool_backfit_payload() requires artifact_type='templates', got {self.artifact_type!r}."
            )
        centers = np.asarray(self.data, dtype=np.float64)
        # Provide both raw lossless centers and unit-normalized average-referenced centers for segment()
        centered = centers - centers.mean(axis=1, keepdims=True)
        norms = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-12)
        centers_unit = centered / norms
        state_names = self.state_names or [f"S{i + 1}" for i in range(centers.shape[0])]
        return {
            "centers": centers,
            "centers_unit": centers_unit,
            "ch_names": list(self.ch_names),
            "state_names": list(state_names),
            "sfreq": self.sfreq,
            "info": self._build_mne_info(),
            "provenance": self.provenance.to_dict(),
            "recomputed": self.provenance.recomputed,
        }

    def plot(
        self,
        *,
        kind: str | None = None,
        plugin: str | None = None,
        ppt: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Route this bundle directly into ``brainplot.ingest.plot_loaded``."""
        from ..ingest import plot_loaded

        return plot_loaded(self, kind=kind, plugin=plugin, ppt=ppt, **kwargs)


def _normalize_zero_based_labels(labels: np.ndarray, n_states: int) -> np.ndarray:
    """Convert 1-based segmentation labels (``1..K``, ``0`` unassigned) to 0-based (``0..K-1``, ``-1`` unassigned)."""
    arr = np.asarray(labels, dtype=int)
    if arr.size == 0 or n_states <= 0:
        return arr
    min_val = int(arr.min())
    max_val = int(arr.max())
    if min_val < 0:
        return arr
    if (min_val >= 1 and max_val <= n_states) or (min_val == 0 and max_val == n_states):
        return arr - 1
    return arr


def _compute_state_share(seq_mat: np.ndarray, n_states: int) -> np.ndarray:
    """Compute per-timepoint state share matrix ``(n_states[, +1], n_times)`` summing to 1.0."""
    mat = np.asarray(seq_mat, dtype=int)
    if mat.ndim == 1:
        mat = mat[np.newaxis, :]
    n_subj, n_times = mat.shape
    has_unassigned = bool(np.any(mat < 0))
    n_rows = n_states + 1 if has_unassigned else n_states
    share = np.zeros((n_rows, n_times), dtype=np.float64)
    if n_subj == 0 or n_times == 0:
        return share
    for k in range(n_states):
        share[k] = np.mean(mat == k, axis=0)
    if has_unassigned:
        share[n_states] = np.mean(mat < 0, axis=0)
    return share


def make_source_list(*paths: str | Path | None) -> list[str]:
    """Return normalized string paths for provenance tracking."""
    return [str(Path(p)) for p in paths if p is not None]
