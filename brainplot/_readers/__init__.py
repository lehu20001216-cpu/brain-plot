"""Internal multi-software analysis output readers for ``brainplot.ingest``."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_ATTRS: dict[str, tuple[str, str]] = {
    # Schema & calibration helpers
    "AnalysisBundle": (".schema", "AnalysisBundle"),
    "ElectrodeMontage": (".schema", "ElectrodeMontage"),
    "PhysicalUnits": (".schema", "PhysicalUnits"),
    "Provenance": (".schema", "Provenance"),
    "convert_coords_to_m": (".schema", "convert_coords_to_m"),
    "convert_time_to_ms": (".schema", "convert_time_to_ms"),
    "convert_voltage": (".schema", "convert_voltage"),
    # Validation
    "IngestionValidationError": (".validation", "IngestionValidationError"),
    # BESA
    "read_avr": (".besa", "read_avr"),
    "read_besa": (".besa", "read_besa"),
    "read_besa_cluster_project": (".besa", "read_besa_cluster_project"),
    "read_elp": (".besa", "read_elp"),
    "read_mul": (".besa", "read_mul"),
    "read_tfc": (".besa", "read_tfc"),
    # Cartool
    "read_cartool": (".cartool", "read_cartool"),
    "read_els": (".cartool", "read_els"),
    "read_ep": (".cartool", "read_ep"),
    "read_eph": (".cartool", "read_eph"),
    "read_seg": (".cartool", "read_seg"),
    "read_xyz": (".cartool", "read_xyz"),
    # EEGLAB
    "read_eeglab": (".eeglab", "read_eeglab"),
    "sniff_eeglab_set": (".eeglab", "sniff_eeglab_set"),
    # FieldTrip
    "read_fieldtrip": (".fieldtrip", "read_fieldtrip"),
    "sniff_fieldtrip_mat": (".fieldtrip", "sniff_fieldtrip_mat"),
}

__all__ = [
    "AnalysisBundle",
    "ElectrodeMontage",
    "IngestionValidationError",
    "PhysicalUnits",
    "Provenance",
    "convert_coords_to_m",
    "convert_time_to_ms",
    "convert_voltage",
    "read_avr",
    "read_besa",
    "read_besa_cluster_project",
    "read_cartool",
    "read_eeglab",
    "read_els",
    "read_elp",
    "read_ep",
    "read_eph",
    "read_fieldtrip",
    "read_mul",
    "read_seg",
    "read_tfc",
    "read_xyz",
    "sniff_eeglab_set",
    "sniff_fieldtrip_mat",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
