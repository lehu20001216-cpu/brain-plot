"""Internal multi-software analysis output readers for ``brainplot.ingest``."""

from .besa import read_avr, read_besa, read_besa_cluster_project, read_elp, read_mul, read_tfc
from .cartool import read_cartool, read_els, read_ep, read_eph, read_seg, read_xyz
from .eeglab import read_eeglab, sniff_eeglab_set
from .fieldtrip import read_fieldtrip, sniff_fieldtrip_mat
from .schema import (
    AnalysisBundle,
    ElectrodeMontage,
    PhysicalUnits,
    Provenance,
    convert_coords_to_m,
    convert_time_to_ms,
    convert_voltage,
)
from .validation import IngestionValidationError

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
