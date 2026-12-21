"""Unit tests for coordinate reference space normalization in ``brainplot._provenance``."""

from __future__ import annotations

from pathlib import Path

import pytest

import brainplot._provenance as provenance
from brainplot._provenance import KNOWN_COORDINATE_SPACES, normalize_coordinate_space


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("mni", "MNI152"),
        ("MNI152", "MNI152"),
        ("mni-152", "MNI152"),
        ("mni_152", "MNI152"),
        ("ICBM152", "MNI152"),
        ("MNI152NLin2009cAsym", "MNI152NLin2009cAsym"),
        ("mni305", "MNI305"),
        ("tal", "Talairach"),
        ("Talairach", "Talairach"),
        ("fsaverage", "fsaverage"),
        ("fsaverage5", "fsaverage5"),
        ("fsaverage6", "fsaverage6"),
        ("subject", "native"),
        ("scanner", "native"),
        ("head", "sensor_head"),
        ("eeg_head", "sensor_head"),
    ],
)
def test_normalize_coordinate_space_explicit_aliases(raw: str, expected: str) -> None:
    rec = normalize_coordinate_space(raw)
    assert rec["space"] == expected
    assert rec["source_of_truth"] == "explicit"
    assert rec["units"] == KNOWN_COORDINATE_SPACES[expected]["units"]


def test_normalize_coordinate_space_surface_mesh_and_nifti_codes() -> None:
    mesh_rec = normalize_coordinate_space(mesh="fsaverage5")
    assert mesh_rec["space"] == "fsaverage5"
    assert mesh_rec["source_of_truth"] == "surface_mesh"
    assert mesh_rec["mesh"] == "fsaverage5"

    sform_rec = normalize_coordinate_space(sform_code=4, qform_code=1)
    assert sform_rec["space"] == "MNI152"
    assert sform_rec["source_of_truth"] == "nifti_sform"
    assert sform_rec["sform_code"] == 4
    assert sform_rec["qform_code"] == 1

    qform_rec = normalize_coordinate_space(sform_code=0, qform_code=3)
    assert qform_rec["space"] == "Talairach"
    assert qform_rec["source_of_truth"] == "nifti_qform"


def test_normalize_coordinate_space_defaults_and_strict_mode() -> None:
    default_rec = normalize_coordinate_space(default="fsaverage")
    assert default_rec["space"] == "fsaverage"
    assert default_rec["source_of_truth"] == "template_default"

    unspec = normalize_coordinate_space()
    assert unspec["space"] == "unknown"
    assert unspec["source_of_truth"] == "unspecified"

    custom = normalize_coordinate_space("CustomSpace_v1", strict=False)
    assert custom["space"] == "CustomSpace_v1"
    assert custom["source_of_truth"] == "explicit"
    assert custom["standard"] == "Custom coordinate reference space"

    with pytest.raises(ValueError, match="Unknown coordinate_space"):
        normalize_coordinate_space("CustomSpace_v1", strict=True)


def test_tabular_inspect_stc_keeps_provenance_import_contract(tmp_path: Path) -> None:
    from brainplot._readers import tabular

    stc_file = tmp_path / "dummy-lh.stc"
    stc_file.write_bytes(b"placeholder")
    res = tabular.inspect_path(stc_file)
    assert res["detected_kind"] == "source_stc"
    assert res["coordinate_space"]["space"] == "fsaverage"
    assert res["coordinate_space"]["source_of_truth"] == "template_default"


def test_dead_receipt_and_digest_subsystem_removed() -> None:
    removed = (
        "scoped_provenance",
        "use_digest_index",
        "flush_digest_index",
        "clear_digest_cache",
        "digest",
        "capture",
        "seal",
        "format_coordinate_space_line",
        "_DIGEST_MEMO",
        "_ACTIVE_INDEX_PATH",
    )
    for name in removed:
        assert not hasattr(provenance, name), f"Dead symbol {name!r} should be removed from brainplot._provenance"
