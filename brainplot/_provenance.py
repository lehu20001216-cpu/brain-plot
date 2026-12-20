"""Coordinate reference space normalization for brain-plot."""

from __future__ import annotations


KNOWN_COORDINATE_SPACES: dict[str, dict[str, str]] = {
    "MNI152": {
        "space": "MNI152",
        "standard": "ICBM 152 Nonlinear Asymmetric",
        "units": "mm",
        "orientation": "RAS",
    },
    "MNI152NLin2009cAsym": {
        "space": "MNI152NLin2009cAsym",
        "standard": "ICBM 152 Nonlinear Asymmetric 2009c",
        "units": "mm",
        "orientation": "RAS",
    },
    "MNI305": {
        "space": "MNI305",
        "standard": "MNI305 stereotaxic space",
        "units": "mm",
        "orientation": "RAS",
    },
    "Talairach": {
        "space": "Talairach",
        "standard": "Talairach-Tournoux stereotaxic atlas",
        "units": "mm",
        "orientation": "RAS",
    },
    "fsaverage": {
        "space": "fsaverage",
        "standard": "FreeSurfer fsaverage cortical surface",
        "units": "mm",
        "orientation": "RAS",
    },
    "fsaverage5": {
        "space": "fsaverage5",
        "standard": "FreeSurfer fsaverage5 cortical surface (10,242 vertices/hemi)",
        "units": "mm",
        "orientation": "RAS",
    },
    "fsaverage6": {
        "space": "fsaverage6",
        "standard": "FreeSurfer fsaverage6 cortical surface (40,962 vertices/hemi)",
        "units": "mm",
        "orientation": "RAS",
    },
    "native": {
        "space": "native",
        "standard": "Subject native anatomical space",
        "units": "mm",
        "orientation": "scanner",
    },
    "sensor_head": {
        "space": "sensor_head",
        "standard": "MNE head coordinate frame (LPA/Nasion/RPA)",
        "units": "m",
        "orientation": "RAS",
    },
    "unknown": {
        "space": "unknown",
        "standard": "Unspecified coordinate reference space",
        "units": "unknown",
        "orientation": "unknown",
    },
}

_SPACE_ALIASES: dict[str, str] = {
    "mni": "MNI152",
    "mni152": "MNI152",
    "mni_152": "MNI152",
    "mni-152": "MNI152",
    "icbm152": "MNI152",
    "mni152nlin2009casym": "MNI152NLin2009cAsym",
    "mni305": "MNI305",
    "tal": "Talairach",
    "talairach": "Talairach",
    "fsaverage": "fsaverage",
    "fsaverage5": "fsaverage5",
    "fsaverage6": "fsaverage6",
    "native": "native",
    "subject": "native",
    "scanner": "native",
    "head": "sensor_head",
    "sensor_head": "sensor_head",
    "eeg_head": "sensor_head",
    "unknown": "unknown",
}

# NIfTI-1 sform_code / qform_code standard mapping.
_NIFTI_XFORM_SPACE: dict[int, str] = {
    1: "native",
    2: "native",
    3: "Talairach",
    4: "MNI152",
}


def normalize_coordinate_space(
    space: str | None = None,
    *,
    default: str | None = None,
    mesh: str | None = None,
    sform_code: int | None = None,
    qform_code: int | None = None,
    strict: bool = False,
) -> dict:
    """Normalize or infer a structured coordinate reference space record."""
    source_of_truth = "unknown"
    raw = space
    if raw is not None and str(raw).strip():
        source_of_truth = "explicit"
    elif mesh is not None and str(mesh).strip():
        raw = mesh
        source_of_truth = "surface_mesh"
    elif sform_code in _NIFTI_XFORM_SPACE:
        raw = _NIFTI_XFORM_SPACE[int(sform_code)]
        source_of_truth = "nifti_sform"
    elif qform_code in _NIFTI_XFORM_SPACE:
        raw = _NIFTI_XFORM_SPACE[int(qform_code)]
        source_of_truth = "nifti_qform"
    elif default is not None:
        raw = default
        source_of_truth = "template_default"
    else:
        raw = "unknown"
        source_of_truth = "unspecified"

    key = str(raw).strip().lower().replace(" ", "")
    canonical = _SPACE_ALIASES.get(key)
    if canonical is None:
        if strict:
            raise ValueError(f"Unknown coordinate_space {raw!r}; expected one of {sorted(KNOWN_COORDINATE_SPACES)}")
        return {
            "space": str(raw).strip(),
            "standard": "Custom coordinate reference space",
            "units": "mm",
            "orientation": "unspecified",
            "source_of_truth": source_of_truth,
        }
    rec = dict(KNOWN_COORDINATE_SPACES[canonical])
    rec["source_of_truth"] = source_of_truth
    if mesh:
        rec["mesh"] = str(mesh)
    if sform_code is not None:
        rec["sform_code"] = int(sform_code)
    if qform_code is not None:
        rec["qform_code"] = int(qform_code)
    return rec
