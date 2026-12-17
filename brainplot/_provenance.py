"""Content-bound receipts, coordinate reference space normalization, and provenance metadata for brain-plot."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

_PERSISTENT_INDEX_MAX_ENTRIES = 4096
_SEAL_EXTENSIONS = ("png", "svg", "pdf", "eps", "tiff")

_DIGEST_MEMO_VAR: ContextVar[dict[tuple[str, int, int, int, int], str] | None] = ContextVar(
    "brainplot_digest_memo", default=None
)
_ACTIVE_INDEX_PATH_VAR: ContextVar[Path | None] = ContextVar("brainplot_active_index_path", default=None)
_ACTIVE_INDEX_DATA_VAR: ContextVar[dict[str, dict] | None] = ContextVar("brainplot_active_index_data", default=None)
_ACTIVE_INDEX_DIRTY_VAR: ContextVar[bool] = ContextVar("brainplot_active_index_dirty", default=False)


def _get_digest_memo() -> dict[tuple[str, int, int, int, int], str]:
    memo = _DIGEST_MEMO_VAR.get()
    return memo if memo is not None else {}


def _get_active_index_data() -> dict[str, dict]:
    data = _ACTIVE_INDEX_DATA_VAR.get()
    return data if data is not None else {}


def __getattr__(name: str) -> Any:
    if name == "_ACTIVE_INDEX_PATH":
        return _ACTIVE_INDEX_PATH_VAR.get()
    if name == "_ACTIVE_INDEX_DATA":
        return _get_active_index_data()
    if name == "_ACTIVE_INDEX_DIRTY":
        return _ACTIVE_INDEX_DIRTY_VAR.get()
    if name == "_DIGEST_MEMO":
        return _get_digest_memo()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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


def format_coordinate_space_line(coord_meta: dict) -> str:
    """Format a concise human-readable coordinate reference space summary for _caption.md."""
    space = coord_meta.get("space", "unknown")
    units = coord_meta.get("units", "mm")
    src = coord_meta.get("source_of_truth", "unspecified")
    std = coord_meta.get("standard")
    mesh = coord_meta.get("mesh")
    parts = [f"{space} ({units})"]
    if mesh and mesh != space:
        parts.append(f"mesh={mesh}")
    if std:
        parts.append(std)
    parts.append(f"source={src}")
    return "; ".join(parts)


def _stat_key(path: Path) -> tuple[str, int, int, int, int]:
    resolved = str(path.resolve())
    st = os.stat(resolved)
    return (resolved, int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns))


def _strict_hash_enabled() -> bool:
    return os.environ.get("BRAIN_PLOT_STRICT_HASH", "").strip().lower() in {"1", "true", "yes", "on"}


@contextmanager
def scoped_provenance(cache_dir: str | os.PathLike | None = None):
    """Run a block with isolated provenance digest/index state, flushing and restoring on exit."""
    tok_memo = _DIGEST_MEMO_VAR.set({})
    tok_path = _ACTIVE_INDEX_PATH_VAR.set(None)
    tok_data = _ACTIVE_INDEX_DATA_VAR.set({})
    tok_dirty = _ACTIVE_INDEX_DIRTY_VAR.set(False)
    try:
        if cache_dir is not None:
            use_digest_index(cache_dir)
        yield _ACTIVE_INDEX_PATH_VAR.get()
    finally:
        flush_digest_index()
        _DIGEST_MEMO_VAR.reset(tok_memo)
        _ACTIVE_INDEX_PATH_VAR.reset(tok_path)
        _ACTIVE_INDEX_DATA_VAR.reset(tok_data)
        _ACTIVE_INDEX_DIRTY_VAR.reset(tok_dirty)


def use_digest_index(cache_dir: str | os.PathLike | None) -> Path | None:
    """Bind a persistent digest_index.json inside cache_dir for the current context, loading cached entries into memory."""
    if cache_dir is None:
        _ACTIVE_INDEX_PATH_VAR.set(None)
        _ACTIVE_INDEX_DATA_VAR.set({})
        _ACTIVE_INDEX_DIRTY_VAR.set(False)
        return None
    idx_path = Path(cache_dir) / "digest_index.json"
    if _ACTIVE_INDEX_PATH_VAR.get() == idx_path:
        return idx_path
    flush_digest_index()
    new_data: dict[str, dict] = {}
    new_memo = dict(_get_digest_memo())
    if idx_path.is_file():
        try:
            raw = json.loads(idx_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                entries = raw.get("entries", raw)
                if isinstance(entries, dict):
                    for rpath, rec in entries.items():
                        if isinstance(rec, dict) and isinstance(rec.get("sha256"), str):
                            new_data[str(rpath)] = rec
                            key = (
                                str(rpath),
                                int(rec.get("dev", -1)),
                                int(rec.get("ino", -1)),
                                int(rec.get("size", -1)),
                                int(rec.get("mtime_ns", -1)),
                            )
                            new_memo[key] = rec["sha256"]
        except Exception:
            new_data = {}
    _ACTIVE_INDEX_PATH_VAR.set(idx_path)
    _ACTIVE_INDEX_DATA_VAR.set(new_data)
    _ACTIVE_INDEX_DIRTY_VAR.set(False)
    _DIGEST_MEMO_VAR.set(new_memo)
    return idx_path


def flush_digest_index() -> None:
    """Atomically flush any updated entries to the active digest_index.json in the current context."""
    idx_path = _ACTIVE_INDEX_PATH_VAR.get()
    if not _ACTIVE_INDEX_DIRTY_VAR.get() or idx_path is None:
        return
    active_data = _get_active_index_data()
    try:
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        # Keep bounded size by trimming oldest entries if needed
        if len(active_data) > _PERSISTENT_INDEX_MAX_ENTRIES:
            keys = list(active_data.keys())[-_PERSISTENT_INDEX_MAX_ENTRIES:]
            trimmed = {k: active_data[k] for k in keys}
        else:
            trimmed = active_data
        payload = json.dumps({"version": 1, "entries": trimmed}, ensure_ascii=False)
        fd, tmp_name = tempfile.mkstemp(prefix=".digest_index_", suffix=".tmp", dir=str(idx_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, idx_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        _ACTIVE_INDEX_DIRTY_VAR.set(False)
    except Exception:
        # Unwritable cache directories must never fail a plot run.
        _ACTIVE_INDEX_DIRTY_VAR.set(False)


def clear_digest_cache() -> None:
    """Clear in-context digest memoization (useful for tests)."""
    _DIGEST_MEMO_VAR.set({})


def _stream_sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def digest(path, *, force: bool = False) -> str:
    """Return SHA-256 hex digest of path, using stat-keyed memoization unless force=True or BRAIN_PLOT_STRICT_HASH=1."""
    p = Path(path)
    if force or _strict_hash_enabled():
        return _stream_sha256(p)
    key = _stat_key(p)
    memo = _get_digest_memo()
    cached = memo.get(key)
    if cached is not None:
        return cached
    hex_digest = _stream_sha256(Path(key[0]))
    updated_memo = dict(memo)
    updated_memo[key] = hex_digest
    _DIGEST_MEMO_VAR.set(updated_memo)
    if _ACTIVE_INDEX_PATH_VAR.get() is not None:
        updated_data = dict(_get_active_index_data())
        updated_data[key[0]] = {
            "dev": key[1],
            "ino": key[2],
            "size": key[3],
            "mtime_ns": key[4],
            "sha256": hex_digest,
        }
        _ACTIVE_INDEX_DATA_VAR.set(updated_data)
        _ACTIVE_INDEX_DIRTY_VAR.set(True)
    return hex_digest


def capture(paths):
    res = {str(Path(path).resolve()): digest(path) for path in paths}
    flush_digest_index()
    return res


def seal(stem, inputs, *, metadata: dict | None = None, formats: list[str] | tuple[str, ...] | None = None):
    """Only seal newly drawn outputs after their captured inputs are still unchanged."""
    if not inputs:
        raise ValueError("figure receipt requires captured producer and data inputs")
    for name, expected in inputs.items():
        if digest(name) != expected:
            raise ValueError(f"figure input changed during generation: {name}")
    exts = tuple(formats) if formats is not None else _SEAL_EXTENSIONS
    images = [Path(f"{stem}.{ext}") for ext in exts if Path(f"{stem}.{ext}").is_file()]
    if not images:
        raise ValueError("figure receipt requires a generated PNG or SVG")
    for image in images:
        # Always hash newly written output images directly without stat memoization.
        receipt: dict = {"version": 1, "figure_sha256": digest(image, force=True), "inputs": inputs}
        if metadata:
            receipt["metadata"] = metadata
        Path(str(image) + ".provenance.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    flush_digest_index()
