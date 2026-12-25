"""Universal data discovery (`inspect`) and format adapters for brain-plot."""

from __future__ import annotations

import datetime
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd

_STREAM_EXACT_ROW_LIMIT_BYTES = 32 * 1024 * 1024
_JSON_FULL_READ_LIMIT_BYTES = 8 * 1024 * 1024


def _sniff_txt_delimiter(path: Path) -> str | None:
    """Return a delimiter for a delimited text table, or None if not clearly tabular."""
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            first_line = ""
            for _ in range(10):
                ln = fh.readline(65536)
                if not ln:
                    break
                if ln.strip():
                    first_line = ln.strip()
                    break
    except OSError:
        return None
    if not first_line:
        return None
    for sep in ("\t", ",", ";"):
        if sep in first_line and len(first_line.split(sep)) >= 2:
            return sep
    return None


def _count_text_rows_bounded(
    path: Path,
    *,
    has_header: bool = True,
    exact_limit_bytes: int = _STREAM_EXACT_ROW_LIMIT_BYTES,
    chunk_bytes: int = 1 << 20,
) -> tuple[int, bool, str]:
    """Count or estimate data rows in a text table using O(1) bounded memory."""
    file_size = int(path.stat().st_size)
    if file_size <= 0:
        return 0, False, "exact"

    if file_size <= exact_limit_bytes:
        n_newlines = 0
        last_byte = b"\n"
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(chunk_bytes)
                if not chunk:
                    break
                n_newlines += chunk.count(b"\n")
                last_byte = chunk[-1:]
        total_lines = n_newlines + (0 if last_byte == b"\n" else 1)
        data_rows = max(0, total_lines - (1 if has_header else 0))
        return int(data_rows), False, "exact"

    with open(path, "rb") as fh:
        head = fh.read(chunk_bytes)
    first_nl = head.find(b"\n")
    if first_nl < 0:
        return 0, True, "estimated_from_sample"
    header_bytes = first_nl + 1 if has_header else 0
    body = head[header_bytes:]
    last_nl = body.rfind(b"\n")
    if last_nl <= 0:
        return 1, True, "estimated_from_sample"
    sample_span = body[: last_nl + 1]
    sample_lines = sample_span.count(b"\n")
    if sample_lines <= 0:
        return 1, True, "estimated_from_sample"
    avg_bytes_per_row = len(sample_span) / float(sample_lines)
    est_rows = max(1, int(round((file_size - header_bytes) / avg_bytes_per_row)))
    return est_rows, True, "estimated_from_sample"


def _json_safe_value(v):
    """Recursively normalize Python/NumPy/Pandas values into JSON-serializable primitives."""
    if v is None:
        return None
    if isinstance(v, dict):
        return {str(k): _json_safe_value(val) for k, val in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [_json_safe_value(item) for item in v]
    if isinstance(v, np.ndarray):
        if v.ndim == 0:
            return _json_safe_value(v.item())
        return [_json_safe_value(item) for item in v.tolist()]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, float):
        return None if not math.isfinite(v) else v
    if isinstance(v, (int, str)):
        return v
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, np.floating):
        val = float(v)
        return None if not math.isfinite(val) else val
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.datetime64, np.timedelta64)):
        return None if pd.isna(v) else str(v)
    if isinstance(v, np.generic):
        item = v.item()
        return str(item) if isinstance(item, complex) else _json_safe_value(item)
    if isinstance(v, (pd.Timestamp, datetime.datetime, datetime.date, datetime.time)):
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            pass
        return v.isoformat()
    if isinstance(v, (pd.Timedelta, datetime.timedelta)):
        try:
            if pd.isna(v):
                return None
        except (TypeError, ValueError):
            pass
        return str(v)
    try:
        na = pd.isna(v)
        if isinstance(na, (bool, np.bool_)) and bool(na):
            return None
    except (TypeError, ValueError):
        pass
    return str(v)


def _df_preview_records(df: pd.DataFrame, max_rows: int = 5) -> list[dict]:
    """Return up to *max_rows* JSON-safe preview records from a sampled DataFrame."""
    records: list[dict] = []
    for row in df.head(max_rows).to_dict(orient="records"):
        records.append({str(k): _json_safe_value(v) for k, v in row.items()})
    return records


def _read_bounded_json_table(path: Path, *, nrows: int, max_bytes: int = 512 * 1024) -> pd.DataFrame:
    """Read up to *nrows* rows from a large JSON/NDJSON file without loading the entire file."""
    with open(path, "rb") as fh:
        head = fh.read(max_bytes).decode("utf-8", errors="replace")
    stripped = head.lstrip()
    if stripped.startswith("{"):
        lines = [ln for ln in stripped.splitlines() if ln.strip()][:nrows]
        parsed = []
        for ln in lines:
            try:
                obj = json.loads(ln)
            except Exception:
                break
            if isinstance(obj, dict):
                parsed.append(obj)
        if parsed:
            return pd.DataFrame(parsed)
    if stripped.startswith("["):
        dec = json.JSONDecoder()
        pos = 1
        items: list = []
        n = len(stripped)
        while pos < n and len(items) < nrows:
            while pos < n and stripped[pos] in " \t\r\n,":
                pos += 1
            if pos >= n or stripped[pos] == "]":
                break
            try:
                obj, next_pos = dec.raw_decode(stripped, pos)
            except Exception:
                break
            items.append(obj)
            pos = next_pos
        if items:
            return pd.DataFrame(items)
    return pd.read_json(io.StringIO(head))


def _match_registered_plugins(data_or_fields, *, data_format: str | None = None) -> list[str]:
    """Return names of registered brainplot plugins matching the inspected fields/format."""
    try:
        from brainplot.plugins import match_plugins
    except Exception:
        return []
    try:
        return [p.name for p in match_plugins(data_or_fields, data_format=data_format)]
    except Exception:
        return []


def _append_plugin_recommendations(mods: list[str], matched_plugins: list[str]) -> list[str]:
    out = list(mods)
    for name in matched_plugins:
        tag = f"plugin:{name}"
        if tag not in out:
            out.append(tag)
    return out


def inspect_path(target: str | Path) -> dict:
    """Inspect a file or folder and return detected modalities, axes, groups, conditions, and suggested modules."""
    p = Path(target)
    if not p.exists():
        raise FileNotFoundError(f"Path does not exist: {p}")

    if p.is_file():
        suf = p.suffix.lower()
        name_low = p.name.lower()
        if name_low.endswith(".nii.gz") or suf == ".nii":
            import nibabel as nib
            from brainplot._provenance import normalize_coordinate_space

            img = nib.load(str(p))
            coord_space = normalize_coordinate_space(
                sform_code=int(img.header["sform_code"]),
                qform_code=int(img.header["qform_code"]),
                default="unknown",
            )
            return {
                "path": str(p),
                "detected_kind": "nifti_volume",
                "shape": list(img.shape),
                "zooms": [float(z) for z in img.header.get_zooms()],
                "coordinate_space": coord_space,
                "recommended_modules": [
                    "brainplot.source",
                    "brainplot.mosaic (neuro_map)",
                ],
            }
        if suf in (".csv", ".tsv", ".txt", ".xlsx", ".xls", ".parquet", ".json", ".sav"):
            file_size_bytes = int(p.stat().st_size)
            if suf == ".txt" and _sniff_txt_delimiter(p) is None:
                return {"path": str(p), "detected_kind": "unknown", "recommended_modules": []}
            if suf == ".json" and file_size_bytes <= _JSON_FULL_READ_LIMIT_BYTES:
                try:
                    raw_obj = json.loads(p.read_text(encoding="utf-8"))
                except Exception:
                    raw_obj = None
                if isinstance(raw_obj, dict):
                    matched_obj = _match_registered_plugins(raw_obj, data_format=".json")
                    if matched_obj:
                        return {
                            "path": str(p),
                            "detected_kind": "json_object",
                            "keys": list(raw_obj.keys()),
                            "file_size_bytes": file_size_bytes,
                            "matched_plugins": matched_obj,
                            "recommended_modules": _append_plugin_recommendations(["brainplot.mosaic"], matched_obj),
                        }
            df = load_stats_table(p, nrows=200)
            cols = list(df.columns)
            low = {str(c).strip().lower() for c in cols}
            time_cols = {"time_ms", "time_s", "time", "latency_ms", "latency"}
            has_time_col = bool(time_cols & low)
            numeric_non_time = [
                c for c in cols if str(c).strip().lower() not in time_cols and pd.api.types.is_numeric_dtype(df[c])
            ]
            if ({"time_ms", "value"} & low and ({"channel", "roi"} & low or "condition" in low)) or (
                has_time_col and len(numeric_non_time) >= 1 and not ({"subject_id", "participant_id"} & low)
            ):
                kind = "erp_table"
                mods = ["brainplot.erp", "brainplot.topo", "brainplot.behavior"]
            elif ({"subject_id", "participant_id"} & low) and (
                {"rt", "rt_ms", "acc", "accuracy", "trial", "score"} & low
            ):
                subj_c = next(c for c in cols if str(c).lower() in ("subject_id", "participant_id"))
                cond_c = next((c for c in cols if str(c).lower() in ("condition", "cond", "task")), None)
                is_trial = (df.groupby([subj_c] + ([cond_c] if cond_c else [])).size().max() > 1) if len(df) else False
                kind = "behavior_trial_table" if is_trial else "behavior_subject_table"
                mods = ["brainplot.behavior", "brainplot.mosaic"]
            elif len(cols) >= 3 and str(cols[0]).lower() in ("", "unnamed: 0", "label", "channel", "roi", "node"):
                kind = "connectivity_matrix"
                mods = ["brainplot.stats", "brainplot.mosaic"]
            else:
                kind = "stats_table"
                mods = ["brainplot.stats", "brainplot.behavior", "brainplot.mosaic"]
            schema = infer_table_schema(df, source=p)
            matched = _match_registered_plugins(cols, data_format=suf)
            if suf in (".csv", ".tsv", ".txt"):
                n_rows, row_count_estimated, row_count_method = _count_text_rows_bounded(p)
            elif suf == ".parquet":
                n_rows = len(df)
                row_count_estimated = len(df) >= 200
                row_count_method = "sampled_bound" if row_count_estimated else "exact"
                try:
                    import pyarrow.parquet as pq

                    n_rows = int(pq.ParquetFile(p).metadata.num_rows)
                    row_count_estimated = False
                    row_count_method = "exact"
                except Exception:
                    pass
            elif suf == ".json":
                n_rows = len(df)
                row_count_estimated = file_size_bytes > _JSON_FULL_READ_LIMIT_BYTES or len(df) >= 200
                row_count_method = "sampled_bound" if row_count_estimated else "exact"
            else:
                n_rows = len(df)
                row_count_estimated = len(df) >= 200
                row_count_method = "sampled_bound" if row_count_estimated else "exact"
            return {
                "path": str(p),
                "detected_kind": kind,
                "columns": cols,
                "n_rows_sampled": len(df),
                "n_rows": n_rows,
                "row_count_estimated": row_count_estimated,
                "row_count_method": row_count_method,
                "shape": [n_rows, len(cols)],
                "file_size_bytes": file_size_bytes,
                "preview": _df_preview_records(df, max_rows=5),
                "schema": schema,
                "matched_plugins": matched,
                "recommended_modules": _append_plugin_recommendations(mods, matched),
            }
        if suf == ".npz":
            with np.load(p, allow_pickle=False) as z:
                keys = list(z.files)
            if "centers" in keys:
                kind, mods = "microstate_templates", ["brainplot.microstate", "brainplot.mosaic"]
            elif "matrix" in keys:
                kind, mods = "connectivity_matrix", ["brainplot.stats", "brainplot.mosaic"]
            elif "psd" in keys and "freqs" in keys:
                kind, mods = "psd_npz", ["brainplot.tfr", "brainplot.mosaic"]
            elif ("scores" in keys or "generalization" in keys) and ("times" in keys or "times_ms" in keys):
                kind, mods = (
                    "mvpa_npz",
                    ["brainplot.decoding", "brainplot.mosaic"],
                )
            elif "freqs" in keys:
                kind, mods = "tfr_npz", ["brainplot.tfr", "brainplot.mosaic"]
            else:
                kind, mods = "npz_generic", ["brainplot.mosaic"]
            matched = _match_registered_plugins(keys, data_format=".npz")
            return {
                "path": str(p),
                "detected_kind": kind,
                "keys": keys,
                "matched_plugins": matched,
                "recommended_modules": _append_plugin_recommendations(mods, matched),
            }
        if p.name.endswith("-tfr.h5"):
            return {
                "path": str(p),
                "detected_kind": "tfr_h5",
                "recommended_modules": ["brainplot.tfr", "brainplot.mosaic"],
            }
        if suf == ".stc":
            from brainplot._provenance import normalize_coordinate_space

            return {
                "path": str(p),
                "detected_kind": "source_stc",
                "coordinate_space": normalize_coordinate_space(default="fsaverage"),
                "recommended_modules": ["brainplot.source"],
            }
        if suf in (".fif", ".set", ".edf", ".bdf", ".vhdr", ".snirf"):
            return {
                "path": str(p),
                "detected_kind": "mne_or_neuro_recording",
                "recommended_modules": [
                    "brainplot.erp",
                    "brainplot.tfr",
                    "brainplot.topo",
                    "brainplot.behavior (timeseries)",
                ],
            }
        return {"path": str(p), "detected_kind": "unknown", "recommended_modules": []}

    # Directory inspection (BIDS / cluster / generic folder)
    if (p / "dataset_description.json").exists() or ((p / "participants.tsv").exists() and any(p.glob("sub-*"))):
        subs = sorted(d.name for d in p.glob("sub-*") if d.is_dir())
        modalities = sorted(
            {
                m.name
                for s in subs[:20]
                for m in (p / s).rglob("*")
                if m.is_dir() and m.name in ("eeg", "meg", "ieeg", "func", "anat", "beh", "fmap", "nirs")
            }
        )
        return {
            "path": str(p),
            "detected_kind": "bids_dataset",
            "n_subjects": len(subs),
            "sample_subjects": subs[:10],
            "modalities": modalities,
            "has_participants_tsv": (p / "participants.tsv").exists(),
            "recommended_modules": ["brainplot.mosaic", "brainplot.behavior", "brainplot.source", "brainplot.erp"],
        }
    if (p / "run_metadata.json").exists() and (p / "time_axis.csv").exists():
        meta = json.loads((p / "run_metadata.json").read_text(encoding="utf8"))
        tests = sorted(d.name for d in p.iterdir() if d.is_dir() and (d / "test_metadata.json").exists())
        return {
            "path": str(p),
            "detected_kind": "cluster_run",
            "groups": meta.get("groups", []),
            "conditions": meta.get("conditions", []),
            "tests": tests,
            "recommended_modules": ["brainplot.stats"],
        }

    epo_count = 0
    ave_count = 0
    set_count = 0
    tfr_count = 0
    stc_count = 0
    csv_count = 0
    npz_count = 0
    for _dirpath, dirnames, filenames in os.walk(p):
        dirnames[:] = [d for d in dirnames if not d.startswith(".")]
        for fname in filenames:
            low_name = fname.lower()
            if low_name.endswith("-epo.fif"):
                epo_count += 1
            elif low_name.endswith("-ave.fif"):
                ave_count += 1
            elif low_name.endswith(".set"):
                set_count += 1
            elif low_name.endswith("-tfr.h5"):
                tfr_count += 1
            elif low_name.endswith(".stc"):
                stc_count += 1
            elif low_name.endswith(".csv"):
                csv_count += 1
            elif low_name.endswith(".npz"):
                npz_count += 1
    mods = []
    if epo_count or ave_count or set_count:
        mods.append("brainplot.erp")
    if epo_count or tfr_count:
        mods.append("brainplot.tfr")
    if epo_count or stc_count:
        mods.append("brainplot.source")
    if npz_count:
        mods.append("brainplot.microstate / brainplot.stats")
    if csv_count:
        mods.append("brainplot.stats / brainplot.behavior")
    return {
        "path": str(p),
        "detected_kind": "directory",
        "counts": {
            "epo_fif": epo_count,
            "ave_fif": ave_count,
            "eeglab_set": set_count,
            "tfr_h5": tfr_count,
            "stc": stc_count,
            "csv": csv_count,
            "npz": npz_count,
        },
        "recommended_modules": mods,
    }


def load_tfr_precomputed(path: str | Path) -> dict:
    """Load precomputed MNE *-tfr.h5 or labeled .npz TFR array."""
    p = Path(path)
    tfr_info = None
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            named = {"power", "itc"}.intersection(z.files)
            if "measure" in z.files:
                measure = str(z["measure"].item())
            elif len(named) == 1:
                measure = next(iter(named))
            else:
                raise ValueError(f"{p}: specify measure=power or itc for ambiguous TFR arrays")
            key = measure if named else "data"
            if measure not in {"power", "itc"} or key not in z.files:
                raise ValueError(f"{p}: measure={measure!r} has no matching TFR array")
            arr = z[key]
            freqs = np.asarray(z["freqs"], dtype=float)
            times_ms = np.asarray(z["times_ms"], dtype=float)
            ch_names = [str(c) for c in z["ch_names"]] if "ch_names" in z.files else None
            if "unit" in z.files and str(z["unit"].item()) not in ({"dB"} if measure == "power" else {"", "1"}):
                raise ValueError(f"{p}: NPZ requires power in dB or dimensionless ITC")
            label = "Power (dB)" if measure == "power" else "ITC"
    else:
        import mne

        tfrs = mne.time_frequency.read_tfrs(p)
        if isinstance(tfrs, list) and len(tfrs) != 1:
            raise ValueError(f"{p}: provide one TFR per file, not multiple conditions")
        tfr = tfrs[0] if isinstance(tfrs, list) else tfrs
        # MNE stores the quantity, not proof of conversion to decibels.
        kind = getattr(tfr, "_data_type", "").casefold()
        if kind in {"inter-trial coherence", "itc"}:
            measure, label = "itc", "ITC"
        elif kind in {"power estimates", "average power estimates", "average power", "power"}:
            measure, label = "power", "Power"
        else:
            raise ValueError(f"{p}: unsupported TFR quantity {kind!r}; supply a labeled NPZ")
        arr = tfr.data
        freqs = np.asarray(tfr.freqs, dtype=float)
        times_ms = np.asarray(tfr.times, dtype=float) * 1000.0
        ch_names = list(tfr.ch_names)
        tfr_info = getattr(tfr, "info", None)
    if np.iscomplexobj(arr):
        raise ValueError(f"{p}: expected real TFR values")
    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 3 or not arr.size or not np.isfinite(arr).all():
        raise ValueError(f"{p}: TFR must be finite channel x frequency x time data")
    if measure == "itc" and (arr.min() < 0 or arr.max() > 1):
        raise ValueError(f"{p}: ITC must lie within [0, 1]")
    if ch_names is None:
        ch_names = [f"Ch{i + 1}" for i in range(arr.shape[0])]
    if (
        arr.shape != (len(ch_names), freqs.size, times_ms.size)
        or len(set(ch_names)) != len(ch_names)
        or any(v.ndim != 1 or not np.isfinite(v).all() or np.any(np.diff(v) <= 0) for v in (freqs, times_ms))
        or freqs.min() <= 0
    ):
        raise ValueError(f"{p}: inconsistent TFR channels, frequency or time coordinates")
    return dict(
        data=arr, freqs=freqs, times_ms=times_ms, ch_names=ch_names, measure=measure, label=label, info=tfr_info
    )


def load_stats_table(path: str | Path, sheet: str | int | None = 0, nrows: int | None = None) -> pd.DataFrame:
    """Load tidy statistical/behavioral table from CSV, TSV, Excel, Parquet, JSON, or SPSS (.sav)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".csv", ".tsv"):
        sep = "\t" if suf == ".tsv" else ","
        df = pd.read_csv(p, sep=sep, nrows=nrows, na_values=["."])
    elif suf == ".txt":
        sep = _sniff_txt_delimiter(p)
        if sep is None:
            raise ValueError(f"{p}: could not detect a tabular delimiter for .txt file")
        df = pd.read_csv(p, sep=sep, nrows=nrows, na_values=["."])
    elif suf in (".xlsx", ".xls"):
        df = pd.read_excel(p, sheet_name=0 if sheet is None else sheet, nrows=nrows)
    elif suf == ".parquet":
        df = None
        if nrows is not None:
            try:
                import pyarrow.parquet as pq

                pf = pq.ParquetFile(p)
                batch = next(pf.iter_batches(batch_size=int(nrows)), None)
                df = batch.to_pandas().head(int(nrows)) if batch is not None else pd.DataFrame()
            except Exception:
                df = None
        if df is None:
            df = pd.read_parquet(p)
            if nrows is not None:
                df = df.head(nrows)
    elif suf == ".json":
        if nrows is not None and int(p.stat().st_size) > _JSON_FULL_READ_LIMIT_BYTES:
            df = _read_bounded_json_table(p, nrows=int(nrows))
        else:
            df = pd.read_json(p)
            if nrows is not None:
                df = df.head(nrows)
    elif suf == ".sav":
        try:
            import pyreadstat
        except ImportError as exc:
            raise ImportError(f"{p}: reading SPSS .sav requires 'pyreadstat' (pip install pyreadstat)") from exc
        df, _ = pyreadstat.read_sav(str(p), row_limit=nrows or 0)
    else:
        raise ValueError(f"{p}: unsupported table format {suf!r}")
    if df.empty:
        raise ValueError(f"{p}: table is empty")
    return df


def _infer_column_unit(col_name: str, series: pd.Series) -> tuple[str, str]:
    """Infer physical unit and inference basis ('name' | 'range' | 'default') for a numeric column."""
    low = str(col_name).strip().lower()
    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    finite = vals[np.isfinite(vals)]

    if low.endswith("_ms") or low in ("time_ms", "rt_ms", "latency_ms", "duration_ms"):
        return "ms", "name"
    if low.endswith("_s") or low.endswith("_sec") or low in ("time_s", "rt_s", "latency_s"):
        return "s", "name"
    if low.endswith("_uv") or "µv" in low or "microvolt" in low:
        return "µV", "name"
    if low.endswith("_v") or "volt" in low:
        return "V", "name"
    if low.endswith("_hz") or low in ("freq", "frequency", "freq_hz", "sfreq"):
        return "Hz", "name"
    if low.endswith("_db") or "power_db" in low:
        return "dB", "name"
    if low.endswith("_mm") or low in ("pupil_mm", "x_mm", "y_mm", "z_mm"):
        return "mm", "name"
    if low.endswith("_pct") or "percent" in low:
        return "percent", "name"

    if finite.size == 0:
        return "unknown", "default"

    span = float(np.ptp(finite))
    max_abs = float(np.max(np.abs(finite)))
    min_v = float(np.min(finite))
    max_v = float(np.max(finite))

    if low in ("time", "t", "latency", "rt"):
        if span > 20.0 or max_abs > 20.0:
            return "ms", "range"
        return "s", "range"
    if low in ("acc", "accuracy", "hit_rate", "p_correct", "choice", "itc"):
        if 0.0 <= min_v and max_v <= 1.0:
            return "proportion", "range"
        if 0.0 <= min_v and max_v <= 100.0:
            return "percent", "range"
    if low in ("amp", "amplitude", "voltage", "erp"):
        if max_abs < 1e-3:
            return "V", "range"
        return "µV", "range"
    return "dimensionless", "default"


def infer_table_schema(df: pd.DataFrame, *, source: str | Path | None = None) -> dict:
    """Infer semantic column roles, physical units, dimensionality, and data quality warnings from a DataFrame."""
    cols = [str(c) for c in df.columns]
    low_map = {str(c).strip().lower(): str(c) for c in cols}

    def _pick(*candidates: str) -> str | None:
        for cand in candidates:
            if cand in low_map:
                return low_map[cand]
        return None

    roles: dict[str, str | list[str] | None] = {
        "subject": _pick("subject_id", "participant_id", "subject", "subj", "sub_id", "id"),
        "group": _pick("group", "grp", "cohort", "diagnosis"),
        "condition": _pick("condition", "cond", "task", "task_type", "stimulus", "trial_type"),
        "time": _pick("time_ms", "time_s", "time", "latency", "latency_ms", "t"),
        "channel": _pick("channel", "ch", "electrode", "roi", "sensor"),
        "trial": _pick("trial", "trial_id", "epoch", "trial_num"),
    }

    coord_cols = [c for c in ("x", "y", "z", "x_mm", "y_mm", "z_mm") if c in low_map]
    if len(coord_cols) >= 3:
        roles["coordinates"] = [low_map[c] for c in coord_cols[:3]]

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    units: dict[str, dict[str, str]] = {}
    warnings: list[str] = []
    missing_counts: dict[str, int] = {}

    for c in cols:
        n_miss = int(df[c].isna().sum())
        if n_miss > 0:
            missing_counts[c] = n_miss
        if pd.api.types.is_numeric_dtype(df[c]):
            numeric_cols.append(c)
            unit, basis = _infer_column_unit(c, df[c])
            units[c] = {"unit": unit, "basis": basis}
            vals = df[c].to_numpy(dtype=float, copy=False)
            finite = vals[np.isfinite(vals)]
            if vals.size > 0 and finite.size < vals.size:
                warnings.append(f"Column {c!r} contains {int(vals.size - finite.size)} non-finite value(s)")
            if unit == "s" and basis == "name" and finite.size > 0 and float(np.max(np.abs(finite))) > 100.0:
                warnings.append(
                    f"Column {c!r} is named in seconds ('s') but has values up to {float(np.max(np.abs(finite))):.1f}; "
                    "verify whether values are actually in ms"
                )
            if (
                unit == "ms"
                and basis == "name"
                and finite.size > 0
                and float(np.ptp(finite)) < 2.0
                and float(np.max(np.abs(finite))) <= 2.0
            ):
                warnings.append(
                    f"Column {c!r} is named in milliseconds ('ms') but spans <= 2.0; "
                    "verify whether values are actually in seconds"
                )
        else:
            categorical_cols.append(c)

    role_values = {v for v in roles.values() if isinstance(v, str)}
    value_cols = [c for c in numeric_cols if c not in role_values]
    roles["values"] = value_cols

    subj_col = roles["subject"]
    cond_col = roles["condition"]
    time_col = roles["time"]
    n_subjects = int(df[subj_col].dropna().nunique()) if isinstance(subj_col, str) else None
    is_trial_level = False
    repeated_measures = False
    if isinstance(subj_col, str) and len(df) > 0:
        cell_keys = [subj_col]
        if isinstance(cond_col, str):
            cell_keys.append(cond_col)
        if isinstance(time_col, str):
            cell_keys.append(time_col)
        max_per_cell = int(df.groupby(cell_keys, dropna=True).size().max())
        is_trial_level = max_per_cell > 1
        if isinstance(cond_col, str):
            conds_per_subj = df.groupby(subj_col, dropna=True)[cond_col].nunique()
            repeated_measures = bool((conds_per_subj > 1).any())

    return {
        "source": str(source) if source is not None else None,
        "dimensions": {"n_rows": int(len(df)), "n_cols": int(len(cols))},
        "roles": roles,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "units": units,
        "n_subjects": n_subjects,
        "is_trial_level": is_trial_level,
        "repeated_measures": repeated_measures,
        "missing_counts": missing_counts,
        "warnings": warnings,
    }
