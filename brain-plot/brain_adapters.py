"""Universal data discovery (`inspect`) and format adapters for brain-plot."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from safe_query import filter_dataframe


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

            img = nib.load(str(p))
            return {
                "path": str(p),
                "detected_kind": "nifti_volume",
                "shape": list(img.shape),
                "zooms": [float(z) for z in img.header.get_zooms()],
                "recommended_modules": ["neuro_map_plot.py", "brain_plot.py (brain_slice/brain_glass/brain_surface)"],
            }
        if suf in (".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".json", ".sav"):
            df = load_stats_table(p, nrows=200)
            cols = list(df.columns)
            low = {str(c).lower() for c in cols}
            if {"time_ms", "value"} & low and ({"channel", "roi"} & low or "condition" in low):
                kind = "erp_table"
                mods = ["brain_plot.py (erp)", "erp_plot.py", "grammar_plot.py"]
            elif ({"subject_id", "participant_id"} & low) and (
                {"rt", "rt_ms", "acc", "accuracy", "trial", "score"} & low
            ):
                subj_c = next(c for c in cols if str(c).lower() in ("subject_id", "participant_id"))
                cond_c = next((c for c in cols if str(c).lower() in ("condition", "cond", "task")), None)
                is_trial = (df.groupby([subj_c] + ([cond_c] if cond_c else [])).size().max() > 1) if len(df) else False
                kind = "behavior_trial_table" if is_trial else "behavior_subject_table"
                mods = ["behavior_plot.py", "grammar_plot.py", "brain_plot.py (grammar/behavior_*)"]
            elif len(cols) >= 3 and str(cols[0]).lower() in ("", "unnamed: 0", "label", "channel", "roi", "node"):
                kind = "connectivity_matrix"
                mods = ["conn_plot.py", "brain_plot.py (conn_matrix/conn_circle)"]
            else:
                kind = "stats_table"
                mods = ["grammar_plot.py", "stats_plot.py", "brain_plot.py (grammar/stats_*)"]
            return {
                "path": str(p),
                "detected_kind": kind,
                "columns": cols,
                "n_rows_sampled": len(df),
                "recommended_modules": mods,
            }
        if suf == ".npz":
            with np.load(p, allow_pickle=False) as z:
                keys = list(z.files)
            if "centers" in keys:
                kind, mods = "microstate_templates", ["microstate_plot.py", "brain_plot.py (microstate_3in1)"]
            elif "matrix" in keys:
                kind, mods = "connectivity_matrix", ["conn_plot.py", "brain_plot.py (conn_matrix)"]
            elif "freqs" in keys:
                kind, mods = "tfr_npz", ["tfr_plot.py", "brain_plot.py (tfr)"]
            else:
                kind, mods = "npz_generic", ["brain_plot.py"]
            return {"path": str(p), "detected_kind": kind, "keys": keys, "recommended_modules": mods}
        if p.name.endswith("-tfr.h5"):
            return {
                "path": str(p),
                "detected_kind": "tfr_h5",
                "recommended_modules": ["tfr_plot.py", "brain_plot.py (tfr)"],
            }
        if suf == ".stc":
            return {"path": str(p), "detected_kind": "source_stc", "recommended_modules": ["source_plot.py"]}
        if suf in (".fif", ".set", ".edf", ".bdf", ".vhdr", ".snirf"):
            return {
                "path": str(p),
                "detected_kind": "mne_or_neuro_recording",
                "recommended_modules": [
                    "erp_plot.py",
                    "erp_image_plot.py",
                    "tfr_plot.py",
                    "grammar_plot.py (timeseries)",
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
            "recommended_modules": ["brain_plot.py", "grammar_plot.py", "neuro_map_plot.py", "erp_plot.py"],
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
            "recommended_modules": ["cluster_plot.py"],
        }

    epo = sorted(p.rglob("*-epo.fif"))
    ave = sorted(p.rglob("*-ave.fif"))
    sets = sorted(p.rglob("*.set"))
    tfrs = sorted(p.rglob("*-tfr.h5"))
    stcs = sorted(p.rglob("*.stc"))
    csvs = sorted(p.rglob("*.csv"))
    npzs = sorted(p.rglob("*.npz"))
    mods = []
    if epo or ave or sets:
        mods.append("erp_plot.py")
    if epo or tfrs:
        mods.append("tfr_plot.py")
    if epo or stcs:
        mods.append("source_plot.py")
    if npzs:
        mods.append("microstate_plot.py / conn_plot.py")
    if csvs:
        mods.append("stats_plot.py / conn_plot.py")
    return {
        "path": str(p),
        "detected_kind": "directory",
        "counts": {
            "epo_fif": len(epo),
            "ave_fif": len(ave),
            "eeglab_set": len(sets),
            "tfr_h5": len(tfrs),
            "stc": len(stcs),
            "csv": len(csvs),
            "npz": len(npzs),
        },
        "recommended_modules": mods,
    }


def load_erp_table(
    path: str | Path,
    group_col: str = "group",
    condition_col: str = "condition",
    subject_col: str = "subject_id",
    time_col: str = "time_ms",
    channel_col: str = "channel",
    value_col: str = "value",
) -> dict:
    """Load tidy ERP table (CSV/TSV) into structured arrays per (group, condition)."""
    p = Path(path)
    sep = "\t" if p.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(p, sep=sep)
    if time_col not in df.columns or value_col not in df.columns:
        raise ValueError(f"{p}: ERP table requires at least {time_col!r} and {value_col!r} columns")
    if group_col not in df.columns:
        df[group_col] = "All"
    if condition_col not in df.columns:
        df[condition_col] = "Condition"
    if subject_col not in df.columns:
        df[subject_col] = "grand_avg"
    if channel_col not in df.columns:
        df[channel_col] = "ROI"

    for key in (time_col, value_col):
        df[key] = pd.to_numeric(df[key], errors="raise")
        if not np.isfinite(df[key].to_numpy(dtype=float)).all():
            raise ValueError(f"{p}: non-finite ERP table column {key}")
    if df[[group_col, condition_col, subject_col, channel_col]].isna().any().any():
        raise ValueError(f"{p}: incomplete ERP table identifiers")
    times_ms = np.sort(df[time_col].unique().astype(float))
    channels = list(dict.fromkeys(df[channel_col].astype(str)))
    groups = list(dict.fromkeys(df[group_col].astype(str)))
    conditions = list(dict.fromkeys(df[condition_col].astype(str)))

    series: dict[tuple[str, str, str], np.ndarray] = {}
    for (grp, cond, ch), sub in df.groupby([group_col, condition_col, channel_col], sort=False):
        piv = sub.pivot_table(index=subject_col, columns=time_col, values=value_col, aggfunc="mean")
        piv = piv.reindex(columns=times_ms)
        series[(str(grp), str(cond), str(ch))] = piv.to_numpy(dtype=float)

    return {
        "times_ms": times_ms,
        "channels": channels,
        "groups": groups,
        "conditions": conditions,
        "series": series,  # (group, condition, channel) -> (n_subj, n_times)
    }


def load_tfr_precomputed(path: str | Path) -> dict:
    """Load precomputed MNE *-tfr.h5 or labeled .npz TFR array."""
    p = Path(path)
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
    return dict(data=arr, freqs=freqs, times_ms=times_ms, ch_names=ch_names, measure=measure, label=label)


def load_connectivity(path: str | Path) -> dict:
    """Load labeled connectivity matrix from .csv/.tsv or .npz, aligning rows to column label order."""
    p = Path(path)
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            mat = np.array(z["matrix"], dtype=float)
            labels = [str(x) for x in z["labels"]]
            mask = np.array(z["mask"], dtype=bool) if "mask" in z.files else None
            return {"matrix": mat, "labels": labels, "mask": mask}
    sep = "\t" if p.suffix.lower() == ".tsv" else ","
    df = pd.read_csv(p, sep=sep, index_col=0)
    if df.shape[0] != df.shape[1]:
        raise ValueError(f"{p}: connectivity matrix must be square (got {df.shape})")
    col_labels = [str(c) for c in df.columns]
    row_labels = [str(r) for r in df.index]
    if row_labels != col_labels:
        if set(row_labels) != set(col_labels):
            raise ValueError(f"{p}: connectivity row labels {row_labels} do not match column labels {col_labels}")
        df.index = row_labels
        df.columns = col_labels
        df = df.reindex(index=col_labels, columns=col_labels)
    return {"matrix": df.to_numpy(dtype=float), "labels": col_labels, "mask": None}


def load_stats_table(path: str | Path, sheet: str | int | None = 0, nrows: int | None = None) -> pd.DataFrame:
    """Load tidy statistical/behavioral table from CSV, TSV, Excel, Parquet, JSON, or SPSS (.sav)."""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in (".csv", ".tsv"):
        sep = "\t" if suf == ".tsv" else ","
        df = pd.read_csv(p, sep=sep, nrows=nrows)
    elif suf in (".xlsx", ".xls"):
        df = pd.read_excel(p, sheet_name=0 if sheet is None else sheet, nrows=nrows)
    elif suf == ".parquet":
        df = pd.read_parquet(p)
        if nrows is not None:
            df = df.head(nrows)
    elif suf == ".json":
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


def load_any_table(
    path: str | Path,
    sheet: str | int | None = 0,
    query: str | None = None,
    mapping: dict[str, str] | None = None,
    dropna_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Universal tidy table loader with optional Excel sheet, query filtering, and column mapping."""
    df_raw = load_stats_table(path, sheet=sheet)
    n_raw = int(len(df_raw))
    df = filter_dataframe(df_raw, query)
    if mapping:
        # mapping maps source_col -> target_col (or target_col -> source_col? support source -> target explicitly)
        missing_src = [src for src in mapping if src not in df.columns]
        if missing_src:
            raise ValueError(f"{path}: mapping source column(s) {missing_src} not found; available: {list(df.columns)}")
        df = df.rename(columns=mapping)
    if dropna_cols:
        missing_chk = [c for c in dropna_cols if c not in df.columns]
        if missing_chk:
            raise ValueError(f"{path}: missing required column(s) {missing_chk}; available: {list(df.columns)}")
        df = df.dropna(subset=dropna_cols).copy()
    if df.empty:
        raise ValueError(f"{path}: 0 rows remain after filtering/mapping")
    return df, {
        "source": str(path),
        "n_rows_raw": n_raw,
        "n_rows_used": int(len(df)),
        "query": query,
    }


def load_continuous_timeseries(
    path: str | Path,
    channels: list[str] | None = None,
    tmin_s: float = 0.0,
    tmax_s: float | None = None,
    resample_hz: float | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load continuous MNE-supported recording (.fif/.edf/.bdf/.vhdr/.snirf) into tidy time-series DataFrame."""
    import mne

    p = Path(path)
    raw = mne.io.read_raw(p, preload=True, verbose="error")
    if channels:
        missing = [c for c in channels if c not in raw.ch_names]
        if missing:
            raise ValueError(f"{p}: unknown channel(s) {missing}; available: {raw.ch_names}")
        raw.pick(channels)
    if resample_hz:
        raw.resample(float(resample_hz), verbose="error")
    if tmax_s is not None or tmin_s > 0.0:
        raw.crop(tmin=float(tmin_s), tmax=float(tmax_s) if tmax_s is not None else None)
    data, times = raw.get_data(return_times=True)
    rows = []
    for ci, ch in enumerate(raw.ch_names):
        rows.append(pd.DataFrame({"time_s": times, "value": data[ci], "channel": ch}))
    df = pd.concat(rows, ignore_index=True)
    return df, {"source": str(p), "n_channels": len(raw.ch_names), "sfreq": float(raw.info["sfreq"])}


def aggregate_behavior_table(
    path: str | Path,
    value_col: str = "value",
    subject_col: str = "subject_id",
    group_col: str | None = None,
    condition_col: str | None = None,
    x_col: str | None = None,
    extra_cols: list[str] | None = None,
    agg: str = "mean",
    filter_query: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Aggregate trial-level or subject-level behavioral CSV/TSV to subject level.

    Prevents pseudoreplication by requiring `subject_col` whenever multiple rows
    exist per cell, and records trial/subject provenance.
    """
    df_raw = load_stats_table(path)
    n_trials_raw = int(len(df_raw))
    df = filter_dataframe(df_raw, filter_query)
    if value_col not in df.columns:
        raise ValueError(f"{path}: missing value_col {value_col!r}; available: {list(df.columns)}")
    df = df[np.isfinite(pd.to_numeric(df[value_col], errors="coerce"))].copy()
    df[value_col] = df[value_col].astype(float)
    n_trials_used = int(len(df))
    if n_trials_used == 0:
        raise ValueError(f"{path}: 0 valid rows remain after filtering/NaN removal")

    cell_cols: list[str] = []
    for c in [group_col, condition_col, x_col, *(extra_cols or [])]:
        if c and c not in cell_cols:
            if c not in df.columns:
                raise ValueError(f"{path}: missing column {c!r}; available: {list(df.columns)}")
            cell_cols.append(c)

    if subject_col not in df.columns:
        max_per_cell = int(df.groupby(cell_cols).size().max()) if cell_cols else len(df)
        if max_per_cell > 1:
            raise ValueError(
                f"{path}: multiple rows per cell ({max_per_cell}) without subject_col={subject_col!r}; "
                "provide subject_col to aggregate trial-level data and prevent pseudoreplication"
            )
        df[subject_col] = [f"S{i + 1:03d}" for i in range(len(df))]
    else:
        df = df[df[subject_col].notna() & (df[subject_col].astype(str).str.strip() != "")].copy()
        n_trials_used = int(len(df))
        if n_trials_used == 0:
            raise ValueError(f"{path}: 0 valid rows remain after dropping empty {subject_col!r}")

    if agg not in ("mean", "median", "rate"):
        raise ValueError(f"Unsupported agg {agg!r}; expected 'mean', 'median', or 'rate'")
    if agg == "rate":
        vals = df[value_col].to_numpy()
        if np.any((vals < 0.0) | (vals > 1.0)):
            raise ValueError(f"{path}: agg='rate' requires {value_col!r} values in [0, 1]")

    group_keys = [subject_col] + cell_cols
    grouped = df.groupby(group_keys, sort=False, as_index=False)[value_col]
    agg_df = grouped.median() if agg == "median" else grouped.mean()

    if group_col and group_col in agg_df.columns:
        n_subj_grp = {str(g): int(sub[subject_col].nunique()) for g, sub in agg_df.groupby(group_col, sort=False)}
    else:
        n_subj_grp = {"all": int(agg_df[subject_col].nunique())}

    provenance = {
        "source": str(path),
        "filter_query": filter_query,
        "aggregation_method": agg,
        "n_trials_raw": n_trials_raw,
        "n_trials_used": n_trials_used,
        "n_subjects_per_group": n_subj_grp,
    }
    return agg_df, provenance


def load_subject_wide_table(
    path: str | Path,
    cols: list[str],
    subject_col: str = "subject_id",
    group_col: str | None = None,
    filter_query: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Load subject-level table for correlation/heatmap; rejects duplicate subject_id rows (no pseudoreplication)."""
    df_raw = load_stats_table(path)
    n_raw = int(len(df_raw))
    df = filter_dataframe(df_raw, filter_query)
    for c in cols:
        if c not in df.columns:
            raise ValueError(f"{path}: missing column {c!r}; available: {list(df.columns)}")
    if subject_col in df.columns:
        df = df[df[subject_col].notna() & (df[subject_col].astype(str).str.strip() != "")].copy()
        dups = df[subject_col].astype(str).duplicated(keep=False)
        if dups.any():
            bad_ids = sorted(df.loc[dups, subject_col].astype(str).unique().tolist())[:5]
            raise ValueError(
                f"{path}: duplicate {subject_col!r} rows detected for correlation/heatmap ({bad_ids}); "
                "aggregate or filter to one row per subject to prevent pseudoreplication"
            )
    if df.empty:
        raise ValueError(f"{path}: 0 valid rows remain for correlation/heatmap")
    prov = {
        "source": str(path),
        "filter_query": filter_query,
        "aggregation_method": "subject_level_unique",
        "n_rows_raw": n_raw,
        "n_subjects": int(df[subject_col].nunique()) if subject_col in df.columns else int(len(df)),
    }
    return df, prov
