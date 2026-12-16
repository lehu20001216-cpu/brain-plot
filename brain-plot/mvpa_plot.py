"""Standalone spec-driven MVPA decoding plotter for brain-plot.

    python mvpa_plot.py plot <spec.json>

Supports 1-D decoding time-courses (``kind: "timecourse"``), 2-D temporal
generalization matrices (``kind: "generalization"``), or side-by-side panels
(``kind: "both"``) from ``.npz`` or ``.csv`` inputs.
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import standalone_runner
from brainplot._render.decoding import plot_mvpa_generalization, plot_mvpa_timecourse


def _load_mvpa_input(data_path: Path):
    """Load MVPA decoding results from .npz or .csv."""
    if not data_path.exists():
        raise FileNotFoundError(f"MVPA data file not found: {data_path}")
    suffix = data_path.suffix.lower()
    if suffix == ".npz":
        with np.load(data_path, allow_pickle=False) as z:
            if "times" in z:
                times = np.asarray(z["times"], dtype=float)
            elif "times_ms" in z:
                times = np.asarray(z["times_ms"], dtype=float) / 1000.0
            else:
                raise ValueError(f"{data_path.name}: .npz must contain 'times' (s) or 'times_ms'")
            out = {"times": times}
            for k in ("scores", "sem", "sig_mask", "generalization", "gen_sig_mask"):
                if k in z:
                    out[k] = np.asarray(z[k])
            if "labels" in z:
                out["labels"] = [str(x) for x in z["labels"]]
            if "scores" not in out and "generalization" not in out:
                raise ValueError(f"{data_path.name}: .npz must contain 'scores' and/or 'generalization'")
            return out
    if suffix in (".csv", ".tsv"):
        import pandas as pd

        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(data_path, sep=sep)
        if "time_s" in df.columns or "times" in df.columns:
            t_col = "time_s" if "time_s" in df.columns else "times"
            times = df[t_col].to_numpy(dtype=float)
        elif "time_ms" in df.columns or "times_ms" in df.columns:
            t_col = "time_ms" if "time_ms" in df.columns else "times_ms"
            times = df[t_col].to_numpy(dtype=float) / 1000.0
        else:
            raise ValueError(f"{data_path.name}: CSV must contain 'time_s', 'times', 'time_ms', or 'times_ms'")
        val_cols = [c for c in df.columns if c != t_col and not c.endswith("_sem") and not c.endswith("_sig")]
        if not val_cols:
            raise ValueError(f"{data_path.name}: CSV has no decoding score columns")
        scores = np.vstack([df[c].to_numpy(dtype=float) for c in val_cols])
        out = {"times": times, "scores": scores, "labels": val_cols}
        sem_cols = [f"{c}_sem" for c in val_cols]
        if all(sc in df.columns for sc in sem_cols):
            out["sem"] = np.vstack([df[sc].to_numpy(dtype=float) for sc in sem_cols])
        sig_cols = [f"{c}_sig" for c in val_cols]
        if all(sc in df.columns for sc in sig_cols):
            out["sig_mask"] = np.vstack([df[sc].to_numpy(dtype=bool) for sc in sig_cols])
        return out
    raise ValueError(f"Unsupported MVPA input format '{suffix}'; expected .npz, .csv, or .tsv")


def _render_mvpa(fig, gs_slot, style_name: str, preset_cfg: dict, spec: dict, base_dir: Path | None):
    data_path = standalone_runner.resolve_path(spec["data"], base_dir)
    payload = _load_mvpa_input(data_path)

    times = payload["times"]
    kind = str(spec.get("kind", "timecourse")).lower()
    if kind not in ("timecourse", "generalization", "both"):
        raise ValueError(f"MVPA kind must be 'timecourse', 'generalization', or 'both' (got '{kind}')")

    chance = spec.get("chance", 0.5)
    metric = spec.get("metric", "AUC")
    time_unit = spec.get("time_unit", "ms")
    vlim = spec.get("vlim")
    cmap = spec.get("cmap")
    labels = spec.get("labels", payload.get("labels"))

    if kind == "timecourse":
        ax = fig.add_subplot(gs_slot)
        plot_mvpa_timecourse(
            times,
            payload["scores"],
            sem=payload.get("sem"),
            chance=chance,
            sig_mask=payload.get("sig_mask"),
            metric=metric,
            labels=labels,
            time_unit=time_unit,
            ax=ax,
            style=style_name,
        )
        if spec.get("title"):
            ax.set_title(str(spec["title"]), pad=6)
        fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.16)
    elif kind == "generalization":
        mat = payload.get("generalization", payload.get("scores"))
        g_sig = payload.get("gen_sig_mask")
        if g_sig is None and payload.get("sig_mask") is not None:
            cand = np.asarray(payload["sig_mask"])
            if cand.ndim == 2:
                g_sig = cand
        gs = gs_slot.subgridspec(1, 2, width_ratios=[18, 1], wspace=0.08)
        ax = fig.add_subplot(gs[0, 0])
        cax = fig.add_subplot(gs[0, 1])
        plot_mvpa_generalization(
            times,
            mat,
            chance=chance,
            sig_mask=g_sig,
            vlim=vlim,
            metric=metric,
            cmap=cmap,
            time_unit=time_unit,
            ax=ax,
            cax=cax,
            style=style_name,
        )
        if spec.get("title"):
            ax.set_title(str(spec["title"]), pad=6)
        fig.subplots_adjust(left=0.14, right=0.90, top=0.90, bottom=0.14)
    else:
        mat = payload.get("generalization")
        if mat is None:
            raise ValueError("kind='both' requires both 'scores' and 'generalization' arrays in the .npz")
        gs = gs_slot.subgridspec(1, 3, width_ratios=[1.35, 1.0, 0.06], wspace=0.35)
        ax_tc = fig.add_subplot(gs[0, 0])
        ax_gen = fig.add_subplot(gs[0, 1])
        cax = fig.add_subplot(gs[0, 2])
        plot_mvpa_timecourse(
            times,
            payload["scores"],
            sem=payload.get("sem"),
            chance=chance,
            sig_mask=payload.get("sig_mask"),
            metric=metric,
            labels=labels,
            time_unit=time_unit,
            ax=ax_tc,
            style=style_name,
        )
        plot_mvpa_generalization(
            times,
            mat,
            chance=chance,
            sig_mask=payload.get("gen_sig_mask"),
            vlim=vlim,
            metric=metric,
            cmap=cmap,
            time_unit=time_unit,
            ax=ax_gen,
            cax=cax,
            style=style_name,
        )
        ax_tc.set_title("Decoding time-course", pad=5)
        ax_gen.set_title("Temporal generalization", pad=5)
        if spec.get("title"):
            fig.suptitle(str(spec["title"]), y=0.98)
        fig.subplots_adjust(left=0.10, right=0.92, top=0.86, bottom=0.16)

    return {
        "input": str(data_path),
        "kind": kind,
        "metric": metric,
        "chance": chance,
        "n_times": int(len(times)),
    }


def plot_mvpa_spec(spec: dict, base_dir: Path | None = None):
    """Render a standalone MVPA decoding figure from a spec dict."""
    s = dict(spec)
    if "out" not in s and "out_dir" in s:
        s["out"] = str(Path(s["out_dir"]) / s.get("name", "mvpa_decoding"))
    kind = str(s.get("kind", "timecourse")).lower()
    return standalone_runner.run_standalone_plot(
        s,
        base_dir=base_dir,
        default_height_mm=105.0 if kind == "generalization" else 85.0,
        layout=None,
        render_fn=lambda fig, gs_slot, preset, p_cfg: _render_mvpa(fig, gs_slot, preset, p_cfg, s, base_dir),
    )


plot = plot_mvpa_spec


if __name__ == "__main__":
    raise SystemExit(standalone_runner.run_standalone_cli("mvpa_plot.py", plot_mvpa_spec))
