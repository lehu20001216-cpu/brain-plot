"""Standalone spec-driven Power Spectral Density (PSD) plotter for brain-plot.

    python psd_plot.py plot <spec.json>

Accepts precomputed PSD arrays from ``.npz`` (keys: ``freqs``, ``psd``, optional
``sem``, ``labels``, ``band_values``, ``band_labels``, ``ch_names``, ``montage``)
or ``.csv`` (first column ``freq_hz``/``freqs``, remaining columns PSD curves).
"""

from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import standalone_runner
from brainplot._render.spectral import DEFAULT_PSD_BANDS, plot_psd, plot_psd_topomap


def _load_psd_input(data_path: Path):
    """Load PSD data from .npz or .csv."""
    if not data_path.exists():
        raise FileNotFoundError(f"PSD data file not found: {data_path}")
    suffix = data_path.suffix.lower()
    if suffix == ".npz":
        with np.load(data_path, allow_pickle=False) as z:
            if "freqs" not in z or "psd" not in z:
                raise ValueError(f"{data_path.name}: .npz must contain 'freqs' and 'psd' arrays")
            out = {
                "freqs": np.asarray(z["freqs"], dtype=float),
                "psd": np.asarray(z["psd"], dtype=float),
            }
            if "sem" in z:
                out["sem"] = np.asarray(z["sem"], dtype=float)
            if "labels" in z:
                out["labels"] = [str(x) for x in z["labels"]]
            if "band_values" in z:
                out["band_values"] = np.asarray(z["band_values"], dtype=float)
            if "band_labels" in z:
                out["band_labels"] = [str(x) for x in z["band_labels"]]
            if "ch_names" in z:
                out["ch_names"] = [str(x) for x in z["ch_names"]]
            if "montage" in z:
                out["montage"] = str(z["montage"].item() if np.ndim(z["montage"]) == 0 else z["montage"][0])
            return out
    if suffix in (".csv", ".tsv"):
        import pandas as pd

        sep = "\t" if suffix == ".tsv" else ","
        df = pd.read_csv(data_path, sep=sep)
        freq_col = next((c for c in df.columns if c.lower() in ("freq", "freqs", "freq_hz", "frequency", "hz")), None)
        if freq_col is None:
            raise ValueError(f"{data_path.name}: CSV must contain a frequency column (e.g. 'freqs' or 'freq_hz')")
        val_cols = [c for c in df.columns if c != freq_col and not c.endswith("_sem")]
        if not val_cols:
            raise ValueError(f"{data_path.name}: CSV has no PSD value columns")
        psd = np.vstack([df[c].to_numpy(dtype=float) for c in val_cols])
        out = {"freqs": df[freq_col].to_numpy(dtype=float), "psd": psd, "labels": val_cols}
        sem_cols = [f"{c}_sem" for c in val_cols]
        if all(sc in df.columns for sc in sem_cols):
            out["sem"] = np.vstack([df[sc].to_numpy(dtype=float) for sc in sem_cols])
        return out
    raise ValueError(f"Unsupported PSD input format '{suffix}'; expected .npz, .csv, or .tsv")


def _render_psd(fig, gs_slot, style_name: str, preset_cfg: dict, spec: dict, base_dir: Path | None):
    data_path = standalone_runner.resolve_path(spec["data"], base_dir)
    payload = _load_psd_input(data_path)

    freqs = payload["freqs"]
    psd = np.asarray(payload["psd"], dtype=float)
    if psd.ndim == 3:
        # (n_cond, n_ch, n_freqs) -> average across channels for 1-D spectrum
        psd = psd.mean(axis=1)
    sem = payload.get("sem")
    labels = spec.get("labels", payload.get("labels"))
    bands = spec.get("bands", True)
    fmin = spec.get("fmin")
    fmax = spec.get("fmax")
    db = bool(spec.get("db", True))
    unit = spec.get("unit")

    band_values = payload.get("band_values")
    ch_names = spec.get("ch_names", payload.get("ch_names"))
    show_topomaps = bool(spec.get("show_topomaps", band_values is not None and ch_names is not None))

    if show_topomaps and band_values is not None and ch_names is not None:
        import mne

        bv = np.asarray(band_values, dtype=float)
        if bv.ndim == 1:
            bv = bv[None, :]
        n_bands = bv.shape[0]
        band_labels = spec.get("band_labels", payload.get("band_labels")) or [b[0] for b in DEFAULT_PSD_BANDS[:n_bands]]
        montage_name = spec.get("montage", payload.get("montage", "standard_1020"))
        info = mne.create_info(ch_names=list(ch_names), sfreq=250.0, ch_types="eeg")
        info.set_montage(montage_name, on_missing="ignore")

        gs = gs_slot.subgridspec(2, n_bands, height_ratios=[1.6, 1.0], hspace=0.45, wspace=0.25)
        ax_psd = fig.add_subplot(gs[0, :])
        plot_psd(
            freqs,
            psd,
            sem=sem,
            labels=labels,
            bands=bands,
            fmin=fmin,
            fmax=fmax,
            db=db,
            unit=unit,
            ax=ax_psd,
            style=style_name,
        )
        for bi in range(n_bands):
            ax_t = fig.add_subplot(gs[1, bi])
            lbl = band_labels[bi] if bi < len(band_labels) else f"Band {bi + 1}"
            plot_psd_topomap(bv[bi], info, band_label=lbl, ax=ax_t, style=style_name)
    else:
        ax_psd = fig.add_subplot(gs_slot)
        plot_psd(
            freqs,
            psd,
            sem=sem,
            labels=labels,
            bands=bands,
            fmin=fmin,
            fmax=fmax,
            db=db,
            unit=unit,
            ax=ax_psd,
            style=style_name,
        )

    if spec.get("title"):
        ax_psd.set_title(str(spec["title"]), pad=6)

    fig.subplots_adjust(left=0.12, right=0.96, top=0.90, bottom=0.14)
    return {
        "input": str(data_path),
        "n_freqs": int(len(freqs)),
        "n_curves": int(psd.shape[0] if psd.ndim == 2 else 1),
        "db": db,
        "show_topomaps": show_topomaps,
    }


def plot_psd_spec(spec: dict, base_dir: Path | None = None):
    """Render a standalone PSD figure from a spec dict."""
    s = dict(spec)
    if "out" not in s and "out_dir" in s:
        s["out"] = str(Path(s["out_dir"]) / s.get("name", "psd_spectrum"))
    return standalone_runner.run_standalone_plot(
        s,
        base_dir=base_dir,
        default_height_mm=115.0 if s.get("show_topomaps") else 85.0,
        layout=None,
        render_fn=lambda fig, gs_slot, preset, p_cfg: _render_psd(fig, gs_slot, preset, p_cfg, s, base_dir),
    )


plot = plot_psd_spec


if __name__ == "__main__":
    raise SystemExit(standalone_runner.run_standalone_cli("psd_plot.py", plot_psd_spec))
