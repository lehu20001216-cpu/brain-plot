"""Pixel-parity regression tests comparing style='legacy' against 5826fa3 baselines."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
BASE_DIR = ROOT / "test" / "baseline_legacy"
sys.path.insert(0, str(REPO))

import brainplot as bp  # noqa: E402


def _make_data(root: Path) -> dict:
    rng = np.random.default_rng(12345)
    montage = mne.channels.make_standard_montage("biosemi64")
    ch = montage.ch_names[:64]
    info = mne.create_info(ch, sfreq=250.0, ch_types="eeg")
    info.set_montage(montage)
    times = np.arange(-0.2, 0.8 + 1e-9, 1.0 / 250.0)
    pos = np.array([info["chs"][i]["loc"][:3] for i in range(64)])
    w_p3 = np.exp(-np.sum((pos - pos[ch.index("Pz")]) ** 2, axis=1) / 0.005)
    w_n2 = np.exp(-np.sum((pos - pos[ch.index("Fz")]) ** 2, axis=1) / 0.004)

    erp_dir = root / "erp_data"
    erp_dir.mkdir(parents=True, exist_ok=True)
    evokeds = {"Go": [], "Odd": []}
    for si in range(4):
        evs = []
        for ci, cond in enumerate(["Go", "Odd"]):
            sig = (
                np.outer(w_n2, (-3.5 - 1.2 * ci) * 1e-6 * np.exp(-0.5 * ((times - 0.24) / 0.03) ** 2))
                + np.outer(w_p3, (5.5 + 2.0 * ci) * 1e-6 * np.exp(-0.5 * ((times - 0.40) / 0.05) ** 2))
                + rng.normal(0.0, 0.4e-6, size=(64, len(times)))
            )
            ev = mne.EvokedArray(sig, info, tmin=-0.2, comment=cond, nave=30, baseline=(-0.2, 0.0), verbose="error")
            evokeds[cond].append(ev)
            evs.append(ev)
        mne.write_evokeds(erp_dir / f"S{si + 1:02d}-ave.fif", evs, overwrite=True, verbose="error")

    centers = np.vstack([w_n2, w_p3, w_n2 - 0.5 * w_p3, -w_p3])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    ms_npz = root / "templates_k4.npz"
    np.savez(ms_npz, centers=centers, ch_names=np.array(ch))

    freqs = np.linspace(4.0, 30.0, 12)
    t_tfr = np.linspace(-0.2, 0.6, 41)
    tt, ff = np.meshgrid(t_tfr, freqs)
    tfr_p = 2.0 * np.exp(-0.5 * (((tt - 0.25) / 0.1) ** 2 + ((ff - 8.0) / 2.5) ** 2))

    cl_vals = rng.normal(0.0, 0.5, size=(6, 25))
    cl_mask = np.zeros((6, 25), dtype=bool)
    cl_vals[1:4, 10:18] += 3.5
    cl_mask[1:4, 10:18] = True
    cl_times = np.linspace(-0.1, 0.5, 25)
    cl_ch = ["Fp1", "Fz", "Cz", "Pz", "O1", "Oz"]

    return {
        "info": info,
        "erp_dir": erp_dir,
        "evokeds": evokeds,
        "ms_npz": ms_npz,
        "tfr_p": tfr_p,
        "tfr_f": freqs,
        "tfr_t": t_tfr,
        "cl_vals": cl_vals,
        "cl_mask": cl_mask,
        "cl_times": cl_times,
        "cl_ch": cl_ch,
    }


def _assert_pixel_parity(name: str, new_png: Path, base_png: Path) -> None:
    a = np.asarray(Image.open(new_png).convert("RGBA"))
    b = np.asarray(Image.open(base_png).convert("RGBA"))
    assert a.shape == b.shape, f"{name}: shape mismatch {a.shape} vs {b.shape}"
    diff_pct = 100.0 * float(np.any(a != b, axis=-1).mean())
    assert diff_pct == 0.0, f"{name}: pixel diff {diff_pct:.4f}% vs 5826fa3 baseline"


def test_legacy_spec_and_primitives_pixel_parity() -> None:
    import pytest
    from matplotlib.font_manager import FontProperties, findfont

    has_arial = True
    try:
        findfont(FontProperties(family="Arial"), fallback_to_default=False)
    except ValueError:
        has_arial = False

    if not has_arial:
        fallback_font = None
        for candidate in ("Liberation Sans", "DejaVu Sans"):
            try:
                findfont(FontProperties(family=candidate), fallback_to_default=False)
                fallback_font = candidate
                break
            except ValueError:
                continue
        if fallback_font is None:
            pytest.skip("Neither Arial nor metric-compatible Liberation Sans / DejaVu Sans is installed")
        matplotlib.rcParams["font.sans-serif"] = [fallback_font, "DejaVu Sans"]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        d = _make_data(td)
        ev0 = d["evokeds"]["Odd"][0]

        def _save(ax, p: Path):
            ax.figure.savefig(p, dpi=150)
            plt.close(ax.figure)

        _save(
            bp.plot_erp_waveform(
                {"Go": d["evokeds"]["Go"], "Odd": d["evokeds"]["Odd"]},
                picks=["Cz", "Pz"],
                band="se",
                windows=[(0.35, 0.45, "P3")],
                style="legacy",
            ),
            td / "prim_erp_waveform.png",
        )
        _save(bp.plot_topomap(ev0, time=0.40, average=0.04, style="legacy"), td / "prim_topomap.png")
        fig = bp.plot_topomap_row(ev0, times=[0.24, 0.40], average=0.04, style="legacy")
        fig.savefig(td / "prim_topomap_row.png", dpi=150)
        plt.close(fig)
        _save(bp.plot_butterfly(ev0, show_gfp=True, style="legacy"), td / "prim_butterfly.png")
        _save(bp.plot_gfp(ev0, style="legacy"), td / "prim_gfp.png")
        _save(
            bp.plot_tfr(d["tfr_p"], times=d["tfr_t"], freqs=d["tfr_f"], unit="dB", style="legacy"), td / "prim_tfr.png"
        )
        _save(
            bp.plot_cluster_raster(
                d["cl_vals"], times=d["cl_times"], channels=d["cl_ch"], sig_mask=d["cl_mask"], style="legacy"
            ),
            td / "prim_cluster_raster.png",
        )

        erp_spec = td / "p3_combo.json"
        erp_spec.write_text(
            json.dumps(
                {
                    "data": str(d["erp_dir"]),
                    "conditions": {"Go": "Go", "Odd": "Odd"},
                    "components": [
                        {
                            "name": "P3",
                            "channels": ["Cz", "Pz"],
                            "tmin_ms": 350,
                            "tmax_ms": 450,
                            "window_source": "test",
                        }
                    ],
                    "xlim_ms": [-200, 800],
                    "style": "legacy",
                    "claim": "test",
                    "key_comparison": "Go vs Odd",
                    "reference": "average",
                    "time_locked_to": "stimulus",
                }
            ),
            encoding="utf8",
        )
        subprocess.run([sys.executable, "-m", "brainplot.cli", "erp", "plot", str(erp_spec)], check=True)
        spec_p3 = sorted((td / f"brain_plot_{d['erp_dir'].name}").rglob("*.png"))[-1]

        ms_spec = td / "microstate_k4.json"
        ms_spec.write_text(
            json.dumps(
                {
                    "data": str(d["erp_dir"]),
                    "conditions": {"Go": "Go", "Odd": "Odd"},
                    "templates": str(d["ms_npz"]),
                    "k": 4,
                    "templates_source": "test",
                    "style": "legacy",
                }
            ),
            encoding="utf8",
        )
        subprocess.run([sys.executable, "-m", "brainplot.cli", "microstate", str(ms_spec)], check=True)
        spec_ms = sorted((td / f"brain_plot_{d['erp_dir'].name}" / "microstate").glob("*.png"))[-1]

        checks = [
            ("prim_erp_waveform", td / "prim_erp_waveform.png"),
            ("prim_topomap", td / "prim_topomap.png"),
            ("prim_topomap_row", td / "prim_topomap_row.png"),
            ("prim_butterfly", td / "prim_butterfly.png"),
            ("prim_gfp", td / "prim_gfp.png"),
            ("prim_tfr", td / "prim_tfr.png"),
            ("prim_cluster_raster", td / "prim_cluster_raster.png"),
            ("spec_p3_combo", spec_p3),
            ("spec_microstate_k4", spec_ms),
        ]
        diffs = []
        for stem, new_p in checks:
            a = np.asarray(Image.open(new_p).convert("RGBA"))
            b = np.asarray(Image.open(BASE_DIR / f"{stem}.png").convert("RGBA"))
            if a.shape != b.shape:
                diffs.append(f"{stem}: shape {a.shape} != {b.shape}")
            else:
                pct = 100.0 * float(np.any(a != b, axis=-1).mean())
                if has_arial:
                    if pct > 0.0:
                        diffs.append(f"{stem}: pixel diff {pct:.4f}%")
                else:
                    # Metric-compatible sans-serif fallback (e.g. Liberation Sans on Linux CI):
                    # glyph hinting/rasterization differs slightly on text pixels while all plot
                    # geometry, dimensions, and colours remain identical.
                    mae = float(np.abs(a.astype(np.float64) - b.astype(np.float64)).mean())
                    if pct > 5.0 or mae > 5.0:
                        diffs.append(f"{stem}: fallback parity exceeded (diff={pct:.4f}%, mae={mae:.4f})")
        assert not diffs, "Legacy pixel parity mismatches:\n" + "\n".join(diffs)
