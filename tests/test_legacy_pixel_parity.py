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

REPO = Path(__file__).resolve().parents[1]
BASE_DIR = Path(__file__).resolve().parent / "baseline_legacy"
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


def _chromatic_integrity_metrics(
    actual_rgba: np.ndarray,
    baseline_rgba: np.ndarray,
    *,
    chroma_thresh: int = 40,
    dist_thresh: float = 48.0,
) -> tuple[float, int, int, float, float]:
    """Compare chromatic color distribution and out-of-palette colors between two RGBA images.

    Returns ``(hist_l1, oo_actual, oo_baseline, max_dist_ab, max_dist_ba)`` where:
    - ``hist_l1`` is the normalized L1 distance of 4-bit quantized RGB histograms over chromatic pixels.
    - ``oo_actual`` / ``oo_baseline`` are counts of high-chroma pixels whose nearest quantized RGB color
      in the opposite image exceeds ``dist_thresh`` Euclidean RGB units.
    """
    a_rgb = actual_rgba[..., :3].astype(np.int32)
    b_rgb = baseline_rgba[..., :3].astype(np.int32)
    ca = a_rgb.max(axis=-1) - a_rgb.min(axis=-1)
    cb = b_rgb.max(axis=-1) - b_rgb.min(axis=-1)

    def _quant5_keys(rgb_flat: np.ndarray) -> np.ndarray:
        q = rgb_flat >> 3
        return (q[:, 0] << 10) | (q[:, 1] << 5) | q[:, 2]

    def _keys_to_rgb(keys: np.ndarray) -> np.ndarray:
        r = ((keys >> 10) & 31) * 8.0
        g = ((keys >> 5) & 31) * 8.0
        b = (keys & 31) * 8.0
        return np.stack([r, g, b], axis=-1).astype(np.float32)

    all_a_counts = np.bincount(_quant5_keys(a_rgb.reshape(-1, 3)), minlength=32768)
    all_b_counts = np.bincount(_quant5_keys(b_rgb.reshape(-1, 3)), minlength=32768)
    ua_all = _keys_to_rgb(np.flatnonzero(all_a_counts))
    ub_all = _keys_to_rgb(np.flatnonzero(all_b_counts))

    def _out_of_palette(pts_hi: np.ndarray, ref_all: np.ndarray) -> tuple[float, int]:
        if len(pts_hi) == 0:
            return 0.0, 0
        hi_counts = np.bincount(_quant5_keys(pts_hi), minlength=32768)
        hi_keys = np.flatnonzero(hi_counts)
        hi_rgb = _keys_to_rgb(hi_keys)
        counts = hi_counts[hi_keys]
        mins = np.empty(len(hi_rgb), dtype=np.float32)
        for i in range(0, len(hi_rgb), 256):
            chunk = hi_rgb[i : i + 256]
            dists = np.sqrt(((chunk[:, None, :] - ref_all[None, :, :]) ** 2).sum(axis=-1))
            mins[i : i + 256] = dists.min(axis=1)
        return float(mins.max()), int(counts[mins > dist_thresh].sum())

    max_dist_ab, oo_actual = _out_of_palette(a_rgb[ca >= chroma_thresh], ub_all)
    max_dist_ba, oo_baseline = _out_of_palette(b_rgb[cb >= chroma_thresh], ua_all)

    def _hist16(pts: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return np.zeros(4096, dtype=np.float64)
        q = pts >> 4
        idx = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
        return np.bincount(idx, minlength=4096).astype(np.float64)

    ha = _hist16(a_rgb[ca >= 30])
    hb = _hist16(b_rgb[cb >= 30])
    denom = max(1.0, 0.5 * float(ha.sum() + hb.sum()))
    hist_l1 = float(np.abs(ha - hb).sum()) / denom
    return hist_l1, oo_actual, oo_baseline, max_dist_ab, max_dist_ba


def _chromatic_spatial_metrics(
    actual_rgba: np.ndarray,
    baseline_rgba: np.ndarray,
    *,
    chroma_thresh: int = 40,
    color_dist_thresh: float = 48.0,
) -> tuple[float, float]:
    """Compare spatial chromatic correspondence between two RGBA images.

    Returns ``(chromatic_iou, inter_color_mismatch)`` where:
    - ``chromatic_iou`` is the IoU of high-chroma pixel masks ``(ca >= chroma_thresh)`` vs ``(cb >= chroma_thresh)``.
    - ``inter_color_mismatch`` is the fraction of overlapping high-chroma pixels whose RGB Euclidean distance
      exceeds ``color_dist_thresh`` (1.0 when chromatic pixels exist in one image with zero overlap).
    """
    a_rgb = actual_rgba[..., :3].astype(np.float32)
    b_rgb = baseline_rgba[..., :3].astype(np.float32)
    ca = a_rgb.max(axis=-1) - a_rgb.min(axis=-1)
    cb = b_rgb.max(axis=-1) - b_rgb.min(axis=-1)
    ma = ca >= chroma_thresh
    mb = cb >= chroma_thresh
    union = ma | mb
    union_count = int(union.sum())
    if union_count == 0:
        return 1.0, 0.0
    inter = ma & mb
    inter_count = int(inter.sum())
    chromatic_iou = float(inter_count) / float(union_count)
    if inter_count == 0:
        return 0.0, 1.0
    dist = np.sqrt(((a_rgb[inter] - b_rgb[inter]) ** 2).sum(axis=-1))
    inter_color_mismatch = float((dist > color_dist_thresh).mean())
    return chromatic_iou, inter_color_mismatch


def _evaluate_parity(stem: str, actual_rgba: np.ndarray, baseline_rgba: np.ndarray, *, has_arial: bool) -> str | None:
    """Return an error string if ``actual_rgba`` fails legacy parity against ``baseline_rgba``, else ``None``."""
    if actual_rgba.shape != baseline_rgba.shape:
        return f"{stem}: shape {actual_rgba.shape} != {baseline_rgba.shape}"
    pct = 100.0 * float(np.any(actual_rgba != baseline_rgba, axis=-1).mean())
    if has_arial:
        if pct > 0.0:
            return f"{stem}: pixel diff {pct:.4f}%"
        return None

    # Metric-compatible sans-serif fallback (e.g. Liberation Sans on Linux CI):
    # glyph hinting/rasterization differs slightly on text pixels while all plot
    # geometry, dimensions, and colours must remain intact.
    mae = float(np.abs(actual_rgba.astype(np.float64) - baseline_rgba.astype(np.float64)).mean())
    if pct > 5.0 or mae > 5.0:
        return f"{stem}: fallback parity exceeded (diff={pct:.4f}%, mae={mae:.4f})"

    hist_l1, oo_actual, oo_baseline, max_ab, max_ba = _chromatic_integrity_metrics(actual_rgba, baseline_rgba)
    chromatic_iou, inter_color_mismatch = _chromatic_spatial_metrics(actual_rgba, baseline_rgba)
    if oo_actual > 0 or oo_baseline > 0 or hist_l1 > 0.30 or chromatic_iou < 0.50 or inter_color_mismatch > 0.15:
        return (
            f"{stem}: chromatic integrity failed under fallback parity "
            f"(out_of_palette_actual={oo_actual} [max_d={max_ab:.1f}], "
            f"out_of_palette_baseline={oo_baseline} [max_d={max_ba:.1f}], "
            f"chromatic_hist_l1={hist_l1:.4f}, "
            f"chromatic_iou={chromatic_iou:.4f}, "
            f"chromatic_spatial_mismatch={inter_color_mismatch:.4f}, "
            f"diff={pct:.4f}%)"
        )
    return None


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
            err = _evaluate_parity(stem, a, b, has_arial=has_arial)
            if err is not None:
                diffs.append(err)
        assert not diffs, "Legacy pixel parity mismatches:\n" + "\n".join(diffs)


def test_linux_fallback_parity_rejects_magenta_waveform_corruption() -> None:
    """Mutating a waveform line to #FF00FF (or black/white) must fail Linux fallback parity even when diff < 5%."""
    base_rgba = np.asarray(Image.open(BASE_DIR / "prim_erp_waveform.png").convert("RGBA"))
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        d = _make_data(td)

        for bad_color in ("#FF00FF", "#000000", "#FFFFFF"):
            ax = bp.plot_erp_waveform(
                {"Go": d["evokeds"]["Go"], "Odd": d["evokeds"]["Odd"]},
                picks=["Cz", "Pz"],
                band="se",
                windows=[(0.35, 0.45, "P3")],
                style="legacy",
            )
            mutated = False
            for line in ax.lines:
                if line.get_transform() == ax.transData:
                    line.set_color(bad_color)
                    mutated = True
                    break
            assert mutated, "Expected at least one data waveform line to mutate"
            out_png = td / f"mutated_{bad_color.lstrip('#')}.png"
            ax.figure.savefig(out_png, dpi=150)
            plt.close(ax.figure)

            actual_rgba = np.asarray(Image.open(out_png).convert("RGBA"))
            pct = 100.0 * float(np.any(actual_rgba != base_rgba, axis=-1).mean())
            mae = float(np.abs(actual_rgba.astype(np.float64) - base_rgba.astype(np.float64)).mean())
            # Confirm the mutation stays below the legacy 5% flat threshold yet is caught by chromatic integrity
            assert pct < 5.0 and mae < 5.0, (
                f"Unexpectedly large raw diff for {bad_color}: pct={pct:.2f}%, mae={mae:.2f}"
            )
            err = _evaluate_parity("prim_erp_waveform", actual_rgba, base_rgba, has_arial=False)
            assert err is not None and "chromatic integrity failed" in err, (
                f"Linux fallback parity failed to reject {bad_color} waveform corruption: {err}"
            )


def test_linux_fallback_parity_rejects_condition_swap() -> None:
    """Swapping Go and Odd condition curves must deterministically fail under Linux fallback parity."""
    base_rgba = np.asarray(Image.open(BASE_DIR / "prim_erp_waveform.png").convert("RGBA"))
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        d = _make_data(td)
        ax = bp.plot_erp_waveform(
            {"Go": d["evokeds"]["Odd"], "Odd": d["evokeds"]["Go"]},
            picks=["Cz", "Pz"],
            band="se",
            windows=[(0.35, 0.45, "P3")],
            style="legacy",
        )
        swapped_png = td / "prim_erp_waveform_swapped.png"
        ax.figure.savefig(swapped_png, dpi=150)
        plt.close(ax.figure)

        swapped_rgba = np.asarray(Image.open(swapped_png).convert("RGBA"))
        err = _evaluate_parity("prim_erp_waveform", swapped_rgba, base_rgba, has_arial=False)
        assert err is not None and "chromatic integrity failed" in err, (
            f"Linux fallback parity failed to reject Go/Odd condition swap: {err}"
        )
