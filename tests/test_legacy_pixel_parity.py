"""Pixel-parity regression tests comparing v5.0 style='legacy' primitives against baseline_legacy PNGs.

When Arial is installed (``has_arial=True``), enforces strict 0.0% pixel parity.
On Linux without Arial (``has_arial=False``), pairs the whole-image tolerance with:
1. Chromatic palette & spatial integrity (catching color swaps, magenta/black/white corruption).
2. Interior data-region non-background ink & dark-ink spatial checks (IoU, vertical centroid
   shift, ink coverage ratio — catching achromatic y-axis inversions, cleared curves, and
   missing dark overlays such as butterfly GFP).
3. Two-layer legend label-to-color binding verification (semantic Matplotlib legend-vs-line
   color binding + local legend-region pixel check — catching swapped condition labels).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.colors import to_rgb
from matplotlib.font_manager import FontProperties, findfont
import mne
import numpy as np
from PIL import Image
import pytest

import brainplot as bp

BASE_DIR = Path(__file__).resolve().parent / "baseline_legacy"


def _make_data() -> dict:
    rng = np.random.default_rng(12345)
    montage = mne.channels.make_standard_montage("biosemi64")
    ch = montage.ch_names[:64]
    info = mne.create_info(ch, sfreq=250.0, ch_types="eeg")
    info.set_montage(montage)
    times = np.arange(-0.2, 0.8 + 1e-9, 1.0 / 250.0)
    pos = np.array([info["chs"][i]["loc"][:3] for i in range(64)])
    w_p3 = np.exp(-np.sum((pos - pos[ch.index("Pz")]) ** 2, axis=1) / 0.005)
    w_n2 = np.exp(-np.sum((pos - pos[ch.index("Fz")]) ** 2, axis=1) / 0.004)

    evokeds = {"Go": [], "Odd": []}
    for _ in range(4):
        for ci, cond in enumerate(["Go", "Odd"]):
            sig = (
                np.outer(w_n2, (-3.5 - 1.2 * ci) * 1e-6 * np.exp(-0.5 * ((times - 0.24) / 0.03) ** 2))
                + np.outer(w_p3, (5.5 + 2.0 * ci) * 1e-6 * np.exp(-0.5 * ((times - 0.40) / 0.05) ** 2))
                + rng.normal(0.0, 0.4e-6, size=(64, len(times)))
            )
            ev = mne.EvokedArray(sig, info, tmin=-0.2, comment=cond, nave=30, baseline=(-0.2, 0.0), verbose="error")
            evokeds[cond].append(ev)

    freqs = np.linspace(4.0, 30.0, 12)
    t_tfr = np.linspace(-0.2, 0.6, 41)
    tt, ff = np.meshgrid(t_tfr, freqs)
    tfr_p = 2.0 * np.exp(-0.5 * (((tt - 0.25) / 0.1) ** 2 + ((ff - 8.0) / 2.5) ** 2))

    return {
        "info": info,
        "evokeds": evokeds,
        "tfr_p": tfr_p,
        "tfr_f": freqs,
        "tfr_t": t_tfr,
    }


def _configure_fallback_font() -> tuple[bool, str | None]:
    """Detect Arial or configure a metric-compatible Linux fallback font."""
    try:
        findfont(FontProperties(family="Arial"), fallback_to_default=False)
        return True, "Arial"
    except ValueError:
        pass

    for candidate in ("Liberation Sans", "DejaVu Sans"):
        try:
            findfont(FontProperties(family=candidate), fallback_to_default=False)
            matplotlib.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            return False, candidate
        except ValueError:
            continue
    return False, None


def _scaled_artist_bbox(
    fig: matplotlib.figure.Figure,
    artist: matplotlib.artist.Artist,
    *,
    dpi: int = 150,
    inset: int = 0,
) -> tuple[int, int, int, int]:
    """Return ``(y0, y1, x0, x1)`` pixel coordinates for *artist* in an image saved at *dpi*."""
    fig.canvas.draw()
    scale = dpi / float(fig.dpi)
    fig_h = int(round(fig.get_figheight() * dpi))
    fig_w = int(round(fig.get_figwidth() * dpi))
    bb = artist.get_window_extent(fig.canvas.get_renderer())
    x0 = max(0, int(round(bb.x0 * scale)) + inset)
    x1 = min(fig_w, int(round(bb.x1 * scale)) - inset)
    y0 = max(0, fig_h - int(round(bb.y1 * scale)) + inset)
    y1 = min(fig_h, fig_h - int(round(bb.y0 * scale)) - inset)
    return (y0, y1, x0, x1)


def _chromatic_integrity_metrics(
    actual_rgba: np.ndarray,
    baseline_rgba: np.ndarray,
    *,
    chroma_thresh: int = 40,
    dist_thresh: float = 48.0,
) -> tuple[float, int, int, float, float]:
    """Compare chromatic color distribution and out-of-palette colors between two RGBA images."""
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

    a_chr = a_rgb[ca >= chroma_thresh]
    b_chr = b_rgb[cb >= chroma_thresh]
    if len(a_chr) == 0 and len(b_chr) == 0:
        return 0.0, 0, 0, 0.0, 0.0
    if len(a_chr) == 0 or len(b_chr) == 0:
        return 2.0, int(len(a_chr)), int(len(b_chr)), 442.0, 442.0

    qa = a_chr >> 4
    qb = b_chr >> 4
    ka = (qa[:, 0] << 8) | (qa[:, 1] << 4) | qa[:, 2]
    kb = (qb[:, 0] << 8) | (qb[:, 1] << 4) | qb[:, 2]
    ha = np.bincount(ka, minlength=4096).astype(np.float64)
    hb = np.bincount(kb, minlength=4096).astype(np.float64)
    hist_l1 = float(np.abs(ha / ha.sum() - hb / hb.sum()).sum())

    ua, cnt_a = np.unique(_quant5_keys(a_chr), return_counts=True)
    ub, cnt_b = np.unique(_quant5_keys(b_chr), return_counts=True)
    pa = _keys_to_rgb(ua)
    pb = _keys_to_rgb(ub)
    dmat = np.sqrt(np.sum((pa[:, None, :] - pb[None, :, :]) ** 2, axis=-1))
    min_ab = dmat.min(axis=1)
    min_ba = dmat.min(axis=0)
    oo_actual = int(cnt_a[min_ab > dist_thresh].sum())
    oo_baseline = int(cnt_b[min_ba > dist_thresh].sum())
    return hist_l1, oo_actual, oo_baseline, float(min_ab.max()), float(min_ba.max())


def _chromatic_spatial_metrics(
    actual_rgba: np.ndarray,
    baseline_rgba: np.ndarray,
    *,
    chroma_thresh: int = 40,
    color_dist_thresh: float = 48.0,
) -> tuple[float, float]:
    """Compare spatial overlap (IoU) and per-pixel color agreement over chromatic pixels."""
    a_rgb = actual_rgba[..., :3].astype(np.int32)
    b_rgb = baseline_rgba[..., :3].astype(np.int32)
    a_mask = (a_rgb.max(axis=-1) - a_rgb.min(axis=-1)) >= chroma_thresh
    b_mask = (b_rgb.max(axis=-1) - b_rgb.min(axis=-1)) >= chroma_thresh

    union = a_mask | b_mask
    union_count = int(np.count_nonzero(union))
    if union_count == 0:
        return 1.0, 0.0

    inter = a_mask & b_mask
    inter_count = int(np.count_nonzero(inter))
    iou = inter_count / union_count
    if inter_count == 0:
        return 0.0, 1.0

    diff = a_rgb[inter].astype(np.float32) - b_rgb[inter].astype(np.float32)
    dist = np.sqrt(np.sum(diff * diff, axis=-1))
    miscolor_rate = float(np.mean(dist > color_dist_thresh))
    return float(iou), miscolor_rate


def _default_data_bbox(shape: tuple[int, ...]) -> tuple[int, int, int, int]:
    """Fallback interior plot crop excluding outer tick labels and axis titles."""
    h, w = shape[:2]
    return (int(0.15 * h), int(0.82 * h), int(0.15 * w), int(0.94 * w))


def _ink_spatial_metrics(
    actual_rgba: np.ndarray,
    baseline_rgba: np.ndarray,
    *,
    bbox: tuple[int, int, int, int] | None = None,
    luma_thresh: float = 100.0,
) -> tuple[float, float, float, int, int]:
    """Measure non-background ink overlap, vertical centroid shift, and coverage change inside *bbox*.

    Returns ``(iou, cy_shift, cov_rel, actual_count, baseline_count)``.
    """
    y0, y1, x0, x1 = bbox if bbox is not None else _default_data_bbox(actual_rgba.shape)
    ar = actual_rgba[y0:y1, x0:x1, :3].astype(np.float64)
    br = baseline_rgba[y0:y1, x0:x1, :3].astype(np.float64)

    al = 0.299 * ar[..., 0] + 0.587 * ar[..., 1] + 0.114 * ar[..., 2]
    bl = 0.299 * br[..., 0] + 0.587 * br[..., 1] + 0.114 * br[..., 2]
    am = al <= luma_thresh
    bm = bl <= luma_thresh

    ac = int(np.count_nonzero(am))
    bc = int(np.count_nonzero(bm))
    union = int(np.count_nonzero(am | bm))
    if union == 0:
        return 1.0, 0.0, 0.0, 0, 0

    inter = int(np.count_nonzero(am & bm))
    iou = inter / union
    cov_rel = abs(ac - bc) / max(bc, 1)

    h_box = max(y1 - y0, 1)
    ys = np.arange(y1 - y0, dtype=np.float64)[:, None]
    ay = float((ys * am).sum() / ac) if ac > 0 else float(h_box / 2.0)
    by = float((ys * bm).sum() / bc) if bc > 0 else float(h_box / 2.0)
    cy_shift = abs(ay - by) / h_box
    return float(iou), float(cy_shift), float(cov_rel), ac, bc


def _verify_legend_color_binding(ax: matplotlib.axes.Axes) -> str | None:
    """Verify every legend text label matches the plotted data line with that label and color."""
    leg = ax.get_legend()
    if leg is None:
        return None

    line_colors: dict[str, tuple[float, float, float]] = {}
    for line in ax.lines:
        lbl = line.get_label()
        if not lbl or lbl.startswith("_"):
            continue
        line_colors[lbl] = to_rgb(line.get_color())

    if not line_colors:
        return None

    handles = getattr(leg, "legend_handles", None)
    if handles is None:
        handles = getattr(leg, "legendHandles", [])
    texts = leg.get_texts()

    if len(handles) != len(texts):
        return f"legend handle/text count mismatch ({len(handles)} handles vs {len(texts)} texts)"

    for handle, text_obj in zip(handles, texts):
        lbl = text_obj.get_text()
        if lbl not in line_colors:
            return f"legend label {lbl!r} does not match any plotted data line ({sorted(line_colors)})"
        if hasattr(handle, "get_color"):
            h_rgb = to_rgb(handle.get_color())
        elif hasattr(handle, "get_facecolor"):
            fc = handle.get_facecolor()
            h_rgb = to_rgb(fc[0] if np.ndim(fc) == 2 and len(fc) else fc)
        else:
            continue
        expected_rgb = line_colors[lbl]
        if not np.allclose(h_rgb, expected_rgb, atol=0.05):
            return (
                f"legend label-to-color binding mismatch for {lbl!r}: "
                f"legend handle rgb={tuple(round(c, 3) for c in h_rgb)} != "
                f"line rgb={tuple(round(c, 3) for c in expected_rgb)}"
            )
    return None


def _evaluate_parity(
    name: str,
    actual_rgba: np.ndarray,
    baseline_rgba: np.ndarray,
    *,
    has_arial: bool,
    data_bbox: tuple[int, int, int, int] | None = None,
    legend_bbox: tuple[int, int, int, int] | None = None,
) -> str | None:
    """Return an error string if *actual_rgba* fails parity against *baseline_rgba*, else ``None``."""
    if actual_rgba.shape != baseline_rgba.shape:
        return f"{name}: shape {actual_rgba.shape} != {baseline_rgba.shape}"

    pct = 100.0 * float(np.any(actual_rgba != baseline_rgba, axis=-1).mean())
    if has_arial:
        return None if pct == 0.0 else f"{name}: diff={pct:.4f}%"

    mae = float(np.abs(actual_rgba.astype(np.float64) - baseline_rgba.astype(np.float64)).mean())
    if pct > 5.0 or mae > 5.0:
        return f"{name}: diff={pct:.4f}% mae={mae:.2f}"

    hist_l1, oo_a, oo_b, max_ab, max_ba = _chromatic_integrity_metrics(actual_rgba, baseline_rgba)
    if hist_l1 > 0.25 or oo_a > 0 or oo_b > 0:
        return (
            f"{name}: chromatic integrity failed "
            f"(hist_l1={hist_l1:.3f}, oo_actual={oo_a}, oo_baseline={oo_b}, "
            f"max_dist_ab={max_ab:.1f}, max_dist_ba={max_ba:.1f}, diff={pct:.4f}%)"
        )

    spatial_iou, miscolor_rate = _chromatic_spatial_metrics(actual_rgba, baseline_rgba)
    if spatial_iou < 0.70 or miscolor_rate > 0.15:
        return (
            f"{name}: chromatic integrity failed "
            f"(spatial_iou={spatial_iou:.3f}, miscolor_rate={miscolor_rate:.3f}, "
            f"diff={pct:.4f}%)"
        )

    # Interior data-region non-background ink spatial comparison (catches achromatic inversions,
    # baseline shifts, and cleared curves even when chromatic pixels are absent or unchanged).
    ink_iou, cy_shift, cov_rel, ac, bc = _ink_spatial_metrics(
        actual_rgba, baseline_rgba, bbox=data_bbox, luma_thresh=100.0
    )
    if bc >= 50 and (ink_iou < 0.80 or cy_shift > 0.03 or cov_rel > 0.10):
        return (
            f"{name}: achromatic ink spatial parity failed "
            f"(iou={ink_iou:.3f}, cy_shift={cy_shift:.4f}, cov_rel={cov_rel:.3f}, "
            f"actual_px={ac}, baseline_px={bc}, diff={pct:.4f}%)"
        )

    # Dark-ink spatial comparison inside data region (catches removed black/dark reference overlays
    # such as the GFP curve drawn atop lighter gray butterfly traces).
    dark_iou, dark_cy, dark_cov, dark_ac, dark_bc = _ink_spatial_metrics(
        actual_rgba, baseline_rgba, bbox=data_bbox, luma_thresh=40.0
    )
    if dark_bc >= 200 and (dark_iou < 0.72 or dark_cy > 0.03 or dark_cov > 0.08):
        return (
            f"{name}: dark-ink overlay spatial parity failed "
            f"(dark_iou={dark_iou:.3f}, dark_cy_shift={dark_cy:.4f}, dark_cov_rel={dark_cov:.3f}, "
            f"actual_px={dark_ac}, baseline_px={dark_bc}, diff={pct:.4f}%)"
        )

    # Local legend-region pixel check (catches legend label swaps/shifts even from raster pixels alone).
    if legend_bbox is not None:
        leg_iou, leg_cy, leg_cov, leg_ac, leg_bc = _ink_spatial_metrics(
            actual_rgba, baseline_rgba, bbox=legend_bbox, luma_thresh=220.0
        )
        if leg_bc >= 30 and (leg_cy > 0.03 or leg_iou < 0.42 or leg_cov > 0.25):
            return (
                f"{name}: legend region parity failed "
                f"(leg_iou={leg_iou:.3f}, leg_cy_shift={leg_cy:.4f}, leg_cov_rel={leg_cov:.3f}, "
                f"actual_px={leg_ac}, baseline_px={leg_bc}, diff={pct:.4f}%)"
            )

    return None


def test_legacy_primitives_pixel_parity() -> None:
    """All 6 v5.0 style='legacy' primitives must pass pixel & ink parity against baseline_legacy PNGs."""
    has_arial, font_name = _configure_fallback_font()
    if font_name is None:
        pytest.skip("Neither Arial nor metric-compatible Liberation Sans / DejaVu Sans is installed")

    d = _make_data()
    ev0 = d["evokeds"]["Odd"][0]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        cases = [
            (
                "prim_erp_waveform",
                bp.erp.plot(
                    {"Go": d["evokeds"]["Go"], "Odd": d["evokeds"]["Odd"]},
                    picks=["Cz", "Pz"],
                    band="se",
                    windows=[(0.35, 0.45, "P3")],
                    style="legacy",
                ),
            ),
            ("prim_topomap", bp.topo.plot(ev0, time=0.40, average=0.04, style="legacy")),
            ("prim_topomap_row", bp.topo.plot(ev0, times=[0.24, 0.40], average=0.04, style="legacy")),
            ("prim_butterfly", bp.microstate.plot(ev0, kind="butterfly", show_gfp=True, style="legacy")),
            ("prim_gfp", bp.microstate.plot(ev0, kind="gfp", style="legacy")),
            ("prim_tfr", bp.tfr.plot(d["tfr_p"], times=d["tfr_t"], freqs=d["tfr_f"], unit="dB", style="legacy")),
        ]

        diffs: list[str] = []
        for stem, disp in cases:
            out_p = td / f"{stem}.png"
            data_bbox = None
            legend_bbox = None
            if disp.ax is not None:
                leg_err = _verify_legend_color_binding(disp.ax)
                if leg_err is not None:
                    diffs.append(f"{stem}: {leg_err}")
                if stem not in ("prim_topomap", "prim_topomap_row"):
                    data_bbox = _scaled_artist_bbox(disp.fig, disp.ax, dpi=150, inset=4)
                if disp.ax.get_legend() is not None:
                    legend_bbox = _scaled_artist_bbox(disp.fig, disp.ax.get_legend(), dpi=150, inset=-2)
            disp.fig.savefig(out_p, dpi=150)
            disp.close()

            actual = np.asarray(Image.open(out_p).convert("RGBA"))
            baseline = np.asarray(Image.open(BASE_DIR / f"{stem}.png").convert("RGBA"))
            err = _evaluate_parity(
                stem,
                actual,
                baseline,
                has_arial=has_arial,
                data_bbox=data_bbox,
                legend_bbox=legend_bbox,
            )
            if err is not None:
                diffs.append(err)

        assert not diffs, "Legacy pixel parity mismatches:\n" + "\n".join(diffs)


def test_linux_fallback_parity_rejects_magenta_waveform_corruption() -> None:
    """Mutating a waveform line to #FF00FF, #000000, or #FFFFFF must fail Linux fallback parity even when diff < 5%."""
    _configure_fallback_font()
    base_rgba = np.asarray(Image.open(BASE_DIR / "prim_erp_waveform.png").convert("RGBA"))
    d = _make_data()

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        for bad_color in ("#FF00FF", "#000000", "#FFFFFF"):
            disp = bp.erp.plot(
                {"Go": d["evokeds"]["Go"], "Odd": d["evokeds"]["Odd"]},
                picks=["Cz", "Pz"],
                band="se",
                windows=[(0.35, 0.45, "P3")],
                style="legacy",
            )
            mutated = False
            for line in disp.ax.lines:
                if line.get_transform() == disp.ax.transData:
                    line.set_color(bad_color)
                    mutated = True
                    break
            assert mutated, "Expected at least one data waveform line to mutate"
            out_png = td / f"mutated_{bad_color.lstrip('#')}.png"
            disp.fig.savefig(out_png, dpi=150)
            disp.close()

            actual_rgba = np.asarray(Image.open(out_png).convert("RGBA"))
            pct = 100.0 * float(np.any(actual_rgba != base_rgba, axis=-1).mean())
            mae = float(np.abs(actual_rgba.astype(np.float64) - base_rgba.astype(np.float64)).mean())
            assert pct < 5.0 and mae < 5.0, (
                f"Unexpectedly large raw diff for {bad_color}: pct={pct:.2f}%, mae={mae:.2f}"
            )
            err = _evaluate_parity("prim_erp_waveform", actual_rgba, base_rgba, has_arial=False)
            assert err is not None and "chromatic integrity failed" in err, (
                f"Linux fallback parity failed to reject {bad_color} waveform corruption: {err}"
            )


def test_linux_fallback_parity_rejects_condition_swap() -> None:
    """Swapping Go and Odd condition curves must deterministically fail under Linux fallback parity."""
    _configure_fallback_font()
    base_rgba = np.asarray(Image.open(BASE_DIR / "prim_erp_waveform.png").convert("RGBA"))
    d = _make_data()

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        disp = bp.erp.plot(
            {"Go": d["evokeds"]["Odd"], "Odd": d["evokeds"]["Go"]},
            picks=["Cz", "Pz"],
            band="se",
            windows=[(0.35, 0.45, "P3")],
            style="legacy",
        )
        swapped_png = td / "prim_erp_waveform_swapped.png"
        disp.fig.savefig(swapped_png, dpi=150)
        disp.close()

        swapped_rgba = np.asarray(Image.open(swapped_png).convert("RGBA"))
        err = _evaluate_parity("prim_erp_waveform", swapped_rgba, base_rgba, has_arial=False)
        assert err is not None and "chromatic integrity failed" in err, (
            f"Linux fallback parity failed to reject Go/Odd condition swap: {err}"
        )


def test_linux_fallback_parity_rejects_gfp_yaxis_inversion() -> None:
    """Inverting y-axis on achromatic prim_gfp must fail Linux fallback parity even when raw diff < 5%."""
    _configure_fallback_font()
    base_rgba = np.asarray(Image.open(BASE_DIR / "prim_gfp.png").convert("RGBA"))
    ev0 = _make_data()["evokeds"]["Odd"][0]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        disp = bp.microstate.plot(ev0, kind="gfp", style="legacy")
        disp.ax.invert_yaxis()
        data_bbox = _scaled_artist_bbox(disp.fig, disp.ax, dpi=150, inset=4)
        out_png = td / "prim_gfp_inverted.png"
        disp.fig.savefig(out_png, dpi=150)
        disp.close()

        actual_rgba = np.asarray(Image.open(out_png).convert("RGBA"))
        pct = 100.0 * float(np.any(actual_rgba != base_rgba, axis=-1).mean())
        assert pct < 5.0, f"Expected raw diff < 5% for y-axis inversion, got {pct:.3f}%"

        err_auto = _evaluate_parity("prim_gfp", actual_rgba, base_rgba, has_arial=False)
        err_bbox = _evaluate_parity("prim_gfp", actual_rgba, base_rgba, has_arial=False, data_bbox=data_bbox)
        assert err_auto is not None and "achromatic ink spatial parity failed" in err_auto, err_auto
        assert err_bbox is not None and "achromatic ink spatial parity failed" in err_bbox, err_bbox


def test_linux_fallback_parity_rejects_gfp_zeroed_curve() -> None:
    """Zeroing the GFP curve data must fail Linux fallback parity even when raw diff < 5%."""
    _configure_fallback_font()
    base_rgba = np.asarray(Image.open(BASE_DIR / "prim_gfp.png").convert("RGBA"))
    ev0 = _make_data()["evokeds"]["Odd"][0]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        disp = bp.microstate.plot(ev0, kind="gfp", style="legacy")
        mutated = False
        for line in disp.ax.lines:
            if line.get_transform() == disp.ax.transData:
                line.set_ydata(np.zeros_like(line.get_ydata()))
                mutated = True
        assert mutated, "Expected at least one GFP curve line to zero"
        data_bbox = _scaled_artist_bbox(disp.fig, disp.ax, dpi=150, inset=4)
        out_png = td / "prim_gfp_zeroed.png"
        disp.fig.savefig(out_png, dpi=150)
        disp.close()

        actual_rgba = np.asarray(Image.open(out_png).convert("RGBA"))
        pct = 100.0 * float(np.any(actual_rgba != base_rgba, axis=-1).mean())
        assert pct < 5.0, f"Expected raw diff < 5% for zeroed GFP curve, got {pct:.3f}%"

        err_auto = _evaluate_parity("prim_gfp", actual_rgba, base_rgba, has_arial=False)
        err_bbox = _evaluate_parity("prim_gfp", actual_rgba, base_rgba, has_arial=False, data_bbox=data_bbox)
        assert err_auto is not None and "achromatic ink spatial parity failed" in err_auto, err_auto
        assert err_bbox is not None and "achromatic ink spatial parity failed" in err_bbox, err_bbox


def test_linux_fallback_parity_rejects_butterfly_missing_gfp_overlay() -> None:
    """Removing the black GFP overlay from prim_butterfly must fail Linux fallback parity even when raw diff < 5%."""
    _configure_fallback_font()
    base_rgba = np.asarray(Image.open(BASE_DIR / "prim_butterfly.png").convert("RGBA"))
    ev0 = _make_data()["evokeds"]["Odd"][0]

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        disp = bp.microstate.plot(ev0, kind="butterfly", show_gfp=False, style="legacy")
        data_bbox = _scaled_artist_bbox(disp.fig, disp.ax, dpi=150, inset=4)
        out_png = td / "prim_butterfly_no_gfp.png"
        disp.fig.savefig(out_png, dpi=150)
        disp.close()

        actual_rgba = np.asarray(Image.open(out_png).convert("RGBA"))
        pct = 100.0 * float(np.any(actual_rgba != base_rgba, axis=-1).mean())
        assert pct < 5.0, f"Expected raw diff < 5% for butterfly without GFP overlay, got {pct:.3f}%"

        err_auto = _evaluate_parity("prim_butterfly", actual_rgba, base_rgba, has_arial=False)
        err_bbox = _evaluate_parity("prim_butterfly", actual_rgba, base_rgba, has_arial=False, data_bbox=data_bbox)
        assert err_auto is not None and "dark-ink overlay spatial parity failed" in err_auto, err_auto
        assert err_bbox is not None and "dark-ink overlay spatial parity failed" in err_bbox, err_bbox


def test_linux_fallback_parity_rejects_erp_legend_label_swap() -> None:
    """Swapping 'Go' and 'Odd' legend labels must fail both semantic legend binding and local legend parity."""
    _configure_fallback_font()
    base_rgba = np.asarray(Image.open(BASE_DIR / "prim_erp_waveform.png").convert("RGBA"))
    d = _make_data()

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        disp = bp.erp.plot(
            {"Go": d["evokeds"]["Go"], "Odd": d["evokeds"]["Odd"]},
            picks=["Cz", "Pz"],
            band="se",
            windows=[(0.35, 0.45, "P3")],
            style="legacy",
        )
        leg = disp.ax.get_legend()
        assert leg is not None
        original_labels = [t.get_text() for t in leg.get_texts()]
        assert original_labels == ["Go", "Odd"], original_labels
        for text_obj, swapped in zip(leg.get_texts(), reversed(original_labels)):
            text_obj.set_text(swapped)

        # Layer 1: semantic Matplotlib legend label-to-color binding check
        binding_err = _verify_legend_color_binding(disp.ax)
        assert binding_err is not None and "legend label-to-color binding mismatch" in binding_err, binding_err

        # Layer 2: image-level local legend-region parity check (even when raw diff < 5%)
        data_bbox = _scaled_artist_bbox(disp.fig, disp.ax, dpi=150, inset=4)
        legend_bbox = _scaled_artist_bbox(disp.fig, leg, dpi=150, inset=-2)
        out_png = td / "prim_erp_waveform_legend_swapped.png"
        disp.fig.savefig(out_png, dpi=150)
        disp.close()

        actual_rgba = np.asarray(Image.open(out_png).convert("RGBA"))
        pct = 100.0 * float(np.any(actual_rgba != base_rgba, axis=-1).mean())
        assert pct < 5.0, f"Expected raw diff < 5% for swapped legend labels, got {pct:.3f}%"

        err = _evaluate_parity(
            "prim_erp_waveform",
            actual_rgba,
            base_rgba,
            has_arial=False,
            data_bbox=data_bbox,
            legend_bbox=legend_bbox,
        )
        assert err is not None and "legend region parity failed" in err, err
