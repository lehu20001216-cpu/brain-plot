"""Orthogonal uncertainty visualization encodings for sensor topographies.

Supports six encodings over subject-level window topomap matrices (n_subj, n_ch):
  - adjacent:           mean voltage and uncertainty scalps side by side
  - bivariate_corners:  2D four-corner perceptual OKLab LUT + empirical support mask
  - bivariate_range:    2D VSUP desaturating OKLab LUT + empirical support mask
  - marker_size:        voltage scalp with uncertainty-scaled electrode rings (Rule L11 exception)
  - bounds:             Mean / Mean - k*SE / Mean + k*SE triplet with sensor-first arithmetic
  - hops:               spatially-correlated whole-map nonparametric bootstrap (GIF/MP4 + static grid)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib
import matplotlib.animation as animation
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import numpy as np
from scipy import stats as scipy_stats

from brainplot._color import CVD, cielab_from_linear as _cielab_from_linear, srgb_to_linear as _srgb_to_linear
from brainplot._house import ERP_CMAP, TOPO
from brainplot._render.topomap import draw_topomap
from brainplot._slide_helpers import TopomapGridInterpolator, shared_vmax, topomap_grid


MM = 1.0 / 25.4
UNCERTAINTY_ENCODINGS = (
    "adjacent",
    "bivariate_corners",
    "bivariate_range",
    "marker_size",
    "bounds",
    "hops",
)
UNCERTAINTY_METRICS = ("sem", "ci95", "sd")
UNCERTAINTY_KEYS = {
    "encoding",
    "metric",
    "bins",
    "max_marker_pt",
    "n_boot",
    "n_thumb",
    "fps",
    "seed",
    "formats",
    "k",
}


def _resolve_vlim_uv(spec: dict) -> float | None:
    if "vlim_uv" not in spec:
        return None
    raw = spec["vlim_uv"]
    if _is_num(raw):
        return float(raw)
    return float(raw[1])


def _is_int(val) -> bool:
    return isinstance(val, (int, np.integer)) and not isinstance(val, (bool, np.bool_))


def _is_num(val) -> bool:
    return (
        isinstance(val, (int, float, np.integer, np.floating))
        and not isinstance(val, (bool, np.bool_))
        and bool(np.isfinite(val))
    )


def validate_uncertainty_spec(spec: dict, die_fn) -> dict | None:
    """Fail-closed whitelist validation for spec['uncertainty']."""
    if "uncertainty" not in spec:
        return None
    raw = spec["uncertainty"]
    if not isinstance(raw, dict):
        die_fn("uncertainty must be a JSON object")
    if spec.get("kind", "combo") != "topo":
        die_fn(
            "uncertainty is currently supported only for kind 'topo' "
            "(combo and map_placement 'inset' are not supported)"
        )
    if spec.get("map_placement", "side") != "side":
        die_fn("uncertainty cannot be combined with map_placement 'inset'")
    extra = set(raw) - UNCERTAINTY_KEYS
    if extra:
        die_fn(f"unsupported uncertainty keys {sorted(extra)}")
    enc = raw.get("encoding")
    if not isinstance(enc, str) or enc not in UNCERTAINTY_ENCODINGS:
        die_fn(f"uncertainty.encoding must be one of {list(UNCERTAINTY_ENCODINGS)}")
    if enc == "hops" and "metric" in raw:
        die_fn("HOPs displays subject-resampled mean maps; omit metric or use adjacent or bounds")
    metric = raw.get("metric", "sem")
    if not isinstance(metric, str) or metric not in UNCERTAINTY_METRICS:
        die_fn(f"uncertainty.metric must be one of {list(UNCERTAINTY_METRICS)}")

    norm = {"encoding": enc} if enc == "hops" else {"encoding": enc, "metric": metric}

    if "k" in raw:
        if enc != "bounds" or metric != "sem":
            die_fn(
                "uncertainty.k is only supported with encoding 'bounds' and metric 'sem' (do not mix SE and CI95/SD)"
            )
        k = raw["k"]
        if not _is_num(k) or float(k) <= 0:
            die_fn("uncertainty.k must be a finite positive number")
        norm["k"] = float(k)
    elif enc == "bounds":
        norm["k"] = 1.0

    if "bins" in raw:
        if enc not in ("bivariate_corners", "bivariate_range"):
            die_fn("uncertainty.bins is only supported for bivariate_corners and bivariate_range")
        bins = raw["bins"]
        if not _is_int(bins) or not (2 <= int(bins) <= 9):
            die_fn("uncertainty.bins must be an integer between 2 and 9")
        norm["bins"] = int(bins)
    elif enc in ("bivariate_corners", "bivariate_range"):
        norm["bins"] = 5

    if "max_marker_pt" in raw:
        if enc != "marker_size":
            die_fn("uncertainty.max_marker_pt is only supported for marker_size")
        m_pt = raw["max_marker_pt"]
        if not _is_num(m_pt) or float(m_pt) <= 0 or float(m_pt) > 24.0:
            die_fn("uncertainty.max_marker_pt must be a finite number in (0, 24]")
        norm["max_marker_pt"] = float(m_pt)
    elif enc == "marker_size":
        norm["max_marker_pt"] = 8.5

    if enc == "hops":
        n_boot = raw.get("n_boot", 20)
        if not _is_int(n_boot) or not (2 <= int(n_boot) <= 200):
            die_fn("uncertainty.n_boot must be an integer between 2 and 200")
        n_thumb = raw.get("n_thumb", min(6, int(n_boot)))
        if not _is_int(n_thumb) or not (2 <= int(n_thumb) <= 12) or int(n_thumb) > int(n_boot):
            die_fn("uncertainty.n_thumb must be an integer in [2, min(12, n_boot)]")
        fps = raw.get("fps", 4.0)
        if not _is_num(fps) or not (0.5 <= float(fps) <= 30.0):
            die_fn("uncertainty.fps must be a finite number in [0.5, 30]")
        seed = raw.get("seed", 0)
        if not _is_int(seed) or int(seed) < 0:
            die_fn("uncertainty.seed must be a non-negative integer")
        fmts = raw.get("formats", ["gif", "mp4"])
        if (
            not isinstance(fmts, list)
            or not fmts
            or any(f not in ("gif", "mp4") for f in fmts)
            or len(set(fmts)) != len(fmts)
        ):
            die_fn("uncertainty.formats must be a non-empty unique list from ['gif', 'mp4']")
        norm.update(
            n_boot=int(n_boot),
            n_thumb=int(n_thumb),
            fps=float(fps),
            seed=int(seed),
            formats=list(fmts),
        )
    else:
        for hkey in ("n_boot", "n_thumb", "fps", "seed", "formats"):
            if hkey in raw:
                die_fn(f"uncertainty.{hkey} is only supported for encoding 'hops'")

    return norm


def uncertainty_name_part(unc: dict | None) -> str:
    """Deterministic file-name suffix so uncertainty renders never overwrite plain or other-encoding renders."""
    if not unc:
        return ""
    enc = unc["encoding"].replace("_", "-")
    if enc == "hops":
        return "_unc-hops-mean"
    metric = unc.get("metric", "sem")
    part = f"_unc-{enc}-{metric}"
    if unc["encoding"] == "bounds" and metric == "sem" and abs(unc.get("k", 1.0) - 1.0) > 1e-9:
        part += f"-k{unc['k']:g}"
    return part


def metric_label(unc: dict, *, with_unit: bool = True) -> str:
    """Human-readable metric name that keeps SE, 95% CI, and SD strictly distinct."""
    m = unc["metric"]
    base = {"sem": "Std Error", "ci95": "95% CI", "sd": "SD"}[m]
    if unc["encoding"] == "bounds" and m == "sem" and abs(unc.get("k", 1.0) - 1.0) > 1e-9:
        base = f"{unc['k']:g}·SE"
    return f"{base} [µV]" if with_unit else base


def bound_labels(unc: dict) -> tuple[str, str, str]:
    """Explicit labels for the bounds triplet, never conflating SE and 95% CI."""
    m = unc["metric"]
    if m == "sem":
        k = unc.get("k", 1.0)
        tag = "SE" if abs(k - 1.0) <= 1e-9 else f"{k:g}·SE"
    elif m == "ci95":
        tag = "95% CI"
    else:
        tag = "SD"
    return ("Mean", f"Mean − {tag}", f"Mean + {tag}")


def compute_uncertainty_vector(subj_mat: np.ndarray, unc: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Compute mean and non-negative uncertainty vector from (n_subj, n_ch) matrix."""
    arr = np.asarray(subj_mat, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"subj_mat must be 2D (n_subj, n_ch), got shape {arr.shape}")
    n_subj = arr.shape[0]
    if n_subj < 2:
        raise ValueError(f"uncertainty requires n_subj >= 2 (got {n_subj})")
    if not np.isfinite(arr).all():
        raise ValueError("subject topomap matrix contains non-finite values")
    mean_vec = arr.mean(axis=0)
    sd_vec = arr.std(axis=0, ddof=1)
    sem_vec = sd_vec / math.sqrt(n_subj)
    metric = unc["metric"]
    if metric == "sd":
        u_vec = sd_vec
        factor = 1.0
    elif metric == "sem":
        factor = float(unc.get("k", 1.0)) if unc["encoding"] == "bounds" else 1.0
        u_vec = factor * sem_vec
    else:  # ci95
        factor = float(scipy_stats.t.ppf(0.975, df=n_subj - 1))
        u_vec = factor * sem_vec
    if not np.isfinite(u_vec).all() or np.any(u_vec < 0.0):
        raise ValueError("computed uncertainty contains negative or non-finite values")
    info = {
        "n_subj": int(n_subj),
        "metric": metric,
        "factor": float(factor),
        "sensor_min": float(u_vec.min()),
        "sensor_max": float(u_vec.max()),
    }
    return mean_vec, u_vec, info


def guard_nonnegative_field(field: np.ndarray, *, context: str = "uncertainty field", clamp: bool = True):
    """Enforce non-negativity on interpolated SE/uncertainty scalp fields.

    When ``clamp=True`` (production path), negative cubic-interpolation overshoots are
    clamped to 0.0 while preserving any mask, and audit stats are returned.
    When ``clamp=False`` (fault-injection validation), any value < -1e-12 raises ValueError.
    """
    is_masked = np.ma.isMaskedArray(field)
    mask = np.ma.getmaskarray(field) if is_masked else np.zeros(np.asarray(field).shape, dtype=bool)
    raw = np.asarray(np.ma.getdata(field), dtype=float)
    valid = ~mask
    if not valid.any():
        return field, {"raw_min": 0.0, "clamped": False, "n_clamped_pixels": 0}
    if not np.isfinite(raw[valid]).all():
        raise ValueError(f"{context}: non-finite values in interpolated field")
    raw_min = float(raw[valid].min())
    n_neg = int(np.sum(raw[valid] < 0.0))
    if not clamp:
        if raw_min < -1e-12:
            raise ValueError(f"{context}: negative interpolated uncertainty detected ({raw_min:.6g})")
        clamped_arr = np.where(valid, np.maximum(raw, 0.0), raw)
    else:
        clamped_arr = np.where(valid, np.maximum(raw, 0.0), raw)
    if is_masked:
        out = np.ma.masked_array(clamped_arr, mask=mask.copy())
    else:
        out = clamped_arr
    if float(np.asarray(np.ma.getdata(out))[valid].min()) < 0.0:
        raise ValueError(f"{context}: post-guard non-negativity assertion failed")
    return out, {
        "raw_min": raw_min,
        "clamped": bool(raw_min < 0.0),
        "n_clamped_pixels": n_neg,
    }


# ---------- Perceptual OKLab color space & 2D LUTs ----------
def _linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(lin, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def _linear_to_oklab(lin: np.ndarray) -> np.ndarray:
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l_ = np.cbrt(np.maximum(l, 0.0))
    m_ = np.cbrt(np.maximum(m, 0.0))
    s_ = np.cbrt(np.maximum(s, 0.0))
    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    A = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    B = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
    return np.stack([L, A, B], axis=-1)


def _oklab_to_linear_raw(lab: np.ndarray) -> np.ndarray:
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    l_ = L + 0.3963377774 * A + 0.2158037573 * B
    m_ = L - 0.1055613458 * A - 0.0638541728 * B
    s_ = L - 0.0894841775 * A - 1.2914855480 * B
    l, m, s = l_**3, m_**3, s_**3
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return np.stack([r, g, b], axis=-1)


def _oklab_to_srgb_gamut_mapped(lab: np.ndarray) -> np.ndarray:
    """Invert OKLab to sRGB while softly scaling out-of-gamut chroma toward neutral L."""
    lin = _oklab_to_linear_raw(lab)
    out_of_gamut = (lin.min(axis=-1) < 0.0) | (lin.max(axis=-1) > 1.0)
    if np.any(out_of_gamut):
        L = lab[..., 0:1]
        A = lab[..., 1:2]
        B = lab[..., 2:3]
        lo = np.zeros(lab.shape[:-1] + (1,), dtype=float)
        hi = np.ones(lab.shape[:-1] + (1,), dtype=float)
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            test = np.concatenate([L, A * mid, B * mid], axis=-1)
            tlin = _oklab_to_linear_raw(test)
            ok = (tlin.min(axis=-1, keepdims=True) >= -1e-6) & (tlin.max(axis=-1, keepdims=True) <= 1.0 + 1e-6)
            lo = np.where(ok, mid, lo)
            hi = np.where(ok, hi, mid)
        mapped = np.concatenate([L, A * lo, B * lo], axis=-1)
        lin = np.where(out_of_gamut[..., None], _oklab_to_linear_raw(mapped), lin)
    return _linear_to_srgb(lin)


def _hex_to_oklab(hex_color: str) -> np.ndarray:
    rgb = np.array(matplotlib.colors.to_rgb(hex_color), dtype=float)
    return _linear_to_oklab(_srgb_to_linear(rgb))


def eval_bivariate_palette(t_v: np.ndarray, t_u: np.ndarray, mode: str) -> np.ndarray:
    """Evaluate 2D perceptual OKLab LUT at normalized coordinates t_v, t_u in [0, 1].

    mode='bivariate_corners': 4-corner bilinear OKLab surface with lifted neutral center.
    mode='bivariate_range':   VSUP diverging OKLab base with uncertainty-driven desaturation.
    """
    tv = np.clip(np.asarray(t_v, dtype=float), 0.0, 1.0)
    tu = np.clip(np.asarray(t_u, dtype=float), 0.0, 1.0)
    if mode == "bivariate_corners":
        # Anchor corners + bright neutral center in OKLab so center remains clean white/pale.
        c00 = _hex_to_oklab("#2478cc")  # low V, low U: cobalt/sky blue
        c01 = _hex_to_oklab("#c232a8")  # high V, low U: magenta
        c10 = _hex_to_oklab("#5ae056")  # low V, high U: bright green
        c11 = _hex_to_oklab("#f77f34")  # high V, high U: coral orange
        bilin = (1.0 - tu)[..., None] * ((1.0 - tv)[..., None] * c00 + tv[..., None] * c01) + tu[..., None] * (
            (1.0 - tv)[..., None] * c10 + tv[..., None] * c11
        )
        # Mild lightness/chroma lift toward white near the center (tv=0.5, tu=0.5)
        w_center = np.exp(-((tv - 0.5) ** 2 + (tu - 0.5) ** 2) / 0.14)
        white = _hex_to_oklab("#f7f7f7")
        lab = (1.0 - 0.65 * w_center)[..., None] * bilin + (0.65 * w_center)[..., None] * white
        return _oklab_to_srgb_gamut_mapped(lab)

    if mode == "bivariate_range":
        neg = _hex_to_oklab("#2166ac")  # -v: saturated blue
        mid = _hex_to_oklab("#f7f5e8")  # 0:  warm cream
        pos = _hex_to_oklab("#d94826")  # +v: saturated red-orange
        left = np.where(
            (tv < 0.5)[..., None],
            (1.0 - 2.0 * tv)[..., None] * neg + (2.0 * tv)[..., None] * mid,
            (2.0 - 2.0 * tv)[..., None] * mid + (2.0 * tv - 1.0)[..., None] * pos,
        )
        # VSUP desaturation: suppress chroma as uncertainty increases while shifting L toward neutral light
        chroma_scale = (1.0 - 0.78 * tu)[..., None]
        L_neutral = 0.89
        L = left[..., 0:1] * (1.0 - 0.35 * tu[..., None]) + L_neutral * (0.35 * tu[..., None])
        AB = left[..., 1:3] * chroma_scale
        lab = np.concatenate([L, AB], axis=-1)
        return _oklab_to_srgb_gamut_mapped(lab)

    raise ValueError(f"unknown bivariate mode: {mode!r}")


def build_bivariate_lut_grid(mode: str, bins: int) -> np.ndarray:
    """Return (bins, bins, 3) sRGB array indexed as [iy (uncertainty 0..bins-1), ix (voltage 0..bins-1)]."""
    tv = np.linspace(0.0, 1.0, bins)
    tu = np.linspace(0.0, 1.0, bins)
    gx, gy = np.meshgrid(tv, tu)
    return eval_bivariate_palette(gx, gy, mode)


def audit_2d_palette(rgb_grid: np.ndarray, support_mask: np.ndarray) -> dict:
    """Audit 2D LUT perceptual distinctness across normal, deuteranopia, and protanopia vision."""
    lin_base = _srgb_to_linear(rgb_grid)
    out = {}
    for vision, mat in [("normal", np.eye(3)), ("deutan", CVD["deutan"]), ("protan", CVD["protan"])]:
        lin = np.clip(lin_base @ mat.T, 0.0, 1.0)
        lab = _cielab_from_linear(lin)
        val_steps = np.linalg.norm(lab[:, 1:, :] - lab[:, :-1, :], axis=-1)
        unc_steps = np.linalg.norm(lab[1:, :, :] - lab[:-1, :, :], axis=-1)
        corners = [lab[0, 0], lab[0, -1], lab[-1, 0], lab[-1, -1]]
        corner_de = [float(np.linalg.norm(corners[i] - corners[j])) for i in range(4) for j in range(i + 1, 4)]
        sup_labs = lab[support_mask]
        if len(sup_labs) >= 2:
            diffs = sup_labs[:, None, :] - sup_labs[None, :, :]
            dists = np.linalg.norm(diffs, axis=-1)
            tri = dists[np.triu_indices(len(sup_labs), k=1)]
            sup_min = round(float(tri.min()), 2)
        else:
            sup_min = None
        out[vision] = {
            "min_value_step_delta_e": round(float(val_steps.min()), 2),
            "low_uncertainty_value_step_delta_e": round(float(val_steps[0].min()), 2),
            "min_uncertainty_step_delta_e": round(float(unc_steps.min()), 2),
            "corner_min_delta_e": round(min(corner_de), 2),
            "supported_min_delta_e": sup_min,
        }
    return out


# ---------- MNE field extraction + bootstrap sampling ----------
def _extract_topomap_grid(vec: np.ndarray, info, sphere, *, vlim=None, contours=0, cmap="RdBu_r"):
    """Compute MNE's exact clipped interpolated field and extent without creating a scratch Figure."""
    grid, extent, Xi, Yi = topomap_grid(vec, info, sphere, image_interp=TOPO["image_interp"])
    return grid, extent, (Xi, Yi)


def bootstrap_whole_map_samples(
    subj_mats: dict,
    *,
    n_boot: int,
    seed: int,
    overlay: str,
    groups: list[str],
) -> tuple[dict, dict]:
    """Generate spatially-correlated whole-map nonparametric bootstrap draws.

    Draws subject indices with replacement per group once per bootstrap replicate so
    both cross-channel spatial covariance and within-group condition pairing are preserved.
    """
    rng = np.random.default_rng(seed)
    group_counts = {}
    for (p, l), mat in subj_mats.items():
        g = l if overlay == "groups" else p
        group_counts.setdefault(g, mat.shape[0])
    # Draw in sorted group order for deterministic reproducibility
    draw_indices = {g: rng.integers(0, group_counts[g], size=(n_boot, group_counts[g])) for g in groups}
    frames = {key: np.empty((n_boot, mat.shape[1]), dtype=float) for key, mat in subj_mats.items()}
    for (p, l), mat in subj_mats.items():
        g = l if overlay == "groups" else p
        idx_mat = draw_indices[g]
        for b in range(n_boot):
            frames[(p, l)][b] = mat[idx_mat[b]].mean(axis=0)
    audit = {
        "method": "whole_map_subject_nonparametric_bootstrap",
        "spatially_correlated": True,
        "independent_electrode_noise": False,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "group_n_subj": {g: int(group_counts[g]) for g in groups},
    }
    return frames, audit


# ---------- Shared styling helpers ----------
def _style_cb(cb, ticks, ticklabels, label):
    cb.set_ticks(ticks, labels=ticklabels)
    cb.set_label(label, fontsize=6, labelpad=1.5)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)


def _fmt_num(x: float) -> str:
    if abs(x) < 1e-9:
        return "0"
    return f"{x:.2g}".replace("-", "−") if abs(x) < 1 else f"{x:.1f}".replace("-", "−")


def _panel_letter(ax, idx: int, *, case: str | None = None):
    from brainplot._style import format_panel_label

    ax.annotate(
        format_panel_label(idx, case=case),
        (0.0, 0.96),
        xycoords="axes fraction",
        xytext=(-2, 0),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="right",
    )


def _draw_mean_map(ax, vec, info, sphere, v, cmap, levels, *, is_legacy=False, accessible=False):
    im, cn = draw_topomap(
        vec,
        info,
        axes=ax,
        show=False,
        cmap=cmap,
        vlim=(-v, v),
        contours=levels,
        sensors=False,
        extrapolate=TOPO["extrapolate"],
        image_interp=TOPO["image_interp"],
        sphere=sphere,
        legacy=is_legacy,
        mask_params=dict(markeredgewidth=0.3),
    )
    if accessible and cn is not None and hasattr(cn, "set_linewidth"):
        cn.set_linewidth(0.55)
    arr = im.get_array()
    peak = float(np.ma.abs(arr).max()) if np.ma.count(arr) else 0.0
    return im, peak


def _draw_unc_map(ax, u_vec, info, sphere, u_lim, *, is_legacy=False, accessible=False):
    u_lo, u_hi = u_lim
    u_levels = np.linspace(max(0.0, u_lo), u_hi, TOPO["contours"] + 1)
    im, cn = draw_topomap(
        u_vec,
        info,
        axes=ax,
        show=False,
        cmap="cividis" if accessible else "viridis",
        vlim=(max(0.0, u_lo), u_hi),
        contours=u_levels,
        sensors=False,
        extrapolate=TOPO["extrapolate"],
        image_interp=TOPO["image_interp"],
        sphere=sphere,
        legacy=is_legacy,
        mask_params=dict(markeredgewidth=0.3),
    )
    if accessible and cn is not None:
        if hasattr(cn, "set_linewidth"):
            cn.set_linewidth(0.55)
        if hasattr(cn, "set_linestyle"):
            cn.set_linestyle("--")
    clamped, clamp_info = guard_nonnegative_field(im.get_array(), context="SE scalp interpolation", clamp=True)
    im.set_data(clamped)
    im.set_clim(max(0.0, u_lo), max(max(0.0, u_lo) + 1e-6, u_hi))
    arr = im.get_array()
    u_min = float(arr.min()) if np.ma.count(arr) else 0.0
    u_max = float(arr.max()) if np.ma.count(arr) else 0.0
    return im, u_min, u_max, clamp_info


def _sensor_coords_2d(info, sphere):
    from mne.channels.layout import _find_topomap_coords

    return _find_topomap_coords(info, picks=np.arange(len(info.ch_names)), sphere=sphere)


def _marker_diameters_pt(
    u_vec: np.ndarray, u_lo: float, u_hi: float, pos: np.ndarray, sphere, head_mm: float, cap_pt: float
) -> tuple[np.ndarray, float, float, float]:
    """Compute bounded hollow-ring diameters in points with anti-occlusion cap."""
    # Convert 10th-percentile nearest-neighbor electrode spacing in head units to mm -> pt
    dmat = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    nn_dist = dmat.min(axis=1)
    p10_nn = float(np.percentile(nn_dist, 10)) if len(nn_dist) > 1 else sphere[3] * 0.5
    head_diam_data = 2.0 * float(sphere[3])
    pt_per_data = (head_mm / 25.4 * 72.0) / max(head_diam_data, 1e-9)
    geom_cap_pt = max(3.5, 0.78 * p10_nn * pt_per_data)
    eff_max_pt = min(float(cap_pt), geom_cap_pt, max(4.0, 0.16 * head_mm / 25.4 * 72.0))
    eff_min_pt = min(2.0, 0.4 * eff_max_pt)
    span = max(u_hi - u_lo, 1e-12)
    t = np.clip((u_vec - u_lo) / span, 0.0, 1.0)
    diams = eff_min_pt + t * (eff_max_pt - eff_min_pt)
    return diams, eff_min_pt, eff_max_pt, geom_cap_pt


# ---------- Rendering entrypoint for all 6 encodings ----------
def draw_topo_uncertainty(
    spec: dict,
    comp: dict,
    panels: list[tuple[str, str]],
    lines: list[tuple[str, str]],
    mean_topo: dict,
    unc_topo: dict,
    subj_topo: dict,
    unc_cfg: dict,
    info,
    sphere: list[float],
    topo_block_fn,
    map_hspace_fn,
    canvas_size_fn,
    out_path: Path | None = None,
    slide: dict | None = None,
) -> tuple[plt.Figure, dict]:
    """Render any of the 6 uncertainty encodings under kind='topo'."""
    from brainplot._style import resolve_active_style, style_rc_overrides

    enc = unc_cfg["encoding"]
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    rc_ov = style_rc_overrides(active_style) if (active_style is not None and active_style.tone != "cool") else {}
    use_acc = bool(active_style is not None and active_style.accessible)
    panel_case = None if active_style is None else active_style.panel_label_case
    cmap = spec.get("cmap", ERP_CMAP)
    W, H = canvas_size_fn(spec)

    with plt.rc_context(rc_ov):
        if enc == "hops":
            return _render_hops(
                spec,
                comp,
                panels,
                lines,
                subj_topo,
                unc_cfg,
                info,
                sphere,
                topo_block_fn,
                map_hspace_fn,
                W,
                H,
                cmap,
                is_legacy,
                out_path,
                slide,
                accessible=use_acc,
                panel_case=panel_case,
            )

        # Pre-scan sensor bounds
        v_sensor = max(max(float(np.abs(a).max()) for a in mean_topo.values()), 1e-6)
        if enc == "bounds":
            for key in mean_topo:
                lo_s = mean_topo[key] - unc_topo[key]
                hi_s = mean_topo[key] + unc_topo[key]
                v_sensor = max(v_sensor, float(np.abs(lo_s).max()), float(np.abs(hi_s).max()))
        u_sensor_min = min(float(a.min()) for a in unc_topo.values())
        u_sensor_max = max(max(float(a.max()) for a in unc_topo.values()), u_sensor_min + 1e-6)

        if enc == "adjacent":
            return _render_adjacent(
                spec,
                comp,
                panels,
                lines,
                mean_topo,
                unc_topo,
                unc_cfg,
                info,
                sphere,
                topo_block_fn,
                map_hspace_fn,
                W,
                H,
                v_sensor,
                u_sensor_min,
                u_sensor_max,
                cmap,
                is_legacy,
                accessible=use_acc,
                panel_case=panel_case,
            )
        if enc in ("bivariate_corners", "bivariate_range"):
            return _render_bivariate(
                spec,
                comp,
                panels,
                lines,
                mean_topo,
                unc_topo,
                unc_cfg,
                info,
                sphere,
                topo_block_fn,
                map_hspace_fn,
                W,
                H,
                v_sensor,
                u_sensor_min,
                u_sensor_max,
                is_legacy,
                accessible=use_acc,
                active_style=active_style,
                panel_case=panel_case,
            )
        if enc == "marker_size":
            return _render_marker_size(
                spec,
                comp,
                panels,
                lines,
                mean_topo,
                unc_topo,
                unc_cfg,
                info,
                sphere,
                topo_block_fn,
                map_hspace_fn,
                W,
                H,
                v_sensor,
                u_sensor_min,
                u_sensor_max,
                cmap,
                is_legacy,
                accessible=use_acc,
                active_style=active_style,
                panel_case=panel_case,
            )
        if enc == "bounds":
            return _render_bounds(
                spec,
                comp,
                panels,
                lines,
                mean_topo,
                unc_topo,
                unc_cfg,
                info,
                sphere,
                topo_block_fn,
                map_hspace_fn,
                W,
                H,
                v_sensor,
                cmap,
                is_legacy,
                accessible=use_acc,
                panel_case=panel_case,
            )
        raise ValueError(f"unsupported uncertainty encoding: {enc!r}")


def _setup_topo_figure(W, H, n, label_mm, right_mm, top_mm, bottom_mm):
    fig = plt.figure(figsize=(W * MM, H * MM))
    left_mm = 11.0
    right_margin_mm = 15.0 if right_mm > 0 else 8.0
    gap_r_mm = 4.0 if right_mm > 0 else 0.0
    main_w = max(20.0, W - left_mm - right_margin_mm - label_mm - gap_r_mm - right_mm)
    ratios = [label_mm, main_w] + ([gap_r_mm, right_mm] if right_mm > 0 else [])
    gs = GridSpec(
        n,
        len(ratios),
        figure=fig,
        width_ratios=ratios,
        hspace=0.28,
        wspace=0.0,
        left=left_mm / W,
        right=1.0 - right_margin_mm / W,
        top=1.0 - top_mm / H,
        bottom=bottom_mm / H,
    )
    return fig, gs, main_w


def _finalize_panel_labels(fig, gs, r_i, plabel, comp, W, H):
    lab_ax = fig.add_subplot(gs[r_i, 0])
    lab_ax.axis("off")
    lab_ax.set_xticks([])
    lab_ax.set_yticks([])
    lab_ax.text(
        0.5,
        0.5,
        plabel,
        rotation=90,
        ha="center",
        va="center",
        fontsize=7.5,
        fontweight="bold",
        transform=lab_ax.transAxes,
    )
    if r_i == 0:
        pos = gs[0, 1].get_position(fig)
        fig.text(
            (pos.x0 + pos.x1) / 2,
            1.0 - 3.5 / H,
            f"{comp['name']}  {comp['tmin_ms']:g}–{comp['tmax_ms']:g} ms",
            ha="center",
            va="top",
            fontsize=6.5,
        )


def _add_voltage_colorbar(fig, gs, last_im, v: float, *, max_h: float = 0.60, y_shift: float = 0.0):
    cax = fig.add_subplot(gs[:, 3])
    cp = cax.get_position()
    h = min(max_h, cp.height)
    cax.set_position([cp.x0, 0.5 - h / 2 + y_shift, cp.width, h])
    cb = fig.colorbar(last_im, cax=cax)
    _style_cb(cb, [-v, 0.0, v], [_fmt_num(-v), "0", _fmt_num(v)], "Voltage [µV]")
    return cb


def _summarize_se_guard(clamp_records: list[dict]) -> dict:
    return dict(
        clamped_any=any(c["clamped"] for c in clamp_records),
        raw_min_uV=float(min(c["raw_min"] for c in clamp_records)),
        n_clamped_pixels=int(sum(c["n_clamped_pixels"] for c in clamp_records)),
    )


def _panel_subgrid(
    fig, gs, r_i: int, nrow_t: int, ncol_t: int, H: float, map_hspace_fn, *, wspace: float, floor: float
):
    cell_h_mm = gs[r_i, 1].get_position(fig).height * H
    return gs[r_i, 1].subgridspec(nrow_t, ncol_t, wspace=wspace, hspace=map_hspace_fn(cell_h_mm, nrow_t, floor))


def _run_peak_refit(build_fn, max_tries: int = 3):
    for _ in range(max_tries):
        fig, payload, retry = build_fn()
        if not retry:
            return fig, payload
        plt.close(fig)
    return fig, payload


def _render_adjacent(
    spec,
    comp,
    panels,
    lines,
    mean_topo,
    unc_topo,
    unc_cfg,
    info,
    sphere,
    topo_block_fn,
    map_hspace_fn,
    W,
    H,
    v_init,
    u_lo_init,
    u_hi_init,
    cmap,
    is_legacy,
    *,
    accessible: bool = False,
    panel_case: str | None = None,
):
    n, m = len(panels), len(lines)
    label_mm, top_mm, bottom_mm = 10.0, 16.5, 19.0
    avail_h = max(25.0, H - top_mm - bottom_mm)
    avail_w = max(30.0, W - 27.0)
    nrow_t, ncol_t = topo_block_fn(m, n, W, H, cell_aspect=1.95, avail_w=avail_w, avail_h=avail_h)

    interp = TopomapGridInterpolator(info, sphere, TOPO["image_interp"])
    v_interp = shared_vmax(list(mean_topo.values()), info, sphere, TOPO["image_interp"], interpolator=interp)
    explicit_vlim = _resolve_vlim_uv(spec)
    if explicit_vlim is not None:
        if v_interp > explicit_vlim + 1e-9:
            sys.exit(
                f"ERROR: {comp.get('name', 'topo')}: vlim_uv ±{explicit_vlim:g} µV clips interpolated "
                f"topography peak {v_interp:.2f} µV; widen vlim_uv or omit it"
            )
        v = explicit_vlim
    else:
        v = max(v_init, v_interp)
    u_lo, u_hi = max(0.0, u_lo_init), max(1e-6, u_hi_init)
    for vec in unc_topo.values():
        ug, _, _ = interp.grid(vec)
        ug_c, _ = guard_nonnegative_field(ug, context="SE scalp interpolation", clamp=True)
        if np.ma.count(ug_c):
            u_lo = max(0.0, min(u_lo, float(ug_c.min())))
            u_hi = max(u_lo + 1e-6, max(u_hi, float(ug_c.max())))

    def _build():
        nonlocal v, u_lo, u_hi
        fig, gs, _ = _setup_topo_figure(W, H, n, label_mm, 0.0, top_mm, bottom_mm)
        levels = np.linspace(-v, v, TOPO["contours"] + 1)
        peak_v = 0.0
        peak_u_min, peak_u_max = np.inf, 0.0
        clamp_records = []
        n_maps = 0
        last_im_v = last_im_u = None
        for r_i, (p, plabel) in enumerate(panels):
            sub = _panel_subgrid(fig, gs, r_i, nrow_t, ncol_t, H, map_hspace_fn, wspace=0.10, floor=0.28)
            for j, (l, lab) in enumerate(lines):
                pair = sub[j // ncol_t, j % ncol_t].subgridspec(1, 2, wspace=0.06)
                ax_v = fig.add_subplot(pair[0, 0])
                ax_u = fig.add_subplot(pair[0, 1])
                if j == 0:
                    _panel_letter(ax_v, r_i, case=panel_case)
                im_v, pv = _draw_mean_map(
                    ax_v, mean_topo[p, l], info, sphere, v, cmap, levels, is_legacy=is_legacy, accessible=accessible
                )
                im_u, umin, umax, cinfo = _draw_unc_map(
                    ax_u, unc_topo[p, l], info, sphere, (u_lo, u_hi), is_legacy=is_legacy, accessible=accessible
                )
                last_im_v, last_im_u = im_v, im_u
                peak_v = max(peak_v, pv)
                peak_u_min = min(peak_u_min, umin)
                peak_u_max = max(peak_u_max, umax)
                clamp_records.append(cinfo)
                n_maps += 2
                pv_pos = ax_v.get_position()
                pu_pos = ax_u.get_position()
                fig.text(
                    0.5 * (pv_pos.x0 + pu_pos.x1),
                    pv_pos.y0 - 0.008,
                    lab,
                    ha="center",
                    va="top",
                    fontsize=6,
                )
            _finalize_panel_labels(fig, gs, r_i, plabel, comp, W, H)

        retry = peak_v > v + 1e-9 or peak_u_max > u_hi + 1e-9 or peak_u_min < u_lo - 1e-9
        if retry:
            if explicit_vlim is not None and peak_v > v + 1e-9:
                plt.close(fig)
                sys.exit(
                    f"ERROR: {comp.get('name', 'topo')}: vlim_uv ±{explicit_vlim:g} µV clips interpolated "
                    f"topography peak {peak_v:.2f} µV; widen vlim_uv or omit it"
                )
            v = max(v, peak_v)
            u_lo = max(0.0, min(u_lo, peak_u_min))
            u_hi = max(u_lo + 1e-6, max(u_hi, peak_u_max))
        return fig, (last_im_v, last_im_u, peak_v, clamp_records, n_maps), retry

    fig, (last_im_v, last_im_u, peak_v, clamp_records, n_maps) = _run_peak_refit(_build)

    # Two independent horizontal colorbars at the bottom (with >= 9.5 mm room for ticks + label)
    cax_v = fig.add_axes([0.16, 9.5 / H, 0.32, 2.8 / H])
    cax_u = fig.add_axes([0.56, 9.5 / H, 0.32, 2.8 / H])
    cb_v = fig.colorbar(last_im_v, cax=cax_v, orientation="horizontal")
    _style_cb(cb_v, [-v, 0.0, v], [_fmt_num(-v), "0", _fmt_num(v)], "Voltage [µV]")
    cb_u = fig.colorbar(last_im_u, cax=cax_u, orientation="horizontal")
    u_mid = 0.5 * (u_lo + u_hi)
    _style_cb(cb_u, [u_lo, u_mid, u_hi], [_fmt_num(u_lo), _fmt_num(u_mid), _fmt_num(u_hi)], metric_label(unc_cfg))

    extra = dict(
        colour_limit_uV=float(v),
        sensor_max_uV=float(v_init),
        interpolated_max_uV=float(peak_v),
        uncertainty_range_uV=[float(u_lo), float(u_hi)],
        se_nonnegative_guard=_summarize_se_guard(clamp_records),
        n_maps=n_maps,
        size_mm=[W, H],
    )
    return fig, extra


def _render_bivariate(
    spec,
    comp,
    panels,
    lines,
    mean_topo,
    unc_topo,
    unc_cfg,
    info,
    sphere,
    topo_block_fn,
    map_hspace_fn,
    W,
    H,
    v_init,
    u_lo_init,
    u_hi_init,
    is_legacy,
    *,
    accessible: bool = False,
    active_style=None,
    panel_case: str | None = None,
):
    enc = unc_cfg["encoding"]
    bins = unc_cfg["bins"]
    n, m = len(panels), len(lines)
    label_mm, top_mm, bottom_mm = 10.0, 16.5, 7.0
    legend_mm = 32.0
    avail_h = max(25.0, H - top_mm - bottom_mm)
    avail_w = max(30.0, W - 26.0 - label_mm - legend_mm - 15.0)
    nrow_t, ncol_t = topo_block_fn(m, n, W, H, cell_aspect=1.0, avail_w=avail_w, avail_h=avail_h)

    # Precompute interpolated V and U grids on MNE's exact clipped scalp geometry without scratch figures
    interp = TopomapGridInterpolator(info, sphere, TOPO["image_interp"])
    v_grids, u_grids = {}, {}
    clamp_records = []
    v = v_init
    u_lo, u_hi = max(0.0, u_lo_init), max(1e-6, u_hi_init)
    for key in mean_topo:
        vg, _, _ = interp.grid(mean_topo[key])
        ug, _, _ = interp.grid(unc_topo[key])
        ug_clamped, cinfo = guard_nonnegative_field(ug, context="bivariate SE interpolation", clamp=True)
        v_grids[key] = vg
        u_grids[key] = ug_clamped
        clamp_records.append(cinfo)
        if np.ma.count(vg):
            v = max(v, float(np.ma.abs(vg).max()))
        if np.ma.count(ug_clamped):
            u_lo = max(0.0, min(u_lo, float(ug_clamped.min())))
            u_hi = max(u_lo + 1e-6, max(u_hi, float(ug_clamped.max())))
    explicit_vlim = _resolve_vlim_uv(spec)
    if explicit_vlim is not None:
        if v > explicit_vlim + 1e-9:
            sys.exit(
                f"ERROR: {comp.get('name', 'topo')}: vlim_uv ±{explicit_vlim:g} µV clips interpolated "
                f"topography peak {v:.2f} µV; widen vlim_uv or omit it"
            )
        v = explicit_vlim

    # Empirical support histogram over all valid scalp pixels
    v_all = np.concatenate([np.asarray(vg.compressed(), dtype=float) for vg in v_grids.values()])
    u_all = np.concatenate([np.asarray(ug.compressed(), dtype=float) for ug in u_grids.values()])
    v_edges = np.linspace(-v, v, bins + 1)
    u_edges = np.linspace(u_lo, u_hi, bins + 1)
    hist, _, _ = np.histogram2d(u_all, v_all, bins=[u_edges, v_edges])
    support_mask = hist > 0

    fig, gs, _ = _setup_topo_figure(W, H, n, label_mm, legend_mm, top_mm, bottom_mm)
    levels_v = np.linspace(-v, v, TOPO["contours"] + 1)
    levels_u = np.linspace(u_lo, u_hi, 5)
    n_maps = 0
    for r_i, (p, plabel) in enumerate(panels):
        sub = _panel_subgrid(fig, gs, r_i, nrow_t, ncol_t, H, map_hspace_fn, wspace=0.06, floor=0.3)
        for j, (l, lab) in enumerate(lines):
            tax = fig.add_subplot(sub[j // ncol_t, j % ncol_t])
            if j == 0:
                _panel_letter(tax, r_i, case=panel_case)
            # Draw MNE head outline + voltage contours first, then replace scalar image with 2D RGBA image
            im_v, cn_v = draw_topomap(
                mean_topo[p, l],
                info,
                axes=tax,
                show=False,
                cmap="RdBu_r",
                vlim=(-v, v),
                contours=levels_v,
                sensors=False,
                extrapolate=TOPO["extrapolate"],
                image_interp=TOPO["image_interp"],
                sphere=sphere,
                legacy=is_legacy,
                mask_params=dict(markeredgewidth=0.3),
            )
            # Overlay subtle uncertainty contours
            _, cn_u = draw_topomap(
                unc_topo[p, l],
                info,
                axes=tax,
                show=False,
                cmap="Greys",
                vlim=(u_lo, u_hi),
                contours=levels_u,
                sensors=False,
                extrapolate=TOPO["extrapolate"],
                image_interp=TOPO["image_interp"],
                sphere=sphere,
                legacy=True,
            )
            # Hide the dummy scalar image behind the bivariate RGBA image
            for img in list(tax.images):
                img.set_visible(False)
            if cn_u is not None and hasattr(cn_u, "set_edgecolor"):
                if accessible:
                    u_edge = active_style.ink if (active_style is not None and active_style.tone != "cool") else "0.15"
                    cn_u.set_edgecolor(u_edge)
                    cn_u.set_linewidth(0.55)
                    if hasattr(cn_u, "set_linestyle"):
                        cn_u.set_linestyle("--")
                else:
                    cn_u.set_edgecolor("0.25")
                    cn_u.set_linewidth(0.25)
                    if hasattr(cn_u, "set_linestyle"):
                        cn_u.set_linestyle("dotted")

            vg = v_grids[p, l]
            ug = u_grids[p, l]
            tv = (np.ma.getdata(vg) + v) / (2.0 * v)
            tu = (np.ma.getdata(ug) - u_lo) / max(u_hi - u_lo, 1e-12)
            rgb = eval_bivariate_palette(tv, tu, enc)
            alpha = np.where(np.ma.getmaskarray(vg) | np.ma.getmaskarray(ug), 0.0, 1.0)
            rgba = np.dstack([rgb, alpha])
            bim = tax.imshow(
                rgba,
                extent=im_v.get_extent(),
                origin=im_v.origin,
                interpolation="bilinear",
                zorder=im_v.get_zorder(),
            )
            if im_v.get_clip_path() is not None:
                bim.set_clip_path(im_v.get_clip_path())
            tax.text(0.5, -0.04, lab, transform=tax.transAxes, ha="center", va="top", fontsize=6)
            n_maps += 1
        _finalize_panel_labels(fig, gs, r_i, plabel, comp, W, H)

    # Draw 2D legend square in right column (detached axes avoids spurious stretched-cell advisory)
    lp = gs[:, 3].get_position(fig)
    side_w = min(lp.width, lp.height * (H / W) * 0.72)
    side_h = side_w * (W / H)
    lax = fig.add_axes([lp.x0 + 0.16 * lp.width, 0.5 - side_h / 2, side_w * 0.84, side_h * 0.84])
    lut_rgb = build_bivariate_lut_grid(enc, bins)
    lax.imshow(lut_rgb, origin="lower", extent=[0, bins, 0, bins], aspect="equal", interpolation="nearest")
    # Empirical support masking: diagonal slash '/' on empty bins
    use_tone = active_style is not None and active_style.tone != "cool"
    slash_col = active_style.ink if use_tone else "black"
    spine_col = active_style.spine if use_tone else "0.35"
    for iy in range(bins):
        for ix in range(bins):
            if not support_mask[iy, ix]:
                lax.plot(
                    [ix + 0.12, ix + 0.88], [iy + 0.12, iy + 0.88], color=slash_col, lw=0.75, solid_capstyle="round"
                )
    lax.set_xlim(0, bins)
    lax.set_ylim(0, bins)
    lax.set_xticks([0.5, bins / 2.0, bins - 0.5])
    lax.set_xticklabels([_fmt_num(-v), "0", _fmt_num(v)], fontsize=5.5)
    lax.set_yticks([0.5, bins / 2.0, bins - 0.5])
    lax.set_yticklabels([_fmt_num(u_lo), _fmt_num(0.5 * (u_lo + u_hi)), _fmt_num(u_hi)], fontsize=5.5)
    lax.set_xlabel("Voltage [µV]", fontsize=6, labelpad=2)
    lax.set_ylabel(metric_label(unc_cfg, with_unit=False), fontsize=6, labelpad=2)
    lax.tick_params(length=2, width=0.4, pad=1.5)
    for sp in lax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.4)
        sp.set_color(spine_col)

    cvd_2d = audit_2d_palette(lut_rgb, support_mask)
    extra = dict(
        colour_limit_uV=float(v),
        sensor_max_uV=float(v_init),
        interpolated_max_uV=float(v),
        uncertainty_range_uV=[float(u_lo), float(u_hi)],
        bivariate_2d=dict(
            palette=enc,
            bins=int(bins),
            voltage_range_uV=[-float(v), float(v)],
            uncertainty_range_uV=[float(u_lo), float(u_hi)],
            empirical_support_mask=support_mask.astype(bool).tolist(),
            empirical_bin_counts=hist.astype(int).tolist(),
            n_empty_bins=int((~support_mask).sum()),
            n_total_bins=int(bins * bins),
        ),
        colour_distinctness_2d=cvd_2d,
        se_nonnegative_guard=_summarize_se_guard(clamp_records),
        n_maps=n_maps,
        size_mm=[W, H],
    )
    return fig, extra


def _render_marker_size(
    spec,
    comp,
    panels,
    lines,
    mean_topo,
    unc_topo,
    unc_cfg,
    info,
    sphere,
    topo_block_fn,
    map_hspace_fn,
    W,
    H,
    v_init,
    u_lo_init,
    u_hi_init,
    cmap,
    is_legacy,
    *,
    accessible: bool = False,
    active_style=None,
    panel_case: str | None = None,
):
    n, m = len(panels), len(lines)
    ring_col = active_style.ink if (active_style is not None and active_style.tone != "cool") else "black"
    label_mm, right_mm, top_mm, bottom_mm = 10.0, 5.0, 16.5, 17.0
    avail_h = max(25.0, H - top_mm - bottom_mm)
    avail_w = max(30.0, W - 26.0 - label_mm - right_mm - 15.0)
    nrow_t, ncol_t = topo_block_fn(m, n, W, H, cell_aspect=1.0, avail_w=avail_w, avail_h=avail_h)
    pos2d = _sensor_coords_2d(info, sphere)

    v_interp = shared_vmax(list(mean_topo.values()), info, sphere, TOPO["image_interp"])
    explicit_vlim = _resolve_vlim_uv(spec)
    if explicit_vlim is not None:
        if v_interp > explicit_vlim + 1e-9:
            sys.exit(
                f"ERROR: {comp.get('name', 'topo')}: vlim_uv ±{explicit_vlim:g} µV clips interpolated "
                f"topography peak {v_interp:.2f} µV; widen vlim_uv or omit it"
            )
        v = explicit_vlim
    else:
        v = max(v_init, v_interp)
    u_lo, u_hi = max(0.0, u_lo_init), max(1e-6, u_hi_init)

    def _build():
        nonlocal v
        fig, gs, main_w = _setup_topo_figure(W, H, n, label_mm, right_mm, top_mm, bottom_mm)
        levels = np.linspace(-v, v, TOPO["contours"] + 1)
        peak_v = 0.0
        n_maps = 0
        last_im = None
        d_min_pt = d_max_pt = geom_cap_pt = 0.0
        head_mm = min(main_w / max(ncol_t, 1), avail_h / max(n * nrow_t, 1))
        for r_i, (p, plabel) in enumerate(panels):
            sub = _panel_subgrid(fig, gs, r_i, nrow_t, ncol_t, H, map_hspace_fn, wspace=0.06, floor=0.3)
            for j, (l, lab) in enumerate(lines):
                tax = fig.add_subplot(sub[j // ncol_t, j % ncol_t])
                if j == 0:
                    _panel_letter(tax, r_i, case=panel_case)
                im, pv = _draw_mean_map(
                    ax=tax,
                    vec=mean_topo[p, l],
                    info=info,
                    sphere=sphere,
                    v=v,
                    cmap=cmap,
                    levels=levels,
                    is_legacy=is_legacy,
                    accessible=accessible,
                )
                last_im = im
                peak_v = max(peak_v, pv)
                diams_pt, d_min_pt, d_max_pt, geom_cap_pt = _marker_diameters_pt(
                    unc_topo[p, l], u_lo, u_hi, pos2d, sphere, head_mm, unc_cfg["max_marker_pt"]
                )
                lws = 0.7 + 0.8 * ((diams_pt - d_min_pt) / max(d_max_pt - d_min_pt, 1e-9))
                tax.scatter(
                    pos2d[:, 0],
                    pos2d[:, 1],
                    s=diams_pt**2,
                    facecolors="none",
                    edgecolors=ring_col,
                    linewidths=lws,
                    zorder=5,
                )
                tax.text(0.5, -0.04, lab, transform=tax.transAxes, ha="center", va="top", fontsize=6)
                n_maps += 1
            _finalize_panel_labels(fig, gs, r_i, plabel, comp, W, H)
        retry = peak_v > v + 1e-9
        if retry:
            if explicit_vlim is not None:
                plt.close(fig)
                sys.exit(
                    f"ERROR: {comp.get('name', 'topo')}: vlim_uv ±{explicit_vlim:g} µV clips interpolated "
                    f"topography peak {peak_v:.2f} µV; widen vlim_uv or omit it"
                )
            v = peak_v
        return fig, (gs, last_im, peak_v, n_maps, d_min_pt, d_max_pt, geom_cap_pt), retry

    fig, (gs, last_im, peak_v, n_maps, d_min_pt, d_max_pt, geom_cap_pt) = _run_peak_refit(_build)
    _add_voltage_colorbar(fig, gs, last_im, v, max_h=0.58, y_shift=0.02)

    # Bottom ring-size legend (5 steps from u_lo to u_hi)
    lax = fig.add_axes([0.12, 2.0 / H, 0.76, 6.5 / H])
    lax.axis("off")
    lax.set_xticks([])
    lax.set_yticks([])
    lax.set_xlim(0.0, 1.0)
    lax.set_ylim(0.0, 1.0)
    lax.text(0.01, 0.5, metric_label(unc_cfg), ha="left", va="center", fontsize=6, fontweight="bold")
    ref_vals = np.linspace(u_lo, u_hi, 5)
    ref_diams = d_min_pt + np.linspace(0.0, 1.0, 5) * (d_max_pt - d_min_pt)
    ref_lws = 0.7 + 0.8 * np.linspace(0.0, 1.0, 5)
    xs = np.linspace(0.28, 0.88, 5)
    lax.scatter(xs, np.full(5, 0.5), s=ref_diams**2, facecolors="none", edgecolors=ring_col, linewidths=ref_lws)
    for x0, val in zip(xs, ref_vals):
        lax.text(x0 + 0.025, 0.5, _fmt_num(float(val)), ha="left", va="center", fontsize=5.5)

    extra = dict(
        colour_limit_uV=float(v),
        sensor_max_uV=float(v_init),
        interpolated_max_uV=float(peak_v),
        uncertainty_range_uV=[float(u_lo), float(u_hi)],
        rule_l11_exception=True,
        marker_size_encoding=dict(
            diameter_pt_range=[round(float(d_min_pt), 2), round(float(d_max_pt), 2)],
            requested_max_pt=float(unc_cfg["max_marker_pt"]),
            anti_occlusion_geom_cap_pt=round(float(geom_cap_pt), 2),
        ),
        n_maps=n_maps,
        size_mm=[W, H],
    )
    return fig, extra


def _render_bounds(
    spec,
    comp,
    panels,
    lines,
    mean_topo,
    unc_topo,
    unc_cfg,
    info,
    sphere,
    topo_block_fn,
    map_hspace_fn,
    W,
    H,
    v_init,
    cmap,
    is_legacy,
    *,
    accessible: bool = False,
    panel_case: str | None = None,
):
    n, m = len(panels), len(lines)
    label_mm, right_mm, top_mm, bottom_mm = 10.0, 5.0, 16.5, 7.0
    avail_h = max(25.0, H - top_mm - bottom_mm)
    avail_w = max(30.0, W - 26.0 - label_mm - right_mm - 15.0)
    nrow_t, ncol_t = topo_block_fn(m, n, W, H, cell_aspect=1.08, avail_w=avail_w, avail_h=avail_h)
    lbl_mean, lbl_lo, lbl_hi = bound_labels(unc_cfg)

    # Sensor-first arithmetic: Mean - k*SE and Mean + k*SE BEFORE interpolation
    triplets = {}
    for key in mean_topo:
        m_vec = mean_topo[key]
        u_vec = unc_topo[key]
        triplets[key] = (m_vec, m_vec - u_vec, m_vec + u_vec)

    all_vecs = [vec for triple in triplets.values() for vec in triple]
    v_interp = shared_vmax(all_vecs, info, sphere, TOPO["image_interp"])
    explicit_vlim = _resolve_vlim_uv(spec)
    if explicit_vlim is not None:
        if v_interp > explicit_vlim + 1e-9:
            sys.exit(
                f"ERROR: {comp.get('name', 'topo')}: vlim_uv ±{explicit_vlim:g} µV clips interpolated "
                f"topography peak {v_interp:.2f} µV; widen vlim_uv or omit it"
            )
        v = explicit_vlim
    else:
        v = max(v_init, v_interp)

    def _build():
        nonlocal v
        fig, gs, _ = _setup_topo_figure(W, H, n, label_mm, right_mm, top_mm, bottom_mm)
        levels = np.linspace(-v, v, TOPO["contours"] + 1)
        peak_v = 0.0
        n_maps = 0
        last_im = None
        for r_i, (p, plabel) in enumerate(panels):
            sub = _panel_subgrid(fig, gs, r_i, nrow_t, ncol_t, H, map_hspace_fn, wspace=0.08, floor=0.32)
            for j, (l, lab) in enumerate(lines):
                # 2 rows x 4 cols: top head spans middle columns [1:3], bottom-left [0:2], bottom-right [2:4]
                tri = sub[j // ncol_t, j % ncol_t].subgridspec(2, 4, hspace=0.32, wspace=0.04)
                ax_m = fig.add_subplot(tri[0, 1:3])
                ax_lo = fig.add_subplot(tri[1, 0:2])
                ax_hi = fig.add_subplot(tri[1, 2:4])
                if j == 0:
                    from brainplot._style import format_panel_label

                    pos_row = gs[r_i, 1].get_position(fig)
                    fig.text(
                        pos_row.x0,
                        pos_row.y1,
                        format_panel_label(r_i, case=panel_case),
                        fontsize=8,
                        fontweight="bold",
                        va="top",
                        ha="right",
                    )
                m_vec, lo_vec, hi_vec = triplets[p, l]
                for ax_t, vec, tlab in (
                    (ax_m, m_vec, f"{lab} · {lbl_mean}" if m > 1 else lbl_mean),
                    (ax_lo, lo_vec, lbl_lo),
                    (ax_hi, hi_vec, lbl_hi),
                ):
                    im, pv = _draw_mean_map(
                        ax_t, vec, info, sphere, v, cmap, levels, is_legacy=is_legacy, accessible=accessible
                    )
                    last_im = im
                    peak_v = max(peak_v, pv)
                    ax_t.text(0.5, -0.04, tlab, transform=ax_t.transAxes, ha="center", va="top", fontsize=5.5)
                    n_maps += 1
            _finalize_panel_labels(fig, gs, r_i, plabel, comp, W, H)
        retry = peak_v > v + 1e-9
        if retry:
            if explicit_vlim is not None:
                plt.close(fig)
                sys.exit(
                    f"ERROR: {comp.get('name', 'topo')}: vlim_uv ±{explicit_vlim:g} µV clips interpolated "
                    f"topography peak {peak_v:.2f} µV; widen vlim_uv or omit it"
                )
            v = peak_v
        return fig, (gs, last_im, peak_v, n_maps), retry

    fig, (gs, last_im, peak_v, n_maps) = _run_peak_refit(_build)
    _add_voltage_colorbar(fig, gs, last_im, v, max_h=0.60, y_shift=0.0)

    extra = dict(
        colour_limit_uV=float(v),
        shared_vmax_uV=float(v),
        sensor_max_uV=float(v_init),
        interpolated_max_uV=float(peak_v),
        bounds_labels=[lbl_mean, lbl_lo, lbl_hi],
        n_maps=n_maps,
        size_mm=[W, H],
    )
    return fig, extra


def _render_hops(
    spec,
    comp,
    panels,
    lines,
    subj_topo,
    unc_cfg,
    info,
    sphere,
    topo_block_fn,
    map_hspace_fn,
    W,
    H,
    cmap,
    is_legacy,
    out_path,
    slide,
    *,
    accessible: bool = False,
    panel_case: str | None = None,
):
    # Preserve original deterministic group order from spec/data
    ordered_groups = []
    for p, _ in panels:
        for l, _ in lines:
            g = l if spec.get("overlay", "groups") == "groups" else p
            if g not in ordered_groups:
                ordered_groups.append(g)

    n_boot = unc_cfg["n_boot"]
    n_thumb = unc_cfg["n_thumb"]
    seed = unc_cfg["seed"]
    fps = unc_cfg["fps"]
    frames, hop_audit = bootstrap_whole_map_samples(
        subj_topo,
        n_boot=n_boot,
        seed=seed,
        overlay=spec.get("overlay", "groups"),
        groups=ordered_groups,
    )

    # Compute shared_vmax across all bootstrap frames via a single figure-free interpolator
    interp = TopomapGridInterpolator(info, sphere, TOPO["image_interp"])
    v_sensor = max(max(float(np.abs(arr).max()) for arr in frames.values()), 1e-6)
    v = v_sensor
    precomputed_grids = {}
    for key, arr in frames.items():
        glist = []
        for b in range(n_boot):
            grid, _, _ = interp.grid(arr[b])
            if np.ma.count(grid):
                v = max(v, float(np.ma.abs(grid).max()))
            glist.append(grid)
        precomputed_grids[key] = glist
    explicit_vlim = _resolve_vlim_uv(spec)
    if explicit_vlim is not None:
        if v > explicit_vlim + 1e-9:
            sys.exit(
                f"ERROR: {comp.get('name', 'topo')}: vlim_uv ±{explicit_vlim:g} µV clips interpolated "
                f"topography peak {v:.2f} µV; widen vlim_uv or omit it"
            )
        v = explicit_vlim

    n, m = len(panels), len(lines)
    label_mm, right_mm, top_mm, bottom_mm = 10.0, 5.0, 16.5, 9.0
    avail_h = max(25.0, H - top_mm - bottom_mm)
    avail_w = max(30.0, W - 26.0 - label_mm - right_mm - 15.0)

    # Thumbnail layout per cell: 1xN up to 3, 2x2 for 4, 2x3 for 5-6, 3x3/3x4 above
    if n_thumb <= 3:
        t_rows, t_cols = 1, n_thumb
    elif n_thumb == 4:
        t_rows, t_cols = 2, 2
    else:
        t_cols = 3 if n_thumb <= 6 else 4
        t_rows = -(-n_thumb // t_cols)
    cell_aspect = t_cols / max(t_rows, 1)
    nrow_t, ncol_t = topo_block_fn(m, n, W, H, cell_aspect=cell_aspect, avail_w=avail_w, avail_h=avail_h)

    thumb_idx = np.linspace(0, n_boot - 1, n_thumb, dtype=int)
    fig, gs, _ = _setup_topo_figure(W, H, n, label_mm, right_mm, top_mm, bottom_mm)
    levels = np.linspace(-v, v, TOPO["contours"] + 1)
    n_maps = 0
    last_im = None
    for r_i, (p, plabel) in enumerate(panels):
        sub = _panel_subgrid(fig, gs, r_i, nrow_t, ncol_t, H, map_hspace_fn, wspace=0.08, floor=0.30)
        for j, (l, lab) in enumerate(lines):
            tgrid = sub[j // ncol_t, j % ncol_t].subgridspec(t_rows, t_cols, wspace=0.04, hspace=0.22)
            for k_i, b_idx in enumerate(thumb_idx):
                tax = fig.add_subplot(tgrid[k_i // t_cols, k_i % t_cols])
                if j == 0 and k_i == 0:
                    _panel_letter(tax, r_i, case=panel_case)
                im, _ = _draw_mean_map(
                    tax, frames[p, l][b_idx], info, sphere, v, cmap, levels, is_legacy=is_legacy, accessible=accessible
                )
                last_im = im
                prefix = f"{lab} " if m > 1 else ""
                tax.text(
                    0.5,
                    -0.04,
                    f"{prefix}#{int(b_idx) + 1}",
                    transform=tax.transAxes,
                    ha="center",
                    va="top",
                    fontsize=5.2,
                )
                n_maps += 1
        _finalize_panel_labels(fig, gs, r_i, plabel, comp, W, H)

    _add_voltage_colorbar(fig, gs, last_im, v, max_h=0.60, y_shift=0.0)
    fig.text(
        0.5,
        1.5 / H,
        f"HOPs: Subject-resampled mean maps; {n_thumb}/{n_boot} bootstrap draws (seed={seed})",
        ha="center",
        va="bottom",
        fontsize=5.5,
    )

    # Render animations (.gif / .mp4) if out_path is supplied
    anim_files = []
    if out_path is not None:
        anim_files = _write_hops_animations(
            comp,
            panels,
            lines,
            frames,
            info,
            sphere,
            v,
            cmap,
            levels,
            topo_block_fn,
            map_hspace_fn,
            W,
            H,
            n_boot,
            fps,
            seed,
            unc_cfg,
            out_path,
            is_legacy,
            slide,
            interp=interp,
            precomputed_grids=precomputed_grids,
            accessible=accessible,
            panel_case=panel_case,
        )

    extra = dict(
        colour_limit_uV=float(v),
        shared_vmax_uV=float(v),
        sensor_max_uV=float(v_sensor),
        interpolated_max_uV=float(v),
        hops=dict(
            **hop_audit,
            n_thumb=int(n_thumb),
            thumb_draw_indices=[int(i) for i in thumb_idx],
            fps=float(fps),
            animations=[str(p) for p in anim_files],
        ),
        n_maps=n_maps,
        size_mm=[W, H],
    )
    return fig, extra


def _write_hops_animations(
    comp,
    panels,
    lines,
    frames,
    info,
    sphere,
    v,
    cmap,
    levels,
    topo_block_fn,
    map_hspace_fn,
    W,
    H,
    n_boot,
    fps,
    seed,
    unc_cfg,
    out_path,
    is_legacy,
    slide,
    *,
    interp: TopomapGridInterpolator | None = None,
    precomputed_grids: dict | None = None,
    accessible: bool = False,
    panel_case: str | None = None,
) -> list[Path]:
    from PIL import Image

    if interp is None:
        interp = TopomapGridInterpolator(info, sphere, TOPO["image_interp"])

    n, m = len(panels), len(lines)
    label_mm, right_mm, top_mm, bottom_mm = 10.0, 5.0, 16.5, 9.0
    avail_h = max(25.0, H - top_mm - bottom_mm)
    avail_w = max(30.0, W - 26.0 - label_mm - right_mm - 15.0)
    nrow_t, ncol_t = topo_block_fn(m, n, W, H, cell_aspect=1.0, avail_w=avail_w, avail_h=avail_h)

    scale = slide["scale"] if slide else 1.0
    dpi = 150 * scale
    fig, gs, _ = _setup_topo_figure(W, H, n, label_mm, right_mm, top_mm, bottom_mm)
    fig.set_dpi(dpi)
    ax_slots = []
    last_im = None
    for r_i, (p, plabel) in enumerate(panels):
        sub = _panel_subgrid(fig, gs, r_i, nrow_t, ncol_t, H, map_hspace_fn, wspace=0.06, floor=0.3)
        for j, (l, lab) in enumerate(lines):
            tax = fig.add_subplot(sub[j // ncol_t, j % ncol_t])
            if j == 0:
                _panel_letter(tax, r_i, case=panel_case)
            im, cn = draw_topomap(
                frames[p, l][0],
                info,
                axes=tax,
                show=False,
                cmap=cmap,
                vlim=(-v, v),
                contours=levels,
                sensors=False,
                extrapolate=TOPO["extrapolate"],
                image_interp=TOPO["image_interp"],
                sphere=sphere,
                legacy=is_legacy,
                mask_params=dict(markeredgewidth=0.3),
            )
            if accessible and cn is not None and hasattr(cn, "set_linewidth"):
                cn.set_linewidth(0.55)
            tax.text(0.5, -0.04, lab, transform=tax.transAxes, ha="center", va="top", fontsize=6)
            last_im = im
            ax_slots.append((tax, im, [cn], p, l))
        _finalize_panel_labels(fig, gs, r_i, plabel, comp, W, H)

    _add_voltage_colorbar(fig, gs, last_im, v, max_h=0.60, y_shift=0.0)
    footer = fig.text(
        0.5,
        1.5 / H,
        f"HOPs: Subject-resampled mean maps; draw 1/{n_boot} (seed={seed})",
        ha="center",
        va="bottom",
        fontsize=6,
    )

    # Render each frame's RGBA buffer ONCE by updating image & contours in place (no tax.clear())
    rendered_frames: list[np.ndarray] = []
    for frame_idx in range(n_boot):
        if frame_idx > 0:
            for tax, im, cn_box, p, l in ax_slots:
                grid = (
                    precomputed_grids[p, l][frame_idx]
                    if precomputed_grids is not None
                    else interp.grid(frames[p, l][frame_idx])[0]
                )
                im.set_data(grid)
                if cn_box[0] is not None:
                    cn_box[0].remove()
                    cn_box[0] = None
                if np.ma.count(grid):
                    cn = tax.contour(
                        interp.Xi,
                        interp.Yi,
                        grid,
                        levels=levels,
                        colors="k",
                        linewidths=0.55 if accessible else 0.15,
                        zorder=im.get_zorder() + 0.5,
                    )
                    clip = im.get_clip_path()
                    if clip is not None:
                        cn.set_clip_path(clip)
                    cn_box[0] = cn
            footer.set_text(f"HOPs: Subject-resampled mean maps; draw {frame_idx + 1}/{n_boot} (seed={seed})")
        fig.canvas.draw()
        rendered_frames.append(np.asarray(fig.canvas.buffer_rgba()).copy())
    plt.close(fig)

    written = []
    for fmt in unc_cfg["formats"]:
        dest = Path(f"{out_path}.{fmt}")
        if fmt == "gif":
            pil_frames = [Image.fromarray(arr).convert("RGB") for arr in rendered_frames]
            pil_frames[0].save(
                dest,
                save_all=True,
                append_images=pil_frames[1:],
                duration=max(1, int(round(1000.0 / fps))),
                loop=0,
            )
        else:
            if not animation.writers.is_available("ffmpeg"):
                print(f"WARNING: ffmpeg not installed; skipping {dest.name}")
                continue
            fh, fw = rendered_frames[0].shape[:2]
            mfig = plt.figure(figsize=(fw / dpi, fh / dpi), dpi=dpi)
            max_ax = mfig.add_axes([0, 0, 1, 1])
            max_ax.axis("off")
            mim = max_ax.imshow(rendered_frames[0])
            writer = animation.FFMpegWriter(
                fps=fps,
                codec="libx264",
                extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"],
            )
            with writer.saving(mfig, str(dest), dpi=dpi):
                for arr in rendered_frames:
                    mim.set_data(arr)
                    writer.grab_frame()
            plt.close(mfig)
        written.append(dest)
    return written
