"""Offscreen 3-D cortical surface renderer for ``bp.source.cortex``.

Implements an offscreen PyVista cortical surface rendering pipeline with:
- Lazy ``pyvista`` import (never imported at ``brainplot`` package import time)
- Pure PyVista offscreen rendering (no Qt / ``pyvistaqt`` dependency)
- Transparent-below-threshold colormap revealing grey cortex below ``fmin``
- Tight white-margin cropping and blank-render validation
- Automatic ``pyvista.Plotter`` cleanup in ``finally`` / context manager
- Matplotlib Figure / SubFigure / Axes composition compatible with ``Display`` and QA
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .._house import ERP_CMAP, MM
from .._inputs import check_time_inside
from .._parts import size_in
from ._axes import apply_style, house_font, style_colorbar

__all__ = [
    "BrainRenderer",
    "plot_source_3d",
    "signed_threshold_cmap",
    "threshold_cmap",
]

_VALID_HEMIS = ("both", "lh", "rh")
_VALID_VIEWS = ("lateral", "medial", "dorsal", "ventral")
_VALID_SURFACES = ("inflated", "pial")


@lru_cache(maxsize=8)
def _threshold_cmap(cmap_name: str):
    """Match MNE ``_linearize_map``: alpha ramps 0 -> 1 from fmin (0) to fmid (0.5), then stays 1."""
    import matplotlib
    import matplotlib.colors

    interp_to = np.linspace(0.0, 1.0, 256)
    ctrl_norm = (0.0, 0.5, 1.0)
    lut = np.array(matplotlib.colormaps[cmap_name](interp_to))
    lut[:, 3] = np.interp(interp_to, ctrl_norm, (0.0, 1.0, 1.0))
    return matplotlib.colors.ListedColormap(lut)


def threshold_cmap(cmap_name: str = "hot"):
    """Return a colormap whose alpha ramps from 0 at ``fmin`` to 1 at ``fmid`` (matching MNE)."""
    return _threshold_cmap(str(cmap_name))


def signed_threshold_cmap(cmap_name: str, fmin: float, fmax: float):
    """Diverging colormap over ``[-fmax, fmax]`` matching MNE ``_linearize_map`` transparency."""
    import matplotlib
    import matplotlib.colors

    fmid = 0.5 * (float(fmin) + float(fmax))
    scale_pts = np.array([float(fmin), fmid, float(fmax)], dtype=float)
    ctrl_norm = np.concatenate([-scale_pts[::-1] / scale_pts[2], [0.0], scale_pts / scale_pts[2]]) / 2.0 + 0.5
    linear_norm = [0.0, 0.25, 0.5, 0.5, 0.5, 0.75, 1.0]
    trans_norm = [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0]
    interp_to = np.linspace(0.0, 1.0, 256)
    lut = np.array(matplotlib.colormaps[cmap_name](np.interp(interp_to, ctrl_norm, linear_norm)))
    lut[:, 3] = np.interp(interp_to, ctrl_norm, trans_norm)
    return matplotlib.colors.ListedColormap(lut)


def _require_pyvista():
    try:
        import pyvista  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise ImportError(
            "3-D cortical surface plotting requires pyvista (install with `pip install brainplot[source]`)."
        ) from exc
    return pyvista


def _resolve_subjects_dir(subjects_dir: str | os.PathLike[str] | None, *, subject: str = "fsaverage") -> Path:
    """Resolve and validate the FreeSurfer subjects directory containing *subject*."""
    candidates: list[Path] = []
    if subjects_dir is not None:
        candidates.append(Path(subjects_dir).expanduser())
    else:
        env_dir = os.environ.get("SUBJECTS_DIR")
        if env_dir:
            candidates.append(Path(env_dir).expanduser())
        try:
            import mne

            cfg_dir = mne.get_config("SUBJECTS_DIR")
            if cfg_dir:
                candidates.append(Path(cfg_dir).expanduser())
        except Exception:
            pass
        candidates.append(Path.home() / "mne_data" / "MNE-fsaverage-data")

    for cand in candidates:
        resolved = cand.resolve()
        if (resolved / subject).is_dir():
            return resolved

    searched = ", ".join(str(c) for c in candidates) if candidates else "<none>"
    raise FileNotFoundError(
        f"FreeSurfer subject {subject!r} not found (searched: {searched}). "
        'Fetch fsaverage with `python -c "import mne; mne.datasets.fetch_fsaverage()"` '
        "or pass subjects_dir=<path>."
    )


def _crop_and_validate_screenshot(
    raw_img: np.ndarray,
    *,
    label: str = "brain",
    min_foreground_fraction: float = 0.10,
) -> np.ndarray:
    """Validate that a rendered cortical screenshot is non-blank and crop white margins tightly."""
    arr = np.asarray(raw_img)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4) or arr.size == 0:
        raise RuntimeError(f"Invalid 3-D cortical screenshot shape for {label}: {arr.shape}.")

    rgb = arr[..., :3]
    is_float = np.issubdtype(rgb.dtype, np.floating)
    rgb_f = rgb.astype(np.float64) if is_float else rgb.astype(np.float64) / 255.0
    rgb_range = float(np.max(rgb_f) - np.min(rgb_f))
    rgb_std = float(np.std(rgb_f))
    if rgb_range < 1e-2 or rgb_std < 1e-3:
        raise RuntimeError(
            f"Blank 3-D cortical brain render detected for {label} "
            f"(uniform frame: std={rgb_std:.4f}, range={rgb_range:.4f})."
        )

    thresh = 0.995 if is_float else 254
    mask = ~np.all(rgb >= thresh, axis=-1)
    fg_frac = float(np.mean(mask))
    if fg_frac < float(min_foreground_fraction):
        raise RuntimeError(
            f"Blank 3-D cortical brain render detected for {label} "
            f"(non-background fraction {fg_frac:.3f} < {min_foreground_fraction:.2f})."
        )

    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    r0, r1 = int(rows[0]), int(rows[-1])
    c0, c1 = int(cols[0]), int(cols[-1])
    return arr[r0 : r1 + 1, c0 : c1 + 1]


def _smooth_vertex_values(
    values: np.ndarray,
    vertices: np.ndarray,
    n_verts: int,
    adj: Any,
    *,
    smoothing_steps: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Smooth sparse vertex values onto the full cortical mesh without attenuating amplitude."""
    from scipy import sparse

    verts = np.asarray(vertices, dtype=np.int64).ravel()
    vals = np.asarray(values, dtype=np.float64).ravel()
    if verts.size != vals.size:
        raise ValueError(f"vertices length ({verts.size}) does not match values length ({vals.size}).")

    valid = (verts >= 0) & (verts < n_verts) & np.isfinite(vals)
    data_vec = np.zeros(n_verts, dtype=np.float64)
    active = np.zeros(n_verts, dtype=np.float64)
    if not np.any(valid):
        return data_vec, active > 0.0

    data_vec[verts[valid]] = vals[valid]
    active[verts[valid]] = 1.0

    adj_with_self = (adj + sparse.eye(n_verts, format="csr")).tocsr()
    for _ in range(int(smoothing_steps)):
        counts = np.asarray(adj_with_self @ active, dtype=np.float64)
        sums = np.asarray(adj_with_self @ data_vec, dtype=np.float64)
        nz = counts > 0.0
        next_data = np.zeros(n_verts, dtype=np.float64)
        next_data[nz] = sums[nz] / counts[nz]
        data_vec = next_data
        active = nz.astype(np.float64)

    return data_vec, active > 0.0


def _camera_vectors(hemi: str, view: str) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return (direction_from_center, viewup) unit vectors in FreeSurfer RAS coordinates."""
    if view == "lateral":
        direction = (-1.0, 0.0, 0.0) if hemi == "lh" else (1.0, 0.0, 0.0)
        return direction, (0.0, 0.0, 1.0)
    if view == "medial":
        direction = (1.0, 0.0, 0.0) if hemi == "lh" else (-1.0, 0.0, 0.0)
        return direction, (0.0, 0.0, 1.0)
    if view == "dorsal":
        return (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)
    if view == "ventral":
        return (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)
    raise ValueError(f"Unsupported cortical view {view!r}; expected one of {_VALID_VIEWS}.")


class BrainRenderer:
    """Offscreen PyVista cortical surface renderer with guaranteed resource cleanup."""

    def __init__(
        self,
        subjects_dir: str | os.PathLike[str],
        *,
        subject: str = "fsaverage",
        surface: str = "inflated",
        cmap_name: str = "hot",
        size: int = 800,
        signed: bool = False,
    ) -> None:
        pv = _require_pyvista()
        pv.OFF_SCREEN = True
        self.subjects_dir = str(subjects_dir)
        self.subject = str(subject)
        self.surface = str(surface)
        self.cmap_name = str(cmap_name)
        self.size = int(size)
        self.signed = bool(signed)
        self._pv = pv
        self._surfaces: dict[str, tuple[Any, np.ndarray, Any]] = {}
        self._plotters: list[Any] = []

    def __enter__(self) -> BrainRenderer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        self.close()
        return False

    def close(self) -> None:
        plotters = getattr(self, "_plotters", None)
        if plotters:
            items = list(plotters)
            plotters.clear()
            first_err: Exception | None = None
            for pl in items:
                try:
                    pl.close()
                except Exception as exc:
                    if first_err is None:
                        first_err = exc
            if first_err is not None:
                raise first_err
        surfaces = getattr(self, "_surfaces", None)
        if surfaces:
            surfaces.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _load_surface(self, hemi: str) -> tuple[Any, np.ndarray, Any]:
        cached = self._surfaces.get(hemi)
        if cached is not None:
            return cached

        import mne

        surf_dir = Path(self.subjects_dir) / self.subject / "surf"
        surf_path = surf_dir / f"{hemi}.{self.surface}"
        if not surf_path.is_file():
            raise FileNotFoundError(
                f"FreeSurfer surface mesh not found: {surf_path}. "
                'Fetch fsaverage with `python -c "import mne; mne.datasets.fetch_fsaverage()"` '
                "or pass subjects_dir=<path>."
            )

        coords, faces = mne.read_surface(surf_path)
        n_verts = coords.shape[0]
        pv_faces = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
        mesh = self._pv.PolyData(np.asarray(coords, dtype=np.float32), pv_faces)
        adj = mne.surface.mesh_edges(faces).tocsr()

        curv_path = surf_dir / f"{hemi}.curv"
        if curv_path.is_file():
            curv = mne.surface.read_curvature(curv_path, binary=False)
            # Match MNE low_contrast cortex shading (gyri lighter, sulci darker)
            base_gray = np.where(np.asarray(curv) < 0.0, 0.78, 0.58).astype(np.float32)
        else:
            base_gray = np.full(n_verts, 0.72, dtype=np.float32)
        base_rgb = np.repeat(base_gray[:, None], 3, axis=1)

        entry = (mesh, base_rgb, adj)
        self._surfaces[hemi] = entry
        return entry

    def render(
        self,
        hemi: str,
        values: np.ndarray,
        vertices: np.ndarray,
        *,
        fmin: float,
        fmid: float,
        fmax: float,
        view: str = "lateral",
        label: str | None = None,
    ) -> np.ndarray:
        """Render one hemisphere/view offscreen and return the tightly cropped RGB(A) image."""
        _ = fmid  # retained for signature compatibility with plot_source_3d / mocks
        base_mesh, base_rgb, adj = self._load_surface(hemi)
        n_verts = base_mesh.n_points

        smoothed, active_mask = _smooth_vertex_values(
            values,
            vertices,
            n_verts,
            adj,
            smoothing_steps=10,
        )

        if self.signed:
            cmap = signed_threshold_cmap(self.cmap_name, float(fmin), float(fmax))
            shown = np.where(active_mask & np.isfinite(smoothed), smoothed, 0.0)
            t = np.clip(0.5 + 0.5 * shown / float(fmax), 0.0, 1.0)
        else:
            cmap = threshold_cmap(self.cmap_name)
            denom = max(float(fmax) - float(fmin), 1e-12)
            t = np.zeros(n_verts, dtype=np.float64)
            above = active_mask & np.isfinite(smoothed) & (smoothed > float(fmin))
            if np.any(above):
                t[above] = np.clip((smoothed[above] - float(fmin)) / denom, 0.0, 1.0)

        rgba = cmap(t)
        alpha = rgba[:, 3:4]
        rgb = (1.0 - alpha) * base_rgb + alpha * rgba[:, :3]
        rgb_u8 = np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)

        mesh = base_mesh.copy(deep=False)
        mesh.point_data["colors"] = rgb_u8

        pl = self._pv.Plotter(off_screen=True, window_size=(self.size, self.size))
        self._plotters.append(pl)
        try:
            pl.set_background("white")
            pl.add_mesh(mesh, scalars="colors", rgb=True, smooth_shading=True, show_scalar_bar=False)
            center = np.asarray(mesh.center, dtype=float)
            bounds = mesh.bounds
            span = max(bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4], 1.0)
            direction, viewup = _camera_vectors(hemi, view)
            cam_pos = center + np.asarray(direction, dtype=float) * (2.6 * span)
            pl.camera_position = [tuple(cam_pos), tuple(center), viewup]
            pl.reset_camera()
            raw_img = pl.screenshot(return_img=True)
        finally:
            try:
                pl.close()
            finally:
                if pl in self._plotters:
                    self._plotters.remove(pl)

        return _crop_and_validate_screenshot(raw_img, label=label or f"{hemi}/{view}")


def _extract_stc_hemi_values(
    stc: Any,
    *,
    time: float | None = None,
    windows: Any = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], str]:
    """Extract per-hemisphere 1-D vertex values and vertex indices from an ``mne.SourceEstimate``."""
    from .._masks import normalize_windows

    if not (hasattr(stc, "vertices") and hasattr(stc, "data") and hasattr(stc, "times")):
        raise TypeError(
            "3-D cortical plotting requires an mne.SourceEstimate with 'vertices', 'data', and 'times' attributes."
        )
    if time is not None and windows is not None:
        raise ValueError("Specify either 'time' or 'windows', not both.")

    times = np.asarray(stc.times, dtype=float)
    data = np.asarray(stc.data, dtype=float)
    if data.ndim != 2 or data.shape[1] != times.size:
        raise ValueError(f"SourceEstimate data shape {data.shape} does not match times length {times.size}.")

    if windows is not None:
        win_list = normalize_windows(windows)
        if not win_list or len(win_list) != 1:
            raise ValueError("windows must be one (tmin, tmax) pair in seconds.")
        tmin, tmax = float(win_list[0][0]), float(win_list[0][1])
        if not np.isfinite([tmin, tmax]).all() or tmin > tmax:
            raise ValueError("windows must be a finite (tmin, tmax) pair in seconds with tmin <= tmax.")
        sel = (times >= tmin) & (times <= tmax)
        if not np.any(sel):
            raise ValueError(f"windows ({tmin}, {tmax}) s contains no samples in stc.times.")
        vec = data[:, sel].mean(axis=1)
        time_label = f"{tmin * 1000:g}–{tmax * 1000:g} ms"
    elif time is not None:
        t_req = float(time)
        if not np.isfinite(t_req):
            raise ValueError("time must be a finite float in seconds.")
        check_time_inside(t_req, times)
        idx = int(np.argmin(np.abs(times - t_req)))
        vec = data[:, idx]
        time_label = f"{times[idx] * 1000:g} ms"
    else:
        # Default: peak RMS timepoint
        rms = np.sqrt(np.mean(data**2, axis=0))
        idx = int(np.argmax(rms))
        vec = data[:, idx]
        time_label = f"{times[idx] * 1000:g} ms"

    lh_verts = np.asarray(stc.vertices[0])
    rh_verts = np.asarray(stc.vertices[1])
    n_lh = lh_verts.size
    if n_lh + rh_verts.size != vec.size:
        raise ValueError(f"The source estimate has {vec.size} rows of data but {n_lh + rh_verts.size} vertices.")
    lh_vals = vec[:n_lh]
    rh_vals = vec[n_lh : n_lh + rh_verts.size]
    return {"lh": lh_vals, "rh": rh_vals}, {"lh": lh_verts, "rh": rh_verts}, time_label


def _compute_clim(
    values_by_hemi: dict[str, np.ndarray],
    hemis: Sequence[str],
    *,
    threshold_pct: float = 90.0,
    max_pct: float = 99.5,
) -> tuple[float, float, float]:
    """Compute (fmin, fmid, fmax) from percentiles across active hemispheres."""
    if not (0.0 <= threshold_pct < max_pct <= 100.0):
        raise ValueError("Require 0 <= threshold_pct < max_pct <= 100.")
    pooled = np.concatenate([np.asarray(values_by_hemi[h], dtype=float).ravel() for h in hemis])
    finite = pooled[np.isfinite(pooled)]
    if finite.size == 0:
        raise ValueError("SourceEstimate contains no finite values.")
    mag = np.abs(finite)
    fmin = float(np.percentile(mag, threshold_pct))
    fmax = float(np.percentile(mag, max_pct))
    if fmax <= fmin:
        peak = float(np.max(mag))
        if peak <= 0.0:
            fmin, fmax = 0.0, 1.0
        else:
            fmin = peak * 0.5
            fmax = peak
    fmid = 0.5 * (fmin + fmax)
    return fmin, fmid, fmax


def _pad_and_hstack(images: Sequence[np.ndarray], *, gap_px: int = 16) -> np.ndarray:
    """Horizontally concatenate RGB/RGBA images on a white background for single-Axes embedding."""
    rgb_imgs = [img[..., :3] for img in images]
    max_h = max(im.shape[0] for im in rgb_imgs)
    dtype = rgb_imgs[0].dtype
    bg_val = 255 if np.issubdtype(dtype, np.integer) else 1.0
    padded: list[np.ndarray] = []
    for i, im in enumerate(rgb_imgs):
        h, w, c = im.shape
        canvas = np.full((max_h, w, c), bg_val, dtype=dtype)
        y0 = (max_h - h) // 2
        canvas[y0 : y0 + h, :, :] = im
        padded.append(canvas)
        if i < len(rgb_imgs) - 1:
            padded.append(np.full((max_h, gap_px, c), bg_val, dtype=dtype))
    return np.concatenate(padded, axis=1)


_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _format_cortex_colorbar_ticks(
    fmin: float, fmid: float, fmax: float, signed: bool, colorbar_label: str
) -> tuple[tuple[float, ...], list[str], str]:
    ticks = (-fmax, 0.0, fmax) if signed else (fmin, fmid, fmax)
    exp = int(np.floor(np.log10(fmax))) if fmax > 0 else 0
    if abs(exp) >= 3:
        scale, power = 10.0**exp, f"×10{str(exp).translate(_SUPERSCRIPT)}"
        return (
            ticks,
            [f"{v / scale:.2g}".replace("-", "−") for v in ticks],
            f"{colorbar_label} ({power})" if colorbar_label else power,
        )
    return ticks, [f"{v:.3g}".replace("-", "−") for v in ticks], colorbar_label


def plot_source_3d(
    data: Any,
    *,
    hemi: str = "both",
    views: str | Sequence[str] = "lateral",
    surface: str = "inflated",
    time: float | None = None,
    windows: tuple[float, float] | Sequence[tuple[float, float]] | None = None,
    threshold_pct: float = 90.0,
    max_pct: float = 99.5,
    cmap: str | None = None,
    signed: bool = False,
    subjects_dir: str | os.PathLike[str] | None = None,
    subject: str | None = None,
    size: int = 800,
    colorbar_label: str = "Source amplitude",
    vlim: tuple[float, float] | None = None,
    ax: Any = None,
    cax: Any = None,
    subfig: Any = None,
    style: Any = None,
    renderer: Any = None,
) -> Any:
    """Render 3-D cortical source activation maps offscreen and compose them into a Matplotlib Figure.

    Parameters
    ----------
    data : mne.SourceEstimate
        Cortical source estimate (typically on ``fsaverage``).
    hemi : {'both', 'lh', 'rh'}, default 'both'
        Hemisphere(s) to render.
    views : str or sequence of {'lateral', 'medial', 'dorsal', 'ventral'}, default 'lateral'
        Cortical view(s) to capture per hemisphere.
    surface : {'inflated', 'pial'}, default 'inflated'
        FreeSurfer surface mesh.
    time : float | None, optional
        Single timepoint in seconds to plot.
    windows : tuple of (float, float) | None, optional
        Time window ``(tmin, tmax)`` in seconds to average.
    threshold_pct : float, default 90.0
        Percentile for ``fmin`` below which the cortex remains grey.
    max_pct : float, default 99.5
        Percentile for ``fmax`` (upper limit of the colormap).
    cmap : str | None, optional
        Matplotlib colormap name; ``'hot'`` by default, ``'RdBu_r'`` with ``signed=True``.
    signed : bool, default False
        Colour both directions (t values, differences): ``|value| <= fmin`` stays grey and the scale is ``±fmax``.
        Without it negative values are not drawn.
    subjects_dir : str | Path | None, optional
        FreeSurfer ``SUBJECTS_DIR`` containing *subject*.
    subject : str | None, optional
        FreeSurfer subject name (defaults to ``data.subject`` or ``'fsaverage'``).
    size : int, default 800
        Offscreen screenshot resolution in pixels.
    colorbar_label : str, default 'Source amplitude'
        Label for the horizontal colorbar.
    vlim : tuple of (float, float) | None, optional
        Fixed ``(fmin, fmax)``, so several windows or conditions share one scale. Overrides both percentiles.
    ax, cax, subfig : matplotlib containers, optional
        Optional target containers for composition inside ``bp.mosaic``.
    style : str | Style | None, optional
        Optional style override.
    renderer : BrainRenderer | None, optional
        Internal hook for injecting a mock renderer in unit tests.

    Returns
    -------
    matplotlib.axes.Axes
        Primary Axes of the composed cortical figure.
    """
    if hemi not in _VALID_HEMIS:
        raise ValueError(f"hemi must be one of {_VALID_HEMIS}; got {hemi!r}.")
    if surface not in _VALID_SURFACES:
        raise ValueError(f"surface must be one of {_VALID_SURFACES}; got {surface!r}.")
    view_list = [views] if isinstance(views, str) else list(views)
    if not view_list or any(v not in _VALID_VIEWS for v in view_list):
        raise ValueError(f"views must be one or more of {_VALID_VIEWS}; got {views!r}.")
    if ax is not None and subfig is not None:
        raise ValueError("Cannot specify both 'ax' and 'subfig'.")

    hemis = ["lh", "rh"] if hemi == "both" else [hemi]
    values_by_hemi, verts_by_hemi, _time_label = _extract_stc_hemi_values(data, time=time, windows=windows)
    fmin, fmid, fmax = _compute_clim(values_by_hemi, hemis, threshold_pct=threshold_pct, max_pct=max_pct)
    if vlim is not None:
        fmin, fmax = map(float, vlim)
        if not fmin < fmax:
            raise ValueError(f"vlim must be (fmin, fmax) with fmin < fmax; got {vlim!r}.")
        fmid = 0.5 * (fmin + fmax)
    if signed and not 0 <= fmin < fmax:
        raise ValueError(f"signed maps need 0 <= fmin < fmax; got ({fmin}, {fmax}).")
    cmap = cmap or (ERP_CMAP if signed else "hot")
    if not signed and any((np.asarray(values_by_hemi[h]) < -abs(fmin)).any() for h in hemis):
        warnings.warn(
            "Source map has negative values beyond fmin that are not drawn; pass signed=True.",
            UserWarning,
            stacklevel=2,
        )
    resolved_subject = str(subject or getattr(data, "subject", None) or "fsaverage")

    # Render hemisphere x view images offscreen, always closing Brain instances in finally
    panels: list[tuple[str, str, np.ndarray]] = []
    if renderer is not None:
        for view in view_list:
            for h in hemis:
                img = renderer.render(
                    h,
                    values_by_hemi[h],
                    verts_by_hemi[h],
                    fmin=fmin,
                    fmid=fmid,
                    fmax=fmax,
                    view=view,
                    label=f"{h}/{view}",
                )
                panels.append((h, view, img))
    else:
        _require_pyvista()
        s_dir = _resolve_subjects_dir(subjects_dir, subject=resolved_subject)
        with BrainRenderer(
            s_dir, subject=resolved_subject, surface=surface, cmap_name=cmap, size=size, signed=signed
        ) as br:
            for view in view_list:
                for h in hemis:
                    img = br.render(
                        h,
                        values_by_hemi[h],
                        verts_by_hemi[h],
                        fmin=fmin,
                        fmid=fmid,
                        fmax=fmax,
                        view=view,
                        label=f"{h}/{view}",
                    )
                    panels.append((h, view, img))

    import matplotlib.cm as cm
    import matplotlib.colors as mcolors
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure, SubFigure

    from .._style import resolve_style

    active = resolve_style(style)
    lo = -fmax if signed else fmin
    norm = mcolors.Normalize(vmin=lo, vmax=fmax)
    bar_cmap = signed_threshold_cmap(cmap, fmin, fmax) if signed else threshold_cmap(cmap)
    sm = cm.ScalarMappable(norm=norm, cmap=bar_cmap)
    sm.set_array([])

    # Single-Axes embedding (e.g. inside bp.mosaic)
    if ax is not None:
        combined = _pad_and_hstack([im for _, _, im in panels])
        ax.imshow(combined)
        ax.set_xticks([])
        ax.set_yticks([])
        for side in ("left", "bottom", "top", "right"):
            ax.spines[side].set_visible(False)
        ax._brainplot_mappable = sm
        if cax is not None:
            cb = ax.figure.colorbar(sm, cax=cax)
            style_colorbar(cb, vlim=(lo, fmax), label=colorbar_label)
        return ax

    n_cols = len(panels)
    if subfig is not None:
        if not isinstance(subfig, SubFigure):
            raise TypeError("subfig must be a matplotlib.figure.SubFigure.")
        container = subfig
        root_fig = subfig.figure
    else:
        fig_w_mm = max(72.0, 38.0 * n_cols + 16.0)
        fig_h_mm = 52.0
        size = size_in((fig_w_mm * MM, fig_h_mm * MM))
        root_fig = Figure(figsize=size, dpi=150, facecolor=active.facecolor)
        FigureCanvasAgg(root_fig)
        container = root_fig

    gs = container.add_gridspec(
        2,
        n_cols,
        height_ratios=[1.0, 0.08],
        hspace=0.18,
        wspace=0.08,
        left=0.04,
        right=0.96,
        top=0.86,
        bottom=0.16,
    )

    img_axes = []
    for idx, (h, view, im_arr) in enumerate(panels):
        ax_i = container.add_subplot(gs[0, idx])
        apply_style(ax_i, style)
        ax_i.imshow(im_arr)
        ax_i.set_xticks([])
        ax_i.set_yticks([])
        for side in ("left", "bottom", "top", "right"):
            ax_i.spines[side].set_visible(False)
        hdr = "L" if h == "lh" else "R"
        if len(view_list) > 1:
            hdr = f"{hdr} ({view})"
        ax_i.set_title(hdr, fontproperties=house_font(7.5), color=active.ink, pad=3)
        img_axes.append(ax_i)

    cbar_ax = cax if cax is not None else container.add_subplot(gs[1, :])
    if cax is None:
        box = cbar_ax.get_position()
        cbar_ax.set_position([box.x0 + 0.34 * box.width, box.y0, 0.32 * box.width, box.height * 0.8])
    cb = root_fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    ticks, tick_labels, use_label = _format_cortex_colorbar_ticks(fmin, fmid, fmax, signed, colorbar_label)
    cb.set_ticks(ticks)
    cb.set_ticklabels(tick_labels)
    cb.outline.set_linewidth(0.5)
    cb.outline.set_edgecolor(active.ink)
    cb.ax.tick_params(labelsize=6.5, length=2.0, width=0.5, colors=active.ink)
    for lbl in cb.ax.get_xticklabels():
        lbl.set_fontproperties(house_font(6.5))
    cb.set_label(use_label, fontproperties=house_font(7.0), color=active.ink, labelpad=2)

    root_fig._brainplot_provenance = {
        "steps": [
            {
                "step": "source_3d_cortical",
                "status": "applied",
                "params": {
                    "subject": resolved_subject,
                    "surface": surface,
                    "hemi": hemi,
                    "views": view_list,
                    "fmin": round(fmin, 4),
                    "fmid": round(fmid, 4),
                    "fmax": round(fmax, 4),
                },
            }
        ]
    }
    return img_axes[0]
