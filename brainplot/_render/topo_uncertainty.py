"""Scalp maps that show uncertainty: bivariate colour, sized markers, interval maps, hypothetical outcomes.

The encodings follow the seven displays compared by Mikheev & Ehinger (github.com/vladdez/Uncertainty-in-topoplots,
MIT); the drawing is brainplot's own. The adjacent pair lives in ``brainplot.topo``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .._house import MM
from .._pipeline import root_figure
from .._parts import size_in
from ._axes import apply_style, house_font, style_colorbar

__all__ = ["METHODS", "draw", "hop_frames", "hop_gif", "write_gif", "bivariate_palette", "summarise"]

METHODS = ("adjacent", "corners", "range", "markers", "ci", "hop")
_CORNERS = np.array([["#2A9BC7", "#A63AB2"], ["#63C97F", "#E9922E"]])  # rows: low, high SE; columns: negative, positive
_RANGE = ("#3F7FC6", "#8DB2AC", "#D8D294", "#E5A56C", "#DB5637")  # low SE, negative to positive


def summarise(
    data: Any, uncertainty: Any = None, *, interval: str = "ci95"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(mean, SE, half width of the interval, its name). 2-D input is subjects x channels."""
    x = np.asarray(data, dtype=float)
    if interval not in ("ci95", "se"):
        raise ValueError(f"interval must be 'ci95' or 'se'; got {interval!r}.")
    if uncertainty is not None:
        se = np.asarray(uncertainty, dtype=float)
        if x.ndim != 1 or se.shape != x.shape:
            raise ValueError("With uncertainty=, data and uncertainty must both hold one value per channel.")
        mean, half, name = x, se, "SE"
    else:
        if x.ndim != 2 or len(x) < 3:
            raise ValueError("Pass subjects x channels (at least 3 subjects), or channel means with uncertainty=.")
        from scipy.stats import t as student

        mean, se = x.mean(0), x.std(0, ddof=1) / np.sqrt(len(x))
        half, name = (se * student.ppf(0.975, len(x) - 1), "95% CI") if interval == "ci95" else (se, "SE")
    if not np.isfinite(mean).all() or not np.isfinite(se).all() or (se < 0).any():
        raise ValueError("Means and uncertainties must be finite, and uncertainties non-negative.")
    return mean, se, half, name


def bivariate_palette(method: str, n: int = 5) -> np.ndarray:
    """n x n x 3 colours; rows run from low to high uncertainty, columns from negative to positive."""
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    u = np.linspace(0, 1, n)
    if method == "corners":
        c = np.array([[to_rgb(v) for v in row] for row in _CORNERS])
        ring = (1 - u)[:, None, None] * ((1 - u)[None, :, None] * c[0, 0] + u[None, :, None] * c[0, 1]) + u[
            :, None, None
        ] * ((1 - u)[None, :, None] * c[1, 0] + u[None, :, None] * c[1, 1])
        far = np.maximum(np.abs(u - 0.5)[:, None], np.abs(u - 0.5)[None, :]) * 2  # white in the middle
        return 1 - (1 - ring) * far[..., None]
    base = LinearSegmentedColormap.from_list("range", _RANGE)(u)[:, :3]
    fade = 0.88 * u[:, None, None]
    return (1 - fade) * base[None] + fade * np.array(to_rgb("#F4F4F2"))


def _digit(values, lo, hi, n):
    return np.clip((np.nan_to_num(values - lo) / max(hi - lo, 1e-12) * n).astype(int), 0, n - 1)


def _fmt(v: float) -> str:
    return f"{v:.2g}".replace("-", "−")


def _base_map(ax, mean, info, unit, vlim, style, **kwargs):
    from .topomap import _picked_info, check_map_volts, plot_topomap

    check_map_volts(mean, _picked_info(info, None, None)[2], unit, False)
    plot_topomap(mean, info=info, unit=unit, vlim=vlim, ax=ax, style=style, compose=True, **kwargs)
    return ax.images[0]


def _bivariate(ax, lax, method, mean, se, info, unit, vlim, style, n=5):
    from .._slide_helpers import TopomapGridInterpolator
    from .topomap import common_sphere

    im = _base_map(ax, mean, info, unit, vlim, style)
    grid = TopomapGridInterpolator(info, common_sphere(info), res=360)
    zv, extent, *_ = grid.evaluate(mean)
    zs, *_ = grid.evaluate(se)
    lo, hi = float(se.min()), float(se.max())
    pal = bivariate_palette(method, n)
    iv, js = _digit(np.asarray(zv), vlim[0], vlim[1], n), _digit(np.asarray(zs), lo, hi, n)
    box = ax.get_xlim(), ax.get_ylim()
    im.set_data(pal[js, iv])
    im.set_extent(extent)
    ax.set_xlim(box[0])
    ax.set_ylim(box[1])
    im.set_interpolation("nearest")
    if lax is None:
        return
    apply_style(lax, style)
    lax.imshow(pal, origin="lower", interpolation="nearest", aspect="equal")
    # Slash the combinations that do not occur under the head outline.
    xs, ys = np.meshgrid(np.linspace(extent[0], extent[1], zv.shape[1]), np.linspace(extent[2], extent[3], zv.shape[0]))
    inside = np.hypot(xs, ys) <= common_sphere(info)[3]
    used = np.zeros((n, n), bool)
    used[js[inside], iv[inside]] = True
    for r, c in np.argwhere(~used):
        lax.plot([c - 0.3, c + 0.3], [r - 0.3, r + 0.3], color="0.45", lw=0.5)
    fp = house_font(6)
    lax.set_xticks(
        [-0.5, n / 2 - 0.5, n - 0.5],
        [_fmt(vlim[0]), "0", _fmt(vlim[1])] if vlim[0] == -vlim[1] else [_fmt(vlim[0]), "", _fmt(vlim[1])],
    )
    lax.set_yticks([-0.5, n - 0.5], [_fmt(lo), _fmt(hi)])
    lax.set_xlabel(unit, fontproperties=fp, labelpad=1.5)
    lax.set_ylabel("SE", fontproperties=fp, labelpad=1)
    lax.tick_params(length=1.5, width=0.4, pad=1.5)
    for t in (*lax.get_xticklabels(), *lax.get_yticklabels()):
        t.set_fontproperties(fp)
    for s in lax.spines.values():
        s.set_visible(False)


def _markers(ax, lax, mean, se, info, unit, vlim, style):
    from matplotlib.lines import Line2D

    from ._scalp import _project_scalp_positions

    _base_map(ax, mean, info, unit, vlim, style)
    pos, sphere = _project_scalp_positions(info)
    lo, hi = float(se.min()), float(se.max())
    scale = lambda v: np.asarray((np.asarray(v) - lo) / max(hi - lo, 1e-12))
    size, stroke = lambda v: 1.4 + 4.4 * scale(v), lambda v: 0.35 + 0.95 * scale(v)
    for (x, y), v in zip(pos * float(sphere[3]), se):
        ax.plot(
            x,
            y,
            marker="o",
            ms=float(size(v)),
            mfc="none",
            mec="#1F1F1F",
            mew=float(stroke(v)),
            ls="none",
            clip_on=False,
            zorder=12,
        )
    if lax is not None:
        lv = np.linspace(lo, hi, 4)
        lax.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    ls="none",
                    ms=float(size(v)),
                    mfc="none",
                    mec="#1F1F1F",
                    mew=float(stroke(v)),
                    label=_fmt(v),
                )
                for v in lv
            ],
            title="SE",
            title_fontproperties=house_font(6),
            prop=house_font(6),
            ncol=4,
            frameon=False,
            loc="center",
            handletextpad=0.1,
            columnspacing=0.8,
            borderpad=0,
        )
        lax.set_axis_off()


def _new_fig(w_mm, h_mm, style):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from .._style import resolve_style

    size = size_in((w_mm * MM, h_mm * MM))  # the places below are parts of the canvas
    fig = Figure(figsize=size, dpi=300, facecolor=resolve_style(style).facecolor)
    FigureCanvasAgg(fig)
    return fig, lambda x, y, w, h: fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])


def hop_frames(data: Any, n_draws: int, seed: int | None = 0) -> np.ndarray:
    """Mean maps of ``n_draws`` bootstrap samples of the subjects (draws x channels)."""
    x = np.asarray(data, dtype=float)
    if x.ndim != 2 or len(x) < 3:
        raise ValueError("Hypothetical outcome plots resample subjects: pass subjects x channels.")
    if n_draws < 2:
        raise ValueError("n_draws must be at least 2.")
    pick = np.random.default_rng(seed).integers(len(x), size=(n_draws, len(x)))
    return x[pick].mean(1)


def draw(
    data: Any,
    uncertainty: Any = None,
    *,
    info: Any,
    method: str,
    unit: str = "µV",
    vlim=None,
    interval: str = "ci95",
    n_draws: int = 8,
    seed: int | None = 0,
    ax: Any = None,
    legend_ax: Any = None,
    style: Any = None,
) -> tuple[Any, list[Any]]:
    """Draw one uncertainty display; returns (figure, map axes). ``ax`` takes the one-map displays only."""
    from .._guides import shared_rounded_vlim
    from .._slide_helpers import without_bads

    if method not in METHODS[1:]:
        raise ValueError(f"method must be one of {METHODS}; got {method!r}.")
    mean, se, half, name = summarise(data, uncertainty, interval=interval)
    if len(mean) != len(info["ch_names"]):
        raise ValueError(f"data holds {len(mean)} channels but info has {len(info['ch_names'])}.")
    data = without_bads(data, info)[0]
    (mean, se, half), info = without_bads([mean, se, half], info)
    unit = "µV" if unit in ("uV", "µV", "μV") else unit
    if ax is not None and method in ("ci", "hop"):
        raise ValueError(
            f"method={method!r} draws several maps; compose them as separate topo panels instead of passing ax=."
        )

    if method in ("corners", "range", "markers"):
        lim = shared_rounded_vlim([mean], info) if vlim is None else tuple(map(float, vlim))
        if ax is not None:
            fig, cax = root_figure(ax), None
        else:
            fig, at = _new_fig(52, 36, style)
            ax = at(1, 6.5, 29, 29)
            legend_ax = at(38.5, 11.5, 12, 12) if method != "markers" else at(1, 1.2, 34, 4)
            cax = at(35, 11, 1.8, 18) if method == "markers" else None
        if method == "markers":
            _markers(ax, legend_ax, mean, se, info, unit, lim, style)
            if cax is not None:
                style_colorbar(fig.colorbar(ax.images[0], cax=cax), vlim=lim, label=unit)
        else:
            _bivariate(ax, legend_ax, method, mean, se, info, unit, lim, style)
        return fig, [ax]

    maps = [mean - half, mean, mean + half] if method == "ci" else list(hop_frames(data, n_draws, seed))
    lim = shared_rounded_vlim(maps, info) if vlim is None else tuple(map(float, vlim))
    ncol = 3 if method == "ci" else min(4, len(maps))
    nrow = -(-len(maps) // ncol)
    d, gap, foot = (25.0, 3.0, 5.0) if method == "ci" else (19.0, 2.0, 1.0)
    fig, at = _new_fig(ncol * (d + gap) + 12, nrow * (d + foot) + 1, style)
    axes = []
    labels = (
        [f"{name} lower" if name != "SE" else "Mean − SE", "Mean", f"{name} upper" if name != "SE" else "Mean + SE"]
        if method == "ci"
        else [None] * len(maps)
    )
    for i, m in enumerate(maps):
        r, c = divmod(i, ncol)
        a = at(1 + c * (d + gap), (nrow - 1 - r) * (d + foot) + foot, d, d)
        _base_map(a, m, info, unit, lim, style, label=labels[i])
        axes.append(a)
    h = 16.0
    cax = at(ncol * (d + gap) + 1.5, (nrow * (d + foot) + foot - h) / 2, 1.8, h)
    style_colorbar(fig.colorbar(axes[0].images[0], cax=cax), vlim=lim, label=unit)
    return fig, axes


def write_gif(figs, path: Any, *, ms_per_frame: int, dpi: int) -> Path:
    """Rasterise the figures one by one into a looping GIF."""
    from PIL import Image

    frames = []
    for fig in figs:
        fig.set_dpi(dpi)
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
    path = Path(path)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(ms_per_frame), loop=0)
    return path


def hop_gif(
    data: Any,
    path: Any,
    *,
    info: Any,
    n_draws: int = 20,
    ms_per_frame: int = 400,
    unit: str = "µV",
    vlim=None,
    seed: int | None = 0,
    dpi: int = 200,
    style: Any = None,
) -> Path:
    """Write the animated hypothetical outcome plot: one bootstrap mean map per frame, one fixed colour scale."""
    from .._guides import shared_rounded_vlim

    unit = "µV" if unit in ("uV", "µV", "μV") else unit
    maps = hop_frames(data, n_draws, seed)
    lim = shared_rounded_vlim(list(maps), info) if vlim is None else tuple(map(float, vlim))

    def frame(m):
        fig, at = _new_fig(46, 32, style)
        ax = at(1, 1, 30, 30)
        _base_map(ax, m, info, unit, lim, style)
        style_colorbar(fig.colorbar(ax.images[0], cax=at(34, 7, 1.8, 18)), vlim=lim, label=unit)
        return fig

    return write_gif(map(frame, maps), path, ms_per_frame=ms_per_frame, dpi=dpi)
