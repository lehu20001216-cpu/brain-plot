"""Connectivity matrix and circular/graph plotting module for brain-plot."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from brainplot._readers.tabular import load_connectivity
from brainplot._preset_style import get_preset
from brainplot._spec.standalone import resolve_path, run_standalone_cli, run_standalone_plot


def draw_matrix_panel(
    ax,
    matrix: np.ndarray,
    labels: list[str],
    mask: np.ndarray | None = None,
    cmap: str = "RdBu_r",
    vmin: float | None = None,
    vmax: float | None = None,
    title: str = "",
    cbar_label: str = "Connectivity",
):
    n = len(labels)
    if vmin is None or vmax is None:
        mx = float(np.nanmax(np.abs(matrix))) or 1.0
        if np.nanmin(matrix) >= 0:
            vmin, vmax = (0.0 if vmin is None else vmin), (mx if vmax is None else vmax)
            if cmap == "RdBu_r":
                cmap = "Reds"
        else:
            vmin, vmax = (-mx if vmin is None else vmin), (mx if vmax is None else vmax)

    im = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect="equal", interpolation="nearest")
    if mask is not None:
        ys, xs = np.where(mask)
        ax.scatter(xs, ys, s=8, color="white", edgecolors="black", linewidths=0.35, zorder=3)
    step = 1 if n <= 16 else max(1, n // 12)
    ticks = np.arange(0, n, step)
    ax.set_xticks(ticks)
    ax.set_xticklabels([labels[i] for i in ticks], rotation=45, ha="right", fontsize=5.5)
    ax.set_yticks(ticks)
    ax.set_yticklabels([labels[i] for i in ticks], fontsize=5.5)
    if title:
        ax.set_title(title, loc="left", fontweight="bold")
    cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=6)
    cbar.ax.tick_params(labelsize=5.5)
    return im


def draw_circle_panel(
    ax,
    matrix: np.ndarray,
    labels: list[str],
    top_k: int = 20,
    threshold: float | None = None,
    cmap: str = "RdBu_r",
    title: str = "",
):
    if not np.allclose(matrix, matrix.T, equal_nan=True):
        raise ValueError(
            "conn_circle requires a symmetric undirected matrix; asymmetric matrices would drop lower-triangle edges"
        )
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False) + np.pi / 2
    xs, ys = np.cos(angles), np.sin(angles)

    # Upper-triangle edges
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            val = float(matrix[i, j])
            if np.isfinite(val):
                if threshold is None or abs(val) >= threshold:
                    edges.append((abs(val), val, i, j))
    edges.sort(reverse=True)
    edges = edges[:top_k]

    mx = max((e[0] for e in edges), default=1.0) or 1.0
    cm = plt.get_cmap(cmap)
    for aval, val, i, j in reversed(edges):
        norm = 0.5 + 0.5 * (val / mx) if np.nanmin(matrix) < 0 else (val / mx)
        lw = 0.5 + 1.8 * (aval / mx)
        # Quadratic Bezier curve through origin for clean bundling feel
        t = np.linspace(0, 1, 30)
        bx = (1 - t) ** 2 * xs[i] + 2 * (1 - t) * t * 0.0 + t**2 * xs[j]
        by = (1 - t) ** 2 * ys[i] + 2 * (1 - t) * t * 0.0 + t**2 * ys[j]
        ax.plot(bx, by, color=cm(np.clip(norm, 0, 1)), lw=lw, alpha=0.75, zorder=1)

    ax.scatter(xs, ys, s=22, color="#171b21", edgecolors="white", linewidths=0.5, zorder=3)
    for ang, x, y, lbl in zip(angles, xs, ys, labels):
        ha = "left" if np.cos(ang) >= 0 else "right"
        ax.text(1.12 * x, 1.12 * y, lbl, fontsize=5.5, ha=ha, va="center")
    ax.set_xlim(-1.42, 1.42)
    ax.set_ylim(-1.35, 1.35)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, loc="left", fontweight="bold")


def plot_conn(spec: dict, base_dir: Path | None = None) -> dict:
    """Standalone CLI entry point for conn_plot.py."""
    preset = spec.get("preset") or spec.get("style") or "brain-paper"
    p_cfg = get_preset(preset)
    w_mm = float(spec.get("width_mm", p_cfg["single_col_mm"]))
    data_path = resolve_path(spec["data"], base_dir=base_dir)
    assert data_path is not None
    conn = load_connectivity(data_path)
    kind = spec.get("kind", "matrix")

    def _render(fig, slot, _preset, _p_cfg):
        ax = fig.add_subplot(slot)
        if kind == "matrix":
            draw_matrix_panel(
                ax,
                conn["matrix"],
                conn["labels"],
                conn["mask"],
                cmap=spec.get("cmap", "RdBu_r"),
                title=spec.get("title", ""),
                cbar_label=spec.get("cbar_label", "Connectivity"),
            )
        elif kind == "circle":
            draw_circle_panel(
                ax,
                conn["matrix"],
                conn["labels"],
                top_k=int(spec.get("top_k", 20)),
                threshold=spec.get("threshold"),
                cmap=spec.get("cmap", "RdBu_r"),
                title=spec.get("title", ""),
            )
        else:
            raise ValueError(f"Unsupported conn kind {kind!r}; expected 'matrix' or 'circle'")
        return {"source": str(data_path), "kind": kind, "n_nodes": len(conn["labels"])}

    return run_standalone_plot(
        spec,
        base_dir=base_dir,
        default_width_key="single_col_mm",
        default_height_mm=float(spec.get("height_mm", w_mm)),
        layout="constrained",
        render_fn=_render,
    )


if __name__ == "__main__":
    raise SystemExit(run_standalone_cli("conn_plot.py", plot_conn))
