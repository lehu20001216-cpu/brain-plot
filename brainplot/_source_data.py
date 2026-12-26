"""Extract plotted numbers ("source data") from a brainplot Display into a long-format CSV."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

import numpy as np

from ._display import _collect_figure_axes

_CANONICAL_COLUMNS: tuple[str, ...] = (
    "panel",
    "condition",
    "person",
    "electrode",
    "time_ms",
    "x",
    "value",
    "unit",
    "low",
    "high",
)

_UNIT_IN_PARENS_RE = re.compile(r"\(([^()]+)\)")


def attach_categories(ax: Any, names: Any, arrays: Any, marks: Any, unit: Any, *, points: bool) -> None:
    """Keep what a behaviour panel drew: per category ``(value, low, high)``, and every observation with ``points``."""
    rows: list[dict[str, Any]] = []
    for name, vals, (value, low, high) in zip(names, arrays, marks):
        row = {"condition": str(name), "person": "", "value": float(value), "unit": str(unit or "")}
        rows.append(row | ({"low": float(low), "high": float(high)} if np.isfinite(low) else {}))
        if points:
            rows += [row | {"person": f"person {i}", "value": float(v)} for i, v in enumerate(vals, start=1)]
    ax._brainplot_source_data = rows


def mean_marks(arrays: Any, halves: Any, bars: bool) -> list[tuple[float, float, float]]:
    """``(mean, low, high)`` of each array; low and high are NaN without error ``bars``."""
    out = []
    for vals, half in zip(arrays, halves):
        mean, half = np.mean(vals) if len(vals) else np.nan, half if bars else np.nan
        out.append((mean, mean - half, mean + half))
    return out


def median_marks(arrays: Any) -> list[Any]:
    """``(median, first quartile, third quartile)`` of each array."""
    return [np.percentile(v, [50, 25, 75]) if len(v) else (np.nan,) * 3 for v in arrays]


def _unit_from_ylabel(label: str) -> str:
    txt = (label or "").strip()
    if not txt:
        return ""
    m = _UNIT_IN_PARENS_RE.search(txt)
    if m:
        inside = m.group(1).split(",")[0].strip()
        if inside:
            return inside
    return txt


def _panel_map(fig: Any) -> dict[int, str]:
    """Map ``id(ax)`` to its panel letter (e.g. ``'a'``, ``'b'``) or ``'1'``."""
    axes = _collect_figure_axes(fig)
    bars = {id(a) for a in axes if getattr(a, "_colorbar", None) is not None or a.get_label() == "<colorbar>"}
    data = [a for a in axes if id(a) not in bars]
    slots = [[a for a in s if id(a) not in bars] for s in getattr(fig, "_brainplot_compose_slots", {}).values()]
    slots += [[a for a in getattr(s, "axes", ()) if id(a) not in bars] for s in getattr(fig, "subfigs", ())]
    seen_in_slots = {id(a) for s in slots for a in s}
    slots += [[a] for a in data if id(a) not in seen_in_slots]
    slots = [s for s in slots if s]

    out: dict[int, str] = {}
    for idx, slot in enumerate(slots, start=1):
        letter_obj = next((t for a in slot for t in a.texts if hasattr(t, "_brainplot_letter")), None)
        name = letter_obj.get_text().strip() if letter_obj is not None else str(idx)
        for a in slot:
            out[id(a)] = name
    return out


def _band_bounds(poly: Any, x_target: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Recover ``(low, high)`` at each ``x_target`` from a ``fill_between`` PolyCollection."""
    paths = poly.get_paths()
    if not paths:
        return None
    verts = np.asarray(paths[0].vertices, dtype=float)
    if verts.ndim != 2 or verts.shape[0] < 2:
        return None
    vx, vy = verts[:, 0], verts[:, 1]
    low = np.full(x_target.size, np.nan, dtype=float)
    high = np.full(x_target.size, np.nan, dtype=float)
    tol = max(1e-9, float(np.ptp(x_target)) * 1e-7) if x_target.size > 1 else 1e-9
    for i, xi in enumerate(x_target):
        hits = vy[np.abs(vx - xi) <= tol]
        if hits.size >= 2:
            low[i] = float(np.nanmin(hits))
            high[i] = float(np.nanmax(hits))
    if np.all(np.isnan(low)):
        return None
    return low, high


def _rows_from_attached(spec: Any, panel: str) -> list[dict[str, Any]]:
    if isinstance(spec, list):
        return [{**row, "panel": row.get("panel") or panel} for row in spec]
    if isinstance(spec, dict) and spec.get("kind") == "raster":
        channels = spec["channels"]
        times_ms = np.asarray(spec["times_ms"], dtype=float)
        mat = np.asarray(spec["values"], dtype=float)
        unit = str(spec.get("unit", ""))
        rows: list[dict[str, Any]] = []
        for ch_i, ch_name in enumerate(channels):
            row_vals = mat[ch_i]
            for t_i, t_ms in enumerate(times_ms):
                rows.append(
                    {
                        "panel": panel,
                        "electrode": str(ch_name),
                        "time_ms": float(t_ms),
                        "value": float(row_vals[t_i]),
                        "unit": unit,
                    }
                )
        return rows
    return []


def _rows_from_lines(ax: Any, panel: str) -> list[dict[str, Any]]:
    tagged_lines = [ln for ln in ax.lines if getattr(ln, "_brainplot_part", None) == "line"]
    if not tagged_lines:
        tagged_lines = [
            ln
            for ln in ax.lines
            if ln.get_visible() and len(ln.get_xdata()) >= 2 and not str(ln.get_label() or "").startswith("_")
        ]
    if not tagged_lines:
        return []

    bands = [c for c in ax.collections if getattr(c, "_brainplot_part", None) == "band"]
    is_time = getattr(ax, "_brainplot_seconds", False) or "Time" in ax.get_xlabel()
    unit = str(getattr(ax, "_brainplot_unit", "") or _unit_from_ylabel(ax.get_ylabel() or ""))
    electrode = str(getattr(ax, "_brainplot_electrode", "") or "")
    if not electrode:
        title_txt = (ax.get_title() or "").strip()
        if title_txt and len(title_txt) <= 12 and " " not in title_txt:
            electrode = title_txt

    rows: list[dict[str, Any]] = []
    for idx, ln in enumerate(tagged_lines):
        x = np.asarray(ln.get_xdata(), dtype=float)
        y = np.asarray(ln.get_ydata(), dtype=float)
        if x.size == 0 or x.size != y.size:
            continue
        lbl = str(ln.get_label() or "")
        if lbl.startswith("_"):
            lbl = ""
        bounds = _band_bounds(bands[idx], x) if idx < len(bands) else None
        for i in range(x.size):
            row: dict[str, Any] = {
                "panel": panel,
                "condition": lbl,
                "electrode": electrode,
                "time_ms" if is_time else "x": float(1000 * x[i] if is_time else x[i]),
                "value": float(y[i]),
                "unit": unit,
            }
            if bounds is not None and np.isfinite(bounds[0][i]) and np.isfinite(bounds[1][i]):
                row["low"] = float(bounds[0][i])
                row["high"] = float(bounds[1][i])
            rows.append(row)
    return rows


_UNSUPPORTED_KINDS = frozenset(
    {
        "erp_image",
        "erp_joint",
        "tfr",
        "source",
        "source_cortex",
        "glassbrain",
        "conn",
        "distribution",
        "eye",
        "decoding",
        "grammar",
    }
)


def extract_figure_source_data(disp: Any) -> list[dict[str, Any]]:
    """Extract long-format source data rows from *disp*, or raise ValueError if unsupported."""
    if getattr(disp, "kind", None) in _UNSUPPORTED_KINDS:
        raise ValueError(
            f"Display.save(): source data CSV export is not supported for figure kind {disp.kind!r}; "
            "supported figures include waveform, difference, gfp, topomap, waveform_topomap, bar, points, "
            "raincloud, and raster."
        )

    fig = disp.fig
    pmap = _panel_map(fig)
    axes = _collect_figure_axes(fig)
    rows: list[dict[str, Any]] = []

    for ax in axes:
        if getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>":
            continue
        panel = pmap.get(id(ax), "1")
        attached = getattr(ax, "_brainplot_source_data", None)
        if attached is not None:
            rows.extend(_rows_from_attached(attached, panel))
            continue
        rows.extend(_rows_from_lines(ax, panel))

    if not rows:
        raise ValueError(
            f"Display.save(): cannot extract source data CSV for figure kind {getattr(disp, 'kind', 'unknown')!r}; "
            "supported figures include waveform, difference, gfp, topomap, waveform_topomap, bar, points, "
            "raincloud, and raster."
        )
    return rows


def write_source_data_csv(disp: Any, path: str | Path) -> Path:
    """Write extracted source data rows for *disp* to *path* as UTF-8 CSV."""
    rows = extract_figure_source_data(disp)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    active_cols = [
        col
        for col in _CANONICAL_COLUMNS
        if col in ("panel", "value", "unit") or any(row.get(col, "") != "" for row in rows)
    ]
    with dest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=active_cols, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in active_cols})
    return dest
