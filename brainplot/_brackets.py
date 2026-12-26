"""User-supplied p-value comparison brackets for behavioral and model-prediction plots.

Draws thin significance brackets above plotted data without computing any
statistical test (U2) and draws nothing unless ``p_values`` is supplied (U7).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np
from matplotlib.axes import Axes

from ._parts import note, tag
from ._render._axes import house_font

__all__ = [
    "draw_p_brackets",
    "format_p_bracket",
    "slice_p_values_for_panels",
]

_EMMEANS_META = frozenset(
    {
        "contrast",
        "a",
        "b",
        "p",
        "p.value",
        "estimate",
        "SE",
        "std.error",
        "df",
        "z.ratio",
        "t.ratio",
        "ratio",
        "odds.ratio",
    }
)


def format_p_bracket(p: float, *, stars: bool = False) -> str:
    """Format a validated p value for a comparison bracket."""
    if stars:
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return "n.s."
    if p < 0.001:
        return "p < 0.001"
    rounded = f"{p:.3f}"
    if p < 0.05 and rounded == "0.050":
        return f"p = {p:.4f}"
    return f"p = {rounded}"


def _validate_p(value: Any, caller: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{caller}: p value must be a number in [0, 1]; got {value!r}.")
    try:
        p = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{caller}: p value must be a number in [0, 1]; got {value!r}.") from exc
    if not math.isfinite(p) or p < 0.0 or p > 1.0:
        raise ValueError(f"{caller}: p value must be finite and in [0, 1]; got {value!r}.")
    return p


def _strip_outer_parens(text: str, known: set[str]) -> str:
    s = text.strip()
    if s in known:
        return s
    if len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        inner = s[1:-1].strip()
        if inner in known:
            return inner
    return s


def _parse_contrast(text: Any, known_levels: Sequence[str], caller: str) -> tuple[str, str]:
    """Match an emmeans ``contrast`` string (e.g. ``'lit - met'`` or ``'(pre-test) - (post-test)'``) against known levels."""
    s = str(text).strip()
    known = set(known_levels)
    matches: list[tuple[str, str]] = []
    for sep in (" - ", " − "):
        start = 0
        while True:
            idx = s.find(sep, start)
            if idx < 0:
                break
            left = _strip_outer_parens(s[:idx], known)
            right = _strip_outer_parens(s[idx + len(sep) :], known)
            if left in known and right in known:
                matches.append((left, right))
            start = idx + 1
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"{caller}: contrast {s!r} is ambiguous against conditions {list(known_levels)}; pass explicit a, b columns."
        )
    raise ValueError(
        f"{caller}: could not match contrast {s!r} to figure conditions; valid conditions: {list(known_levels)}."
    )


def _p_col_of(df: Any, caller: str) -> str:
    if "p" in df.columns:
        return "p"
    if "p.value" in df.columns:
        return "p.value"
    raise ValueError(
        f"{caller}: p_values DataFrame needs a p-value column ('p' or 'p.value'); available: {list(df.columns)}."
    )


def _match_split_columns(
    df: Any,
    places: Sequence[Any],
    cells: Mapping[tuple[str, ...], Any],
    caller: str,
) -> list[str]:
    """Find the columns in *df* corresponding to the figure's ``split`` factors (by name or by level values)."""
    cols = list(df.columns)
    cell_levels = [set(c[i] for c in cells) for i in range(len(places))]
    matched: list[str] = []
    used: set[str] = set()
    for i, place in enumerate(places):
        p_name = str(place)
        if p_name in cols and p_name not in used:
            matched.append(p_name)
            used.add(p_name)
            continue
        # Match by level values (e.g. when figure split column has a different name than the R table)
        cand = [
            c
            for c in cols
            if c not in used and c not in _EMMEANS_META and set(df[c].astype(str).unique()) <= cell_levels[i]
        ]
        if len(cand) == 1:
            matched.append(cand[0])
            used.add(cand[0])
            continue
        raise ValueError(
            f"{caller}: p_values DataFrame with split={tuple(places)!r} is missing column {p_name!r}; "
            f"available: {cols}."
        )
    return matched


def slice_p_values_for_panels(
    p_values: Any,
    places: Sequence[Any],
    cells: Mapping[tuple[str, ...], Any],
    caller: str,
) -> dict[tuple[str, ...], Any]:
    """Partition ``p_values`` across ``split=`` panel cells, validating every panel key."""
    if p_values is None:
        return {}
    valid_cells = set(cells)
    valid_names = [", ".join(c) if len(c) > 1 else c[0] for c in cells]

    if hasattr(p_values, "columns"):
        _p_col_of(p_values, caller)
        if not ({"a", "b"} <= set(p_values.columns) or "contrast" in p_values.columns):
            raise ValueError(
                f"{caller}: p_values DataFrame needs columns ['a', 'b', 'p'] or ['contrast', 'p.value']; "
                f"available: {list(p_values.columns)}."
            )
        split_cols = _match_split_columns(p_values, places, cells, caller)
        key_df = p_values[split_cols].astype(str)
        per_cell_df: dict[tuple[str, ...], Any] = {}
        seen_cells = {tuple(row) for row in key_df.itertuples(index=False, name=None)}
        bad = [c for c in seen_cells if c not in valid_cells]
        if bad:
            raise ValueError(f"{caller}: unknown panel {bad[0]!r} in p_values; valid panels: {valid_names}.")
        for cell in cells:
            mask = np.logical_and.reduce([key_df[col].to_numpy() == val for col, val in zip(split_cols, cell)])
            if mask.any():
                per_cell_df[cell] = p_values.loc[mask].drop(columns=split_cols).reset_index(drop=True)
        return per_cell_df

    if not isinstance(p_values, Mapping):
        raise TypeError(f"{caller}: p_values must be a dict or DataFrame; got {type(p_values).__name__}.")
    per_cell: dict[tuple[str, ...], list[tuple[str, str, float]]] = {}
    n_split = len(places)
    for key, val in p_values.items():
        if not isinstance(key, tuple):
            raise ValueError(f"{caller}: p_values keys must be tuples; got {key!r}.")
        if len(key) == n_split + 2:
            cell = tuple(str(k) for k in key[:n_split])
            a, b = str(key[-2]), str(key[-1])
        elif len(key) == 3 and n_split == 2 and "/" in str(key[0]):
            parts = tuple(p.strip() for p in str(key[0]).split("/"))
            if len(parts) != 2:
                raise ValueError(
                    f"{caller}: panel key {key!r} must name {n_split} split levels; valid panels: {valid_names}."
                )
            cell, a, b = parts, str(key[1]), str(key[2])
        else:
            example = (*next(iter(cells)), "cond_a", "cond_b")
            raise ValueError(
                f"{caller}: with split={tuple(places)!r}, each p_values key must name the panel and two conditions, "
                f"such as {example!r}; got {key!r}. Valid panels: {valid_names}."
            )
        if cell not in valid_cells:
            raise ValueError(f"{caller}: unknown panel {cell!r} in p_values; valid panels: {valid_names}.")
        per_cell.setdefault(cell, []).append((a, b, _validate_p(val, caller)))
    return per_cell


def _refuse_unmapped(df: Any, columns: Sequence[str], caller: str) -> None:
    """Stop when a factor of the table is not in the figure: p values of other data would be drawn."""
    unmapped = [c for c in columns if df[c].nunique() > 1]
    if unmapped:
        raise ValueError(
            f"{caller}: p_values has unmapped factor column(s) {unmapped}; map them to hue= or split=, "
            "or filter the table to one level."
        )


def _pairs_from_contrast_df(
    df: Any,
    positions: Mapping[str, float],
    fallback_positions: Mapping[str, float] | None,
    caller: str,
) -> list[tuple[str, str, float]]:
    """Extract ``(cond_a, cond_b, p)`` pairs from an emmeans ``contrast`` / ``p.value`` DataFrame."""
    p_col = _p_col_of(df, caller)
    extras = [c for c in df.columns if c not in _EMMEANS_META]
    # Crossed x/hue positions exist when fallback_positions is present
    if fallback_positions is not None:
        x_levels = list(fallback_positions)
        hue_levels = list(dict.fromkeys(k.split("/", 1)[1] for k in positions if "/" in k))
        hue_set, x_set = set(hue_levels), set(x_levels)
        hue_col = next((c for c in extras if set(df[c].astype(str).unique()) <= hue_set), None)
        x_match_col = next((c for c in extras if c != hue_col and set(df[c].astype(str).unique()) <= x_set), None)
        _refuse_unmapped(df, [c for c in extras if c != (hue_col or x_match_col)], caller)
        if hue_col is not None:
            pairs = []
            for contrast, h_val, p in zip(df["contrast"], df[hue_col].astype(str), df[p_col]):
                a, b = _parse_contrast(contrast, x_levels, caller)
                pairs.append((f"{a}/{h_val}", f"{b}/{h_val}", _validate_p(p, caller)))
            return pairs
        if x_match_col is not None:
            pairs = []
            for contrast, x_val, p in zip(df["contrast"], df[x_match_col].astype(str), df[p_col]):
                a, b = _parse_contrast(contrast, hue_levels, caller)
                pairs.append((f"{x_val}/{a}", f"{x_val}/{b}", _validate_p(p, caller)))
            return pairs

    # Single-factor or direct match against positions / fallback_positions
    _refuse_unmapped(df, extras, caller)
    known = list(positions)
    if fallback_positions is not None:
        known = [*known, *[k for k in fallback_positions if k not in positions]]
    return [
        (*_parse_contrast(contrast, known, caller), _validate_p(p, caller))
        for contrast, p in zip(df["contrast"], df[p_col])
    ]


def _normalize_single_panel_p(
    p_values: Any,
    positions: Mapping[str, float],
    fallback_positions: Mapping[str, float] | None,
    caller: str,
) -> list[tuple[str, str, float]]:
    """Turn a dict ``{(a, b): p}`` or DataFrame (``a/b/p`` or emmeans ``contrast/p.value``) into ``[(a, b, p), ...]``."""
    if p_values is None:
        return []
    if hasattr(p_values, "columns"):
        if "contrast" in p_values.columns and not ({"a", "b"} <= set(p_values.columns)):
            return _pairs_from_contrast_df(p_values, positions, fallback_positions, caller)
        p_col = _p_col_of(p_values, caller)
        missing = [c for c in ("a", "b") if c not in p_values.columns]
        if missing:
            raise ValueError(
                f"{caller}: p_values DataFrame needs columns ['a', 'b', 'p'] or ['contrast', 'p.value']; "
                f"missing {missing}, available: {list(p_values.columns)}."
            )
        return [
            (str(a), str(b), _validate_p(p, caller)) for a, b, p in zip(p_values["a"], p_values["b"], p_values[p_col])
        ]
    if isinstance(p_values, Mapping):
        rows = []
        for key, val in p_values.items():
            if not isinstance(key, tuple) or len(key) != 2:
                raise ValueError(f"{caller}: each p_values key must be a 2-tuple (cond_a, cond_b); got {key!r}.")
            rows.append((str(key[0]), str(key[1]), _validate_p(val, caller)))
        return rows
    raise TypeError(
        f"{caller}: p_values must be a dict {{(a, b): p}} or a DataFrame with columns a, b, p "
        f"(or contrast, p.value); got {type(p_values).__name__}."
    )


def _resolve_positions(
    pairs: list[tuple[str, str, float]],
    positions: Mapping[str, float],
    fallback_positions: Mapping[str, float] | None,
    caller: str,
) -> list[tuple[float, float, float]]:
    """Map condition names to numeric x coordinates, raising a clear error on unknown names."""
    valid = list(positions)
    out: list[tuple[float, float, float]] = []
    for a, b, p in pairs:
        if a in positions and b in positions:
            xa, xb = float(positions[a]), float(positions[b])
        elif fallback_positions and a in fallback_positions and b in fallback_positions:
            xa, xb = float(fallback_positions[a]), float(fallback_positions[b])
        else:
            bad = [
                name
                for name in (a, b)
                if name not in positions and not (fallback_positions and name in fallback_positions)
            ]
            if not bad:
                bad = [a, b]
            raise ValueError(f"{caller}: unknown condition {bad[0]!r} in p_values; valid conditions: {valid}.")
        if abs(xa - xb) < 1e-12:
            raise ValueError(f"{caller}: cannot compare {a!r} with {b!r} because they stand at the same x position.")
        lo, hi = (xa, xb) if xa < xb else (xb, xa)
        out.append((lo, hi, p))
    return out


def _content_y_bounds(ax: Axes) -> tuple[float, float]:
    """Find the vertical span of all data artists (dots, bars, error bars, violins, boxes) already on *ax*."""
    ys: list[float] = []
    for line in ax.lines:
        yd = np.asarray(line.get_ydata(), dtype=float)
        yd = yd[np.isfinite(yd)]
        if yd.size:
            ys.extend((float(yd.min()), float(yd.max())))
    for coll in ax.collections:
        if hasattr(coll, "get_segments"):
            for seg in coll.get_segments():
                arr = np.asarray(seg, dtype=float)
                if arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] >= 2:
                    yv = arr[:, 1]
                    yv = yv[np.isfinite(yv)]
                    if yv.size:
                        ys.extend((float(yv.min()), float(yv.max())))
        has_offsets = False
        if hasattr(coll, "get_offsets"):
            off = np.asarray(coll.get_offsets(), dtype=float)
            if off.ndim == 2 and off.shape[0] > 0 and off.shape[1] >= 2:
                has_offsets = True
                yv = off[:, 1]
                yv = yv[np.isfinite(yv)]
                if yv.size:
                    ys.extend((float(yv.min()), float(yv.max())))
        if not has_offsets and hasattr(coll, "get_paths"):
            for path in coll.get_paths():
                verts = np.asarray(path.vertices, dtype=float)
                if verts.ndim == 2 and verts.shape[0] > 0 and verts.shape[1] >= 2:
                    yv = verts[:, 1]
                    yv = yv[np.isfinite(yv)]
                    if yv.size:
                        ys.extend((float(yv.min()), float(yv.max())))
    for patch in ax.patches:
        if hasattr(patch, "get_height") and hasattr(patch, "get_y"):
            y0, y1 = float(patch.get_y()), float(patch.get_y() + patch.get_height())
            if math.isfinite(y0) and math.isfinite(y1):
                ys.extend((y0, y1))
        elif hasattr(patch, "get_path"):
            verts = np.asarray(patch.get_path().vertices, dtype=float)
            if verts.ndim == 2 and verts.shape[0] > 0 and verts.shape[1] >= 2:
                yv = verts[:, 1]
                yv = yv[np.isfinite(yv)]
                if yv.size:
                    ys.extend((float(yv.min()), float(yv.max())))
    if not ys:
        lo, hi = ax.get_ylim()
        return float(lo), float(hi)
    return min(ys), max(ys)


def _assign_levels(
    items: list[tuple[float, float, float]],
    *,
    pad_x: float = 0.08,
) -> list[tuple[float, float, float, int]]:
    """Place short brackets below long ones without horizontal overlap on the same tier."""
    ordered = sorted(items, key=lambda t: (round(t[1] - t[0], 6), t[0]))
    tiers: list[list[tuple[float, float]]] = []
    placed: list[tuple[float, float, float, int]] = []
    for x0, x1, p in ordered:
        lvl = 0
        while lvl < len(tiers):
            if all(x1 + pad_x <= o0 or x0 - pad_x >= o1 for o0, o1 in tiers[lvl]):
                break
            lvl += 1
        if lvl == len(tiers):
            tiers.append([])
        tiers[lvl].append((x0, x1))
        placed.append((x0, x1, p, lvl))
    return placed


def draw_p_brackets(
    ax: Axes,
    p_values: Any,
    positions: Mapping[str, float],
    active: Any,
    *,
    stars: bool = False,
    fallback_positions: Mapping[str, float] | None = None,
    caller: str = "bp.behavior",
) -> list[dict[str, Any]]:
    """Draw user-supplied p-value brackets above plotted data on *ax* and grow ylim to fit.

    Returns a list of bracket records ``{x0, x1, y, text, level, p}`` attached also to
    ``ax._brainplot_brackets`` for programmatic inspection and testing.
    """
    if p_values is None:
        return []
    if isinstance(p_values, list):
        pairs = [(str(a), str(b), _validate_p(p, caller)) for a, b, p in p_values]
    else:
        pairs = _normalize_single_panel_p(p_values, positions, fallback_positions, caller)
    if not pairs:
        return []

    resolved = _resolve_positions(pairs, positions, fallback_positions, caller)
    placed = _assign_levels(resolved)

    data_bot, data_top = _content_y_bounds(ax)
    ylim_lo, ylim_hi = ax.get_ylim()
    lo_lim, hi_lim = min(ylim_lo, ylim_hi), max(ylim_lo, ylim_hi)
    data_ticks = [float(t) for t in ax.get_yticks() if lo_lim - 1e-9 <= float(t) <= hi_lim + 1e-9]
    span = max(data_top - data_bot, abs(ylim_hi - ylim_lo), 1e-6)

    ax_h_pt = max(ax.get_position().height * ax.figure.get_figheight() * 72.0, 50.0)
    font_pt = max(float(active.tick_size) - 0.5, 5.5)
    n_levels = max(lvl for *_, lvl in placed) + 1
    tier_pt = font_pt + 5.0
    data_height = max(data_top - min(ylim_lo, data_bot), span)
    frac_for_brackets = min(0.48, (n_levels * tier_pt + 5.0) / ax_h_pt)
    if frac_for_brackets < 0.48:
        step = data_height * (tier_pt / max(ax_h_pt * (1.0 - frac_for_brackets), 24.0))
    else:
        step = data_height * 0.14
    step = max(step, 0.09 * span)
    base_gap = max(0.045 * span, 0.30 * step)
    tip_h = max(0.018 * span, 0.16 * step)
    text_gap = max(0.012 * span, 0.11 * step)

    records: list[dict[str, Any]] = []
    highest_y = data_top
    for x0, x1, p, lvl in placed:
        y_foot = data_top + base_gap + lvl * step
        y_bar = y_foot + tip_h
        label = format_p_bracket(p, stars=stars)
        lines = ax.plot(
            [x0, x0, x1, x1],
            [y_foot, y_bar, y_bar, y_foot],
            color=active.ink,
            lw=0.6,
            solid_capstyle="butt",
            solid_joinstyle="miter",
            zorder=6,
            clip_on=True,
        )
        tag("significance", *lines)
        txt = ax.text(
            0.5 * (x0 + x1),
            y_bar + text_gap,
            label,
            ha="center",
            va="bottom",
            color=active.ink,
            fontproperties=house_font(font_pt),
            zorder=7,
            clip_on=True,
        )
        tag("stat_text", txt)
        highest_y = max(highest_y, y_bar + text_gap + 0.65 * step)
        records.append({"x0": x0, "x1": x1, "y": y_bar, "y_foot": y_foot, "text": label, "level": lvl, "p": p})

    new_hi = max(ylim_hi, highest_y)
    ax.set_ylim(ylim_lo, new_hi)
    if new_hi > ylim_hi and data_ticks:
        ax.set_yticks(data_ticks)
    ax._brainplot_brackets = records
    note("Brackets show p values as given by the user.")
    if stars:
        note("Stars: * p < 0.05, ** p < 0.01, *** p < 0.001, n.s. p >= 0.05.")
    return records
