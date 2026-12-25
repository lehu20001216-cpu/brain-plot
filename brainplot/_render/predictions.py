"""Model prediction plots (from lme4 / emmeans / ggeffects / predict / statsmodels tables).

Draws user-supplied predicted values and asymmetric confidence intervals without
fitting or computing any statistical model (U2). Continuous ``x`` is drawn as a
line and shaded band; categorical ``x`` as dots and error bars.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .._auto import UNSET
from .._parts import note, tag, with_colors_and_dashes
from ._axes import apply_style, house_font, legend_above, new_ax

__all__ = ["is_prediction_table", "plot_model_predictions", "prediction_roles"]

_PRED_COLS = ("predicted", "emmean", "fit", "estimate", "mean", "y", "prob", "response")
_CI_PAIRS = (
    ("conf.low", "conf.high"),
    ("lower.CL", "upper.CL"),
    ("asymp.LCL", "asymp.UCL"),
    ("lwr", "upr"),
    ("ci_low", "ci_high"),
    ("lower", "upper"),
)
_META_COLS = frozenset({"std.error", "SE", "se", "df", "p.value", "statistic", "t.ratio", "z.ratio", "effect"})


def is_prediction_table(data: Any) -> bool:
    """Return True if *data* is a pandas DataFrame (model prediction table)."""
    return hasattr(data, "columns") and hasattr(data, "dtypes")


def _is_numeric_col(df: Any, col: str) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]))


def _find_y_and_ci(df: Any, y: str | None) -> tuple[str, str | None, str | None]:
    cols = list(df.columns)
    if y is not None:
        if y not in cols:
            raise ValueError(f"bp.stats.sweep(): column y={y!r} not found; available: {cols}.")
        y_col = y
    else:
        y_col = next((c for c in _PRED_COLS if c in cols and _is_numeric_col(df, c)), None)
        if y_col is None:
            raise ValueError(
                f"bp.stats.sweep(): no prediction column found (expected one of {list(_PRED_COLS)}); "
                f"available: {cols}. Specify with y=."
            )
    if not _is_numeric_col(df, y_col):
        raise ValueError(f"bp.stats.sweep(): prediction column {y_col!r} must be numeric.")

    lo_col = hi_col = None
    for lo_name, hi_name in _CI_PAIRS:
        has_lo, has_hi = lo_name in cols, hi_name in cols
        if has_lo and has_hi:
            lo_col, hi_col = lo_name, hi_name
            break
        if has_lo or has_hi:
            present = lo_name if has_lo else hi_name
            missing = hi_name if has_lo else lo_name
            raise ValueError(f"bp.stats.sweep(): found {present!r} without its pair {missing!r}; available: {cols}.")
    return y_col, lo_col, hi_col


def _resolve_columns(
    df: Any,
    x: str | None,
    y: str | None,
    hue: str | bool | None,
    *,
    exclude: Sequence[str] = (),
) -> tuple[str, str, str | None, str | None, str | None]:
    cols = list(df.columns)
    y_col, lo_col, hi_col = _find_y_and_ci(df, y)
    reserved = {y_col, lo_col, hi_col, *exclude} | _META_COLS
    if isinstance(hue, str):
        reserved.add(hue)

    if x is not None:
        if not isinstance(x, str) or x not in cols:
            raise ValueError(f"bp.stats.sweep(): column x={x!r} not found; available: {cols}.")
        x_col = x
    elif "x" in cols and "x" not in reserved:
        x_col = "x"
    else:
        x_col = next((c for c in cols if c not in reserved and c not in ("group", "facet")), None)
        if x_col is None:
            raise ValueError(f"bp.stats.sweep(): could not infer x column; specify with x=. Available: {cols}.")

    if hue is False:
        hue_col = None
    elif isinstance(hue, str):
        if hue not in cols:
            raise ValueError(f"bp.stats.sweep(): column hue={hue!r} not found; available: {cols}.")
        hue_col = hue
    elif "group" in cols and "group" != x_col and "group" not in reserved:
        hue_col = "group"
    else:
        others = [
            c
            for c in cols
            if c not in reserved
            and c not in (x_col, "facet")
            and not _is_numeric_col(df, c)
            and 2 <= df[c].nunique() <= 12
        ]
        hue_col = others[0] if others else None

    return x_col, y_col, lo_col, hi_col, hue_col


def prediction_roles(
    df: Any,
    kwargs: dict[str, Any],
    split: Any,
    places: tuple[Any, ...],
    chosen: dict[str, Any],
) -> tuple[Any, tuple[Any, ...], list[Any]]:
    """Infer ``x``, ``hue``, and panel ``split`` columns for a model prediction table."""
    if not is_prediction_table(df) or df.empty:
        return df, places, []
    exclude = [str(p) for p in places]
    x_given, y_given, hue_given = kwargs.get("x"), kwargs.get("y"), kwargs.get("hue")
    x_col, y_col, lo_col, hi_col, hue_col = _resolve_columns(df, x_given, y_given, hue_given, exclude=exclude)
    if x_given is None:
        kwargs["x"] = x_col
        chosen["x"] = x_col
    if hue_given is None and hue_col is not None:
        kwargs["hue"] = hue_col
        chosen["hue"] = hue_col

    reserved = {x_col, y_col, lo_col, hi_col, hue_col, *exclude} | _META_COLS
    extras = [
        c
        for c in df.columns
        if c not in reserved and 2 <= df[c].nunique() <= 12 and (c == "facet" or not _is_numeric_col(df, c))
    ]
    if "facet" in extras:
        extras = ["facet", *[c for c in extras if c != "facet"]]

    if split is UNSET and not places and extras:
        picked = tuple(extras[:2])
        places = picked
        chosen["split"] = picked[0] if len(picked) == 1 else picked
        extras = extras[2:]
    return df, places, extras


def _check_no_duplicate_rows(
    df: Any,
    x_col: str,
    hue_col: str | None,
    y_col: str,
    lo_col: str | None,
    hi_col: str | None,
) -> None:
    """Refuse tables where multiple rows share the same (x, hue), naming the columns that tell them apart."""
    keys = [x_col] if hue_col is None else [x_col, hue_col]
    dups = df[df.duplicated(subset=keys, keep=False)]
    if dups.empty:
        return
    skip = {x_col, hue_col, y_col, lo_col, hi_col} | _META_COLS
    differ = [c for c in df.columns if c not in skip and dups.groupby(keys, observed=True)[c].nunique().max() > 1]
    hint = f" differing columns: {differ}. Pass split={differ[0]!r}" if differ else " pass split="
    raise ValueError(
        f"bp.stats.sweep(): multiple rows share the same {' and '.join(keys)} ({len(dups)} colliding rows);{hint} "
        "or filter the table so each cell has one prediction."
    )


def _resolve_raw(raw: Any, x_col: str, y_col: str, raw_y: str | None) -> tuple[Any, str, str]:
    if not hasattr(raw, "columns"):
        raise TypeError(f"bp.stats.sweep(): raw= must be a pandas DataFrame; got {type(raw).__name__}.")
    cols = list(raw.columns)
    if x_col not in cols:
        raise ValueError(f"bp.stats.sweep(): raw= DataFrame is missing x column {x_col!r}; available: {cols}.")
    if raw_y is not None:
        if raw_y not in cols:
            raise ValueError(f"bp.stats.sweep(): raw_y={raw_y!r} not found in raw=; available: {cols}.")
        ry_col = raw_y
    elif y_col in cols:
        ry_col = y_col
    else:
        from .modalities import _only_value_column

        ry_col = _only_value_column(raw, x_col, "raw data")
    return raw, x_col, ry_col


def _validate_bounds(yv: np.ndarray, lo: np.ndarray | None, hi: np.ndarray | None) -> None:
    if not np.isfinite(yv).all():
        raise ValueError("bp.stats.sweep(): predicted values must all be finite.")
    if lo is not None and hi is not None:
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            raise ValueError("bp.stats.sweep(): confidence interval bounds must all be finite.")
        if np.any(lo > yv + 1e-9) or np.any(hi < yv - 1e-9):
            raise ValueError(
                "bp.stats.sweep(): interval bounds must surround the predicted values (low <= predicted <= high)."
            )


def _draw_continuous(
    ax: Any,
    df: Any,
    x_col: str,
    y_col: str,
    lo_col: str | None,
    hi_col: str | None,
    hue_col: str | None,
    hues: list[str | None],
    active: Any,
    dash: Sequence[Any],
    raw_info: tuple[Any, str, str] | None,
) -> None:
    for i, h in enumerate(hues):
        sub = df if h is None else df[df[hue_col].astype(str) == h]
        sub = sub.sort_values(x_col)
        xv = np.asarray(sub[x_col], dtype=float)
        yv = np.asarray(sub[y_col], dtype=float)
        lo = np.asarray(sub[lo_col], dtype=float) if lo_col else None
        hi = np.asarray(sub[hi_col], dtype=float) if hi_col else None
        _validate_bounds(yv, lo, hi)
        col = active.colors[i % len(active.colors)]
        if raw_info is not None:
            raw_df, rx_col, ry_col = raw_info
            rsub = raw_df if (h is None or hue_col not in raw_df.columns) else raw_df[raw_df[hue_col].astype(str) == h]
            tag(
                "point",
                ax.scatter(
                    np.asarray(rsub[rx_col], dtype=float),
                    np.asarray(rsub[ry_col], dtype=float),
                    s=9,
                    color=col,
                    alpha=0.25,
                    lw=0,
                    zorder=1.5,
                ),
                item=i,
            )
        if lo is not None and hi is not None:
            tag("band", ax.fill_between(xv, lo, hi, color=col, alpha=0.18, lw=0, zorder=2), item=i)
        tag("line", *ax.plot(xv, yv, color=col, lw=1.4, ls=dash[i], label=h, zorder=3), item=i)


def _draw_categorical(
    ax: Any,
    df: Any,
    x_col: str,
    y_col: str,
    lo_col: str | None,
    hi_col: str | None,
    hue_col: str | None,
    hues: list[str | None],
    order: Sequence[str] | None,
    active: Any,
    raw_info: tuple[Any, str, str] | None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    from .modalities import _name_categories

    levels = [str(v) for v in order] if order is not None else list(dict.fromkeys(df[x_col].astype(str)))
    pos = np.arange(len(levels), dtype=float)
    n_h = len(hues)
    half = min(0.22, 0.09 * n_h) if n_h > 1 else 0.0
    offsets = np.linspace(-half, half, n_h) if n_h > 1 else np.array([0.0])
    rng = np.random.default_rng(0)

    for i, h in enumerate(hues):
        sub = df if h is None else df[df[hue_col].astype(str) == h]
        col = active.colors[i % len(active.colors)]
        xs_list, ys_list, lo_list, hi_list = [], [], [], []
        for g_i, lvl in enumerate(levels):
            cell = sub[sub[x_col].astype(str) == lvl]
            if cell.empty:
                continue
            x_at = float(pos[g_i] + offsets[i])
            xs_list.append(x_at)
            ys_list.append(float(cell[y_col].iloc[0]))
            if lo_col and hi_col:
                lo_list.append(float(cell[lo_col].iloc[0]))
                hi_list.append(float(cell[hi_col].iloc[0]))
            if raw_info is not None:
                raw_df, rx_col, ry_col = raw_info
                rsub = raw_df[raw_df[rx_col].astype(str) == lvl]
                if h is not None and hue_col in raw_df.columns:
                    rsub = rsub[rsub[hue_col].astype(str) == h]
                rvals = np.asarray(rsub[ry_col], dtype=float)
                rvals = rvals[np.isfinite(rvals)]
                if rvals.size:
                    jitter = rng.uniform(-0.06, 0.06, size=rvals.size)
                    tag("point", ax.scatter(x_at + jitter, rvals, s=9, color=col, alpha=0.25, lw=0, zorder=1.5), item=i)
        xs = np.asarray(xs_list, dtype=float)
        yv = np.asarray(ys_list, dtype=float)
        lo = np.asarray(lo_list, dtype=float) if lo_col else None
        hi = np.asarray(hi_list, dtype=float) if hi_col else None
        _validate_bounds(yv, lo, hi)
        if lo is not None and hi is not None:
            bars = ax.errorbar(
                xs,
                yv,
                yerr=[yv - lo, hi - yv],
                fmt="none",
                ecolor=col,
                elinewidth=1.2,
                capsize=2.2,
                capthick=0.8,
                zorder=3,
            )
            tag("errorbar", *bars[1], *bars[2], item=i)
        dots = ax.plot(
            xs,
            yv,
            ls="none",
            color=col,
            marker="o",
            ms=4.8,
            mfc=col,
            mec="white",
            mew=0.6,
            label=h,
            zorder=4,
        )
        tag("estimate", *dots, item=i)

    ax.set_xlim(-0.45, len(levels) - 0.55)
    _name_categories(ax, levels)
    return levels, pos, offsets


def plot_model_predictions(
    data: Any,
    *,
    x: str | None = None,
    y: str | None = None,
    hue: str | bool | None = None,
    order: Sequence[str] | None = None,
    hue_order: Sequence[str] | None = None,
    raw: Any = None,
    raw_y: str | None = None,
    p_values: Any = None,
    stars: bool = False,
    threshold: float | None = None,
    colors: Sequence[Any] | Mapping[str, Any] | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    ax: Any = None,
    style: Any = None,
) -> Any:
    """Draw user-supplied mixed-model predictions (continuous line+band or categorical dots+bars)."""
    from .modalities import _axis_label, _figsize

    if data.empty:
        raise ValueError("bp.stats.sweep(): prediction table must not be empty.")
    x_col, y_col, lo_col, hi_col, hue_col = _resolve_columns(data, x, y, hue)
    _check_no_duplicate_rows(data, x_col, hue_col, y_col, lo_col, hi_col)
    categorical = order is not None or not _is_numeric_col(data, x_col)
    if hue_col is not None:
        hues: list[str | None] = (
            [str(h) for h in hue_order] if hue_order is not None else list(dict.fromkeys(data[hue_col].astype(str)))
        )
    else:
        hues = [None]

    raw_info = _resolve_raw(raw, x_col, y_col, raw_y) if raw is not None else None
    figsize = _figsize(list(dict.fromkeys(data[x_col].astype(str)))) if categorical else None
    ax = new_ax(ax, figsize=figsize, mode="behavior" if categorical else "erp", style=style)
    active = apply_style(ax, style, n_series=len(hues))
    active, dash = with_colors_and_dashes(active, colors, [h or "" for h in hues])
    if threshold is not None:
        tag("reference", ax.axhline(threshold, color="0.6", lw=0.6, ls="--", zorder=1))

    if categorical:
        levels, pos, offsets = _draw_categorical(
            ax, data, x_col, y_col, lo_col, hi_col, hue_col, hues, order, active, raw_info
        )
        if p_values is not None:
            from .._brackets import draw_p_brackets

            if hue_col is not None:
                positions = {
                    f"{levels[g]}/{hues[h]}": float(pos[g] + offsets[h])
                    for g in range(len(levels))
                    for h in range(len(hues))
                }
                fallback = {str(g): float(p) for g, p in zip(levels, pos)}
            else:
                positions = {str(g): float(p) for g, p in zip(levels, pos)}
                fallback = None
            draw_p_brackets(
                ax,
                p_values,
                positions,
                active,
                stars=stars,
                fallback_positions=fallback,
                caller="bp.stats.sweep",
            )
    else:
        _draw_continuous(ax, data, x_col, y_col, lo_col, hi_col, hue_col, hues, active, dash, raw_info)

    ax.set_xlabel(xlabel if xlabel is not None else _axis_label(x_col), fontproperties=house_font(active.font_size))
    default_y = (
        _axis_label(raw_info[2])
        if raw_info is not None and y_col in ("predicted", "emmean", "fit")
        else _axis_label(y_col)
    )
    ax.set_ylabel(ylabel if ylabel is not None else default_y, fontproperties=house_font(active.font_size))
    if hue_col is not None and len(hues) > 1:
        legend_above(ax, active)
        note(f"Colours: {hue_col}.")
    if lo_col and hi_col:
        note(f"Model predictions ({y_col}) and intervals ({lo_col}, {hi_col}) as given by the user.")
    else:
        note(f"Model predictions ({y_col}) as given by the user.")
    if raw_info is not None:
        note("Pale dots: raw observations.")
    return ax
