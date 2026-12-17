"""Descriptive, publication-ready distribution and agreement plots from CSV."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import tempfile

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import norm

from brainplot._preset_style import SERIES_MARKERS, rc_params
from brainplot._style import resolve_active_style, resolve_style, style_rc_overrides

INK = "#26363C"
QUIET = "#5B6870"
RULE = "#DDE5E6"
COLORS = ("#1F6268", "#A44D22", "#42568F", "#7E4565", "#6F601B", "#4C5357")
DASHES = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (1, 1, 3, 1)))
KIND_FIELDS = {
    "ecdf": {"value", "group", "group_order", "x_label"},
    "paired-delta": {"before", "after", "author_interval", "x_label"},
    "agreement": {"before", "after", "x_label", "y_label"},
    "normal-qq": {"value", "y_label"},
    "quantile-shift": {"value", "group", "group_order", "probabilities", "y_label"},
}
REQUIRED = {
    "ecdf": {"value"},
    "paired-delta": {"before", "after"},
    "agreement": {"before", "after"},
    "normal-qq": {"value"},
    "quantile-shift": {"value", "group", "group_order"},
}
DEFAULT_TITLES = {
    "ecdf": "Empirical cumulative distribution",
    "paired-delta": "Within-pair change",
    "agreement": "Agreement by measurement magnitude",
    "normal-qq": "Normal quantile comparison",
    "quantile-shift": "Between-group differences across quantiles",
}


def _validate(spec):
    if not isinstance(spec, dict):
        raise ValueError("spec must be a JSON object")
    kind = spec.get("kind")
    if not isinstance(kind, str) or kind not in KIND_FIELDS:
        raise ValueError(f"kind must be one of {', '.join(KIND_FIELDS)}")
    common = {"kind", "data", "out", "title", "subtitle", "width_mm", "dpi", "preset"}
    required = REQUIRED[kind] | {"data", "out"}
    if unknown := spec.keys() - common - KIND_FIELDS[kind]:
        raise ValueError(f"unknown {kind} spec fields: {', '.join(sorted(unknown))}")
    if absent := required - spec.keys():
        raise ValueError(f"missing {kind} spec fields: {', '.join(sorted(absent))}")
    for key in (required - {"group_order"}) | {"title", "subtitle", "preset", "x_label", "y_label", "group"}:
        if key in spec and (not isinstance(spec[key], str) or not spec[key].strip()):
            raise ValueError(f"{key} must be a nonempty string")
    if kind in {"paired-delta", "agreement"} and spec["before"] == spec["after"]:
        raise ValueError("before and after must be distinct columns")
    if kind in {"ecdf", "quantile-shift"} and "group" in spec and spec["value"] == spec["group"]:
        raise ValueError("value and group must be distinct columns")
    if "group_order" in spec and "group" not in spec:
        raise ValueError("group_order requires group")
    width, dpi = spec.get("width_mm", 155), spec.get("dpi", 600)
    if type(width) not in (int, float) or not 95 <= width <= 240:
        raise ValueError("width_mm must be between 95 and 240")
    if type(dpi) is not int or not 150 <= dpi <= 1200:
        raise ValueError("dpi must be an integer between 150 and 1200")
    return kind, width, dpi


def _numeric(frame, name):
    if name not in frame:
        raise ValueError(f"column not found: {name}")
    try:
        values = pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=float)
    except (ValueError, TypeError) as err:
        raise ValueError(f"{name!r} must contain numbers only") from err
    if not np.isfinite(values).all():
        raise ValueError(f"{name!r} has missing or non-finite numeric values")
    return values


def _groups(frame, spec, values):
    key = spec.get("group")
    if key is None:
        return [("All observations", values)]
    if key not in frame:
        raise ValueError(f"column not found: {key}")
    group = frame[key].astype("string")
    if group.isna().any() or group.str.strip().eq("").any():
        raise ValueError(f"{key!r} contains a missing or blank group")
    seen = list(dict.fromkeys(group))
    order = spec.get("group_order", seen)
    if (
        not isinstance(order, list)
        or not all(isinstance(item, str) for item in order)
        or len(order) != len(set(order))
        or set(order) != set(seen)
    ):
        raise ValueError("group_order must name each observed group exactly once")
    if len(order) > len(COLORS):
        raise ValueError(f"at most {len(COLORS)} groups can be distinguished")
    return [(g, values[group.eq(g).to_numpy(dtype=bool)]) for g in order]


def _tone_tokens(style):
    if style is not None and style.tone != "cool":
        return style.ink, style.muted, style.guide, style.spine
    return INK, QUIET, RULE, "#687B80"


def _palette_for(style):
    if style is not None and style.colors != resolve_style("brain-paper").colors:
        return tuple(style.colors) + COLORS
    return COLORS


def _axes(ax, grid_axis="y", style=None):
    ink_col, quiet_col, rule_col, spine_col = _tone_tokens(style)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(spine_col)
        ax.spines[side].set_linewidth(0.65)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=rule_col, linewidth=0.55)
    ax.tick_params(colors=quiet_col, labelsize=8, length=3)
    for label in (ax.xaxis.label, ax.yaxis.label):
        label.set_color(ink_col)
        label.set_fontsize(9)


def _ecdf(ax, groups, spec, style=None):
    _axes(ax, style=style)
    cols = _palette_for(style)
    use_acc = bool(style is not None and style.accessible)
    all_values = np.concatenate([values for _, values in groups])
    lo, hi = float(all_values.min()), float(all_values.max())
    pad = (hi - lo) * 0.045 or max(abs(lo) * 0.02, 0.25)
    for idx, (name, values) in enumerate(groups):
        x, multiplicity = np.unique(values, return_counts=True)
        proportion = np.cumsum(multiplicity) / len(values)
        xs = np.r_[lo - pad, x, hi + pad]
        ys = np.r_[0, proportion, 1]
        step_kw = dict(
            where="post",
            color=cols[idx],
            linestyle=DASHES[idx],
            linewidth=1.8,
            label=f"{name}  (n={len(values)})",
        )
        if use_acc:
            step_kw["marker"] = SERIES_MARKERS[idx % len(SERIES_MARKERS)]
            step_kw["markevery"] = max(1, len(xs) // 8)
            step_kw["markersize"] = 4.0
        ax.step(xs, ys, **step_kw)
    ax.set(
        xlim=(lo - pad, hi + pad),
        ylim=(-0.025, 1.025),
        xlabel=spec.get("x_label", spec["value"]),
        ylabel="Observations at or below (%)",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if spec.get("group") is not None:
        ax.legend(frameon=False, loc="lower right", fontsize=8)
    return {
        "group_sizes": {name: len(values) for name, values in groups},
        "definition": "Right-continuous empirical CDF; ties combined",
    }


def _pair_diff(before, after):
    if before.size < 2:
        raise ValueError("paired figures need at least two complete paired rows")
    diff = after - before
    if not np.isfinite(diff).all():
        raise ValueError("paired differences overflowed")
    return diff


def _paired(ax, before, after, spec, style=None):
    _axes(ax, grid_axis="x", style=style)
    _, quiet_col, _, _ = _tone_tokens(style)
    cols = _palette_for(style)
    use_acc = bool(style is not None and style.accessible)
    diff = _pair_diff(before, after)
    avg = float(diff.mean())
    if not np.isfinite(avg):
        raise ValueError("mean paired difference overflowed")
    # Seeded vertical jitter separates repeated differences without imposing slanted stripes.
    steps = np.random.default_rng(411).uniform(-0.12, 0.12, len(diff))
    ordered = np.sort(diff)
    ax.scatter(
        ordered,
        np.ones(len(diff)) + steps,
        s=22,
        marker="s" if use_acc else "o",
        color=cols[0],
        alpha=0.65,
        edgecolor="white",
        linewidth=0.4,
    )
    interval = spec.get("author_interval")
    if interval is not None:
        if (
            not isinstance(interval, dict)
            or set(interval) != {"low", "high", "label"}
            or any(type(interval[x]) not in (int, float) or not np.isfinite(interval[x]) for x in ("low", "high"))
            or not interval["low"] <= avg <= interval["high"]
            or not isinstance(interval["label"], str)
            or not interval["label"].strip()
        ):
            raise ValueError("author_interval needs finite low/high around mean and a nonempty label")
        ax.plot([interval["low"], interval["high"]], [0, 0], color=cols[1], solid_capstyle="round", linewidth=1.7)
    ax.scatter(avg, 0, s=44, marker="D", color=cols[1], edgecolor="white", linewidth=0.55, zorder=4)
    ax.axvline(0, color=quiet_col, linestyle="--", linewidth=0.9)
    ax.set(
        ylim=(-0.4, 1.52),
        yticks=[0, 1],
        yticklabels=[interval["label"] if interval else "Mean", "Individual pairs"],
        xlabel=spec.get("x_label", f"{spec['after']} − {spec['before']}"),
    )
    return {
        "pairs": len(diff),
        "mean_difference": avg,
        "author_interval": interval,
        "definition": "After minus before within each input row; no interval computed",
    }


def _agreement(ax, before, after, spec, style=None):
    _axes(ax, style=style)
    _, quiet_col, rule_col, _ = _tone_tokens(style)
    cols = _palette_for(style)
    use_acc = bool(style is not None and style.accessible)
    diff = _pair_diff(before, after)
    mean = before / 2 + after / 2
    bias, sd = float(diff.mean()), float(diff.std(ddof=1))
    low, high = bias - 1.96 * sd, bias + 1.96 * sd
    if not np.isfinite([bias, low, high]).all():
        raise ValueError("agreement limits overflowed")
    ax.scatter(
        mean,
        diff,
        s=26,
        marker="s" if use_acc else "o",
        color=cols[0],
        alpha=0.78,
        linewidth=0.5,
        edgecolor="white",
    )
    ax.axhline(0, color=rule_col, linewidth=1)
    ax.axhline(bias, label=f"Bias  {bias:.3g}", color=cols[1], linestyle="-." if use_acc else "-", linewidth=1.4)
    ax.axhline(low, label=f"Limits  [{low:.3g}, {high:.3g}]", color=quiet_col, linestyle="--", linewidth=0.95)
    ax.axhline(high, color=quiet_col, linestyle="--", linewidth=0.95)
    ax.set(
        xlabel=spec.get("x_label", "Mean of the two measurements"),
        ylabel=spec.get("y_label", f"{spec['after']} − {spec['before']}"),
    )
    ax.legend(frameon=False, fontsize=8, loc="best")
    return {
        "pairs": len(diff),
        "bias": bias,
        "limits_of_agreement": [low, high],
        "definition": "Mean paired difference ± 1.96 sample SD; descriptive limits, not confidence intervals",
    }


def _qq(ax, values, spec, style=None):
    _axes(ax, style=style)
    cols = _palette_for(style)
    use_acc = bool(style is not None and style.accessible)
    if values.size < 4:
        raise ValueError("normal-qq needs at least four observations")
    positions = (np.arange(1, values.size + 1) - 0.5) / values.size
    quantiles = norm.ppf(positions)
    y = np.sort(values)
    q25, q75 = np.quantile(values, [0.25, 0.75])
    z25, z75 = norm.ppf([0.25, 0.75])
    slope = (q75 - q25) / (z75 - z25)
    intercept = q25 - slope * z25
    line = intercept + slope * quantiles[[0, -1]]
    if not np.isfinite(line).all():
        raise ValueError("normal-qq reference line overflowed")
    ax.plot(quantiles[[0, -1]], line, color=cols[1], linewidth=1.05, linestyle="--", label="Quartile reference")
    ax.scatter(
        quantiles,
        y,
        color=cols[0],
        marker="^" if use_acc else "o",
        linewidth=0.5,
        edgecolor="white",
        s=27,
        zorder=4,
    )
    ax.set(xlabel="Theoretical standard-normal quantile", ylabel=spec.get("y_label", spec["value"]))
    ax.legend(frameon=False, fontsize=8, loc="best")
    return {"n": len(values), "positions": "(rank − 0.5) / n", "reference": "Line through Q1 and Q3; no test"}


def _quantile_shift(ax, groups, spec, style=None):
    _axes(ax, style=style)
    _, quiet_col, _, _ = _tone_tokens(style)
    cols = _palette_for(style)
    use_acc = bool(style is not None and style.accessible)
    if len(groups) != 2 or any(len(values) < 4 for _, values in groups):
        raise ValueError("quantile-shift needs exactly two groups, each with at least four observations")
    default = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    probs = spec.get("probabilities", default)
    if (
        not isinstance(probs, list)
        or not 2 <= len(probs) <= 21
        or any(type(p) not in (int, float) or not 0 < p < 1 for p in probs)
        or any(a >= b for a, b in zip(probs, probs[1:]))
    ):
        raise ValueError("probabilities must be 2–21 strictly increasing numbers between 0 and 1")
    (a, va), (b, vb) = groups
    delta = np.quantile(vb, probs) - np.quantile(va, probs)
    if not np.isfinite(delta).all():
        raise ValueError("quantile differences overflowed")
    ax.axhline(0, color=quiet_col, linewidth=0.9, linestyle="--")
    ax.plot(
        probs,
        delta,
        color=cols[0],
        linestyle="-." if use_acc else "-",
        linewidth=1.6,
        marker="s" if use_acc else "o",
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.55,
    )
    ax.set(xlim=(0, 1), xlabel="Quantile (%)", ylabel=spec.get("y_label", f"{b} − {a}"))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    return {
        "group_sizes": {a: len(va), b: len(vb)},
        "probabilities": probs,
        "differences": delta.tolist(),
        "definition": "Second group's empirical quantile minus first; no interval",
    }


def draw_distribution(frame, spec):
    """Return a live Matplotlib figure and numerical facts. The caller closes it."""
    kind, width, _ = _validate(spec)
    if frame.empty:
        raise ValueError("input table has no data rows")
    if not frame.columns.is_unique:
        raise ValueError("input must not contain duplicate columns")
    active_style = resolve_active_style(spec.get("preset"))
    ink_col, quiet_col, _, _ = _tone_tokens(active_style)
    params = rc_params(spec.get("preset", "brain-paper"))
    if active_style.tone != "cool":
        params = {**params, **style_rc_overrides(active_style)}
    with mpl.rc_context(params):
        fig, ax = plt.subplots(figsize=(width / 25.4, (width * 0.71) / 25.4), layout="constrained")
        try:
            title = spec.get("title", DEFAULT_TITLES[kind])
            fig.suptitle(title, x=0.06, ha="left", fontsize=13, fontweight="semibold", color=ink_col)
            if subtitle := spec.get("subtitle"):
                ax.set_title(subtitle, loc="left", color=quiet_col, fontsize=8, pad=9)
            if kind in {"ecdf", "quantile-shift"}:
                grouped = _groups(frame, spec, _numeric(frame, spec["value"]))
                facts = (_ecdf if kind == "ecdf" else _quantile_shift)(ax, grouped, spec, style=active_style)
            elif kind in {"paired-delta", "agreement"}:
                before, after = (_numeric(frame, spec[c]) for c in ("before", "after"))
                facts = (_paired if kind == "paired-delta" else _agreement)(ax, before, after, spec, style=active_style)
            else:
                facts = _qq(ax, _numeric(frame, spec["value"]), spec, style=active_style)
        except Exception:
            plt.close(fig)
            raise
    return fig, facts


def plot_distribution(spec, base_dir=None):
    """Render a checked CSV spec to versioned PNG, editable SVG and metadata JSON."""
    _, _, dpi = _validate(spec)
    base_dir = Path(base_dir or ".")
    path = (base_dir / spec["data"]).resolve()
    data = path.read_bytes()
    # Pandas otherwise silently renames duplicate CSV headers.
    import csv

    header = next(csv.reader(io.StringIO(data.decode("utf-8-sig"))), [])
    if not header or not all(name.strip() for name in header) or len(set(header)) != len(header):
        raise ValueError("input CSV needs nonempty, unique column names")
    dtypes = {spec["group"]: "string"} if "group" in spec else None
    frame = pd.read_csv(io.BytesIO(data), dtype=dtypes)
    fig, facts = draw_distribution(frame, spec)
    stem = (base_dir / spec["out"]).resolve()
    if stem.suffix in {".svg", ".png", ".json"}:
        plt.close(fig)
        raise ValueError("out must be a file stem, without an output format suffix")
    paths = {}
    try:
        stem.parent.mkdir(parents=True, exist_ok=True)
        # Render both formats before reserving any final output name.
        with tempfile.TemporaryDirectory(dir=stem.parent, prefix=".distribution-") as temp:
            temp = Path(temp)
            with mpl.rc_context({"svg.fonttype": "none"}):
                fig.savefig(temp / "plot.svg", facecolor="white", metadata={"Date": None})
                fig.savefig(temp / "plot.png", facecolor="white", dpi=dpi)
            metadata = {
                "spec": spec,
                "input_sha256": hashlib.sha256(data).hexdigest(),
                "matplotlib": mpl.__version__,
                "facts": facts,
            }
            (temp / "run.json").write_text(
                json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            for version in range(1, 10000):
                prefix = str(stem) if version == 1 else f"{stem}_v{version:02d}"
                paths = {"png": Path(prefix + ".png"), "svg": Path(prefix + ".svg"), "run": Path(prefix + "_run.json")}
                claimed = []
                try:
                    for key, file in paths.items():
                        src = temp / ("run.json" if key == "run" else f"plot.{key}")
                        with file.open("xb") as dest:
                            claimed.append(file)
                            dest.write(src.read_bytes())
                    break
                except FileExistsError:
                    for file in claimed:
                        file.unlink()
                except Exception:
                    for file in claimed:
                        file.unlink()
                    raise
            else:
                raise RuntimeError("no unused output version")
    finally:
        plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="JSON configuration; paths relative to this file")
    args = parser.parse_args()
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        paths = plot_distribution(spec, args.spec.resolve().parent)
    except (OSError, ValueError, RuntimeError) as err:
        parser.exit(2, f"{parser.prog}: {err}\n")
    for path in paths.values():
        print(path)


if __name__ == "__main__":
    main()
