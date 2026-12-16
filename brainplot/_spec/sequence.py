"""Descriptive event-sequence figures from observed, non-overlapping intervals.

CSV columns: subject, state, start_ms, end_ms; optional trial. Times are aligned
to a common origin by the caller. An uncovered interval is not a state. No
inference, smoothing, gap filling, or group-level unit-of-analysis assumptions.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import textwrap

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

from brainplot._preset_style import MM, PALETTES, get_preset, rc_params

MODES = {
    "transitions": ("Successive state transitions", "Within-track event pairs · percentages by origin state"),
    "scanpath": ("Event timeline by track", "Observed intervals at their recorded onset and duration"),
    "occupancy": (
        "State occupancy over time",
        "Fraction of all track-time in each bin · uncovered time shown separately",
    ),
    "dwell": ("Dwell time by state", "Each point is an observed interval · box shows median and quartiles"),
}
REQUIRED = {"subject", "state", "start_ms", "end_ms"}
STATE_COLORS = (*PALETTES["okabe_ito"], "#675397", "#765027", "#3B6870", "#873453", "#60656C")
HATCHES = ("", "//", "\\\\", "xx", "..", "++", "oo", "||", "OO", "--", "**", "///")
INK = "#203043"
MUTED = "#546577"
RULE = "#DCE4EA"
PAPER = "#FFFFFF"
GAP = "#E8EDF2"


@dataclass(frozen=True)
class Event:
    start: float
    end: float
    state: str


@dataclass(frozen=True)
class Dataset:
    tracks: dict[tuple[str, str], list[Event]]
    states: tuple[str, ...]
    sha256: str


def load(path: str | Path, state_order=None) -> Dataset:
    payload = Path(path).read_bytes()
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    headers = reader.fieldnames or []
    if not REQUIRED.issubset(headers) or len(headers) != len(set(headers)):
        raise ValueError(f"CSV requires unique column names and {', '.join(sorted(REQUIRED))}")
    tracks: dict[tuple[str, str], list[Event]] = {}
    observed = set()
    for row in reader:
        n = reader.line_num
        if None in row or any(v is None for v in row.values()):
            raise ValueError(f"line {n}: malformed CSV row")
        who, state = row["subject"].strip(), row["state"].strip()
        trial = row.get("trial", "").strip()
        if not who or not state or ("trial" in headers and not trial):
            raise ValueError(f"line {n}: empty subject, trial or state")
        try:
            start, end = float(row["start_ms"]), float(row["end_ms"])
        except (ValueError, TypeError) as e:
            raise ValueError(f"line {n}: start_ms and end_ms must be numbers") from e
        if not all(map(math.isfinite, (start, end, end - start))) or start >= end:
            raise ValueError(f"line {n}: interval must have finite endpoints and strictly positive duration")
        tracks.setdefault((who, trial), []).append(Event(start, end, state))
        observed.add(state)
    if not tracks:
        raise ValueError("CSV has no events")
    for key, events in tracks.items():
        events.sort(key=lambda e: (e.start, e.end))
        if any(b.start < a.end for a, b in zip(events, events[1:])):
            raise ValueError(f"overlapping intervals in track {key!r}; intervals must be disjoint")
    if state_order is None:
        states = tuple(sorted(observed, key=lambda x: (x.casefold(), x)))
    else:
        if not isinstance(state_order, (list, tuple)) or any(not isinstance(s, str) or not s for s in state_order):
            raise ValueError("state_order must be a sequence of state names")
        states = tuple(state_order)
        if len(set(states)) != len(states) or not set(states).issuperset(observed):
            raise ValueError("state_order must be unique and include every observed state")
    if len(states) > len(STATE_COLORS):
        raise ValueError(f"at most {len(STATE_COLORS)} states can be drawn legibly per figure")
    return Dataset(dict(sorted(tracks.items())), states, hashlib.sha256(payload).hexdigest())


def transition_counts(data: Dataset, max_gap_ms=0.0):
    """Count recorded adjacent events, including self transitions and never across tracks."""
    if not math.isfinite(max_gap_ms) or max_gap_ms < 0:
        raise ValueError("max_gap_ms must be finite and nonnegative")
    index = {s: i for i, s in enumerate(data.states)}
    counts = np.zeros((len(index), len(index)), dtype=np.int64)
    skipped = 0
    for events in data.tracks.values():
        for a, b in zip(events, events[1:]):
            if b.start - a.end <= max_gap_ms:
                counts[index[a.state], index[b.state]] += 1
            else:
                skipped += 1
    n = counts.sum(axis=1, keepdims=True)
    probability = np.divide(counts, n, out=np.full(counts.shape, np.nan), where=n != 0)
    return counts, probability, skipped


def time_range(data: Dataset, window_ms=None):
    if window_ms is None:
        lo = min(events[0].start for events in data.tracks.values())
        hi = max(events[-1].end for events in data.tracks.values())
    else:
        lo, hi = window_ms
    if not all(map(math.isfinite, (lo, hi, hi - lo))) or lo >= hi:
        raise ValueError("window_ms must be finite and strictly increasing")
    return lo, hi


def occupancy(data: Dataset, bin_ms=100.0, window_ms=None):
    """Exact duration overlap with each bin, divided by number of tracks × bin width."""
    if not math.isfinite(bin_ms) or bin_ms <= 0:
        raise ValueError("bin_ms must be finite and positive")
    lo, hi = time_range(data, window_ms)
    n = (hi - lo) / bin_ms
    if not math.isfinite(n) or n > 2000:
        raise ValueError("occupancy exceeds 2000 bins; increase bin_ms or narrow window_ms")
    # Keep a partial final bin; its denominator is its actual width.
    n_bins = max(1, math.ceil(n))
    inner_edges = lo + bin_ms * np.arange(1, n_bins)
    edges = np.r_[lo, inner_edges[inner_edges < hi], hi]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("bin size is below floating point time precision")
    matrix = np.zeros((len(data.states), len(edges) - 1))
    indexes = {s: i for i, s in enumerate(data.states)}
    for events in data.tracks.values():
        for e in events:
            if e.start >= hi or e.end <= lo:
                continue
            j = max(np.searchsorted(edges, e.start, side="right") - 1, 0)
            k = min(np.searchsorted(edges, e.end, side="left"), len(edges) - 1)
            matrix[indexes[e.state], j:k] += np.minimum(edges[j + 1 : k + 1], e.end) - np.maximum(edges[j:k], e.start)
    denominators = len(data.tracks) * np.diff(edges)
    if not np.all(np.isfinite(denominators)) or np.any(denominators <= 0):
        raise ValueError("track-time denominators are outside the numeric range")
    fraction = matrix / denominators
    missing = 1 - fraction.sum(axis=0)
    if np.any(missing < -1e-10):
        raise ValueError("occupancy exceeds 100%; inspect input intervals")
    return edges, fraction, np.clip(missing, 0, 1)


def _wrap(s, width=58):
    return "\n".join(textwrap.wrap(s, width, max_lines=2, placeholder="…"))


def _state_legend(ax, states, *, include_gap=False, use_hatch=False):
    from matplotlib.patches import Patch

    handles = [
        Patch(label=s, facecolor=STATE_COLORS[i], edgecolor=PAPER, hatch=HATCHES[i] if use_hatch else "")
        for i, s in enumerate(states)
    ]
    if include_gap:
        handles.append(Patch(label="Unobserved", facecolor=GAP, edgecolor="#798899", hatch="////" if use_hatch else ""))
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.012),
        borderaxespad=0,
        frameon=False,
        ncol=min(4, len(handles)),
        handlelength=1.6,
        columnspacing=1.35,
    )


def _frame(ax, xgrid=False, ygrid=False):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#A3B1BE")
    ax.tick_params(color="#A3B1BE", labelcolor=INK, length=2.5)
    ax.set_axisbelow(True)
    if xgrid:
        ax.xaxis.grid(True, color=RULE, linewidth=0.45)
    if ygrid:
        ax.yaxis.grid(True, color=RULE, linewidth=0.45)


def _transitions(ax, data, max_gap_ms):
    c, p, skipped = transition_counts(data, max_gap_ms)
    palette = LinearSegmentedColormap.from_list("transition", ["#F1F6F9", "#6BB5B6", "#174A6C"])
    palette.set_bad(GAP)
    im = ax.imshow(np.ma.masked_invalid(p), cmap=palette, vmin=0, vmax=1, aspect="auto")
    states = [_wrap(s, 18) for s in data.states]
    ax.set_xticks(
        range(len(states)), states, rotation=35 if len(states) > 5 else 0, ha="right" if len(states) > 5 else "center"
    )
    ax.set_yticks(range(len(states)), [f"{s}  (n={n})" for s, n in zip(states, c.sum(axis=1))])
    ax.set(xlabel="Next state", ylabel="Origin state")
    ax.set_xticks(np.arange(len(states) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(states) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=1.25)
    ax.tick_params(which="both", length=0)
    for (i, j), val in np.ndenumerate(p):
        cell = "—" if np.isnan(val) else f"{100 * val:.0f}%"
        if len(states) <= 6 and math.isfinite(val):
            cell += f"\n{c[i, j]}"
        ax.text(j, i, cell, color="white" if val > 0.68 else INK, ha="center", va="center", fontsize=7)
    bar = ax.figure.colorbar(
        im, ax=ax, fraction=0.043, pad=0.025, ticks=[0, 0.25, 0.5, 0.75, 1], format=PercentFormatter(1)
    )
    bar.outline.set_visible(False)
    bar.set_label("P(next | origin)")
    return {
        "counts": c.tolist(),
        "probability": [[None if np.isnan(x) else float(x) for x in row] for row in p],
        "n_pairs": int(c.sum()),
        "n_gap_pairs_excluded": skipped,
        "max_gap_ms": max_gap_ms,
        "row_without_eligible_pairs": "not estimated",
        "self_transitions": "included",
    }


def _scanpath(ax, data, window_ms, *, use_hatch=False):
    if len(data.tracks) > 36:
        raise ValueError("scanpath supports at most 36 tracks per figure; split the CSV before plotting")
    lo, hi = time_range(data, window_ms)
    tracks = list(data.tracks)
    polys: list[list] = [[] for _ in data.states]
    look = {s: i for i, s in enumerate(data.states)}
    for i, events in enumerate(data.tracks.values()):
        ax.axhspan(i - 0.35, i + 0.35, color="#F1F4F7", zorder=0)
        for e in events:
            a, b = max(e.start, lo), min(e.end, hi)
            if a < b:
                polys[look[e.state]].append([(a, i - 0.35), (b, i - 0.35), (b, i + 0.35), (a, i + 0.35)])
    for i, polygon in enumerate(polys):
        if polygon:
            ax.add_collection(
                PolyCollection(
                    polygon,
                    facecolors=STATE_COLORS[i],
                    edgecolors=PAPER,
                    linewidths=0.25,
                    hatch=HATCHES[i] if use_hatch else "",
                )
            )
    ax.set(xlim=(lo, hi), ylim=(len(tracks) - 0.45, -0.55), xlabel="Time from supplied origin (ms)", ylabel="Track")
    ax.set_yticks(range(len(tracks)), [f"{s} · {t}" if t else s for s, t in tracks])
    ax.xaxis.set_major_locator(MaxNLocator(7))
    _frame(ax, xgrid=True)
    _state_legend(ax, data.states, use_hatch=use_hatch)
    return {
        "shown_window_ms": [lo, hi],
        "track_order": [list(x) for x in tracks],
        "uncovered_intervals": "light lane background",
    }


def _occupancy(ax, data, bin_ms, window_ms, *, use_hatch=False):
    edges, frac, missing = occupancy(data, bin_ms, window_ms)
    bands = np.vstack([frac, missing])
    bottom = np.zeros(len(edges) - 1)
    for i, part in enumerate(bands):
        gap = i == len(data.states)
        top = bottom + part
        ax.stairs(
            top,
            edges,
            baseline=bottom,
            fill=True,
            facecolor=GAP if gap else STATE_COLORS[i],
            edgecolor="#798899" if gap else PAPER,
            linewidth=0.36,
            hatch=("////" if gap else HATCHES[i]) if use_hatch else "",
        )
        bottom = top
    ax.set(
        xlim=(edges[0], edges[-1]), ylim=(0, 1), xlabel="Time from supplied origin (ms)", ylabel="Share of track-time"
    )
    ax.xaxis.set_major_locator(MaxNLocator(7))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    _frame(ax, ygrid=True)
    _state_legend(ax, data.states, include_gap=True, use_hatch=use_hatch)
    return {
        "bin_edges_ms": edges.tolist(),
        "fraction_by_state": frac.tolist(),
        "unobserved_fraction": missing.tolist(),
        "denominator": "number of tracks × actual bin width (ms); uncovered time includes outside observed intervals",
    }


def _dwell(ax, data):
    durations = {s: [] for s in data.states}
    for events in data.tracks.values():
        for e in events:
            durations[e.state].append(e.end - e.start)
    summary = {}
    for i, (state, values) in enumerate(durations.items()):
        arr = np.sort(values)
        if not len(arr):
            summary[state] = {"n": 0}
            continue
        p25, p50, p75 = np.quantile(arr, [0.25, 0.5, 0.75])
        summary[state] = {"n": len(arr), "q25_ms": float(p25), "median_ms": float(p50), "q75_ms": float(p75)}
        jitter = ((np.arange(len(arr)) * 0.618033988749895) % 1 - 0.5) * 0.43 if len(arr) > 1 else [0]
        ax.scatter(
            arr,
            i + np.asarray(jitter),
            s=10,
            color=STATE_COLORS[i],
            edgecolors="none",
            alpha=0.50,
            rasterized=len(arr) > 2500,
        )
        ax.plot([p25, p75], [i, i], linewidth=2.8, color=STATE_COLORS[i], solid_capstyle="round")
        ax.scatter([p50], [i], marker="D", s=23, facecolor=PAPER, edgecolor=INK, linewidth=0.65, zorder=4)
    ax.set(
        xlim=(0, None), ylim=(len(durations) - 0.45, -0.55), xlabel="Recorded interval duration (ms)", ylabel="State"
    )
    ax.set_yticks(range(len(durations)), [f"{s}  (n={len(v)})" for s, v in durations.items()])
    _frame(ax, xgrid=True)
    return {
        "by_state": summary,
        "sample_unit": "recorded interval (not participant)",
        "interval_mark": "25th and 75th percentiles",
    }


def render(
    data: Dataset,
    kind: str,
    *,
    preset="brain-paper",
    max_gap_ms=0.0,
    bin_ms=100.0,
    window_ms=None,
    title=None,
    note=None,
    accessible: bool = False,
    hatch: bool | None = None,
):
    if kind not in MODES:
        raise ValueError(f"unknown kind: {kind!r}")
    if window_ms is not None and kind not in {"scanpath", "occupancy"}:
        raise ValueError("window_ms is meaningful only for scanpath and occupancy")
    use_hatch = bool(hatch) if hatch is not None else bool(accessible or preset == "brain-accessible")
    style = get_preset(preset)
    width = style["width_mm"]
    height = {
        "transitions": min(150, 100 + 4 * len(data.states)),
        "scanpath": min(220, 84 + 3.65 * len(data.tracks)),
        "occupancy": 109,
        "dwell": min(150, 76 + 4.9 * len(data.states)),
    }[kind]
    caption = MODES[kind][1]
    if kind == "dwell":
        caption = "Each point is an observed interval · line shows quartiles · diamond is the median"
    elif kind == "transitions":
        caption += " · dash = no eligible pairs"
    title = MODES[kind][0] if title is None else title.strip()
    if not title or len(title) > 100 or "\n" in title:
        raise ValueError("title must be a single line of 1–100 characters")
    if note is not None and (len(note) > 105 or "\n" in note):
        raise ValueError("note must be a single line of at most 105 characters")
    with mpl.rc_context(rc_params(preset)):
        fig, ax = plt.subplots(figsize=(width * MM, height * MM), facecolor=PAPER, layout="constrained")
        try:
            chosen = {
                "transitions": lambda: _transitions(ax, data, max_gap_ms),
                "scanpath": lambda: _scanpath(ax, data, window_ms, use_hatch=use_hatch),
                "occupancy": lambda: _occupancy(ax, data, bin_ms, window_ms, use_hatch=use_hatch),
                "dwell": lambda: _dwell(ax, data),
            }[kind]()
            if kind in {"scanpath", "occupancy"}:
                fig.suptitle(_wrap(title), x=0.015, ha="left", fontsize=13, fontweight="bold", color=INK)
                ax.set_xlabel(f"{ax.get_xlabel()}\n{caption}" + (f"\n{note}" if note else ""), labelpad=5)
            else:
                fig.suptitle(_wrap(title), x=0.015, ha="left", fontsize=13, fontweight="bold", color=INK)
                ax.set_title(caption + (f"\n{note}" if note else ""), loc="left", pad=6, color=MUTED, fontsize=7)
            ax.xaxis.label.set_color(INK)
            ax.yaxis.label.set_color(INK)
            meta = {
                "kind": kind,
                "preset": preset,
                "title": title,
                "note": note,
                "source_sha256": data.sha256,
                "state_order": list(data.states),
                "n_tracks": len(data.tracks),
                "n_intervals": sum(map(len, data.tracks.values())),
                "figure_size_mm": [width, height],
                "matplotlib": mpl.__version__,
                "metrics": chosen,
            }
            return fig, meta
        except Exception:
            plt.close(fig)
            raise


def export(fig, meta, out_dir, dpi=None):
    parent = Path(out_dir)
    parent.mkdir(parents=True, exist_ok=True)
    stem = "sequence_" + meta["kind"]
    n = 1
    while True:
        target = parent / (stem if n == 1 else f"{stem}_v{n:02}")
        try:
            target.mkdir()
            break
        except FileExistsError:
            n += 1
    dpi = dpi or get_preset(meta["preset"])["dpi"]
    with mpl.rc_context(rc_params(meta["preset"])):
        fig.savefig(target / "figure.png", dpi=dpi)
        fig.savefig(target / "figure.svg")
    (target / "_run.json").write_text(
        json.dumps({**meta, "export_dpi": dpi}, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    return target


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=list(MODES))
    p.add_argument("csv", type=Path)
    p.add_argument("--out", type=Path, default=Path("brain_plot_sequence"))
    p.add_argument("--preset", default="brain-paper")
    p.add_argument("--state-order", nargs="+", help="Explicit semantic order; may include states not observed.")
    p.add_argument("--max-gap-ms", type=float, default=None, help="Eligible transition gap (default 0 ms).")
    p.add_argument("--bin-ms", type=float, default=None, help="Occupancy bin width (default 100 ms).")
    p.add_argument("--window-ms", type=float, nargs=2, metavar=("START", "END"))
    p.add_argument("--title")
    p.add_argument("--note")
    args = p.parse_args(argv)
    if args.max_gap_ms is not None and args.kind != "transitions":
        p.error("--max-gap-ms is only for transitions")
    if args.bin_ms is not None and args.kind != "occupancy":
        p.error("--bin-ms is only for occupancy")
    try:
        data = load(args.csv, args.state_order)
        fig, meta = render(
            data,
            args.kind,
            preset=args.preset,
            title=args.title,
            note=args.note,
            window_ms=args.window_ms,
            max_gap_ms=0 if args.max_gap_ms is None else args.max_gap_ms,
            bin_ms=100 if args.bin_ms is None else args.bin_ms,
        )
        try:
            print(export(fig, meta, args.out))
        finally:
            plt.close(fig)
    except (OSError, ValueError, UnicodeError) as e:
        print(f"sequence_plot: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
