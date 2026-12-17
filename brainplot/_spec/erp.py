"""Publication ERP figures (waveforms + scalp topographies) from per-subject MNE files.

    brainplot erp inspect <data_dir>      # facts the agent needs before the interview
    brainplot erp windows <spec.json>     # candidate windows from the waveform collapsed over groups and conditions
    brainplot erp plot    <spec.json>     # one figure per component: .png/.svg + _caption.md + _run.json
    brainplot erp explore <spec.json>     # overview before windows are known

<data_dir> holds one *-epo.fif, *-ave.fif or epoched EEGLAB *.set per subject; sub-folders are groups. The subject ID is the file
name up to the first "_", "-" or "." (BIDS: sub-01_… → sub-01). Input must be preprocessed EEG potentials (no bad channels left, one common
channel set, time grid, baseline, filter and reference); the loader stops on any mismatch. The spec format and
the rules this script enforces are in references/spec.md and docs/rules.md (repository root). Outputs go to brain_plot_<data folder>/ next to
the data folder (rules O1–O3).
"""

import copy
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from brainplot import _export as export_utils
from brainplot import _provenance as provenance
from brainplot import _safe_query as safe_query
from brainplot._spec import topo_uncertainty
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms
import mne
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.gridspec import GridSpec
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import find_peaks, peak_prominences, peak_widths


from brainplot import _slide_helpers
from brainplot._color import CVD, cielab_from_linear as cielab, ink as ink, linear_rgb
from brainplot._slide_helpers import TOPO, common_sphere, interp_peak as interp_peak, shared_vmax
from brainplot._style import format_panel_label, resolve_active_style, resolve_style, style_rc_overrides
from brainplot._tokens import MULTI_CONDITION_DASHES, STYLE_ALIASES, TOKEN_PRESETS
from brainplot._house import (
    ERP_BAND,
    ERP_CMAP,
    ERP_LINEWIDTH,
    ERP_POLARITY,
    ERP_WINDOW,
    LANCET,
    LEGEND_KW,
    STYLE,
    cross_axes,
    data_ylim,
    journal_l_axes,
    legend_room,
    nice_ticks as nice_ticks,
    path_points,
    x_ticks as x_ticks,
)
from brainplot._render.topomap import draw_topomap
from brainplot._render.waveform import draw_waveform_trace, render_erp_topo_grid

LOADER_VERSION = 5  # content hashes bind cached data to inputs and the loader implementation
CACHE_KEEP = 6  # most recently used caches kept in brain_plot_<data>/.cache/ (each can be tens of MB; rule O1)
FLAT_UV = 1e-6  # µV: a channel whose peak-to-peak range stays below this is flat (rule S10)
MM = 1 / 25.4
REQUIRED = {"data", "conditions"}
OPTIONAL = {
    "claim",
    "key_comparison",
    "time_locked_to",
    "reference",
    "kind",
    "groups",
    "exclude",
    "query",
    "overlay",
    "ordered",
    "colors",
    "xlim_ms",
    "polarity",
    "width_mm",
    "height_mm",
    "cmap",
    "stats_note",
    "group_by",
    "linestyles",
    "error",
    "components",
    "channels",
    "layout",
    "flat_channels",
    "map_placement",
    "grid",
    "axes",
    "differences",
    "style",
    "uncertainty",
    "ylim_uv",
    "vlim_uv",
    "formats",
    "sensors",
    "show_names",
    "mask_params",
    "highlight_channels",
} | {"slot", "deck_policy", "slide_in"}
COMPONENT_KEYS = {"name", "channels", "tmin_ms", "tmax_ms"}  # + optional window_source (caption only)


def excluded(spec):
    """Caption text for spec exclude: a list of IDs, or {ID: reason} with the reason optional."""
    ex = spec["exclude"]
    return "; ".join(f"{i} ({ex[i]})" if isinstance(ex, dict) and ex[i] else str(i) for i in ex)


def die(msg):
    sys.exit(f"ERROR: {msg}")


# ---------- colour checks (rules T7, MS7b) ----------
MIN_DELTA_E = 10.0  # below this two categorical colours are hard to tell apart


def colour_check(colors, what, styles=None):
    """Rule T7: smallest CIE76 ΔE between the figure's categorical encodings for normal vision and simulated
    deuteranopia and protanopia (Machado 2009, severity 1). Two lines with the same colour and the same line style count
    as ΔE 0 (indistinguishable); the same colour with different line styles is a deliberate second factor and is not
    compared. All three visions are recorded in _run.json (null with fewer than two encodings); only normal vision warns
    below MIN_DELTA_E (user, 2026-09-26: colour-blind vision is recorded, not warned; the palette is the user's choice,
    so the script does not stop)."""
    cols = [matplotlib.colors.to_hex(c) for c in colors]
    sty = list(styles) if styles is not None else ["-"] * len(cols)
    idx = [
        (i, j)
        for i in range(len(cols))
        for j in range(i + 1, len(cols))
        if not (cols[i] == cols[j] and sty[i] != sty[j])
    ]
    out = {}
    for vision, m in [("normal", np.eye(3))] + list(CVD.items()):
        lab = [cielab(np.clip(np.array(m) @ linear_rgb(c), 0, 1)) for c in cols]
        pairs = [
            (0.0 if cols[i] == cols[j] else float(np.linalg.norm(lab[i] - lab[j])), cols[i], cols[j]) for i, j in idx
        ]
        if not pairs:
            out[vision] = dict(min_delta_e=None, pair=None)
            continue
        d, a, b = min(pairs)
        out[vision] = dict(min_delta_e=round(d, 1), pair=[a, b])
        if vision == "normal" and d < MIN_DELTA_E:
            same = " (same colour and line style)" if d == 0 else ""
            print(
                f"WARNING: {what}: {a} and {b} are hard to tell apart for {vision} vision (ΔE {d:.1f}{same}; rule T7)"
            )
    return out


# ---------- layout self-check (QA item 1) ----------
def drawn_texts(fig):
    """Every visible, non-empty text the figure draws: figure and axes texts, titles, axis labels, tick labels inside
    the view limits (matplotlib also reports ticks it does not draw), legend texts."""
    out = list(fig.texts)
    for a in fig.axes:
        # Axes.texts excludes titles; Axes.title alone misses left/right.
        from matplotlib.text import Text

        out += [obj for obj in a.get_children() if isinstance(obj, Text)]
        out += [a.xaxis.label, a.yaxis.label]
        for labels, locs, lim in (
            (a.get_xticklabels(), a.get_xticks(), a.get_xlim()),
            (a.get_yticklabels(), a.get_yticks(), a.get_ylim()),
        ):
            lo, hi = sorted(lim)
            out += [t for t, v in zip(labels, locs) if lo - 1e-9 <= v <= hi + 1e-9]
    for leg in fig.legends + [a.get_legend() for a in fig.axes if a.get_legend()]:
        out += list(leg.get_texts())
    return [t for t in out if t.get_visible() and t.get_text().strip()]


def legible_over_lines(t):
    """A text drawn with a white halo or on an opaque white box stays readable where lines pass under it."""
    box = t.get_bbox_patch()
    return any(type(e).__name__ == "withStroke" for e in t.get_path_effects()) or (
        box is not None and tuple(box.get_facecolor()) == (1.0, 1.0, 1.0, 1.0)
    )


def renderer(fig):
    """The figure's renderer; matplotlib ≥ 3.11 detaches a closed pyplot figure from its Agg canvas."""
    if not hasattr(fig.canvas, "get_renderer"):
        FigureCanvasAgg(fig)
    return fig.canvas.get_renderer()


_MATHTEXT_RE = re.compile(r"(?<!\\)\$.*?(?<!\\)\$")
_FONT_CHARMAP_CACHE: dict[str, set[int]] = {}


def missing_glyphs(t, _font_cache=None):
    """Characters missing from the primary resolved font (2026-11-15: 晚期 in an Arial title came out as boxes).
    Mathtext ($...$) is skipped: matplotlib draws it from its own math fonts."""
    s = _MATHTEXT_RE.sub("", t.get_text())
    if not s.strip():
        return []
    from matplotlib.font_manager import findfont, get_font

    fp = t.get_fontproperties()
    if _font_cache is not None:
        fp_key = (
            tuple(fp.get_family()),
            fp.get_style(),
            fp.get_variant(),
            fp.get_weight(),
            fp.get_stretch(),
            fp.get_size(),
        )
        font_path = _font_cache.get(fp_key)
        if font_path is None:
            font_path = findfont(fp)
            _font_cache[fp_key] = font_path
    else:
        font_path = findfont(fp)
    cmap = _FONT_CHARMAP_CACHE.get(font_path)
    if cmap is None:
        cmap = set(get_font(font_path).get_charmap())
        _FONT_CHARMAP_CACHE[font_path] = cmap
    return sorted({c for c in s if not c.isspace() and ord(c) not in cmap})


def layout_issues(fig):
    """QA item 1 in code: texts that overlap, leave the canvas, or sit on a data line (curves of ≥ 3 points: waveforms,
    GFP, butterfly traces, head outlines), and legends on a data line. Text boxes are shrunk a little (glyph boxes
    include line spacing), and a text drawn with a white halo or a white box (deliberate fallbacks, e.g. MASK) is not
    tested against lines.
    Returns short descriptions; empty when the layout is clean."""
    renderer(fig)
    fig.canvas.draw()
    R = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    boxes = [(t, t.get_window_extent(R).shrunk(0.9, 0.8)) for t in drawn_texts(fig)]
    out = []
    font_cache = {}
    for t, b in boxes:
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5:
            out.append(f"text outside the canvas: {t.get_text()!r}")
        if missing := missing_glyphs(t, _font_cache=font_cache):
            out.append(
                f"glyphs missing from the primary font (fallback may render them): {''.join(missing)!r} in {t.get_text()!r}"
            )
    order = sorted(range(len(boxes)), key=lambda idx: boxes[idx][1].x0)
    for pos, i in enumerate(order):
        t0, b0 = boxes[i]
        for j in order[pos + 1 :]:
            t1, b1 = boxes[j]
            if b1.x0 >= b0.x1:
                break
            if b0.overlaps(b1):
                a_t, b_t = (t0, t1) if i < j else (t1, t0)
                out.append(f"texts overlap: {a_t.get_text()!r} × {b_t.get_text()!r}")
    legends = [
        (leg, leg.get_window_extent(R).shrunk(0.97, 0.97))
        for leg in fig.legends + [a.get_legend() for a in fig.axes if a.get_legend()]
    ]
    for a in fig.axes:
        ab = a.get_window_extent(R)
        curves = [ln for ln in a.lines if ln.get_visible() and len(ln.get_xdata()) >= 3]
        near = [(f"text {t.get_text()!r}", b) for t, b in boxes if b.overlaps(ab) and not legible_over_lines(t)]
        near += [("the legend", b) for _, b in legends if b.overlaps(ab)]
        if not curves or not near:
            continue
        pts = np.vstack([path_points(a.transData.transform(ln.get_xydata())) for ln in curves])
        pts = pts[(pts[:, 0] >= ab.x0) & (pts[:, 0] <= ab.x1) & (pts[:, 1] >= ab.y0) & (pts[:, 1] <= ab.y1)]  # clipped
        for name, b in near:
            if ((pts[:, 0] > b.x0) & (pts[:, 0] < b.x1) & (pts[:, 1] > b.y0) & (pts[:, 1] < b.y1)).any():
                out.append(f"a data line runs under {name}")
    return sorted(set(out))


def layout_notes(fig):
    """Advisories, not errors (the agent looks at the figure and decides, SKILL.md step 5): map cells left mostly empty
    by a stretched map area (rule L4), and a canvas outside the paper / slide sizes (SKILL.md Canvas). Call after
    layout_issues (the figure is drawn)."""
    R = fig.canvas.get_renderer()
    empty = []
    for a in fig.axes:
        ss = a.get_subplotspec() if a.images else None
        if ss is not None:
            cell, box = ss.get_position(fig).transformed(fig.transFigure), a.get_window_extent(R)
            empty.append(1 - box.width * box.height / (cell.width * cell.height))
    out = []
    big = [e for e in empty if e > 0.5]
    if big:
        out.append(
            f"{len(big)} of {len(empty)} map cells are {round(100 * min(big))}–{round(100 * max(big))} % empty: "
            "check that the maps fill their area (rule L4)"
        )
    w, h = fig.get_size_inches() * 25.4
    if w > 183.5:
        out.append(f"{w:.0f} mm wide: wider than a journal double column (183 mm), text prints small (SKILL.md Canvas)")
    if h > 230.5:
        out.append(f"{h:.0f} mm tall: taller than a journal page (230 mm) (SKILL.md Canvas)")
    return out


def report_layout(fig, what, notes=None):
    """Print the layout issues (rule QA 1) and the advisory notes of a finished figure; return the issues for
    _run.json. Pass a list as notes to receive the notes too."""
    issues = layout_issues(fig)
    for x in issues[:12]:
        print(f"WARNING: layout ({what}): {x}")
    if len(issues) > 12:
        print(f"WARNING: layout ({what}): … {len(issues) - 12} more in _run.json")
    found = layout_notes(fig)
    for x in found:
        print(f"NOTE: layout ({what}): {x}")
    if notes is not None:
        notes.extend(found)
    return issues


# ---------- spec ----------
class SourceSpec(dict):
    """A spec keeps its source receipt without adding scientific spec keys."""


def read_spec(path):
    """Spec JSON; relative `data`, `templates`, `subjects_dir`, `src` and `bem` paths are taken relative to the spec file's folder."""
    path = Path(path)
    original = path.read_bytes()
    payload = json.loads(original.decode("utf-8-sig"))
    if not isinstance(payload, dict):
        die("spec must contain a JSON object")
    spec = SourceSpec(payload)
    spec.source_path = str(path.resolve())
    spec.source_sha256 = hashlib.sha256(original).hexdigest()
    for k in ("data", "templates", "subjects_dir", "src", "bem", "deck_policy"):
        if isinstance(spec.get(k), str) and not Path(spec[k]).is_absolute():
            spec[k] = str((path.parent / spec[k]).resolve())
    return spec


def _is_finite_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and bool(np.isfinite(x))


def _resolve_vlim_uv(spec):
    """Return explicit symmetric topomap colour limit from spec['vlim_uv'], or None."""
    if "vlim_uv" not in spec:
        return None
    raw = spec["vlim_uv"]
    if _is_finite_num(raw):
        return float(raw)
    return float(raw[1])


def _check_ylim_clip(ylim, data_min, data_max, label="waveform"):
    lo, hi = float(ylim[0]), float(ylim[1])
    if data_min < lo - 1e-9 or data_max > hi + 1e-9:
        die(
            f"ylim_uv [{lo:g}, {hi:g}] clips {label} data range [{data_min:.2f}, {data_max:.2f}] µV; "
            "widen ylim_uv or omit it for automatic scaling"
        )


def validate_topomap_sensor_spec(spec):
    """Validate optional topomap sensor/label/mask keys shared by ERP and TFR declarative specs."""
    if "sensors" in spec:
        val = spec["sensors"]
        if not (isinstance(val, bool) or (isinstance(val, str) and bool(val.strip()))):
            die(f"sensors must be a boolean or a non-empty marker string (got {val!r})")
    if "show_names" in spec and not isinstance(spec["show_names"], bool):
        die(f"show_names must be a boolean (got {spec['show_names']!r})")
    if "mask_params" in spec and not isinstance(spec["mask_params"], dict):
        die(f"mask_params must be a dict of Matplotlib marker kwargs (got {type(spec['mask_params']).__name__})")
    if "highlight_channels" in spec:
        hl = spec["highlight_channels"]
        if not isinstance(hl, list) or not all(isinstance(ch, str) and ch.strip() for ch in hl):
            die("highlight_channels must be a list of non-empty channel name strings")


def topomap_sensor_kwargs(spec, info):
    """Resolve draw_topomap() keyword arguments for optional sensor markers, names, and ROI highlights."""
    sensors = spec.get("sensors", False)
    mask_params = {"markeredgewidth": 0.3}
    if spec.get("mask_params"):
        mask_params.update(spec["mask_params"])
    kw = {"sensors": sensors, "mask_params": mask_params}
    if spec.get("show_names", False):
        kw["names"] = list(info.ch_names)
    hl = spec.get("highlight_channels")
    if hl is not None:
        ch_set = set(info.ch_names)
        missing = [ch for ch in hl if ch not in ch_set]
        if missing:
            die(f"highlight_channels contains unknown channel(s): {missing!r}")
        hl_set = set(hl)
        kw["mask"] = np.array([ch in hl_set for ch in info.ch_names], dtype=bool)
    return kw


def check_spec(spec, allow_region=False):
    keys = set(spec)
    if REQUIRED - keys:
        die(f"spec is missing {sorted(REQUIRED - keys)}")
    if keys - REQUIRED - OPTIONAL:
        die(f"unsupported spec keys {sorted(keys - REQUIRED - OPTIONAL)} (see references/spec.md)")
    if (
        "style" in spec
        and spec["style"] != "legacy"
        and spec["style"] not in TOKEN_PRESETS
        and spec["style"] not in STYLE_ALIASES
    ):
        die(f"style must be 'legacy' or one of {sorted(TOKEN_PRESETS)} (got {spec['style']!r})")
    if "formats" in spec:
        try:
            export_utils.validate_formats(spec["formats"])
        except ValueError as exc:
            die(str(exc))
    validate_topomap_sensor_spec(spec)
    if spec.get("overlay", "groups") not in ("groups", "conditions"):
        die("overlay must be 'groups' or 'conditions'")
    if "group_by" in spec and not text(spec["group_by"]):
        die("group_by must be a metadata column name")
    if spec.get("kind", "combo") not in ("combo", "erp", "topo"):
        die("kind must be 'combo', 'erp' or 'topo'")
    if spec.get("error", "none") not in ("none", "sem"):
        die("error must be 'none' or 'sem'")
    if spec.get("map_placement", "side") not in ("side", "inset"):
        die("map_placement must be 'side' or 'inset'")
    if effective_axes(spec) not in ("cross", "box"):
        die("axes must be 'cross' or 'box'")
    if spec.get("map_placement", "side") == "inset" and spec.get("kind", "combo") != "combo":
        die("map_placement 'inset' belongs to kind 'combo' (maps inside the waveform panels)")
    if "ylim_uv" in spec:
        if spec.get("kind", "combo") == "topo":
            die("ylim_uv belongs to waveform figures (kind 'combo' or 'erp'), not kind 'topo'")
        yl = spec["ylim_uv"]
        if not (
            isinstance(yl, (list, tuple)) and len(yl) == 2 and all(_is_finite_num(v) for v in yl) and yl[0] < yl[1]
        ):
            die("ylim_uv must be [lo, hi] with finite numbers and lo < hi")
        if effective_axes(spec) == "cross" and not (yl[0] < 0 < yl[1]):
            die("ylim_uv must include 0 (lo < 0 < hi) when waveform axes are 'cross'")
    if "vlim_uv" in spec:
        if spec.get("kind", "combo") == "erp":
            die("vlim_uv belongs to topography figures (kind 'combo' or 'topo'), not kind 'erp'")
        vl = spec["vlim_uv"]
        if _is_finite_num(vl):
            if float(vl) <= 0:
                die("vlim_uv must be a finite positive number or symmetric [-v, v] pair")
        elif (
            isinstance(vl, (list, tuple))
            and len(vl) == 2
            and all(_is_finite_num(x) for x in vl)
            and float(vl[0]) < 0 < float(vl[1])
            and abs(float(vl[0]) + float(vl[1])) <= 1e-9 * max(abs(float(vl[0])), abs(float(vl[1])))
        ):
            pass
        else:
            die("vlim_uv must be a finite positive number or symmetric [-v, v] pair")
    if "grid" in spec:
        g = spec["grid"]
        if spec.get("map_placement", "side") != "inset":
            die(
                "'grid' arranges the panels of map_placement 'inset' (rows × columns of condition keys, or of group "
                "names with overlay 'conditions')"
            )
        if not (
            isinstance(g, list)
            and g
            and all(isinstance(r, list) and r and all(text(k) for k in r) for r in g)
            and len({len(r) for r in g}) == 1
            and len(sum(g, [])) == len(set(sum(g, [])))
        ):
            die(
                'grid must be rows of equal length holding each panel key once, e.g. [["a", "b", "c"], ["d", "e", "f"]]'
            )
    if spec.get("polarity", ERP_POLARITY) not in ("positive_up", "negative_up"):
        die("polarity must be 'positive_up' or 'negative_up'")
    if not isinstance(spec["conditions"], dict) or not spec["conditions"]:
        die("conditions must be a non-empty {file_key: label} mapping")
    differences = spec.get("differences", [])
    if not isinstance(differences, list):
        die("differences must be a list of condition pairs")
    if differences:
        seen = set()
        for pair in differences:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or pair[0] == pair[1]
                or not all(isinstance(c, str) and c in spec["conditions"] for c in pair)
            ):
                die('differences must list distinct condition pairs, e.g. [["NoGO", "GO"]]')
            if tuple(pair) in seen:
                die("differences contains a repeated pair")
            seen.add(tuple(pair))
    ex = spec.get("exclude", {})
    if not (
        isinstance(ex, list)
        and all(text(i) for i in ex)
        or isinstance(ex, dict)
        and all(isinstance(r, str) for r in ex.values())
    ):
        die("exclude must be a list of subject IDs or {subject_id: reason}")
    for k in ("claim", "key_comparison", "time_locked_to", "reference"):  # caption only; optional
        if k in spec and not text(spec[k]):
            die(f"'{k}' must be a non-empty string")
    erp = spec.get("kind", "combo") == "erp"
    if erp:  # kind "erp" draws by channel; components are optional gray bands (rule K1)
        layout = spec.get("layout", "roi")
        if layout not in ("single", "grid", "roi", "topo_grid"):
            die("layout must be 'single', 'grid', 'roi' or 'topo_grid'")
        ch = spec.get("channels")
        rows = ch if layout == "grid" else [ch]
        if not (ch == "all" and layout in ("single", "topo_grid")) and not (
            isinstance(ch, list)
            and ch
            and all(isinstance(r, list) and r and all(text(x) for x in r) for r in rows)
            and len(sum(rows, [])) == len(set(sum(rows, [])))
        ):
            die(
                "kind 'erp' needs channels: a list of names (single/roi/topo_grid), rows of names (grid), or 'all' "
                "(single/topo_grid); no repeats"
            )
        if layout == "grid" and spec.get("error", "none") == "sem":
            die("layout 'grid' draws no SEM band; use 'roi', 'single' or 'topo_grid' for error: 'sem'")
    elif "channels" in spec or "layout" in spec:
        die("'channels' and 'layout' belong to kind 'erp'; combo/topo take channels per component")
    elif not spec.get("components"):
        die("components is empty")
    lo, hi = spec.get("xlim_ms", [-np.inf, np.inf])
    names = [c.get("name") for c in spec.get("components", [])]
    if not all(isinstance(x, str) for x in names) or len({x.casefold() for x in names}) != len(names):
        die(f"component names must be strings, unique ignoring case (they become file names): {names}")
    for c in spec.get("components", []):
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", str(c.get("name", ""))):
            die(f"component name {c.get('name')!r}: use letters, digits, '_' or '-' (it becomes a file name)")
        if not all(
            isinstance(x, (int, float)) and np.isfinite(x) for x in (c.get("tmin_ms"), c.get("tmax_ms"))
        ) or not c.get("tmin_ms", 0) < c.get("tmax_ms", -1):
            die(f"component {c.get('name')}: tmin_ms < tmax_ms, both finite numbers")
        if not lo <= c["tmin_ms"] or not c["tmax_ms"] <= hi:
            die(f"component {c.get('name')}: window must lie inside xlim_ms {lo, hi}")
        if erp:
            need = COMPONENT_KEYS - {"channels"}
            if not need <= set(c) <= need | {"window_source"}:
                die(f"component {c.get('name')} needs exactly {sorted(need)} (+ optional window_source)")
        elif allow_region and "region" in c:
            need = {"name", "region", "polarity", "tmin_ms", "tmax_ms"}
            if not need <= set(c) <= need | {"window_source"}:
                die(f"component {c.get('name')} needs exactly {sorted(need)} (+ optional window_source)")
            if c.get("polarity") not in ("positive", "negative"):
                die(f"component {c['name']}: polarity must be 'positive' or 'negative'")
            reg = c.get("region")
            if (
                not isinstance(reg, list)
                or not reg
                or len(set(reg)) != len(reg)
                or not all(isinstance(x, str) for x in reg)
            ):
                die(f"component {c['name']}: region must be a non-empty list of channel names without repeats")
        elif "channels" in c:
            need = COMPONENT_KEYS
            if not need <= set(c) <= need | {"window_source"}:
                die(f"component {c.get('name')} needs exactly {sorted(need)} (+ optional window_source)")
            ch = c["channels"]
            if not isinstance(ch, list) or not ch or len(set(ch)) != len(ch) or not all(isinstance(x, str) for x in ch):
                die(
                    f"component {c['name']}: channels must be a non-empty list without repeats (repeats re-weight the ROI)"
                )
        elif allow_region:
            die(f"component {c.get('name')}: give 'channels' or 'region' + 'polarity'")
        else:
            die(f"component {c.get('name')} needs exactly {sorted(COMPONENT_KEYS)} (+ optional window_source)")
    topo_uncertainty.validate_uncertainty_spec(spec, die)


def text(x):
    return isinstance(x, str) and bool(x.strip())


# ---------- output layout (plan 2026-09-26) ----------
KIND_DIR = {"erp": "ERP", "topo": "topo", "combo": "ERP_topo"}


def out_root(spec):
    """Rule O1: every output goes to brain_plot_<data folder name>/ next to the data folder, so two data sets in one
    parent folder never share (and never overwrite) outputs (user, 2026-09-30)."""
    data = Path(spec["data"]).resolve()
    return data.parent / f"brain_plot_{data.name}"


def comparison(spec):
    """File-name part: what the lines are, then what the panels are."""
    return "conditions-by-group" if spec.get("overlay", "groups") == "conditions" else "groups-by-condition"


def safe(x):
    return re.sub(r'[\\/:*?"<>|\s]+', "", str(x))


def version_pattern(stem):
    return re.compile(re.escape(stem) + r"_v(\d+)(?![\d])")


def versioned(folder, stem):
    """Rule O2: path prefix of the next version of `stem` (…_v01, _v02, …); nothing is overwritten. Moves nothing:
    call archive() once every file of the new version is written, so a failed render leaves the old one in place."""
    pat = version_pattern(stem)
    old = [f for d in (folder, folder / "_history") if d.exists() for f in d.iterdir() if pat.match(f.name)]
    n = max((int(pat.match(f.name).group(1)) for f in old), default=0) + 1
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{stem}_v{n:02d}"


def archive(out):
    """Rule O2: after `out` (…_vNN) is complete, the files of every other version of its stem move to _history/."""
    stem, _ = out.name.rsplit("_v", 1)
    pat, hist = version_pattern(stem), out.parent / "_history"
    for f in list(out.parent.iterdir()):
        m = pat.match(f.name)
        if m and f"{stem}_v{m.group(1)}" != out.name:
            hist.mkdir(exist_ok=True)
            f.rename(hist / f.name)


# ---------- data ----------
def is_epochs(f):
    """An epochs file: MNE `*-epo.fif` or an epoched EEGLAB `.set`."""
    return f.name.endswith("-epo.fif") or f.suffix.lower() == ".set"


def eeglab_locking_types(f):
    """Per epoch of an EEGLAB `.set`, the event type at latency 0 (EEGLAB's time-locking event). MNE names an epoch
    holding several events `a/b` and its '/' tag matching then makes conditions overlap, so MNE's names are not used."""
    from pymatreader import read_mat

    m = read_mat(str(f))
    eeg = m["EEG"] if "EEG" in m else m
    epoch = eeg.get("epoch")
    if not epoch:
        die(f"{f.name}: not an epoched EEGLAB file (no EEG.epoch); epoch the data in EEGLAB first")
    out = []
    for types, lats in zip(epoch["eventtype"], epoch["eventlatency"]):
        types = [types] if isinstance(types, (str, int, float)) else list(types)
        lats = np.atleast_1d(np.asarray(lats, dtype=float))
        i = int(np.argmin(np.abs(lats)))
        if abs(lats[i]) > 1.0:
            die(
                f"{f.name}: an epoch has no event at latency 0 (nearest {lats[i]:g} ms); the time-locking event is missing"
            )
        out.append(str(types[i]))
    return out


def read_info_any(f):
    """Measurement info of an input file; an EEGLAB `.set` has no fiff header, so it is read through its epochs."""
    if f.suffix.lower() == ".set":
        return read_epochs_any(f).info
    return mne.io.read_info(f, verbose="error")


def read_epochs_any(f, **kw):
    """Epochs from `*-epo.fif` (kw go to mne.read_epochs) or an EEGLAB `.set` (read_epochs_eeglab takes no preload/proj);
    the `.set` conditions are the time-locking event types."""
    if f.suffix.lower() != ".set":
        return mne.read_epochs(f, **kw)
    labels = eeglab_locking_types(f)
    epochs = mne.read_epochs_eeglab(f, verbose="error")
    if len(labels) != len(epochs):
        die(f"{f.name}: {len(labels)} epochs in EEG.epoch but {len(epochs)} read by MNE")
    ids = {name: i + 1 for i, name in enumerate(sorted(set(labels)))}
    epochs.events[:, 2] = [ids[x] for x in labels]
    epochs.event_id = ids
    return epochs


def subject_id(f):
    """File name up to the first _, - or . ; BIDS names keep their label: sub-01_task-x-ave.fif → sub-01."""
    return re.match(r"sub-[^_.]+|[^_\-.]+", f.name).group(0)


def find_groups(data_dir):
    root = Path(data_dir)
    pat = lambda d: sorted(list(d.glob("*-epo.fif")) + list(d.glob("*-ave.fif")) + list(d.glob("*.set")))
    groups = {d.name: pat(d) for d in sorted(root.iterdir()) if d.is_dir() and pat(d)}
    if groups and pat(root):
        die(f"{root} has both group sub-folders and subject files at the top level")
    return groups or {"all": pat(root)}


def split_layout(root, conds, groups=None):
    """Data stored as <condition>/<group>/<subject>*-ave.fif (one file per subject and condition): returns
    {group: [{condition: file}, …]} with every subject present in every condition, or None for the other layouts."""
    root = Path(root)
    if not all((root / c).is_dir() for c in conds):
        return None
    by = {}
    for c in conds:
        for d in sorted(x for x in (root / c).iterdir() if x.is_dir() and (not groups or x.name in groups)):
            for f in sorted(d.glob("*-ave.fif")):
                slot = by.setdefault(d.name, {}).setdefault(subject_id(f), {})
                if c in slot:
                    die(f"two files for subject {subject_id(f)} in {c}/{d.name}: {slot[c].name}, {f.name}")
                slot[c] = f
    gaps = sorted(f"{g}/{i}" for g, ss in by.items() for i, fs in ss.items() if len(fs) != len(conds))
    if gaps:
        die(
            f"subjects missing a condition file: {gaps} — every subject needs a file for each listed condition; groups are between-subject: for group × condition draw one figure per group (groups: [G])"
        )
    return {g: [ss[i] for i in sorted(ss)] for g, ss in sorted(by.items())}


def uid(unit):
    """Subject ID of one subject's input: a file, or {condition: file} in the split layout."""
    return subject_id(next(iter(unit.values())) if isinstance(unit, dict) else unit)


def unit_files(unit):
    return list(unit.values()) if isinstance(unit, dict) else [unit]


def groups_from_metadata(found, col):
    """Split a flat folder of epochs files into groups by a between-subject metadata column (constant per file)."""
    if list(found) != ["all"]:
        die("group_by needs one flat folder of subject files, not group sub-folders")
    by = {}
    for f in found["all"]:
        if not is_epochs(f):
            die(f"{f.name}: group_by needs epochs files with metadata")
        try:
            md = read_epochs_any(f, preload=False, verbose="error").metadata
        except Exception as e:
            die(f"{f.name}: unreadable or incomplete ({e}); fix the file or list its subject in exclude")
        if md is None or col not in md:
            die(f"{f.name}: no metadata column {col!r}")
        vals = md[col].dropna().unique()
        if len(vals) != 1:
            die(f"{f.name}: {col!r} is not constant within the subject ({list(vals)}); it is not a group variable")
        by.setdefault(str(vals[0]), []).append(f)
    return dict(sorted(by.items()))  # alphabetical unless spec["groups"] gives the order


def select_files(spec):
    found = split_layout(spec["data"], list(spec["conditions"]), spec.get("groups"))
    split = found is not None
    if found and spec.get("group_by"):
        die("group_by needs one flat folder of epochs files, not <condition>/<group>/ folders")
    found = found or find_groups(spec["data"])
    if spec.get("group_by"):
        found = groups_from_metadata(found, spec["group_by"])
    order = spec.get("groups") or list(found)
    if [g for g in order if g not in found]:
        die(f"groups not found in {spec['data']}: {[g for g in order if g not in found]}")
    excl = spec.get("exclude", {})
    all_ids = [uid(f) for g in order for f in found[g]]
    dup = sorted({i for i in all_ids if all_ids.count(i) > 1})
    if dup:
        die(
            f"subject IDs appear more than once: {dup} — groups are between-subject (each subject in one group); for group × condition draw one figure per group (groups: [G])"
        )
    if [i for i in excl if i not in all_ids]:
        die(f"excluded IDs not found: {[i for i in excl if i not in all_ids]}")
    groups = {g: [f for f in found[g] if uid(f) not in excl] for g in order}
    if [g for g, fs in groups.items() if not fs]:
        die(f"groups left empty: {[g for g, fs in groups.items() if not fs]}")
    all_groups = list(found)
    if split and spec.get("groups"):
        # split layout read only the requested groups: rule O3 names the subset against every group folder on disk
        root = Path(spec["data"])
        all_groups = sorted(
            {
                d.name
                for c in spec["conditions"]
                for d in (root / c).iterdir()
                if d.is_dir() and any(d.glob("*-ave.fif"))
            }
        )
    return groups, all_groups


def available_conditions(spec, unit):
    """Every condition the data offer (rule O3 names a subset): the condition folders of the split layout, the event
    names of an epochs file, or the comments of an averaged file."""
    if isinstance(unit, dict):
        return sorted(d.name for d in Path(spec["data"]).iterdir() if d.is_dir() and any(d.glob("*/*-ave.fif")))
    if is_epochs(unit):
        return list(read_epochs_any(unit, preload=False, proj=False, verbose="error").event_id)
    return [e.comment for e in mne.read_evokeds(unit, proj=False, verbose="error")]


def subset_part(spec, meta, parts=("groups", "conditions")):
    """Rule O3: file-name part for a selection that is not everything in the data, so that different figures never
    share a name (and never archive each other as versions): _grp-<groups> when only some groups are drawn,
    _cond-<condition keys> when only some conditions are, _query-<6 hex> when trials are selected. Empty for a figure of
    all groups and all conditions, so its name stays as before."""
    part = ""
    if "groups" in parts and set(meta["ids"]) != set(meta["groups_all"]):
        part += "_grp-" + "-".join(map(safe, meta["ids"]))
    if "conditions" in parts and set(spec["conditions"]) != set(meta["conditions_all"]):
        part += "_cond-" + "-".join(map(safe, spec["conditions"]))
    if spec.get("query"):
        part += "_query-" + hashlib.md5(spec["query"].encode()).hexdigest()[:6]
    return part + name_part(spec)


def effective_axes(spec):
    """Use one axis decision for geometry, drawing and provenance."""
    return spec.get("axes", "cross" if spec.get("style") == "legacy" else "box")


def name_part(spec):
    """Rule O3: `_box` for box axes, `_pos-up` when `positive_up` is explicitly tagged (v4 default is `positive_up`; `negative_up` is opt-in and legacy default) and `_lock-<event>` when the spec names its time-locking event, so that the two axis
    styles, and figures of epoch sets locked to different events that share an output folder, never take each other's
    names (and never archive each other as versions)."""
    lock = spec.get("time_locked_to") and "time_locked_to" not in open_items(spec)
    unc_part = (
        topo_uncertainty.uncertainty_name_part(spec.get("uncertainty"))
        if isinstance(spec.get("uncertainty"), dict)
        else ""
    )
    axes_part = "_box" if spec.get("axes") == "box" else ""
    if spec.get("style") != "legacy" and spec.get("axes") == "cross":
        axes_part = "_cross"
    return (
        axes_part
        + ("_pos-up" if spec.get("polarity") == "positive_up" else "")
        + ("_lock-" + safe(spec["time_locked_to"]) if lock else "")
        + unc_part
    )


def query_epochs(epochs, f, conditions, query):
    """Epochs after `query`, with every condition still holding trials; else a stop naming the fix."""
    if query:
        if isinstance(query, str) and query in epochs.event_id:
            try:
                epochs = epochs[query]
            except KeyError:
                die(f"{f.name}: query {query!r} leaves no trials; add this subject to 'exclude' or change the query")
        else:
            safe_query.validate_query(query)
            if epochs.metadata is None:
                die(f"{f.name}: query {query!r} leaves no trials; add this subject to 'exclude' or change the query")
            mask = safe_query.eval_query_mask(epochs.metadata, query)
            if not mask.any():
                die(f"{f.name}: query {query!r} leaves no trials; add this subject to 'exclude' or change the query")
            epochs = epochs[mask.to_numpy(dtype=bool)]
    empty = [c for c in conditions if not (epochs.events[:, 2] == epochs.event_id.get(c, -1)).any()]
    if empty:
        die(
            f"{f.name}: no trials left for {empty} (query={query!r}); add this subject to 'exclude' or change the query"
        )
    return epochs


def read_conditions(f, conditions, query):
    """Evoked per condition and trial counts for one subject (a file, or {condition: file})."""
    if isinstance(f, dict):  # split layout: the folder names the condition; one averaged Evoked per file
        if query:
            die(f"{uid(f)}: 'query' cannot be applied to averaged (-ave.fif) files")
        evs = []
        for c in conditions:
            e = mne.read_evokeds(f[c], proj=False, verbose="error")
            if len(e) != 1 or e[0].kind != "average":
                die(f"{f[c].name}: needs exactly one Evoked of kind 'average'")
            evs.append(e[0])
    elif is_epochs(f):
        ep = query_epochs(read_epochs_any(f, proj=False, verbose="error"), f, conditions, query)
        evs = [ep[c].average() for c in conditions]
    else:
        if query:
            die(f"{f.name}: 'query' cannot be applied to averaged (-ave.fif) files")
        evs_all = mne.read_evokeds(f, proj=False, verbose="error")
        comments = [e.comment for e in evs_all]
        if len(set(comments)) != len(comments):
            die(f"{f.name}: several Evoked objects share a comment {comments}; the condition is ambiguous")
        by = {e.comment: e for e in evs_all}
        if [c for c in conditions if c in by and by[c].kind != "average"]:
            die(f"{f.name}: only kind='average' Evoked objects are supported")
        if [c for c in conditions if c not in by]:
            die(f"{f.name}: conditions {[c for c in conditions if c not in by]} not in file ({list(by)})")
        evs = [by[c] for c in conditions]
    return evs, [e.nave for e in evs]


def contract(ev, eeglab=False):
    """Everything that must be identical across subjects and conditions for averaging to be valid. An EEGLAB `.set`
    stores neither a baseline nor filter settings, so those are None for it (captions then do not invent them)."""
    info = ev.info
    locs = np.round(np.array([ch["loc"][:3] for ch in info["chs"]]), 5)
    dig = np.round(np.array([d["r"] for d in info["dig"] or []]).reshape(-1, 3), 5)
    return dict(
        ch_names=list(info.ch_names),
        types=sorted(set(ev.get_channel_types())),
        sfreq=info["sfreq"],
        units=sorted({int(ch["unit"]) for ch in info["chs"]}),
        coord_frames=sorted({int(ch["coord_frame"]) for ch in info["chs"]}),
        baseline=None if (eeglab or ev.baseline is None) else [round(b, 4) for b in ev.baseline],
        filter=None if eeglab else [info["highpass"], info["lowpass"]],
        custom_ref=bool(info["custom_ref_applied"]),
        projs_unapplied=[p["desc"] for p in info["projs"] if not p["active"]],
        n_times=len(ev.times),
        t0=round(float(ev.times[0]), 6),
        locs=hashlib.md5(locs.tobytes()).hexdigest(),
        locs_finite=bool(np.isfinite(locs).all() and locs.any()),
        dig=hashlib.md5(dig.tobytes()).hexdigest(),
    )


def check_contract(label, k, ref, ref_label):
    """Rule S1: stop unless one input's contract is supported and identical to the reference input's."""
    if k["types"] != ["eeg"] or k["units"] != [int(mne.io.constants.FIFF.FIFF_UNIT_V)]:
        die(f"{label}: only EEG potentials in volts are supported (types {k['types']}, units {k['units']})")
    if k["projs_unapplied"]:
        die(f"{label}: unapplied projectors {k['projs_unapplied']}; apply or remove them upstream")
    if not k["locs_finite"] or k["coord_frames"] != [int(mne.io.constants.FIFF.FIFFV_COORD_HEAD)]:
        die(f"{label}: channel positions missing or not in head coordinates; set the montage upstream")
    diff = [x for x in k if k[x] != ref[x]]
    if diff:
        die(f"{label} differs from {ref_label} in {diff}; the loader does not re-reference, resample or interpolate")


def baseline_filter_text(k, sep):
    """Caption words for the baseline and the filter; EEGLAB .set files record neither (contract filter is None)."""
    if k["filter"] is None:
        return "baseline and filter not recorded (EEGLAB .set)"
    return f"baseline {k['baseline']} s{sep}filter {k['filter'][0]:g}–{k['filter'][1]:g} Hz"


def file_stamp(f):
    """Cache identity of an input file: path, size, modification time (a changed file invalidates its cache)."""
    st = Path(f).stat()
    stamp = [str(f), st.st_size, st.st_mtime_ns, provenance.digest(f)]
    fdt = Path(f).with_suffix(".fdt")
    if Path(f).suffix.lower() == ".set" and fdt.exists():  # EEGLAB keeps the data of a .set in a sibling .fdt
        stamp += [fdt.stat().st_size, fdt.stat().st_mtime_ns, provenance.digest(fdt)]
    return stamp


def input_proof(spec):
    """Validate tracked spec inputs and capture the producer code for a receipt."""
    proof = provenance.capture(
        [Path(__file__), Path(topo_uncertainty.__file__), Path(provenance.__file__), Path(_slide_helpers.__file__)]
    )
    if hasattr(spec, "source_path"):
        if provenance.digest(spec.source_path) != spec.source_sha256:
            die("spec changed after reading; reload it before drawing")
        proof[spec.source_path] = spec.source_sha256
    if hasattr(spec, "deck_policy_path"):
        proof[spec.deck_policy_path] = spec.deck_policy_sha256
    return proof


def load(spec):
    """Validated arrays per group: (n_subj, n_cond, n_ch, n_t) in µV; cache keyed on the exact input files."""
    provenance.use_digest_index(out_root(spec) / ".cache")
    groups, groups_all = select_files(spec)
    conds = list(spec["conditions"])
    files = [p for fs in groups.values() for f in fs for p in unit_files(f)]
    stamp = [file_stamp(f) for f in files]
    proof = input_proof(spec)
    for record in stamp:
        path = Path(record[0])
        proof[str(path.resolve())] = record[3]
        if len(record) > 4:
            proof[str(path.with_suffix(".fdt").resolve())] = record[6]
    key = json.dumps([LOADER_VERSION, list(groups), groups_all, stamp, conds, spec.get("query")], sort_keys=True)
    cache = out_root(spec) / ".cache" / (hashlib.md5(key.encode()).hexdigest() + ".npz")
    if cache.exists():
        cache.touch()  # most recently used: kept by prune_cache()
        try:
            with np.load(cache, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                info = read_info_any(files[0])
                if list(info.ch_names) == meta["contract"]["ch_names"]:
                    data = {g: z[g] for g in groups}
                    times = z["times"]
                    meta["provenance_inputs"] = proof
                    flat_check(spec, data, info.ch_names, meta)  # also on cached data: flat_channels may have changed
                    return data, times, info, meta
        except (ValueError, KeyError, OSError, EOFError, zipfile.BadZipFile, json.JSONDecodeError):
            pass
    data, nave, ids, ref = {}, {}, {}, None
    for g, fs in groups.items():
        arrs, counts = [], []
        for u in fs:
            f = unit_files(u)[0]  # names the subject in messages
            evs, n = read_conditions(u, conds, spec.get("query"))
            for c, ev in zip(conds, evs):
                if ev.info["bads"]:
                    die(
                        f"{f.name} [{c}]: bad channels {ev.info['bads']} are still marked; resolve them before plotting"
                    )
                k = contract(ev, eeglab=f.suffix.lower() == ".set")
                if ref is None:
                    ref, ref_file, times, info = k, f.name, ev.times, ev.info
                check_contract(f"{f.name} [{c}]", k, ref, ref_file)
            x = np.array([ev.data for ev in evs]) * 1e6
            if not np.isfinite(x).all():
                die(f"{f.name}: non-finite values in the data")
            arrs.append(x)
            counts.append(n)
        data[g], nave[g], ids[g] = np.array(arrs), [list(map(int, c)) for c in counts], [uid(f) for f in fs]
        print(f"loaded {g}: {len(fs)} subjects")
    meta = dict(
        contract=ref,
        nave=nave,
        ids=ids,
        inputs=stamp,
        loader_version=LOADER_VERSION,
        groups_all=groups_all,
        conditions_all=available_conditions(spec, next(iter(groups.values()))[0]),
    )
    flat_check(spec, data, info.ch_names, meta)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, times=times, meta=json.dumps(meta), **data)
    meta["provenance_inputs"] = proof
    prune_cache(cache.parent)
    return data, times, info, meta


def prune_cache(folder):
    """Rule O1: keep the CACHE_KEEP most recently used caches (a hit touches its file); older ones are rebuilt when
    needed, so deleting them loses nothing but time."""
    for f in sorted(folder.glob("*.npz"), key=lambda f: f.stat().st_mtime_ns, reverse=True)[CACHE_KEEP:]:
        f.unlink(missing_ok=True)


def prune_cache_dirs(root, current):
    """Rule O1 for per-parameter cache folders (TFR, source): mark `current` as just used, keep the CACHE_KEEP
    most recently used folders, delete the rest (rebuilt when needed)."""
    os.utime(current)
    for d in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime_ns, reverse=True)[
        CACHE_KEEP:
    ]:
        if d != current:
            shutil.rmtree(d, ignore_errors=True)


def flat_check(spec, data, ch_names, meta):
    """Rule S10: a channel that is constant over the whole epoch (e.g. all zeros) in any subject × condition stops the
    script, unless the spec lists it in `flat_channels` (e.g. a reference electrode kept at 0 µV)."""
    allowed = spec.get("flat_channels", [])
    if not isinstance(allowed, list) or not all(text(c) for c in allowed) or set(allowed) - set(ch_names):
        die(f"flat_channels must be a list of channel names in the data (got {allowed!r})")
    conds = list(spec["conditions"])
    for g, x in data.items():  # x: (subject, condition, channel, time) in µV
        flat = np.ptp(x, axis=-1) < FLAT_UV
        for s, c, ch in zip(*np.nonzero(flat)):
            if ch_names[ch] not in allowed:
                bad = [ch_names[i] for i in np.flatnonzero(flat[s, c]) if ch_names[i] not in allowed]
                die(
                    f"{meta['ids'][g][s]} [{conds[c]}]: channels {bad} are flat (constant over the whole epoch); fix "
                    "them upstream (e.g. interpolate), or list them in flat_channels if they are the reference electrode"
                )


# ---------- inspect / windows ----------
def discover(data_dir):
    """Every input layout that plot accepts, without a spec: {group: [unit, …]}, where a unit is a file or, in the
    <condition>/<group>/<subject>-ave.fif layout, {condition: file}."""
    root = Path(data_dir)
    if not root.is_dir():
        die(f"{root} is not a folder")
    groups = find_groups(root)
    if any(groups.values()):
        return groups
    conds = sorted(d.name for d in root.iterdir() if d.is_dir() and any(d.glob("*/*-ave.fif")))
    if conds:
        return split_layout(root, conds)
    die(
        f"no *-epo.fif or *-ave.fif (or EEGLAB *.set epochs) in {root}, its group sub-folders, or <condition>/<group>/ folders"
    )


def inspect(data_dir):
    groups = discover(data_dir)
    out = {"groups": {g: len(f) for g, f in groups.items()}}
    trials = {}
    for units in groups.values():  # trial counts from every file, not only the first
        for u in units:
            if isinstance(u, dict):
                for c, f in u.items():
                    trials.setdefault(c, []).append(mne.read_evokeds(f, verbose="error")[0].nave)
            elif is_epochs(u):
                ep = read_epochs_any(u, preload=False, verbose="error")
                for c in ep.event_id:
                    trials.setdefault(c, []).append(len(ep[c]))
            else:
                for e in mne.read_evokeds(u, verbose="error"):
                    trials.setdefault(e.comment, []).append(e.nave)
    f0 = unit_files(next(iter(groups.values()))[0])[0]
    if is_epochs(f0):
        ep = read_epochs_any(f0, preload=False, verbose="error")
        info, times, baseline, md = ep.info, ep.times, ep.baseline, ep.metadata
    else:
        ev = mne.read_evokeds(f0, verbose="error")
        info, times, baseline, md = ev[0].info, ev[0].times, ev[0].baseline, None
    out["header_from"] = f"{f0.name} (channels, times, filter, reference: the first file only; plot checks every file)"
    out["conditions_trials_min_median_max"] = {c: [min(v), int(np.median(v)), max(v)] for c, v in trials.items()}
    out["n_channels"], out["ch_names"] = len(info.ch_names), info.ch_names
    out["has_montage"] = info.get_montage() is not None
    out["time_range_ms"] = [round(times[0] * 1000), round(times[-1] * 1000)]
    out["sfreq"], out["baseline"] = info["sfreq"], baseline
    out["filter_hz"] = [info["highpass"], info["lowpass"]]
    if f0.suffix.lower() == ".set":
        out["filter_hz"] = None
        out["baseline"] = None
        out["note"] = (
            "EEGLAB .set stores neither the baseline nor the filter settings; conditions are the time-locking event types"
        )
    out["custom_reference_applied"] = bool(info["custom_ref_applied"])
    out["bads"] = info["bads"]
    if md is not None:
        out["metadata"] = {
            c: (sorted(md[c].dropna().unique().tolist()) if md[c].nunique() <= 6 else "continuous") for c in md.columns
        }
    print(json.dumps(out, indent=1, ensure_ascii=False, default=str))


def windows(spec):
    """Heuristic candidates only: peaks of the ROI waveform averaged over all subjects (equal weight) and all
    conditions, searched in each component's [tmin_ms, tmax_ms] (use a generous search range here). The reported
    interval is the full width at half prominence, not a rule; the user decides names and final windows."""
    check_spec(spec, allow_region=True)
    for c in spec.get("components", []):
        if "channels" not in c and not ("region" in c and "polarity" in c):
            die(f"component {c.get('name')}: give 'channels' or 'region' + 'polarity'")
    data, times, info, _ = load(spec)
    allsub = np.concatenate([d.mean(1) for d in data.values()]).mean(0)  # (ch, t)
    ms = times * 1000
    win_list = []
    has_region = False
    for c in spec["components"]:
        if "region" in c and "polarity" in c:
            has_region = True
            missing = [ch for ch in c["region"] if ch not in info.ch_names]
            if missing:
                die(f"component {c['name']}: region channels {missing} not in data channels")
            sel = (ms >= c["tmin_ms"]) & (ms <= c["tmax_ms"])
            t = ms[sel]
            if len(t) == 0:
                die(f"component {c['name']}: no samples in search range {c['tmin_ms']}–{c['tmax_ms']} ms")
            reg_idx = [info.ch_names.index(ch) for ch in c["region"]]
            reg_data = allsub[reg_idx][:, sel]
            sign = 1 if c["polarity"] == "positive" else -1
            if c["polarity"] == "positive":
                ch_rel_idx, t_rel_idx = np.unravel_index(np.argmax(reg_data), reg_data.shape)
            else:
                ch_rel_idx, t_rel_idx = np.unravel_index(np.argmin(reg_data), reg_data.shape)
            peak_val = float(reg_data[ch_rel_idx, t_rel_idx])
            peak_channel = c["region"][ch_rel_idx]
            peak_t = float(t[t_rel_idx])

            print(
                f"\n{c['name']} · region {', '.join(c['region'])} ({c['polarity']}) · search {c['tmin_ms']}–{c['tmax_ms']} ms "
                f"(all {sum(len(d) for d in data.values())} subjects, all conditions, equal weights)"
            )

            ch_full_idx = info.ch_names.index(peak_channel)
            y_full = sign * allsub[ch_full_idx]
            sel_indices = np.where(sel)[0]
            full_peak_idx = int(sel_indices[t_rel_idx])

            is_edge = t_rel_idx == 0 or t_rel_idx == len(t) - 1
            pks, _ = find_peaks(y_full)

            if is_edge or (full_peak_idx not in pks):
                print(f"  no peak inside {c['tmin_ms']}–{c['tmax_ms']} ms (extreme at the range edge)")
                continue

            _, _, a, b = peak_widths(y_full, [full_peak_idx], rel_height=0.5)
            lo, hi = a[0], b[0]
            idx_lo = max(0, min(len(ms) - 1, int(lo)))
            idx_hi = max(0, min(len(ms) - 1, int(np.ceil(hi))))
            win_tmin = round(float(ms[idx_lo]))
            win_tmax = round(float(ms[idx_hi]))

            # ROI = region channels whose deflection at the peak latency, measured from the peak's base (its height
            # minus its prominence), is >= 80 % of the peak's prominence; the peak channel is always included
            prom = float(peak_prominences(y_full, [full_peak_idx])[0][0])
            base = sign * peak_val - prom
            roi = [
                ch for ch in c["region"] if sign * allsub[info.ch_names.index(ch), full_peak_idx] - base >= 0.8 * prom
            ]

            # GFP (std over all channels) peak latency inside the range
            gfp = allsub[:, sel].std(axis=0)
            gfp_peak_t = float(t[np.argmax(gfp)])

            print(
                f"  peak channel {peak_channel}, latency {peak_t:.0f} ms, amplitude {peak_val:.2f} µV   FWHP {win_tmin:.0f}–{win_tmax:.0f} ms"
            )
            print(
                f"  ROI ({len(roi)} channels, >= 80 % of the peak's prominence {prom:.2f} µV above its base): {', '.join(roi)}"
            )
            print(f"  GFP peak: {gfp_peak_t:.0f} ms")
            if abs(gfp_peak_t - peak_t) > 50:
                print(
                    f"WARNING: {c['name']}: GFP peak ({gfp_peak_t:.0f} ms) is more than 50 ms from channel peak ({peak_t:.0f} ms)"
                )

            win_list.append(
                {
                    "name": c["name"],
                    "tmin_ms": int(win_tmin),
                    "tmax_ms": int(win_tmax),
                    "peak_ms": int(round(peak_t)),
                    "peak_channel": peak_channel,
                    "roi": roi,
                }
            )
        elif "channels" in c:
            sel = (ms >= c["tmin_ms"]) & (ms <= c["tmax_ms"])
            y, t = allsub[[info.ch_names.index(ch) for ch in c["channels"]]].mean(0)[sel], ms[sel]
            print(
                f"\n{c['name']} · {', '.join(c['channels'])} · search {c['tmin_ms']}–{c['tmax_ms']} ms "
                f"(all {sum(len(d) for d in data.values())} subjects, all conditions, equal weights)"
            )
            for sign, lab in ((1, "positive"), (-1, "negative")):
                pk, _ = find_peaks(sign * y, prominence=0.1 * np.ptp(y))
                if len(pk):
                    _, _, a, b = peak_widths(sign * y, pk, rel_height=0.5)
                    for p, lo, hi in zip(pk, a, b):
                        print(
                            f"  {lab:8s} peak {t[p]:5.0f} ms {y[p]:7.2f} µV   FWHP {t[int(lo)]:.0f}–{t[int(np.ceil(hi))]:.0f} ms"
                        )
        else:
            die(f"component {c.get('name')}: give 'channels' or 'region' + 'polarity'")

    if has_region:
        print(f"WINDOWS_JSON {json.dumps(win_list)}")


# ---------- plot ----------
MAX_LINES = 7


def colors_for(n, ordered, palette=None):
    if ordered:
        return [plt.cm.viridis(x) for x in np.linspace(0, 0.9, n)]
    return palette if palette is not None else LANCET


def letter(ax, i, x=-0.02, y=None, legacy=False, case=None):
    """Panel letter; bold 8 pt honoring active panel_label_case unless legacy."""
    txt = "abcdefghijklmnopqrstuvwxyz"[i % 26] if legacy else format_panel_label(i, case=case)
    ax.annotate(
        txt,
        (x, 1.0 if y is None else y),
        xycoords="axes fraction",
        xytext=(0, 15 if y is None else 0),
        textcoords="offset points",
        fontsize=8,
        fontweight="bold",
        va="bottom",
        ha="right",
    )


def sample_mask(ms, lo, hi):
    """Samples with lo <= t <= hi. FIF stores times as float32 (e.g. 306 ms reads as 305.99999), so bounds get a
    1 µs tolerance only; a window never widens to a neighbouring sample."""
    return (ms >= lo - 1e-3) & (ms <= hi + 1e-3)


def line_stats(x, idx, t, w):
    """x: (n_subj, n_ch, n_t) µV. ROI mean per subject, then mean and between-subject SEM over time (None if n < 2);
    topography = subject mean over the window at every channel."""
    roi = x[:, idx].mean(1)[:, t]
    sem = roi.std(0, ddof=1) / np.sqrt(len(roi)) if len(roi) > 1 else None
    return roi.mean(0), sem, x[:, :, w].mean(axis=(0, 2))


def box_axes(ax, fig, lo, hi, ylim, negative_up, *, show_xlabel=True, style=None):
    """V4 journal L-shaped axes wrapper for erp_plot.py."""
    tone_kw = (
        dict(
            ink=style.ink,
            spine=style.spine,
            muted=style.muted,
            zero_v_color=style.zero_v_color,
            zero_v_lw=style.zero_v_lw,
            zero_h_color=style.zero_h_color,
            zero_h_lw=style.zero_h_lw,
        )
        if style is not None
        else {}
    )
    journal_l_axes(ax, fig, lo, hi, ylim, negative_up, scale=1, ms_labels=True, show_xlabel=show_xlabel, **tone_kw)


def canvas_size(spec):
    """Rule T6: the canvas is fixed by the spec (default 180 × 120 mm), never derived from the content."""
    return spec.get("width_mm", 180), spec.get("height_mm", 120)


SLIDE_KEYS = {"slot", "deck_policy", "slide_in"}
SLIDE_MIN_PT = 5.0  # smallest house font in this module (map labels, colour-bar ticks)
SLIDE_FLOOR_PT = 8.0  # user 2026-11-29: smallest text on a slide figure when no deck_policy sets min_fig_pt


def slide_setup(spec, min_pt):
    """Slide mode (ADR 0004): the canvas is the deck's picture box (`slot` in `deck_policy`, or `slide_in` [w, h] in
    inches). The house layout is drawn at box / s and saved s times larger, s = floor / min_pt (the module's smallest
    house font), so text, lines and maps grow together and the PPT never rescales. Returns (spec, slide) or
    (spec, None); the returned spec carries the drawing canvas in width_mm / height_mm."""
    if not SLIDE_KEYS & spec.keys():
        return spec, None
    source = None
    if "slide_in" in spec:
        if {"slot", "deck_policy"} & spec.keys():
            die("slide_in cannot be combined with slot or deck_policy")
        size = spec["slide_in"]
        if not isinstance(size, (list, tuple)) or len(size) != 2:
            die("slide_in must be [width, height] in inches")
        w, h = size
        floor = SLIDE_FLOOR_PT
    elif {"slot", "deck_policy"} <= spec.keys():
        try:
            path = Path(spec["deck_policy"]).resolve()
            original = path.read_bytes()
            policy = json.loads(original.decode("utf-8-sig"))
            slots = policy["slots"]
            slot = spec["slot"]
            if not isinstance(slots, dict) or not isinstance(slot, str) or slot not in slots:
                die(f"slot {slot!r} is not defined in deck_policy")
            box = slots[slot]
            w, h, floor = box["w"], box["h"], policy["fonts"]["min_fig_pt"]
        except (KeyError, OSError, TypeError, ValueError) as exc:
            die(f"invalid deck_policy: {exc}")
        source = (str(path), hashlib.sha256(original).hexdigest())
    else:
        die("slide mode needs slot + deck_policy, or slide_in [w, h] in inches")
    if not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) and v > 0 for v in (w, h, floor)
    ):
        die("slide sizes and deck_policy fonts.min_fig_pt must be finite positive numbers")
    s = floor / min_pt
    slide = dict(scale=s, size_in=[w, h], floor_pt=floor, drawn_mm=[w * 25.4 / s, h * 25.4 / s])
    if not all(np.isfinite(v) and v > 0 for v in (s, *slide["drawn_mm"])):
        die("slide dimensions are out of range")
    spec = copy.copy(spec) if isinstance(spec, SourceSpec) else SourceSpec(spec)
    if source is not None:
        spec.deck_policy_path, spec.deck_policy_sha256 = source
    spec.update(width_mm=slide["drawn_mm"][0], height_mm=slide["drawn_mm"][1])
    return spec, slide


def save_figure(fig, out, slide=None, dpi=600, formats=None, style=None):
    """Rule T5: PNG to view, SVG with editable text, plus optional journal formats (PDF/EPS/TIFF). Slide mode saves s
    times larger (uniform: text, lines, maps, pads) and tags the PNG at `dpi`, so jyu-ppt places it 1:1 at the slot
    size; every visible text must reach the floor."""
    if not slide:
        res = export_utils.export_figure(fig, out, formats=formats, dpi=dpi, style=style)
        return res["outputs"]
    from PIL import Image

    s = slide["scale"]
    sizes = [t.get_fontsize() for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
    if sizes and min(sizes) * s < slide["floor_pt"] - 1e-6:
        die(
            f"slide text {min(sizes) * s:.1f} pt < floor {slide['floor_pt']:g} pt: lower the module's SLIDE_MIN_PT "
            f"to {min(sizes):g}"
        )
    slide["min_text_pt"] = min(sizes) * s if sizes else None
    fig.savefig(f"{out}.png", dpi=dpi * s)
    with Image.open(f"{out}.png") as im:
        im.load()
        im.save(f"{out}.png", dpi=(dpi, dpi))  # ppt_kit reads native size = px / dpi
    fig.savefig(f"{out}.svg")
    svg = Path(f"{out}.svg").read_text(encoding="utf8")
    root = re.search(r"<svg\b[^>]*>", svg)
    head = re.sub(r'\b(width|height)="([\d.]+)pt"', lambda m: f'{m[1]}="{float(m[2]) * s:.4f}pt"', root[0])
    Path(f"{out}.svg").write_text(svg[: root.start()] + head + svg[root.end() :], encoding="utf8")
    written = {"png": Path(f"{out}.png"), "svg": Path(f"{out}.svg")}
    extra_fmts = [f for f in export_utils.resolve_formats(formats, style=style) if f not in ("png", "svg")]
    if extra_fmts:
        res = export_utils.export_figure(fig, out, formats=extra_fmts, dpi=dpi * s, style=style)
        written.update(res["outputs"])
    return written


GAP_MM, CBAR_MM, CBAR_PAD_MM = 8.0, 4.0, 4.0  # rule L4: waveform-map gap, colour bar width and its spacer


def line_styles(spec, n, *, accessible=None):
    """Solid unless the spec gives one style per line or active accessible mode enables redundant dashes."""
    if spec.get("linestyles"):
        styles = spec["linestyles"]
        if len(styles) != n or any(x not in ("-", "--", ":", "-.") for x in styles):
            die(f"linestyles needs one of '-', '--', ':', '-.' per line ({n} lines)")
        return styles
    use_acc = (
        bool(accessible)
        if accessible is not None
        else (spec.get("style") != "legacy" and resolve_active_style(spec.get("style")).redundant)
    )
    if use_acc:
        return [MULTI_CONDITION_DASHES[i % len(MULTI_CONDITION_DASHES)] for i in range(n)]
    return ["-"] * n


def legend_size(spec, n, labels, colors):
    """One-column legend measured once on an empty figure of the final size: width and height as fractions of a
    waveform panel, the tick-label band as a fraction of panel height, and the width in mm."""
    fig, gs = canvas(spec, n, len(labels), maps=spec.get("kind", "combo") == "combo")
    ax = fig.add_subplot(gs[0, 0])
    for lab, col, ls in zip(labels, colors, line_styles(spec, len(labels))):
        ax.plot([], [], color=col, ls=ls, lw=ERP_LINEWIDTH, label=lab)
    leg = ax.legend(**LEGEND_KW)
    fig.canvas.draw()
    win = leg.get_window_extent()
    bb = win.transformed(ax.transAxes.inverted())
    axis_frac = 10 / (ax.get_window_extent().height * 72 / fig.dpi)  # 6-pt tick label + 3-pt offset + 1 pt
    plt.close(fig)
    return bb.width, bb.height, axis_frac, win.width / fig.dpi * 25.4


MAP_GAP_MM = 3.0  # between rows of maps: the 6-pt label under a map must clear the head (nose) of the map below


def map_hspace(block_mm, nrow, floor):
    """GridSpec hspace for nrow rows of maps in a block_mm-tall block, so that rows keep at least MAP_GAP_MM."""
    if nrow < 2:
        return floor
    return max(floor, MAP_GAP_MM / ((block_mm - (nrow - 1) * MAP_GAP_MM) / nrow))


def topo_grid(n_lines):
    ncol = int(np.ceil(np.sqrt(n_lines)))
    return int(np.ceil(n_lines / ncol)), ncol


MIN_WAVE_MM = 15.0  # a waveform panel shorter than this cannot hold legible ticks, labels and lines (rule L3)
SIDE_MAP_SHARE, SIDE_HEAD_MAX_MM = 0.45, 40.0  # rule L4: side map column ≤ 45 % of the usable width; head ≤ 40 mm


def wave_panel_mm(H, n, box=False, legacy=False):
    """Height of each of n stacked waveform panels on an H-mm canvas (the geometry of canvas())."""
    if legacy:
        top_m, bot_m = 9.0, 14.0 if box else 9.0
        avail, need = H - top_m - bot_m, 18.0 if box else 13.0
    else:
        top_m, bot_m = 12.0, 10.0
        avail, need = H - top_m - bot_m, 11.0
    if n < 2 or 0.55 * avail / (n + 0.55 * (n - 1)) >= need:
        return avail / (n + 0.55 * (n - 1))
    return (avail - (n - 1) * need) / n


def inset_mode(spec):
    """Rule L12: topomaps drawn inside the waveform panels, panels in a grid, instead of a map column per panel."""
    return spec.get("kind", "combo") == "combo" and spec.get("map_placement", "side") == "inset"


def canvas(spec, n, n_lines, gap=GAP_MM, maps=True):
    """Fixed physical canvas, all widths in mm (wspace 0): waveforms | gap (8 mm, widened for the legend by rule L7)
    | topomaps (head side from the panel height, at most 40 mm and 45 % of what is left) | spacer | colour bar. Stops when the stacked
    panels would be shorter than MIN_WAVE_MM (rule L3), naming a height_mm that works."""
    W, H = canvas_size(spec)
    is_legacy = spec.get("style") == "legacy"
    is_box = effective_axes(spec) == "box"
    if wave_panel_mm(H, n, is_box, legacy=is_legacy) < MIN_WAVE_MM:
        need = next(
            (h for h in range(int(H) + 1, 1001) if wave_panel_mm(h, n, is_box, legacy=is_legacy) >= MIN_WAVE_MM), None
        )
        other = "conditions" if spec.get("overlay", "groups") == "groups" else "groups"
        die(
            f"{n} stacked waveform panels would be {wave_panel_mm(H, n, is_box, legacy=is_legacy):.0f} mm tall each; at least {MIN_WAVE_MM:g} mm "
            f"keep ticks and labels legible (rule L3): use height_mm {need} or more at width_mm {W:g}"
            + (
                f", or overlay '{other}' ({n_lines} panel{'s' * (n_lines > 1)})"
                if n_lines < n and wave_panel_mm(H, n_lines, is_box, legacy=is_legacy) >= MIN_WAVE_MM
                else ""
            )
            + ", or fewer panels"
        )
    fig = plt.figure(figsize=(W * MM, H * MM))
    tiny = 1e-3  # kind "erp": the map and colour-bar columns collapse to nothing
    pad, bar = (CBAR_PAD_MM, CBAR_MM) if maps else (tiny, tiny)
    left_m = 14.0 if is_box else 12.0
    right_m = 12.0
    top_m = 12.0 if not is_legacy else 9.0
    bot_m = 10.0 if not is_legacy else (14.0 if is_box else 9.0)
    usable = W - left_m - right_m - gap - pad - bar  # side margins
    nrow_t, ncol_t = topo_grid(n_lines)
    cols = ncol_t + 0.02 * (ncol_t - 1)  # columns + the subgrid's wspace 0.02 in draw()
    head = min(
        (wave_panel_mm(H, n, is_box, legacy=is_legacy) - (nrow_t - 1) * MAP_GAP_MM)
        / nrow_t,  # rows fill the panel height
        SIDE_HEAD_MAX_MM,
        SIDE_MAP_SHARE * usable / cols,
    )
    topo_mm = head * cols if maps else tiny
    avail, need = (
        H - top_m - bot_m,
        (18.0 if is_box else 13.0) if is_legacy else 11.0,
    )  # facet label + ROI title + letter need 13 mm (18 mm in box mode)
    hspace = 0.55 if n < 2 or 0.55 * avail / (n + 0.55 * (n - 1)) >= need else need / ((avail - (n - 1) * need) / n)
    gs = GridSpec(
        n,
        5,
        figure=fig,
        width_ratios=[usable - topo_mm, gap, topo_mm, pad, bar],
        hspace=hspace,
        wspace=0,
        left=left_m / W,
        right=1 - right_m / W,
        top=1 - top_m / H,
        bottom=bot_m / H,
    )
    return fig, gs


def single_panel_corner(firsts, ylims, windows, x, lo, hi, size):
    """Rule L7 with one waveform panel (no gap between panels): upper or lower right inside the panel, the side
    with the most room in the worst figure of the set; stop if a gray band reaches into the legend's strip."""
    rooms = [legend_room(f, x, lo, hi, y, size[0], w, size[2]) for f, y, w in zip(firsts, ylims, windows)]
    high, low = min(r[0] for r in rooms), min(r[1] for r in rooms)
    if max(high, low) == -np.inf:
        die(
            "one waveform panel: a gray band reaches into the legend's strip at the right; add a panel or change xlim_ms"
        )
    return "high" if high >= low else "low"


def obstacles_of(fig):
    """Window extents of every text and every axes (waveform areas with their tick labels and axis titles, topomap
    heads) in the figure."""
    R = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(R) for t in fig.texts if t.get_text()]
    for a in fig.axes:
        boxes.append(
            a.get_tightbbox(R) if a.xaxis.label.get_text() else a.get_window_extent(R)
        )  # box axes: labels outside
        boxes += [t.get_window_extent(R) for t in a.texts + [a.title] if t.get_visible() and t.get_text()]
    return boxes


# ---------- rule L12: panels in a grid, each with its topomaps inside it (map_placement "inset") ----------
INSET_MAX_MM, INSET_MIN_MM, INSET_MAX_SHARE = 30.0, 7.0, 0.27  # map side: at most this share of the panel width
INSET_LABEL_MM, INSET_COL_GAP_MM = 2.2, 1.0  # line name under a map; between maps
INSET_SHARE_W, INSET_SHARE_H = 0.72, 0.7  # the block takes at most this share of the panel's width and height
INSET_FIG_BAR_MM = (
    8.0  # right edge of the figure: the one colour bar shared by every map (scale is shared) + tick labels
)
INSET_RES_MM = 0.5  # raster of the free-space search
INSET_CLEAR_MM = 0.8  # clearance kept between the block and every obstacle
INSET_GROWTH = 2.0  # the y-range may grow to this multiple of the data range to make room; beyond that, no room
INSET_ASPECT = 1.0  # waveform panel width : height when height_mm is not given
# spacing tiers, used in order while the maps do not fit: (gap across, gap down, side margin) in mm; across holds "ms" and
# the next panel's first tick label, down the facet name, electrodes title and letter, the margin "−200" and "ms"
INSET_SPACING = ((9.0, 13.0, 12.0), (6.5, 12.0, 8.0))


def inset_rows(spec, keys):
    """Rows of panel keys: the spec's `grid`, else automatic (up to 3 panels in a row, up to 8 in two rows, then 3)."""
    if spec.get("grid"):
        return [list(r) for r in spec["grid"]]
    n = len(keys)
    nrow = 1 if n <= 3 else 2 if n <= 8 else 3
    ncol = int(np.ceil(n / nrow))
    return [keys[i : i + ncol] for i in range(0, n, ncol)]


def inset_shape(n_lines):
    """(rows, columns) of the maps of one panel: one row up to 4 lines — two maps are never stacked (user, 2026-09-29) —
    beyond that balanced rows of at most 4."""
    nrow = int(np.ceil(n_lines / 4))
    return nrow, int(np.ceil(n_lines / nrow))


def inset_group(s, shape, tw=0.0):
    """(width, height) in mm of the block: maps of side s in shape = (rows, columns), each with its label under it;
    tw = the widest map label, which can widen the columns."""
    nrow, ncol = shape
    return (ncol * max(s, tw) + (ncol - 1) * INSET_COL_GAP_MM, nrow * s + (nrow - 1) * MAP_GAP_MM + INSET_LABEL_MM)


def inset_top(shape, pw, ph, tw=0.0):
    """Largest map side of a shape in a pw × ph mm panel: at most INSET_MAX_SHARE of the width (never below the
    minimum) and INSET_MAX_MM, the block within INSET_SHARE_W / INSET_SHARE_H of the panel, every column as wide as the
    widest label. 0 if the labels alone do not fit."""
    nrow, ncol = shape
    col = (INSET_SHARE_W * pw - (ncol - 1) * INSET_COL_GAP_MM) / ncol
    if col < tw:
        return 0.0
    return min(
        INSET_MAX_MM,
        max(INSET_MIN_MM, INSET_MAX_SHARE * pw),
        col,
        (INSET_SHARE_H * ph - INSET_LABEL_MM - (nrow - 1) * MAP_GAP_MM) / nrow,
    )


def inset_min_block(n_lines, pw, tw=0.0):
    """Height (mm) of the smallest block (minimum size) that the panel width allows; 0 if the width rules it out."""
    shape = inset_shape(n_lines)
    return inset_group(INSET_MIN_MM, shape, tw)[1] if inset_top(shape, pw, 1e4, tw) >= INSET_MIN_MM - 1e-9 else 0.0


def text_widths_mm(texts, size):
    """Widths (mm) of texts at `size` pt in the figure font, measured on a throwaway figure."""
    tmp = plt.figure()
    out = [
        tmp.text(0, 0, x, fontsize=size).get_window_extent(tmp.canvas.get_renderer()).width * 25.4 / tmp.dpi
        for x in texts
    ]
    plt.close(tmp)
    return out


def inset_geometry(spec, rows, labels, tier=0):
    """Canvas and panels in mm: (W, H, pw, ph, xs, ys, tw); panel (r, c) has its lower-left corner at (xs[c], ys[r]);
    tw: the widest map label. `tier`: which INSET_SPACING. Height: the spec's, else the one that gives
    INSET_ASPECT panels, or taller if the maps need it. The legend takes the strip under the grid."""
    n_lines = len(labels)
    tw = max(text_widths_mm(labels, 5))
    W = spec.get("width_mm", 180)
    is_box = effective_axes(spec) == "box"
    gx, gy, mx = INSET_SPACING[tier]
    if is_box:
        gx += 4.5
        gy += 5.5
        mx = max(mx + 2.0, 13.0)
    R, C = len(rows), max(len(r) for r in rows)
    top, bottom = 9.0, 10.5 + 3.6 * int(np.ceil(n_lines / 4)) + (5.0 if is_box else 0.0)
    pw = (W - 2 * mx - INSET_FIG_BAR_MM - (C - 1) * gx) / C
    block = inset_min_block(
        n_lines, pw, tw
    )  # curves keep ~60 % of the panel height: it holds the block and its margins
    ph = max(pw / INSET_ASPECT, (block + 3.2) / 0.38, 1.05 * block / INSET_SHARE_H)
    H = spec.get("height_mm") or (top + bottom + R * ph + (R - 1) * gy)
    ph = (H - top - bottom - (R - 1) * gy) / R
    return (
        W,
        H,
        pw,
        ph,
        [mx + c * (pw + gx) for c in range(C)],
        [H - top - (r + 1) * ph - r * gy for r in range(R)],
        tw,
    )


def inset_obstacles(pw, ph, x, series, lo, hi, ylim, negative_up, box=False):
    """Boolean raster (columns × rows of INSET_RES_MM) over a pw × ph mm waveform panel: True where the block would
    touch something. Occupied: the envelope of every visible line (mean ±
    SEM if drawn, the whole vertical extent between the lowest and highest line), and more at the x tick columns
    where a label may sit just past lines on both sides of the axis; the x-axis with its tick labels; the y-axis with
    its tick labels and "µV" (box axes: only the 0-µV and 0-ms lines). The block also keeps INSET_CLEAR_MM from each."""
    r = INSET_RES_MM
    nx, ny = int(np.ceil(pw / r)), int(np.ceil(ph / r))
    xm, ym = (np.arange(nx) + 0.5) * r, (np.arange(ny) + 0.5) * r
    xd = lo + xm / pw * (hi - lo)
    span = ylim[1] - ylim[0]

    def to_mm(v):  # µV → mm above the panel's bottom edge
        f = (np.asarray(v) - ylim[0]) / span
        return (1 - f if negative_up else f) * ph

    a = to_mm(np.min([np.interp(xd, x, m - e) for m, e in series], axis=0))
    b = to_mm(np.max([np.interp(xd, x, m + e) for m, e in series], axis=0))
    low, high = np.minimum(a, b), np.maximum(a, b)
    x_of = lambda ms: (ms - lo) / (hi - lo) * pw
    y0 = float(to_mm(0.0))
    k = int(round(2 * INSET_CLEAR_MM / r)) | 1
    if box:
        pad = INSET_CLEAR_MM
        low, high = minimum_filter1d(low - pad, k), maximum_filter1d(high + pad, k)
        occ = (ym[None, :] >= low[:, None]) & (ym[None, :] <= high[:, None])
        occ |= (np.abs(ym - y0) <= INSET_CLEAR_MM)[None, :]  # 0-µV line
        x0 = x_of(0.0)
        occ[np.abs(xm - x0) <= INSET_CLEAR_MM, :] = True  # 0-ms line
    else:
        step = (
            200 if hi - lo >= 600 else 100 if hi - lo >= 300 else 50
        )  # the tick steps of cross_axes (before any doubling)
        near_tick = np.zeros(nx, bool)
        for v in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step):
            if v != 0:
                near_tick |= np.abs(xm - x_of(v)) <= 3.6
        pad = INSET_CLEAR_MM + np.where(
            near_tick & (low <= y0) & (high >= y0), 3.2, 0.0
        )  # a label past lines on both sides
        low, high = minimum_filter1d(low - pad, k), maximum_filter1d(high + pad, k)
        occ = (ym[None, :] >= low[:, None]) & (ym[None, :] <= high[:, None])
        occ |= (np.abs(ym - y0) <= 3.4)[None, :]  # x-axis and its labels
        x0 = x_of(0.0)
        occ[(xm >= x0 - 5.5) & (xm <= x0 + 1.5), :] = True  # y-axis and its labels
        occ[np.ix_((xm >= x0 - 0.5) & (xm <= x0 + 6.5), ym >= ph - 4.4)] = True  # "µV"
    return occ


def inset_slot(occ, pw, ph, gw, gh, ii=None):
    """Lower-left corner (mm) of the best free gw × gh block, or None. Free = no obstacle within INSET_CLEAR_MM and
    inside the panel with 0.8 mm to spare. Best = nearest to the lower right of the panel (user, 2026-09-30)."""
    r, c = INSET_RES_MM, int(np.ceil(INSET_CLEAR_MM / INSET_RES_MM))
    nx, ny = occ.shape
    if ii is None:
        ii = np.zeros((nx + 1, ny + 1), int)
        ii[1:, 1:] = occ.cumsum(0).cumsum(1)
    wi, hi_ = int(np.ceil(gw / r)), int(np.ceil(gh / r))
    m = int(np.ceil(0.8 / r))
    I, J = np.meshgrid(np.arange(m, nx - wi - m + 1), np.arange(m, ny - hi_ - m + 1), indexing="ij")
    if I.size == 0:
        return None
    x0, y0, x1, y1 = (
        np.clip(I - c, 0, nx),
        np.clip(J - c, 0, ny),
        np.clip(I + wi + c, 0, nx),
        np.clip(J + hi_ + c, 0, ny),
    )
    free = (ii[x1, y1] - ii[x0, y1] - ii[x1, y0] + ii[x0, y0]) == 0
    if not free.any():
        return None
    xa, ya = I * r, J * r
    cost = np.abs(xa + gw / 2 - 0.78 * pw) / pw + 0.3 * np.abs(ya + gh / 2 - 0.15 * ph) / ph
    i, j = np.unravel_index(np.argmin(np.where(free, cost, np.inf)), cost.shape)
    return float(I[i, j] * r), float(J[i, j] * r)


def inset_plan(
    comp, p, lines, stats, ms_t, lo, hi, negative_up, pw, ph, lay, tw, ylim, side=None, cap=None, box=False, cache=None
):
    """Rule L12 for one panel p (pw × ph mm): the map size and the free place of the block, or None. `ylim` is grown in
    place while the block needs room, up to span `cap` (None: not at all). With `side` the maps have exactly that
    size, otherwise the largest that fits (down to INSET_MIN_MM). Returns (side_mm, (x0, y0) mm from the panel's
    lower-left corner)."""
    ser = [
        stats[p, l] if stats[p, l][1] is not None else (stats[p, l][0], np.zeros_like(stats[p, l][0])) for l, _ in lines
    ]
    sizes = [side] if side else list(np.arange(np.floor(2 * inset_top(lay, pw, ph, tw)) / 2, INSET_MIN_MM - 1e-9, -0.5))
    for (
        sz
    ) in sizes:  # largest first; each size may grow the y-range up to `cap` (user, 2026-09-30: maps as big as possible)
        yl = list(ylim)
        for _ in range(30):
            ckey = (p, round(pw, 4), round(ph, 4), round(yl[0], 6), round(yl[1], 6), bool(negative_up), bool(box))
            cached = cache.get(ckey) if cache is not None else None
            if cached is None:
                occ = inset_obstacles(pw, ph, ms_t, ser, lo, hi, yl, negative_up, box=box)
                nx, ny = occ.shape
                ii = np.zeros((nx + 1, ny + 1), int)
                ii[1:, 1:] = occ.cumsum(0).cumsum(1)
                if cache is not None:
                    cache[ckey] = (occ, ii)
            else:
                occ, ii = cached
            slot = inset_slot(occ, pw, ph, *inset_group(sz, lay, tw), ii=ii)
            if slot:
                ylim[:] = yl
                return float(sz), slot
            if cap is None or yl[1] - yl[0] > cap:
                break
            yl[0] -= 0.12 * (yl[1] - yl[0])  # make room below the lines
    return None


def inset_settle(
    comp, keys, lines, stats, ms_t, lo, hi, negative_up, pw, ph, tw, lay, box=False, cache=None, fixed_ylim=None
):
    """One y-range and one map size for all the panels of a figure (they are meant to be compared), for the layout
    shape `lay` = (rows, columns) of maps: start from the shared data range, plan every panel, keep the widest
    range and the smallest size, repeat until nothing changes. None when some panel has no place (without growing the
    y-range past INSET_GROWTH times the data range). Returns (ylim, side)."""
    if fixed_ylim is not None:
        lo_d = min(float((m - (0.0 if e is None else e)).min()) for m, e in stats.values())
        hi_d = max(float((m + (0.0 if e is None else e)).max()) for m, e in stats.values())
        _check_ylim_clip(fixed_ylim, lo_d, hi_d, label=comp.get("name", "inset waveform"))
        base = [float(fixed_ylim[0]), float(fixed_ylim[1])]
        cap = None
    else:
        base = data_ylim(stats, ph * 72 / 25.4, negative_up)
        cap = INSET_GROWTH * (base[1] - base[0])
    ylim, side = list(base), None
    for _ in range(8):
        before, sides = (list(ylim), side), []
        for p in keys:
            yl = list(ylim)
            got = inset_plan(
                comp, p, lines, stats, ms_t, lo, hi, negative_up, pw, ph, lay, tw, yl, side, cap, box=box, cache=cache
            )
            if got is None:
                return None
            ylim = [min(ylim[0], yl[0]), max(ylim[1], yl[1])]
            sides.append(got[0])
        side = min(sides + ([side] if side else []))
        if (list(ylim), side) == before:
            return ylim, side
    return None


def inset_fit(spec, comp, rows, keys, labels, lines, stats, ms_t, lo, hi, negative_up, cache=None):
    """What to do when the maps do not fit (user, 2026-09-29: adapt the spacing between the panels): try the default
    spacing, then each tighter one (INSET_SPACING); the first that gives every panel a place wins. Maps stay in one row
    (up to 4).
    Returns (geo, shared) with shared = ylim, side, layout, spacing tier; stops with the fixes if nothing fits."""
    tried, lay = [], inset_shape(len(lines))
    is_box = effective_axes(spec) == "box"
    fixed_ylim = spec.get("ylim_uv")
    for tier in range(len(INSET_SPACING)):
        geo = inset_geometry(spec, rows, labels, tier)
        tried.append(f"{geo[2]:.0f} × {geo[3]:.0f} mm")
        if inset_top(lay, geo[2], geo[3], geo[6]) < INSET_MIN_MM - 1e-9:
            continue
        got = inset_settle(
            comp,
            keys,
            lines,
            stats,
            ms_t,
            lo,
            hi,
            negative_up,
            geo[2],
            geo[3],
            geo[6],
            lay,
            box=is_box,
            cache=cache,
            fixed_ylim=fixed_ylim,
        )
        if got:
            return geo, dict(ylim=got[0], side=got[1], layout=lay, tier=tier)
    die(
        f"no free place for {len(lines)} maps in one row inside the waveform panels (rule L12: the block must clear the "
        f"curves, the axes and the gray window band, which is full height; panels tried: {', '.join(dict.fromkeys(tried))}"
        "): use fewer panels per row (grid), a larger width_mm or height_mm, fewer lines, shorter line names, or "
        "map_placement 'side'"
    )


def inset_audit(fig, ax, items, series, x):
    """Rule L12, checked on the drawn panel: every part of the map block (`items`: name → display box: each map with
    its label) against the curves (mean ± SEM), the gray window band if any, the two axis lines, every text of the panel, its neighbours in the block, and the panel's own edge.
    Returns the clashes found, as text."""
    R = fig.canvas.get_renderer()
    pts = np.vstack([path_points(ax.transData.transform(np.c_[x, y])) for m, e in series for y in (m - e, m, m + e)])
    fixed = {"the gray window band": p.get_window_extent(R) for p in ax.patches}
    fixed |= {f"the {n} axis": ax.spines[n].get_window_extent(R) for n in ("left", "bottom")}
    fixed |= {
        f"the text {t.get_text()!r}": t.get_window_extent(R) for t in ax.texts if t.get_visible() and t.get_text()
    }
    inside, out, names = ax.get_window_extent(R), [], list(items)
    for i, n in enumerate(names):
        bb = items[n]
        if ((pts[:, 0] > bb.x0) & (pts[:, 0] < bb.x1) & (pts[:, 1] > bb.y0) & (pts[:, 1] < bb.y1)).any():
            out.append(f"{n} covers a line")
        out += [f"{n} overlaps {o}" for o, ob in fixed.items() if bb.overlaps(ob)]
        out += [f"{n} overlaps {m}" for m in names[i + 1 :] if bb.overlaps(items[m])]
        if bb.x0 < inside.x0 - 0.5 or bb.x1 > inside.x1 + 0.5 or bb.y0 < inside.y0 - 0.5 or bb.y1 > inside.y1 + 0.5:
            out.append(f"{n} leaves the panel")
    return out


def draw_inset(
    spec,
    comp,
    rows,
    names,
    lines,
    colors,
    stats,
    topo,
    v,
    info,
    ms,
    t,
    lo,
    hi,
    negative_up,
    sphere,
    shared,
    geo,
    cache=None,
):
    """Rule L12: one figure with the waveform panels in a grid (`rows` of panel keys, `names`: key → label), each with
    its maps and their colour bar inside it, and one legend under the grid. `shared`: the y-range and map size of the
    panels; `geo`: inset_geometry(). Returns the figure, the largest |value| of the interpolated maps, line and map
    counts, the size in mm and the self-check record (every part of every map block against everything it must
    clear, rule L12; a clash stops the script)."""
    W, H, pw, ph, xs, ys, tw = geo
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    is_box = effective_axes(spec) == "box"
    rc_ov = style_rc_overrides(active_style) if (active_style is not None and active_style.tone != "cool") else {}
    panel_case = None if active_style is None else active_style.panel_label_case
    with plt.rc_context(rc_ov):
        fig = plt.figure(figsize=(W * MM, H * MM))
        levels = np.linspace(-v, v, TOPO["contours"] + 1)  # one set of contour levels for every map
        styles = line_styles(spec, len(lines), accessible=False if is_legacy else active_style.redundant)
        n_lines = n_maps = 0
        peak = 0.0
        axes = []
        for r, row in enumerate(rows):
            for c, key in enumerate(row):
                ax = fig.add_axes([xs[c] / W, ys[r] / H, pw / W, ph / H])
                letter(ax, len(axes), legacy=is_legacy, case=panel_case)
                axes.append((ax, key, ys[r], xs[c]))
                for (l, lab), col, ls in zip(lines, colors, styles):  # no gray band in this layout (user, 2026-09-30)
                    m, e = stats[key, l]
                    draw_waveform_trace(
                        ax,
                        ms[t],
                        m,
                        band=None if e is None else (m - e, m + e),
                        line_kw=dict(color=col, ls=ls, lw=ERP_LINEWIDTH, label=lab),
                        fill_kw=dict(color=col, **ERP_BAND),
                    )
                    n_lines += 1
                ax.set_title(
                    f"{comp['name']} · " + ", ".join(comp["channels"]), pad=6, fontsize=7
                )  # L5: component, electrodes
                if is_legacy:
                    below_pt = 20.0 if is_box else min(0.06 * ph * 72 / 25.4, 7.1)
                    ax.annotate(
                        names[key],
                        (0.5, 0),
                        xycoords="axes fraction",
                        xytext=(0, -below_pt),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=7.5,
                        fontweight="bold",
                    )
                else:
                    ax.annotate(
                        names[key],
                        (0, 0.5),
                        xycoords="axes fraction",
                        xytext=(-28, 0),
                        textcoords="offset points",
                        ha="right",
                        va="center",
                        fontsize=7.0,
                        fontweight="bold",
                        rotation=90,
                    )
                ax.set_xlim(lo, hi)
        for ax, key, _, _ in axes:  # ticks last: the y-range is the shared one
            if is_box:
                box_axes(ax, fig, lo, hi, shared["ylim"], negative_up, style=active_style)
            else:
                env = [(m, np.zeros_like(m) if e is None else e) for (pp, _), (m, e) in stats.items() if pp == key]
                cross_axes(
                    ax,
                    fig,
                    lo,
                    hi,
                    shared["ylim"],
                    negative_up,
                    ms[t],
                    np.min([m - e for m, e in env], axis=0),
                    np.max([m + e for m, e in env], axis=0),
                )
        lay = shared["layout"]
        nrow_t, ncol_t = lay
        side, R = shared["side"], fig.canvas.get_renderer()
        audit = dict(panels=len(axes), parts_checked=0, clashes=[])
        for ax, key, y0, x0 in axes:  # maps, colour bar and window text, once the panel is final
            got = inset_plan(
                comp,
                key,
                lines,
                stats,
                ms[t],
                lo,
                hi,
                negative_up,
                pw,
                ph,
                lay,
                tw,
                list(shared["ylim"]),
                side,
                box=is_box,
                cache=cache,
            )
            if got is None:
                die(
                    f"no free place for the maps inside panel {key!r} at the shared size and y-range (rule L12); "
                    "use map_placement 'side'"
                )
            size_mm, slot = got
            left, bottom = x0 + slot[0], y0 + slot[1]
            boxes = {}
            for j, (l, lab) in enumerate(lines):
                row, col = j // ncol_t, j % ncol_t
                mx = left + col * (max(size_mm, tw) + INSET_COL_GAP_MM) + (max(size_mm, tw) - size_mm) / 2
                my = bottom + INSET_LABEL_MM + (nrow_t - 1 - row) * (size_mm + MAP_GAP_MM)
                tax = fig.add_axes([mx / W, my / H, size_mm / W, size_mm / H])
                topo_sensor_kw = topomap_sensor_kwargs(spec, info)
                im, _ = draw_topomap(
                    topo[key, l],
                    info,
                    axes=tax,
                    show=False,
                    cmap=spec.get("cmap", ERP_CMAP),
                    vlim=(-v, v),
                    contours=levels,
                    extrapolate=TOPO["extrapolate"],
                    image_interp=TOPO["image_interp"],
                    sphere=sphere,
                    **topo_sensor_kw,
                )  # rule L11: default sensors=False
                a_ = im.get_array()
                if np.ma.count(a_):
                    peak = max(peak, float(np.ma.abs(a_).max()))
                tax.text(0.5, -0.04, lab, transform=tax.transAxes, ha="center", va="top", fontsize=5)
                n_maps += 1
                boxes[f"the map {lab!r}"] = tax.get_tightbbox(R)
            ser = [(m, np.zeros_like(m) if e is None else e) for (pp, _), (m, e) in stats.items() if pp == key]
            clash = inset_audit(fig, ax, boxes, ser, ms[t])  # the self-check: a clash is never shipped
            audit["parts_checked"] += len(boxes)
            if clash:
                die(
                    f"maps inside the waveform panel {key!r} fail their own check (rule L12): {clash}; use map_placement 'side'"
                )
        top_y, bot_y = ys[0] + ph, ys[-1]  # one vertical colour bar at the figure's right edge, mid-height of the grid
        bh = min(0.45 * (top_y - bot_y), 45.0)
        cax = fig.add_axes([(xs[-1] + pw + 11.0) / W, ((top_y + bot_y) / 2 - bh / 2) / H, 2.0 / W, bh / H])
        cb = fig.colorbar(im, cax=cax, ticks=[-v, 0, v])
        cb.ax.set_yticklabels([f"{-v:.1f}".replace("-", "−"), "0", f"{v:.1f}"])
        cb.ax.set_title("µV", fontsize=6, pad=3)
        cb.ax.tick_params(labelsize=6, width=0.4, length=2)
        cb.outline.set_linewidth(0.4)
        h, lab = axes[0][0].get_legend_handles_labels()  # one legend for the whole grid, centred under it
        fig.legend(
            h,
            lab,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.5 / H),
            ncol=min(len(lab), 4),
            columnspacing=1.5,
            borderaxespad=0,
            handlelength=1.2,
            labelspacing=0.3,
        )
        return fig, peak, n_lines, n_maps, [W, H], audit


def grow_for_legend(ylim, stats, p, lines, ms_t, lo, hi, comp, leg_size, corner):
    """Single panel, legend inside at the upper/lower right: grow the y-range on that side until the legend has room
    above (or below) the visible lines (rule L7); re-measured after each step because the axis band is fixed in points."""
    high = corner == "high"
    need = leg_size[1] + 0.03
    for _ in range(10):
        room = legend_room(
            [stats[p, l] for l, _ in lines],
            ms_t,
            lo,
            hi,
            ylim,
            leg_size[0],
            [(b["tmin_ms"], b["tmax_ms"]) for b in comp["bands"]],
            leg_size[2],
        )
        free, span = room[0 if high else 1], ylim[1] - ylim[0]
        if free >= need - 1e-3:
            break
        d = (need - free) * span / (1 - need)
        ylim[1 if high else 0] += d if high else -d


def draw(
    spec,
    comp,
    panels,
    lines,
    colors,
    stats,
    topo,
    v,
    info,
    ms,
    t,
    lo,
    hi,
    negative_up,
    sphere,
    leg_size,
    corner,
    gap_mm,
):
    """Render one component figure with colour limit v. Returns the figure, the largest |value| of the interpolated
    maps, line/map counts, the size and where the legend went ('between panels', 'widened gap', 'inside panel' or
    None when it collided between the panels)."""
    n = len(panels)
    maps = spec.get("kind", "combo") == "combo"
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    is_box = effective_axes(spec) == "box"
    win_style = (
        ERP_WINDOW
        if is_legacy
        else dict(color=active_style.window_color, alpha=active_style.window_alpha, lw=0, zorder=0)
    )
    lw_line = 0.9 if is_legacy else ERP_LINEWIDTH
    rc_ov = style_rc_overrides(active_style) if (active_style is not None and active_style.tone != "cool") else {}
    panel_case = None if active_style is None else active_style.panel_label_case
    with plt.rc_context(rc_ov):
        fig, gs = canvas(spec, n, len(lines), gap_mm, maps)
        if "ylim_uv" in spec:
            ylim = [float(spec["ylim_uv"][0]), float(spec["ylim_uv"][1])]
            lo_d = min(float((m - (0.0 if e is None else e)).min()) for m, e in stats.values())
            hi_d = max(float((m + (0.0 if e is None else e)).max()) for m, e in stats.values())
            _check_ylim_clip(ylim, lo_d, hi_d, label=comp.get("name", ", ".join(comp["channels"])))
        else:
            ylim = data_ylim(stats, gs[0, 0].get_position(fig).height * fig.get_figheight() * 72, negative_up)
        levels = np.linspace(-v, v, TOPO["contours"] + 1)  # one set of contour levels for every map
        styles = line_styles(spec, len(lines), accessible=False if is_legacy else active_style.redundant)
        n_lines = n_maps = 0
        peak = 0.0
        axes = []
        for r_i, (p, plabel) in enumerate(panels):
            ax = fig.add_subplot(gs[r_i, 0])
            letter(ax, 2 * r_i if maps else r_i, legacy=is_legacy, case=panel_case)
            axes.append((ax, p))
            for b in comp["bands"]:
                ax.axvspan(b["tmin_ms"], b["tmax_ms"], **win_style)  # translucent window band in v4
                ax.text(
                    (b["tmin_ms"] + b["tmax_ms"]) / 2,
                    1.0,
                    b["name"],
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=6.0 if not is_legacy else 6.5,
                    fontweight="bold",
                )
            for (l, lab), col, ls in zip(lines, colors, styles):
                m, e = stats[p, l]
                draw_waveform_trace(
                    ax,
                    ms[t],
                    m,
                    band=None if e is None else (m - e, m + e),
                    line_kw=dict(color=col, ls=ls, lw=lw_line, label=lab),
                    fill_kw=dict(color=col, **ERP_BAND),
                )
                n_lines += 1
            if is_legacy:
                ax.set_title(", ".join(comp["channels"]), pad=11, fontsize=7)  # rule L5: electrodes above the panel
                below_pt = (
                    20.0 if is_box else min(0.06 * gs[r_i, 0].get_position(fig).height * fig.get_figheight() * 72, 7.1)
                )
                ax.annotate(
                    plabel,
                    (0.5, 0),
                    xycoords="axes fraction",
                    xytext=(0, -below_pt),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=7.5,
                    fontweight="bold",
                )
            else:
                title_txt = f"{plabel} · {', '.join(comp['channels'])}" if plabel else ", ".join(comp["channels"])
                panel_title = ax.set_title(title_txt, loc="left", pad=10, fontsize=7)
                if ax is axes[0][0]:
                    first_title = panel_title
            ax.set_xlim(lo, hi)
            if corner in ("high", "low"):  # single panel: inside, upper/lower right; grow the y-range on that side
                high = corner == "high"
                if "ylim_uv" not in spec:
                    grow_for_legend(ylim, stats, p, lines, ms[t], lo, hi, comp, leg_size, corner)
                ax.legend(loc=("upper" if high != negative_up else "lower") + " right", **LEGEND_KW)
            if not maps:
                continue
            # rule L4: topomaps to the right, one per line, near-square grid, black labels
            nrow_t, ncol_t = topo_grid(len(lines))
            W, H = canvas_size(spec)
            cell = gs[r_i, 2].get_position(fig)
            cell_w, cell_h = cell.width * W, cell.height * H
            head = min(cell_w / (ncol_t + 0.02 * (ncol_t - 1)), (cell_h - (nrow_t - 1) * MAP_GAP_MM) / nrow_t)
            block = nrow_t * head + (nrow_t - 1) * MAP_GAP_MM
            pad = (cell_h - block) / 2
            area = (
                gs[r_i, 2].subgridspec(3, 1, height_ratios=[pad, block, pad], hspace=0)[1] if pad > 0.5 else gs[r_i, 2]
            )
            sub = area.subgridspec(nrow_t, ncol_t, wspace=0.02, hspace=MAP_GAP_MM / head if nrow_t > 1 else 0)
            for j, (l, lab) in enumerate(lines):
                tax = fig.add_subplot(sub[j // ncol_t, j % ncol_t])
                if j == 0 and is_legacy:
                    letter(tax, 2 * r_i + 1, x=0.0, y=0.95, legacy=True)
                topo_sensor_kw = topomap_sensor_kwargs(spec, info)
                im, _ = draw_topomap(
                    topo[p, l],
                    info,
                    axes=tax,
                    show=False,
                    cmap=spec.get("cmap", ERP_CMAP),
                    vlim=(-v, v),
                    contours=levels,
                    extrapolate=TOPO["extrapolate"],
                    image_interp=TOPO["image_interp"],
                    sphere=sphere,
                    legacy=is_legacy,
                    **topo_sensor_kw,
                )
                a = im.get_array()
                if np.ma.count(a):
                    peak = max(peak, float(np.ma.abs(a).max()))
                tax.text(0.5, -0.04, lab, transform=tax.transAxes, ha="center", va="top", fontsize=6)
                n_maps += 1
            pos = area.get_position(fig)
            if not is_legacy:
                # Align right panel letter (b, d, f) top-flush with matching left waveform letter (a, c, e)
                ax_pos = ax.get_position()
                fig.text(
                    pos.x0,
                    ax_pos.y1,
                    format_panel_label(2 * r_i + 1, case=panel_case),
                    transform=mtransforms.offset_copy(fig.transFigure, fig=fig, x=-2, y=15, units="points"),
                    fontsize=8,
                    fontweight="bold",
                    va="bottom",
                    ha="right",
                )
            fig.text(
                (pos.x0 + pos.x1) / 2,
                pos.y1,
                f"{comp['name']}  {comp['tmin_ms']:g}–{comp['tmax_ms']:g} ms",
                ha="center",
                va="bottom",
                fontsize=6.5,
                transform=mtransforms.offset_copy(
                    fig.transFigure, fig=fig, y=4 if not is_legacy else 10, units="points"
                ),
            )
        for r_i, (ax, p) in enumerate(axes):  # ticks last: a single-panel legend may have grown the shared y-range
            if is_box:
                box_axes(
                    ax,
                    fig,
                    lo,
                    hi,
                    ylim,
                    negative_up,
                    show_xlabel=(True if is_legacy else r_i == len(axes) - 1),
                    style=active_style,
                )
            else:
                env = [(m, np.zeros_like(m) if e is None else e) for (pp, _), (m, e) in stats.items() if pp == p]
                cross_axes(
                    ax,
                    fig,
                    lo,
                    hi,
                    ylim,
                    negative_up,
                    ms[t],
                    np.min([m - e for m, e in env], axis=0),
                    np.max([m + e for m, e in env], axis=0),
                )
        placed = "inside panel"
        if corner == "between":
            h, lab = axes[0][0].get_legend_handles_labels()
            if not is_legacy:
                first = axes[0][0]
                legend = first.legend(
                    h,
                    lab,
                    loc="lower right",
                    bbox_to_anchor=(1.0, 1.06),
                    ncol=min(len(lab), 3),
                    columnspacing=1.0,
                    frameon=False,
                    handlelength=1.2,
                    labelspacing=0.25,
                    fontsize=6,
                )
                fig.canvas.draw()
                R = fig.canvas.get_renderer()
                box = legend.get_window_extent(R)
                title_box = first_title.get_window_extent(R)
                if box.y1 > fig.bbox.y1:
                    # A fractional offset grows with panel height. Keep dense
                    # legends in the top margin, independent of waveform height.
                    anchor = mtransforms.offset_copy(first.transAxes, fig=fig, y=2, units="points")
                    legend.set_bbox_to_anchor((1, 1), transform=anchor)
                    box = legend.get_window_extent(R)
                if box.overlaps(title_box.padded(2 * fig.dpi / 72)):
                    # Separate rows when the title consumes the legend's space.
                    anchor = mtransforms.offset_copy(first.transAxes, fig=fig, y=19, units="points")
                    legend.set_bbox_to_anchor((1, 1), transform=anchor)
                    box = legend.get_window_extent(R)
                if box.overlaps(title_box) or box.x0 < 0 or box.y1 > fig.bbox.height or title_box.x1 > fig.bbox.width:
                    die("Panel title and legend do not fit; shorten labels or increase width_mm")
                placed = "above panel"
            else:
                g = len(axes) // 2 - 1
                above, below = axes[g][0].get_position(), axes[g + 1][0].get_position()
                y = (above.y0 + below.y1) / 2
                widened = gap_mm > GAP_MM
                gx = gs[g, 1].get_position(fig)
                loc, anchor = ("center", ((gx.x0 + gx.x1) / 2, y)) if widened else ("center right", (above.x1, y))
                fig.canvas.draw()
                boxes = obstacles_of(fig)
                for ncol in [1] if widened else range(1, len(lab) + 1):  # fewest columns whose height fits the gap
                    leg = fig.legend(
                        h,
                        lab,
                        loc=loc,
                        bbox_to_anchor=anchor,
                        ncol=ncol,
                        columnspacing=1.0,
                        borderaxespad=0,
                        handlelength=1.2,
                        labelspacing=0.3,
                    )
                    fig.canvas.draw()
                    bb = leg.get_window_extent(fig.canvas.get_renderer())
                    if widened or bb.height <= 0.8 * (above.y0 - below.y1) * fig.bbox.height:
                        break
                    leg.remove()
                pad = 2 * fig.dpi / 72
                clash = any(
                    bb.x0 - pad < o.x1 and o.x0 < bb.x1 + pad and bb.y0 - pad < o.y1 and o.y0 < bb.y1 + pad
                    for o in boxes
                )
                placed = None if clash else ("widened gap" if widened else "between panels")
        if not maps:
            return fig, peak, n_lines, n_maps, list(canvas_size(spec)), placed
        cax = fig.add_subplot(gs[:, 4])
        cp = cax.get_position()
        cax.set_position([cp.x0, 0.5 - 0.15, cp.width, 0.3])
        cb = fig.colorbar(im, cax=cax, ticks=[-v, 0, v])
        cb.ax.set_yticklabels([f"{-v:.1f}".replace("-", "−"), "0", f"{v:.1f}"])
        cb.set_label("µV", fontsize=6, labelpad=1)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=6, width=0.4, length=2)
        return fig, peak, n_lines, n_maps, list(canvas_size(spec)), placed


def topo_block(m, n, W, H, *, cell_aspect=1.0, avail_w=None, avail_h=None):
    """kind "topo": rows × columns of maps in each of n stacked panels, adapted to the line count and the fixed canvas
    (rule T6). Map size of each shape follows the GridSpec geometry in draw_topo; take the largest maps, but among
    shapes within 10 % of that size the one with more rows, so the canvas is filled rather than left half empty."""
    block = ((H - 18) if avail_h is None else avail_h) / (n + 0.25 * (n - 1))  # hspace 0.25 between panels
    width_budget = (W - 44) if avail_w is None else avail_w
    size = {}
    for r in range(1, m + 1):
        c = -(-m // r)
        if -(-m // c) == r:  # no empty row
            size[r] = min(block / (r + 0.3 * (r - 1)), (width_budget / cell_aspect) / (c + 0.05 * (c - 1)))
    r = max(k for k, v in size.items() if v >= 0.9 * max(size.values()))
    return r, -(-m // r)


def draw_topo(spec, comp, panels, lines, topo, v, info, sphere):
    """kind "topo": topomaps only, one per (panel, line), over the component window. Each panel is a row block of
    maps whose rows × columns topo_block() adapts to the line and panel count on the fixed canvas (rule T6)."""
    n, m = len(panels), len(lines)
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    rc_ov = style_rc_overrides(active_style) if (active_style is not None and active_style.tone != "cool") else {}
    panel_case = "lower" if is_legacy else active_style.panel_label_case
    label_mm, top_mm = 10.0, 12.0
    W, H = canvas_size(spec)  # rule T6: fixed canvas; the maps shrink or grow to fit it
    nrow_t, ncol_t = topo_block(m, n, W, H)
    with plt.rc_context(rc_ov):
        fig = plt.figure(figsize=(W * MM, H * MM))
        gs = GridSpec(
            n,
            4,
            figure=fig,
            width_ratios=[label_mm, W - 26 - label_mm - CBAR_PAD_MM - CBAR_MM, CBAR_PAD_MM, CBAR_MM],
            hspace=0.25,
            wspace=0,
            left=12 / W,
            right=1 - 14 / W,
            top=1 - top_mm / H,
            bottom=6 / H,
        )
        levels = np.linspace(-v, v, TOPO["contours"] + 1)
        peak, n_maps = 0.0, 0
        for r_i, (p, plabel) in enumerate(panels):
            sub = gs[r_i, 1].subgridspec(
                nrow_t, ncol_t, wspace=0.05, hspace=map_hspace(gs[r_i, 1].get_position(fig).height * H, nrow_t, 0.3)
            )
            for j, (l, lab) in enumerate(lines):
                tax = fig.add_subplot(sub[j // ncol_t, j % ncol_t])
                if j == 0:
                    letter(tax, r_i, x=0.0, y=0.95, legacy=is_legacy, case=panel_case)
                topo_sensor_kw = topomap_sensor_kwargs(spec, info)
                im, _ = draw_topomap(
                    topo[p, l],
                    info,
                    axes=tax,
                    show=False,
                    cmap=spec.get("cmap", ERP_CMAP),
                    vlim=(-v, v),
                    contours=levels,
                    extrapolate=TOPO["extrapolate"],
                    image_interp=TOPO["image_interp"],
                    sphere=sphere,
                    **topo_sensor_kw,
                )  # rule L11: default sensors=False; MNE takes the
                # contour width (0.15 pt) from this parameter even without a mask
                a = im.get_array()
                if np.ma.count(a):
                    peak = max(peak, float(np.ma.abs(a).max()))
                tax.text(0.5, -0.04, lab, transform=tax.transAxes, ha="center", va="top", fontsize=6)
                n_maps += 1
            lab_ax = fig.add_subplot(gs[r_i, 0])
            lab_ax.axis("off")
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
            )  # facet name at the left of its row
            if r_i == 0:  # one component per figure: window title once, above the first block
                pos = gs[0, 1].get_position(fig)
                fig.text(
                    (pos.x0 + pos.x1) / 2,
                    pos.y1 + 0.005,
                    f"{comp['name']}  {comp['tmin_ms']:g}–{comp['tmax_ms']:g} ms",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
        cax = fig.add_subplot(gs[:, 3])
        cp = cax.get_position()
        h = min(0.6, cp.height)
        cax.set_position([cp.x0, 0.5 - h / 2 * (1 - 0) - 0.02, cp.width, h])
        cb = fig.colorbar(im, cax=cax, ticks=[-v, 0, v])
        cb.ax.set_yticklabels([f"{-v:.1f}".replace("-", "−"), "0", f"{v:.1f}"])
        cb.set_label("µV", fontsize=6, labelpad=1)
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(labelsize=6, width=0.4, length=2)
        return fig, peak, n_maps, [W, H]


def open_items(spec):
    """Spec fields still marked as unconfirmed (rule QA 4)."""
    flat = json.dumps(spec, ensure_ascii=False)
    return (
        sorted({k for k, x in spec.items() if re.search(r"to be confirmed|not recorded", json.dumps(x), re.I)})
        if re.search(r"to be confirmed|not recorded", flat, re.I)
        else []
    )


def paired_differences(spec, data, meta):
    """Append condition contrasts per subject before means, SEM or topographies are computed."""
    differences = spec.get("differences", [])
    if not differences:
        return spec, data, meta
    conditions = list(spec["conditions"])
    expanded = dict(spec, conditions=dict(spec["conditions"]))
    derived = {}
    for a, b in differences:
        key = f"{a}__minus__{b}"
        if key in expanded["conditions"]:
            die(f"difference condition key collides: {key}")
        expanded["conditions"][key] = f"{spec['conditions'][a]} − {spec['conditions'][b]}"
        derived[key] = [a, b]
    output = {}
    for group, array in data.items():
        x = np.asarray(array)
        if (
            x.ndim != 4
            or x.shape[1] != len(conditions)
            or x.shape[0] != len(meta["ids"][group])
            or len(set(meta["ids"][group])) != len(meta["ids"][group])
        ):
            die(f"{group}: differences require the same identified subjects in every condition")
        pieces = [x] + [(x[:, conditions.index(a)] - x[:, conditions.index(b)])[:, None] for a, b in differences]
        output[group] = np.concatenate(pieces, axis=1)
    return expanded, output, dict(meta, derived_conditions=derived)


def plot(spec):
    """One figure per component: waveform panels stacked vertically (one per condition, or per group), each with
    one topomap per line to its right, all over the component window (= the gray band)."""
    check_spec(spec)
    unc_cfg = topo_uncertainty.validate_uncertainty_spec(spec, die)
    spec, slide = slide_setup(spec, SLIDE_MIN_PT)
    plt.rcParams.update(STYLE)
    if spec.get("style") == "legacy":
        plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    else:
        from brainplot._house import register_bundled_fonts

        register_bundled_fonts()
    data, times, info, meta = load(spec)
    spec, data, meta = paired_differences(spec, data, meta)
    conds, groups = list(spec["conditions"]), list(data)
    ms = times * 1000
    tol = 500 / info["sfreq"]  # half a sample: FIF stores times as float32
    lo, hi = spec.get("xlim_ms", [ms[0], ms[-1]])
    if lo < ms[0] - tol or hi > ms[-1] + tol or not lo < 0 < hi:
        die(f"xlim_ms {lo, hi} must lie within the data ({ms[0]:g}–{ms[-1]:g} ms) and include 0")
    t = sample_mask(ms, lo, hi)
    is_legacy = spec.get("style") == "legacy"
    active_style = resolve_style("legacy") if is_legacy else resolve_active_style(spec.get("style"))
    default_polarity = "negative_up" if is_legacy else active_style.polarity
    negative_up = spec.get("polarity", default_polarity) == "negative_up"
    preset_palette = list(active_style.colors)
    if not is_legacy and len(preset_palette) < MAX_LINES:
        for extra in ("#785600", *LANCET):
            if extra not in preset_palette:
                preset_palette.append(extra)
                if len(preset_palette) >= MAX_LINES:
                    break
    if spec.get("overlay", "groups") == "groups":  # compare groups within a panel; one panel per condition
        panels = [(c, spec["conditions"][c]) for c in conds]
        lines = [(g, g) for g in groups]
        get = lambda p, l: data[l][:, conds.index(p)]
        colors = spec.get("colors") or (LANCET if is_legacy else preset_palette)
    else:  # compare conditions within a panel; one panel per group
        panels = [(g, g) for g in groups]
        lines = [(c, spec["conditions"][c]) for c in conds]
        get = lambda p, l: data[p][:, conds.index(l)]
        colors = spec.get("colors") or colors_for(
            len(conds), spec.get("ordered", False), palette=LANCET if is_legacy else preset_palette
        )
    if len(lines) > MAX_LINES or len(colors) < len(lines):
        die(f"{len(lines)} overlaid lines; at most {MAX_LINES} and one colour each ({len(colors)} available)")
    labels = [lab for _, lab in lines]  # rule L10: names only; n goes in the caption facts
    kind, comps = spec.get("kind", "combo"), spec.get("components", [])
    inset = inset_mode(spec)  # rule L12: panels in a grid, the maps inside each panel
    rows = None
    if inset:
        keys = [k for k, _ in panels]
        rows = inset_rows(spec, keys)
        flat = sum(rows, [])
        if sorted(flat) != sorted(keys):
            die(f"grid must hold every panel once: the panels are {keys}, the grid has {flat}")
        panels = [(k, dict(panels)[k]) for k in flat]  # reading order = panel letters
    for comp in comps:  # preflight every window before drawing anything
        w = sample_mask(ms, comp["tmin_ms"], comp["tmax_ms"])
        if not w.any() or comp["tmin_ms"] < ms[0] - tol or comp["tmax_ms"] > ms[-1] + tol:
            die(f"{comp['name']}: window {comp['tmin_ms']}–{comp['tmax_ms']} ms is outside the data")
    layout = spec.get("layout", "roi")
    if kind != "erp":  # one figure per component, its window is the band
        jobs = [dict(c, bands=[c]) for c in comps]
    elif layout == "grid":
        jobs = [dict(channels=sum(spec["channels"], []), bands=comps)]
    elif layout == "topo_grid":
        if spec["channels"] == "all":
            bads = set(info["bads"])
            ch_types = info.get_channel_types()
            topo_chans = [c for c, ct in zip(info.ch_names, ch_types) if ct == "eeg" and c not in bads]
            if not topo_chans:
                die("no good EEG channels available for layout 'topo_grid'")
        else:
            topo_chans = list(spec["channels"])
        jobs = [dict(channels=topo_chans, bands=comps)]
    elif layout == "single":
        jobs = [
            dict(channels=[c], bands=comps) for c in (info.ch_names if spec["channels"] == "all" else spec["channels"])
        ]
    else:
        jobs = [dict(channels=spec["channels"], bands=comps)]
    miss = sorted({ch for j in jobs for ch in j["channels"] if ch not in info.ch_names})
    if miss:
        die(f"channels {miss} not in data")
    if kind == "erp" and layout == "grid":
        return plot_grid(
            spec, data, info, meta, panels, lines, get, colors, labels, ms, t, lo, hi, negative_up, comps, slide
        )
    if kind == "erp" and layout == "topo_grid":
        return plot_topo_grid(
            spec,
            data,
            info,
            meta,
            panels,
            lines,
            get,
            colors,
            labels,
            ms,
            t,
            lo,
            hi,
            negative_up,
            comps,
            jobs[0]["channels"],
            slide,
        )
    sphere = common_sphere(info)
    computed = []
    for comp in jobs:
        idx = [info.ch_names.index(c) for c in comp["channels"]]
        w = sample_mask(ms, comp["tmin_ms"], comp["tmax_ms"]) if kind != "erp" else t  # erp draws no maps
        stats, topo, unc_topo, subj_topo, unc_info = {}, {}, {}, {}, {}
        for p, _ in panels:
            for l, _ in lines:
                raw_pl = get(p, l)
                m, e, tp = line_stats(raw_pl, idx, t, w)
                e = e if spec.get("error", "none") == "sem" else None  # rule S2: no band unless asked
                stats[p, l], topo[p, l] = (m, e), tp
                if unc_cfg is not None:
                    subj_mat = np.asarray(raw_pl[:, :, w].mean(axis=2), dtype=float)
                    if unc_cfg["encoding"] == "hops":
                        if len(subj_mat) < 2 or not np.isfinite(subj_mat).all():
                            die(f"{p}/{l}: HOPs requires at least two finite subject maps")
                        subj_topo[p, l] = subj_mat
                        unc_info[f"{p}::{l}"] = {"n_subj": len(subj_mat), "quantity": "resampled_mean"}
                        continue
                    try:
                        m_tp, u_tp, u_meta = topo_uncertainty.compute_uncertainty_vector(subj_mat, unc_cfg)
                    except ValueError as exc:
                        die(f"{p}/{l}: {exc}")
                    subj_topo[p, l] = subj_mat
                    topo[p, l] = m_tp
                    unc_topo[p, l] = u_tp
                    unc_info[f"{p}::{l}"] = u_meta
        computed.append((comp, w, stats, topo, unc_topo, subj_topo, unc_info))
    leg_size = corner = None  # kind "topo" has no waveforms, so no legend to place; inset: one legend under the grid
    if kind != "topo" and not inset:
        leg_size = legend_size(spec, len(panels), labels, colors)
        above = spec.get("style") != "legacy"
        corner = (
            "between"
            if above or len(panels) >= 2
            else single_panel_corner(
                [[st[panels[0][0], l] for l, _ in lines] for _, _, st, *_ in computed],
                [
                    [float(spec["ylim_uv"][0]), float(spec["ylim_uv"][1])] if "ylim_uv" in spec else data_ylim(st)
                    for _, _, st, *_ in computed
                ],
                [[(b["tmin_ms"], b["tmax_ms"]) for b in c["bands"]] for c, *_ in computed],
                ms[t],
                lo,
                hi,
                leg_size,
            )
        )
    outs, batch = [], None
    subset = subset_part(spec, meta)  # rule O3: a subset of groups/conditions or a trial query is part of the name
    if kind == "erp" and spec["channels"] == "all":  # rule O3: one file per channel, one versioned folder
        batch = versioned(out_root(spec) / "ERP", f"ERP-all-channels_{comparison(spec)}{subset}")
        batch.mkdir()  # archived as a whole after its last file
    explicit_vlim = _resolve_vlim_uv(spec)
    for comp, w, stats, topo, unc_topo, subj_topo, unc_info in computed:
        v = v_sensor = max(max(np.abs(a).max() for a in topo.values()), 1e-6)
        if kind != "erp" and unc_cfg is None:
            v_interp = shared_vmax(list(topo.values()), info, sphere, TOPO["image_interp"])
            if explicit_vlim is not None:
                if v_interp > explicit_vlim + 1e-9:
                    die(
                        f"{comp.get('name', ', '.join(comp['channels']))}: vlim_uv ±{explicit_vlim:g} µV clips "
                        f"interpolated topography peak {v_interp:.2f} µV; widen vlim_uv or omit it"
                    )
                v = explicit_vlim
            else:
                v = max(v_sensor, v_interp)
        gap_mm = GAP_MM
        geo = shared = None
        inset_cache = {} if inset else None
        chans = "-".join(map(safe, comp["channels"]))
        if kind == "erp":  # rule O3
            stem = f"{'ERP-ROI' if layout == 'roi' else 'ERP'}_{chans}{band_part(comps)}_{comparison(spec)}{subset}"
            out = batch / f"{stem}{batch.name[-4:]}" if batch else versioned(out_root(spec) / "ERP", stem)
        else:
            win = f"{comp['tmin_ms']:g}-{comp['tmax_ms']:g}ms"
            stem = {
                "combo": f"ERP-topo{'-inset' if inset else ''}_{comp['name']}_{chans}_{win}",
                "topo": f"topo_{comp['name']}_{win}",
            }[kind] + f"_{comparison(spec)}{subset}"
            out = versioned(out_root(spec) / KIND_DIR[kind], stem)
        unc_extra = None
        if inset:  # rule L12: the panels of a figure are meant to be compared: one y-range, one map size
            geo, shared = inset_fit(
                spec,
                comp,
                rows,
                [k for k, _ in panels],
                labels,
                lines,
                stats,
                ms[t],
                lo,
                hi,
                negative_up,
                cache=inset_cache,
            )
        for _ in range(3 if kind != "topo" else 0):  # at most: widen colour limit, widen gap, final check
            if inset:
                fig, peak, n_lines, n_maps, size, audit = draw_inset(
                    spec,
                    comp,
                    rows,
                    dict(panels),
                    lines,
                    colors,
                    stats,
                    topo,
                    v,
                    info,
                    ms,
                    t,
                    lo,
                    hi,
                    negative_up,
                    sphere,
                    shared,
                    geo,
                    cache=inset_cache,
                )
                placed = "below the grid"
            else:
                fig, peak, n_lines, n_maps, size, placed = draw(
                    spec,
                    comp,
                    panels,
                    lines,
                    colors,
                    stats,
                    topo,
                    v,
                    info,
                    ms,
                    t,
                    lo,
                    hi,
                    negative_up,
                    sphere,
                    leg_size,
                    corner,
                    gap_mm,
                )
            changed = False
            if peak > v + 1e-9:  # interpolation overshoots the sensor range: the colour limit must cover the maps
                if explicit_vlim is not None:
                    plt.close(fig)
                    die(
                        f"{comp.get('name', ', '.join(comp['channels']))}: vlim_uv ±{explicit_vlim:g} µV clips "
                        f"interpolated topography peak {peak:.2f} µV; widen vlim_uv or omit it"
                    )
                v, changed = peak, True
            if placed is None and gap_mm == GAP_MM:  # rule L7: widen the waveform-map gap for the legend
                gap_mm, changed = (
                    leg_size[3] + (10 if effective_axes(spec) == "box" else 6),
                    True,
                )  # box: "1000" pokes into the gap
            if not changed:
                break
            plt.close(fig)
        if kind == "topo" and unc_cfg is not None:
            fig, unc_extra = topo_uncertainty.draw_topo_uncertainty(
                spec,
                comp,
                panels,
                lines,
                topo,
                unc_topo,
                subj_topo,
                unc_cfg,
                info,
                sphere,
                topo_block,
                map_hspace,
                canvas_size,
                out_path=out,
                slide=slide,
            )
            n_maps = unc_extra.pop("n_maps")
            size = unc_extra.pop("size_mm")
            v = unc_extra["colour_limit_uV"]
            v_sensor = unc_extra["sensor_max_uV"]
            peak = unc_extra["interpolated_max_uV"]
            n_lines, placed = 0, "no legend (maps only)"
        elif kind == "topo":
            fig, peak, n_maps, size = draw_topo(spec, comp, panels, lines, topo, v, info, sphere)
            if peak > v + 1e-9:
                plt.close(fig)
                if explicit_vlim is not None:
                    die(
                        f"{comp.get('name', ', '.join(comp['channels']))}: vlim_uv ±{explicit_vlim:g} µV clips "
                        f"interpolated topography peak {peak:.2f} µV; widen vlim_uv or omit it"
                    )
                v = peak
                fig, peak, n_maps, size = draw_topo(spec, comp, panels, lines, topo, v, info, sphere)
            n_lines, placed = 0, "no legend (maps only)"
        if peak > v + 1e-9 or placed is None:
            die(
                f"{comp.get('name', ', '.join(comp['channels']))}: the figure did not pass its own checks (colour limit {v:.2f} vs maps {peak:.2f}; "
                f"legend {placed}); try a taller height_mm"
            )
        want = len(panels) * len(lines)
        expected_maps = (
            0
            if kind == "erp"
            else (
                want * {"adjacent": 2, "bounds": 3, "hops": unc_cfg.get("n_thumb", 1)}.get(unc_cfg["encoding"], 1)
                if (kind == "topo" and unc_cfg is not None)
                else want
            )
        )
        if (n_lines, n_maps) != (0 if kind == "topo" else want, expected_maps):
            die(f"drew {n_lines} lines / {n_maps} maps for kind {kind!r}, expected {want} of each drawn element")
        notes = []
        issues = report_layout(fig, out.name, notes)  # rule QA 1, in code
        save_figure(fig, out, slide, formats=spec.get("formats"), style=spec.get("style"))  # rule T5
        plt.close(fig)
        caption(
            spec,
            comp,
            meta,
            groups,
            conds,
            out,
            ms,
            v,
            sphere,
            kind,
            unc_cfg=unc_cfg,
            unc_extra=unc_extra,
            unc_info=unc_info,
        )
        extra_run = {}
        if inset:
            extra_run.update(
                grid=rows,
                inset_map_side_mm=shared["side"],
                inset_ylim_uV=[float(y) for y in shared["ylim"]],
                inset_layout=dict(
                    maps_rows_columns=shared["layout"],
                    colour_bar="figure right",
                    spacing_tier=shared["tier"],
                    gaps_and_margin_mm=INSET_SPACING[shared["tier"]],
                ),
                inset_audit=audit,
            )
        if unc_cfg is not None:
            extra_run["uncertainty"] = dict(unc_cfg, cells=unc_info, **unc_extra)
            if "colour_distinctness_2d" in unc_extra:
                extra_run["colour_distinctness_2d"] = unc_extra["colour_distinctness_2d"]
        write_run(
            spec,
            meta,
            out,
            comp,
            ms,
            size,
            n_lines,
            n_maps,
            legend=placed,
            gap_mm=float(gap_mm),
            slide=slide,
            layout_issues=issues,
            layout_notes=notes,
            colour_distinctness=colour_check(colors[: len(lines)], "line colours", line_styles(spec, len(lines)))
            if kind != "topo"
            else None,
            colour_limit_uV=float(v),
            sensor_max_uV=float(v_sensor),
            interpolated_max_uV=float(peak),
            sphere_m=sphere,
            **extra_run,
        )
        if not batch:
            archive(out)
        outs.append(out)
    if batch:
        archive(batch)
    print("wrote", *([batch] if batch else [f"{o}.png/.svg" for o in outs]), sep="\n  ")


def band_part(comps):
    """File-name part for the gray bands of an erp figure, e.g. _N400-350-500ms (rule O3)."""
    return "".join(f"_{c['name']}-{c['tmin_ms']:g}-{c['tmax_ms']:g}ms" for c in comps)


def write_run(spec, meta, out, comp, ms, size, n_lines, n_maps, **extra):
    """_run.json: everything needed to reproduce and audit the figure; `qa` is filled in by the agent."""
    bands = [
        dict(
            name=b["name"],
            window_samples_ms=[float(x) for x in ms[sample_mask(ms, b["tmin_ms"], b["tmax_ms"])][[0, -1]]],
        )
        for b in comp["bands"]
    ]
    Path(f"{out}_run.json").write_text(
        json.dumps(
            dict(
                spec=spec,
                axes_effective=effective_axes(spec) if n_lines else None,
                channels=comp["channels"],
                bands=bands,
                **extra,
                open_items=open_items(spec),
                inputs=meta["inputs"],
                ids=meta["ids"],
                contract=meta["contract"],
                code_md5=hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
                rules="docs/rules.md v1",
                versions=dict(mne=mne.__version__, matplotlib=matplotlib.__version__, numpy=np.__version__),
                size_mm=size,
                lines=n_lines,
                maps=n_maps,
                qa="PENDING: the agent records the visual QA result here after checking the PNG",
            ),
            indent=1,
            ensure_ascii=False,
            allow_nan=False,
        ),
        encoding="utf8",
    )  # strict JSON: no NaN/Infinity

    if meta.get("provenance_inputs"):
        provenance.seal(out, meta["provenance_inputs"])


def plot_grid(
    spec, data, info, meta, panels, lines, get, colors, labels, ms, t, lo, hi, negative_up, comps, slide=None
):
    """kind "erp", layout "grid": one figure per facet level (group or condition), a panel per channel at its grid
    cell, the lines overlaid (rule K1)."""
    rows = spec["channels"]
    grid = [[info.ch_names.index(c) for c in r] for r in rows]
    styles = line_styles(spec, len(lines))
    what = "conditions" if spec.get("overlay", "groups") == "conditions" else "groups"
    chans = "-".join(safe(c) for r in rows for c in r)  # rule O3: grids of other channels are other figures
    outs = []
    for p, plabel in panels:
        x = np.array([get(p, l).mean(0) for l, _ in lines])  # (line, ch, t): subject mean
        stem = (
            f"ERP-grid-{len(rows)}x{max(len(r) for r in rows)}_{chans}_{what}_{safe(plabel)}{band_part(comps)}"
            + subset_part(spec, meta, (what,))
        )  # rule O3: the facet level is named; a subset of the lines is too
        out = versioned(out_root(spec) / "ERP", stem)
        n, issues, notes = wave_grid(
            spec,
            "",
            grid,
            info,
            x,
            labels,
            colors,
            styles,
            ms,
            t,
            lo,
            hi,
            negative_up,
            plabel,
            out,
            bands=comps,
            dpi=600,
            slide=slide,
        )
        comp = dict(channels=sum(rows, []), bands=comps)
        caption(spec, comp, meta, list(data), list(spec["conditions"]), out, ms, 0, None, "erp", level=p)
        write_run(
            spec,
            meta,
            out,
            comp,
            ms,
            list(canvas_size(spec)),
            n,
            0,
            legend="under the grid",
            slide=slide,
            layout_issues=issues,
            layout_notes=notes,
            colour_distinctness=colour_check(colors[: len(lines)], "line colours", styles),
        )
        archive(out)
        outs.append(out)
    print("wrote", *[f"{o}.png/.svg" for o in outs], sep="\n  ")


def plot_topo_grid(
    spec,
    data,
    info,
    meta,
    panels,
    lines,
    get,
    colors,
    labels,
    ms,
    t,
    lo,
    hi,
    negative_up,
    comps,
    ch_names,
    slide=None,
):
    """kind 'erp', layout 'topo_grid': one figure per facet level, channels arranged by 2D scalp montage."""
    ch_idx = [info.ch_names.index(c) for c in ch_names]
    picked_info = mne.pick_info(info, ch_idx, copy=True)
    styles = line_styles(spec, len(lines))
    what = "conditions" if spec.get("overlay", "groups") == "conditions" else "groups"
    chan_part = "all" if spec["channels"] == "all" else f"{len(ch_names)}ch"
    use_sem = spec.get("error", "none") == "sem"
    W, H = canvas_size(spec)
    win_list = [(b["tmin_ms"], b["tmax_ms"], b["name"]) for b in comps]
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    rc_ov = style_rc_overrides(active_style) if (active_style is not None and active_style.tone != "cool") else {}
    outs = []
    for p, plabel in panels:
        means_list = []
        bands_err = []
        for l, _ in lines:
            raw_pl = np.asarray(get(p, l), dtype=float)[:, ch_idx, :][:, :, t]  # (n_subj, n_ch, n_t)
            mean_pl = raw_pl.mean(axis=0)
            means_list.append(mean_pl)
            if use_sem and len(raw_pl) >= 2:
                sem_pl = raw_pl.std(axis=0, ddof=1) / np.sqrt(len(raw_pl))
                bands_err.append((mean_pl - sem_pl, mean_pl + sem_pl))
            else:
                bands_err.append(None)
        means = np.asarray(means_list, dtype=float)
        ylim_arg = None
        if "ylim_uv" in spec:
            ylim_arg = [float(spec["ylim_uv"][0]), float(spec["ylim_uv"][1])]
            lo_val = float(means.min())
            hi_val = float(means.max())
            for b in bands_err:
                if b is not None:
                    lo_val = min(lo_val, float(b[0].min()))
                    hi_val = max(hi_val, float(b[1].max()))
            _check_ylim_clip(ylim_arg, lo_val, hi_val, label=plabel or "topo_grid")
        stem = f"ERP-topo-grid_{chan_part}_{what}_{safe(plabel)}{band_part(comps)}" + subset_part(spec, meta, (what,))
        out = versioned(out_root(spec) / "ERP", stem)
        with plt.rc_context(rc_ov):
            try:
                fig, render_meta = render_erp_topo_grid(
                    picked_info,
                    ms[t],
                    means,
                    bands_err=bands_err,
                    labels=labels,
                    colors=colors[: len(lines)],
                    linestyles=styles,
                    xlim=(lo, hi),
                    ylim=ylim_arg,
                    negative_up=negative_up,
                    windows=win_list,
                    time_unit="ms",
                    times_in_ms=True,
                    title=plabel,
                    figsize_mm=(W, H),
                    dpi=600,
                    style=spec.get("style"),
                )
            except ValueError as exc:
                die(str(exc))
            notes = list(render_meta.get("warnings", []))
            issues = report_layout(fig, out.name, notes)
            save_figure(fig, out, slide, dpi=600, formats=spec.get("formats"), style=spec.get("style"))
        plt.close(fig)
        comp = dict(channels=list(ch_names), bands=comps)
        caption(
            spec, comp, meta, list(data), list(spec["conditions"]), out, ms, 0, render_meta["sphere"], "erp", level=p
        )
        write_run(
            spec,
            meta,
            out,
            comp,
            ms,
            [W, H],
            render_meta["n_lines"],
            0,
            legend="under the scalp layout",
            slide=slide,
            layout_issues=issues,
            layout_notes=notes,
            colour_distinctness=colour_check(colors[: len(lines)], "line colours", styles),
        )
        archive(out)
        outs.append(out)
    print("wrote", *[f"{o}.png/.svg" for o in outs], sep="\n  ")


def trials(meta, g, i):
    """n and trials per subject for group g, condition index i (caption facts)."""
    per = np.array([s[i] for s in meta["nave"][g]])
    return f"n = {len(per)}, trials per subject mean {per.mean():.1f} (range {per.min()}–{per.max()})"


def caption(
    spec, comp, meta, groups, conds, out, ms, v, sphere, kind, level=None, unc_cfg=None, unc_extra=None, unc_info=None
):
    """Caption facts: what the whole figure shares, then one entry per panel under the letter drawn on it (the grid has
    no letters: its panels are listed by channel). Only elements that the figure of this kind actually draws are
    described. `level`: the facet level of an erp grid figure (one figure per level)."""
    k = meta["contract"]
    L = [f"# Caption facts for {out.name}", ""]
    if open_items(spec):
        L += [f"- OPEN (not confirmed): {', '.join(open_items(spec))}", ""]
    L += ["## Whole figure", ""]
    if spec.get("claim"):
        L.append(f"- Claim: {spec['claim']}")
    if spec.get("key_comparison"):
        L.append(f"- Key comparison: {spec['key_comparison']}")
    by_groups = spec.get("overlay", "groups") == "groups"  # panels = conditions, lines = groups; else the reverse
    gs = groups if level is None or by_groups else [level]  # a grid figure is one facet level: summarise only that
    L.append("- Groups: " + ", ".join(f"{g} (n = {len(meta['ids'][g])})" for g in gs))
    if spec.get("exclude"):
        L.append("- Excluded: " + excluded(spec))
    for i, c in enumerate(conds):
        if level is not None and by_groups and c != level:
            continue
        if c in meta.get("derived_conditions", {}):
            a, b = meta["derived_conditions"][c]
            L.append(
                f"- {spec['conditions'][c]}: {a} minus {b} within each subject before averaging; no independent trial count"
            )
            continue
        per = np.array([s[i] for g in gs for s in meta["nave"][g]])
        L.append(f"- {spec['conditions'][c]}: trials per subject mean {per.mean():.1f} (range {per.min()}–{per.max()})")
    L.append(f"- Trial selection: {spec.get('query') or 'as stored in the files (no further selection)'}")
    bf = baseline_filter_text(k, "; ")
    lead = f"Time-locked to: {spec['time_locked_to']}; {bf}" if spec.get("time_locked_to") else bf[0].upper() + bf[1:]
    L.append(
        "- "
        + lead
        + (f"; reference: {spec['reference']}" if spec.get("reference") else "")
        + " (identical in every panel, rule S1)"
    )
    if spec.get("flat_channels"):
        L.append(
            f"- Flat channels kept (spec flat_channels, e.g. the reference electrode): {', '.join(spec['flat_channels'])}"
        )
    if kind == "erp":
        how = {
            "single": "channel",
            "grid": "one panel per channel:",
            "roi": "mean of",
            "topo_grid": "2D scalp topographic layout across channels:",
        }[spec.get("layout", "roi")]
        L.append(f"- Waveforms: {how} {', '.join(comp['channels'])}")
    for b in comp["bands"]:
        a = ms[sample_mask(ms, b["tmin_ms"], b["tmax_ms"])]
        band = {
            "combo": "; topography window" if inset_mode(spec) else "; gray band = topography window",
            "erp": "; gray band",
            "topo": "",
        }[kind]
        roi = {
            "combo": f"mean of {', '.join(comp['channels'])}; ",
            "topo": f"ROI {', '.join(comp['channels'])}; ",
            "erp": "",
        }[kind]
        L.append(
            f"- {b['name']}: {roi}window {b['tmin_ms']:g}–{b['tmax_ms']:g} ms "
            f"(samples {a[0]:g}–{a[-1]:g} ms){band}"
            + (f"; source: {b['window_source']}" if b.get("window_source") else "")
        )
    if kind != "topo" and spec.get("error", "none") == "sem":
        L.append(
            "- Lines: mean across subjects; shading: ± SEM across subjects at each time point (descriptive, not a test)"
            + ("; groups with n < 2 have no shading" if any(len(meta["ids"][g]) < 2 for g in groups) else "")
        )
    elif kind != "topo":
        L.append("- Lines: mean across subjects (no error band)")
    if kind != "erp":
        per = "one per waveform line (same subjects and condition)" if kind == "combo" else "one per group × condition"
        if inset_mode(spec):
            per += ", drawn inside each waveform panel where the lines leave room"
        if kind == "topo" and unc_cfg is not None:
            enc = unc_cfg["encoding"]
            metric_desc = {
                "sem": "between-subject standard error of the mean (SEM)",
                "ci95": "between-subject 95% confidence interval half-width (t_0.975,df=n-1 * SEM)",
                "sd": "between-subject standard deviation (SD, ddof=1)",
            }.get(unc_cfg.get("metric"))
            marks_note = (
                "electrode rings scaled by uncertainty (explicit exception to rule L11)"
                if enc == "marker_size"
                else "no electrode marks"
            )
            L.append(
                f"- Topographies: {per}, subject-level window matrices (n_subj × n_ch); {marks_note}; shared "
                f"symmetric voltage scale ±{v:.1f} µV and {TOPO['contours']} shared contour intervals; interpolation "
                f"{TOPO['image_interp']}, extrapolation {TOPO['extrapolate']}, head sphere "
                f"{[round(s, 4) for s in sphere]} m, MNE {mne.__version__}"
            )
            if enc == "hops":
                L.append("- Subject-resampled mean maps; encoding=hops")
            else:
                L.append(f"- Uncertainty statistic: {metric_desc} (metric={unc_cfg['metric']}); encoding={enc}")
            if unc_extra and "uncertainty_range_uV" in unc_extra:
                u0, u1 = unc_extra["uncertainty_range_uV"]
                L.append(f"- Uncertainty range: {u0:.3f}–{u1:.3f} µV (non-negative scalp interpolation guard active)")
            if enc in ("bivariate_corners", "bivariate_range") and unc_extra and "bivariate_2d" in unc_extra:
                b2 = unc_extra["bivariate_2d"]
                L.append(
                    f"- Bivariate 2D palette: {b2['palette']} in perceptual OKLab ({b2['bins']}×{b2['bins']} bins); "
                    f"voltage [{b2['voltage_range_uV'][0]:.2f}, {b2['voltage_range_uV'][1]:.2f}] µV, "
                    f"uncertainty [{b2['uncertainty_range_uV'][0]:.3f}, {b2['uncertainty_range_uV'][1]:.3f}] µV; "
                    f"empirical support masking hatched {b2['n_empty_bins']}/{b2['n_total_bins']} empty bins; "
                    f"2D CVD audit recorded in _run.json"
                )
            elif enc == "marker_size" and unc_extra and "marker_size_encoding" in unc_extra:
                ms_e = unc_extra["marker_size_encoding"]
                L.append(
                    f"- Marker-size rings (rule L11 exception): ring diameter {ms_e['diameter_pt_range'][0]}–"
                    f"{ms_e['diameter_pt_range'][1]} pt (requested cap {ms_e['requested_max_pt']} pt, "
                    f"anti-occlusion geometric cap {ms_e['anti_occlusion_geom_cap_pt']} pt)"
                )
            elif enc == "bounds" and unc_extra and "bounds_labels" in unc_extra:
                L.append(
                    f"- Uncertainty bounds triplet: {', '.join(unc_extra['bounds_labels'])}; "
                    f"sensor-level arithmetic before interpolation; shared_vmax ±{unc_extra['shared_vmax_uV']:.2f} µV"
                )
            elif enc == "hops" and unc_extra and "hops" in unc_extra:
                hp = unc_extra["hops"]
                L.append(
                    f"- Hypothetical Outcome Plots (HOPs): spatially-correlated whole-map nonparametric bootstrap "
                    f"across subjects (n_boot={hp['n_boot']}, seed={hp['seed']}, fps={hp['fps']}, "
                    f"n_thumb={hp['n_thumb']}, no independent electrode noise); shared_vmax ±{unc_extra['shared_vmax_uV']:.2f} µV; "
                    f"outputs: static PNG/SVG thumbnail + animated {', '.join(Path(p).suffix for p in hp['animations'])}"
                )
        else:
            L.append(
                f"- Topographies: {per}, mean over the window; no electrode marks; shared "
                f"symmetric colour scale ±{v:.1f} µV and {TOPO['contours']} shared contour intervals; interpolation "
                f"{TOPO['image_interp']}, extrapolation {TOPO['extrapolate']}, head sphere "
                f"{[round(s, 4) for s in sphere]} m, MNE {mne.__version__}"
            )
    if kind != "topo":
        default_polarity = "negative_up" if spec.get("style") == "legacy" else ERP_POLARITY
        L.append(f"- Waveform axes: {effective_axes(spec)}")
        L.append(
            f"- Display: {spec.get('xlim_ms', 'full epoch')} ms; polarity {spec.get('polarity', default_polarity).replace('_', ' ')}"
        )
    if spec.get("stats_note"):
        L.append(f"- Statistics (from the author): {spec['stats_note']}")
    L += ["", "## Panels", ""]
    panels = [(c, spec["conditions"][c]) for c in conds] if by_groups else [(g, g) for g in groups]
    if level is not None:
        panels = [p for p in panels if p[0] == level]
    if inset_mode(spec) and spec.get("grid"):  # letters follow the grid's reading order (rule L12)
        order = sum(spec["grid"], [])
        panels = sorted(panels, key=lambda p: order.index(p[0]))

    def count_text(group, condition):
        if condition in meta.get("derived_conditions", {}):
            a, b = meta["derived_conditions"][condition]
            return f"paired subjects; {a}: {trials(meta, group, conds.index(a))}; {b}: {trials(meta, group, conds.index(b))}"
        return trials(meta, group, conds.index(condition))

    def cells(p):  # the panel's lines as (group, condition, label), each with its n and trials
        pairs = [(g, p, g) for g in groups] if by_groups else [(p, c, spec["conditions"][c]) for c in conds]
        return "; ".join(f"{lab} ({count_text(g, c)})" for g, c, lab in pairs)

    bands = "; ".join(
        f"{b['name']} {b['tmin_ms']:g}–{b['tmax_ms']:g} ms" for b in comp["bands"]
    )  # source: Whole figure
    where = (
        {
            "single": f"channel {', '.join(comp['channels'])}",
            "roi": f"mean of {', '.join(comp['channels'])}",
            "grid": "",
            "topo_grid": "",
        }.get(spec.get("layout", "roi"))
        if kind == "erp"
        else f"mean of {', '.join(comp['channels'])}"
    )
    for r, (p, plabel) in enumerate(panels):
        if kind == "erp" and spec.get("layout") == "grid":
            rows = " / ".join(", ".join(row) for row in spec["channels"])
            L.append(
                f"- (no letters) {plabel}: one panel per channel ({rows}); lines: {cells(p)}"
                + (f"; gray bands: {bands}" if bands else "")
            )
            continue
        if kind == "erp" and spec.get("layout") == "topo_grid":
            L.append(
                f"- (no letters) {plabel}: 2D scalp topographic layout ({len(comp['channels'])} channels: "
                f"{', '.join(comp['channels'])}); lines: {cells(p)}" + (f"; gray bands: {bands}" if bands else "")
            )
            continue
        wave = f"{plabel} — waveforms, {where}; lines: {cells(p)}" + (f"; gray band: {bands}" if bands else "")
        maps = f"{plabel} — topographies, {bands}; one map per line"
        is_legacy = spec.get("style") == "legacy"
        active_style = None if is_legacy else resolve_active_style(spec.get("style"))
        plbl = (
            (lambda idx: "abcdefghijklmnopqrstuvwxyz"[idx % 26])
            if is_legacy
            else (lambda idx: format_panel_label(idx, case=active_style.panel_label_case))
        )
        if kind == "combo" and inset_mode(spec):  # maps sit inside the waveform panel: one letter for both
            L.append(f"- ({plbl(r)}) {wave}; inside the panel: {maps}")
        elif kind == "combo":
            L += [f"- ({plbl(2 * r)}) {wave}", f"- ({plbl(2 * r + 1)}) {maps}"]
        elif kind == "erp":
            L.append(f"- ({plbl(r)}) {wave}")
        else:
            L.append(f"- ({plbl(r)}) {maps}: {cells(p)}")
    Path(f"{out}_caption.md").write_text("\n".join(L) + "\n", encoding="utf8")


# ---------- explore: overview figures before windows are known (not paper figures) ----------
EXPLORE_REQUIRED = {"data", "conditions"}
EXPLORE_OPTIONAL = {
    "width_mm",
    "height_mm",
    "group_by",
    "groups",
    "exclude",
    "query",
    "colors",
    "linestyles",
    "ordered",
    "xlim_ms",
    "polarity",
    "channels",
    "components",
    "differences",
    "topo_scale",
    "cmap",
    "flat_channels",
    "axes",
    "topo_height_mm",
    "topo_wspace",
    "topo_hspace",
    "topo_left_mm",
    "topo_top_mm",
    "topo_bottom_mm",
    "time_locked_to",
    "style",
    "formats",
    "layout",
    "error",
    "sensors",
    "show_names",
    "mask_params",
    "highlight_channels",
}
EXPLORE_CHANNELS = [["F3", "Fz", "F4"], ["C3", "Cz", "C4"], ["P3", "Pz", "P4"]]  # rows front to back, left to right


def check_explore(spec):
    keys = set(spec)
    if EXPLORE_REQUIRED - keys:
        die(f"explore spec is missing {sorted(EXPLORE_REQUIRED - keys)}")
    if keys - EXPLORE_REQUIRED - EXPLORE_OPTIONAL:
        die(f"unsupported explore keys {sorted(keys - EXPLORE_REQUIRED - EXPLORE_OPTIONAL)}")
    if (
        "style" in spec
        and spec["style"] != "legacy"
        and spec["style"] not in TOKEN_PRESETS
        and spec["style"] not in STYLE_ALIASES
    ):
        die(f"style must be 'legacy' or one of {sorted(TOKEN_PRESETS)} (got {spec['style']!r})")
    if "formats" in spec:
        try:
            export_utils.validate_formats(spec["formats"])
        except ValueError as exc:
            die(str(exc))
    validate_topomap_sensor_spec(spec)
    if spec.get("layout", "grid") not in ("grid", "topo_grid"):
        die("explore layout must be 'grid' or 'topo_grid'")
    if "channels" in spec:
        ch = spec["channels"]
        if spec.get("layout", "grid") == "topo_grid":
            if ch != "all" and not (
                isinstance(ch, list) and ch and all(text(x) for x in ch) and len(ch) == len(set(ch))
            ):
                die(
                    "explore layout 'topo_grid' expects channels to be 'all' or a non-empty list of unique channel names"
                )
        elif not (
            isinstance(ch, list)
            and ch
            and all(isinstance(r, list) and r and all(text(x) for x in r) for r in ch)
            and len(sum(ch, [])) == len(set(sum(ch, [])))
        ):
            die("explore layout 'grid' expects channels to be rows of unique channel names")
    if spec.get("error", "none") not in ("none", "sem"):
        die("explore error must be 'none' or 'sem'")
    if spec.get("topo_scale", "global") not in ("component", "global"):
        die("topo_scale must be 'component' or 'global'")
    if effective_axes(spec) not in ("cross", "box"):
        die("axes must be 'cross' or 'box'")
    for d in spec.get("differences", []):
        if len(d) != 2 or any(c not in spec["conditions"] for c in d):
            die(f"difference {d}: two condition keys from 'conditions'")
    for c in spec.get("components", []):
        if (
            not {"name", "tmin_ms", "tmax_ms"} <= set(c)
            or not all(isinstance(x, (int, float)) and np.isfinite(x) for x in (c["tmin_ms"], c["tmax_ms"]))
            or not c["tmin_ms"] < c["tmax_ms"]
        ):
            die(f"component {c}: needs name, tmin_ms < tmax_ms, both finite numbers")


def wave_grid(
    spec,
    title,
    grid,
    info,
    x,
    labels,
    colors,
    styles,
    ms,
    t,
    lo,
    hi,
    negative_up,
    facet,
    out,
    bands=(),
    dpi=300,
    slide=None,
):
    """One figure: a panel per channel at its grid cell, every line of one facet overlaid (x: line × channel × time,
    subject means); gray bands only for given windows; one shared y-range; legend in one row centred under the grid.
    With bands, each channel name sits higher (band name under it, rule L8). Stops when the panels would be shorter
    than MIN_WAVE_MM, naming a height_mm that works. Returns the number of lines drawn and the layout issues."""
    nr, nc = len(grid), max(len(r) for r in grid)
    W, H = canvas_size(spec)  # rule T6
    leg_cols = len(labels) if len(labels) <= 4 else -(-len(labels) // 2)  # one row, two rows if more than 4
    leg_mm = 4 + 4 * -(-len(labels) // leg_cols)
    box = effective_axes(spec) == "box"  # box: tick labels and titles outside, so more room around each panel
    top_mm, bottom_mm = (14.0 if bands else 10.0), 6 + leg_mm + (5.0 if box else 0.0)
    hs = 0.9 if box else 0.6
    cell = (H - top_mm - bottom_mm) / (nr + hs * (nr - 1))  # GridSpec rows with hspace hs
    if cell < MIN_WAVE_MM:
        need = int(np.ceil(MIN_WAVE_MM * (nr + hs * (nr - 1)) + top_mm + bottom_mm))
        die(
            f"{nr} rows of channel panels would be {cell:.0f} mm tall each; at least {MIN_WAVE_MM:g} mm keep ticks and "
            f"labels legible: use height_mm {need} or more at width_mm {W:g}, or fewer rows"
        )
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    rc_ov = style_rc_overrides(active_style) if (active_style is not None and active_style.tone != "cool") else {}
    with plt.rc_context(rc_ov):
        fig = plt.figure(figsize=(W * MM, H * MM))
        gs = GridSpec(
            nr,
            nc,
            figure=fig,
            hspace=hs,
            wspace=0.45 if box else 0.35,
            left=(15 if box else 10) / W,
            right=1 - 6 / W,
            top=1 - top_mm / H,
            bottom=bottom_mm / H,
        )  # 6 mm: "ms"
        x = x[:, :, t]
        chans = [i for r in grid for i in r]
        if "ylim_uv" in spec:
            ylim = [float(spec["ylim_uv"][0]), float(spec["ylim_uv"][1])]
            vals_grid = x[:, chans, :]
            _check_ylim_clip(ylim, float(vals_grid.min()), float(vals_grid.max()), label=facet or "wave grid")
        else:
            ylim = data_ylim(
                {(c, i): (x[c, i], None) for c in range(len(x)) for i in chans},
                gs[0, 0].get_position(fig).height * fig.get_figheight() * 72,
                negative_up,
            )
        first, n = None, 0
        for r, row in enumerate(grid):
            for c, ch in enumerate(row):
                ax = fig.add_subplot(gs[r, c])
                win_kw = (
                    ERP_WINDOW
                    if (is_legacy or active_style.tone == "cool")
                    else dict(color=active_style.window_color, alpha=active_style.window_alpha, lw=0, zorder=0)
                )
                for b in bands:  # rule L8: the component's name on its band
                    ax.axvspan(b["tmin_ms"], b["tmax_ms"], **win_kw)
                    ax.text(
                        (b["tmin_ms"] + b["tmax_ms"]) / 2,
                        1.0,
                        b["name"],
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="bottom",
                        fontsize=6,
                        fontweight="bold",
                    )
                for k, (col, ls, lab) in enumerate(zip(colors, styles, labels)):
                    draw_waveform_trace(ax, ms[t], x[k, ch], line_kw=dict(color=col, ls=ls, lw=0.8, label=lab))
                    n += 1
                ax.set_title(
                    info.ch_names[ch], pad=11 if bands else 6, fontsize=7, fontweight="bold"
                )  # above the band name
                if box:  # axis titles on the outer panels only: y title in the first column, x title in the last row
                    box_axes(ax, fig, lo, hi, ylim, negative_up, style=active_style)
                    ax.set_ylabel(ax.get_ylabel() if c == 0 else "")
                    ax.set_xlabel(ax.get_xlabel() if r == nr - 1 else "")
                else:
                    cross_axes(ax, fig, lo, hi, ylim, negative_up, ms[t], x[:, ch].min(0), x[:, ch].max(0))
                first = first or ax
        h, lab = first.get_legend_handles_labels()
        order = [i for c in range(leg_cols) for i in range(c, len(h), leg_cols)]  # matplotlib fills columns; read rows
        h, lab = [h[i] for i in order], [lab[i] for i in order]
        fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 1 / H), ncol=leg_cols, **LEGEND_KW)
        fig.text(
            0.5,
            1 - 3 / H,
            f"{title} · {facet}" if title else facet,
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
        )
        notes = []
        issues = report_layout(fig, out.name, notes)  # rule QA 1, in code
        save_figure(fig, out, slide, dpi, formats=spec.get("formats"), style=spec.get("style"))
        plt.close(fig)
    return n, issues, notes


def topo_table(spec, data, conds, labels, comps, info, ms, sphere, facet, out):
    """Rows = conditions (+ difference rows), columns = components; colour scale per column or global; difference
    rows get their own scale (differences are much smaller). Each scale covers its interpolated maps (rule S5)."""
    diffs = spec.get("differences", [])
    rows = [(labels[k], data[:, k]) for k in range(len(conds))]
    rows += [
        (spec["conditions"][a] + "\n− " + spec["conditions"][b], data[:, conds.index(a)] - data[:, conds.index(b)])
        for a, b in diffs
    ]  # within-subject difference, then averaged below
    n_main = len(conds)
    vals = [[x[:, :, sample_mask(ms, c["tmin_ms"], c["tmax_ms"])].mean(axis=(0, 2)) for c in comps] for _, x in rows]
    per_comp = spec.get("topo_scale", "global") == "component"
    nr, ncmp = len(rows), len(comps)
    key = lambda i, j: (i < n_main, j if per_comp else None)  # which maps share one colour scale
    grouped_vecs = {}
    for i in range(nr):
        for j in range(ncmp):
            grouped_vecs.setdefault(key(i, j), []).append(vals[i][j])
    v = {k: shared_vmax(vecs, info, sphere, TOPO["image_interp"]) or 1.0 for k, vecs in grouped_vecs.items()}
    W, H = canvas_size(spec)  # rule T6
    H_use = float(spec.get("topo_height_mm", H))
    topo_wspace = float(spec.get("topo_wspace", 0.35))
    topo_hspace = float(spec.get("topo_hspace", 0.10))
    left_mm = float(spec.get("topo_left_mm", 18.0))
    # Leave room between the 8 pt figure heading and two-line column labels.
    top_mm = float(spec.get("topo_top_mm", 12.0))
    bottom_mm = float(spec.get("topo_bottom_mm", 6.0))
    bar_mm = 6.0 if per_comp else 0.0  # horizontal bar (1.2 mm, 1.5 mm below the maps) + its tick labels

    def render(v):
        fig = plt.figure(figsize=(W * MM, H_use * MM))
        gs = GridSpec(
            nr + (1 if diffs else 0),
            ncmp + 1,
            figure=fig,
            height_ratios=[1] * n_main + ([0.14] if diffs else []) + [1] * len(diffs),
            width_ratios=[1] * ncmp + [0.12],
            hspace=topo_hspace,
            wspace=topo_wspace,
            left=left_mm / W,
            right=1 - 10 / W,
            top=1 - top_mm / H_use,
            bottom=(bottom_mm + bar_mm) / H_use,
        )
        peak = dict.fromkeys(v, 0.0)
        for i, (lab, _) in enumerate(rows):
            gr = i if i < n_main else i + 1
            for j, c in enumerate(comps):
                vk = v[key(i, j)]
                ax = fig.add_subplot(gs[gr, j])
                topo_sensor_kw = topomap_sensor_kwargs(spec, info)
                im, _ = draw_topomap(
                    vals[i][j],
                    info,
                    axes=ax,
                    show=False,
                    cmap=spec.get("cmap", ERP_CMAP),
                    vlim=(-vk, vk),
                    contours=np.linspace(-vk, vk, TOPO["contours"] + 1),
                    extrapolate=TOPO["extrapolate"],
                    image_interp=TOPO["image_interp"],
                    sphere=sphere,
                    **topo_sensor_kw,
                )
                a = im.get_array()
                if np.ma.count(a):
                    peak[key(i, j)] = max(peak[key(i, j)], float(np.ma.abs(a).max()))
                if i == 0:
                    if c.get("name"):
                        ax.set_title(f"{c['name']}\n{c['tmin_ms']:g}–{c['tmax_ms']:g} ms", fontsize=6.0, pad=3)
                    else:
                        ax.set_title(f"{c['tmin_ms']:g}–{c['tmax_ms']:g} ms", fontsize=6.0, pad=3)
                if j == 0:
                    ax.text(-0.06, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=6.5)
            if not per_comp and i in (0, n_main):
                vk = v[key(i, 0)]
                cax = fig.add_subplot(gs[gr : gr + (n_main if i == 0 else len(diffs)), -1])
                cb = fig.colorbar(im, cax=cax, ticks=[-vk, 0, vk])
                cb.ax.set_yticklabels([f"{-vk:.1f}".replace("-", "−"), "0", f"{vk:.1f} µV"], fontsize=5.5)
                cb.outline.set_linewidth(0.4)
        if per_comp:  # one small horizontal bar under each column (and one under the difference block)
            for j in range(ncmp):
                for blk, (r0, r1) in enumerate(((0, n_main), (n_main, nr)) if diffs else ((0, n_main),)):
                    vk = v[key(r0, j)]
                    pos = gs[(r1 - 1) + (1 if blk else 0), j].get_position(fig)
                    cax = fig.add_axes([pos.x0 + pos.width * 0.15, pos.y0 - 2.7 / H_use, pos.width * 0.7, 1.2 / H_use])
                    sm = plt.cm.ScalarMappable(cmap=spec.get("cmap", ERP_CMAP), norm=plt.Normalize(-vk, vk))
                    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", ticks=[-vk, 0, vk])
                    cb.ax.set_xticklabels([f"{-vk:.1f}".replace("-", "−"), "0", f"{vk:.1f} µV"], fontsize=5)
                    cb.outline.set_linewidth(0.3)
                    cb.ax.tick_params(length=1.5, width=0.3, pad=1)
        fig.text(
            0.5,
            1 - 3 / H_use,
            f"Topographies by condition and component · {facet}",
            ha="center",
            va="top",
            fontsize=8,
            fontweight="bold",
        )
        return fig, peak

    fig, peak = render(v)
    if any(peak[k] > v[k] + 1e-9 for k in v):  # interpolation overshoots the sensor range: widen those scales, redraw
        plt.close(fig)
        v = {k: max(v[k], peak[k]) for k in v}
        fig, peak = render(v)
    report_layout(fig, out.name)  # explore writes no _run.json: warnings only
    save_figure(fig, out, dpi=300, formats=spec.get("formats"), style=spec.get("style"))
    plt.close(fig)


def explore(spec):
    """Overview before windows are chosen: (1) waveforms at a 3 × 3 grid of channels (frontal / central / parietal ×
    left / midline / right), (2) topographies per condition × component (+ difference maps). One set per group."""
    check_explore(spec)
    plt.rcParams.update(STYLE)
    if spec.get("style") == "legacy":
        plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    else:
        from brainplot._house import register_bundled_fonts

        register_bundled_fonts()
    data, times, info, _ = load(spec)
    conds, groups = list(spec["conditions"]), list(data)
    labels = [spec["conditions"][c] for c in conds]
    is_legacy = spec.get("style") == "legacy"
    active_style = resolve_style("legacy") if is_legacy else resolve_active_style(spec.get("style"))
    default_palette = None
    if not is_legacy and active_style.colors != resolve_style("brain-paper").colors:
        default_palette = list(active_style.colors)
    colors = spec.get("colors") or colors_for(len(conds), spec.get("ordered", False), palette=default_palette)
    if len(conds) > MAX_LINES or len(colors) < len(conds):  # rule S8: zip() would drop conditions silently
        die(f"{len(conds)} conditions; at most {MAX_LINES} and one colour each ({len(colors)} available)")
    styles = line_styles(spec, len(conds), accessible=False if is_legacy else active_style.redundant)
    ms = times * 1000
    tol = 500 / info["sfreq"]  # half a sample: FIF stores times as float32
    lo, hi = spec.get("xlim_ms", [ms[0], ms[-1]])
    if lo < ms[0] - tol or hi > ms[-1] + tol or not lo < hi:
        die(f"xlim_ms {lo, hi} must lie within the data ({ms[0]:g}–{ms[-1]:g} ms)")
    for c in spec.get("components", []):  # a window past the data would be averaged over its overlap only
        if (
            c["tmin_ms"] < ms[0] - tol
            or c["tmax_ms"] > ms[-1] + tol
            or not sample_mask(ms, c["tmin_ms"], c["tmax_ms"]).any()
        ):
            die(f"{c['name']}: window {c['tmin_ms']}–{c['tmax_ms']} ms is outside the data ({ms[0]:g}–{ms[-1]:g} ms)")
    t = sample_mask(ms, lo, hi)
    default_polarity = "negative_up" if is_legacy else active_style.polarity
    neg = spec.get("polarity", default_polarity) == "negative_up"
    explore_layout = spec.get("layout", "grid")
    sphere = common_sphere(info)
    root = out_root(spec)
    outs = []
    if explore_layout == "topo_grid":
        raw_ch = spec.get("channels", "all")
        if raw_ch == "all":
            bads = set(info["bads"])
            ch_types = info.get_channel_types()
            topo_chans = [c for c, ct in zip(info.ch_names, ch_types) if ct == "eeg" and c not in bads]
            if not topo_chans:
                die("no good EEG channels available for explore layout 'topo_grid'")
        elif isinstance(raw_ch, list) and raw_ch and all(text(c) for c in raw_ch):
            missing = [c for c in raw_ch if c not in info.ch_names]
            if missing:
                die(f"channels {missing} are not in the data")
            topo_chans = list(raw_ch)
        else:
            die("explore layout 'topo_grid' expects channels to be 'all' or a non-empty list of channel names")
        ch_idx = [info.ch_names.index(c) for c in topo_chans]
        picked_info = mne.pick_info(info, ch_idx, copy=True)
        W, H = canvas_size(spec)
        use_sem = spec.get("error", "none") == "sem"
        chan_part = "all" if raw_ch == "all" else f"{len(topo_chans)}ch"
        win_list = [(c["tmin_ms"], c["tmax_ms"], c.get("name")) for c in spec.get("components", [])]
        rc_ov = style_rc_overrides(active_style) if (not is_legacy and active_style.tone != "cool") else {}
        for g in groups:
            raw_g = np.asarray(data[g], dtype=float)[:, :, ch_idx, :][:, :, :, t]  # (n_subj, n_cond, n_ch, n_t)
            means = raw_g.mean(axis=0)
            bands_err = []
            for ci in range(len(conds)):
                if use_sem and len(raw_g) >= 2:
                    sem_c = raw_g[:, ci].std(axis=0, ddof=1) / np.sqrt(len(raw_g))
                    bands_err.append((means[ci] - sem_c, means[ci] + sem_c))
                else:
                    bands_err.append(None)
            outs.append(versioned(root / "ERP", f"ERP-topo-grid_{chan_part}_conditions_{safe(g)}{name_part(spec)}"))
            with plt.rc_context(rc_ov):
                try:
                    fig, _rmeta = render_erp_topo_grid(
                        picked_info,
                        ms[t],
                        means,
                        bands_err=bands_err,
                        labels=labels,
                        colors=colors[: len(conds)],
                        linestyles=styles,
                        xlim=(lo, hi),
                        negative_up=neg,
                        windows=win_list,
                        time_unit="ms",
                        times_in_ms=True,
                        title=f"Waveforms · {g}",
                        figsize_mm=(W, H),
                        dpi=300,
                        style=spec.get("style"),
                    )
                except ValueError as exc:
                    die(str(exc))
                notes = list(_rmeta.get("warnings", []))
                report_layout(fig, outs[-1].name, notes)
                save_figure(fig, outs[-1], dpi=300, formats=spec.get("formats"), style=spec.get("style"))
            plt.close(fig)
            archive(outs[-1])
            if spec.get("components"):
                if all(not c.get("name") for c in spec["components"]):
                    names = f"{spec['components'][0]['tmin_ms']:g}-{spec['components'][-1]['tmax_ms']:g}ms"
                else:
                    names = "-".join(
                        c["name"] if c.get("name") else f"{c['tmin_ms']:g}-{c['tmax_ms']:g}ms"
                        for c in spec["components"]
                    )
                outs.append(versioned(root / "topo", f"topo-table_{safe(names)}_{safe(g)}{name_part(spec)}"))
                topo_table(spec, data[g], conds, labels, spec["components"], info, ms, sphere, g, outs[-1])
                archive(outs[-1])
        print("wrote", *[f"{o}.png/.svg" for o in outs], sep="\n  ")
        return

    rows = spec.get("channels", EXPLORE_CHANNELS)
    missing = [c for r in rows for c in r if c not in info.ch_names]
    if missing:
        die(f"channels {missing} are not in the data")
    grid = [[info.ch_names.index(c) for c in r] for r in rows]
    shape = f"{len(rows)}x{max(len(r) for r in rows)}"
    chan = "" if rows == EXPLORE_CHANNELS else "_" + "-".join(safe(c) for r in rows for c in r)
    for g in groups:  # rule O3
        outs.append(versioned(root / "ERP", f"ERP-grid-{shape}{chan}_conditions_{safe(g)}{name_part(spec)}"))
        wave_grid(
            spec, "Waveforms", grid, info, data[g].mean(0), labels, colors, styles, ms, t, lo, hi, neg, g, outs[-1]
        )
        archive(outs[-1])
        if spec.get("components"):
            if all(not c.get("name") for c in spec["components"]):
                names = f"{spec['components'][0]['tmin_ms']:g}-{spec['components'][-1]['tmax_ms']:g}ms"
            else:
                names = "-".join(
                    c["name"] if c.get("name") else f"{c['tmin_ms']:g}-{c['tmax_ms']:g}ms" for c in spec["components"]
                )
            outs.append(versioned(root / "topo", f"topo-table_{safe(names)}_{safe(g)}{name_part(spec)}"))
            topo_table(spec, data[g], conds, labels, spec["components"], info, ms, sphere, g, outs[-1])
            archive(outs[-1])
    print("wrote", *[f"{o}.png/.svg" for o in outs], sep="\n  ")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    _USAGE = (
        "Usage: brainplot erp <inspect|windows|plot|explore> <path>\n"
        "  inspect <data_dir>   Inspect subject files and channel/time metadata\n"
        "  windows <spec.json>  Find candidate component windows\n"
        "  plot    <spec.json>  Render publication ERP / topography figures\n"
        "  explore <spec.json>  Render overview waveform grid and topography table"
    )
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(_USAGE)
        sys.exit(0 if len(sys.argv) >= 2 else 2)
    cmd = sys.argv[1]
    if cmd not in ("inspect", "windows", "plot", "explore") or len(sys.argv) != 3:
        print(_USAGE, file=sys.stderr)
        sys.exit(2)
    arg = sys.argv[2]
    if cmd == "inspect":
        inspect(arg)
    else:
        spec = read_spec(arg)
        {"windows": windows, "plot": plot, "explore": explore}[cmd](spec)
