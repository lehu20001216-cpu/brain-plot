"""Microstate figures from saved templates and per-subject MNE files.

    brainplot microstate <spec.json>

Draws only: the templates are read, never re-fitted. Each condition's subject-equal grand average is labelled sample by
sample with its best-matching template (the reference figures' method), and the figure shows the templates, the
butterfly plot, the GFP and the segmentation. Outputs go to brain_plot_<data folder>/microstate/ next to the data folder, versioned
(rules O1–O3); the rules are MS1–MS10 in docs/rules.md (repository root).
"""

import hashlib
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.patches import Rectangle
from scipy.optimize import linear_sum_assignment

import brainplot._spec.erp as ep
from brainplot import _export as export_utils
from brainplot._house import (
    BUTTERFLY_GFP,
    BUTTERFLY_TRACE,
    BUTTERFLY_TRACE_LEGACY,
    GFP_TRACE,
    GFP_TRACE_LEGACY,
    MICROSTATE_TRACE,
)
from brainplot._render.microstate import draw_butterfly, draw_gfp
from brainplot._slide_helpers import (
    STATE_COLOURS,
    STATE_COLOURS_LEGACY,
    SOFT,
    runs,
    segment,
    topomap,
)
from brainplot._style import resolve_active_style, style_rc_overrides
from brainplot._tokens import MICROSTATE_HATCHES, TOKEN_PRESETS

REQUIRED = {"data", "conditions", "templates", "k"}
REQUIRED_COMPARE = {"data", "rows", "k"}
OPTIONAL = {
    "templates_source",
    "hatch",
    "figure",
    "blocks",
    "groups",
    "exclude",
    "per_group",
    "grid",
    "window_ms",
    "min_segment_ms",
    "polarity",
    "width_mm",
    "height_mm",
    "identity_threshold",
    "cmap",
    "reference",
    "time_locked_to",
    "flat_channels",
    "order",
    "vlines_ms",
    "group_labels",
    "amp_uv",
    "gfp_max_uv",
    "segment_merge",
    "rows",
    "state_labels",
    "compare_name",
    "match_threshold",
    "divider_after",
    "style",
    "formats",
    "labels",
    "labels_source",
    "template_ch_names",
} | ep.SLIDE_KEYS
BLOCKS = {"topo": "topo", "butterfly": "butterfly", "gfp": "GFP", "ribbon": "ribbon"}  # block → file-name part
IDENTITY_COLOURS = STATE_COLOURS + ["#B8860B", "#E75480", "#2E8B7A", "#6B4C9A", "#8B5A2B", "#5B8FF9"]
TRACE = MICROSTATE_TRACE
MAP_MAX_MM = 22.0  # largest template map on the states figure
SLIDE_MIN_PT = 5.5  # smallest house font here (map sub-labels, ribbon labels): slide scale = floor / this
# rule MS10: default height_mm by stacked rows, template maps (topo) and time panels, chosen so that the panels keep
# width:height 1.8–3.5 at width 180 for as many K as possible (measured over K = 2–10: one row with maps works for all K
# at 60–63 mm with a ribbon, for all but K = 3 without; two rows with both panel types for K = 2 and 4–9); a grid
# defaults to 100. A spec height_mm wins; when the default does not fit, MS10 stops and lists the heights that do.
DEFAULT_HEIGHT = {
    (1, True, "butterfly"): 62,
    (1, True, "gfp"): 62,
    (1, True, "both"): 62,
    (1, False, "butterfly"): 80,
    (1, False, "gfp"): 80,
    (1, False, "both"): 80,
    (2, True, "butterfly"): 110,
    (2, True, "gfp"): 110,
    (2, True, "both"): 70,
    (2, False, "butterfly"): 140,
    (2, False, "gfp"): 140,
    (2, False, "both"): 90,
}
MM = ep.MM


def check(spec):
    keys = set(spec)
    fig = spec.get("figure", "states")
    if fig not in ("states", "by-K", "compare"):
        ep.die("figure must be 'states', 'by-K', or 'compare'")
    req = REQUIRED_COMPARE if fig == "compare" else REQUIRED
    if req - keys:
        ep.die(f"microstate spec is missing {sorted(req - keys)}")
    if keys - req - OPTIONAL:
        ep.die(f"unsupported microstate keys {sorted(keys - req - OPTIONAL)} (see references/spec.md)")
    k = spec["k"]
    ok = (
        isinstance(k, int) and k >= 2
        if fig in ("states", "compare")
        else isinstance(k, list) and k and all(isinstance(x, int) and x >= 2 for x in k)
    )
    if not ok:
        ep.die("k: one integer ≥ 2 for figure 'states'/'compare', a list of them for 'by-K'")
    if spec.get("polarity", "sensitive") not in ("sensitive", "insensitive"):
        ep.die("polarity must be 'sensitive' or 'insensitive' (as in the analysis that made the templates)")
    if "templates_source" in spec and not ep.text(spec["templates_source"]):
        ep.die("templates_source must be a non-empty string when given")
    if "style" in spec:
        if not ep.text(spec["style"]) or spec["style"] not in TOKEN_PRESETS:
            ep.die(f"unknown style '{spec.get('style')}'; valid: {sorted(TOKEN_PRESETS)}")
    if "formats" in spec:
        try:
            export_utils.validate_formats(spec["formats"])
        except ValueError as exc:
            ep.die(str(exc))
    if "template_ch_names" in spec:
        tcn = spec["template_ch_names"]
        if not isinstance(tcn, list) or not tcn or not all(ep.text(c) for c in tcn) or len(set(tcn)) != len(tcn):
            ep.die("template_ch_names must be a non-empty list of unique non-empty channel names")
    if "labels" in spec:
        if fig != "states":
            ep.die("external 'labels' is only supported for figure='states'")
        if not ep.text(spec["labels"]):
            ep.die("labels must be a non-empty file path string when given")
    if "labels_source" in spec and not ep.text(spec["labels_source"]):
        ep.die("labels_source must be a non-empty string when given")
    if fig == "compare":
        rows = spec["rows"]
        if not isinstance(rows, list) or len(rows) < 2:
            ep.die("compare rows: a list of at least 2 row objects ({label, templates, ...})")
        seen_labels = set()
        refs = 0
        for idx, r in enumerate(rows):
            if not isinstance(r, dict) or not ep.text(r.get("label")) or not ep.text(r.get("templates")):
                ep.die(f"compare row {idx}: must have non-empty string 'label' and 'templates'")
            if r["label"] in seen_labels:
                ep.die(f"compare row labels must be unique: duplicate '{r['label']}'")
            seen_labels.add(r["label"])
            if r.get("reference"):
                refs += 1
        if refs > 1:
            ep.die("compare rows: at most one row may set reference=true")
        sl = spec.get("state_labels")
        if sl is not None and (not isinstance(sl, list) or len(sl) != k or not all(ep.text(x) for x in sl)):
            ep.die(f"state_labels must be a list of {k} non-empty strings")
        mt = spec.get("match_threshold", 0.8)
        if not isinstance(mt, (int, float)) or isinstance(mt, bool) or not (0.0 < mt <= 1.0):
            ep.die("match_threshold must be a number in (0, 1]")
        da = spec.get("divider_after")
        if da is not None and (not isinstance(da, int) or isinstance(da, bool) or not (0 <= da < len(rows) - 1)):
            ep.die("divider_after must be an integer row index in 0..len(rows)-2")
        return
    blocks = spec.get("blocks", ["topo", "butterfly", "ribbon"])
    if (
        not blocks
        or set(blocks) - set(BLOCKS)
        or len(set(blocks)) != len(blocks)
        or not {"butterfly", "gfp"} & set(blocks)
    ):
        ep.die(f"blocks: a list from {list(BLOCKS)} with 'butterfly' and/or 'gfp', no repeats")
    if "ribbon" in blocks and "butterfly" not in blocks:
        ep.die(
            "blocks: 'ribbon' is drawn under the butterfly plot; add 'butterfly' or drop 'ribbon' (the GFP panel is "
            "coloured by state itself)"
        )
    lo, hi = spec.get("window_ms", [0, 800])
    if not lo < hi:
        ep.die("window_ms needs start < end")
    if "vlines_ms" in spec:
        vl = spec["vlines_ms"]
        if (
            not isinstance(vl, list)
            or not vl
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi for v in vl)
        ):
            ep.die("vlines_ms: a list of times (ms) inside window_ms")
    if spec.get("segment_merge", "legacy") not in ("legacy", "shortest_first"):
        ep.die("segment_merge must be 'legacy' or 'shortest_first'")
    for key in ("amp_uv", "gfp_max_uv"):
        if key in spec:
            val = spec[key]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not np.isfinite(val) or val <= 0:
                ep.die(f"{key} must be a finite positive amplitude in µV")
    gl = spec.get("group_labels")
    if gl is not None and (
        not isinstance(gl, dict) or not all(isinstance(k, str) and isinstance(v, str) and v for k, v in gl.items())
    ):
        ep.die('group_labels: {"<group folder>": "<label shown on the figure>"}')
    o = spec.get("order")
    if o is not None and (
        not isinstance(o, list) or sorted(o) != list(range(spec["k"] if isinstance(spec["k"], int) else -1))
    ):
        ep.die("order: a list of template indices that is a permutation of range(k) (figure 'states' only)")
    g = spec.get("grid")
    if g is not None:
        if spec.get("per_group"):
            ok = (
                isinstance(g, list)
                and bool(g)
                and all(isinstance(r, list) and bool(r) for r in g)
                and all(
                    isinstance(c, str)
                    and c.count("/") == 1
                    and c.split("/")[0] in spec["conditions"]
                    and c.split("/")[1]
                    for r in g
                    for c in r
                )
            )
            if not ok:
                ep.die(
                    'grid with per_group: cells "<condition key>/<group>", every condition × group exactly once — rule MS9'
                )
        else:
            if (
                not isinstance(g, list)
                or not all(isinstance(r, list) and r for r in g)
                or sorted(sum(g, [])) != sorted(spec["conditions"])
            ):
                ep.die(
                    "grid: rows of condition keys using every condition exactly once (not with per_group) — rule MS9"
                )
        if sum(len(r) for r in g) > 2 and max(len(r) for r in g) < 2:
            ep.die("grid: more than two conditions need at least two columns; one column would stack them (rule MS9)")
    labels = list(spec["conditions"].values())
    if len(set(labels)) != len(labels):
        ep.die(f"condition labels must be unique (each names one row of panels): {labels}")
    if not isinstance(spec.get("hatch", False), bool):
        ep.die("hatch must be true or false")


# ---------- computation ----------
def load_template_matrix(path, k, info, key=None, allow_subset=False, explicit_ch_names=None):
    """Load a K × channels template matrix (average-referenced, unit-norm) aligned to info.ch_names."""
    path = Path(path)
    if not path.exists():
        ep.die(f"template file not found: {path}")
    z = np.load(path, allow_pickle=False)
    names = None
    if path.suffix == ".npz":
        names = [str(x) for x in z["ch_names"]] if "ch_names" in z else None
        if key is not None:
            if "keys" not in z or "maps" not in z:
                ep.die(f"{path.name}: key '{key}' requested but file has no 'keys'/'maps' arrays")
            keys_arr = [str(x) for x in z["keys"]]
            if key not in keys_arr:
                ep.die(f"{path.name}: key '{key}' not found in 'keys'")
            arr = z["maps"][keys_arr.index(key)]
        elif "centers" in z:
            arr = z["centers"]
        elif f"maps_k{k}" in z:
            arr = z[f"maps_k{k}"]
        else:
            ep.die(f"{path.name}: needs 'centers', 'maps_k{k}', or 'keys'+'maps' with row 'key'")
    else:
        arr = z
    c = np.asarray(arr, float)
    if c.ndim != 2 or c.shape[0] != k:
        ep.die(f"{path.name}: expected {k} templates, found shape {c.shape}")
    if names is None:
        if explicit_ch_names is not None:
            names = list(explicit_ch_names)
        else:
            ep.die(
                f"{path.name}: template file has no 'ch_names' array; save 'ch_names' in the .npz file "
                f"or pass explicit 'template_ch_names' in the spec instead of assuming channel order"
            )
    if len(names) != c.shape[1]:
        ep.die(f"{path.name}: {len(names)} channel names for {c.shape[1]} template columns")
    if sorted(names) != sorted(info.ch_names):
        missing = sorted(set(names) - set(info.ch_names))
        extra = sorted(set(info.ch_names) - set(names))
        if allow_subset and not missing and extra:
            info = info.copy().pick(names)
        else:
            ep.die(f"{path.name}: template channels differ from the data's")
    c = c[:, [names.index(ch) for ch in info.ch_names]]
    c = c - c.mean(1, keepdims=True)
    norm = np.linalg.norm(c, axis=1, keepdims=True)
    if not np.isfinite(c).all() or not (norm > 1e-12).all():
        ep.die(f"{path.name}: templates must be finite and non-flat after average reference")
    return c / norm, path, info


def load_templates(spec, k, info):
    """K × channels, average-referenced and unit-norm, columns in the data's channel order."""
    path = Path(str(spec["templates"]).format(k=k))
    c, p, _ = load_template_matrix(path, k, info, explicit_ch_names=spec.get("template_ch_names"))
    return c, p


def load_external_labels(spec, cells, ms, w, k, data, meta):
    """Load externally computed microstate label sequences from an .npz file and validate alignment."""
    lpath = Path(spec["labels"])
    if not lpath.exists():
        ep.die(f"external labels file not found: {lpath}")
    if lpath.suffix != ".npz":
        ep.die(f"external labels file must be .npz: {lpath.name}")
    target_ms = ms[w]
    n_samples = int(w.sum())
    with np.load(lpath, allow_pickle=False) as z:
        keys = set(z.files)
        if "times_ms" in keys:
            t_ext = np.asarray(z["times_ms"], dtype=float)
        elif "times" in keys:
            t_ext = np.asarray(z["times"], dtype=float) * 1000.0
        else:
            ep.die(f"{lpath.name}: external labels .npz must include 'times_ms' matching the active window")
        if t_ext.ndim != 1 or len(t_ext) != n_samples or not np.allclose(t_ext, target_ms, atol=1e-3):
            ep.die(
                f"{lpath.name}: external labels times_ms (len={len(t_ext)}) does not match active window_ms "
                f"sample grid (len={n_samples}, [{target_ms[0]:.1f}, {target_ms[-1]:.1f}] ms)"
            )
        # Map cell display name -> candidate lookup keys in the .npz
        cond_to_display = spec["conditions"]
        display_to_cond = {v: ck for ck, v in cond_to_display.items()}
        aliases = _group_names(spec, list(data), meta.get("groups_all")) if spec.get("per_group") else {}
        alias_to_grp = {v: g for g, v in aliases.items()}

        out_labels = {}
        for cell_name in cells:
            candidates = [cell_name]
            if cell_name in display_to_cond:
                candidates.append(display_to_cond[cell_name])
            if " · " in cell_name:
                c_disp, g_disp = cell_name.split(" · ", 1)
                ck = display_to_cond.get(c_disp, c_disp)
                gk = alias_to_grp.get(g_disp, g_disp)
                candidates.extend([f"{ck}/{gk}", f"{ck}_{gk}", f"{c_disp}/{g_disp}", f"{c_disp}_{g_disp}"])
            if len(cells) == 1:
                candidates.append("labels")
            found_arr = None
            for cand in candidates:
                if cand in keys:
                    found_arr = np.asarray(z[cand])
                    break
            if found_arr is None:
                ep.die(
                    f"{lpath.name}: missing external label array for cell '{cell_name}' "
                    f"(checked keys: {candidates}; available: {sorted(keys - {'times_ms', 'times'})})"
                )
            if found_arr.ndim != 1 or len(found_arr) != n_samples:
                ep.die(
                    f"{lpath.name}: label array for '{cell_name}' has shape {found_arr.shape}, expected ({n_samples},)"
                )
            if not np.issubdtype(found_arr.dtype, np.integer):
                if (
                    np.issubdtype(found_arr.dtype, np.floating)
                    and np.all(np.isfinite(found_arr))
                    and np.all(found_arr == np.floor(found_arr))
                ):
                    found_arr = found_arr.astype(int)
                else:
                    ep.die(
                        f"{lpath.name}: label array for '{cell_name}' must contain integer state indices in 0..{k - 1}"
                    )
            else:
                found_arr = found_arr.astype(int)
            if int(found_arr.min()) < 0 or int(found_arr.max()) >= k:
                ep.die(
                    f"{lpath.name}: label array for '{cell_name}' has out-of-range state index "
                    f"(min={int(found_arr.min())}, max={int(found_arr.max())}); expected 0..{k - 1}"
                )
            out_labels[cell_name] = found_arr
    lmd5 = hashlib.md5(lpath.read_bytes()).hexdigest()
    return out_labels, lpath, lmd5


def state_identity(spec, k, spans=None):
    """Names and colours belong to the saved templates, never to one group's waveform."""
    path = Path(str(spec["templates"]).format(k=k))
    names = None
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as saved:
            if "state_names" in saved:
                raw = saved["state_names"]
                if raw.ndim != 1 or len(raw) != k:
                    ep.die(f"{path.name}: state_names must have one name per template")
                names = [str(v) for v in raw]
                if any(not n.strip() for n in names) or len(set(names)) != k:
                    ep.die(f"{path.name}: state_names must be non-empty and unique")
    if names is not None:
        numbers = [re.match(r"^S([1-9]\d*)(?:-|$)", n) for n in names]
        if any(numbers) and not all(numbers):
            ep.die(f"{path.name}: state_names mix numbered and unnumbered identities")
        order = list(range(k))
        ids = None
        if all(numbers):
            ids = [int(n.group(1)) for n in numbers]
            # project numbering may skip (Go-only figure: S1-S3, S5, S6); colour follows the number, not the position
            if len(set(ids)) != k or max(ids) > len(STATE_COLOURS):
                ep.die(f"{path.name}: state_names must carry unique numbers S1..S{len(STATE_COLOURS)}")
            order = sorted(order, key=lambda i: ids[i])
        if "order" in spec and spec["order"] != order:
            ep.die(f"{path.name}: order conflicts with saved state_names; remove the override")
        source = "template state_names"
    else:
        ids = None
        if "order" in spec:
            order = list(spec["order"])
            source = "explicit order"
        elif spans is not None:
            order = display_order(spans, k)
            source = "display order (longest run)"
        else:
            order = list(range(k))
            source = "template index (no state_names)"
        names = [""] * k
        for position, index in enumerate(order):
            names[index] = f"S{position + 1}"
    palette = STATE_COLOURS_LEGACY if spec.get("style") == "legacy" else STATE_COLOURS
    if sorted(order) != list(range(k)) or k > len(palette):
        ep.die("state identity requires a template permutation and one colour per state")
    colors = {index: palette[ids[index] - 1 if ids else position] for position, index in enumerate(order)}
    return dict(names=names, order=order, colors=colors, source=source, numbered=ids is not None)


def longest_runs(labels, ms, k):
    """Per cell: state → (onset, offset) ms of its longest run, as drawn: edges() (half-way between samples, rule MS2)."""
    out = {}
    for cell, lab in labels.items():
        best = {}
        for a, b, s in runs(lab):
            if b - a > best.get(s, (0,))[0]:
                best[s] = (b - a, *map(float, edges(ms, a, b)))
        out[cell] = {s: v[1:] for s, v in best.items()}
    return out


def display_order(spans, k):
    """Rule MS4: states numbered by (median onset + median offset) / 2 of their longest runs across cells; absent last."""

    def middle(s):
        on = [v[s][0] for v in spans.values() if s in v]
        off = [v[s][1] for v in spans.values() if s in v]
        return (np.median(on) + np.median(off)) / 2 if on else np.inf

    return sorted(range(k), key=middle)


def _group_names(spec, groups, known_groups=None):
    """Display labels do not change the raw group names accepted by a grid."""
    aliases = spec.get("group_labels") or {}
    unseen = set(aliases) - set(known_groups or groups)
    if unseen:
        ep.die(f"group_labels contains unknown groups: {sorted(unseen)}")
    labels = {group: aliases.get(group, group) for group in groups}
    if len(set(labels.values())) != len(labels):
        ep.die("group_labels must give a distinct display name to every selected group")
    return labels


def cells_of(spec, data, meta):
    """Rows of the figure: subject-equal grand average per condition (or per condition × group)."""
    conds, groups = list(spec["conditions"]), list(data)
    names = _group_names(spec, groups, meta.get("groups_all"))
    cells = {}
    for i, c in enumerate(conds):
        if spec.get("per_group"):
            for g in groups:
                label = f"{spec['conditions'][c]} · {names[g]}"
                if label in cells:
                    ep.die(f"duplicate condition/group display label: {label!r}")
                cells[label] = (data[g][:, i].mean(0), len(meta["ids"][g]))
        else:
            x = np.concatenate([data[g][:, i] for g in groups])
            cells[spec["conditions"][c]] = (x.mean(0), len(x))
    return cells


def low_gfp(x, ms, w):
    """Rule MS3: samples in the window whose GFP is below the 95th percentile of the same average's pre-stimulus GFP."""
    gfp = x.std(0)
    pre = ms < 0
    if not pre.any():
        ep.die("the data have no pre-stimulus samples, so low-GFP periods cannot be judged (keep the baseline)")
    return gfp[w] < np.percentile(gfp[pre], 95)


# ---------- drawing ----------
def spans_text(values):
    """Consecutive integers as ranges: [60, 61, 62, 70, 71] → '60–62 or 70–71' (the map column can switch between 1
    and 3 columns as the height changes, so the heights that work need not be one range)."""
    out, start = [], values[0]
    for a, b in zip(values, values[1:] + [None]):
        if b != a + 1:
            out.append(f"{start}–{a}" if a > start else f"{a}")
            start = b
    return " or ".join(out)


def mm_axes(fig, W, H, x, y, w, h):
    """Axes placed in millimetres from the lower-left corner (rule T6: fixed physical layout)."""
    return fig.add_axes([x / W, y / H, w / W, h / H])


def framed_map(fig, W, H, x, y, s, vec, info, sphere, vmax, colour, label, sub, cmap, legacy=False):
    return topomap(mm_axes(fig, W, H, x, y, s, s), vec, info, sphere, vmax, colour, label, sub, cmap, legacy=legacy)


def hatch(ax, ms, mask, y0, y1):
    """Rule MS3: diagonal white hatch over low-GFP runs; the state colour stays visible underneath."""
    for a, b, v in runs(mask.astype(int)):
        if v:
            x0, x1 = edges(ms, a, b)
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, hatch="//////", ec="white", lw=0, zorder=4))


def time_axis(ax, lo, hi, labelled):
    ax.set_xlim(lo, hi)
    step = 200 if hi - lo >= 600 else 100
    ax.set_xticks(np.arange(np.ceil(lo / step) * step, hi + 1e-9, step))
    ax.tick_params(axis="x", labelsize=6, length=2, pad=1.5)
    if labelled:
        ax.set_xlabel("Time (ms)", fontsize=7, labelpad=1)


def window_mask(spec, ms):
    """Samples of window_ms; stops if the window reaches past the data or holds fewer than two samples."""
    lo, hi = spec.get("window_ms", [0, 800])
    w = ep.sample_mask(ms, lo, hi)
    if w.sum() < 2 or lo < ms[0] - 1 or hi > ms[-1] + 1:
        ep.die(f"window_ms {lo, hi} must lie inside the data ({ms[0]:g}–{ms[-1]:g} ms)")
    return w


def edges(t, a, b):
    """Rule MS2: the run [a, b) owns the time from half a sample before t[a] to half a sample after t[b-1] (clipped to
    the axis), so neighbouring runs meet between samples and no sample is drawn in two states."""
    h = (t[1] - t[0]) / 2
    return max(t[0], t[a] - h), min(t[-1] + 2 * h, t[b - 1] + h)


def under(t, y, a, b):
    """Polygon under y for the run [a, b), cut at the run's edges (values linearly interpolated there)."""
    x0, x1 = edges(t, a, b)
    xs = np.r_[x0, t[a:b], x1]
    return xs, np.interp(xs, t, y)


def plot_states(spec, data, info, meta, ms, sphere):
    k, blocks = spec["k"], spec.get("blocks", ["topo", "butterfly", "ribbon"])
    w = window_mask(spec, ms)
    centers, tpath = load_templates(spec, k, info)
    cells = cells_of(spec, data, meta)
    want = len(spec["conditions"]) * (len(data) if spec.get("per_group") else 1)
    if len(cells) != want:  # every requested condition (× group) is one row, never merged
        ep.die(f"{len(cells)} rows for {want} requested conditions (× groups); row names must be unique")
    sens = spec.get("polarity", "sensitive") == "sensitive"
    external_meta = None
    if spec.get("labels"):
        labels, lpath, lmd5 = load_external_labels(spec, cells, ms, w, k, data, meta)
        external_meta = dict(
            label_mode="external",
            labels_file=str(lpath),
            labels_md5=lmd5,
            **({"labels_source": spec["labels_source"]} if spec.get("labels_source") else {}),
        )
    else:
        labels = {
            c: segment(
                x[:, w],
                centers,
                info["sfreq"],
                spec.get("min_segment_ms", 30),
                sens,
                shortest_first=spec.get("segment_merge") == "shortest_first",
            )
            for c, (x, _) in cells.items()
        }
        external_meta = dict(label_mode="grand_average_backfit")
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    use_acc = bool(active_style is not None and active_style.accessible)
    use_hatch = bool(spec.get("hatch")) or (use_acc and spec.get("hatch") is not False)
    lows = {
        c: low_gfp(x, ms, w) if use_hatch else np.zeros(w.sum(), bool)  # rule MS3: opt-in
        for c, (x, _) in cells.items()
    }
    spans = longest_runs(labels, ms[w], k)
    identity = state_identity(spec, k, spans)
    order = identity["order"]  # "order": shared numbering across figures
    col = identity["colors"]
    t = ms[w]
    shown = np.ones(k, int) if sens else data_signs(cells, labels, centers, w)  # rule MS5: display sign only

    names = list(cells)
    if spec.get("grid"):  # rule MS9: the user's rows × columns of conditions (e.g. a 2 × 3 design)
        if spec.get("per_group"):
            raw = [tuple(cell.split("/")) for row in spec["grid"] for cell in row]
            expected = {(condition, group) for condition in spec["conditions"] for group in data}
            if len(raw) != len(expected) or set(raw) != expected:
                ep.die(
                    f'grid with per_group: cells "<condition key>/<group>", every condition × group exactly once — rule MS9 (groups: {list(data)})'
                )
            aliases = _group_names(spec, list(data), meta.get("groups_all"))
            grid = [
                [f"{spec['conditions'][c]} · {aliases[g]}" for c, g in map(lambda x: x.split("/"), row)]
                for row in spec["grid"]
            ]
        else:
            grid = [[spec["conditions"][c] for c in row] for row in spec["grid"]]
    elif len(names) <= 2:
        grid = [[c] for c in names]
    elif spec.get("per_group"):
        ep.die(
            f"per_group gives {len(names)} rows (conditions × groups); at most 2 can be stacked — "
            f'draw one figure per group instead (e.g. "groups": ["{list(data)[0]}"], no per_group) '
            f"or give 'grid' with cells \"<condition key>/<group>\" — rule MS9"
        )
    else:
        ep.die(
            f"{len(names)} rows of time panels would be stacked; give 'grid' (rows × columns of condition keys, "
            'e.g. [["Hmet","Hlit","Hrep"],["Lmet","Llit","Lrep"]]) — rule MS9'
        )
    R, C = len(grid), max(len(r) for r in grid)
    if C > 1 and {"butterfly", "gfp"} <= set(blocks):
        ep.die(
            "a grid with several columns takes one time panel per condition: 'butterfly' or 'gfp', not both (rule MS9)"
        )
    panels = [b for b in ("butterfly", "gfp") if b in blocks]
    rib = 3.2 if "ribbon" in blocks else 0.0
    top, bottom, side, gap, cgap, ylab = 6.0, 9.0, 4.0, 9.0, 4.0, 11.0
    maps_on_top = "topo" in blocks and C > 1  # rule MS6: a map row above a multi-column grid
    n_sub = len(cells) if len(cells) <= 4 and not maps_on_top else 0  # rule MS7a: ranges only while legible
    extra = 3.5 + 2.3 * n_sub + 1.0  # mm around a map: state label above, range lines below, spacing

    def layout(W, H):
        """Map positions and time-panel geometry for a W × H mm canvas."""
        maps, x_right, y_grid = [], side, H - top
        if maps_on_top:
            s = min(MAP_MAX_MM, (W - 2 * side) / (k * 1.25), 0.22 * H)
            x0 = (W - k * s * 1.25 + 0.25 * s) / 2
            maps = [(x0 + i * s * 1.25, H - top - 3.5 - s, s) for i in range(k)]
            y_grid = H - top - 3.5 - s - 8.0  # 8 mm between the map row and the first panel titles
        elif "topo" in blocks:

            def size(nc):  # map side for nc columns; the time panels keep at least half the canvas width
                return min((H - top - bottom) / -(-k // nc) - extra, MAP_MAX_MM, (W / 2 - side - 6 - (nc - 1) * 5) / nc)

            nc = max(range(1, 4), key=lambda n: (round(size(n), 1), -n))  # largest maps, fewest columns
            nr, s = -(-k // nc), size(nc)
            y_top = H - top - (H - top - bottom - nr * (s + extra)) / 2
            maps = [(side + (i // nr) * (s + 5), y_top - (i % nr) * (s + extra) - 3.5 - s, s) for i in range(k)]
            x_right = side + nc * s + (nc - 1) * 5 + 6
        cell_w = (W - x_right - side - (C - 1) * cgap) / C
        avail = cell_w - ylab * len(panels)
        share = [1.3 if p == "butterfly" and len(panels) == 2 else 1.0 for p in panels]  # butterfly wider than GFP
        widths = [avail * x / sum(share) for x in share]
        row_h = (y_grid - bottom - (R - 1) * gap) / R
        return maps, x_right, y_grid, cell_w, widths, row_h, row_h - rib - (1.0 if rib else 0)

    which = "both" if len(panels) == 2 else panels[0]
    default_h = 100 if C > 1 else DEFAULT_HEIGHT[R, "topo" in blocks, which]
    W, H = ep.canvas_size(dict(width_mm=spec.get("width_mm", 180), height_mm=spec.get("height_mm", default_h)))
    short = {c: c.split(" · ")[0] if len(cells) > 1 else "" for c in cells}
    subs = {
        st: "\n".join(
            f"{short[c]} {round(spans[c][st][0])}–{round(spans[c][st][1])}".strip()
            if st in spans[c]
            else f"{short[c]} —".strip()
            for c in cells
        )
        for st in order
    }
    maps, x_right, y_grid, cell_w, widths, row_h, ph = layout(W, H)
    if n_sub and maps and ep.text_widths_mm([max(subs.values(), key=len)], 5.5)[0] > maps[0][2] + 4.5:
        n_sub, extra = 0, 3.5 + 1.0  # rule MS7a: the ranges do not fit under maps this small (they are in the caption)
        maps, x_right, y_grid, cell_w, widths, row_h, ph = layout(W, H)

    def shapes_ok(g):
        return all(1.8 <= pw / g[6] <= 3.5 for pw in g[4])

    if not shapes_ok((maps, x_right, y_grid, cell_w, widths, row_h, ph)):  # rule MS10: every time panel
        ok = [h for h in range(60, 301) if shapes_ok(layout(W, h))]
        ep.die(
            f"time panels would be {' and '.join(f'{pw:.0f} × {ph:.0f} mm ({pw / ph:.1f})' for pw in widths)}; "
            "keep width:height 1.8–3.5 with "
            + (f"height_mm {spans_text(ok)} at width_mm {W:g}" if ok else "another width_mm or grid")
            + " (rule MS10)"
        )
    fig = plt.figure(figsize=(W * MM, H * MM))
    vmax = max(ep.interp_peak(c, info, sphere) for c in centers)  # cubic overshoot must not saturate
    is_legacy = spec.get("style") == "legacy"
    for i, (st, (mx, my, ms_)) in enumerate(zip(order, maps)):
        sub = subs[st] if n_sub else ""  # rule MS7a
        framed_map(
            fig,
            W,
            H,
            mx,
            my,
            ms_,
            centers[st] * shown[st],
            info,
            sphere,
            vmax,
            col[st],
            identity["names"][st],
            sub,
            spec.get("cmap", "RdBu_r"),
            legacy=is_legacy,
        )
    amp = max(np.abs(x[:, w]).max() for x, _ in cells.values()) * 1.08
    gmax = max(x[:, w].std(0).max() for x, _ in cells.values()) * 1.10
    # fixed ranges let separate figures (e.g. Go K5 vs NoGo K4) share one y scale; never clip the data
    if "amp_uv" in spec:
        if spec["amp_uv"] < amp / 1.08:
            ep.die(f"amp_uv {spec['amp_uv']} clips the data (peak {amp / 1.08:.1f} µV)")
        amp = float(spec["amp_uv"])
    if "gfp_max_uv" in spec:
        if spec["gfp_max_uv"] < gmax / 1.10:
            ep.die(f"gfp_max_uv {spec['gfp_max_uv']} clips the GFP (peak {gmax / 1.10:.1f} µV)")
        gmax = float(spec["gfp_max_uv"])
    for r, row in enumerate(grid):
        for c_i, cell in enumerate(row):
            x = cells[cell][0]
            y0 = y_grid - (r + 1) * row_h - r * gap
            lab, low = labels[cell], lows[cell]
            gfp = x[:, w].std(0)
            bounds = [edges(t, a, b)[0] for a, b, _ in runs(lab)[1:]]  # rule MS2: same boundaries as the ribbon
            xx = x_right + c_i * (cell_w + cgap) + ylab
            for p, pw in zip(panels, widths):
                ax = mm_axes(fig, W, H, xx, y0 + rib + (1.0 if rib else 0), pw, ph)
                if p == "butterfly":
                    draw_butterfly(
                        ax, t, x[:, w], color=TRACE, **(BUTTERFLY_TRACE_LEGACY if is_legacy else BUTTERFLY_TRACE)
                    )
                    draw_gfp(ax, t, gfp, color=TRACE, **BUTTERFLY_GFP)
                    ax.set_ylim(-amp, amp)
                    ax.set_title(
                        cell, fontsize=7, fontweight="bold", pad=2.5
                    )  # rule MS7d: condition only, n in the caption
                    for b in bounds:
                        ax.axvline(b, color=SOFT, lw=0.5, ls=":", zorder=1)
                else:
                    draw_gfp(ax, t, gfp, color=TRACE, **(GFP_TRACE_LEGACY if is_legacy else GFP_TRACE))
                    for a, b, st in runs(lab):
                        xs, ys = under(t, gfp, a, b)
                        fill_kw = (
                            dict(
                                facecolor=col[st],
                                edgecolor=active_style.ink,
                                hatch=MICROSTATE_HATCHES[st % len(MICROSTATE_HATCHES)],
                                lw=0.35,
                                zorder=2,
                            )
                            if use_acc
                            else dict(color=col[st], lw=0, zorder=2)
                        )
                        ax.fill_between(xs, 0, ys, **fill_kw)
                    for a, b, v in runs(low.astype(int)):  # rule MS3: hatch under the curve only
                        if v:
                            xs, ys = under(t, gfp, a, b)
                            ax.fill_between(xs, 0, ys, facecolor="none", hatch="//////", ec="white", lw=0, zorder=2.5)
                    ax.set_ylim(0, gmax)
                    ax.set_title("GFP" if "butterfly" in panels else cell, fontsize=7, fontweight="bold", pad=2.5)
                for v in spec.get("vlines_ms") or []:
                    ax.axvline(v, color=TRACE, lw=0.6, ls="--", zorder=4)
                if c_i == 0 or len(panels) > 1:  # y label once per row of a grid (shared ranges)
                    ax.set_ylabel("Amplitude (µV)" if p == "butterfly" else "GFP (µV)", fontsize=7, labelpad=1)
                ax.tick_params(labelsize=6, length=2, pad=1.5)
                time_axis(ax, t[0], t[-1] + (t[1] - t[0]), labelled=False)
                if rib and p == "butterfly":  # rule MS7b: ribbon under the butterfly, labelled S1, S2, …
                    ax.tick_params(axis="x", labelbottom=False)
                    rax = mm_axes(fig, W, H, xx, y0, pw, rib)
                    step = t[1] - t[0]
                    for a, b, st in runs(lab):
                        x0, x1 = edges(t, a, b)
                        rect_kw = (
                            dict(
                                facecolor=col[st],
                                edgecolor=active_style.ink,
                                hatch=MICROSTATE_HATCHES[st % len(MICROSTATE_HATCHES)],
                                lw=0.35,
                            )
                            if use_acc
                            else dict(color=col[st], lw=0)
                        )
                        rax.add_patch(Rectangle((x0, 0), x1 - x0, 1, **rect_kw))
                        # Preserve the old labels for old specs; named/slide panels
                        # avoid repeating a state label already shown above its map.
                        label_with_maps = (
                            identity["source"] != "template state_names" and not ep.SLIDE_KEYS & spec.keys()
                        )
                        if (label_with_maps or "topo" not in blocks) and (t[b - 1] - t[a]) > 0.045 * (t[-1] - t[0]) * C:
                            rax.text(
                                (t[a] + t[b - 1] + step) / 2,
                                0.5,
                                identity["names"][st],
                                ha="center",
                                va="center",
                                fontsize=5.5,
                                color=ep.ink(col[st]),
                                fontweight="bold",
                                zorder=5,
                            )  # rule MS7b
                    hatch(rax, t, low, 0, 1)
                    for v in spec.get("vlines_ms") or []:
                        rax.axvline(v, color=TRACE, lw=0.6, ls="--", zorder=4)
                    rax.set_ylim(0, 1)
                    rax.set_yticks([])
                    for sp in ("left", "right", "top"):
                        rax.spines[sp].set_visible(False)
                    time_axis(rax, t[0], t[-1] + step, labelled=r == R - 1)
                elif r == R - 1:
                    ax.set_xlabel("Time (ms)", fontsize=7, labelpad=1)
                xx += pw + ylab
    stem = (
        f"{'-'.join(BLOCKS[b] for b in blocks)}_K{k}_{'-'.join(map(ep.safe, spec['conditions']))}"
        + ep.subset_part(spec, meta, ("groups",))
        + ("_by-group" if spec.get("per_group") else "")
    )  # rule O3
    extra = dict(
        **external_meta,
        state_names=identity["names"],
        state_identity_source=identity["source"],
        state_colors=col,
        colour_distinctness=ep.colour_check([col[s] for s in order], "state colours"),
        order_by_display=[int(s) for s in order],
        shown_sign=[int(shown[s]) for s in order],
        ranges_under_maps=bool(n_sub),
        labels_ms={
            c: [[float(t[a]), float(t[b - 1]), identity["names"][st]] for a, b, st in runs(l)]
            for c, l in labels.items()
        },
        **({"low_gfp_fraction": {c: float(v.mean()) for c, v in lows.items()}} if spec.get("hatch") else {}),
        **({"vlines_ms": spec["vlines_ms"]} if "vlines_ms" in spec else {}),
    )
    return (
        fig,
        stem,
        [tpath],
        dict(
            cells={c: n for c, (_, n) in cells.items()},
            spans={c: {identity["names"][s]: v for s, v in sp.items()} for c, sp in spans.items()},
            **extra,
        ),
    )


def identity_families(rows, threshold, sensitive=True):
    """Across K: a template joins the family whose founding template it matches best at r ≥ threshold and that its row
    has not used yet; otherwise it founds one (reference rule). r is signed, or |r| when the analysis ignored polarity
    (rule MS5); then sign[k, s] = −1 marks a template that is its family's map with the opposite sign, so it can be shown
    the same way. Returns (family, sign) per (k, state)."""
    reps, fam, sign = [], {}, {}
    for k, centers, order in rows:
        taken = set()
        for s in order:
            cand = []
            for i, rep in enumerate(reps):
                r = float(centers[s] @ rep)
                if i not in taken and (r if sensitive else abs(r)) >= threshold:
                    cand.append((r if sensitive else abs(r), i, 1 if r >= 0 else -1))
            if cand:
                _, f, sg = max(cand)
            else:
                reps.append(centers[s])
                f, sg = len(reps) - 1, 1
            taken.add(f)
            fam[k, s], sign[k, s] = f, sg
    return fam, sign


def data_signs(cells, labels, centers, w):
    """Polarity-insensitive templates (rule MS5): +1 or −1 per state, the sign under which the template matches the
    grand averages where that state is labelled, so the map is shown the way the butterfly shows the data."""
    total = np.zeros(len(centers))
    for c, (x, _) in cells.items():
        u = x[:, w].T - x[:, w].T.mean(1, keepdims=True)
        u = u / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        dots = u @ centers.T
        for s in range(len(centers)):
            total[s] += dots[labels[c] == s, s].sum()
    return np.where(total < 0, -1, 1)


def plot_by_k(spec, data, info, meta, ms, sphere):
    ks = spec["k"]
    w = window_mask(spec, ms)
    cells = cells_of(spec, data, meta)
    sens = spec.get("polarity", "sensitive") == "sensitive"
    rows, paths, identities = [], [], {}
    for k in ks:
        centers, p = load_templates(spec, k, info)
        labels = {
            c: segment(
                x[:, w],
                centers,
                info["sfreq"],
                spec.get("min_segment_ms", 30),
                sens,
                shortest_first=spec.get("segment_merge") == "shortest_first",
            )
            for c, (x, _) in cells.items()
        }
        identities[k] = state_identity(spec, k, longest_runs(labels, ms[w], k))
        rows.append((k, centers, identities[k]["order"]))
        paths.append(p)
    fam, sign = identity_families(rows, spec.get("identity_threshold", 0.9), sens)
    named = all(v["numbered"] for v in identities.values())  # ADR 0004: S numbers colour by-K as on every other figure
    if not named and max(fam.values()) >= len(IDENTITY_COLOURS):
        ep.die(f"{max(fam.values()) + 1} distinct templates but {len(IDENTITY_COLOURS)} identity colours")
    colour = {
        (k, st): identities[k]["colors"][st] if named else IDENTITY_COLOURS[fam[k, st]] for k, _, o in rows for st in o
    }
    W, H = ep.canvas_size(dict(width_mm=spec.get("width_mm", 180), height_mm=spec.get("height_mm", 110)))
    fig = plt.figure(figsize=(W * MM, H * MM))
    top, bottom, side, lab_w = 4.0, 3.0, 4.0, 14.0
    extra = 5.0  # mm: state label above each map + spacing
    s = min((W - 2 * side - lab_w) / (max(ks) * 1.18), (H - top - bottom) / len(ks) - extra)
    vmax = max(ep.interp_peak(v, info, sphere) for _, c, _ in rows for v in c)
    pad = (H - top - bottom - len(ks) * (s + extra)) / 2  # rows centred vertically on the fixed canvas
    for r, (k, centers, order) in enumerate(rows):
        y = H - top - pad - r * (s + extra) - 3.5 - s
        fig.text(side / W, (y + s / 2) / H, f"K = {k}", fontsize=7.5, fontweight="bold", va="center")
        for i, st in enumerate(order):
            framed_map(
                fig,
                W,
                H,
                side + lab_w + i * s * 1.18,
                y,
                s,
                centers[st] * sign[k, st],
                info,
                sphere,
                vmax,
                colour[k, st],
                identities[k]["names"][st],
                "",
                spec.get("cmap", "RdBu_r"),
            )
    rng = f"{ks[0]}-{ks[-1]}" if len(ks) > 1 and ks == list(range(ks[0], ks[-1] + 1)) else "-".join(map(str, ks))
    stem = f"topo-by-K_K{rng}" + ep.subset_part(spec, meta)  # rule O3: numbering depends on the conditions and groups
    return (
        fig,
        stem,
        paths,
        dict(
            state_names_by_k={f"K{k}": v["names"] for k, v in identities.items()},
            families={f"K{k}": [fam[k, s] for s in o] for k, _, o in rows},
            shown_sign={f"K{k}": [sign[k, s] for s in o] for k, _, o in rows},
            colour_source="state_names S numbers" if named else "identity families",
            colour_distinctness=ep.colour_check(sorted(set(colour.values())), "identity colours"),
        ),
    )


def span_key(name):
    """Sort state names by their S number ('S2-N2' -> 2); unnumbered names keep their text order after them."""
    m = re.match(r"^S(\d+)", name)
    return (0, int(m.group(1)), "") if m else (1, 0, name)


def caption(spec, meta, out, paths, facts):
    """Caption facts: what the whole figure shares, then one entry per panel row, named by its title (microstate figures
    carry no panel letters)."""
    k = meta["contract"]
    L = [
        f"# Caption facts for {out.name}",
        "",
        "## Whole figure",
        "",
        "- Templates: "
        + (f"{spec['templates_source']} " if spec.get("templates_source") else "")
        + f"({', '.join(p.name for p in paths)}); K = {spec['k']}",
        "- Groups: " + ", ".join(f"{g} (n = {len(v)})" for g, v in meta["ids"].items()),
    ]
    if facts.get("state_names"):
        L.append(
            "- State identities: " + ", ".join(facts["state_names"]) + "; source: " + facts["state_identity_source"]
        )
    if spec.get("exclude"):
        L.append("- Excluded: " + ep.excluded(spec))
    L.append(
        f"- Grand average: each subject's condition average, subjects weighted equally; {ep.baseline_filter_text(k, ', ')}"
        + (f", reference: {spec['reference']}" if spec.get("reference") else "")
        + " (identical in every panel, rule S1)"
    )
    if spec.get("flat_channels"):
        L.append(
            f"- Flat channels kept (spec flat_channels, e.g. the reference electrode): {', '.join(spec['flat_channels'])}"
        )
    if facts.get("label_mode") == "external":
        L.append(
            f"- Segmentation: external microstate label sequences from {Path(facts['labels_file']).name}"
            + (f" ({facts['labels_source']})" if facts.get("labels_source") else "")
            + f"; md5 {facts['labels_md5']}; window {spec.get('window_ms', [0, 800])} ms"
            + (f", time-locked to {spec['time_locked_to']}" if spec.get("time_locked_to") else "")
        )
    else:
        L.append(
            f"- Segmentation: each sample of the grand average (average reference, unit norm) gets the template with the "
            f"highest {'signed' if spec.get('polarity', 'sensitive') == 'sensitive' else 'absolute'} spatial correlation; "
            f"runs shorter than {spec.get('min_segment_ms', 30)} ms take the better-fitting neighbour; window "
            f"{spec.get('window_ms', [0, 800])} ms"
            + (f", time-locked to {spec['time_locked_to']}" if spec.get("time_locked_to") else "")
        )
    if "segmentation" in facts:
        L.append("- State segmentation: " + facts["segmentation"])
    if "spans" in facts and "butterfly" in spec.get("blocks", ["topo", "butterfly", "ribbon"]):
        L.append(
            "- Butterfly panels: thin lines = every channel of the grand average, thick line = GFP (standard deviation "
            "across channels); the figure carries no text label for it (user rule, 2026-09-29)"
        )
    if "low_gfp_fraction" in facts:
        L.append("- Hatched: GFP below the 95th percentile of the same average's pre-stimulus GFP")
    if "vlines_ms" in facts:
        L.append(
            f"- Dashed vertical lines at {', '.join(map(str, facts['vlines_ms']))} ms (marked times, not results)."
        )
    if facts.get("colour_source") == "state_names S numbers":
        L.append(
            "- Colours: by the S number in each templates file's state_names (the house state palette, as on the "
            "states figures)"
        )
    elif "spans" not in facts:
        r = "signed r" if spec.get("polarity", "sensitive") == "sensitive" else "|r|"
        L.append(
            f"- Colours: one per template identity across K ({r} ≥ {spec.get('identity_threshold', 0.9)} with the "
            "family's first template); numbers within a row by median latency"
        )
    L.append(
        f"- Maps: templates after average reference and unit norm (unitless), symmetric colour scale, no electrode "
        f"marks; MNE {mne.__version__}"
    )
    if spec.get("polarity", "sensitive") == "insensitive":
        L.append(
            "- Polarity ignored (as in the analysis): "
            + (
                "each map is shown with the sign that matches the grand averages where its state occurs"
                if "spans" in facts
                else "maps count as one template at |r| ≥ the threshold; each map is shown with the sign "
                "of its family's first template"
            )
        )
    if any(not m["channel_order"].startswith("by name") for m in facts["templates_meta"]):
        L.append("- Template channels: no channel names stored; columns assumed to follow the data's channel order")
    L += ["", "## Panels (no letters; by title)", ""]
    if "spans" in facts:
        for c, sp in facts["spans"].items():
            runs_ = "; ".join(
                f"{s} {round(a)}–{round(b)} ms" for s, (a, b) in sorted(sp.items(), key=lambda x: span_key(x[0]))
            )
            L.append(
                f"- {c}: n = {facts['cells'][c]}; longest run per state (boundaries half-way between samples): {runs_}"
                + (f"; hatched {facts['low_gfp_fraction'][c]:.0%} of the window" if "low_gfp_fraction" in facts else "")
            )
    else:
        L += [
            f"- K = {kk}: {len(fam)} templates, numbered S1–S{len(fam)}"
            for kk, fam in ((key[1:], v) for key, v in facts["families"].items())
        ]
    Path(f"{out}_caption.md").write_text("\n".join(L) + "\n", encoding="utf8")


def template_meta(path, explicit_ch_names=None):
    """Rule MS1 provenance: content digest of a template file and how its channels were matched."""
    named = path.suffix == ".npz" and "ch_names" in np.load(path, allow_pickle=False)
    if named:
        order_desc = "by name (ch_names in the file)"
    elif explicit_ch_names is not None:
        order_desc = "by name (explicit template_ch_names in spec)"
    else:
        order_desc = "by name"
    return dict(
        file=str(path),
        md5=hashlib.md5(path.read_bytes()).hexdigest(),
        channel_order=order_desc,
    )


def load_info_only(data_path):
    """Read EEG channel coordinates (MNE Info) from one .fif file under data_path (file or folder)."""
    p = Path(data_path)
    if not p.exists():
        ep.die(f"data path not found: {p}")
    fif = (
        p
        if p.is_file()
        else next((f for pat in ("*-ave.fif", "*-epo.fif", "*.fif") for f in sorted(p.rglob(pat))), None)
    )
    if fif is None:
        ep.die(f"no MNE .fif file found under {p} for electrode positions")
    proof = ep.provenance.capture([fif])
    if fif.name.endswith("-ave.fif"):
        inst = mne.read_evokeds(fif, verbose="error")[0]
    elif fif.name.endswith("-epo.fif"):
        inst = mne.read_epochs(fif, preload=False, verbose="error")
    else:
        try:
            inst = mne.read_evokeds(fif, verbose="error")[0]
        except Exception:
            inst = mne.read_epochs(fif, preload=False, verbose="error")
    # Pick channels in metadata only: lazy Epochs cannot reorder unloaded data.
    picks = mne.pick_types(inst.info, meg=False, eeg=True, exclude=[])
    if not len(picks):
        ep.die(f"{fif}: no EEG channels available for template positions")
    info = mne.pick_info(inst.info, picks, copy=True)
    meta = dict(
        inputs=[[str(fif), fif.stat().st_size, fif.stat().st_mtime_ns]],
        ids={},
        nave={},
        contract=dict(montage_source=str(fif), n_channels=len(info.ch_names)),
        provenance_inputs=proof,
    )
    return info, meta


def framed_compare_map(fig, W, H, x, y, s, vec, info, sphere, vmax, colour, sub, cmap, ls="-", lw=0.6, sub_colour=SOFT):
    ax = mm_axes(fig, W, H, x, y, s, s)
    im, cn = mne.viz.plot_topomap(
        vec,
        info,
        axes=ax,
        show=False,
        cmap=cmap,
        vlim=(-vmax, vmax),
        contours=4,
        sensors=False,
        extrapolate=ep.TOPO["extrapolate"],
        image_interp=ep.TOPO["image_interp"],
        sphere=sphere,
    )
    if cn is not None and hasattr(cn, "levels"):
        try:
            cn.set_edgecolor("black")
            cn.set_linewidth(0.3)
            if hasattr(cn, "set_linestyle"):
                cn.set_linestyle(["dashed" if float(lv) < 0 else "solid" for lv in cn.levels])
        except Exception:
            pass
    x0, x1, y0, y1 = *ax.get_xlim(), *ax.get_ylim()
    ax.set_xlim(x0 - 0.08 * (x1 - x0), x1 + 0.08 * (x1 - x0))
    ax.set_ylim(y0 - 0.08 * (y1 - y0), y1 + 0.08 * (y1 - y0))
    ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec="#94a3b8", lw=lw, ls=ls, clip_on=False))
    ax.add_patch(Rectangle((0.25, 1.01), 0.50, 0.045, transform=ax.transAxes, fc=colour, ec="none", clip_on=False))
    if sub:
        ax.text(
            0.5,
            -0.06,
            sub,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=5.5,
            color=sub_colour,
            fontweight="bold" if ls == "--" else "normal",
        )
    return ax


def plot_compare(spec, info, sphere):
    """Compare several same-K template sets row by row, matched 1-to-1 against the reference row."""
    k = spec["k"]
    rows_spec = spec["rows"]
    sens = spec.get("polarity", "sensitive") == "sensitive"
    thresh = float(spec.get("match_threshold", 0.8))
    state_labels = spec.get("state_labels") or [f"S{i + 1}" for i in range(k)]
    ref_idx = next((i for i, r in enumerate(rows_spec) if r.get("reference")), 0)

    # Load reference row first to lock exact channel subset
    ref_raw, ref_path, info = load_template_matrix(
        rows_spec[ref_idx]["templates"],
        k,
        info,
        key=rows_spec[ref_idx].get("key"),
        allow_subset=True,
        explicit_ch_names=rows_spec[ref_idx].get("template_ch_names") or spec.get("template_ch_names"),
    )
    sphere = ep.common_sphere(info)
    loaded = []
    paths = []
    seen_paths = set()
    for idx, r in enumerate(rows_spec):
        if idx == ref_idx:
            mat, p = ref_raw, ref_path
        else:
            mat, p, _ = load_template_matrix(
                r["templates"],
                k,
                info,
                key=r.get("key"),
                allow_subset=False,
                explicit_ch_names=r.get("template_ch_names") or spec.get("template_ch_names"),
            )
        if p not in seen_paths:
            seen_paths.add(p)
            paths.append(p)
        loaded.append((r, mat))

    # Match each row 1-to-1 against reference row via Hungarian assignment
    matched_rows = []
    facts_rows = []
    for idx, (r, mat) in enumerate(loaded):
        opp = int(((mat @ mat.T) < -0.7).sum() // 2)
        if idx == ref_idx:
            ord_mat = mat
            rs = [1.0] * k
            signs = [1] * k
        else:
            corr = mat @ ref_raw.T
            score = corr if sens else np.abs(corr)
            ri, ci = linear_sum_assignment(-score)
            order = [int(ri[list(ci).index(b)]) for b in range(k)]
            raw_r = [float(corr[order[b], b]) for b in range(k)]
            if sens:
                signs = [1] * k
                rs = raw_r
                ord_mat = mat[order]
            else:
                signs = [1 if rv >= 0 else -1 for rv in raw_r]
                rs = [abs(rv) for rv in raw_r]
                ord_mat = mat[order] * np.array(signs)[:, None]
        mean_r = float(np.mean(rs))
        matched_rows.append(
            dict(spec=r, mat=ord_mat, rs=rs, signs=signs, is_ref=(idx == ref_idx), mean_r=mean_r, opp=opp)
        )
        facts_rows.append(
            dict(
                label=r["label"],
                is_reference=(idx == ref_idx),
                mean_r=round(mean_r, 4),
                per_state_r=[round(v, 4) for v in rs],
                shown_sign=signs,
                opposite_pairs=opp,
                **({"key": r["key"]} if r.get("key") else {}),
            )
        )

    n_rows = len(matched_rows)
    div_after = spec.get("divider_after")
    W_req = spec.get("width_mm", 180)
    # Auto-size height generously enough so maps and subtitles never crowd
    default_h = min(230, max(72, int(round(12 + n_rows * 22.5 + (4.5 if div_after is not None else 0)))))
    W, H = ep.canvas_size(dict(width_mm=W_req, height_mm=spec.get("height_mm", default_h)))

    top, bottom, side = 8.0, 4.0, 4.0
    sub_h = 5.0  # mm reserved below each map for r label + vertical spacing
    div_gap = 4.5 if div_after is not None else 0.0
    # Measure label column width safely from row labels & subtitles
    label_texts = [r["spec"]["label"] for r in matched_rows] + [
        (r["spec"].get("sublabel") or ("Reference" if r["is_ref"] else f"mean r = {r['mean_r']:.2f}, opp = {r['opp']}"))
        for r in matched_rows
    ]
    lab_w = max(34.0, min(58.0, ep.text_widths_mm(label_texts, 6.8)[0] + 5.0))
    col_area = W - 2 * side - lab_w
    s_by_w = col_area / (k * 1.24 - 0.24)
    s_by_h = (H - top - bottom - div_gap) / n_rows - sub_h
    s = min(MAP_MAX_MM, s_by_w, s_by_h)
    if s < 10.0:
        ep.die(f"compare maps would be {s:.1f} mm (< 10 mm); increase height_mm or width_mm, or split rows")
    step_x = s * 1.24
    x0 = side + lab_w + (col_area - (k * step_x - 0.24 * s)) / 2.0
    total_h = n_rows * (s + sub_h) + div_gap
    y_start = H - top - (H - top - bottom - total_h) / 2.0

    fig = plt.figure(figsize=(W * MM, H * MM))
    vmax = max(ep.interp_peak(v, info, sphere) for row in matched_rows for v in row["mat"])
    cmap = spec.get("cmap", "RdBu_r")

    # Column state headers
    for c_i, sl in enumerate(state_labels):
        cx = x0 + c_i * step_x + s / 2.0
        fig.text(
            cx / W,
            (y_start + 2.2) / H,
            sl,
            ha="center",
            va="bottom",
            fontsize=7.0,
            fontweight="bold",
            color=STATE_COLOURS[c_i % len(STATE_COLOURS)],
        )

    # Draw each row
    for r_i, row in enumerate(matched_rows):
        extra_div = div_gap if (div_after is not None and r_i > div_after) else 0.0
        y_map = y_start - r_i * (s + sub_h) - extra_div - s
        y_mid = y_map + s / 2.0
        # Row label & subtitle
        fig.text(
            side / W,
            (y_mid + 1.6) / H,
            row["spec"]["label"],
            ha="left",
            va="center",
            fontsize=6.8,
            fontweight="bold",
            color=STATE_COLOURS[0] if row["is_ref"] else TRACE,
        )
        sub_txt = row["spec"].get("sublabel") or (
            "Reference" if row["is_ref"] else f"mean r = {row['mean_r']:.2f}  (opp {row['opp']})"
        )
        fig.text(side / W, (y_mid - 2.0) / H, sub_txt, ha="left", va="center", fontsize=5.5, color=SOFT)

        for c_i in range(k):
            rv = row["rs"][c_i]
            base_col = STATE_COLOURS[c_i % len(STATE_COLOURS)]
            if row["is_ref"]:
                ec, ls, lw, sub, sc = base_col, "-", 1.3, "ref", SOFT
            elif sens and rv < 0:
                ec, ls, lw, sub, sc = "#C92A2A", "--", 1.3, f"inv {rv:+.2f}", "#C92A2A"
            elif rv >= thresh:
                ec, ls, lw, sub, sc = base_col, "-", 1.2, f"r={rv:+.2f}", TRACE
            else:
                ec, ls, lw, sub, sc = "#8C959F", "-", 0.9, f"r={rv:+.2f}", SOFT
            framed_compare_map(
                fig,
                W,
                H,
                x0 + c_i * step_x,
                y_map,
                s,
                row["mat"][c_i],
                info,
                sphere,
                vmax,
                ec,
                sub,
                cmap,
                ls=ls,
                lw=lw,
                sub_colour=sc,
            )

        if div_after is not None and r_i == div_after:
            y_div = y_map - sub_h - div_gap / 2.0 + 1.0
            fig.lines.append(
                plt.Line2D(
                    [side / W, (W - side) / W],
                    [y_div / H, y_div / H],
                    transform=fig.transFigure,
                    color="#9CA3AF",
                    lw=0.7,
                    ls=":",
                )
            )

    cname = ep.safe(spec.get("compare_name") or "rows")
    stem = f"topo-compare_K{k}_{cname}"
    facts = dict(
        compare_rows=facts_rows,
        state_labels=state_labels,
        match_threshold=thresh,
        reference_row=rows_spec[ref_idx]["label"],
        colour_distinctness=ep.colour_check([STATE_COLOURS[i % len(STATE_COLOURS)] for i in range(k)], "state colours"),
    )
    return fig, stem, paths, facts


def caption_compare(spec, meta, out, paths, facts):
    sens = spec.get("polarity", "sensitive") == "sensitive"
    metric = "signed spatial correlation r" if sens else "absolute spatial correlation |r|"
    L = [
        f"# Caption facts for {out.name}",
        "",
        "## Whole figure",
        "",
        f"- Templates compared: {len(facts['compare_rows'])} rows at K = {spec['k']} "
        + (f"({spec['templates_source']}; " if spec.get("templates_source") else "(")
        + f"{', '.join(p.name for p in paths)})",
        f"- Reference row: {facts['reference_row']} (columns: {', '.join(facts['state_labels'])})",
        f"- Matching: 1-to-1 Hungarian assignment maximising {metric} against the reference row; "
        f"state colour frame for r ≥ {facts['match_threshold']:.2f}, grey frame for 0 ≤ r < {facts['match_threshold']:.2f}"
        + (
            ", red dashed frame ('inv') for inverted polarity r < 0"
            if sens
            else ", maps flipped to reference sign for display"
        ),
        f"- Maps: average-referenced unit-norm templates on a shared symmetric colour scale, no electrode marks; "
        f"electrode coordinates from {Path(meta['contract']['montage_source']).name}; MNE {mne.__version__}",
        "",
        "## Rows",
        "",
    ]
    for r in facts["compare_rows"]:
        per = ", ".join(f"{sl} {rv:+.2f}" for sl, rv in zip(facts["state_labels"], r["per_state_r"]))
        L.append(f"- {r['label']}: mean r = {r['mean_r']:.3f}, opposite pairs = {r['opposite_pairs']} ({per})")
    Path(f"{out}_caption.md").write_text("\n".join(L) + "\n", encoding="utf8")


def plot(spec):
    check(spec)
    ep.provenance.use_digest_index(ep.out_root(spec) / ".cache")
    try:
        spec, slide = ep.slide_setup(spec, SLIDE_MIN_PT)
        plt.rcParams.update(ep.STYLE)
        if spec.get("style") == "legacy":
            plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
        else:
            from brainplot._house import register_bundled_fonts

            register_bundled_fonts()
        is_legacy = spec.get("style") == "legacy"
        active_style = None if is_legacy else resolve_active_style(spec.get("style"))
        rc_ov = style_rc_overrides(active_style) if (active_style is not None and active_style.tone != "cool") else {}
        fig_type = spec.get("figure", "states")
        with plt.rc_context(rc_ov):
            if fig_type == "compare":
                info, meta = load_info_only(spec["data"])
                meta["provenance_inputs"].update(ep.input_proof(spec))
                meta["provenance_inputs"].update(
                    ep.provenance.capture([Path(__file__), *(Path(row["templates"]) for row in spec["rows"])])
                )
                sphere = ep.common_sphere(info)
                fig, stem, paths, facts = plot_compare(spec, info, sphere)
            else:
                data, times, info, meta = ep.load(spec)
                ks = spec["k"] if isinstance(spec["k"], list) else [spec["k"]]
                template_paths = [Path(str(spec["templates"]).format(k=k)) for k in ks]
                extra_inputs = [Path(__file__), *template_paths]
                if spec.get("labels"):
                    extra_inputs.append(Path(spec["labels"]))
                meta["provenance_inputs"].update(ep.provenance.capture(extra_inputs))
                ms = times * 1000
                sphere = ep.common_sphere(info)
                draw = plot_states if fig_type == "states" else plot_by_k
                fig, stem, paths, facts = draw(spec, data, info, meta, ms, sphere)
        out = ep.versioned(ep.out_root(spec) / "microstate", stem)  # rules O1–O3
        facts["layout_issues"] = ep.report_layout(fig, out.name)  # rule QA 1, in code
        written = ep.save_figure(fig, out, slide, formats=spec.get("formats"), style=spec.get("style"))  # rule T5
        facts["slide"] = slide
        plt.close(fig)
        facts["templates_meta"] = [template_meta(p, explicit_ch_names=spec.get("template_ch_names")) for p in paths]
        if fig_type == "compare":
            caption_compare(spec, meta, out, paths, facts)
        else:
            if "spans" in facts:
                if facts.get("label_mode") == "external":
                    facts["segmentation"] = (
                        f"external microstate labels from {Path(facts['labels_file']).name}"
                        + (f" ({facts['labels_source']})" if facts.get("labels_source") else "")
                        + " (not re-segmented or merged by microstate_plot.py)"
                    )
                else:
                    facts["segmentation"] = (
                        f"back-fit of the templates to the drawn grand average by microstate_plot.py, "
                        f"min_segment_ms = {spec.get('min_segment_ms', 30)}; not the analysis's own labels"
                    )
            caption(spec, meta, out, paths, facts)
        Path(f"{out}_run.json").write_text(
            json.dumps(
                dict(
                    spec=spec,
                    templates=[str(p) for p in paths],
                    **facts,
                    inputs=meta["inputs"],
                    ids=meta["ids"],
                    nave=meta["nave"],
                    contract=meta["contract"],
                    code_md5={
                        f.name: hashlib.md5(f.read_bytes()).hexdigest() for f in (Path(__file__), Path(ep.__file__))
                    },
                    time_semantics="labels_ms: centres of each run's first and last sample; spans (and every drawn boundary): "
                    "half-way between samples (rule MS2)",
                    size_mm=list(fig.get_size_inches() / MM),
                    versions=dict(mne=mne.__version__, matplotlib=matplotlib.__version__),
                    qa="PENDING: the agent records the visual QA result here after checking the PNG",
                ),
                indent=1,
                ensure_ascii=False,
                default=float,
                allow_nan=False,
            ),
            encoding="utf8",
        )  # strict JSON
        if meta.get("provenance_inputs"):
            ep.provenance.seal(out, meta["provenance_inputs"], formats=list(written.keys()))
        ep.archive(out)  # rule O2: older versions move only now that this one is complete
        print("wrote", f"{out}." + "/.".join(written.keys()))
        return out
    finally:
        ep.provenance.flush_digest_index()


def read_microstate_spec(path):
    """Like ep.read_spec, plus resolves relative 'templates' in compare 'rows' and relative 'labels'."""
    p = Path(path)
    spec = ep.read_spec(p)
    if isinstance(spec.get("labels"), str) and not Path(spec["labels"]).is_absolute():
        spec["labels"] = str((p.parent / spec["labels"]).resolve())
    if isinstance(spec.get("rows"), list):
        for r in spec["rows"]:
            if isinstance(r, dict) and isinstance(r.get("templates"), str) and not Path(r["templates"]).is_absolute():
                r["templates"] = str((p.parent / r["templates"]).resolve())
    return spec


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("usage: brainplot microstate <spec.json>")
        sys.exit(0 if args else 2)
    if len(args) != 2 or args[0] != "plot":
        ep.die("usage: brainplot microstate <spec.json>")
    plot(read_microstate_spec(args[1]))
