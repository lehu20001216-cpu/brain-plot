"""Cluster-permutation result module for brain-plot (agent guide references/cluster.md).

    brainplot cluster <spec.json>

Reads a saved MNE spatio-temporal cluster run and draws one figure per test: a channel × time raster of the test
statistic (only significant samples coloured by default) on the left, the µV-difference topomaps in a 2-column grid
on the right. Raster rows are grouped left / midline / right (or kept in file order). Draws only — it never computes a
test, threshold or p-value; the only computed number is the µV mean difference. Outputs go to
brain_plot_<data folder>/cluster/ next to the data folder, versioned (rules O1–O3).
"""

import csv
import hashlib
import json
import re
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy import stats

import brainplot._spec.erp as ep
from brainplot import _export as export_utils
from brainplot._house import CLUSTER_CMAP
from brainplot._inputs import uniform_centers
from brainplot._render.spectral import draw_cluster_raster as draw_raster
from brainplot._render.topomap import draw_topomap
from brainplot._style import resolve_active_style, style_rc_overrides
from brainplot._tokens import STYLE_ALIASES, TOKEN_PRESETS

REQUIRED = {"data", "tests"}
OPTIONAL = {
    "labels",
    "color",
    "display",
    "topo",
    "topo_bin_ms",
    "channel_order",
    "width_mm",
    "height_mm",
    "time_locked_to",
    "claim",
    "layout",
    "polarity",
    "waves_channels",
    "peak_window_ms",
    "waves_xlim",
    "sig_marker",
    "style",
    "formats",
}
SIG_SHAPES = {"dots": "white dots", "stars": "pale yellow stars"}  # sig_marker -> caption word


def check_spec(spec):
    keys = set(spec)
    if REQUIRED - keys:
        ep.die(f"spec is missing required keys: {sorted(REQUIRED - keys)}")
    if keys - REQUIRED - OPTIONAL:
        ep.die(f"unsupported spec keys {sorted(keys - REQUIRED - OPTIONAL)} (see references/spec.md)")
    if (
        "style" in spec
        and spec["style"] != "legacy"
        and spec["style"] not in TOKEN_PRESETS
        and spec["style"] not in STYLE_ALIASES
    ):
        ep.die(f"style must be 'legacy' or one of {sorted(TOKEN_PRESETS)} (got {spec['style']!r})")
    if "formats" in spec:
        try:
            export_utils.validate_formats(spec["formats"])
        except ValueError as exc:
            ep.die(str(exc))
    if not (isinstance(spec["data"], str) and spec["data"].strip()):
        ep.die("data must be the path of the cluster run folder (the one holding time_axis.csv); give it as a string")
    tests = spec["tests"]
    if not (isinstance(tests, list) and tests and all(isinstance(t, str) and t.strip() for t in tests)):
        ep.die("tests must be a non-empty list of test folder names; list at least one folder under the run folder")
    if len(set(tests)) != len(tests):
        ep.die(f"tests must not repeat (got {tests!r}); name each test folder once")
    if "labels" in spec:
        lab = spec["labels"]
        if not (isinstance(lab, dict) and all(isinstance(k, str) and isinstance(v, str) for k, v in lab.items())):
            ep.die("labels must be a {test folder name: column title} mapping of strings")
    if spec.get("color", "stat") not in ("stat", "uv"):
        ep.die(
            f"color must be 'stat' or 'uv' (got {spec['color']!r}); use 'stat' for the test statistic or 'uv' for the µV difference"
        )
    if spec.get("display", "masked") not in ("masked", "contour"):
        ep.die(
            f"display must be 'masked' or 'contour' (got {spec['display']!r}); 'masked' colours only significant samples"
        )
    if spec.get("topo", "bins") not in ("bins", "clusters"):
        ep.die(f"topo must be 'bins' or 'clusters' (got {spec['topo']!r}); 'bins' draws fixed time bins")
    if "topo_bin_ms" in spec and not (isinstance(spec["topo_bin_ms"], (int, float)) and spec["topo_bin_ms"] > 0):
        ep.die(f"topo_bin_ms must be a positive number of ms (got {spec['topo_bin_ms']!r})")
    if spec.get("channel_order", "lmr") not in ("lmr", "file"):
        ep.die(
            f"channel_order must be 'lmr' or 'file' (got {spec['channel_order']!r}); 'lmr' orders the raster rows "
            "left / midline / right, 'file' keeps the result-file order"
        )
    layout = spec.get("layout", "columns")
    if layout not in ("columns", "waves"):
        ep.die(
            f"layout must be 'columns' or 'waves' (got {spec['layout']!r}); 'columns' draws one figure with a "
            "column per test (at most 3), 'waves' one figure per test with a condition waveform panel per significant "
            "cluster; the 'side' and 'maps' layouts were removed"
        )
    if spec.get("sig_marker", "dots") not in SIG_SHAPES:
        ep.die(
            f"sig_marker must be 'dots' or 'stars' (got {spec['sig_marker']!r}); 'dots' white dots (default), "
            "'stars' pale yellow stars (as in the MNE / paper reference figure)"
        )
    default_polarity = "negative_up" if spec.get("style") == "legacy" else ep.ERP_POLARITY
    if spec.get("polarity", default_polarity) not in ("positive_up", "negative_up"):
        ep.die("polarity must be 'positive_up' or 'negative_up'")
    if "waves_channels" in spec:
        wc = spec["waves_channels"]
        as_list = isinstance(wc, list) and wc and all(ep.text(c) for c in wc)
        as_map = (
            isinstance(wc, dict)
            and wc
            and all(ep.text(k) and isinstance(v, list) and v and all(ep.text(c) for c in v) for k, v in wc.items())
        )
        if not (as_list or as_map):
            ep.die(
                "waves_channels must be a non-empty list of channel names (used for every cluster), or a "
                '{"<test slug>/<cluster id>": [names]} mapping of non-empty name lists; fix the value'
            )
        for names in [wc] if as_list else list(wc.values()):
            dup = [n for n in dict.fromkeys(names) if names.count(n) > 1]
            if dup:
                ep.die(
                    f"waves_channels lists {', '.join(dup)} more than once in one list; name each channel once, "
                    "a repeat weights the mean and the CI"
                )
    if "peak_window_ms" in spec:
        pw = spec["peak_window_ms"]
        if not (
            isinstance(pw, (list, tuple))
            and len(pw) == 2
            and all(isinstance(x, (int, float)) for x in pw)
            and pw[0] < pw[1]
        ):
            ep.die(f"peak_window_ms must be [lo, hi] with lo < hi in ms (got {pw!r}); give two numbers, lo first")
    if spec.get("waves_xlim", "epoch") not in ("epoch", "window"):
        ep.die(
            f'waves_xlim must be "epoch" or "window" (got {spec["waves_xlim"]!r}); "epoch" draws the whole '
            'evoked time axis, "window" only the tested range'
        )
    if layout == "columns":
        if spec.get("channel_order", "lmr") != "lmr":
            ep.die('layout "columns" splits the raster by hemisphere; set channel_order to "lmr"')
        if len(tests) > 3:
            ep.die(f'layout "columns" draws one column per test; it holds at most 3 tests (got {len(tests)})')
    for key in ("width_mm", "height_mm"):
        if key in spec and not (isinstance(spec[key], (int, float)) and spec[key] > 0):
            ep.die(f"{key} must be a positive number of mm (got {spec[key]!r})")
    for key in ("time_locked_to", "claim"):
        if key in spec and not ep.text(spec[key]):
            ep.die(f"{key} must be a non-empty string")


def read_csv(path):
    """Header and rows of a CSV file (a header-only file gives no rows but keeps its header)."""
    with open(path, newline="", encoding="utf8") as fh:
        reader = csv.DictReader(fh)
        return reader.fieldnames or [], list(reader)


def require_columns(path, cols, header):
    missing = [c for c in cols if c not in header]
    if missing:
        ep.die(f"{path.name} is missing the column(s) {missing}; it needs {list(cols)}")


def group_for(kind, slug, groups):
    """Subjects of a test per kind: pooled -> all, one group -> the group named as a _-token of the slug, else none."""
    if kind == "condition_pooled":
        return None, True
    if kind == "condition_group":
        tokens = set(slug.lower().split("_"))
        matches = [g for g in groups if isinstance(g, str) and g.lower() in tokens]
        if len(matches) != 1:
            ep.die(
                f"test {slug}: kind condition_group needs exactly one group from {groups} named as a '_'-separated "
                f"token of the slug (found {matches}); rename the test or fix run_metadata groups"
            )
        return matches[0], True
    return None, False


def _validate_binary_mask(raw_mask, label):
    """Validate that a mask array is boolean or strictly binary {0, 1} with no NaNs."""
    if raw_mask.dtype == bool:
        return raw_mask
    if np.issubdtype(raw_mask.dtype, np.floating) and np.isnan(raw_mask).any():
        ep.die(f"{label} contains NaN")
    if not np.isin(raw_mask, [0, 1]).all():
        ep.die(f"{label} must be boolean or binary 0/1")
    return raw_mask.astype(bool)


def read_run(spec):
    """Read the run folder and every named test folder into one internal form."""
    run_dir = Path(spec["data"])
    if not run_dir.is_dir():
        ep.die(
            f"run folder {run_dir} does not exist; set data to the folder holding time_axis.csv, channel_order.csv "
            "and run_metadata.json"
        )
    ta_path, ch_path = run_dir / "time_axis.csv", run_dir / "channel_order.csv"
    for p in (ta_path, ch_path, run_dir / "run_metadata.json"):
        if not p.exists():
            ep.die(
                f"{p} is missing; the run folder needs time_axis.csv, channel_order.csv, run_metadata.json and "
                "input_manifest.csv"
            )
    header, rows = read_csv(ta_path)
    require_columns(ta_path, ("time_index", "time_ms"), header)
    if not rows:
        ep.die("time_axis.csv has no rows")
    try:
        t_idx = [int(r["time_index"]) for r in rows]
        times_ms = np.array([float(r["time_ms"]) for r in rows], dtype=float)
    except ValueError as exc:
        ep.die(f"time_axis.csv has invalid numeric value: {exc}")
    if t_idx != list(range(len(rows))):
        ep.die("time_axis.csv time_index must be consecutive 0..N-1 in file order")
    if len(times_ms) > 1 and not np.all(np.diff(times_ms) > 0):
        ep.die("time_axis.csv time_ms must be strictly increasing")
    try:
        uniform_centers(times_ms, name="time_axis.csv time_ms", unit="ms")
    except ValueError as exc:
        ep.die(str(exc))
    header, rows = read_csv(ch_path)
    require_columns(ch_path, ("channel_index", "channel"), header)
    if not rows:
        ep.die("channel_order.csv has no rows")
    try:
        c_idx = [int(r["channel_index"]) for r in rows]
    except ValueError as exc:
        ep.die(f"channel_order.csv has invalid channel_index: {exc}")
    if c_idx != list(range(len(rows))):
        ep.die("channel_order.csv channel_index must be consecutive 0..N-1 in file order")
    ch_names = [r["channel"].strip() for r in rows]
    if any(not c for c in ch_names) or len(set(ch_names)) != len(ch_names):
        ep.die("channel_order.csv channel names must be non-empty and unique")
    meta = json.loads((run_dir / "run_metadata.json").read_text(encoding="utf8"))
    for key in ("groups", "conditions", "difference_definition"):
        if key not in meta:
            ep.die(
                f"run_metadata.json is missing the key {key!r}; it needs groups, conditions and difference_definition"
            )
    n_t, n_ch = len(times_ms), len(ch_names)
    labels = spec.get("labels", {})
    tests = []
    for slug in spec["tests"]:
        folder = run_dir / slug
        if not folder.is_dir():
            avail = sorted(p.name for p in run_dir.iterdir() if p.is_dir())
            ep.die(f"test folder {slug} not found under {run_dir}; available test folders: {avail}")
        for name in (
            "observed_statistic.npy",
            "significant_cluster_union_mask.npy",
            "test_metadata.json",
            "cluster_summary_significant.csv",
        ):
            if not (folder / name).exists():
                ep.die(f"test {slug}: {name} is missing from {folder}")
        tmeta = json.loads((folder / "test_metadata.json").read_text(encoding="utf8"))
        if tmeta.get("statistic") not in ("t", "F"):
            ep.die(f"test {slug}: test_metadata statistic must be 't' or 'F' (got {tmeta.get('statistic')!r})")
        stat = np.load(folder / "observed_statistic.npy", allow_pickle=False)
        raw_mask = np.load(folder / "significant_cluster_union_mask.npy", allow_pickle=False)
        if stat.shape != (n_t, n_ch) or raw_mask.shape != (n_t, n_ch):
            ep.die(
                f"test {slug}: observed_statistic {stat.shape} and mask {raw_mask.shape} must both be "
                f"(len(time_axis), len(channel_order)) = {(n_t, n_ch)}"
            )
        if not np.isfinite(stat).all():
            ep.die(f"test {slug}: observed_statistic.npy contains NaN or Inf values")
        mask = _validate_binary_mask(raw_mask, f"test {slug}: significant_cluster_union_mask.npy")
        cluster_masks = {}
        cm_path = folder / "cluster_masks.npz"
        if cm_path.exists():
            with np.load(cm_path, allow_pickle=False) as cm_npz:
                for k_cm in cm_npz.files:
                    arr_cm = cm_npz[k_cm]
                    if arr_cm.shape != (n_t, n_ch):
                        ep.die(f"test {slug}: cluster_masks.npz[{k_cm!r}] shape {arr_cm.shape} != {(n_t, n_ch)}")
                    try:
                        cid_int = int(k_cm)
                    except ValueError:
                        ep.die(f"test {slug}: cluster_masks.npz key {k_cm!r} must be an integer cluster_id")
                    cm_bool = _validate_binary_mask(arr_cm, f"test {slug}: cluster_masks.npz[{k_cm!r}]")
                    if np.any(cm_bool & ~mask):
                        ep.die(
                            f"test {slug}: cluster_masks.npz[{k_cm!r}] has True samples outside significant_cluster_union_mask.npy"
                        )
                    cluster_masks[cid_int] = cm_bool
        header, rows = read_csv(folder / "cluster_summary_significant.csv")
        require_columns(
            folder / "cluster_summary_significant.csv",
            ("cluster_id", "p_cluster", "time_start_ms", "time_end_ms", "channels"),
            header,
        )
        clusters = [
            dict(
                cluster_id=int(r["cluster_id"]),
                p_cluster=float(r["p_cluster"]),
                time_start_ms=float(r["time_start_ms"]),
                time_end_ms=float(r["time_end_ms"]),
                channels=[c.strip() for c in r["channels"].split(";") if c.strip()],
            )
            for r in rows
        ]
        c_ids = {cl["cluster_id"] for cl in clusters}
        if cluster_masks:
            extra_ids = set(cluster_masks) - c_ids
            missing_ids = c_ids - set(cluster_masks)
            if extra_ids or missing_ids:
                ep.die(
                    f"test {slug}: cluster_masks.npz IDs {sorted(cluster_masks)} do not match "
                    f"cluster_summary_significant.csv IDs {sorted(c_ids)}"
                )
        for cl in clusters:
            if not (0.0 <= cl["p_cluster"] <= 1.0):
                ep.die(f"test {slug}: cluster {cl['cluster_id']} has p_cluster={cl['p_cluster']} outside [0, 1]")
            if cl["time_start_ms"] > cl["time_end_ms"]:
                ep.die(f"test {slug}: cluster {cl['cluster_id']} has time_start_ms > time_end_ms")
        group, has_diff = group_for(tmeta.get("kind"), slug, meta["groups"])
        mask_scope = "per_cluster" if cluster_masks else "union_across_clusters"
        tests.append(
            dict(
                slug=slug,
                label=labels.get(slug, tmeta.get("name", slug)),
                meta=tmeta,
                stat=stat,
                mask=mask,
                cluster_masks=cluster_masks,
                mask_scope=mask_scope,
                clusters=clusters,
                group=group,
                has_diff=has_diff,
            )
        )
    if spec.get("color", "stat") == "uv" and spec.get("layout") != "waves":
        for t in tests:
            if not t["has_diff"]:
                kind = t["meta"].get("kind")
                ep.die(f'test {t["slug"]} (kind {kind}) has no single difference wave; use color "stat"')
    return dict(times_ms=times_ms, ch_names=ch_names, meta=meta, tests=tests)


def read_manifest(run_dir):
    """Rows of input_manifest.csv and the ancestor folder the file column is relative to."""
    path = run_dir / "input_manifest.csv"
    if not path.exists():
        ep.die(f"{path} is missing; the run folder needs input_manifest.csv")
    header, rows = read_csv(path)
    require_columns(path, ("group", "condition", "participant_id", "file", "nave"), header)
    if not rows:
        ep.die("input_manifest.csv has no rows; it lists the per-subject files the run used")
    first = rows[0]["file"]
    root = next((r for r in [run_dir] + list(run_dir.parents) if (r / first).exists()), None)
    if root is None:
        ep.die(
            f"cannot find the manifest root: no folder from {run_dir} up to its parents holds {first!r}; the file "
            "column must be relative to an ancestor folder of the run folder"
        )
    return rows, root


def picked_info(info, ch_names, source):
    """Channel order of the result files; a missing channel stops."""
    missing = [c for c in ch_names if c not in info.ch_names]
    if missing:
        ep.die(
            f"{source}: evoked file is missing channel(s) {missing}; the run's channel_order.csv names channels the "
            "file does not have"
        )
    return mne.pick_info(info, [info.ch_names.index(c) for c in ch_names])


def pairs_of(run, test, run_dir):
    """One test's difference wave pairing: the A/B condition names, the per-participant (file_a, file_b) pairs sorted
    by participant id, and the manifest root (shared by diff_uv and cluster_waves)."""
    meta = run["meta"]
    conds = meta["conditions"]
    m = re.match(r"^\s*(\S+)\s+minus\s+(\S+)", meta.get("difference_definition") or "")
    if not m:
        ep.die(
            f"cannot read run_metadata difference_definition {meta.get('difference_definition')!r}; it must read "
            "like 'NoGO minus GO'"
        )
    a, b = m.group(1), m.group(2)
    for c in (a, b):
        if c not in conds:
            ep.die(f"condition {c!r} from difference_definition is not one of run_metadata conditions {conds}")
    rows, root = read_manifest(run_dir)
    kind = test["meta"].get("kind")
    if kind == "condition_pooled":
        sel = rows
    elif kind == "condition_group":
        sel = [r for r in rows if r["group"] == test["group"]]
    else:
        ep.die(f'test {test["slug"]} (kind {kind}) has no single difference wave; use color "stat"')
    by_id = {}
    for r in sel:
        pid = r["participant_id"]
        cond = r["condition"]
        p_map = by_id.setdefault(pid, {})
        if cond in p_map:
            prev = p_map[cond]
            ep.die(
                f"duplicate input_manifest.csv entry for participant {pid!r}, condition {cond!r}: "
                f"{prev['file']!r} (group {prev['group']!r}) vs {r['file']!r} (group {r['group']!r})"
            )
        p_map[cond] = r
    ids = sorted(by_id)
    for pid in ids:
        if a not in by_id[pid] or b not in by_id[pid]:
            ep.die(
                f"participant {pid} is missing a {a!r} or {b!r} file in input_manifest.csv; both are needed for "
                f"{a} minus {b}"
            )
    return a, b, [(by_id[pid][a]["file"], by_id[pid][b]["file"]) for pid in ids], root


def read_single_evoked(path, condition=None, cache=None):
    """Read one Evoked from `path`; if multiple Evoked objects exist, match `condition` or fail loudly."""
    key = (str(Path(path).resolve()), condition)
    if cache is not None and key in cache:
        return cache[key]
    evs = mne.read_evokeds(path, verbose="error")
    if len(evs) == 1:
        ev = evs[0]
    elif condition is not None:
        matches = [ev for ev in evs if ev.comment == condition]
        if len(matches) == 1:
            ev = matches[0]
        else:
            comments = [ev.comment for ev in evs]
            ep.die(
                f"{path}: expected 1 Evoked (or unique comment matching {condition!r}), found {len(evs)}: {comments}"
            )
    else:
        comments = [ev.comment for ev in evs]
        ep.die(f"{path}: expected 1 Evoked (or unique comment matching {condition!r}), found {len(evs)}: {comments}")
    if cache is not None:
        cache[key] = ev
    return ev


def diff_uv(run, test, run_dir, cache=None):
    """Grand-average A − B µV difference (n_times, n_ch) for one test, the number of subjects and the topomap info."""
    cond_a, cond_b, pairs, root = pairs_of(run, test, run_dir)
    ch_names, times_ms = run["ch_names"], run["times_ms"]

    def sampled(ev, fname):
        """(n_ch, n_times) µV of `ev` at the run's channels and result times; stops on a mismatch."""
        missing = [c for c in ch_names if c not in ev.ch_names]
        if missing:
            ep.die(
                f"{fname}: evoked file is missing channel(s) {missing}; the run's channel_order.csv names channels "
                "the file does not have"
            )
        idx = [ev.ch_names.index(c) for c in ch_names]
        d = np.abs(ev.times[None, :] * 1000.0 - times_ms[:, None])
        worst, half = float(d.min(1).max()), 0.5 / ev.info["sfreq"] * 1000.0
        if worst > half:
            ep.die(
                f"{fname}: result times lie up to {worst:.3f} ms off the evoked samples (half a sample is "
                f"{half:.3f} ms at {ev.info['sfreq']:g} Hz); the result and the evoked files do not share a time "
                "base"
            )
        return ev.data[idx][:, d.argmin(1)] * 1e6

    total, n_subj, info = None, 0, None
    for file_a, file_b in pairs:
        ev_a = read_single_evoked(root / file_a, cond_a, cache=cache)
        ev_b = read_single_evoked(root / file_b, cond_b, cache=cache)
        if info is None:
            info = picked_info(ev_a.info, ch_names, file_a)
        diff = sampled(ev_a, file_a) - sampled(ev_b, file_b)  # µV
        total = diff if total is None else total + diff
        n_subj += 1
    return (total / n_subj).T, n_subj, info


def cluster_waves(run, test, run_dir, chans, cache=None):
    """Per cluster id in `chans` (the test's other clusters are not read): the grand average over subjects of condition
    A and of condition B (µV, mean over `chans[cluster id]`) on the evoked time axis, each with its 95 % CI. Returns the time axis in ms, a
    {cluster id: (mean_a, ci_a, mean_b, ci_b)} mapping (the ci values are half-widths) and the subject count."""
    cond_a, cond_b, pairs, root = pairs_of(run, test, run_dir)
    ch_names = run["ch_names"]
    want = list(dict.fromkeys(ch_names + [ch for sel in chans.values() for ch in sel]))
    ref = None
    acc = {cid: ([], []) for cid in chans}
    for file_a, file_b in pairs:
        ev_a = read_single_evoked(root / file_a, cond_a, cache=cache)
        ev_b = read_single_evoked(root / file_b, cond_b, cache=cache)
        for ev, fname in ((ev_a, file_a), (ev_b, file_b)):
            missing = [c for c in want if c not in ev.ch_names]
            if missing:
                ep.die(
                    f"{fname}: evoked file is missing channel(s) {missing}; the run's channel_order.csv names "
                    "channels the file does not have"
                )
            if ref is None:
                ref = ev.times
            elif not np.allclose(ev.times, ref):
                ep.die(
                    f"{fname}: its evoked time axis differs from the first file's; cluster waveforms need one "
                    "shared time axis"
                )
        for cid, sel in chans.items():
            ia = [ev_a.ch_names.index(ch) for ch in sel]
            ib = [ev_b.ch_names.index(ch) for ch in sel]
            acc[cid][0].append(ev_a.data[ia].mean(0) * 1e6)
            acc[cid][1].append(ev_b.data[ib].mean(0) * 1e6)
    n = len(pairs)
    half = stats.t.ppf(0.975, n - 1)
    waves = {}
    for cid, (va, vb) in acc.items():
        va, vb = np.array(va), np.array(vb)
        waves[cid] = (
            va.mean(0),
            half * va.std(0, ddof=1) / np.sqrt(n),
            vb.mean(0),
            half * vb.std(0, ddof=1) / np.sqrt(n),
        )
    return ref * 1000.0, waves, n


def first_info(run, run_dir):
    """Topomap info from the first manifest file (a run whose tests have no µV difference at all)."""
    rows, root = read_manifest(run_dir)
    ev = mne.read_evokeds(root / rows[0]["file"], verbose="error")[0]
    return picked_info(ev.info, run["ch_names"], rows[0]["file"])


def hemi_by_name(name):
    """Hemisphere group from the last character of a channel name, as MNE
    `make_1020_channel_selections(midline="12z")` reads it: ending in 1, 2 or z (lower-cased) is "Midline", another
    odd digit "Left", another even digit "Right"; None when the character is neither (the caller then uses the
    position rule)."""
    ch = name[-1].lower()
    if ch in "12z":
        return "Midline"
    if ch.isdigit():
        return "Left" if int(ch) % 2 else "Right"
    return None


def channel_rows(info, ch_names, mode, sphere):
    """Raster rows for one figure, top to bottom: (tick label of every other channel, channel index into `ch_names`
    (None on a blank separator row), group name).
    mode "file" keeps the result-file order with no groups; "lmr" groups left / midline / right by the channel name
    (MNE `make_1020_channel_selections(midline="12z")`: names ending in 1, 2 or z are Midline, other odd digits Left,
    other even digits Right; a name ending in neither falls back to |x| ≤ 0.1 × max|x| as midline) and sorts each
    group anterior → posterior; a blank row separates the groups."""
    if mode == "file":
        rows = [(ch_names[i] if i % 2 == 0 else None, i, None) for i in range(len(ch_names))]
        return rows
    from mne.channels.layout import _find_topomap_coords

    pos = _find_topomap_coords(info, picks=np.arange(len(info.ch_names)), sphere=sphere)
    x, y = pos[:, 0], pos[:, 1]
    tol = 0.1 * float(np.abs(x).max())
    by_name = {"Left": [], "Midline": [], "Right": []}
    for i in range(len(ch_names)):
        g = hemi_by_name(ch_names[i])
        if g is None:
            g = "Left" if x[i] < -tol else ("Right" if x[i] > tol else "Midline")
        by_name[g].append(i)
    groups = [(name, by_name[name]) for name in ("Left", "Midline", "Right")]
    rows = []
    for name, idx in groups:
        if not idx:
            continue
        if rows:
            rows.append((None, None, None))
        idx.sort(key=lambda i: -y[i])
        for k, i in enumerate(idx):
            rows.append((ch_names[i] if k % 2 == 0 else None, i, name))
    return rows


def write_run_json(out, spec, tests, layout_issues, size_mm, layout=None, extra=None):
    data = dict(
        spec=spec,
        tests=tests,
        layout_issues=layout_issues,
        code_md5=hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(mne=mne.__version__, matplotlib=matplotlib.__version__, numpy=np.__version__),
        size_mm=size_mm,
        qa="PENDING: the agent records the visual QA result here after checking the PNG",
    )
    if layout is not None:
        data["layout"] = layout
    if extra:
        data.update(extra)
    Path(f"{out}_run.json").write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf8")


def write_caption(out, spec, run, tests, waves=False):
    """Caption facts for one figure: the figure-level lines once, then the statistic (and µV-map) line of every test in
    order (the `waves` layout passes a single test). `waves`: the waves layout has no raster and its maps are the cluster
    windows."""
    display = spec.get("display", "masked")
    mode = (
        "only samples in significant clusters are coloured and outlined"
        if display == "masked"
        else "full map, significant samples outlined"
    )
    topo_mode = spec.get("topo", "bins")
    topo_txt = (
        f"{spec.get('topo_bin_ms', 100):g} ms bins" if topo_mode == "bins" else "one map per significant cluster window"
    )
    lines = [f"# Caption for {out.name}", ""]
    if waves:
        win = spec.get("peak_window_ms")
        map_txt = (
            f"µV difference over the user-given window {win[0]:g}–{win[1]:g} ms"
            if win
            else "µV difference over the peak window of each cluster (peak time of the summed |t| over the channels "
            "of the cluster ± 25 ms, clipped to the cluster window)"
        )
        lines += [
            f"- **Topomaps**: {map_txt}",
            f"- **Channel marker**: {SIG_SHAPES[spec.get('sig_marker', 'dots')]}: channels significant in at least half of the samples of the map "
            "window; black rings: the channels the waveforms average",
        ]
    else:
        shape = SIG_SHAPES[spec.get("sig_marker", "dots")]
        marker = (
            f"{shape}: channels significant in at least half of the samples of the map's time bin"
            if topo_mode == "bins"
            else f"{shape}: channels in a significant cluster within the map's time range"
        )
        lines += [f"- **Display**: {mode}", f"- **Topomaps**: {topo_txt}", f"- **Channel marker**: {marker}"]
    for test in tests:
        m = test["meta"]
        if test["clusters"]:
            cl = "; ".join(
                f"{c['cluster_id']} (p={c['p_cluster']:g}, {c['time_start_ms']:g}–{c['time_end_ms']:g} ms)"
                for c in test["clusters"]
            )
        else:
            cl = "no significant cluster"
        lines.append(
            f"- **{test['label']}**: statistic {m['statistic']} ({m['tail']}), cluster-forming threshold "
            f"{m['cluster_forming_threshold']:g}, {m['n_permutations']} permutations, cluster-level alpha "
            f"{m['cluster_level_alpha']:g}; significant clusters: {cl}"
        )
        if test["has_diff"]:
            lines.append(
                f"- **µV maps — {test['label']}**: {run['meta']['difference_definition']} (N = {test['n_subj']})"
            )
    if spec.get("claim"):
        lines.append(f"- **Claim**: {spec['claim']}")
    lines.append("")
    Path(f"{out}_caption.md").write_text("\n".join(lines), encoding="utf8")


def bins_of_times(times, step):
    """Half-open sample masks [a, a + step) of the result time axis (the last bin closed at the last sample)."""
    nbins = int(np.ceil((times[-1] - times[0]) / step))
    edges = times[0] + step * np.arange(nbins + 1)
    masks = []
    for i in range(nbins):
        m = (times >= edges[i] - 1e-3) & (times < edges[i + 1] - 1e-3)
        if i == nbins - 1:
            m |= times >= times[-1] - 1e-3
        if m.any():
            masks.append(m)
    return masks


def stem_ids(slugs):
    """Leading-digit id per slug for output file names: short enough to stay inside the Windows MAX_PATH limit, but
    unique — falls back to the full `ep.safe` names when a slug has no leading digits or two ids collide."""
    ids = []
    for s in slugs:
        m = re.match(r"\d+", s)
        ids.append(m.group(0) if m else None)
    if any(i is None for i in ids) or len(set(ids)) != len(ids):
        return [ep.safe(s) for s in slugs]
    return ids


MARK_FRAC = 0.5  # a bin marks a channel when it is significant in at least this fraction of the bin's samples


def waves_parts(n):
    """The waves layout's parts per figure: [(blocks, columns), …]. One block: one column; two to six: two columns;
    more: figures of 6 two-column blocks, the last one smaller with its own column count."""
    return [(min(6, n - i), 1 if n - i == 1 else 2) for i in range(0, n, 6)]


def maps_of(t, times, ch_names, topo_mode, bins, uv):
    """(vector, marked channels, time label) per topomap of one test: mean over each time bin, or over each significant
    cluster window. `uv` picks the µV difference where it exists, else the statistic. Marked channels: significant in at
    least half of the bin's samples, or the cluster's channels."""
    q = t["uv"] if uv else t["stat"]
    out = []
    if topo_mode == "bins":
        for m in bins:
            out.append((q[m].mean(0), t["mask"][m].mean(0) >= MARK_FRAC, f"{times[m][0]:.0f}–{times[m][-1]:.0f} ms"))
    else:
        for c in t["clusters"]:
            m = ep.sample_mask(times, c["time_start_ms"], c["time_end_ms"])
            out.append(
                (
                    q[m].mean(0),
                    np.array([ch in c["channels"] for ch in ch_names]),
                    f"{c['time_start_ms']:g}–{c['time_end_ms']:g} ms",
                )
            )
    return out


def cluster_peak(t, c, times, ch_names):
    """Peak time and peak window of one cluster: the sample in the cluster window where the summed |t| over the
    cluster's member mask (or channels) is largest, and that time ± 25 ms clipped to the cluster window."""
    m = ep.sample_mask(times, c["time_start_ms"], c["time_end_ms"])
    idx = [ch_names.index(ch) for ch in c["channels"]]
    cmask = (t.get("cluster_masks") or {}).get(c["cluster_id"])
    vals = np.abs(t["stat"][m][:, idx])
    if cmask is not None:
        sub_m = cmask[m][:, idx]
        if np.any(sub_m):
            vals = np.where(sub_m, vals, 0.0)
    score = vals.sum(1)
    peak = float(times[m][int(np.argmax(score))])
    return peak, max(peak - 25.0, float(c["time_start_ms"])), min(peak + 25.0, float(c["time_end_ms"]))


def recommend_channels(t, c, times, ch_names, k=6):
    """The cluster's channels with the largest summed |t| over the cluster window, descending (ties by channel order);
    at most `k` names."""
    m = ep.sample_mask(times, c["time_start_ms"], c["time_end_ms"])
    score = np.abs(t["stat"][m]).sum(0)
    return sorted(c["channels"], key=lambda ch: (-score[ch_names.index(ch)], ch_names.index(ch)))[:k]


def peak_map(t, c, times, ch_names, window=None):
    """One waves block's topomap: (µV vector, marked channels, label, (lo, hi), peak time). `window` (a [lo, hi] pair,
    e.g. spec peak_window_ms) replaces the computed peak window; the peak time is then None."""
    if window is None:
        peak, lo, hi = cluster_peak(t, c, times, ch_names)
        label = f"peak {peak:.0f} ms"
    else:
        lo, hi = float(window[0]), float(window[1])
        peak, label = None, f"{lo:g}–{hi:g} ms"
    m = ep.sample_mask(times, lo, hi)
    cmasks = t.get("cluster_masks") or {}
    mask_arr = cmasks.get(c["cluster_id"], t["mask"])
    return t["uv"][m].mean(0), mask_arr[m].mean(0) >= MARK_FRAC, label, (lo, hi), peak


def raster_limits(t, color, display):
    """(v, vmin, vmax, cmap name) of one test's raster: v is the colour half-range from the shown values, the colormap
    and limits follow the colour / the statistic (Reds for F, RdBu_r otherwise)."""
    values = t["uv"] if color == "uv" else t["stat"]
    sel = values[t["mask"]] if display == "masked" else values
    peak = float(np.abs(sel).max()) if sel.size else 0.0
    v = float(np.ceil(peak * 10) / 10) or 1.0
    if color == "stat" and t["meta"]["statistic"] == "F":
        return v, 0.0, v, CLUSTER_CMAP["F"]
    return v, -v, v, CLUSTER_CMAP["signed"]


def raster_array(t, rows, values):
    """(masked (n_rows, n_times) array, significance mask) of `values` for `rows` (label, channel index, group); blank
    separator rows stay NaN. `rows` is one hemisphere group of the `columns` raster."""
    arr = np.full((len(rows), values.shape[0]), np.nan)
    sig = np.zeros((len(rows), values.shape[0]), dtype=bool)
    for k, (_, i, _) in enumerate(rows):
        if i is not None:
            arr[k], sig[k] = values[:, i], t["mask"][:, i]
    return np.ma.masked_invalid(arr), sig


def colorbar(fig, rect_mm, im, ticks, title, W, H):
    """Colour bar for `im` in the [x, y, width, height] mm rectangle `rect_mm`; `ticks` are labelled, `title` sits above
    the bar."""
    cax = fig.add_axes([rect_mm[0] / W, rect_mm[1] / H, rect_mm[2] / W, rect_mm[3] / H])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{x:g}".replace("-", "−") for x in ticks])
    cb.ax.tick_params(labelsize=5, width=0.4, length=2)
    cb.ax.set_title(title, fontsize=6, pad=2)
    cb.outline.set_linewidth(0.4)
    return cb


def topo_limits(maps, has_uv, info, sphere, statistic="t"):
    """Shared topomap colour scale over `maps` (list of (vector, marked, label)): (vt, vmin, vmax, cmap, sensor peak,
    interpolated peak); RdBu_r ±vt for µV and t, Reds 0..vt for F (as raster_limits)."""
    sensor = max(float(np.abs(m[0]).max()) for m in maps)
    interp = max(ep.interp_peak(m[0], info, sphere) for m in maps)
    vt = float(np.ceil(max(sensor, interp) * 10) / 10) or 1.0
    cmap, lo, hi = ("Reds", 0.0, vt) if not has_uv and statistic == "F" else ("RdBu_r", -vt, vt)
    return vt, lo, hi, cmap, sensor, interp


SIG_MARKS = {
    "dots": dict(marker="o", markerfacecolor="white", markeredgecolor="black", markeredgewidth=0.25, markersize=1.2),
    # the star fill is the median colour of the reference figure (#F6E096); mne draws the contours at
    # markeredgewidth / 2, so both markers keep 0.25 and the contour width does not change with the marker
    "stars": dict(marker="*", markerfacecolor="#F6E096", markeredgecolor="black", markeredgewidth=0.25, markersize=3.6),
}


def marker_tag(spec):
    """File-name part for a non-default topomap marker; the default white dots keep the names unchanged."""
    return "" if spec.get("sig_marker", "dots") == "dots" else f"_marker-{spec['sig_marker']}"


def draw_map(fig, rect_mm, vec, marked, lab, cmap, lo, hi, info, sphere, W, H, ring=None, marker="dots"):
    """One topomap in the [x, y, width, height] mm rectangle `rect_mm` with its time label under it; `ring`, an array of
    (x, y) rows from `_find_topomap_coords`, marks the channels the waveforms average. `marker`: "dots" or "stars".
    Returns the image."""
    tax = fig.add_axes([rect_mm[0] / W, rect_mm[1] / H, rect_mm[2] / W, rect_mm[3] / H])
    im, _ = draw_topomap(
        vec,
        info,
        axes=tax,
        show=False,
        cmap=cmap,
        vlim=(lo, hi),
        contours=np.linspace(lo, hi, ep.TOPO["contours"] + 1),
        sensors=False,
        extrapolate=ep.TOPO["extrapolate"],
        image_interp=ep.TOPO["image_interp"],
        sphere=sphere,
        mask=marked,
        mask_params=SIG_MARKS[marker],
    )
    if ring is not None and len(ring):
        tax.plot(
            ring[:, 0],
            ring[:, 1],
            linestyle="none",
            marker="o",
            markerfacecolor="none",
            markeredgecolor="black",
            markeredgewidth=0.5,
            markersize=2.2,
            zorder=5,
        )
    tax.text(0.5, -0.05, lab, transform=tax.transAxes, ha="center", va="top", fontsize=5)
    return im


def row_label(label):
    """Topomap row label of the columns layout: drops "(N = …)" and wraps the ": "-split parts at 12 characters (N is
    in the raster column title)."""
    label = re.sub(r"\s*\(N\s*=\s*\d+\)", "", label)
    return "\n".join(line for part in label.split(": ", 1) for line in textwrap.wrap(part, 12))


def group_rows(rows):
    """The raster rows split into [(group name, rows)] at the blank separator rows (left / midline / right)."""
    groups = []
    for row in rows:
        if row[1] is None:
            continue
        if not groups or groups[-1][0] != row[2]:
            groups.append((row[2], []))
        groups[-1][1].append(row)
    return groups


def plot(spec):
    check_spec(spec)
    plt.rcParams.update(ep.STYLE)
    if spec.get("style") == "legacy":
        plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    else:
        from brainplot._house import register_bundled_fonts

        register_bundled_fonts()
    run = read_run(spec)
    times, ch_names, tests = run["times_ms"], run["ch_names"], run["tests"]
    run_dir = Path(spec["data"])
    color, display, topo_mode = spec.get("color", "stat"), spec.get("display", "masked"), spec.get("topo", "bins")
    step = float(spec.get("topo_bin_ms", 100))
    mode = spec.get("channel_order", "lmr")
    layout = spec.get("layout", "columns")

    if layout == "columns" and color == "stat" and len({t["meta"]["statistic"] for t in tests}) > 1:
        ep.die('layout "columns" shares one colour scale; tests mix t and F')

    chans_by_test, skipped = {}, []
    if layout == "waves":
        if "peak_window_ms" in spec:
            lo, hi = float(spec["peak_window_ms"][0]), float(spec["peak_window_ms"][1])
            if lo < times[0] - 1e-3 or hi > times[-1] + 1e-3:
                ep.die(
                    f'layout "waves": peak_window_ms [{lo:g}, {hi:g}] lies outside the result time axis '
                    f"{times[0]:g}–{times[-1]:g} ms; give a window inside it"
                )
            if not ep.sample_mask(times, lo, hi).any():
                ep.die(
                    f'layout "waves": peak_window_ms [{lo:g}, {hi:g}] holds no time sample; give a window '
                    "that contains at least one sample"
                )
        want = spec.get("waves_channels")
        drawable, missing = [], []
        for t in tests:
            kind = t["meta"].get("kind")
            if not t["has_diff"]:
                skipped.append({"test": t["slug"], "reason": f"no single difference wave (kind {kind})"})
            elif not t["clusters"]:
                skipped.append({"test": t["slug"], "reason": "no significant cluster"})
            else:
                drawable.append(t)
        for s in skipped:
            print(f"skipped {s['test']}: {s['reason']}")
        if not drawable:
            ep.die(
                'layout "waves": no test left to draw; skipped: '
                + "; ".join(f"{s['test']} ({s['reason']})" for s in skipped)
            )
        for t in drawable:
            per = {}
            for c in t["clusters"]:
                names = want if isinstance(want, list) else (want or {}).get(f"{t['slug']}/{c['cluster_id']}")
                if names:
                    per[c["cluster_id"]] = names
                else:
                    missing.append((t, c))
            chans_by_test[t["slug"]] = per
        if missing:
            ep.die(
                "\n".join(
                    f'layout "waves" needs waves_channels for {t["slug"]}/{c["cluster_id"]} '
                    f"(recommended: {', '.join(recommend_channels(t, c, times, ch_names))})"
                    for t, c in missing
                )
            )
        for t in drawable:
            for cid, names in chans_by_test[t["slug"]].items():
                unknown = [n for n in names if n not in ch_names]
                if unknown:
                    ep.die(f"waves_channels: unknown channel(s) {unknown} for {t['slug']}/{cid}")
        tests = drawable

    info = None
    evoked_cache = {}
    for t in tests:
        if t["has_diff"]:
            uv, n_subj, test_info = diff_uv(run, t, run_dir, cache=evoked_cache)
            t["uv"], t["n_subj"] = uv, n_subj
            if info is None:
                info = test_info
        else:
            t["uv"], t["n_subj"] = None, None
    if info is None:
        info = first_info(run, run_dir)
    sphere = ep.common_sphere(info)
    if layout == "waves":
        return plot_waves(spec, run, tests, info, sphere, chans_by_test, skipped, evoked_cache=evoked_cache)
    rows = channel_rows(info, ch_names, mode, sphere)

    bins = bins_of_times(times, step)
    has_uv_all = all(t["uv"] is not None for t in tests)
    for t in tests:
        t["maps"] = maps_of(t, times, ch_names, topo_mode, bins, has_uv_all)

    topo_part = f"bins{step:g}ms" if topo_mode == "bins" else "clusters"
    return [plot_columns(spec, run, tests, rows, info, sphere, color, display, topo_part)]


MAX_MM_PER_MS = (
    0.4  # a 0-1000 ms raster on a full slide is ~0.15 mm/ms; a 200 ms window at 180 mm (0.7) looked stretched
)


def stretch_notes(column_mm, times):
    """Advisory when a short time window is spread over a wide raster column (2026-11-15, state-window clusters)."""
    span = float(times[-1] - times[0])
    if span > 0 and column_mm / span > MAX_MM_PER_MS:
        return [
            f"raster column {column_mm:.0f} mm for {span:.0f} ms ({column_mm / span:.2f} mm/ms > {MAX_MM_PER_MS}): "
            f"rows look stretched; set width_mm near {span * MAX_MM_PER_MS + 34:.0f}"
        ]
    return []


def plot_columns(spec, run, tests, rows, info, sphere, color, display, topo_part):
    """The columns layout (card 2026-10-11): ONE figure, one column per test (three stacked hemisphere raster
    sub-panels, Left / Midline / Right) with a shared raster colour bar, then one row of topomaps per test with a shared
    map colour bar."""
    times = run["times_ms"]
    W = float(spec.get("width_mm", 180))
    n = len(tests)
    left_m, right_m, top_m = 20.0, 14.0, 12.0
    cw = (W - left_m - right_m - (n - 1) * 8.0) / n
    groups = group_rows(rows)
    h = 1.2 * max(len(gr) for _, gr in groups)
    sub_h = [h] * len(groups)
    raster_block = sum(sub_h) + 2.5 * (len(groups) - 1)

    rlims = [raster_limits(t, color, display) for t in tests]
    rv = max(lim[0] for lim in rlims)
    rcmap = rlims[0][3]
    rvmin, rvmax = (0.0, rv) if rcmap == "Reds" else (-rv, rv)
    stat_name = tests[0]["meta"]["statistic"] if color == "stat" else "µV"

    all_maps = [mp for t in tests for mp in t["maps"]]
    has_uv = all(t["uv"] is not None for t in tests)
    tlims = topo_limits(all_maps, has_uv, info, sphere, tests[0]["meta"]["statistic"]) if all_maps else None
    n_maps = max((len(t["maps"]) for t in tests), default=0)
    map_mm = min(20.0, (W - left_m - right_m - (n_maps - 1) * 2.0) / n_maps) if n_maps else 0.0

    H = (
        float(spec["height_mm"])
        if spec.get("height_mm")
        else top_m + raster_block + 10.0 + 6.0 + n * (map_mm + 11.0) + 4.0
    )
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    rc_ov = style_rc_overrides(active_style) if (active_style is not None and active_style.tone != "cool") else {}
    use_acc = bool(active_style is not None and active_style.accessible)
    with plt.rc_context(rc_ov):
        fig = plt.figure(figsize=(W * ep.MM, H * ep.MM))

        def rect(x, y_top, w, h):  # [x, y_top, w, h] mm from the top -> figure fractions (bottom origin)
            return [x / W, (H - y_top - h) / H, w / W, h / H]

        gtop, y = [], top_m
        for h in sub_h:
            gtop.append(y)
            y += h + 2.5

        axs = [
            [fig.add_axes(rect(left_m + c * (cw + 8.0), gtop[gi], cw, sub_h[gi])) for gi in range(len(groups))]
            for c in range(n)
        ]
        xt, labs, _ = ep.x_ticks(axs[0][-1], fig, times[0], times[-1], zero=True)

        cmap_obj = plt.get_cmap(rcmap).copy()
        cmap_obj.set_bad(
            active_style.facecolor if (active_style is not None and active_style.tone != "cool") else "white"
        )
        raster_im = None
        for c, t in enumerate(tests):
            values = t["uv"] if color == "uv" else t["stat"]
            for gi, (gname, grows) in enumerate(groups):
                ax = axs[c][gi]
                arr, sig = raster_array(t, grows, values)
                raster_im = draw_raster(ax, arr, sig, display, times, cmap_obj, rvmin, rvmax)
                if use_acc and np.any(sig):
                    if sig.shape[0] >= 2 and sig.shape[1] >= 2 and np.any(~sig):
                        ax.contour(
                            times,
                            np.arange(len(grows)),
                            sig.astype(float),
                            levels=[0.5],
                            colors=[active_style.ink],
                            linewidths=0.6,
                            zorder=4,
                        )
                    elif sig.shape[0] == 1:
                        row_sig = sig[0]
                        dt = float(np.median(np.diff(times))) if len(times) > 1 else 1.0
                        starts = np.flatnonzero(row_sig & ~np.r_[False, row_sig[:-1]])
                        ends = np.flatnonzero(row_sig & ~np.r_[row_sig[1:], False])
                        for s_i, e_i in zip(starts, ends):
                            x0 = float(times[s_i]) - 0.5 * dt
                            x1 = float(times[e_i]) + 0.5 * dt
                            ax.plot(
                                [x0, x1, x1, x0, x0],
                                [-0.45, -0.45, 0.45, 0.45, -0.45],
                                color=active_style.ink,
                                lw=0.6,
                                ls="--",
                                zorder=4,
                            )
                ax.set_yticks(np.arange(len(grows)))
                ax.set_yticklabels([lab or "" for lab, _, _ in grows], fontsize=5)
                ax.set_xticks(xt)
                ax.set_xticklabels(labs if gi == len(groups) - 1 else [])
                if gi == len(groups) - 1:
                    ax.set_xlabel("Time (ms)")
                if gi == 0:
                    ax.set_title(t["label"], fontsize=7)
                    ep.letter(ax, c, legacy=is_legacy)
                if c == 0:
                    yc = gtop[gi] + sub_h[gi] / 2.0
                    fig.text(
                        (left_m - 12.0) / W, (H - yc) / H, gname, rotation=90, ha="center", va="center", fontsize=6
                    )

        stat_disp = r"$\it{F}$" if stat_name == "F" else (r"$\it{t}$" if stat_name == "t" else stat_name)
        colorbar(
            fig,
            [W - right_m + 3.0, H - top_m - raster_block, 2.0, raster_block],
            raster_im,
            [0.0, rv] if rcmap == "Reds" else [-rv, 0.0, rv],
            stat_disp,
            W,
            H,
        )

        topo_top = top_m + raster_block + 10.0 + 6.0
        map_bar_im = None
        for r, t in enumerate(tests):
            y_top = topo_top + r * (map_mm + 11.0)
            if not t["maps"]:
                fig.text(
                    left_m / W,
                    (H - (y_top + map_mm / 2.0)) / H,
                    "no significant cluster",
                    ha="left",
                    va="center",
                    fontsize=5,
                )
                continue
            _vt, tlo, thi, tcmap = tlims[0], tlims[1], tlims[2], tlims[3]
            fig.text(
                (left_m - 2.0) / 2.0 / W,
                (H - (y_top + map_mm / 2.0)) / H,
                row_label(t["label"]),
                ha="center",
                va="center",
                multialignment="center",
                fontsize=6,
            )
            for k, (vec, marked, lab) in enumerate(t["maps"]):
                im = draw_map(
                    fig,
                    [left_m + k * (map_mm + 2.0), H - y_top - map_mm, map_mm, map_mm],
                    vec,
                    marked,
                    lab,
                    tcmap,
                    tlo,
                    thi,
                    info,
                    sphere,
                    W,
                    H,
                    marker=spec.get("sig_marker", "dots"),
                )
                map_bar_im = im
                if k == 0:
                    ep.letter(im.axes, n + r, legacy=is_legacy)
        if tlims:
            map_bar_h = (n - 1) * (map_mm + 11.0) + map_mm
            colorbar(
                fig,
                [W - right_m + 3.0, H - topo_top - map_bar_h, 2.0, map_bar_h],
                map_bar_im,
                [-tlims[0], 0.0, tlims[0]] if has_uv else [0.0, tlims[0]],
                "µV" if has_uv else stat_name,
                W,
                H,
            )

    topo_rec = (
        dict(v=tlims[0], vmin=tlims[1], vmax=tlims[2], cmap=tlims[3], sensor_max=tlims[4], interp_max=tlims[5])
        if tlims
        else None
    )
    records = {
        t["slug"]: dict(
            metadata=t["meta"],
            n_subjects=t["n_subj"],
            color_limits=dict(raster=dict(v=rv, vmin=rvmin, vmax=rvmax, cmap=rcmap), topo=topo_rec),
        )
        for t in tests
    }
    ids = stem_ids([t["slug"] for t in tests])
    stem = f"cluster_{color}-{display}_columns_t{'-t'.join(ids)}_topo-{topo_part}{marker_tag(spec)}"
    if spec.get("time_locked_to"):
        stem += f"_lock-{ep.safe(spec['time_locked_to'])}"
    out = ep.versioned(ep.out_root(spec) / "cluster", stem)
    notes = stretch_notes(cw, times)
    for x in notes:
        print(f"NOTE: layout ({out.name}): {x}")
    issues = ep.report_layout(fig, out.name, notes)
    export_utils.export_figure(fig, out, formats=spec.get("formats"), dpi=600, style=spec.get("style"))
    plt.close(fig)
    write_run_json(out, spec, records, issues, [W, H], layout="columns", extra=dict(layout_notes=notes))
    write_caption(out, spec, run, tests)
    ep.archive(out)
    print("wrote", f"{out}.png/.svg")
    return out


def plot_waves(spec, run, tests, info, sphere, chans, skipped, evoked_cache=None):
    """The waves layout (card 2026-10-11-v2): ONE figure per drawable test, one block per significant cluster — a
    µV-difference topomap at the cluster peak window (white: channels significant in >= half the samples, black rings:
    the user-chosen waveform channels) beside the two compared conditions' grand-average waveforms over `chans`
    (95 % CI bands, cluster window shaded gray). 1 block in one column, 2–6 in two; more split into `_partN` of 6."""
    from mne.channels.layout import _find_topomap_coords

    times = run["times_ms"]
    ch_names = run["ch_names"]
    run_dir = Path(spec["data"])
    W = float(spec.get("width_mm", 180))
    left_m, right_m, top_m, bottom_m, gap = 6.0, 6.0, 8.0, 18.0, 14.0
    peak_window = spec.get("peak_window_ms")
    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    default_polarity = "negative_up" if is_legacy else active_style.polarity
    negative_up = spec.get("polarity", default_polarity) == "negative_up"
    use_tone = active_style is not None and active_style.tone != "cool"
    rc_ov = style_rc_overrides(active_style) if use_tone else {}
    use_acc = bool(active_style is not None and active_style.accessible)
    wave_cols = (
        (active_style.colors[0], active_style.colors[1])
        if (active_style is not None and active_style.colors != ep.resolve_style("brain-paper").colors)
        else (ep.LANCET[0], ep.LANCET[1])
    )
    outs = []
    ids = stem_ids([x["slug"] for x in tests])
    for ti, t in enumerate(tests):
        a, b, _, _ = pairs_of(run, t, run_dir)
        tchans = chans[t["slug"]]
        tt, waves, _ = cluster_waves(run, t, run_dir, tchans, cache=evoked_cache)
        maps = [peak_map(t, c, times, ch_names, window=peak_window) for c in t["clusters"]]
        vt, tlo, thi, tcmap, sensor, interp = topo_limits(maps, True, info, sphere)
        lo = min(float((w[i] - w[i + 1]).min()) for w in waves.values() for i in (0, 2))
        hi = max(float((w[i] + w[i + 1]).max()) for w in waves.values() for i in (0, 2))
        pad = 0.05 * (hi - lo)
        ylo, yhi = lo - pad, hi + pad
        xlo, xhi = (tt[0], tt[-1]) if spec.get("waves_xlim", "epoch") == "epoch" else (times[0], times[-1])
        clusters_rec = [
            dict(
                cluster_id=c["cluster_id"],
                channels=c["channels"],
                time_start_ms=c["time_start_ms"],
                time_end_ms=c["time_end_ms"],
                peak_ms=maps[i][4],
                window_ms=list(maps[i][3]),
                waves_channels=tchans[c["cluster_id"]],
            )
            for i, c in enumerate(t["clusters"])
        ]
        parts = waves_parts(len(t["clusters"]))
        offset = 0
        for pi, (k, ncols) in enumerate(parts):
            if ncols == 1:
                map_mm, gap_x, pitch, col_w, cols_x = 26.0, 19.0, 26.0 + gap, W - right_m - left_m, [left_m]
            else:
                map_mm, gap_x, pitch = 20.0, 17.0, 20.0 + gap
                col_w = (W - left_m - right_m - 8.0) / 2
                cols_x = [left_m, left_m + col_w + 8.0]
            nrows = -(-k // ncols)
            H = float(spec["height_mm"]) if spec.get("height_mm") else top_m + nrows * pitch - gap + bottom_m
            with plt.rc_context(rc_ov):
                fig = plt.figure(figsize=(W * ep.MM, H * ep.MM))
                axes, geo = [], []
                for j in range(k):
                    r, cc = divmod(j, ncols)
                    y_top, map_x = top_m + r * pitch, cols_x[cc]
                    wave_x = map_x + map_mm + gap_x
                    axes.append(
                        fig.add_axes(
                            [wave_x / W, (H - y_top - map_mm) / H, (cols_x[cc] + col_w - wave_x) / W, map_mm / H]
                        )
                    )
                    geo.append((y_top, map_x))
                for ax in axes:
                    ax.set_xlim(xlo, xhi)
                xt, labs, _ = ep.x_ticks(axes[0], fig, xlo, xhi, zero=True)
                mark_step = max(1, len(tt) // 10)
                for j, ax in enumerate(axes):
                    y_top, map_x = geo[j]
                    c = t["clusters"][offset + j]
                    cid = c["cluster_id"]
                    mean_a, ci_a, mean_b, ci_b = waves[cid]
                    win_col = active_style.window_color if use_tone else "0.88"
                    zv_col = active_style.zero_v_color if use_tone else "0.5"
                    zh_col = active_style.zero_h_color if use_tone else "0.5"
                    ax.axvspan(c["time_start_ms"], c["time_end_ms"], color=win_col, lw=0, zorder=0)
                    ax.fill_between(tt, mean_a - ci_a, mean_a + ci_a, color=wave_cols[0], alpha=0.15, lw=0)
                    ax.fill_between(tt, mean_b - ci_b, mean_b + ci_b, color=wave_cols[1], alpha=0.15, lw=0)
                    line_a_kw = (
                        dict(color=wave_cols[0], lw=0.9, ls="-", marker="o", markevery=mark_step, ms=2.4, label=a)
                        if use_acc
                        else dict(color=wave_cols[0], lw=0.9, label=a)
                    )
                    line_b_kw = (
                        dict(color=wave_cols[1], lw=0.9, ls="--", marker="s", markevery=mark_step, ms=2.4, label=b)
                        if use_acc
                        else dict(color=wave_cols[1], lw=0.9, label=b)
                    )
                    ax.plot(tt, mean_a, **line_a_kw)
                    ax.plot(tt, mean_b, **line_b_kw)
                    ax.axvline(0.0, color=zv_col, lw=0.4, ls="--")
                    ax.axhline(0.0, color=zh_col, lw=0.4)
                    ax.set_ylim(ylo, yhi)
                    if negative_up:
                        ax.invert_yaxis()
                    ax.set_ylabel("µV")
                    ax.set_xticks(xt)
                    bottom = j + ncols >= k
                    ax.set_xticklabels(labs if bottom else [])
                    if bottom:
                        ax.set_xlabel("Time (ms)")
                    vec, marked, lab, _, _ = maps[offset + j]
                    ring = _find_topomap_coords(
                        info, picks=[info.ch_names.index(n) for n in tchans[cid]], sphere=sphere
                    )
                    im = draw_map(
                        fig,
                        [map_x, H - y_top - map_mm, map_mm, map_mm],
                        vec,
                        marked,
                        lab,
                        tcmap,
                        tlo,
                        thi,
                        info,
                        sphere,
                        W,
                        H,
                        ring=ring,
                        marker=spec.get("sig_marker", "dots"),
                    )
                    ep.letter(im.axes, j, legacy=is_legacy)
                    colorbar(
                        fig,
                        [map_x + map_mm + 1.5, H - y_top - 0.8 * map_mm, 1.6, 0.6 * map_mm],
                        im,
                        [-vt, 0.0, vt],
                        "µV",
                        W,
                        H,
                    )
                    ptxt = f"p = {c['p_cluster']:.3f}" if c["p_cluster"] >= 0.001 else "p < 0.001"
                    fig.text(
                        map_x / W,
                        (H - (y_top - 2.0)) / H,
                        f"Cluster {cid}: {c['time_start_ms']:g}–{c['time_end_ms']:g} ms, {ptxt}, "
                        f"{len(c['channels'])} channels",
                        ha="left",
                        va="bottom",
                        fontsize=6,
                    )
                handles = axes[0].get_legend_handles_labels()[0]
                fig.legend(
                    handles,
                    [a, b],
                    ncol=2,
                    frameon=False,
                    fontsize=5,
                    loc="upper center",
                    bbox_to_anchor=((W - right_m + left_m) / 2 / W, (bottom_m - 8.0) / H),
                )

            record = dict(
                metadata=t["meta"],
                n_subjects=t["n_subj"],
                topo=dict(v=vt, vmin=tlo, vmax=thi, cmap=tcmap, sensor_max=sensor, interp_max=interp),
                y_limits=[ylo, yhi],
                clusters=clusters_rec,
            )
            stem = f"cluster_waves_t{ids[ti]}" + (f"_part{pi + 1}" if len(parts) > 1 else "") + marker_tag(spec)
            if spec.get("time_locked_to"):
                stem += f"_lock-{ep.safe(spec['time_locked_to'])}"
            out = ep.versioned(ep.out_root(spec) / "cluster", stem)
            issues = ep.report_layout(fig, out.name)
            export_utils.export_figure(fig, out, formats=spec.get("formats"), dpi=600, style=spec.get("style"))
            plt.close(fig)
            write_run_json(
                out, spec, {t["slug"]: record}, issues, [W, H], layout="waves", extra={"waves_skipped": skipped}
            )
            write_caption(out, spec, run, [t], waves=True)
            with open(f"{out}_caption.md", "a", encoding="utf8") as fh:
                fh.write(
                    "Waveforms: mean over the user-chosen channels ("
                    + "; ".join(
                        f"Cluster {c['cluster_id']}: {', '.join(tchans[c['cluster_id']])}" for c in t["clusters"]
                    )
                    + "); bands = 95% CI across subjects (t, df = n − 1); gray = cluster window\n"
                )
                fh.write(
                    "The cluster is inferred as a whole (Sassenhagen & Draschkow 2019); channels, windows and "
                    "waveforms are descriptive, not a second test\n"
                )
            ep.archive(out)
            print("wrote", f"{out}.png/.svg")
            outs.append(out)
            offset += k
    return outs


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 3 or sys.argv[1] != "plot":
        ep.die("usage: brainplot cluster <spec.json>")
    plot(ep.read_spec(sys.argv[2]))
