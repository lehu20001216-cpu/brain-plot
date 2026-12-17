"""Time-frequency module for brain-plot (rules TF1…, docs/rules.md; agent guide references/tfr.md).

    brainplot tfr <spec.json>

Per-subject time-frequency averages of single-trial epochs -> group grand average -> one figure per group,
panels = conditions in a grid, ROI-mean TF maps, with optional windows and topomap rows.
"""

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import mne
import numpy as np

import brainplot._spec.erp as ep
from brainplot import _export as export_utils
from brainplot import _provenance as provenance
from brainplot._house import TFR_CMAP, TFR_HZ_TICKS, TFR_SHADING, TFR_ZERO
from brainplot._render.spectral import draw_tfr_mask_outline, draw_tfr_mesh
from brainplot._render.topomap import draw_topomap
from brainplot._style import resolve_active_style, style_rc_overrides
from brainplot._tokens import MICROSTATE_HATCHES, STYLE_ALIASES, TOKEN_PRESETS

BASELINE_MODES = ("logratio", "percent", "zscore", "ratio", "mean", "zlogratio")
BASELINE_UNITS = {
    "logratio": "dB",
    "percent": "%",
    "zscore": "z",
    "ratio": "ratio",
    "mean": "Δ power",
    "zlogratio": "z-log",
}

REQUIRED = {"data", "conditions", "channels", "measure"}
OPTIONAL = {
    "groups",
    "group_by",
    "exclude",
    "query",
    "grid",
    "freqs",
    "n_cycles",
    "decim",
    "baseline_ms",
    "baseline_mode",
    "xlim_ms",
    "windows",
    "cmap",
    "width_mm",
    "height_mm",
    "time_locked_to",
    "style",
    "formats",
    "differences",
    "sig_masks",
    "sensors",
    "show_names",
    "mask_params",
    "highlight_channels",
}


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
    ep.validate_topomap_sensor_spec(spec)
    if spec["measure"] not in ("power", "itc"):
        ep.die(f"measure must be 'power' or 'itc' (got {spec['measure']!r}); set measure to 'power' or 'itc'")
    if not isinstance(spec["channels"], list) or not spec["channels"]:
        ep.die("channels must be a non-empty list of channel names; provide at least one channel")
    if spec["measure"] == "itc" and {"baseline_ms", "baseline_mode"} & keys:
        ep.die("ITC has no baseline; remove baseline_ms and baseline_mode or use power")
    for key in ("xlim_ms", "baseline_ms"):
        if key in spec and not (isinstance(spec[key], list) and len(spec[key]) == 2):
            ep.die(f"{key} must be two numbers [start, end] in ms (got {spec[key]!r})")
    if "decim" in spec and not (isinstance(spec["decim"], int) and spec["decim"] >= 1):
        ep.die(f"decim must be a positive integer (got {spec['decim']!r})")
    if "grid" in spec:
        if not isinstance(spec["grid"], list) or not all(isinstance(r, list) for r in spec["grid"]):
            ep.die("grid must be a list of lists of condition keys")
        for r in spec["grid"]:
            for k in r:
                if k not in spec["conditions"]:
                    ep.die(
                        f"grid key {k!r} not found in conditions ({list(spec['conditions'])}); use valid condition keys in grid"
                    )
    if "windows" in spec:
        if not isinstance(spec["windows"], list):
            ep.die("windows must be a list of window dicts")
        for w in spec["windows"]:
            req_w = {"name", "fmin", "fmax", "tmin_ms", "tmax_ms"}
            if req_w - set(w):
                ep.die(f"window is missing keys: {sorted(req_w - set(w))}")
            if w["fmin"] >= w["fmax"]:
                ep.die(
                    f"window {w.get('name')!r} has fmin >= fmax ({w['fmin']} >= {w['fmax']}); fmin must be less than fmax"
                )
            if w["tmin_ms"] >= w["tmax_ms"]:
                ep.die(
                    f"window {w.get('name')!r} has tmin_ms >= tmax_ms ({w['tmin_ms']} >= {w['tmax_ms']}); tmin_ms must be less than tmax_ms"
                )
        names = [w["name"] for w in spec["windows"]]
        if len(set(names)) != len(names):
            ep.die(f"window names must be unique (got {names!r})")
    if spec.get("baseline_mode", "logratio") not in BASELINE_MODES:
        ep.die(f"baseline_mode {spec['baseline_mode']!r} is not supported: choose one of {list(BASELINE_MODES)}")
    differences = spec.get("differences", [])
    if not isinstance(differences, list):
        ep.die("differences must be a list of [cond_a, cond_b] pairs")
    seen_diffs = set()
    for pair in differences:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or pair[0] == pair[1]
            or not all(isinstance(c, str) and c in spec["conditions"] for c in pair)
        ):
            ep.die('differences must list distinct condition pairs from conditions, e.g. [["NoGO", "GO"]]')
        if tuple(pair) in seen_diffs:
            ep.die(f"differences contains a repeated pair: {pair}")
        seen_diffs.add(tuple(pair))
    if "sig_masks" in spec:
        sm = spec["sig_masks"]
        if not isinstance(sm, dict) or not all(
            isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in sm.items()
        ):
            ep.die("sig_masks must be a {panel_key: path_to_npy_or_npz} mapping")
    if len(set(spec["channels"])) != len(spec["channels"]):
        ep.die(
            f"channels must not repeat (got {spec['channels']!r}); a repeated channel gets double weight in the ROI mean"
        )
    if "grid" in spec:
        flat = [k for r in spec["grid"] for k in r]
        if not spec["grid"] or any(not r for r in spec["grid"]) or sorted(flat) != sorted(spec["conditions"]):
            ep.die(
                f"grid must list every condition exactly once with no empty rows (got {spec['grid']!r}, "
                f"conditions {list(spec['conditions'])})"
            )


def get_freqs(spec):
    freqs_spec = spec.get("freqs", {"fmin": 3, "fmax": 40, "n": 30})
    if isinstance(freqs_spec, dict):
        fmin = float(freqs_spec.get("fmin", 3))
        fmax = float(freqs_spec.get("fmax", 40))
        n = int(freqs_spec.get("n", 30))
        return np.geomspace(fmin, fmax, n)
    return np.array(freqs_spec, dtype=float)


def get_n_cycles(spec, freqs):
    n_cycles_spec = spec.get("n_cycles", "freqs/2")
    if n_cycles_spec == "freqs/2":
        return freqs / 2.0, freqs[0] / 2.0
    val = float(n_cycles_spec)
    return val, val


def _load_sig_mask(path_str, spec, n_freqs, n_times_full, t_mask, label):
    """Load and strictly validate a precomputed binary significance mask (.npy or .npz)."""
    p = Path(path_str)
    if not p.is_absolute() and hasattr(spec, "source_path"):
        cand = (Path(spec.source_path).parent / p).resolve()
        if cand.exists():
            p = cand
    if not p.exists():
        ep.die(f"sig_masks[{label!r}]: file not found: {p}")
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            if "mask" in z.files:
                raw = z["mask"]
            elif len(z.files) == 1:
                raw = z[z.files[0]]
            else:
                ep.die(f"sig_masks[{label!r}]: .npz must contain key 'mask' or a single array (got {z.files})")
    else:
        raw = np.load(p, allow_pickle=False)
    arr = np.asarray(raw)
    if arr.dtype != bool:
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            ep.die(f"sig_masks[{label!r}]: contains NaN or Inf")
        if not np.isin(arr, [0, 1]).all():
            ep.die(f"sig_masks[{label!r}]: must be boolean or binary 0/1")
        arr = arr.astype(bool)
    n_times_plot = int(t_mask.sum())
    if arr.shape == (n_freqs, n_times_plot):
        return arr
    if arr.shape == (n_freqs, n_times_full):
        return arr[:, t_mask]
    ep.die(
        f"sig_masks[{label!r}]: shape {arr.shape} must match (n_freqs, n_times_plot)={(n_freqs, n_times_plot)} "
        f"or (n_freqs, n_times)={(n_freqs, n_times_full)}"
    )


def load_and_compute(spec):
    check_spec(spec)
    provenance.use_digest_index(ep.out_root(spec) / ".cache")
    groups, _ = ep.select_files(spec)
    first_unit = next(iter(groups.values()))[0]
    first_file = ep.unit_files(first_unit)[0]

    try:
        ep_test = ep.read_epochs_any(first_file, preload=False, verbose="error")
    except Exception as e:
        ep.die(f"cannot read epochs file {first_file}: {e}")

    info = ep_test.info
    missing = [ch for ch in spec["channels"] if ch not in info.ch_names]
    if missing:
        ep.die(f"channels {missing} not in data channels ({info.ch_names}); choose channels present in the data")

    freqs = get_freqs(spec)
    n_cycles, _ = get_n_cycles(spec, freqs)
    # half the longest wavelet MNE actually convolves with (±5 sigma, sigma = n_cycles / (2 pi f))
    sfreq = info["sfreq"]
    edge_ms = (
        max((len(w) - 1) / 2.0 for w in mne.time_frequency.morlet(sfreq, freqs, n_cycles=n_cycles)) / sfreq * 1000.0
    )

    epoch_tmin_ms = ep_test.times[0] * 1000.0
    epoch_tmax_ms = ep_test.times[-1] * 1000.0
    valid_tmin_ms = epoch_tmin_ms + edge_ms
    valid_tmax_ms = epoch_tmax_ms - edge_ms

    xlim_ms = spec.get("xlim_ms", [-500, 1500])
    lo, hi = float(xlim_ms[0]), float(xlim_ms[1])
    tol = 1e-3

    baseline_ms = [float(x) for x in spec.get("baseline_ms", [-500, -200])]
    b_mode = spec.get("baseline_mode", "logratio")
    spans = {"xlim_ms": (lo, hi)} | ({"baseline_ms": tuple(baseline_ms)} if spec["measure"] == "power" else {})
    for key, (a, b) in spans.items():  # rule TF2
        if a >= b:
            ep.die(f"{key} start ({a:g} ms) must be less than its end ({b:g} ms)")
        if a < valid_tmin_ms - tol or b > valid_tmax_ms + tol:
            ep.die(
                f"{key} [{a:g}, {b:g}] ms reaches into the edge zone (valid {valid_tmin_ms:g} to {valid_tmax_ms:g} ms: "
                f"half the longest wavelet, {edge_ms:g} ms, from each epoch end); widen the epochs or adjust "
                f"{key}/freqs/n_cycles"
            )

    for w in spec.get("windows", []):
        if (
            w["fmin"] < freqs[0] - 1e-6
            or w["fmax"] > freqs[-1] + 1e-6
            or w["tmin_ms"] < lo - tol
            or w["tmax_ms"] > hi + tol
        ):
            ep.die(
                f"window {w.get('name')!r} ({w['fmin']}–{w['fmax']} Hz, {w['tmin_ms']}–{w['tmax_ms']} ms) outside freqs ({freqs[0]:g}–{freqs[-1]:g} Hz) or xlim_ms ({lo:g}–{hi:g} ms); adjust window bounds to stay inside freqs and xlim_ms"
            )

    n_cycles_label = spec.get("n_cycles", "freqs/2")
    n_cycles_label = n_cycles_label if isinstance(n_cycles_label, str) else float(n_cycles_label)
    decim = spec.get("decim")
    if decim is None:
        decim = max(1, int(round(info["sfreq"] / 100.0)))
    t_out_ms = ep_test.times[:: int(decim)] * 1000.0  # compute_tfr keeps every decim-th sample
    for w in spec.get("windows", []):
        n_f = int(((freqs >= w["fmin"] - 1e-6) & (freqs <= w["fmax"] + 1e-6)).sum())
        n_t = int(((t_out_ms >= w["tmin_ms"] - 1e-3) & (t_out_ms <= w["tmax_ms"] + 1e-3)).sum())
        if n_f == 0 or n_t == 0:
            ep.die(
                f"window {w['name']!r} ({w['fmin']:g}–{w['fmax']:g} Hz, {w['tmin_ms']:g}–{w['tmax_ms']:g} ms) contains "
                f"{n_f} frequency bins and {n_t} time samples; widen it or change freqs/decim"
            )

    tf_dict = {
        "cache_version": 2,
        "freqs": freqs.tolist(),
        "n_cycles": n_cycles_label,
        "decim": int(decim),
        "query": spec.get("query"),
        "conditions": list(spec["conditions"]),
    }
    param_hash = hashlib.sha256(json.dumps(tf_dict, sort_keys=True).encode()).hexdigest()[:24]
    cache_dir = ep.out_root(spec) / ".cache" / "tfr" / param_hash
    cache_dir.mkdir(parents=True, exist_ok=True)

    measure = spec["measure"]
    grand_avg = {}  # running sums per (group, condition), divided by N at the end: one subject in memory at a time
    trial_counts = {}
    valid_ids = {}

    ref_contract, ref_id = None, None
    for g, fs in groups.items():
        valid_ids[g] = []
        trial_counts[g] = {}
        for u in fs:
            f = ep.unit_files(u)[0]
            s_id = ep.uid(f)
            # plain arrays, not MNE .h5: read_tfrs parses a full info per object (4.6 s per subject vs ms for npz)
            cfile = cache_dir / f"{s_id}.npz"
            stamp = json.dumps(ep.file_stamp(f))
            cached = None
            if cfile.exists():
                with np.load(cfile, allow_pickle=False) as z:
                    if (
                        "stamp" in z
                        and "contract" in z
                        and str(z["stamp"]) == stamp
                        and "freqs" in z
                        and np.array_equal(z["freqs"], freqs)
                    ):
                        cached = z["times"], z[measure], z["nave"]  # read each array once
                        k = json.loads(str(z["contract"]))
            if cached is not None:
                cfile.touch()
                times_s, data, nave = cached
            else:
                try:
                    ep_sub = ep.read_epochs_any(f, proj=False, verbose="error")
                except Exception as e:
                    ep.die(f"cannot read {f.name}: {e}; fix the file or list the subject in 'exclude'")
                if ep_sub.info["bads"]:
                    ep.die(
                        f"{f.name}: bad channels {ep_sub.info['bads']} are still marked; resolve them before plotting"
                    )
                k = json.loads(json.dumps(ep.contract(ep_sub, eeglab=f.suffix.lower() == ".set")))

                ep_sub = ep.query_epochs(ep_sub, f, spec["conditions"], spec.get("query"))

                res = [
                    ep_sub[c].compute_tfr(
                        "morlet", freqs=freqs, n_cycles=n_cycles, decim=decim, return_itc=True, average=True
                    )
                    for c in spec["conditions"]
                ]
                times_s, nave = res[0][0].times, [p.nave for p, _ in res]
                arrays = dict(power=[p.data for p, _ in res], itc=[i.data for _, i in res])
                np.savez(cfile, freqs=freqs, times=times_s, nave=nave, stamp=stamp, contract=json.dumps(k), **arrays)
                data = arrays[measure]

            if ref_contract is None:
                ref_contract, ref_id = k, f.name
            ep.check_contract(f.name, k, ref_contract, ref_id)

            subj_vals = {}
            for i, c in enumerate(spec["conditions"]):
                x = data[i]
                if measure == "power":
                    x = mne.baseline.rescale(
                        x,
                        times_s,
                        (baseline_ms[0] / 1000.0, baseline_ms[1] / 1000.0),
                        mode=b_mode,
                        copy=True,
                        verbose="error",
                    )
                    if b_mode == "logratio":
                        x = x * 10.0
                    elif b_mode == "percent":
                        x = x * 100.0
                bad = ~np.isfinite(x).all(
                    axis=(1, 2)
                )  # after the baseline: a zero-power reference gives NaN under logratio
                if bad.any():
                    ep.die(
                        f"{f.name}, condition {c!r}: non-finite values after baseline correction in channel(s) "
                        f"{[k['ch_names'][j] for j in np.flatnonzero(bad)]}"
                    )
                subj_vals[c] = x
                grand_avg[g, c] = grand_avg.get((g, c), 0) + x
            for a_c, b_c in spec.get("differences", []):
                dkey = f"{a_c}__minus__{b_c}"
                grand_avg[g, dkey] = grand_avg.get((g, dkey), 0) + (subj_vals[a_c] - subj_vals[b_c])
            trial_counts[g][s_id] = {c: int(n) for c, n in zip(spec["conditions"], nave)}
            if measure == "itc" and min(trial_counts[g][s_id].values()) < 2:
                ep.die(
                    f"{f.name}: ITC needs at least 2 trials per condition (got {trial_counts[g][s_id]}); "
                    "one trial always gives ITC = 1"
                )
            valid_ids[g].append(s_id)

        if not valid_ids[g]:
            ep.die(f"group {g!r} has no valid readable subject files")

    ep.prune_cache_dirs(cache_dir.parent, cache_dir)

    for g, c in grand_avg:
        grand_avg[g, c] = grand_avg[g, c] / len(valid_ids[g])

    times = times_s * 1000.0

    unit = BASELINE_UNITS[b_mode] if measure == "power" else "ITC"
    tf_params = dict(
        freqs={"fmin": float(freqs[0]), "fmax": float(freqs[-1]), "n": len(freqs)},
        n_cycles=n_cycles_label,
        decim=int(decim),
        baseline_ms=baseline_ms if measure == "power" else None,
        baseline_mode=b_mode if measure == "power" else None,
        unit=unit,
        differences=spec.get("differences", []),
        sig_masks=sorted(spec.get("sig_masks", {})),
        xlim_ms=[lo, hi],
        query=spec.get("query"),
    )

    return grand_avg, times, freqs, info, valid_ids, trial_counts, tf_params


def write_run_json(out, spec, valid_ids, trial_counts, tf_params, color_limits, layout_issues, size_mm):
    data = dict(
        spec=spec,
        ids=valid_ids,
        trials=trial_counts,
        tf_params=tf_params,
        color_limits=color_limits,
        layout_issues=layout_issues,
        code_md5=hashlib.md5(Path(__file__).read_bytes()).hexdigest(),
        versions=dict(mne=mne.__version__, matplotlib=matplotlib.__version__, numpy=np.__version__),
        size_mm=size_mm,
        qa="PENDING: the agent records the visual QA result here after checking the PNG",
    )
    Path(f"{out}_run.json").write_text(json.dumps(data, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf8")


def write_caption_md(out, spec, group, n_subj, tf_params, trials):
    unit = tf_params.get("unit", "dB" if spec["measure"] == "power" else "ITC")
    measure_str = (
        f"Total power ({unit} relative to baseline)"
        if spec["measure"] == "power"
        else "Inter-trial phase coherence (ITC)"
    )
    f_info = tf_params["freqs"]
    lines = [
        f"# Caption for {out.name}",
        "",
        f"- **Measure**: {measure_str}",
        "- **Method**: Morlet wavelets",
        f"- **Frequencies**: {f_info['fmin']:.1f}–{f_info['fmax']:.1f} Hz, {f_info['n']} "
        + (
            "log-spaced"
            if isinstance(spec.get("freqs", {}), dict)
            else "listed: " + ", ".join(str(x) for x in spec["freqs"])
        ),
        f"- **Wavelet cycles**: {tf_params['n_cycles']}",
    ]
    if spec.get("time_locked_to"):
        lines.append(f"- **Time locked to**: {spec['time_locked_to']}")
    if spec["measure"] == "power":
        b_ms = tf_params["baseline_ms"]
        lines.append(f"- **Baseline**: {b_ms[0]:g} to {b_ms[1]:g} ms ({tf_params['baseline_mode']})")
    else:
        lines.append("- **Baseline**: None (ITC)")
    lines.extend(
        [
            f"- **Group**: {group} (N = {n_subj})",
            f"- **ROI channels**: {', '.join(spec['channels'])}",
            f"- **Time range**: {tf_params['xlim_ms'][0]:g} to {tf_params['xlim_ms'][1]:g} ms",
        ]
    )
    for c in spec["conditions"]:
        ns = sorted(t[c] for t in trials.values())
        med = float(np.median(ns))
        line = f"- **Trials, {spec['conditions'][c]}**: {ns[0]}–{ns[-1]} per subject (median {med:g})"
        if spec["measure"] == "itc":
            line += f"; random phase alone gives ITC ≈ {np.sqrt(np.pi / (4 * med)):.2f} at the median"
        lines.append(line)
    if spec.get("query"):
        lines.append(f"- **Trial selection**: `{spec['query']}`")
    if spec.get("exclude"):
        lines.append(f"- **Excluded**: {spec['exclude']}")
    if spec.get("differences"):
        diff_strs = [f"{spec['conditions'][a]} − {spec['conditions'][b]}" for a, b in spec["differences"]]
        lines.append(f"- **Paired differences**: {'; '.join(diff_strs)} (computed per subject before averaging)")
    if spec.get("sig_masks"):
        lines.append(f"- **Significance mask contours**: {', '.join(sorted(spec['sig_masks']))}")
    if spec.get("windows"):
        w_strs = [
            f"{w['name']} ({w['fmin']:g}–{w['fmax']:g} Hz, {w['tmin_ms']:g}–{w['tmax_ms']:g} ms)"
            for w in spec["windows"]
        ]
        lines.append(f"- **Windows**: {'; '.join(w_strs)}")
    else:
        lines.append("- **Windows**: None")
    lines.append("")
    Path(f"{out}_caption.md").write_text("\n".join(lines), encoding="utf8")


def plot(spec):
    plt.rcParams.update(ep.STYLE)
    if spec.get("style") == "legacy":
        plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    else:
        from brainplot._house import register_bundled_fonts

        register_bundled_fonts()
    grand_avg, times, freqs, info, valid_ids, trial_counts, tf_params = load_and_compute(spec)

    first_unit = next(iter(ep.select_files(spec)[0].values()))[0]
    subset = ep.subset_part(spec, {"conditions_all": ep.available_conditions(spec, first_unit)}, ("conditions",))

    cond_keys = list(spec["conditions"])
    grid = spec.get("grid") or [cond_keys[i : i + 3] for i in range(0, len(cond_keys), 3)]
    differences = spec.get("differences", [])
    diff_keys = [f"{a}__minus__{b}" for a, b in differences]
    diff_labels = {f"{a}__minus__{b}": f"{spec['conditions'][a]} − {spec['conditions'][b]}" for a, b in differences}
    nr = len(grid)
    nc = max(max(len(r) for r in grid), len(diff_keys) if diff_keys else 1)
    windows = spec.get("windows", [])
    nw = len(windows)
    measure = spec["measure"]
    b_mode = tf_params.get("baseline_mode")
    unit = tf_params.get("unit", "dB" if measure == "power" else "ITC")

    lo, hi = float(tf_params["xlim_ms"][0]), float(tf_params["xlim_ms"][1])
    t_mask = (times >= lo - 1e-3) & (times <= hi + 1e-3)
    times_plot = times[t_mask]

    loaded_masks = {}
    for mkey, mpath in (spec.get("sig_masks") or {}).items():
        loaded_masks[mkey] = _load_sig_mask(mpath, spec, len(freqs), len(times), t_mask, mkey)

    W = float(spec.get("width_mm", 180))
    left_mm = 16.0
    right_mm = 20.0
    wspace_mm = 9.0
    pw = (W - left_mm - right_mm - (nc - 1) * wspace_mm) / nc
    ph = pw / 1.4

    top_mm = 14.0
    hspace_mm = 18.0
    n_diff_rows = 1 if diff_keys else 0
    total_tf_rows = nr + n_diff_rows
    tf_h = top_mm + total_tf_rows * ph + (total_tf_rows - 1) * hspace_mm + 16.0
    topo_h = 26.0 * nw
    H = float(spec.get("height_mm", tf_h + topo_h))
    if H < tf_h + topo_h - 0.5:  # panels keep 1.4:1, so a short canvas would cut them off
        ep.die(
            f"height_mm {H:g} cannot hold {total_tf_rows} × {nc} panels at width_mm {W:g} (panels keep 1.4:1): use height_mm "
            f"{np.ceil(tf_h + topo_h):g} or more, a smaller width_mm, or fewer panels per figure"
        )

    roi_idx = [info.ch_names.index(ch) for ch in spec["channels"]]
    sphere = ep.common_sphere(info)

    is_legacy = spec.get("style") == "legacy"
    active_style = None if is_legacy else resolve_active_style(spec.get("style"))
    use_tone = active_style is not None and active_style.tone != "cool"
    rc_ov = style_rc_overrides(active_style) if use_tone else {}
    zero_kw = dict(TFR_ZERO, color=active_style.zero_v_color, lw=active_style.zero_v_lw) if use_tone else TFR_ZERO
    use_acc = bool(active_style is not None and active_style.accessible)
    ink_color = active_style.ink if (active_style is not None and active_style.tone != "cool") else "black"

    out_paths = []

    for g, subs in valid_ids.items():
        with plt.rc_context(rc_ov):
            fig = plt.figure(figsize=(W * ep.MM, H * ep.MM))
            fig.text(0.5, 1 - 3.0 / H, str(g), ha="center", va="top", fontsize=8, fontweight="bold")

            roi_tf = {}
            for c in cond_keys + diff_keys:
                roi_tf[c] = grand_avg[g, c][roi_idx, :, :][:, :, t_mask].mean(axis=0)

            if measure == "power":
                cmap = spec.get("cmap", TFR_CMAP["power"])
                if b_mode == "ratio":
                    delta = max(float(np.max(np.abs(roi_tf[c] - 1.0))) for c in cond_keys)
                    v = float(np.ceil(delta * 10) / 10) or 0.5
                    vmin, vmax = max(0.0, 1.0 - v), 1.0 + v
                else:
                    max_val = max(float(np.max(np.abs(roi_tf[c]))) for c in cond_keys)
                    v = float(np.ceil(max_val * 10) / 10) or 1.0
                    vmin, vmax = -v, v
            else:
                max_val = max(float(np.max(roi_tf[c])) for c in cond_keys)
                v = float(np.ceil(max_val * 100) / 100) or 1.0
                vmin, vmax = 0.0, v
                cmap = spec.get("cmap", TFR_CMAP["itc"])

            panel_idx = 0
            im = None
            y_top = H - top_mm

            for r_idx, row in enumerate(grid):
                y_bottom = y_top - (r_idx + 1) * ph - r_idx * hspace_mm
                for c_idx, c_key in enumerate(row):
                    x_left = left_mm + c_idx * (pw + wspace_mm)
                    ax = fig.add_axes([x_left / W, y_bottom / H, pw / W, ph / H])

                    im = draw_tfr_mesh(
                        ax,
                        times_plot,
                        freqs,
                        roi_tf[c_key],
                        shading=TFR_SHADING,
                        cmap=cmap,
                        vmin=vmin,
                        vmax=vmax,
                        rasterized=True,
                    )
                    if use_acc and np.ptp(roi_tf[c_key]) > 0:
                        ax.contour(
                            times_plot,
                            freqs,
                            roi_tf[c_key],
                            levels=5,
                            colors=active_style.ink,
                            linewidths=0.45,
                            alpha=0.55,
                            zorder=2.5,
                        )
                    ax.set_yscale("log")
                    ax.set_ylim(freqs[0], freqs[-1])
                    ax.set_xlim(lo, hi)

                    ax.spines["left"].set_position(("axes", 0))
                    ax.spines["bottom"].set_position(("axes", 0))
                    ax.spines["left"].set_linewidth(0.6)
                    ax.spines["bottom"].set_linewidth(0.6)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.tick_params(
                        bottom=True,
                        left=True,
                        top=False,
                        right=False,
                        direction="out",
                        length=2.5,
                        width=0.6,
                        pad=1.5,
                        labelsize=6,
                    )

                    y_ticks = [f for f in TFR_HZ_TICKS if freqs[0] <= f <= freqs[-1]]
                    ax.yaxis.set_minor_locator(plt.NullLocator())
                    ax.yaxis.set_minor_formatter(plt.NullFormatter())
                    ax.set_yticks(y_ticks)
                    ax.set_yticklabels([str(f) for f in y_ticks])

                    xt, labs, _ = ep.x_ticks(ax, fig, lo, hi, zero=True)
                    ax.set_xticks(xt)
                    ax.set_xticklabels(labs)

                    if c_idx == 0:
                        ax.set_ylabel("Frequency (Hz)", fontsize=6, labelpad=2)
                    else:
                        ax.set_ylabel("")

                    if r_idx == nr - 1 and not diff_keys:
                        ax.set_xlabel("Time (ms)", fontsize=6, labelpad=2)
                    else:
                        ax.set_xlabel("")

                    ax.axvline(0, **zero_kw)

                    m_title = "Power" if measure == "power" else "ITC"
                    ax.set_title(f"{m_title} · " + ", ".join(spec["channels"]), pad=6, fontsize=7)
                    ep.letter(ax, panel_idx, legacy=is_legacy)

                    cond_ytext = -26 if (r_idx == nr - 1 and not diff_keys) else -18
                    ax.annotate(
                        spec["conditions"][c_key],
                        (0.5, 0),
                        xycoords="axes fraction",
                        xytext=(0, cond_ytext),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=7.5,
                        fontweight="bold",
                    )

                    for w_i, w in enumerate(windows):
                        rect = Rectangle(
                            (w["tmin_ms"], w["fmin"]),
                            w["tmax_ms"] - w["tmin_ms"],
                            w["fmax"] - w["fmin"],
                            fill=False,
                            edgecolor=ink_color,
                            linestyle="--",
                            linewidth=0.6,
                            hatch=MICROSTATE_HATCHES[w_i % len(MICROSTATE_HATCHES)] if use_acc else None,
                            zorder=3,
                        )
                        ax.add_patch(rect)
                        ax.text(
                            w["tmin_ms"] + 4, w["fmax"] / 1.03, w["name"], fontsize=6, ha="left", va="top", zorder=4
                        )  # inside its box: stacked boxes share edges

                    if c_key in loaded_masks:
                        draw_tfr_mask_outline(
                            ax,
                            loaded_masks[c_key],
                            times_plot,
                            freqs,
                            color=ink_color,
                            lw=0.8,
                        )

                    panel_idx += 1

            top_y_grid = H - top_mm
            bot_y_cond = y_top - nr * ph - (nr - 1) * hspace_mm
            bh = min(0.45 * (top_y_grid - bot_y_cond), 45.0)
            cbar_x = left_mm + nc * pw + (nc - 1) * wspace_mm + 7.0
            cax = fig.add_axes([cbar_x / W, ((top_y_grid + bot_y_cond) / 2 - bh / 2) / H, 2.0 / W, bh / H])

            if measure == "power" and b_mode == "ratio":
                cb_ticks = [vmin, 1.0, vmax]
                cb = fig.colorbar(im, cax=cax, ticks=cb_ticks)
                cb.ax.set_yticklabels([f"{vmin:.1f}", "1.0", f"{vmax:.1f}"])
            elif measure == "power":
                cb_ticks = [-v, 0, v]
                cb = fig.colorbar(im, cax=cax, ticks=cb_ticks)
                cb.ax.set_yticklabels([f"{-v:.1f}".replace("-", "−"), "0", f"{v:.1f}"])
            else:
                cb_ticks = [0, v]
                cb = fig.colorbar(im, cax=cax, ticks=cb_ticks)
                cb.ax.set_yticklabels(["0", f"{v:.2f}"])
            cb.ax.set_title(unit, fontsize=6, pad=3)
            cb.ax.tick_params(labelsize=6, width=0.4, length=2)
            cb.outline.set_linewidth(0.4)

            color_limits = dict(panels=dict(v=v, vmin=vmin, vmax=vmax, cmap=cmap, unit=unit))

            bot_y_grid = bot_y_cond
            if diff_keys:
                y_bottom = y_top - (nr + 1) * ph - nr * hspace_mm
                bot_y_grid = y_bottom
                diff_max = max(float(np.max(np.abs(roi_tf[dk]))) for dk in diff_keys)
                v_diff = (
                    float(np.ceil(diff_max * (10 if measure == "power" else 100)) / (10 if measure == "power" else 100))
                    or 1.0
                )
                diff_cmap = spec.get("cmap", TFR_CMAP["power"])
                diff_im = None
                for c_idx, dk in enumerate(diff_keys):
                    x_left = left_mm + c_idx * (pw + wspace_mm)
                    ax = fig.add_axes([x_left / W, y_bottom / H, pw / W, ph / H])
                    diff_im = draw_tfr_mesh(
                        ax,
                        times_plot,
                        freqs,
                        roi_tf[dk],
                        shading=TFR_SHADING,
                        cmap=diff_cmap,
                        vmin=-v_diff,
                        vmax=v_diff,
                        rasterized=True,
                    )
                    if use_acc and np.ptp(roi_tf[dk]) > 0:
                        ax.contour(
                            times_plot,
                            freqs,
                            roi_tf[dk],
                            levels=5,
                            colors=active_style.ink,
                            linewidths=0.45,
                            alpha=0.55,
                            zorder=2.5,
                        )
                    ax.set_yscale("log")
                    ax.set_ylim(freqs[0], freqs[-1])
                    ax.set_xlim(lo, hi)
                    ax.spines["left"].set_position(("axes", 0))
                    ax.spines["bottom"].set_position(("axes", 0))
                    ax.spines["left"].set_linewidth(0.6)
                    ax.spines["bottom"].set_linewidth(0.6)
                    ax.spines["top"].set_visible(False)
                    ax.spines["right"].set_visible(False)
                    ax.tick_params(
                        bottom=True,
                        left=True,
                        top=False,
                        right=False,
                        direction="out",
                        length=2.5,
                        width=0.6,
                        pad=1.5,
                        labelsize=6,
                    )
                    y_ticks = [f for f in TFR_HZ_TICKS if freqs[0] <= f <= freqs[-1]]
                    ax.yaxis.set_minor_locator(plt.NullLocator())
                    ax.yaxis.set_minor_formatter(plt.NullFormatter())
                    ax.set_yticks(y_ticks)
                    ax.set_yticklabels([str(f) for f in y_ticks])
                    xt, labs, _ = ep.x_ticks(ax, fig, lo, hi, zero=True)
                    ax.set_xticks(xt)
                    ax.set_xticklabels(labs)
                    ax.set_ylabel("Frequency (Hz)" if c_idx == 0 else "", fontsize=6, labelpad=2)
                    ax.set_xlabel("Time (ms)", fontsize=6, labelpad=2)
                    ax.axvline(0, **zero_kw)
                    ax.set_title(f"Difference · {', '.join(spec['channels'])}", pad=6, fontsize=7)
                    ep.letter(ax, panel_idx, legacy=is_legacy)
                    ax.annotate(
                        diff_labels[dk],
                        (0.5, 0),
                        xycoords="axes fraction",
                        xytext=(0, -26),
                        textcoords="offset points",
                        ha="center",
                        va="top",
                        fontsize=7.5,
                        fontweight="bold",
                    )
                    a_c, b_c = dk.split("__minus__")
                    for cand_key in (dk, f"{a_c}_minus_{b_c}", f"{a_c} - {b_c}", diff_labels[dk]):
                        if cand_key in loaded_masks:
                            draw_tfr_mask_outline(
                                ax,
                                loaded_masks[cand_key],
                                times_plot,
                                freqs,
                                color=ink_color,
                                lw=0.8,
                            )
                            break
                    panel_idx += 1
                cax_d = fig.add_axes([cbar_x / W, y_bottom / H, 2.0 / W, ph / H])
                cb_d = fig.colorbar(diff_im, cax=cax_d, ticks=[-v_diff, 0, v_diff])
                fmt_d = ".1f" if measure == "power" else ".2f"
                cb_d.ax.set_yticklabels([f"{-v_diff:{fmt_d}}".replace("-", "−"), "0", f"{v_diff:{fmt_d}}"])
                cb_d.ax.set_title(f"Δ {unit}", fontsize=6, pad=3)
                cb_d.ax.tick_params(labelsize=6, width=0.4, length=2)
                cb_d.outline.set_linewidth(0.4)
                color_limits["differences"] = dict(
                    v=v_diff, vmin=-v_diff, vmax=v_diff, cmap=diff_cmap, unit=f"Δ {unit}"
                )

            reading_conds = [c for r in grid for c in r]
            n_conds = len(reading_conds)

            for w_idx, w in enumerate(windows):
                row_top = bot_y_grid - 15.0 - w_idx * 26.0
                f_mask = (freqs >= w["fmin"] - 1e-6) & (freqs <= w["fmax"] + 1e-6)
                wt_mask = (times >= w["tmin_ms"] - 1e-3) & (times <= w["tmax_ms"] + 1e-3)

                row_topos = [grand_avg[g, c][:, f_mask, :][:, :, wt_mask].mean(axis=(1, 2)) for c in reading_conds]
                itc_interp = (
                    "linear" if measure == "itc" else ep.TOPO["image_interp"]
                )  # linear stays within the data range (0–1)
                dec = 10 if measure == "power" else 100  # labels show 1 / 2 decimals
                if measure == "power" and b_mode == "ratio":
                    max_topo = max(float(np.max(np.abs(val - 1.0))) for val in row_topos)
                    interp_max = max(ep.interp_peak(val - 1.0, info, sphere, itc_interp) for val in row_topos)
                    v_row = float(np.ceil(max(max_topo, interp_max) * dec) / dec) or 0.5
                    lo_row, hi_row = max(0.0, 1.0 - v_row), 1.0 + v_row
                else:
                    max_topo = max(float(np.max(np.abs(val))) for val in row_topos)
                    interp_max = max(ep.interp_peak(val, info, sphere, itc_interp) for val in row_topos)
                    v_row = float(np.ceil(max(max_topo, interp_max) * dec) / dec) or 1.0
                    lo_row = -v_row if measure == "power" else 0.0  # ITC is 0…1: no negative half
                    hi_row = v_row
                color_limits[f"window_{w['name']}"] = dict(
                    v=v_row,
                    vmin=lo_row,
                    vmax=hi_row,
                    sensor_max=float(max_topo),
                    interp_max=interp_max,
                    image_interp=itc_interp,
                )

                levels = np.linspace(lo_row, hi_row, ep.TOPO["contours"] + 1)
                fig.text(
                    left_mm / W,
                    (row_top - 1.0) / H,
                    f"{w['name']}  {w['fmin']:g}–{w['fmax']:g} Hz, {w['tmin_ms']:g}–{w['tmax_ms']:g} ms",
                    ha="left",
                    va="top",
                    fontsize=6.5,
                )

                W_topo = nc * pw + (nc - 1) * wspace_mm
                map_size_mm = min(16.0, (W_topo - (n_conds - 1) * 3.0) / n_conds)
                map_gap = (W_topo - n_conds * map_size_mm) / max(1, n_conds - 1)
                map_y = row_top - 5.0 - map_size_mm
                last_im = None

                topo_sensor_kw = ep.topomap_sensor_kwargs(spec, info)
                for m_idx, (c_key, t_val) in enumerate(zip(reading_conds, row_topos)):
                    mx = left_mm + m_idx * (map_size_mm + map_gap)
                    tax = fig.add_axes([mx / W, map_y / H, map_size_mm / W, map_size_mm / H])
                    last_im, _ = draw_topomap(
                        t_val,
                        info,
                        axes=tax,
                        show=False,
                        cmap=cmap,
                        vlim=(lo_row, hi_row),
                        contours=levels,
                        extrapolate=ep.TOPO["extrapolate"],
                        image_interp=itc_interp,
                        sphere=sphere,
                        **topo_sensor_kw,
                    )
                    tax.text(
                        0.5,
                        -0.06,
                        spec["conditions"][c_key],
                        transform=tax.transAxes,
                        ha="center",
                        va="top",
                        fontsize=5.5,
                    )

                cax_row = fig.add_axes([cbar_x / W, map_y / H, 2.0 / W, map_size_mm / H])
                if measure == "power" and b_mode == "ratio":
                    cb_row = fig.colorbar(last_im, cax=cax_row, ticks=[lo_row, 1.0, hi_row])
                    cb_row.ax.set_yticklabels([f"{lo_row:.1f}", "1.0", f"{hi_row:.1f}"])
                elif lo_row:
                    cb_row = fig.colorbar(last_im, cax=cax_row, ticks=[lo_row, 0, hi_row])
                    cb_row.ax.set_yticklabels([f"{lo_row:.1f}".replace("-", "−"), "0", f"{hi_row:.1f}"])
                else:
                    cb_row = fig.colorbar(last_im, cax=cax_row, ticks=[0, hi_row])
                    cb_row.ax.set_yticklabels(["0", f"{hi_row:.2f}"])
                cb_row.ax.set_title(unit, fontsize=6, pad=2)
                cb_row.ax.tick_params(labelsize=6, width=0.4, length=2)
                cb_row.outline.set_linewidth(0.4)

        win_part = (
            (
                "_"
                + "-".join(
                    f"{ep.safe(w['name'])}-{w['fmin']:g}-{w['fmax']:g}Hz-{w['tmin_ms']:g}-{w['tmax_ms']:g}ms"
                    for w in windows
                )
            )
            if windows
            else ""
        )
        out_stem = f"TFR-{measure}_{'-'.join(map(ep.safe, spec['channels']))}_{ep.safe(g)}{win_part}{subset}"
        out = ep.versioned(ep.out_root(spec) / "TFR", out_stem)

        issues = ep.report_layout(fig, out.name)
        export_utils.export_figure(fig, out, formats=spec.get("formats"), dpi=600, style=spec.get("style"))
        plt.close(fig)

        write_run_json(out, spec, valid_ids, trial_counts, tf_params, color_limits, issues, [W, H])
        write_caption_md(out, spec, g, len(subs), tf_params, trial_counts[g])
        ep.archive(out)
        out_paths.append(out)
        print("wrote", f"{out}.png/.svg")

    return out_paths


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("usage: brainplot tfr <spec.json>")
        sys.exit(0 if args else 2)
    if len(args) != 2 or args[0] != "plot":
        ep.die("usage: brainplot tfr <spec.json>")
    plot(ep.read_spec(args[1]))
