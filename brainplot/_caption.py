"""Journal-style automatic figure captions built from what the call and data know.

All helpers write into ``brainplot._parts.note`` / ``note_lead`` so every single and
combined figure shares one caption pipeline, and an explicit ``caption=`` always wins.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._design import shown
from ._parts import note, note_counts, note_lead


def _fmt_ms(sec: float) -> str:
    val = float(sec) * 1000.0
    if abs(val) < 1e-9:
        return "0"
    s = f"{val:g}"
    return s.replace("-", "−")


def _join_names(items: Sequence[str]) -> str:
    items = [str(x) for x in items if str(x).strip()]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _is_mne(obj: Any) -> bool:
    return (type(obj).__module__ or "").split(".", 1)[0] == "mne"


def _collect_mne_objects(data: Any) -> tuple[list[Any], list[Any]]:
    """Return ``(evoked_or_epochs, infos)`` found inside *data*."""
    objs: list[Any] = []
    infos: list[Any] = []

    def _walk(item: Any) -> None:
        if item is None:
            return
        if _is_mne(item):
            if hasattr(item, "info") and hasattr(item, "times"):
                objs.append(item)
                infos.append(item.info)
            elif isinstance(item, Mapping) and "ch_names" in item and "sfreq" in item:
                infos.append(item)
            return
        if isinstance(item, Mapping):
            for v in item.values():
                _walk(v)
        elif isinstance(item, (list, tuple)):
            for v in item:
                _walk(v)

    _walk(data)
    return objs, infos


def extract_mne_meta(data: Any, *, info: Any = None, average_ref: bool = False) -> list[str]:
    """Extract only stored metadata sentences (baseline, filter, reference) from MNE inputs."""
    objs, infos = _collect_mne_objects(data)
    if info is not None and _is_mne(info) and "ch_names" in info:
        infos.append(info)

    sentences: list[str] = []

    # 1. Baseline (only if explicitly stored on the MNE objects and consistent)
    baselines: list[tuple[Any, Any]] = []
    for obj in objs:
        bl = getattr(obj, "baseline", None)
        if isinstance(bl, (tuple, list)) and len(bl) == 2 and (bl[0] is not None or bl[1] is not None):
            baselines.append((bl[0], bl[1]))
    if baselines and len(baselines) == len(objs) and len(set(baselines)) == 1:
        b0, b1 = baselines[0]
        left = "start" if b0 is None else _fmt_ms(float(b0))
        right = "end" if b1 is None else _fmt_ms(float(b1))
        sentences.append(f"Baseline: {left} to {right} ms.")

    # 2. Filter (only if explicitly set, not MNE's unfiltered 0..Nyquist default)
    filters: list[tuple[float | None, float | None]] = []
    for inf in infos:
        hp = inf.get("highpass")
        lp = inf.get("lowpass")
        sfreq = inf.get("sfreq")
        hp_val = float(hp) if hp is not None and np.isfinite(hp) and float(hp) > 0.0 else None
        lp_val = (
            float(lp)
            if lp is not None and np.isfinite(lp) and (sfreq is None or float(lp) < float(sfreq) / 2.0 - 1e-6)
            else None
        )
        if hp_val is not None or lp_val is not None:
            filters.append((hp_val, lp_val))
    if filters and len(filters) == len(infos) and len(set(filters)) == 1:
        hp_val, lp_val = filters[0]
        if hp_val is not None and lp_val is not None:
            sentences.append(f"Band-pass filter: {hp_val:g}–{lp_val:g} Hz.")
        elif hp_val is not None:
            sentences.append(f"High-pass filter: {hp_val:g} Hz.")
        elif lp_val is not None:
            sentences.append(f"Low-pass filter: {lp_val:g} Hz.")

    # 3. Reference (only if explicitly requested or recorded as an average EEG reference projector)
    has_avg_ref = bool(average_ref)
    if not has_avg_ref and infos:
        has_avg_ref = all(
            any("average eeg reference" in str(p.get("desc", "")).lower() for p in (inf.get("projs") or ()))
            for inf in infos
        )
    if has_avg_ref:
        sentences.append("Average reference.")

    return sentences


def resolve_electrode_names(data: Any, picks: Any = None, *, combine: Any = None) -> list[str]:
    """Return channel names represented by *picks* on *data* (empty if unknown)."""
    objs, infos = _collect_mne_objects(data)
    if isinstance(picks, str):
        if picks.lower() in ("eeg", "meg", "grad", "mag", "seeg", "ecog"):
            if infos:
                try:
                    import mne

                    idx = mne.pick_types(infos[0], eeg=(picks.lower() == "eeg"), exclude="bads")
                    return [infos[0]["ch_names"][i] for i in idx]
                except Exception:
                    return []
            return []
        return [picks]
    if isinstance(picks, (list, tuple, np.ndarray)):
        out = []
        for p in picks:
            if isinstance(p, str):
                out.append(p)
            elif isinstance(p, (int, np.integer)) and infos and 0 <= int(p) < len(infos[0]["ch_names"]):
                out.append(str(infos[0]["ch_names"][int(p)]))
        return out
    if picks is None and objs:
        ch_names = list(getattr(objs[0], "ch_names", ()))
        if len(ch_names) == 1 or combine == "mean":
            return ch_names
    return []


def format_electrodes(ch_names: Sequence[str]) -> str:
    """Phrase describing one electrode or an average across electrodes."""
    names = [str(c) for c in ch_names if str(c).strip()]
    if not names:
        return ""
    if len(names) == 1:
        return f"at {names[0]}"
    if len(names) <= 6:
        return f"averaged over {_join_names(names)}"
    return f"averaged over {len(names)} channels"


def format_time_windows(windows: Any) -> str:
    """Format one or more ``(tmin, tmax[, label])`` tuples in seconds into ms text."""
    if windows is None or windows is False:
        return ""
    if (
        isinstance(windows, (tuple, list))
        and len(windows) in (2, 3)
        and isinstance(windows[0], (int, float, np.integer, np.floating))
        and isinstance(windows[1], (int, float, np.integer, np.floating))
    ):
        items = [windows]
    elif isinstance(windows, (tuple, list)):
        items = list(windows)
    else:
        return ""
    parts: list[str] = []
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            continue
        t0, t1 = float(item[0]), float(item[1])
        span = f"{_fmt_ms(t0)}–{_fmt_ms(t1)} ms"
        lbl = str(item[2]).strip() if len(item) >= 3 and item[2] else ""
        parts.append(f"{lbl} ({span})" if lbl else span)
    return _join_names(parts)


def format_times_ms(times: Any) -> str:
    """Format scalar or sequence of latencies in seconds into ms text."""
    if times is None or isinstance(times, (str, bytes, bool)):
        return ""
    if np.isscalar(times):
        return f"{_fmt_ms(float(times))} ms"
    try:
        arr = [float(t) for t in times]
    except (TypeError, ValueError):
        return ""
    if not arr:
        return ""
    if len(arr) == 1:
        return f"{_fmt_ms(arr[0])} ms"
    return f"{_join_names([_fmt_ms(t) for t in arr])} ms"


def subject_counts_from_data(data: Any) -> dict[str, int]:
    """Extract per-condition subject counts when *data* is a mapping of subject lists or 2-D arrays."""
    counts: dict[str, int] = {}
    if isinstance(data, Mapping):
        for k, v in data.items():
            if isinstance(v, list) and len(v) >= 1 and _is_mne(v[0]):
                counts[str(k)] = len(v)
            elif isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[0] >= 1:
                counts[str(k)] = int(v.shape[0])
    elif isinstance(data, list) and len(data) >= 2 and _is_mne(data[0]):
        counts["all"] = len(data)
    return counts


def condition_names_from_data(data: Any, *, labels: Sequence[str] | None = None) -> list[str]:
    """Return display condition names from *data* or *labels*."""
    if labels is not None:
        return [str(x) for x in labels if str(x).strip()]
    if isinstance(data, Mapping):
        return list(shown(data))
    return []


def note_erp_waveform(
    data: Any,
    *,
    picks: Any = None,
    combine: Any = None,
    labels: Sequence[str] | None = None,
    windows: Any = None,
    mask_window: Any = None,
    invert_y: bool = False,
    average_ref: bool = False,
    stat_method: str | None = None,
    alpha: float | None = None,
    is_difference: bool = False,
    is_gfp: bool = False,
    by_electrode: bool = False,
) -> None:
    """Record journal-style caption sentences for ERP waveform / difference / GFP figures."""
    counts = subject_counts_from_data(data)
    is_grand = any(n > 1 for n in counts.values())
    conds = condition_names_from_data(data, labels=labels)
    chs = resolve_electrode_names(data, picks, combine=combine)
    elec_phrase = format_electrodes(chs)

    if by_electrode:
        base = (
            "Grand-average ERP waveforms across scalp electrodes"
            if is_grand
            else "ERP waveforms across scalp electrodes"
        )
    elif is_difference:
        base = "Grand-average ERP difference waveform" if is_grand else "ERP difference waveform"
        if len(conds) > 1:
            base += "s"
    elif is_gfp:
        base = "Grand-average global field power (GFP)" if is_grand else "Global field power (GFP)"
    else:
        plural = len(conds) != 1
        prefix = "Grand-average ERP" if is_grand else "ERP"
        base = f"{prefix} {'waveforms' if plural else 'waveform'}"

    parts = [base]
    if elec_phrase and not by_electrode and not is_gfp:
        parts.append(elec_phrase)
    if conds:
        parts.append(f"for {_join_names(conds)}")
    note_lead(" ".join(parts) + ".")

    if counts:
        note_counts(counts)

    win_txt = format_time_windows(mask_window if mask_window is not None else windows)
    if win_txt:
        note(f"Highlighted time window: {win_txt}.")

    if stat_method:
        if alpha is not None:
            note(f"Statistical test: {stat_method} (alpha = {alpha:g}).")
        else:
            note(f"Statistical test: {stat_method}.")

    if invert_y:
        note("Negative is plotted upward.")

    for sentence in extract_mne_meta(data, average_ref=average_ref):
        note(sentence)


def _negative_up(active: Any, options: Mapping[str, Any]) -> bool:
    return bool(options.get("invert_y") or active.polarity == "negative_up")


def note_curves(ax: Any, data: Any, options: Mapping[str, Any], active: Any, **about: Any) -> None:
    """Caption of a waveform-like panel from the arguments it was drawn with; ``ax`` keeps its electrodes."""
    names = resolve_electrode_names(data, options.get("picks"), combine=options.get("combine"))
    if names and ax is not None:
        ax._brainplot_electrode = ", ".join(names)
    asked = {k: options.get(k) for k in ("picks", "combine", "labels", "windows", "mask_window")}
    note_erp_waveform(data, **(asked | about), invert_y=_negative_up(active, options))


def note_butterfly(data: Any, options: Mapping[str, Any], active: Any, *, maps: bool) -> None:
    """Caption of all channels in one frame, with or without maps above it."""
    where = f" at {at}" if (at := format_times_ms(options.get("times"))) else " at peak latencies"
    note_lead(f"Butterfly plot of all EEG channels{f' with scalp topographies{where}' if maps else ''}.")
    if _negative_up(active, options):
        note("Negative is plotted upward.")
    for value in data.values() if isinstance(data, Mapping) else [data]:
        for sentence in extract_mne_meta(value):
            note(sentence)


def note_waves_maps_bars(names: Sequence[str], picks: Any, windows: Sequence[tuple[float, float, str]]) -> None:
    """Caption of waveforms, maps and bars in one figure; ``windows`` in milliseconds."""
    where = format_electrodes([picks] if isinstance(picks, str) else [p for p in picks or () if isinstance(p, str)])
    spans = format_time_windows([(lo / 1000, hi / 1000, name) for lo, hi, name in windows])
    waves = " ".join(filter(None, ["ERP waveforms", where, f"for {_join_names(names)}"]))
    note_lead(f"{waves}, with scalp topographies and mean amplitudes over {spans}.")


def note_erp_image(data: Any, options: Mapping[str, Any]) -> None:
    """Caption of a single-trial image."""
    where = format_electrodes(resolve_electrode_names(data, options.get("picks"), combine=options.get("combine")))
    note_lead(f"Single-trial ERP image {where}".strip() + ".")
    for sentence in extract_mne_meta(data):
        note(sentence)


def note_topomap(
    data: Any,
    *,
    info: Any = None,
    times: Any = None,
    windows: Any = None,
    components: Any = None,
    bands: Any = None,
    band_label: str | None = None,
    power: bool = False,
    uncertainty_label: str | None = None,
    steps: Sequence[Mapping[str, Any]] | None = None,
    stat_method: str | None = None,
    alpha: float | None = None,
    quantity: str | None = None,
) -> None:
    """Record journal-style caption sentences for scalp topography figures."""
    conds = condition_names_from_data(data) if isinstance(data, Mapping) else []
    is_plural = (
        len(conds) > 1
        or (times is not None and not np.isscalar(times) and len(times) > 1)
        or (components is not None and len(components) > 1)
        or (bands is not None and len(bands) > 1)
        or uncertainty_label is not None
    )
    noun = "Scalp topographies" if is_plural else "Scalp topography"
    if bands is not None or power:
        noun = "Spectral power scalp topographies" if is_plural else "Spectral power scalp topography"
    elif quantity:
        noun = f"{quantity} scalp {'topographies' if is_plural else 'topography'}"

    parts = [noun]
    if conds:
        parts.append(f"for {_join_names(conds)}")
    if components is not None:
        comp_txt = format_time_windows([(c[1], c[2], c[0]) for c in components if len(c) >= 3])
        if comp_txt:
            parts.append(f"for {comp_txt}")
    elif windows is not None:
        win_txt = format_time_windows(windows)
        if win_txt:
            parts.append(f"averaged over {win_txt}")
    elif times is not None:
        t_txt = format_times_ms(times)
        if t_txt:
            parts.append(f"at {t_txt}")
    elif bands is not None:
        b_names = [f"{n} ({lo:g}–{hi:g} Hz)" for n, lo, hi in bands]
        if b_names:
            parts.append(f"for {_join_names(b_names)}")
    elif power:
        parts.append(f"for {band_label or 'one frequency band'}")

    note_lead(" ".join(parts) + ".")

    if uncertainty_label:
        note(f"Right map shows spatial uncertainty ({uncertainty_label}).")
    n_subjects = steps[0]["params"].get("n_subjects") if steps else None
    if n_subjects:
        note(f"n = {n_subjects}.")
    else:
        counts = subject_counts_from_data(data)
        if counts:
            note_counts(counts)

    if stat_method:
        if alpha is not None:
            note(f"Statistical test: {stat_method} (alpha = {alpha:g}).")
        else:
            note(f"Statistical test: {stat_method}.")

    for sentence in extract_mne_meta(data, info=info):
        note(sentence)


def note_stats_figure(
    kind: str,
    data: Any = None,
    *,
    info: Any = None,
    statistic: str | None = None,
    stat_method: str | None = None,
    alpha: float | None = None,
    computed: bool = True,
    windows: Any = None,
) -> None:
    """Record journal-style caption sentences for statistical ERP / map figures; the test only if ``computed`` here."""
    if not computed:
        stat_method = None
    if kind == "raster":
        stat_name = statistic or "statistic"
        note_lead(f"Channel-by-time {stat_name} raster plot.")
    elif kind == "cluster_topomap":
        stat_name = statistic or "statistic"
        win_txt = format_time_windows(windows)
        if win_txt:
            note_lead(f"Statistical scalp topographies ({stat_name}) for {win_txt}.")
        else:
            note_lead(f"Statistical scalp topographies ({stat_name}).")
    elif kind == "network":
        note_lead("Sensor-level connectivity network on the scalp.")
    elif kind == "connectivity":
        note_lead("Connectivity matrix.")
    elif kind == "connectogram":
        note_lead("Circular connectivity plot.")
    else:
        return

    if stat_method:
        if alpha is not None:
            note(f"Statistical test: {stat_method} (alpha = {alpha:g}).")
        else:
            note(f"Statistical test: {stat_method}.")
    for sentence in extract_mne_meta(data, info=info):
        note(sentence)
