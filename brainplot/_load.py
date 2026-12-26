"""Read recordings without reducing trials or people."""

from __future__ import annotations
from collections import Counter
from pathlib import Path
from typing import Any
import warnings
import numpy as np
from ._readers.validation import IngestionValidationError


def load(
    path: str | Path,
    *,
    level: str | None = None,
    groups: Any = None,
    exclude=(),
    keep_marked: bool = False,
    **kwargs: Any,
) -> Any:
    """Read one recording or a table of recordings, without averaging.

    Parameters
    ----------
    path : path
        A file, folder or pattern such as "data/{group}/{subject}.set".
        Each part in braces becomes a column. Use {condition} for one file per condition.
    level : {"raw", "epochs", "evoked"} or None
        State what is stored. A single-trial .set needs this if its timing is ambiguous.
    groups : mapping | path | DataFrame | None
        Subject lists by group or a table with a subject or participant_id column.
    exclude : iterable
        Subject identifiers to leave out.
    keep_marked : bool
        Keep trials marked for rejection in EEGLAB or ERPLAB.
    **kwargs
        Reader options include software, coords_path, header_path, fdt_path, voltage_unit,
        time_unit, sheet, var_name, prefer_trial, is_templates and directory filters subject,
        group and pattern.

    Returns
    -------
    Raw | Epochs | list of Evoked | DataFrame | object
        MNE recordings in volts and seconds. Group tables have a raw, epochs or evoked column.
        MNE spectra, time-frequency data and ICA remain native. Other results, including
        tables, statistics and microstate templates, use AnalysisBundle.

    Examples
    --------
    >>> import brainplot as bp
    >>> epochs = bp.load("sub-01.set")  # doctest: +SKIP
    >>> bp.erp.waveform(epochs.average(by_event_type=True))  # doctest: +SKIP
    >>> people = bp.average(bp.load("data/{subject}.set"))  # doctest: +SKIP
    """
    from ._people import _by_template, _person_of, _read_people
    from ._readers.eeglab import study_files
    from .ingest import _filter_mne_dir_candidates

    if level not in (None, "raw", "epochs", "evoked"):
        raise ValueError("Use level='raw', 'epochs' or 'evoked'.")
    p = Path(path)
    exclude = tuple(exclude)
    options = dict(level=level, keep_marked=keep_marked, **kwargs)
    if "{" in str(path):
        files = _by_template(str(path))
    elif p.suffix.lower() == ".study":
        files = study_files(p)
    elif p.is_dir():
        if (p / "dataset_description.json").exists() or kwargs.get("software") == "bids":
            from ._readers.bids import read_bids_eeg

            return read_bids_eeg(p, native=True, groups=groups, exclude=exclude, **options)
        studies = list(p.glob("*.study"))
        if len(studies) == 1:
            files = study_files(studies[0])
        else:
            candidates = sorted(
                f
                for f in p.rglob("*")
                if f.is_file()
                and not f.name.startswith(".")
                and f.name.lower().endswith(
                    (".set", ".erp", ".fif", ".fif.gz", ".edf", ".bdf", ".vhdr", ".avr", ".mul", ".eph", ".sef")
                )
                and not f.name.lower().endswith("-ica.fif")
            )
            if not candidates:
                mats = sorted(p.glob("*.mat"))
                if len(mats) > 1:
                    from ._readers.fieldtrip import sniff_fieldtrip_mat

                    candidates = [
                        f for f in mats if sniff_fieldtrip_mat(f).get("artifact_type") in ("waveforms", "epochs")
                    ]
                if len(candidates) < 2:
                    return _one(p, **options)
            candidates, _, _ = _filter_mne_dir_candidates(
                p, candidates, **{k: options.pop(k) for k in ("group", "subject", "pattern") if k in options}
            )
            if len(candidates) == 1 and groups is None and not exclude:
                return _one(candidates[0], **options)
            files = {f: {"subject": _person_of(f, p)} for f in candidates}
            import re

            seen = {}
            for f, parts in files.items():
                if match := re.match(r"^(?:S|sub-)?(\d+)[_-]", parts["subject"], re.I):
                    previous = seen.setdefault(match[1], f)
                    if previous != f:
                        raise ValueError(
                            f"{previous} and {f} may name the same person. Use a pattern with {{subject}} and {{condition}} or {{session}}."
                        )
    elif groups is not None or exclude:
        files = {p: {"subject": _person_of(p, None)}}
    else:
        return _one(p, **options)
    return _read_people(path, files, groups, exclude, options)


def _one(path: Path, *, level=None, keep_marked=False, quiet=False, bids_root=None, **kwargs):
    from .ingest import load_analysis
    from ._readers.eeglab import read_erp
    from ._readers.schema import AnalysisBundle

    templates = path.suffix.lower() == ".set" and kwargs.pop("is_templates", False)
    if path.name.lower().endswith((".erp", ".fif", ".fif.gz")):
        refused = [k for k in kwargs if k != "software"] + ["keep_marked"] * bool(keep_marked)
        if path.suffix.lower() == ".erp" and kwargs.get("software") not in (None, "eeglab"):
            refused.append("software")
        if refused:
            raise TypeError(f"{path.name}: {', '.join(refused)} cannot be used with this kind of file; leave it out.")
    if path.suffix.lower() == ".erp":
        result = read_erp(path, quiet=quiet)
    else:
        if path.name.lower().endswith((".fif", ".fif.gz")):
            kwargs.setdefault("software", "mne")
        if path.suffix.lower() == ".set":
            kwargs.setdefault("software", "eeglab")
        result = load_analysis(path, _native=True, keep_marked=keep_marked, **kwargs)
    if isinstance(result, AnalysisBundle):
        if templates:
            if not result.aux.get("templates"):
                raise IngestionValidationError(f"{path}: no microstate templates found.")
            return result
        if not quiet and (marked := result.aux.get("marked")):
            print(
                f"{marked} of {result.aux['trials']} epochs are marked for rejection and left out (keep_marked=True keeps them)"
            )
        result = _native(result, path, level)
    if bids_root:
        from ._readers.bids import apply_sidecars

        apply_sidecars(result, path, bids_root)
    kind = _level(result)
    if level and level != kind:
        raise IngestionValidationError(f"{path} holds {kind}; use bp.load(path, level={kind!r}).")
    if not quiet and kind in ("epochs", "evoked", "raw"):
        _describe(result, kind)
    return result


def _level(data):
    import mne

    if isinstance(data, mne.BaseEpochs):
        return "epochs"
    if isinstance(data, mne.io.BaseRaw):
        return "raw"
    if isinstance(data, list) and data and isinstance(data[0], mne.Evoked):
        return "evoked"
    return type(data).__name__


def _epochs_events_and_metadata(indices: dict[str, list[int]] | None, n_epochs: int, path: Path):
    if not indices:
        return None, None, None
    labels: list[list[str]] = [[] for _ in range(n_epochs)]
    for name, rows in indices.items():
        for i in rows:
            labels[i].append(name)
    keys = ["/".join(names) for names in labels]
    order = [name for name in indices if name in keys]
    metadata = None
    if shared := [k for k, names in zip(keys, labels) if len(names) > 1]:
        import pandas as pd

        warnings.warn(
            f"{path}: shared bins {', '.join(dict.fromkeys(shared))}; see epochs.metadata. "
            "MNE averages combinations separately; bp.average counts each bin.",
            stacklevel=4,
        )
        metadata = pd.DataFrame({"ERPLAB: " + name: [name in row for row in labels] for name in indices})
    ids = {k: i + 1 for i, k in enumerate(dict.fromkeys(order + keys))}
    events = np.column_stack((np.arange(len(keys)), np.zeros(len(keys), int), [ids[k] for k in keys]))
    return ids, events, metadata


def _native(b, path, level):
    import mne
    from ._handoff import _bundle_to_tfr_or_spectrum
    from ._readers.schema import convert_voltage

    if b.software == "tabular" or b.artifact_type == "templates":
        return b
    if b.artifact_type == "tfr" and b.data.ndim <= 3 and b.info is not None:
        return _bundle_to_tfr_or_spectrum(
            b, "tfr.psd" if b.aux.get("measure") == "psd" else "tfr.tfr", {"picks": "all"}
        )
    if b.artifact_type not in ("waveforms", "epochs") or b.times_ms is None:
        return b
    kind = "epochs" if b.artifact_type == "epochs" else "evoked"
    if path.suffix.lower() == ".set" and b.aux.get("trials") == 1:
        from ._readers.eeglab import set_level

        kind = set_level(1, b.times_s[0], b.n_times / b.sfreq) or level
        if not kind:
            hint = " (or is_templates=True for microstate templates)." if b.aux.get("templates") else "."
            raise IngestionValidationError(
                f"{path}: one trial with ambiguous timing; specify level='raw', 'epochs' or 'evoked'{hint}"
            )
    elif b.software == "fieldtrip" and b.provenance.extra.get("field") == "trial" and b.data.ndim == 2:
        kind = "raw"
    elif path.suffix.lower() == ".sef" and b.times_ms[0] >= 0:
        kind = "raw"
    if kind == "evoked":
        b.aux.setdefault("comment", b.aux.get("condition") or b.aux.get("setname") or path.stem)
        return [b.to_mne_evoked(c) for c in (b.conditions or [None])]
    volts, _ = convert_voltage(b.data, b.units.voltage_unit, "V")
    if kind == "raw":
        return mne.io.RawArray(volts, b.info, verbose="error")
    data = volts if volts.ndim == 3 else volts[None]
    ids, events, metadata = _epochs_events_and_metadata(b.aux.get("condition_indices"), len(data), path)
    selection = b.aux.get("selection")
    extra = {}
    if selection is not None:
        kept = set(selection)
        extra = dict(
            selection=selection, drop_log=tuple(() if i in kept else ("EEGLAB",) for i in range(b.aux["trials"]))
        )
    return mne.EpochsArray(
        data, b.info, **extra, events=events, event_id=ids, tmin=b.times_s[0], metadata=metadata, verbose="error"
    )


def _describe(data, kind):
    inst = data[0] if kind == "evoked" else data
    channels = ", ".join(f"{n} {t}" for t, n in Counter(inst.get_channel_types()).items())
    positions = sum(np.isfinite(ch["loc"][:3]).all() for ch in inst.info["chs"])
    text = f"{kind}, {inst.times[0]:g} to {inst.times[-1]:g} s, {channels}, {positions} positions"
    if kind == "epochs":
        counts = Counter(data.events[:, 2])
        text += ", " + ", ".join(f"{k} ({counts[v]} epochs)" for k, v in data.event_id.items())
        arrays = [data.get_data(copy=False)]
    elif kind == "evoked":
        text += ", " + ", ".join(f"{e.comment} ({e.nave})" for e in data)
        arrays = [e.data for e in data]
    else:
        arrays = []
    if arrays:
        text += f", peak {max(max(abs(a.min()), abs(a.max())) for a in arrays) * 1e6:g} µV"
    print(text)
