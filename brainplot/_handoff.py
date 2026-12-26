"""Convert ``AnalysisBundle`` objects into the MNE objects or DataFrames expected by figure functions.

One place decides what each figure receives from ``bp.load``:

- Non-EEG channels (EOG, ECG, EMG, etc.) are dropped from the converted MNE object
  unless the caller's ``picks=`` names another channel or channel type.
  ``bundle.to_mne_evoked()`` itself always keeps all channels.
- Multi-condition bundles become ``{condition: Evoked}`` for ERP/topomap figures,
  and are refused by ``erpimage`` / ``erpimage_waveform`` and inside a dict.
- Wrong artifact types raise a one-line ``TypeError`` listing compatible figures.
"""

from __future__ import annotations

from typing import Any

__all__ = ["loaded_for_figure"]

_DATA_KWARGS = ("data", "evoked", "evokeds", "tfr", "stc", "ica", "inst", "stat_data", "matrix", "centers")

_FIGURE_ACCEPTS: dict[str, tuple[str, ...]] = {
    "waveforms": (
        "erp.waveform",
        "erp.difference",
        "erp.butterfly",
        "erp.gfp",
        "erp.waveform_topomap",
        "erp.waveform_topomap_bar",
        "erp.butterfly_topomap",
        "topo.topomap",
        "topo.electrodes",
        "microstate.gfp",
        "microstate.templates_butterfly_ribbon",
        "microstate.templates_gfp",
        "microstate.tanova_gfp_topomap",
        "source.envelope_waveform",
        "tfr.waveform_tfr",
    ),
    "epochs": (
        "erp.erpimage",
        "erp.erpimage_waveform",
        "erp.waveform",
        "erp.difference",
        "erp.butterfly",
        "erp.gfp",
        "erp.waveform_topomap",
        "erp.waveform_topomap_bar",
        "erp.butterfly_topomap",
        "topo.topomap",
        "topo.electrodes",
        "microstate.gfp",
        "microstate.templates_butterfly_ribbon",
        "microstate.templates_gfp",
        "microstate.tanova_gfp_topomap",
        "source.envelope_waveform",
        "ica.topomap_erpimage_psd_variance",
    ),
    "tfr": ("tfr.tfr", "tfr.psd", "tfr.tfr_topomap", "tfr.waveform_tfr", "topo.topomap"),
    "stats": ("stats.raster", "stats.topomap", "stats.raster_topomap", "stats.topomap_waveform"),
    "table": (
        "behavior.raincloud",
        "behavior.box",
        "behavior.violin",
        "behavior.bar",
        "behavior.points",
        "behavior.paired",
        "behavior.interaction",
        "behavior.histogram",
        "behavior.ecdf",
        "behavior.qq",
        "stats.scatter",
        "stats.forest",
        "stats.heatmap",
        "stats.connectivity",
        "stats.connectogram",
        "stats.network",
        "eye.scanpath",
        "eye.fixations",
        "eye.saccades",
        "eye.dwell",
        "eye.regions",
    ),
    "source": ("source.cortex", "source.traces", "source.envelope", "source.envelope_waveform"),
    "nifti_volume": ("source.ortho", "source.slice", "source.glassbrain"),
    "ica": ("ica.topomap", "ica.topomap_erpimage_psd_variance"),
    "templates": (
        "microstate.templates",
        "microstate.templates_butterfly_ribbon",
        "microstate.templates_gfp",
    ),
    "segmentation": ("microstate.ribbon", "microstate.share", "microstate.coverage", "microstate.transitions"),
}

_EPOCHS_FIGURES = frozenset({"erp.erpimage", "erp.erpimage_waveform", "ica.topomap_erpimage_psd_variance"})
_SINGLE_TRIAL_FIGURES = frozenset({"erp.erpimage", "erp.erpimage_waveform"})
_SQUARE_TABLE_FIGURES = frozenset({"stats.connectivity", "stats.connectogram", "stats.network"})


def _is_bundle(value: Any) -> bool:
    return type(value).__name__ == "AnalysisBundle" and hasattr(value, "artifact_type")


def _ensure_info(bundle: Any) -> Any:
    info = bundle._build_mne_info()
    if info is None:
        raise TypeError(f"Bundle from {bundle.software!r} has no channel metadata to build an mne.Info.")
    return info


def _filter_eeg_if_needed(inst: Any, kwargs: dict[str, Any]) -> Any:
    """Drop non-EEG channels from a bundle-derived MNE object unless ``picks=`` names another channel."""
    if not hasattr(inst, "get_channel_types"):
        return inst
    types = dict(zip(inst.ch_names, inst.get_channel_types()))
    kinds = set(types.values())
    if kinds == {"eeg"} or "eeg" not in kinds:
        return inst
    if (picks := kwargs.get("picks")) is not None:
        for item in [picks] if isinstance(picks, (str, int, slice)) else picks:
            if not isinstance(item, str):  # numbers count the channels of the file
                return inst
            if item == "all" or (item in kinds and item != "eeg") or types.get(item, "eeg") != "eeg":
                return inst
    return inst.copy().pick("eeg")


def _bundle_to_epochs(bundle: Any) -> Any:
    if (ep := bundle.aux.get("epochs")) is not None:
        return ep
    import mne
    import numpy as np

    from ._readers.schema import convert_voltage

    data_v, _ = convert_voltage(bundle.data, bundle.units.voltage_unit, "V")
    tmin = float(bundle.times_ms[0]) / 1000.0 if bundle.times_ms is not None and bundle.times_ms.size else 0.0
    return mne.EpochsArray(np.asarray(data_v, dtype=np.float64), _ensure_info(bundle), tmin=tmin, verbose="error")


def _bundle_to_evoked_or_dict(bundle: Any, kwargs: dict[str, Any]) -> Any:
    conds = bundle.conditions
    if conds and len(conds) >= 2:
        return {name: _filter_eeg_if_needed(bundle.to_mne_evoked(name), kwargs) for name in conds}
    if conds and len(conds) == 1:
        only = next(iter(conds))
        return _filter_eeg_if_needed(bundle.to_mne_evoked(only), kwargs)
    return _filter_eeg_if_needed(bundle.to_mne_evoked(), kwargs)


def _bundle_to_tfr_or_spectrum(bundle: Any, fig_key: str, kwargs: dict[str, Any]) -> Any:
    import mne
    import numpy as np

    from ._inputs import scale_eeg

    is_psd = bundle.aux.get("measure") == "psd"
    if fig_key == "tfr.psd" or (is_psd and fig_key == "topo.topomap"):
        if (spec := bundle.aux.get("spectrum")) is not None:
            return _filter_eeg_if_needed(spec, kwargs)
        psd_2d = bundle.aux.get("psd_2d")
        if psd_2d is None:
            arr = np.asarray(bundle.data, dtype=np.float64)
            psd_2d = arr.mean(axis=0) if arr.ndim == 4 else arr
            if psd_2d.ndim == 3:
                psd_2d = psd_2d.mean(axis=-1)
        power, unit = np.asarray(psd_2d, dtype=np.float64), str(bundle.units.power_unit)
        if unit.lower().startswith("db"):
            power = 10 ** (power / 10)  # a Spectrum holds power
        if unit != "V^2/Hz":
            power = power * (scale_eeg(bundle.units.voltage_unit or "uV") * 1e-6) ** 2
        spec = mne.time_frequency.SpectrumArray(power, _ensure_info(bundle), np.asarray(bundle.freqs_hz, dtype=float))
        return _filter_eeg_if_needed(spec, kwargs)
    if is_psd:
        raise TypeError(
            f"{fig_key} expects time-frequency power/ITC, but this file holds a spectrum (PSD); use bp.tfr.psd."
        )
    arr = np.asarray(bundle.data, dtype=np.float64)
    cube = arr.mean(axis=0) if arr.ndim == 4 else arr
    tfr = mne.time_frequency.AverageTFRArray(
        _ensure_info(bundle),
        cube,
        np.asarray(bundle.times_s, dtype=np.float64),
        np.asarray(bundle.freqs_hz, dtype=np.float64),
        nave=1,
    )
    return _filter_eeg_if_needed(tfr, kwargs)


def _bundle_to_source(bundle: Any) -> Any:
    if (stc := bundle.aux.get("stc")) is not None:
        return stc
    import mne
    import numpy as np

    verts = bundle.aux.get("vertices")
    if verts is not None and bundle.times_s is not None and bundle.times_s.size:
        tstep = float(
            bundle.aux.get("tstep") or (np.median(np.diff(bundle.times_s)) if bundle.times_s.size >= 2 else 1.0)
        )
        return mne.SourceEstimate(
            np.asarray(bundle.data, dtype=np.float64),
            vertices=[np.asarray(v, dtype=int) for v in verts],
            tmin=float(bundle.times_s[0]),
            tstep=tstep,
            subject=bundle.aux.get("subject"),
        )
    return bundle.to_source_payload()["data"]


def _bundle_to_table(bundle: Any, fig_key: str) -> Any:
    import pandas as pd

    df = bundle.aux.get("dataframe")
    if df is None:
        df = pd.DataFrame(bundle.data, columns=list(bundle.ch_names))
    if fig_key in _SQUARE_TABLE_FIGURES and df.shape[1] == df.shape[0] + 1:
        first_col = df.columns[0]
        if not pd.api.types.is_numeric_dtype(df[first_col]):
            indexed = df.set_index(first_col)
            indexed.index.name = None
            return indexed
    return df


def _wrong_bundle_error(bundle: Any, fig_key: str) -> TypeError:
    art = bundle.artifact_type
    fits = _FIGURE_ACCEPTS.get(art, ())
    fit_txt = ", ".join(f"bp.{f}" for f in fits[:5]) + (f" (+{len(fits) - 5} more)" if len(fits) > 5 else "")
    return TypeError(f"bp.{fig_key} cannot plot a {art!r} bundle" + (f"; use {fit_txt}." if fit_txt else "."))


def _convert_bundle(bundle: Any, fig_key: str, kwargs: dict[str, Any], *, arg_pos: int = 0) -> Any:
    art = bundle.artifact_type
    if fig_key == "microstate.templates" and art != "templates" and bundle.templates:
        kwargs.setdefault("info", bundle.info)
        return bundle.templates
    if fig_key not in _FIGURE_ACCEPTS.get(art, ()):
        if not (art in ("waveforms", "epochs") and fig_key == "tfr.waveform_tfr" and arg_pos == 0):
            raise _wrong_bundle_error(bundle, fig_key)

    if art in ("waveforms", "epochs"):
        if fig_key in _SINGLE_TRIAL_FIGURES and bundle.conditions and len(bundle.conditions) >= 2:
            names = list(bundle.conditions.keys())
            raise ValueError(
                f"bp.{fig_key} shows one condition's trials at a time; got {names}. "
                f"Choose one with bundle.pick({names[0]!r})."
            )
        if fig_key in _EPOCHS_FIGURES and art == "epochs":
            return _filter_eeg_if_needed(_bundle_to_epochs(bundle), kwargs)
        return _bundle_to_evoked_or_dict(bundle, kwargs)
    if art == "tfr":
        return _bundle_to_tfr_or_spectrum(bundle, fig_key, kwargs)
    if art == "stats":
        payload = bundle.to_stats_payload()
        if payload.get("times") is not None:
            kwargs.setdefault("times", payload["times"])
        if payload.get("sig_mask") is not None:
            kwargs.setdefault("mask", payload["sig_mask"])
        if payload.get("info") is not None and fig_key in ("stats.topomap", "stats.raster_topomap", "stats.raster"):
            kwargs.setdefault("info", payload["info"])
        if payload.get("channels") and fig_key in ("stats.raster", "stats.raster_topomap"):
            kwargs.setdefault("ch_names", payload["channels"])
        return payload["values"]
    if art == "table":
        return _bundle_to_table(bundle, fig_key)
    if art == "source":
        out = _bundle_to_source(bundle)
        if not hasattr(out, "vertices") and bundle.times_s is not None:
            kwargs.setdefault("times", bundle.times_s)
        return out
    if art == "nifti_volume":
        img = bundle.aux.get("nifti_img")
        if img is None:
            raise TypeError(f"bp.{fig_key} expected a NIfTI image in bundle.aux['nifti_img'].")
        return img
    if art == "ica":
        ica_obj = bundle.aux.get("ica")
        if ica_obj is None:
            raise TypeError(f"bp.{fig_key} expected a fitted MNE ICA object in bundle.aux['ica'].")
        return ica_obj
    if art == "templates":
        payload = bundle.to_microstate_payload()
        if payload.get("info") is not None:
            kwargs.setdefault("info", payload["info"])
        return payload["centers"]
    if art == "segmentation":
        payload = bundle.to_microstate_payload()
        if payload.get("times") is not None:
            kwargs.setdefault("times", payload["times"])
        return [f"S{int(v)}" if int(v) > 0 else "U" for v in payload["labels"]]
    raise _wrong_bundle_error(bundle, fig_key)


def _convert_value(value: Any, fig_key: str, kwargs: dict[str, Any], *, arg_pos: int = 0) -> Any:
    if (
        fig_key in _FIGURE_ACCEPTS["waveforms"]
        and fig_key != "topo.electrodes"
        and hasattr(value, "events")
        and hasattr(value, "event_id")
        and hasattr(value, "average")
        and not hasattr(value, "freqs")
    ):
        raise TypeError("This figure needs averages. Use epochs.average(by_event_type=True).")
    if fig_key.startswith("behavior.") and hasattr(value, "freqs"):
        raise TypeError("Use bp.tfr for frequency data.")
    if _is_bundle(value):
        return _convert_bundle(value, fig_key, kwargs, arg_pos=arg_pos)
    if type(value) is dict:
        out: dict[Any, Any] = {}
        for k, v in value.items():
            if _is_bundle(v) and v.conditions and len(v.conditions) >= 2:
                names = list(v.conditions.keys())
                raise ValueError(
                    f"Cannot put a multi-condition bundle ({names}) inside a dict under {k!r}; "
                    f"choose one condition with bundle.pick({names[0]!r})."
                )
            out[k] = _convert_value(v, fig_key, kwargs, arg_pos=arg_pos)
        return out
    if isinstance(value, list) and any(_is_bundle(item) for item in value):
        return [_convert_bundle(item, fig_key, kwargs, arg_pos=arg_pos) if _is_bundle(item) else item for item in value]
    return value


def loaded_for_figure(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    domain: str,
    name: str,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Convert any ``AnalysisBundle`` in *args* or *kwargs* into what ``bp.<domain>.<name>`` expects."""
    fig_key = f"{domain}.{name}"
    out_kw = dict(kwargs)
    if (fig_key in _FIGURE_ACCEPTS["waveforms"] or domain in ("erp", "topo")) and fig_key != "topo.electrodes":
        key = next((k for k in _DATA_KWARGS if k in kwargs), None)
        value = args[0] if args else kwargs.get(key)
        columns = getattr(value, "columns", ())
        if "raw" in columns or hasattr(value, "first_samp") and hasattr(value, "annotations"):
            raise TypeError("These data are continuous. Epoch the recording first.")
        if fig_key in _FIGURE_ACCEPTS["waveforms"]:
            if "epochs" in columns:
                raise TypeError("This figure needs averages. Use bp.average(data).")
            is_unc = fig_key == "topo.topomap" and any(
                out_kw.get(k) is not None for k in ("error", "method", "uncertainty")
            )
            if (
                not is_unc
                and isinstance(value, list)
                and value
                and all(hasattr(v, "nave") and hasattr(v, "comment") for v in value)
            ):
                names = [(v.comment or "").strip() for v in value]
                if not all(names) or len(set(names)) != len(names):
                    raise TypeError(
                        "A list of Evoked needs different non-empty comments. Use a dict of named conditions."
                    )
                value = value[0] if len(value) == 1 else dict(zip(names, value))
                if args:
                    args = (value, *args[1:])
                else:
                    out_kw[key] = value
    out_args = tuple(_convert_value(val, fig_key, out_kw, arg_pos=i) for i, val in enumerate(args))
    for kw in _DATA_KWARGS:
        if kw in out_kw and out_kw[kw] is not None:
            out_kw[kw] = _convert_value(out_kw[kw], fig_key, out_kw, arg_pos=0)
    return out_args, out_kw
