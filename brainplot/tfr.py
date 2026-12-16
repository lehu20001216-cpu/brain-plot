"""Time-frequency & spectral domain namespace (``brainplot.tfr`` / ``bp.tfr``).

Consolidates time-frequency power, inter-trial coherence (ITC), power spectral
density (PSD), band-power topomaps, and time-frequency/sensor cluster rasters::

    import brainplot as bp

    disp = bp.tfr.plot(tfr_obj, kind="power", unit="dB")
    disp = bp.tfr.plot(spectrum, kind="psd", bands=True)
    disp = bp.tfr.plot(tvals, kind="cluster", times=times, channels=ch_names)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ._adapters import extract_spectrum, is_spec_input
from ._display import Display
from ._namespace import make_callable_namespace, validate_kind

__all__ = ["plot", "power", "itc", "psd", "cluster"]

_TFR_KINDS = ("power", "itc", "psd", "psd_topomap", "cluster")


def _plot_psd_direct(data: Any, psd_values: Any = None, **kwargs: Any) -> Any:
    import numpy as np

    from ._render.spectral import plot_psd
    from .compute import compute_psd_welch

    if hasattr(data, "freqs") and hasattr(data, "get_data"):
        picks = kwargs.pop("picks", None)
        average_channels = kwargs.pop("average_channels", True)
        freqs, values, sem, _ = extract_spectrum(data, picks=picks, average_channels=average_channels)
        if sem is not None and "sem" not in kwargs:
            kwargs["sem"] = sem
        return plot_psd(freqs, values, **kwargs)
    if psd_values is not None and not isinstance(psd_values, bool):
        return plot_psd(data, psd_values, **kwargs)
    if "freqs" in kwargs and kwargs["freqs"] is not None:
        freqs = kwargs.pop("freqs")
        return plot_psd(freqs, data, **kwargs)

    # Auto-compute Welch PSD from MNE Raw / Epochs or time-series arrays with sfreq=
    mod = (type(data).__module__ or "").split(".", 1)[0]
    cls_name = type(data).__name__
    is_mne_ts = mod == "mne" and ("Raw" in cls_name or "Epochs" in cls_name)
    if is_mne_ts or "sfreq" in kwargs:
        sfreq = kwargs.pop("sfreq", None)
        n_fft = kwargs.pop("n_fft", None)
        picks = kwargs.pop("picks", None)
        average_channels = kwargs.pop("average_channels", True)
        fmin_req = kwargs.get("fmin")
        fmax_req = kwargs.get("fmax")
        freqs, pxx = compute_psd_welch(
            data,
            sfreq=sfreq,
            fmin=1.0 if fmin_req is None else float(fmin_req),
            fmax=40.0 if fmax_req is None else float(fmax_req),
            n_fft=n_fft,
            picks=picks,
        )
        sem = None
        if pxx.ndim == 3:
            # (n_epochs, n_ch, n_freqs) -> average channels then mean/SEM over epochs
            ep_psd = pxx.mean(axis=1)
            values = ep_psd.mean(axis=0)
            if ep_psd.shape[0] >= 2:
                sem = ep_psd.std(axis=0, ddof=1) / np.sqrt(ep_psd.shape[0])
        elif pxx.ndim == 2 and average_channels:
            values = pxx.mean(axis=0)
            if pxx.shape[0] >= 2:
                sem = pxx.std(axis=0, ddof=1) / np.sqrt(pxx.shape[0])
        else:
            values = pxx
        if sem is not None and "sem" not in kwargs:
            kwargs["sem"] = sem
        ax = plot_psd(freqs, values, **kwargs)
        ax.figure._brainplot_provenance = {
            "steps": [
                {
                    "step": "compute_psd_welch",
                    "status": "applied",
                    "params": {
                        "fmin": 1.0 if fmin_req is None else float(fmin_req),
                        "fmax": 40.0 if fmax_req is None else float(fmax_req),
                        "n_fft": n_fft,
                    },
                }
            ]
        }
        return ax

    raise ValueError(
        "Direct bp.tfr.plot(..., kind='psd') requires an MNE Spectrum, MNE Raw/Epochs, "
        "(freqs, psd), (psd, freqs=freqs), or a time-series array with sfreq=."
    )


def plot(
    data: Any,
    values: Any = None,
    *,
    kind: str = "power",
    show: bool | int = True,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot time-frequency power, ITC, PSD spectra, band topomaps, or cluster rasters.

    Parameters
    ----------
    data : AverageTFR | EpochsTFR | Spectrum | array-like | str | Path | dict
        MNE spectral/TFR object, NumPy array, or declarative JSON spec path/dict.
    values : array-like | mne.Info | bool | int | None, optional
        Optional second positional argument:
        - For ``kind='psd'``: PSD values when ``data`` is ``freqs``.
        - For ``kind='psd_topomap'``: ``mne.Info`` when ``data`` is a 1-D channel array.
        - In declarative spec mode: optional ``show`` flag for compatibility.
    kind : {'power', 'itc', 'psd', 'psd_topomap', 'cluster'}, default 'power'
        Plot type within the time-frequency/spectral domain.
    show : bool | int, default True
        Display PNGs inline in notebooks (declarative spec mode).
    **kwargs
        Forwarded to the underlying renderer (e.g. ``times``, ``freqs``, ``unit``,
        ``bands``, ``sig_mask``, ``channels``, ``ax``, ``cax``, ``style``).

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _TFR_KINDS, "tfr")

    if kind == "psd":
        if is_spec_input(data):
            use_show = show if values is None else values
            return _bp._plot("psd", data, use_show)
        ax = _plot_psd_direct(data, values, **kwargs)
        return _bp._wrap_display(ax, kind="psd")

    if kind == "psd_topomap":
        from ._render.spectral import plot_psd_topomap

        info = kwargs.pop("info", values)
        if info is None:
            raise ValueError("bp.tfr.plot(..., kind='psd_topomap') requires info= (mne.Info).")
        ax = plot_psd_topomap(data, info, **kwargs)
        return _bp._wrap_display(ax, kind="psd_topomap")

    if kind == "cluster":
        if is_spec_input(data):
            use_show = show if values is None else values
            return _bp._plot("cluster", data, use_show)
        from ._render.spectral import plot_cluster_raster

        ax = plot_cluster_raster(data, **kwargs)
        return _bp._wrap_display(ax, kind="cluster")

    # kind in ("power", "itc")
    if is_spec_input(data):
        use_show = show if values is None else values
        return _bp._plot("tfr", data, use_show)
    import numpy as np

    from ._render.spectral import plot_tfr
    from .compute import apply_tfr_baseline, compute_tfr_from_epochs

    baseline = kwargs.pop("baseline", None)
    baseline_mode = kwargs.pop("baseline_mode", "logratio")
    force = bool(kwargs.pop("force", False))
    n_cycles = kwargs.pop("n_cycles", None)
    tfr_method = kwargs.pop("tfr_method", "morlet")
    prov_steps: list[dict[str, Any]] = []

    plot_data = data
    mod = (type(data).__module__ or "").split(".", 1)[0]
    if mod == "mne" and "Epochs" in type(data).__name__ and not hasattr(data, "freqs"):
        freqs = kwargs.pop("freqs", None)
        if freqs is None:
            freqs = np.arange(4.0, 35.0, 2.0)
        picks = kwargs.pop("picks", None)
        res = compute_tfr_from_epochs(
            data,
            freqs,
            n_cycles=n_cycles,
            method=tfr_method,
            baseline=None,
            baseline_mode=baseline_mode,
            picks=picks,
            return_itc=(kind == "itc"),
        )
        prov_steps.append(
            {
                "step": "compute_tfr_from_epochs",
                "status": "applied",
                "params": {"method": tfr_method, "kind": kind},
            }
        )
        plot_data = res[1] if kind == "itc" else res
        if baseline is not None and kind == "power":
            plot_data, bl_prov = apply_tfr_baseline(
                plot_data,
                baseline=baseline,
                mode=baseline_mode,
                force=force,
                return_provenance=True,
            )
            prov_steps.extend(bl_prov["steps"])
        if "reduce" not in kwargs and hasattr(plot_data, "data") and plot_data.data.shape[0] > 1:
            kwargs["reduce"] = "mean"
    elif baseline is not None and kind == "power":
        plot_data, bl_prov = apply_tfr_baseline(
            plot_data,
            times=kwargs.get("times"),
            baseline=baseline,
            mode=baseline_mode,
            force=force,
            return_provenance=True,
        )
        prov_steps.extend(bl_prov["steps"])

    kwargs.setdefault("measure", kind)
    ax = plot_tfr(plot_data, **kwargs)
    if prov_steps:
        ax.figure._brainplot_provenance = {"steps": prov_steps}
    return _bp._wrap_display(ax, kind="tfr")


def power(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.tfr.plot(data, kind='power', ...)``."""
    return plot(data, kind="power", show=show, **kwargs)


def itc(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.tfr.plot(data, kind='itc', ...)``."""
    return plot(data, kind="itc", show=show, **kwargs)


def psd(data: Any, psd_values: Any = None, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.tfr.plot(data, psd_values, kind='psd', ...)``."""
    return plot(data, psd_values, kind="psd", show=show, **kwargs)


def cluster(data: Any, *, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    """Convenience alias for ``bp.tfr.plot(data, kind='cluster', ...)``."""
    return plot(data, kind="cluster", show=show, **kwargs)


def _legacy_call(spec_or_data: Any, show: bool | int = True, **kwargs: Any) -> Display | list[Path]:
    return plot(spec_or_data, kind="power", show=show, **kwargs)


make_callable_namespace(__name__, _legacy_call, old_name="brainplot.tfr(...)", new_target="brainplot.tfr.plot(...)")
