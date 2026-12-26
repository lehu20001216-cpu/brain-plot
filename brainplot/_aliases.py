"""Centralized table of deprecated parameter aliases, MNE parameter hints, and user-facing error names.

Every deprecated parameter name lives in this one module, keyed by canonical ``"domain.figure"`` name, so old names
never scatter across individual plotting functions.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from numbers import Real
import re
from typing import Any

from ._namespace import OLD_KINDS, warn_renamed

__all__ = [
    "Alias",
    "DEPRECATED_ALIASES",
    "STYLE_MODES",
    "TFR_BASELINE_MODES",
    "canonical_figure",
    "current_caller",
    "current_user_kwargs",
    "figure_aliases",
    "mne_hint",
    "resolve_aliases",
    "resolve_style_mode_arg",
    "rewrite_type_error",
]

STYLE_MODES: tuple[str, ...] = ("house", "fidelity", "ppt")
TFR_BASELINE_MODES: tuple[str, ...] = ("mean", "ratio", "logratio", "percent", "zscore", "zlogratio")
_TFR_BASELINE_FIGURES: frozenset[str] = frozenset({"tfr.tfr", "tfr.tfr_topomap", "tfr.waveform_tfr"})


@dataclass(frozen=True)
class Alias:
    """One deprecated parameter name and how it maps to the canonical name."""

    new: str
    when: Callable[[Any], bool] | None = None
    convert: Callable[[Any], Any] | None = None


def _not_bool(value: Any) -> bool:
    return not isinstance(value, bool)


def _ms_window_to_s(value: Any) -> tuple[float, float]:
    lo, hi = value
    return float(lo) / 1000.0, float(hi) / 1000.0


def _s_to_ms(value: Any) -> float:
    return float(value) * 1000.0


def _inches_to_mm(value: Any) -> tuple[float, float]:
    w, h = value
    return float(w) * 25.4, float(h) * 25.4


def _vmax_to_vlim(value: Any) -> tuple[float, float]:
    v = float(value)
    return -v, v


def _polarity_to_invert_y(value: Any) -> bool:
    if value == "negative_up":
        return True
    if value == "positive_up":
        return False
    raise ValueError(f"polarity must be 'negative_up' or 'positive_up'; got {value!r}.")


def _bool_to_se(value: Any) -> Any:
    return "se" if value else False


def _avg_ch_to_combine(value: Any) -> Any:
    return "mean" if value else False


_SIG_MASK_FIGURES = (
    "erp.difference",
    "erp.gfp",
    "tfr.tfr",
    "microstate.tanova",
    "microstate.tanova_gfp_topomap",
    "decoding.decoding",
    "decoding.generalization",
    "decoding.confusion",
    "stats.raster",
    "stats.topomap",
    "stats.timecourse",
    "stats.heatmap",
    "stats.raster_topomap",
    "behavior.quantiles",
    "eye.pupil",
    "eye.looks",
)

_BAND_CI_FIGURES = (
    "erp.waveform",
    "erp.difference",
    "erp.gfp",
    "erp.waveform_topomap",
    "erp.waveform_topomap_bar",  # gif= mode
    "tfr.psd",
    "microstate.tanova",
    "decoding.decoding",
    "stats.timecourse",
    "stats.sweep",
    "stats.topomap_waveform",
    "behavior.quantiles",
    "eye.pupil",
    "eye.looks",
)

# windows= shaded their curves before it was called mask_window=
_SHADED_FIGURES = (
    "erp.waveform",
    "erp.difference",
    "erp.gfp",
    "microstate.tanova",
    "stats.timecourse",
    "stats.raster",
    "behavior.quantiles",
    "eye.pupil",
    "tfr.waveform_tfr",
    "source.envelope_waveform",
)

_POLARITY_FIGURES = (
    "erp.waveform",
    "erp.difference",
    "erp.butterfly",
    "erp.waveform_topomap",
    "erp.waveform_topomap_bar",
    "erp.butterfly_topomap",
    "erp.erpimage_waveform",
    "tfr.waveform_tfr",
    "source.envelope_waveform",
    "stats.topomap_waveform",
)

_REDUCE_FIGURES = (
    "erp.waveform",
    "erp.difference",
    "erp.butterfly",
    "tfr.tfr",
    "microstate.gfp",
)

_FIGSIZE_FIGURES = (
    "erp.butterfly_topomap",
    "tfr.tfr_topomap",
    "microstate.templates",
)


_STATE_FIGURES = ("gfp", "ribbon", "share", "coverage")


def _build_table() -> dict[str, dict[str, Alias]]:
    table: dict[str, dict[str, Alias]] = {}

    def add(figures: Iterable[str], old: str, alias: Alias) -> None:
        for fig in figures:
            table.setdefault(fig, {})[old] = alias

    add(_SIG_MASK_FIGURES, "sig_mask", Alias("mask"))
    add(("erp.waveform", "tfr.tfr"), "significance_mask", Alias("mask"))

    add(_BAND_CI_FIGURES, "band", Alias("ci", when=_not_bool))
    add(("tfr.psd", "decoding.decoding"), "sem", Alias("ci"))
    add(("decoding.decoding",), "auto_sem", Alias("ci", convert=_bool_to_se))
    add(("erp.erpimage_waveform",), "show_ci", Alias("ci", convert=_bool_to_se))

    add(("topo.topomap",), "time", Alias("times"))

    add(
        ("erp.waveform_topomap", "erp.waveform_topomap_bar", "topo.topomap", "stats.raster_topomap", "source.cortex"),
        "window",
        Alias("windows", when=_not_bool),
    )
    add(("stats.raster",), "highlight_window", Alias("mask_window"))
    add(_SHADED_FIGURES, "windows", Alias("mask_window", when=_not_bool))
    add(
        ("microstate.templates_butterfly_ribbon", "microstate.templates_gfp"),
        "window_ms",
        Alias("windows", convert=_ms_window_to_s),
    )

    add(("topo.topomap", "microstate.templates"), "axes", Alias("ax"))
    add(_FIGSIZE_FIGURES, "figsize", Alias("size_mm", convert=_inches_to_mm))

    add([f"microstate.{f}" for f in _STATE_FIGURES], "state_colors", Alias("colors"))

    add(("topo.topomap",), "vmax", Alias("vlim", convert=_vmax_to_vlim))
    add(("source.cortex",), "clim", Alias("vlim"))

    add(("stats.raster", "stats.raster_topomap", "stats.topomap"), "channels", Alias("ch_names"))
    add(_POLARITY_FIGURES, "polarity", Alias("invert_y", convert=_polarity_to_invert_y))

    add(_REDUCE_FIGURES, "reduce", Alias("combine"))
    add(("tfr.psd",), "average_channels", Alias("combine", convert=_avg_ch_to_combine))

    dist = [f"{d}.{n}" for d in ("behavior", "stats") for n in ("histogram", "ecdf", "qq")]
    add(dist, "value", Alias("x"))
    add(dist, "group", Alias("hue"))
    add(("microstate.templates_gfp", "microstate.templates_butterfly_ribbon"), "min_segment_ms", Alias("min_ms"))
    add(("microstate.templates_butterfly_ribbon",), "centers", Alias("templates"))
    add(("microstate.templates_butterfly_ribbon",), "data", Alias("evoked"))
    add(("microstate.templates_gfp",), "templates_by_method", Alias("templates"))
    add(("erp.butterfly_topomap",), "min_peak_distance_s", Alias("min_peak_distance_ms", convert=_s_to_ms))

    # decoding.auto routes to decoding.decoding or decoding.generalization
    table["decoding.auto"] = dict(table["decoding.decoding"])
    return table


DEPRECATED_ALIASES: dict[str, dict[str, Alias]] = _build_table()

current_caller: ContextVar[str | None] = ContextVar("brainplot_caller", default=None)
current_user_kwargs: ContextVar[frozenset[str] | None] = ContextVar("brainplot_user_kwargs", default=None)


def canonical_figure(domain: str, kind: str) -> str:
    """Resolve an old or current ``(domain, kind)`` pair to its canonical ``"domain.figure"`` key."""
    if kind in OLD_KINDS.get(domain, {}):
        new, _ = OLD_KINDS[domain][kind]
        return new if "." in new else f"{domain}.{new}"
    return f"{domain}.{kind}"


def figure_aliases(figure_key: str) -> dict[str, Alias]:
    """Deprecated aliases for ``"domain.figure"``."""
    return DEPRECATED_ALIASES.get(figure_key, {})


def resolve_style_mode_arg(caller: str, style_mode: str | None, legacy: dict[str, Any]) -> str | None:
    """Accept deprecated ``mode=`` on style/QA functions, warning and refusing simultaneous ``style_mode=``."""
    if not legacy:
        return style_mode
    if "mode" not in legacy:
        bad = next(iter(legacy))
        raise TypeError(f"{caller}() got an unexpected keyword argument {bad!r}")
    old_val = legacy.pop("mode")
    if legacy:
        bad = next(iter(legacy))
        raise TypeError(f"{caller}() got an unexpected keyword argument {bad!r}")
    if style_mode is not None:
        raise TypeError(f"{caller}: cannot pass both 'mode' and 'style_mode'; use 'style_mode' only.")
    warn_renamed("mode=", "style_mode=")
    return old_val


def _resolve_mode_alias(figure_key: str, kwargs: dict[str, Any], who: str) -> None:
    """Route ``mode=`` to baseline mode (on TFR maps) or legacy ``style_mode=`` with clear errors."""
    if figure_key in _TFR_BASELINE_FIGURES:
        if "mode" in kwargs:
            val = kwargs["mode"]
            if isinstance(val, str) and val.strip().lower() in STYLE_MODES:
                if "style_mode" in kwargs:
                    raise TypeError(f"{who}: cannot pass both 'mode' and 'style_mode'; use 'style_mode' only.")
                del kwargs["mode"]
                kwargs["style_mode"] = val
                warn_renamed("mode=", "style_mode=")
            elif "baseline_mode" in kwargs:
                raise TypeError(f"{who}: cannot pass both 'mode' and 'baseline_mode'; use 'mode' only.")
        if "baseline_mode" in kwargs:
            bval = kwargs.pop("baseline_mode")
            warn_renamed("baseline_mode=", "mode=")
            if bval is not None:
                kwargs["mode"] = bval
        return

    if "mode" not in kwargs:
        return
    val = kwargs["mode"]
    if "style_mode" in kwargs:
        raise TypeError(f"{who}: cannot pass both 'mode' and 'style_mode'; use 'style_mode' only.")
    if val is None:
        del kwargs["mode"]
        warn_renamed("mode=", "style_mode=")
        return
    if isinstance(val, str) and val.strip().lower() in STYLE_MODES:
        del kwargs["mode"]
        kwargs["style_mode"] = val
        warn_renamed("mode=", "style_mode=")
        return
    if isinstance(val, str) and val.strip().lower() in TFR_BASELINE_MODES:
        raise ValueError(
            f"{who}: mode={val!r} is for time-frequency baseline correction, and this figure has no baseline "
            "correction. To change the style mode, use style_mode=."
        )
    raise ValueError(
        f"{who}: unknown mode={val!r}; this figure has no baseline correction. "
        "To change the style mode, use style_mode= ('house' or 'fidelity')."
    )


def resolve_aliases(figure_key: str, kwargs: dict[str, Any], *, caller: str | None = None) -> None:
    """Rewrite deprecated parameter names in-place with ``FutureWarning``; refuse simultaneous old + new."""
    who = caller or figure_key.split(".")[-1]
    _resolve_mode_alias(figure_key, kwargs, who)
    aliases = figure_aliases(figure_key)
    if not aliases:
        return
    seen_new: dict[str, str] = {}
    for old, spec in aliases.items():
        if old not in kwargs:
            continue
        val = kwargs[old]
        if spec.when is not None and not spec.when(val):
            continue
        if spec.new in kwargs:
            other = seen_new.get(spec.new, spec.new)
            raise TypeError(f"{who}: cannot pass both {old!r} and {other!r}; use {spec.new!r} only.")
        del kwargs[old]
        if val is None:
            warn_renamed(f"{old}=", f"{spec.new}=")
            seen_new[spec.new] = old
            continue
        converted = spec.convert(val) if spec.convert is not None else val
        kwargs[spec.new] = converted
        seen_new[spec.new] = old
        warn_renamed(f"{old}=", f"{spec.new}=")


# ---------------------------------------------------------------- MNE keyword hints


def _figsize_hint(value: Any) -> str:
    if (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(v, Real) and not isinstance(v, bool) for v in value)
    ):
        w_mm, h_mm = float(value[0]) * 25.4, float(value[1]) * 25.4
        return f"; use size_mm=({w_mm:.0f}, {h_mm:.0f}) (width and height in millimetres)"
    return "; use size_mm=(width_mm, height_mm) in millimetres"


def mne_hint(
    figure_key: str,
    key: str,
    value: Any,
    allowed: Iterable[str],
) -> str | None:
    """Return a targeted brainplot hint for a common MNE/Matplotlib keyword, filtered to what *figure_key* supports."""
    known = set(allowed)
    if key == "figsize":
        return _figsize_hint(value)
    if key == "axes":
        return "; use ax=" if "ax" in known else None
    if key in ("tmin", "tmax"):
        if figure_key == "topo.topomap":
            return "; use windows=(tmin, tmax) in seconds (or times= for time points)"
        return "; use xlim=(tmin, tmax) in seconds"
    if key in ("state", "states") and figure_key == "microstate.gfp":
        return "; use labels= for the state of every sample"
    if key == "show":
        return "; brainplot returns a Display without opening a window (use .save(...) to write a file)"
    if key == "styles":
        opts = [x for x in ("parts", "line_width", "linestyles", "line_style") if x in known]
        if opts:
            shown = ", ".join(f"{o}=" for o in opts)
            return f"; use {shown}"
        return None
    if key == "linestyles":
        if "line_style" in known:
            return "; use line_style= or parts={'line': {'style': ...}}"
        return None
    if key == "vlines":
        if "mask_window" in known:
            return "; use mask_window=[(t0, t1)] to shade intervals, or call d.ax.axvline(t) on the returned Display"
        if "event_line" in known:
            return "; call d.ax.axvline(t) on the returned Display"
        return None
    if key == "contours":
        if "contour" in known:
            return "; use contour=False to hide contours, or contour_width= / parts={'contour': ...}"
        return None
    if key == "show_names":
        if "names" in known:
            return "; use names=True to show channel names"
        return None
    if key == "ci":
        if figure_key == "topo.topomap":
            return "; use uncertainty= or error='se' for uncertainty maps"
        return "; this figure does not draw confidence intervals"
    if key == "combine":
        return "; use bp.erp.gfp(...) for global field power, or pass explicit picks="
    if key == "dB" and ("db" in known or figure_key == "tfr.psd"):
        return "; use db="
    if key == "hue" and "hue" not in known:
        from ._design import splits

        if splits(figure_key.split(".")[-1]):
            return "; this figure has no hue=; use split= for one panel per level"
        return None
    if key == "times" and figure_key == "erp.waveform_topomap":
        return "; use windows=(start, stop) or windows=[(start, stop, name), ...] in seconds"
    return None


def rewrite_type_error(
    exc: TypeError,
    caller: str,
    *,
    figure_key: str = "",
    kwargs: Mapping[str, Any] | None = None,
    allowed: Iterable[str] = (),
) -> TypeError | None:
    """Rewrite an internal renderer ``TypeError`` so it names the user-called function and gives MNE hints."""
    msg = str(exc)
    wrong = re.search(r"unexpected keyword argument '(\w+)'", msg)
    if wrong:
        key = wrong.group(1)
        user_keys = current_user_kwargs.get()
        if user_keys is not None and key not in user_keys:
            return None
        hint = mne_hint(figure_key, key, (kwargs or {}).get(key), allowed)
        if hint is not None:
            return TypeError(f"{caller} does not take {key!r}{hint}.")
        return None
    patched = re.sub(
        r"^(?:[\w.]+\.)?(\w+)\(\) ((?:missing \d+ required|takes |got multiple values))",
        rf"{caller}() \2",
        msg,
    )
    if patched != msg:
        return TypeError(patched)
    return None
