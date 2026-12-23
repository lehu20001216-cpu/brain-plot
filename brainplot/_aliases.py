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
    "canonical_figure",
    "current_caller",
    "figure_aliases",
    "mne_hint",
    "resolve_aliases",
    "rewrite_type_error",
]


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
    "erp.waveform_topomap",  # gif= mode
    "tfr.psd",
    "microstate.tanova",
    "decoding.decoding",
    "stats.timecourse",
    "stats.sweep",
    "behavior.quantiles",
    "eye.pupil",
    "eye.looks",
)

_POLARITY_FIGURES = (
    "erp.waveform",
    "erp.difference",
    "erp.butterfly",
    "erp.waveform_topomap",
    "erp.butterfly_topomap",
    "erp.erpimage_waveform",
    "tfr.waveform_tfr",
    "source.envelope_waveform",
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
        ("erp.waveform_topomap", "topo.topomap", "stats.raster_topomap", "source.cortex"),
        "window",
        Alias("windows", when=_not_bool),
    )
    add(("stats.raster",), "highlight_window", Alias("windows"))
    add(
        ("microstate.templates_butterfly_ribbon", "microstate.templates_gfp"),
        "window_ms",
        Alias("windows", convert=_ms_window_to_s),
    )

    add(("topo.topomap", "microstate.templates"), "axes", Alias("ax"))
    add(_FIGSIZE_FIGURES, "figsize", Alias("size_mm", convert=_inches_to_mm))

    add(("topo.topomap",), "vmax", Alias("vlim", convert=_vmax_to_vlim))
    add(("source.cortex",), "clim", Alias("vlim"))

    add(("stats.raster", "stats.raster_topomap", "stats.topomap"), "channels", Alias("ch_names"))
    add(_POLARITY_FIGURES, "polarity", Alias("invert_y", convert=_polarity_to_invert_y))

    add(_REDUCE_FIGURES, "reduce", Alias("combine"))
    add(("tfr.psd",), "average_channels", Alias("combine", convert=_avg_ch_to_combine))

    # decoding.auto routes to decoding.decoding or decoding.generalization
    table["decoding.auto"] = dict(table["decoding.decoding"])
    return table


DEPRECATED_ALIASES: dict[str, dict[str, Alias]] = _build_table()

current_caller: ContextVar[str | None] = ContextVar("brainplot_caller", default=None)


def canonical_figure(domain: str, kind: str) -> str:
    """Resolve an old or current ``(domain, kind)`` pair to its canonical ``"domain.figure"`` key."""
    if kind in OLD_KINDS.get(domain, {}):
        new, _ = OLD_KINDS[domain][kind]
        return new if "." in new else f"{domain}.{new}"
    return f"{domain}.{kind}"


def figure_aliases(figure_key: str) -> dict[str, Alias]:
    """Deprecated aliases for ``"domain.figure"``."""
    return DEPRECATED_ALIASES.get(figure_key, {})


def resolve_aliases(figure_key: str, kwargs: dict[str, Any], *, caller: str | None = None) -> None:
    """Rewrite deprecated parameter names in-place with ``FutureWarning``; refuse simultaneous old + new."""
    aliases = figure_aliases(figure_key)
    if not aliases:
        return
    who = caller or figure_key.split(".")[-1]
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
        if figure_key == "erp.waveform_topomap":
            return "; its panels set the size of the figure"
        return _figsize_hint(value)
    if key == "axes":
        return "; use ax=" if "ax" in known else None
    if key in ("tmin", "tmax"):
        if figure_key == "topo.topomap":
            return "; use windows=(tmin, tmax) in seconds (or times= for time points)"
        return "; use xlim=(tmin, tmax) in seconds"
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
        if "windows" in known:
            return "; use windows=[(t0, t1)] to shade intervals, or call d.ax.axvline(t) on the returned Display"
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
