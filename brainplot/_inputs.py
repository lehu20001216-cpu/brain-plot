"""Small validators shared by the array-facing EEG rendering API."""

import re

import numpy as np


def seconds(times, *, size=None, name="times"):
    """Return a strictly increasing finite 1-D time axis (seconds, never ms)."""
    try:
        values = np.asarray(times, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric time vector in seconds.") from exc
    if (
        values.ndim != 1
        or not values.size
        or not np.isfinite(values).all()
        or np.any(np.diff(values) <= 0)
        or (size is not None and len(values) != size)
    ):
        raise ValueError(
            f"{name} must be a non-empty, finite, strictly increasing 1-D vector"
            f"{f' of length {size}' if size is not None else ''} in seconds."
        )
    if values.size > 1:
        dt = float(np.median(np.diff(values)))
        span = float(values[-1] - values[0])
        # shortcut: rejects seconds sampled slower than 4 Hz over more than 20 s.
        if dt > 0.25 and span > 20.0:
            raise ValueError(
                f"{name} run from {values[0]:.1f} to {values[-1]:.1f} in steps of {dt:.1f}, "
                f"which looks like milliseconds; brainplot takes seconds: pass {name} / 1000."
            )
    return values


def seconds_hint(value, times):
    """Suggest dividing by 1000 when a time or window falls inside ``times`` after conversion from ms to s."""
    first, last = float(times[0]), float(times[-1])
    if isinstance(value, (tuple, list)):
        lo, hi = float(value[0]), float(value[1])
        if first <= lo / 1000 <= last or first <= hi / 1000 <= last:
            return f" Times are in seconds: did you mean ({lo / 1000:g}, {hi / 1000:g})?"
        return ""
    return f" Times are in seconds: did you mean {value / 1000:g}?" if first <= value / 1000 <= last else ""


def measurement_mask(times, lo, hi):
    """Include the nearest sample at each end, as in Evoked.crop, in seconds.

    Irregular axes use an inclusive mask on the explicit sample times.
    """
    t = np.asarray(times, dtype=float)
    if lo <= hi and hi >= t[0] and lo <= t[-1]:
        if lo == hi:
            return np.arange(t.size) == np.argmin(np.abs(t - lo))
        steps = np.diff(t)
        if steps.size and steps[0] > 0 and np.allclose(steps, steps[0], rtol=1e-7, atol=1e-12):
            rate = (len(t) - 1) / (t[-1] - t[0])
            if abs(rate - round(rate)) < 1e-8:
                rate = round(rate)
            # MNE rounds ties to even relative to time zero. An offset
            # grid without an event at zero uses its first sample as origin.
            origin = round(t[0] * rate)
            if abs(t[0] * rate - origin) < 1e-8:
                first, last = np.rint(np.array([lo, hi]) * rate) - origin
            else:
                first, last = np.rint((np.array([lo, hi]) - t[0]) * rate)
            index = np.arange(t.size)
            return (index >= first) & (index <= last)
        mask = (t >= lo - 1e-12) & (t <= hi + 1e-12)
        if mask.any():
            return mask
    raise ValueError(
        f"windows=({lo:g}, {hi:g}) holds no samples (data span {t[0]:g} to {t[-1]:g} s).{seconds_hint((lo, hi), t)}"
    )


def check_time_inside(time, times):
    """Refuse a time the data do not cover, instead of taking the nearest end."""
    first, last = float(times[0]), float(times[-1])
    reach = 0.5 * float(np.median(np.diff(times))) if len(times) > 1 else 1e-9
    if not first - reach <= time <= last + reach:
        hint = seconds_hint(time, times)
        raise ValueError(f"time={time:g} s is outside the data ({first:g} to {last:g} s).{hint}")


def check_flat_evoked_dict(data, caller):
    """Refuse nested ``{group: {condition: ...}}`` dicts with a plain message naming ``split=``."""
    from collections.abc import Mapping

    if isinstance(data, Mapping) and any(isinstance(v, Mapping) for v in data.values()):
        sample_g = next(iter(data))
        sample_c = next(iter(data[sample_g])) if isinstance(data[sample_g], Mapping) and data[sample_g] else "met"
        raise ValueError(
            f"{caller} expects conditions one level deep, not nested dicts like {{group: {{condition: ...}}}}; "
            f'pass a table with split= or flat labels such as "{sample_g} {sample_c}".'
        )


def check_time_orientation(mat, times, *, name="data"):
    """Suggest ``.T`` when ``len(times)`` matches the first axis of a 2-D matrix instead of the last."""
    arr = np.asarray(mat)
    n_times = len(times)
    if arr.ndim == 2 and arr.shape[0] == n_times and arr.shape[1] != n_times:
        raise ValueError(
            f"{name} has shape {arr.shape} (times on axis 0) but times has length {n_times}; "
            f"expected (trials, times). Try {name}.T."
        )


_VOLTAGE_SCALES = {"V": 1e6, "mV": 1e3, "uV": 1.0, "µV": 1.0, "μV": 1.0}
_VOLTAGE_PREFIX = re.compile(r"^(µV|μV|uV|mV|V)(?=$|[^A-Za-z])")


def scale_eeg(unit):
    """Multiplier to express a supplied EEG amplitude in microvolts."""
    try:
        return _VOLTAGE_SCALES[unit]
    except (TypeError, KeyError) as exc:
        raise ValueError("EEG amplitude unit must be 'V', 'mV', or 'µV' ('uV').") from exc


def parse_eeg_unit(unit, *, is_evoked: bool = False) -> tuple[float, str, bool]:
    """Return ``(scale, label, is_voltage)`` for an EEG voltage or custom display unit.

    Plain voltage units (``'V'``, ``'mV'``, ``'uV'``, ``'µV'``) scale to ``'µV'``.
    A unit starting with a voltage unit (such as ``'µV / SD'``) scales like that voltage
    (from SI volts when ``is_evoked`` is True) and keeps the full text as the label.
    Any other non-empty string (such as ``'a.u.'``) draws stored values unscaled with that text.
    """
    if unit is None:
        if is_evoked:
            return 1e6, "µV", True
        raise ValueError("EEG amplitude unit must be 'V', 'mV', or 'µV' ('uV').")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError(f"unit must be a non-empty string; got {unit!r}.")
    if unit in _VOLTAGE_SCALES:
        return (1e6 if is_evoked else _VOLTAGE_SCALES[unit]), "µV", True
    if m := _VOLTAGE_PREFIX.match(unit):
        prefix = m.group(1)
        if is_evoked:
            scale = {"V": 1.0, "mV": 1e3, "uV": 1e6, "µV": 1e6, "μV": 1e6}[prefix]
            return scale, unit, True
        return _VOLTAGE_SCALES[prefix], unit, True
    return 1.0, unit, False


def uniform_centers(times, *, name="times", unit="seconds"):
    """Reject grids that cannot be represented by an evenly spaced image."""
    dt = np.diff(times)
    if not dt.size or not np.isfinite(times).all():
        raise ValueError(f"{name} needs at least two finite, equally spaced sample centers ({unit})")
    atol = 1e-9 if unit == "ms" else 1e-12
    bad = np.flatnonzero(~np.isclose(dt, dt[0], rtol=1e-6, atol=atol))
    if bad.size:
        i = int(bad[0])
        raise ValueError(
            f"{name} must be equally spaced: indices {i} to {i + 1} "
            f"span {dt[i]:.12g} {unit}, expected {dt[0]:.12g} {unit}"
        )


def require_voltage(info):
    """Check selected potential channels before applying the SI scale."""
    from mne.io.constants import FIFF

    for ch in info["chs"]:
        if ch["unit"] != FIFF.FIFF_UNIT_V:
            raise ValueError(f"{ch['ch_name']}: FIFF unit {int(ch['unit'])}; expected volts (V)")


def mean_evoked(evokeds, name):
    """The mean ``Evoked`` of several people, every one counted once."""
    import mne

    first = evokeds[0]
    for i, ev in enumerate(evokeds):
        for what, same in (
            ("channels", ev.ch_names == first.ch_names),
            ("samples", ev.times.shape == first.times.shape and np.allclose(ev.times, first.times, rtol=0, atol=1e-9)),
            ("bad channels", set(ev.info["bads"]) == set(first.info["bads"])),
        ):
            if not same:
                raise ValueError(f"{name}: average {i} has other {what} than average 0, so they have no mean.")
        check_channels(ev.data, ev.ch_names, f"{name}, average {i}")
    out = first.copy() if len(evokeds) == 1 else mne.grand_average(evokeds, interpolate_bads=False, drop_bads=False)
    out.nave, out.comment = len(evokeds), str(name)
    return out


def averaged(data, name=""):
    """Lists of ``Evoked``, one per person, as their mean; anything else as it is."""
    if type(data) is dict:
        return {k: averaged(v, k) for k, v in data.items()}
    several = isinstance(data, list) and data and all(hasattr(v, "nave") and hasattr(v, "ch_names") for v in data)
    return mean_evoked(data, name or "data") if several else data


def check_mne_volts(values, caller):
    """Refuse MNE EEG data whose amplitude looks like µV rather than volts (peak > 0.01 V)."""
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size:
        peak = float(np.max(np.abs(finite)))
        if peak > 0.01:
            raise ValueError(
                f"{caller}() received MNE EEG data with max |amplitude| = {peak:.3g} V, "
                "which looks like µV rather than volts. Divide the data by 1e6 before creating the Evoked or Epochs."
            )


def check_channels(values, names, what):
    """Refuse NaN and infinite values, naming the channels that hold them; ``values`` has channels first."""
    broken = np.flatnonzero(~np.isfinite(values).reshape(len(values), -1).all(axis=1))
    if broken.size:
        shown = [str(names[i]) if names is not None else f"row {i}" for i in broken]
        more = f" and {len(shown) - 6} more" if len(shown) > 6 else ""
        raise ValueError(
            f"{what}: {', '.join(shown[:6])}{more} must be finite. Mark bad channels with info['bads'], or interpolate them."
        )
