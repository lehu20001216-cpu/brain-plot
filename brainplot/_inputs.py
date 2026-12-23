"""Small validators shared by the array-facing EEG rendering API."""

import numpy as np


def seconds(times, *, size=None, name="times"):
    """Return a strictly increasing finite 1-D time axis (seconds, never ms)."""
    try:
        values = np.asarray(times, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric time vector; times 单位为秒 (times are in seconds)") from exc
    if (
        values.ndim != 1
        or not values.size
        or not np.isfinite(values).all()
        or np.any(np.diff(values) <= 0)
        or (size is not None and len(values) != size)
    ):
        raise ValueError(
            f"{name} must be a non-empty, finite, strictly increasing 1-D vector"
            f"{f' of length {size}' if size is not None else ''}; "
            "times 单位为秒 (times are in seconds)"
        )
    return values


def scale_eeg(unit):
    """Multiplier to express a supplied EEG amplitude in microvolts."""
    try:
        return {"V": 1e6, "mV": 1e3, "uV": 1.0, "µV": 1.0, "μV": 1.0}[unit]
    except (TypeError, KeyError) as exc:
        raise ValueError(
            "EEG amplitude unit must be 'V', 'mV' or 'µV' ('uV'); times 单位为秒 (times are in seconds)"
        ) from exc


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


def check_channels(values, names, what):
    """Refuse NaN and infinite values, naming the channels that hold them; ``values`` has channels first."""
    broken = np.flatnonzero(~np.isfinite(values).reshape(len(values), -1).all(axis=1))
    if broken.size:
        shown = [str(names[i]) if names is not None else f"row {i}" for i in broken]
        more = f" and {len(shown) - 6} more" if len(shown) > 6 else ""
        raise ValueError(
            f"{what}: {', '.join(shown[:6])}{more} must be finite. Mark bad channels with info['bads'], or interpolate them."
        )
