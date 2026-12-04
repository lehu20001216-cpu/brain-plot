"""Small validators shared by the array-facing EEG rendering API."""

import numpy as np


def seconds(times, *, size=None, name="times"):
    """Return a strictly increasing finite 1-D time axis (seconds, never ms)."""
    try:
        values = np.asarray(times, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric time vector; times 单位为秒 (times are in seconds)") from exc
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or np.any(np.diff(values) <= 0) or (size is not None and len(values) != size)):
        raise ValueError(f"{name} must be a non-empty, finite, strictly increasing 1-D vector"
                         f"{f' of length {size}' if size is not None else ''}; "
                         "times 单位为秒 (times are in seconds)")
    return values


def scale_eeg(unit):
    """Multiplier to express a supplied EEG amplitude in microvolts."""
    try:
        return {"V": 1e6, "mV": 1e3, "uV": 1., "µV": 1., "μV": 1.}[unit]
    except (TypeError, KeyError) as exc:
        raise ValueError("EEG amplitude unit must be 'V', 'mV' or 'µV' ('uV'); "
                         "times 单位为秒 (times are in seconds)") from exc
