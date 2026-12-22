"""Shared perceptual color-science helpers for brainplot and brain-plot scripts.

Pure NumPy + matplotlib.colors math — no pyplot, backend selection, or font registration.
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import to_rgb

# Machado (2009) linear-sRGB dichromacy simulation matrices (severity 1.0).
CVD: dict[str, np.ndarray] = {
    "deutan": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=float,
    ),
    "protan": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=float,
    ),
}

_SRGB_TO_XYZ_D65 = np.array(
    [
        [0.4124, 0.3576, 0.1805],
        [0.2126, 0.7152, 0.0722],
        [0.0193, 0.1192, 0.9505],
    ],
    dtype=float,
)
_D65_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=float)
_LUMINANCE_WEIGHTS = np.array([0.2126, 0.7152, 0.0722], dtype=float)


def srgb_to_linear(rgb) -> np.ndarray:
    """Convert sRGB values in [0, 1] (shape (3,) or (..., 3)) to linear RGB."""
    c = np.asarray(rgb, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_rgb(color) -> np.ndarray:
    """Parse any Matplotlib color specification and return linear RGB (shape (3,))."""
    return srgb_to_linear(to_rgb(color))


def cielab_from_linear(lin) -> np.ndarray:
    """Convert linear RGB (shape (3,) or (..., 3)) to CIE L*a*b* under D65 illuminant."""
    arr = np.asarray(lin, dtype=float)
    xyz = arr @ _SRGB_TO_XYZ_D65.T
    f = xyz / _D65_WHITE
    f = np.where(f > 0.008856, np.cbrt(np.maximum(f, 0.0)), 7.787 * f + 16.0 / 116.0)
    return np.stack(
        [116.0 * f[..., 1] - 16.0, 500.0 * (f[..., 0] - f[..., 1]), 200.0 * (f[..., 1] - f[..., 2])],
        axis=-1,
    )


def ink(color) -> str:
    """Choose 'black' or 'white' foreground ink based on relative luminance (0.3 cutoff)."""
    return "black" if float(_LUMINANCE_WEIGHTS @ linear_rgb(color)) > 0.3 else "white"


def tint(color, amount: float = 0.5) -> str:
    """Mix a color with white by ``amount`` (0 keeps it, 1 gives white)."""
    from matplotlib.colors import to_hex

    return to_hex(tuple(v + (1.0 - v) * amount for v in to_rgb(color)))
