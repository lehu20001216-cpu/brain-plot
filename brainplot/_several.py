"""Combined figures of one condition, drawn for each of several conditions on one page and one scale."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

__all__ = ["draw_each"]


def draw_each(
    draw: Callable[..., Any],
    figure: str,
    data: Mapping[str, Any],
    rest: Sequence[Any],
    kwargs: dict[str, Any],
    chosen: dict[str, Any],
) -> Any:
    """The combined ``figure`` for every condition of ``data``; ``draw`` draws them in one go; ``chosen`` was filled in before."""
    from ._auto import say
    from ._design import shown

    if figure == "erpimage_waveform" and not rest:
        say(chosen)
        return _trials(data, kwargs)
    if figure in ("butterfly_topomap", "tfr_topomap") and not rest:
        if not all(hasattr(v, "info") for v in data.values()):
            raise ValueError(f"{figure} of several conditions needs MNE objects; draw arrays one at a time.")
        say(chosen)
        return draw(dict(zip(shown(data), data.values())), **kwargs)
    raise ValueError(f"{figure} shows one condition; draw it once for each of {list(data)}.")


def _trials(data: Mapping[str, Any], kwargs: dict[str, Any]) -> Any:
    """Rows of panels: the trials of up to three conditions, below each its average."""
    from . import erp
    from ._assemble import compose
    from ._design import shown
    from ._parts import trial
    from ._pipeline import apply_post_plot_options

    kwargs.pop("kind", None)
    size_mm = kwargs.pop("size_mm", None)
    after = {k: kwargs.pop(k) for k in ("title", "caption", "save") if kwargs.get(k) is not None}
    style = kwargs.pop("style", None)
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    if other := set(kwargs) - {"picks", "times", "unit", "vlim", "cmap", "sigma", "_chosen"}:
        raise ValueError(f"erpimage_waveform takes {sorted(other)[0]}= for one condition; draw it once for each.")
    names, across = shown(data), 2 if len(data) in (2, 4) else 3
    shared = {k: kwargs[k] for k in ("picks", "times", "unit") if k in kwargs}
    means = [v.average() if hasattr(v, "average") else np.mean(v, axis=0) for v in data.values()]
    with trial():  # one colour scale and one voltage axis
        limits = [erp.erpimage(v, **kwargs).ax.images[0].get_clim() for v in data.values()]
        heights = [sorted(erp.waveform(v, **shared).ax.get_ylim()) for v in means]
    kwargs.setdefault("vlim", (min(lo for lo, _ in limits), max(hi for _, hi in limits)))
    shared["ylim"] = (min(lo for lo, _ in heights), max(hi for _, hi in heights))
    images = [erp.erpimage.panel(v, title=name, **kwargs) for name, v in zip(names, data.values())]
    waves = [erp.waveform.panel(v, **shared) for v in means]
    rows = [part[i : i + across] for i in range(0, len(names), across) for part in (images, waves)]
    return apply_post_plot_options(compose(*rows, style=style, size_mm=size_mm), after)
