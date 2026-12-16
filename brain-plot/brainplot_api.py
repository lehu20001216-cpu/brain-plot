"""Deprecated forwarding aliases for the public brainplot slide helpers."""

import sys
import warnings
from pathlib import Path

# Preserve use as a top-level module on a source skill directory, without
# adding a second implementation or permanently appending to sys.path.
_checkout = str(Path(__file__).resolve().parent.parent)
_add_checkout = (Path(_checkout) / "brainplot" / "_slide_helpers.py").is_file() and _checkout not in sys.path
if _add_checkout:
    sys.path.insert(0, _checkout)
try:
    from brainplot._slide_helpers import (
        STATE_COLOURS,
        TOPO,
        common_sphere,
        segment,
        shared_vmax,
        state_colour,
        to_info_order,
        topomap,
    )
finally:
    if _add_checkout:
        sys.path.remove(_checkout)

__all__ = [
    "STATE_COLOURS",
    "TOPO",
    "common_sphere",
    "topomap",
    "segment",
    "state_colour",
    "to_info_order",
    "shared_vmax",
]

warnings.warn("brainplot_api is deprecated; use 'import brainplot as bp' instead.", DeprecationWarning, stacklevel=2)
