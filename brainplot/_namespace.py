"""Internal helpers for domain-namespace kind validation."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

__all__ = ["validate_kind"]


def validate_kind(kind: Any, allowed: Iterable[str], domain: str) -> str:
    """Validate a ``kind=`` selector for a domain ``plot()`` entrypoint."""
    allowed_tuple = tuple(allowed)
    if not isinstance(kind, str) or kind not in allowed_tuple:
        opts = ", ".join(repr(k) for k in allowed_tuple)
        raise ValueError(f"Unsupported kind={kind!r} for brainplot.{domain}.plot(); expected one of {opts}.")
    return kind
