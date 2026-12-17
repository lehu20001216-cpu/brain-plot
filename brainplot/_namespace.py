"""Internal helpers for callable domain-namespace modules and deprecation aliases."""

from __future__ import annotations

import sys
import types
import warnings
from collections.abc import Callable, Iterable
from typing import Any


def deprecate_alias(old_name: str, new_target: str, *, stacklevel: int = 3) -> None:
    """Emit a standardized ``DeprecationWarning`` pointing callers to the layered API."""
    warnings.warn(
        f"'{old_name}' is deprecated and will be removed in a future release; use '{new_target}' instead.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def validate_kind(kind: Any, allowed: Iterable[str], domain: str) -> str:
    """Validate a ``kind=`` selector for a domain ``plot()`` entrypoint."""
    allowed_tuple = tuple(allowed)
    if not isinstance(kind, str) or kind not in allowed_tuple:
        opts = ", ".join(repr(k) for k in allowed_tuple)
        raise ValueError(f"Unsupported kind={kind!r} for brainplot.{domain}.plot(); expected one of {opts}.")
    return kind


class CallableNamespaceModule(types.ModuleType):
    """Module subclass that remains directly callable for backward compatibility.

    Calling a domain namespace directly (for example ``bp.erp(evoked)``) emits a
    :class:`DeprecationWarning` directing the caller to ``bp.<domain>.plot(...)``
    and delegates to the registered legacy handler.
    """

    _legacy_callable: Callable[..., Any] | None = None
    _legacy_old_name: str = ""
    _legacy_new_target: str = ""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        handler = getattr(self, "_legacy_callable", None)
        if handler is None:
            raise TypeError(f"'{self.__name__}' namespace is not directly callable; use '{self.__name__}.plot(...)'.")
        deprecate_alias(self._legacy_old_name, self._legacy_new_target, stacklevel=2)
        return handler(*args, **kwargs)


def make_callable_namespace(
    module_name: str,
    legacy_callable: Callable[..., Any],
    *,
    old_name: str,
    new_target: str,
) -> None:
    """Upgrade an already-imported module in ``sys.modules`` to a callable namespace."""
    mod = sys.modules[module_name]
    mod.__class__ = CallableNamespaceModule
    mod._legacy_callable = legacy_callable  # type: ignore[attr-defined]
    mod._legacy_old_name = old_name  # type: ignore[attr-defined]
    mod._legacy_new_target = new_target  # type: ignore[attr-defined]
