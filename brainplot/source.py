"""Source-space & neuroimaging domain namespace (``brainplot.source`` / ``bp.source``).

Supports in-process 2-D source time-courses/envelopes (no ``pyvista`` required),
volumetric neuroimaging slices (``kind="neuro_map"``), and declarative 3-D
cortical fsaverage rendering via the isolated worker (requires ``brainplot[source]``)::

    import brainplot as bp

    disp = bp.source.plot(stc, kind="envelope")
    disp = bp.source.plot(volume_3d, kind="neuro_map", axis=2, threshold=0.2)
    pngs = bp.source.plot("source_spec.json")  # 3-D cortical rendering via pyvista
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ._adapters import is_spec_input
from ._display import Display
from ._namespace import make_callable_namespace, validate_kind

__all__ = ["plot"]

_SOURCE_KINDS = ("envelope", "timecourse", "traces", "cortical", "neuro_map", "slice")


def plot(
    data: Any,
    *,
    kind: str = "envelope",
    show: bool | int = True,
    subjects_dir: str | os.PathLike[str] | None = None,
    src: Any = None,
    bem: Any = None,
    fwd: Any = None,
    **kwargs: Any,
) -> Display | list[Path]:
    """Plot source-space activations or volumetric neuroimaging slices.

    Parameters
    ----------
    data : mne.SourceEstimate | nibabel.Nifti1Image | array-like | str | Path | dict
        - ``SourceEstimate`` or 1-D/2-D array for in-process 2-D rendering (no ``pyvista`` needed).
        - 2-D/3-D array or NIfTI image for ``kind='neuro_map'`` / ``'slice'``.
        - JSON spec path or spec ``dict`` for declarative 3-D cortical rendering
          (requires ``brainplot[source]``).
    kind : {'envelope', 'traces', 'cortical', 'neuro_map', 'slice'}, default 'envelope'
        Plot type within the source/neuroimaging domain.
    show : bool | int, default True
        Display PNGs inline in notebooks (declarative spec mode).
    subjects_dir : str | Path | None, optional
        FreeSurfer subjects directory (declarative 3-D mode).
    src, bem, fwd : Any, optional
        Precomputed MNE source space, BEM solution, or forward solution (declarative 3-D mode).
    **kwargs
        Forwarded to the underlying renderer.

    Returns
    -------
    Display | list[Path]
        :class:`brainplot.Display` in direct in-process mode; ``list[Path]`` in spec mode.
    """
    import brainplot as _bp

    validate_kind(kind, _SOURCE_KINDS, "source")

    if kind in ("neuro_map", "slice"):
        if is_spec_input(data):
            return _bp._plot("neuro_map", data, show)
        from ._render.modalities import plot_neuro_map

        ax = plot_neuro_map(data, **kwargs)
        return _bp._wrap_display(ax, kind="neuro_map")

    if is_spec_input(data):
        return _bp._plot("source", data, show, subjects_dir=subjects_dir, src=src, bem=bem, fwd=fwd)

    if kind == "cortical":
        raise ValueError("bp.source.plot(..., kind='cortical') requires a declarative source spec path or dict.")

    from ._render.modalities import plot_source

    src_kind = "timecourse" if kind == "traces" else kind
    ax = plot_source(data, kind=src_kind, **kwargs)
    return _bp._wrap_display(ax, kind="source")


def _legacy_call(
    spec_or_data: Any,
    show: bool | int = True,
    subjects_dir: str | os.PathLike[str] | None = None,
    src: Any = None,
    bem: Any = None,
    fwd: Any = None,
    **kwargs: Any,
) -> Display | list[Path]:
    kind = kwargs.pop("kind", "envelope")
    return plot(
        spec_or_data,
        kind=kind,
        show=show,
        subjects_dir=subjects_dir,
        src=src,
        bem=bem,
        fwd=fwd,
        **kwargs,
    )


make_callable_namespace(
    __name__,
    _legacy_call,
    old_name="brainplot.source(...)",
    new_target="brainplot.source.plot(...)",
)
