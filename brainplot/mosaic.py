"""In-memory multi-panel mosaic figure builder (``brainplot.mosaic``).

Provides two-level canvas composition using named ``Axes`` and ``SubFigure``
slots without mutating global ``matplotlib.rcParams`` or colliding with
per-panel layout engines::

    from brainplot.mosaic import mosaic
    import brainplot as bp

    with mosaic([["erp", "tfr"], ["topo", "topo"]], subfigure_keys={"topo", "tfr"}) as m:
        bp.erp.plot(evoked, ax=m["erp"])
        bp.tfr.plot(tfr_arr, times=t, freqs=f, subfig=m["tfr"])
        bp.topo.plot(evoked, times=[0.1, 0.25, 0.4], kind="row", subfig=m["topo"])
        m.label_panels()
        disp = m.to_display()
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from ._display import Display
from ._house import MM
from ._style import _scoped_style_context, resolve_style

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure, SubFigure

__all__ = ["Mosaic", "mosaic", "subfig_grid"]


def _parse_layout(layout: str | Sequence[Sequence[Any]], *, empty_sentinel: Any = ".") -> list[list[Any]]:
    """Normalize an ASCII mosaic string or 2-D sequence into a rectangular grid of keys."""
    if isinstance(layout, str):
        raw = layout.strip()
        if not raw:
            raise ValueError("mosaic layout string must not be empty.")
        if ";" in raw and "\n" not in raw:
            rows = [list(part.strip()) for part in raw.split(";") if part.strip()]
        else:
            rows = [list(line.strip()) for line in raw.splitlines() if line.strip()]
    else:
        rows = [list(row) for row in layout]

    if not rows or not rows[0]:
        raise ValueError("mosaic layout must contain at least one row and one column.")
    ncols = len(rows[0])
    if any(len(r) != ncols for r in rows):
        raise ValueError("mosaic layout rows must all have the same number of columns.")

    # Validate that every non-sentinel key occupies a single contiguous rectangle.
    positions: dict[Any, list[tuple[int, int]]] = {}
    for r_idx, row in enumerate(rows):
        for c_idx, key in enumerate(row):
            if key == empty_sentinel or key is None:
                continue
            positions.setdefault(key, []).append((r_idx, c_idx))

    if not positions:
        raise ValueError("mosaic layout must contain at least one non-empty panel key.")

    for key, coords in positions.items():
        rs = [r for r, _ in coords]
        cs = [c for _, c in coords]
        r0, r1 = min(rs), max(rs)
        c0, c1 = min(cs), max(cs)
        expected = (r1 - r0 + 1) * (c1 - c0 + 1)
        if len(coords) != expected or len(set(coords)) != expected:
            raise ValueError(f"mosaic panel {key!r} must form a single contiguous rectangle; got cells {coords!r}.")
    return rows


def _extract_spans(grid: list[list[Any]], *, empty_sentinel: Any = ".") -> dict[Any, tuple[slice, slice]]:
    """Compute (row_slice, col_slice) spans in insertion order for each non-empty panel key."""
    bounds: dict[Any, list[int]] = {}
    for r_idx, row in enumerate(grid):
        for c_idx, key in enumerate(row):
            if key == empty_sentinel or key is None:
                continue
            if key not in bounds:
                bounds[key] = [r_idx, r_idx, c_idx, c_idx]
            else:
                b = bounds[key]
                b[0] = min(b[0], r_idx)
                b[1] = max(b[1], r_idx)
                b[2] = min(b[2], c_idx)
                b[3] = max(b[3], c_idx)
    return {key: (slice(b[0], b[1] + 1), slice(b[2], b[3] + 1)) for key, b in bounds.items()}


def _index_to_panel_label(idx: int, *, upper: bool = False) -> str:
    """Convert 0-based panel index to Excel-style letters (a..z, aa..az, ... or A..Z, AA..AZ, ...)."""
    base = ord("A") if upper else ord("a")
    chars: list[str] = []
    n = idx
    while True:
        n, rem = divmod(n, 26)
        chars.append(chr(base + rem))
        if n == 0:
            break
        n -= 1
    return "".join(reversed(chars))


class Mosaic:
    """Composable multi-panel Figure container holding named ``Axes`` and ``SubFigure`` slots."""

    def __init__(
        self,
        fig: Figure,
        slots: dict[Any, Axes | SubFigure],
        *,
        layout: list[list[Any]],
        style: Any = None,
    ) -> None:
        self.fig: Figure = fig
        self.slots: dict[Any, Axes | SubFigure] = dict(slots)
        self.layout: list[list[Any]] = [list(row) for row in layout]
        self._style = style
        self._style_ctx_stack: list[Any] = []

    @property
    def axes(self) -> dict[Any, Axes]:
        """Return a mapping of slot keys that hold ``matplotlib.axes.Axes``."""
        from matplotlib.axes import Axes

        return {k: v for k, v in self.slots.items() if isinstance(v, Axes)}

    @property
    def subfigs(self) -> dict[Any, SubFigure]:
        """Return a mapping of slot keys that hold ``matplotlib.figure.SubFigure``."""
        from matplotlib.figure import SubFigure

        return {k: v for k, v in self.slots.items() if isinstance(v, SubFigure)}

    def __getitem__(self, key: Any) -> Axes | SubFigure:
        return self.slots[key]

    def __contains__(self, key: object) -> bool:
        return key in self.slots

    def __iter__(self) -> Iterator[Any]:
        return iter(self.slots)

    def __len__(self) -> int:
        return len(self.slots)

    def keys(self):
        return self.slots.keys()

    def ax(self, key: Any) -> Axes:
        """Return the ``Axes`` for slot ``key`` (raising ``TypeError`` if the slot is a ``SubFigure``)."""
        from matplotlib.axes import Axes

        slot = self.slots[key]
        if not isinstance(slot, Axes):
            raise TypeError(
                f"Slot {key!r} is a SubFigure, not an Axes; pass subfig=m[{key!r}] or call m.subfig({key!r})."
            )
        return slot

    def subfig(self, key: Any) -> SubFigure:
        """Return the ``SubFigure`` for slot ``key`` (raising ``TypeError`` if the slot is an ``Axes``)."""
        from matplotlib.figure import SubFigure

        slot = self.slots[key]
        if not isinstance(slot, SubFigure):
            raise TypeError(f"Slot {key!r} is an Axes, not a SubFigure; pass ax=m[{key!r}] or call m.ax({key!r}).")
        return slot

    def label_panels(
        self,
        labels: Mapping[Any, str] | Sequence[str] | None = None,
        *,
        case: str | None = None,
        x: float = -0.02,
        y: float = 1.02,
        style: Any = None,
    ) -> Mosaic:
        """Annotate each slot with publication panel labels (e.g. ``a``, ``b``, ``c`` or ``A``, ``B``, ``C``)."""
        from matplotlib.axes import Axes

        from ._render._axes import house_font

        active = resolve_style(style if style is not None else self._style)
        use_case = (case or active.panel_label_case or "lower").strip().lower()
        slot_keys = list(self.slots.keys())
        if labels is None:
            upper = use_case == "upper"
            label_map = {k: _index_to_panel_label(idx, upper=upper) for idx, k in enumerate(slot_keys)}
        elif isinstance(labels, Mapping):
            label_map = {k: str(v) for k, v in labels.items()}
        else:
            seq = [str(v) for v in labels]
            if len(seq) != len(slot_keys):
                raise ValueError(f"labels length ({len(seq)}) must match number of mosaic slots ({len(slot_keys)}).")
            label_map = dict(zip(slot_keys, seq))

        fp = house_font(active.panel_label_size, legacy=(active.name == "legacy"))
        for key, text in label_map.items():
            if key not in self.slots:
                continue
            slot = self.slots[key]
            if isinstance(slot, Axes):
                slot.text(
                    x,
                    y,
                    text,
                    transform=slot.transAxes,
                    ha="left",
                    va="bottom",
                    color=active.ink,
                    fontproperties=fp,
                    fontweight="bold",
                )
            else:
                child_axes = [a for a in getattr(slot, "axes", ()) if a.get_visible()]
                if child_axes:
                    # Anchor panel label to the top-left child data axis (Prototype B2a)
                    data_axes = [
                        a
                        for a in child_axes
                        if not getattr(a, "_colorbar", None) and (a.get_label() or "") != "<colorbar>"
                    ]
                    candidates = data_axes or child_axes
                    top_left = min(
                        candidates,
                        key=lambda a: (-round(float(a.get_position().y1), 4), round(float(a.get_position().x0), 4)),
                    )
                    top_left.text(
                        x,
                        y,
                        text,
                        transform=top_left.transAxes,
                        ha="left",
                        va="bottom",
                        color=active.ink,
                        fontproperties=fp,
                        fontweight="bold",
                    )
                else:
                    slot.text(
                        0.01,
                        0.99,
                        text,
                        ha="left",
                        va="top",
                        color=active.ink,
                        fontproperties=fp,
                        fontweight="bold",
                    )
        return self

    def to_display(
        self,
        *,
        kind: str = "mosaic",
        caption: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Display:
        """Wrap the composed root Figure and all populated Axes in a :class:`brainplot.Display`."""
        all_axes = list(self.fig.axes)
        return Display(self.fig, all_axes, kind=kind, caption=caption, meta=meta)

    def save(self, path: Any, **kwargs: Any) -> Any:
        """Export the composed mosaic figure via :meth:`brainplot.Display.save`."""
        return self.to_display().save(path, **kwargs)

    def __enter__(self) -> Mosaic:
        active = resolve_style(self._style)
        ctx = _scoped_style_context(
            active,
            apply_rc=True,
            include_prop_cycle=(active.ppt_theme is not None),
        )
        ctx.__enter__()
        self._style_ctx_stack.append(ctx)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._style_ctx_stack:
            ctx = self._style_ctx_stack.pop()
            ctx.__exit__(exc_type, exc, tb)
        return None


def mosaic(
    layout: str | Sequence[Sequence[Any]],
    *,
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
    facecolor: str | None = None,
    layout_engine: str | None = "constrained",
    subfigure_keys: Iterable[Any] | str | bool | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    empty_sentinel: Any = ".",
    style: Any = None,
    **kwargs: Any,
) -> Mosaic:
    """Create an in-memory multi-panel :class:`Mosaic` without mutating global Matplotlib state.

    Parameters
    ----------
    layout : str | Sequence[Sequence[Hashable]]
        ASCII mosaic string (e.g. ``"AB\\nCC"`` or ``"AB;CC"``) or 2-D grid of
        slot keys (e.g. ``[["erp", "tfr"], ["topo", "topo"]]``).
    figsize : tuple[float, float] | None, optional
        Figure size in inches ``(width, height)``. When omitted, scales cleanly
        from the grid dimensions using journal-friendly physical proportions.
    dpi : int, default 300
        Figure resolution in dots per inch.
    facecolor : str | None, optional
        Root figure background color; defaults to the active brainplot style facecolor.
    layout_engine : {'constrained', 'compressed', 'tight', 'none'} | None, default 'constrained'
        Matplotlib layout engine applied once to the root Figure at creation time.
    subfigure_keys : Iterable[Hashable] | 'all' | bool | None, optional
        Keys that should be allocated as ``SubFigure`` slots (for multi-axes
        renderers such as ``plot_topomap_row``, ``bp.tfr.plot``, or ``topo_grid``).
        Pass ``'all'`` or ``True`` to allocate every slot as a ``SubFigure``.
    width_ratios, height_ratios : Sequence[float] | None, optional
        Optional relative column widths and row heights passed to ``GridSpec``.
    wspace, hspace : float | None, optional
        Optional horizontal/vertical spacing between grid cells.
    empty_sentinel : Any, default '.'
        Key representing an empty cell in ``layout``.
    style : str | brainplot.Style | None, optional
        Optional brainplot style preset for default facecolor and panel labels.
    **kwargs
        Additional keyword arguments forwarded to ``matplotlib.figure.Figure``.

    Returns
    -------
    Mosaic
        Composable container with ``.fig``, ``.slots``, ``.axes``, ``.subfigs``,
        indexing ``m[key]``, ``.label_panels()``, and ``.to_display()``.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    grid = _parse_layout(layout, empty_sentinel=empty_sentinel)
    nrows = len(grid)
    ncols = len(grid[0])
    spans = _extract_spans(grid, empty_sentinel=empty_sentinel)

    active = resolve_style(style)
    if figsize is None:
        w_mm = min(183.0, max(89.0, 78.0 * ncols))
        h_mm = min(220.0, max(60.0, 56.0 * nrows))
        figsize = (w_mm * MM, h_mm * MM)
    if facecolor is not None:
        bg = facecolor
    elif active.ppt_theme == "dark" and active.ppt_transparent:
        bg = "none"
    else:
        bg = active.facecolor

    fig_kw = dict(kwargs)
    if layout_engine is not None and "layout" not in fig_kw:
        fig_kw["layout"] = layout_engine

    if subfigure_keys is True or (isinstance(subfigure_keys, str) and subfigure_keys.strip().lower() == "all"):
        subfig_set = set(spans.keys())
    elif subfigure_keys is None or subfigure_keys is False:
        subfig_set = set()
    elif isinstance(subfigure_keys, str):
        subfig_set = {subfigure_keys}
    else:
        subfig_set = set(subfigure_keys)

    unknown = subfig_set - set(spans.keys())
    if unknown:
        raise ValueError(f"subfigure_keys contains unknown panel key(s): {sorted(unknown)!r}")

    gs_kw: dict[str, Any] = {}
    if width_ratios is not None:
        gs_kw["width_ratios"] = list(width_ratios)
    if height_ratios is not None:
        gs_kw["height_ratios"] = list(height_ratios)
    if wspace is not None:
        gs_kw["wspace"] = wspace
    if hspace is not None:
        gs_kw["hspace"] = hspace

    with _scoped_style_context(active, apply_rc=True, include_prop_cycle=(active.ppt_theme is not None)):
        fig = Figure(figsize=figsize, dpi=dpi, facecolor=bg, **fig_kw)
        FigureCanvasAgg(fig)
        if active.mode != "house":
            fig._brainplot_qa_mode = active.mode
        if active.ppt_theme == "dark":
            fig._brainplot_ppt_dark_slide = True
            if active.ppt_transparent:
                fig.patch.set_facecolor("none")
                fig.patch.set_alpha(0.0)

        gs = fig.add_gridspec(nrows, ncols, **gs_kw)

        slots: dict[Any, Axes | SubFigure] = {}
        for key, (r_slice, c_slice) in spans.items():
            if key in subfig_set:
                sf = fig.add_subfigure(gs[r_slice, c_slice], facecolor=bg)
                if active.mode != "house":
                    sf._brainplot_qa_mode = active.mode
                if active.ppt_theme == "dark":
                    sf._brainplot_ppt_dark_slide = True
                    if active.ppt_transparent:
                        sf.patch.set_facecolor("none")
                        sf.patch.set_alpha(0.0)
                slots[key] = sf
            else:
                ax_slot = fig.add_subplot(gs[r_slice, c_slice])
                if active.ppt_theme == "dark":
                    if active.ppt_transparent:
                        ax_slot.patch.set_facecolor("none")
                        ax_slot.patch.set_alpha(0.0)
                    else:
                        ax_slot.set_facecolor(active.axes_facecolor)
                slots[key] = ax_slot

    return Mosaic(fig, slots, layout=grid, style=active)


def subfig_grid(
    nrows: int,
    ncols: int,
    *,
    figsize: tuple[float, float] | None = None,
    dpi: int = 300,
    facecolor: str | None = None,
    layout_engine: str | None = "constrained",
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: float | None = None,
    hspace: float | None = None,
    style: Any = None,
    **kwargs: Any,
) -> tuple[Figure, np.ndarray]:
    """Build a uniform ``(nrows, ncols)`` grid of ``SubFigure`` slots on a new Figure."""
    if nrows < 1 or ncols < 1:
        raise ValueError(f"nrows and ncols must be positive integers; got ({nrows}, {ncols}).")
    grid_keys = [[(r, c) for c in range(ncols)] for r in range(nrows)]
    m = mosaic(
        grid_keys,
        figsize=figsize,
        dpi=dpi,
        facecolor=facecolor,
        layout_engine=layout_engine,
        subfigure_keys="all",
        width_ratios=width_ratios,
        height_ratios=height_ratios,
        wspace=wspace,
        hspace=hspace,
        style=style,
        **kwargs,
    )
    arr = np.empty((nrows, ncols), dtype=object)
    for r in range(nrows):
        for c in range(ncols):
            arr[r, c] = m[(r, c)]
    return m.fig, arr


def _install_callable_module() -> None:
    import sys
    import types

    class _CallableMosaicModule(types.ModuleType):
        """Module subclass allowing ``bp.mosaic(...)`` calls without colliding with submodule imports."""

        def __call__(self, *args: Any, **kwargs: Any) -> Mosaic:
            return mosaic(*args, **kwargs)

    mod = sys.modules.get(__name__)
    if mod is not None and not isinstance(mod, _CallableMosaicModule):
        mod.__class__ = _CallableMosaicModule


_install_callable_module()
