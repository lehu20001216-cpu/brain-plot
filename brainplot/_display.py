"""Lightweight Display return object for in-process MNE-style brainplot figures."""

from __future__ import annotations

import base64
import html
import io
import os
import shutil
import sys
import tempfile
from collections.abc import Iterable
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._house import ERP_WINDOW_V4

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _resolve_root_figure(obj: Any) -> Figure:
    """Resolve the root ``matplotlib.figure.Figure`` from a Figure, SubFigure, or Axes."""
    from matplotlib.figure import Figure

    cur = obj
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, Figure):
            return cur
        get_fig = getattr(cur, "get_figure", None)
        nxt = None
        if callable(get_fig):
            try:
                nxt = get_fig(root=True)
            except TypeError:
                nxt = get_fig()
        if nxt is None or nxt is cur:
            nxt = getattr(cur, "figure", None)
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur


def _collect_figure_axes(fig_or_subfig: Any) -> list[Axes]:
    """Recursively collect axes from a Figure or SubFigure and any nested subfigures."""
    collected: list[Axes] = []
    seen: set[int] = set()
    visited_figs: set[int] = set()

    def _walk(node: Any) -> None:
        if node is None or id(node) in visited_figs:
            return
        visited_figs.add(id(node))
        for ax in getattr(node, "axes", ()):
            ax_id = id(ax)
            if ax_id not in seen:
                seen.add(ax_id)
                collected.append(ax)
        for sf in getattr(node, "subfigs", ()):
            _walk(sf)

    _walk(fig_or_subfig)
    return collected


def _load_export_utils():
    """Return the internal publication export module ``brainplot._export``."""
    from . import _export

    return _export


_newest: list[Figure] = []  # the figure drawn last, at most one


def _reachable_by_savefig(fig: Figure) -> None:
    """Let ``plt.savefig`` save ``fig`` while pyplot has no figure of its own; it would write an empty page.

    The figure stays out of pyplot's own list, or notebooks would show it twice and GUI backends open a window.
    shortcut: needs pyplot imported before the figure is drawn, as scripts do; ``plt.show`` is left alone.
    """
    _newest[:] = [fig]
    plt = sys.modules.get("matplotlib.pyplot")
    plain = getattr(plt, "savefig", None)
    if plain is None or hasattr(plain, "_brainplot"):
        return

    @wraps(plain)
    def savefig(*args: Any, **kwargs: Any) -> None:
        if _newest and not plt.get_fignums():
            return _newest[0].savefig(*args, **kwargs)
        return plain(*args, **kwargs)

    savefig._brainplot = True
    plt.savefig = savefig


class _Parts(dict):
    def __missing__(self, key: str) -> Any:
        raise KeyError(f"no part {key!r} in this figure; it has: {', '.join(self) or 'none that can be reached yet'}")


class Display:
    """Lightweight handle returned by in-process ``brainplot`` plotting calls.

    Provides fluent post-plot annotations (``add_window``, ``caption``),
    multi-format publication export (``save`` via ``export_utils``), and
    rich Jupyter display (``_repr_png_`` and ``_repr_html_``) without
    mutating global Matplotlib state.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The rendered Matplotlib Figure.
    axes : matplotlib.axes.Axes | list[matplotlib.axes.Axes] | dict[str, matplotlib.axes.Axes]
        Primary plotting Axes, or a list/dict of Axes for multi-panel plots.
    kind : str, optional
        Modality identifier (e.g. ``"erp"``, ``"tfr"``, ``"topomap"``).
    caption : str | None, optional
        Optional initial figure caption.
    meta : dict[str, Any] | None, optional
        Optional metadata dictionary describing the rendered figure.

    Examples
    --------
    >>> import numpy as np
    >>> import brainplot as bp
    >>> times = np.linspace(-0.2, 0.6, 81)
    >>> disp = bp.erp(np.sin(2 * np.pi * 2 * times), times=times, unit="uV")
    >>> disp.add_window(0.25, 0.40, label="P3").caption("Synthetic P3 response")
    Display(kind='erp', ...)
    """

    def __init__(
        self,
        fig: Figure,
        axes: Axes | list[Axes] | dict[str, Axes],
        *,
        kind: str = "figure",
        caption: str | None = None,
        meta: dict[str, Any] | None = None,
        natural_size_mm: tuple[float, float] | None = None,
        guides: list[Any] | None = None,
    ) -> None:
        self.fig: Figure = _resolve_root_figure(fig)
        _reachable_by_savefig(self.fig)
        self.axes: Axes | list[Axes] | dict[str, Axes] = axes
        self.kind: str = kind
        self._caption: str | None = caption
        self.meta: dict[str, Any] = dict(meta or {})
        self.natural_size_mm: tuple[float, float] | None = natural_size_mm
        self.guides: list[Any] = list(guides) if guides is not None else []

    @classmethod
    def _wrap_display(
        cls,
        ax_or_fig: Any,
        *,
        kind: str = "figure",
        caption: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> Display:
        """Wrap a Figure, SubFigure, Axes, or collection of Axes in a :class:`Display`."""
        from matplotlib.figure import Figure, FigureBase

        if isinstance(ax_or_fig, Figure):
            return cls(ax_or_fig, _collect_figure_axes(ax_or_fig), kind=kind, caption=caption, meta=meta)
        if isinstance(ax_or_fig, FigureBase):
            root_fig = _resolve_root_figure(ax_or_fig)
            sub_axes = _collect_figure_axes(ax_or_fig)
            return cls(root_fig, sub_axes, kind=kind, caption=caption, meta=meta)
        if isinstance(ax_or_fig, dict):
            first = next(iter(ax_or_fig.values()), None)
            if first is None:
                raise ValueError("Cannot wrap an empty axes mapping into Display.")
            return cls(_resolve_root_figure(first), ax_or_fig, kind=kind, caption=caption, meta=meta)
        if isinstance(ax_or_fig, (list, tuple, np.ndarray)):
            flat = (
                list(np.asarray(ax_or_fig, dtype=object).ravel())
                if isinstance(ax_or_fig, np.ndarray)
                else list(ax_or_fig)
            )
            if not flat:
                raise ValueError("Cannot wrap an empty axes sequence into Display.")
            return cls(_resolve_root_figure(flat[0]), flat, kind=kind, caption=caption, meta=meta)
        return cls(_resolve_root_figure(ax_or_fig), ax_or_fig, kind=kind, caption=caption, meta=meta)

    @property
    def ax(self) -> Axes:
        """Return the primary ``matplotlib.axes.Axes``."""
        if isinstance(self.axes, dict):
            return next(iter(self.axes.values()))
        if isinstance(self.axes, (list, tuple)):
            return self.axes[0]
        return self.axes

    @property
    def parts(self) -> dict[str, list[Any]]:
        """The Matplotlib objects behind each part, e.g. ``d.parts["band"][0].set_alpha(0.4)``."""
        found = _Parts()
        for artist in self.fig.findobj(lambda a: hasattr(a, "_brainplot_part")):
            obj = getattr(artist, "_colorbar", artist)
            found.setdefault(artist._brainplot_part, []).append(obj)
        return found

    def add_window(
        self,
        tmin: float,
        tmax: float,
        label: str | None = None,
        *,
        color: str = ERP_WINDOW_V4["color"],
        alpha: float = ERP_WINDOW_V4["alpha"],
        ax: Axes | None = None,
        **kwargs: Any,
    ) -> Display:
        """Shade and optionally label a time window ``[tmin, tmax]`` in seconds.

        Parameters
        ----------
        tmin, tmax : float
            Window start and end in seconds (``tmin < tmax``).
        label : str | None, optional
            Optional window label placed near the top of the shaded span.
        color : str, optional
            Fill color for the shaded span.
        alpha : float, optional
            Opacity of the shaded span.
        ax : matplotlib.axes.Axes | None, optional
            Target axes; defaults to :attr:`ax`.
        **kwargs
            Additional keyword arguments forwarded to ``ax.axvspan``.

        Returns
        -------
        Display
            Returns ``self`` for fluent method chaining.
        """
        try:
            a, b = float(tmin), float(tmax)
        except (TypeError, ValueError) as exc:
            raise ValueError("tmin and tmax must be finite numbers in seconds.") from exc
        if not (np.isfinite(a) and np.isfinite(b)) or a >= b:
            raise ValueError(f"Window requires finite tmin < tmax in seconds; got ({tmin!r}, {tmax!r}).")
        from matplotlib.collections import QuadMesh

        target = self.ax if ax is None else ax
        has_heatmap = bool(target.images) or any(isinstance(c, QuadMesh) for c in target.collections)
        default_zorder = 3 if has_heatmap else 0
        span_kw = {"color": color, "alpha": alpha, "lw": 0, "zorder": default_zorder}
        span_kw.update(kwargs)
        target.axvspan(a, b, **span_kw)
        if label:
            from ._render._axes import house_families
            from ._style import resolve_active_style

            active = resolve_active_style()
            target.text(
                0.5 * (a + b),
                0.97,
                str(label),
                transform=target.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=active.tick_size,
                fontweight="bold",
                fontfamily=house_families(),
                color=active.ink,
                zorder=max(float(span_kw.get("zorder", default_zorder)), 3.0) + 1.0,
            )
        return self

    def caption(self, text: str | None = None) -> str | None | Display:
        """Get or set the figure caption.

        Parameters
        ----------
        text : str | None, optional
            When omitted (``None``), returns the current caption string.
            When provided, sets the caption and returns ``self`` for chaining.

        Returns
        -------
        str | None | Display
            Current caption when called with no arguments, or ``self`` when setting.
        """
        if text is None:
            return self._caption
        self._caption = str(text)
        return self

    def qa(
        self,
        *,
        preset_name: str = "brain-paper",
        spec: dict[str, Any] | None = None,
        dpi: float | None = None,
        style_mode: str | None = None,
        free_aspect: bool | None = None,
        plugin: str | None = None,
        strict: bool = False,
        png_path: Path | None = None,
        svg_path: Path | None = None,
        pdf_path: Path | None = None,
        eps_path: Path | None = None,
        tiff_path: Path | None = None,
        **legacy_kwargs: Any,
    ) -> dict[str, Any]:
        """Run hard-gate geometry, visual, and artifact QA checks on this figure.

        Parameters
        ----------
        preset_name : str, default 'brain-paper'
            Publication preset used for QA evaluation.
        spec : dict | None, optional
            Optional spec dict forwarded to ``brainplot._qa.evaluate_figure``.
        style_mode : str | None, optional
            Optional style mode override (e.g. ``'ppt'``, ``'fidelity'``, ``'house'``).
        free_aspect : bool | None, optional
            Optional free-aspect override for PPT slides.
        plugin : str | None, optional
            Optional plugin name for plugin-specific QA checks.
        strict : bool, default False
            If ``True``, raise ``ValueError`` when any hard-gate check fails.
        png_path, svg_path, pdf_path, eps_path, tiff_path : Path | None, optional
            Optional exported artifact paths to verify.

        Returns
        -------
        dict
            Structured QA report from ``brainplot._qa.evaluate_figure``.
        """
        from ._aliases import resolve_style_mode_arg
        from ._qa import evaluate_figure
        from ._style import active_style_context

        style_mode = resolve_style_mode_arg("Display.qa", style_mode, legacy_kwargs)
        ctx_mode = active_style_context().get("mode")
        resolved_mode = (
            style_mode
            if style_mode is not None
            else (
                self.meta.get("mode")
                or getattr(self.fig, "_brainplot_qa_mode", None)
                or (ctx_mode if ctx_mode != "house" else None)
            )
        )
        resolved_free_aspect = (
            free_aspect
            if free_aspect is not None
            else self.meta.get("free_aspect", getattr(self.fig, "_brainplot_ppt_free_aspect", None))
        )
        report = evaluate_figure(
            self.fig,
            spec=spec,
            preset_name=preset_name,
            png_path=png_path,
            svg_path=svg_path,
            pdf_path=pdf_path,
            eps_path=eps_path,
            tiff_path=tiff_path,
            dpi=dpi,
            plugin=plugin,
            free_aspect=resolved_free_aspect,
            mode=resolved_mode,
        )
        self.meta["qa"] = report
        self.fig._brainplot_qa = report
        if strict and report["fail_count"] > 0:
            failed = [
                f"{c['check_id']}: {c['observed']} (fix: {c['fix']})"
                for c in report["checks"]
                if c["severity"] == "FAIL"
            ]
            raise ValueError(f"Hard-gate QA failed ({report['fail_count']} failure(s)): {'; '.join(failed)}")
        return report

    def save(
        self,
        path: str | os.PathLike[str],
        *,
        dpi: int = 600,
        formats: str | Iterable[str] | None = None,
        style: str | None = None,
        bbox_inches: str | None = None,
        validate_qa: bool = True,
        style_mode: str | None = None,
        free_aspect: bool | None = None,
        plugin: str | None = None,
        **savefig_kwargs: Any,
    ) -> Path | dict[str, Path]:
        """Save the figure to disk in PNG, SVG, PDF, EPS, or LZW TIFF format.

        Parameters
        ----------
        path : str | os.PathLike
            Output file path (format inferred from suffix when ``formats`` is None)
            or stem path when ``formats`` specifies multiple formats.
        dpi : int, default 600
            Resolution for raster formats (PNG, TIFF, EPS rasterized artists).
        formats : str | Iterable[str] | None, optional
            Optional explicit format name or sequence of formats from
            ``("png", "svg", "pdf", "eps", "tiff")``. When provided, returns a
            ``dict[str, Path]`` mapping each format to its file.
        style : str | None, optional
            Optional style preset name forwarded to ``export_utils.export_figure``.
        bbox_inches : str | None, default None
            Bounding box option forwarded to ``Figure.savefig``. ``None`` (the default)
            writes the exact canvas dimensions set by ``size_mm``; pass ``"tight"`` to
            crop/expand the bounding box around all artists.
        validate_qa : bool, default True
            If ``True``, raise ``ValueError`` when hard-gate QA fails on the saved figure
            without leaving any new or overwritten file at the target path.
        **savefig_kwargs
            Additional keyword arguments forwarded to ``Figure.savefig``.

        Returns
        -------
        Path | dict[str, Path]
            The written ``Path`` when saving a single path, or a mapping of
            ``{format: Path}`` when ``formats`` is specified.
        """
        export_utils = _load_export_utils()
        extra = dict(savefig_kwargs)
        if "mode" in extra:
            from ._aliases import resolve_style_mode_arg

            style_mode = resolve_style_mode_arg("Display.save", style_mode, {"mode": extra.pop("mode")})
        if bbox_inches is not None and "bbox_inches" not in extra:
            extra["bbox_inches"] = bbox_inches
        qa_spec = {"tight_export": extra.get("bbox_inches") == "tight"}
        from ._style import active_style_context, resolve_style

        qa_preset = resolve_style(style).name if style is not None else resolve_style().name

        ctx_mode = active_style_context().get("mode")
        resolved_mode = (
            style_mode
            if style_mode is not None
            else (
                self.meta.get("mode")
                or getattr(self.fig, "_brainplot_qa_mode", None)
                or (ctx_mode if ctx_mode != "house" else None)
            )
        )
        resolved_free_aspect = (
            free_aspect
            if free_aspect is not None
            else self.meta.get("free_aspect", getattr(self.fig, "_brainplot_ppt_free_aspect", None))
        )

        def _promote_file(staged_file: Path, final_file: Path, *, same_dir: bool) -> None:
            final_file.parent.mkdir(parents=True, exist_ok=True)
            if same_dir:
                os.replace(staged_file, final_file)
            else:
                shutil.move(str(staged_file), str(final_file))

        dest = Path(path)
        if formats is not None:
            fmt_list = [formats] if isinstance(formats, str) else list(formats)
            stem = (
                dest.with_suffix("")
                if dest.suffix.lstrip(".").lower() in (*export_utils.SUPPORTED_FORMATS, "tif")
                else dest
            )
            if not validate_qa:
                res = export_utils.export_figure(
                    self.fig,
                    stem,
                    formats=fmt_list,
                    style=style,
                    dpi=dpi,
                    savefig_kwargs=extra,
                )
                outputs = res["outputs"]
                self.qa(
                    preset_name=qa_preset,
                    spec=qa_spec,
                    dpi=dpi,
                    style_mode=resolved_mode,
                    free_aspect=resolved_free_aspect,
                    plugin=plugin,
                    strict=False,
                    png_path=outputs.get("png"),
                    svg_path=outputs.get("svg"),
                    pdf_path=outputs.get("pdf"),
                    eps_path=outputs.get("eps"),
                    tiff_path=outputs.get("tiff"),
                )
                return outputs

            stage_parent = stem.parent if stem.parent.exists() else None
            with tempfile.TemporaryDirectory(dir=stage_parent, prefix=".brainplot_stage_") as tmp_dir:
                tmp_stem = Path(tmp_dir) / stem.name
                res = export_utils.export_figure(
                    self.fig,
                    tmp_stem,
                    formats=fmt_list,
                    style=style,
                    dpi=dpi,
                    savefig_kwargs=extra,
                )
                staged_outputs = res["outputs"]
                self.qa(
                    preset_name=qa_preset,
                    spec=qa_spec,
                    dpi=dpi,
                    style_mode=resolved_mode,
                    free_aspect=resolved_free_aspect,
                    plugin=plugin,
                    strict=True,
                    png_path=staged_outputs.get("png"),
                    svg_path=staged_outputs.get("svg"),
                    pdf_path=staged_outputs.get("pdf"),
                    eps_path=staged_outputs.get("eps"),
                    tiff_path=staged_outputs.get("tiff"),
                )
                final_outputs: dict[str, Path] = {}
                for fmt_key, staged_p in staged_outputs.items():
                    final_p = Path(f"{stem}.{fmt_key}")
                    _promote_file(staged_p, final_p, same_dir=stage_parent is not None)
                    final_outputs[fmt_key] = final_p
                return final_outputs

        suffix = dest.suffix.lstrip(".").lower()
        if suffix == "csv":
            from ._source_data import write_source_data_csv

            return write_source_data_csv(self, dest)
        fmt = "tiff" if suffix == "tif" else (suffix or "png")
        export_utils.validate_formats([fmt])
        stem = dest.with_suffix("") if suffix else dest
        final_out = dest if suffix == "tif" else Path(f"{stem}.{fmt}")

        if not validate_qa:
            res = export_utils.export_figure(
                self.fig,
                stem,
                formats=[fmt],
                style=style,
                dpi=dpi,
                savefig_kwargs=extra,
            )
            out_path = res["outputs"][fmt]
            if suffix == "tif" and out_path != dest:
                out_path.replace(dest)
                out_path = dest
            self.qa(
                preset_name=qa_preset,
                spec=qa_spec,
                dpi=dpi,
                style_mode=resolved_mode,
                free_aspect=resolved_free_aspect,
                plugin=plugin,
                strict=False,
                **{f"{fmt}_path": out_path},
            )
            return out_path

        stage_parent = final_out.parent if final_out.parent.exists() else None
        with tempfile.TemporaryDirectory(dir=stage_parent, prefix=".brainplot_stage_") as tmp_dir:
            tmp_stem = Path(tmp_dir) / stem.name
            res = export_utils.export_figure(
                self.fig,
                tmp_stem,
                formats=[fmt],
                style=style,
                dpi=dpi,
                savefig_kwargs=extra,
            )
            staged_path = res["outputs"][fmt]
            self.qa(
                preset_name=qa_preset,
                spec=qa_spec,
                dpi=dpi,
                style_mode=resolved_mode,
                free_aspect=resolved_free_aspect,
                plugin=plugin,
                strict=True,
                **{f"{fmt}_path": staged_path},
            )
            _promote_file(staged_path, final_out, same_dir=stage_parent is not None)
        return final_out

    def close(self) -> None:
        """Release figure resources cleanly."""
        if self.fig in _newest:
            _newest.clear()
        if "matplotlib.pyplot" in sys.modules:
            sys.modules["matplotlib.pyplot"].close(self.fig)
        else:
            self.fig.clf()

    def _repr_png_(self) -> bytes:
        """Render a PNG byte buffer for Jupyter rich display."""
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        if self.fig.canvas is None:
            FigureCanvasAgg(self.fig)
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        return buf.getvalue()

    def _repr_html_(self) -> str:
        """Render an HTML ``<figure>`` block with optional caption for Jupyter."""
        b64 = base64.b64encode(self._repr_png_()).decode("ascii")
        parts = [
            '<figure style="margin:0;">',
            f'<img src="data:image/png;base64,{b64}" alt="{html.escape(self.kind)}" style="max-width:100%;height:auto;"/>',
        ]
        if self._caption:
            parts.append(
                f'<figcaption style="font-size:0.9em;color:#475569;margin-top:4px;">{html.escape(self._caption)}</figcaption>'
            )
        parts.append("</figure>")
        return "".join(parts)

    def __repr__(self) -> str:
        cap = f", caption={self._caption!r}" if self._caption else ""
        return f"Display(kind={self.kind!r}, fig={self.fig!r}{cap})"
