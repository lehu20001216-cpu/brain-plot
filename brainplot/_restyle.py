"""Change the looks of the tagged parts of a finished panel.

Most figures draw with their own defaults and only name what they drew (``tag("box", patch, item=i)``). Right before the
figure is saved, :func:`restyle` sets what the caller or the paper asked for, so a figure nobody styled is left alone.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from ._house import row_major
from ._parts import AS_DRAWN, LOOKS, drawn_parts, part_looks, picked


def _faces(color: Any, old: Any, alpha: float | None) -> Any:
    """Face colours with ``color`` and ``alpha`` where given, else as they were."""
    import numpy as np
    from matplotlib.colors import to_rgba, to_rgba_array

    out = np.array(to_rgba_array(old), dtype=float)
    if color is not None:
        out[:, :3] = to_rgba(color)[:3]
    if alpha is not None:
        out[:, 3] = alpha
    return out


def _set_filled(artist: Any, v: Mapping[str, Any]) -> None:
    """Areas, bars and dots: the outline keeps following the fill if both had one colour."""
    import numpy as np
    from matplotlib.collections import Collection, PathCollection

    many = isinstance(artist, Collection)
    face, edge = artist.get_facecolor(), artist.get_edgecolor()
    faces, edges = np.atleast_2d(face), np.atleast_2d(edge)
    joined = len(faces) == len(edges) and np.allclose(faces[:, :3], edges[:, :3])
    if v.get("color") is not None or v.get("alpha") is not None:
        if artist.get_alpha() is not None:
            faces[:, 3] = artist.get_alpha()
            artist.set_alpha(None)
        new = _faces(v.get("color"), faces, v.get("alpha"))
        artist.set_facecolor(new if many else new[0])
        if v.get("color") is not None and joined and v.get("edge_color") is None:
            artist.set_edgecolor(v["color"])
        else:
            artist.set_edgecolor(edge)
    if v.get("edge_color") is not None:
        artist.set_edgecolor(v["edge_color"])
        if not np.any(artist.get_linewidth()) and v.get("edge_width") is None:
            artist.set_linewidth(0.6)  # a colour for an outline of no width would not show
    if v.get("edge_width") is not None:
        if not len(np.atleast_2d(artist.get_edgecolor())) or np.atleast_2d(artist.get_edgecolor())[0, 3] == 0:
            artist.set_edgecolor(np.atleast_2d(artist.get_facecolor())[0, :3])
        artist.set_linewidth(v["edge_width"])
    if isinstance(artist, PathCollection):
        if v.get("size") is not None:
            sizes = np.asarray(artist.get_sizes(), dtype=float)
            artist.set_sizes(sizes / sizes.max() * v["size"] ** 2)  # unequal dots keep their proportions
        if v.get("marker") is not None:
            from matplotlib.markers import MarkerStyle

            m = MarkerStyle(v["marker"])
            artist.set_paths([m.get_path().transformed(m.get_transform())])


def _set_line(line: Any, v: Mapping[str, Any], part: str) -> None:
    cap = part == "errorbar" and line.get_linestyle() == "None"
    old = line.get_color()
    if v.get("color") is not None:
        filled, edged = (c == old for c in (line.get_markerfacecolor(), line.get_markeredgecolor()))
        dots_only = line.get_linestyle() == "None"
        line.set_color(v["color"])
        if line.get_markerfacecolor() != "none" and (filled or dots_only):
            line.set_markerfacecolor(v["color"])
        if edged and v.get("edge_color") is None:
            line.set_markeredgecolor(v["color"])
    setters = {
        "alpha": line.set_alpha,
        "style": line.set_linestyle,
        "marker": line.set_marker,
        "edge_color": line.set_markeredgecolor,
        "edge_width": line.set_markeredgewidth,
        "width": line.set_linewidth,
        "size": line.set_markersize,
        "cap_width": line.set_markeredgewidth,
        "cap_size": lambda size: line.set_markersize(2 * size),
    }
    if v.get("edge_width") is not None and v.get("edge_color") is None and line.get_markeredgecolor() == "none":
        line.set_markeredgecolor(line.get_markerfacecolor())
    for prop, value in v.items():
        if value is None or prop not in setters or (cap and prop in ("width", "style")):
            continue
        if not cap and prop in ("cap_size", "cap_width"):
            continue
        setters[prop](value)


def _set_strokes(lines: Any, v: Mapping[str, Any]) -> None:
    """Many strokes in one collection; unequal widths keep their proportions, unequal colours only change on request."""
    import numpy as np

    if v.get("width") is not None:
        w = np.asarray(lines.get_linewidth(), dtype=float)
        lines.set_linewidth(w / w.max() * v["width"] if w.max() > 0 else v["width"])
    if v.get("color") is not None:
        new = _faces(v["color"], lines.get_edgecolor(), None)
        lines.set_edgecolor(new)
    if v.get("alpha") is not None:
        lines.set_alpha(v["alpha"])
    if v.get("style") is not None:
        lines.set_linestyle(v["style"])


def _set_colorbar(cax: Any, v: Mapping[str, Any]) -> None:
    from ._render._axes import house_font

    if v.get("label") is not None:
        lying = hasattr(cax, "_colorbar") and cax._colorbar.orientation == "horizontal"
        (cax.xaxis if lying else cax.yaxis).label.set_text(v["label"])  # set_label would move it back to the side
    if v.get("size") is not None:
        cax.tick_params(labelsize=v["size"])
        for text in (*cax.get_yticklabels(), *cax.get_xticklabels()):
            text.set_fontproperties(house_font(v["size"]))
        for axis in (cax.xaxis, cax.yaxis):
            axis.label.set_fontproperties(house_font(v["size"]))
    if v.get("length") is not None:
        cax.set_anchor("C")
        locator, share = cax.get_axes_locator(), float(v["length"])

        def shorter(ax: Any, renderer: Any) -> Any:
            from matplotlib.transforms import Bbox

            b = locator(ax, renderer) if locator is not None else ax.get_position(original=True)
            mid, half = (b.y0 + b.y1) / 2, share * b.height / 2
            return Bbox.from_extents(b.x0, mid - half, b.x1, mid + half)

        cax.set_box_aspect(None)
        cax.set_aspect("auto")
        cax.set_axes_locator(shorter)


def apply_look(artist: Any, v: Mapping[str, Any], part: str) -> None:
    """Set the given values on one Matplotlib object of ``part``."""
    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection, PathCollection, PolyCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.text import Text

    if isinstance(artist, Axes):
        _set_colorbar(artist, v)
    elif isinstance(artist, Text):
        arrow = getattr(artist, "arrow_patch", None)
        if arrow is not None and not artist.get_text():  # a rule drawn as an arrow without head
            if v.get("color") is not None:
                arrow.set_color(v["color"])
            if v.get("width") is not None:
                arrow.set_linewidth(v["width"])
            if v.get("alpha") is not None:
                arrow.set_alpha(v["alpha"])
            return
        if v.get("color") is not None:
            artist.set_color(v["color"])
        if v.get("size") is not None:
            artist.set_fontsize(v["size"])
        if v.get("weight") is not None:
            artist.set_fontweight(v["weight"])
    elif isinstance(artist, Line2D):
        if "edge_width" in v and artist.get_marker() in (None, "None", ""):  # the drawn outline of a filled part
            v = {"color": v["edge_color"] or v["color"], "width": v["edge_width"], "alpha": v["alpha"]}
        _set_line(artist, v, part)
    elif part == "image" and isinstance(artist, ScalarMappable):
        if v.get("cmap") is not None:
            artist.set_cmap(v["cmap"])
        if v.get("alpha") is not None:
            artist.set_alpha(v["alpha"])
    elif part in ("edge", "contour") or isinstance(artist, LineCollection):
        _set_strokes(artist, v)
    elif isinstance(artist, (PathCollection, PolyCollection, Patch)):
        stroke = {"edge_color": v.get("color"), "edge_width": v.get("width")} if "width" in v else {}
        _set_filled(artist, {**({} if stroke else v), **stroke})
        if stroke and v.get("style") is not None:
            artist.set_linestyle(v["style"])
        if stroke and v.get("alpha") is not None:
            artist.set_alpha(v["alpha"])
    else:
        raise TypeError(f"part {part!r}: no way to restyle a {type(artist).__name__}.")


def _remove(artist: Any) -> None:
    bar = getattr(artist, "_colorbar", None)
    if bar is not None:
        bar.remove()
    elif hasattr(artist, "_remove_method") and artist._remove_method is None:
        artist.set_visible(False)
    else:
        artist.remove()


def _follow(legend: Any, artists: dict[str, Any]) -> None:
    """The entries of a key look like the curves, areas, bars and dots of the same name."""
    from matplotlib.lines import Line2D

    for handle, text in zip(legend.legend_handles, legend.get_texts()):
        drawn = artists.get(text.get_text())
        if drawn is None:
            continue
        if isinstance(handle, Line2D) and isinstance(drawn, Line2D):
            data = handle.get_data()
            handle.update_from(drawn)
            handle.set_data(*data)
        elif hasattr(handle, "set_facecolor") and hasattr(drawn, "get_facecolor"):
            face = drawn.get_facecolor()
            handle.set_alpha(drawn.get_alpha())
            handle.set_facecolor(
                face if not hasattr(drawn, "get_offsets") and not hasattr(drawn, "get_paths") else face[0]
            )


def restyle(figure: str | None, active: Any) -> None:
    """Apply what was asked for to the parts the running call has drawn and tagged."""
    if figure not in AS_DRAWN:
        return
    drawn = drawn_parts()
    look, asked = part_looks(figure, active), {}
    for part in LOOKS[figure]:
        found = drawn.get(part)
        if not found:
            continue
        values = look(part)
        if values is None:
            for _, artist in found:
                _remove(artist)
            continue
        if part == "legend":
            asked["legend"] = values
            continue
        if not any(v is not None for v in values.values()):
            continue
        asked[part] = values
        items = list(dict.fromkeys(i for i, _ in found))
        for i, artist in found:
            apply_look(artist, picked(values, items.index(i), len(items), part), part)
    if "legend" not in asked:
        return
    named = {a.get_label(): a for part in drawn for _, a in drawn[part] if hasattr(a, "get_label")}
    for _, legend in drawn["legend"]:
        if len(asked) > 1:
            _follow(legend, named)
        key = asked["legend"]
        if any(v is not None for v in key.values()):
            from ._render._axes import styled_legend

            order = np.argsort(
                row_major(range(len(legend.get_texts())), legend._ncols)
            )  # as read, not column by column
            texts = [legend.get_texts()[i].get_text() for i in order]
            handles, ax = [legend.legend_handles[i] for i in order], legend.axes
            full = {"loc": key["loc"], "ncol": key["ncol"], "size": key["size"], "color": key["color"]}
            full["size"] = full["size"] or legend.get_texts()[0].get_fontsize()
            full["color"] = full["color"] or legend.get_texts()[0].get_color()
            if full["loc"] is None and full["ncol"] is None:  # only the text changes: leave the key where it is
                for text in legend.get_texts():
                    text.set(color=full["color"], fontsize=full["size"])
                continue
            legend.remove()
            styled_legend(ax, active, full, handles=handles, labels=texts)
