"""Named groups in SVG files, so Illustrator, Inkscape or Figma list ``panel-a``, ``panel-a-line-Face``, ``legend-1``."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

SVG = "http://www.w3.org/2000/svg"


def _names(fig: Any) -> tuple[dict[Any, str], dict[str, list[str]]]:
    """``{artist: id}`` for one figure, and the ids of the axes that make up one panel."""
    from ._display import _collect_figure_axes

    names: dict[Any, str] = {}
    count: Counter[str] = Counter()

    def number(stem: str) -> str:
        count[stem] += 1
        return f"{stem}-{count[stem]}"

    axes = _collect_figure_axes(fig)
    bars = [a for a in axes if getattr(a, "_colorbar", None) is not None or a.get_label() == "<colorbar>"]
    data = [a for a in axes if a not in bars]
    slots = [[a for a in s if a in data] for s in getattr(fig, "_brainplot_compose_slots", {}).values()]
    slots += [[a for a in getattr(s, "axes", ()) if a in data] for s in getattr(fig, "subfigs", ())]
    slots += [[a] for a in data if not any(a in s for s in slots)]
    slots = [s for s in slots if s]
    letters = [next((t for a in s for t in a.texts if hasattr(t, "_brainplot_letter")), None) for s in slots]

    groups: dict[str, list[str]] = {}
    for i, (slot, letter) in enumerate(zip(slots, letters), start=1):
        panel = f"panel-{letter.get_text() if letter else i}"
        if letter:
            names[letter] = f"letter-{letter.get_text()}"
        for j, ax in enumerate(slot, start=1):
            own = panel if len(slot) == 1 else f"{panel}-axes-{j}"
            names |= {ax: own, ax.xaxis: f"{own}-x-axis", ax.yaxis: f"{own}-y-axis"}
            for artist in ax.findobj(lambda a: hasattr(a, "_brainplot_part")):
                if artist in names or artist in axes:
                    continue
                label = str(getattr(artist, "get_label", str)() or "")
                stem = f"{own}-{artist._brainplot_part}" + ("" if label.startswith("_") or not label else f"-{label}")
                names[artist] = number(re.sub(r"[^\w.-]+", "-", stem))
        if len(slot) > 1:
            groups[panel] = [names[a] for a in slot]
    names |= {a: number("colorbar") for a in bars}
    names |= {a: number("legend") for f in (fig, *getattr(fig, "subfigs", ())) for a in f.legends}
    return names, groups


def _gather(path: Path, groups: dict[str, list[str]]) -> None:
    """Put the axes of one panel (a row of maps) into one group."""
    known = dict(ElementTree._namespace_map)  # global: the prefixes of the caller come back below
    for prefix, uri in (("", SVG), ("xlink", "http://www.w3.org/1999/xlink")):
        ElementTree.register_namespace(prefix, uri)
    tree = ElementTree.parse(path)
    parents = {child.get("id"): (parent, child) for parent in tree.iter() for child in parent if child.get("id")}
    for panel, members in groups.items():
        found = [parents[m] for m in members if m in parents]
        if len({id(parent) for parent, _ in found}) != 1:
            continue
        parent = found[0][0]
        group = ElementTree.Element(f"{{{SVG}}}g", id=panel)
        parent.insert(list(parent).index(found[0][1]), group)
        for _, child in found:
            parent.remove(child)
            group.append(child)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    ElementTree._namespace_map.clear()
    ElementTree._namespace_map.update(known)


@contextmanager
def named_groups(fig: Any, path: Path | str) -> Iterator[None]:
    """While ``fig`` is saved to an SVG file: text stays text and every part is a named group. Ids the caller set stay."""
    if Path(path).suffix.lower() != ".svg":
        yield
        return
    from ._style import svg_editable_context

    names, groups = _names(fig)
    mine = {a: n for a, n in names.items() if a.get_gid() is None}
    try:
        for artist, name in mine.items():
            artist.set_gid(name)
        with svg_editable_context():
            yield
    finally:
        for artist in mine:
            artist.set_gid(None)
    if groups:
        _gather(Path(path), groups)
