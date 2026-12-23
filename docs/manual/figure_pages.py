"""Pages of docs/figures: images at their printed size, and after the examples the arguments, the source and links."""

from __future__ import annotations

import importlib
import inspect
import re
from pathlib import Path
from typing import Any

import brainplot
from brainplot import Display
from brainplot._namespace import FIGURES
from brainplot._signature import _FIGURES as RENDERERS
from brainplot._signature import entry
from sphinx.errors import ExtensionError

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGES = REPO_ROOT / "docs" / "figures"
DONE = [d for d in FIGURES if (PAGES / d).is_dir()]  # every figure of these domains must have a page
DATA = """
Data: ERP CORE. Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021). ERP CORE: An open
resource for human event-related potential research. *NeuroImage*, 225, 117465.
`doi:10.1016/j.neuroimage.2020.117465 <https://doi.org/10.1016/j.neuroimage.2020.117465>`__.
Recordings: `osf.io/thsqg <https://osf.io/thsqg/>`__, `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__,
averaged for these pages.
"""  # at the end of the examples of every page
PX_PER_MM = 4.2  # a two-column figure (180 mm) fills the text column


def check_pages() -> None:
    """A figure without examples stops the build, and so does a page of a figure that is gone."""
    have = {f"{p.parent.name}.{p.stem.removeprefix('plot_')}" for p in PAGES.glob("*/plot_*.py")}
    want = {f"{d}.{name}" for d in DONE for name in FIGURES[d]}
    if have != want:
        raise ExtensionError(f"docs/figures: no page for {sorted(want - have)}; no figure for {sorted(have - want)}")


def order(path: str) -> int:
    """Sort key of sphinx-gallery: domains and figures in the order of ``FIGURES``."""
    at = Path(path)
    if at.suffix != ".py":
        return list(FIGURES).index(at.name) if at.name in FIGURES else -1
    return FIGURES[at.parent.name].index(at.stem.removeprefix("plot_"))


class Within:
    """``order`` for the pages of one domain; sphinx-gallery passes file names and the folder apart."""

    def __init__(self, src_dir: str) -> None:
        self.src_dir = Path(src_dir).resolve()

    def __call__(self, filename: str) -> Any:
        return order(str(self.src_dir / filename)) if self.src_dir.parent == PAGES else filename


def scrape(block: Any, block_vars: dict[str, Any], gallery_conf: dict[str, Any]) -> str:
    """Save the figure the code block returned; ``save`` runs the checks, so a figure it refuses stops the build."""
    shown = block_vars["example_globals"].get("___")
    if not isinstance(shown, Display):
        from sphinx_gallery.scrapers import matplotlib_scraper

        return matplotlib_scraper(block, block_vars, gallery_conf)
    block_vars["example_globals"]["___"] = None  # not shown again by the next block
    path = Path(next(block_vars["image_path_iterator"]))
    shown.save(path, dpi=250, bbox_inches=None)
    width, height = (round(25.4 * v) for v in shown.fig.get_size_inches())
    src = path.relative_to(gallery_conf["src_dir"]).as_posix()
    return (
        f"\n.. image:: /{src}\n   :width: {width * PX_PER_MM:.0f}px\n   :class: figure\n"
        f"   :alt: {width} × {height} mm\n\n.. rst-class:: size\n\n{width} × {height} mm\n"
    )


def _sections(doc: str) -> list[str]:
    """The docstring as reST: every ``name : text`` entry of a section becomes an item of a definition list."""
    out, lines, i = [], doc.splitlines(), 0
    while i < len(lines):
        if i + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[i + 1].strip()):
            out += ["", f".. rubric:: {lines[i].strip()}", ""]
            i += 2
            continue
        head = re.fullmatch(r"(\w[\w, ]*?) ?:(?: (.*))?", lines[i])
        if head and (i + 1 < len(lines) and lines[i + 1].startswith("    ")):
            out += [f"``{head[1]}``" + (f" : {head[2]}" if head[2] else "")]
        elif head and head[2] and " " not in head[1]:  # one line without a body, as in Settings
            out += [f"``{head[1]}``", f"    {head[2]}"]
        else:
            out.append(lines[i])
        i += 1
    return out


def _source(domain: str, name: str) -> list[str]:
    figure = entry(domain, name)
    if figure is None:
        return []
    module, functions, _ = RENDERERS[figure]
    package = "brainplot" if module.startswith(".") else "brainplot._render"
    mod = importlib.import_module(f".{module.lstrip('.')}", package)
    out = []
    for function in functions:
        draw = inspect.unwrap(getattr(mod, function))
        file = Path(inspect.getsourcefile(draw)).resolve()
        line = inspect.getsourcelines(draw)[1]
        out += [
            ".. raw:: html",
            "",
            f"   <details class='source'><summary>{file.relative_to(REPO_ROOT).as_posix()}:{line} {function}</summary>",
            "",
            f".. literalinclude:: /{Path('../..', file.relative_to(REPO_ROOT)).as_posix()}",
            f"   :pyobject: {function}",
            f"   :lineno-start: {line}",
            "",
            ".. raw:: html",
            "",
            "   </details>",
            "",
        ]
    return out


def complete(app: Any, docname: str, source: list[str]) -> None:
    """Add arguments, source and related figures to a figure page, and to the overview what has no page yet."""
    if docname == "figures/index":
        source[0] += DATA
        left = {d: names for d, names in FIGURES.items() if d not in DONE}
        rows = [f"* **{d}**: " + ", ".join(f"``{n}``" for n in names) for d, names in left.items()]
        if rows:
            source[0] += "\n".join(["", "No page yet", "===========", "", *rows, ""])
        return
    page = re.fullmatch(r"figures/(\w+)/plot_(\w+)", docname)
    if not page:
        return
    domain, name = page.groups()
    words = set(name.split("_"))
    related = [
        f"/figures/{d}/plot_{n}"
        for d in DONE
        for n in FIGURES[d]
        if n != name and (words < set(n.split("_")) or (len(words) > 1 and {n} < words))
    ]
    doc = inspect.getdoc(getattr(getattr(brainplot, domain), name)) or ""
    out = [
        "",
        ".. rst-class:: size",
        *DATA.splitlines(),
        "",
        "Arguments",
        "---------",
        "",
        *_sections(doc),
        "",
        "Source",
        "------",
        "",
        *_source(domain, name),
    ]
    if related:
        title = "Its panels" if len(words) > 1 else "Combined figures with it"
        out += [title, "-" * len(title), "", *(f"* :doc:`{target}`" for target in related), ""]
    source[0] += "\n".join(out)
