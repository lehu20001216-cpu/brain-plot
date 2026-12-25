"""What Sphinx does not do itself: figures at their printed size, sources of the figures, and a check of all links."""

from __future__ import annotations

import importlib
import inspect
from pathlib import Path
import re
import warnings
from typing import Any

from sphinx.errors import ExtensionError

import brainplot
from brainplot import Display
from brainplot._namespace import FIGURES
from brainplot._signature import _FIGURES as RENDERERS
from brainplot._signature import entry

REPO_ROOT = Path(__file__).resolve().parents[2]
PAGES = REPO_ROOT / "docs" / "figures"
DONE = [
    d for d in FIGURES if (PAGES / d).is_dir()
]  # every figure of these domains must have an example
DATA = """
Data: ERP CORE. Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021). ERP CORE: An open
resource for human event-related potential research. *NeuroImage*, 225, 117465.
`doi:10.1016/j.neuroimage.2020.117465 <https://doi.org/10.1016/j.neuroimage.2020.117465>`__.
Recordings: `osf.io/thsqg <https://osf.io/thsqg/>`__, `CC BY 4.0 <https://creativecommons.org/licenses/by/4.0/>`__,
averaged for these pages.
"""  # at the end of the examples of every page
PX_PER_MM = 4.2  # a two-column figure (180 mm) fills the text column
_OWN = (
    "Factorial designs",
    "Parts",
    "Settings",
)  # sections of ours that numpydoc does not know
TYPES = {  # words of the docstrings that lead to a page
    "mne.Evoked": ":class:`mne.Evoked`",
    "mne.Epochs": ":class:`mne.Epochs`",
    "mne.BaseEpochs": ":class:`mne.Epochs`",
    "mne.Info": ":class:`mne.Info`",
    "Evoked": ":class:`mne.Evoked`",
    "Epochs": ":class:`mne.Epochs`",
    "np.ndarray": ":class:`numpy.ndarray`",
    "numpy.ndarray": ":class:`numpy.ndarray`",
    "pandas.DataFrame": ":class:`pandas.DataFrame`",
    "DataFrame": ":class:`pandas.DataFrame`",
    "matplotlib.axes.Axes": ":class:`matplotlib.axes.Axes`",
    "Axes": ":class:`matplotlib.axes.Axes`",
    "Display": ":class:`brainplot.Display`",
    "Style": ":class:`brainplot.Style`",
}


def shows(page: Path) -> str:
    """The figure of an example: the one it is named after, else the first one it draws, as in ``plot_bar_p_values``."""
    domain, name = page.parent.name, page.stem.removeprefix("plot_")
    if name not in FIGURES[domain]:
        called = re.search(
            rf"^bp\.{domain}\.(\w+)\(", page.read_text(encoding="utf-8"), re.M
        )
        name = called[1] if called else name
    return f"{domain}.{name}"


def check_examples() -> None:
    """A figure without examples stops the build, and so does a page of a figure that is gone."""
    have = {shows(p) for p in PAGES.glob("*/plot_*.py")}
    want = {f"{d}.{name}" for d in DONE for name in FIGURES[d]}
    if have != want:
        raise ExtensionError(
            f"docs/figures: no page for {sorted(want - have)}; no figure for {sorted(have - want)}"
        )


def _warning(message, category, *_) -> str:
    """A page shows what a warning says, not where the library lies on the computer that built the site."""
    return f"{category.__name__}: {message}\n"


warnings.formatwarning = _warning


def fetch_recordings() -> None:
    """The recordings of ERP CORE that the tutorial reads, as their authors published them; kept between builds."""
    import pooch

    folder = REPO_ROOT / "docs" / "tutorial"
    rows = [
        line.split()
        for line in (folder / "n170_files.txt")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    files = pooch.create(
        folder / "N170",
        base_url="",
        registry={n: f"sha256:{h}" for n, h, _ in rows},
        urls={n: u for n, _, u in rows},
    )
    for name in files.registry:
        files.fetch(name)


def order(path: str) -> Any:
    """Sort key of sphinx-gallery: domains and figures in the order of ``FIGURES``, further examples of one after it."""
    at = Path(path)
    if at.suffix != ".py":
        return list(FIGURES).index(at.name) if at.name in FIGURES else -1
    figure = shows(PAGES / at.parent.name / at.name).split(".")[1]
    further = at.stem != f"plot_{figure}"
    return FIGURES[at.parent.name].index(figure), further, at.stem


class Within:
    """``order`` for the pages of one domain; sphinx-gallery passes file names and the folder apart."""

    def __init__(self, src_dir: str) -> None:
        self.src_dir = Path(src_dir).resolve()

    def __call__(self, filename: str) -> Any:
        return (
            order(str(self.src_dir / filename))
            if self.src_dir.parent == PAGES
            else filename
        )


def reset(gallery_conf: dict[str, Any], fname: str) -> None:
    """Every example starts with the default colours."""
    brainplot.set_style(theme="house")


def scrape(
    block: Any, block_vars: dict[str, Any], gallery_conf: dict[str, Any]
) -> str:
    """Save the figure the code block returned; ``save`` runs the checks, so a figure it refuses stops the build."""
    shown = block_vars["example_globals"].get("___")
    if not isinstance(shown, Display):
        from sphinx_gallery.scrapers import matplotlib_scraper

        return matplotlib_scraper(block, block_vars, gallery_conf)
    block_vars["example_globals"]["___"] = (
        None  # not shown again by the next block
    )
    path = Path(next(block_vars["image_path_iterator"]))
    return _image(shown, path, gallery_conf["src_dir"])


def _image(shown: Display, path: Path, src_dir: str) -> str:
    """Save the figure and return the reST that shows it at its printed size."""
    shown.save(path, dpi=250, bbox_inches=None)
    width, height = (round(25.4 * v) for v in shown.fig.get_size_inches())
    src = path.relative_to(src_dir).as_posix()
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
        elif (
            head and head[2] and " " not in head[1]
        ):  # one line without a body, as in Settings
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


def _figure_of(name: str) -> tuple[str, str] | None:
    """``("erp", "waveform")`` for ``"brainplot.erp.waveform"``, None for what is not a figure."""
    parts = name.split(".")
    return (
        (parts[1], parts[2])
        if len(parts) == 3 and parts[2] in FIGURES.get(parts[1], ())
        else None
    )


def short_signature(
    app: Any,
    what: str,
    name: str,
    obj: Any,
    options: Any,
    signature: str,
    returns: str,
) -> Any:
    """The arguments of a figure without the hundred that style its parts; the page lists those below."""
    if _figure_of(name) is None:
        return None
    head = (inspect.getdoc(obj) or "").split("\nParts\n")[0]
    named = {
        n.strip()
        for line in re.findall(r"^([\w, ]+?) ?:", head, flags=re.M)
        for n in line.split(",")
    }
    shown = [
        p.replace(annotation=p.empty)
        for p in inspect.signature(obj).parameters.values()
        if p.name in named or p.default is p.empty
    ]
    return str(inspect.Signature(shown))[:-1] + ", ...)", None


def _related(domain: str, name: str) -> list[str]:
    """Combined figures that hold this one, or the panels of a combined one."""
    words = set(name.split("_"))
    return [
        f"brainplot.{d}.{n}"
        for d in FIGURES
        for n in FIGURES[d]
        if (d, n) != (domain, name)
        and (words < set(n.split("_")) or (len(words) > 1 and {n} < words))
    ]


def tidy(
    app: Any, what: str, name: str, obj: Any, options: Any, lines: list[str]
) -> None:
    """Our own sections in the form numpydoc knows, and the related figures as See Also."""
    text = "\n".join(lines)
    at = min(
        (
            m.start()
            for s in _OWN
            if (m := re.search(rf"^{s}\n-+$", text, flags=re.M))
        ),
        default=None,
    )
    own = "" if at is None else text[at:]
    text = text if at is None else text[:at]
    start = re.search(r"^Notes\n-+\n", text, flags=re.M)
    before, after = (
        (text, "")
        if start is None
        else (text[: start.start()], text[start.end() :])
    )
    named = re.search(
        r"^See Also\n-+$", text, flags=re.M
    )  # the text names them itself
    if (
        not named
        and (figure := _figure_of(name))
        and (related := _related(*figure))
    ):
        before += "\n\nSee Also\n--------\n" + "\n".join(related) + "\n\n"
    text = before
    if own or after:
        text += (
            "\n\nNotes\n-----\n" + "\n".join(_sections(own)) + "\n\n" + after
        )
    lines[:] = text.splitlines()


def complete(app: Any, docname: str, source: list[str]) -> None:
    """Add the citation to pages with figures, the function to its example, and the source to its function."""
    if docname == "auto_examples/index":
        source[0] += DATA
    elif docname == "quickstart/plot_quickstart":
        source[0] += "\n.. rst-class:: size\n" + DATA
    elif docname == "tutorial/plot_eeglab":  # the recordings themselves
        source[0] += "\n.. rst-class:: size\n" + DATA.replace(
            ",\naveraged for these pages", ""
        )
    elif page := re.fullmatch(r"auto_examples/(\w+)/plot_(\w+)", docname):
        full = f"brainplot.{shows(PAGES / page[1] / f'plot_{page[2]}.py')}"
        title = re.search(r"^=+\n", source[0], flags=re.M)
        source[0] = (
            source[0][: title.end()]
            + f"\n:func:`{full}`\n"
            + source[0][title.end() :]
        )
        source[0] += "\n.. rst-class:: size\n" + DATA
    elif docname.startswith("generated/") and (
        figure := _figure_of(docname.removeprefix("generated/"))
    ):
        source[0] += "\n".join(
            ["", "", ".. rubric:: Source", "", *_source(*figure)]
        )


def public() -> set[str]:
    """Every function and class a user calls by name."""
    out = {f"brainplot.{d}.{n}" for d, names in FIGURES.items() for n in names}
    for name in brainplot.__all__:
        value = getattr(brainplot, name)
        if callable(value) and not inspect.ismodule(value):
            out.add(f"brainplot.{name}")
    return out | {f"brainplot.datasets.{n}" for n in brainplot.datasets.__all__}


def check_links(app: Any, exception: Exception | None) -> None:
    """Stop when a function has no page, or an example leads to no function."""
    if exception or app.builder.format != "html":
        return
    out = Path(app.outdir)
    missing = sorted(
        n for n in public() if not (out / "generated" / f"{n}.html").is_file()
    )
    if missing:
        raise ExtensionError(
            f"No page for {', '.join(missing)}; add them to docs/manual/api.rst."
        )
    for figure in (f"brainplot.{d}.{n}" for d in DONE for n in FIGURES[d]):
        if "sphx-glr-thumbcontainer" not in (
            out / "generated" / f"{figure}.html"
        ).read_text(encoding="utf-8"):
            raise ExtensionError(f"{figure}: its page shows no example.")
    for page in [
        *(out / "auto_examples").glob("*/plot_*.html"),
        *(out / "quickstart").glob("plot_*.html"),
        *(out / "tutorial").glob("plot_*.html"),
    ]:
        code = "".join(
            re.findall(
                r"highlight-Python .*?</pre>",
                page.read_text(encoding="utf-8"),
                flags=re.S,
            )
        )
        called = set(
            re.findall(r"bp\.[\w.]+(?=\()", re.sub(r"<[^>]+>", "", code))
        )
        linked = {
            re.sub(r"<[^>]+>", "", a)
            for a in re.findall(
                r"<a href=\"[^\"]*generated/[^>]*>(.*?)</a>", code
            )
        }
        if dead := sorted(
            c for c in called if c not in linked and not c.endswith(".panel")
        ):
            raise ExtensionError(
                f"{page.name}: no link from {', '.join(dead)}."
            )
