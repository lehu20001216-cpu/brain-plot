"""Sphinx settings for the brain-plot EEG plotting guide."""

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from docutils import nodes
from sphinx_gallery.directives import imgsgnode


project = "brain-plot"
author = "brain-plot contributors"
language = "en"
root_doc = "index"

extensions = [
    "sphinx.ext.autodoc",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
    "rinoh.frontend.sphinx",
]

html_theme = "alabaster"
html_title = "brain-plot | EEG Plotting Guide"
numpydoc_show_class_members = False

sphinx_gallery_conf = {
    "examples_dirs": "../gallery_examples",
    "gallery_dirs": "gallery",
    "filename_pattern": r"plot_",
    "within_subsection_order": "FileNameSortKey",
    "abort_on_example_error": True,
    "download_all_examples": False,
    "capture_repr": (),
    "show_memory": False,
    "show_signature": False,
    "min_reported_time": float("inf"),
}

rinoh_documents = [
    {
        "doc": "index",
        "target": "brain-plot-eeg-guide",
        "title": "brain-plot: EEG Plotting Guide",
        "author": author,
        "template": "guide.rtt",
    },
]


def _pdf_gallery_images(app, doctree, docname):
    # Sphinx-Gallery's responsive HTML image node has no rinoh handler.
    # Embed at true printed physical width (89 mm single column / 183 mm double column).
    if app.builder.name != "rinoh":
        return
    wide_keys = ("plot_03_", "plot_08_", "plot_09_", "plot_10_", "plot_11_", "plot_12_", "plot_13_")
    for node in list(doctree.findall(imgsgnode)):
        uri = str(Path(app.srcdir) / node["uri"].lstrip("/"))
        wide = any(k in node["uri"] for k in wide_keys)
        width = "183mm" if wide else "89mm"
        node.replace_self(nodes.image(uri=uri, alt=node["alt"], width=width, align="center", candidates={"*": uri}))


def _pdf_docstrings(app, what, name, obj, options, lines):
    # The PDF's bundled fonts do not cover CJK. The English unit reminder
    # already precedes this duplicate; keep the bilingual form in help/HTML.
    if app.builder.name == "rinoh" and name.startswith("brainplot."):
        for i, line in enumerate(lines):
            lines[i] = line.replace(" (times 单位为秒)", "").replace("times 单位为秒", "times in seconds")


def setup(app):
    app.connect("autodoc-process-docstring", _pdf_docstrings, priority=400)
    app.connect("doctree-resolved", _pdf_gallery_images)
