"""Sphinx settings of the brainplot site: Quickstart, Examples, API reference."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(REPO_ROOT),
    str(REPO_ROOT / "docs" / "figures"),
    str(REPO_ROOT / "docs" / "manual"),
]

import site_pages
from sphinx_gallery.sorting import FunctionSortKey

project = "brainplot"
author = "brainplot contributors"
language = "en"
root_doc = "index"
exclude_patterns = ["_templates", "**/GALLERY_HEADER.rst"]
templates_path = ["_templates"]

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "numpydoc",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.bibtex",
]

bibtex_bibfiles = ["references.bib"]
bibtex_footbibliography_header = ""

html_theme = "pydata_sphinx_theme"
html_theme_options = {
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "show_nav_level": 1,
    "logo": {
        "image_light": "_static/logo/brainplot-small.svg",
        "image_dark": "_static/logo/brainplot-small-on-dark.svg",
        "alt_text": "brainplot",
    },
}
html_favicon = "_static/logo/icon.svg"
html_sidebars = {
    "quickstart/*": [],
    "tutorial/*": [],
}  # one page, nothing to list
html_static_path = ["_static"]
html_css_files = ["site.css"]
html_js_files = [("notes.js", {"defer": "defer"})]
html_show_sourcelink = False
html_title = "brainplot"

nitpicky = (
    True  # a link without a target is a warning, and the build runs with -W
)
autosummary_generate = True
autosummary_filename_map = {
    "brainplot.mosaic.Mosaic": "brainplot.mosaic.Mosaic-class"
}  # Windows ignores case
autodoc_typehints = "none"  # the docstring says it
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "pandas": ("https://pandas.pydata.org/docs", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
    "mne": ("https://mne.tools/stable", None),
}
numpydoc_show_class_members = False
numpydoc_xref_param_type = True
numpydoc_xref_ignore = "all"
numpydoc_xref_aliases = site_pages.TYPES

sphinx_gallery_conf = {
    "examples_dirs": ["../quickstart", "../tutorial", "../figures"],
    "gallery_dirs": ["quickstart", "tutorial", "auto_examples"],
    "ignore_pattern": r"demo\.py$",
    "doc_module": ("brainplot",),
    "reference_url": {
        "brainplot": None
    },  # functions in the code lead to their pages
    "backreferences_dir": "generated/backreferences",
    "reset_modules": ("matplotlib", site_pages.reset),
    "image_scrapers": (site_pages.scrape,),
    "subsection_order": FunctionSortKey(site_pages.order, "figure order"),
    "within_subsection_order": site_pages.Within,
    "filename_pattern": r"plot_",
    "abort_on_example_error": True,
    "run_stale_examples": True,  # an example that is not run is missing from the pages of its functions
    "download_all_examples": False,
    "capture_repr": (),
    "show_memory": False,
    "show_signature": False,
    "min_reported_time": float("inf"),
}
suppress_warnings = ["config.cache"]  # sort keys and the scraper are functions


def setup(app):
    site_pages.check_examples()
    site_pages.fetch_recordings()
    for cached in (REPO_ROOT / "docs" / "manual").glob(
        "*/searchindex.*"
    ):  # sphinx-gallery would not see functions added since
        cached.unlink()
    app.connect("source-read", site_pages.complete)
    app.connect(
        "autodoc-process-signature", site_pages.short_signature, priority=400
    )  # numpydoc is at 500
    app.connect("autodoc-process-docstring", site_pages.tidy, priority=400)
    app.connect("build-finished", site_pages.check_links)
