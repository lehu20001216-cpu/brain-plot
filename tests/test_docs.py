"""Help texts in the numpydoc standard: every argument explained, in the order of the signature, with examples that run."""

from __future__ import annotations

import doctest
import inspect
import re

import matplotlib
import mne
import pytest

matplotlib.use("Agg")

import brainplot as bp
from brainplot._docs import FIGURES, SHARED

SECTIONS = ["Parameters", "Returns", "See Also", "Notes", "References", "Examples"]


def _figure(name):
    domain, figure = name.split(".")
    return getattr(getattr(bp, domain), figure)


def _section(doc, title):
    found = re.search(rf"^{title}\n-+\n(.*?)(?=^\S[^\n]*\n-{{3,}}$|\Z)", doc, re.M | re.S)
    assert found, f"no section {title}"
    return found[1]


@pytest.mark.parametrize("name", FIGURES)
def test_every_argument_is_explained_in_order(name):
    draw = _figure(name)
    entries = re.findall(r"^(\*{0,2}\w+)(?: : (.+))?\n    \S", _section(inspect.getdoc(draw), "Parameters"), re.M)
    explained = [n.lstrip("*") for n, _ in entries]
    assert explained == list(inspect.signature(draw).parameters)
    assert all(kind for n, kind in entries if not n.startswith("*"))


@pytest.mark.parametrize("name", FIGURES)
def test_sections_stand_in_the_order_of_numpydoc(name):
    doc = inspect.getdoc(_figure(name))
    titles = re.findall(r"^(\S[^\n]*)\n-{3,}$", doc, re.M)
    assert titles == [s for s in SECTIONS if s in titles]
    assert {"Parameters", "Returns", "See Also", "Examples"} <= set(titles)
    assert "%%" not in doc


@pytest.mark.parametrize("name", FIGURES)
def test_the_examples_run(name):
    test = doctest.DocTestParser().get_doctest(inspect.getdoc(_figure(name)), {}, name, None, 0)
    assert test.examples
    said: list[str] = []
    with mne.utils.use_log_level("ERROR"):  # recent MNE advises rng= over seed=, which older releases lack
        result = doctest.DocTestRunner(verbose=False, optionflags=doctest.ELLIPSIS).run(test, out=said.append)
    assert result.failed == 0, "".join(said)


def test_no_shared_text_is_left_over():
    texts = "".join(FIGURES.values())
    assert [n for n in SHARED if f"%({n})s" not in texts] == []
