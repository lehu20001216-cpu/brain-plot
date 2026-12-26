"""Run the installed skill's Python examples without repository-only inputs."""

from operator import attrgetter
import re
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

import brainplot as bp

SKILL = Path(__file__).resolve().parents[1] / "brain-plot"


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    return shutil.copytree(SKILL, tmp_path_factory.mktemp("skill") / SKILL.name)


def test_installed_links(installed):
    for page in installed.rglob("*.md"):
        text = page.read_text(encoding="utf-8")
        for target in re.findall(r"(?:`|\]\()([^\s`)]*\.md)(?:`|\))", text):
            path = (page.parent / target).resolve()
            assert path.is_relative_to(installed) and path.read_bytes(), (page, target)


def test_installed_api_names(installed):
    for page in installed.rglob("*.md"):
        text = page.read_text(encoding="utf-8")
        for name in re.findall(r"\bbp\.([a-zA-Z_]\w*(?:\.\w+)*)", text):
            assert attrgetter(name)(bp) is not None, (page, name)


def examples():
    for page in sorted((SKILL / "references").glob("*.md")):
        text = page.read_text(encoding="utf-8")
        for block in re.finditer(r"^```python\n(.*?)^```", text, re.MULTILINE | re.DOTALL):
            line = text.count("\n", 0, block.start(1))
            yield pytest.param(page.name, line, block[1], id=f"{page.name}:{line + 1}")


@pytest.mark.parametrize(("name", "line", "source"), list(examples()))
def test_reference_examples(installed, name, line, source, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    page = installed / "references" / name
    before = set(plt.get_fignums())
    try:
        exec(compile("\n" * line + source, str(page), "exec"), {})
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)
