"""README.md, its Chinese version and its figures say the same."""

from pathlib import Path
import re
import subprocess
import sys

import pytest

import brainplot
from brainplot._namespace import FIGURES

ROOT = Path(__file__).resolve().parents[1]
EN, ZH = ((ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "README.zh-CN.md"))


def test_both_languages_have_the_same_code_and_figures():
    for pattern in (r"^```.*?^```", r"docs/images/[\w.-]+"):
        assert re.findall(pattern, EN, re.M | re.S) == re.findall(pattern, ZH, re.M | re.S)


def test_every_figure_is_there():
    for path in re.findall(r"docs/images/[\w.-]+", EN):
        assert (ROOT / path).exists(), path


def test_every_figure_function_is_listed():
    rows = dict(re.findall(r"^\| `bp\.(\w+)` \| (.*) \|$", EN, re.M))
    listed = {domain: set(re.findall(r"`(\w+)`", names)) for domain, names in rows.items()}
    assert listed == {domain: set(figures) for domain, figures in FIGURES.items()}


def test_the_citation_names_this_version():
    assert f'version: "{brainplot.__version__}"' in (ROOT / "CITATION.cff").read_text(encoding="utf-8")


@pytest.mark.slow
def test_the_code_of_the_readme_runs(tmp_path):
    subprocess.run([sys.executable, ROOT / "examples" / "build_readme_figures.py", tmp_path], check=True, cwd=ROOT)
    assert {p.name for p in tmp_path.iterdir()} == {Path(p).name for p in re.findall(r"docs/images/[\w.-]+", EN)}
