"""python -m pytest test_layout_checks.py: missing-glyph issue and stretched-raster note (2026-11-15)."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import erp_plot as ep  # noqa: E402
from cluster_plot import stretch_notes  # noqa: E402


def test_missing_glyph_reported():
    fig = plt.figure()
    fig.text(0.1, 0.5, "S5-Go晚期", family="Arial")
    fig.text(0.1, 0.2, "plain ASCII", family="Arial")
    issues = [x for x in ep.layout_issues(fig) if "glyphs missing" in x]
    plt.close(fig)
    assert len(issues) == 1 and "晚期" in issues[0]


def test_stretch_note():
    assert stretch_notes(146, np.arange(568, 800, 2.0))  # 230 ms over 146 mm
    assert not stretch_notes(146, np.arange(0, 1001, 2.0))  # whole epoch
