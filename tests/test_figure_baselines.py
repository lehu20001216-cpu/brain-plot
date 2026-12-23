"""The approved figures stay as they are: every figure of the manual pages against its picture in ``baseline/figures``.

A wanted change: ``python tests/test_figure_baselines.py`` writes the pictures again; look at each one that git shows as
changed before you commit it. Pixels depend on matplotlib and MNE, so other versions than the recorded ones are skipped.
"""

import ast
import json
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
from matplotlib.font_manager import FontProperties, findfont
import matplotlib.pyplot as plt
import mne
import numpy as np
from PIL import Image
import pytest

from brainplot import _qa as brain_qa

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "docs" / "figures").glob("*/plot_*.py"))
BASELINE = Path(__file__).parent / "baseline" / "figures"
MADE_WITH = BASELINE / "made_with.json"


def _versions():
    font = Path(findfont(FontProperties(family=["Arial", "Helvetica", "DejaVu Sans"]))).name.lower()
    return {"matplotlib": matplotlib.__version__, "mne": mne.__version__, "font": font}


def figures(page: Path, *, qa_results: dict | None = None):
    """The name and the pixels of each figure a page draws, one per block between ``# %%`` lines."""
    sys.path.insert(0, str(ROOT / "docs" / "figures"))
    space = {}
    try:
        for i, block in enumerate(page.read_text(encoding="utf8").split("# %%")):
            body = ast.parse(block)
            shown = body.body.pop() if isinstance(body.body[-1], ast.Expr) else None
            exec(compile(body, str(page), "exec"), space)
            if shown is None or isinstance(shown.value, ast.Constant):
                continue
            fig = eval(compile(ast.Expression(shown.value), str(page), "eval"), space).fig
            fig.set_dpi(100)
            fig.canvas.draw()
            name = f"{page.parent.name}_{page.stem[5:]}_{i}.png"
            pixels = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            if qa_results is not None:
                qa_results[name] = brain_qa.evaluate_figure(fig)
            yield name, pixels
            plt.close("all")
    finally:
        sys.path.pop(0)
        plt.close("all")


@pytest.mark.parametrize("page", PAGES, ids=lambda p: f"{p.parent.name}/{p.stem[5:]}")
def test_the_figures_of_a_page_have_not_changed(page, tmp_path):
    if json.loads(MADE_WITH.read_text()) != _versions():
        pytest.skip("the pictures were made with other versions")
    qa_results: dict[str, dict] = {}
    drawn = dict(figures(page, qa_results=qa_results))
    assert {p.name for p in BASELINE.glob(f"{page.parent.name}_{page.stem[5:]}_[0-9]*.png")} == set(drawn)
    for name, now in drawn.items():
        before = np.asarray(Image.open(BASELINE / name))
        Image.fromarray(now).save(tmp_path / name)
        where = f"{name}: compare {BASELINE / name} with {tmp_path / name}"
        assert before.shape == now.shape, f"other size, {before.shape} and {now.shape}. {where}"
        moved = np.abs(before.astype(int) - now).max(axis=2) > 8
        assert not moved.any(), f"{moved.sum()} pixels differ. {where}"
    qa_failures = []
    for name, report in qa_results.items():
        if report["fail_count"]:
            failed = [
                {
                    "check_id": c["check_id"],
                    "panel_id": c["panel_id"],
                    "observed": c["observed"],
                    "diagnostics": c["diagnostics"],
                }
                for c in report["checks"]
                if c["severity"] == "FAIL"
            ]
            qa_failures.append(f"{name}: {failed}")
    assert not qa_failures, "Hard-gate QA failed:\n" + "\n".join(qa_failures)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))  # this copy of brainplot, not an installed one
    drawn = {name: picture for page in PAGES for name, picture in figures(page)}
    os.makedirs(BASELINE, exist_ok=True)
    for old in BASELINE.glob("*.png"):
        old.unlink()
    for name, picture in drawn.items():
        Image.fromarray(picture).save(BASELINE / name, optimize=True)
    MADE_WITH.write_text(json.dumps(_versions(), indent=2) + "\n", newline="\n")
