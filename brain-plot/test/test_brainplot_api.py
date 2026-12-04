"""Checks for the `brainplot` import API (repository root brainplot/): python brain-plot/test/test_brainplot_api.py  (prints OK).

Needs the package importable (pip install -e . from the repository root) and the demo data
(python examples/make_demo_data.py) for the drawing checks; without demo data only the safety checks run.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")  # a non-Agg backend: the API must draw anyway and give it back afterwards
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))  # also works from a checkout without install
import brainplot as bp  # noqa: E402

rc_before = {k: v for k, v in plt.rcParams.items() if k != "backend"}

# errors raise BrainPlotError instead of exiting the interpreter
try:
    bp.erp({"data": "/nonexistent"})
except bp.BrainPlotError as e:
    assert "conditions" in str(e), e
else:
    raise AssertionError("bad spec did not raise")

specs = ROOT / "examples" / "specs"
if (ROOT / "examples" / "demo_data").exists():
    pngs = bp.erp(specs / "p3_combo.json", show=False)
    assert pngs and all(p.suffix == ".png" and p.exists() for p in pngs), pngs
    pngs = bp.microstate(specs / "microstate_k4.json", show=False)
    assert pngs and all(p.exists() for p in pngs), pngs
    info = bp.inspect(ROOT / "examples" / "demo_data")
    assert set(info["groups"]) == {"Control", "Patient"}, info["groups"]
else:
    print("no examples/demo_data: drawing checks skipped (python examples/make_demo_data.py)")

assert matplotlib.get_backend() == "svg", matplotlib.get_backend()
changed = [k for k, v in rc_before.items() if plt.rcParams[k] != v]
assert not changed, f"rcParams leaked: {changed}"
assert bp.erp_plot.__name__ == "erp_plot"
print("OK")
