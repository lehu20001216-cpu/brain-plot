"""Rebuild the upgrade gallery with synthetic data only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from brainplot._spec.compose import compose_figure, validate_contract
from brainplot._spec.distribution import draw_distribution
from brainplot._spec.sequence import load, render


def render_all(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, slug, display_dpi=160):
        target = out / f"{slug}.webp"
        with tempfile.TemporaryDirectory() as d:
            temp = Path(d) / "figure.png"
            fig.savefig(temp, dpi=display_dpi, facecolor="white")
            with Image.open(temp) as im:
                im.convert("RGB").save(target, "WEBP", quality=86, method=6)
        plt.close(fig)
        return target

    specs = ROOT / "examples" / "specs"
    for sp in sorted(specs.glob("distribution_*.json")):
        spec = json.loads(sp.read_text(encoding="utf-8"))
        frame = pd.read_csv(sp.parent / spec["data"])
        fig, _ = draw_distribution(frame, {**spec, "preset": "brain-editorial"})
        save(fig, spec["kind"])

    sequence = load(
        ROOT / "examples" / "data" / "synthetic_eye_intervals.csv", ["Source text", "Draft", "Reference", "Other"]
    )
    for mode in ("transitions", "scanpath", "occupancy", "dwell"):
        fig, _ = render(sequence, mode, preset="brain-editorial")
        save(fig, mode)

    # Same waveforms and geometry for all presets. No participant recordings.
    rng = np.random.default_rng(42)
    times = np.arange(-150, 601, 10)
    with tempfile.TemporaryDirectory() as temp_dir:
        base = Path(temp_dir)
        rows = []
        for g, j in zip(("Group A", "Group B", "Group C"), range(3)):
            for sub in range(12):
                for cond, sign in (("Compatible", -1), ("Conflict", 1)):
                    signal = (
                        (-2.0 - j * 0.9 - sign * 0.5) * np.exp(-(((times - 198 - 12 * j) / 51) ** 2))
                        + (2.5 + j * 1.15 + sign * 0.4) * np.exp(-(((times - 405 - 18 * j) / 95) ** 2))
                        + rng.normal(0, 0.35, times.size)
                    )
                    rows.extend((g, f"{g[-1]}{sub:02d}", cond, t, "Cz", value) for t, value in zip(times, signal))
        pd.DataFrame(rows, columns=["group", "subject_id", "condition", "time_ms", "channel", "value_uv"]).to_csv(
            base / "demo-erp.csv", index=False
        )
        for preset in ("brain-paper", "brain-editorial", "brain-accessible", "brain-talk"):
            panel = {
                "type": "erp_table",
                "data": "demo-erp.csv",
                "channel": "Cz",
                "value_col": "value_uv",
                "windows": [{"tmin_ms": 180, "tmax_ms": 250}],
                "error": "none",
            }
            panels = [{**panel, "conditions": [cond], "title": cond} for cond in ("Compatible", "Conflict")]
            spec = {
                "name": preset,
                "preset": preset,
                "layout": {"cols": 2, "rows": 1},
                "width_mm": 180,
                "height_mm": 82,
                "panels": panels,
                "title": "Conflict and compatibility",
                "subtitle": "Synthetic ERP  |  Cz  |  negative up",
                "out_dir": str(base),
                "claim": "Style comparison on identical synthetic waveforms",
                "time_locked_to": "Simulated stimulus",
            }
            errors = validate_contract(spec, base)
            if errors:
                raise RuntimeError(errors)
            record = compose_figure(spec, base)
            if record["qa"]["fail_count"]:
                raise RuntimeError(record["qa"])
            with Image.open(record["outputs"]["png"]) as im:
                im.thumbnail((1400, 1000))
                im.convert("RGB").save(out / f"{preset}.webp", "WEBP", quality=88, method=6)
    print(f"Rendered 13 synthetic previews in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "upgrade-gallery")
    render_all(parser.parse_args().out)
