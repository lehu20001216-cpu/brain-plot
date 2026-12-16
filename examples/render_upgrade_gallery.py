"""Rebuild the upgrade gallery using real EEGBCI EEG data and example specs."""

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

    # Real 64-ch human EEG waveforms from PhysioNet EEGBCI v1.0.0 fixture (ODC-By 1.0).
    with np.load(ROOT / "examples" / "data" / "eegbci_real_fixture.npz", allow_pickle=False) as z:
        ch_names = [str(c) for c in z["ch_names"]]
        times_ms = np.asarray(z["erp_times"], dtype=np.float64) * 1000.0
        cz = ch_names.index("Cz")
        ev_rest = np.asarray(z["ev_rest"], dtype=np.float64)[:, cz, :] * 1e6
        ev_left = np.asarray(z["ev_left"], dtype=np.float64)[:, cz, :] * 1e6
        ev_right = np.asarray(z["ev_right"], dtype=np.float64)[:, cz, :] * 1e6
        subjects = [int(s) for s in z["subjects"]]

    with tempfile.TemporaryDirectory() as temp_dir:
        base = Path(temp_dir)
        rows = []
        for task_label, cond_map in (
            ("Left-hand MI", (("Rest", ev_rest), ("Motor Imagery", ev_left))),
            ("Right-hand MI", (("Rest", ev_rest), ("Motor Imagery", ev_right))),
        ):
            for grp_name, arr in cond_map:
                for sub_idx, sub_id in enumerate(subjects):
                    for t_ms, val in zip(times_ms, arr[sub_idx]):
                        rows.append((grp_name, f"S{sub_id:03d}", task_label, float(t_ms), "Cz", float(val)))
        pd.DataFrame(rows, columns=["group", "subject_id", "condition", "time_ms", "channel", "value_uv"]).to_csv(
            base / "eegbci-erp.csv", index=False
        )
        for preset in ("brain-paper", "brain-editorial", "brain-accessible", "brain-talk"):
            panel = {
                "type": "erp_table",
                "data": "eegbci-erp.csv",
                "channel": "Cz",
                "value_col": "value_uv",
                "windows": [{"tmin_ms": 200, "tmax_ms": 400}],
                "error": "none",
            }
            panels = [{**panel, "conditions": [cond], "title": cond} for cond in ("Left-hand MI", "Right-hand MI")]
            spec = {
                "name": preset,
                "preset": preset,
                "layout": {"cols": 2, "rows": 1},
                "width_mm": 180,
                "height_mm": 82,
                "panels": panels,
                "title": "Motor Imagery ERP (PhysioNet EEGBCI)",
                "subtitle": "Real EEGBCI ERP  |  Cz  |  positive up",
                "out_dir": str(base),
                "claim": "Style comparison on real EEGBCI human EEG waveforms",
                "time_locked_to": "Motor imagery cue onset",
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
    print(f"Rendered 13 previews (with real EEGBCI ERP presets) in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "upgrade-gallery")
    render_all(parser.parse_args().out)
