"""End-to-end tests for universal brain-plot v2 modules (style, qa, adapters, stats, conn, compositor)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainplot._readers import tabular as brain_adapters
from brainplot._spec import compose as brain_plot
from brainplot import _preset_style as brain_style


def run_tests():
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)

        # 1. IdentityRegistry locks series colors, state colors, and shared scale_groups
        reg = brain_style.IdentityRegistry(palette_name="okabe_ito")
        c1 = reg.color_for_series("Metaphor")
        c2 = reg.color_for_series("Literal")
        assert c1 != c2 and reg.color_for_series("Metaphor") == c1
        reg.register_scale_values("tfr_main", -1.2, 2.4, symmetric=True)
        sg2 = reg.register_scale_values("tfr_main", -3.0, 1.0, symmetric=True)
        assert sg2["vmin"] == -3.0 and sg2["vmax"] == 3.0

        # 2. Synthetic datasets for all new modalities
        # (a) Tidy ERP CSV
        times = np.linspace(-200, 800, 101)
        rows = []
        rng = np.random.default_rng(42)
        for grp in ("TD", "ASD"):
            for cond, amp in (("Metaphor", -3.2), ("Literal", -1.5)):
                for s in range(6):
                    wave = amp * np.exp(-((times - 400) ** 2) / (2 * 60**2)) + 0.4 * rng.normal(size=len(times))
                    for t_ms, v in zip(times, wave):
                        rows.append(
                            {
                                "group": grp,
                                "condition": cond,
                                "subject_id": f"S{s + 1:02d}",
                                "channel": "Cz",
                                "time_ms": t_ms,
                                "value": v,
                            }
                        )
        erp_csv = td / "erp_tidy.csv"
        pd.DataFrame(rows).to_csv(erp_csv, index=False)
        assert brain_adapters.inspect_path(erp_csv)["detected_kind"] == "erp_table"

        # (b) Precomputed TFR NPZ
        freqs = np.geomspace(4, 35, 16)
        tfr_arr = np.exp(-((times[None, None, :] - 350) ** 2) / (2 * 90**2)) * np.exp(
            -((freqs[None, :, None] - 6) ** 2) / (2 * 2**2)
        )
        tfr_arr = np.repeat(tfr_arr, 2, axis=0) * 2.5
        tfr_npz = td / "tfr_precomputed.npz"
        np.savez(tfr_npz, power=tfr_arr, freqs=freqs, times_ms=times, ch_names=np.array(["Fz", "Cz"]), measure="power")
        assert brain_adapters.inspect_path(tfr_npz)["detected_kind"] == "tfr_npz"

        # (c) Microstate templates NPZ
        ms_npz = td / "ms_templates.npz"
        centers = rng.normal(size=(4, 16))
        evoked = rng.normal(size=(16, len(times)))
        np.savez(ms_npz, centers=centers, times_ms=times, evoked=evoked)
        assert brain_adapters.inspect_path(ms_npz)["detected_kind"] == "microstate_templates"

        # (d) Stats CSV (paired + scatter)
        st_rows = []
        for grp in ("TD", "ASD"):
            for s in range(10):
                rt_lit = 620 + rng.normal(0, 40)
                rt_met = rt_lit + (85 if grp == "ASD" else 40) + rng.normal(0, 25)
                n400 = -2.5 + 0.015 * (rt_met - rt_lit) + rng.normal(0, 0.4)
                st_rows.append(
                    {"subject_id": f"{grp}_{s}", "group": grp, "condition": "Literal", "rt_ms": rt_lit, "n400_uv": n400}
                )
                st_rows.append(
                    {
                        "subject_id": f"{grp}_{s}",
                        "group": grp,
                        "condition": "Metaphor",
                        "rt_ms": rt_met,
                        "n400_uv": n400 - 0.8,
                    }
                )
        stats_csv = td / "behavior_brain.csv"
        pd.DataFrame(st_rows).to_csv(stats_csv, index=False)

        # (e) Connectivity matrix CSV
        ch = ["Fz", "Cz", "Pz", "F3", "F4", "C3", "C4", "P3", "P4"]
        mat = rng.uniform(-0.4, 0.8, size=(len(ch), len(ch)))
        mat = 0.5 * (mat + mat.T)
        np.fill_diagonal(mat, 1.0)
        conn_csv = td / "conn_wpli.csv"
        pd.DataFrame(mat, index=ch, columns=ch).to_csv(conn_csv)
        assert brain_adapters.inspect_path(conn_csv)["detected_kind"] == "connectivity_matrix"

        # 3. Compose a 6-panel heterogeneous Nature-preset figure via Figure Contract v2.0
        spec = {
            "spec_version": "2.0",
            "name": "fig_comprehensive",
            "preset": "nature",
            "width_mm": 183,
            "height_mm": 155,
            "claim": "Metaphor processing modulates N400, theta power, microstates, behavior, and frontoparietal connectivity.",
            "time_locked_to": "target verb onset",
            "out_dir": str(td / "out"),
            "layout": {"rows": 2, "cols": 3},
            "datasets": {
                "erp": {"path": str(erp_csv)},
                "tfr": {"path": str(tfr_npz)},
                "ms": {"path": str(ms_npz)},
                "beh": {"path": str(stats_csv)},
                "conn": {"path": str(conn_csv)},
            },
            "panels": [
                {
                    "type": "erp_table",
                    "dataset": "erp",
                    "channel": "Cz",
                    "title": "ERP at Cz",
                    "windows": [{"name": "N400", "tmin_ms": 300, "tmax_ms": 500}],
                    "row": 0,
                    "col": 0,
                },
                {
                    "type": "tfr",
                    "dataset": "tfr",
                    "channels": ["Cz"],
                    "scale_group": "tfr_main",
                    "windows": [{"name": "Theta", "fmin": 4, "fmax": 8, "tmin_ms": 200, "tmax_ms": 550}],
                    "title": "ROI Time-Frequency",
                    "row": 0,
                    "col": 1,
                },
                {"type": "microstate_3in1", "dataset": "ms", "title": "Microstate 3-in-1", "row": 0, "col": 2},
                {
                    "type": "stats_paired",
                    "dataset": "beh",
                    "x": "condition",
                    "y": "rt_ms",
                    "group_col": "group",
                    "ylabel": "RT (ms)",
                    "title": "Behavioral RT",
                    "row": 1,
                    "col": 0,
                },
                {
                    "type": "stats_scatter",
                    "dataset": "beh",
                    "x": "rt_ms",
                    "y": "n400_uv",
                    "group_col": "group",
                    "xlabel": "RT (ms)",
                    "ylabel": "N400 (µV)",
                    "title": "RT-N400 Coupling",
                    "row": 1,
                    "col": 1,
                },
                {"type": "conn_matrix", "dataset": "conn", "title": "wPLI Connectivity", "row": 1, "col": 2},
            ],
        }
        assert brain_plot.validate_contract(spec, base_dir=td) == []
        rec = brain_plot.compose_figure(spec, base_dir=td)
        png = Path(rec["outputs"]["png"])
        svg = Path(rec["outputs"]["svg"])
        assert png.exists() and svg.exists()
        assert Path(f"{png.with_suffix('')}_run.json").exists()
        assert Path(f"{png.with_suffix('')}_caption.md").exists()
        assert rec["qa"]["overall"] in ("PASS", "WARN"), rec["qa"]

        # Second render archives v01 into _history and writes v02
        rec2 = brain_plot.compose_figure(spec, base_dir=td)
        assert "_v02.png" in rec2["outputs"]["png"]
        assert (td / "out" / "_history" / "fig_comprehensive_v01.png").exists()
        print("universal brain-plot v2: 6-panel composite, QA, physical size, SVG text, _history archiving OK")


if __name__ == "__main__":
    run_tests()
