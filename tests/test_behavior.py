"""Comprehensive tests for psychology & EEG behavior_plot.py and Figure Contract v2.0."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainplot._spec import behavior as behavior_plot
from brainplot._readers import tabular as brain_adapters
from brainplot._spec import compose as brain_plot


def run_tests():
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        rng = np.random.default_rng(2026)

        # 1. Trial-level psychology behavioral CSV (24 subjects x 2 groups x 3 conditions x 10 trials)
        trial_rows = []
        for grp, g_rt in (("TD", 0.0), ("ASD", 55.0)):
            for s in range(12):
                pid = f"{grp}_S{s + 1:02d}"
                s_base = 520.0 + g_rt + rng.normal(0, 26.0)
                for cond, c_rt, p_acc in (("Literal", 0.0, 0.93), ("Metaphor", 45.0, 0.86), ("Novel", 88.0, 0.78)):
                    for tr in range(10):
                        rt = s_base + c_rt + rng.lognormal(3.1, 0.4)
                        acc = int(rng.random() < (p_acc - (0.06 if grp == "ASD" else 0.0)))
                        trial_rows.append(
                            {
                                "subject_id": pid,
                                "group": grp,
                                "condition": cond,
                                "trial": tr + 1,
                                "rt_ms": round(float(rt), 2),
                                "acc": acc,
                            }
                        )
        trial_csv = td / "psy_trials.csv"
        df_trials = pd.DataFrame(trial_rows)
        df_trials.to_csv(trial_csv, index=False)
        assert brain_adapters.inspect_path(trial_csv)["detected_kind"] == "behavior_trial_table"

        # 2. Numerical conservation & row-order invariance
        agg_df, prov = brain_adapters.aggregate_behavior_table(
            trial_csv,
            value_col="rt_ms",
            subject_col="subject_id",
            group_col="group",
            condition_col="condition",
            agg="mean",
            filter_query="acc == 1",
        )
        ref = df_trials.query("acc == 1").groupby(["subject_id", "group", "condition"], as_index=False)["rt_ms"].mean()
        merged = agg_df.merge(ref, on=["subject_id", "group", "condition"], suffixes=("_got", "_ref"))
        assert np.max(np.abs(merged["rt_ms_got"] - merged["rt_ms_ref"])) < 1e-9
        assert prov["n_trials_raw"] == len(df_trials)

        # 3. Boundary guards: missing subject_id on trial table, truncated non-zero bar baseline,
        #    and zero-variance / NaN p formatting
        no_subj_csv = td / "no_subj.csv"
        df_trials.drop(columns=["subject_id"]).to_csv(no_subj_csv, index=False)
        for fn, args in [
            (brain_adapters.aggregate_behavior_table, (no_subj_csv, "rt_ms", "subject_id", "group", "condition")),
            (behavior_plot._check_bar_baseline, (0.5, None)),
        ]:
            raised = False
            try:
                fn(*args)
            except ValueError:
                raised = True
            assert raised

        import matplotlib.pyplot as plt

        fig_c, ax_c = plt.subplots()
        behavior_plot.draw_corr_panel(ax_c, pd.DataFrame({"x": [1.0, 1.0, 1.0], "y": [2.0, 3.0, 4.0]}), "x", "y")
        txt_c = " ".join(t.get_text() for t in ax_c.texts)
        assert "p < 0.001" not in txt_c and "inestimable" in txt_c, txt_c
        plt.close(fig_c)

        # 3b. Within-subject Cousineau-Morey CI invariance under constant subject baseline shifts
        df_ws1 = pd.DataFrame(
            {
                "subject_id": ["S1", "S1", "S2", "S2", "S3", "S3"],
                "condition": ["A", "B", "A", "B", "A", "B"],
                "val": [10.0, 20.0, 500.0, 510.0, 1000.0, 1010.0],
            }
        )
        m_ws, e_ws, n_ws = behavior_plot._within_subject_summary(df_ws1, "subject_id", "condition", "val", ["A", "B"])
        assert n_ws == 3 and abs(e_ws[0]) < 1e-9 and abs(e_ws[1]) < 1e-9, (m_ws, e_ws)

        # 4. Subject-level brain-behavior table (RT, ACC, d', N400, P3, Theta) for corr & heatmap
        bb_rows = []
        for s in range(30):
            rt_m = 580.0 + rng.normal(0, 45.0)
            acc_m = np.clip(0.96 - 0.00035 * (rt_m - 500.0) + rng.normal(0, 0.03), 0.55, 1.0)
            n400 = -3.0 + 0.015 * (rt_m - 580.0) + rng.normal(0, 0.45)
            p3 = 4.2 - 0.012 * (rt_m - 580.0) + rng.normal(0, 0.55)
            theta = 1.6 + 0.35 * (-n400 / 3.0) + rng.normal(0, 0.35)
            bb_rows.append(
                {
                    "subject_id": f"S{s + 1:02d}",
                    "group": "TD" if s < 15 else "ASD",
                    "RT_ms": rt_m,
                    "Accuracy": acc_m,
                    "N400_uV": n400,
                    "P3_uV": p3,
                    "Theta_dB": theta,
                }
            )
        bb_csv = td / "brain_behavior.csv"
        pd.DataFrame(bb_rows).to_csv(bb_csv, index=False)
        dup_bb_csv = td / "dup_bb.csv"
        pd.DataFrame(bb_rows + [bb_rows[0]]).to_csv(dup_bb_csv, index=False)
        dup_raised = False
        try:
            brain_adapters.load_subject_wide_table(dup_bb_csv, ["RT_ms", "N400_uV"], "subject_id")
        except ValueError:
            dup_raised = True
        assert dup_raised

        # 5. Standalone QA across all 7 psychology/EEG behavioral types
        specs = [
            {
                "kind": "behavior_raincloud",
                "preset": "brain-paper",
                "width_mm": 88,
                "height_mm": 75,
                "data": str(trial_csv),
                "x": "condition",
                "x_order": ["Literal", "Metaphor", "Novel"],
                "y": "rt_ms",
                "filter_query": "acc == 1",
                "callout_format": "{val:.0f} ms",
                "title": "Raincloud RT",
                "ylabel": "RT (ms)",
                "out": str(td / "rain"),
            },
            {
                "kind": "behavior_box",
                "preset": "brain-paper",
                "width_mm": 88,
                "height_mm": 75,
                "data": str(trial_csv),
                "x": "condition",
                "y": "rt_ms",
                "group_col": "group",
                "filter_query": "acc == 1",
                "title": "Boxplot RT",
                "ylabel": "RT (ms)",
                "out": str(td / "box"),
            },
            {
                "kind": "behavior_bar",
                "preset": "nature",
                "width_mm": 89,
                "height_mm": 72,
                "data": str(trial_csv),
                "x": "condition",
                "y": "acc",
                "group_col": "group",
                "agg": "rate",
                "chance_level": 0.5,
                "title": "Accuracy Bar + Points",
                "ylabel": "Accuracy",
                "out": str(td / "bar"),
            },
            {
                "kind": "behavior_line",
                "preset": "brain-slide",
                "width_mm": 180,
                "height_mm": 100,
                "data": str(trial_csv),
                "x": "condition",
                "x_order": ["Literal", "Metaphor", "Novel"],
                "y": "rt_ms",
                "hue": "group",
                "filter_query": "acc == 1",
                "title": "Group x Condition Interaction",
                "ylabel": "RT (ms)",
                "out": str(td / "line"),
            },
            {
                "kind": "behavior_density",
                "preset": "brain-paper",
                "width_mm": 88,
                "height_mm": 72,
                "data": str(trial_csv),
                "x": "rt_ms",
                "group_col": "condition",
                "filter_query": "acc == 1",
                "xlim": [350, 850],
                "title": "RT Density",
                "xlabel": "RT (ms)",
                "out": str(td / "dens"),
            },
            {
                "kind": "behavior_corr",
                "preset": "nature",
                "width_mm": 89,
                "height_mm": 72,
                "data": str(bb_csv),
                "x": "RT_ms",
                "y": "N400_uV",
                "title": "RT vs N400",
                "xlabel": "RT (ms)",
                "ylabel": "N400 (µV)",
                "out": str(td / "corr"),
            },
            {
                "kind": "behavior_heatmap",
                "preset": "nature",
                "width_mm": 89,
                "height_mm": 80,
                "data": str(bb_csv),
                "row_cols": ["RT_ms", "Accuracy"],
                "col_cols": ["N400_uV", "P3_uV", "Theta_dB"],
                "title": "Brain-Behavior Correlation",
                "out": str(td / "hmap"),
            },
        ]
        for sp in specs:
            rec = behavior_plot.plot_behavior(sp)
            assert rec["qa"]["fail_count"] == 0, (sp["kind"], rec["qa"])

        # 6. 6-panel psychology + brain-behavior composite showcase
        comp_spec = {
            "spec_version": "2.0",
            "name": "psy_eeg_showcase",
            "preset": "brain-paper",
            "palette": "psy_eeg",
            "width_mm": 180,
            "height_mm": 185,
            "title": "Psychology & EEG Behavioral Suite (N = 24 / N = 30)",
            "claim": "Metaphor processing slows RT, lowers accuracy, and couples with N400/P3/theta markers.",
            "time_locked_to": "target onset",
            "out_dir": str(td / "comp"),
            "layout": {"rows": 3, "cols": 2},
            "datasets": {"tr": {"path": str(trial_csv)}, "bb": {"path": str(bb_csv)}},
            "panels": [
                {
                    "type": "behavior_raincloud",
                    "dataset": "tr",
                    "x": "condition",
                    "x_order": ["Literal", "Metaphor", "Novel"],
                    "y": "rt_ms",
                    "filter_query": "acc == 1",
                    "callout_format": "{val:.0f} ms",
                    "show_n": True,
                    "title": "RT Raincloud",
                    "ylabel": "RT (ms)",
                    "row": 0,
                    "col": 0,
                },
                {
                    "type": "behavior_box",
                    "dataset": "tr",
                    "x": "condition",
                    "x_order": ["Literal", "Metaphor", "Novel"],
                    "y": "rt_ms",
                    "group_col": "group",
                    "filter_query": "acc == 1",
                    "title": "Group x Condition Boxplot",
                    "ylabel": "RT (ms)",
                    "row": 0,
                    "col": 1,
                },
                {
                    "type": "behavior_bar",
                    "dataset": "tr",
                    "x": "condition",
                    "x_order": ["Literal", "Metaphor", "Novel"],
                    "y": "acc",
                    "group_col": "group",
                    "agg": "rate",
                    "chance_level": 0.5,
                    "title": "Accuracy Bar + Points",
                    "ylabel": "Accuracy",
                    "row": 1,
                    "col": 0,
                },
                {
                    "type": "behavior_line",
                    "dataset": "tr",
                    "x": "condition",
                    "x_order": ["Literal", "Metaphor", "Novel"],
                    "y": "rt_ms",
                    "hue": "group",
                    "filter_query": "acc == 1",
                    "title": "Interaction Line",
                    "ylabel": "RT (ms)",
                    "row": 1,
                    "col": 1,
                },
                {
                    "type": "behavior_corr",
                    "dataset": "bb",
                    "x": "RT_ms",
                    "y": "N400_uV",
                    "title": "RT - N400 Correlation",
                    "xlabel": "RT (ms)",
                    "ylabel": "N400 (µV)",
                    "row": 2,
                    "col": 0,
                },
                {
                    "type": "behavior_heatmap",
                    "dataset": "bb",
                    "row_cols": ["RT_ms", "Accuracy"],
                    "col_cols": ["N400_uV", "P3_uV", "Theta_dB"],
                    "title": "Brain-Behavior Heatmap",
                    "row": 2,
                    "col": 1,
                },
            ],
        }
        assert brain_plot.validate_contract(comp_spec, base_dir=td) == []
        comp_rec = brain_plot.compose_figure(comp_spec, base_dir=td)
        out_prev = Path(__file__).resolve().parent / "out" / "behavior_showcase" / "psy_eeg_showcase.png"
        out_prev.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(comp_rec["outputs"]["png"], out_prev)
        assert comp_rec["qa"]["fail_count"] == 0, comp_rec["qa"]
        print("psychology/EEG behavior_plot tests: all 7 archetypes, guards, and 6-panel composite OK")


if __name__ == "__main__":
    run_tests()
