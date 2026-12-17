"""Tests for erp_image_plot.py (trials, deciles, subjects, latency drift, guards, and composite)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import mne
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from brainplot._spec import compose as brain_plot
from brainplot._spec import erp_image as erp_image_plot


def run_tests():
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        rng = np.random.default_rng(2026)

        # 1. Synthetic MNE Epochs with known linear latency drift: P3 peak = 250 + 0.45 * RT (ms)
        sfreq = 200.0
        times_s = np.arange(-0.2, 1.0 + 1e-9, 1.0 / sfreq)
        times_ms = times_s * 1000.0
        ch_names = ["Fz", "Cz", "Pz"]
        info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")

        n_subj = 12
        n_per_subj = 16
        epochs_data = []
        meta_rows = []
        for s in range(n_subj):
            sid = f"S{s + 1:02d}"
            rts = rng.uniform(260.0, 620.0, size=n_per_subj)
            for tr, rt in enumerate(rts):
                peak_ms = 220.0 + 0.45 * rt
                # N1 at 120 ms (negative, stimulus-locked) + P3 at peak_ms (positive, RT-locked)
                n1 = -6.0 * np.exp(-((times_ms - 120.0) ** 2) / (2 * 22.0**2))
                p3 = 9.0 * np.exp(-((times_ms - peak_ms) ** 2) / (2 * 40.0**2))
                wave = (n1 + p3)[None, :] + rng.normal(0.0, 1.8, size=(len(ch_names), len(times_ms)))
                epochs_data.append(wave * 1e-6)  # uV -> V
                meta_rows.append({"subject_id": sid, "trial_id": tr + 1, "rt_ms": float(rt)})

        # Add 2 invalid RT rows (NaN and negative) to verify filtering & provenance
        epochs_data.append(np.zeros((len(ch_names), len(times_ms))))
        meta_rows.append({"subject_id": "S01", "trial_id": 99, "rt_ms": np.nan})
        epochs_data.append(np.zeros((len(ch_names), len(times_ms))))
        meta_rows.append({"subject_id": "S01", "trial_id": 100, "rt_ms": -50.0})

        ep = mne.EpochsArray(np.array(epochs_data), info, tmin=-0.2, verbose="error")
        ep.metadata = pd.DataFrame(meta_rows)
        epo_path = td / "sub_all-epo.fif"
        ep.save(epo_path, overwrite=True, verbose="error")

        # 2. Row-order invariance & valid-trial provenance
        raw1 = erp_image_plot.load_erp_image_data(epo_path, channels=["Cz"], rt_col="rt_ms")
        assert raw1["n_trials_raw"] == n_subj * n_per_subj + 2
        assert raw1["n_trials_used"] == n_subj * n_per_subj

        # Shuffled epochs produce identical sorted matrix & RT trajectory
        perm = rng.permutation(len(ep))
        ep_shuf = ep[perm]
        epo_shuf = td / "sub_shuf-epo.fif"
        ep_shuf.save(epo_shuf, overwrite=True, verbose="error")
        raw2 = erp_image_plot.load_erp_image_data(epo_shuf, channels=["Cz"], rt_col="rt_ms")

        p1 = erp_image_plot.prepare_erp_image(raw1, unit="trials", smooth_sigma=2.0)
        p2 = erp_image_plot.prepare_erp_image(raw2, unit="trials", smooth_sigma=2.0)
        assert np.allclose(p1["mat_disp"], p2["mat_disp"], atol=1e-9)
        assert np.allclose(p1["rt_disp"], p2["rt_disp"], atol=1e-9)

        # Verify positive latency drift: slow-half P3 peak is later than fast-half P3 peak
        t_pos = p1["times_ms"] > 200.0
        fast_peak_t = p1["times_ms"][t_pos][int(np.argmax(p1["mat_disp"][:20, t_pos].mean(0)))]
        slow_peak_t = p1["times_ms"][t_pos][int(np.argmax(p1["mat_disp"][-20:, t_pos].mean(0)))]
        assert slow_peak_t > fast_peak_t + 60.0, (fast_peak_t, slow_peak_t)

        # 3. Guards: unknown channel & missing rt_col must raise ValueError
        for kw in ({"channels": ["TYPO"]}, {"rt_col": "missing_rt"}):
            raised = False
            try:
                erp_image_plot.load_erp_image_data(epo_path, **kw)
            except ValueError:
                raised = True
            assert raised

        # 4. Standalone renders: trials (single subject), deciles (N=12), subjects (N=12), slide & paper
        for unit, preset, w_mm, h_mm, pol in [
            ("trials", "brain-paper", 88, 92, "positive_up"),
            ("deciles", "brain-slide", 180, 100, "positive_up"),
            ("subjects", "brain-paper", 88, 92, "negative_up"),
        ]:
            rec = erp_image_plot.plot_erp_image(
                {
                    "data": str(epo_path),
                    "channels": ["Cz"],
                    "unit": unit,
                    "preset": preset,
                    "width_mm": w_mm,
                    "height_mm": h_mm,
                    "polarity": pol,
                    "bottom_erp": True,
                    "erp_split": "extremes" if unit == "deciles" else "all",
                    "title": f"ERPimage ({unit})",
                    "out": str(td / f"ei_{unit}"),
                }
            )
            assert rec["qa"]["fail_count"] == 0, (unit, rec["qa"])

        # 5. Composite Figure Contract v2.0 (Panel A: single-subject trials, Panel B: group deciles D1..D10)
        comp_spec = {
            "spec_version": "2.0",
            "name": "fig_erpimage_showcase",
            "preset": "brain-paper",
            "width_mm": 180,
            "height_mm": 110,
            "title": "RT-Sorted ERPimage (Top Heatmap + Bottom ERP)",
            "claim": "Positive P3 component tracks RT latency across both single trials and group RT deciles.",
            "time_locked_to": "stimulus onset",
            "out_dir": str(td / "comp"),
            "layout": {"rows": 1, "cols": 2},
            "datasets": {"epo": {"path": str(epo_path)}},
            "panels": [
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Cz"],
                    "query": "subject_id == 'S01'",
                    "unit": "trials",
                    "smooth_sigma": 1.5,
                    "bottom_erp": True,
                    "erp_split": "all",
                    "polarity": "positive_up",
                    "title": "Single Subject (n=16 trials)",
                    "row": 0,
                    "col": 0,
                },
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Cz"],
                    "unit": "deciles",
                    "bottom_erp": True,
                    "erp_split": "extremes",
                    "polarity": "positive_up",
                    "title": "Group RT Deciles (N=12, D1–D10)",
                    "row": 0,
                    "col": 1,
                },
            ],
        }
        assert brain_plot.validate_contract(comp_spec, base_dir=td) == []
        comp_rec = brain_plot.compose_figure(comp_spec, base_dir=td)
        out_dir_prev = Path(__file__).resolve().parent / "out" / "behavior_showcase"
        out_dir_prev.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(comp_rec["outputs"]["png"], out_dir_prev / "fig_erpimage_showcase.png")
        assert comp_rec["qa"]["fail_count"] == 0, comp_rec["qa"]

        # 6. Additional PPT layouts (P3 pure heatmap, P4 child vs deciles 2x2, P5 Go vs FA shared cbar, P6 Stim vs Resp)
        # P3: Single-subject pure heatmap (no bottom ERP, endpoints y-ticks)
        p3_rec = erp_image_plot.plot_erp_image(
            {
                "data": str(epo_path),
                "channels": ["Cz"],
                "query": "subject_id == 'S01'",
                "unit": "trials",
                "smooth_sigma": 1.5,
                "bottom_erp": False,
                "y_ticks_mode": "endpoints",
                "preset": "brain-paper",
                "width_mm": 95,
                "height_mm": 72,
                "title": "P3 Layout: Single Subject Pure Heatmap (Cz)",
                "out": str(out_dir_prev / "fig_erpimage_p3_single_pure"),
            }
        )
        assert p3_rec["qa"]["fail_count"] == 0, p3_rec["qa"]

        # P4: Single Child vs Group Deciles (2 channels x 2 columns)
        p4_spec = {
            "spec_version": "2.0",
            "name": "fig_erpimage_p4_child_vs_deciles",
            "preset": "brain-paper",
            "width_mm": 180,
            "height_mm": 120,
            "title": "P4 Layout: Single Child vs Group RT Deciles (D1–D10)",
            "claim": "Group RT decile averaging reveals clean latency tracking across Cz and Pz.",
            "time_locked_to": "stimulus onset",
            "out_dir": str(td / "p4"),
            "layout": {"rows": 2, "cols": 2},
            "datasets": {"epo": {"path": str(epo_path)}},
            "panels": [
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Cz"],
                    "query": "subject_id == 'S01'",
                    "unit": "trials",
                    "smooth_sigma": 1.5,
                    "bottom_erp": False,
                    "y_ticks_mode": "endpoints",
                    "show_xlabel": False,
                    "ylabel": "Cz\nTrials",
                    "title": "Single Child (n=16)",
                    "row": 0,
                    "col": 0,
                },
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Cz"],
                    "unit": "deciles",
                    "bottom_erp": False,
                    "show_xlabel": False,
                    "show_ylabel": False,
                    "title": "Group Deciles (N=12)",
                    "row": 0,
                    "col": 1,
                },
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Pz"],
                    "query": "subject_id == 'S01'",
                    "unit": "trials",
                    "smooth_sigma": 1.5,
                    "bottom_erp": False,
                    "y_ticks_mode": "endpoints",
                    "ylabel": "Pz\nTrials",
                    "row": 1,
                    "col": 0,
                },
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Pz"],
                    "unit": "deciles",
                    "bottom_erp": False,
                    "show_ylabel": False,
                    "row": 1,
                    "col": 1,
                },
            ],
        }
        p4_rec = brain_plot.compose_figure(p4_spec, base_dir=td)
        shutil.copyfile(p4_rec["outputs"]["png"], out_dir_prev / "fig_erpimage_p4_child_vs_deciles.png")
        assert p4_rec["qa"]["fail_count"] == 0, p4_rec["qa"]

        # P5: Pooled trials Condition A vs Condition B (shared colorbar per ROI row)
        p5_spec = {
            "spec_version": "2.0",
            "name": "fig_erpimage_p5_cond_compare",
            "preset": "brain-paper",
            "width_mm": 180,
            "height_mm": 118,
            "title": "P5 Layout: Pooled-Trial Condition Comparison (Shared ROI Colorbar)",
            "claim": "Go Hits show stronger RT-locked P3 than Fast-RT subset under matched scale.",
            "time_locked_to": "stimulus onset",
            "out_dir": str(td / "p5"),
            "layout": {"rows": 2, "cols": 2},
            "datasets": {"epo": {"path": str(epo_path)}},
            "panels": [
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Cz"],
                    "unit": "trials",
                    "smooth_sigma": 6.0,
                    "max_display_rows": 80,
                    "bottom_erp": False,
                    "scale_group": "p5_cz",
                    "show_colorbar": False,
                    "show_xlabel": False,
                    "hide_yticks": True,
                    "ylabel": "Central (Cz)",
                    "title": "All Trials (n=192)",
                    "row": 0,
                    "col": 0,
                },
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Cz"],
                    "query": "rt_ms < 500",
                    "unit": "trials",
                    "smooth_sigma": 4.0,
                    "max_display_rows": 80,
                    "bottom_erp": False,
                    "scale_group": "p5_cz",
                    "show_colorbar": True,
                    "show_xlabel": False,
                    "show_ylabel": False,
                    "hide_yticks": True,
                    "title": "Fast Subset (RT < 500 ms)",
                    "row": 0,
                    "col": 1,
                },
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Pz"],
                    "unit": "trials",
                    "smooth_sigma": 6.0,
                    "max_display_rows": 80,
                    "bottom_erp": False,
                    "scale_group": "p5_pz",
                    "show_colorbar": False,
                    "hide_yticks": True,
                    "ylabel": "Parietal (Pz)",
                    "row": 1,
                    "col": 0,
                },
                {
                    "type": "erp_image",
                    "dataset": "epo",
                    "channels": ["Pz"],
                    "query": "rt_ms < 500",
                    "unit": "trials",
                    "smooth_sigma": 4.0,
                    "max_display_rows": 80,
                    "bottom_erp": False,
                    "scale_group": "p5_pz",
                    "show_colorbar": True,
                    "show_ylabel": False,
                    "hide_yticks": True,
                    "row": 1,
                    "col": 1,
                },
            ],
        }
        p5_rec = brain_plot.compose_figure(p5_spec, base_dir=td)
        shutil.copyfile(p5_rec["outputs"]["png"], out_dir_prev / "fig_erpimage_p5_cond_compare.png")
        assert p5_rec["qa"]["fail_count"] == 0, p5_rec["qa"]

        # P6: Stimulus-locked vs Response-locked (same trials, no RT curve on right, white-halo 0 ms line)
        resp_path = td / "resp_epo.fif"
        epo_resp = mne.read_epochs(epo_path, preload=True, verbose="error")
        # Shift signal back so peak aligns vertically near -60 ms in response-locked view
        data_rl = np.zeros_like(epo_resp.get_data())
        rng_rl = np.random.default_rng(7)
        for i in range(len(epo_resp)):
            for c_idx in range(data_rl.shape[1]):
                data_rl[i, c_idx] = 12e-6 * np.exp(-0.5 * ((epo_resp.times - (-0.06)) / 0.05) ** 2) + rng_rl.normal(
                    0.0, 1.8e-6, size=len(epo_resp.times)
                )
        epo_resp._data = data_rl
        epo_resp.save(resp_path, overwrite=True, verbose="error")

        p6_spec = {
            "spec_version": "2.0",
            "name": "fig_erpimage_p6_stim_vs_resp",
            "preset": "brain-paper",
            "width_mm": 180,
            "height_mm": 118,
            "title": "P6 Layout: Stimulus-Locked vs Response-Locked ERPimage",
            "claim": "Response-locked alignment collapses diagonal P3 drift to a vertical band around 0 ms.",
            "time_locked_to": "stimulus vs response",
            "out_dir": str(td / "p6"),
            "layout": {"rows": 2, "cols": 2},
            "datasets": {"stim": {"path": str(epo_path)}, "resp": {"path": str(resp_path)}},
            "panels": [
                {
                    "type": "erp_image",
                    "dataset": "stim",
                    "channels": ["Cz"],
                    "unit": "trials",
                    "xlim_ms": [0, 700],
                    "smooth_sigma": 6.0,
                    "max_display_rows": 80,
                    "bottom_erp": False,
                    "scale_group": "p6_cz",
                    "show_colorbar": False,
                    "show_xlabel": False,
                    "hide_yticks": True,
                    "ylabel": "Central (Cz)",
                    "title": "Stimulus-locked (0–700 ms)",
                    "row": 0,
                    "col": 0,
                },
                {
                    "type": "erp_image",
                    "dataset": "resp",
                    "channels": ["Cz"],
                    "unit": "trials",
                    "xlim_ms": [-300, 400],
                    "smooth_sigma": 6.0,
                    "max_display_rows": 80,
                    "bottom_erp": False,
                    "show_rt_curve": False,
                    "zero_line_halo": True,
                    "scale_group": "p6_cz",
                    "show_colorbar": True,
                    "show_xlabel": False,
                    "show_ylabel": False,
                    "hide_yticks": True,
                    "title": "Response-locked (−300–400 ms)",
                    "row": 0,
                    "col": 1,
                },
                {
                    "type": "erp_image",
                    "dataset": "stim",
                    "channels": ["Pz"],
                    "unit": "trials",
                    "xlim_ms": [0, 700],
                    "smooth_sigma": 6.0,
                    "max_display_rows": 80,
                    "bottom_erp": False,
                    "scale_group": "p6_pz",
                    "show_colorbar": False,
                    "hide_yticks": True,
                    "ylabel": "Parietal (Pz)",
                    "row": 1,
                    "col": 0,
                },
                {
                    "type": "erp_image",
                    "dataset": "resp",
                    "channels": ["Pz"],
                    "unit": "trials",
                    "xlim_ms": [-300, 400],
                    "smooth_sigma": 6.0,
                    "max_display_rows": 80,
                    "bottom_erp": False,
                    "show_rt_curve": False,
                    "zero_line_halo": True,
                    "scale_group": "p6_pz",
                    "show_colorbar": True,
                    "show_ylabel": False,
                    "hide_yticks": True,
                    "xlabel": "Time relative to response (ms)",
                    "row": 1,
                    "col": 1,
                },
            ],
        }
        p6_rec = brain_plot.compose_figure(p6_spec, base_dir=td)
        shutil.copyfile(p6_rec["outputs"]["png"], out_dir_prev / "fig_erpimage_p6_stim_vs_resp.png")
        assert p6_rec["qa"]["fail_count"] == 0, p6_rec["qa"]

        print("erp_image_plot tests: all 5 layouts (showcase + P3/P4/P5/P6) & guards OK")


if __name__ == "__main__":
    run_tests()
