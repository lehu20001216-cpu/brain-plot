"""Integration checks for the v5.0 single-track in-process brainplot API."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np

import brainplot as bp

ROOT = Path(__file__).resolve().parents[1]


class BrainplotAPITest(unittest.TestCase):
    def _make_evoked(self) -> mne.EvokedArray:
        ch_names = ["Fp1", "Fp2", "Fz", "Cz", "Pz", "Oz"]
        info = mne.create_info(ch_names=ch_names, sfreq=100.0, ch_types="eeg")
        montage_name = "colin27_1020" if "colin27_1020" in mne.channels.get_builtin_montages() else "standard_1020"
        info.set_montage(montage_name, on_missing="ignore")
        times = np.linspace(-0.2, 0.6, 81)
        data = np.vstack(
            [(1.5 + 0.3 * i) * np.exp(-(((times - 0.32) / 0.06) ** 2)) * 1e-6 for i in range(len(ch_names))]
        )
        return mne.EvokedArray(data, info, tmin=-0.2, verbose=False)

    def test_in_process_plotting_preserves_live_figure_and_rcparams(self):
        before_path = list(sys.path)
        prev_backend = matplotlib.get_backend()
        plt.switch_backend("svg")
        ev = self._make_evoked()
        fig, ax = plt.subplots()
        ax.plot([0, 1], [1, 2])
        try:
            with plt.rc_context({"font.size": 19, "lines.linewidth": 4.5}):
                disp_erp = bp.erp.plot(ev, picks=["Pz"])
                self.assertIsInstance(disp_erp, bp.Display)
                disp_erp.close()

                disp_joint = bp.erp.joint(ev, times=[0.10, 0.32])
                self.assertIsInstance(disp_joint, bp.Display)
                disp_joint.close()

                self.assertTrue(plt.fignum_exists(fig.number))
                self.assertIs(plt.gcf(), fig)
                self.assertEqual(plt.rcParams["font.size"], 19)
                self.assertEqual(plt.rcParams["lines.linewidth"], 4.5)
                self.assertEqual(matplotlib.get_backend().lower(), "svg")
                self.assertEqual(sys.path, before_path)
        finally:
            plt.close(fig)
            plt.switch_backend(prev_backend)

    def test_mosaic_and_export_keep_existing_figures_even_on_agg(self):
        times = np.linspace(-0.2, 0.6, 81)
        arr = np.sin(2 * np.pi * 2.0 * times)
        prev_backend = matplotlib.get_backend()
        with tempfile.TemporaryDirectory(prefix="brainplot-mosaic-") as folder:
            out_png = Path(folder) / "mosaic.png"
            plt.switch_backend("agg")
            fig, ax = plt.subplots()
            ax.plot([0, 1], [1, 2])
            try:
                with bp.mosaic([["erp", "dist"]]) as m:
                    bp.erp.plot(arr, times=times, unit="uV", ax=m["erp"])
                    bp.behavior.plot({"Standard": [1.0, 2.0, 3.0], "Target": [2.0, 3.5, 4.0]}, kind="box", ax=m["dist"])
                    m.label_panels()
                    disp = m.to_display()
                saved = disp.save(out_png, dpi=150, validate_qa=True)
                self.assertTrue(saved.is_file())
                self.assertEqual(saved.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
                disp.close()
                self.assertTrue(plt.fignum_exists(fig.number))
                self.assertIs(plt.gcf(), fig)
            finally:
                plt.close(fig)
                plt.switch_backend(prev_backend)

    def test_check_env_and_inspect_csv(self):
        bp.check_env()
        with tempfile.TemporaryDirectory(prefix="brainplot-inspect-") as folder:
            csv_path = Path(folder) / "erp_wide.csv"
            csv_path.write_text(
                "time_ms,Fz,Cz,Pz\n-100,0.1,0.2,0.3\n0,0.5,0.6,0.7\n100,1.2,1.5,1.8\n", encoding="utf-8"
            )
            rep = bp.inspect(csv_path)
            self.assertEqual(rep["artifact_type"], "waveforms")
            bundle = bp.load(csv_path)
            self.assertEqual(bundle.ch_names, ["Fz", "Cz", "Pz"])


if __name__ == "__main__":
    unittest.main()
