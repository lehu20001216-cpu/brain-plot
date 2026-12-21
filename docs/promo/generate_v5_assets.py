"""Generate the 7 real-data, QA-verified figures for the brain-plot v5.0 launch promo film.

All outputs are written to ``docs/promo/_build/assets/photos/`` using paths resolved relative
to this file (no hardcoded ``/tmp/`` paths). Every figure is saved with ``validate_qa=True``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mne
import nibabel as nib
import numpy as np
from nilearn.datasets import load_sample_motor_activation_image

PROMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROMO_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

MM = 1.0 / 25.4
OUT_DIR = PROMO_DIR / "_build" / "assets" / "photos"


def _fit_real_ica(d: dict) -> mne.preprocessing.ICA:
    """Fit an 8-component Infomax ICA on concatenated real PhysioNet EEGBCI waveforms."""
    chunks = [d["ev_ms_ec"].data, d["ev_ms_eo"].data]
    for key in ("ev_rest", "ev_left", "ev_right"):
        chunks.extend(ev.data for ev in d[key])
    concat = np.hstack(chunks)
    raw = mne.io.RawArray(concat, d["info"].copy(), verbose=False)
    ica = mne.preprocessing.ICA(n_components=8, method="infomax", random_state=42, max_iter=300, verbose=False)
    ica.fit(raw, verbose=False)
    ica.exclude = [0]
    return ica


def generate_all(out_dir: Path = OUT_DIR) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    d = load_real_eeg_fixture()
    conditions = {
        "Rest": d["ev_rest"],
        "Left Imagery": d["ev_left"],
        "Right Imagery": d["ev_right"],
    }
    written: list[Path] = []

    # P01: 180 mm paper print ERP
    p01 = out_dir / "p01_paper_print.png"
    with bp.house_context("brain-paper"):
        fig, ax = plt.subplots(figsize=(180 * MM, 102 * MM), layout="constrained")
        disp = bp.erp.plot(
            conditions,
            kind="waveform",
            picks=["Pz", "CPz", "Cz"],
            band="se",
            windows=[(0.10, 0.18, "N1"), (0.30, 0.45, "P3")],
            roi_label="Cz, CPz, Pz",
            ax=ax,
        )
        try:
            ax.set_title("PhysioNet EEGBCI · 180 mm Paper Print (brain-paper)", loc="left", pad=24)
            disp.save(p01, dpi=300, validate_qa=True)
        finally:
            disp.close()
    written.append(p01)

    # P02: 16:9 dark PPT presentation ERP (exact same data & parameters)
    p02 = out_dir / "p02_ppt_dark_16x9.png"
    with bp.ppt_context(dark=True):
        fig, ax = plt.subplots(figsize=(8.8, 4.95), layout="constrained")
        disp = bp.erp.plot(
            conditions,
            kind="waveform",
            picks=["Pz", "CPz", "Cz"],
            band="se",
            windows=[(0.10, 0.18, "N1"), (0.30, 0.45, "P3")],
            roi_label="Cz, CPz, Pz",
            ax=ax,
        )
        try:
            ax.set_title("PhysioNet EEGBCI · 16:9 Dark Slide (bp.ppt_context)", loc="left", pad=28)
            disp.save(p02, dpi=240, validate_qa=True)
        finally:
            disp.close()
    written.append(p02)

    # P03: 64-channel ERP joint butterfly + peak topomaps
    p03 = out_dir / "p03_erp_joint.png"
    with bp.house_context("brain-paper"):
        disp = bp.erp.joint(
            d["grand_left"],
            times=[0.14, 0.36, 0.56],
            title="bp.erp.joint() · 64-ch Butterfly + Peak Topomaps",
        )
        try:
            disp.save(p03, dpi=300, validate_qa=True)
        finally:
            disp.close()
    written.append(p03)

    # P04: 8-component Infomax ICA on real concatenated EEGBCI data
    p04 = out_dir / "p04_ica_components.png"
    ica = _fit_real_ica(d)
    with bp.house_context("brain-paper"):
        disp = bp.ica.components(
            ica,
            picks=list(range(8)),
            ncols=4,
            title="bp.ica.components() · 8-IC Infomax Diagnostics (IC000 excluded)",
        )
        try:
            disp.save(p04, dpi=300, validate_qa=True)
        finally:
            disp.close()
    written.append(p04)

    # P05: Nilearn motor activation ortho 3-view
    motor_img = nib.load(load_sample_motor_activation_image())
    p05 = out_dir / "p05_source_ortho.png"
    with bp.house_context("brain-paper"):
        disp = bp.source.plot(
            motor_img,
            kind="ortho",
            cut_coords=(36, -24, 54),
            threshold=3.0,
            title="bp.source.plot(kind='ortho') · Motor Activation",
        )
        try:
            disp.save(p05, dpi=300, validate_qa=True)
        finally:
            disp.close()
    written.append(p05)

    # P06: Nilearn motor activation glass brain
    p06 = out_dir / "p06_source_glass.png"
    with bp.house_context("brain-paper"):
        disp = bp.source.plot(
            motor_img,
            kind="glass_brain",
            display_mode="lyrz",
            threshold=3.0,
            title="bp.source.plot(kind='glass_brain') · Whole-Brain Projection",
        )
        try:
            disp.save(p06, dpi=300, validate_qa=True)
        finally:
            disp.close()
    written.append(p06)

    # P07: Publication-ready 4-panel Figure 1 via bp.mosaic
    p07 = out_dir / "p07_mosaic_figure1.png"
    tfr_c3_right = d["tfr_right_db"][:, 0, :, :].mean(axis=0)
    with bp.house_context("brain-paper"):
        with bp.mosaic(
            [["erp", "tfr"], ["topo", "conn"]],
            figsize=(180 * MM, 134 * MM),
            subfigure_keys={"tfr", "topo", "conn"},
            height_ratios=[1.05, 1.0],
            width_ratios=[1.15, 1.0],
        ) as m_fig1:
            bp.erp.plot(
                conditions,
                kind="waveform",
                picks=["Pz", "CPz", "Cz"],
                band="se",
                windows=[(0.10, 0.18, "N1"), (0.30, 0.45, "P3")],
                roi_label="Cz, CPz, Pz",
                ax=m_fig1["erp"],
            )
            m_fig1["erp"].set_title("Cue-evoked ERP (N=4)", loc="left", pad=22)

            bp.tfr.plot(
                tfr_c3_right,
                kind="power",
                times=d["tfr_times"],
                freqs=d["tfr_freqs"],
                unit="dB",
                title="C3 Motor Imagery ERD",
                subfig=m_fig1["tfr"],
            )

            bp.topo.plot(
                d["grand_left"],
                times=[0.14, 0.36, 0.56],
                average=0.04,
                subfig=m_fig1["topo"],
            )

            bp.stats.plot(
                d["conn_matrix"],
                kind="circle",
                labels=d["conn_roi_names"],
                title="Functional Connectome",
                subfig=m_fig1["conn"],
            )

            m_fig1.label_panels()
            m_fig1.save(p07, dpi=300, validate_qa=True)
    written.append(p07)

    for path in written:
        print(f"OK {path.name} ({path.stat().st_size / 1024:.1f} KB)")
    return written


if __name__ == "__main__":
    generate_all()
