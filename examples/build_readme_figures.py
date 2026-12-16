"""Generate README showcase figures in docs/images/ using the layered API and real PhysioNet EEGBCI data."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import brainplot as bp
from examples.real_eeg_data import load_real_eeg_fixture

OUT_DIR = REPO_ROOT / "docs" / "images"


def build_example_erp(d: dict) -> Path:
    """Real PhysioNet EEGBCI Motor Imagery ERP waveforms + scalp topographies."""
    conditions = {
        "Rest": d["ev_rest"],
        "Left Imagery": d["ev_left"],
        "Right Imagery": d["ev_right"],
    }
    with bp.house_context("brain-paper"):
        fig = plt.figure(figsize=(7.6, 3.6), dpi=300, layout="constrained")
        gs = fig.add_gridspec(2, 3, width_ratios=[2.2, 1.0, 1.0], height_ratios=[1.0, 1.0])

        ax_wave = fig.add_subplot(gs[:, 0])
        bp.erp.plot(
            conditions,
            kind="waveform",
            picks=["Pz", "CPz", "Cz"],
            band="se",
            windows=[(0.10, 0.18, "N1"), (0.30, 0.45, "P3")],
            roi_label="Cz, CPz, Pz",
            ax=ax_wave,
        )
        ax_wave.set_title("A. Cue-evoked ERP (PhysioNet EEGBCI, N=4)", loc="left", pad=16)

        topo_specs = [
            (gs[0, 1], d["grand_left"], 0.14, "B. Left Imagery · 140 ms"),
            (gs[0, 2], d["grand_right"], 0.14, "C. Right Imagery · 140 ms"),
            (gs[1, 1], d["grand_left"], 0.36, "D. Left Imagery · 360 ms"),
            (gs[1, 2], d["grand_right"], 0.36, "E. Right Imagery · 360 ms"),
        ]
        for cell, ev, t_s, title in topo_specs:
            ax = fig.add_subplot(cell)
            bp.topo.plot(ev, time=t_s, average=0.04, ax=ax)
            ax.set_title(title, fontsize=7.0, pad=3)

        out = OUT_DIR / "example-erp.png"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out


def _draw_ribbon(ax, times_ms: np.ndarray, labels: np.ndarray, colors: list[str]) -> None:
    ax.set_xlim(times_ms[0], times_ms[-1])
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    start = 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            x0 = times_ms[start]
            x1 = times_ms[i - 1] if i == len(labels) else times_ms[i]
            st = int(labels[start])
            ax.axvspan(x0, x1, color=colors[st], alpha=0.92, lw=0)
            if x1 - x0 >= 75:
                ax.text(
                    0.5 * (x0 + x1),
                    0.5,
                    f"S{st + 1}",
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    fontweight="bold",
                    color="white",
                )
            start = i
    ax.set_xlabel("Time (ms)", fontsize=7.5)


def build_example_microstate(d: dict) -> Path:
    """Real PhysioNet EEGBCI resting Eyes-Closed k=4 microstate templates + GFP + segmentation."""
    info = d["info"]
    templates = d["ms_templates"]
    sphere = bp.topo.common_sphere(info)
    vmax = bp.topo.shared_vmax(templates, info, sphere)
    colors = bp.microstate.STATE_COLOURS[:4]
    ev_ec = d["ev_ms_ec"]
    labels_raw = bp.microstate.segment(ev_ec.data, templates, d["sfreq"], min_ms=25.0, sensitive=False)
    order = list(dict.fromkeys(int(x) for x in labels_raw))
    for i in range(4):
        if i not in order:
            order.append(i)
    templates = templates[order]
    labels_ec = bp.microstate.segment(ev_ec.data, templates, d["sfreq"], min_ms=25.0, sensitive=False)
    times_ms = d["ms_times"] * 1000.0

    with bp.house_context("brain-paper"):
        fig = plt.figure(figsize=(7.6, 3.6), dpi=300, layout="constrained")
        gs = fig.add_gridspec(3, 5, width_ratios=[1, 1, 0.15, 2.2, 2.2], height_ratios=[1.0, 1.0, 0.35])

        for idx in range(4):
            r, c = divmod(idx, 2)
            ax_t = fig.add_subplot(gs[r, c])
            occ = 100.0 * float(np.mean(labels_ec == idx))
            bp.topo.template(
                ax_t,
                templates[idx],
                info,
                sphere,
                vmax,
                colors[idx],
                label=f"S{idx + 1}",
                sub=f"EC {occ:.0f}%",
            )

        ax_gfp = fig.add_subplot(gs[0:2, 3:])
        bp.microstate.plot(
            d["ev_ms_ec"],
            kind="gfp",
            labels=labels_ec,
            ax=ax_gfp,
        )
        ax_gfp.set_title("Resting-state GFP & Microstate Segmentation (EEGBCI S001)", loc="left")

        ax_rib = fig.add_subplot(gs[2, 3:])
        _draw_ribbon(ax_rib, times_ms, labels_ec, colors)
        ax_rib.set_ylabel("EC", fontsize=7.0, rotation=0, labelpad=14, va="center")

        out = OUT_DIR / "example-microstate.png"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out


def build_example_microstate_butterfly(d: dict) -> Path:
    """Real PhysioNet EEGBCI Eyes Closed vs Eyes Open butterfly + GFP + k=4 templates + ribbons."""
    info = d["info"]
    templates = d["ms_templates"]
    sphere = bp.topo.common_sphere(info)
    vmax = bp.topo.shared_vmax(templates, info, sphere)
    colors = bp.microstate.STATE_COLOURS[:4]
    times_ms = d["ms_times"] * 1000.0

    labels_ec = bp.microstate.segment(d["ev_ms_ec"].data, templates, d["sfreq"], min_ms=25.0, sensitive=False)
    labels_eo = bp.microstate.segment(d["ev_ms_eo"].data, templates, d["sfreq"], min_ms=25.0, sensitive=False)

    with bp.house_context("brain-paper"):
        fig = plt.figure(figsize=(8.6, 4.4), dpi=300, layout="constrained")
        gs = fig.add_gridspec(3, 4, height_ratios=[1.1, 1.5, 0.38])

        for idx in range(4):
            ax_t = fig.add_subplot(gs[0, idx])
            occ_ec = 100.0 * float(np.mean(labels_ec == idx))
            occ_eo = 100.0 * float(np.mean(labels_eo == idx))
            bp.topo.template(
                ax_t,
                templates[idx],
                info,
                sphere,
                vmax,
                colors[idx],
                label=f"S{idx + 1}",
                sub=f"EC {occ_ec:.0f}% · EO {occ_eo:.0f}%",
            )

        ax_bf_ec = fig.add_subplot(gs[1, 0:2])
        bp.microstate.plot(d["ev_ms_ec"], kind="butterfly", show_gfp=True, ax=ax_bf_ec)
        ax_bf_ec.set_title("Eyes Closed (64 ch + GFP)", loc="left")

        ax_bf_eo = fig.add_subplot(gs[1, 2:4])
        bp.microstate.plot(d["ev_ms_eo"], kind="butterfly", show_gfp=True, ax=ax_bf_eo)
        ax_bf_eo.set_title("Eyes Open (64 ch + GFP)", loc="left")

        ax_rib_ec = fig.add_subplot(gs[2, 0:2])
        _draw_ribbon(ax_rib_ec, times_ms, labels_ec, colors)
        ax_rib_eo = fig.add_subplot(gs[2, 2:4])
        _draw_ribbon(ax_rib_eo, times_ms, labels_eo, colors)

        out = OUT_DIR / "example-microstate-butterfly.png"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out


def build_example_tfr_decoding(d: dict) -> Path:
    """Real PhysioNet EEGBCI Alpha PSD + Motor Imagery ERD/ERS TFR + Temporal Generalization."""
    occ_idx = [d["ch_names"].index(c) for c in ("O1", "Oz", "O2", "POz") if c in d["ch_names"]]
    psd_ec = d["psd_ec"][:, occ_idx, :].mean(axis=(0, 1))
    psd_eo = d["psd_eo"][:, occ_idx, :].mean(axis=(0, 1))
    tfr_c3_right = d["tfr_right_db"][:, 0, :, :].mean(axis=0)  # C3 contralateral to Right Imagery
    gen_mean = d["decoding_gen"].mean(axis=0)

    with bp.house_context("brain-paper"):
        fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.7), dpi=300, layout="constrained")

        bp.tfr.plot(
            d["psd_freqs"],
            np.vstack([psd_ec, psd_eo]),
            kind="psd",
            labels=["Eyes Closed", "Eyes Open"],
            bands=[
                ("δ", 1.0, 4.0),
                ("θ", 4.0, 8.0),
                ("α", 8.0, 13.0),
                ("β", 13.0, 30.0),
                ("γ", 30.0, 40.0),
            ],
            ax=axes[0],
        )
        y0, y1 = axes[0].get_ylim()
        axes[0].set_ylim(y0, y1 + 3.0)
        axes[0].legend(loc="lower left", frameon=False, fontsize=7.0)
        axes[0].set_title("A. Resting Alpha PSD (O1/Oz/O2)", loc="left")

        cax_tfr = axes[1].inset_axes([1.02, 0.18, 0.035, 0.64])
        bp.tfr.plot(
            tfr_c3_right,
            kind="power",
            times=d["tfr_times"],
            freqs=d["tfr_freqs"],
            unit="dB",
            ax=axes[1],
            cax=cax_tfr,
        )
        axes[1].set_title("B. Motor Imagery ERD (C3)", loc="left")

        cax_dec = axes[2].inset_axes([1.02, 0.18, 0.035, 0.64])
        bp.decoding.plot(
            d["decoding_times"],
            gen_mean,
            kind="generalization",
            chance=0.5,
            metric="Accuracy",
            ax=axes[2],
            cax=cax_dec,
        )
        axes[2].set_title("C. Temporal Generalization", loc="left")

        out = OUT_DIR / "example-tfr-decoding.png"
        fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d = load_real_eeg_fixture()
    for fn in (
        build_example_erp,
        build_example_microstate,
        build_example_microstate_butterfly,
        build_example_tfr_decoding,
    ):
        p = fn(d)
        print(f"Wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
