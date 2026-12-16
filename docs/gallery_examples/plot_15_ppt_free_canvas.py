"""
Free-aspect PPT presentation mode (light & dark transparent slides)
===================================================================

Demonstrates ``bp.ppt`` Strategy B dynamic scaling, tick decluttering,
circular topomap locking, and transparent slide export on real PhysioNet
EEGBCI motor-imagery recordings for both **light** and **dark** slide decks.

.. note::
   When exporting directly for PowerPoint, call
   ``ppt.save_ppt_figure(fig, "slide.png", transparent=True)`` so the figure
   carries a transparent alpha channel over your deck's slide master. In this
   Sphinx gallery preview, the dark-slide example paints an explicit
   ``#0F172A`` fill behind the axes so light ink remains legible on white
   HTML/PDF manual pages.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

import brainplot as bp
from brainplot import _qa as brain_qa
from brainplot import ppt

_REPO_ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path(bp.__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from examples.real_eeg_data import load_real_eeg_fixture  # noqa: E402

d = load_real_eeg_fixture()
times_ms = d["erp_times"] * 1000.0
cz = d["ch_names"].index("Cz")
ga_left = np.mean([ev.data for ev in d["ev_left"]], axis=0)
ga_right = np.mean([ev.data for ev in d["ev_right"]], axis=0)
left_cz = ga_left[cz] * 1e6
right_cz = ga_right[cz] * 1e6
topo_vec = (ga_left - ga_right)[:, np.argmin(np.abs(d["erp_times"] - 0.30))] * 1e6


def _render_ppt_slide(*, dark_slide: bool, label: str):
    with bp.theme("brain-paper", palette="okabe_ito"):
        with ppt.ppt_context(size="16:9", nrows=1, ncols=2, transparent=False, dark_slide=dark_slide) as layout:
            fig, (ax_erp, ax_topo) = plt.subplots(
                1,
                2,
                figsize=(layout.width_in * 0.72, layout.height_in * 0.62),
                dpi=150,
                gridspec_kw={"width_ratios": [1.7, 1.0]},
            )
            if dark_slide:
                fig.patch.set_facecolor("#0F172A")
                for ax in (ax_erp, ax_topo):
                    ax.set_facecolor("#0F172A")
            else:
                fig.patch.set_facecolor("#FFFFFF")

            ax_erp.plot(times_ms, left_cz, label="Left-hand MI", lw=layout.linewidth)
            ax_erp.plot(times_ms, right_cz, label="Right-hand MI", lw=layout.linewidth)
            ax_erp.axvline(0.0, ls=":", lw=0.8, color="#94A3B8")
            ax_erp.set_title(f"Motor Imagery ERP at Cz ({label})", fontsize=layout.title_pt, loc="left")
            ax_erp.set_xlabel("Time (ms)", fontsize=layout.label_pt)
            ax_erp.set_ylabel("Amplitude (µV)", fontsize=layout.label_pt)
            ax_erp.legend(frameon=False, fontsize=layout.legend_pt, loc="upper right")
            ppt.declutter_axes(ax_erp, layout)

            bp.topo.plot(topo_vec, info=d["info"], unit="µV", ax=ax_topo)
            ppt.lock_topomap_aspect(ax_topo)
            ax_topo.set_title("Left − Right (300 ms)", fontsize=layout.title_pt)
            if ax_topo.images:
                cbar = fig.colorbar(ax_topo.images[0], ax=ax_topo, shrink=0.72, fraction=0.055, pad=0.04)
                cbar.set_label("µV", fontsize=layout.tick_pt)
                cbar.ax.tick_params(labelsize=layout.tick_pt)
                if dark_slide:
                    cbar.ax.yaxis.label.set_color("#F8FAFC")
                    cbar.ax.tick_params(colors="#F8FAFC", labelcolor="#F8FAFC")
                    cbar.outline.set_edgecolor("#94A3B8")

            fig.subplots_adjust(left=0.09, right=0.94, top=0.86, bottom=0.18, wspace=0.26)
            ppt.apply_ppt_figure(fig, layout)
            if dark_slide:
                fig.patch.set_facecolor("#0F172A")
                fig.patch.set_alpha(1.0)
            qa = brain_qa.evaluate_figure(fig, mode="ppt", free_aspect=True)
            assert qa["fail_count"] == 0, qa
            return fig


# %%
# Light slide canvas (free-aspect 16:9 proportions)
fig_light = _render_ppt_slide(dark_slide=False, label="Light Slide")
plt.show()

# %%
# Dark slide canvas (light ink & spines automatically applied)
fig_dark = _render_ppt_slide(dark_slide=True, label="Dark Slide")
plt.show()
