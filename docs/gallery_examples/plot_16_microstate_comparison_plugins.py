"""
Microstate multi-approach comparison plugins (Slides 14 & 15)
=============================================================

Demonstrates the built-in ``bp.plugins`` composite renderers on real
PhysioNet EEGBCI 64-channel human EEG data:

* ``microstate_approach_gfp`` (**Slide 14**): 2 × 4 comparison of template
  topographies, spatial correlations, back-fitted state-colored GFP curves,
  and GEV.
* ``microstate_approach_share`` (**Slide 15**): 2 × 4 comparison of template
  topographies, multi-subject sequence ribbons, and stacked state-share
  trajectories.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt

import brainplot as bp
from brainplot import plugins

_REPO_ROOT = Path(__file__).resolve().parents[2] if "__file__" in globals() else Path(bp.__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# %%
# Slide 14: Templates and back-fitted GFP across approaches
data_slide14 = plugins.build_demo_approach_data_from_eegbci(kind="gfp", n_approaches=4)
fig_slide14 = plugins.render_plugin(
    "microstate_approach_gfp",
    data_slide14,
    fig=plt.figure(dpi=150),
    ppt={"size": "16:9", "transparent": False},
    validate_qa=True,
)
plt.show()

# %%
# Slide 15: Templates, multi-subject sequence ribbons, and stacked state share
data_slide15 = plugins.build_demo_approach_data_from_eegbci(kind="share", n_approaches=4)
fig_slide15 = plugins.render_plugin(
    "microstate_approach_share",
    data_slide15,
    fig=plt.figure(dpi=150),
    ppt={"size": "16:9", "transparent": False},
    validate_qa=True,
)
plt.show()
