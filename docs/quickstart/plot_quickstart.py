"""
Quickstart
==========

Click a function in the code for its page.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()  # an mne.Evoked per condition
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
roi = ["PO7", "PO8", "P7", "P8"]

bp.erp.waveform(two, picks=roi)

# %%
# Times are in seconds. A window is ``(start, end)`` or ``(start, end, name)``.
# The N170 window (110–150 ms) follows Kappenman et al. (2021), Table 2.

bp.erp.waveform(two, picks=roi, windows=[(0.11, 0.15, "N170")])

# %%
# ``.save("n170.png", dpi=600)`` after any figure writes it at its printed size, as PNG, PDF or SVG.
#
# Scalp maps
# ----------

bp.topo.topomap(two, windows=(0.11, 0.15))

# %%

bp.erp.butterfly_topomap(evokeds["Face"], times=[0.10, 0.15, 0.25])

# %%
# Several figures in one
# ----------------------
#
# Every figure has a ``.panel(...)`` with the same arguments. Give one list per row.

bp.compose(
    [
        bp.erp.waveform.panel(two, picks=roi),
        bp.topo.topomap.panel(
            two, windows=(0.11, 0.15, "N170"), difference=True
        ),
    ]
)

# %%
# ``inset=`` puts the maps inside the frame of the waveform.

bp.compose([bp.erp.waveform.panel(two, picks=roi, inset=(0.11, 0.15, "N170"))])

# %%
# Groups of people
# ----------------
#
# :func:`brainplot.read_evokeds` reads the averages of everybody into a table with a row per person and condition. Say
# who is in which group in the code, in the path or with a file::
#
#     table = bp.read_evokeds("evoked/", groups={"HC": range(1, 23), "AD": ["sub-23"]})
#     table = bp.read_evokeds("data/{group}/{subject}-ave.fif")
#     table = bp.read_evokeds("evoked/", groups="participants.tsv")
#
# ``hue=`` names the column that gives the colours, ``split=`` the one that gives a panel each. Any other column chooses
# rows.

table = bp.datasets.n170()
bp.erp.waveform(
    table, picks=roi, hue="condition", split="sex", condition=["Face", "Car"]
)

# %%
# ``ci=0.95`` is the interval over people; ``within="condition"`` takes the differences between people out of it.

bp.erp.waveform(table, picks=roi, hue="sex", condition="Face", ci=0.95)

# %%
# Whether the groups differ in the effect:

gap = bp.difference(table, condition=("Face", "Car"))
bp.erp.waveform(gap, picks=roi, hue="sex", ci=0.95)

# %%
# From MNE statistics to a figure
# -------------------------------
#
# Paired cluster permutation test across 39 subjects (Face minus Car, mean over ``roi``):
# 1000 permutations, two-sided cluster-forming threshold at ``p = 0.05`` (``t`` with ``df = 38``).
# Pass MNE's four-tuple straight to ``mask=``.

import numpy as np
from mne.stats import permutation_cluster_1samp_test
from scipy.stats import t as student_t

face = np.stack(
    [
        ev.get_data(picks=roi).mean(axis=0)
        for ev in table.query("condition == 'Face'")["evoked"]
    ]
)
car = np.stack(
    [
        ev.get_data(picks=roi).mean(axis=0)
        for ev in table.query("condition == 'Car'")["evoked"]
    ]
)
diff = (face - car) * 1e6
threshold = float(student_t.ppf(1 - 0.05 / 2, df=len(diff) - 1))
clusters = permutation_cluster_1samp_test(
    diff,
    n_permutations=1000,
    threshold=threshold,
    seed=0,
    out_type="mask",
    verbose=False,
)
bp.erp.waveform(two, picks=roi, mask=clusters, alpha=0.05)

# %%
# Editing ``fig`` and ``ax``
# --------------------------
#
# Every call returns a ``Display`` holding ``.fig`` and ``.ax``. Modify them with Matplotlib
# and save at the figure's physical size in millimetres.

disp = bp.erp.waveform(two, picks=roi, size_mm=(90, 58))
disp.ax.axvline(0.17, color="#64748B", lw=0.8, ls=":")
disp.ax.set_ylabel("Amplitude (µV)")
disp.save("n170_edited.png", dpi=300)
disp

# %%
# Colours
# -------

bp.set_style(theme="lagoon")
bp.compose(
    [
        bp.erp.waveform.panel(two, picks=roi),
        bp.topo.topomap.panel(two, windows=(0.11, 0.15)),
    ]
)

# %%
# Files of other software
# -----------------------
#
# :func:`brainplot.load` reads Cartool, FieldTrip, EEGLAB, BESA, MNE and tables. What it returns goes into the figures
# as it is::
#
#     two = {"Face": bp.load("s01_face.set"), "Car": bp.load("s01_car.set")}
#     bp.erp.waveform(two, picks="Pz")
