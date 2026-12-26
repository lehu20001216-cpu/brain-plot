"""
Per-cluster peak maps and condition ERPs (waves)
================================================

One block per significant cluster from ERP CORE N170 (Face minus Car): the
difference scalp map at the cluster peak beside the condition waveforms.
"""

import mne
import numpy as np

import brainplot as bp

table = bp.datasets.n170()
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])

info = face[0].info
adjacency, _ = mne.channels.find_ch_adjacency(info, ch_type="eeg")
gap = bp.difference(table, condition=("Face", "Car"))
waves = gap.evoked.map(mne.Evoked.get_data)
diff = np.array(waves.tolist()).swapaxes(1, 2)
result = mne.stats.spatio_temporal_cluster_1samp_test(
    diff,
    adjacency=adjacency,
    n_permutations=200,
    seed=0,
    out_type="mask",
    verbose=False,
)

bp.stats.topomap_waveform(
    result,
    conditions={"Face": face, "Car": car},
)
