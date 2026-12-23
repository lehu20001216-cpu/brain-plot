"""
ICA component properties
========================

Scalp map, single-trial activity, spectrum and epoch variance for one component of a single ERP CORE participant.
"""

import brainplot as bp

ica = bp.datasets.n170_ica()
trials, _ = bp.datasets.n170_trials()

bp.ica.topomap_erpimage_psd_variance(ica, trials, picks=0, psd_fmax=20)

# %%
# A frontal component marked as excluded
# ----------------------------------------

ica_marked = ica.copy()
ica_marked.exclude = [4]
bp.ica.topomap_erpimage_psd_variance(ica_marked, trials, picks=4, psd_fmax=20)
