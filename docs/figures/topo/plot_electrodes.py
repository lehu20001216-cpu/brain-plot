"""
Electrode positions and regions of interest
===========================================

Sensor locations from an MNE object or montage, with coloured regions of interest and optional composition beside a waveform.
"""

import brainplot as bp

evokeds = bp.datasets.n170_average()
faces = evokeds["Face"]
rois = {
    "Occipito-temporal": ["PO7", "PO8", "P7", "P8"],
    "Midline": ["Fz", "Cz", "Pz"],
}

bp.topo.electrodes(faces, rois=rois)

# %%
# Beside an ERP waveform
# ----------------------

bp.compose(
    [
        bp.topo.electrodes.panel(
            faces,
            rois={"N170 ROI": ["PO7", "PO8", "P7", "P8"]},
            title="Electrodes",
        ),
        bp.erp.waveform.panel(
            {"Face": evokeds["Face"], "Car": evokeds["Car"]},
            picks=["PO7", "PO8", "P7", "P8"],
            combine="mean",
            title="N170",
        ),
    ]
)
