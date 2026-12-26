# ERP and scalp maps

| Intent | Function |
|---|---|
| Compare curves or a paired difference | `bp.erp.waveform`, `bp.erp.difference` |
| Curves with condition maps, optionally with amplitude summaries | `bp.erp.waveform_topomap`, `bp.erp.waveform_topomap_bar` |
| Explore timing across channels | `bp.erp.butterfly`, `bp.erp.butterfly_topomap`, `bp.erp.gfp` |
| Individual trials, optionally with the average | `bp.erp.erpimage`, `bp.erp.erpimage_waveform` |
| Scalp fields or electrode locations | `bp.topo.topomap`, `bp.topo.electrodes` |

For N2pc, CDA or LRP, verify the meaning of left and right, electrode pairs and identical participant order
before passing the output of `bp.contra_ipsi` to `bp.erp.waveform`. See `help(bp.contra_ipsi)`.
For a paired difference table see `help(bp.difference)`. For many electrodes distinguish separate files from one scalp arrangement (`by="electrode"`).

```python
import brainplot as bp

table = bp.datasets.n170()
disp = bp.erp.waveform_topomap(table, condition=["Face", "Car"])
```

Check the comparison direction, windows and groups against the request. For a named component, distinguish
a protocol window from an exploratory peak. Never label an automatic window as a confirmed component.
For missing EEGLAB baseline or filter information consult the preprocessing record, otherwise say “not recorded”.
