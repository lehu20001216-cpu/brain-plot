# Combined figures

Prefer a named combined figure when it matches the request. For custom rows use `help(bp.compose)`.
For panels spanning rows or individually sized cells see `help(bp.mosaic.compose_mosaic)`.
Use `bp.mosaic` for a layout where you supply the axes contents.

```python
import brainplot as bp

data = bp.datasets.n170_average()
two = {"Face": data["Face"], "Car": data["Car"]}
disp = bp.compose([
    bp.erp.waveform.panel(two, picks="PO8"),
    bp.topo.topomap.panel(two, windows=(0.11, 0.15)),
])
```

Check that the intended comparisons read across the right panels, that shared keys mean the same thing
and that a common scale leaves each effect visible. Report a weak contrast before changing its scale.
