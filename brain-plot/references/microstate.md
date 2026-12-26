# Microstates

Choose `bp.microstate.templates` for one or several K, `bp.microstate.templates_butterfly_ribbon` for
a sequence with channels, `bp.microstate.templates_gfp` to compare methods, or
`bp.microstate.tanova_gfp_topomap` for a saved TANOVA result. See `brainplot list-types` for single parts.

```python
import brainplot as bp

data = bp.datasets.n170_microstates()
disp = bp.microstate.templates(data["face"], data["info"])
```

Check template channel order, state correspondence and condition grouping against the analysis.
For replication recover the polarity convention, smoothing and interval from the protocol.
Identify any library defaults used in their absence. Never present back-fitting as a new clustering.
