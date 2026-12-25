# Microstates (`bp.microstate`)

Read after `SKILL.md`. Arguments and defaults: `help(bp.microstate.templates_butterfly_ribbon)`.

Templates come from the analysis (pycrostates, Cartool, EEGLAB) and are never fitted here.

| Figure | Call |
|---|---|
| Templates, channels with GFP, and the sequence, per condition | `bp.microstate.templates_butterfly_ribbon` |
| The same, maps above the GFP | the same with `layout="stacked"` |
| Clustering methods or subgroups side by side | `bp.microstate.templates_gfp` |
| Templates for several K, a row each | `bp.microstate.templates({3: k3, 4: k4}, info)` |
| TANOVA with GFP and maps | `bp.microstate.tanova_gfp_topomap` |
| One part alone | `bp.microstate.gfp`, `.ribbon`, `.share`, `.coverage`, `.transitions`, `.tanova` |

```python
import brainplot as bp

evokeds = bp.datasets.n170_average()
two = {"Face": evokeds["Face"], "Car": evokeds["Car"]}
centers = bp.datasets.n170_microstates()["face"]        # {K: array (K, channels)}, channels in the order of info

bp.microstate.templates_butterfly_ribbon(centers[4], two, windows=(0.0, 0.6))
bp.microstate.templates(centers, two["Face"].info)      # the same state has the same number and colour in every row
```

## Take from the analysis, do not assume

`polarity` (`"insensitive"` when the analysis ignored the sign, as pycrostates does), `min_ms` (shortest run) and
`windows` change the drawing. Read them in the configuration of the analysis; when they are nowhere, ask. Check that the
channels of the templates are those of the data, in the same order.

## Ask

Which K, which conditions and groups, which figure. Six conditions follow the design, not six rows (U16).

## Look at the picture

1. The numbers and colours of maps, GFP and ribbon agree.
2. Several figures of one study number the states alike: pass the same `reference=`.
3. No `r =`, no hatching, no `n =` (U4, U17).
