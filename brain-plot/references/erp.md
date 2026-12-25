# ERP and scalp maps (`bp.erp`, `bp.topo`)

Read after `SKILL.md`. Arguments and defaults: `help(bp.erp.waveform)`.

| Figure | Call |
|---|---|
| Waveforms, one electrode or the mean of several | `bp.erp.waveform` |
| Waveforms beside the maps of every condition | `bp.erp.waveform_topomap` |
| Waveforms, maps and mean amplitudes with a dot per person | `bp.erp.waveform_topomap_bar(..., windows={"N170": (0.11, 0.15)})` |
| Contralateral against ipsilateral (N2pc, CDA, LRP) | `bp.erp.waveform(bp.contra_ipsi(left, right, picks=("PO7", "PO8")))` |
| All channels of one condition with maps at the peaks | `bp.erp.butterfly_topomap` |
| Difference wave with an interval | `bp.erp.difference` |
| Single trials | `bp.erp.erpimage`, `bp.erp.erpimage_waveform` |
| Scalp maps only, one or a table | `bp.topo.topomap` |
| Where the electrodes are, regions in colour | `bp.topo.electrodes(info, rois={...})` |

```python
import brainplot as bp

table = bp.datasets.n170()          # own data: bp.read_evokeds("data/{group}/{subject}-ave.fif")
roi = ["PO7", "PO8", "P7", "P8"]
two = ["Face", "Car"]

bp.erp.waveform(table, picks=roi, condition=two)                                 # one panel, a curve per condition
bp.erp.waveform(table, picks=roi, condition=two, split="sex")                    # a panel per group
bp.erp.waveform_topomap(table, picks=roi, condition=two, windows=(0.11, 0.15))   # with the maps
effect = bp.difference(table, condition=("Face", "Car"))                         # within each person
bp.erp.waveform(effect, picks=roi, hue="sex", ci=0.95)                           # does the effect differ?
```

`bp.read_evokeds` gives a table with a row per person and condition. `hue=` names the column for the colours, `split=` the
one for the panels, any other column chooses rows. Averages that are ready go in as `{"Face": Evoked, "Car": Evoked}`.

## Ask

1. Which figure, and what the reader must see first. That comparison goes into one panel, as colours.
2. Electrodes, and the time window of each component. If the user has none, show `bp.erp.butterfly_topomap(evoked)`; the
   windows seen there are candidates and the user fixes them.
3. Groups, exclusions, order of conditions.

Do not ask about polarity, colours, fonts, an error band, the range of the time axis or marks of significance. The
defaults follow `docs/rules.md` (U1–U21); change them only when the user asks:

| Asked for | Argument |
|---|---|
| Confidence interval or standard error | `ci=0.95`, `ci="se"` |
| Shaded window, its name | `mask_window=(0.11, 0.15)`, `mask_title="N170"` |
| Significant times from a saved test | `mask=` |
| Negative up | `invert_y=True` |
| Maps inside the waveform | `bp.erp.waveform.panel(..., inset=(0.11, 0.15, "N170"))` in `bp.compose` |
| One panel per region | `picks={"Left": ["P7", "PO7"], "Right": ["P8", "PO8"]}` |
| Other names | `labels={"met": "Metaphor"}`: whole conditions or single levels |
| Another order | `order=["rep", "met", "lit"]` |
| Colour or dash by level | `colors={"met": "#12A594"}`, `linestyles={"high": "-", "low": "--"}` |
| Other colours | `bp.set_style(theme="lagoon")`, or `colors={"Face": "#12A594"}` |

## When it stops

The message names the person, the channel or the argument. Fix the data in MNE; tell the user when that changes the
figure. Never drop a person or a channel without the user's word.

- Two warnings do not stop the figure, and stand in the caption of a table of averages: a filter, baseline or reference
  that is not the same for everybody, and a drawn channel that is flat. Ask the user: a flat channel is the reference or
  a dead electrode; unlike processing has to be repeated upstream. They read what the file stores, and EEGLAB `.set`
  files store neither filter nor baseline, so look that up in the preprocessing.
- Not supported: lateralised components (N2pc, LRP) and current source density. Compute them upstream and pass the result.

## Look at the picture

1. Each condition has its curve and its map, and the colours of curve and key agree.
2. The window of the maps is the one the user named.
3. One map does not set the scale so that the others look white. If so, say it; do not change the scale silently.
4. No `n =` on the figure (U4). `disp.caption()` gives the caption with the number of people; add to it, do not invent.
