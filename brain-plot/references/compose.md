# Composed figures

Read after `SKILL.md` for a figure with several panels. Start with `bp.compose`; use `compose_mosaic` for a layout it cannot make (a panel over several rows, microstate templates, sizes set one by one).

## `bp.compose`

One list per row. `bp.<domain>.<figure>.panel(...)` takes the arguments of the figure, plus `title=` (beside the letter) and `size=(width, height)` in mm.

```python
wave, maps = bp.erp.waveform.panel, bp.topo.topomap.panel        # conditions = {"Faces": Evoked, "Cars": Evoked}

fig = bp.compose(
    [wave(conditions, picks="PO8"), maps(conditions, windows=(0.11, 0.15), difference=True)],
    [wave(conditions, picks="Cz"), maps(conditions, windows=(0.20, 0.30), difference=True)],
)
fig.save("figure.png")
```

What it decides, so do not write it: sizes (at most 180 mm), rows flush left and right, one voltage axis for waveforms of the same conditions, one scale and head size for all scalp maps, one bar per row of maps outside the right edge, the arrangement of the maps (a block as high as a lone waveform; side by side when every row of the figure is a component), the key (inside a lone waveform, below when panels share it), axis names once, and the shaded windows, with their names, of the maps beside or below a waveform. An argument given to a panel wins.

`bp.microstate.templates.panel(centers, info)` is a row of template maps; panels with `labels=` need no other key.
`bp.microstate.templates({3: k3, 4: k4, 5: k5}, info)` compares numbers of states, a row each; `templates_butterfly_ribbon(data, {name: centers}, reference=)` gives every condition (such as 1, 2, 4, 8 trials) its own templates; `layout="stacked"` puts the maps above the GFP, `correlation=True` writes r below them.

`topomap.panel` takes `{name: Evoked}` with `windows=(start, end)` or `(start, end, "N170")` in seconds, a list of windows for a table (a row per condition, a column per window), or `{name: array}` with `info=`. `difference=True` adds first minus second; `mask=` marks electrodes on the last map.

## `compose_mosaic`

Give each panel its size in mm; the figure measures the panels, aligns them, and draws one legend and one colour bar for everything that shares them.

```python
from functools import partial
import brainplot as bp
from brainplot.mosaic import compose_mosaic, panel_spec, shared_topo_scale, topo_maps_panel_spec

vlim, cmap = shared_topo_scale(maps_n4 + maps_lpc, info)          # one scale for both groups of maps
fig = compose_mosaic(
    [["pz", "fz", "."], ["legend", "legend", "."], ["n4", "lpc", "cbar"]],
    {
        "pz": panel_spec(partial(bp.erp.plot, conditions, picks=["Pz"], roi_label=False), (62, 40), title="Pz"),
        "fz": panel_spec(partial(bp.erp.plot, conditions, picks=["Fz"], roi_label=False), (62, 40), title="Fz"),
        "n4": topo_maps_panel_spec(maps_n4, info, labels=names, vlim=vlim, cmap=cmap, group_header="350–500 ms"),
        "lpc": topo_maps_panel_spec(maps_lpc, info, labels=names, vlim=vlim, cmap=cmap, group_header="600–800 ms"),
    },
)
fig.save("figure.png")
```

`conditions` is `{name: Evoked}`; `info` is an `mne.Info` with a montage; `maps_n4` holds one array per condition, in µV, one value per channel in the order of `info`. `roi_label=False` keeps the channel name out of the plot when the title already gives it.

`fig.qa()` runs the quality check (`overall`, `fail_count`, `checks`); `fig.save()` runs it too and refuses to write a figure that fails.

## Layout

One list per row. Repeat a name to let a panel span cells, `"."` leaves a cell empty. Reserved names:

- `"legend"`: the legend. Panels with the same conditions share one. Panels with different conditions need one slot each, in the order of the panels, e.g. a row `["legend:a", "legend:b"]` below the row `["a", "b"]`. Without a slot no legend is drawn, and saving stops at two or more curves.
- `"cbar"`: the colour bar of the maps or images in its rows. `"cbar:t"` picks the scale by its `quantity` or unit.

The figure must fit 180 mm; past that it shrinks to 80 % at most and then asks for more rows.

## Panels

| Content | Panel |
|---|---|
| Any plot with one axes | `panel_spec(partial(bp.<domain>.plot, data, ...), (width, height), title=...)` |
| Several scalp maps on one scale | `topo_maps_panel_spec(maps, info, labels=..., masks=..., nrow=1, diameter_mm=...)` |
| Microstate templates | `templates_panel_spec(partial(bp.microstate.plot, centers, kind="templates", info=info), n_templates=4)` |
| Two plots glued together, e.g. GFP over its ribbon | `stack_panel_spec(top, bottom)` |

- `diameter_mm` is the head outline: 14–18 for a row of many maps, 20–26 for two or three.
- To change ticks or limits, pass a function of one Axes instead of `partial(...)`. Inside it, call the plot function with `ax=ax, compose=True`.
- `topo_maps_panel_spec` without `vlim` finds a scale for its own maps. `unit="t"`, `"dB"` or `"a.u."` for values that are not voltages. `masks` mark significant electrodes.
- Two scales with one unit (a condition and a difference): give one a `quantity="Δ µV"`, name its bar `"cbar:Δ µV"`, and set the heading with `cbar_titles={"cbar:Δ µV": "Δ µV"}`.
- Panels with the same axis limits: `outer_labels="xy"` (or `"x"`, `"y"`) keeps the labels only on the lowest and leftmost panels. Set the limits yourself; the figure does not check that they agree.
- Series drawn by `bp.stats.plot(kind="timecourse")` name themselves inside the panel; `legend=False` leaves that to a neighbour.

Ready-made: `bp.erp.waveform_topomap`, `bp.topo.topomap(components=...)`, `bp.topo.topomap(times=...)`, `bp.microstate.templates_butterfly_ribbon`, `bp.microstate.templates_gfp` (clustering methods side by side), `bp.microstate.tanova_gfp_topomap`, `bp.tfr.waveform_tfr`, `bp.stats.raster_topomap`, `bp.source.envelope_waveform`.
