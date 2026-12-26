# Figure rules

The only list of rules for the figures. Decisions and their reasons: [`docs/adr/`](adr/). Arguments and defaults: the
docstrings, `help(bp.erp.waveform)`.

When two sources disagree: the user's words (U1–U21), then the ADRs, then the code, then any other text. Where the code
does not do what a U rule says, the code is wrong. Other documents cite a rule by its number and do not repeat it.

## What the user requires (checked with the user, 2026-12-25)

| # | Requirement |
|---|---|
| U1 | One line of code gives a good figure. Everything but the data has a default; arguments only change it. |
| U2 | Single figures look good, combined ones better; a combined figure is made of the single ones. Drawing only, no statistics. |
| U3 | True and comparable data come first, then what papers usually do, tidiness last. The same kind of figure is drawn the same way. |
| U4 | Never `n =` on a figure. No middle dot in its text. |
| U5 | Key: one waveform holds it inside; several share one outside. Its last row is not short. It never squeezes a panel. |
| U6 | At least ten colour themes, among them `lagoon`. Red and blue only for the sign of a value, not for conditions. |
| U7 | No error band, component window, component name or significance mark unless asked for (`ci=`, `mask_window=`, `mask_title=`, `mask=`). |
| U8 | The time axis shows all of the epoch. |
| U9 | An ERP figure with maps shows the map of every condition. A difference map only when asked for. |
| U10 | Every row of maps ends in its own short colour bar, beside, above or below a waveform alike; what is compared has the same range. No pointed ends. |
| U11 | Heads of one figure have one size and even gaps, and no row lacks a map. The waveform leads: heads above or below it are no larger than beside it. Maps cover nothing. |
| U12 | Maps stand right of the waveform by default; below, above and left are possible with `bp.compose`. Several components: a row each. |
| U13 | Maps inside a waveform (`inset=`): wide frame, heads as large as fit, the bar beside them, no window shaded. |
| U14 | Maps are smooth by default, stepped on request. No electrodes; significant ones are solid black dots without rings (`topomap_waveform`: the dots are the electrodes of the waveform and nothing else). The head is centred on Cz. Names of conditions are black. |
| U15 | Axes left and below. The crossed axes were tried again on 2026-12-25 and left out. |
| U16 | Figures are neither wide nor long, their gaps neither wide nor tight. Six conditions follow the design, such as 2 × 3, not six rows. SVG stays editable. |
| U17 | Microstates: small maps close together, no `r =`, no hatching. Both layouts stay: in a row, and maps over GFP with the butterfly beside. Combined figures for methods, trial counts, TANOVA and K = 3–6. No ribbon per subject. |
| U18 | Clusters: `columns` (contrasts side by side, 8 maps each) and `waves` (one figure per contrast; per cluster one map with its bar and one ERP of six electrodes, the user's or the strongest). Midline is the names ending in z; odd numbers are left, even ones right. |
| U19 | Time–frequency: smooth, one figure per group. No grey block behind a spectrum. Sources: text not small, gaps between brains, a bar per column. |
| U20 | Behaviour: raincloud stays; small figures, wider than high, conditions close together. Trials by response time are sorted and show the response-time curve. |
| U21 | Letters and panel names of one row stand on one line; the electrode name and the condition names share the line below. |
| U22 | Panels side by side are equally high, their widths may differ; panels below each other are equally wide, their heights may differ. Maps get as high as the plot beside them by smaller heads and wider gaps; rows of heads are at least 5 mm apart where the page has room. Waveforms under three linked maps are about twice as wide as high. A table of maps ends level with the tick labels of the plot beside it; in the row directly above a key of the whole figure it ends level with the name of the axis. Plots are wider than high. |

Defaults, not binding: electrode names centred above the waveform; 3 × 3 electrodes for an overview; the scalp layout of waveforms fills its figure and opens single electrodes on a click.

## What the code enforces

A figure that breaks one of these stops, or fails `Display.qa()`.

| # | Rule | Where |
|---|---|---|
| C1 | A mean over people counts everybody once; `nave` is no weight. Channels, samples and bad channels must agree, else the person is named. | `_inputs.py`, `_people.py` |
| C2 | NaN and infinite values stop the figure and name the channels. MNE data that look like µV instead of V are refused; plain arrays need `unit=`. | `_inputs.py`, `_masks.py` |
| C3 | Times go in as seconds, rising; the axis shows ms unless `time_unit="s"`. | `_inputs.py`, `_render/_axes.py` |
| C4 | Scalp maps that are compared share one scale, symmetric around 0, wide enough for the interpolated field. One head sphere per figure. | `_slide_helpers.py` |
| C5 | A key inside a waveform takes the first free corner of upper right, upper left, lower right, lower left. The vertical axis may grow by 30 % to make room; after that the key goes outside. | `_render/_axes.py` |
| C6 | Voltage labels keep 9 pt between neighbours, and each side of 0 that the axis reaches by more than 15 % of its range has a tick. | `_house.py` |
| C7 | Microstates: a sample gets the template it correlates with best, after average reference; `polarity="insensitive"` ignores the sign; runs shorter than `min_ms` join the better neighbour. Templates are never fitted. | `_slide_helpers.py` |
| C8 | A composed figure is at most 180 mm wide. | `_compose.py`, `mosaic.py` |
| C9 | Nothing is clipped, no text lies on text or on a colour bar, heads are round, colours and curves are named, text has enough contrast, SVG text stays text. | `_qa.py` (`HARD_GATE_CHECKS`) |
| C10 | When a row in `bp.compose` is tight, maps wrap onto full rows (`TABLE_COLUMN_MM` = 18 mm per window column), heads shrink to `SMALLEST_HEAD_MM` = 12 mm (a low `size_mm=` presses rows of maps further), flexible plots narrow to `_NARROWEST` = 0.35 of natural width (non-flexible rows tighten panel gaps to 1.5 mm; `mosaic` scales boxes/gaps to `min_scale_factor` = 0.8, or `_SMALLEST` = 0.4 with `size_mm=`), and beyond that the figure stops with advice. Text never shrinks below 6 pt (5.5 pt where a figure's own part sets it). | `_assemble.py`, `_compose.py`, `_panels.py`, `_page.py` |

To change a rule: change the code and its test, then this table. A U rule changes only when the user says so.
