<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot-on-dark.svg">
  <img alt="brainplot" src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot.svg" width="320">
</picture>

**Figures for EEG papers, one line each, from the MNE objects you already have.**

[中文说明](https://github.com/lehu20001216-cpu/brain-plot/blob/main/README.zh-CN.md) · [Install](#install) · [All figures](#all-figures) · [Changes](https://github.com/lehu20001216-cpu/brain-plot/blob/main/CHANGELOG.md)

<table>
<tr>
<td width="50%" align="center"><b><a href="#erp-by-region">ERP by region</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/erp-regions.png" width="430" alt="ERP waveforms of four conditions at four regions, on one voltage scale"></td>
<td width="50%" align="center"><b><a href="#erp-and-scalp-maps">ERP and scalp maps</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/erp-maps.png" width="430" alt="ERP waveforms at PO8 beside a table of scalp maps, object by image"></td>
</tr>
<tr>
<td width="50%" align="center"><b><a href="#behaviour">Behaviour</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/behavior.png" width="380" alt="Response times of four conditions as rainclouds"></td>
<td width="50%" align="center"><b><a href="#time-and-frequency">Time and frequency</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/time-frequency.png" width="360" alt="Time-frequency power with scalp maps at two points"></td>
</tr>
<tr>
<td width="50%" align="center"><b><a href="#microstates">Microstates</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/microstates.png" width="430" alt="Four microstate templates above butterfly plots of two conditions with their segments"></td>
<td width="50%" align="center"><b><a href="#cluster-permutation-tests">Every electrode and time</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/cluster-columns.png" width="430" alt="Two contrasts as electrode by time images above scalp maps of six windows"></td>
</tr>
<tr>
<td width="50%" align="center"><b><a href="#cluster-permutation-tests">Significant clusters</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/cluster-waves.png" width="430" alt="Four significant clusters, each with a scalp map and waveforms"></td>
<td width="50%" align="center"><b><a href="#a-whole-figure">A whole figure</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/whole-page.png" width="330" alt="Response times, ERP, scalp maps, time-frequency power and decoding in one figure"></td>
</tr>
</table>

The data come with the package, so every figure on this page can be drawn right after the installation.
The title of a figure leads to its code.

## Install

```bash
python -m pip install brainplot
```

Python 3.10 or newer. Your own recordings go straight through `bp.load` (returns MNE objects, or a table for a folder; use `bp.average` for epoched tables):

```py
evokeds = bp.load("sub-01.erp")  # or bp.load("sub-01-ave.fif"), or bp.load("sub-01.set").average(by_event_type=True)
bp.erp.waveform(evokeds, picks="Pz").save("p3.png")
```

## ERP by region

```python
import brainplot as bp

n170 = bp.datasets.n170_average()  # mne.Evoked, one per condition
data = {
    "Face/Intact": n170["Face"],
    "Car/Intact": n170["Car"],
    "Face/Scrambled": n170["Scrambled face"],
    "Car/Scrambled": n170["Scrambled car"],
}
regions = {
    "Frontal": ["F3", "Fz", "F4"],
    "Central": ["C3", "Cz", "C4"],
    "Left occipito-temporal": ["P7", "PO7"],
    "Right occipito-temporal": ["P8", "PO8"],
}

bp.erp.waveform(data, picks=regions).save("erp-regions.png")
```

A design with two factors is drawn as one: colour for the first, solid and dashed lines for the second.

## ERP and scalp maps

```python
bp.erp.waveform_topomap(data, picks="PO8", windows=(0.11, 0.15)).save("erp-maps.png")
```

```python
import numpy as np

two = {"Face": n170["Face"], "Car": n170["Car"]}
bp.erp.waveform_topomap(two, picks="PO8", times=np.arange(0, 0.401, 0.01), average=0.01, gif="erp-maps.gif")
```

<img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/erp-maps.gif" width="430" alt="The scalp maps of faces and cars change while a line moves along the waveforms">

## Behaviour

```python
times = bp.datasets.n170_response_times()  # a table: subject, condition, response_time

figure = bp.behavior.raincloud(times, x="condition", y="response_time", xlabel="", ylabel="Response time (ms)")
figure.save("behavior.png")
```

## Time and frequency

```python
trials, _ = bp.datasets.n170_trials()  # mne.Epochs of one person
freqs = np.arange(4, 21)
power = trials.compute_tfr("morlet", freqs=freqs, n_cycles=freqs / 2, average=True)

figure = bp.tfr.tfr_topomap(power, baseline=(-0.2, 0), mode="logratio", timefreqs=[(0.13, 6), (0.3, 13)])
figure.save("time-frequency.png")
```

## Cluster permutation tests

MNE computes the test, brainplot draws its result.

```python
import mne

table = bp.datasets.n170()  # a row per person and condition
face = list(table.evoked[table.condition == "Face"])
car = list(table.evoked[table.condition == "Car"])
scrambled = list(table.evoked[table.condition == "Scrambled face"])

x_face = np.array([evoked.data.T for evoked in face])  # people x times x channels
x_car = np.array([evoked.data.T for evoked in car])
x_scrambled = np.array([evoked.data.T for evoked in scrambled])

info, adjacency = face[0].info, mne.channels.find_ch_adjacency(face[0].info, "eeg")[0]
options = dict(adjacency=adjacency, n_permutations=1000, seed=0, out_type="mask")
face_car = mne.stats.spatio_temporal_cluster_1samp_test(x_face - x_car, **options)
face_scrambled = mne.stats.spatio_temporal_cluster_1samp_test(x_face - x_scrambled, **options)
```

One block per significant cluster: the difference at its peak, and the waveforms of six of its electrodes.

```python
bp.stats.topomap_waveform(face_car, conditions={"Face": face, "Car": car}).save("cluster-waves.png")
```

Several contrasts side by side, every electrode at every time:

```python
contrasts = {"Face − Car": face_car, "Face − Scrambled": face_scrambled}
windows = [(0.1, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]

figure = bp.stats.raster_topomap(contrasts, times=face[0].times, info=info, windows=windows)
figure.save("cluster-columns.png")
```

## Microstates

```python
templates = bp.datasets.n170_microstates()["face"][4]

figure = bp.microstate.templates_butterfly_ribbon(templates, two, windows=(0, 0.6))
figure.save("microstates.png")
```

## A whole figure

Each function has a `.panel`. `bp.compose` takes a list per row and works out sizes, letters, shared scales and keys.

```python
roi = ["PO7", "PO8", "P7", "P8"]
components = {"P1": (0.08, 0.11), "N170": (0.11, 0.15), "P2": (0.2, 0.28)}
intact = times[times.condition.isin(["Face/Intact", "Car/Intact"])]
decoding = bp.datasets.n170_decoding()

figure = bp.compose(
    [
        bp.behavior.raincloud.panel(intact, x="condition", y="response_time", xlabel="", ylabel="Response time (ms)"),
        bp.erp.waveform.panel(two, picks=roi, mask_window=(0.11, 0.15), mask_title="N170"),
    ],
    [bp.topo.topomap.panel(two, windows=components, difference=True)],
    [
        bp.tfr.tfr.panel(power.copy().pick(roi), baseline=(-0.2, 0), mode="logratio", combine="mean"),
        bp.decoding.decoding.panel(decoding["times"], decoding["face_car"].mean(axis=0), mask=decoding["face_car_sig"]),
    ],
)
figure.save("whole-page.png")
```

## All figures

| | |
|---|---|
| `bp.erp` | `waveform` `waveform_topomap` `waveform_topomap_bar` `difference` `butterfly` `butterfly_topomap` `gfp` `erpimage` `erpimage_waveform` |
| `bp.topo` | `topomap` `electrodes` |
| `bp.behavior` | `raincloud` `bar` `box` `violin` `points` `paired` `interaction` `histogram` `ecdf` `quantiles` `qq` |
| `bp.tfr` | `tfr` `tfr_topomap` `waveform_tfr` `psd` |
| `bp.stats` | `topomap_waveform` `raster_topomap` `raster` `topomap` `timecourse` `scatter` `forest` `heatmap` `sweep` `null` `connectivity` `connectogram` `network` |
| `bp.microstate` | `templates` `templates_gfp` `templates_butterfly_ribbon` `ribbon` `gfp` `tanova` `tanova_gfp_topomap` `coverage` `share` `transitions` |
| `bp.decoding` | `decoding` `generalization` `confusion` |
| `bp.source` | `cortex` `glassbrain` `slice` `ortho` `traces` `envelope` `envelope_waveform` |
| `bp.ica` | `topomap` `topomap_erpimage_psd_variance` |
| `bp.eye` | `scanpath` `fixations` `position` `saccades` `pupil` `looks` `dwell` `regions` |

```py
figure.save("figure.pdf")   # also .svg, .png, .tif
figure.save("figure.csv")   # the numbers behind waveforms, maps and bars
help(bp.erp.waveform)       # every argument, with examples
```

It reads MNE objects and files, EEGLAB, FieldTrip, BESA, Cartool, BIDS folders and tables:
[what is read from which file](https://github.com/lehu20001216-cpu/brain-plot/blob/main/docs/UNIVERSAL_INGESTION_GUIDE.md).

## With an AI agent

`brain-plot/` is a skill: ask for a figure in your own words and the agent writes the call, draws it and looks at the
result. It tells the agent how; the figures come from the package, so install both:

```bash
python -m pip install brainplot
npx skills add lehu20001216-cpu/brain-plot -g
```

The second line needs [Node.js](https://nodejs.org) 22.20 or newer and asks which agents you use: Claude Code, Codex,
Cursor, Gemini CLI, GitHub Copilot and others.

Without Node.js, link the folder yourself. Codex, Cursor, Gemini CLI and GitHub Copilot read `~/.agents/skills`:

```bash
git clone https://github.com/lehu20001216-cpu/brain-plot
mkdir -p ~/.agents/skills
ln -s "$PWD/brain-plot/brain-plot" ~/.agents/skills/brain-plot      # macOS, Linux
```

```bat
mkdir "%USERPROFILE%\.agents\skills"
mklink /J "%USERPROFILE%\.agents\skills\brain-plot" "%CD%\brain-plot\brain-plot"
```

For Claude Code, write `.claude` in place of `.agents`.

## If you installed it earlier

Versions now start at 0.1.0, so pip takes an older copy for a newer one. Install once with:

```bash
python -m pip install --force-reinstall --no-deps brainplot
```

## Data and licence

All figures show [ERP CORE](https://doi.org/10.1016/j.neuroimage.2020.117465) (Kappenman et al., 2021, *NeuroImage*,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Please cite it if you use the data.
brainplot is under the [MIT licence](https://github.com/lehu20001216-cpu/brain-plot/blob/main/LICENSE).
Something looks wrong? [Open an issue](https://github.com/lehu20001216-cpu/brain-plot/issues) with the code and the figure.
