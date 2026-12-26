<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot-on-dark.svg">
  <img alt="brainplot" src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot.svg" width="320">
</picture>

**画 EEG 论文图：直接用你手上的 MNE 数据，一行代码一张图。**

[English](https://github.com/lehu20001216-cpu/brain-plot/blob/main/README.md) · [安装](#安装) · [全部图种](#全部图种) · [更新记录](https://github.com/lehu20001216-cpu/brain-plot/blob/main/CHANGELOG.md)

<table>
<tr>
<td width="50%" align="center"><b><a href="#分脑区的-erp">分脑区的 ERP</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/erp-regions.png" width="430" alt="四个条件在四个脑区的 ERP 波形，共用同一电压刻度"></td>
<td width="50%" align="center"><b><a href="#erp-和地形图">ERP 和地形图</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/erp-maps.png" width="430" alt="PO8 的 ERP 波形，右边是物体乘图像的地形图"></td>
</tr>
<tr>
<td width="50%" align="center"><b><a href="#行为">行为</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/behavior.png" width="380" alt="四个条件反应时的 raincloud 图"></td>
<td width="50%" align="center"><b><a href="#时频">时频</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/time-frequency.png" width="360" alt="时频功率图和两个时频点的地形图"></td>
</tr>
<tr>
<td width="50%" align="center"><b><a href="#微状态">微状态</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/microstates.png" width="430" alt="四个微状态模板，下方是两个条件的蝴蝶图和分段"></td>
<td width="50%" align="center"><b><a href="#cluster-permutation-检验">全部电极和时间点</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/cluster-columns.png" width="430" alt="两个对比的电极乘时间图，下方是六个时间窗的地形图"></td>
</tr>
<tr>
<td width="50%" align="center"><b><a href="#cluster-permutation-检验">显著的 cluster</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/cluster-waves.png" width="430" alt="四个显著 cluster，各有一张地形图和波形"></td>
<td width="50%" align="center"><b><a href="#拼成一整张图">拼成一整张图</a></b><br><br><img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/whole-page.png" width="330" alt="反应时、ERP、地形图、时频和解码拼成的一张图"></td>
</tr>
</table>

示例数据随包自带，装好之后就能画出本页的每一张图。
点图的标题，可以跳到它的代码。

## 安装

```bash
python -m pip install brainplot
```

需要 Python 3.10 或更新版本。你自己的文件直接用 `bp.load` 读取（单人返回 MNE 原生对象，文件夹返回表；分段数据表再接 `bp.average`）：

```py
evokeds = bp.load("sub-01.erp")  # or bp.load("sub-01-ave.fif"), or bp.load("sub-01.set").average(by_event_type=True)
bp.erp.waveform(evokeds, picks="Pz").save("p3.png")
```

## 分脑区的 ERP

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

两因素设计会按两因素来画：颜色区分第一个因素，实线和虚线区分第二个因素。

## ERP 和地形图

```python
bp.erp.waveform_topomap(data, picks="PO8", windows=(0.11, 0.15)).save("erp-maps.png")
```

```python
import numpy as np

two = {"Face": n170["Face"], "Car": n170["Car"]}
bp.erp.waveform_topomap(two, picks="PO8", times=np.arange(0, 0.401, 0.01), average=0.01, gif="erp-maps.gif")
```

<img src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/images/erp-maps.gif" width="430" alt="时间线沿波形移动，人脸和汽车的地形图随之变化">

## 行为

```python
times = bp.datasets.n170_response_times()  # a table: subject, condition, response_time

figure = bp.behavior.raincloud(times, x="condition", y="response_time", xlabel="", ylabel="Response time (ms)")
figure.save("behavior.png")
```

## 时频

```python
trials, _ = bp.datasets.n170_trials()  # mne.Epochs of one person
freqs = np.arange(4, 21)
power = trials.compute_tfr("morlet", freqs=freqs, n_cycles=freqs / 2, average=True)

figure = bp.tfr.tfr_topomap(power, baseline=(-0.2, 0), mode="logratio", timefreqs=[(0.13, 6), (0.3, 13)])
figure.save("time-frequency.png")
```

## Cluster permutation 检验

检验由 MNE 计算，brainplot 负责画结果。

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

每个显著的 cluster 一块：峰值处的差异地形图，以及其中六个电极的波形。

```python
bp.stats.topomap_waveform(face_car, conditions={"Face": face, "Car": car}).save("cluster-waves.png")
```

多个对比并排，画出每个电极在每个时间点的结果：

```python
contrasts = {"Face − Car": face_car, "Face − Scrambled": face_scrambled}
windows = [(0.1, 0.15), (0.15, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5), (0.5, 0.6)]

figure = bp.stats.raster_topomap(contrasts, times=face[0].times, info=info, windows=windows)
figure.save("cluster-columns.png")
```

## 微状态

```python
templates = bp.datasets.n170_microstates()["face"][4]

figure = bp.microstate.templates_butterfly_ribbon(templates, two, windows=(0, 0.6))
figure.save("microstates.png")
```

## 拼成一整张图

每个函数都有 `.panel`。`bp.compose` 每行接收一个列表，自动安排尺寸、字母、共用刻度和图例。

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

## 全部图种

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

能读 MNE 的对象和文件、EEGLAB、FieldTrip、BESA、Cartool、BIDS 文件夹和表格：
[每种文件读取什么](https://github.com/lehu20001216-cpu/brain-plot/blob/main/docs/UNIVERSAL_INGESTION_GUIDE.md)。

## 配合 AI agent 使用

`brain-plot/` 是一个 skill：用自己的话说要什么图，agent 会写好调用、画出来，再检查成品。
skill 只教 agent 怎么画，真正画图的是 Python 包，所以两样都要装：

```bash
python -m pip install brainplot
npx skills add lehu20001216-cpu/brain-plot -g
```

第二行需要 [Node.js](https://nodejs.org) 22.20 或更新的版本，运行时会问你用哪些 agent：Claude Code、Codex、Cursor、
Gemini CLI、GitHub Copilot 等都可以选。

没有 Node.js 就自己建链接。Codex、Cursor、Gemini CLI 和 GitHub Copilot 都从 `~/.agents/skills` 读取：

```bash
git clone https://github.com/lehu20001216-cpu/brain-plot
mkdir -p ~/.agents/skills
ln -s "$PWD/brain-plot/brain-plot" ~/.agents/skills/brain-plot      # macOS, Linux
```

```bat
mkdir "%USERPROFILE%\.agents\skills"
mklink /J "%USERPROFILE%\.agents\skills\brain-plot" "%CD%\brain-plot\brain-plot"
```

Claude Code 把 `.agents` 换成 `.claude`。

## 之前装过的话

版本号现在从 0.1.0 开始，pip 会以为旧的那份更新。请用下面的命令重装一次：

```bash
python -m pip install --force-reinstall --no-deps brainplot
```

## 数据和许可

所有图都用 [ERP CORE](https://doi.org/10.1016/j.neuroimage.2020.117465) 的数据（Kappenman et al., 2021, *NeuroImage*，
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。用到这些数据时请引用原文。
brainplot 采用 [MIT 许可](https://github.com/lehu20001216-cpu/brain-plot/blob/main/LICENSE)。
图画得不对？带上代码和图[提一个 issue](https://github.com/lehu20001216-cpu/brain-plot/issues)。
