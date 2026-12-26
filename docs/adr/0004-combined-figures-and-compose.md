# 0004 哪些组合图由 bp.compose 拼，哪些不是

日期：2026-12-23。

## 决定
组合图默认写成一次 `bp.compose([...], [...])` 调用。下面这些不是，原因写在旁边；新的组合图要先过 `bp.compose`，
过不去再往这张表里加一行。

由 `bp.compose` 拼：`waveform_topomap`（地形图在下方或旁边）、`waveform_tfr`、`raster_topomap`、`envelope_waveform`、
`tanova_gfp_topomap`、`topomap_erpimage_psd_variance`、`topomap(components=...)`。

用同一个排版引擎（`_page.compose_mosaic`），但不经过 `bp.compose`：

| 图 | 原因 |
|---|---|
| `erpimage_waveform` | 试次图和下方的平均波形共用一条时间轴，是一个面板，不是两个；拆开会多出一套刻度和两个字母 |
| `templates_butterfly_ribbon`、`templates_gfp` | GFP 和下面的色带是一个面板、一个字母；各行的图例和模板跨行共用 |
| `waveform_topomap(map_placement="inset")` | 地形图画在波形的空白处，位置由曲线决定 |
| `butterfly_topomap`、`tfr_topomap` | 每个头有一根线连到曲线上的时间点，线要等排版定了才能画；各条件一块，不标字母 |

自己排版：

| 图 | 原因 |
|---|---|
| `waveform(by="electrode")`、`tfr(by="electrode")` | 面板的位置是电极在头上的位置 |
| `topomap(times=...)`、`topomap(by="band")`、`ica.topomap` | 单图：一排同类的头，也要能放进 `subfig=` |
| `source.cortex` 的多视角 | 三维渲染的图片，尺寸由相机决定 |
| `raster_topomap`（多对比 `columns`）、`topomap_waveform`（`waves`） | 多半球等行高堆叠光栅图配行末短色标，或逐簇「头图+短色标+波形」分栏块，需精确物理毫米排布与跨行共用标尺 |

## 后果
- `erpimage_waveform` 和 ICA 四联图不再接受 `subfig=`、`cax=`，会报错并说明画哪几张单图。
- `butterfly_topomap`、`tfr_topomap`（2026-12-25 起）也不再接受 `ax=`、`subfig=`、`cax=`。
- `topomap(components=..., differences=...)` 的差异行和条件行用同一个色标，颜色深浅可以直接比。
