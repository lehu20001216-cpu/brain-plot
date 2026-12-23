# 0006 对齐 MNE 的参数名与安全边界

日期：2026-12-23。用户批准词汇表全部推荐。

## 背景

从 MNE-Python 直接上手 brainplot 时，同一概念在不同图里叫法不一（显著性掩码有 `mask` / `sig_mask` / `significance_mask`，误差带有 `band` / `sem` / `auto_sem` / `show_ci` / `ci`，时间窗有 `window` / `windows` / `highlight_window` / `window_ms`）。另外有四处会静默画错：多通道 `Evoked` 不写 `picks=` 时把全脑求平均、`erp.difference` 把伏特数组按 µV 标、`xlim` 写毫秒把波形压成竖线、`save()` 默认 `bbox_inches="tight"` 改掉 `size_mm` 物理尺寸。

## 决定

- **参数名一套词汇，贴近 MNE**：
  - 显著性掩码统一用 `mask`（加 `alpha=0.05`），直接收 MNE 簇检验 `(clusters, p_values)` 与四元组 `(t_obs, clusters, p_values, h0)`（`out_type="mask"` 与 `"indices"` 均支持）。
  - 误差带/置信区间统一用 `ci`（`False`/`None` 不画、`True` 或 `(0, 1)` 浮点数表置信水平、`"se"` 表标准误、或预计算半宽/上下界）；部件名 `band=False` / `band_alpha=` / `parts={"band": ...}` 保留不动。
  - 其余统一：`times`（`topomap` 同时收单个数和序列）、`windows`（一律用秒，单窗口不必套列表）、`ax`、`size_mm`、`vlim`、`ch_names`、`invert_y`（`Style` 主题 `polarity` 与微状态极性敏感 `polarity="sensitive"/"insensitive"` 保留）、`combine`（`combine="gfp"` 报错指向 `bp.erp.gfp`）。
  - 所有旧名只集中在 `brainplot/_aliases.py` 一张表里映射，发 `FutureWarning` 并画出完全相同的像素；新旧同传报 `TypeError`。
- **四个静默意外改为显式报错或按原尺寸导出**：
  - 多通道 MNE 数据调用 `waveform` 等不写 `picks=`（或写通道类型 `picks="eeg"`）时报错，报出通道数并给出四种改法，除非显式传 `by="electrode"` 或 `combine="mean"`。
  - `erp.difference` / `erp.gfp` 对未写 `unit=` 的伏特量级原始数组（`0 < max|x| < 1e-3`）报错并提示 `unit="V"`。
  - 秒轴 `xlim` 跨度超过数据 20 倍时报错并给出换算后的秒区间。
  - `Display.save()` 默认 `bbox_inches=None` 按 `size_mm` 精确导出，超画布文字或图例由 QA 拦下并给出修法；显式 `bbox_inches="tight"` 保留。
- **直接接 MNE 对象与清晰报错**：
  - `erp.difference` 直接收 `Evoked`、两条件字典和 `bp.difference()` 分组表；`stats.raster` / `raster_topomap` / `topomap` 直接收 `info=` 并在非方阵时自动转置 MNE 的 `(n_times, n_channels)`。
  - 报错永远写用户调用的函数名；MNE 常见关键字（`tmin`、`tmax`、`show`、`styles`、`vlines`、`axes`、`contours`、`show_names`、`figsize` 等）按图过滤后提示 brainplot 对应写法。

## 否掉的

- 把 `stats.network` 的 `edge_mask`、`topo.topomap` 的 `uncertainty`/`error`、`source.cortex` 的 `time`/`size`、微状态的 `polarity` 强并进来：它们语义不同，强合会制造歧义。
- `waveform(evoked)` 不写 `picks=` 时静默改画 GFP：会改变函数承诺的图形种类；报错并列出四个入口更诚实。
- 在每个渲染器里分散兼容旧名：容易漂移漏改；集中在 `_aliases.py` 一处管理。

## 后果

- 依赖旧行为的调用（不写 `picks=` 画多通道波形、未传 `unit="V"` 给伏特数组、毫秒 `xlim`、超界文字靠 `tight` 兜底保存）会改为报错，需要按提示补全参数。
- 所有旧参数名仍继续可用，但会触发 `FutureWarning`，以便用户和脚本平滑迁移。

## 补充：`mode=` 与 `style_mode=`（2026-12-23）

- 时频图（`bp.tfr.tfr`、`bp.tfr.tfr_topomap`）的 `mode=` 对齐 MNE，表示基线校正方式，支持 `"mean"`、`"ratio"`、`"logratio"`（默认）、`"percent"`、`"zscore"`、`"zlogratio"`；旧名 `baseline_mode=` 发 `FutureWarning` 后照旧生效。
- `apply_tfr_baseline` 补齐 `"zlogratio"`，公式与 `mne.baseline.rescale` 一致：`log10(d / mean_bl) / std(log10(d_bl / mean_bl))`。
- 出图模式统一改名为 `style_mode=`（取值 `"house"`、`"fidelity"`、`"ppt"`），覆盖绘图函数、`.panel()`、样式函数（`set_style`、`theme`、`house_context`、`ppt_context`、`resolve_style`、`resolve_active_style`）、`Display.qa` 与 `Display.save`；`Style.mode` 字段保留不动。
- 旧写法 `mode="house" | "fidelity" | "ppt"` 在上述入口均发 `FutureWarning` 并逐像素保持一致；在时频图上按取值区分（这三个值视为旧出图模式，其余视为基线方式）。
- 时频图传入未知 `mode=` 时列出六种基线方式并提示 `style_mode=`；传入基线 `mode=` 却未传 `baseline=` 时报错要求 `baseline=(start, end)`；非时频图传入基线 `mode=` 时报错说明无基线校正；新旧名同传一律报 `TypeError`。
