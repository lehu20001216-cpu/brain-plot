<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot-on-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot.svg">
  <img alt="brainplot" src="https://raw.githubusercontent.com/lehu20001216-cpu/brain-plot/main/docs/manual/_static/logo/brainplot.svg" width="320">
</picture>

> **v5.0.0 单轨极简 Python 核心：** 收敛为纯进程内 Python API（`bp.plot`、`bp.erp.butterfly_topomap`、`bp.mosaic`、`bp.load`、`bp.inspect`、`bp.theme`、`bp.ppt_context`），零导入副作用，原生支持 MNE 多格式（`.vhdr`/`.edf`/`.bdf`/`.stc`/`*-psd.h5`）与零额外依赖的 BIDS-EEG 目录读取，并提供 4 命令轻量化检查 CLI（`version`、`check-env`、`list-types`、`inspect`）。

从 BIDS-EEG、MNE、Cartool、FieldTrip、EEGLAB、BESA 与标准表格绘制可直接投稿的 **ERP（含 `bp.erp.butterfly_topomap` 蝴蝶图+峰值地形图联合面板）**、**EEG 微状态**、**时频**、**cluster permutation 结果**与**源定位**图。

[English](README.md) · [EEG 绘图指南](docs/README.md)

![四个 ERP 成分：左边是两个条件的波形，右边是各条件的地形图和差异地形图](docs/images/example-erp.png)

![两个条件的微状态模板、蝴蝶图与分段](docs/images/example-microstate.png)

![时频功率、逐时间点解码与时间泛化](docs/images/example-decoding.png)

| ERP 与地形图随时间变化（`bp.erp.waveform_topomap(..., gif=...)`） |
|---|
| ![动图](docs/images/example-animation.gif) |

**照着论文里的图画。** `bp.look.read("figure.png")` 量出版型、配色、边框和地形图的位置，`look.mosaic({...})` 用你的数据画出来。

| 论文原图 | 同样的样子，换了数据 |
|---|---|
| ![原图](docs/images/look-original.png) | ![重画](docs/images/example-look.png) |

*所有图都用公开数据 [ERP CORE](https://doi.org/10.1016/j.neuroimage.2020.117465)（Kappenman et al., 2021；40 名被试；CC BY 4.0）绘制，运行 `python examples/build_readme_figures.py` 可重画。左侧原图是 [doi 10.1038/s42003-022-03091-8](https://www.nature.com/articles/s42003-022-03091-8) 的 Fig. 1（CC BY 4.0）。*

---

## 60 秒离线快速上手

零网络下载依赖 — 使用合成波形即可完全离线运行。

### Python（进程内 `Display` + 末段 ERP 计算）

```python
import numpy as np
import brainplot as bp

times = np.linspace(-0.2, 0.8, 251)
standard = 1.2 * np.exp(-((times - 0.36) / 0.08) ** 2) + 0.15 * np.sin(2 * np.pi * 6 * times)
target = 3.8 * np.exp(-((times - 0.38) / 0.09) ** 2) - 0.8 * np.exp(-((times - 0.18) / 0.04) ** 2)

# brainplot.compute 纯末段 ERP 辅助函数（绝不修改输入）
std_bl = bp.compute.apply_erp_baseline(standard, times=times, baseline=(-0.2, 0.0))
tgt_bl = bp.compute.apply_erp_baseline(target, times=times, baseline=(-0.2, 0.0))
diff = bp.compute.compute_difference_wave(tgt_bl, std_bl, times=times)
p3_mean = bp.compute.extract_window_amplitude(diff, times=times, window=(0.30, 0.46), method="mean")
print(f"P3 difference mean: {p3_mean:.2f} uV")

waves = np.vstack([std_bl, tgt_bl, diff])
disp = bp.plot(waves, times=times, labels=["Standard", "Target", "Target - Standard"], unit="uV")
disp.add_window(0.30, 0.46, label="P3").caption("Offline synthetic P3 ERP").save("quickstart_p3.png", dpi=300)
```

### 命令行 CLI（4 命令轻量化检查工具）

```bash
brainplot version                                   # 打印已安装版本
brainplot check-env                                 # 纯标准库环境与字体检查
brainplot list-types                                # 按领域列出全部图名
python examples/make_demo_data.py                   # 生成 2 组 x 12 被试（standard/target）
brainplot inspect examples/demo_data                # 结构化查看分组、条件与通道
```

---

## 双模式架构（单向依赖：Skill → Library）

`brain-plot` 严格分层为两条轨道，并由 CI 静态契约守卫（`scripts/check_skill_library_contract.py` 与 `scripts/sync_skill_docs.py --check`）持续校验：

1. **无头 Python 库（`brainplot/` + `brainplot` CLI）**：纯绘图、通用数据读取（`bp.load`、`bp.inspect`）、局部作用域样式（`bp.house_context`、`bp.ppt_context`、`bp.theme`）、可组合画布（`bp.mosaic`、`ax=` / `cax=` / `subfig=`）、末段派生计算（`brainplot.compute`）及硬门控 QA（`Display.qa`）。完全不依赖 `SKILL.md` 或对话状态，可直接用于脚本、Notebook 与 CI。
2. **智能体技能外壳（`SKILL.md` + `brain-plot/references/`）**：[Claude Code](https://claude.com/claude-code) 交互工作流外壳，负责通过 `brainplot inspect` 检查数据、分轮访谈确认、生成并运行 v5.0 Python 绘图调用（`bp.erp.butterfly_topomap`、`bp.mosaic` 等），以及逐区视觉 PNG QA。

> **专注可视化 + 末段派生计算（只组装，不重算上游分析）。** 连续脑电预处理和从头聚类/TFR/PSD 估计仍由 MNE、FieldTrip、EEGLAB、Cartool 或 BESA 完成；`brainplot.compute` 仅提供幂等且带 provenance 追踪的绘图前末段辅助函数（ERP 基线/差异波/时间窗幅值、参考/极性对齐、TFR 基线归一化、GFP 与峰值定位、Cartool 全时间点微状态回拟合、绘图前汇总统计）。

---

## 安装

需要 Python ≥ 3.10。在 Windows + conda 环境下，请在 Notebook 内核对应的同一环境中安装。

```bash
conda create -n brainplot python=3.12
conda activate brainplot
python -m pip install git+https://github.com/lehu20001216-cpu/brain-plot
```

可编辑开发安装：

```bash
git clone https://github.com/lehu20001216-cpu/brain-plot.git
cd brain-plot
python -m pip install -e .
```

可选扩展依赖：`.[eeglab]`（`pymatreader`）、`.[source]`（`pyvista`，另需运行 `mne.datasets.fetch_fsaverage()`）、`.[neuro]`（`nibabel`、`nilearn`）、`.[excel]`（`openpyxl`、`xlrd`）、`.[dev]`（`ruff`）。

作为 Claude Code 技能使用时，把 `brain-plot/` 链接到 `~/.claude/skills/`：

```bash
# macOS / Linux
ln -s "$PWD/brain-plot" ~/.claude/skills/brain-plot
```
```bat
:: Windows（cmd）
mklink /J "%USERPROFILE%\.claude\skills\brain-plot" "%CD%\brain-plot"
```

---

## 核心 Python API 与参考图复刻（`customize`）

### 1. 通用数据检查与多态入口 `bp.plot(...)`

```python
import brainplot as bp

summary = bp.inspect("examples/demo_data")          # 支持 BIDS-EEG、MNE (.fif/.vhdr/.edf/.bdf/.stc/*-psd.h5)、Cartool、FieldTrip、EEGLAB、BESA、CSV
bundle = bp.load("path/to/file_or_bids_folder")     # 返回带 provenance 的 AnalysisBundle（支持 subject/session/task/run 筛选）
disp = bp.plot(bundle)                              # 返回进程内 Display 句柄
disp.add_window(0.30, 0.46, label="P3").save("figure.png", dpi=600, validate_qa=True)

# 联合蝴蝶图 + 峰值头皮地形图（自动 GFP 寻峰或显式传入秒级 times）
bp.erp.butterfly_topomap(evoked, times=[0.12, 0.30, 0.45]).save("erp_joint.png", dpi=600, validate_qa=True)
```

一个词是单图（`bp.erp.waveform`、`bp.topo.topomap`）；组合图用所含单图的名字连起来，主图在前（`bp.erp.waveform_topomap`、`bp.tfr.waveform_tfr`）。`brainplot list-types` 列出全部名字，旧名仍可用，会提示新名。每种图也可以用领域的 `kind=` 调用：`bp.erp.plot`、`bp.topo.plot`、`bp.tfr.plot`、`bp.microstate.plot`、`bp.decoding.plot`、`bp.stats.plot`、`bp.source.plot`、`bp.behavior.plot`、`bp.eye.plot`，以及多子图排版 `bp.mosaic(...)`。

### 2. 照着论文里的图画：`bp.look`

```python
look = bp.look.read("paper_fig1.png", width_mm=180)   # 量出线条配色、色标、坐标框、线宽、版型
print(look.describe())                                # 先和原图核对
look = look.change(font="Arial", font_size=7)         # 像素看不出来的，手动改
look.mosaic({"a": draw_waves, "b": draw_maps}).save("figure.png")   # 同样的版型，填自己的数据

with look.apply():                                    # 单图也能套用
    bp.erp.plot(evokeds, picks=["Pz"])
```

只取样式，不取原图里的数据。用法细节见 `brain-plot/references/customize.md`。

### 3. 局部非全局样式：House vs. Fidelity 与 PPT 上下文

所有样式覆写均基于线程安全的 `ContextVar` + `matplotlib.rc_context`，绝不永久污染全局 `mpl.rcParams`：

```python
import brainplot as bp

pair = np.vstack([std_bl, tgt_bl])

# House-Style 模式：借鉴参考图布局结构，但按出版默认规范（brain-paper）渲染
with bp.house_context("brain-paper", palette="lancet") as st:
    disp_house = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
    qa_house = disp_house.qa()                      # house 模式下 Tier-1 与 Tier-2 均严格生效

# Fidelity 模式（参考图复刻 customize）：在局部样式盒内复现目标外观，不污染全局风格
with bp.house_context(style_mode="fidelity", facecolor="#FAFAFA", spines=("bottom", "left"), grid=False):
    disp_ref = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
    qa_fid = disp_ref.qa(style_mode="fidelity")     # Tier-1 结构错误仍为 FAIL；Tier-2 美学项降级为 WARN

# 演示文稿浅色/深色幻灯片上下文（退出作用域后 100% 恢复）
with bp.ppt_context(dark=True):
    disp_slide = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
```

### 3. 无侵入槽位渲染（`ax=` / `cax=` / `subfig=`）与顶层 `bp.mosaic(...)`

支持直接向任意领域绘图函数传入调用方自建的 `Axes`、色标 `cax` 或 `SubFigure`，或使用顶层 `bp.mosaic(...)` 组装多子图：

```python
import brainplot as bp

with bp.mosaic([["erp", "diff"], ["summary", "summary"]], figsize=(7.1, 4.2), subfigure_keys={"summary"}) as m:
    bp.erp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV", ax=m["erp"])
    bp.erp.plot(diff, times=times, labels=["Target - Standard"], unit="uV", ax=m["diff"])
    ax_bar = m["summary"].subplots()
    ax_bar.bar(["Standard", "Target"], [float(std_bl.max()), float(tgt_bl.max())])
    m.label_panels()
    disp = m.to_display()
    disp.save("mosaic_figure.png", dpi=600)
```

对于带色标的时频图与地形图（如 `bp.tfr.plot(..., ax=ax, cax=cax)` 或 `bp.topo.topomap(..., times=[...], subfig=sf)`），传入 `cax=` 或 `subfig=` 可由调用方完全掌控排版，不侵占相邻子图。

画论文组合图用 `bp.compose`：一行图写一个列表。每种图都有 `.panel(...)`，参数和单独画时一样。大小、对齐、共用色标、图例、轴名和时间窗阴影由库决定；要自己定位置，用 `compose_mosaic`（见 `brain-plot/references/compose.md`）：

```python
wave, maps = bp.erp.waveform.panel, bp.topo.topomap.panel        # conditions = {"Faces": Evoked, "Cars": Evoked}

fig = bp.compose(
    [wave(conditions, picks="PO8"), maps(conditions, windows=(0.11, 0.15), difference=True)],
    [wave(conditions, picks="Cz"), maps(conditions, windows=(0.20, 0.30), difference=True)],
)
fig.save("figure.png")
```

### 4. 双层 QA 门控（`house` vs. `fidelity`）与 `Display.save(..., validate_qa=True)`

- **Tier 1（结构与科学真实性硬门控）**：文字/坐标轴重叠、画布裁切、非有限值、WCAG 对比度（< 3.0）等 — 在 `house` 与 `fidelity` 两种模式下**一律 `FAIL`**。
- **Tier 2（House 风格美学与物理尺寸规范）**：默认出版色板/色盲安全检查、预设物理尺寸约束 — 在 `house` 模式下为 **`FAIL`**，在 `fidelity` 模式下自动降级为提示性 **`WARN`**。

```python
report = disp.qa(style_mode="house")                # 或 style_mode="fidelity"
disp.save("checked.png", dpi=600, validate_qa=True) # 若 fail_count > 0 则抛 ValueError
```

---

## 能画什么（v5.0 单轨 Python API 与 4 命令 CLI）

| 领域 / 入口 | 核心调用 | 内容 |
|---|---|---|
| 通用读取与自动分发 | `bp.inspect(path)`、`bp.load(path)`、`bp.plot(data)` | 原生支持 MNE（`.fif`/`.vhdr`/`.edf`/`.bdf`/`.stc`/`*-psd.h5`）、零依赖 BIDS-EEG、Cartool、FieldTrip、EEGLAB、BESA 与宽/长表格自动读取与绘图 |
| ERP 与联合蝴蝶地形图 | `bp.erp.waveform(...)`、`bp.erp.erpimage(...)`、`bp.erp.waveform_topomap(...)`、`bp.erp.butterfly_topomap(evoked)` | 总平均/多条件波形（支持 `dict[str, np.ndarray]` 与 MNE）、单试次 ERP Image、2-D 头皮通道网格、蝴蝶图 + 峰值地形图与引导线 |
| 头皮地形图 | `bp.topo.plot(...)` | 单张地形图、时间序列地形图行、PSD 频段地形图与不确定性编码 |
| 时频与功率谱 | `bp.tfr.tfr(...)`、`bp.tfr.psd(...)`、`bp.tfr.tfr_topomap(...)`、`bp.tfr.waveform_tfr(...)` | 时频功率（dB）、ITC 与 PSD 曲线，自动附加校准色标 |
| 微状态分析 | `bp.microstate.plot(...)` | 模板地形图、butterfly/GFP 分段色带、状态转移矩阵与多方法对比 |
| MVPA 解码 | `bp.decoding.plot(...)` | 解码时间进程与 2-D 时间泛化矩阵（含随机水平参考线） |
| 统计与连接 | `bp.stats.raster(...)`、`bp.stats.connectivity(...)`、`bp.stats.connectogram(...)` | cluster permutation 通道 × 时间栅格、功能连接矩阵/圆环、散点图与森林图 |
| 源空间与脑成像 | `bp.source.envelope(...)`、`bp.source.slice(...)` | 进程内源空间包络/时间序列（`.stc` / `mne.SourceEstimate`）与体素 NIfTI 切片图 |
| 眼动 | `bp.eye.scanpath(...)`、`bp.eye.fixations(...)`、`bp.eye.pupil(...)` | 由注视和眼跳表格画扫视路径、注视时间图、注视位置、主序列、瞳孔大小、注视比例、停留时间与阅读指标 |
| 行为与分布统计 | `bp.behavior.plot(...)` | 雨云图、箱线图、柱状图、相关性图与热图 |
| 多子图组合 | `bp.mosaic(layout, subfigure_keys=...)` | 可组合多面板画布，自动继承 `SubFigure` 样式并通过 `label_panels()` 锚定子图字母 |

所有绘图调用均直接在进程内执行，返回支持链式操作的 `Display` 句柄（`.add_window(...)`、`.caption(...)`、`.qa(...)`、`.save(path, dpi=600, validate_qa=True)`），并统一支持人体工学参数（`title`、`xlabel`、`ylabel`、`xlim`、`ylim`、`caption`、`save`、`style`、`palette`、`tone`、`style_mode`、`ax`、`subfig`、`cax`）。

轻量化 `brainplot` CLI 仅保留 4 个检查与诊断子命令：`brainplot version`、`brainplot check-env`、`brainplot list-types` 与 `brainplot inspect <path>`。旧版 v4 扁平顶层别名、JSON spec 子进程引擎（`brainplot._worker`）与旧绘图 CLI 子命令已在 v5.0 中移除。参考图复刻指南见 [`brain-plot/references/customize.md`](brain-plot/references/customize.md)。

---

## 在 Claude Code 中作为技能使用

在 Claude Code 对话中输入 `/brain-plot 你的数据文件夹`，或直接说 *"画两组的 P3，带地形图"*。智能体会：

1. **检查数据**（`brainplot inspect`）并阅读分析笔记；
2. **分轮提问**并给出推荐默认值（论文或幻灯片画布、核心比较、分组、成分与时间窗）；
3. 确认 **v5.0 Python 绘图调用**（`bp.erp.butterfly_topomap`、`bp.mosaic` 等）；
4. 通过 `validate_qa=True` **渲染并检查 PNG**，核验视觉 QA 清单，交付图片与图注事实。

---

## 规则、测试与 Pre-Commit

- [`docs/rules.md`](docs/rules.md)：完整科学、版面、风格与输出规则。
- 测试套件位于根目录 [`tests/`](tests/)：
  - 全量 v5.0 回归测试：`MPLBACKEND=Agg python -m pytest -q`
  - 安装态 API 冒烟测试：`python examples/make_demo_data.py && python tests/test_brainplot_api.py`
  - 技能同步与静态契约检查：`python scripts/sync_skill_docs.py --check && python scripts/check_skill_library_contract.py`
- 启用本地 pre-commit 钩子（在暂存快照上自动运行 Ruff、Skill 同步与契约检查及对应模块测试）：
  `git config core.hooksPath .githooks`

## 许可

MIT — 见 [LICENSE](LICENSE)。
