# brain-plot

> **v4.0.0 统一出版级 House Style：** 底层 `brainplot` 图元与 spec 渲染器现已统一为期刊 L 形轴、内嵌与 Arial 同字宽的 `Arimo` 字体回退、半透明时间窗及重排后的微状态取色顺序。如需逐像素复现 v3.1.0 旧外观，请传 `style="legacy"`（或调用 `bp.set_style("legacy")`）。查看 [前后对比清单](docs/house-style-v4/CHANGES.md) · [9 种新图与优化记录](docs/visual-upgrade-20261203.md)。

从 Cartool、FieldTrip、EEGLAB、BESA、MNE 与标准表格画可直接投稿的 **ERP**、**EEG 微状态**、**时频**、**cluster permutation 结果**和**源定位**图，现已收敛为统一的 `brainplot` Python 包与命令行工具。

### 科研 3 行出图工作流

```python
import brainplot as bp

bundle = bp.load("path/to/cartool_or_fieldtrip_or_eeglab_or_besa_or_mne_or_csv")
# 可选末段派生计算（幂等防重处理 + 完整 provenance）：
# templates = bp.load("path/to/templates.eph")
# res = bp.compute.backfit_microstates(bundle.waveforms, templates.data, sfreq=bundle.sfreq)
bp.plot(bundle).save("figure.png", dpi=600)
```

brain-plot 也提供 [Claude Code](https://claude.com/claude-code) 技能与统一 `brainplot` CLI。智能体先检查数据，
再分几轮问你几个问题（读者首先要看到什么、比较什么、画哪些成分），把答案写成 JSON spec，确认后画图并检查 PNG。

[English](README.md)

| ERP 波形 + 地形图（`bp.erp` + `bp.topo`） | 微状态模板 + GFP 分段（`bp.microstate`） |
|---|---|
| ![ERP](docs/images/example-erp.png) | ![microstate](docs/images/example-microstate.png) |

![微状态模板 + 64 通道蝴蝶图 + 分段色带](docs/images/example-microstate-butterfly.png)

![静息态 Alpha PSD、运动想象 ERD 与时间泛化解码](docs/images/example-tfr-decoding.png)

*以上示例图均基于公开的 [PhysioNet EEG Motor Movement/Imagery 数据集（EEGBCI v1.0.0）](https://physionet.org/content/eegmmidb/1.0.0/)（Schalk et al., 2004；ODC-By 1.0 许可）真实 64 通道人类脑电数据绘制，由离线数据夹具 `examples/data/eegbci_real_fixture.npz` 与 `python examples/build_readme_figures.py` 复现。*

## 能画什么

| 图 | 命令 / spec | 内容 |
|---|---|---|
| ERP + 地形图 | `brainplot erp`，`kind: "combo"`（默认） | 每个成分一张：纵向排列的波形分图（ROI 平均），时间窗画成灰带，右侧每条线一张地形图，共用色标 |
| 只画地形图 | `kind: "topo"` | 每个分图一块地形图，一个色标 |
| 按通道画波形 | `kind: "erp"`，`layout: "roi"` / `"single"` / `"grid"` | ROI 平均、每个通道一张（`channels: "all"`）或通道网格 |
| 总览 | `bp.erp.explore(...)` | 3 × 3 波形网格 + 条件 × 成分地形图表，用来选时间窗 |
| 候选时间窗 | `bp.erp.find_windows(...)` | 只给启发式建议，由你决定 |
| 微状态 | `brainplot microstate`，`figure: "states"` | 模板地形图、butterfly 或 GFP 图、每个条件的分段色带（用你已保存的模板） |
| 跨 K 对比 | `figure: "by-K"` | 每个 K 一行模板，按模板身份着色 |
| 时频图 | `brainplot tfr` | 每个条件 ROI 上的功率（dB，log-ratio 基线）或 ITC，可加时频窗方框和下方地形图行 |
| cluster permutation 结果 | `brainplot cluster`，`layout: "columns"` / `"waves"` | 读已保存的 cluster 结果（或 BESA Statistics）：通道 × 时间 t/F 栅格 + µV 地形图，或每个 cluster 一块（峰值地形图 + 两条件波形及 95 % CI） |
| 源定位图 | `brainplot source`，`figure: "windows"` / `"timeline"` | fsaverage 上的 dSPM（或 sLORETA / eLORETA）皮层图，按时间窗或时间点 |

每张图输出 PNG（600 dpi）和文字可编辑的 SVG，另有 `_caption.md`（按分图列出写图注用的事实）和 `_run.json`
（spec、被试 ID、采样点边界、软件版本，足以复现）。

**专注可视化 + 末段派生计算（Last-Mile Derived Compute）。** 上游连续脑电预处理和从头聚类/TFR/PSD 估计仍由 MNE、FieldTrip、EEGLAB、Cartool 或 BESA 完成；`brainplot.compute` 仅保留幂等且带 provenance 追踪的绘图前末段计算（组级汇总与误差带、参考/极性对齐、TFR 基线归一化、GFP 与峰值定位、Cartool 全时间点微状态回拟合（无 `-1` 空洞）、绘图前显著性检验）。

## 安装

需要 Python ≥ 3.10。

```bash
git clone https://github.com/kyrieove/brain-plot.git
cd brain-plot
pip install -r requirements.txt
```

源定位图另需 `pyvista`（3D 渲染）和 fsaverage 模板（`mne.datasets.fetch_fsaverage()`）。

检查环境（没装 MNE 也能运行）：`brainplot check-env`，会列出版本和字体，最后显示 "OK" 或缺什么。
装有 Arial 或 Helvetica 字体时效果最好；没有的话 matplotlib 会用 DejaVu Sans 代替。

作为 Claude Code 技能使用时，把 `brain-plot/` 文件夹链接到 `~/.claude/skills/`：

```bash
# macOS / Linux
ln -s "$PWD/brain-plot" ~/.claude/skills/brain-plot
```
```bat
:: Windows（cmd）
mklink /J "%USERPROFILE%\.claude\skills\brain-plot" "%CD%\brain-plot"
```

## 检查安装（合成数据）

```bash
python examples/make_demo_data.py
brainplot inspect examples/demo_data
brainplot erp examples/specs/p3_combo.json
brainplot erp examples/specs/grid_by_condition.json
brainplot erp examples/specs/p3_combo_inset.json          # 地形图嵌入波形图
brainplot microstate examples/specs/microstate_k4.json
```

图会出现在 `examples/brain_plot_demo_data/` 下（`ERP_topo/`、`ERP/`、`microstate/`）。数据是编造的，只用来确认能正常运行。

## 在 Claude Code 里使用

```
/brain-plot 你的数据文件夹
```

或者直接说，比如"画两组的 P3，带地形图"。智能体会：

1. **读数据**：组、条件、试次、通道、时间范围、滤波、参考，以及你的分析笔记（如果有）；
2. **分轮提问**，每个问题都附推荐答案：图的类型和宽度、读者首先要看到什么、关键比较（哪个变量叠在同一分图里）、
   组和剔除、成分、通道和时间窗；
3. 展示 **spec**，等你确认；
4. **画图**，打开 PNG 按 QA 清单检查（重叠、时间窗一致、色标、待确认项），再把文件和图注事实交给你。

颜色、极性、字体、色图都用默认风格，除非你提出修改。

## 不用智能体

```bash
brainplot inspect     数据文件夹
brainplot erp         spec.json
brainplot microstate  microstate.json
brainplot tfr         tfr.json
brainplot cluster     cluster.json
brainplot source      source.json
brainplot plot        figure.json
```

spec 里的相对路径（`data`、`templates`）按 spec 文件所在文件夹解析。全部字段见
[`brain-plot/references/spec.md`](brain-plot/references/spec.md)。

## 当 Python 包用（`import brainplot`）

在 notebook 用的环境里装一次（可编辑安装：Python 代码修改即时生效，依赖变更后需重装）：

```bash
cd brain-plot                       # 仓库根目录
pip install -e .                    # 读 EEGLAB .set 加 pymatreader：pip install -e ".[eeglab]"
                                    # 画源定位图加 pyvista：        pip install -e ".[source]"
```

之后像 `import mne` 一样用：

```python
import brainplot as bp

bp.inspect("derivatives/epochs")                 # 数据里有什么（返回 dict）
bp.erp_explore("explore.json")                   # 总览图
bp.erp_windows("spec.json")                      # 候选时间窗（返回 list）
pngs = bp.erp("spec.json")                       # 出图，返回 PNG 路径
bp.microstate({"data": "derivatives/evoked", "templates": "templates/k{k:02d}.npz", "k": 5,
               "conditions": {"go": "Go", "nogo": "NoGo"}, "blocks": ["topo", "gfp", "ribbon"]})
bp.tfr("tfr.json"); bp.cluster("cluster.json"); bp.source("source.json")
bp.behavior("behavior.json"); bp.erp_image("erp_image.json"); bp.compose("figure.json")
```

绘图函数接受 JSON 路径（相对路径按对应 CLI 规则解析）或与 JSON 兼容的 dict（相对当前工作目录解析）。
输出文件与脚本相同，返回 PNG 绝对路径。在 Jupyter / VS Code 中可预览（`show=False` 不预览，`show=600` 指定宽度）。
请在 Notebook 内核对应的 conda 或其他环境中用 `python -m pip` 安装。

每次调用都在独立 Python 进程运行原脚本，不会更改 Notebook 的 matplotlib 后端、rcParams 或已打开的图。
输入、依赖或绘图错误抛 `bp.BrainPlotError`，手动中断仍然生效。高级用法请用原命令行，或通过
`bp.scripts_dir()` 找到脚本，不要在 Notebook 里直接 import 底层绘图脚本。原命令行和技能用法不变。

可选安装：`.[eeglab]` 用于 EEGLAB，`.[source]` 用于 PyVista 源定位（另备本地 fsaverage），
`.[neuro]` 用于 NIfTI／脑表面面板，`.[excel]` 用于 Excel。源定位的预计算输入可传 FIF 路径，
也可传 MNE 对象（通过临时 FIF 往返；forward 请用原始解，FIF 保存原始方向）。只使用可信的 spec、数据和缓存。

## 输入数据

- 每个被试一个 MNE 文件：`*-epo.fif`（条件 = 事件名）或 `*-ave.fif`（条件 = comment）。被试 ID 取文件名第一个
  `_`、`-` 或 `.` 之前的部分（BIDS 命名 `sub-01_…` 取 `sub-01`）。也可以是分段后的 EEGLAB `*.set`（含 `.fdt`；条件 = 锁时事件类型，
  即 latency 为 0 的事件；`.set` 不记录 baseline 和滤波，图注写“未记录”）。
- 分组方式：子文件夹（`data/<组>/<被试>…`）、元数据列（`group_by`），或 `data/<条件>/<组>/<被试>…-ave.fif`。
  平铺的文件夹算一个组。
- EEG 以伏特为单位，带电极位置（已设 montage）。所有被试的通道、采样率、时间点、基线和滤波必须一致；脚本不会
  重参考、重采样或插值，不一致就停下并说明哪里不同。标记为坏的通道、整段平直的通道也会停下（保持 0 µV 的参考
  电极可以用 `flat_channels` 放行）。

## 输出

全部写到**数据文件夹旁边**的 `brain_plot_<数据文件夹名>/` 里，按类型分子文件夹，文件名说明图的内容；只画部分组或条件时，文件名会加上
`_grp-…` / `_cond-…`。不会覆盖：重画生成 `_v02`，旧版本移到 `_history/`。每张图的版面都由代码检查（文字互相重叠、文字或
图例压线、文字超出画布），问题会打印出来并写进 `_run.json` 的 `layout_issues`。缓存（`brain_plot_<数据文件夹名>/.cache/`，保留最近用过的
6 份，每份可能几十 MB）让后续运行更快，输入文件变化时自动重建。

## 规则和测试

- [`docs/rules.md`](docs/rules.md)：完整规则（科学、版面、风格、输出、微状态），开发参考，由脚本执行。agent 自己要遵守的部分（访谈、脚本停下时怎么办、QA 清单）在 [`brain-plot/references/erp.md`](brain-plot/references/erp.md) 和 [`brain-plot/references/microstate.md`](brain-plot/references/microstate.md)。
- 测试（合成数据，每个模块一个）：`python brain-plot/test/test_<module>.py`（`erp_plot`、`layout`、`microstate`、
  `tfr`、`cluster`、`source`；`test_layout` 接近真实规模：64 导、7 个条件、3 组；都应输出 `OK`）。
- pre-commit hook 会跑本次提交涉及模块的测试：`git config core.hooksPath .githooks`。
- 各模块说明在 [`brain-plot/references/`](brain-plot/references/)（`tfr.md`、`cluster.md`、`source.md` 等）。
- `docs/`、`HANDOFF.md`、`research/` 是开发笔记和审查记录。

## 许可

MIT，见 [LICENSE](LICENSE)。
