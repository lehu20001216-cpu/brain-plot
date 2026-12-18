# brain-plot

> **v5.0.0 单轨极简 Python 核心：** 收敛为纯进程内 Python API（`bp.plot`、`bp.erp.joint`、`bp.mosaic`、`bp.load`、`bp.inspect`、`bp.theme`、`bp.ppt_context`），零导入副作用，原生支持 MNE 多格式（`.vhdr`/`.edf`/`.bdf`/`.stc`/`*-psd.h5`）与零额外依赖的 BIDS-EEG 目录读取，并提供 4 命令轻量化检查 CLI（`version`、`check-env`、`list-types`、`inspect`）。如需复现 v3.1.0 外观，请传 `style="legacy"` 或使用 `bp.house_context("legacy")`。

从 BIDS-EEG、MNE、Cartool、FieldTrip、EEGLAB、BESA 与标准表格绘制可直接投稿的 **ERP（含 `bp.erp.joint` 蝴蝶图+峰值地形图联合面板）**、**EEG 微状态**、**时频**、**cluster permutation 结果**与**源定位**图。

[English](README.md) · [EEG 绘图指南](docs/README.md) · [PDF 手册](docs/brain-plot-eeg-guide.pdf)

| ERP 波形 + 地形图（`bp.erp` + `bp.topo`） | 微状态模板 + GFP 分段（`bp.microstate`） |
|---|---|
| ![ERP](docs/images/example-erp.png) | ![microstate](docs/images/example-microstate.png) |

![微状态模板 + 64 通道蝴蝶图 + 分段色带](docs/images/example-microstate-butterfly.png)

![静息态 Alpha PSD、运动想象 ERD 与时间泛化解码](docs/images/example-tfr-decoding.png)

*以上示例图均基于公开的 [PhysioNet EEG Motor Movement/Imagery 数据集（EEGBCI v1.0.0）](https://physionet.org/content/eegmmidb/1.0.0/)（Schalk et al., 2004；ODC-By 1.0 许可）真实 64 通道人类脑电数据绘制，由离线数据夹具 `examples/data/eegbci_real_fixture.npz` 与 `python examples/build_readme_figures.py` 复现。*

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

### 命令行 CLI（合成多被试示例数据）

```bash
brainplot check-env                                 # 纯标准库环境与字体检查
python examples/make_demo_data.py                   # 生成 2 组 x 12 被试（standard/target）
brainplot inspect examples/demo_data                # 结构化查看分组、条件与通道
brainplot erp examples/specs/p3_combo.json          # ERP 波形 + 头皮地形图
brainplot microstate examples/specs/microstate_k4.json
```

输出文件写在 `examples/brain_plot_demo_data/` 下（`ERP_topo/`、`microstate/`）。

---

## 双模式架构（单向依赖：Skill → Library）

`brain-plot` 严格分层为两条轨道，并由 CI 静态契约守卫（`scripts/check_skill_library_contract.py` 与 `scripts/sync_skill_docs.py --check`）持续校验：

1. **无头 Python 库（`brainplot/` + `brainplot` CLI）**：纯绘图、通用数据读取（`bp.load`、`bp.inspect`）、局部作用域样式（`bp.house_context`、`bp.ppt_context`、`bp.theme`）、可组合画布（`bp.mosaic`、`ax=` / `cax=` / `subfig=`）、末段派生计算（`brainplot.compute`）及硬门控 QA（`Display.qa`）。完全不依赖 `SKILL.md` 或对话状态，可直接用于脚本、Notebook 与 CI。
2. **智能体技能外壳（`SKILL.md` + `brain-plot/references/`）**：[Claude Code](https://claude.com/claude-code) 交互工作流外壳，负责数据检查、分轮访谈确认、生成 JSON spec、调用 `brainplot <subcommand>`、管理 `.cache/` 与 `_run.json` 审计记录，以及逐区视觉 PNG QA。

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

summary = bp.inspect("examples/demo_data")          # 支持 Cartool/FieldTrip/EEGLAB/BESA/MNE/CSV 等
bundle = bp.load("path/to/file_or_folder")          # 返回带 provenance 的 AnalysisBundle
disp = bp.plot(bundle)                              # 进程内返回 Display；spec 模式返回 list[Path]
disp.add_window(0.30, 0.46, label="P3").save("figure.png", dpi=600)
```

也可以直接调用领域命名空间：`bp.erp.plot`、`bp.tfr.plot`、`bp.topo.plot`、`bp.microstate.plot`、`bp.decoding.plot`、`bp.stats.plot`、`bp.source.plot`、`bp.behavior.plot`，以及声明式总览与合成接口 `bp.erp.explore(...)`、`bp.erp.find_windows(...)`、`bp.compose(...)`。

### 2. 局部非全局样式：House vs. Fidelity 与 PPT 上下文

所有样式覆写均基于线程安全的 `ContextVar` + `matplotlib.rc_context`，绝不永久污染全局 `mpl.rcParams`：

```python
import brainplot as bp

pair = np.vstack([std_bl, tgt_bl])

# House-Style 模式：借鉴参考图布局结构，但按出版默认规范（brain-paper）渲染
with bp.house_context("brain-paper", palette="lancet") as st:
    assert not st.legacy
    disp_house = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
    qa_house = disp_house.qa()                      # house 模式下 Tier-1 与 Tier-2 均严格生效

# Fidelity 模式（参考图复刻 customize）：在局部样式盒内复现目标外观，不污染全局风格
with bp.house_context(mode="fidelity", facecolor="#FAFAFA", spines=("bottom", "left"), grid=False):
    disp_ref = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
    qa_fid = disp_ref.qa(mode="fidelity")           # Tier-1 结构错误仍为 FAIL；Tier-2 美学项降级为 WARN

# 演示文稿浅色/深色幻灯片上下文（退出作用域后 100% 恢复）
with bp.ppt_context(dark=True):
    disp_slide = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")

# 通过 style="legacy" 复现 v3.1.0 外观（Style.legacy == True）
with bp.house_context("legacy") as legacy_style:
    assert legacy_style.legacy
    disp_v3 = bp.plot(pair, times=times, labels=["Standard", "Target"], unit="uV")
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

对于带色标的时频图与地形图（如 `bp.tfr.plot(..., ax=ax, cax=cax)` 或 `bp.topo.plot(..., kind="row", subfig=sf)`），传入 `cax=` 或 `subfig=` 可由调用方完全掌控排版，不侵占相邻子图。

### 4. 双层 QA 门控（`house` vs. `fidelity`）与 `Display.save(..., validate_qa=True)`

- **Tier 1（结构与科学真实性硬门控）**：文字/坐标轴重叠、画布裁切、非有限值、WCAG 对比度（< 3.0）等 — 在 `house` 与 `fidelity` 两种模式下**一律 `FAIL`**。
- **Tier 2（House 风格美学与物理尺寸规范）**：默认出版色板/色盲安全检查、预设物理尺寸约束 — 在 `house` 模式下为 **`FAIL`**，在 `fidelity` 模式下自动降级为提示性 **`WARN`**。

```python
report = disp.qa(mode="house")                      # 或 mode="fidelity"
disp.save("checked.png", dpi=600, validate_qa=True) # 若 fail_count > 0 则抛 ValueError
```

---

## 能画什么（统一 CLI 与声明式 Spec）

| 图 | 命令 / spec | 内容 |
|---|---|---|
| ERP + 地形图 | `brainplot erp`，`kind: "combo"`（默认） | 纵向排列 ROI 波形分图（含灰带时间窗）+ 右侧共色标头皮地形图 |
| 地形图 / 波形图 | `kind: "topo"` / `kind: "erp"` | 地形图分块，或 ROI / 单通道 / 通道网格波形 |
| 总览与候选时间窗 | `bp.erp.explore(...)` / `bp.erp.find_windows(...)` | 3 × 3 波形总览网格与启发式候选时间窗 |
| 微状态与跨 K 对比 | `brainplot microstate` | 模板地形图、butterfly 或 GFP、分段色带，或跨 K 模板行 |
| 时频与功率谱 | `brainplot tfr` / `brainplot psd` | ROI 功率（dB）或 ITC（含时频窗与地形图行）；PSD 曲线与频段地形图 |
| cluster permutation 结果 | `brainplot cluster` | 通道 × 时间 t/F 栅格 + µV 地形图，或按 cluster 展示峰值地形图与条件波形 |
| 多子图合成 | `brainplot plot` / `brainplot compose` | Figure Contract v2.0 跨模态多子图排版合成器 |
| 源定位图 | `brainplot source` | fsaverage 上的 dSPM / sLORETA / eLORETA 皮层图（需 `.[source]`） |

声明式 spec 渲染均输出 PNG（600 dpi）、文字可编辑 SVG、`_caption.md` 与 `_run.json`，自动递增版本号（`_v01`、`_v02`…）并将旧版本归档至 `_history/`。每次 spec 调用均在独立子进程（`brainplot._worker`）执行，不改变 Notebook 的 Matplotlib 状态。

全部 54 个旧版扁平顶层函数仍作为向后兼容别名保留（触发 `DeprecationWarning`，迁移对照表见 [docs/manual/migration.rst](docs/manual/migration.rst)）。完整 spec 字段见 [`brain-plot/references/spec.md`](brain-plot/references/spec.md)；参考图复刻指南见 [`brain-plot/references/customize.md`](brain-plot/references/customize.md)。

---

## 在 Claude Code 中作为技能使用

在 Claude Code 对话中输入 `/brain-plot 你的数据文件夹`，或直接说 *"画两组的 P3，带地形图"*。智能体会：

1. **检查数据**（`brainplot inspect`）并阅读分析笔记；
2. **分轮提问**并给出推荐默认值（论文或幻灯片画布、核心比较、分组、成分与时间窗）；
3. 展示 **JSON spec** 等待确认；
4. **渲染并检查 PNG**，核验 `layout_issues` 与视觉 QA 清单，交付图片与图注事实。

---

## 规则、测试与 Pre-Commit

- [`docs/rules.md`](docs/rules.md)：完整科学、版面、风格与输出规则。
- 测试套件位于根目录 [`tests/`](tests/)（无头 3D 环境配置见 [`docs/testing.md`](docs/testing.md)）：
  - 非 3D 全量回归套件：`python tests/check_suite.py --exclude test_source`
  - 单独运行 pytest 用例：`MPLBACKEND=Agg python -m pytest tests/`
  - 与 `main` 逐像素一致性校验：`MPLBACKEND=Agg python tests/check_core_pixel_parity.py --git-base main`
  - 安装态 API 冒烟测试：`python examples/make_demo_data.py && python tests/test_brainplot_api.py`
  - 技能同步与静态契约检查：`python scripts/sync_skill_docs.py --check && python scripts/check_skill_library_contract.py`
- 启用本地 pre-commit 钩子（在暂存快照上自动运行 Ruff、Skill 同步与契约检查及对应模块测试）：
  `git config core.hooksPath .githooks`

## 许可

MIT — 见 [LICENSE](LICENSE)。
