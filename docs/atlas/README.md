# 《brain-plot 全量图表可执行图册（PDF）》

本目录收录 `brain-plot v5.0.0` 全量公共绘图入口与 `kind` 变体的**可执行图册**（共 10 章、48 个独立可复现脚本，100% 使用真实公开数据集，零 `np.random` 合成数据，严格执行 `validate_qa=True` 硬门禁）。

## 直接下载 4 个 PDF 版本

| 版本 | 适用场景 | 版式与语言 | 文件链接 |
| :--- | :--- | :--- | :--- |
| **全中文 · 紧凑双栏图鉴式** | 快速速查、打印对照、总览全库能力 | A4 横版，单栏图双栏并排、双栏图通栏 | [brain-plot-atlas-v5.0.0-zh-compact.pdf](pdf/brain-plot-atlas-v5.0.0-zh-compact.pdf) |
| **全中文 · 宽松单栏说明书式** | 深度精读、逐行对照代码与高清大图 | A4 竖版，单栏大字号完整代码 | [brain-plot-atlas-v5.0.0-zh-spacious.pdf](pdf/brain-plot-atlas-v5.0.0-zh-spacious.pdf) |
| **中英双语 · 紧凑双栏图鉴式** | 国际合作、中英文论文术语对照速查 | A4 横版，中英双语标题与说明 | [brain-plot-atlas-v5.0.0-bilingual-compact.pdf](pdf/brain-plot-atlas-v5.0.0-bilingual-compact.pdf) |
| **中英双语 · 宽松单栏说明书式** | 教学培训、论文作图参考手册 | A4 竖版，中英双语详细说明 | [brain-plot-atlas-v5.0.0-bilingual-spacious.pdf](pdf/brain-plot-atlas-v5.0.0-bilingual-spacious.pdf) |

## 目录结构

- `common_data.py` — 共享真实公开数据加载器（零合成数据）：
  1. 仓库内置 **PhysioNet EEGBCI v1.0.0** 64 导联真实人类 EEG（`examples/data/eegbci_real_fixture.npz`，Schalk et al., 2004；ODC-BY 1.0）。
  2. **Nilearn** 内置真实神经影像：`load_mni152_template(resolution=2)` 与 `load_sample_motor_activation_image()`。
- `scripts/01_*.py` .. `scripts/48_*.py` — 48 个可独立运行的图表脚本，覆盖 `bp.erp`、`bp.topo`、`bp.tfr`、`bp.microstate`、`bp.decoding`、`bp.stats`、`bp.source`、`bp.behavior`、`bp.ica`、`bp.mosaic` 与 `bp.ppt`。
- `generate_all_figures.py` — 批量执行所有脚本并生成 `docs/atlas/_build/catalog.json`（临时 PNG 与 HTML 已在 `.gitignore` 中忽略）。
- `build_atlas_pdfs.py` — 基于 HTML + CSS + WeasyPrint + Pygments + Noto Sans CJK SC 字体一次性构建上述 4 个 PDF 版本。
- `pdf/` — 已预构建并直接提交至仓库的 4 个 PDF 文件。

## 如何复现单个图表或重建全部 PDF

### 1. 单独运行任意图表脚本

```bash
# 默认输出至 docs/atlas/figures/<script_stem>.png
MPLBACKEND=Agg python docs/atlas/scripts/01_erp_waveform.py

# 或指定自定义输出路径
MPLBACKEND=Agg python docs/atlas/scripts/45_mosaic_multi_panel.py /tmp/my_mosaic.png
```

### 2. 一键重跑全部 48 张图并重建 4 个 PDF 版本

需要安装 PDF 构建依赖（`weasyprint`、`pygments`）以及系统 Noto Sans CJK SC 字体：

```bash
pip install -e ".[neuro]" weasyprint pygments pillow
MPLBACKEND=Agg python docs/atlas/generate_all_figures.py
python docs/atlas/build_atlas_pdfs.py
```

> **说明**：若某些依赖离屏 3-D 渲染器的变体（如 `34_source_cortical_3d.py` 依赖 `pyvista`）在当前环境缺失依赖或未通过硬门禁 QA，构建流程绝不伪造数据或绕过 `validate_qa=True`，而是会在目录提示框与对应章节卡片中如实记录原始原因。
