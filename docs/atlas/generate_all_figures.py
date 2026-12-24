"""Batch runner for the brain-plot Executable Figure Atlas.

Executes every standalone script under ``docs/atlas/scripts/`` in an isolated
subprocess with ``MPLBACKEND=Agg`` and ``validate_qa=True`` (never bypassed),
records dimensions/status/sanitized error reasons, and writes
``docs/atlas/_build/catalog.json``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

ATLAS_DIR = Path(__file__).resolve().parent
REPO_ROOT = ATLAS_DIR.parent.parent
SCRIPTS_DIR = ATLAS_DIR / "scripts"
FIGURES_DIR = ATLAS_DIR / "figures"
BUILD_DIR = ATLAS_DIR / "_build"
CATALOG_PATH = BUILD_DIR / "catalog.json"

CHAPTERS: list[dict[str, str]] = [
    {
        "id": "ch01",
        "num": "01",
        "zh": "ERP 波形与联合图",
        "en": "ERP Waveforms & Joint Plots",
        "module": "bp.erp",
    },
    {
        "id": "ch02",
        "num": "02",
        "zh": "头皮地形图",
        "en": "Scalp Topographies",
        "module": "bp.topo",
    },
    {
        "id": "ch03",
        "num": "03",
        "zh": "时频分析与功率谱",
        "en": "Time-Frequency & PSD",
        "module": "bp.tfr",
    },
    {
        "id": "ch04",
        "num": "04",
        "zh": "微状态分析",
        "en": "EEG Microstates",
        "module": "bp.microstate",
    },
    {
        "id": "ch05",
        "num": "05",
        "zh": "多变量模式解码",
        "en": "MVPA Decoding",
        "module": "bp.decoding",
    },
    {
        "id": "ch06",
        "num": "06",
        "zh": "统计检验与功能连接",
        "en": "Statistics & Connectivity",
        "module": "bp.stats",
    },
    {
        "id": "ch07",
        "num": "07",
        "zh": "源空间与神经影像",
        "en": "Source Space & Neuroimaging",
        "module": "bp.source",
    },
    {
        "id": "ch08",
        "num": "08",
        "zh": "行为与分布可视化",
        "en": "Behavior & Distributions",
        "module": "bp.behavior",
    },
    {
        "id": "ch09",
        "num": "09",
        "zh": "独立成分分析",
        "en": "Independent Component Analysis",
        "module": "bp.ica",
    },
    {
        "id": "ch10",
        "num": "10",
        "zh": "多图拼版与演示幻灯片",
        "en": "Mosaics & Presentation Slides",
        "module": "bp.mosaic / bp.ppt",
    },
]

FIGURE_SPECS: list[dict[str, Any]] = [
    # Chapter 01: bp.erp
    {
        "id": "01",
        "chapter": "ch01",
        "script": "01_erp_waveform.py",
        "api": "bp.erp.plot(..., kind='waveform')",
        "layout": "single",
        "title_zh": "多条件 ERP 波形与误差带",
        "title_en": "Multi-Condition ERP Waveform with SEM Band",
        "desc_zh": "展示真实 PhysioNet EEGBCI（N=4）在 `Cz` 导联上的左手运动想象、右手运动想象与静息态 ERP 波形及跨被试 SEM 阴影带。默认遵循脑电学术惯例 `positive_up`（正向朝上），并通过 `disp.add_window()` 高亮 P3/MI 时间窗。",
        "desc_en": "Real PhysioNet EEGBCI (N=4) ERP waveforms at `Cz` for Left MI, Right MI, and Rest with shaded across-subject SEM. Uses `positive_up` polarity by default and highlights the P3/MI latency window via `disp.add_window()`.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (ev_left, ev_right, ev_rest @ Cz)",
    },
    {
        "id": "02",
        "chapter": "ch01",
        "script": "02_erp_image.py",
        "api": "bp.erp.plot(..., kind='image')",
        "layout": "single",
        "title_zh": "单试次 ERP 影像图",
        "title_en": "Single-Trial ERP Image (Sorted & Smoothed)",
        "desc_zh": "以热图形式呈现 `Pz` 导联 45 个真实单试次脑电波形，通过 `sort_by` 按刺激后峰值潜伏期排序，并经 `sigma=1.5` 试次维度高斯平滑，揭示试次间潜伏期抖动与幅值一致性。",
        "desc_en": "Heatmap of 45 real single trials at `Pz`, sorted by post-stimulus peak latency via `sort_by` and Gaussian-smoothed across trials (`sigma=1.5`) to expose inter-trial latency jitter.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (single_trials_pz, 45 trials)",
    },
    {
        "id": "03",
        "chapter": "ch01",
        "script": "03_erp_topo_grid.py",
        "api": "bp.erp.plot(..., kind='topo_grid')",
        "layout": "double",
        "title_zh": "头皮拓扑 ERP 网格图",
        "title_en": "Scalp Topographic ERP Grid",
        "desc_zh": "按国际 10-20 电极空间位置排布 19 导联的左手与右手运动想象 ERP 波形，便于一眼比较额叶、中央运动区与枕叶的半球不对称响应。",
        "desc_en": "Arranges 19 standard 10-20 channel ERP waveforms (Left vs Right MI) at their anatomical scalp coordinates for rapid spatial inspection of hemispheric lateralization.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch Evoked picked to 19 ch)",
    },
    {
        "id": "04",
        "chapter": "ch01",
        "script": "04_erp_joint.py",
        "api": "bp.erp.joint(...)",
        "layout": "double",
        "title_zh": "ERP 蝶形图 + 峰值地形图联合图",
        "title_en": "Joint ERP Butterfly + GFP + Peak Topomaps",
        "desc_zh": "将 64 导联蝶形曲线、全局场功率（`show_gfp=True`）与 `times=[0.12, 0.28, 0.45]` s 关键时刻的头皮地形图通过引线联动组合，为论文主图提供完整时空视图。",
        "desc_en": "Combines 64-channel butterfly traces, Global Field Power (`show_gfp=True`), and leader-line callout topomaps at `times=[0.12, 0.28, 0.45]` s in one publication-ready joint figure.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch Left MI Evoked)",
    },
    # Chapter 02: bp.topo
    {
        "id": "05",
        "chapter": "ch02",
        "script": "05_topo_single.py",
        "api": "bp.topo.plot(..., kind='single')",
        "layout": "single",
        "title_zh": "单幅头皮地形图",
        "title_en": "Single Scalp Topography Map",
        "desc_zh": "绘制 64 导联闭眼减睁眼 Alpha 频段功率差（Berger 效应，`alpha_diff_topo`），自动采用发散色标与等比例圆形头廓，清晰呈现枕区 Alpha 同步增强。",
        "desc_en": "Renders 64-channel Eyes-Closed minus Eyes-Open alpha power difference (`alpha_diff_topo`, Berger effect) with a diverging colormap and aspect-locked scalp outline highlighting occipital alpha.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (alpha_diff_topo, 64 ch)",
    },
    {
        "id": "06",
        "chapter": "ch02",
        "script": "06_topo_row.py",
        "api": "bp.topo.plot(..., kind='row')",
        "layout": "double",
        "title_zh": "时间序列头皮地形图行",
        "title_en": "Time-Series Scalp Topomap Row",
        "desc_zh": "共享同一颜色标尺并排展示 `0.10–0.55 s` 四个时间点的左手运动想象电位分布，直观追踪感觉运动皮层激活的时空演变。",
        "desc_en": "Displays four time slices (`0.10–0.55 s`) of Left MI scalp potentials on a shared color scale to trace spatiotemporal sensorimotor dynamics.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch Left MI Evoked)",
    },
    {
        "id": "07",
        "chapter": "ch02",
        "script": "07_topo_psd.py",
        "api": "bp.topo.plot(..., kind='psd')",
        "layout": "double",
        "title_zh": "经典频段 PSD 地形图行",
        "title_en": "Canonical Frequency-Band PSD Topomaps",
        "desc_zh": "从 64 导联闭眼静息态真实功率谱自动聚合 Delta、Theta、Alpha、Beta 等经典频段能量分布（等价于 `bp.tfr.plot(..., kind='psd_topomap')`）。",
        "desc_en": "Aggregates real 64-channel Eyes-Closed PSD into canonical frequency bands (Delta, Theta, Alpha, Beta); equivalent to `bp.tfr.plot(..., kind='psd_topomap')`.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (psd_ec, 64 ch x 125 freqs)",
    },
    {
        "id": "08",
        "chapter": "ch02",
        "script": "08_topo_uncertainty.py",
        "api": "bp.topo.plot(..., kind='uncertainty')",
        "layout": "single",
        "title_zh": "带不确定性等值线地形图",
        "title_en": "Scalp Topomap with Uncertainty Overlay",
        "desc_zh": "在左手减右手运动想象均值地形图上叠加标准误（`uncertainty=topo_diff_se_uv`），将效应量与估计方差编码在同一头皮视图中。",
        "desc_en": "Overlays channel-wise standard error (`uncertainty=topo_diff_se_uv`) onto the Left minus Right MI difference topography to communicate both effect magnitude and estimation precision.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (topo_diff_mean_uv, topo_diff_se_uv)",
    },
    {
        "id": "09",
        "chapter": "ch02",
        "script": "09_topo_template.py",
        "api": "bp.topo.plot(..., kind='template')",
        "layout": "double",
        "title_zh": "经典微状态模板地形图",
        "title_en": "Canonical Microstate Template Topomaps",
        "desc_zh": "使用 `kind='template'` 并排展示 4 类（Class A–D）64 导联静息态 EEG 微状态原型地形图，采用无极性发散配色与统一归一化幅度。",
        "desc_en": "Displays four canonical 64-channel resting-state microstate prototype topographies (Class A–D) with normalized symmetric color limits via `kind='template'`.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (ms_templates, 4 x 64 ch)",
    },
    # Chapter 03: bp.tfr
    {
        "id": "10",
        "chapter": "ch03",
        "script": "10_tfr_power.py",
        "api": "bp.tfr.plot(..., kind='power')",
        "layout": "single",
        "title_zh": "时频功率谱图（ERSP）",
        "title_en": "Time-Frequency Power Spectrogram (ERSP)",
        "desc_zh": "展示左手运动想象期间对侧运动区 `C4` 导联的真实 ERSP（dB），清晰呈现 Mu（8–12 Hz）与 Beta（13–30 Hz）频段的事件相关去同步（ERD）。",
        "desc_en": "Time-frequency ERSP (dB) at contralateral motor electrode `C4` during Left MI, showing canonical Mu (8–12 Hz) and Beta (13–30 Hz) event-related desynchronization (ERD).",
        "dataset": "PhysioNet EEGBCI v1.0.0 (tfr_left_db @ C4)",
    },
    {
        "id": "11",
        "chapter": "ch03",
        "script": "11_tfr_itc.py",
        "api": "bp.tfr.plot(..., kind='itc')",
        "layout": "single",
        "title_zh": "试次间相位一致性图（ITC）",
        "title_en": "Inter-Trial Phase Coherence (ITC)",
        "desc_zh": "展示 `C3` 导联左手运动想象的试次间相位锁定值（`0–1` 顺序色标），区分相位锁定诱发成分与非相位锁定诱导振荡。",
        "desc_en": "Inter-Trial Coherence (`0–1` sequential colormap) at `C3` during Left MI, separating phase-locked evoked responses from induced oscillatory activity.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (itc_left @ C3)",
    },
    {
        "id": "12",
        "chapter": "ch03",
        "script": "12_tfr_psd.py",
        "api": "bp.tfr.plot(..., kind='psd')",
        "layout": "single",
        "title_zh": "功率谱密度曲线与频段阴影",
        "title_en": "Power Spectral Density with Band Shading",
        "desc_zh": "对比枕区（`O1`/`Oz`/`O2` 均值）闭眼与睁眼静息态功率谱（跨 4 名被试 SEM 带），通过 `bands=True` 标注经典频段并突出 10 Hz Alpha 峰。",
        "desc_en": "Compares occipital (`O1`/`Oz`/`O2`) Eyes-Closed vs Eyes-Open PSD with across-subject SEM bands and canonical band shading (`bands=True`), highlighting the 10 Hz alpha peak.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (psd_ec, psd_eo @ O1/Oz/O2)",
    },
    {
        "id": "13",
        "chapter": "ch03",
        "script": "13_tfr_joint.py",
        "api": "bp.tfr.joint(...)",
        "layout": "double",
        "title_zh": "时频-地形图联合图",
        "title_en": "Joint TFR + Scalp Topomap Callouts",
        "desc_zh": "在 5 导联运动皮层 TFR 主图上方通过 `timefreqs=[(0.5, 10.0), (1.2, 18.0)]` 自动提取 Mu 与 Beta 窗口的头皮空间分布并绘制联动框线。",
        "desc_en": "Links a 5-channel motor-strip TFR spectrogram to scalp topomap callouts at `timefreqs=[(0.5, 10.0), (1.2, 18.0)]` (Mu and Beta windows).",
        "dataset": "PhysioNet EEGBCI v1.0.0 (5-ch AverageTFRArray)",
    },
    {
        "id": "14",
        "chapter": "ch03",
        "script": "14_tfr_topo_grid.py",
        "api": "bp.tfr.topo_grid(...)",
        "layout": "double",
        "title_zh": "头皮拓扑时频网格图",
        "title_en": "Scalp Topographic TFR Grid",
        "desc_zh": "将运动皮层 5 个导联（`C3`, `Cz`, `C4`, `CP3`, `CP4`）的时频功率谱按电极实际位置排布，直观对比左右半球 ERD 偏侧化。",
        "desc_en": "Places 5 motor-strip TFR spectrograms at their scalp coordinates to compare left vs right hemisphere ERD lateralization directly.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (5-ch AverageTFRArray)",
    },
    # Chapter 04: bp.microstate
    {
        "id": "15",
        "chapter": "ch04",
        "script": "15_microstate_gfp.py",
        "api": "bp.microstate.plot(..., kind='gfp')",
        "layout": "single",
        "title_zh": "微状态 GFP 曲线与状态回填分割",
        "title_en": "Microstate GFP Curve with Backfitted Segmentation",
        "desc_zh": "基于 64 导联闭眼静息态 EEG 与 4 个真实模板执行 `backfit`（含最小持续时间平滑），在全局场功率曲线下方按状态着色彩带。",
        "desc_en": "Backfits four canonical templates onto 64-channel Eyes-Closed EEG with temporal smoothing and shades the Global Field Power curve by active microstate.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (ms_ec, ms_templates)",
    },
    {
        "id": "16",
        "chapter": "ch04",
        "script": "16_microstate_butterfly.py",
        "api": "bp.microstate.plot(..., kind='butterfly')",
        "layout": "single",
        "title_zh": "64 导联 EEG 蝶形叠加图",
        "title_en": "64-Channel EEG Butterfly Trace",
        "desc_zh": "同步叠加 64 导联闭眼静息态脑电微伏波形，清晰显示包络起伏、全局同步节律与高幅值瞬间（GFP 峰值）。",
        "desc_en": "Superimposes all 64 Eyes-Closed EEG channels in microvolts to visualize global amplitude envelopes and synchronous alpha oscillations.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (ms_ec, 64 ch x 129 samples)",
    },
    {
        "id": "17",
        "chapter": "ch04",
        "script": "17_microstate_occupancy.py",
        "api": "bp.microstate.plot(..., kind='occupancy')",
        "layout": "single",
        "title_zh": "微状态时间占比柱状图",
        "title_en": "Microstate Fractional Occupancy",
        "desc_zh": "统计回填后微状态序列 `S1–S4` 的时间覆盖比例（Fractional Occupancy），采用与 GFP 彩带一致的离散状态色板。",
        "desc_en": "Summarizes fractional coverage across backfitted microstates `S1–S4` using the same categorical state palette as the GFP segmentation.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (backfitted ms_ec labels)",
    },
    {
        "id": "18",
        "chapter": "ch04",
        "script": "18_microstate_transitions.py",
        "api": "bp.microstate.plot(..., kind='transitions')",
        "layout": "single",
        "title_zh": "微状态转移概率矩阵",
        "title_en": "Microstate Transition Probability Matrix",
        "desc_zh": "计算并可视化微状态 `S1–S4` 之间的一阶马尔可夫转移概率热图，展示主导切换路径与状态稳定性。",
        "desc_en": "Computes and displays the first-order Markov transition probability heatmap across microstates `S1–S4`.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (backfitted ms_ec labels)",
    },
    {
        "id": "19",
        "chapter": "ch04",
        "script": "19_microstate_ribbon.py",
        "api": "bp.microstate.plot(..., kind='ribbon')",
        "layout": "single",
        "title_zh": "微状态时序色带图",
        "title_en": "Microstate Sequence Ribbon",
        "desc_zh": "将一维离散微状态标签序列沿时间轴渲染为紧凑水平色带（等价于 `kind='sequence'`）。严格遵循 `validate_qa=True` 硬门禁，不绕过 QA 检查。",
        "desc_en": "Renders a 1-D discrete microstate label sequence as a compact horizontal state ribbon (alias `kind='sequence'`) under strict `validate_qa=True` gating.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (backfitted ms_ec labels)",
    },
    # Chapter 05: bp.decoding
    {
        "id": "20",
        "chapter": "ch05",
        "script": "20_decoding_timecourse.py",
        "api": "bp.decoding.plot(..., kind='timecourse')",
        "layout": "single",
        "title_zh": "时间分辨 MVPA 解码曲线",
        "title_en": "Time-Resolved MVPA Decoding Timecourse",
        "desc_zh": "绘制左手与右手运动想象的时间分辨 ROC-AUC 解码准确率曲线（4 名被试均值 ± SEM），并以虚线标出 `chance=0.5` 随机基线。",
        "desc_en": "Plots time-resolved Left vs Right MI ROC-AUC decoding performance (N=4 mean ± SEM) against the `chance=0.5` baseline.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (decoding_scores, 4 x 40)",
    },
    {
        "id": "21",
        "chapter": "ch05",
        "script": "21_decoding_generalization.py",
        "api": "bp.decoding.plot(..., kind='generalization')",
        "layout": "single",
        "title_zh": "时间泛化矩阵（TGM）",
        "title_en": "Temporal Generalization Matrix (TGM)",
        "desc_zh": "以训练时间 × 测试时间二维热图展示跨时刻分类器泛化性能（`chance=0.5` 为发散色标中心），区分瞬态链式表征与持续稳态表征。",
        "desc_en": "Train-time by test-time 2-D generalization heatmap centered at `chance=0.5` to distinguish transient diagonal chains from sustained neural codes.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (decoding_gen, 4 x 40 x 40)",
    },
    # Chapter 06: bp.stats
    {
        "id": "22",
        "chapter": "ch06",
        "script": "22_stats_cluster.py",
        "api": "bp.stats.plot(..., kind='cluster')",
        "layout": "double",
        "title_zh": "聚类置换检验导联×时间光栅图",
        "title_en": "Cluster-Permutation Channel × Time Raster",
        "desc_zh": "展示 12 个运动皮层导联的真实聚类置换检验 t 值热图，并通过 `sig_mask=pvals < 0.05` 叠加显著聚类轮廓边界。",
        "desc_en": "Displays real 12-channel motor-imagery cluster-permutation t-values with significant cluster boundaries highlighted via `sig_mask=pvals < 0.05`.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (cluster_tvals, cluster_pvals)",
    },
    {
        "id": "23",
        "chapter": "ch06",
        "script": "23_stats_cluster_topomap.py",
        "api": "bp.stats.cluster_topomap(...)",
        "layout": "double",
        "title_zh": "聚类置换显著性头皮地形图",
        "title_en": "Cluster-Permutation Scalp Topomap Series",
        "desc_zh": "将 12 导联聚类置换 t 值按时间窗 `[(0.10, 0.25), (0.25, 0.40), (0.40, 0.55)]` s 投影至头皮地形图，并用显著标记突出通过 `p < 0.05` 检验的电极。",
        "desc_en": "Projects 12-channel cluster-permutation t-values onto scalp topomaps across three latency windows, marking electrodes passing `p < 0.05`.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (cluster_tvals, cluster_pvals, 12 ch)",
    },
    {
        "id": "24",
        "chapter": "ch06",
        "script": "24_stats_paired.py",
        "api": "bp.stats.plot(..., kind='paired')",
        "layout": "single",
        "title_zh": "配对条件斜率对比图",
        "title_en": "Paired Condition Slopegraph",
        "desc_zh": "展示 4 名真实被试从睁眼（Eyes Open）到闭眼（Eyes Closed）的枕区 Alpha 功率配对变化连线，直观呈现一致的个体级 Berger 效应。",
        "desc_en": "Connects individual subject occipital alpha power from Eyes Open to Eyes Closed (N=4), demonstrating consistent within-subject Berger effects.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (subj_alpha_eo_db, subj_alpha_ec_db)",
    },
    {
        "id": "25",
        "chapter": "ch06",
        "script": "25_stats_scatter.py",
        "api": "bp.stats.plot(..., kind='scatter')",
        "layout": "single",
        "title_zh": "相关性散点与回归拟合图",
        "title_en": "Correlation Scatter with Regression Fit",
        "desc_zh": "绘制 64 个真实 EEG 电极上睁眼与闭眼 Alpha 功率（dB）的散点相关性、线性回归线及置信带，揭示全脑空间基线一致性。",
        "desc_en": "Plots 64-channel Eyes-Open vs Eyes-Closed alpha power (dB) with linear regression fit and confidence band.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch EC/EO alpha dB)",
    },
    {
        "id": "26",
        "chapter": "ch06",
        "script": "26_stats_forest.py",
        "api": "bp.stats.plot(..., kind='forest')",
        "layout": "single",
        "title_zh": "多频段效应量森林图",
        "title_en": "Multi-Band Effect-Size Forest Plot",
        "desc_zh": "以点估计 + 95% 置信区间展示 5 个经典脑电频段（Delta 至 High Beta）的闭眼减睁眼功率差效应量（基于 64 导联实测数据）。",
        "desc_en": "Displays point estimates and 95% CIs of Eyes-Closed minus Eyes-Open power differences across five canonical EEG bands (64 channels).",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch 5-band EC − EO dB)",
    },
    {
        "id": "27",
        "chapter": "ch06",
        "script": "27_stats_conn_matrix.py",
        "api": "bp.stats.plot(..., kind='conn')",
        "layout": "single",
        "title_zh": "功能连接矩阵热图",
        "title_en": "Functional Connectivity Matrix Heatmap",
        "desc_zh": "以对称矩阵热图呈现 8 个核心皮层 ROI 的真实脑电功能连接强度（等价于 `kind='matrix'`），配以精确数值色标。",
        "desc_en": "Symmetric heatmap of real 8-ROI EEG functional connectivity (`kind='conn'` / `'matrix'`) with calibrated color scale.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (conn_matrix, 8 x 8 ROIs)",
    },
    {
        "id": "28",
        "chapter": "ch06",
        "script": "28_stats_conn_circle.py",
        "api": "bp.stats.plot(..., kind='circle')",
        "layout": "single",
        "title_zh": "环形功能连接图",
        "title_en": "Circular Functional Connectivity Graph",
        "desc_zh": "将 8-ROI 功能连接矩阵映射为环形弦图（Circular Graph），弧线粗细与颜色编码节点间耦合强度，突出跨半球与前后脑连接骨干。",
        "desc_en": "Maps the 8-ROI connectivity matrix onto a circular chord graph where arc color and weight encode inter-regional coupling strength.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (conn_matrix, 8 x 8 ROIs)",
    },
    # Chapter 07: bp.source
    {
        "id": "29",
        "chapter": "ch07",
        "script": "29_source_envelope.py",
        "api": "bp.source.plot(..., kind='envelope')",
        "layout": "single",
        "title_zh": "源空间激活包络曲线",
        "title_en": "Source-Space Activation Envelope",
        "desc_zh": "聚合 6 个真实皮层 ROI 的源空间时间序列，绘制总体均值与上下包络范围，概括全脑源活动的时间动力学。",
        "desc_en": "Aggregates 6 real cortical ROI source timecourses into an overall mean and min–max envelope summarizing global source dynamics.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (source_roi_tc, 6 ROIs)",
    },
    {
        "id": "30",
        "chapter": "ch07",
        "script": "30_source_traces.py",
        "api": "bp.source.plot(..., kind='traces')",
        "layout": "single",
        "title_zh": "源空间多 ROI 独立时程曲线",
        "title_en": "Source-Space Multi-ROI Time-Course Traces",
        "desc_zh": "分别绘制 6 个皮层 ROI 的源重建时间进程（等价于 `kind='timecourse'`），便于比较不同脑区的激活潜伏期与峰值幅度。",
        "desc_en": "Plots individual source-reconstructed timecourses for 6 cortical ROIs (alias `kind='timecourse'`) to compare regional latencies and amplitudes.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (source_roi_tc, 6 ROIs)",
    },
    {
        "id": "31",
        "chapter": "ch07",
        "script": "31_source_neuro_map.py",
        "api": "bp.source.plot(..., kind='neuro_map')",
        "layout": "single",
        "title_zh": "神经影像单平面切片图",
        "title_en": "Volumetric Neuroimaging Axial Slice",
        "desc_zh": "基于 Nilearn 内置真实人类运动任务 Z 统计体数据（`load_sample_motor_activation_image`），提取轴位切片并按 `threshold=2.5` 阈值化渲染。",
        "desc_en": "Renders an axial slice (`axis=2`, `threshold=2.5`) from Nilearn's real human motor-task Z-stat NIfTI volume.",
        "dataset": "Nilearn load_sample_motor_activation_image() (53x63x46)",
    },
    {
        "id": "32",
        "chapter": "ch07",
        "script": "32_source_ortho.py",
        "api": "bp.source.plot(..., kind='ortho')",
        "layout": "double",
        "title_zh": "三平面正交神经影像图（MNI152）",
        "title_en": "3-Plane Orthogonal Slices on MNI152",
        "desc_zh": "将真实运动任务激活图（`|Z| > 3.0`）叠加在 MNI152 2 mm 标准解剖模板上，同步呈现矢状面、冠状面与轴位面三正交切面。",
        "desc_en": "Overlays real motor activation (`|Z| > 3.0`) onto the ICBM MNI152 2 mm template across sagittal, coronal, and axial orthogonal planes.",
        "dataset": "Nilearn MNI152 (2 mm) + Motor Activation Image",
    },
    {
        "id": "33",
        "chapter": "ch07",
        "script": "33_source_glass_brain.py",
        "api": "bp.source.plot(..., kind='glass_brain')",
        "layout": "double",
        "title_zh": "玻璃脑最大强度投影图",
        "title_en": "Glass-Brain Maximum-Intensity Projection",
        "desc_zh": "以半透明解剖轮廓玻璃脑呈现全脑运动任务激活的最大强度投影（`|Z| > 3.0`），无需选择单一层面即可全局定位显著激活簇。",
        "desc_en": "Projects whole-brain motor activation (`|Z| > 3.0`) onto a transparent glass brain for slice-free global localization of peak clusters.",
        "dataset": "Nilearn load_sample_motor_activation_image() (53x63x46)",
    },
    {
        "id": "34",
        "chapter": "ch07",
        "script": "34_source_cortical_3d.py",
        "api": "bp.source.cortical(...)",
        "layout": "double",
        "title_zh": "3-D 皮层表面源分布图",
        "title_en": "3-D Cortical Surface Source Map",
        "desc_zh": "调用 `bp.source.cortical()`（`kind='3d'`）将源估计投射到 `fsaverage` 三维皮层网格；依赖 `pyvista` + `fsaverage` + 离屏 OpenGL/Xvfb 环境。",
        "desc_en": "Projects a source estimate onto the 3-D `fsaverage` cortical surface via `bp.source.cortical()` (`kind='3d'`); requires `pyvista`, `fsaverage`, and headless OpenGL/Xvfb.",
        "dataset": "PhysioNet EEGBCI v1.0.0 + MNE fsaverage (requires pyvista)",
    },
    # Chapter 08: bp.behavior
    {
        "id": "35",
        "chapter": "ch08",
        "script": "35_behavior_raincloud.py",
        "api": "bp.behavior.plot(..., kind='raincloud')",
        "layout": "single",
        "title_zh": "云雨分布图（Raincloud）",
        "title_en": "Raincloud Distribution Plot",
        "desc_zh": "融合半小提琴核密度、箱线四分位与原始 64 导联散点，完整呈现闭眼与睁眼条件下 Alpha 功率（dB）的分布形态与离散度。",
        "desc_en": "Combines half-violin density, box quartiles, and raw 64-channel observations to compare Eyes-Closed vs Eyes-Open alpha power (dB).",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch EC/EO alpha dB)",
    },
    {
        "id": "36",
        "chapter": "ch08",
        "script": "36_behavior_box.py",
        "api": "bp.behavior.plot(..., kind='box')",
        "layout": "single",
        "title_zh": "脑区分组箱线图",
        "title_en": "Regional Boxplot",
        "desc_zh": "按额叶、中央、顶叶、枕叶四个解剖脑区分组展示 64 导联闭眼 Alpha 功率的中位数、四分位距与单个电极分布。",
        "desc_en": "Groups 64-channel Eyes-Closed alpha power across Frontal, Central, Parietal, and Occipital scalp regions with quartiles and channel points.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch EC alpha dB by region)",
    },
    {
        "id": "37",
        "chapter": "ch08",
        "script": "37_behavior_violin.py",
        "api": "bp.behavior.plot(..., kind='violin')",
        "layout": "single",
        "title_zh": "小提琴核密度分布图",
        "title_en": "Violin Density Plot",
        "desc_zh": "以对称核密度曲线对比闭眼与睁眼 64 导联 Alpha 功率分布，清晰凸显闭眼条件整体右移及尾部形态。",
        "desc_en": "Symmetric kernel density comparison of 64-channel Eyes-Closed vs Eyes-Open alpha power highlighting distribution shifts and tails.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch EC/EO alpha dB)",
    },
    {
        "id": "38",
        "chapter": "ch08",
        "script": "38_behavior_bar.py",
        "api": "bp.behavior.plot(..., kind='bar')",
        "layout": "single",
        "title_zh": "均值 ± SEM 柱状图",
        "title_en": "Mean ± SEM Bar Chart",
        "desc_zh": "展示四大头皮脑区的闭眼减睁眼 Alpha 差异均值与标准误，并叠加原始电极点以符合现代出版规范（杜绝纯柱状图遮蔽分布）。",
        "desc_en": "Shows regional mean ± SEM of EC − EO alpha power differences overlaid with individual channel points per modern reporting standards.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch Berger effect by region)",
    },
    {
        "id": "39",
        "chapter": "ch08",
        "script": "39_behavior_ecdf.py",
        "api": "bp.behavior.plot(..., kind='ecdf')",
        "layout": "single",
        "title_zh": "经验累积分布函数（ECDF）",
        "title_en": "Empirical Cumulative Distribution (ECDF)",
        "desc_zh": "无需选择直方图分箱宽度，精确绘制闭眼与睁眼 64 导联 Alpha 功率的经验累积分布阶梯曲线（等价于 `kind='distribution'`）。",
        "desc_en": "Bin-free empirical cumulative distribution curves comparing Eyes-Closed and Eyes-Open 64-channel alpha power (alias `kind='distribution'`).",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch EC/EO alpha dB)",
    },
    {
        "id": "40",
        "chapter": "ch08",
        "script": "40_behavior_hist.py",
        "api": "bp.behavior.plot(..., kind='hist')",
        "layout": "single",
        "title_zh": "直方图与核密度叠加",
        "title_en": "Histogram with KDE Overlay",
        "desc_zh": "展示全脑 64 导联 Berger 效应（`EC − EO` Alpha 差值 dB）的频数直方图与平滑核密度曲线，便于直观判断偏度与峰度。",
        "desc_en": "Histogram and smooth KDE overlay of 64-channel Berger effect (`EC − EO` alpha dB) for quick skewness and modality inspection.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch alpha_diff_db)",
    },
    {
        "id": "41",
        "chapter": "ch08",
        "script": "41_behavior_qq.py",
        "api": "bp.behavior.plot(..., kind='qq')",
        "layout": "single",
        "title_zh": "正态 Q-Q 诊断图",
        "title_en": "Normal Q-Q Diagnostic Plot",
        "desc_zh": "将 64 导联 Berger 效应样本分位数与理论正态分位数对照，辅助检验参数统计前提（正态性与极端值偏离）。",
        "desc_en": "Compares 64-channel Berger effect sample quantiles against theoretical normal quantiles to diagnose parametric test assumptions.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch alpha_diff_db)",
    },
    {
        "id": "42",
        "chapter": "ch08",
        "script": "42_behavior_grammar.py",
        "api": "bp.behavior.plot(..., kind='grammar')",
        "layout": "single",
        "title_zh": "图形语法分组散点图",
        "title_en": "Grammar-of-Graphics Grouped Scatter",
        "desc_zh": "通过声明式 `x`/`y`/`hue`/`geom='point'` 接口映射 64 导联闭眼 Alpha 与 Beta 功率关系，并按头皮解剖脑区自动着色与生成图例。",
        "desc_en": "Declarative `x`/`y`/`hue`/`geom='point'` mapping of 64-channel Eyes-Closed alpha vs beta power colored by anatomical scalp region.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (64-ch alpha_ec_db vs beta_ec_db)",
    },
    # Chapter 09: bp.ica
    {
        "id": "43",
        "chapter": "ch09",
        "script": "43_ica_components.py",
        "api": "bp.ica.components(...)",
        "layout": "double",
        "title_zh": "ICA 成分头皮地形图网格",
        "title_en": "ICA Component Scalp Topomap Grid",
        "desc_zh": "对真实 EEGBCI 64 导联分段脑电执行确定性 FastICA 分解，在统一 house style 下以 2×4 网格展示 `IC000–IC007` 空间权重地形图。",
        "desc_en": "Deterministic FastICA fitted on real 64-channel EEGBCI epochs, displaying `IC000–IC007` spatial component topographies in a 2×4 house-style grid.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (12 real 64-ch epochs -> FastICA)",
    },
    {
        "id": "44",
        "chapter": "ch09",
        "script": "44_ica_properties.py",
        "api": "bp.ica.properties(...)",
        "layout": "double",
        "title_zh": "ICA 单成分四联诊断页",
        "title_en": "ICA Four-Panel Component Property Sheet",
        "desc_zh": "通过 `bp.mosaic` 组合 `IC000` 的头皮空间拓扑、试次影像图、功率谱与试次方差四面板诊断视图，用于伪迹识别与成分质检。",
        "desc_en": "Four-panel `IC000` diagnostic sheet (topomap, epoch image, PSD, trial variance) composed via `bp.mosaic` for artifact triage.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (12 real 64-ch epochs -> FastICA IC000)",
    },
    # Chapter 10: bp.mosaic & bp.ppt
    {
        "id": "45",
        "chapter": "ch10",
        "script": "45_mosaic_multi_panel.py",
        "api": "bp.mosaic.mosaic(...)",
        "layout": "double",
        "title_zh": "论文级多面板拼版图（Mosaic）",
        "title_en": "Publication Multi-Panel Mosaic Figure",
        "desc_zh": "使用二维布局声明 `[['erp', 'topo'], ['psd', 'psd']]` 将 ERP 波形、Alpha 差值地形图与枕区 PSD 无缝拼装为单幅双栏主图，并自动标注 A/B/C 面板标签。",
        "desc_en": "Composes ERP waveform, alpha-difference topomap, and occipital PSD into one double-column publication figure via `[['erp', 'topo'], ['psd', 'psd']]` with automatic A/B/C panel labels.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (ERP + Topo + PSD)",
    },
    {
        "id": "46",
        "chapter": "ch10",
        "script": "46_mosaic_subfig_grid.py",
        "api": "bp.mosaic.subfig_grid(...)",
        "layout": "double",
        "title_zh": "独立子图网格拼版（SubFigure Grid）",
        "title_en": "Independent SubFigure Grid Composition",
        "desc_zh": "利用 `subfig_grid(1, 2)` 为带独立色条的 TFR 功率谱图（A）与 MVPA 解码曲线（B）分配隔离 `SubFigure` 容器，彻底避免色条挤压与布局冲突。",
        "desc_en": "Allocates isolated `SubFigure` containers for a colorbar-bearing TFR spectrogram (A) and MVPA decoding curve (B) via `subfig_grid(1, 2)`.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (TFR C4 + Decoding AUC)",
    },
    {
        "id": "47",
        "chapter": "ch10",
        "script": "47_ppt_light_slide.py",
        "api": "bp.ppt.ppt_context(transparent=False)",
        "layout": "double",
        "title_zh": "浅色学术汇报幻灯片图（PPT）",
        "title_en": "Light-Theme Presentation Slide Figure (PPT)",
        "desc_zh": "通过 `bp.ppt.ppt_context(size='widescreen')` 启用 Strategy B 动态字号缩放与 `declutter_axes()` 刻度精简，生成适配 16:9 学术汇报的清晰宽幅波形图。",
        "desc_en": "Uses `bp.ppt.ppt_context(size='widescreen')` with Strategy B typography scaling and `declutter_axes()` tick pruning for crisp 16:9 slides.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (ev_left, ev_right @ Cz)",
    },
    {
        "id": "48",
        "chapter": "ch10",
        "script": "48_ppt_dark_slide.py",
        "api": "bp.ppt.ppt_context(dark_slide=True)",
        "layout": "double",
        "title_zh": "深海蓝暗底学术幻灯片图（Dark Slide）",
        "title_en": "Dark-Navy Presentation Slide Figure (Dark Slide)",
        "desc_zh": "启用 `dark_slide=True` 并显式设置 `plt.rcParams['savefig.facecolor'] = '#0F172A'`，确保导出 PNG 保留深海蓝画布与高对比浅色坐标轴。",
        "desc_en": "Enables `dark_slide=True` with explicit `plt.rcParams['savefig.facecolor'] = '#0F172A'` so exported PNGs preserve the dark navy canvas and light ink.",
        "dataset": "PhysioNet EEGBCI v1.0.0 (psd_ec, psd_eo @ O1/Oz/O2)",
    },
]


def _git_short_sha() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def _sanitize_error(raw: str) -> str:
    """Replace absolute local/temp paths with repo-relative placeholders and return concise reason."""
    text = raw.strip()
    if not text:
        return "Unknown error (no stderr output)."
    repo_str = str(REPO_ROOT)
    text = text.replace(repo_str + "/", "").replace(repo_str, ".")
    text = re.sub(r"/tmp/[^\s'\"\\)]+", "<temp-path>", text)
    text = re.sub(r"/app/[^\s'\"\\)]+", "<workspace-path>", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    # Pick the last exception line (and preceding cause if helpful)
    for ln in reversed(lines):
        if any(
            tok in ln
            for tok in (
                "Error:",
                "Exception:",
                "QA",
                "empty_data_panel",
                "pyvista",
                "ModuleNotFoundError",
                "RuntimeError",
            )
        ):
            return ln[:420]
    return lines[-1][:420]


def run_all(only_ids: set[str] | None = None) -> dict[str, Any]:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_DIR.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    entries: list[dict[str, Any]] = []
    ok_count = 0
    unrendered_count = 0

    for spec in FIGURE_SPECS:
        fid = spec["id"]
        if only_ids and fid not in only_ids:
            continue
        script_path = SCRIPTS_DIR / spec["script"]
        png_path = FIGURES_DIR / f"{script_path.stem}.png"
        if png_path.exists():
            png_path.unlink()

        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script_path), str(png_path)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        elapsed = round(time.perf_counter() - t0, 2)

        entry = dict(spec)
        entry["script_rel"] = f"docs/atlas/scripts/{spec['script']}"
        entry["png_rel"] = f"docs/atlas/figures/{script_path.stem}.png"
        entry["elapsed_s"] = elapsed

        if (
            proc.returncode == 0
            and png_path.is_file()
            and png_path.stat().st_size > 0
        ):
            with Image.open(png_path) as im:
                w_px, h_px = im.size
            entry["status"] = "ok"
            entry["width_px"] = int(w_px)
            entry["height_px"] = int(h_px)
            entry["size_kb"] = round(png_path.stat().st_size / 1024.0, 1)
            entry["error"] = None
            ok_count += 1
            print(
                f"  [OK]  {fid} {spec['script']:32s} {w_px}x{h_px} ({entry['size_kb']} KB, {elapsed}s)"
            )
        else:
            err_msg = _sanitize_error(proc.stderr or proc.stdout)
            entry["status"] = "unrendered"
            entry["width_px"] = 0
            entry["height_px"] = 0
            entry["size_kb"] = 0.0
            entry["error"] = err_msg
            unrendered_count += 1
            print(f"  [UNR] {fid} {spec['script']:32s} -> {err_msg}")

        entries.append(entry)

    import brainplot as bp

    catalog = {
        "repo": "lehu20001216-cpu/brain-plot",
        "version": f"v{bp.__version__}",
        "commit_sha": _git_short_sha(),
        "build_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "total": len(entries),
        "rendered": ok_count,
        "unrendered": unrendered_count,
        "chapters": CHAPTERS,
        "figures": entries,
    }
    CATALOG_PATH.write_text(
        json.dumps(catalog, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"\nCatalog written to {CATALOG_PATH.relative_to(REPO_ROOT)}: {ok_count}/{len(entries)} rendered, {unrendered_count} unrendered."
    )
    return catalog


if __name__ == "__main__":
    ids = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    run_all(only_ids=ids)
