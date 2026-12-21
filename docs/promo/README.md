# brain-plot v5.0 60 秒发布宣传片（`docs/promo/`）

本目录包含 **brain-plot v5.0** 官方 60 秒中文发布宣传片的全部可复现源码与成品交付物，基于 [`Moh4696/cinematic-skill`](https://github.com/Moh4696/cinematic-skill)（Skia 连续画板镜头引擎）与真实公开神经科学数据集构建。

## 直接观看 / 下载成品

- 🎬 **1080p 中文字幕成片（MP4）**：[`out/brainplot_v5_promo_cn.mp4`](out/brainplot_v5_promo_cn.mp4)（1920×1080 · 30 fps · H.264 + 48 kHz 立体声 AAC · -15 LUFS）
- 📝 **中文字幕文件（SRT）**：[`out/brainplot_v5_promo_cn.srt`](out/brainplot_v5_promo_cn.srt)
- 🖼️ **4×4 关键帧总览图**：[`out/contact_sheet.jpg`](out/contact_sheet.jpg)
- 📜 **数据、字体与素材致谢**：[`credits.md`](credits.md)

![brain-plot v5.0 Promo Film Contact Sheet](out/contact_sheet.jpg)

## 五幕内容结构

| 幕次 | 主题 | 展示内容与真实 API |
| --- | --- | --- |
| **第一幕** | 痛点与定位 | BIDS / MNE / EEGLAB 格式割裂与手写 Matplotlib 调参痛点 → `brain-plot v5.0`「最后一公里」 |
| **第二幕** | 一份数据，双媒介直出 | `bp.load()` / `bp.plot()` 自动识别 64 导真实脑电；同数据一键切换 `180 mm 论文印刷 · brain-paper` 与 `16:9 深色 PPT · bp.ppt_context` |
| **第三幕** | 跨模态到投稿级 Figure 1 | `bp.erp.joint()`、`bp.ica.components()`、`bp.source.plot(kind='ortho')`、`bp.source.plot(kind='glass_brain')` 与 `bp.mosaic()` 一键拼装论文主图 |
| **第四幕** | 工程护城河 | 落盘硬质检门禁（`validate_qa=True`）、参考图双模式复刻（House / Fidelity）、纯 Python 库与 AI 技能双态解耦 |
| **第五幕** | 开源收束 | 只做真实组装 · 零导入副作用 · 600 DPI 离屏直出 · `github.com/lehu20001216-cpu/brain-plot`（MIT） |

## 一键复现构建

### 1. 环境依赖

- 系统工具：`ffmpeg`、`ffprobe`、`patch`、`Noto Sans CJK SC` / `Noto Serif CJK SC` 字体（Ubuntu/Debian 可通过 `sudo apt-get install -y ffmpeg fonts-noto-cjk` 安装）
- Python 依赖：

```bash
pip install -e ".[eeglab,neuro]" skia-python edge-tts pillow scipy numpy
```

### 2. 运行端到端构建脚本

```bash
bash docs/promo/build_promo.sh
```

脚本将自动完成：
1. 拉取 `Moh4696/cinematic-skill` 至 `/tmp/cinematic-skill` 并应用 [`cinematic_cjk_patch.diff`](cinematic_cjk_patch.diff)；
2. 运行 [`generate_v5_assets.py`](generate_v5_assets.py) 生成 7 张真实公开数据且通过 `validate_qa=True` 硬质检门禁的图件；
3. 运行 [`synth_voice.py`](synth_voice.py) 通过 `edge-tts`（`zh-CN-YunxiNeural`）合成 5 幕配音，并切分对齐、合成程序化音效、混音至 `-15 LUFS`；
4. 渲染 1080p 干净母带并烧录中文干净字幕，导出 `out/brainplot_v5_promo_cn.mp4`、`out/brainplot_v5_promo_cn.srt` 与 `out/contact_sheet.jpg`。

构建完成后可清理临时构建目录 `rm -rf docs/promo/_build`。
