# HANDOFF · 2026-12-24 · 网页批次与交接改进已本地提交，待试看与推送

先读同目录 `LEAD-GUIDE.md`（分工、环境、核对要点、用户规矩）。工作目录 `C:/dev/bp-aes`，分支 `aesthetic-v6`，未推送。

## 现在
- 网页全图种批次已本地提交（`1c5b7a1`），包含 89 张核验后的新增/更新基准图，pre-commit 钩子全绿；Sphinx 严格构建零警告零报错（`docs/_build/html/index.html`）。
- 仓库换行符已通过 `.gitattributes` 统一为 LF 并单独提交（`06edaf2`），二进制文件不受影响。
- 已完成 5 条复盘改进并随本批提交：
  1. `AGENTS.md` 入口改指本文件，删除根目录旧 `HANDOFF.md`，`HANDOFF.md` 与 `LEAD-GUIDE.md` 纳入 git。
  2. `brainplot/_qa.py` 新增 `text_colorbar_overlap` 硬门禁检查，接入 `tests/test_figure_baselines.py`（复用已画图形，58 页全部通过无 QA 失败项）。
  3. `pyproject.toml` 对 `docs/figures` 与 `docs/quickstart` 开启 ruff `SLF001`（库内部代码不开启），现有示例页 0 违规。
  4. 新增 `docs/review/aesthetic-v6/tools/run.sh` 包装脚本并在 `LEAD-GUIDE.md` 补充省上下文与 `run.sh` 用法。
  5. `tests/test_datasets.py` 拆分 `test_source_dataset` 并补 `pytest.importorskip("nibabel")`，MNE 1.7.0 与 1.13.2 均 9 通过 1 跳过、`test_mne_parity.py` 全部通过。

## 下一步
1. 给用户试看 `C:/dev/bp-aes/docs/_build/html/index.html`，收集对接口和网站的意见。
2. 等用户确认后，清理临时 worktree `C:/dev/bp-audit`、`C:/dev/bp-full`（含未提交文件，删前先问）。
3. 等用户说「推」后推送分支 `aesthetic-v6`。

## 已知小问题（不挡提交）
- `stats.topomap` 第 2 张两个窗口相接；`source.cortex` 第 3 张阈值偏高，几乎没有激活；`connectogram` 在网页上字偏小。
- 体源 dSPM 的峰值落在脑干和小脑附近，不能当成 N170 的来源。
- 各条件坏电极不同时，微状态图只看第一个条件的。
- 眼动 8 页没有真实数据，只有参数；MEG 的 PSD 换算、64 电极 ERP 图没用真实数据看过。

## 等用户
- 说「推」才推送。
- 确认是否清理 `C:/dev/bp-audit` 和 `C:/dev/bp-full`。
- 在 Illustrator 里点选一张导出的 SVG，看文字和曲线能不能单独选中。
