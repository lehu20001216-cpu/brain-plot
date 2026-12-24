# 带队指南（接替 Claude 指挥 Helium 的人读）

这份写长期不变的做法。眼下做到哪，看同目录 `HANDOFF.md`。

## 分工（用户 12-23 定，原话「你来当领导 helium当小弟来干活」）

- 你：写任务说明、核对、修小问题、提交、向用户汇报。Helium：写代码和页面。
- 派活只走 T3 `delegate_task`：模型 `gemini-helium`，`options` 里写 `thought_level: medium`（不是 `reasoningEffort`）。升档要用户点名。
- 接着改同一批东西，用 `t3_thread_send` 发到原来的 Helium 线程（线程号在 HANDOFF）；它会返回新的 taskId。做完会自动叫醒你，不要轮询。
- 额度没了先换别的 antigravity 号（`orchestrator_capabilities` 查 helium），都没有才派 pi。
- 两个 Helium 同时干活必须各用一个 worktree。
- 不套 dm 项目的「出题、验收、report.json」流程（用户明说那是 dm 的）。

## 任务说明怎么写

样子参考 `../api-usability/BRIEF-PAGES-A2.md`。每条写清：文件和行号、现在是什么、要变成什么、怎么证明。固定写上：

- 只改点名的文件；不提交、不碰 git 索引、不改 `tests/baseline/`、不跑全量。
- 库里的改动先写会失败的测试再改。
- 交回前关掉所有后台命令。
- 交总览图，写全路径。

## 核对时必查（都是真出过的错）

- **省上下文**：先看 `git diff --stat`，再按文件看 diff，不整文件 `cat`。
- **不信「随机噪声」「环境问题」这类解释**，自己把失败的测试单独跑一遍。B 组说是噪声的那条是真回归。
- **自己打开图看**，不只看它的描述。A 组报告「标签已修」，图上标签却压在色条上。
- 数字自己重算：N170 窗口、统计检验、坐标。体源插值坐标错过几毫米，报告里没提。
- 示例页不许让用户碰下划线开头的私有属性，不许事后改坐标轴文字来绕过缺的参数（应该给函数补参数）。
- 改了参数或 docstring 要 `python scripts/build_stubs.py`，否则提交钩子拦下。
- 提交后看 `git log -1`；用 grep 管道包着的 commit 命令会掩盖失败。

## 环境

- 仓库 `C:/dev/bp-aes`，分支 `aesthetic-v6`。跑测试、脚本或建网站直接用包装脚本：
  `bash /c/dev/bp-aes/docs/review/aesthetic-v6/tools/run.sh <命令>`（自动加载 `env.sh` 并设置 `PYTHONPATH=C:/dev/bp-aes`、`PYTHONIOENCODING=utf-8`）。
- **`git commit` 不能走 `run.sh`**，因为提交钩子要求 `unset PYTHONPATH`。提交加全量：`bash docs/review/aesthetic-v6/tools/commit_and_full.sh <提交说明文件>`，放后台跑。
- 看某几页的图：`python docs/review/aesthetic-v6/tools/render_pages.py <输出目录> tfr/tfr source/slice`。
- 建网站：`python -m sphinx -W --keep-going -E -b html docs/manual docs/_build/html`。
- 重做基准图：`python tests/test_figure_baselines.py`，会整批覆盖；之后 `git status` 里每张变了的图都要看过。
- MNE 旧版本：`C:/dev/mne-envs/mne-1.7.0`、`C:/dev/mne-envs/mne-1.13.2`。1.7 是承诺支持的最低版本。
- 别碰的 worktree：`brain-plot`、`bp-base`、`bp-release`、`bp-signed`、`bp-theme`（只读）；宣传片目录也别碰。`bp-audit`、`bp-full` 是这个对话建的，收尾时清掉。

## 用户定过的规矩

- 全程中文，说人话；不用对号和箭头。没做完，汇报第一行写「未完全搞定（卡在：…）」；最后给一个用户两分钟能做的动作。
- 不推送，用户说「推」才推。本地提交不用问。删分支、reset、force 先问。不用 stash。
- 测试攒一批改完再跑一次全量，中途只跑相关文件；不要干等，接着推进。
- 给用户看的图只用 ERP CORE 真实数据，并写引用。
- 用户的 MNE 脚本只读，不外传，不写人名和被试信息；姓名、邮箱、项目信息不发给外部服务。
- 新建或改版的图要给用户看；已认可的图外观不许变，基准图负责盯。
- 审美规矩：`docs/rules.md`、`docs/adr/0001` 到 `0006`；更细的在 `C:/Users/ASUS/.claude/projects/D--2-dev-dm/memory/brainplot-*.md`。

## 已定的接口决定

- 同一概念的参数名跟 MNE；旧名保留，给 `FutureWarning`。
- 保留 `ax`、`size_mm`。时间轴显示毫秒，输入用秒。
- `waveform` 不写 `picks` 就报错；误差带默认不画；PSD 单位是 µV²。
- 只画图，不加统计和预处理；不为对齐去收 MNE 的全部参数。
- 3D 皮层图低端渐变透明，和 MNE 一致（用户 12-24 说「接受」）。
- N170 窗口 110–150 ms、P2 200–280 ms（Kappenman 2021 表 2；39 人数据核过，130–200 ms 差异不显著）。
