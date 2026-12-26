# 0005 谁、哪一组、哪个条件：一张普通的表

日期：2026-12-23。用户批准。取代同一天的 `bp.study`（提交 `f4c02c7`），用户嫌它的逻辑看不懂，要求学 R。

## 背景
60 人分三组时，用户手工拼 `{"HC/Target": [...]}`；编号重复、顺序不同、缺条件都会不报错地画错。
`bp.load(文件夹)` 只读第一个人。

## 决定
- 数据是一张 pandas 表：`subject`、`group`、`condition`、`evoked`，每人每条件一行。由 `bp.read_evokeds` 拼，不要求用户先有表。
- 组别三种给法，结果相同：代码里 `groups={"HC": range(1, 23), ...}`；路径里 `"data/{group}/{subject}-ave.fif"`；文件
  `groups="participants.tsv"`（CSV、Excel、DataFrame 也行）。漏写、重复、对不上都报错并写出是谁；不要的人写 `exclude=[...]`。
- 画图用列名：`hue=` 管颜色，`split=` 管分面，和行为图同一套。筛选直接写列名：`condition="Target"`、
  `group=["HC", "AD"]`（同时定顺序）。
- 差异：`bp.difference(t, condition=("Target", "Standard"))`，返回同样格式的表。
- 误差带默认不画。`ci=0.95`（当时叫 `band="ci95"`）是普通的跨人误差；写了 `within="condition"` 才用组内误差（Cousineau–Morey，按组分别算）。
- 只有组内误差和差异会去掉缺条件的人，图注写出是谁。图注写每条线的 n。
- 电极、采样率不同，坏电极：报错写出是谁，不插补。
- 旧写法 `{"HC/Target": [...]}` 和内存里的 `{"HC": [Evoked, ...]}` 照样能用。

## 否掉的
- `bp.study` 对象和它的 `.only()`、`.difference()`：要多学一套东西，组间、组内由库暗中判断。
- 让用户写 `t.query("condition == 'Target'")`：太啰嗦。
- 从文件名猜组别：猜错看不出来。
- 装 TFR、微状态：每人的结果格式不统一；这些图照旧传每组的数组。

## 后果
- `bp.load` 读到多个人会报错。`paired` 里没有人出现两次时会报错。

## 2026-12-25 补充：不写也能画
- 不写 `hue=`、`split=` 时，同一个人有几个值的列（条件）管颜色，名叫 `group` 的列管分面。这不是从文件名猜组别：列是用户自己给的，
  选了什么会打印出来，没画出来的列也会写明。
- 图上不写 n；图注照旧写。
- 同一规则用到所有图：只有数据必填。`waveform_topomap` 自动只选一个时间窗（两个最突出的 GFP 峰里更高的那个），六张以内的地形图排在
  波形右边。
- 一次只能画一个条件的组合图，遇到多个条件时每个条件画一份，时刻和刻度相同；放不下一页时提醒，不平均。

## 2026-12-26 补充：`bp.load` 统一读取，返回 MNE 原生对象
- 取代上面「`bp.load` 读到多个人报错、群体由 `bp.read_evokeds` 读」的分工：`bp.load` 成为唯一的读取入口，只读不平均。
- 单人文件按文件内容返回 MNE 原生对象：连续数据 -> `Raw`，分段 -> `Epochs`，平均（含 ERPLAB `.erp`）-> `list[Evoked]`；MNE 无对应类型的分析产物（统计、微状态模板/分段、表格等）保留 `AnalysisBundle`。
- 多人目录、路径模板（如 `"data/{group}/{subject}.set"`）、BIDS 目录和 EEGLAB `.study` 由 `bp.load` 返回普通 pandas 表，按数据层级分别带 `raw`、`epochs` 或 `evoked` 列；混合层级报错并列出文件名。
- 新增 `bp.average(data)`：对带 `epochs` 列的表按人调用 `epochs.average(by_event_type=True)`，返回每人每条件一行、带 `evoked` 列的表。图函数不再在背后偷偷平均 `Epochs` 或 `epochs` 表。
- `bp.read_evokeds` 保留兼容性并发出 `DeprecationWarning`，指向 `bp.load` 与 `bp.average`。
