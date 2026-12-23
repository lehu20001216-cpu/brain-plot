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
- 误差带默认不画。`band="ci95"` 是普通的跨人误差；写了 `within="condition"` 才用组内误差（Cousineau–Morey，按组分别算）。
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
