"""
微状态模板
==========

聚类先用别的软件做：MICROSTATELAB（EEGLAB 插件）、pycrostates（Python）或 Cartool。
"""

# %%
# 你的数据要长这样
# ----------------
#
# 一个数组，每行一个状态，每列一个电极；另外要有电极的名字和位置（``info``）。

import brainplot as bp

# 换成 MICROSTATELAB 存出来的 .set，模板就在里面
file = bp.load("face_templates.set")
templates = file.templates[4]  # 4 个状态的那一套
info = file.info

print(templates.shape)
print(info.ch_names[:5])
print(templates[:, :5].round(2))

# %%
# 列的顺序必须和 ``info.ch_names`` 一样。单位不影响图，颜色按最大值缩放。
#
# 画图
# ----

bp.microstate.templates(templates, info)

# %%
# 用 pycrostates 聚类的，模板在 ``cluster_centers_`` 里，``info`` 用聚类时那份数据的。

from pycrostates.cluster import ModKMeans
from pycrostates.io import ChData

evoked = bp.datasets.n170_average()["Face"].crop(0, 0.6)
fit = ModKMeans(n_clusters=4, random_state=0)
fit.fit(ChData(evoked.data, evoked.info), verbose="error")

bp.microstate.templates(fit.cluster_centers_, evoked.info)

# %%
# 只有一个数组（``.mat``、``.npy``、``.csv``），``info`` 从同一批电极的脑电文件里取::
#
#     info = bp.load("sub-01.set").info
#     bp.microstate.templates(templates, info)
#
# 最常见的错误
# ------------
#
# 电极顺序不对
#     **不会报错，图是错的。** 数组里没有电极名，程序看不出来。核对聚类软件里的电极列表 ``my_names`` 和
#     ``info.ch_names``，顺序不同就重排：``templates[:, [my_names.index(c) for c in info.ch_names]]``。
#
# ``centers must have shape (K, n_channels)``
#     行列反了就用 ``templates.T``。数目不同，多半是 ``info`` 里多了眼电或参考电极，只留聚类用过的（先 ``import mne``）：
#     ``info = mne.pick_info(info, [info.ch_names.index(c) for c in my_names])``。
#
# ``No electrode position for ...``
#     ``info`` 里没有电极位置，换一个带位置的文件取 ``info``。
#
# 红蓝和别人的图相反
#     聚类时忽略了极性（静息态的常规做法），正负号没有意义。翻转第 1 个：``templates[0] *= -1``。
#
# 3 到 6 个状态
# -------------
#
# 相似的图排在同一列，所以编号可能和上面不一样。

bp.microstate.templates(file)

# %%
# 和参考模板的相关
# ----------------

ms = bp.datasets.n170_microstates()
bp.microstate.templates(
    {"Face": ms["face"][4], "Car": ms["car"]},
    ms["info"],
    reference=ms["face"][4],
    correlation=True,
)

# %%
# 给状态起名字
# ------------

bp.microstate.templates(
    ms["face"][4],
    ms["info"],
    labels=["P1 and P2", "300–450 ms", "N170", "Late"],
)
