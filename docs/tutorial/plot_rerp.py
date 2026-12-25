"""
单试次回归（rERP）
==================

单试次回归在每个电极、每个时间点上跨试次做线性回归。拟合模型是你在 MNE 里做的分析
（:func:`mne.stats.linear_regression`）；brainplot 只负责把回归系数画出来。

.. note::

   ``bp.datasets.n170_trials()`` 只有 1 个人（73 个正确看脸试次），不能推论到群体。
"""

# %%
# 在 MNE 里拟合模型
# -----------------
#
# 把反应时标准化，斜率的单位就是每变化 1 个反应时标准差对应的微伏数（``µV / SD``）。

import numpy as np
from mne.stats import linear_regression

import brainplot as bp

trials, rt = bp.datasets.n170_trials()
rt_z = (rt - rt.mean()) / rt.std()
design = np.column_stack([np.ones(len(trials)), rt_z])

result = linear_regression(trials, design, names=["Intercept", "RT (z)"])
beta_rt = result["RT (z)"].beta

# Cross-check MNE's regression slope against direct ordinary least squares.
y_trials = trials.get_data()  # (n_trials, n_channels, n_times) in volts
ols_coef = np.linalg.lstsq(
    design, y_trials.reshape(len(trials), -1), rcond=None
)[0]
assert np.allclose(
    beta_rt.data, ols_coef[1].reshape(beta_rt.data.shape), atol=1e-12
)

# %%
# 单个电极的回归斜率
# ------------------
#
# ``unit="µV / SD"`` 按伏转微伏换算，并把完整单位写到坐标轴上。

bp.erp.waveform(
    beta_rt, picks="FCz", unit="µV / SD", ylabel="RT slope (µV / SD)"
)

# %%
# 回归斜率的头皮地形图
# --------------------

bp.topo.topomap(
    beta_rt,
    windows=[(0.11, 0.15), (0.25, 0.35), (0.35, 0.45)],
    unit="µV / SD",
)

# %%
# 图注里必须写清
# --------------
#
# - **单个被试**：写明只有 1 个人（73 个正确看脸试次，20 Hz 低通），不做群体推论。
# - **模型与自变量**：写明公式（``voltage ~ 1 + z(RT)``）和反应时标准差（约 54 ms）。
# - **单位**：波形纵轴和地形图色标都要写明 ``µV / SD``。
# - **电极与时间窗**：写明电极名（``FCz``）和各地形图平均窗（ms）。
