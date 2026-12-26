"""
时间响应函数（TRF）
===================

**本页使用的是模拟数据。** brainplot 不自带连续脑电记录，这里用固定随机种子生成一段 60 秒、
已知真实响应的模拟脑电，用 :class:`mne.decoding.ReceptiveField` 估计 TRF，再把估计结果和真实响应画在一起。

``mne.decoding`` 需要 scikit-learn，brainplot 不会自动安装它：``pip install scikit-learn``。
"""

# %%
# 生成带已知响应的模拟连续脑电
# ----------------------------
#
# 借用 :func:`brainplot.datasets.n170_average` 的 28 导电极位置，构造两成分真实 TRF
# （100 ms 额中央负峰、220 ms 中央正峰），与连续刺激包络卷积并叠加传感器噪声。

import mne
import numpy as np
from mne.decoding import ReceptiveField
from numpy.lib.stride_tricks import sliding_window_view

import brainplot as bp

rng = np.random.default_rng(0)
template_info = bp.datasets.n170_average()["Face"].info
sfreq = 128.0
info = mne.create_info(template_info.ch_names, sfreq, "eeg", verbose="ERROR")
info.set_montage(template_info.get_montage(), verbose="ERROR")

tmin, tmax = -0.1, 0.5
lag_samples = np.arange(int(round(tmin * sfreq)), int(round(tmax * sfreq)) + 1)
lags = lag_samples / sfreq
n_lags = lag_samples.size

xyz = np.array([ch["loc"][:3] for ch in info["chs"]])
spatial_n1 = np.exp(-((xyz[:, 0]) ** 2 + (xyz[:, 1] - 0.02) ** 2) / 0.006)
spatial_n1 /= spatial_n1.max()
spatial_p2 = np.exp(-((xyz[:, 0]) ** 2 + (xyz[:, 1] + 0.01) ** 2) / 0.008)
spatial_p2 /= spatial_p2.max()

kernel_n1 = -1.5 * np.exp(-0.5 * ((lags - 0.10) / 0.022) ** 2)
kernel_p2 = 1.2 * np.exp(-0.5 * ((lags - 0.22) / 0.032) ** 2)
true_trf = np.outer(spatial_n1, kernel_n1) + np.outer(spatial_p2, kernel_p2)

n_samples = int(60 * sfreq)
d_max = int(lag_samples[-1])
stim_padded = rng.standard_normal(n_samples + n_lags - 1)
stim = stim_padded[d_max : d_max + n_samples, np.newaxis]
eeg_clean = sliding_window_view(stim_padded, n_lags)[:, ::-1] @ true_trf.T
eeg = eeg_clean + rng.normal(0.0, 3.0, size=eeg_clean.shape)

# %%
# 用 MNE 估计 TRF
# ---------------
#
# 用岭回归拟合全部 28 导的接收场，并与已知真实响应核对相关度。

rf = ReceptiveField(
    tmin,
    tmax,
    sfreq,
    feature_names=["Envelope"],
    estimator=10.0,
    scoring="corrcoef",
)
rf.fit(stim, eeg)
est_trf = rf.coef_[:, 0, :]

# Cross-check recovered weights against the known ground truth.
recovery_r = float(np.corrcoef(est_trf.ravel(), true_trf.ravel())[0, 1])
assert recovery_r > 0.95

# %%
# 单个电极的滞后权重曲线
# ----------------------
#
# :func:`brainplot.stats.timecourse` 直接画任意量的时间曲线，横轴标为 ``Lag (ms)``。

cz = info.ch_names.index("Cz")
bp.stats.timecourse(
    {"Estimated": est_trf[cz], "True": true_trf[cz]},
    times=rf.delays_ / sfreq,
    ylabel="TRF weight (a.u.)",
    xlabel="Lag (ms)",
)

# %%
# N1 与 P2 滞后窗的头皮地形图
# ---------------------------
#
# 传入 ``unit="a.u."`` 时，:func:`brainplot.topo.topomap` 不做电压换算，直接按原值绘图并标注单位。

est_evoked = mne.EvokedArray(est_trf, info, tmin=tmin, verbose="ERROR")
true_evoked = mne.EvokedArray(true_trf, info, tmin=tmin, verbose="ERROR")

bp.topo.topomap(
    {"Estimated": est_evoked, "True": true_evoked},
    windows=[(0.08, 0.12), (0.20, 0.24)],
    unit="a.u.",
)

# %%
# 图注里必须写清
# --------------
#
# - **模拟数据**：开头写明是模拟记录（60 s，128 Hz，28 导，高斯刺激包络加传感器噪声）。
# - **估计参数**：岭回归 :class:`mne.decoding.ReceptiveField`，``alpha = 10.0``，滞后 ``-100`` 至 ``500 ms``。
# - **对比与单位**：同时标出估计值与真值，写明单位为 ``a.u.``、电极名（``Cz``）和滞后窗（80–120 ms、200–240 ms）。
