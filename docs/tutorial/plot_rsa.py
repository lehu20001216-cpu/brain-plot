"""
表征相似性分析（RSA）
=====================

表征相似性分析比较不同条件的头皮模式差异矩阵（RDM）和理论模型有多像。算 RDM 和模型拟合是你在
NumPy / SciPy 里做的分析；brainplot 负责画热图和时间曲线。

.. note::

   ``bp.datasets.n170()`` 只有 4 个条件（6 对两两组合），只用来演示流程；真实 RSA 研究需要更多条件。
"""

# %%
# 用 NumPy 算每个人的 RDM
# -----------------------
#
# 读入 ERP CORE N170 的 39 个人、4 个条件，把每个人的平均波形叠成
# ``(n_subjects, n_conditions, n_channels, n_times)``。

import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr

import brainplot as bp

table = bp.datasets.n170()
conditions = ["Face", "Car", "Scrambled face", "Scrambled car"]
grid = table.pivot(index="subject", columns="condition", values="evoked")[
    conditions
]
times = grid.iloc[0, 0].times

# MNE stores each average as a separate Evoked; stack their arrays into one 4-D tensor.
patterns = np.stack([[ev.data for ev in row] for row in grid.to_numpy()])

# %%
# 110–150 ms 的差异矩阵
# ---------------------
#
# 在 N170 时间窗（110–150 ms）内平均头皮模式，算每人两两条件的相关距离（``1 − r``），再跨人平均。

in_window = (times >= 0.11) & (times <= 0.15)
win_pat = patterns[:, :, :, in_window].mean(axis=-1)
win_centered = win_pat - win_pat.mean(axis=-1, keepdims=True)
win_norm = win_centered / np.linalg.norm(win_centered, axis=-1, keepdims=True)
rdm_window = 1.0 - np.einsum("sij,skj->sik", win_norm, win_norm)

# Cross-check subject 0 against SciPy's correlation distance.
assert np.allclose(
    rdm_window[0],
    squareform(pdist(win_pat[0], metric="correlation")),
    atol=1e-12,
)

bp.stats.heatmap(
    rdm_window.mean(axis=0),
    row_labels=conditions,
    col_labels=conditions,
    square=True,
    quantity="Dissimilarity (1 − r)",
)

# %%
# “是不是人脸”模型随时间的拟合度
# ------------------------------
#
# 每个时间点把每个人的 6 对差异值与“完整人脸 vs 非人脸”模型（人脸配对为 1，其余为 0）求相关。

pat_centered = patterns - patterns.mean(axis=2, keepdims=True)
pat_norm = pat_centered / np.linalg.norm(pat_centered, axis=2, keepdims=True)
rdm_time = 1.0 - np.einsum("sict,sjct->stij", pat_norm, pat_norm)

upper = np.triu_indices(len(conditions), k=1)
neural_pairs = rdm_time[:, :, upper[0], upper[1]]
model_pairs = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])

n_c = neural_pairs - neural_pairs.mean(axis=-1, keepdims=True)
m_c = model_pairs - model_pairs.mean()
model_fit = (n_c @ m_c) / (np.linalg.norm(n_c, axis=-1) * np.linalg.norm(m_c))

# Cross-check subject 0 at the group peak latency against SciPy's pearsonr.
peak_idx = int(np.argmax(model_fit.mean(axis=0)))
ref_r, _ = pearsonr(neural_pairs[0, peak_idx], model_pairs)
assert np.isclose(model_fit[0, peak_idx], ref_r, atol=1e-12)

bp.stats.timecourse(
    model_fit,
    times=times,
    ci=0.95,
    ylabel="Face-model fit (r)",
    mask_window=(0.11, 0.15),
    mask_title="N170",
)

# %%
# 图注里必须写清
# --------------
#
# - **样本与通道**：ERP CORE N170 的 39 个人、28 个脑电电极。
# - **差异指标**：跨电极的 ``1 − Pearson r``；热图为 110–150 ms 跨人平均 RDM。
# - **模型定义**：完整人脸 vs 非人脸二值模型，与每人每时间点 RDM 上三角做相关。
# - **误差带与局限**：95% 跨人置信区间；写明 4 个条件只有 6 对，正式研究需要更多条件。
