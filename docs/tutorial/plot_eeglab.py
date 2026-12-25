"""
我手里有 EEGLAB 的 .set
=======================

先在 EEGLAB 里做完滤波、去伪迹和分段；brainplot 只负责画图。

没有自己的文件，先用 ERP CORE 第 1 个人的 `.set <https://osf.io/download/p7sz2/>`__ 和
`.fdt <https://osf.io/download/gu7r6/>`__，放进文件夹 ``N170``，不要改名。
"""

# %%
# 读进来
# ------
#
# 把路径换成你的文件。

import brainplot as bp

path = "N170/1_N170_shifted_ds_reref_ucbip_hpfilt_ica_corr_cbip_elist_bins_epoch_interp_ar.set"
one = bp.load(path)

# %%
# 检查
# ----

print(one)

# %%
# 对照 EEGLAB 窗口看这几处：
#
# - ``times``：刺激应该在 0 ms。
# - ``eeg`` 和 ``eog``：眼电要在 ``eog`` 里，否则会被算进 GFP。
# - ``positions``：没有位置的电极画不了地形图，在 EEGLAB 的 Edit > Channel locations 里补。
# - ``conditions``：条件名和试次数。
# - ``left out``：你在 EEGLAB 或 ERPLAB 里标成伪迹、但没有删掉的试次，已经去掉。
# - ``largest``：干净的脑电一般在 200 µV 以内。只有 0.0001 左右，说明文件里存的是伏，改用
#   ``bp.load(path, voltage_unit="V")``。
#
# 第一张图
# --------
#
# 名字照抄上面 ``conditions`` 和 ``eeg`` 里的。

roi = ["PO7", "PO8", "P7", "P8"]
two = one.pick("Faces, Correct", "Cars, Correct")
bp.erp.waveform(two, picks=roi)

# %%
# 时间一律用秒：110–150 ms 写成 ``(0.11, 0.15)``。

bp.topo.topomap(two, windows=(0.11, 0.15))

# %%
# 所有人
# ------
#
# 每人一个 ``.set``，放在同一个文件夹。``{subject}`` 是文件名里代表这个人的部分，``*`` 是其余部分。
# 16 号只有 2 个看脸的试次，不要。

table = bp.read_evokeds("N170/{subject}_N170*.set", exclude=["16"])

# %%
# 每人每个条件一行，``evoked`` 是这个人的平均波形。

print(table[["subject", "condition"]].head(4))

# %%
# 条件名太长，换成图上要写的字。

names = {"Faces, Correct": "Face", "Cars, Correct": "Car"}
table = table[table["condition"].isin(names)].replace({"condition": names})

bp.erp.waveform(table, picks=roi, hue="condition", ci=0.95)

# %%
# 改样子
# ------
#
# 标出时间窗，换颜色。

bp.erp.waveform(
    table,
    picks=roi,
    hue="condition",
    ci=0.95,
    mask_window=(0.11, 0.15),
    mask_title="N170",
    colors={"Face": "#C8553D", "Car": "#2E6F95"},
)

# %%
# 波形和地形图放进一张图：每个图后面加 ``.panel``，一个列表是一行。

figure = bp.compose(
    [
        bp.erp.waveform.panel(
            table,
            picks=roi,
            hue="condition",
            ci=0.95,
            mask_window=(0.11, 0.15),
            mask_title="N170",
        ),
        bp.topo.topomap.panel(
            table, split="condition", windows=(0.11, 0.15), difference=True
        ),
    ]
)
figure

# %%
# 存图
# ----
#
# 图下面写的毫米数就是印出来的大小，放进 Word 或 LaTeX 时不要再缩放。
# 期刊要矢量图就存 PDF 或 EPS，要位图就存 600 dpi 的 TIFF。

figure.save("figure1.pdf")
figure.save("figure1.tiff", dpi=600)

# %%
# 单张图用 ``size_mm=(宽, 高)`` 改大小，单栏一般宽 85–90 mm。

bp.erp.waveform(table, picks=roi, hue="condition", ci=0.95, size_mm=(85, 60))

# %%
# 报错了
# ------
#
# ``companion .fdt binary file does not exist``
#     ``.fdt`` 不在 ``.set`` 旁边，或者改过名。放回去；改过名就在 EEGLAB 里重新存一次。
#
# ``requires picks= for multi-channel EEG data``
#     没写画哪个电极。加 ``picks=["PO7", "PO8"]``；想看全部电极用 ``bp.erp.butterfly``。
#
# ``looks like milliseconds``、``holds no sample``
#     时间写成了毫秒，除以 1000。
#
# ``Unknown condition(s)``
#     条件名和文件里的不一样，照抄报错里列出的名字。
#
# ``No electrode position for ...``
#     这几个电极没有位置。在 EEGLAB 里补上，或者画地形图时不要它们。
