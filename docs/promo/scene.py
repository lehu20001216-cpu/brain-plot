"""5-act Skia continuous-board choreography for the brain-plot v5.0 launch promo film.

Loaded dynamically by ``cinematic-skill/scripts/render.py`` via ``build_film(doc)``.
"""

from __future__ import annotations

from engine import (
    CREAM,
    HILITE,
    WHITE,
    BigText,
    Card,
    Film,
    PenMark,
    Print,
    Stamp,
)

TEAL_ACCENT = (56, 189, 178)
BLUE_ACCENT = (42, 114, 178)
SLATE_CARD = (26, 34, 52)
LIGHT_CARD = (246, 244, 238)
DARK_INK = (26, 30, 38)
RED_ACCENT = (196, 48, 44)
GREEN_ACCENT = (46, 168, 118)


def build_film(doc):
    L, E = doc.L, doc.E
    film = Film(doc.duration, fps=30, look="night")
    film.look["glow"] = 0.18
    film.look["grain"] = 0.014
    film.look["vignette"] = 0.58
    film.fade_in = 0.7
    film.fade_out = 1.6

    # =========================================================================
    # ACT 1 (Lines 1-2): Pain -> Promise  (cluster centered around x = -4600)
    # =========================================================================
    ax1 = -4600
    t1, e1 = L(1), E(1)
    t2, e2 = L(2), E(2)

    film.add(
        BigText(
            "从分析结果到出版成图",
            ax1,
            -760,
            150,
            t_in=0.2,
            t_out=t2 + 0.2,
            font="label",
            rgb=TEAL_ACCENT,
            grunge=False,
        )
    )
    film.add(
        Card(
            ax1 - 1200,
            -120,
            1050,
            660,
            t_in=t1 + 0.15,
            t_out=t2 + 0.15,
            title="杂乱数据格式",
            lines=["BIDS-EEG 目录树", "MNE .fif / .stc", "EEGLAB .set / .fdt", "BESA 统计簇结果"],
            rgb=SLATE_CARD,
            text_rgb=WHITE,
            accent=RED_ACCENT,
            title_size=72,
            body_size=46,
        )
    )
    film.add(
        Card(
            ax1,
            -120,
            1050,
            660,
            t_in=t1 + 0.65,
            t_out=t2 + 0.15,
            title="手写几十行 Matplotlib",
            lines=["反复调 88 / 180 mm 栏宽", "手修字号、色条、边距", "文字压线与面板错位", "每次换期刊重写一遍"],
            rgb=SLATE_CARD,
            text_rgb=WHITE,
            accent=HILITE,
            title_size=72,
            body_size=46,
        )
    )
    film.add(
        Card(
            ax1 + 1200,
            -120,
            1050,
            660,
            t_in=t1 + 1.15,
            t_out=t2 + 0.15,
            title="论文 vs PPT 割裂",
            lines=["白底印刷版要 600 DPI", "汇报深色版要 16:9", "同一批数据画两套脚本", "答辩前夜还在改图"],
            rgb=SLATE_CARD,
            text_rgb=WHITE,
            accent=BLUE_ACCENT,
            title_size=72,
            body_size=46,
        )
    )
    film.add(
        PenMark(
            "strike",
            ax1,
            -120,
            3200,
            120,
            t_in=e1 - 0.5,
            dur=0.45,
            width=18,
            rgb=RED_ACCENT,
            t_out=t2 + 0.15,
        )
    )

    # Line 2: Promise reveal
    film.add(
        BigText(
            "brain-plot v5.0",
            ax1,
            -260,
            320,
            t_in=t2 + 0.05,
            t_out=e2 + 1.2,
            font="cond",
            rgb=WHITE,
            grunge=False,
            rules=True,
            hit=0.75,
        )
    )
    film.add(
        BigText(
            "只管从分析结果到出版成图的最后一公里",
            ax1,
            120,
            128,
            t_in=t2 + 0.45,
            t_out=e2 + 1.2,
            font="label",
            rgb=TEAL_ACCENT,
            grunge=False,
        )
    )

    film.shot(0.0, ax1, -180, 0.86, rot=-0.4, strength=0.30)
    film.shot(t1 + 0.4, ax1, -120, 0.88, rot=-0.2, strength=0.28)
    film.shot(e1 - 0.2, ax1, -120, 0.92, rot=0.2, strength=0.30)
    film.shot(t2 + 0.2, ax1, -100, 0.96, rot=0.0, strength=0.35)
    film.shot(e2 + 0.4, ax1, -100, 1.02, rot=0.0, strength=0.35)

    # =========================================================================
    # ACT 2 (Lines 3-4): Dual Media  (cluster centered around x = 0)
    # =========================================================================
    ax2 = 0
    t3 = L(3)
    t4, e4 = L(4), E(4)

    film.add(
        Card(
            ax2,
            -980,
            2800,
            400,
            t_in=t3 + 0.05,
            t_out=e4 + 1.2,
            title="bp.load()  →  bp.plot()  ·  自动识别 64 导真实脑电",
            lines=["PhysioNet EEGBCI (N=4) · 零手写适配 · 同一份数据直出双媒介"],
            rgb=SLATE_CARD,
            text_rgb=WHITE,
            accent=TEAL_ACCENT,
            title_size=68,
            body_size=44,
            radius=28,
        )
    )
    film.add(
        Print(
            "P01",
            ax2 - 1250,
            -80,
            2150,
            rot=-0.3,
            t_in=t3 + 0.45,
            t_out=e4 + 1.2,
            border=0.025,
            pin=False,
        )
    )
    film.add(
        BigText(
            "180 mm 论文印刷 · brain-paper",
            ax2 - 1250,
            700,
            84,
            t_in=t4 + 0.15,
            t_out=e4 + 1.2,
            font="cond",
            rgb=WHITE,
            grunge=False,
            bar=BLUE_ACCENT,
            bar_h=1.18,
        )
    )
    film.add(
        Print(
            "P02",
            ax2 + 1250,
            -80,
            2150,
            rot=0.3,
            t_in=t4 + 0.35,
            t_out=e4 + 1.2,
            border=0.025,
            pin=False,
        )
    )
    film.add(
        BigText(
            "16:9 深色 PPT · bp.ppt_context",
            ax2 + 1250,
            700,
            84,
            t_in=t4 + 0.70,
            t_out=e4 + 1.2,
            font="cond",
            rgb=WHITE,
            grunge=False,
            bar=TEAL_ACCENT,
            bar_h=1.18,
        )
    )

    film.shot(t3 - 0.1, ax2 - 900, -180, 0.84, rot=-0.3, strength=0.25)
    film.shot(t3 + 1.2, ax2 - 1150, -120, 0.90, rot=-0.2, strength=0.28)
    film.shot(t4 + 0.2, ax2, -110, 0.68, rot=0.0, strength=0.22)
    film.shot(e4 + 0.4, ax2, -100, 0.70, rot=0.2, strength=0.22)

    # =========================================================================
    # ACT 3 (Lines 5-7): Multimodal -> Mosaic
    #   P03 centered at x = 3750
    #   P04 / P05 / P06 centered at x = 7300
    #   P07 centered at x = 11200
    # =========================================================================
    t5, e5 = L(5), E(5)
    t6, e6 = L(6), E(6)
    t7, e7 = L(7), E(7)

    # P03 at x = 3750
    p03_x = 3750
    film.add(
        Print(
            "P03",
            p03_x,
            -260,
            2250,
            rot=0.0,
            t_in=t5 + 0.1,
            t_out=t6 + 0.5,
            border=0.025,
            pin=False,
        )
    )
    film.add(
        BigText(
            "bp.erp.joint() · 蝴蝶图 + 地形图",
            p03_x,
            660,
            92,
            t_in=t5 + 0.45,
            t_out=t6 + 0.5,
            font="cond",
            rgb=WHITE,
            grunge=False,
            bar=BLUE_ACCENT,
            bar_h=1.18,
        )
    )
    film.shot(t5 - 0.05, p03_x, -40, 0.84, rot=-0.2, strength=0.25)
    film.shot(e5 + 0.1, p03_x, -40, 0.88, rot=0.2, strength=0.25)

    # P04 / P05 / P06 centered at x = 7300 (zero clipping, zero label overlap)
    m_cx = 7300
    film.add(
        Print(
            "P04",
            m_cx - 2100,
            -260,
            1800,
            rot=-0.3,
            t_in=t6 - 0.35,
            t_out=t7 + 0.5,
            border=0.025,
            pin=False,
        )
    )
    film.add(
        BigText(
            "bp.ica.components() · 成分诊断",
            m_cx - 2100,
            560,
            78,
            t_in=t6 + 0.05,
            t_out=t7 + 0.5,
            font="cond",
            rgb=WHITE,
            grunge=False,
            bar=BLUE_ACCENT,
            bar_h=1.18,
        )
    )
    film.add(
        Print(
            "P05",
            m_cx,
            -260,
            1800,
            rot=0.0,
            t_in=t6 + 0.2,
            t_out=t7 + 0.5,
            border=0.025,
            pin=False,
        )
    )
    film.add(
        BigText(
            "bp.source.plot(kind='ortho') · 三视图",
            m_cx,
            560,
            78,
            t_in=t6 + 0.55,
            t_out=t7 + 0.5,
            font="cond",
            rgb=WHITE,
            grunge=False,
            bar=TEAL_ACCENT,
            bar_h=1.18,
        )
    )
    film.add(
        Print(
            "P06",
            m_cx + 2100,
            -260,
            1800,
            rot=0.3,
            t_in=t6 + 0.75,
            t_out=t7 + 0.5,
            border=0.025,
            pin=False,
        )
    )
    film.add(
        BigText(
            "bp.source.plot · 玻璃脑 / 3D 皮层",
            m_cx + 2100,
            560,
            78,
            t_in=t6 + 1.1,
            t_out=t7 + 0.5,
            font="cond",
            rgb=WHITE,
            grunge=False,
            bar=BLUE_ACCENT,
            bar_h=1.18,
        )
    )
    film.shot(t6 + 0.1, m_cx, -40, 0.55, rot=0.0, strength=0.20)
    film.shot(e6 + 0.2, m_cx, -40, 0.57, rot=-0.2, strength=0.20)

    # P07 Mosaic Figure 1 at x = 11200
    p07_x = 11200
    film.add(
        Print(
            "P07",
            p07_x,
            -260,
            2050,
            rot=0.0,
            t_in=t7 + 0.05,
            t_out=e7 + 1.3,
            border=0.025,
            pin=False,
        )
    )
    film.add(
        BigText(
            "bp.mosaic() · 一键拼装论文 Figure 1",
            p07_x,
            700,
            92,
            t_in=t7 + 0.45,
            t_out=e7 + 1.3,
            font="cond",
            rgb=WHITE,
            grunge=False,
            bar=TEAL_ACCENT,
            bar_h=1.18,
        )
    )
    film.shot(t7 + 0.05, p07_x, -20, 0.78, rot=0.2, strength=0.25)
    film.shot(e7 + 0.35, p07_x, -20, 0.82, rot=0.0, strength=0.25)

    # =========================================================================
    # ACT 4 (Lines 8-9): Moat  (cluster centered around x = 15200)
    # =========================================================================
    ax4 = 15200
    t8, e8 = L(8), E(8)
    t9, e9 = L(9), E(9)

    film.add(
        BigText(
            "工程护城河 · 交付级质量保障",
            ax4,
            -760,
            144,
            t_in=t8 - 0.1,
            t_out=e9 + 1.1,
            font="label",
            rgb=TEAL_ACCENT,
            grunge=False,
        )
    )
    film.add(
        Card(
            ax4 - 1280,
            -110,
            1140,
            720,
            t_in=t8 + 0.05,
            t_out=e9 + 1.1,
            title="硬质检门禁",
            lines=["validate_qa=True 落盘把关", "拦截文字压线与标题重叠", "拦截色条裁切与空图", "不合格直接报错阻断"],
            rgb=LIGHT_CARD,
            text_rgb=DARK_INK,
            accent=GREEN_ACCENT,
            title_size=74,
            body_size=46,
        )
    )
    film.add(
        Stamp(
            "QA PASS",
            ax4 - 930,
            190,
            115,
            rot=-10.0,
            t_in=t8 + 1.4,
            t_out=e9 + 1.1,
            rgb=GREEN_ACCENT,
        )
    )
    film.add(
        Card(
            ax4,
            -110,
            1140,
            720,
            t_in=t9 + 0.05,
            t_out=e9 + 1.1,
            title="参考图双模式复刻",
            lines=["House：融合顶刊院风", "Fidelity：高保真还原配色", "自动提取字体与线宽", "复刻目标期刊视觉风格"],
            rgb=SLATE_CARD,
            text_rgb=WHITE,
            accent=HILITE,
            title_size=74,
            body_size=46,
        )
    )
    film.add(
        Card(
            ax4 + 1280,
            -110,
            1140,
            720,
            t_in=t9 + 0.55,
            t_out=e9 + 1.1,
            title="纯库 + AI 技能双态",
            lines=["纯 Python 库独立运行", "SKILL.md 契约自动校验", "脚本批处理与对话并用", "零耦合、可复现、易维护"],
            rgb=SLATE_CARD,
            text_rgb=WHITE,
            accent=TEAL_ACCENT,
            title_size=74,
            body_size=46,
        )
    )

    film.shot(t8 + 0.05, ax4 - 900, -140, 0.94, rot=-0.2, strength=0.25)
    film.shot(e8 - 0.1, ax4 - 800, -140, 0.98, rot=0.0, strength=0.25)
    film.shot(t9 + 0.15, ax4, -140, 0.78, rot=0.2, strength=0.22)
    film.shot(e9 + 0.35, ax4, -140, 0.80, rot=0.0, strength=0.22)

    # =========================================================================
    # ACT 5 (Line 10): Closing Lockup  (centered around x = 19400)
    # =========================================================================
    ax5 = 19400
    t10 = L(10)

    film.add(
        BigText(
            "brain-plot v5.0",
            ax5,
            -460,
            340,
            t_in=t10 - 0.05,
            font="cond",
            rgb=WHITE,
            grunge=False,
            rules=True,
            hit=0.8,
        )
    )
    film.add(
        BigText(
            "只做真实组装  ·  零导入副作用  ·  600 DPI 离屏直出",
            ax5,
            -80,
            128,
            t_in=t10 + 0.35,
            font="label",
            rgb=TEAL_ACCENT,
            grunge=False,
        )
    )
    film.add(
        BigText(
            "github.com/lehu20001216-cpu/brain-plot  ·  MIT Open Source",
            ax5,
            240,
            188,
            t_in=t10 + 0.8,
            font="labelm",
            rgb=WHITE,
            grunge=False,
        )
    )
    film.add(
        BigText(
            "pip install brainplot  ·  开源即用",
            ax5,
            490,
            106,
            t_in=t10 + 1.3,
            font="mono",
            rgb=CREAM,
            grunge=False,
        )
    )

    film.shot(t10 - 0.1, ax5, -40, 0.56, rot=0.0, strength=0.18)
    film.shot(doc.duration - 0.2, ax5, -40, 0.59, rot=0.0, strength=0.18)

    return film
