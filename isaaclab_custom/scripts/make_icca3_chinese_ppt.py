#!/usr/bin/env python3
"""Generate a Chinese presentation deck from ICCA3 paper PDF and the RM65 IsaacLab project."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches

import make_rm65_conference_talk_ppt as base


base.FONT = "Microsoft YaHei"

ROOT = base.ROOT
OUT_DIR = ROOT / "outputs" / "presentations"
OUT_PPTX = OUT_DIR / "icca3_rm65_feeding_cn.pptx"
OUT_NOTES = OUT_DIR / "icca3_rm65_feeding_cn_notes.md"

PDF_PATH = OUT_DIR / "ICCA3+(16).pdf"
ASSET_DIR = OUT_DIR / "icca3_pdf_assets"
FIG_ARCH = ASSET_DIR / "fig-000.png"
FIG_OBS = ASSET_DIR / "fig-002.png"
FIG_MAIN = ASSET_DIR / "fig-004.png"
FIG_ABL = ASSET_DIR / "fig-006.png"


def _footer(slide, idx: int) -> None:
    base._add_text(slide, f"{idx:02d}", 12.35, 7.05, 0.4, 0.2, size=8, color=base.MUTED, align=PP_ALIGN.RIGHT)
    base._add_text(slide, "ICCA3 Paper Talk | RM65 Feeding in Isaac Lab", 0.65, 7.05, 3.7, 0.2, size=8, color=base.MUTED)


def _note(slide, text: str, top: float = 6.45) -> None:
    base._add_text(slide, text, 0.9, top, 11.55, 0.24, size=9, color=base.MUTED, align=PP_ALIGN.CENTER)


def _dark_overlay(slide, alpha: int = 36) -> None:
    overlay = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(base.W_IN), Inches(base.H_IN))
    overlay.fill.solid()
    overlay.fill.fore_color.rgb = RGBColor(2, 6, 23)
    overlay.fill.transparency = alpha
    overlay.line.fill.background()


def slide_title(prs: Presentation) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide, RGBColor(243, 246, 250))
    if base.IMG_HERO.exists():
        base._crop_fill(slide, base.IMG_HERO, 0, 0, base.W_IN, base.H_IN)
        _dark_overlay(slide, 35)
    base._add_text(
        slide,
        "机器人辅助喂食的分层残差控制与安全评估框架",
        0.82,
        1.15,
        11.5,
        0.72,
        size=29,
        color=RGBColor(255, 255, 255),
        bold=True,
    )
    base._add_text(
        slide,
        "结合 ICCA3 论文内容与当前 IsaacLab/RM65 项目实现",
        0.9,
        2.02,
        9.6,
        0.35,
        size=16,
        color=RGBColor(226, 232, 240),
    )
    base._add_tag(slide, "中文初版 · 12 slides · paper + project assets", 8.35, 6.42, 3.78, color=base.CYAN)


def slide_problem(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "研究背景：从“能舀到”到“安全送到”", "辅助喂食的难点在于食物获取和近口交互必须同时成立")
    base._add_bullets(
        slide,
        [
            "上肢障碍和老龄化场景需要高可靠的机器人辅助喂食系统。",
            "食物介质具有颗粒、半流体、易碎等复杂物理特性，固定轨迹很难稳定舀取。",
            "近口递送属于高风险人机交互，不能只看轨迹误差，还要量化接触力、冲量和接触时间。",
            "本文目标：在高保真仿真中建立“舀取有效性 + 递送安全性”的统一控制与评估框架。",
        ],
        0.85,
        1.55,
        6.25,
        3.75,
        size=15,
        gap=0.78,
        bullet_color=base.ORANGE,
    )
    base._add_panel(slide, 7.65, 1.55, 4.55, 4.35)
    base._add_text(slide, "任务链路", 8.0, 1.9, 1.8, 0.28, size=15, color=base.INK, bold=True)
    stages = [("预位", "Above-Bowl", base.BLUE), ("舀取", "Scoop", base.GREEN), ("递送", "Delivery", base.RED)]
    x = 8.0
    for i, (cn, en, color) in enumerate(stages):
        base._add_panel(slide, x, 2.75, 1.15, 0.86, fill=RGBColor(239, 246, 255))
        base._add_text(slide, cn, x + 0.08, 2.91, 0.98, 0.2, size=14, color=color, bold=True, align=PP_ALIGN.CENTER)
        base._add_text(slide, en, x + 0.08, 3.2, 0.98, 0.18, size=8, color=base.MUTED, align=PP_ALIGN.CENTER)
        if i < 2:
            base._add_arrow(slide, x + 1.22, 3.18, x + 1.68, 3.18, color=base.LINE, width=1.2)
        x += 1.68
    base._add_text(slide, "关键判断：零碰撞并不一定安全，可能只是没有真正送到口部。", 8.0, 4.35, 3.72, 0.5, size=13, color=base.TEXT, bold=True)
    _footer(slide, idx)


def slide_contribution(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "论文贡献与项目对应关系", "论文提出方法论，当前项目提供可运行实现、评估脚本和结果图")
    cards = [
        ("1", "分层参考 + 残差控制", "FSM 产生阶段参考，PPO 学习围绕参考的补偿动作。", base.BLUE),
        ("2", "语义舀取与自动校准", "entry、insert、sweep、lift 结合粒子高度统计，降低策略负担。", base.GREEN),
        ("3", "Train-Eval Split", "训练聚焦勺具和食物接触，评估阶段独立打开口部/面部接触风险统计。", base.RED),
        ("4", "统一指标与基线", "Park-FSM、Traj-Improve、PPO-Full 和消融共享同一指标协议。", base.CYAN),
    ]
    for i, (num, title, body, color) in enumerate(cards):
        left = 0.85 + (i % 2) * 5.95
        top = 1.55 + (i // 2) * 1.8
        base._add_panel(slide, left, top, 5.45, 1.24)
        badge = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(left + 0.24), Inches(top + 0.28), Inches(0.5), Inches(0.5))
        badge.fill.solid()
        badge.fill.fore_color.rgb = color
        badge.line.fill.background()
        base._add_text(slide, num, left + 0.24, top + 0.38, 0.5, 0.16, size=11, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
        base._add_text(slide, title, left + 0.92, top + 0.2, 3.35, 0.25, size=14, color=base.INK, bold=True)
        base._add_text(slide, body, left + 0.92, top + 0.58, 4.25, 0.38, size=11, color=base.TEXT)
    base._add_panel(slide, 1.0, 5.45, 11.25, 0.8, fill=RGBColor(239, 246, 255))
    base._add_text(slide, "项目路径：IsaacLab/source/isaaclab_tasks/.../feed/config/rm65 与 scripts/train_feed_rm65.py、baseline/eval 脚本。", 1.25, 5.68, 10.75, 0.25, size=12, color=base.INK, bold=True, align=PP_ALIGN.CENTER)
    _footer(slide, idx)


def slide_project(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "当前项目实现：RM65 喂食仿真环境", "从机器人资产、粒子食物、评估脚本到论文图表均在项目中闭环")
    base._image_or_placeholder(slide, base.IMG_SCENE, 0.8, 1.45, 5.25, 3.45)
    base._add_bullets(
        slide,
        [
            "机器人：RM65 六自由度机械臂，末端安装勺具，低层通过 Differential IK 写入关节目标。",
            "食物：PhysX PBD 粒子建模，使用 300 和 800 粒子负载评估鲁棒性。",
            "场景：碗、口部代理、面部代理和 spoon_tip 接触传感器支持 ContactEval。",
            "产物：训练日志、基线 JSON、CSV 表格、论文插图和 PPT 生成脚本可追溯。",
        ],
        6.65,
        1.65,
        5.5,
        3.3,
        size=13,
        gap=0.68,
        bullet_color=base.CYAN,
    )
    base._add_panel(slide, 0.95, 5.35, 11.35, 0.86, fill=RGBColor(240, 253, 244))
    base._add_text(slide, "任务名：Isaac-Feed-RM65-Waypoint-PPO-v0 及 ContactEval 评估变体", 1.2, 5.58, 10.8, 0.25, size=13, color=base.INK, bold=True, align=PP_ALIGN.CENTER)
    _footer(slide, idx)


def slide_task_model(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "任务建模：阶段语义与 POMDP", "将辅助喂食显式拆解为可诊断的三阶段序列")
    rows = [
        ["符号", "含义", "作用"],
        ["M=<S,A,T,R,Ω,Z,γ>", "部分可观测马尔可夫决策过程", "描述粒子食物和接触状态不可完全观测"],
        ["kt∈{0,1,2}", "Above-Bowl / Scoop / Delivery", "把任务语义显式写入状态和命令"],
        ["xcmd∈SE(3)", "高层参考末端位姿", "让低层策略围绕可解释参考进行补偿"],
        ["at ~ πθ(.|ot,kt)", "阶段条件控制策略", "减少从零探索完整轨迹的难度"],
    ]
    base._add_table(slide, rows, 0.8, 1.45, 6.55, 4.2, font_size=9)
    base._add_panel(slide, 7.85, 1.6, 4.3, 3.8, fill=RGBColor(255, 247, 237))
    base._add_text(slide, "为什么要显式阶段？", 8.18, 1.95, 2.5, 0.28, size=16, color=base.INK, bold=True)
    base._add_bullets(
        slide,
        [
            "不同阶段的动力学和安全目标不同。",
            "舀取阶段关注 yield、spill、retention。",
            "递送阶段关注 mouth distance、contact force、impulse。",
            "阶段指标能定位失败发生在哪一环。",
        ],
        8.18,
        2.55,
        3.4,
        2.1,
        size=12,
        gap=0.52,
        bullet_color=base.ORANGE,
    )
    _footer(slide, idx)


def slide_arch(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "方法总览：分层控制 + 统一评估", "论文 Fig.1：高层 FSM/自动校准，低层残差 PPO，评估层解耦有效性和安全性")
    base._image_or_placeholder(slide, FIG_ARCH, 0.78, 1.38, 7.55, 3.95)
    base._add_bullets(
        slide,
        [
            "高层：根据阶段输出可跟踪的末端参考位姿，并在舀取阶段进行语义轨迹规划。",
            "低层：PPO 不从零生成完整轨迹，而是学习参考条件下的残差补偿。",
            "评估：训练阶段避免口部碰撞干扰，评估阶段使用仿真特权信息量化接触风险。",
        ],
        8.55,
        1.72,
        3.75,
        2.35,
        size=12,
        gap=0.66,
        bullet_color=base.BLUE,
    )
    _note(slide, "图片来源：ICCA3+(16).pdf, Fig. 1。")
    _footer(slide, idx)


def slide_policy(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "低层策略：参考条件残差控制", "论文 Fig.2：本体状态、跟踪误差、历史动作和阶段编码输入 Actor-Critic")
    base._image_or_placeholder(slide, FIG_OBS, 0.85, 1.45, 6.9, 3.5)
    base._add_panel(slide, 8.15, 1.55, 3.95, 3.55, fill=RGBColor(239, 246, 255))
    base._add_text(slide, "残差控制律", 8.45, 1.9, 1.8, 0.25, size=16, color=base.INK, bold=True)
    base._add_text(slide, "qtarget = qcurr + clip(at · λ, -δ, δ)", 8.45, 2.55, 3.25, 0.38, size=14, color=base.BLUE, bold=True, align=PP_ALIGN.CENTER)
    base._add_bullets(
        slide,
        [
            "预位阶段趋向零残差，近似纯跟踪。",
            "舀取阶段产生非零补偿，应对颗粒介质阻力。",
            "递送阶段保持可控对齐并服务安全评估。",
        ],
        8.45,
        3.25,
        3.15,
        1.35,
        size=11,
        gap=0.44,
        bullet_color=base.CYAN,
    )
    _note(slide, "图片来源：ICCA3+(16).pdf, Fig. 2。")
    _footer(slide, idx)


def slide_scoop(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "语义舀取：entry、insert、sweep、lift", "把单点舀取目标转化为有过程约束的物理动作")
    seq = [(base.IMG_SEQ_A, "entry / 对齐"), (base.IMG_SEQ_B, "insert / sweep"), (base.IMG_SEQ_C, "lift / 保留")]
    for i, (path, cap) in enumerate(seq):
        left = 0.8 + i * 4.15
        base._add_panel(slide, left, 1.45, 3.7, 2.55)
        base._image_or_placeholder(slide, path, left + 0.1, 1.55, 3.5, 2.15)
        base._add_text(slide, cap, left + 0.2, 3.75, 3.3, 0.2, size=10, color=base.MUTED, align=PP_ALIGN.CENTER)
        if i < 2:
            base._add_arrow(slide, left + 3.82, 2.72, left + 4.05, 2.72, color=base.GREEN)
    base._add_bullets(
        slide,
        [
            "语义轨迹提供路径进度、路径偏差、相对高度等可诊断量。",
            "Auto-Calibration 根据粒子堆高调整 entry height、insert depth、lift height。",
            "低层策略负责接触扰动补偿，而不是重新学习整条舀取轨迹。",
        ],
        1.0,
        4.7,
        11.25,
        1.45,
        size=13,
        gap=0.48,
        bullet_color=base.GREEN,
    )
    _footer(slide, idx)


def slide_contacteval(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "ContactEval：训练和安全评估解耦", "防止策略为了规避碰撞惩罚而不执行递送动作")
    rows = [
        ["维度", "指标", "解释"],
        ["舀取有效性", "Scoop Yield End / Retention", "离开碗时有效载荷与运输稳定性"],
        ["阶段推进", "Stage2 Reached / Delivery Ready", "是否真的进入近口递送区域"],
        ["接触风险", "Mouth Fmax / Impulse / Contact Time", "口部接触力、冲量和持续时间"],
        ["任务成功", "final reached + mouth touched", "到达最终阶段且实际触达 mouth proxy"],
    ]
    base._add_table(slide, rows, 0.85, 1.45, 6.7, 3.8, font_size=9)
    base._add_panel(slide, 8.0, 1.55, 4.25, 3.8, fill=RGBColor(240, 253, 244))
    base._add_text(slide, "协议要点", 8.34, 1.9, 1.8, 0.28, size=16, color=base.INK, bold=True)
    base._add_bullets(
        slide,
        [
            "训练只保留勺具和食物的关键物理交互。",
            "评估阶段打开 mouth/face 代理几何和接触传感。",
            "安全指标必须和阶段到达率联合解释。",
            "该协议可在零风险环境中筛选高风险策略。",
        ],
        8.34,
        2.48,
        3.25,
        2.1,
        size=11,
        gap=0.47,
        bullet_color=base.RED,
    )
    _footer(slide, idx)


def slide_main_results(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "主实验结果：PPO-Full 提升端到端成功率", "论文 Table I 和 Fig.3：50 episodes，300/800 粒子负载")
    base._image_or_placeholder(slide, FIG_MAIN, 0.7, 1.28, 6.25, 3.55)
    rows = [
        ["方法", "Success p300", "Success p800", "Retention p300/p800"],
        ["Park-FSM", "0.120", "0.140", "0.300 / 0.260"],
        ["Traj-Improve", "0.180", "0.220", "0.360 / 0.370"],
        ["PPO-Full", "0.380", "0.420", "0.450 / 0.440"],
    ]
    base._add_table(slide, rows, 7.25, 1.48, 4.95, 1.95, font_size=9)
    base._add_bullets(
        slide,
        [
            "PPO-Full 相比 Park-FSM 约三倍提升，p300/p800 下均显著优于 Park-FSM。",
            "Scoop Yield End 达到 0.085/0.090，说明闭环残差补偿能减少离碗和运输阶段损失。",
            "Mouth Fmax 较高需要结合 Stage2/Delivery Ready 解读，不能简单等价为更危险。",
        ],
        7.35,
        3.72,
        4.65,
        1.85,
        size=11,
        gap=0.52,
        bullet_color=base.BLUE,
    )
    _note(slide, "图片来源：ICCA3+(16).pdf, Fig. 3。")
    _footer(slide, idx)


def slide_ablation(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide)
    base._add_title(slide, "消融实验：语义轨迹和自动校准都不可省", "论文 Table II 和 Fig.4：验证 Point-Scoop 与 Fixed-Semantic 的影响")
    base._image_or_placeholder(slide, FIG_ABL, 0.72, 1.32, 6.2, 3.55)
    rows = [
        ["版本", "核心去除项", "主要现象"],
        ["AblA", "去除语义舀取轨迹", "Success 降至 0.220/0.240，接触风险升高"],
        ["AblB", "关闭 Auto-Calibration", "p800 Success 降至 0.270，Retention 降至 0.315"],
        ["PPO-Full", "完整方法", "Success 0.380/0.420，Retention 0.450/0.440"],
    ]
    base._add_table(slide, rows, 7.22, 1.48, 4.98, 2.3, font_size=8)
    base._add_bullets(
        slide,
        [
            "AblA 的峰值舀取量并不低，但离碗后有效载荷下降，说明过程约束决定保留能力。",
            "AblB 在高粒子负载下退化明显，说明命令层自适应能缓解粒子堆高变化。",
            "消融结果形成证据链：语义规划负责动作结构，残差策略负责接触补偿。",
        ],
        7.35,
        4.08,
        4.55,
        1.55,
        size=11,
        gap=0.47,
        bullet_color=base.ORANGE,
    )
    _note(slide, "图片来源：ICCA3+(16).pdf, Fig. 4。")
    _footer(slide, idx)


def slide_takeaway(prs: Presentation, idx: int) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    base._set_bg(slide, RGBColor(15, 23, 42))
    base._add_text(slide, "总结与后续工作", 0.85, 0.7, 4.3, 0.45, size=27, color=RGBColor(255, 255, 255), bold=True)
    cards = [
        ("核心结论", "语义参考 + 残差补偿能同时提高舀取有效载荷和阶段推进能力。"),
        ("安全评估", "ContactEval 把“未到达口部”和“安全触达口部”区分开来。"),
        ("项目价值", "当前 IsaacLab 项目保留了训练、基线、评估、图表和 PPT 生成链路。"),
        ("下一步", "真实机器人验证、视觉和力觉闭环、CBF 等显式安全约束。"),
    ]
    for i, (title, body) in enumerate(cards):
        left = 0.95 + (i % 2) * 6.0
        top = 1.85 + (i // 2) * 1.78
        base._add_panel(slide, left, top, 5.35, 1.22, fill=RGBColor(30, 41, 59))
        base._add_text(slide, title, left + 0.28, top + 0.23, 2.0, 0.24, size=15, color=RGBColor(255, 255, 255), bold=True)
        base._add_text(slide, body, left + 0.28, top + 0.61, 4.65, 0.32, size=11, color=RGBColor(203, 213, 225))
    base._add_text(slide, "Q&A", 5.62, 6.36, 2.1, 0.42, size=25, color=RGBColor(255, 255, 255), bold=True, align=PP_ALIGN.CENTER)
    base._add_text(slide, f"{idx:02d}", 12.35, 7.05, 0.4, 0.2, size=8, color=RGBColor(148, 163, 184), align=PP_ALIGN.RIGHT)


def write_notes() -> None:
    OUT_NOTES.write_text(
        """# ICCA3 RM65 Feeding 中文 PPT 演讲备注

建议讲法：12 页适合 10-12 分钟会议汇报。若严格 10 分钟，主结果和消融各控制在 70 秒内。

## 核心主线
论文不是只提出一个 PPO 策略，而是提出“语义参考、残差补偿、安全评估”三层闭环。

## 必讲结果
- PPO-Full 在 p300/p800 下 Success 为 0.380/0.420。
- Park-FSM 为 0.120/0.140，Traj-Improve 为 0.180/0.220。
- AblA 去掉语义轨迹后 Success 下降到 0.220/0.240，且近口接触风险升高。
- AblB 去掉 Auto-Calibration 后 p800 Success 下降到 0.270。

## 表达边界
Mouth Fmax 更高不能孤立解读。必须结合 Stage2 Reached 和 Delivery Ready，因为没送到口部的策略会“被动安全”。

## 项目连接
当前 IsaacLab 项目中包含 RM65 任务配置、PPO 训练脚本、Park-FSM 和 Traj-Improve 基线、ContactEval 指标输出和论文图表生成脚本。
""",
        encoding="utf-8",
    )


def build_deck() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(base.W_IN)
    prs.slide_height = Inches(base.H_IN)

    slide_title(prs)
    slide_problem(prs, 2)
    slide_contribution(prs, 3)
    slide_project(prs, 4)
    slide_task_model(prs, 5)
    slide_arch(prs, 6)
    slide_policy(prs, 7)
    slide_scoop(prs, 8)
    slide_contacteval(prs, 9)
    slide_main_results(prs, 10)
    slide_ablation(prs, 11)
    slide_takeaway(prs, 12)

    prs.save(str(OUT_PPTX))
    write_notes()
    print(f"Wrote {OUT_PPTX}")
    print(f"Wrote {OUT_NOTES}")


if __name__ == "__main__":
    build_deck()
