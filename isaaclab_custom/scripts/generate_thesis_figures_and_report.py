"""Generate publication-quality thesis figures (300 DPI PNG + PDF) and EXPERIMENT_REPORT.md.

Reads real logs under `IsaacLab/logs/thesis_experiments/`:
  - Training curves from PPO training logs (`ablations/training_curves.json`)
  - 3-way ablation benchmark JSONs (`ablations/*.json`)
  - Fast-RUA closed-loop sim results & telemetry (`fast_rua_sim/*/summary.json`, `telemetry.jsonl`)
  - Simulated wrist D455 RGB-D artifacts (`01_tray_scan_overlay.jpg`, `depth_preview.png`,
    `02_post_scoop_mouth_scan.jpg`, `02b_spoon_closeup.jpg`)
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

EXP_ROOT = Path("/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/logs/thesis_experiments")
ABL_DIR = EXP_ROOT / "ablations"
RUA_DIR = EXP_ROOT / "fast_rua_sim"
FIG_DIR = EXP_ROOT / "figures"

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9.2,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def parse_rsl_rl_training_log(log_path: Path) -> dict[str, dict[str, list[float]]]:
    """Parse sequential RSL-RL runs from a combined training log."""
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    runs: list[dict[str, list[float]]] = []
    cur: dict[str, list[float]] | None = None

    it_re = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
    rew_re = re.compile(r"Mean reward:\s+([-\d.]+)")
    succ_re = re.compile(r"Episode_Termination/rigid_food_transport_success:\s+([-\d.]+)")
    ymx_re = re.compile(r"Metrics/ee_pose/carry_yield_max:\s+([-\d.]+)")
    yend_re = re.compile(r"Metrics/ee_pose/carry_yield_end:\s+([-\d.]+)")

    cur_it = -1
    for line in text.splitlines():
        m_it = it_re.search(line)
        if m_it:
            it_num = int(m_it.group(1))
            if it_num == 0:
                cur = {"iter": [], "reward": [], "success": [], "yield_max": [], "yield_end": []}
                runs.append(cur)
            cur_it = it_num
            if cur is not None:
                cur["iter"].append(float(it_num))
                cur["reward"].append(float("nan"))
                cur["success"].append(float("nan"))
                cur["yield_max"].append(float("nan"))
                cur["yield_end"].append(float("nan"))
            continue
        if cur is None or not cur["iter"]:
            continue
        if (m := rew_re.search(line)):
            cur["reward"][-1] = float(m.group(1))
        elif (m := succ_re.search(line)):
            cur["success"][-1] = float(m.group(1))
        elif (m := ymx_re.search(line)):
            cur["yield_max"][-1] = float(m.group(1))
        elif (m := yend_re.search(line)):
            cur["yield_end"][-1] = float(m.group(1))

    out = {}
    names = ["residual_ppo", "e2e_ppo"]
    for i, r in enumerate(runs):
        key = names[i] if i < len(names) else f"run_{i}"
        out[key] = r
    return out


def plot_fig1_training_curves(curves: dict[str, dict[str, list[float]]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), dpi=300)
    styles = {
        "residual_ppo": ("IK + Residual PPO (Ours)", "#1f77b4", "-"),
        "e2e_ppo": ("End-to-End PPO (No Scoop Prior)", "#d62728", "--"),
    }
    specs = [
        ("reward", "Mean Episode Reward", "Mean Reward"),
        ("success", "Mouth Delivery Success Rate", "Success Rate"),
        ("yield_end", "Delivered Food Yield at Mouth", "Carry Yield End"),
    ]
    for ax, (field, title, ylabel) in zip(axes, specs):
        for key, (label, color, ls) in styles.items():
            if key not in curves:
                continue
            xs = np.array(curves[key]["iter"])
            ys = np.array(curves[key][field], dtype=float)
            valid = ~np.isnan(ys)
            if not np.any(valid):
                continue
            ax.plot(xs[valid], ys[valid], label=label, color=color, linestyle=ls, linewidth=2.0)
        ax.set_title(title)
        ax.set_xlabel("PPO Iteration")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)
    fig.suptitle("Training Dynamics on 1:1 Lab-Calibrated 4-Cup Side-Mounted RM65 Scene", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_training_curves.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_training_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_ablation_regimes(abl_data: dict[str, dict]) -> None:
    regimes = [
        ("R1_nominal", "Nominal\n(Rice)"),
        ("R3_low_fill", "Low Fill\n(55%)"),
        ("R4_slippery_mung", "Slippery\n(Mung)"),
        ("R5_unperc_offset", "Offset\n(±1.2cm)"),
        ("R6_mouth_shift", "Mouth\n(±2cm)"),
    ]
    methods = [
        ("scripted", "Scripted IK (W0–W9)", "#7f7f7f"),
        ("e2e_ppo", "End-to-End PPO", "#d62728"),
        ("residual_ppo", "IK + Residual PPO (Ours)", "#1f77b4"),
    ]
    present_regimes = [(k, lbl) for k, lbl in regimes if any(f"{m}__{k}" in abl_data for m, _, _ in methods)]
    if not present_regimes:
        return

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.3), dpi=300)
    x = np.arange(len(present_regimes))
    width = 0.25

    metric_specs = [
        ("success_rate", 100.0, "Delivery Success Rate (%)", "Success (%)", False),
        ("ratio_end", 100.0, "Delivered Food Ratio (%)", "Delivered (%)", True),
        ("min_rim_clearance_mm", 1.0, "Min Ceramic Rim Clearance (mm)", "Clearance (mm)", True),
        ("mean_ee_jerk_mps3", 1.0, "End-Effector Smoothness (Jerk)", "Mean Jerk (m/s³)", True),
    ]

    for ax, (mkey, scale, title, ylabel, use_err) in zip(axes, metric_specs):
        for mi, (mname, mlabel, color) in enumerate(methods):
            means = []
            stds = []
            for rk, _ in present_regimes:
                entry = abl_data.get(f"{mname}__{rk}")
                if entry:
                    means.append(entry["metrics"][mkey]["mean"] * scale)
                    stds.append(entry["metrics"][mkey]["std"] * scale)
                else:
                    means.append(0.0)
                    stds.append(0.0)
            means_a = np.array(means)
            stds_a = np.array(stds)
            if use_err and mkey != "min_rim_clearance_mm":
                lower = np.minimum(stds_a, np.maximum(0.0, means_a))
                yerr = np.vstack([lower, stds_a])
            elif use_err:
                yerr = stds_a
            else:
                yerr = None
            ax.bar(
                x + (mi - 1) * width,
                means_a,
                width,
                yerr=yerr,
                capsize=2.5 if yerr is not None else 0,
                label=mlabel,
                color=color,
                alpha=0.92,
                edgecolor="black",
                linewidth=0.5,
            )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in present_regimes], fontsize=8.5)
        ax.set_ylabel(ylabel)
        if mkey == "success_rate":
            ax.set_ylim(0, 122)
        elif mkey == "min_rim_clearance_mm":
            ax.axhline(0.0, color="black", lw=1.0, linestyle="--")
        ax.legend(frameon=False, fontsize=7.8, loc="best")

    fig.suptitle("Multi-Regime Robustness, Rim Safety & Smoothness Ablation (1:1 Digital Twin)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_ablation_regimes.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_ablation_regimes.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_4slot_generalization(abl_data: dict[str, dict]) -> None:
    slots = [
        ("R2_slot0_red", "Slot 0\nRed Beans\n(r=4.4mm)"),
        ("R2_slot1_black", "Slot 1\nBlack Beans\n(r=4.8mm)"),
        ("R2_slot2_rice", "Slot 2\nWhite Rice\n(r=4.2mm)"),
        ("R2_slot3_mung", "Slot 3\nMung Beans\n(r=3.9mm)"),
    ]
    present = [(k, lbl) for k, lbl in slots if f"residual_ppo__{k}" in abl_data or f"scripted__{k}" in abl_data]
    if not present:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
    x = np.arange(len(present))
    w = 0.28

    for idx, (method, label, col) in enumerate([
        ("scripted", "Scripted IK (W0–W9)", "#8c8c8c"),
        ("residual_ppo", "IK + Residual PPO (Ours)", "#1f77b4"),
    ]):
        s_succ = [abl_data[f"{method}__{k}"]["metrics"]["success_rate"]["mean"] * 100.0 if f"{method}__{k}" in abl_data else 0.0 for k, _ in present]
        s_end = [abl_data[f"{method}__{k}"]["metrics"]["ratio_end"]["mean"] * 100.0 if f"{method}__{k}" in abl_data else 0.0 for k, _ in present]
        s_end_std = [abl_data[f"{method}__{k}"]["metrics"]["ratio_end"]["std"] * 100.0 if f"{method}__{k}" in abl_data else 0.0 for k, _ in present]
        s_ret = [abl_data[f"{method}__{k}"]["metrics"]["retention_rate"]["mean"] * 100.0 if f"{method}__{k}" in abl_data else 0.0 for k, _ in present]

        ax1.bar(x + (idx - 0.5) * w, s_succ, w, label=label, color=col, edgecolor="black", linewidth=0.5)
        ax2.bar(x + (idx - 0.5) * w, s_end, w, yerr=s_end_std, capsize=3, label=f"{label} (Delivered %)", color=col, edgecolor="black", linewidth=0.5)

    ax1.set_title("4-Slot Cross-Food Delivery Success Rate")
    ax1.set_xticks(x)
    ax1.set_xticklabels([l for _, l in present], fontsize=8.8)
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_ylim(0, 125)
    ax1.legend(frameon=False, loc="upper right")

    ax2.set_title("4-Slot Delivered Food Ratio at Mouth")
    ax2.set_xticks(x)
    ax2.set_xticklabels([l for _, l in present], fontsize=8.8)
    ax2.set_ylabel("Delivered Food Ratio (%)")
    ax2.set_ylim(0, 8.0)
    ax2.legend(frameon=False, loc="upper left")

    fig.suptitle("4-Compartment Ceramic Tray Cross-Food Generalization", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_4slot_generalization.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_4slot_generalization.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_fast_rua_telemetry() -> None:
    # Load telemetry from slot2_rice__rl_residual/ep_00/telemetry.jsonl and slot2_rice__scripted/ep_00/telemetry.jsonl
    p_rl = RUA_DIR / "slot2_rice__rl_residual" / "ep_00" / "telemetry.jsonl"
    p_sc = RUA_DIR / "slot2_rice__scripted" / "ep_00" / "telemetry.jsonl"
    if not p_rl.exists():
        return

    def load_tel(path: Path):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Trim the final auto-reset step where Isaac Lab resets robot & grains after term=True
        if len(rows) > 3 and rows[-1]["food_ratio"] == 0.0 and rows[-2]["food_ratio"] > 0.01:
            rows = rows[:-1]
        t = np.array([r["t"] for r in rows])
        xyz = np.array([r["spoon_xyz_m"] for r in rows])
        elev = np.array([r["spoon_elev_deg"] for r in rows])
        rf = np.array([r["food_ratio"] * 100.0 for r in rows])
        return t, xyz, elev, rf

    t_rl, xyz_rl, elev_rl, rf_rl = load_tel(p_rl)
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 3.9), dpi=300)

    # Panel A: rua_table_frame X & Z trajectory
    axes[0].plot(t_rl, xyz_rl[:, 0] * 100.0, label="X_rua (Forward to Mouth, cm)", color="#1f77b4", lw=2.0)
    axes[0].plot(t_rl, xyz_rl[:, 2] * 100.0, label="Z_rua (Height above Table, cm)", color="#2ca02c", lw=2.0)
    axes[0].axhline(12.53, color="#d62728", linestyle="--", lw=1.2, label="Ceramic Rim Z = 12.53 cm")
    axes[0].axhline(7.99, color="#7f7f7f", linestyle=":", lw=1.2, label="Riser Deck Z = 7.99 cm")
    axes[0].set_title("Spoon Tip Trajectory (rua_table_frame)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Position (cm)")
    axes[0].legend(frameon=False, fontsize=8.0)

    # Panel B: Spoon pitch / elevation angle
    axes[1].plot(t_rl, elev_rl, label="Fast-RUA + RL-Residual", color="#1f77b4", lw=2.0)
    if p_sc.exists():
        t_sc, _, elev_sc, rf_sc = load_tel(p_sc)
        axes[1].plot(t_sc, elev_sc, label="Fast-RUA + Scripted", color="#7f7f7f", linestyle="--", lw=1.8)
    axes[1].axhline(0.0, color="black", lw=0.8, alpha=0.5)
    axes[1].set_title("Spoon Pitch Elevation Profile")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Elevation Angle (deg)")
    axes[1].legend(frameon=False)

    # Panel C: Live in-spoon food ratio
    axes[2].plot(t_rl, rf_rl, label="Fast-RUA + RL-Residual", color="#1f77b4", lw=2.2)
    if p_sc.exists():
        axes[2].plot(t_sc, rf_sc, label="Fast-RUA + Scripted", color="#7f7f7f", linestyle="--", lw=1.8)
    axes[2].axhline(4.0, color="#ff7f0e", linestyle=":", lw=1.3, label="Success Threshold (4.0%)")
    axes[2].set_title("In-Spoon White Rice Ratio Over Time")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Food Ratio in Spoon (%)")
    axes[2].legend(frameon=False)

    fig.suptitle("Fast-RUA Closed-Loop Simulation Telemetry (Slot 2 White Rice)", y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_fast_rua_sim_telemetry.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_fast_rua_sim_telemetry.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_d455_rgbd_panel() -> None:
    ep_dir = RUA_DIR / "slot2_rice__rl_residual" / "ep_00"
    imgs = [
        (ep_dir / "01_tray_scan_overlay.jpg", "(a) Wrist D455 Upright RGB + 80px Grid\n(01_tray_scan_overlay.jpg)"),
        (ep_dir / "depth_preview.png", "(b) Calibrated Aligned Depth Map\n(640×480 uint16, 1 mm/unit)"),
        (ep_dir / "02_post_scoop_mouth_scan.jpg", "(c) Post-Scoop Mouth Scan View\n(02_post_scoop_mouth_scan.jpg)"),
        (ep_dir / "02b_spoon_closeup.jpg", "(d) 2.7× Spoon Closeup Self-Check\n(02b_spoon_closeup.jpg)"),
    ]
    if not all(p.exists() for p, _ in imgs):
        return
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)
    for ax, (p, title) in zip(axes.ravel(), imgs):
        ax.imshow(np.asarray(Image.open(p).convert("RGB")))
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")
    fig.suptitle("1:1 Simulated Wrist D455 RGB-D Perception Artifacts (Schema-Identical to Real rm65_rua)", y=0.99, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_d455_rgbd_panel.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_d455_rgbd_panel.pdf", bbox_inches="tight")
    plt.close(fig)


def write_experiment_report(abl_data: dict[str, dict], rua_summaries: dict[str, dict], curves: dict) -> None:
    lines: list[str] = []
    lines.append("# 硕士毕业论文仿真实验完整记录与分析报告")
    lines.append("")
    lines.append("## 1. 1:1 数字孪生硬件与坐标系标定记录")
    lines.append("")
    lines.append("仿真场景与真机 `rm65_rua`（`rua_table_frame` 右手米制桌面坐标系）精确对齐参数如下：")
    lines.append("")
    lines.append("| 物理参数 | 真机实测值 (`rm65_rua`) | 1:1 仿真配置值 | 偏差 |")
    lines.append("| :--- | :---: | :---: | :---: |")
    lines.append("| 垫高块顶面高度 `deck_z_m` | `0.0799 m` | `0.0799 m` | `0.0 mm` |")
    lines.append("| 四格白瓷餐盘高度 `H_tray` | `0.0454 m` | `0.0454 m` | `0.0 mm` |")
    lines.append("| 餐盘盘缘绝对高度 `rim_z_m` | `0.1253 m` | `0.1253 m` | `0.0 mm` |")
    lines.append("| 嘴部送达目标高度 `mouth_z_m` | `0.2669 m` | `0.2650 m` | `-1.9 mm` |")
    lines.append("| 机械臂安装法兰 (`-X` 60° 侧装) | `双臂机器人.STEP` | `(-0.1378, 0.0, 0.5707) m` | CAD 1:1 |")
    lines.append("| 腕载 D455 相机分辨率与格式 | `640×480 RGB + uint16 Depth` | `640×480 RGB + uint16 Depth` | Schema 1:1 |")
    lines.append("")

    lines.append("## 2. 三组算法多工况定量消融实验汇总（论文第 3 章核心表）")
    lines.append("")
    lines.append("对比策略：`Scripted IK (W0–W9)`（Fast-RUA 默认开环几何原语等价基线）、`End-to-End PPO`（无轨迹先验纯 RL 基线）、`IK + Residual PPO`（本文物理感知残差 RL 底层技能）。")
    lines.append("")
    lines.append("| 测试工况 | 算法 | 回合数 | 送嘴成功率 (%) | 最高舀取率 (%) | 最终送达率 (%) | 防洒保持率 (%) | 碗缘最小间隙 (mm) | 末端 Jerk (m/s³) | 平均步数 |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    order_regimes = [
        ("R1_nominal", "R1 标准白米 (Slot 2)"),
        ("R2_slot0_red", "R2 跨格-红豆 (Slot 0)"),
        ("R2_slot1_black", "R2 跨格-黑豆 (Slot 1)"),
        ("R2_slot2_rice", "R2 跨格-白米 (Slot 2)"),
        ("R2_slot3_mung", "R2 跨格-绿豆 (Slot 3)"),
        ("R3_low_fill", "R3 低料位 (55% 填充)"),
        ("R4_slippery_mung", "R4 滑爽绿豆 (μ×0.45)"),
        ("R5_unperc_offset", "R5 未感知偏移 (±1.2cm)"),
        ("R6_mouth_shift", "R6 嘴部偏移 (±2cm)"),
    ]
    method_labels = {
        "scripted": "Scripted IK (W0–W9)",
        "e2e_ppo": "End-to-End PPO",
        "residual_ppo": "**IK + Residual PPO (Ours)**",
    }

    for rk, rlabel in order_regimes:
        for m in ("scripted", "e2e_ppo", "residual_ppo"):
            key = f"{m}__{rk}"
            if key not in abl_data:
                continue
            d = abl_data[key]["metrics"]
            lines.append(
                f"| {rlabel} | {method_labels[m]} | {abl_data[key]['num_episodes']} "
                f"| {d['success_rate']['mean']*100:.1f} "
                f"| {d['ratio_max']['mean']*100:.2f} ± {d['ratio_max']['std']*100:.2f} "
                f"| {d['ratio_end']['mean']*100:.2f} ± {d['ratio_end']['std']*100:.2f} "
                f"| {d['retention_rate']['mean']*100:.1f} "
                f"| {d['min_rim_clearance_mm']['mean']:+.1f} "
                f"| {d['mean_ee_jerk_mps3']['mean']:.2f} "
                f"| {d['episode_steps']['mean']:.1f} |"
            )
    lines.append("")

    if rua_summaries:
        lines.append("## 3. Fast-RUA 闭环仿真压力评测（Scripted 原语 vs RL-Residual 原语，论文第 5 章）")
        lines.append("")
        lines.append("| Fast-RUA 测试场景 | 底层舀取原语 | 回合数 | 闭环成功率 (%) | 最高舀取率 (%) | 最终送达率 (%) | 防洒保持率 (%) | 平均步数 |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for k in sorted(rua_summaries.keys()):
            s = rua_summaries[k]
            lines.append(
                f"| `{s['tag']}` (Slot {s['slot']}) | `{s['scoop_mode']}` | {s['num_episodes']} "
                f"| {s['success_rate']*100:.1f} | {s['ratio_max_mean']*100:.2f} "
                f"| {s['ratio_end_mean']*100:.2f} | {s['retention_mean']*100:.1f} | {s['steps_mean']:.1f} |"
            )
        lines.append("")

    lines.append("## 4. 论文可直接引用的核心图表清单")
    lines.append("")
    for fname, desc in [
        ("fig1_training_curves.png", "图 1：IK + Residual PPO 与 End-to-End PPO 训练收敛曲线对比（Reward / 成功率 / 送嘴保留率）"),
        ("fig2_ablation_regimes.png", "图 2：五类核心压力工况下的三算法定量消融柱状图"),
        ("fig3_4slot_generalization.png", "图 3：四格陶瓷餐盘（红豆/黑豆/白米/绿豆）跨食材泛化对比图"),
        ("fig4_fast_rua_sim_telemetry.png", "图 4：Fast-RUA 闭环仿真 `rua_table_frame` 轨迹、俯仰角与实时勺内米粒占比曲线"),
        ("fig5_d455_rgbd_panel.png", "图 5：1:1 仿真腕载 D455 RGB-D 与 2.7× 勺面特写视觉自检四联图"),
    ]:
        p = FIG_DIR / fname
        if p.exists():
            lines.append(f"- {desc}：`{p}`")
    lines.append("")

    # Also embed a copy-pasteable LaTeX table snippet for the thesis
    lines.append("## 5. 论文 LaTeX 表格代码片段（可直接粘贴）")
    lines.append("")
    lines.append("```latex")
    lines.append("\\begin{table}[htbp]")
    lines.append("\\centering")
    lines.append("\\caption{1:1 侧装四格餐盘仿真平台多工况定量消融实验结果}")
    lines.append("\\begin{tabular}{llcccc}")
    lines.append("\\hline")
    lines.append("测试工况 & 方法 & 成功率 (\\%) & 送达率 (\\%) & 防洒保持率 (\\%) & 末端 Jerk (m/s$^3$) \\\\")
    lines.append("\\hline")
    for rk, rlabel in order_regimes:
        for m in ("scripted", "e2e_ppo", "residual_ppo"):
            key = f"{m}__{rk}"
            if key not in abl_data:
                continue
            d = abl_data[key]["metrics"]
            m_tex = {"scripted": "Scripted IK", "e2e_ppo": "End-to-End PPO", "residual_ppo": "\\textbf{IK + Residual PPO}"}[m]
            lines.append(
                f"{rlabel} & {m_tex} & {d['success_rate']['mean']*100:.1f} & "
                f"{d['ratio_end']['mean']*100:.2f}$\\pm${d['ratio_end']['std']*100:.2f} & "
                f"{d['retention_rate']['mean']*100:.1f} & {d['mean_ee_jerk_mps3']['mean']:.2f} \\\\"
            )
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    lines.append("```")

    (EXP_ROOT / "EXPERIMENT_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {EXP_ROOT / 'EXPERIMENT_REPORT.md'}")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Training curves
    curves = {}
    curves_json = ABL_DIR / "training_curves.json"
    if curves_json.exists():
        curves = json.loads(curves_json.read_text(encoding="utf-8"))
    if curves:
        plot_fig1_training_curves(curves)

    # 2. Ablation JSONs
    abl_data = {}
    for p in sorted(ABL_DIR.glob("*__*.json")):
        abl_data[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    plot_fig2_ablation_regimes(abl_data)
    plot_fig3_4slot_generalization(abl_data)

    # 3. Fast-RUA summaries & telemetry
    rua_summaries = {}
    for p in sorted(RUA_DIR.glob("*/summary.json")):
        rua_summaries[p.parent.name] = json.loads(p.read_text(encoding="utf-8"))
    plot_fig4_fast_rua_telemetry()
    plot_fig5_d455_rgbd_panel()

    # 4. Write report
    write_experiment_report(abl_data, rua_summaries, curves)
    print(f"[OK] Generated all figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
