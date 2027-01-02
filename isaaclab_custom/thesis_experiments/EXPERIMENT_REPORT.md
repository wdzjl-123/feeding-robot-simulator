# 硕士毕业论文仿真实验完整记录与分析报告

## 1. 1:1 数字孪生硬件与坐标系标定记录

仿真场景与真机 `rm65_rua`（`rua_table_frame` 右手米制桌面坐标系）精确对齐参数如下：

| 物理参数 | 真机实测值 (`rm65_rua`) | 1:1 仿真配置值 | 偏差 |
| :--- | :---: | :---: | :---: |
| 垫高块顶面高度 `deck_z_m` | `0.0799 m` | `0.0799 m` | `0.0 mm` |
| 四格白瓷餐盘高度 `H_tray` | `0.0454 m` | `0.0454 m` | `0.0 mm` |
| 餐盘盘缘绝对高度 `rim_z_m` | `0.1253 m` | `0.1253 m` | `0.0 mm` |
| 嘴部送达目标高度 `mouth_z_m` | `0.2669 m` | `0.2650 m` | `-1.9 mm` |
| 机械臂安装法兰 (`-X` 60° 侧装) | `双臂机器人.STEP` | `(-0.1378, 0.0, 0.5707) m` | CAD 1:1 |
| 腕载 D455 相机分辨率与格式 | `640×480 RGB + uint16 Depth` | `640×480 RGB + uint16 Depth` | Schema 1:1 |

## 2. 三组算法多工况定量消融实验汇总（论文第 3 章核心表）

对比策略：`Scripted IK (W0–W9)`（Fast-RUA 默认开环几何原语等价基线）、`End-to-End PPO`（无轨迹先验纯 RL 基线）、`IK + Residual PPO`（本文物理感知残差 RL 底层技能）。

| 测试工况 | 算法 | 回合数 | 送嘴成功率 (%) | 最高舀取率 (%) | 最终送达率 (%) | 防洒保持率 (%) | 碗缘最小间隙 (mm) | 末端 Jerk (m/s³) | 平均步数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| R1 标准白米 (Slot 2) | Scripted IK (W0–W9) | 10 | 90.0 | 10.57 ± 2.04 | 4.93 ± 0.81 | 48.4 | +3.7 | 31.30 | 154.4 |
| R1 标准白米 (Slot 2) | End-to-End PPO | 10 | 0.0 | 4.36 ± 8.96 | 2.86 ± 5.79 | 14.2 | -7.4 | 111.92 | 360.0 |
| R1 标准白米 (Slot 2) | **IK + Residual PPO (Ours)** | 10 | 90.0 | 10.71 ± 0.85 | 4.71 ± 0.65 | 44.6 | +3.8 | 28.65 | 156.2 |
| R2 跨格-红豆 (Slot 0) | Scripted IK (W0–W9) | 5 | 100.0 | 9.86 ± 1.53 | 5.00 ± 0.00 | 52.0 | +1.6 | 13.82 | 331.8 |
| R2 跨格-红豆 (Slot 0) | **IK + Residual PPO (Ours)** | 5 | 100.0 | 9.86 ± 0.95 | 5.43 ± 0.57 | 55.5 | +1.0 | 13.48 | 339.2 |
| R2 跨格-黑豆 (Slot 1) | Scripted IK (W0–W9) | 5 | 80.0 | 10.14 ± 1.14 | 4.29 ± 0.45 | 43.1 | +3.1 | 17.88 | 276.8 |
| R2 跨格-黑豆 (Slot 1) | **IK + Residual PPO (Ours)** | 5 | 80.0 | 9.43 ± 0.95 | 4.29 ± 0.64 | 45.6 | +3.2 | 17.32 | 279.2 |
| R2 跨格-白米 (Slot 2) | Scripted IK (W0–W9) | 5 | 100.0 | 10.43 ± 1.73 | 5.57 ± 0.53 | 54.7 | +3.7 | 32.48 | 131.4 |
| R2 跨格-白米 (Slot 2) | **IK + Residual PPO (Ours)** | 5 | 100.0 | 10.57 ± 1.14 | 5.14 ± 0.53 | 49.7 | +3.8 | 30.98 | 131.2 |
| R2 跨格-绿豆 (Slot 3) | Scripted IK (W0–W9) | 5 | 100.0 | 10.43 ± 1.16 | 5.86 ± 0.29 | 56.6 | +2.7 | 22.99 | 204.0 |
| R2 跨格-绿豆 (Slot 3) | **IK + Residual PPO (Ours)** | 5 | 100.0 | 10.43 ± 0.73 | 6.00 ± 0.57 | 57.7 | +2.3 | 23.56 | 208.8 |
| R3 低料位 (55% 填充) | Scripted IK (W0–W9) | 10 | 100.0 | 10.78 ± 0.83 | 8.05 ± 0.97 | 75.1 | +3.1 | 30.77 | 134.4 |
| R3 低料位 (55% 填充) | End-to-End PPO | 10 | 0.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 | +2.5 | 127.67 | 360.0 |
| R3 低料位 (55% 填充) | **IK + Residual PPO (Ours)** | 10 | 100.0 | 12.08 ± 2.02 | 8.18 ± 0.83 | 69.5 | +3.4 | 30.90 | 133.7 |
| R4 滑爽绿豆 (μ×0.45) | Scripted IK (W0–W9) | 10 | 100.0 | 10.50 ± 1.11 | 8.07 ± 0.56 | 77.4 | +2.9 | 22.73 | 207.6 |
| R4 滑爽绿豆 (μ×0.45) | End-to-End PPO | 10 | 0.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 | -17.3 | 28.77 | 360.0 |
| R4 滑爽绿豆 (μ×0.45) | **IK + Residual PPO (Ours)** | 10 | 100.0 | 10.86 ± 1.35 | 8.36 ± 0.85 | 77.7 | +3.1 | 22.69 | 208.3 |
| R5 未感知偏移 (±1.2cm) | Scripted IK (W0–W9) | 10 | 100.0 | 8.86 ± 1.64 | 4.57 ± 0.65 | 53.6 | +4.5 | 31.00 | 139.4 |
| R5 未感知偏移 (±1.2cm) | End-to-End PPO | 10 | 0.0 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.0 | -4.5 | 113.31 | 360.0 |
| R5 未感知偏移 (±1.2cm) | **IK + Residual PPO (Ours)** | 10 | 100.0 | 11.07 ± 1.16 | 5.14 ± 0.70 | 46.9 | +4.5 | 30.47 | 136.9 |
| R6 嘴部偏移 (±2cm) | Scripted IK (W0–W9) | 10 | 100.0 | 11.21 ± 1.06 | 6.29 ± 0.77 | 56.5 | +3.8 | 31.68 | 128.6 |
| R6 嘴部偏移 (±2cm) | End-to-End PPO | 10 | 0.0 | 10.93 ± 10.57 | 7.00 ± 6.17 | 42.4 | -24.9 | 95.30 | 360.0 |
| R6 嘴部偏移 (±2cm) | **IK + Residual PPO (Ours)** | 10 | 100.0 | 11.00 ± 1.32 | 6.07 ± 0.58 | 55.6 | +3.9 | 31.30 | 128.4 |

## 3. Fast-RUA 闭环仿真压力评测（Scripted 原语 vs RL-Residual 原语，论文第 5 章）

| Fast-RUA 测试场景 | 底层舀取原语 | 回合数 | 闭环成功率 (%) | 最高舀取率 (%) | 最终送达率 (%) | 防洒保持率 (%) | 平均步数 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `slot0_red` (Slot 0) | `rl_residual` | 3 | 100.0 | 8.81 | 5.24 | 59.4 | 330.0 |
| `slot0_red` (Slot 0) | `scripted` | 3 | 100.0 | 8.57 | 4.76 | 55.6 | 335.3 |
| `slot2_offset` (Slot 2) | `rl_residual` | 3 | 100.0 | 10.48 | 4.52 | 43.5 | 140.0 |
| `slot2_offset` (Slot 2) | `scripted` | 3 | 100.0 | 8.10 | 4.29 | 55.9 | 140.0 |
| `slot2_rice` (Slot 2) | `rl_residual` | 3 | 100.0 | 10.95 | 5.24 | 47.9 | 133.7 |
| `slot2_rice` (Slot 2) | `scripted` | 3 | 100.0 | 10.24 | 5.24 | 52.6 | 135.7 |
| `slot3_mung_slip` (Slot 3) | `rl_residual` | 3 | 100.0 | 11.90 | 9.05 | 76.1 | 198.0 |
| `slot3_mung_slip` (Slot 3) | `scripted` | 3 | 100.0 | 10.71 | 8.33 | 77.6 | 208.0 |

## 4. 论文可直接引用的核心图表清单

- 图 1：IK + Residual PPO 与 End-to-End PPO 训练收敛曲线对比（Reward / 成功率 / 送嘴保留率）：`/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/logs/thesis_experiments/figures/fig1_training_curves.png`
- 图 2：五类核心压力工况下的三算法定量消融柱状图：`/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/logs/thesis_experiments/figures/fig2_ablation_regimes.png`
- 图 3：四格陶瓷餐盘（红豆/黑豆/白米/绿豆）跨食材泛化对比图：`/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/logs/thesis_experiments/figures/fig3_4slot_generalization.png`
- 图 4：Fast-RUA 闭环仿真 `rua_table_frame` 轨迹、俯仰角与实时勺内米粒占比曲线：`/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/logs/thesis_experiments/figures/fig4_fast_rua_sim_telemetry.png`
- 图 5：1:1 仿真腕载 D455 RGB-D 与 2.7× 勺面特写视觉自检四联图：`/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/logs/thesis_experiments/figures/fig5_d455_rgbd_panel.png`

## 5. 论文 LaTeX 表格代码片段（可直接粘贴）

```latex
\begin{table}[htbp]
\centering
\caption{1:1 侧装四格餐盘仿真平台多工况定量消融实验结果}
\begin{tabular}{llcccc}
\hline
测试工况 & 方法 & 成功率 (\%) & 送达率 (\%) & 防洒保持率 (\%) & 末端 Jerk (m/s$^3$) \\
\hline
R1 标准白米 (Slot 2) & Scripted IK & 90.0 & 4.93$\pm$0.81 & 48.4 & 31.30 \\
R1 标准白米 (Slot 2) & End-to-End PPO & 0.0 & 2.86$\pm$5.79 & 14.2 & 111.92 \\
R1 标准白米 (Slot 2) & \textbf{IK + Residual PPO} & 90.0 & 4.71$\pm$0.65 & 44.6 & 28.65 \\
R2 跨格-红豆 (Slot 0) & Scripted IK & 100.0 & 5.00$\pm$0.00 & 52.0 & 13.82 \\
R2 跨格-红豆 (Slot 0) & \textbf{IK + Residual PPO} & 100.0 & 5.43$\pm$0.57 & 55.5 & 13.48 \\
R2 跨格-黑豆 (Slot 1) & Scripted IK & 80.0 & 4.29$\pm$0.45 & 43.1 & 17.88 \\
R2 跨格-黑豆 (Slot 1) & \textbf{IK + Residual PPO} & 80.0 & 4.29$\pm$0.64 & 45.6 & 17.32 \\
R2 跨格-白米 (Slot 2) & Scripted IK & 100.0 & 5.57$\pm$0.53 & 54.7 & 32.48 \\
R2 跨格-白米 (Slot 2) & \textbf{IK + Residual PPO} & 100.0 & 5.14$\pm$0.53 & 49.7 & 30.98 \\
R2 跨格-绿豆 (Slot 3) & Scripted IK & 100.0 & 5.86$\pm$0.29 & 56.6 & 22.99 \\
R2 跨格-绿豆 (Slot 3) & \textbf{IK + Residual PPO} & 100.0 & 6.00$\pm$0.57 & 57.7 & 23.56 \\
R3 低料位 (55% 填充) & Scripted IK & 100.0 & 8.05$\pm$0.97 & 75.1 & 30.77 \\
R3 低料位 (55% 填充) & End-to-End PPO & 0.0 & 0.00$\pm$0.00 & 0.0 & 127.67 \\
R3 低料位 (55% 填充) & \textbf{IK + Residual PPO} & 100.0 & 8.18$\pm$0.83 & 69.5 & 30.90 \\
R4 滑爽绿豆 (μ×0.45) & Scripted IK & 100.0 & 8.07$\pm$0.56 & 77.4 & 22.73 \\
R4 滑爽绿豆 (μ×0.45) & End-to-End PPO & 0.0 & 0.00$\pm$0.00 & 0.0 & 28.77 \\
R4 滑爽绿豆 (μ×0.45) & \textbf{IK + Residual PPO} & 100.0 & 8.36$\pm$0.85 & 77.7 & 22.69 \\
R5 未感知偏移 (±1.2cm) & Scripted IK & 100.0 & 4.57$\pm$0.65 & 53.6 & 31.00 \\
R5 未感知偏移 (±1.2cm) & End-to-End PPO & 0.0 & 0.00$\pm$0.00 & 0.0 & 113.31 \\
R5 未感知偏移 (±1.2cm) & \textbf{IK + Residual PPO} & 100.0 & 5.14$\pm$0.70 & 46.9 & 30.47 \\
R6 嘴部偏移 (±2cm) & Scripted IK & 100.0 & 6.29$\pm$0.77 & 56.5 & 31.68 \\
R6 嘴部偏移 (±2cm) & End-to-End PPO & 0.0 & 7.00$\pm$6.17 & 42.4 & 95.30 \\
R6 嘴部偏移 (±2cm) & \textbf{IK + Residual PPO} & 100.0 & 6.07$\pm$0.58 & 55.6 & 31.30 \\
\hline
\end{tabular}
\end{table}
```
