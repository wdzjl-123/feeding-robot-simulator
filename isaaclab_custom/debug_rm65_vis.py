import sys
import os

# ==========================================
# [关键修复] 手动添加 source 目录到 Python 路径
# ==========================================
current_dir = os.path.dirname(os.path.abspath(__file__))
source_path = os.path.join(current_dir, "source")
if source_path not in sys.path:
    print(f"[INFO] Adding source path to sys.path: {source_path}")
    sys.path.append(source_path)

import argparse
# 现在应该可以安全导入了
try:
    from isaaclab.app import AppLauncher
except ImportError as e:
    print(f"[ERROR] 依然无法导入 isaaclab: {e}")
    print(f"[DEBUG] 当前 sys.path: {sys.path}")
    sys.exit(1)

# 配置启动参数：强制显示 GUI
parser = argparse.ArgumentParser(description="Debug RM65 Visuals")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args(["--headless", "False"])

# 启动仿真器
launcher = AppLauncher(args_cli)
simulation_app = launcher.app

# 仿真器启动后才能导入任务相关模块
import gymnasium as gym
import isaaclab_tasks
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

print("[INFO] Loading environment...")
# 加载环境
env_cfg = parse_env_cfg("Isaac-Feed-RM65-Waypoint-v0", device="cuda:0", num_envs=1)
env = gym.make("Isaac-Feed-RM65-Waypoint-v0", cfg=env_cfg)

print("[INFO] Resetting environment...")
env.reset()

print("-" * 80)
print("[INFO] 仿真已启动。请在弹出的窗口中进行以下检查：")
print("1. 在右侧 Stage Tree 展开路径：")
print("   /World/envs/env_0/Robot/rm_65_6f_description/Link6/ee_tool")
print("2. 选中 'ee_tool'，查看下方 Property 面板。")
print("3. 右键 'ee_tool' -> Add -> TransformOp -> Translate/Rotate/Scale (如果还没出现的话)")
print("4. 调整数值直到勺子姿态正确，并记录下这些数值！")
print("-" * 80)

while simulation_app.is_running():
    simulation_app.update()

env.close()
simulation_app.close()
