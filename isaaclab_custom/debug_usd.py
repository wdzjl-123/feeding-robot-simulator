
import argparse
import os
import sys

# [关键修复] 确保能找到 isaaclab 模块
# 如果环境没有正确安装 isaaclab 包，手动添加 source 路径
current_dir = os.path.dirname(os.path.abspath(__file__))
source_path = os.path.join(current_dir, "source")
if source_path not in sys.path:
    sys.path.append(source_path)

from isaaclab.app import AppLauncher

# 创建解析器并添加必要的启动参数
parser = argparse.ArgumentParser(description="Check USD Structure")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args(["--headless"])

# 启动 App (这一步会自动加载 pxr 库)
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# 现在可以安全导入 pxr 了
from pxr import Usd

# 设置绝对路径
usd_path = os.path.join(current_dir, "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon.usd")

print(f"\n[INFO] Checking USD file: {usd_path}")

if not os.path.exists(usd_path):
    print(f"[ERROR] File not found!")
else:
    try:
        stage = Usd.Stage.Open(usd_path)
        # 遍历查找 ee_tool
        print("[INFO] Traversing stage...")
        found = []
        for p in stage.Traverse():
            if p.GetName() == "ee_tool":
                found.append(str(p.GetPath()))

        if found:
            print(f"\n[SUCCESS] Found ee_tool at: {found}")
            print("Make sure this path matches what you expect (e.g., attached to Link6).")
        else:
            print("\n[WARNING] 'ee_tool' NOT found in the USD file.")
            print("Available Link6 children (if any):")
            for p in stage.Traverse():
                if "Link6" in str(p.GetPath()):
                    print(f" - {p.GetPath()}")

    except Exception as e:
        print(f"[ERROR] USD Error: {e}")

simulation_app.close()
