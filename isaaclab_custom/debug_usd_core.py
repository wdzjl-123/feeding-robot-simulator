from omni.isaac.kit import SimulationApp

# 1. 启动仿真器内核 (Headless模式)
# 这一步是必须的，它会自动加载 USD (pxr) 相关的底层库
print("[INFO] Starting SimulationApp...")
simulation_app = SimulationApp({"headless": True})

# 2. 现在可以安全导入 pxr 了
from pxr import Usd
import os

# 定义 USD 文件路径
# 假设你在 IsaacLab 根目录下运行
usd_relative_path = "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon.usd"
usd_path = os.path.abspath(usd_relative_path)

print(f"\n[INFO] Checking USD file: {usd_path}")

if not os.path.exists(usd_path):
    print(f"[ERROR] File not found!")
    # 尝试打印当前目录帮助排查
    print(f"Current working directory: {os.getcwd()}")
else:
    try:
        stage = Usd.Stage.Open(usd_path)
        print("[INFO] USD Stage opened successfully.")
        print("[INFO] Searching for 'ee_tool'...")
        
        found = []
        for p in stage.Traverse():
            if p.GetName() == "ee_tool":
                found.append(str(p.GetPath()))
        
        if found:
            print(f"\n[SUCCESS] Found 'ee_tool' at: {found}")
            print("Please confirm this path is attached to Link6.")
        else:
            print("\n[WARNING] 'ee_tool' NOT found in the USD file.")
            print("Debugging: Listing all children under *Link6*:")
            count = 0
            for p in stage.Traverse():
                if "Link6" in str(p.GetPath()):
                    print(f" - {p.GetPath()}")
                    count += 1
            if count == 0:
                print(" [!] No paths containing 'Link6' found. Is the robot root name correct?")

    except Exception as e:
        print(f"[ERROR] USD Error: {e}")

# 3. 关闭仿真器
simulation_app.close()
