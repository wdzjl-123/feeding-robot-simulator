from omni.isaac.kit import SimulationApp
import os

# 1. 启动带界面的仿真器 (强制显示 GUI)
# 这一步会自动加载所有必要的 USD 库
print("[INFO] Starting Isaac Sim Viewer...")
simulation_app = SimulationApp({"headless": False, "width": 1280, "height": 720})

import omni.usd

# 2. 定义 USD 文件路径
usd_relative_path = "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon.usd"
usd_path = os.path.abspath(usd_relative_path)

# 3. 直接打开 USD 文件
print(f"[INFO] Opening Stage: {usd_path}")
if os.path.exists(usd_path):
    omni.usd.get_context().open_stage(usd_path)
    
    print("-" * 80)
    print("【调试指南】")
    print("1. 仿真器加载完成后，在右侧 'Stage' 面板展开树状图：")
    print("   /rm_65_6f_description/Link6/ee_tool")
    print("   (注意：根节点名字可能略有不同，请找 Link6 下面的 ee_tool)")
    print("")
    print("2. 选中 'ee_tool'，看下方的 'Property' 面板。")
    print("   如果看不到 Transform (Translate/Rotate/Scale) 数值：")
    print("   -> 在 Stage 面板对 'ee_tool' 点击右键")
    print("   -> 选择 Add -> TransformOp -> Translate, Rotate, Scale (三个都加)")
    print("")
    print("3. 现在调整数值，直到勺子的大小、方向、位置完美贴合 Link6 法兰。")
    print("4. **记下这三个数值！** 我们要填回转换脚本里。")
    print("-" * 80)
else:
    print(f"[ERROR] File not found: {usd_path}")

# 4. 保持窗口运行
while simulation_app.is_running():
    simulation_app.update()

simulation_app.close()
