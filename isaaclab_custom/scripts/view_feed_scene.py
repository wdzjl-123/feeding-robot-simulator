from omni.isaac.kit import SimulationApp

# 启动 Isaac Sim（要看界面，headless=False）
sim = SimulationApp({"headless": False})

# SimulationApp 启动后再导入 omni.usd
import omni.usd


def main():
    usd_path = "source/isaaclab_assets/data/scenes/feed_demo_scene.usd"
    print(f"Loading stage: {usd_path}")
    omni.usd.get_context().open_stage(usd_path)

    print("Scene loaded. Running simulation loop...")
    while sim.is_running():
        sim.update()


if __name__ == "__main__":
    main()
