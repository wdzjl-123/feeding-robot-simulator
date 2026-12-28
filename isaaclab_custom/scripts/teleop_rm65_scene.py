#!/usr/bin/env python
"""
Interactive teleop for RM65 feed scene.

Controls:
  Mode toggle: M
  EE mode (IK): W/S A/D Q/E (pos), Z/X T/G C/V (rot)
  Joint mode: N/B (next/prev joint), J/K (decrease/increase)
  Reset keyboard delta: L
  Reset targets to current state: R
  Quit: ESC
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


# Ensure local source packages are importable when running via kit python
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Teleop RM65 scene with EE IK and joint tweaking.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-v0", help="Gym task to load.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of environments.")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer (no keyboard input).")
    parser.add_argument("--pos-step", type=float, default=0.02, help="EE position step per key press (m).")
    parser.add_argument("--rot-step", type=float, default=0.10, help="EE rotation step per key press (rad).")
    parser.add_argument("--joint-step", type=float, default=0.05, help="Joint step per key press (rad).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Launch app early so omni.* extensions are available for downstream imports.
    simulation_app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import torch
    import isaaclab.sim as sim_utils
    from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
    from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
    from isaaclab.scene import InteractiveScene
    from isaaclab.utils.math import matrix_from_quat, quat_inv, subtract_frame_transforms
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    # Build scene from env config (robot + bowl + face + mouth)
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device

    sim = sim_utils.SimulationContext(env_cfg.sim)
    sim.set_camera_view(eye=[1.2, -1.0, 0.8], target=[0.3, 0.0, 0.2])
    scene = InteractiveScene(env_cfg.scene)

    sim.reset()
    scene.reset()
    sim_dt = sim.get_physics_dt()
    scene.update(sim_dt)

    robot = scene["robot"]
    arm_joint_ids = robot.find_joints(["joint[1-6]"])[0]
    try:
        ee_body_id = robot.find_bodies("spoon_tip")[0][0]
    except Exception:
        ee_body_id = robot.find_bodies("Link6")[0][0]
    ee_jacobi_idx = ee_body_id - 1

    # Initialize joint targets
    joint_targets = robot.data.default_joint_pos.clone()
    joint_vel = torch.zeros_like(joint_targets)
    robot.write_joint_state_to_sim(joint_targets, joint_vel)
    robot.set_joint_position_target(joint_targets)
    robot.write_data_to_sim()
    sim.step()
    scene.update(sim_dt)

    # Teleop (keyboard) and IK controller
    teleop = Se3Keyboard(
        Se3KeyboardCfg(
            gripper_term=False,
            pos_sensitivity=args.pos_step,
            rot_sensitivity=args.rot_step,
            sim_device=sim.device,
        )
    )
    diff_ik_cfg = DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls")
    diff_ik = DifferentialIKController(diff_ik_cfg, num_envs=args.num_envs, device=sim.device)

    mode = {"name": "ee"}
    active_joint = {"idx": 0}

    def _clamp_targets():
        limits = robot.data.soft_joint_pos_limits
        joint_targets[:] = torch.clamp(joint_targets, limits[..., 0], limits[..., 1])

    def _print_mode():
        print(f"[Teleop] mode={mode['name']} active_joint={active_joint['idx'] + 1}", flush=True)

    def toggle_mode():
        mode["name"] = "joint" if mode["name"] == "ee" else "ee"
        _print_mode()

    def next_joint():
        active_joint["idx"] = (active_joint["idx"] + 1) % len(arm_joint_ids)
        _print_mode()

    def prev_joint():
        active_joint["idx"] = (active_joint["idx"] - 1) % len(arm_joint_ids)
        _print_mode()

    def inc_joint():
        jid = arm_joint_ids[active_joint["idx"]]
        joint_targets[:, jid] += args.joint_step
        _clamp_targets()

    def dec_joint():
        jid = arm_joint_ids[active_joint["idx"]]
        joint_targets[:, jid] -= args.joint_step
        _clamp_targets()

    def reset_targets():
        joint_targets[:] = robot.data.joint_pos
        _clamp_targets()

    def quit_cb():
        simulation_app.close()

    teleop.add_callback("M", toggle_mode)
    teleop.add_callback("N", next_joint)
    teleop.add_callback("B", prev_joint)
    teleop.add_callback("J", dec_joint)
    teleop.add_callback("K", inc_joint)
    teleop.add_callback("R", reset_targets)
    teleop.add_callback("ESCAPE", quit_cb)

    print("[Teleop] Ready. Press M to toggle EE/Joint mode. ESC to quit.", flush=True)
    _print_mode()

    # Main loop
    while simulation_app.is_running():
        if sim.is_stopped():
            break
        if not sim.is_playing():
            sim.step()
            continue

        if mode["name"] == "ee":
            delta = teleop.advance()
            delta_pose = delta[:6].view(1, 6)

            if torch.any(delta_pose != 0):
                # compute current EE pose in root frame
                ee_pose_w = robot.data.body_pose_w[:, ee_body_id]
                root_pose_w = robot.data.root_pose_w
                ee_pos_b, ee_quat_b = subtract_frame_transforms(
                    root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
                )

                # jacobian in root frame
                jacobian = robot.root_physx_view.get_jacobians()[:, ee_jacobi_idx, :, arm_joint_ids]
                base_rot = root_pose_w[:, 3:7]
                base_rot_matrix = matrix_from_quat(quat_inv(base_rot))
                jacobian[:, :3, :] = torch.bmm(base_rot_matrix, jacobian[:, :3, :])
                jacobian[:, 3:, :] = torch.bmm(base_rot_matrix, jacobian[:, 3:, :])

                joint_pos = robot.data.joint_pos[:, arm_joint_ids]
                diff_ik.set_command(delta_pose, ee_pos_b, ee_quat_b)
                joint_pos_des = diff_ik.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
                joint_targets[:, arm_joint_ids] = joint_pos_des
                _clamp_targets()

        # write targets and step sim
        robot.set_joint_position_target(joint_targets)
        scene.write_data_to_sim()
        sim.step()
        scene.update(sim_dt)


if __name__ == "__main__":
    main()
