#!/usr/bin/env python
"""
Quick sanity probe for ContactEval:
  - verifies the contact sensor exists and resolves a single spoon_tip body
  - prints filtered normal contact forces against MouthProxy*(mouth ring) and FaceProxy

Example:
  RM65_FORCE_LOCK_WAYPOINT=0 ./isaaclab.sh -p scripts/debug_rm65_contacteval_probe.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch

# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def main() -> None:
    # Force full 3-waypoint behavior; ContactEval focuses on waypoint_idx==2.
    os.environ["RM65_FORCE_LOCK_WAYPOINT"] = "0"
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")

    app = AppLauncher(headless=True, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    task = "Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0"
    env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)

    # Use IK pose tracking so we can deterministically move to the mouth pose command.
    env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        body_name="spoon_tip",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
        scale=1.0,
    )

    env = gym.make(task, cfg=env_cfg)
    env.reset()
    uenv = env.unwrapped

    print("[Probe] scene keys:", sorted(list(uenv.scene.keys())), flush=True)
    try:
        env_root = str(uenv.scene.env_prim_paths[0])
        print("[Probe] env_root:", env_root, flush=True)
    except Exception:
        env_root = None

    if "spoon_tip_contact" not in uenv.scene.keys() or uenv.scene["spoon_tip_contact"] is None:
        raise RuntimeError("Contact sensor 'spoon_tip_contact' not found in scene.")
    sensor = uenv.scene["spoon_tip_contact"]

    print("[Probe] sensor prim_path:", getattr(sensor.cfg, "prim_path", None), flush=True)
    print("[Probe] sensor num_bodies:", getattr(sensor, "num_bodies", None), flush=True)
    try:
        print("[Probe] sensor body_names:", getattr(sensor, "body_names", None), flush=True)
    except Exception as exc:
        print(f"[Probe] body_names unavailable: {type(exc).__name__}: {exc}", flush=True)

    cmd = uenv.command_manager.get_term("ee_pose")
    # Lock command to the mouth waypoint (k=2) so we can test contact quickly.
    cmd._lock_waypoint_idx = 2  # noqa: SLF001
    cmd.waypoint_idx[:] = 2
    cmd._set_pose_command_from_waypoints()  # noqa: SLF001

    # Action for IK tracker is a 7D pose (root frame) – reuse the command directly.
    action = cmd.pose_command_b.clone()

    f_min = float(os.getenv("RM65_CONTACT_FMIN_N", "1.0"))
    print("[Probe] F_min:", f_min, flush=True)

    # Probe distance-to-mouth (world) to confirm the IK tracker is actually reaching the mouth target.
    robot = uenv.scene["robot"]
    ee_body_id = int(robot.find_bodies("spoon_tip")[0][0])
    env_origins = uenv.scene.env_origins
    mouth_off = getattr(cmd, "_mouth_offset_w", torch.tensor(uenv.cfg.scene.mouth.init_state.pos, device=uenv.device))
    if not torch.is_tensor(mouth_off):
        mouth_off = torch.as_tensor(mouth_off, device=uenv.device)
    mouth_pos_w = env_origins + mouth_off

    # Print proxy vs mouth marker placement (USD world positions) to verify the filter prims are where we expect.
    try:
        import isaaclab.sim as sim_utils
        from pxr import UsdGeom

        stage = sim_utils.get_current_stage()
        cache = UsdGeom.XformCache()

        def _usd_world_pos(path: str):
            prim = stage.GetPrimAtPath(path)
            if prim is None or not prim.IsValid():
                return None
            xf = cache.GetLocalToWorldTransform(prim)
            p = xf.ExtractTranslation()
            return (float(p[0]), float(p[1]), float(p[2]))

        if env_root is not None:
            for rel in ("MouthProxy", "Face/MouthProxy", "Face/Mouth", "Mouth"):
                pos = _usd_world_pos(f"{env_root}/{rel}")
                print(f"[Probe] usd_pos {rel}: {pos}", flush=True)
            for rel in ("Robot/spoon_tip", "Robot/spoon_tip/ContactCollider"):
                pos = _usd_world_pos(f"{env_root}/{rel}")
                print(f"[Probe] usd_pos {rel}: {pos}", flush=True)
    except Exception as exc:
        print(f"[Probe] usd_pos unavailable: {type(exc).__name__}: {exc}", flush=True)

    got_contact = False
    for step in range(300):
        # refresh command in case the env updates targets
        cmd._set_pose_command_from_waypoints()  # noqa: SLF001
        action = cmd.pose_command_b.clone()

        obs, rew, terminated, truncated, info = env.step(action)

        # distance probe (world)
        tool_pos_w = robot.data.body_pos_w[:, ee_body_id]
        d_mouth = float(torch.linalg.vector_norm(tool_pos_w[0] - mouth_pos_w[0]).item())

        fm = sensor.data.force_matrix_w
        if fm is None or fm.ndim != 4 or fm.shape[2] < 1:
            if step % 30 == 0:
                shape = getattr(fm, "shape", None)
                print(f"[Probe] step={step:03d} force_matrix_w unavailable (type={type(fm)} shape={shape})", flush=True)
            continue

        # Note: ContactEval may configure only mouth proxies (M>=1). We aggregate across all filtered prims.
        mouth_norms = torch.linalg.vector_norm(fm[0, 0, :, :], dim=-1)
        f_mouth = float(torch.amax(mouth_norms).item()) if mouth_norms.numel() > 0 else 0.0
        f_face = 0.0

        if step % 10 == 0:
            print(
                f"[Probe] step={step:03d} wp={int(cmd.waypoint_idx[0].item())} "
                f"d_mouth={d_mouth:.3f}m F_mouth={f_mouth:.3f}N F_face={f_face:.3f}N",
                flush=True,
            )
        if f_mouth > f_min or f_face > f_min:
            got_contact = True
            print(
                f"[Probe] CONTACT DETECTED step={step} d_mouth={d_mouth:.3f}m F_mouth={f_mouth:.3f}N F_face={f_face:.3f}N",
                flush=True,
            )
            break

        if bool(terminated[0]) or bool(truncated[0]):
            print(f"[Probe] episode ended early at step={step}", flush=True)
            break

        time.sleep(0.0)

    if not got_contact:
        print(
            "[Probe] No contact detected. Common causes: wrong sensor prim_path (not a single spoon_tip prim), "
            "missing spoon_tip collider, or proxies not colliding. Try adjusting RM65_MOUTH_PROXY_OFF_*_M "
            "or verifying spoon collision setup.",
            flush=True,
        )

    env.close()
    app.close()


if __name__ == "__main__":
    main()
