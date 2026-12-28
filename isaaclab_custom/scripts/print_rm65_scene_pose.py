#!/usr/bin/env python
"""
Quick helper to print RM65 feed task scene poses (bowl/face/mouth).

Usage:
  ./isaaclab.sh -p scripts/print_rm65_scene_pose.py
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


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-v0")
    return p.parse_args()


def _quat_mul_wxyz(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _quat_apply_wxyz(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    qv = (0.0, vx, vy, vz)
    q_conj = (w, -x, -y, -z)
    return _quat_mul_wxyz(_quat_mul_wxyz(q, qv), q_conj)[1:]


def main() -> None:
    args = _parse_args()
    # Launch minimal app to ensure extensions and dependencies (e.g., gymnasium) are available.
    app = AppLauncher(headless=True, enable_cameras=False).app
    try:
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        cfg = parse_env_cfg(str(args.task), device="cpu", num_envs=1)
        print("robot", cfg.scene.robot.init_state.pos, cfg.scene.robot.init_state.rot)
        print("bowl", cfg.scene.bowl.init_state.pos, cfg.scene.bowl.init_state.rot)

        face_pos = tuple(float(x) for x in cfg.scene.face.init_state.pos)
        face_rot = tuple(float(x) for x in cfg.scene.face.init_state.rot)
        face_scale = getattr(cfg.scene.face.spawn, "scale", (1.0, 1.0, 1.0))
        if isinstance(face_scale, (int, float)):
            face_scale = (float(face_scale), float(face_scale), float(face_scale))
        face_scale = tuple(float(x) for x in face_scale)
        print("face", face_pos, face_rot, "scale", face_scale)

        mouth_pos = tuple(float(x) for x in cfg.scene.mouth.init_state.pos)
        mouth_rot = tuple(float(x) for x in cfg.scene.mouth.init_state.rot)
        mouth_prim_path = str(getattr(cfg.scene.mouth, "prim_path", ""))
        mouth_is_local = "/Face/Mouth" in mouth_prim_path
        if mouth_is_local:
            mouth_local_scaled = (
                mouth_pos[0] * face_scale[0],
                mouth_pos[1] * face_scale[1],
                mouth_pos[2] * face_scale[2],
            )
            mouth_world_offset = _quat_apply_wxyz(face_rot, mouth_local_scaled)
            mouth_world = (
                face_pos[0] + mouth_world_offset[0],
                face_pos[1] + mouth_world_offset[1],
                face_pos[2] + mouth_world_offset[2],
            )
            mouth_world_rot = _quat_mul_wxyz(face_rot, mouth_rot)
            print("mouth_local", mouth_pos, mouth_rot)
            print("mouth_world", mouth_world, mouth_world_rot)
        else:
            print("mouth", mouth_pos, mouth_rot)
    finally:
        app.close()


if __name__ == "__main__":
    main()
