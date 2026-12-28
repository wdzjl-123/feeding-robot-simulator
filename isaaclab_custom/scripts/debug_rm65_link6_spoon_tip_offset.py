#!/usr/bin/env python
"""
Print the fixed transform (pos+quat) from Link6 -> spoon_tip using live sim body poses.

This is useful to configure IK with a Link6 Jacobian but a spoon_tip task frame (body_offset).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_repo_to_syspath() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--headless", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _add_repo_to_syspath()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    try:
        import gymnasium as gym
        import torch
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
        from isaaclab.utils import math as math_utils

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        env = gym.make(args.task, cfg=env_cfg)
        env.reset()
        uenv = env.unwrapped
        robot = uenv.scene["robot"]

        link6_id = robot.find_bodies("Link6")[0][0]
        tip_id = robot.find_bodies("spoon_tip")[0][0]

        link6_pos_w = robot.data.body_pos_w[0, link6_id]
        link6_quat_w = robot.data.body_quat_w[0, link6_id]
        tip_pos_w = robot.data.body_pos_w[0, tip_id]
        tip_quat_w = robot.data.body_quat_w[0, tip_id]

        # Position of spoon_tip in Link6 frame: p_L = R_L^T (p_w - p_L6_w)
        p_rel = math_utils.quat_apply_inverse(link6_quat_w.unsqueeze(0), (tip_pos_w - link6_pos_w).unsqueeze(0)).squeeze(0)
        # Rotation of spoon_tip in Link6 frame: q_rel = q_L6^* ⊗ q_tip
        q_rel = math_utils.quat_mul(math_utils.quat_conjugate(link6_quat_w).unsqueeze(0), tip_quat_w.unsqueeze(0)).squeeze(0)

        print("[Link6->spoon_tip] pos(m) =", [float(x) for x in p_rel.detach().cpu().tolist()], flush=True)
        print("[Link6->spoon_tip] quat(wxyz) =", [float(x) for x in q_rel.detach().cpu().tolist()], flush=True)
    finally:
        try:
            env.close()
        except Exception:
            pass
        app.close()


if __name__ == "__main__":
    main()

