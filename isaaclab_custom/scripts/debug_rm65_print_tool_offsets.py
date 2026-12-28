#!/usr/bin/env python
"""Print RM65 tool offsets (Link6 -> spoon_tip) from the currently loaded USD/Articulation.

Run via:
  ./isaaclab.sh -p scripts/debug_rm65_print_tool_offsets.py --task Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0 --headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Ensure local source packages are importable when running via kit python
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug: print Link6->spoon_tip transform for RM65.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument(
        "--headless",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run without viewer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    import isaaclab.utils.math as math_utils
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=int(args.num_envs))
    env = gym.make(args.task, cfg=env_cfg)
    env.reset()

    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    link6_idx = int(robot.find_bodies("Link6")[0][0])
    tip_idx = int(robot.find_bodies("spoon_tip")[0][0])

    link6_pos_w = robot.data.body_pos_w[:, link6_idx]
    link6_quat_w = robot.data.body_quat_w[:, link6_idx]
    tip_pos_w = robot.data.body_pos_w[:, tip_idx]
    tip_quat_w = robot.data.body_quat_w[:, tip_idx]

    link6_quat_conj = math_utils.quat_conjugate(link6_quat_w)
    tip_pos_rel = math_utils.quat_apply(link6_quat_conj, tip_pos_w - link6_pos_w)
    tip_quat_rel = math_utils.quat_mul(link6_quat_conj, tip_quat_w)

    expected_pos = torch.tensor([0.31000000, -0.07000000, -0.05500000], device=uenv.device).view(1, 3)
    expected_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=uenv.device).view(1, 4)

    pos_err = torch.linalg.vector_norm(tip_pos_rel - expected_pos, dim=-1)
    # orientation error magnitude (radians)
    ori_err = math_utils.quat_error_magnitude(tip_quat_rel, expected_quat)

    for env_id in range(int(uenv.num_envs)):
        p = tip_pos_rel[env_id].detach().cpu().tolist()
        q = tip_quat_rel[env_id].detach().cpu().tolist()
        pe = float(pos_err[env_id].item())
        oe = float(ori_err[env_id].item())
        print(f"[env={env_id}] Link6->spoon_tip pos (m): {p}", file=sys.stderr, flush=True)
        print(f"[env={env_id}] Link6->spoon_tip quat (wxyz): {q}", file=sys.stderr, flush=True)
        print(f"[env={env_id}] vs expected: |dp|={pe:.6f}m  dtheta={oe:.6f}rad", file=sys.stderr, flush=True)

    env.close()
    app.close()


if __name__ == "__main__":
    main()
