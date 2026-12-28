#!/usr/bin/env python3
"""
Inspect key USD prim paths for RM65 feeding scenes (env_0).

This helps debug mismatches between:
  - the spoon mesh prim used for collision setup (RM65_SPOON_COLLISION_PRIM)
  - the spoon tip rigid body (spoon_tip)
  - the food particle points prim (/World/envs/env_0/FoodParticles)

Run:
  ./isaaclab.sh -p scripts/inspect_rm65_stage_paths.py --task Isaac-Feed-RM65-Waypoint-PPO-v0 --headless
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_repo_to_syspath() -> Path:
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))
    return repo_root


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--keep-open",
        action="store_true",
        help="Keep the viewer window open after finishing (ignored in --headless mode).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _add_repo_to_syspath()

    from isaaclab.app import AppLauncher

    print("[RM65][Inspect] Launching app...", flush=True)
    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    print(f"[RM65][Inspect] Creating env: task={args.task}", flush=True)
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)
    print("[RM65][Inspect] Resetting env...", flush=True)
    env.reset()
    print("[RM65][Inspect] Env reset done.", flush=True)

    # App is running now; pxr is available.
    from isaacsim.core.utils import stage as stage_utils
    from pxr import Usd

    stage = stage_utils.get_current_stage()
    if stage is None:
        raise RuntimeError("No USD stage found.")

    # Collect paths of interest.
    hits: list[str] = []
    for prim in Usd.PrimRange(stage.GetPseudoRoot()):
        path = str(prim.GetPath())
        name = prim.GetName()
        if any(n in path for n in ("/World/envs/env_0/",)):
            if any(n in path for n in ("Bowl", "FoodParticles", "Face", "Mouth", "MouthProxy", "spoon_tip", "ee_tool")):
                hits.append(path)
        # Also capture likely spoon mesh prims anywhere under env_0 robot.
        if "/World/envs/env_0/Robot" in path and ("ee_tool" in path or "spoon" in name.lower()):
            hits.append(path)

    # De-duplicate and print.
    seen = set()
    uniq = []
    for p in hits:
        if p not in seen:
            uniq.append(p)
            seen.add(p)

    print("[RM65][Inspect] Key prim paths (env_0):", flush=True)
    try:
        from pxr import UsdGeom

        for p in uniq:
            prim = stage.GetPrimAtPath(p)
            t_str = ""
            try:
                xf = UsdGeom.Xformable(prim)
                m = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                tr = m.ExtractTranslation()
                t_str = f"  T=({float(tr[0]):.4f},{float(tr[1]):.4f},{float(tr[2]):.4f})"
            except Exception:
                t_str = ""
            print(" ", p + t_str, flush=True)
    except Exception:
        for p in uniq:
            print(" ", p, flush=True)
    sys.stdout.flush()

    if not args.headless and args.keep_open:
        print("[RM65][Inspect] Keeping viewer open (Ctrl+C or close the window to exit).", flush=True)
        try:
            while hasattr(app, "is_running") and app.is_running():
                app.update()
        except KeyboardInterrupt:
            pass

    env.close()
    app.close()


if __name__ == "__main__":
    main()
