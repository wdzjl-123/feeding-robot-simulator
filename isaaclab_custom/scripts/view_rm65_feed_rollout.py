#!/usr/bin/env python
"""
Visualize an RM65 feed rollout in the Isaac Sim viewer.

Supports:
  - PPO checkpoint rollout (rsl_rl ActorCritic checkpoint)
  - zero-action rollout (for scene/tool inspection)

Examples:
  # PPO policy (viewer)
  ./isaaclab.sh -p scripts/view_rm65_feed_rollout.py \\
    --checkpoint logs/rsl_rl/rm65_feed/<run>/model_50.pt \\
    --device cuda:0

  # No policy: just run the env with zero actions (viewer)
  ./isaaclab.sh -p scripts/view_rm65_feed_rollout.py --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def _resolve_checkpoint(path: Path) -> Path:
    def _step_from_name(p: Path) -> int:
        match = re.search(r"model_(\d+)\.pt$", p.name)
        return int(match.group(1)) if match else -1

    if path.is_file():
        return path
    if path.is_dir():
        ckpts = list(path.glob("model_*.pt"))
        if not ckpts:
            raise FileNotFoundError(f"No model_*.pt found under directory: {path}")
        ckpts.sort(key=lambda p: (_step_from_name(p), p.stat().st_mtime))
        return ckpts[-1]
    raise FileNotFoundError(f"Checkpoint not found: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize RM65 feed rollouts in the viewer.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional PPO checkpoint (.pt) or its directory.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-ContactEval-v0",
        help="Gym task to visualize (ContactEval by default).",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel envs (recommend 1 for viewing).")
    parser.add_argument("--episodes", type=int, default=1, help="Episodes to run (Ctrl+C to stop anytime).")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation / RL device.")
    parser.add_argument("--seed", type=int, default=None, help="Optional env seed.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=0,
        help="Warmup steps with zero actions after reset (lets particles settle before rollout).",
    )
    parser.add_argument(
        "--exit-on-complete",
        action="store_true",
        help="Exit immediately after all requested episodes complete (default keeps viewer open).",
    )
    parser.add_argument(
        "--scene-cfg",
        type=str,
        default=None,
        help="Optional RM65 scene config (JSON/YAML). Sets env var RM65_SCENE_CFG for this run.",
    )
    parser.add_argument(
        "--save-scene-cfg",
        type=str,
        default=None,
        help="On exit, save current Bowl/Face/Mouth transforms into this scene config JSON file.",
    )
    parser.add_argument(
        "--lock-waypoint",
        type=int,
        default=None,
        help="Optional: lock the task to a waypoint index (sets env var RM65_FORCE_LOCK_WAYPOINT).",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional sleep per step (seconds) to slow down playback in the viewer.",
    )
    parser.add_argument("--debug-markers", action="store_true", help="Draw debug spheres for spoon_tip + mesh tip.")
    parser.add_argument("--marker-radius", type=float, default=0.005, help="Radius of debug spheres (meters).")
    return parser.parse_args()


def _summary_prefix(step_i: int, wp_idx: int | None, yield_end: float | None) -> str:
    parts = [f"step={step_i}"]
    if wp_idx is not None:
        parts.append(f"wp={wp_idx}")
    if yield_end is not None and np.isfinite(yield_end):
        parts.append(f"yield_end={yield_end:.4f}")
    return "[VIEW] " + " ".join(parts)


def main() -> None:
    args = parse_args()

    if args.scene_cfg is not None and str(args.scene_cfg).strip():
        os.environ["RM65_SCENE_CFG"] = str(args.scene_cfg).strip()

    if args.lock_waypoint is not None:
        os.environ["RM65_FORCE_LOCK_WAYPOINT"] = str(int(args.lock_waypoint))
    # Keep defaults explicit so the viewer matches the evaluation task definition.
    os.environ.setdefault("RM65_FORCE_LOCK_WAYPOINT", "0")
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")

    ckpt_path: Path | None = None
    if args.checkpoint:
        ckpt_path = _resolve_checkpoint(Path(args.checkpoint))
        print(f"[INFO] Using checkpoint: {ckpt_path}", flush=True)
    else:
        print("[INFO] No checkpoint provided: running zero-action rollout.", flush=True)

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

    # Build env
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    if args.seed is not None:
        env_cfg.seed = int(args.seed)
    env_cfg.sim.render_interval = max(int(args.render_interval), int(getattr(env_cfg, "decimation", 1)))

    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    uenv = env.unwrapped
    device = uenv.device

    # Optional PPO policy
    policy = None
    if ckpt_path is not None:
        from rsl_rl.runners import OnPolicyRunner
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.agents.rsl_rl_ppo_cfg import (
            RM65ReachPPORunnerCfg,
        )

        runner_cfg = RM65ReachPPORunnerCfg()
        runner = OnPolicyRunner(env, runner_cfg.to_dict(), log_dir=str(ckpt_path.parent))
        runner.load(str(ckpt_path))
        policy = runner.get_inference_policy(device=device)

    # Debug markers (spoon_tip vs mesh tip)
    marker_tip = None
    marker_mesh_tip = None
    mesh_tip_offset = None
    ee_body_id = None
    if args.debug_markers:
        try:
            import omni.usd
            from pxr import Gf, UsdGeom

            stage = omni.usd.get_context().get_stage()
            UsdGeom.Xform.Define(stage, "/World/Debug")

            marker_tip = UsdGeom.Sphere.Define(stage, "/World/Debug/spoon_tip")
            marker_tip.CreateRadiusAttr(float(args.marker_radius))
            UsdGeom.XformCommonAPI(marker_tip).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))

            marker_mesh_tip = UsdGeom.Sphere.Define(stage, "/World/Debug/mesh_tip")
            marker_mesh_tip.CreateRadiusAttr(float(args.marker_radius) * 0.8)
            UsdGeom.XformCommonAPI(marker_mesh_tip).SetTranslate(Gf.Vec3d(0.0, 0.0, 0.0))

            from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles
            from isaaclab.utils import math as math_utils

            robot = uenv.scene["robot"]
            ee_body_id = int(robot.find_bodies("spoon_tip")[0][0])
            mesh_tip_offset = food_particles.compute_spoon_mesh_tip_offset(uenv, tool_body_name="spoon_tip")
            print(f"[INFO] mesh_tip_offset_tool(m)={mesh_tip_offset}", flush=True)
            if mesh_tip_offset is not None:
                mesh_tip_offset_t = torch.tensor(mesh_tip_offset, device=device, dtype=torch.float32).view(1, 3)
        except Exception as exc:
            print(f"[WARN] debug markers disabled ({type(exc).__name__}: {exc})", flush=True)
            marker_tip = None
            marker_mesh_tip = None
            mesh_tip_offset = None

    obs, _ = env.reset()
    settle_steps = max(0, int(getattr(args, "settle_steps", 0)))
    if settle_steps > 0:
        print(f"[INFO] Settling particles: steps={settle_steps}", flush=True)
        action_dim = int(uenv.action_space.shape[-1])
        actions = torch.zeros((int(args.num_envs), action_dim), device=device)
        for _ in range(settle_steps):
            obs, _, dones, _ = env.step(actions)
            if float(args.sleep) > 0.0:
                time.sleep(float(args.sleep))
            if torch.any(dones):
                obs, _ = env.reset()
    step_i = 0
    done_count = 0

    try:
        while done_count < int(args.episodes):
            step_i += 1

            # Pull some lightweight info for printing.
            wp_idx = None
            try:
                cmd_term = uenv.command_manager.get_term("ee_pose")
                wpi = getattr(cmd_term, "waypoint_idx", None)
                if torch.is_tensor(wpi):
                    wp_idx = int(wpi.view(-1)[0].item())
                elif wpi is not None:
                    wp_idx = int(wpi)
            except Exception:
                wp_idx = None

            yield_end = None
            try:
                cmd_term = uenv.command_manager.get_term("ee_pose")
                metrics = getattr(cmd_term, "metrics", None)
                if isinstance(metrics, dict) and "scoop_yield_end" in metrics:
                    v = metrics["scoop_yield_end"]
                    if torch.is_tensor(v):
                        yield_end = float(v.view(-1)[0].item())
                    else:
                        yield_end = float(v)
            except Exception:
                yield_end = None

            if step_i % 60 == 0:
                print(_summary_prefix(step_i, wp_idx, yield_end), flush=True)

            # Update debug spheres (env 0 only).
            if marker_tip is not None and ee_body_id is not None:
                from pxr import Gf, UsdGeom
                from isaaclab.utils import math as math_utils

                robot = uenv.scene["robot"]
                tip_pos = robot.data.body_pos_w[0, ee_body_id].to(dtype=torch.float32)
                tip_quat = robot.data.body_quat_w[0, ee_body_id].to(dtype=torch.float32)

                UsdGeom.XformCommonAPI(marker_tip).SetTranslate(Gf.Vec3d(float(tip_pos[0]), float(tip_pos[1]), float(tip_pos[2])))

                if mesh_tip_offset is not None:
                    # World pos of mesh tip = tool origin + R(q) * offset
                    off_w = math_utils.quat_apply(tip_quat.view(1, 4), mesh_tip_offset_t)[0]
                    mesh_pos = tip_pos + off_w
                    UsdGeom.XformCommonAPI(marker_mesh_tip).SetTranslate(
                        Gf.Vec3d(float(mesh_pos[0]), float(mesh_pos[1]), float(mesh_pos[2]))
                    )

            # Step
            if policy is None:
                # NOTE: action_space is typically vectorized as (num_envs, action_dim).
                action_dim = int(uenv.action_space.shape[-1])
                actions = torch.zeros((int(args.num_envs), action_dim), device=device)
            else:
                with torch.inference_mode():
                    actions = policy(obs)

            obs, _, dones, _ = env.step(actions)

            if float(args.sleep) > 0.0:
                time.sleep(float(args.sleep))

            if torch.any(dones):
                done_ids = torch.nonzero(dones).flatten().tolist()
                done_count += len(done_ids)
                print(f"[VIEW] episode_done total={done_count}/{int(args.episodes)}", flush=True)

    except KeyboardInterrupt:
        print("[INFO] Interrupted by user.", flush=True)
    finally:
        # Optionally persist the current bowl/face/mouth layout into a scene config JSON.
        if args.save_scene_cfg is not None and str(args.save_scene_cfg).strip():
            try:
                import omni.usd
                from pxr import UsdGeom

                stage = omni.usd.get_context().get_stage()

                env_root = "/World/envs/env_0"
                bowl_path = f"{env_root}/Bowl"
                face_path = f"{env_root}/Face"
                mouth_path_candidates = [f"{env_root}/Face/Mouth", f"{env_root}/Mouth"]

                bowl_prim = stage.GetPrimAtPath(bowl_path)
                face_prim = stage.GetPrimAtPath(face_path)
                mouth_prim = None
                for mp in mouth_path_candidates:
                    p = stage.GetPrimAtPath(mp)
                    if p and p.IsValid():
                        mouth_prim = p
                        mouth_path = mp
                        break
                if mouth_prim is None:
                    mouth_path = None

                if not bowl_prim or not bowl_prim.IsValid():
                    raise RuntimeError(f"Bowl prim not found: {bowl_path}")
                if not face_prim or not face_prim.IsValid():
                    raise RuntimeError(f"Face prim not found: {face_path}")

                def _get_xform_translate_orient_scale(prim):
                    xf = UsdGeom.Xformable(prim)
                    translate = None
                    orient = None
                    scale = None
                    for op in xf.GetOrderedXformOps():
                        if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                            translate = op.Get()
                        elif op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                            orient = op.Get()
                        elif op.GetOpType() == UsdGeom.XformOp.TypeScale:
                            scale = op.Get()
                    return translate, orient, scale

                bowl_t, bowl_q, _bowl_s = _get_xform_translate_orient_scale(bowl_prim)
                face_t, face_q, face_s = _get_xform_translate_orient_scale(face_prim)
                if bowl_t is None or face_t is None or bowl_q is None or face_q is None:
                    raise RuntimeError("Missing xform ops on Bowl/Face (expected translate + orient).")

                mouth_local = None
                if mouth_prim is not None and mouth_path is not None:
                    mouth_t, mouth_q, _mouth_s = _get_xform_translate_orient_scale(mouth_prim)
                    if mouth_t is None or mouth_q is None:
                        raise RuntimeError("Missing xform ops on Mouth (expected translate + orient).")
                    mouth_local = {
                        "local_pos": [float(mouth_t[0]), float(mouth_t[1]), float(mouth_t[2])],
                        "local_rot": [float(mouth_q.GetReal()), float(mouth_q.GetImaginary()[0]), float(mouth_q.GetImaginary()[1]), float(mouth_q.GetImaginary()[2])],
                    }

                out = {
                    "scene_yaw_deg": 0.0,
                    "scene": {
                        "bowl": {
                            "pos": [float(bowl_t[0]), float(bowl_t[1]), float(bowl_t[2])],
                            "rot": [float(bowl_q.GetReal()), float(bowl_q.GetImaginary()[0]), float(bowl_q.GetImaginary()[1]), float(bowl_q.GetImaginary()[2])],
                        },
                        "face": {
                            "pos": [float(face_t[0]), float(face_t[1]), float(face_t[2])],
                            "rot": [float(face_q.GetReal()), float(face_q.GetImaginary()[0]), float(face_q.GetImaginary()[1]), float(face_q.GetImaginary()[2])],
                        },
                    },
                }
                if face_s is not None:
                    sx, sy, sz = float(face_s[0]), float(face_s[1]), float(face_s[2])
                    if abs(sx - sy) < 1.0e-9 and abs(sx - sz) < 1.0e-9:
                        out["scene"]["face"]["scale"] = float(sx)
                    else:
                        out["scene"]["face"]["scale"] = [sx, sy, sz]
                if mouth_local is not None:
                    out["scene"]["mouth"] = mouth_local

                save_path = Path(str(args.save_scene_cfg).strip()).expanduser().resolve()
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_text(json.dumps(out, indent=2))
                print(f"[INFO] Saved scene cfg to: {save_path}", flush=True)
                print(f"[INFO] Prim paths: Bowl={bowl_path} Face={face_path} Mouth={mouth_path}", flush=True)
            except Exception as exc:
                print(f"[WARN] Failed to save scene cfg ({type(exc).__name__}: {exc})", flush=True)

        # Keep the viewer open for inspection unless explicitly asked to exit.
        if not args.headless and not args.exit_on_complete:
            print("[INFO] Run finished. Keeping viewer open (Ctrl+C or close the window to exit).", flush=True)
            try:
                while True:
                    # Kit UI event loop.
                    if hasattr(app, "is_running") and not app.is_running():
                        break
                    app.update()
                    time.sleep(0.02)
            except KeyboardInterrupt:
                pass
        env.close()
        app.close()


if __name__ == "__main__":
    main()
