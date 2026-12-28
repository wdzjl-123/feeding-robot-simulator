#!/usr/bin/env python3
"""Visualize the RM65 rigid-food scene with zero actions and optional video recording."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize RM65 rigid-food spawning and settling.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-RigidFood-PPO-v0")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--print-every", type=int, default=60)
    parser.add_argument("--video", action="store_true", help="Record a video of the settling rollout.")
    parser.add_argument("--video-length", type=int, default=600, help="Recorded video length in env steps.")
    parser.add_argument("--video-dir", type=str, default=None, help="Optional output directory for videos.")
    parser.add_argument(
        "--camera-eye",
        type=str,
        default=None,
        help="Optional camera eye as x,y,z in world coordinates. Defaults to a bowl close-up when --video is set.",
    )
    parser.add_argument(
        "--camera-target",
        type=str,
        default=None,
        help="Optional camera target as x,y,z in world coordinates. Defaults to the bowl center when --video is set.",
    )
    return parser.parse_args()


def _parse_vec3(raw: str | None) -> tuple[float, float, float] | None:
    if raw is None:
        return None
    vals = [x.strip() for x in str(raw).split(",") if x.strip()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 comma-separated values, got: {raw}")
    return (float(vals[0]), float(vals[1]), float(vals[2]))


def _default_bowl_camera(uenv) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    origins = torch.as_tensor(getattr(uenv.scene, "env_origins", [[0.0, 0.0, 0.0]]), device=uenv.device, dtype=torch.float32)
    if origins.ndim == 1:
        origins = origins.unsqueeze(0)
    bowl_cfg = getattr(getattr(getattr(uenv, "cfg", None), "scene", None), "bowl", None)
    init_state = getattr(bowl_cfg, "init_state", None) if bowl_cfg is not None else None
    bowl_pos_local = getattr(init_state, "pos", (0.45, -0.06, 0.18))
    target = origins[0] + torch.as_tensor(bowl_pos_local, device=uenv.device, dtype=torch.float32)
    target = target + torch.tensor([0.00, 0.00, 0.02], device=uenv.device)
    eye = target + torch.tensor([0.14, -0.16, 0.24], device=uenv.device)
    return tuple(float(x) for x in eye.tolist()), tuple(float(x) for x in target.tolist())


def main() -> None:
    args = parse_args()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=args.video).app
    env = None
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.rigid_food import rigid_food_in_spoon_ratio
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        desired_render = 1 if args.video and not args.headless else env_cfg.decimation
        env_cfg.sim.render_interval = max(desired_render, env_cfg.decimation)
        if not args.headless:
            try:
                env_cfg.sim.render_interval = 1
            except Exception:
                pass
        env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array" if args.video else None)
        if args.video:
            if args.video_dir is None:
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                args.video_dir = str(ROOT / "logs" / "debug" / "rigid_food_settling" / timestamp)
            Path(args.video_dir).mkdir(parents=True, exist_ok=True)
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=args.video_dir,
                episode_trigger=lambda episode_id: episode_id == 0,
                video_length=max(1, int(args.video_length)),
                name_prefix="rigid-food-settling",
                disable_logger=True,
            )
        env.reset()

        uenv = env.unwrapped
        food = uenv.scene["food_rigid"]
        spoon_box = getattr(uenv, "_food_spoon_box", (-0.005, 0.055, 0.0175, -0.0125, 0.0125))
        zero_action = torch.zeros((args.num_envs, env.action_space.shape[-1]), device=uenv.device)

        if args.video:
            try:
                from isaacsim.core.utils.viewports import set_camera_view

                eye = _parse_vec3(args.camera_eye)
                target = _parse_vec3(args.camera_target)
                if eye is None or target is None:
                    auto_eye, auto_target = _default_bowl_camera(uenv)
                    eye = auto_eye if eye is None else eye
                    target = auto_target if target is None else target
                set_camera_view(eye, target)
                print(f"[RigidFood] video_camera eye={eye} target={target}", flush=True)
            except Exception as exc:
                print(f"[RigidFood][WARN] failed to set camera view: {type(exc).__name__}: {exc}", flush=True)

        print(
            f"[RigidFood] task={args.task} envs={args.num_envs} objects_per_env={food.num_objects} "
            f"steps={args.steps} headless={int(bool(args.headless))} video={int(bool(args.video))}",
            flush=True,
        )
        for step in range(max(int(args.steps), 0)):
            env.step(zero_action)
            if step % max(1, int(args.print_every)) == 0:
                ratio = rigid_food_in_spoon_ratio(
                    uenv,
                    asset_name="food_rigid",
                    tool_body_name="spoon_tip",
                    spoon_box=spoon_box,
                )
                pos_w = food.data.object_pos_w[0]
                print(
                    "[RigidFood] "
                    f"step={step} ratio={float(ratio[0].item()):.3f} "
                    f"z(min/mean/max)=({float(pos_w[:, 2].min().item()):.4f},"
                    f"{float(pos_w[:, 2].mean().item()):.4f},{float(pos_w[:, 2].max().item()):.4f})",
                    flush=True,
                )

        print("[RigidFood] done.", flush=True)
        if args.video:
            print(f"[RigidFood] saved video to: {args.video_dir}", flush=True)
        if not args.headless:
            print("[RigidFood] close the viewport window to exit.", flush=True)
            while app.is_running():
                app.update()
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
