#!/usr/bin/env python3
"""Visualize RM65 food settling with PhysX particle debug spheres.

The RM65 food task can show a static `FoodParticles` USD prim even while the PhysX particle backend
is active. This script enables the PhysX particle visualizer and hides the stale USD particle prims
by default so the viewport reflects the simulated particle state more faithfully.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))


def _append_kit_arg(arg: str) -> None:
    if arg not in sys.argv:
        sys.argv.append(arg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize RM65 food settling with PhysX debug particle drawing.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def _configure_kit_args() -> None:
    for arg in (
        "--/physics/suppressReadback=false",
        "--/physics/fabricUpdateTransformations=true",
        "--/persistent/physics/visualizationDisplayParticles=2",
        "--/persistent/physics/visualizationDisplayParticlesParticlePositions=0",
        "--/persistent/physics/visualizationDisplayParticlesParticleRadius=2",
        "--/persistent/physics/visualizationDisplayParticlesShowParticleSetParticles=true",
    ):
        _append_kit_arg(arg)


def _hide_imageable(stage, prim_path: str) -> None:
    from pxr import UsdGeom

    prim = stage.GetPrimAtPath(prim_path)
    if prim and prim.IsValid():
        UsdGeom.Imageable(prim).MakeInvisible()


def _vec3_list_to_tensor(points, device: str) -> torch.Tensor:
    rows: list[list[float]] = []
    for p in points or []:
        try:
            rows.append([float(p[0]), float(p[1]), float(p[2])])
        except Exception:
            try:
                rows.append([float(p.x), float(p.y), float(p.z)])
            except Exception:
                continue
    if not rows:
        return torch.zeros((0, 3), device=device, dtype=torch.float32)
    return torch.as_tensor(rows, device=device, dtype=torch.float32)


def _set_gui_visualization_defaults() -> None:
    # GUI runs should bias toward "show something useful in the viewport" instead of hiding the only reliable
    # particle representation. These are best-effort defaults and remain overridable from the shell.
    os.environ.setdefault("RM65_FOOD_PARTICLE_PRIM_TYPE", "pointinstancer")
    os.environ.setdefault("RM65_FOOD_SYNC_USD_FROM_FABRIC", "1")
    os.environ.setdefault("RM65_FOOD_SYNC_USD_EVERY", "1")


def _probe_particle_observability(env, steps: int) -> tuple[str | None, object | None, bool, float]:
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

    uenv = env.unwrapped
    cache = food_particles._ensure_cache(uenv)
    stage = food_particles._get_stage()
    points_path = cache["points_paths"].get(0)
    if not points_path:
        return None, None, False, 0.0

    points_prim = stage.GetPrimAtPath(str(points_path))
    if points_prim is None or not points_prim.IsValid():
        return str(points_path), None, False, 0.0

    pts0 = food_particles._read_particle_positions_live(uenv, str(points_path), points_prim)
    pts0_t = _vec3_list_to_tensor(pts0, uenv.device)
    if pts0_t.numel() == 0:
        return str(points_path), points_prim, False, 0.0

    zero_action = torch.zeros((env.num_envs, env.action_space.shape[-1]), device=uenv.device)
    probe_steps = max(int(steps), 0)
    max_delta = 0.0
    for _ in range(probe_steps):
        env.step(zero_action)
        pts1 = food_particles._read_particle_positions_live(uenv, str(points_path), points_prim)
        pts1_t = _vec3_list_to_tensor(pts1, uenv.device)
        if pts1_t.shape != pts0_t.shape or pts1_t.numel() == 0:
            continue
        delta = torch.linalg.norm(pts1_t - pts0_t, dim=1)
        if delta.numel() > 0:
            max_delta = max(max_delta, float(delta.max().item()))
        pts0_t = pts1_t

    return str(points_path), points_prim, bool(max_delta > 1.0e-5), float(max_delta)


def main() -> None:
    args = parse_args()
    _configure_kit_args()
    if not args.headless:
        _set_gui_visualization_defaults()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    env = None
    try:
        import carb
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        import omni.physx.bindings._physx as physx
        import omni.usd
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        settings = carb.settings.get_settings()
        settings.set_bool(physx.SETTING_SUPPRESS_READBACK, False)
        settings.set_bool(physx.SETTING_DISPLAY_SIMULATION_OUTPUT, True)
        settings.set_bool(physx.SETTING_DISPLAY_SIMULATION_DATA_VISUALIZER, True)
        settings.set_int(physx.SETTING_DISPLAY_COLLIDERS, physx.VisualizerMode.ALL)
        settings.set_int(physx.SETTING_DISPLAY_PARTICLES, physx.VisualizerMode.ALL)
        settings.set_int(
            physx.SETTING_DISPLAY_PARTICLES_POSITION_TYPE,
            physx.ParticleVisualizationPositionType.SIM_POSITIONS,
        )
        settings.set_int(
            physx.SETTING_DISPLAY_PARTICLES_RADIUS_TYPE,
            physx.ParticleVisualizationRadiusType.PARTICLE_CONTACT_OFFSET,
        )
        settings.set_bool(physx.SETTING_DISPLAY_PARTICLES_SHOW_PARTICLE_SET_PARTICLES, True)

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        if not args.headless:
            try:
                env_cfg.sim.render_interval = 1
            except Exception:
                pass
        env = gym.make(args.task, cfg=env_cfg)
        env.reset()
        uenv = env.unwrapped
        stage = omni.usd.get_context().get_stage()

        hide_usd_requested = os.getenv("RM65_FOOD_HIDE_USD_PARTICLES", "0").strip().lower() in ("1", "true", "yes", "on")
        hide_bowl = os.getenv("RM65_PHYS_CHECK_HIDE_BOWL_VISUAL", "1").strip().lower() in ("1", "true", "yes", "on")
        probe_steps = min(max(int(args.steps), 0), 4) if not args.headless else 0
        points_path, points_prim, particles_observable, max_delta = _probe_particle_observability(env, probe_steps)
        hide_usd = bool(hide_usd_requested and particles_observable)
        if hide_usd_requested and (not particles_observable):
            print(
                "[Visualize][WARN] requested RM65_FOOD_HIDE_USD_PARTICLES=1, but live particle motion was not "
                f"observable in-script (max_delta={max_delta:.6f} m). Keeping USD particles visible as fallback.",
                flush=True,
            )
        if points_path is not None:
            prim_type = "<invalid>"
            if points_prim is not None:
                try:
                    prim_type = str(points_prim.GetTypeName() or "").strip()
                except Exception:
                    prim_type = "<invalid>"
            print(
                f"[Visualize] particle_prim={points_path} prim_type={prim_type} "
                f"observable={int(bool(particles_observable))} max_delta={max_delta:.6f}",
                flush=True,
            )
        if hide_usd or hide_bowl:
            for env_id in range(int(args.num_envs)):
                if hide_usd:
                    _hide_imageable(stage, f"/World/envs/env_{env_id}/FoodParticles")
                if hide_bowl:
                    _hide_imageable(stage, f"/World/envs/env_{env_id}/Bowl")

        zero_action = torch.zeros((args.num_envs, env.action_space.shape[-1]), device=uenv.device)
        print(
            "[Visualize] showing PhysX particle debug spheres "
            f"task={args.task} envs={args.num_envs} steps={args.steps} headless={int(bool(args.headless))}",
            flush=True,
        )
        if hide_usd:
            print("[Visualize] hid static FoodParticles USD prims.", flush=True)
        elif hide_usd_requested:
            print("[Visualize] kept USD FoodParticles visible because debug/live particle motion was not observable.", flush=True)
        if hide_bowl:
            print("[Visualize] hid bowl visuals to reduce occlusion.", flush=True)

        for step in range(max(int(args.steps) - probe_steps, 0)):
            env.step(zero_action)
            if not args.headless and step % 60 == 0:
                print(f"[Visualize] step={step}", flush=True)

        print("[Visualize] done.", flush=True)
        if not args.headless:
            print("[Visualize] close the viewport window to exit.", flush=True)
            while app.is_running():
                app.update()
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
