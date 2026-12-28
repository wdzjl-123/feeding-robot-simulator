#!/usr/bin/env python
"""
Quick probe: drive spoon tip into particle cloud and report in_spoon counts.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RM65 spoon scoop probe.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-v0",
        help="Gym task to run.",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of envs (use 1 for probe).")
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--steps", type=int, default=400, help="Total sim steps.")
    parser.add_argument("--print-every", type=int, default=20, help="Print stats every N steps.")
    parser.add_argument("--x-offset", type=float, default=0.0, help="Offset from bowl center (x, m).")
    parser.add_argument("--y-offset", type=float, default=0.0, help="Offset from bowl center (y, m).")
    parser.add_argument("--z-offset", type=float, default=0.0, help="Additional depth offset (m).")
    parser.add_argument("--settle-steps", type=int, default=80, help="Steps to let IK settle before reporting.")
    parser.add_argument("--scan", action="store_true", help="Scan offset grid and report best in_spoon.")
    parser.add_argument("--scan-x", type=str, default="-0.02,0.02,0.01", help="Scan range x: start,end,step (m).")
    parser.add_argument("--scan-y", type=str, default="-0.02,0.02,0.01", help="Scan range y: start,end,step (m).")
    parser.add_argument("--scan-z", type=str, default="-0.03,0.01,0.01", help="Scan range z: start,end,step (m).")
    parser.add_argument("--scan-settle", type=int, default=40, help="Steps to settle per scan point.")
    parser.add_argument(
        "--scan-sdf-offset",
        action="store_true",
        help="Scan cavity SDF tool->SDF offset at the current tool pose.",
    )
    parser.add_argument(
        "--sdf-scan-x",
        type=str,
        default="-0.01,0.01,0.005",
        help="SDF offset scan range x: start,end,step (m).",
    )
    parser.add_argument(
        "--sdf-scan-y",
        type=str,
        default="-0.01,0.01,0.005",
        help="SDF offset scan range y: start,end,step (m).",
    )
    parser.add_argument(
        "--sdf-scan-z",
        type=str,
        default="-0.01,0.01,0.005",
        help="SDF offset scan range z: start,end,step (m).",
    )
    return parser.parse_args()


def _get_bowl_pose(bowl):
    bowl_pos_w = None
    bowl_quat_w = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos_w = bowl.data.root_pos_w
        bowl_quat_w = getattr(bowl.data, "root_quat_w", None)
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos_w, bowl_quat_w = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos_w, bowl_quat_w = bowl.get_world_pose()
    return bowl_pos_w, bowl_quat_w


def _parse_range(spec: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in str(spec).split(",") if p.strip()]
    if len(parts) != 3:
        raise ValueError(f"Invalid range spec '{spec}'. Expected start,end,step.")
    return float(parts[0]), float(parts[1]), float(parts[2])


def _frange(start: float, end: float, step: float) -> list[float]:
    if step == 0.0:
        raise ValueError("step must be non-zero")
    values = []
    if start <= end and step < 0:
        step = abs(step)
    if start >= end and step > 0:
        step = -step
    v = start
    if step > 0:
        while v <= end + 1.0e-9:
            values.append(float(v))
            v += step
    else:
        while v >= end - 1.0e-9:
            values.append(float(v))
            v += step
    return values


def _eprint(*args, **kwargs):
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def main() -> None:
    args = parse_args()
    if args.num_envs != 1:
        _eprint("[WARN] Probe is designed for num-envs=1. Continuing anyway.")

    os.environ.setdefault("RM65_FORCE_LOCK_WAYPOINT", "0")
    os.environ.setdefault("RM65_SCOOP_TERM_ENABLE", "0")

    ROOT = Path(__file__).resolve().parents[1]
    SOURCE_DIR = ROOT / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = SOURCE_DIR / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import torch
    import isaaclab_tasks  # noqa: F401
    from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
    from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab.utils import math as math_utils
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo.food_particles import (
        _compute_particle_counts,
        _ensure_cache,
        _get_stage,
        _points_prim,
        food_particle_z_stats,
    )

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.sim.render_interval = max(args.render_interval, env_cfg.decimation)
    env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
        body_name="spoon_tip",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
    )

    env = gym.make(args.task, cfg=env_cfg)
    obs, _ = env.reset()
    uenv = env.unwrapped

    cmd = uenv.command_manager.get_term("ee_pose")
    cmd._lock_waypoint_idx = 1
    cmd.waypoint_idx[:] = 1
    cmd._set_pose_command_from_waypoints()
    desired_quat_b = cmd.pose_command_b[:, 3:7].clone()

    cfg = uenv.cfg
    food_enable = bool(getattr(cfg, "_food_enable", False))
    spoon_box = getattr(cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(cfg, "_scoop_bowl_radius", 0.06))
    reward_every = int(getattr(cfg, "_food_reward_every", 1))
    reward_norm = int(getattr(cfg, "_food_reward_norm_count", 200))
    particle_count = int(getattr(cfg, "_food_particle_count", 0))

    bowl = uenv.scene["bowl"]
    robot = uenv.scene["robot"]
    tool_id = robot.find_bodies("spoon_tip")[0][0]
    spoon_is_cavity_sdf = isinstance(spoon_box, dict) and str(spoon_box.get("mode", "")).strip().lower() == "cavity_sdf"
    cavity_fallback_box = None
    if spoon_is_cavity_sdf and isinstance(spoon_box, dict):
        cavity_fallback_box = spoon_box.get("fallback", None) or spoon_box.get("box", None)
        if cavity_fallback_box is None:
            cavity_fallback_box = (-0.03, 0.09, 0.03, -0.02, 0.03)
        cavity_fallback_box = tuple(float(x) for x in cavity_fallback_box)

    def _norm_count() -> float:
        pcount = int(particle_count)
        if pcount <= 0:
            try:
                pcount = int(_ensure_cache(uenv)["particle_counts"].max().item())
            except Exception:
                pcount = 0
        ncount = float(reward_norm) if int(reward_norm) > 0 else float(pcount)
        return float(ncount) if ncount > 0.0 else 0.0

    def _compute_counts_no_cache(spoon_box_cfg):
        # NOTE: _compute_particle_counts caches per env step; force recompute so we can scan SDF offsets
        # without advancing the simulator.
        _ensure_cache(uenv)["last_step"] = -1
        return _compute_particle_counts(
            env=uenv,
            bowl_name="bowl",
            tool_body_name="spoon_tip",
            spoon_box=spoon_box_cfg,
            bowl_radius=bowl_radius,
            reward_every=1,
        )

    def _step_towards_offset(x_off: float, y_off: float, z_off: float):
        simulation_app.update()
        bowl_pos_w, bowl_quat_w = _get_bowl_pose(bowl)
        if bowl_pos_w is None:
            raise RuntimeError("Unable to read bowl pose.")
        if not torch.is_tensor(bowl_pos_w):
            bowl_pos_w = torch.as_tensor(bowl_pos_w, device=uenv.device)
        if bowl_quat_w is None:
            bowl_quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0], device=uenv.device).repeat(1, 1)
        elif not torch.is_tensor(bowl_quat_w):
            bowl_quat_w = torch.as_tensor(bowl_quat_w, device=uenv.device)
        bowl_pos_w = bowl_pos_w.view(1, 3)
        bowl_quat_w = bowl_quat_w.view(1, 4)

        z_stats = food_particle_z_stats(uenv, bowl_name="bowl", stats_every=1)
        z_mean = z_stats[0, 1] if z_stats.numel() > 0 else torch.tensor(float("nan"), device=uenv.device)
        if torch.isfinite(z_mean):
            z_local = float(z_mean.item()) + float(z_off)
        else:
            z_local = float(z_off)
        offset_local = torch.tensor([x_off, y_off, z_local], device=uenv.device)
        offset_world = math_utils.quat_apply(bowl_quat_w, offset_local.view(1, 3))
        target_pos_w = bowl_pos_w + offset_world

        root_pos_w = robot.data.root_pos_w[0]
        root_quat_w = robot.data.root_quat_w[0]
        pos_b = math_utils.quat_apply_inverse(root_quat_w.view(1, 4), target_pos_w - root_pos_w.view(1, 3))

        action = torch.zeros((1, 7), device=uenv.device)
        action[:, :3] = pos_b
        action[:, 3:7] = desired_quat_b
        env.step(action)

        return bowl_pos_w, target_pos_w, z_mean

    def _collect_debug(bowl_pos_w, target_pos_w, z_mean):
        in_spoon_t, outside_t = _compute_counts_no_cache(spoon_box)
        in_spoon = int(in_spoon_t[0].item())
        outside = int(outside_t[0].item())
        norm_count = _norm_count()
        ratio = float(min(max(in_spoon / norm_count, 0.0), 1.0)) if norm_count > 0.0 else 0.0
        box_in_spoon = None
        box_ratio = None
        if spoon_is_cavity_sdf and cavity_fallback_box is not None:
            box_in_t, _ = _compute_counts_no_cache(cavity_fallback_box)
            box_in_spoon = int(box_in_t[0].item())
            box_ratio = float(min(max(box_in_spoon / norm_count, 0.0), 1.0)) if norm_count > 0.0 else 0.0
        tool_pos_w = robot.data.body_pos_w[0, tool_id]
        bowl_dist = torch.linalg.norm(tool_pos_w - bowl_pos_w[0]).item()
        target_dist = torch.linalg.norm(tool_pos_w - target_pos_w[0]).item()

        cache = _ensure_cache(uenv)
        points_path = cache["points_paths"].get(0)
        num_pts = 0
        min_d = float("nan")
        mean_d = float("nan")
        max_d = float("nan")
        if points_path:
            stage = _get_stage()
            # NOTE:
            # `food_particles._ensure_cache()` stores raw `Usd.Prim` handles in `cache["points_prims"]`.
            # For debugging, we want the typed schema (UsdGeom.Points or UsdGeom.PointInstancer).
            points_geom = _points_prim(stage, points_path)
            if points_geom is not None:
                pts = None
                try:
                    if hasattr(points_geom, "GetPointsAttr"):
                        pts = points_geom.GetPointsAttr().Get()
                    elif hasattr(points_geom, "GetPositionsAttr"):
                        pts = points_geom.GetPositionsAttr().Get()
                except Exception:
                    pts = None
                if pts:
                    num_pts = len(pts)
                    pts_t = torch.as_tensor([[p[0], p[1], p[2]] for p in pts], device=uenv.device, dtype=tool_pos_w.dtype)
                    dist = torch.linalg.norm(pts_t - tool_pos_w.view(1, 3), dim=1)
                    min_d = float(dist.min().item())
                    mean_d = float(dist.mean().item())
                    max_d = float(dist.max().item())
        z_mean_val = float(z_mean.item()) if torch.is_tensor(z_mean) and torch.isfinite(z_mean) else float("nan")
        offset = None
        if spoon_is_cavity_sdf and isinstance(spoon_box, dict):
            raw = spoon_box.get("offset", (0.0, 0.0, 0.0))
            try:
                offset = tuple(float(v) for v in raw)
            except Exception:
                offset = (0.0, 0.0, 0.0)
        return {
            "in_spoon": int(in_spoon),
            "outside": int(outside),
            "ratio": float(ratio),
            "box_in_spoon": box_in_spoon,
            "box_ratio": box_ratio,
            "sdf_offset": offset,
            "pts": int(num_pts),
            "tool_bowl": float(bowl_dist),
            "tool_target": float(target_dist),
            "min_d": float(min_d),
            "mean_d": float(mean_d),
            "max_d": float(max_d),
            "z_mean": float(z_mean_val),
        }

    def _probe_stats(step: int, bowl_pos_w, target_pos_w, z_mean):
        dbg = _collect_debug(bowl_pos_w, target_pos_w, z_mean)
        extra = ""
        if spoon_is_cavity_sdf:
            off = dbg.get("sdf_offset", None)
            if off is not None:
                extra += f" sdf_off=({off[0]:+.4f},{off[1]:+.4f},{off[2]:+.4f})"
            box_in = dbg.get("box_in_spoon", None)
            box_ratio = dbg.get("box_ratio", None)
            if box_in is not None and box_ratio is not None:
                extra += f" box_in={int(box_in)} box_ratio={float(box_ratio):.4f}"
        _eprint(
            f"[Probe] step={step:04d} in_spoon={dbg['in_spoon']} "
            f"outside={dbg['outside']} ratio={dbg['ratio']:.4f} "
            f"pts={dbg['pts']} tool_bowl={dbg['tool_bowl']:.4f} tool_target={dbg['tool_target']:.4f} "
            f"min/mean/max={dbg['min_d']:.4f}/{dbg['mean_d']:.4f}/{dbg['max_d']:.4f} "
            f"z_mean={dbg['z_mean']:.4f}{extra}"
        )

    def _scan_sdf_offsets() -> None:
        if not spoon_is_cavity_sdf or not isinstance(spoon_box, dict):
            _eprint("[WARN] --scan-sdf-offset requires RM65_FOOD_SPOON_COUNT_MODE=cavity_sdf.")
            return

        base_raw = spoon_box.get("offset", (0.0, 0.0, 0.0))
        try:
            base_offset = tuple(float(v) for v in base_raw)
        except Exception:
            base_offset = (0.0, 0.0, 0.0)

        scan_x = _frange(*_parse_range(args.sdf_scan_x))
        scan_y = _frange(*_parse_range(args.sdf_scan_y))
        scan_z = _frange(*_parse_range(args.sdf_scan_z))

        norm_count = _norm_count()
        box_in = None
        if cavity_fallback_box is not None:
            box_in_t, _ = _compute_counts_no_cache(cavity_fallback_box)
            box_in = int(box_in_t[0].item())
            box_ratio = float(min(max(box_in / norm_count, 0.0), 1.0)) if norm_count > 0.0 else 0.0
            _eprint(f"[SDFScan] fallback_box_in={box_in} box_ratio={box_ratio:.4f}")
        _eprint(f"[SDFScan] base_offset=({base_offset[0]:+.4f},{base_offset[1]:+.4f},{base_offset[2]:+.4f})")

        best = {"in_spoon": -1, "ratio": -1.0, "delta": (0.0, 0.0, 0.0), "offset": base_offset}
        try:
            for dx in scan_x:
                for dy in scan_y:
                    for dz in scan_z:
                        new_offset = (base_offset[0] + dx, base_offset[1] + dy, base_offset[2] + dz)
                        spoon_box["offset"] = new_offset
                        in_t, _ = _compute_counts_no_cache(spoon_box)
                        in_i = int(in_t[0].item())
                        ratio = float(min(max(in_i / norm_count, 0.0), 1.0)) if norm_count > 0.0 else 0.0
                        frac_vs_box = float(in_i / box_in) if box_in is not None and box_in > 0 else float("nan")
                        _eprint(
                            f"[SDFScan] d=({dx:+.3f},{dy:+.3f},{dz:+.3f}) "
                            f"offset=({new_offset[0]:+.4f},{new_offset[1]:+.4f},{new_offset[2]:+.4f}) "
                            f"in_spoon={in_i} ratio={ratio:.4f} vs_box={frac_vs_box:.3f}"
                        )
                        if in_i > best["in_spoon"] or (in_i == best["in_spoon"] and ratio > best["ratio"]):
                            best = {"in_spoon": in_i, "ratio": ratio, "delta": (dx, dy, dz), "offset": new_offset}
        finally:
            spoon_box["offset"] = base_offset

        _eprint(
            "[SDFScanBest] "
            f"offset=({best['offset'][0]:+.4f},{best['offset'][1]:+.4f},{best['offset'][2]:+.4f}) "
            f"delta=({best['delta'][0]:+.4f},{best['delta'][1]:+.4f},{best['delta'][2]:+.4f}) "
            f"in_spoon={best['in_spoon']} ratio={best['ratio']:.4f}"
        )
        _eprint(
            "[SDFScanSuggestEnv] "
            f"RM65_FOOD_CAVITY_SDF_OFFSET_X_M={best['offset'][0]:+.6f} "
            f"RM65_FOOD_CAVITY_SDF_OFFSET_Y_M={best['offset'][1]:+.6f} "
            f"RM65_FOOD_CAVITY_SDF_OFFSET_Z_M={best['offset'][2]:+.6f}"
        )

    if args.scan:
        scan_x = _frange(*_parse_range(args.scan_x))
        scan_y = _frange(*_parse_range(args.scan_y))
        scan_z = _frange(*_parse_range(args.scan_z))
        best = {"in_spoon": -1, "ratio": -1.0, "offset": (0.0, 0.0, 0.0)}
        step = 0
        for x_off in scan_x:
            for y_off in scan_y:
                for z_off in scan_z:
                    x = float(args.x_offset) + x_off
                    y = float(args.y_offset) + y_off
                    z = float(args.z_offset) + z_off
                    for _ in range(int(args.scan_settle)):
                        bowl_pos_w, target_pos_w, z_mean = _step_towards_offset(x, y, z)
                        step += 1
                    dbg = _collect_debug(bowl_pos_w, target_pos_w, z_mean)
                    current_in = dbg["in_spoon"]
                    current_ratio = dbg["ratio"]
                    _eprint(
                        f"[Scan] offset=({x:+.3f},{y:+.3f},{z:+.3f}) in_spoon={current_in} "
                        f"ratio={current_ratio:.4f} outside={dbg['outside']} pts={dbg['pts']} "
                        f"tool_bowl={dbg['tool_bowl']:.4f} tool_target={dbg['tool_target']:.4f} "
                        f"min/mean/max={dbg['min_d']:.4f}/{dbg['mean_d']:.4f}/{dbg['max_d']:.4f} "
                        f"z_mean={dbg['z_mean']:.4f}"
                    )
                    if current_in > best["in_spoon"] or (
                        current_in == best["in_spoon"] and current_ratio > best["ratio"]
                    ):
                        best = {"in_spoon": current_in, "ratio": current_ratio, "offset": (x, y, z)}
        _eprint(
            "[ScanBest] "
            f"offset=({best['offset'][0]:+.3f},{best['offset'][1]:+.3f},{best['offset'][2]:+.3f}) "
            f"in_spoon={best['in_spoon']} ratio={best['ratio']:.4f}"
        )
        _eprint(
            "[ScanSuggestEnv] "
            f"RM65_WP_BOTTOM_X={best['offset'][0]:+.6f} RM65_WP_BOTTOM_Y={best['offset'][1]:+.6f} "
            f"RM65_WP_ABOVE_X={best['offset'][0]:+.6f} RM65_WP_ABOVE_Y={best['offset'][1]:+.6f}"
        )
        if args.scan_sdf_offset:
            # Re-settle at the best tool pose, then scan the cavity SDF offset without moving the simulator.
            x_best, y_best, z_best = best["offset"]
            for _ in range(max(1, int(args.scan_settle))):
                bowl_pos_w, target_pos_w, z_mean = _step_towards_offset(x_best, y_best, z_best)
            _probe_stats(step, bowl_pos_w, target_pos_w, z_mean)
            _scan_sdf_offsets()
    else:
        if args.scan_sdf_offset:
            x = float(args.x_offset)
            y = float(args.y_offset)
            z = float(args.z_offset)
            for step in range(max(1, int(args.settle_steps))):
                bowl_pos_w, target_pos_w, z_mean = _step_towards_offset(x, y, z)
            _probe_stats(int(args.settle_steps), bowl_pos_w, target_pos_w, z_mean)
            _scan_sdf_offsets()
            env.close()
            simulation_app.close()
            return
        for step in range(int(args.steps)):
            x = float(args.x_offset)
            y = float(args.y_offset)
            z = float(args.z_offset)
            bowl_pos_w, target_pos_w, z_mean = _step_towards_offset(x, y, z)
            if step >= int(args.settle_steps) and step % int(args.print_every) == 0:
                _probe_stats(step, bowl_pos_w, target_pos_w, z_mean)

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
