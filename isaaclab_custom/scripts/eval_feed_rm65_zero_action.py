#!/usr/bin/env python
"""
Evaluate RM65 feed (scoop-only) environment with *zero residual actions*.

Purpose:
  - Isolate "trajectory/physics/counting" from "policy behavior":
      * if zero-action yields > 0, the semantic trajectory + counting are feasible.
      * if zero-action yields ~ 0, fix trajectory alignment / insertion depth / SDF gating first.

Outputs:
  - Per-episode: yield_max/yield_end, progress_mean, path_dist_mean.
  - Summary stats over N episodes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Ensure local source packages are importable when running via kit python
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def _eprint(*args, **kwargs):
    # NOTE: stdout is often suppressed after Kit (AppLauncher) starts; use stderr for user-facing output.
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": float("nan"), "std": float("nan")}
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate RM65 environment with zero actions (no policy).")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-v0",
        help="Gym task to evaluate (scoop-only PPO IK residual by default).",
    )
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel environments (recommend 1).")
    parser.add_argument("--num-episodes", "--episodes", type=int, default=5, help="Total episodes to evaluate.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional max env steps per episode for debugging (0 = no cap).",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer.")
    parser.add_argument("--render-interval", type=int, default=1, help="Render every N sim steps.")
    parser.add_argument("--seed", type=int, default=None, help="Optional environment seed.")
    parser.add_argument("--output", type=str, default=None, help="Optional output JSON path.")
    parser.add_argument("--progress-every", type=int, default=1, help="Print progress every N episodes (0=disable).")
    parser.add_argument(
        "--physics-check",
        action="store_true",
        help=(
            "Collect physics diagnostics (proxy↔bowl contact forces, insertion depth, particle-set USD readback sanity); "
            "slightly slower."
        ),
    )
    parser.add_argument(
        "--physics-stats-every",
        type=int,
        default=10,
        help="Sample particle physics stats every N sim steps (only with --physics-check).",
    )
    parser.add_argument(
        "--speed-threshold",
        type=float,
        default=0.05,
        help="Speed threshold (m/s) used for 'high-speed' contact heuristics (only with --physics-check).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        max_steps_cap = int(args.max_steps)
    except Exception:
        max_steps_cap = 0
    max_steps_cap = int(max(max_steps_cap, 0))

    # NOTE:
    # The Isaac Lab experience files set `/physics/updateParticlesToUsd=false` for performance. In practice,
    # GPU particle pipelines frequently do not author per-particle state back into USD, even when USD updates
    # are requested. Therefore, `--physics-check` prioritizes *observability*:
    #   - keep Fabric enabled by default (so we can read particle state from USDRT/Fabric), and
    #   - enable PhysX particle debug visualization for the viewport.
    #
    # If you explicitly want to try USD point updates (slower / often ineffective on GPU), set:
    #   RM65_PHYS_CHECK_DISABLE_FABRIC=1
    # Settings are most reliably applied as Kit args *before* SimulationApp starts.
    if bool(args.physics_check):
        disable_fabric = os.getenv("RM65_PHYS_CHECK_DISABLE_FABRIC", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        kit_args = [
            "--/physics/suppressReadback=false",
            # IsaacLab experiences default to `updateToUsd=false` and `fabricUpdateTransformations=false` for
            # performance. When we also disable suppressReadback for observability, the viewport can end up with
            # *no* transform update path (neither USD nor Fabric), which makes PhysX debug visualization appear to
            # "not work" (nothing moves / no particles drawn). Enable Fabric transform updates for GUI debug runs.
            "--/physics/fabricUpdateTransformations=true",
            # Use PhysX debug visualization to show *simulated* particle positions (GPU particles often do not
            # write back to USD points/velocities, so the normal viewport can look static).
            "--/persistent/physics/visualizationDisplayParticles=2",  # VisualizerMode.ALL
            "--/persistent/physics/visualizationDisplayParticlesParticlePositions=0",  # SIM_POSITIONS
            "--/persistent/physics/visualizationDisplayParticlesParticleRadius=2",  # PARTICLE_CONTACT_OFFSET
            "--/persistent/physics/visualizationDisplayParticlesShowParticleSetParticles=true",
        ]
        if bool(disable_fabric):
            kit_args = [
                "--/physics/updateToUsd=true",
                "--/physics/updateParticlesToUsd=true",
                "--/physics/updateVelocitiesToUsd=true",
                "--/physics/updateForceSensorsToUsd=true",
                # Required for PhysX to author particle-set changes back to USD.
                "--/physics/enableParticleAuthoring=true",
                # Disable Fabric update paths (we also try to disable Fabric at runtime).
                "--/physics/fabricUpdateTransformations=false",
                "--/physics/fabricUpdateVelocities=false",
                "--/physics/fabricUpdateForceSensors=false",
                "--/physics/fabricUpdateJointStates=false",
                "--/physics/fabricUseGPUInterop=false",
                *kit_args,
            ]
        for a in kit_args:
            if a not in sys.argv:
                sys.argv.append(a)

    # Helpful to catch "stale" shell exports overriding the new defaults.
    rm65_env = {k: v for k, v in os.environ.items() if k.startswith("RM65_")}
    if rm65_env:
        _eprint("[INFO] RM65 env overrides:")
        for k in sorted(rm65_env.keys()):
            _eprint(f"  {k}={rm65_env[k]}")
    else:
        _eprint("[INFO] RM65 env overrides: <none>")

    # Launch app early so omni.* extensions are available for downstream imports.
    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    if bool(args.physics_check):
        disable_fabric = os.getenv("RM65_PHYS_CHECK_DISABLE_FABRIC", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if bool(disable_fabric):
            # Optional: attempt to disable Fabric for USD readback.
            try:
                from isaacsim.core.simulation_manager import SimulationManager

                SimulationManager.enable_fabric(False)
                _eprint("[INFO] Disabled PhysX Fabric integration (--physics-check): USD readback requested.")
            except Exception as e:
                _eprint(f"[PHYS][WARN] Failed to disable PhysX Fabric integration: {e}")
        else:
            _eprint("[INFO] Kept PhysX Fabric integration enabled (--physics-check): using USDRT for particle stats.")

        # Enable the PhysX simulation data visualizer (this is what draws particle debug primitives).
        try:
            import carb
            import omni.physx.bindings._physx as physx

            settings = carb.settings.get_settings()
            settings.set_bool(physx.SETTING_SUPPRESS_READBACK, False)
            settings.set_bool(physx.SETTING_DISPLAY_SIMULATION_OUTPUT, True)
            settings.set_bool(physx.SETTING_DISPLAY_SIMULATION_DATA_VISUALIZER, True)
            if not bool(disable_fabric):
                # IsaacLab experiences default these off; turn them on for GUI observability.
                settings.set_bool("/physics/fabricUpdateTransformations", True)
            # Show collider geometry (helps confirm proxy↔bowl collision even when the proxy is kinematic).
            settings.set_int(physx.SETTING_DISPLAY_COLLIDERS, physx.VisualizerMode.ALL)
            # Show PhysX particle debug visualization in the viewport (sim positions, contact radii).
            settings.set_int(physx.SETTING_DISPLAY_PARTICLES, physx.VisualizerMode.ALL)
            settings.set_int(physx.SETTING_DISPLAY_PARTICLES_POSITION_TYPE, physx.ParticleVisualizationPositionType.SIM_POSITIONS)
            settings.set_int(physx.SETTING_DISPLAY_PARTICLES_RADIUS_TYPE, physx.ParticleVisualizationRadiusType.PARTICLE_CONTACT_OFFSET)
            settings.set_bool(physx.SETTING_DISPLAY_PARTICLES_SHOW_PARTICLE_SET_PARTICLES, True)
            if bool(disable_fabric):
                # When explicitly disabling Fabric, request USD updates too (best-effort).
                settings.set_bool(physx.SETTING_ENABLE_PARTICLE_AUTHORING, True)
                settings.set_bool(physx.SETTING_UPDATE_TO_USD, True)
                settings.set_bool(physx.SETTING_UPDATE_PARTICLES_TO_USD, True)
                settings.set_bool(physx.SETTING_UPDATE_VELOCITIES_TO_USD, True)
                settings.set_bool("/physics/fabricUpdateTransformations", False)
                settings.set_bool("/physics/fabricUpdateVelocities", False)
                settings.set_bool("/physics/fabricUpdateForceSensors", False)
                settings.set_bool("/physics/fabricUpdateJointStates", False)
                settings.set_bool("/physics/fabricUseGPUInterop", False)
            try:
                auth = int(bool(settings.get_as_bool(physx.SETTING_ENABLE_PARTICLE_AUTHORING)))
                upd = int(bool(settings.get_as_bool(physx.SETTING_UPDATE_PARTICLES_TO_USD)))
                fab = int(bool(settings.get_as_bool("/physics/fabricUpdateTransformations")))
                sup = int(bool(settings.get_as_bool(physx.SETTING_SUPPRESS_READBACK)))
                viz = int(bool(settings.get_as_bool(physx.SETTING_DISPLAY_SIMULATION_DATA_VISUALIZER)))
                _eprint(
                    "[INFO] PhysX settings (--physics-check): "
                    f"enableParticleAuthoring={auth} updateParticlesToUsd={upd} "
                    f"fabricUpdateTransformations={fab} suppressReadback={sup} simViz={viz}"
                )
            except Exception:
                _eprint("[INFO] Enabled PhysX setting: /physics/updateParticlesToUsd=true (--physics-check)")
        except Exception:
            pass

        if (not bool(args.headless)) and os.getenv("RM65_FOOD_HIDE_USD_PARTICLES", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        ):
            _eprint(
                "[PHYS][WARN] RM65_FOOD_HIDE_USD_PARTICLES=1 hides the USD particle prim. If your viewport does not show "
                "PhysX particle debug drawing, you may see *no particles at all*. Set it to 0 to keep the (possibly "
                "static) USD particles visible for reference."
            )

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    # Optional: disable Fabric end-to-end (best effort) for USD readback.
    if bool(args.physics_check) and os.getenv("RM65_PHYS_CHECK_DISABLE_FABRIC", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        try:
            env_cfg.sim.use_fabric = False
        except Exception:
            pass
    if args.seed is not None:
        env_cfg.seed = int(args.seed)
    desired_render = args.render_interval if not args.headless else env_cfg.decimation
    env_cfg.sim.render_interval = max(int(desired_render), int(env_cfg.decimation))

    env = gym.make(args.task, cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)
    uenv = env.unwrapped
    device = uenv.device

    # Optional GUI aid: hide the bowl visual so PhysX particle debug spheres inside the bowl are not occluded.
    if bool(args.physics_check) and (not bool(args.headless)):
        hide_bowl_visual = os.getenv("RM65_PHYS_CHECK_HIDE_BOWL_VISUAL", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        if bool(hide_bowl_visual):
            try:
                import omni.usd
                from pxr import UsdGeom

                stage = omni.usd.get_context().get_stage()
                if stage is not None:
                    for env_i in range(int(args.num_envs)):
                        root = f"/World/envs/env_{env_i}"
                        bowl = stage.GetPrimAtPath(f"{root}/Bowl")
                        if bowl and bowl.IsValid():
                            img = UsdGeom.Imageable(bowl)
                            if img:
                                img.MakeInvisible()
                    _eprint("[PHYS] Hid bowl visual prims for PhysX particle debug visibility (RM65_PHYS_CHECK_HIDE_BOWL_VISUAL=1).")
            except Exception as e:
                _eprint(f"[PHYS][WARN] Failed to hide bowl visuals: {type(e).__name__}: {e}")

    # ---- physics-check PASS/FAIL thresholds (non-USD-point based) ----
    # Conservative defaults; override via env vars.
    require_scoop = os.getenv("RM65_PHYS_CHECK_REQUIRE_SCOOP", "1").strip().lower() in ("1", "true", "yes", "on")
    require_bowl_contact = os.getenv("RM65_PHYS_CHECK_REQUIRE_BOWL_CONTACT", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    try:
        pass_min_scoop_yield = float(os.getenv("RM65_PHYS_PASS_MIN_SCOOP_YIELD", "0.05"))
    except Exception:
        pass_min_scoop_yield = 0.05
    try:
        pass_min_carry_yield = float(os.getenv("RM65_PHYS_PASS_MIN_CARRY_YIELD", "0.02"))
    except Exception:
        pass_min_carry_yield = 0.02
    try:
        pass_min_scoop_phase = float(os.getenv("RM65_PHYS_PASS_MIN_SCOOP_PHASE", "2"))
    except Exception:
        pass_min_scoop_phase = 2.0
    try:
        pass_min_rim_depth_m = float(os.getenv("RM65_PHYS_PASS_MIN_RIM_DEPTH_M", "0.01"))
    except Exception:
        pass_min_rim_depth_m = 0.01
    try:
        pass_min_proxy_bowl_force_n = float(os.getenv("RM65_PHYS_PASS_MIN_PROXY_BOWL_FORCE_N", "1.0"))
    except Exception:
        pass_min_proxy_bowl_force_n = 1.0
    try:
        pass_min_particle_contacts = float(os.getenv("RM65_PHYS_PASS_MIN_PARTICLE_CONTACTS", "100.0"))
    except Exception:
        pass_min_particle_contacts = 100.0
    try:
        pass_max_proxy_follow_err_pos_m = float(os.getenv("RM65_PHYS_PASS_MAX_PROXY_FOLLOW_ERR_POS_M", "0.005"))
    except Exception:
        pass_max_proxy_follow_err_pos_m = 0.005
    try:
        pass_max_proxy_follow_err_rot_rad = float(os.getenv("RM65_PHYS_PASS_MAX_PROXY_FOLLOW_ERR_ROT_RAD", "0.15"))
    except Exception:
        pass_max_proxy_follow_err_rot_rad = 0.15
    pass_min_scoop_yield = float(max(pass_min_scoop_yield, 0.0))
    pass_min_carry_yield = float(max(pass_min_carry_yield, 0.0))
    pass_min_scoop_phase = float(max(pass_min_scoop_phase, 0.0))
    pass_min_rim_depth_m = float(max(pass_min_rim_depth_m, 0.0))
    pass_min_proxy_bowl_force_n = float(max(pass_min_proxy_bowl_force_n, 0.0))
    pass_min_particle_contacts = float(max(pass_min_particle_contacts, 0.0))
    pass_max_proxy_follow_err_pos_m = float(max(pass_max_proxy_follow_err_pos_m, 0.0))
    pass_max_proxy_follow_err_rot_rad = float(max(pass_max_proxy_follow_err_rot_rad, 0.0))

    if args.output is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        args.output = str(ROOT / "logs" / "rsl_rl" / "rm65_feed" / f"zero_action_eval_{timestamp}.json")

    cmd_term = uenv.command_manager.get_term("ee_pose")

    # Particle metric parameters (consistent with eval scripts).
    spoon_box = getattr(uenv.cfg, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03))
    bowl_radius = float(getattr(uenv.cfg, "_scoop_bowl_radius", 0.06))
    particle_count = int(getattr(uenv.cfg, "_food_particle_count", 0))
    reward_every = int(getattr(uenv.cfg, "_food_reward_every", 1))
    bowl_name = "bowl"
    tool_body_name = "spoon_tip"
    denom = float(max(particle_count, 1))
    rim_height_m = float(getattr(cmd_term, "_scoop_rim_height_m", 0.085))
    # Consider particles "carried" only when the tool is safely above the rim by this clearance.
    # This is a pragmatic proxy for "particles stayed with the spoon during lift".
    try:
        carry_rim_clearance_m = float(os.getenv("RM65_EVAL_CARRY_RIM_CLEARANCE_M", "0.005"))
    except Exception:
        carry_rim_clearance_m = 0.005
    if not np.isfinite(carry_rim_clearance_m):
        carry_rim_clearance_m = 0.005
    carry_rim_clearance_m = float(max(carry_rim_clearance_m, 0.0))

    # Depth diagnostics: how deep the tool actually goes relative to the bowl frame.
    # - tool_rel_z_min: minimum Z of the tool in bowl frame (0 ~= bowl bottom if bowl origin is at bottom).
    # - rim_depth_max: maximum penetration below rim plane (meters); >0 means below rim.
    from isaaclab.utils.math import convert_quat, quat_apply, quat_inv

    # Particle physical parameters (for sanity checks; should match env cfg defaults).
    try:
        particle_spacing_m = float(os.getenv("RM65_FOOD_PARTICLE_SPACING_M", "0.003"))
    except Exception:
        particle_spacing_m = 0.003
    try:
        particle_density = float(os.getenv("RM65_FOOD_PARTICLE_DENSITY", "1000.0"))
    except Exception:
        particle_density = 1000.0
    try:
        particle_mass = float(os.getenv("RM65_FOOD_PARTICLE_MASS", "0.0"))
    except Exception:
        particle_mass = 0.0
    if not np.isfinite(particle_spacing_m) or particle_spacing_m <= 0.0:
        particle_spacing_m = 0.003
    if not np.isfinite(particle_density) or particle_density <= 0.0:
        particle_density = 1000.0
    if not np.isfinite(particle_mass):
        particle_mass = 0.0
    if particle_mass <= 0.0:
        particle_mass = float(particle_density) * float(particle_spacing_m) ** 3
        particle_mass = max(particle_mass, 1.0e-8)

    robot = uenv.scene["robot"]
    bowl = uenv.scene[bowl_name]
    try:
        bowl_init = getattr(getattr(uenv.cfg.scene, "bowl", None), "init_state", None)
        face_init = getattr(getattr(uenv.cfg.scene, "face", None), "init_state", None)
        if bowl_init is not None and getattr(bowl_init, "pos", None) is not None:
            _eprint(f"[INFO] Scene init: bowl.pos={tuple(float(x) for x in bowl_init.pos)}")
        if face_init is not None and getattr(face_init, "pos", None) is not None:
            _eprint(f"[INFO] Scene init: face.pos={tuple(float(x) for x in face_init.pos)}")
    except Exception:
        pass

    try:
        tool_body_id = robot.find_bodies(tool_body_name)[0][0]
    except Exception:
        tool_body_name = "Link6"
        tool_body_id = robot.find_bodies(tool_body_name)[0][0]

    def _root_pose_w(obj):
        pos_w = None
        quat_w = None
        data = getattr(obj, "data", None)
        if data is not None and hasattr(data, "root_pos_w"):
            pos_w = data.root_pos_w
            quat_w = getattr(data, "root_quat_w", None)
        if pos_w is None:
            if hasattr(obj, "get_world_poses"):
                pos_w, quat_w = obj.get_world_poses()
            elif hasattr(obj, "get_world_pose"):
                pos_w, quat_w = obj.get_world_pose()
        if pos_w is None:
            raise RuntimeError("Unable to read object world pose.")

        if not torch.is_tensor(pos_w):
            pos_w = torch.as_tensor(pos_w, device=device, dtype=torch.float32)
        if quat_w is None:
            quat_w = torch.tensor([1.0, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
        if not torch.is_tensor(quat_w):
            quat_w = torch.as_tensor(quat_w, device=device, dtype=torch.float32)

        if pos_w.ndim == 1:
            pos_w = pos_w.unsqueeze(0)
        if quat_w.ndim == 1:
            quat_w = quat_w.unsqueeze(0)
        if pos_w.shape[0] == 1 and args.num_envs > 1:
            pos_w = pos_w.expand(args.num_envs, -1)
        if quat_w.shape[0] == 1 and args.num_envs > 1:
            quat_w = quat_w.expand(args.num_envs, -1)
        return pos_w, quat_w

    # Determine action shape and create a constant zero action tensor.
    try:
        act_dim = int(env.action_space.shape[-1])
    except Exception:
        # Fallback: common residual IK action dim is 6.
        act_dim = 6
    zero_actions = torch.zeros(args.num_envs, act_dim, device=device, dtype=torch.float32)

    _eprint(f"[INFO] Task: {args.task}")
    _eprint(f"[INFO] Env device: {device}, envs={args.num_envs}, action_dim={act_dim}")
    _eprint(f"[INFO] Episodes: {args.num_episodes}")
    _eprint(f"[INFO] Particle count: {particle_count} (yield denom={denom})")
    _eprint(
        "[INFO] Particle physics (expected): "
        f"spacing={particle_spacing_m:.6f}m density={particle_density:.1f}kg/m^3 mass={particle_mass:.3e}kg",
    )
    _eprint(f"[INFO] Output: {args.output}")
    try:
        robot_usd = getattr(getattr(getattr(uenv.cfg, "scene", None), "robot", None), "spawn", None)
        robot_usd = getattr(robot_usd, "usd_path", None)
    except Exception:
        robot_usd = None
    _eprint(f"[INFO] Robot USD: {robot_usd}")
    _eprint(
        "[INFO] Scoop params: "
        f"mode={getattr(cmd_term, '_scoop_path_mode', 'n/a')} "
        f"sem_insert_depth={getattr(cmd_term, '_scoop_sem_insert_depth', 'n/a')} "
        f"sem_entry_height={getattr(cmd_term, '_scoop_sem_entry_height', 'n/a')} "
        f"auto_calib={getattr(cmd_term, '_scoop_auto_calibrate', 'n/a')}",
    )

    # Per-env accumulators
    step_count = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    sum_path_dist = torch.zeros(args.num_envs, device=device)
    sum_progress = torch.zeros(args.num_envs, device=device)
    max_in_spoon = torch.zeros(args.num_envs, device=device)
    last_in_spoon = torch.zeros(args.num_envs, device=device)
    max_carry_in_spoon = torch.zeros(args.num_envs, device=device)
    last_carry_in_spoon = torch.zeros(args.num_envs, device=device)
    max_scoop_phase = torch.zeros(args.num_envs, device=device)
    min_tool_rel_z = torch.full((args.num_envs,), float("inf"), device=device)
    min_tool_rel_xy = torch.full((args.num_envs,), float("inf"), device=device)
    max_rim_depth = torch.full((args.num_envs,), -float("inf"), device=device)
    min_rim_depth = torch.full((args.num_envs,), float("inf"), device=device)

    # Optional: physics contact diagnostics (particles should speed up when the proxy intrudes into the bowl).
    physics_every = max(int(args.physics_stats_every), 1)
    speed_thresh = float(args.speed_threshold) if np.isfinite(args.speed_threshold) else 0.05
    max_particle_speed = torch.zeros(args.num_envs, device=device)
    sum_particle_speed_mean = torch.zeros(args.num_envs, device=device)
    speed_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    max_particle_speed_in_bowl = torch.zeros(args.num_envs, device=device)
    sum_particle_speed_in_bowl_mean = torch.zeros(args.num_envs, device=device)
    in_bowl_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    high_speed_hits_in_bowl = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    min_particle_world_z = torch.full((args.num_envs,), float("inf"), device=device)
    # PhysX scene statistics (works even when GPU particle pipelines don't write back points to USD).
    max_physx_particle_contact_count = torch.zeros(args.num_envs, device=device)
    sum_physx_particle_contact_count = torch.zeros(args.num_envs, device=device)
    physx_particle_contact_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    max_physx_particle_contact_count_in_bowl = torch.zeros(args.num_envs, device=device)
    sum_physx_particle_contact_count_in_bowl = torch.zeros(args.num_envs, device=device)
    physx_particle_contact_in_bowl_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    # Particle contact samples outside the bowl (baseline).
    max_physx_particle_contact_count_outside_bowl = torch.zeros(args.num_envs, device=device)
    sum_physx_particle_contact_count_outside_bowl = torch.zeros(args.num_envs, device=device)
    physx_particle_contact_outside_bowl_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    max_proxy_contact_force = torch.zeros(args.num_envs, device=device)
    max_bowl_contact_force = torch.zeros(args.num_envs, device=device)
    max_link6_bowl_contact_force = torch.zeros(args.num_envs, device=device)
    sum_proxy_contact_force = torch.zeros(args.num_envs, device=device)
    sum_bowl_contact_force = torch.zeros(args.num_envs, device=device)
    sum_link6_bowl_contact_force = torch.zeros(args.num_envs, device=device)
    contact_force_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    link6_bowl_contact_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    # Proxy-follow diagnostics (proxy root should coincide with the chosen follow target body).
    max_proxy_follow_err_pos = torch.zeros(args.num_envs, device=device)
    max_proxy_follow_err_rot = torch.zeros(args.num_envs, device=device)
    # Proxy contact decomposition: (all contacts) vs (bowl-only) vs (non-bowl).
    max_proxy_bowl_contact_force = torch.zeros(args.num_envs, device=device)
    max_proxy_other_contact_force = torch.zeros(args.num_envs, device=device)
    sum_proxy_bowl_contact_force = torch.zeros(args.num_envs, device=device)
    sum_proxy_other_contact_force = torch.zeros(args.num_envs, device=device)
    contact_pair_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    # Proxy↔particles contact (NOTE: ContactSensor may not report particle contacts; keep for future use).
    max_proxy_particles_contact_force = torch.zeros(args.num_envs, device=device)
    sum_proxy_particles_contact_force = torch.zeros(args.num_envs, device=device)
    proxy_particles_contact_samples = torch.zeros(args.num_envs, device=device, dtype=torch.long)
    # Proxy mesh insertion diagnostics (based on the proxy mesh bbox, not just a body point).
    min_proxy_mesh_rel_z = torch.full((args.num_envs,), float("inf"), device=device)
    min_proxy_mesh_rel_xy = torch.full((args.num_envs,), float("inf"), device=device)
    max_proxy_mesh_rim_depth = torch.full((args.num_envs,), -float("inf"), device=device)

    results: list[dict[str, float]] = []
    obs, _ = env.reset()
    if bool(args.physics_check):
        try:
            from isaaclab.sim.utils import is_current_stage_in_memory

            _eprint(f"[PHYS] stage_in_memory={int(bool(is_current_stage_in_memory()))}")
        except Exception:
            pass
    proxy_contact = None
    proxy_bowl_contact = None
    bowl_contact = None
    link6_bowl_contact = None
    proxy_asset = None
    proxy_follow_body_id = None
    proxy_follow_body_name = os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY", "Link6").strip() or "Link6"
    contact_dt = float(getattr(uenv, "step_dt", 0.0) or 0.0)
    if not (contact_dt > 0.0):
        # Fallback to env-step dt from physics dt * decimation.
        try:
            decimation = int(getattr(getattr(uenv, "cfg", None), "decimation", 1) or 1)
        except Exception:
            decimation = 1
        contact_dt = float(getattr(uenv, "physics_dt", 0.0) or 0.0) * float(max(decimation, 1))
    if not (contact_dt > 0.0):
        contact_dt = 1.0 / 30.0
    if bool(args.physics_check):
        try:
            from isaaclab.sensors import ContactSensor, ContactSensorCfg
            from isaaclab.sim.schemas import activate_contact_sensors

            # Enable PhysX contact reporter APIs on the bodies we care about.
            # (Without this, ContactSensor will initialize but report zeros.)
            activate_contact_sensors("/World/envs/env_0/SpoonParticleProxy", threshold=0.0)
            activate_contact_sensors("/World/envs/env_0/Bowl", threshold=0.0)
            try:
                activate_contact_sensors("/World/envs/env_0/Robot", threshold=0.0)
            except Exception:
                pass
            try:
                activate_contact_sensors("/World/envs/env_0/Robot/Link6", threshold=0.0)
            except Exception:
                pass
            # Some scenes represent the table as a pure collider Xform (no rigid bodies). Don't fail the whole
            # physics-check path if this prim has no rigid-body children.
            try:
                activate_contact_sensors("/World/envs/env_0/Table", threshold=0.0)
            except Exception:
                pass

            # Unfiltered proxy contact (may include particles, depending on the PhysX build).
            proxy_contact = ContactSensor(
                ContactSensorCfg(
                    prim_path="/World/envs/env_.*/SpoonParticleProxy",
                    filter_prim_paths_expr=[],
                    update_period=0.0,
                    debug_vis=False,
                    track_pose=True,
                )
            )
            # Bowl-only proxy contact (useful to disambiguate proxy↔bowl vs proxy↔(particles/robot/other)).
            proxy_bowl_contact = ContactSensor(
                ContactSensorCfg(
                    prim_path="/World/envs/env_.*/SpoonParticleProxy",
                    filter_prim_paths_expr=["/World/envs/env_.*/Bowl"],
                    update_period=0.0,
                    debug_vis=False,
                    track_pose=False,
                )
            )
            # Link6↔bowl contact (useful when bowl wall constraints are enforced by the articulated tool mesh).
            link6_bowl_contact = ContactSensor(
                ContactSensorCfg(
                    prim_path="/World/envs/env_.*/Robot/Link6",
                    filter_prim_paths_expr=["/World/envs/env_.*/Bowl"],
                    update_period=0.0,
                    debug_vis=False,
                    track_pose=False,
                )
            )
            bowl_contact = ContactSensor(
                ContactSensorCfg(
                    prim_path="/World/envs/env_.*/Bowl",
                    update_period=0.0,
                    debug_vis=False,
                )
            )
            # Sensors are normally initialized on the next Timeline PLAY event. Since we are creating them after the
            # gym env has already started playing, force initialization immediately.
            try:
                proxy_contact._initialize_callback(None)
                proxy_bowl_contact._initialize_callback(None)
                link6_bowl_contact._initialize_callback(None)
                bowl_contact._initialize_callback(None)
            except Exception:
                pass
            proxy_contact.reset()
            proxy_bowl_contact.reset()
            link6_bowl_contact.reset()
            bowl_contact.reset()
            _eprint("[PHYS] contact_sensors=4 (proxy,proxy_bowl,link6_bowl,bowl)")
        except Exception as e:
            proxy_contact = None
            proxy_bowl_contact = None
            link6_bowl_contact = None
            bowl_contact = None
            _eprint(f"[PHYS][WARN] contact sensor init failed: {e}")
        # Resolve proxy rigid object and follow-target body id for runtime sanity checks.
        try:
            proxy_asset = uenv.scene["spoon_particle_proxy"]
        except Exception:
            proxy_asset = None
        try:
            proxy_follow_body_id = robot.find_bodies(proxy_follow_body_name)[0][0]
        except Exception:
            proxy_follow_body_id = None

    # PhysX scene statistics (particle contacts are often the only reliable signal when GPU particle pipelines do not
    # write back points/velocities to USD).
    physx_stats_if = None
    physx_stats_stage_id = None
    physx_stats_scene_path_int = None
    physx_stats_scene = None
    if bool(args.physics_check):
        try:
            import omni.physx as omni_physx
            import omni.physx.bindings._physx as physx
            from pxr import PhysicsSchemaTools

            physx_stats_if = omni_physx.get_physx_statistics_interface()
            sim_if = omni_physx.get_physx_simulation_interface()
            physx_stats_stage_id = int(sim_if.get_attached_stage())
            scene_path = str(getattr(uenv.scene, "physics_scene_path", "/physicsScene") or "/physicsScene")
            physx_stats_scene_path_int = int(PhysicsSchemaTools.sdfPathToInt(scene_path))
            physx_stats_scene = physx.PhysicsSceneStats()
            _eprint(f"[PHYS] physx_scene_stats=1 stage_id={physx_stats_stage_id} scene='{scene_path}'")
        except Exception as e:
            physx_stats_if = None
            physx_stats_stage_id = None
            physx_stats_scene_path_int = None
            physx_stats_scene = None
            _eprint(f"[PHYS][WARN] physx scene stats unavailable: {e}")

    # Resolve the proxy mesh prim and its bbox corners in the proxy-root frame (for insertion-depth checks).
    proxy_mesh_corners_proxy = None
    proxy_mesh_path = None
    proxy_mesh_collision_approx = None
    proxy_mesh_has_collision_api = False
    proxy_mesh_is_sdf = False
    proxy_mesh_visibility = None
    proxy_mesh_purpose = None
    # Source spoon mesh visibility (should be hidden when mesh-copy proxy replaces it).
    src_mesh_path0 = None
    src_mesh_visibility = None
    src_mesh_purpose = None
    hide_source_visual_expected = os.getenv("RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL", "1").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if bool(args.physics_check):
        try:
            from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics

            import omni.usd

            stage = omni.usd.get_context().get_stage()
            proxy_root_path = "/World/envs/env_0/SpoonParticleProxy"
            proxy_root_prim = stage.GetPrimAtPath(proxy_root_path)
            if proxy_root_prim and proxy_root_prim.IsValid():
                mesh_prim = None
                for p in Usd.PrimRange(proxy_root_prim):
                    if p.GetTypeName() == "Mesh":
                        mesh_prim = p
                        break
                if mesh_prim is not None:
                    proxy_mesh_path = str(mesh_prim.GetPath())
                    try:
                        approx_attr = mesh_prim.GetAttribute("physxCollision:approximation")
                        if approx_attr and approx_attr.IsValid():
                            proxy_mesh_collision_approx = approx_attr.Get()
                            _eprint(f"[PHYS] proxy_mesh_collision_approx={proxy_mesh_collision_approx}")
                    except Exception:
                        pass
                    try:
                        names = []
                        for a in mesh_prim.GetAttributes():
                            try:
                                n = a.GetName()
                            except Exception:
                                continue
                            if isinstance(n, str) and n.startswith("physxCollision:"):
                                names.append(n)
                        names = sorted(set(names))
                        if names:
                            _eprint(f"[PHYS] proxy_mesh_physxCollision_attrs={names}")
                    except Exception:
                        pass
                    try:
                        if mesh_prim.HasAPI(UsdPhysics.CollisionAPI):
                            proxy_mesh_has_collision_api = True
                            _eprint("[PHYS] proxy_mesh_collision_api=1")
                    except Exception:
                        pass
                    # Debug: verify whether proxy↔bowl filtered-pairs relations were authored on the proxy mesh.
                    try:
                        api = UsdPhysics.FilteredPairsAPI(mesh_prim)
                        rel = api.GetFilteredPairsRel()
                        targets = rel.GetTargets() if rel else None
                        n = len(targets) if targets else 0
                        _eprint(f"[PHYS] proxy_mesh_filtered_pairs={n}")
                    except Exception:
                        pass
                    try:
                        proxy_mesh_is_sdf = bool(mesh_prim.HasAPI(PhysxSchema.PhysxSDFMeshCollisionAPI))
                        _eprint(f"[PHYS] proxy_mesh_sdf_api={int(proxy_mesh_is_sdf)}")
                    except Exception:
                        pass
                    try:
                        img = UsdGeom.Imageable(mesh_prim)
                        if img:
                            proxy_mesh_visibility = img.GetVisibilityAttr().Get()
                            proxy_mesh_purpose = img.GetPurposeAttr().Get()
                            _eprint(
                                f"[PHYS] proxy_mesh_vis={proxy_mesh_visibility} purpose={proxy_mesh_purpose}"
                            )
                    except Exception:
                        pass
                    mesh = UsdGeom.Mesh(mesh_prim)
                    extent = mesh.GetExtentAttr().Get()
                    if extent and len(extent) == 2:
                        bmin, bmax = extent
                        corners_mesh = [
                            Gf.Vec3d(float(bmin[0]), float(bmin[1]), float(bmin[2])),
                            Gf.Vec3d(float(bmin[0]), float(bmin[1]), float(bmax[2])),
                            Gf.Vec3d(float(bmin[0]), float(bmax[1]), float(bmin[2])),
                            Gf.Vec3d(float(bmin[0]), float(bmax[1]), float(bmax[2])),
                            Gf.Vec3d(float(bmax[0]), float(bmin[1]), float(bmin[2])),
                            Gf.Vec3d(float(bmax[0]), float(bmin[1]), float(bmax[2])),
                            Gf.Vec3d(float(bmax[0]), float(bmax[1]), float(bmin[2])),
                            Gf.Vec3d(float(bmax[0]), float(bmax[1]), float(bmax[2])),
                        ]
                        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
                        t_proxy_w0 = cache.GetLocalToWorldTransform(proxy_root_prim)
                        t_mesh_w0 = cache.GetLocalToWorldTransform(mesh_prim)
                        mesh_to_proxy = t_mesh_w0 * t_proxy_w0.GetInverse()
                        corners_proxy = [mesh_to_proxy.Transform(p) for p in corners_mesh]
                        proxy_mesh_corners_proxy = torch.as_tensor(
                            [[float(p[0]), float(p[1]), float(p[2])] for p in corners_proxy],
                            device=device,
                            dtype=torch.float32,
                        )
                        _eprint(f"[PHYS] proxy_mesh={proxy_mesh_path} extent_ok=1")

                # Verify source-spoon mesh visibility (mesh-copy mode should hide it when requested).
                try:
                    src_mesh_tmpl = os.getenv(
                        "RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM", "{ENV_REGEX_NS}/Robot/Link6/ee_tool/geometry/mesh"
                    ).strip()
                    if not src_mesh_tmpl:
                        src_mesh_tmpl = "{ENV_REGEX_NS}/Robot/Link6/ee_tool/geometry/mesh"
                    src_mesh_path0 = src_mesh_tmpl.replace("{ENV_REGEX_NS}", "/World/envs/env_0")
                    src_prim = stage.GetPrimAtPath(str(src_mesh_path0))
                    if src_prim and src_prim.IsValid():
                        img = UsdGeom.Imageable(src_prim)
                        if img:
                            src_mesh_visibility = img.GetVisibilityAttr().Get()
                            src_mesh_purpose = img.GetPurposeAttr().Get()
                            _eprint(
                                f"[PHYS] src_mesh_vis={src_mesh_visibility} purpose={src_mesh_purpose} path={src_mesh_path0}"
                            )
                except Exception:
                    pass
                # Debug: bowl-side filtered-pairs (root + common mesh path).
                try:
                    bowl_root = stage.GetPrimAtPath("/World/envs/env_0/Bowl")
                    if bowl_root and bowl_root.IsValid():
                        api = UsdPhysics.FilteredPairsAPI(bowl_root)
                        rel = api.GetFilteredPairsRel()
                        targets = rel.GetTargets() if rel else None
                        _eprint(f"[PHYS] bowl_root_filtered_pairs={len(targets) if targets else 0}")
                    bowl_mesh = stage.GetPrimAtPath("/World/envs/env_0/Bowl/geometry/mesh")
                    if bowl_mesh and bowl_mesh.IsValid():
                        api = UsdPhysics.FilteredPairsAPI(bowl_mesh)
                        rel = api.GetFilteredPairsRel()
                        targets = rel.GetTargets() if rel else None
                        _eprint(f"[PHYS] bowl_mesh_filtered_pairs={len(targets) if targets else 0}")
                        try:
                            names = []
                            for a in bowl_mesh.GetAttributes():
                                try:
                                    n = a.GetName()
                                except Exception:
                                    continue
                                if isinstance(n, str) and n.startswith("physxCollision:"):
                                    names.append(n)
                            names = sorted(set(names))
                            if names:
                                _eprint(f"[PHYS] bowl_mesh_physxCollision_attrs={names}")
                        except Exception:
                            pass
                except Exception:
                    pass
        except Exception:
            proxy_mesh_corners_proxy = None
            proxy_mesh_path = None

    # One-time particle prim introspection for physics verification.
    probe_points_path = None
    probe_points0 = None
    probe_points0_ctx = None
    probe_sim_points0 = None
    probe_sim_points0_ctx = None
    probe_isosurface_path = None
    probe_isosurface_extent0 = None
    probe_done = False
    probe_target_step = 60  # env steps after reset
    if bool(args.physics_check) and particle_count > 0:
        try:
            from pxr import Usd  # only available inside Isaac Sim

            cache = getattr(food_particles, "_ensure_cache", None)
            get_stage = getattr(food_particles, "_get_stage", None)
            if callable(cache) and callable(get_stage):
                p_cache = cache(uenv)
                stage = get_stage()
                ctx_stage = None
                try:
                    import omni.usd

                    ctx_stage = omni.usd.get_context().get_stage()
                except Exception:
                    ctx_stage = None
                points_path = None
                try:
                    points_path = p_cache.get("points_paths", {}).get(0, None)
                except Exception:
                    points_path = None
                if points_path:
                    prim = stage.GetPrimAtPath(str(points_path))
                    if prim and prim.IsValid():
                        def _get_particle_pos_attr(p):
                            """Return (pos_attr, sim_attr) for a particle prim (Points or PointInstancer)."""
                            try:
                                sim_attr = p.GetAttribute("physxParticle:simulationPoints")
                            except Exception:
                                sim_attr = None
                            pos_attr = None
                            for name in ("points", "positions"):
                                try:
                                    a = p.GetAttribute(name)
                                except Exception:
                                    a = None
                                try:
                                    if a is not None and a.IsValid():
                                        pos_attr = a
                                        break
                                except Exception:
                                    continue
                            return pos_attr, sim_attr

                        # In many GPU particle pipelines, particle positions are simulated but not authored back into
                        # USD `UsdGeom.Points/PointInstancer` attributes for performance. This makes the USD prim look
                        # completely static in the viewport. When `--physics-check` is enabled (observability mode),
                        # we prefer to *hide* the USD particle prim and rely on the PhysX Simulation Data Visualizer
                        # (which renders live simulated particles).
                        # Keep USD particles visible by default (so the env window shows *something* even if PhysX
                        # debug drawing is not supported in that viewport). Users can opt-in to hiding the static USD
                        # particles if they prefer the PhysX Simulation Data Visualizer output.
                        if (not bool(args.headless)) and os.getenv("RM65_FOOD_HIDE_USD_PARTICLES", "0").strip().lower() in (
                            "1",
                            "true",
                            "yes",
                            "on",
                        ):
                            try:
                                from pxr import UsdGeom

                                img = UsdGeom.Imageable(prim)
                                if img:
                                    img.MakeInvisible()
                                    _eprint(f"[PHYS] Hid USD particle prim for live viz: {points_path}")
                            except Exception:
                                pass
                        probe_points_path = str(points_path)
                        pts_attr, sim_pts_attr = _get_particle_pos_attr(prim)
                        n_ts = int(pts_attr.GetNumTimeSamples()) if pts_attr else 0
                        n_ts_sim = int(sim_pts_attr.GetNumTimeSamples()) if sim_pts_attr else 0
                        tps = float(stage.GetTimeCodesPerSecond() or 60.0)
                        _eprint(
                            f"[PHYS] Particle prim: {points_path} "
                            f"timeCodesPerSecond={tps:.1f} "
                            f"points.timeSamples={n_ts} "
                            f"simulationPoints.timeSamples={n_ts_sim}"
                        )
                        if ctx_stage is not None and ctx_stage != stage:
                            try:
                                prim_ctx = ctx_stage.GetPrimAtPath(str(points_path))
                                if prim_ctx and prim_ctx.IsValid():
                                    pts_attr_ctx, sim_pts_attr_ctx = _get_particle_pos_attr(prim_ctx)
                                    n_ts_ctx = int(pts_attr_ctx.GetNumTimeSamples()) if pts_attr_ctx else 0
                                    n_ts_sim_ctx = int(sim_pts_attr_ctx.GetNumTimeSamples()) if sim_pts_attr_ctx else 0
                                    _eprint(
                                        f"[PHYS] Particle prim (usd_ctx): {points_path} "
                                        f"points.timeSamples={n_ts_ctx} "
                                        f"simulationPoints.timeSamples={n_ts_sim_ctx}"
                                    )
                            except Exception:
                                pass
                        try:
                            _eprint(f"[PHYS] Particle prim type={prim.GetTypeName()}")
                            parent = prim.GetParent()
                            if parent and parent.IsValid():
                                kids = list(parent.GetChildren())
                                if kids:
                                    _eprint("[PHYS] Sibling prims under parent:")
                                    for k in kids[:50]:
                                        _eprint(f"[PHYS]  - {k.GetPath()} ({k.GetTypeName()})")
                                try:
                                    sys_prim = stage.GetPrimAtPath(str(parent.GetPath()) + "/FoodParticleSystem")
                                    if sys_prim and sys_prim.IsValid():
                                        try:
                                            _eprint(
                                                f"[PHYS] ParticleSystem prim: {sys_prim.GetPath()} ({sys_prim.GetTypeName()})"
                                            )
                                            for name in (
                                                "particleSystemEnabled",
                                                "nonParticleCollisionEnabled",
                                                "globalSelfCollisionEnabled",
                                                "enableCCD",
                                                "restOffset",
                                                "contactOffset",
                                                "particleContactOffset",
                                                "solidRestOffset",
                                                "fluidRestOffset",
                                                "solverPositionIterationCount",
                                                "maxNeighborhood",
                                            ):
                                                try:
                                                    a = sys_prim.GetAttribute(name)
                                                except Exception:
                                                    a = None
                                                if a is None:
                                                    continue
                                                try:
                                                    if not a.IsValid():
                                                        continue
                                                except Exception:
                                                    pass
                                                try:
                                                    v = a.Get()
                                                except Exception:
                                                    v = None
                                                if v is not None:
                                                    _eprint(f"[PHYS] psys.{name}={v}")
                                        except Exception:
                                            pass
                                        # Optional: enable PhysX particle isosurface for visualization and for a
                                        # secondary "did the sim update USD?" probe (the isosurface mesh may update
                                        # even when particle point attributes do not).
                                        if os.getenv("RM65_FOOD_ISOSURFACE", "0").strip().lower() in ("1", "true", "yes", "on"):
                                            try:
                                                from pxr import PhysxSchema

                                                PhysxSchema.PhysxParticleIsosurfaceAPI.Apply(sys_prim)
                                                probe_isosurface_path = str(sys_prim.GetPath()) + "/Isosurface"
                                                _eprint(f"[PHYS] Enabled isosurface: {probe_isosurface_path}")
                                                try:
                                                    from pxr import UsdGeom

                                                    iso_prim = stage.GetPrimAtPath(str(probe_isosurface_path))
                                                    if iso_prim and iso_prim.IsValid():
                                                        iso_mesh = UsdGeom.Mesh(iso_prim)
                                                        ext = iso_mesh.GetExtentAttr().Get()
                                                        if ext and len(ext) == 2:
                                                            probe_isosurface_extent0 = (
                                                                (float(ext[0][0]), float(ext[0][1]), float(ext[0][2])),
                                                                (float(ext[1][0]), float(ext[1][1]), float(ext[1][2])),
                                                            )
                                                except Exception:
                                                    probe_isosurface_extent0 = None
                                            except Exception as e:
                                                _eprint(f"[PHYS][WARN] Failed to enable isosurface: {type(e).__name__}: {e}")
                                        sys_kids = list(sys_prim.GetChildren())
                                        if sys_kids:
                                            _eprint("[PHYS] FoodParticleSystem children:")
                                            for k in sys_kids[:50]:
                                                _eprint(f"[PHYS]  - {k.GetPath()} ({k.GetTypeName()})")
                                except Exception:
                                    pass
                        except Exception:
                            pass
                        if pts_attr and n_ts > 0:
                            try:
                                samples = pts_attr.GetTimeSamples()
                                _eprint(f"[PHYS] points.timeSamples[:5]={samples[:5]}")
                                # Compare default vs latest sample to detect time-sampled particle updates.
                                latest = float(samples[-1])
                                pts0 = pts_attr.Get(Usd.TimeCode.Default())
                                pts1 = pts_attr.Get(Usd.TimeCode(latest))
                                if pts0 and pts1:
                                    _eprint(
                                        "[PHYS] points.default vs points.latestSample: "
                                        f"z0={float(pts0[0][2]):.3f} z1={float(pts1[0][2]):.3f} (first point)",
                                    )
                            except Exception:
                                pass
                        if sim_pts_attr and n_ts_sim > 0:
                            try:
                                sim_samples = sim_pts_attr.GetTimeSamples()
                                _eprint(f"[PHYS] simulationPoints.timeSamples[:5]={sim_samples[:5]}")
                                latest = float(sim_samples[-1])
                                pts0 = sim_pts_attr.Get(Usd.TimeCode.Default())
                                pts1 = sim_pts_attr.Get(Usd.TimeCode(latest))
                                if pts0 and pts1:
                                    _eprint(
                                        "[PHYS] simulationPoints.default vs simulationPoints.latestSample: "
                                        f"z0={float(pts0[0][2]):.3f} z1={float(pts1[0][2]):.3f} (first point)",
                                    )
                            except Exception:
                                pass
                        # Print a few relevant authored attributes for "mass/contact" sanity checks.
                        try:
                            keys = ("mass", "density", "rest", "contact", "collision", "self", "vel", "point", "pos")
                            for a in prim.GetAttributes():
                                name = str(a.GetName() or "")
                                if any(k in name.lower() for k in keys):
                                    try:
                                        val = a.Get()
                                        lname = name.lower()
                                        if lname in ("points", "velocities", "widths") and hasattr(val, "__len__"):
                                            n = len(val)
                                            first = val[0] if n > 0 else None
                                            _eprint(f"[PHYS] attr {name}: len={n} first={first}")
                                        elif hasattr(val, "__len__") and not isinstance(val, (str, bytes)) and len(val) > 64:
                                            _eprint(f"[PHYS] attr {name}: len={len(val)} (omitted)")
                                        else:
                                            _eprint(f"[PHYS] attr {name}={val}")
                                    except Exception:
                                        pass
                        except Exception:
                            pass
                        # Capture initial points for a quick "are particles moving?" probe.
                        try:
                            def _read_latest(attr):
                                if attr is None:
                                    return None
                                try:
                                    if hasattr(attr, "IsValid") and not attr.IsValid():
                                        return None
                                except Exception:
                                    pass
                                try:
                                    n_ts0 = int(attr.GetNumTimeSamples())
                                    if n_ts0 > 0:
                                        samples0 = attr.GetTimeSamples()
                                        if samples0:
                                            return attr.Get(Usd.TimeCode(float(samples0[-1])))
                                except Exception:
                                    pass
                                try:
                                    return attr.Get(Usd.TimeCode.Default())
                                except Exception:
                                    return None

                            pts0 = _read_latest(pts_attr)
                            if pts0:
                                probe_points0 = torch.as_tensor(
                                    [[float(p[0]), float(p[1]), float(p[2])] for p in pts0],
                                    device=device,
                                    dtype=torch.float32,
                                )
                            sim0 = _read_latest(sim_pts_attr)
                            if sim0:
                                probe_sim_points0 = torch.as_tensor(
                                    [[float(p[0]), float(p[1]), float(p[2])] for p in sim0],
                                    device=device,
                                    dtype=torch.float32,
                                )
                            if ctx_stage is not None and ctx_stage != stage:
                                try:
                                    prim_ctx = ctx_stage.GetPrimAtPath(str(points_path))
                                    if prim_ctx and prim_ctx.IsValid():
                                        pts_attr_ctx, sim_pts_attr_ctx = _get_particle_pos_attr(prim_ctx)
                                        pts0_ctx = _read_latest(pts_attr_ctx)
                                        if pts0_ctx:
                                            probe_points0_ctx = torch.as_tensor(
                                                [[float(p[0]), float(p[1]), float(p[2])] for p in pts0_ctx],
                                                device=device,
                                                dtype=torch.float32,
                                            )
                                        sim0_ctx = _read_latest(sim_pts_attr_ctx)
                                        if sim0_ctx:
                                            probe_sim_points0_ctx = torch.as_tensor(
                                                [[float(p[0]), float(p[1]), float(p[2])] for p in sim0_ctx],
                                                device=device,
                                                dtype=torch.float32,
                                            )
                                except Exception:
                                    pass
                        except Exception:
                            probe_points0 = None
                            probe_sim_points0 = None
        except Exception:
            pass

    def _quat_angle(q0: torch.Tensor, q1: torch.Tensor) -> torch.Tensor:
        # q in (w,x,y,z); return angle in radians in [0,pi].
        dot = torch.sum(q0 * q1, dim=-1).abs().clamp(-1.0, 1.0)
        return 2.0 * torch.acos(dot)

    while len(results) < args.num_episodes:
        # ---- pre-step sampling (state at time t) ----
        metrics = getattr(cmd_term, "metrics", None)
        if isinstance(metrics, dict):
            if "scoop_path_dist" in metrics:
                sum_path_dist += torch.as_tensor(metrics["scoop_path_dist"], device=device, dtype=torch.float32)
            if "scoop_progress" in metrics:
                sum_progress += torch.as_tensor(metrics["scoop_progress"], device=device, dtype=torch.float32)
            if "scoop_phase" in metrics:
                phase = torch.as_tensor(metrics["scoop_phase"], device=device, dtype=torch.float32)
                max_scoop_phase = torch.maximum(max_scoop_phase, phase)

        if particle_count > 0:
            in_spoon, _outside = food_particles._compute_particle_counts(
                env=uenv,
                bowl_name=bowl_name,
                tool_body_name=tool_body_name,
                spoon_box=spoon_box,
                bowl_radius=bowl_radius,
                reward_every=reward_every,
            )
            max_in_spoon = torch.maximum(max_in_spoon, in_spoon)
            last_in_spoon = in_spoon
            # Carry proxy: only count particles when the tool is above rim+clearance.
            try:
                bowl_pos_w, _bowl_quat_w = _root_pose_w(bowl)
                tool_pos_w = robot.data.body_pos_w[:, tool_body_id]
                rim_z = bowl_pos_w[:, 2] + rim_height_m
                tool_above_rim = tool_pos_w[:, 2] > (rim_z + float(carry_rim_clearance_m))
                carry_in_spoon = torch.where(tool_above_rim, in_spoon, torch.zeros_like(in_spoon))
                max_carry_in_spoon = torch.maximum(max_carry_in_spoon, carry_in_spoon)
                last_carry_in_spoon = carry_in_spoon
            except Exception:
                pass

        # ---- depth diagnostics (state at time t) ----
        tool_in_bowl = None
        try:
            bowl_pos_w, bowl_quat_w = _root_pose_w(bowl)
            tool_pos_w = robot.data.body_pos_w[:, tool_body_id]
            rel_pos = quat_apply(quat_inv(bowl_quat_w), tool_pos_w - bowl_pos_w)
            min_tool_rel_z = torch.minimum(min_tool_rel_z, rel_pos[:, 2])
            rel_xy = torch.linalg.norm(rel_pos[:, :2].to(dtype=torch.float32), dim=-1)
            min_tool_rel_xy = torch.minimum(min_tool_rel_xy, rel_xy)
            rim_z = bowl_pos_w[:, 2] + rim_height_m
            rim_depth = rim_z - tool_pos_w[:, 2]
            max_rim_depth = torch.maximum(max_rim_depth, rim_depth)
            min_rim_depth = torch.minimum(min_rim_depth, rim_depth)
            tool_in_bowl = rim_depth > 0.0
            # Proxy mesh bbox depth in bowl frame (uses proxy root pose + static proxy-mesh corners).
            if proxy_mesh_corners_proxy is not None and proxy_asset is not None:
                try:
                    p_pos = getattr(proxy_asset.data, "root_pos_w", None)
                    p_quat = getattr(proxy_asset.data, "root_quat_w", None)
                    if torch.is_tensor(p_pos) and torch.is_tensor(p_quat):
                        corners_w = quat_apply(
                            p_quat.to(dtype=torch.float32).unsqueeze(1),
                            proxy_mesh_corners_proxy.to(dtype=torch.float32).unsqueeze(0),
                        ) + p_pos.to(dtype=torch.float32).unsqueeze(1)
                        rel_corners = quat_apply(
                            quat_inv(bowl_quat_w.to(dtype=torch.float32)).unsqueeze(1),
                            corners_w - bowl_pos_w.to(dtype=torch.float32).unsqueeze(1),
                        )
                        mesh_min_z = rel_corners[:, :, 2].min(dim=1).values
                        min_proxy_mesh_rel_z = torch.minimum(min_proxy_mesh_rel_z, mesh_min_z)
                        mesh_min_xy = torch.linalg.norm(rel_corners[:, :, :2], dim=-1).min(dim=1).values
                        min_proxy_mesh_rel_xy = torch.minimum(min_proxy_mesh_rel_xy, mesh_min_xy)
                        mesh_rim_depth = float(rim_height_m) - mesh_min_z
                        max_proxy_mesh_rim_depth = torch.maximum(max_proxy_mesh_rim_depth, mesh_rim_depth)
                except Exception:
                    pass
        except Exception:
            pass

        # ---- physics diagnostics (sampled) ----
        if bool(args.physics_check):
            try:
                if int(step_count[0].item()) % physics_every == 0:
                    if particle_count > 0:
                        speed_stats = food_particles.food_particle_speed_stats(uenv, stats_every=1)
                        z_stats_w = food_particles.food_particle_world_z_stats(uenv, stats_every=1)
                        max_particle_speed = torch.maximum(max_particle_speed, speed_stats[:, 2])
                        sum_particle_speed_mean += speed_stats[:, 1]
                        speed_samples += 1
                        min_particle_world_z = torch.minimum(min_particle_world_z, z_stats_w[:, 0])
                    # PhysX statistics: particle-contact stream usage (robust even if particle points are not written to USD).
                    if (
                        physx_stats_if is not None
                        and physx_stats_scene is not None
                        and physx_stats_stage_id is not None
                        and physx_stats_scene_path_int is not None
                    ):
                        try:
                            ok = bool(
                                physx_stats_if.get_physx_scene_statistics(
                                    int(physx_stats_stage_id),
                                    int(physx_stats_scene_path_int),
                                    physx_stats_scene,
                                )
                            )
                            if ok:
                                c = float(getattr(physx_stats_scene, "gpu_mem_particle_contacts", 0))
                                c_t = torch.full((args.num_envs,), c, device=device, dtype=torch.float32)
                                max_physx_particle_contact_count = torch.maximum(max_physx_particle_contact_count, c_t)
                                sum_physx_particle_contact_count += c_t
                                physx_particle_contact_samples += 1
                                if tool_in_bowl is not None:
                                    in_bowl_i = tool_in_bowl.to(dtype=torch.bool)
                                    max_physx_particle_contact_count_in_bowl = torch.maximum(
                                        max_physx_particle_contact_count_in_bowl,
                                        torch.where(in_bowl_i, c_t, torch.zeros_like(c_t)),
                                    )
                                    sum_physx_particle_contact_count_in_bowl += torch.where(in_bowl_i, c_t, torch.zeros_like(c_t))
                                    physx_particle_contact_in_bowl_samples += in_bowl_i.to(dtype=torch.long)
                                    out_bowl_i = torch.logical_not(in_bowl_i)
                                    max_physx_particle_contact_count_outside_bowl = torch.maximum(
                                        max_physx_particle_contact_count_outside_bowl,
                                        torch.where(out_bowl_i, c_t, torch.zeros_like(c_t)),
                                    )
                                    sum_physx_particle_contact_count_outside_bowl += torch.where(out_bowl_i, c_t, torch.zeros_like(c_t))
                                    physx_particle_contact_outside_bowl_samples += out_bowl_i.to(dtype=torch.long)
                        except Exception:
                            pass
                    if (
                        proxy_contact is not None
                        and proxy_bowl_contact is not None
                        and link6_bowl_contact is not None
                        and bowl_contact is not None
                    ):
                        try:
                            proxy_contact.update(contact_dt, force_recompute=True)
                            proxy_bowl_contact.update(contact_dt, force_recompute=True)
                            link6_bowl_contact.update(contact_dt, force_recompute=True)
                            bowl_contact.update(contact_dt, force_recompute=True)
                            pf = proxy_contact.data.net_forces_w
                            pf_bowl = proxy_bowl_contact.data.net_forces_w
                            lf_bowl = link6_bowl_contact.data.net_forces_w
                            bf = bowl_contact.data.net_forces_w
                            # ContactSensor currently reports rigid-body contacts; particle↔rigid contacts are not
                            # exposed here in most PhysX pipelines. Keep placeholder for future extensions.
                            pf_particles = None
                            # Proxy follow sanity: proxy root should track the chosen follow body (e.g., Link6).
                            if proxy_follow_body_id is not None:
                                try:
                                    # Prefer the RigidObject state for proxy pose (ContactSensor pose tracking can be
                                    # body-dependent and may not reflect the proxy *root*).
                                    p_pos = None
                                    p_quat = None
                                    if proxy_asset is not None:
                                        p_pos = getattr(getattr(proxy_asset, "data", None), "root_pos_w", None)
                                        p_quat = getattr(getattr(proxy_asset, "data", None), "root_quat_w", None)
                                    # Fallback to the ContactSensor pose if the asset state is unavailable.
                                    if p_pos is None or p_quat is None:
                                        p_pos = getattr(proxy_contact.data, "pos_w", None)
                                        p_quat = getattr(proxy_contact.data, "quat_w", None)
                                        if torch.is_tensor(p_pos) and p_pos.numel() > 0:
                                            p_pos = p_pos[:, 0, :]
                                        else:
                                            p_pos = None
                                        if torch.is_tensor(p_quat) and p_quat.numel() > 0:
                                            p_quat = p_quat[:, 0, :]
                                        else:
                                            p_quat = None

                                    # Prefer PhysX articulation view for tight timing (robot.data can lag by 1+ steps).
                                    t_pos = None
                                    t_quat = None
                                    try:
                                        poses = robot.root_physx_view.get_link_transforms()
                                        t_pos = poses[:, proxy_follow_body_id, 0:3]
                                        quat_xyzw = poses[:, proxy_follow_body_id, 3:7]
                                        # Convert (x,y,z,w) -> (w,x,y,z)
                                        t_quat = torch.stack(
                                            (quat_xyzw[:, 3], quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2]), dim=-1
                                        )
                                    except Exception:
                                        t_pos = robot.data.body_pos_w[:, proxy_follow_body_id]
                                        t_quat = robot.data.body_quat_w[:, proxy_follow_body_id]
                                    if torch.is_tensor(p_pos) and torch.is_tensor(t_pos):
                                        err_pos = torch.linalg.norm((p_pos - t_pos).to(dtype=torch.float32), dim=-1)
                                        max_proxy_follow_err_pos = torch.maximum(max_proxy_follow_err_pos, err_pos)
                                    if torch.is_tensor(p_quat) and torch.is_tensor(t_quat):
                                        err_rot = _quat_angle(p_quat.to(dtype=torch.float32), t_quat.to(dtype=torch.float32))
                                        max_proxy_follow_err_rot = torch.maximum(max_proxy_follow_err_rot, err_rot)
                                except Exception:
                                    pass
                            proxy_vec = None
                            if pf is not None and torch.is_tensor(pf):
                                proxy_vec = pf.sum(dim=1)
                                proxy_norm = torch.linalg.norm(proxy_vec, dim=-1)
                                max_proxy_contact_force = torch.maximum(max_proxy_contact_force, proxy_norm)
                                sum_proxy_contact_force += proxy_norm
                            bowl_only_vec = None
                            if pf_bowl is not None and torch.is_tensor(pf_bowl):
                                bowl_only_vec = pf_bowl.sum(dim=1)
                                bowl_only_norm = torch.linalg.norm(bowl_only_vec, dim=-1)
                                max_proxy_bowl_contact_force = torch.maximum(max_proxy_bowl_contact_force, bowl_only_norm)
                                sum_proxy_bowl_contact_force += bowl_only_norm
                            if pf_particles is not None and torch.is_tensor(pf_particles):
                                particles_vec = pf_particles.sum(dim=1)
                                particles_norm = torch.linalg.norm(particles_vec, dim=-1)
                                max_proxy_particles_contact_force = torch.maximum(
                                    max_proxy_particles_contact_force, particles_norm
                                )
                                sum_proxy_particles_contact_force += particles_norm
                                proxy_particles_contact_samples += 1
                            if proxy_vec is not None and bowl_only_vec is not None:
                                other_vec = proxy_vec - bowl_only_vec
                                other_norm = torch.linalg.norm(other_vec, dim=-1)
                                max_proxy_other_contact_force = torch.maximum(max_proxy_other_contact_force, other_norm)
                                sum_proxy_other_contact_force += other_norm
                                contact_pair_samples += 1
                            if bf is not None and torch.is_tensor(bf):
                                bowl_vec = bf.sum(dim=1)
                                bowl_norm = torch.linalg.norm(bowl_vec, dim=-1)
                                max_bowl_contact_force = torch.maximum(max_bowl_contact_force, bowl_norm)
                                sum_bowl_contact_force += bowl_norm
                            if lf_bowl is not None and torch.is_tensor(lf_bowl):
                                link6_vec = lf_bowl.sum(dim=1)
                                link6_norm = torch.linalg.norm(link6_vec, dim=-1)
                                max_link6_bowl_contact_force = torch.maximum(max_link6_bowl_contact_force, link6_norm)
                                sum_link6_bowl_contact_force += link6_norm
                                link6_bowl_contact_samples += 1
                            contact_force_samples += 1
                        except Exception:
                            pass
                    if particle_count > 0 and tool_in_bowl is not None:
                        tool_in_bowl_i = tool_in_bowl.to(dtype=torch.bool)
                        max_particle_speed_in_bowl = torch.maximum(
                            max_particle_speed_in_bowl,
                            torch.where(tool_in_bowl_i, speed_stats[:, 2], torch.zeros_like(speed_stats[:, 2])),
                        )
                        sum_particle_speed_in_bowl_mean += torch.where(tool_in_bowl_i, speed_stats[:, 1], torch.zeros_like(speed_stats[:, 1]))
                        in_bowl_samples += tool_in_bowl_i.to(dtype=torch.long)
                        high_speed_hits_in_bowl += (tool_in_bowl_i & (speed_stats[:, 2] > speed_thresh)).to(dtype=torch.long)
            except Exception:
                pass
            # One-shot probe: check if USD points are updating (max displacement since reset).
            if not probe_done and probe_points_path and (probe_points0 is not None or probe_sim_points0 is not None):
                try:
                    if int(step_count[0].item()) >= int(probe_target_step):
                        from pxr import Usd

                        stage = getattr(food_particles, "_get_stage", lambda: None)()
                        ctx_stage = None
                        try:
                            import omni.usd

                            ctx_stage = omni.usd.get_context().get_stage()
                        except Exception:
                            ctx_stage = None
                        prim = stage.GetPrimAtPath(str(probe_points_path)) if stage is not None else None
                        if prim and prim.IsValid():
                            def _get_particle_pos_attr(p):
                                try:
                                    sim_attr = p.GetAttribute("physxParticle:simulationPoints")
                                except Exception:
                                    sim_attr = None
                                pos_attr = None
                                for name in ("points", "positions"):
                                    try:
                                        a = p.GetAttribute(name)
                                    except Exception:
                                        a = None
                                    try:
                                        if a is not None and a.IsValid():
                                            pos_attr = a
                                            break
                                    except Exception:
                                        continue
                                return pos_attr, sim_attr

                            def _read_latest(attr):
                                if attr is None:
                                    return None
                                try:
                                    if hasattr(attr, "IsValid") and not attr.IsValid():
                                        return None
                                except Exception:
                                    pass
                                try:
                                    n_ts = int(attr.GetNumTimeSamples())
                                    if n_ts > 0:
                                        samples = attr.GetTimeSamples()
                                        if samples:
                                            return attr.Get(Usd.TimeCode(float(samples[-1])))
                                except Exception:
                                    pass
                                try:
                                    return attr.Get(Usd.TimeCode.Default())
                                except Exception:
                                    return None

                            eps = 1.0e-12
                            moved = False
                            had_any = False

                            pts_attr, sim_pts_attr = _get_particle_pos_attr(prim)
                            pts1 = _read_latest(pts_attr)
                            sim1 = _read_latest(sim_pts_attr)

                            # points/positions
                            if pts1 and probe_points0 is not None:
                                pts1_t = torch.as_tensor(
                                    [[float(p[0]), float(p[1]), float(p[2])] for p in pts1],
                                    device=device,
                                    dtype=torch.float32,
                                )
                                if pts1_t.shape == probe_points0.shape:
                                    disp = torch.linalg.norm(pts1_t - probe_points0, dim=1)
                                    disp_max = float(disp.max().item())
                                    disp_mean = float(disp.mean().item())
                                    had_any = True
                                    moved = moved or (disp_max > eps or disp_mean > eps)
                                    _eprint(
                                        f"[PHYS] points Δ since reset (t={int(step_count[0].item())}): "
                                        f"max={disp_max:.6f}m mean={disp_mean:.6f}m",
                                    )

                            # simulationPoints (if present)
                            if sim1:
                                sim1_t = torch.as_tensor(
                                    [[float(p[0]), float(p[1]), float(p[2])] for p in sim1],
                                    device=device,
                                    dtype=torch.float32,
                                )
                                ref0 = None
                                if probe_sim_points0 is not None and sim1_t.shape == probe_sim_points0.shape:
                                    ref0 = probe_sim_points0
                                elif probe_points0 is not None and sim1_t.shape == probe_points0.shape:
                                    ref0 = probe_points0
                                if ref0 is not None:
                                    disp = torch.linalg.norm(sim1_t - ref0, dim=1)
                                    disp_max = float(disp.max().item())
                                    disp_mean = float(disp.mean().item())
                                    had_any = True
                                    moved = moved or (disp_max > eps or disp_mean > eps)
                                    _eprint(
                                        f"[PHYS] simulationPoints Δ since reset (t={int(step_count[0].item())}): "
                                        f"max={disp_max:.6f}m mean={disp_mean:.6f}m",
                                    )

                            # Also try the USD context stage as a fallback (sometimes differs).
                            if ctx_stage is not None and ctx_stage != stage:
                                try:
                                    prim_ctx = ctx_stage.GetPrimAtPath(str(probe_points_path))
                                    if prim_ctx and prim_ctx.IsValid():
                                        pts_attr_ctx, sim_pts_attr_ctx = _get_particle_pos_attr(prim_ctx)
                                        pts1_ctx = _read_latest(pts_attr_ctx)
                                        sim1_ctx = _read_latest(sim_pts_attr_ctx)

                                        if pts1_ctx and probe_points0_ctx is not None:
                                            pts1_ctx_t = torch.as_tensor(
                                                [[float(p[0]), float(p[1]), float(p[2])] for p in pts1_ctx],
                                                device=device,
                                                dtype=torch.float32,
                                            )
                                            if pts1_ctx_t.shape == probe_points0_ctx.shape:
                                                disp_ctx = torch.linalg.norm(pts1_ctx_t - probe_points0_ctx, dim=1)
                                                _eprint(
                                                    f"[PHYS] points Δ since reset (usd_ctx, t={int(step_count[0].item())}): "
                                                    f"max={float(disp_ctx.max().item()):.6f}m "
                                                    f"mean={float(disp_ctx.mean().item()):.6f}m",
                                                )
                                        if sim1_ctx:
                                            sim1_ctx_t = torch.as_tensor(
                                                [[float(p[0]), float(p[1]), float(p[2])] for p in sim1_ctx],
                                                device=device,
                                                dtype=torch.float32,
                                            )
                                            ref0_ctx = None
                                            if (
                                                probe_sim_points0_ctx is not None
                                                and sim1_ctx_t.shape == probe_sim_points0_ctx.shape
                                            ):
                                                ref0_ctx = probe_sim_points0_ctx
                                            elif probe_points0_ctx is not None and sim1_ctx_t.shape == probe_points0_ctx.shape:
                                                ref0_ctx = probe_points0_ctx
                                            if ref0_ctx is not None:
                                                disp_ctx = torch.linalg.norm(sim1_ctx_t - ref0_ctx, dim=1)
                                                _eprint(
                                                    f"[PHYS] simulationPoints Δ since reset (usd_ctx, t={int(step_count[0].item())}): "
                                                    f"max={float(disp_ctx.max().item()):.6f}m "
                                                    f"mean={float(disp_ctx.mean().item()):.6f}m",
                                                )
                                except Exception:
                                    pass

                            if had_any and not moved:
                                _eprint(
                                    "[PHYS][WARN] Particle positions are not changing in USD attributes "
                                    "(points/positions/simulationPoints). This is common in GPU particle pipelines, so "
                                    "USD-based speed/position probes (and the viewport Points prim) can look completely "
                                    "static even while particles are simulated. For verification, rely on PhysX particle "
                                    "debug visualization (enabled by `--physics-check`), and task-level scoop metrics "
                                    "(`yield_*` / `carry_*`). Rigid contact forces (`proxy_F_max` / `bowl_F_max`) validate "
                                    "proxy↔bowl contact. Note: ContactSensor does not report particle contacts in most "
                                    "pipelines.",
                                )

                            # Secondary probe: isosurface extents (if enabled).
                            if probe_isosurface_path:
                                try:
                                    from pxr import UsdGeom

                                    iso_prim = stage.GetPrimAtPath(str(probe_isosurface_path))
                                    if iso_prim and iso_prim.IsValid():
                                        iso_mesh = UsdGeom.Mesh(iso_prim)
                                        ext = iso_mesh.GetExtentAttr().Get()
                                        if not (ext and len(ext) == 2):
                                            _eprint(f"[PHYS][WARN] isosurface extent unavailable: {probe_isosurface_path}")
                                        else:
                                            ext1 = (
                                                (float(ext[0][0]), float(ext[0][1]), float(ext[0][2])),
                                                (float(ext[1][0]), float(ext[1][1]), float(ext[1][2])),
                                            )
                                            if probe_isosurface_extent0:
                                                ext0 = probe_isosurface_extent0
                                                dmax = 0.0
                                                for i in range(2):
                                                    for j in range(3):
                                                        dmax = max(dmax, abs(ext1[i][j] - ext0[i][j]))
                                                _eprint(
                                                    f"[PHYS] isosurface extent Δ since reset (t={int(step_count[0].item())}): "
                                                    f"max={float(dmax):.6f}m",
                                                )
                                            else:
                                                _eprint(
                                                    f"[PHYS] isosurface extent (t={int(step_count[0].item())}): "
                                                    f"min=({ext1[0][0]:+.3f},{ext1[0][1]:+.3f},{ext1[0][2]:+.3f}) "
                                                    f"max=({ext1[1][0]:+.3f},{ext1[1][1]:+.3f},{ext1[1][2]:+.3f})",
                                                )
                                except Exception:
                                    pass
                        probe_done = True
                except Exception:
                    probe_done = True

        step_count += 1

        # ---- step (zero residual actions) ----
        with torch.no_grad():
            obs, _rewards, dones, _infos = env.step(zero_actions)
        if max_steps_cap > 0:
            try:
                # Allow quick debug runs without waiting for time_out termination.
                dones = torch.logical_or(dones, step_count >= max_steps_cap)
            except Exception:
                pass

        if torch.any(dones):
            done_ids = torch.nonzero(dones).flatten().tolist()
            for env_id in done_ids:
                steps = max(int(step_count[env_id].item()), 1)
                max_in = float(max_in_spoon[env_id].item())
                last_in = float(last_in_spoon[env_id].item())

                result = {
                    "path_dist_mean": float(sum_path_dist[env_id].item()) / steps,
                    "progress_mean": float(sum_progress[env_id].item()) / steps,
                    "scoop_phase_max": float(max_scoop_phase[env_id].item()),
                    "scoop_yield_max": max_in / denom,
                    "scoop_yield_end": last_in / denom,
                    "retention_rate": (last_in / max_in) if max_in > 1.0e-6 else 0.0,
                    "carry_yield_max": float(max_carry_in_spoon[env_id].item()) / denom,
                    "carry_yield_end": float(last_carry_in_spoon[env_id].item()) / denom,
                    "episode_steps": float(steps),
                    "tool_rel_z_min": float(min_tool_rel_z[env_id].item()),
                    "tool_rel_xy_min": float(min_tool_rel_xy[env_id].item()),
                    "rim_depth_max": float(max_rim_depth[env_id].item()),
                    "rim_depth_min": float(min_rim_depth[env_id].item()),
                }
                if torch.isfinite(min_proxy_mesh_rel_z[env_id]):
                    result["proxy_mesh_rel_z_min"] = float(min_proxy_mesh_rel_z[env_id].item())
                    result["proxy_mesh_rel_xy_min"] = float(min_proxy_mesh_rel_xy[env_id].item())
                    result["proxy_mesh_rim_depth_max"] = float(max_proxy_mesh_rim_depth[env_id].item())
                if bool(args.physics_check):
                    cs = int(contact_force_samples[env_id].item())
                    result.update(
                        {
                            "proxy_contact_force_max": float(max_proxy_contact_force[env_id].item()),
                            "proxy_contact_force_mean": float(sum_proxy_contact_force[env_id].item()) / max(cs, 1),
                            "bowl_contact_force_max": float(max_bowl_contact_force[env_id].item()),
                            "bowl_contact_force_mean": float(sum_bowl_contact_force[env_id].item()) / max(cs, 1),
                            "link6_bowl_contact_force_max": float(max_link6_bowl_contact_force[env_id].item()),
                            "link6_bowl_contact_force_mean": float(sum_link6_bowl_contact_force[env_id].item())
                            / max(int(link6_bowl_contact_samples[env_id].item()), 1),
                            "link6_bowl_contact_samples": float(int(link6_bowl_contact_samples[env_id].item())),
                            "contact_force_samples": float(cs),
                            "proxy_follow_err_pos_max": float(max_proxy_follow_err_pos[env_id].item()),
                            "proxy_follow_err_rot_max": float(max_proxy_follow_err_rot[env_id].item()),
                        }
                    )
                    cps = int(contact_pair_samples[env_id].item())
                    result.update(
                        {
                            "proxy_bowl_contact_force_max": float(max_proxy_bowl_contact_force[env_id].item()),
                            "proxy_bowl_contact_force_mean": float(sum_proxy_bowl_contact_force[env_id].item())
                            / max(cps, 1),
                            "proxy_other_contact_force_max": float(max_proxy_other_contact_force[env_id].item()),
                            "proxy_other_contact_force_mean": float(sum_proxy_other_contact_force[env_id].item())
                            / max(cps, 1),
                            "contact_pair_samples": float(cps),
                        }
                    )
                    pps = int(proxy_particles_contact_samples[env_id].item())
                    result.update(
                        {
                            "proxy_particles_contact_force_max": float(max_proxy_particles_contact_force[env_id].item()),
                            "proxy_particles_contact_force_mean": float(sum_proxy_particles_contact_force[env_id].item())
                            / max(pps, 1),
                            "proxy_particles_contact_samples": float(pps),
                        }
                    )
                    pcs = int(physx_particle_contact_samples[env_id].item())
                    pcs_bowl = int(physx_particle_contact_in_bowl_samples[env_id].item())
                    pcs_out = int(physx_particle_contact_outside_bowl_samples[env_id].item())
                    result.update(
                        {
                            "physx_particle_contact_count_max": float(max_physx_particle_contact_count[env_id].item()),
                            "physx_particle_contact_count_mean": float(sum_physx_particle_contact_count[env_id].item())
                            / max(pcs, 1),
                            "physx_particle_contact_count_in_bowl_max": float(
                                max_physx_particle_contact_count_in_bowl[env_id].item()
                            ),
                            "physx_particle_contact_count_in_bowl_mean": float(
                                sum_physx_particle_contact_count_in_bowl[env_id].item()
                            )
                            / max(pcs_bowl, 1),
                            "physx_particle_contact_count_outside_bowl_max": float(
                                max_physx_particle_contact_count_outside_bowl[env_id].item()
                            ),
                            "physx_particle_contact_count_outside_bowl_mean": float(
                                sum_physx_particle_contact_count_outside_bowl[env_id].item()
                            )
                            / max(pcs_out, 1),
                            "physx_particle_contact_samples": float(pcs),
                            "physx_particle_contact_samples_in_bowl": float(pcs_bowl),
                            "physx_particle_contact_samples_outside_bowl": float(pcs_out),
                        }
                    )
                    if particle_count > 0:
                        ss = int(speed_samples[env_id].item())
                        ss_bowl = int(in_bowl_samples[env_id].item())
                        result.update(
                            {
                                "particle_speed_max": float(max_particle_speed[env_id].item()),
                                "particle_speed_mean": float(sum_particle_speed_mean[env_id].item()) / max(ss, 1),
                                "particle_speed_in_bowl_max": float(max_particle_speed_in_bowl[env_id].item()),
                                "particle_speed_in_bowl_mean": float(sum_particle_speed_in_bowl_mean[env_id].item())
                                / max(ss_bowl, 1),
                                "particle_high_speed_in_bowl_frac": float(high_speed_hits_in_bowl[env_id].item())
                                / max(ss_bowl, 1),
                                "particle_world_z_min": float(min_particle_world_z[env_id].item()),
                                "physics_samples": float(ss),
                                "physics_samples_in_bowl": float(ss_bowl),
                            }
                        )
                # PASS/FAIL verdict (does not rely on USD particle points updates).
                if bool(args.physics_check):
                    fail_reasons: list[str] = []
                    vis_fail_reasons: list[str] = []
                    follow_fail_reasons: list[str] = []
                    scoop_fail_reasons: list[str] = []
                    if proxy_mesh_path is None:
                        fail_reasons.append("proxy_mesh_missing")
                    if not proxy_mesh_has_collision_api:
                        fail_reasons.append("proxy_mesh_collision_api_missing")
                    if not bool(proxy_mesh_is_sdf):
                        fail_reasons.append("proxy_mesh_not_sdf")
                    if hide_source_visual_expected and str(src_mesh_visibility) != "invisible":
                        fail_reasons.append("source_mesh_not_hidden")
                        vis_fail_reasons.append("source_mesh_not_hidden")
                    if proxy_mesh_visibility is not None and str(proxy_mesh_visibility) == "invisible":
                        fail_reasons.append("proxy_mesh_not_visible")
                        vis_fail_reasons.append("proxy_mesh_not_visible")
                    if proxy_mesh_purpose is not None and str(proxy_mesh_purpose) not in ("default", "render"):
                        fail_reasons.append("proxy_mesh_purpose_not_renderable")
                        vis_fail_reasons.append("proxy_mesh_purpose_not_renderable")
                    if float(result.get("proxy_mesh_rim_depth_max", float("nan"))) < float(pass_min_rim_depth_m):
                        fail_reasons.append("proxy_not_inserted_deep_enough")
                    # Bowl wall contact may be enforced by either:
                    #   - kinematic proxy↔bowl contact (when enabled), or
                    #   - articulated tool mesh (Link6)↔bowl contact (recommended) when proxy↔bowl collisions are filtered.
                    if bool(require_bowl_contact):
                        proxy_bowl_filtered = os.getenv("RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS", "1").strip().lower() in (
                            "1",
                            "true",
                            "yes",
                            "on",
                        )
                        if bool(proxy_bowl_filtered):
                            if float(result.get("link6_bowl_contact_force_max", float("nan"))) < float(pass_min_proxy_bowl_force_n):
                                fail_reasons.append("link6_bowl_contact_too_low")
                        else:
                            if float(result.get("proxy_bowl_contact_force_max", float("nan"))) < float(pass_min_proxy_bowl_force_n):
                                fail_reasons.append("proxy_bowl_contact_too_low")
                    if particle_count > 0 and float(result.get("physx_particle_contact_count_in_bowl_max", float("nan"))) < float(
                        pass_min_particle_contacts
                    ):
                        fail_reasons.append("particle_contacts_in_bowl_too_low")
                    if bool(require_scoop):
                        if float(result.get("scoop_phase_max", 0.0)) < float(pass_min_scoop_phase):
                            fail_reasons.append("scoop_phase_too_low")
                            scoop_fail_reasons.append("scoop_phase_too_low")
                        if float(result.get("scoop_yield_max", 0.0)) < float(pass_min_scoop_yield):
                            fail_reasons.append("scoop_yield_too_low")
                            scoop_fail_reasons.append("scoop_yield_too_low")
                        if float(result.get("carry_yield_max", 0.0)) < float(pass_min_carry_yield):
                            fail_reasons.append("carry_yield_too_low")
                            scoop_fail_reasons.append("carry_yield_too_low")
                    # Proxy follow check: ensure the kinematic proxy root tracks the target body closely.
                    pos_err = float(result.get("proxy_follow_err_pos_max", float("nan")))
                    rot_err = float(result.get("proxy_follow_err_rot_max", float("nan")))
                    if (not np.isfinite(pos_err)) or pos_err > float(pass_max_proxy_follow_err_pos_m):
                        fail_reasons.append("proxy_follow_err_pos_too_high")
                        follow_fail_reasons.append("proxy_follow_err_pos_too_high")
                    if (not np.isfinite(rot_err)) or rot_err > float(pass_max_proxy_follow_err_rot_rad):
                        fail_reasons.append("proxy_follow_err_rot_too_high")
                        follow_fail_reasons.append("proxy_follow_err_rot_too_high")

                    result["physics_pass"] = bool(not fail_reasons)
                    result["physics_fail_reasons"] = fail_reasons
                    result["physics_vis_pass"] = bool(not vis_fail_reasons)
                    result["physics_vis_fail_reasons"] = vis_fail_reasons
                    result["physics_follow_pass"] = bool(not follow_fail_reasons)
                    result["physics_follow_fail_reasons"] = follow_fail_reasons
                    result["physics_scoop_pass"] = bool(not scoop_fail_reasons) if bool(require_scoop) else True
                    result["physics_scoop_fail_reasons"] = scoop_fail_reasons
                results.append(result)

                ep_id = len(results)
                if args.progress_every > 0 and (
                    ep_id == 1 or ep_id == args.num_episodes or ep_id % args.progress_every == 0
                ):
                    _eprint(
                        f"[EVAL] episode {ep_id}/{args.num_episodes} "
                        f"yield_max={result['scoop_yield_max']:.4f} "
                        f"yield_end={result['scoop_yield_end']:.4f} "
                        f"carry_max={result['carry_yield_max']:.4f} "
                        f"carry_end={result['carry_yield_end']:.4f} "
                        f"retention={result['retention_rate']:.3f} "
                        f"progress_mean={result['progress_mean']:.3f} "
                        f"path_dist_mean={result['path_dist_mean']:.3f} "
                        f"phase_max={result['scoop_phase_max']:.1f} "
                        f"rim_depth_max={result['rim_depth_max']:.3f}m "
                        f"tool_rel_z_min={result['tool_rel_z_min']:.3f}m "
                        f"tool_rel_xy_min={result['tool_rel_xy_min']:.3f}m",
                    )
                    if bool(args.physics_check):
                        verdict = "PASS" if bool(result.get("physics_pass", False)) else "FAIL"
                        if verdict == "PASS":
                            _eprint(
                                "[PHYS][PASS] "
                                f"proxy_sdf=1 src_hidden={int(bool(hide_source_visual_expected))} "
                                f"rim_depth_max={result.get('proxy_mesh_rim_depth_max', float('nan')):.3f}m "
                                f"proxy↔bowl_F_max={result.get('proxy_bowl_contact_force_max', float('nan')):.3f}N "
                                f"link6↔bowl_F_max={result.get('link6_bowl_contact_force_max', float('nan')):.3f}N "
                                f"particle_contacts_in_bowl_max={result.get('physx_particle_contact_count_in_bowl_max', float('nan')):.0f}"
                            )
                        else:
                            reasons = result.get("physics_fail_reasons", None)
                            reasons_str = ",".join(reasons) if isinstance(reasons, list) and reasons else "<unknown>"
                            _eprint(f"[PHYS][FAIL] reasons={reasons_str}")
                        _eprint(
                            "[PHYS] "
                            f"usd_speed_max={result.get('particle_speed_max', float('nan')):.3f}m/s "
                            f"usd_speed_in_bowl_max={result.get('particle_speed_in_bowl_max', float('nan')):.3f}m/s "
                            f"usd_hi_speed_in_bowl={result.get('particle_high_speed_in_bowl_frac', float('nan')):.3f} "
                            f"z_min_w={result.get('particle_world_z_min', float('nan')):.3f} "
                            f"gpu_mem_particle_contacts_max={result.get('physx_particle_contact_count_max', float('nan')):.0f} "
                            f"gpu_mem_particle_contacts_in_bowl_max={result.get('physx_particle_contact_count_in_bowl_max', float('nan')):.0f} "
                            f"gpu_mem_particle_contacts_outside_bowl_max={result.get('physx_particle_contact_count_outside_bowl_max', float('nan')):.0f} "
                            f"proxy_mesh_rim_depth_max={result.get('proxy_mesh_rim_depth_max', float('nan')):.3f}m "
                            f"proxy_mesh_xy_min={result.get('proxy_mesh_rel_xy_min', float('nan')):.3f}m "
                            f"proxy_F_max={result.get('proxy_contact_force_max', float('nan')):.3f}N "
                            f"bowl_F_max={result.get('bowl_contact_force_max', float('nan')):.3f}N "
                            f"proxy↔bowl_F_max={result.get('proxy_bowl_contact_force_max', float('nan')):.3f}N "
                            f"link6↔bowl_F_max={result.get('link6_bowl_contact_force_max', float('nan')):.3f}N "
                            f"proxy↔other_F_max={result.get('proxy_other_contact_force_max', float('nan')):.3f}N "
                            f"proxy↔particles_F_max={result.get('proxy_particles_contact_force_max', float('nan')):.3f}N "
                            f"follow_err_pos_max={result.get('proxy_follow_err_pos_max', float('nan')):.4f}m "
                            f"follow_err_rot_max={result.get('proxy_follow_err_rot_max', float('nan')):.3f}rad",
                        )
                        vis_verdict = "PASS" if bool(result.get("physics_vis_pass", False)) else "FAIL"
                        follow_verdict = "PASS" if bool(result.get("physics_follow_pass", False)) else "FAIL"
                        scoop_verdict = "PASS" if bool(result.get("physics_scoop_pass", False)) else "FAIL"
                        _eprint(
                            f"[PHYS][VIS][{vis_verdict}] "
                            f"src_vis={src_mesh_visibility} src_purpose={src_mesh_purpose} "
                            f"proxy_vis={proxy_mesh_visibility} proxy_purpose={proxy_mesh_purpose}"
                        )
                        _eprint(
                            f"[PHYS][FOLLOW][{follow_verdict}] "
                            f"err_pos_max={result.get('proxy_follow_err_pos_max', float('nan')):.4f}m "
                            f"(<= {float(pass_max_proxy_follow_err_pos_m):.4f}m) "
                            f"err_rot_max={result.get('proxy_follow_err_rot_max', float('nan')):.3f}rad "
                            f"(<= {float(pass_max_proxy_follow_err_rot_rad):.3f}rad)"
                        )
                        _eprint(
                            f"[PHYS][SCOOP][{scoop_verdict}] "
                            f"phase_max={result.get('scoop_phase_max', float('nan')):.1f} "
                            f"(>= {float(pass_min_scoop_phase):.1f}) "
                            f"yield_max={result.get('scoop_yield_max', float('nan')):.4f} "
                            f"(>= {float(pass_min_scoop_yield):.4f}) "
                            f"carry_max={result.get('carry_yield_max', float('nan')):.4f} "
                            f"(>= {float(pass_min_carry_yield):.4f})"
                        )

                if len(results) >= args.num_episodes:
                    break

                # reset per-env accumulators
                step_count[env_id] = 0
                sum_path_dist[env_id] = 0.0
                sum_progress[env_id] = 0.0
                max_in_spoon[env_id] = 0.0
                last_in_spoon[env_id] = 0.0
                max_carry_in_spoon[env_id] = 0.0
                last_carry_in_spoon[env_id] = 0.0
                max_scoop_phase[env_id] = 0.0
                min_tool_rel_z[env_id] = float("inf")
                min_tool_rel_xy[env_id] = float("inf")
                max_rim_depth[env_id] = -float("inf")
                min_rim_depth[env_id] = float("inf")
                min_proxy_mesh_rel_z[env_id] = float("inf")
                min_proxy_mesh_rel_xy[env_id] = float("inf")
                max_proxy_mesh_rim_depth[env_id] = -float("inf")
                max_particle_speed[env_id] = 0.0
                sum_particle_speed_mean[env_id] = 0.0
                speed_samples[env_id] = 0
                max_particle_speed_in_bowl[env_id] = 0.0
                sum_particle_speed_in_bowl_mean[env_id] = 0.0
                in_bowl_samples[env_id] = 0
                high_speed_hits_in_bowl[env_id] = 0
                min_particle_world_z[env_id] = float("inf")
                max_physx_particle_contact_count[env_id] = 0.0
                sum_physx_particle_contact_count[env_id] = 0.0
                physx_particle_contact_samples[env_id] = 0
                max_physx_particle_contact_count_in_bowl[env_id] = 0.0
                sum_physx_particle_contact_count_in_bowl[env_id] = 0.0
                physx_particle_contact_in_bowl_samples[env_id] = 0
                max_physx_particle_contact_count_outside_bowl[env_id] = 0.0
                sum_physx_particle_contact_count_outside_bowl[env_id] = 0.0
                physx_particle_contact_outside_bowl_samples[env_id] = 0
                max_proxy_contact_force[env_id] = 0.0
                max_bowl_contact_force[env_id] = 0.0
                max_link6_bowl_contact_force[env_id] = 0.0
                sum_proxy_contact_force[env_id] = 0.0
                sum_bowl_contact_force[env_id] = 0.0
                sum_link6_bowl_contact_force[env_id] = 0.0
                contact_force_samples[env_id] = 0
                link6_bowl_contact_samples[env_id] = 0
                max_proxy_follow_err_pos[env_id] = 0.0
                max_proxy_follow_err_rot[env_id] = 0.0
                max_proxy_bowl_contact_force[env_id] = 0.0
                max_proxy_other_contact_force[env_id] = 0.0
                max_proxy_particles_contact_force[env_id] = 0.0
                sum_proxy_particles_contact_force[env_id] = 0.0
                proxy_particles_contact_samples[env_id] = 0
                sum_proxy_bowl_contact_force[env_id] = 0.0
                sum_proxy_other_contact_force[env_id] = 0.0
                contact_pair_samples[env_id] = 0

    summary = {
        "task": args.task,
        "num_envs": int(args.num_envs),
        "num_episodes": int(args.num_episodes),
        "device": str(device),
        "particle_count": int(particle_count),
        "denom": float(denom),
        "episodes": len(results),
        "scoop_yield_max": _summary([r["scoop_yield_max"] for r in results]),
        "scoop_yield_end": _summary([r["scoop_yield_end"] for r in results]),
        "carry_yield_max": _summary([r.get("carry_yield_max", float("nan")) for r in results]),
        "carry_yield_end": _summary([r.get("carry_yield_end", float("nan")) for r in results]),
        "retention_rate": _summary([r["retention_rate"] for r in results]),
        "progress_mean": _summary([r["progress_mean"] for r in results]),
        "path_dist_mean": _summary([r["path_dist_mean"] for r in results]),
        "scoop_phase_max": _summary([r["scoop_phase_max"] for r in results]),
        "episode_steps": _summary([r["episode_steps"] for r in results]),
        "tool_rel_z_min": _summary([r["tool_rel_z_min"] for r in results]),
        "rim_depth_max": _summary([r["rim_depth_max"] for r in results]),
        "rim_depth_min": _summary([r["rim_depth_min"] for r in results]),
    }
    if bool(args.physics_check):
        summary.update(
            {
                "proxy_contact_force_max": _summary([r.get("proxy_contact_force_max", float("nan")) for r in results]),
                "proxy_contact_force_mean": _summary([r.get("proxy_contact_force_mean", float("nan")) for r in results]),
                "bowl_contact_force_max": _summary([r.get("bowl_contact_force_max", float("nan")) for r in results]),
                "bowl_contact_force_mean": _summary([r.get("bowl_contact_force_mean", float("nan")) for r in results]),
                "proxy_bowl_contact_force_max": _summary(
                    [r.get("proxy_bowl_contact_force_max", float("nan")) for r in results]
                ),
                "proxy_bowl_contact_force_mean": _summary(
                    [r.get("proxy_bowl_contact_force_mean", float("nan")) for r in results]
                ),
                "link6_bowl_contact_force_max": _summary(
                    [r.get("link6_bowl_contact_force_max", float("nan")) for r in results]
                ),
                "link6_bowl_contact_force_mean": _summary(
                    [r.get("link6_bowl_contact_force_mean", float("nan")) for r in results]
                ),
                "proxy_other_contact_force_max": _summary(
                    [r.get("proxy_other_contact_force_max", float("nan")) for r in results]
                ),
                "proxy_other_contact_force_mean": _summary(
                    [r.get("proxy_other_contact_force_mean", float("nan")) for r in results]
                ),
                "proxy_follow_err_pos_max": _summary([r.get("proxy_follow_err_pos_max", float("nan")) for r in results]),
                "proxy_follow_err_rot_max": _summary([r.get("proxy_follow_err_rot_max", float("nan")) for r in results]),
            }
        )
        if particle_count > 0:
            summary.update(
                {
                    "particle_speed_max": _summary([r.get("particle_speed_max", float("nan")) for r in results]),
                    "particle_speed_in_bowl_max": _summary(
                        [r.get("particle_speed_in_bowl_max", float("nan")) for r in results]
                    ),
                    "particle_high_speed_in_bowl_frac": _summary(
                        [r.get("particle_high_speed_in_bowl_frac", float("nan")) for r in results]
                    ),
                    "particle_world_z_min": _summary([r.get("particle_world_z_min", float("nan")) for r in results]),
                }
            )
    out = {"baseline": "zero_action", "summary": summary, "per_episode": results}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2))
    _eprint(f"[DONE] Wrote: {args.output}")
    _eprint(
        f"[DONE] yield_max.mean={summary['scoop_yield_max']['mean']:.4f} "
        f"yield_end.mean={summary['scoop_yield_end']['mean']:.4f} "
        f"carry_max.mean={summary['carry_yield_max']['mean']:.4f} "
        f"carry_end.mean={summary['carry_yield_end']['mean']:.4f} "
        f"progress_mean={summary['progress_mean']['mean']:.3f} "
        f"path_dist_mean={summary['path_dist_mean']['mean']:.3f}",
    )

    env.close()
    app.close()


if __name__ == "__main__":
    main()
