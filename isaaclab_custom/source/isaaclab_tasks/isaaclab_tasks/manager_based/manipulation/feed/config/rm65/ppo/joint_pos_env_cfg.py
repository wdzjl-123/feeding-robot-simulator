# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import EventTermCfg as EventTerm

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
import isaaclab_tasks.manager_based.manipulation.feed.mdp as feed_mdp
from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import ReachEnvCfg

from .food_particles import (
    food_particle_in_spoon_ratio,
    food_particle_in_spoon_ratio_scaled,
    food_particle_scoop_delta_reward,
    food_particle_scoop_loss_penalty,
    food_particle_spill_penalty,
    prepare_spoon_collision_usd,
    reset_food_particles,
    settle_food_particles,
    setup_spoon_mesh_collision,
    spawn_food_particles,
)

REPO_ROOT = Path(__file__).resolve().parents[9]

def _rm65_preferred_usd_path() -> Path:
    # Optional override: use a custom robot USD (e.g., with a different spoon tool).
    # Supports absolute paths or repo-relative paths.
    override = os.getenv("RM65_ROBOT_USD", "").strip()
    if override:
        override_path = Path(override).expanduser()
        if override_path.is_file():
            return override_path
        repo_rel = (REPO_ROOT / override).resolve()
        if repo_rel.is_file():
            return repo_rel
        raise FileNotFoundError(f"RM65_ROBOT_USD points to missing file: {override}")
    base = REPO_ROOT / "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon.usd"
    prefer_baked = os.getenv("RM65_PREFER_BAKED_USD", "0").strip().lower() not in ("0", "false", "no", "off")
    if (not prefer_baked) and base.is_file():
        return base
    # Legacy baked variants remain opt-in because they can silently become stale
    # after the URDF/tool chain is updated.
    ladle = REPO_ROOT / "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon_ladle_sdf_r128_s6.usda"
    if ladle.is_file():
        return ladle
    sdf = REPO_ROOT / "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon_sdf_r128_s6.usd"
    if sdf.is_file():
        return sdf
    return base


RM65_USD_PATH = _rm65_preferred_usd_path()


def _env_float(name: str, default: float) -> float:
    """Read float from env var; fall back to default on any error."""
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def _env_flag(name: str, default: bool = True) -> bool:
    v = os.getenv(name, "1" if default else "0").strip().lower()
    return v not in ("0", "false", "no", "off")


def _ramp_factor(env, ramp_steps: int) -> float:
    if ramp_steps <= 0:
        return 1.0
    # NOTE: ramp_steps is measured in env.common_step_counter (one increment per env.step / policy step,
    # shared across envs), not in "total env steps" (num_envs * common_step_counter) printed by the trainer.
    # For physics substeps, see env._sim_step_counter.
    step = float(getattr(env, "common_step_counter", 0))
    if step <= 0.0:
        return 0.0
    return min(1.0, step / float(ramp_steps))


def _smoothstep01(x: torch.Tensor) -> torch.Tensor:
    """Cubic smoothstep on [0,1]. Values outside are clamped."""
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _distance_gate(d: torch.Tensor, gate_dist: float | None, gate_band: float | None = None) -> torch.Tensor:
    """Smooth gate in [0,1] that turns on when d < gate_dist."""
    if gate_dist is None or float(gate_dist) <= 0.0:
        return torch.ones_like(d, dtype=torch.float32)
    if gate_band is None or float(gate_band) <= 0.0:
        return (d < float(gate_dist)).to(dtype=torch.float32)
    band = max(float(gate_band), 1.0e-6)
    x = (float(gate_dist) - d.to(dtype=torch.float32)) / band
    return _smoothstep01(x)


def _food_require_sweep_gate(
    env,
    *,
    command_name: str,
    min_progress: float,
    band: float,
) -> torch.Tensor:
    """Return a per-env gate in [0,1] that turns on once sweep progress exceeds `min_progress`.

    This is intended to enforce "no particle reward unless the policy actually sweeps".
    We prefer ungated geometric metrics (if available) so phase timeouts cannot fake progress.
    """
    if float(min_progress) <= 0.0:
        return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
    try:
        cmd_term = env.command_manager.get_term(command_name)
    except Exception:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    prog = metrics.get("scoop_sweep_prog_raw_max", None)
    if prog is None:
        prog = metrics.get("scoop_sweep_prog_raw", None)
    if prog is None:
        prog = metrics.get("scoop_sweep_prog_max", None)
    if prog is None:
        prog = metrics.get("scoop_sweep_prog", None)
    if prog is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(prog):
        prog = torch.as_tensor(prog, device=env.device)
    prog = prog.to(dtype=torch.float32)

    if float(band) <= 0.0:
        return (prog >= float(min_progress)).to(dtype=torch.float32)
    x = (prog - float(min_progress)) / max(float(band), 1.0e-6)
    return _smoothstep01(x)


def _tool_rim_depth(
    env,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[None, None, None]:
    """Returns (depth, rim_z, tool_z) where depth = clamp(rim_z - tool_z, min=0)."""
    robot = env.scene["robot"]
    if not hasattr(_tool_rim_depth, "_cache"):
        _tool_rim_depth._cache = {}
    cache = _tool_rim_depth._cache
    tool_key = ("tool", tool_body_name)
    if tool_key not in cache:
        cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_key]
    tool_z = robot.data.body_pos_w[:, tool_id][:, 2]
    bowl_pos = _get_bowl_pos_w(env, bowl_name, device=tool_z.device, dtype=tool_z.dtype, num_envs=tool_z.shape[0])
    if bowl_pos is None:
        return None, None, None
    rim_z = bowl_pos[:, 2] + float(rim_height)
    depth = torch.clamp(rim_z - tool_z, min=0.0)
    return depth, rim_z, tool_z


def _deg(x: float) -> float:
    return math.radians(x)


def _get_bowl_pos_w(env, bowl_name: str, device, dtype, num_envs: int):
    # Prefer the config anchor (matches WaypointPoseCommand's bowl pose convention).
    # For this task, the bowl is kinematic and reset to its init_state, so this is both stable
    # and avoids subtle per-env origin/frame bugs when reading sim poses for cloned scenes.
    try:
        cfg_scene = getattr(getattr(env, "cfg", None), "scene", None)
        cfg_bowl = getattr(cfg_scene, bowl_name, None) if cfg_scene is not None else None
        cfg_init = getattr(cfg_bowl, "init_state", None) if cfg_bowl is not None else None
        cfg_pos = getattr(cfg_init, "pos", None) if cfg_init is not None else None
        origins = getattr(env.scene, "env_origins", None)
        if cfg_pos is not None and origins is not None:
            pos = torch.as_tensor(cfg_pos, device=device, dtype=dtype).reshape(1, 3)
            origins = torch.as_tensor(origins, device=device, dtype=dtype)
            if origins.ndim == 1:
                origins = origins.unsqueeze(0)
            if origins.shape[0] == 1 and num_envs > 1:
                origins = origins.expand(num_envs, -1)
            if pos.shape[0] == 1 and num_envs > 1:
                pos = pos.expand(num_envs, -1)
            if origins.shape[0] == num_envs and pos.shape[0] == num_envs:
                return origins + pos
    except Exception:
        pass

    bowl = env.scene[bowl_name]
    bowl_pos = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos = bowl.data.root_pos_w
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos, _ = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos, _ = bowl.get_world_pose()
    if bowl_pos is None:
        return None
    if not torch.is_tensor(bowl_pos):
        bowl_pos = torch.as_tensor(bowl_pos, device=device, dtype=dtype)
    if bowl_pos.ndim == 1:
        bowl_pos = bowl_pos.unsqueeze(0)

    # Fall back to sim pose. This should already be in world coordinates for cloned envs.
    if num_envs > 1 and bowl_pos.shape[0] == 1:
        bowl_pos = bowl_pos.expand(num_envs, -1)
    return bowl_pos


def _inside_bowl_factor(
    env,
    bowl_name: str,
    tool_body_name: str,
    bowl_radius: float | None,
    radius_scale_start: float = 1.0,
    radius_scale_end: float = 1.0,
    radius_ramp_steps: int = 0,
):
    if bowl_radius is None or float(bowl_radius) <= 0.0:
        zeros = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        return zeros, zeros, zeros
    robot = env.scene["robot"]
    if not hasattr(_inside_bowl_factor, "_cache"):
        _inside_bowl_factor._cache = {}
    cache = _inside_bowl_factor._cache
    tool_key = ("tool", tool_body_name)
    if tool_key not in cache:
        cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_key]
    tool_pos_w = robot.data.body_pos_w[:, tool_id]
    bowl_pos_w = _get_bowl_pos_w(env, bowl_name, device=tool_pos_w.device, dtype=tool_pos_w.dtype, num_envs=tool_pos_w.shape[0])
    if bowl_pos_w is None:
        zeros = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        return zeros, zeros, zeros
    dist_xy = torch.linalg.norm(tool_pos_w[:, :2] - bowl_pos_w[:, :2], dim=1)
    ramp = _ramp_factor(env, radius_ramp_steps)
    radius_scale = float(radius_scale_start) + (float(radius_scale_end) - float(radius_scale_start)) * ramp
    radius_scale = max(radius_scale, 1.0e-6)
    eff_radius = float(bowl_radius) * radius_scale
    eff_radius_t = torch.as_tensor(eff_radius, device=dist_xy.device, dtype=dist_xy.dtype).clamp(min=1.0e-6)
    inside = torch.clamp(1.0 - dist_xy / eff_radius_t, min=0.0, max=1.0)

    debug_inside = os.getenv("RM65_SCOOP_DEBUG_INSIDE", "").strip().lower()
    if debug_inside and debug_inside not in ("0", "false", "off"):
        step = int(getattr(env, "_sim_step_counter", 0))
        last_step = getattr(_inside_bowl_factor, "_debug_last_step", None)
        max_prints = int(_env_float("RM65_SCOOP_DEBUG_INSIDE_MAX", 5))
        count = int(getattr(_inside_bowl_factor, "_debug_count", 0))
        if step != last_step and count < max_prints:
            _inside_bowl_factor._debug_last_step = step
            _inside_bowl_factor._debug_count = count + 1
            tool_mean = tool_pos_w.mean(dim=0)
            bowl_mean = bowl_pos_w.mean(dim=0)
            dist_min = float(dist_xy.min().item())
            dist_mean = float(dist_xy.mean().item())
            dist_max = float(dist_xy.max().item())
            eff_radius_val = float(eff_radius_t.mean().item())
            print(
                "[InsideDebug] "
                f"step={step} dist_xy(min/mean/max)={dist_min:.4f}/{dist_mean:.4f}/{dist_max:.4f} "
                f"eff_radius={eff_radius_val:.4f} tool_mean={tool_mean.tolist()} bowl_mean={bowl_mean.tolist()}",
                flush=True,
            )
    return inside.to(dtype=torch.float32), dist_xy, eff_radius_t


def _tool_to_command_distance(
    env,
    command_name: str,
    tool_body_name: str,
) -> torch.Tensor:
    """Distance from tool body position to the commanded pose position (world frame).

    This is used for dense shaping / gating. It recomputes the commanded pose in world frame
    using the current robot root pose, so it is safe even if the root pose is not constant.
    """
    robot = env.scene["robot"]
    cmd_term = env.command_manager.get_term(command_name)
    pose_b = getattr(cmd_term, "pose_command_b", None)
    if pose_b is None:
        pose_b = getattr(cmd_term, "command", None)
    if pose_b is None or not torch.is_tensor(pose_b):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    if not hasattr(_tool_to_command_distance, "_cache"):
        _tool_to_command_distance._cache = {}
    cache = _tool_to_command_distance._cache
    tool_key = ("tool", tool_body_name)
    if tool_key not in cache:
        cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_key]
    tool_pos_w = robot.data.body_pos_w[:, tool_id]

    root_pos_w = robot.data.root_pos_w
    root_quat_w = robot.data.root_quat_w
    des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, pose_b[:, :3])

    return torch.norm(tool_pos_w - des_pos_w, dim=-1).to(dtype=torch.float32)


def reach_progress_delta_reward(
    env,
    command_name: str,
    tool_body_name: str,
    delta_max: float = 0.02,
    signed: bool = False,
    waypoint_idx: int | None = 1,
) -> torch.Tensor:
    """Reward per-step reduction in distance-to-command (progress shaping).

    Implements a simple potential-based style shaping term:
        r_t += clamp(d_{t-1} - d_t, 0, delta_max)
    or (if signed=True):
        r_t += clamp(d_{t-1} - d_t, -delta_max, delta_max)

    The internal prev-distance is reset per-env when a new episode starts.
    """
    d_now = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
    if not hasattr(reach_progress_delta_reward, "_prev"):
        reach_progress_delta_reward._prev = {}
    prev_map = reach_progress_delta_reward._prev
    env_key = id(env)
    prev = prev_map.get(env_key, None)
    if prev is None or (not torch.is_tensor(prev)) or prev.shape != d_now.shape or prev.device != d_now.device:
        prev = d_now.clone()
        prev_map[env_key] = prev
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    delta = prev - d_now
    dmax = float(delta_max)
    if signed:
        delta = torch.clamp(delta, min=-dmax, max=dmax)
    else:
        delta = torch.clamp(delta, min=0.0, max=dmax)

    # Reset per-env prev at episode starts (episode_length_buf is incremented before reward compute)
    ep_len = getattr(env, "episode_length_buf", None)
    if torch.is_tensor(ep_len):
        is_first_step = ep_len <= 1
        delta = torch.where(is_first_step, torch.zeros_like(delta), delta)
        prev = torch.where(is_first_step, d_now, prev)

    prev.copy_(d_now)
    prev_map[env_key] = prev

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            delta = delta * (idx == int(waypoint_idx)).float()

    return delta.to(dtype=torch.float32)


def orientation_command_error_gated(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    tool_body_name: str,
    gate_dist: float = 0.3,
    gate_band: float | None = None,
) -> torch.Tensor:
    """Orientation error, enabled only when close to the commanded waypoint (near-field gate)."""
    err = mdp.orientation_command_error(env, command_name=command_name, asset_cfg=asset_cfg)
    if gate_dist is None or float(gate_dist) <= 0.0:
        return err
    d_cmd = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
    gate = _distance_gate(d_cmd, gate_dist, gate_band).to(dtype=err.dtype)
    return err * gate


def orientation_command_error_tanh(
    env,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Dense orientation reward: 1 - tanh(ori_err / std) where ori_err is quat_error_magnitude (rad)."""
    err = mdp.orientation_command_error(env, command_name=command_name, asset_cfg=asset_cfg)
    std_t = torch.as_tensor(std, device=err.device, dtype=err.dtype).clamp(min=1.0e-6)
    return 1 - torch.tanh(err / std_t)


def orientation_command_error_tanh_gated(
    env,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    tool_body_name: str,
    gate_dist: float = 0.3,
    gate_band: float | None = None,
) -> torch.Tensor:
    """Orientation reward (tanh kernel), enabled only when close to the commanded waypoint."""
    rew = orientation_command_error_tanh(env, std=std, command_name=command_name, asset_cfg=asset_cfg)
    if gate_dist is None or float(gate_dist) <= 0.0:
        return rew
    d_cmd = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
    gate = _distance_gate(d_cmd, gate_dist, gate_band).to(dtype=rew.dtype)
    return rew * gate


def bind_bowl_physics_material(
    env,
    env_ids,
    bowl_prim_name: str,
    static_friction: float,
    dynamic_friction: float,
    restitution: float,
    friction_combine_mode: str,
    restitution_combine_mode: str,
):
    """Bind a physics material to the bowl prim and its collision shapes."""
    bowl_regex = f"{env.scene.env_regex_ns}/{bowl_prim_name}"
    material_cfg = sim_utils.RigidBodyMaterialCfg(
        static_friction=float(static_friction),
        dynamic_friction=float(dynamic_friction),
        restitution=float(restitution),
        friction_combine_mode=str(friction_combine_mode),
        restitution_combine_mode=str(restitution_combine_mode),
    )
    for prim_path in sim_utils.find_matching_prim_paths(bowl_regex):
        material_path = f"{prim_path}/physicsMaterial"
        material_cfg.func(material_path, material_cfg)
        sim_utils.bind_physics_material(prim_path, material_path)


def _load_scene_cfg(path_str: str) -> dict:
    path = Path(path_str).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"RM65 scene config not found: {path}")
    raw = path.read_text()
    suffix = path.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml  # type: ignore
        except Exception as exc:
            raise RuntimeError("PyYAML is required to load .yaml/.yml scene configs") from exc
        cfg = yaml.safe_load(raw)
    else:
        cfg = json.loads(raw)
    if cfg is None:
        return {}
    if not isinstance(cfg, dict):
        raise ValueError("RM65 scene config must be a JSON/YAML object")
    return cfg


def _cfg_vec(cfg: dict, key: str, size: int, default: tuple[float, ...] | None = None) -> tuple[float, ...] | None:
    val = cfg.get(key, None)
    if val is None:
        return default
    if isinstance(val, (list, tuple)) and len(val) == size:
        return tuple(float(x) for x in val)
    raise ValueError(f"Scene config '{key}' must be a list of length {size}")


def _cfg_float(val, default: float) -> float:
    if val is None:
        return float(default)
    return float(val)


def _cfg_scale(val, default: float) -> tuple[float, float, float]:
    if val is None:
        return (float(default), float(default), float(default))
    if isinstance(val, (int, float)):
        return (float(val), float(val), float(val))
    if isinstance(val, (list, tuple)) and len(val) == 3:
        return (float(val[0]), float(val[1]), float(val[2]))
    raise ValueError("Scene config 'face.scale' must be a number or a 3-element list")


def _rotate_xy(pos: tuple[float, float, float], yaw_deg: float) -> tuple[float, float, float]:
    if yaw_deg == 0.0:
        return pos
    yaw = math.radians(yaw_deg)
    c = math.cos(yaw)
    s = math.sin(yaw)
    x, y, z = pos
    return (c * x - s * y, s * x + c * y, z)


def _yaw_quat(yaw_deg: float) -> tuple[float, float, float, float]:
    if yaw_deg == 0.0:
        return (1.0, 0.0, 0.0, 0.0)
    half = 0.5 * math.radians(yaw_deg)
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def _quat_mul(
    q1: tuple[float, float, float, float], q2: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def _resolve_jacobian_indices(asset, body_id: int, joint_id: int) -> tuple[int, int]:
    """Map articulation body/joint indices to PhysX Jacobian indices."""
    if asset.is_fixed_base:
        body_idx = body_id - 1
        joint_idx = joint_id
    else:
        body_idx = body_id
        joint_idx = joint_id + 6
    return body_idx, joint_idx


def joint_pos_floor_penalty(
    env,
    min_angle: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Penalize joints that go below a minimum angle (e.g., to keep joint2 elevated)."""
    asset = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    min_angle_t = torch.as_tensor(min_angle, device=joint_pos.device, dtype=joint_pos.dtype)
    penalty = torch.clamp(min_angle_t - joint_pos, min=0.0)
    return torch.sum(penalty, dim=1)


def joint_pos_floor_penalty_conditional(
    env,
    min_angle: float,
    command_name: str,
    progress_threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Penalize joints below min_angle only after scoop progress passes a threshold."""
    penalty = joint_pos_floor_penalty(env, min_angle=min_angle, asset_cfg=asset_cfg)
    if progress_threshold < 0.0:
        return penalty
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return penalty
    progress = metrics.get("scoop_progress", None)
    if progress is None:
        return penalty
    if not torch.is_tensor(progress):
        progress = torch.as_tensor(progress, device=env.device)
    progress = progress.to(dtype=penalty.dtype)
    gate = (progress >= float(progress_threshold)).float()
    return penalty * gate


def scoop_posture_penalty(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    bowl_radius: float,
    bowl_rim_height: float | None,
    bowl_z_margin: float | None,
    joint2_min: float,
    joint3_max: float,
    joint3_mode: str = "max",
    joint3_down_threshold: float | None = None,
    joint2_up_gain: float = 0.0,
    depth_target: float | None = None,
    clip_max: float | None = None,
    waypoint_idx: int | None = 1,
):
    """Penalize low joint2 / high joint3 when the spoon is over the bowl (scoop posture)."""
    robot = env.scene["robot"]
    bowl = env.scene[bowl_name]

    if not hasattr(scoop_posture_penalty, "_cache"):
        scoop_posture_penalty._cache = {}
    cache = scoop_posture_penalty._cache

    tool_key = ("tool", tool_body_name)
    if tool_key not in cache:
        cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_key]

    joint2_key = ("joint2", "joint2")
    if joint2_key not in cache:
        cache[joint2_key] = robot.find_joints(["joint2"])[0][0]
    joint2_id = cache[joint2_key]

    joint3_key = ("joint3", "joint3")
    if joint3_key not in cache:
        cache[joint3_key] = robot.find_joints(["joint3"])[0][0]
    joint3_id = cache[joint3_key]

    tool_pos_w = robot.data.body_pos_w[:, tool_id]
    bowl_pos_w = _get_bowl_pos_w(
        env,
        bowl_name,
        device=tool_pos_w.device,
        dtype=tool_pos_w.dtype,
        num_envs=tool_pos_w.shape[0],
    )
    if bowl_pos_w is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    dist_xy = torch.linalg.norm(tool_pos_w[:, :2] - bowl_pos_w[:, :2], dim=1)
    over_bowl = dist_xy <= bowl_radius
    if bowl_z_margin is not None:
        rim_height = bowl_rim_height if bowl_rim_height is not None else 0.0
        z_limit = bowl_pos_w[:, 2] + rim_height + bowl_z_margin
        over_bowl &= tool_pos_w[:, 2] <= z_limit

    if waypoint_idx is not None:
        term = env.command_manager.get_term(command_name)
        idx = getattr(term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            over_bowl &= idx == waypoint_idx

    if not torch.any(over_bowl):
        return torch.zeros(env.num_envs, device=env.device)

    joint2 = robot.data.joint_pos[:, joint2_id]
    joint3 = robot.data.joint_pos[:, joint3_id]
    j2_min = torch.as_tensor(joint2_min, device=joint2.device, dtype=joint2.dtype)
    j3_limit = torch.as_tensor(joint3_max, device=joint3.device, dtype=joint3.dtype)
    mode = str(joint3_mode).lower()
    if mode == "auto":
        jacobians = robot.root_physx_view.get_jacobians()
        jacobi_body_idx, jacobi_joint_idx = _resolve_jacobian_indices(robot, tool_id, joint3_id)
        if (
            jacobi_body_idx < 0
            or jacobi_body_idx >= jacobians.shape[1]
            or jacobi_joint_idx < 0
            or jacobi_joint_idx >= jacobians.shape[3]
        ):
            down_sign = torch.ones_like(joint3)
        else:
            dz_dq3 = jacobians[:, jacobi_body_idx, 2, jacobi_joint_idx]
            ones = torch.ones_like(dz_dq3)
            down_sign = torch.where(dz_dq3 < 0.0, ones, -ones)
    elif mode == "min":
        down_sign = -torch.ones_like(joint3)
    else:
        down_sign = torch.ones_like(joint3)
    joint3_down = joint3 * down_sign
    if mode == "min":
        joint3_penalty = torch.clamp(j3_limit - joint3, min=0.0)
    elif mode == "auto":
        joint3_penalty = torch.clamp(j3_limit - joint3_down, min=0.0)
    else:
        joint3_penalty = torch.clamp(joint3 - j3_limit, min=0.0)
    j2_min_eff = j2_min
    if joint2_up_gain != 0.0 and joint3_down_threshold is not None:
        j3_thresh = torch.as_tensor(joint3_down_threshold, device=joint2.device, dtype=joint2.dtype)
        j2_min_eff = j2_min + joint2_up_gain * torch.clamp(joint3_down - j3_thresh, min=0.0)
    penalty = torch.clamp(j2_min_eff - joint2, min=0.0) + joint3_penalty
    penalty = penalty * over_bowl.float()

    # Phase gate: only penalize posture once the tool is actually inserting (depth > 0),
    # and fade in smoothly up to the target depth to avoid creating a "bowl edge" reward barrier.
    if bowl_rim_height is not None and depth_target is not None and float(depth_target) > 0.0:
        depth, _, _ = _tool_rim_depth(
            env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=float(bowl_rim_height)
        )
        if depth is not None:
            g_depth = _smoothstep01(torch.clamp(depth.to(dtype=torch.float32) / float(depth_target), 0.0, 1.0))
            penalty = penalty * g_depth.to(dtype=penalty.dtype)

    # Optional hard clip to keep the penalty bounded.
    if clip_max is not None and float(clip_max) > 0.0:
        penalty = torch.clamp(penalty, max=float(clip_max))

    return penalty.to(dtype=torch.float32)


def scoop_posture_reward(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    bowl_radius: float,
    bowl_rim_height: float | None,
    bowl_z_margin: float | None,
    joint2_min: float,
    joint3_down_threshold: float,
    joint3_mode: str = "max",
    joint2_up_gain: float = 0.0,
    waypoint_idx: int | None = 1,
):
    """Reward joint3 down + joint2 up when spoon is over the bowl (scoop posture)."""
    robot = env.scene["robot"]
    bowl = env.scene[bowl_name]

    if not hasattr(scoop_posture_reward, "_cache"):
        scoop_posture_reward._cache = {}
    cache = scoop_posture_reward._cache

    tool_key = ("tool", tool_body_name)
    if tool_key not in cache:
        cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_key]

    joint2_key = ("joint2", "joint2")
    if joint2_key not in cache:
        cache[joint2_key] = robot.find_joints(["joint2"])[0][0]
    joint2_id = cache[joint2_key]

    joint3_key = ("joint3", "joint3")
    if joint3_key not in cache:
        cache[joint3_key] = robot.find_joints(["joint3"])[0][0]
    joint3_id = cache[joint3_key]

    tool_pos_w = robot.data.body_pos_w[:, tool_id]
    bowl_pos_w = _get_bowl_pos_w(
        env,
        bowl_name,
        device=tool_pos_w.device,
        dtype=tool_pos_w.dtype,
        num_envs=tool_pos_w.shape[0],
    )
    if bowl_pos_w is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    dist_xy = torch.linalg.norm(tool_pos_w[:, :2] - bowl_pos_w[:, :2], dim=1)
    over_bowl = dist_xy <= bowl_radius
    if bowl_z_margin is not None:
        rim_height = bowl_rim_height if bowl_rim_height is not None else 0.0
        z_limit = bowl_pos_w[:, 2] + rim_height + bowl_z_margin
        over_bowl &= tool_pos_w[:, 2] <= z_limit

    if waypoint_idx is not None:
        term = env.command_manager.get_term(command_name)
        idx = getattr(term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            over_bowl &= idx == waypoint_idx

    if not torch.any(over_bowl):
        return torch.zeros(env.num_envs, device=env.device)

    joint2 = robot.data.joint_pos[:, joint2_id]
    joint3 = robot.data.joint_pos[:, joint3_id]
    j2_min = torch.as_tensor(joint2_min, device=joint2.device, dtype=joint2.dtype)
    j3_thresh = torch.as_tensor(joint3_down_threshold, device=joint3.device, dtype=joint3.dtype)
    mode = str(joint3_mode).lower()
    if mode == "auto":
        jacobians = robot.root_physx_view.get_jacobians()
        jacobi_body_idx, jacobi_joint_idx = _resolve_jacobian_indices(robot, tool_id, joint3_id)
        if (
            jacobi_body_idx < 0
            or jacobi_body_idx >= jacobians.shape[1]
            or jacobi_joint_idx < 0
            or jacobi_joint_idx >= jacobians.shape[3]
        ):
            down_sign = torch.ones_like(joint3)
        else:
            dz_dq3 = jacobians[:, jacobi_body_idx, 2, jacobi_joint_idx]
            ones = torch.ones_like(dz_dq3)
            down_sign = torch.where(dz_dq3 < 0.0, ones, -ones)
    elif mode == "min":
        down_sign = -torch.ones_like(joint3)
    else:
        down_sign = torch.ones_like(joint3)
    joint3_down = joint3 * down_sign
    j3_down_amount = torch.clamp(joint3_down - j3_thresh, min=0.0)
    j2_min_eff = j2_min + joint2_up_gain * j3_down_amount
    j2_up_amount = torch.clamp(joint2 - j2_min_eff, min=0.0)
    j2_up_amount = j2_up_amount * (j3_down_amount > 0.0).float()
    reward = j3_down_amount + j2_up_amount
    return reward * over_bowl.float()


def success_bonus(
    env,
    pos_threshold: float,
    ori_threshold_start: float,
    ori_threshold_end: float,
    anneal_steps: float,
    command_name: str,
):
    """Sparse success reward when end-effector is within thresholds of the command.

    Command is authored in root frame; convert to world frame before comparison.
    Orientation threshold anneals linearly (Total steps scale = common_step_counter * num_envs).
    """
    # Prefer the waypoint command's own success flags if available.
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)

    def _as_float_tensor(val):
        if torch.is_tensor(val):
            t = val
            if t.device != env.device:
                t = t.to(env.device)
            if t.dtype == torch.bool:
                return t.float()
            return t.to(dtype=torch.float32)
        if val is None:
            return None
        return torch.as_tensor(val, device=env.device, dtype=torch.float32)

    if isinstance(metrics, dict):
        final_hit_step = metrics.get("final_hit_step", None)
        if final_hit_step is not None:
            return _as_float_tensor(final_hit_step)
        final_reached = metrics.get("final_reached", None)
        if final_reached is not None:
            return _as_float_tensor(final_reached)

    asset = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    # command is in root frame (b); convert to world (w)
    des_pos_b = command[:, :3]
    des_quat_b = command[:, 3:7]
    root_pos_w = asset.data.root_pos_w
    root_quat_w = asset.data.root_quat_w
    des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, des_pos_b)
    des_quat_w = math_utils.quat_mul(root_quat_w, des_quat_b)
    body_idx = getattr(cmd_term, "body_idx", None)
    if body_idx is None:
        body_name = getattr(cmd_term, "body_name", "Link6")
        if not hasattr(success_bonus, "_body_id_cache"):
            success_bonus._body_id_cache = {}
        cache = success_bonus._body_id_cache
        if body_name not in cache:
            cache[body_name] = asset.find_bodies(body_name)[0][0]
        body_idx = cache[body_name]
    curr_pos_w = asset.data.body_pos_w[:, body_idx]
    curr_quat_w = asset.data.body_quat_w[:, body_idx]
    pos_err = (curr_pos_w - des_pos_w).norm(dim=-1)
    ori_err = math_utils.quat_error_magnitude(curr_quat_w, des_quat_w)
    step_counter = getattr(env, "common_step_counter", 0)
    num_envs = getattr(env, "num_envs", 1)
    total_steps = torch.as_tensor(step_counter * num_envs, device=ori_err.device, dtype=ori_err.dtype)
    denom = torch.as_tensor(anneal_steps, device=ori_err.device, dtype=ori_err.dtype)
    progress = torch.clamp(total_steps / denom if anneal_steps > 0 else torch.tensor(1.0, device=ori_err.device), 0.0, 1.0)
    ori_threshold = ori_threshold_start + (ori_threshold_end - ori_threshold_start) * progress
    ori_threshold = torch.as_tensor(ori_threshold, device=ori_err.device, dtype=ori_err.dtype)
    success = (pos_err < pos_threshold) & (ori_err < ori_threshold)
    return success.float()


def scoop_success_bonus(env, command_name: str, waypoint_idx: int | None = 1):
    """Success reward for the scoop waypoint, based on the waypoint command's hold flag."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    hold_reached = metrics.get("hold_reached", None)
    if hold_reached is None:
        hold_reached = metrics.get("within_threshold", None)
    if hold_reached is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

    if not torch.is_tensor(hold_reached):
        hold_reached = torch.as_tensor(hold_reached, device=env.device)
    if hold_reached.dtype != torch.bool:
        hold_reached = hold_reached > 0.5

    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            hold_reached = hold_reached & (idx == int(waypoint_idx))

    # Only pay this "hold at wp1" bonus once meaningful scooping progress has happened; otherwise it becomes
    # a strong local optimum (reach-and-freeze).
    progress_min = float(os.getenv("RM65_SCOOP_SUCCESS_PROGRESS_MIN", "0.25"))
    if progress_min > 0.0:
        progress = metrics.get("scoop_progress", None)
        if progress is not None:
            if not torch.is_tensor(progress):
                progress = torch.as_tensor(progress, device=env.device)
            hold_reached = hold_reached & (progress >= progress_min)

    # Prevent paying the hold bonus far from the semantic scoop path.
    dist_limit = float(os.getenv("RM65_SCOOP_SUCCESS_PATH_DIST_M", "0.10"))
    if dist_limit > 0.0:
        dist = metrics.get("scoop_path_dist", None)
        if dist is not None:
            if not torch.is_tensor(dist):
                dist = torch.as_tensor(dist, device=env.device)
            hold_reached = hold_reached & (dist <= dist_limit)

    return hold_reached.float()


def scoop_semantic_success(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    particle_count: int,
    spoon_box: tuple[float, float, float, float, float] | dict,
    bowl_radius: float,
    reward_every: int,
    reward_norm_count: int,
    progress_min: float,
    particle_ratio_min: float,
    hold_min: float = 0.5,
    path_dist_max: float = 0.0,
    waypoint_idx: int | None = 1,
):
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    hold_reached = metrics.get("hold_reached", None)
    if hold_reached is None:
        hold_reached = metrics.get("within_threshold", None)
    if hold_reached is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(hold_reached):
        hold_reached = torch.as_tensor(hold_reached, device=env.device)
    hold_ok = hold_reached.to(dtype=torch.float32) >= float(hold_min)

    progress = metrics.get("scoop_progress", None)
    if progress is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
    if not torch.is_tensor(progress):
        progress = torch.as_tensor(progress, device=env.device)
    prog_ok = progress >= float(progress_min)

    if path_dist_max > 0.0:
        path_dist = metrics.get("scoop_path_dist", None)
        if path_dist is None:
            return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
        if not torch.is_tensor(path_dist):
            path_dist = torch.as_tensor(path_dist, device=env.device)
        path_ok = path_dist <= float(path_dist_max)
    else:
        path_ok = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)

    ratio = food_particle_in_spoon_ratio(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        particle_count=particle_count,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
        reward_norm_count=reward_norm_count,
    )
    ratio_ok = ratio >= float(particle_ratio_min)

    success = hold_ok & prog_ok & path_ok & ratio_ok

    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            success = success & (idx == int(waypoint_idx))

    return success


def scoop_path_progress_reward(
    env,
    command_name: str,
    waypoint_idx: int | None = 1,
    bowl_name: str | None = None,
    tool_body_name: str | None = None,
    bowl_radius: float | None = None,
    radius_scale_start: float = 1.0,
    radius_scale_end: float = 1.0,
    radius_ramp_steps: int = 0,
    gate_dist: float | None = None,
    gate_band: float | None = None,
    rim_height: float | None = None,
    depth_target: float | None = None,
    dist_std: float | None = None,
):
    """Reward *sweep/lift* segment progress (positive delta) along the explicit scoop path.

    Prefers semantic segment progress deltas when available:
      - `scoop_sweep_prog` (0->1 during sweep, phase==1)
      - `scoop_lift_prog`  (0->1 during lift,  phase==2)

    In insert phase (phase==0), this term returns 0 (see :func:`scoop_insert_progress_reward`).
    """
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    # Prefer semantic sweep/lift progress delta.
    sweep_prog = metrics.get("scoop_sweep_prog", None)
    lift_prog = metrics.get("scoop_lift_prog", None)
    phase = metrics.get("scoop_phase", None)

    active = None
    if sweep_prog is not None and lift_prog is not None and phase is not None:
        if not torch.is_tensor(sweep_prog):
            sweep_prog = torch.as_tensor(sweep_prog, device=env.device)
        if not torch.is_tensor(lift_prog):
            lift_prog = torch.as_tensor(lift_prog, device=env.device)
        if not torch.is_tensor(phase):
            phase = torch.as_tensor(phase, device=env.device)
        sweep_prog = sweep_prog.to(dtype=torch.float32)
        lift_prog = lift_prog.to(dtype=torch.float32)
        phase_i = phase.to(dtype=torch.long)

        active_mask = (phase_i == 1) | (phase_i == 2)
        active = torch.where(phase_i == 2, lift_prog, sweep_prog)
        active = torch.where(active_mask, active, torch.zeros_like(active))

    if active is not None:
        if not hasattr(scoop_path_progress_reward, "_prev_active"):
            scoop_path_progress_reward._prev_active = {}
        prev_map = scoop_path_progress_reward._prev_active
        env_key = id(env)
        prev = prev_map.get(env_key, None)
        if prev is None or (not torch.is_tensor(prev)) or prev.shape != active.shape or prev.device != active.device:
            prev = active.clone()
            prev_map[env_key] = prev
            return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        reward = torch.clamp(active - prev, min=0.0)

        # Reset per-env prev at episode starts (episode_length_buf is incremented before reward compute).
        ep_len = getattr(env, "episode_length_buf", None)
        if torch.is_tensor(ep_len):
            is_first_step = ep_len <= 1
            reward = torch.where(is_first_step, torch.zeros_like(reward), reward)
            prev = torch.where(is_first_step, active, prev)

        prev.copy_(active)
        prev_map[env_key] = prev
    else:
        # Fallback: overall path progress delta (may include insertion/lift depending on command mode).
        delta = metrics.get("scoop_progress_delta", None)
        if delta is None:
            return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        if not torch.is_tensor(delta):
            delta = torch.as_tensor(delta, device=env.device)
        reward = torch.clamp(delta.to(dtype=torch.float32), min=0.0)

    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            reward = reward * (idx == int(waypoint_idx)).float()

    if bowl_name is not None and tool_body_name is not None and bowl_radius is not None:
        inside, _, _ = _inside_bowl_factor(
            env=env,
            bowl_name=bowl_name,
            tool_body_name=tool_body_name,
            bowl_radius=bowl_radius,
            radius_scale_start=radius_scale_start,
            radius_scale_end=radius_scale_end,
            radius_ramp_steps=radius_ramp_steps,
        )
        reward = reward * inside

    # Shape progress by staying close to the path (prevents "hover on a good spot" local optima).
    if dist_std is not None and float(dist_std) > 0.0:
        dist = metrics.get("scoop_path_dist", None)
        if dist is not None:
            if not torch.is_tensor(dist):
                dist = torch.as_tensor(dist, device=env.device)
            dist = dist.to(dtype=torch.float32)
            if waypoint_idx is not None:
                idx = metrics.get("waypoint_idx", None)
                if idx is not None:
                    if not torch.is_tensor(idx):
                        idx = torch.as_tensor(idx, device=env.device)
                    idx = idx.to(dtype=torch.long)
                    dist = dist * (idx == int(waypoint_idx)).float()
            std_t = torch.as_tensor(dist_std, device=dist.device, dtype=dist.dtype).clamp(min=1.0e-6)
            reward = reward * torch.exp(-0.5 * (dist / std_t) ** 2)

    # Only reward path progress once the tool is reasonably near the commanded pose.
    if gate_dist is not None and float(gate_dist) > 0.0 and tool_body_name is not None:
        d_cmd = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
        reward = reward * _distance_gate(d_cmd, gate_dist, gate_band).to(dtype=reward.dtype)

    # Depth gate: apply for sweep (phase==1) but not for lift (phase==2). For non-semantic modes, apply always.
    if rim_height is not None and depth_target is not None and float(depth_target) > 0.0 and bowl_name is not None and tool_body_name is not None:
        depth, _, _ = _tool_rim_depth(env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=float(rim_height))
        if depth is not None:
            depth_gate = _smoothstep01(torch.clamp(depth.to(dtype=torch.float32) / float(depth_target), 0.0, 1.0))
            if phase is None:
                reward = reward * depth_gate.to(dtype=reward.dtype)
            else:
                if not torch.is_tensor(phase):
                    phase = torch.as_tensor(phase, device=env.device)
                phase_i = phase.to(dtype=torch.long)
                reward = reward * torch.where(
                    phase_i == 1, depth_gate.to(dtype=reward.dtype), torch.ones_like(depth_gate, dtype=reward.dtype)
                )

    return reward


def scoop_insert_progress_reward(
    env,
    command_name: str,
    waypoint_idx: int | None = 1,
):
    """Reward positive *delta* of semantic insert progress (phase==0 only).

    This provides a dense "keep pushing down" signal that breaks the local optimum where the policy
    reaches the bowl footprint but never inserts deeply enough to enter the true scooping phase.
    """
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    insert_prog = metrics.get("scoop_insert_prog", None)
    phase = metrics.get("scoop_phase", None)
    if insert_prog is None or phase is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(insert_prog):
        insert_prog = torch.as_tensor(insert_prog, device=env.device)
    if not torch.is_tensor(phase):
        phase = torch.as_tensor(phase, device=env.device)
    insert_prog = insert_prog.to(dtype=torch.float32)
    phase_i = phase.to(dtype=torch.long)

    prog = torch.where(phase_i == 0, insert_prog, torch.zeros_like(insert_prog))

    # Positive delta shaping (reset per-episode).
    if not hasattr(scoop_insert_progress_reward, "_prev"):
        scoop_insert_progress_reward._prev = {}
    prev_map = scoop_insert_progress_reward._prev
    env_key = id(env)
    prev = prev_map.get(env_key, None)
    if prev is None or (not torch.is_tensor(prev)) or prev.shape != prog.shape or prev.device != prog.device:
        prev = prog.clone()
        prev_map[env_key] = prev
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    reward = torch.clamp(prog - prev, min=0.0)

    # Reset per-env prev at episode starts (episode_length_buf is incremented before reward compute).
    ep_len = getattr(env, "episode_length_buf", None)
    if torch.is_tensor(ep_len):
        is_first_step = ep_len <= 1
        reward = torch.where(is_first_step, torch.zeros_like(reward), reward)
        prev = torch.where(is_first_step, prog, prev)

    prev.copy_(prog)
    prev_map[env_key] = prev

    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            reward = reward * (idx == int(waypoint_idx)).float()

    return reward.to(dtype=torch.float32)


def scoop_lift_above_rim_reward(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
    lift_margin: float = 0.01,
    lift_band: float = 0.03,
    sweep_gate_start: float = 0.6,
    sweep_gate_band: float = 0.2,
    # Optional: gate lift reward by particles in spoon to discourage "lift empty spoon" solutions.
    particle_count: int = 0,
    spoon_box=None,
    bowl_radius: float | None = None,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    box_scale_start: float = 1.0,
    box_scale_end: float = 1.0,
    box_scale_ramp_steps: int = 0,
    particle_gate_min_ratio: float = 0.0,
    particle_gate_band: float = 0.1,
    # Particle-gate modulation: allow lift shaping to learn first, then gradually enforce particles-in-spoon.
    #   gate = (g_lift * g_sweep) * (mod + (1-mod) * g_particles)
    # where mod is linearly ramped from `particle_mod_start` -> `particle_mod_end` over `particle_mod_ramp_steps`.
    particle_mod_start: float = 1.0,
    particle_mod_end: float = 0.0,
    particle_mod_ramp_steps: int = 0,
    waypoint_idx: int | None = 1,
    ramp_steps: int = 0,
):
    """Reward lifting above the rim after sweeping (dense, phase-gated, bounded in [0,1])."""
    _, rim_z, tool_z = _tool_rim_depth(env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=rim_height)
    if rim_z is None or tool_z is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    # Lift gate in [0,1].
    if lift_band <= 0.0:
        g_lift = (tool_z > (rim_z + float(lift_margin))).to(dtype=torch.float32)
    else:
        x = (tool_z.to(dtype=torch.float32) - (rim_z.to(dtype=torch.float32) + float(lift_margin))) / max(
            float(lift_band), 1.0e-6
        )
        g_lift = _smoothstep01(x)

    # Sweep gate in [0,1] (prefer semantic segment metric; fall back to overall progress).
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    def _log_gate_metric(key: str, value: torch.Tensor) -> None:
        """Best-effort: log gate diagnostics to the command metrics dict for training-time visibility."""
        try:
            if not torch.is_tensor(value):
                value = torch.as_tensor(value, device=env.device)
            value = value.to(dtype=torch.float32)
            buf = metrics.get(key, None)
            if not torch.is_tensor(buf) or buf.shape != value.shape:
                buf = torch.zeros_like(value)
                metrics[key] = buf
            buf.copy_(value)
        except Exception:
            # Never fail training due to debug logging.
            return
    sweep_done = metrics.get("scoop_sweep_done", None)
    if sweep_done is not None:
        if not torch.is_tensor(sweep_done):
            sweep_done = torch.as_tensor(sweep_done, device=env.device)
        g_sweep = sweep_done.to(dtype=torch.float32).clamp(0.0, 1.0)
    else:
        prog = metrics.get("scoop_sweep_prog_raw_max", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog_max", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog_raw", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog", None)
        if prog is None:
            prog = metrics.get("scoop_progress_max", None)
        if prog is None:
            prog = metrics.get("scoop_progress", None)
        if prog is None:
            return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
        if not torch.is_tensor(prog):
            prog = torch.as_tensor(prog, device=env.device)
        prog = prog.to(dtype=torch.float32)
        if sweep_gate_band <= 0.0:
            g_sweep = (prog >= float(sweep_gate_start)).to(dtype=torch.float32)
        else:
            x = (prog - float(sweep_gate_start)) / max(float(sweep_gate_band), 1.0e-6)
            g_sweep = _smoothstep01(x)

    gate = g_lift * g_sweep

    # Optional particle gate in [0,1].
    g_particles = torch.ones_like(g_lift)
    ratio = None
    if (
        isinstance(particle_count, (int, float))
        and int(particle_count) > 0
        and spoon_box is not None
        and bowl_radius is not None
    ):
        ratio = food_particle_in_spoon_ratio_scaled(
            env=env,
            bowl_name=bowl_name,
            tool_body_name=tool_body_name,
            particle_count=int(particle_count),
            spoon_box=spoon_box,
            bowl_radius=float(bowl_radius),
            reward_every=int(reward_every),
            reward_norm_count=int(reward_norm_count),
            box_scale_start=float(box_scale_start),
            box_scale_end=float(box_scale_end),
            box_scale_ramp_steps=int(box_scale_ramp_steps),
        )
        if particle_gate_band <= 0.0:
            g_particles = (ratio.to(dtype=torch.float32) >= float(particle_gate_min_ratio)).to(dtype=torch.float32)
        else:
            x = (ratio.to(dtype=torch.float32) - float(particle_gate_min_ratio)) / max(
                float(particle_gate_band), 1.0e-6
            )
            g_particles = _smoothstep01(x)
        # Softly modulate lift shaping by particles rather than hard-multiplying to zero.
        # This avoids the common failure mode where lift+sweep+particles rarely overlap early, producing no signal.
        mod = float(particle_mod_end)
        try:
            if int(particle_mod_ramp_steps) > 0:
                r = _ramp_factor(env, int(particle_mod_ramp_steps))
                mod = float(particle_mod_start) + (float(particle_mod_end) - float(particle_mod_start)) * float(r)
        except Exception:
            mod = float(particle_mod_end)
        if not math.isfinite(mod):
            mod = float(particle_mod_end)
        mod = float(min(max(mod, 0.0), 1.0))
        gate = gate * (mod + (1.0 - mod) * g_particles.to(dtype=gate.dtype))

    # Debug: expose gate components for diagnosis (mean gives strength; *_nz gives fraction of envs with >0 gate).
    # IMPORTANT: gate diagnostics should align with the reward's waypoint gating, otherwise they can be polluted by
    # unrelated states (e.g. tool far from bowl but above rim). We apply the same waypoint mask used for the reward.
    wp_gate = torch.ones_like(gate)
    if waypoint_idx is not None:
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            wp_gate = (idx == int(waypoint_idx)).to(dtype=wp_gate.dtype)

    _log_gate_metric("lift_gate_g_lift", (g_lift * wp_gate).to(dtype=torch.float32))
    _log_gate_metric("lift_gate_g_lift_nz", ((g_lift > 0.0).to(dtype=torch.float32) * wp_gate).to(dtype=torch.float32))
    _log_gate_metric("lift_gate_g_sweep", (g_sweep * wp_gate).to(dtype=torch.float32))
    _log_gate_metric(
        "lift_gate_g_sweep_nz", ((g_sweep > 0.0).to(dtype=torch.float32) * wp_gate).to(dtype=torch.float32)
    )
    _log_gate_metric("lift_gate_g_particles", (g_particles * wp_gate).to(dtype=torch.float32))
    _log_gate_metric(
        "lift_gate_g_particles_nz",
        ((g_particles > 0.0).to(dtype=torch.float32) * wp_gate).to(dtype=torch.float32),
    )
    if ratio is not None:
        _log_gate_metric("lift_gate_particle_ratio", (ratio.to(dtype=torch.float32) * wp_gate).to(dtype=torch.float32))
        _log_gate_metric(
            "lift_gate_particle_ratio_nz", ((ratio > 0.0).to(dtype=torch.float32) * wp_gate).to(dtype=torch.float32)
        )
    _log_gate_metric("lift_gate_gate", (gate.to(dtype=torch.float32) * wp_gate).to(dtype=torch.float32))
    _log_gate_metric("lift_gate_gate_nz", ((gate > 0.0).to(dtype=torch.float32) * wp_gate).to(dtype=torch.float32))
    if waypoint_idx is not None:
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            gate = gate * (idx == int(waypoint_idx)).to(dtype=gate.dtype)

    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        gate = gate * float(ramp)
    return gate.to(dtype=torch.float32)


def scoop_path_distance_reward(
    env,
    command_name: str,
    std: float,
    waypoint_idx: int | None = 1,
    bowl_name: str | None = None,
    tool_body_name: str | None = None,
    bowl_radius: float | None = None,
    radius_scale_start: float = 1.0,
    radius_scale_end: float = 1.0,
    radius_ramp_steps: int = 0,
    gate_dist: float | None = None,
    gate_band: float | None = None,
    rim_height: float | None = None,
    depth_target: float | None = None,
):
    """Dense reward for staying close to the scoop path."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    dist = metrics.get("scoop_path_dist", None)
    if dist is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(dist):
        dist = torch.as_tensor(dist, device=env.device)
    dist = dist.to(dtype=torch.float32)
    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            dist = dist * (idx == int(waypoint_idx)).float()
    std_t = torch.as_tensor(std, device=dist.device, dtype=dist.dtype).clamp(min=1.0e-6)
    reward = torch.exp(-0.5 * (dist / std_t) ** 2)

    if bowl_name is not None and tool_body_name is not None and bowl_radius is not None:
        inside, _, _ = _inside_bowl_factor(
            env=env,
            bowl_name=bowl_name,
            tool_body_name=tool_body_name,
            bowl_radius=bowl_radius,
            radius_scale_start=radius_scale_start,
            radius_scale_end=radius_scale_end,
            radius_ramp_steps=radius_ramp_steps,
        )
        reward = reward * inside

    # Only shape path-following once the tool is near the commanded pose.
    if gate_dist is not None and float(gate_dist) > 0.0 and tool_body_name is not None:
        d_cmd = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
        reward = reward * _distance_gate(d_cmd, gate_dist, gate_band).to(dtype=reward.dtype)

    # Only shape path-following after meaningful insertion (depth).
    if rim_height is not None and depth_target is not None and float(depth_target) > 0.0 and bowl_name is not None and tool_body_name is not None:
        depth, _, _ = _tool_rim_depth(
            env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=float(rim_height)
        )
        if depth is not None:
            depth_gate = _smoothstep01(torch.clamp(depth.to(dtype=torch.float32) / float(depth_target), 0.0, 1.0))
            reward = reward * depth_gate.to(dtype=reward.dtype)
    return reward


def scoop_goal_distance_reward(env, command_name: str, std: float, waypoint_idx: int | None = 1):
    """Dense reward for getting the tool close to the current scoop waypoint."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    dist = metrics.get("dist_to_wp", None)
    if dist is None:
        dist = metrics.get("position_error", None)
    if dist is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(dist):
        dist = torch.as_tensor(dist, device=env.device)
    dist = dist.to(dtype=torch.float32)
    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            dist = dist * (idx == int(waypoint_idx)).float()
    std_t = torch.as_tensor(std, device=dist.device, dtype=dist.dtype).clamp(min=1.0e-6)
    return torch.exp(-0.5 * (dist / std_t) ** 2)


def scoop_depth_reward(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
    depth_target: float,
    depth_band: float = 0.03,
    progress_threshold: float = 0.0,
    gate_dist: float | None = None,
    gate_band: float | None = None,
    waypoint_idx: int | None = 1,
    ramp_steps: int = 0,
    bowl_radius: float | None = None,
    radius_scale_start: float = 1.0,
    radius_scale_end: float = 1.0,
    radius_ramp_steps: int = 0,
    inside_gate: bool = False,
):
    """Reward inserting to a *target* depth band below the bowl rim.

    Returns a positive *delta* reward (potential shaping) to avoid a "park at depth" local optimum.
    Depth deeper than (depth_target + depth_band) yields zero score.
    """
    if depth_target <= 0.0:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    robot = env.scene["robot"]
    if not hasattr(scoop_depth_reward, "_tool_id_cache"):
        scoop_depth_reward._tool_id_cache = {}
    cache = scoop_depth_reward._tool_id_cache
    if tool_body_name not in cache:
        cache[tool_body_name] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_body_name]
    tool_z = robot.data.body_pos_w[:, tool_id][:, 2]

    bowl_pos = _get_bowl_pos_w(env, bowl_name, device=tool_z.device, dtype=tool_z.dtype, num_envs=tool_z.shape[0])
    if bowl_pos is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    rim_z = bowl_pos[:, 2] + float(rim_height)
    depth = torch.clamp(rim_z - tool_z, min=0.0)
    depth_t = float(depth_target)
    score_in = _smoothstep01(depth.to(dtype=torch.float32) / max(depth_t, 1.0e-6))
    score = score_in
    if depth_band is not None and float(depth_band) > 0.0:
        depth_max = depth_t + float(depth_band)
        x_out = (float(depth_max) - depth.to(dtype=torch.float32)) / max(float(depth_band), 1.0e-6)
        score_out = _smoothstep01(x_out)
        score = score_in * score_out

    # Positive delta shaping (reset per-episode).
    if not hasattr(scoop_depth_reward, "_prev"):
        scoop_depth_reward._prev = {}
    prev_map = scoop_depth_reward._prev
    env_key = id(env)
    prev = prev_map.get(env_key, None)
    if prev is None or (not torch.is_tensor(prev)) or prev.shape != score.shape or prev.device != score.device:
        prev = score.clone()
        prev_map[env_key] = prev
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    reward = torch.clamp(score - prev, min=0.0)

    # Reset per-env prev at episode starts (episode_length_buf is incremented before reward compute).
    ep_len = getattr(env, "episode_length_buf", None)
    if torch.is_tensor(ep_len):
        is_first_step = ep_len <= 1
        reward = torch.where(is_first_step, torch.zeros_like(reward), reward)
        prev = torch.where(is_first_step, score, prev)

    prev.copy_(score)
    prev_map[env_key] = prev

    if inside_gate and bowl_radius is not None:
        inside, _, _ = _inside_bowl_factor(
            env=env,
            bowl_name=bowl_name,
            tool_body_name=tool_body_name,
            bowl_radius=bowl_radius,
            radius_scale_start=radius_scale_start,
            radius_scale_end=radius_scale_end,
            radius_ramp_steps=radius_ramp_steps,
        )
        reward = reward * inside

    # Optional command-distance gate: only reward depth when close to the commanded pose.
    if gate_dist is not None and float(gate_dist) > 0.0:
        d_cmd = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
        reward = reward * _distance_gate(d_cmd, gate_dist, gate_band).to(dtype=reward.dtype)

    if progress_threshold > 0.0:
        cmd_term = env.command_manager.get_term(command_name)
        # Only apply progress gating when the command term is using a scoop path (progress is meaningful).
        if getattr(cmd_term, "_scoop_path_enable", True):
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                progress = metrics.get("scoop_progress", None)
                if progress is not None:
                    if not torch.is_tensor(progress):
                        progress = torch.as_tensor(progress, device=env.device)
                    reward = reward * (progress >= float(progress_threshold)).float()

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            reward = reward * (idx == int(waypoint_idx)).float()

    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        reward = reward * ramp
    return reward.to(dtype=torch.float32)


def scoop_depth_dense_reward(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
    depth_target: float,
    depth_band: float = 0.03,
    progress_threshold: float = 0.0,
    gate_dist: float | None = None,
    gate_band: float | None = None,
    waypoint_idx: int | None = 1,
    ramp_steps: int = 0,
    bowl_radius: float | None = None,
    radius_scale_start: float = 1.0,
    radius_scale_end: float = 1.0,
    radius_ramp_steps: int = 0,
    inside_gate: bool = False,
    phase_min: int | None = 0,
    phase_max: int | None = 1,
):
    """Dense reward for inserting to a target depth band below the bowl rim.

    Unlike :func:`scoop_depth_reward`, this returns a *dense* score in [0, 1] to provide a stable gradient that
    encourages reaching the commanded insertion depth (helps avoid "hover above particle cloud" local optima).
    """
    if depth_target <= 0.0:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    robot = env.scene["robot"]
    if not hasattr(scoop_depth_dense_reward, "_tool_id_cache"):
        scoop_depth_dense_reward._tool_id_cache = {}
    cache = scoop_depth_dense_reward._tool_id_cache
    if tool_body_name not in cache:
        cache[tool_body_name] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_body_name]
    tool_z = robot.data.body_pos_w[:, tool_id][:, 2]

    bowl_pos = _get_bowl_pos_w(env, bowl_name, device=tool_z.device, dtype=tool_z.dtype, num_envs=tool_z.shape[0])
    if bowl_pos is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    rim_z = bowl_pos[:, 2] + float(rim_height)
    depth = torch.clamp(rim_z - tool_z, min=0.0)
    depth_t = float(depth_target)
    score_in = _smoothstep01(depth.to(dtype=torch.float32) / max(depth_t, 1.0e-6))
    score = score_in
    if depth_band is not None and float(depth_band) > 0.0:
        depth_max = depth_t + float(depth_band)
        x_out = (float(depth_max) - depth.to(dtype=torch.float32)) / max(float(depth_band), 1.0e-6)
        score_out = _smoothstep01(x_out)
        score = score_in * score_out

    reward = score

    if inside_gate and bowl_radius is not None:
        inside, _, _ = _inside_bowl_factor(
            env=env,
            bowl_name=bowl_name,
            tool_body_name=tool_body_name,
            bowl_radius=bowl_radius,
            radius_scale_start=radius_scale_start,
            radius_scale_end=radius_scale_end,
            radius_ramp_steps=radius_ramp_steps,
        )
        reward = reward * inside.to(dtype=reward.dtype)

    # Optional command-distance gate: only reward depth when close to the commanded pose.
    if gate_dist is not None and float(gate_dist) > 0.0:
        d_cmd = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
        reward = reward * _distance_gate(d_cmd, gate_dist, gate_band).to(dtype=reward.dtype)

    if progress_threshold > 0.0:
        cmd_term = env.command_manager.get_term(command_name)
        # Only apply progress gating when the command term is using a scoop path (progress is meaningful).
        if getattr(cmd_term, "_scoop_path_enable", True):
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                progress = metrics.get("scoop_progress", None)
                if progress is not None:
                    if not torch.is_tensor(progress):
                        progress = torch.as_tensor(progress, device=env.device)
                    reward = reward * (progress.to(dtype=torch.float32) >= float(progress_threshold)).float()

    # Phase gate: keep this active only during insert/sweep (avoid discouraging lift-out).
    if phase_min is not None or phase_max is not None:
        cmd_term = env.command_manager.get_term(command_name)
        metrics = getattr(cmd_term, "metrics", None)
        if isinstance(metrics, dict):
            phase = metrics.get("scoop_phase", None)
            if phase is not None:
                if not torch.is_tensor(phase):
                    phase = torch.as_tensor(phase, device=env.device)
                phase_i = phase.to(dtype=torch.long)
                mask = torch.ones_like(phase_i, dtype=torch.bool)
                if phase_min is not None:
                    mask = mask & (phase_i >= int(phase_min))
                if phase_max is not None:
                    mask = mask & (phase_i <= int(phase_max))
                reward = reward * mask.to(dtype=reward.dtype)

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            reward = reward * (idx == int(waypoint_idx)).float()

    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        reward = reward * ramp

    return reward.to(dtype=torch.float32)


def food_capture_delta_reward_gated(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
    depth_target: float,
    bowl_radius: float,
    particle_count: int,
    spoon_box,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    box_scale_start: float = 2.0,
    box_scale_end: float = 1.0,
    box_scale_ramp_steps: int = 0,
    gate_dist: float | None = None,
    gate_band: float | None = None,
    inside_scale: float = 1.2,
    progress_gate_start: float = 0.0,
    progress_gate_end: float = 0.0,
    progress_gate_band: float = 0.1,
    progress_gate_ramp_steps: int = 0,
    require_sweep_min_progress: float = 0.0,
    require_sweep_band: float = 0.05,
    waypoint_idx: int | None = 1,
    ramp_steps: int = 0,
):
    """Reward *positive* changes in captured particles, gated to the true scooping phase."""
    delta_pos = food_particle_scoop_delta_reward(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        particle_count=particle_count,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
        reward_norm_count=reward_norm_count,
        box_scale_start=box_scale_start,
        box_scale_end=box_scale_end,
        box_scale_ramp_steps=box_scale_ramp_steps,
    )

    # Gate by (near command) * (inside bowl footprint) * (inserted below rim).
    d_cmd = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
    g_near = _distance_gate(d_cmd, gate_dist, gate_band).to(dtype=delta_pos.dtype)
    inside, _, _ = _inside_bowl_factor(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        bowl_radius=bowl_radius,
        radius_scale_start=float(inside_scale),
        radius_scale_end=float(inside_scale),
        radius_ramp_steps=0,
    )
    depth, _, _ = _tool_rim_depth(env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=rim_height)
    if depth is None or depth_target <= 0.0:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    g_depth = _smoothstep01(torch.clamp(depth.to(dtype=torch.float32) / float(depth_target), 0.0, 1.0))
    gate = g_near * inside.to(dtype=delta_pos.dtype) * g_depth.to(dtype=delta_pos.dtype)

    # Optional progress gate (coarse-to-fine): gradually require more sweep progress before awarding particle capture.
    if progress_gate_end > 0.0 or progress_gate_start > 0.0:
        cmd_term = env.command_manager.get_term(command_name)
        metrics = getattr(cmd_term, "metrics", None)
        if isinstance(metrics, dict):
            prog = metrics.get("scoop_sweep_prog_raw_max", None)
            if prog is None:
                prog = metrics.get("scoop_sweep_prog_max", None)
            if prog is None:
                prog = metrics.get("scoop_sweep_prog", None)
            if prog is None:
                prog = metrics.get("scoop_progress", None)
            if prog is not None:
                if not torch.is_tensor(prog):
                    prog = torch.as_tensor(prog, device=env.device)
                prog = prog.to(dtype=torch.float32)
                ramp = _ramp_factor(env, int(progress_gate_ramp_steps))
                thresh = float(progress_gate_start) + (float(progress_gate_end) - float(progress_gate_start)) * float(ramp)
                if float(progress_gate_band) <= 0.0:
                    g_prog = (prog >= thresh).to(dtype=torch.float32)
                else:
                    x = (prog - thresh) / max(float(progress_gate_band), 1.0e-6)
                    g_prog = _smoothstep01(x)
                gate = gate * g_prog.to(dtype=gate.dtype)

    # Strict requirement: do not award particle rewards unless the policy has actually swept.
    gate = gate * _food_require_sweep_gate(
        env, command_name=command_name, min_progress=float(require_sweep_min_progress), band=float(require_sweep_band)
    ).to(dtype=gate.dtype)

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            gate = gate * (idx == int(waypoint_idx)).to(dtype=gate.dtype)

    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        gate = gate * float(ramp)
    return (delta_pos * gate).to(dtype=torch.float32)


def food_retain_reward_gated(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
    bowl_radius: float,
    particle_count: int,
    spoon_box,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    box_scale_start: float = 1.0,
    box_scale_end: float = 1.0,
    box_scale_ramp_steps: int = 0,
    lift_margin: float = 0.01,
    lift_band: float = 0.03,
    progress_gate_start: float = 0.2,
    progress_gate_band: float = 0.1,
    require_sweep_min_progress: float = 0.0,
    require_sweep_band: float = 0.05,
    waypoint_idx: int | None = 1,
    ramp_steps: int = 0,
):
    """Reward retaining particles after lifting above the rim."""
    ratio = food_particle_in_spoon_ratio_scaled(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        particle_count=particle_count,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
        reward_norm_count=reward_norm_count,
        box_scale_start=box_scale_start,
        box_scale_end=box_scale_end,
        box_scale_ramp_steps=box_scale_ramp_steps,
    )

    depth, rim_z, tool_z = _tool_rim_depth(env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=rim_height)
    if rim_z is None or tool_z is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if lift_band <= 0.0:
        g_lift = (tool_z > (rim_z + float(lift_margin))).to(dtype=torch.float32)
    else:
        x = (tool_z.to(dtype=torch.float32) - (rim_z.to(dtype=torch.float32) + float(lift_margin))) / max(float(lift_band), 1.0e-6)
        g_lift = _smoothstep01(x)

    # Optional progress gate to avoid rewarding "lift without scooping".
    g_prog = torch.ones_like(g_lift)
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if isinstance(metrics, dict):
        # Prefer semantic sweep progress; fall back to overall progress if unavailable.
        prog = metrics.get("scoop_sweep_prog_raw_max", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog_max", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog", None)
        if prog is None:
            prog = metrics.get("scoop_progress_max", None)
        if prog is None:
            prog = metrics.get("scoop_progress", None)
        if prog is not None:
            if not torch.is_tensor(prog):
                prog = torch.as_tensor(prog, device=env.device)
            prog = prog.to(dtype=torch.float32)
            if progress_gate_band <= 0.0:
                g_prog = (prog >= float(progress_gate_start)).to(dtype=torch.float32)
            else:
                x = (prog - float(progress_gate_start)) / max(float(progress_gate_band), 1.0e-6)
                g_prog = _smoothstep01(x)

    gate = g_lift * g_prog
    # Strict requirement: do not award particle rewards unless the policy has actually swept.
    gate = gate * _food_require_sweep_gate(
        env, command_name=command_name, min_progress=float(require_sweep_min_progress), band=float(require_sweep_band)
    ).to(dtype=gate.dtype)
    if waypoint_idx is not None:
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None and isinstance(metrics, dict):
            idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            gate = gate * (idx == int(waypoint_idx)).to(dtype=gate.dtype)

    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        gate = gate * float(ramp)
    return (ratio * gate).to(dtype=torch.float32)


def food_carry_reward_gated(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
    bowl_radius: float,
    particle_count: int,
    spoon_box,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    box_scale_start: float = 1.0,
    box_scale_end: float = 1.0,
    box_scale_ramp_steps: int = 0,
    carry_start_below_rim: float = 0.03,
    carry_band: float = 0.05,
    sweep_gate_start: float = 0.35,
    sweep_gate_band: float = 0.2,
    require_sweep_min_progress: float = 0.0,
    require_sweep_band: float = 0.05,
    waypoint_idx: int | None = 1,
    ramp_steps: int = 0,
):
    """Dense reward for *carrying* captured particles upward after the sweep phase.

    Unlike :func:`food_retain_reward_gated`, this gate can start *below* the rim to provide a smoother gradient:
      reward = (particles_in_spoon_ratio) * gate_sweep * gate_carry_z
    """
    ratio = food_particle_in_spoon_ratio_scaled(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        particle_count=particle_count,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
        reward_norm_count=reward_norm_count,
        box_scale_start=box_scale_start,
        box_scale_end=box_scale_end,
        box_scale_ramp_steps=box_scale_ramp_steps,
    )

    # Carry-Z gate in [0,1] (start slightly below the rim).
    _, rim_z, tool_z = _tool_rim_depth(env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=rim_height)
    if rim_z is None or tool_z is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    # NOTE: `carry_start_below_rim` is treated as a signed offset:
    #   +x  -> gate turns on at (rim_z - x)  (below rim; legacy behavior)
    #   -x  -> gate turns on at (rim_z + x)  (above rim; aligns with retain/lift gates)
    offset = float(carry_start_below_rim)
    if offset >= 0.0:
        start_z = rim_z.to(dtype=torch.float32) - offset
    else:
        start_z = rim_z.to(dtype=torch.float32) + (-offset)
    if carry_band <= 0.0:
        g_carry = (tool_z.to(dtype=torch.float32) > start_z).to(dtype=torch.float32)
    else:
        x = (tool_z.to(dtype=torch.float32) - start_z) / max(float(carry_band), 1.0e-6)
        g_carry = _smoothstep01(x)

    # Sweep gate in [0,1] (prefer semantic sweep progress; fall back to overall progress).
    g_sweep = torch.ones_like(g_carry)
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if isinstance(metrics, dict):
        prog = metrics.get("scoop_sweep_prog_raw_max", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog_max", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog_raw", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog_max", None)
        if prog is None:
            prog = metrics.get("scoop_progress_max", None)
        if prog is None:
            prog = metrics.get("scoop_progress", None)
        if prog is not None:
            if not torch.is_tensor(prog):
                prog = torch.as_tensor(prog, device=env.device)
            prog = prog.to(dtype=torch.float32)
            if sweep_gate_band <= 0.0:
                g_sweep = (prog >= float(sweep_gate_start)).to(dtype=torch.float32)
            else:
                x = (prog - float(sweep_gate_start)) / max(float(sweep_gate_band), 1.0e-6)
                g_sweep = _smoothstep01(x)

        # Best-effort: log carry yield metrics into the command term for training-time monitoring.
        # These will appear as Metrics/<command_name>/scoop_carry_yield_{max,end}.
        carry_yield = (ratio.to(dtype=torch.float32) * g_carry.to(dtype=torch.float32)).clamp(0.0, 1.0)

        def _ensure_metric(key: str) -> torch.Tensor:
            v = metrics.get(key, None)
            if not torch.is_tensor(v) or v.shape != carry_yield.shape:
                v = torch.zeros_like(carry_yield)
                metrics[key] = v
            return v

        carry_max = _ensure_metric("scoop_carry_yield_max")
        torch.maximum(carry_max, carry_yield, out=carry_max)
        _ensure_metric("scoop_carry_yield_end").copy_(carry_yield)

    gate = g_carry * g_sweep
    gate = gate * _food_require_sweep_gate(
        env, command_name=command_name, min_progress=float(require_sweep_min_progress), band=float(require_sweep_band)
    ).to(dtype=gate.dtype)
    if waypoint_idx is not None:
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None and isinstance(metrics, dict):
            idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            gate = gate * (idx == int(waypoint_idx)).to(dtype=gate.dtype)

    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        gate = gate * float(ramp)
    return (ratio * gate).to(dtype=torch.float32)


def food_loss_penalty_gated(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
    bowl_radius: float,
    particle_count: int,
    spoon_box,
    reward_every: int = 1,
    reward_norm_count: int = 0,
    box_scale_start: float = 1.0,
    box_scale_end: float = 1.0,
    box_scale_ramp_steps: int = 0,
    lift_margin: float = 0.01,
    lift_band: float = 0.03,
    progress_gate_start: float = 0.2,
    progress_gate_band: float = 0.1,
    require_sweep_min_progress: float = 0.0,
    require_sweep_band: float = 0.05,
    waypoint_idx: int | None = 1,
    ramp_steps: int = 0,
):
    """Penalize losing particles after lifting above the rim (bounded via delta)."""
    delta_neg = food_particle_scoop_loss_penalty(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        particle_count=particle_count,
        spoon_box=spoon_box,
        bowl_radius=bowl_radius,
        reward_every=reward_every,
        reward_norm_count=reward_norm_count,
        box_scale_start=box_scale_start,
        box_scale_end=box_scale_end,
        box_scale_ramp_steps=box_scale_ramp_steps,
    )

    depth, rim_z, tool_z = _tool_rim_depth(env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=rim_height)
    if rim_z is None or tool_z is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if lift_band <= 0.0:
        g_lift = (tool_z > (rim_z + float(lift_margin))).to(dtype=torch.float32)
    else:
        x = (tool_z.to(dtype=torch.float32) - (rim_z.to(dtype=torch.float32) + float(lift_margin))) / max(float(lift_band), 1.0e-6)
        g_lift = _smoothstep01(x)

    g_prog = torch.ones_like(g_lift)
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if isinstance(metrics, dict):
        prog = metrics.get("scoop_sweep_prog_raw_max", None)
        if prog is None:
            prog = metrics.get("scoop_sweep_prog_max", None)
        if prog is None:
            prog = metrics.get("scoop_progress_max", None)
        if prog is None:
            prog = metrics.get("scoop_progress", None)
        if prog is not None:
            if not torch.is_tensor(prog):
                prog = torch.as_tensor(prog, device=env.device)
            prog = prog.to(dtype=torch.float32)
            if progress_gate_band <= 0.0:
                g_prog = (prog >= float(progress_gate_start)).to(dtype=torch.float32)
            else:
                    x = (prog - float(progress_gate_start)) / max(float(progress_gate_band), 1.0e-6)
                    g_prog = _smoothstep01(x)

    gate = g_lift * g_prog
    # Strict requirement: do not apply particle loss penalty unless the policy has actually swept.
    gate = gate * _food_require_sweep_gate(
        env, command_name=command_name, min_progress=float(require_sweep_min_progress), band=float(require_sweep_band)
    ).to(dtype=gate.dtype)
    if waypoint_idx is not None:
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None and isinstance(metrics, dict):
            idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            gate = gate * (idx == int(waypoint_idx)).to(dtype=gate.dtype)

    ramp = _ramp_factor(env, ramp_steps)
    if ramp != 1.0:
        gate = gate * float(ramp)
    return (delta_neg * gate).to(dtype=torch.float32)


def scoop_tool_align_reward(env, command_name: str, yaw_std_deg: float, waypoint_idx: int | None = 1):
    """Reward aligning tool yaw with the desired scoop orientation."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    yaw_err = metrics.get("tool_yaw_err", None)
    if yaw_err is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(yaw_err):
        yaw_err = torch.as_tensor(yaw_err, device=env.device)
    yaw_err = yaw_err.to(dtype=torch.float32)
    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            yaw_err = yaw_err * (idx == int(waypoint_idx)).float()
    yaw_std_rad = math.radians(float(yaw_std_deg))
    if yaw_std_rad <= 0.0:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    std_t = torch.as_tensor(yaw_std_rad, device=yaw_err.device, dtype=yaw_err.dtype)
    return torch.exp(-torch.abs(yaw_err) / std_t)


def scoop_tool_z_align_reward(env, command_name: str, waypoint_idx: int | None = 1):
    """Reward aligning tool Z axis with the desired Z axis (signed)."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    z_dot = metrics.get("tool_z_dot", None)
    if z_dot is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(z_dot):
        z_dot = torch.as_tensor(z_dot, device=env.device)
    z_dot = z_dot.to(dtype=torch.float32)
    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            z_dot = z_dot * (idx == int(waypoint_idx)).float()
    return z_dot


def scoop_tool_x_align_reward(env, command_name: str, waypoint_idx: int | None = 1):
    """Reward aligning tool X axis with the desired X axis (signed)."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    x_dot = metrics.get("tool_x_dot", None)
    if x_dot is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(x_dot):
        x_dot = torch.as_tensor(x_dot, device=env.device)
    x_dot = x_dot.to(dtype=torch.float32)
    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            x_dot = x_dot * (idx == int(waypoint_idx)).float()
    return x_dot


def scoop_spill_penalty(
    env,
    command_name: str,
    tool_body_name: str,
    cos_threshold: float,
    progress_threshold: float = -1.0,
    waypoint_idx: int | None = 1,
):
    """Penalize spoon tilt away from world up (helps prevent spilling)."""
    robot = env.scene["robot"]
    if not hasattr(scoop_spill_penalty, "_cache"):
        scoop_spill_penalty._cache = {}
    cache = scoop_spill_penalty._cache
    tool_key = ("tool", tool_body_name)
    if tool_key not in cache:
        cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_key]
    tool_quat_w = robot.data.body_quat_w[:, tool_id]
    up = torch.tensor([0.0, 0.0, 1.0], device=tool_quat_w.device, dtype=tool_quat_w.dtype)
    up = up.unsqueeze(0).expand(tool_quat_w.shape[0], -1)
    tool_z = math_utils.quat_apply(tool_quat_w, up)
    dot_up = torch.sum(tool_z * up, dim=-1)
    penalty = torch.clamp(float(cos_threshold) - dot_up, min=0.0)

    if progress_threshold >= 0.0:
        cmd_term = env.command_manager.get_term(command_name)
        metrics = getattr(cmd_term, "metrics", None)
        if isinstance(metrics, dict):
            progress = metrics.get("scoop_progress", None)
            if progress is not None:
                if not torch.is_tensor(progress):
                    progress = torch.as_tensor(progress, device=env.device)
                progress = progress.to(dtype=penalty.dtype)
                penalty = penalty * (progress >= float(progress_threshold)).float()

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            penalty = penalty * (idx == int(waypoint_idx)).float()

    return penalty.to(dtype=torch.float32)


def scoop_bowl_radius_penalty(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    bowl_radius: float,
    radius_margin: float = 0.0,
    progress_threshold: float = -1.0,
    waypoint_idx: int | None = 1,
):
    """Penalize spoon tip when it drifts outside the bowl radius."""
    robot = env.scene["robot"]
    bowl = env.scene[bowl_name]

    if not hasattr(scoop_bowl_radius_penalty, "_cache"):
        scoop_bowl_radius_penalty._cache = {}
    cache = scoop_bowl_radius_penalty._cache

    tool_key = ("tool", tool_body_name)
    if tool_key not in cache:
        cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_key]

    tool_pos_w = robot.data.body_pos_w[:, tool_id]
    bowl_pos_w = _get_bowl_pos_w(
        env,
        bowl_name,
        device=tool_pos_w.device,
        dtype=tool_pos_w.dtype,
        num_envs=tool_pos_w.shape[0],
    )
    if bowl_pos_w is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    dist_xy = torch.linalg.norm(tool_pos_w[:, :2] - bowl_pos_w[:, :2], dim=1)
    limit = float(bowl_radius) + float(radius_margin)
    penalty = torch.clamp(dist_xy - limit, min=0.0)

    if progress_threshold >= 0.0:
        cmd_term = env.command_manager.get_term(command_name)
        metrics = getattr(cmd_term, "metrics", None)
        if isinstance(metrics, dict):
            progress = metrics.get("scoop_progress", None)
            if progress is not None:
                if not torch.is_tensor(progress):
                    progress = torch.as_tensor(progress, device=env.device)
                progress = progress.to(dtype=penalty.dtype)
                penalty = penalty * (progress >= float(progress_threshold)).float()

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            penalty = penalty * (idx == int(waypoint_idx)).float()

    return penalty.to(dtype=torch.float32)


def scoop_enter_reward(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    bowl_radius: float,
    rim_height: float | None = None,
    enter_depth_min: float = 0.0,
    z_min_offset: float = -0.02,
    z_min_band: float = 0.08,
    radius_scale_start: float = 1.0,
    radius_scale_end: float = 1.0,
    radius_ramp_steps: int = 0,
    waypoint_idx: int | None = 1,
):
    """Reward staying inside the bowl radius (softly, with a shrinking radius schedule)."""
    inside, _, _ = _inside_bowl_factor(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        bowl_radius=bowl_radius,
        radius_scale_start=radius_scale_start,
        radius_scale_end=radius_scale_end,
        radius_ramp_steps=radius_ramp_steps,
    )
    reward = inside

    # Height gate: do not reward "entering" while the tool is far below the bowl region.
    # This prevents a common local optimum where the policy stays low (easy depth gates) while skimming
    # near the bowl in XY but never transitions to the true scoop trajectory.
    if z_min_band is not None and float(z_min_band) > 0.0:
        robot = env.scene["robot"]
        if not hasattr(scoop_enter_reward, "_cache"):
            scoop_enter_reward._cache = {}
        cache = scoop_enter_reward._cache
        tool_key = ("tool", tool_body_name)
        if tool_key not in cache:
            cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
        tool_id = cache[tool_key]
        tool_z = robot.data.body_pos_w[:, tool_id][:, 2]
        bowl_pos_w = _get_bowl_pos_w(env, bowl_name, device=tool_z.device, dtype=tool_z.dtype, num_envs=tool_z.shape[0])
        if bowl_pos_w is not None:
            z_min = bowl_pos_w[:, 2] + float(z_min_offset)
            x = (tool_z.to(dtype=torch.float32) - z_min.to(dtype=torch.float32)) / max(float(z_min_band), 1.0e-6)
            reward = reward * _smoothstep01(x).to(dtype=reward.dtype)

    # Depth gate: do not reward "hover at rim" local optima. No insertion depth => no enter reward.
    if rim_height is not None and enter_depth_min is not None and float(enter_depth_min) > 0.0:
        depth, _, _ = _tool_rim_depth(env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=float(rim_height))
        if depth is not None:
            gate = _smoothstep01(torch.clamp(depth.to(dtype=torch.float32) / float(enter_depth_min), 0.0, 1.0))
            reward = reward * gate.to(dtype=reward.dtype)

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            reward = reward * (idx == int(waypoint_idx)).float()

    return reward.to(dtype=torch.float32)


def scoop_outside_penalty(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    bowl_radius: float,
    rim_height: float | None = None,
    depth_target: float | None = None,
    radius_scale_start: float = 1.0,
    radius_scale_end: float = 1.0,
    radius_ramp_steps: int = 0,
    pow: float = 2.0,
    penalty_scale_start: float = 0.2,
    penalty_ramp_steps: int = 0,
    gate_dist: float | None = None,
    gate_band: float | None = None,
    clip_max: float | None = None,
    waypoint_idx: int | None = 1,
):
    """Penalize spoon tip outside the bowl radius (quadratic by default)."""
    _, dist_xy, eff_radius = _inside_bowl_factor(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        bowl_radius=bowl_radius,
        radius_scale_start=radius_scale_start,
        radius_scale_end=radius_scale_end,
        radius_ramp_steps=radius_ramp_steps,
    )
    if not torch.is_tensor(dist_xy) or not torch.is_tensor(eff_radius):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    outside = torch.clamp(dist_xy - eff_radius, min=0.0)
    outside = outside / eff_radius.clamp(min=1.0e-6)
    penalty = outside ** float(pow)
    if penalty_ramp_steps > 0:
        ramp = _ramp_factor(env, penalty_ramp_steps)
        scale = float(penalty_scale_start) + (1.0 - float(penalty_scale_start)) * float(ramp)
        penalty = penalty * float(scale)

    # Optional near-field gating: only apply the penalty when close to the commanded waypoint.
    # This prevents the outside penalty from dominating early exploration when the tool is far away.
    if gate_dist is not None and float(gate_dist) > 0.0:
        d_cmd = _tool_to_command_distance(env, command_name=command_name, tool_body_name=tool_body_name)
        penalty = penalty * _distance_gate(d_cmd, gate_dist, gate_band).to(dtype=penalty.dtype)

    # Optional insertion-depth gating: do not penalize outside-bowl until the spoon has inserted.
    if rim_height is not None and depth_target is not None and float(depth_target) > 0.0:
        depth, _, _ = _tool_rim_depth(
            env, bowl_name=bowl_name, tool_body_name=tool_body_name, rim_height=float(rim_height)
        )
        if depth is not None:
            depth_gate = _smoothstep01(torch.clamp(depth.to(dtype=torch.float32) / float(depth_target), 0.0, 1.0))
            penalty = penalty * depth_gate.to(dtype=penalty.dtype)

    # Optional hard clip to avoid exploding penalties.
    if clip_max is not None and float(clip_max) > 0.0:
        penalty = torch.clamp(penalty, max=float(clip_max))

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            penalty = penalty * (idx == int(waypoint_idx)).float()

    return penalty.to(dtype=torch.float32)


def scoop_hover_penalty(
    env,
    command_name: str,
    bowl_name: str,
    tool_body_name: str,
    bowl_radius: float,
    rim_height: float,
    hover_z: float = 0.01,
    radius_scale_start: float = 1.0,
    radius_scale_end: float = 1.0,
    radius_ramp_steps: int = 0,
    clip_max: float | None = None,
    waypoint_idx: int | None = 1,
):
    """Penalize staying above the rim while inside the bowl footprint.

    Note: In semantic scoop modes, the commanded scoop path includes entry/lift segments above the rim.
    To avoid fighting the command, this penalty is enabled only when the commanded Z expects insertion
    (i.e., desired tool Z is at/below the hover threshold).
    """
    robot = env.scene["robot"]
    if not hasattr(scoop_hover_penalty, "_cache"):
        scoop_hover_penalty._cache = {}
    cache = scoop_hover_penalty._cache
    tool_key = ("tool", tool_body_name)
    if tool_key not in cache:
        cache[tool_key] = robot.find_bodies(tool_body_name)[0][0]
    tool_id = cache[tool_key]
    tool_z = robot.data.body_pos_w[:, tool_id][:, 2]
    bowl_pos = _get_bowl_pos_w(env, bowl_name, device=tool_z.device, dtype=tool_z.dtype, num_envs=tool_z.shape[0])
    if bowl_pos is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    rim_z = bowl_pos[:, 2] + float(rim_height)
    threshold = rim_z + float(hover_z)
    excess = torch.clamp(tool_z - threshold, min=0.0)
    scale = max(float(hover_z), 1.0e-6)
    penalty = (excess / scale) ** 2

    inside, _, _ = _inside_bowl_factor(
        env=env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        bowl_radius=bowl_radius,
        radius_scale_start=radius_scale_start,
        radius_scale_end=radius_scale_end,
        radius_ramp_steps=radius_ramp_steps,
    )
    penalty = penalty * inside
    # Command-Z gate: only apply hover penalty when the command expects insertion (des_z <= threshold).
    cmd_term = env.command_manager.get_term(command_name)
    pose_b = getattr(cmd_term, "pose_command_b", None)
    if pose_b is None:
        pose_b = getattr(cmd_term, "command", None)
    if torch.is_tensor(pose_b):
        root_pos_w = robot.data.root_pos_w
        root_quat_w = robot.data.root_quat_w
        des_pos_w = root_pos_w + math_utils.quat_apply(root_quat_w, pose_b[:, :3])
        des_z = des_pos_w[:, 2].to(dtype=penalty.dtype)
        penalty = penalty * (des_z <= threshold).to(dtype=penalty.dtype)
    if clip_max is not None and float(clip_max) > 0.0:
        penalty = torch.clamp(penalty, max=float(clip_max))

    if waypoint_idx is not None:
        cmd_term = env.command_manager.get_term(command_name)
        idx = getattr(cmd_term, "waypoint_idx", None)
        if idx is None:
            metrics = getattr(cmd_term, "metrics", None)
            if isinstance(metrics, dict):
                idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            penalty = penalty * (idx == int(waypoint_idx)).float()

    return penalty.to(dtype=torch.float32)


def waypoint_advance_bonus(env, command_name: str):
    """Reward a single-step bonus when the waypoint index advances."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if isinstance(metrics, dict):
        advance = metrics.get("advance", None)
        if advance is not None:
            return advance.float() if torch.is_tensor(advance) else torch.as_tensor(advance, device=env.device, dtype=torch.float32)
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)


def waypoint_tool_dist_reward(env, command_name: str, dist_scale: float = 0.05, waypoint_idx: int | None = None):
    """Reward being close to the current waypoint goal (optionally gated to a specific waypoint index)."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)

    dist = None
    idx = None
    if isinstance(metrics, dict):
        dist = metrics.get("tool_dist_to_wp", None)
        if dist is None:
            dist = metrics.get("dist_to_wp", None)
        idx = metrics.get("waypoint_idx", None)
    if idx is None:
        idx = getattr(cmd_term, "waypoint_idx", None)

    if not torch.is_tensor(dist):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    dist = dist.to(device=env.device, dtype=torch.float32)
    if dist.shape != (env.num_envs,):
        dist = dist.reshape(-1)
        if dist.shape[0] != env.num_envs:
            return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    scale = float(dist_scale) if float(dist_scale) > 0.0 else 0.05
    reward = torch.exp(-((dist / scale) ** 2))

    if waypoint_idx is not None and idx is not None:
        if not torch.is_tensor(idx):
            idx = torch.as_tensor(idx, device=env.device)
        idx = idx.to(device=env.device, dtype=torch.long)
        if idx.shape == (env.num_envs,):
            reward = reward * (idx == int(waypoint_idx)).to(dtype=reward.dtype)
    return reward.to(dtype=torch.float32)


@configclass
class RM65ReachEnvCfg(ReachEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # ==========================================================
        # Reachability tuning knobs (keep joint2 away from soft limits)
        # You can override these without editing code:
        #   RM65_TUNE_BOWL_DX/DY/DZ, RM65_TUNE_MOUTH_DX/DY/DZ,
        #   RM65_TUNE_SCOOP_TILT_DEG
        # Scene overrides (JSON/YAML):
        #   RM65_SCENE_CFG=/path/to/scene.json
        #   (when set, file values take precedence; tune offsets apply only if a field is omitted)
        # ==========================================================
        BOWL_DX = _env_float("RM65_TUNE_BOWL_DX", 0.03)
        BOWL_DY = _env_float("RM65_TUNE_BOWL_DY", 0.03)
        BOWL_DZ = _env_float("RM65_TUNE_BOWL_DZ", 0.03)
        MOUTH_DX = _env_float("RM65_TUNE_MOUTH_DX", 0.02)
        MOUTH_DY = _env_float("RM65_TUNE_MOUTH_DY", 0.00)
        MOUTH_DZ = _env_float("RM65_TUNE_MOUTH_DZ", 0.03)
        scene_yaw_deg = _env_float("RM65_SCENE_YAW_DEG", 0.0)
        soft_limit_factor = _env_float("RM65_SOFT_LIMIT_FACTOR", 1.0)
        joint2_min_rad = _env_float("RM65_J2_MIN_RAD", -0.30)
        joint2_hold_weight = _env_float("RM65_J2_HOLD_WEIGHT", -0.5)
        joint2_guard_progress = _env_float("RM65_J2_GUARD_PROGRESS", 0.9)
        scoop_posture_weight = _env_float("RM65_SCOOP_POSTURE_WEIGHT", -0.6)
        scoop_posture_clip_max = _env_float("RM65_SCOOP_POSTURE_CLIP_MAX", 1.0)
        scoop_joint2_min = _env_float("RM65_SCOOP_J2_MIN_RAD", -0.55)
        scoop_joint3_max = _env_float("RM65_SCOOP_J3_MAX_RAD", 0.6)
        scoop_bowl_radius = _env_float("RM65_SCOOP_BOWL_RADIUS_M", 0.06)
        scoop_bowl_rim_height = _env_float("RM65_SCOOP_BOWL_RIM_HEIGHT_M", 0.085)
        scoop_bowl_z_margin = _env_float("RM65_SCOOP_BOWL_Z_MARGIN_M", 0.05)
        scoop_disable_z_limit = _env_flag("RM65_SCOOP_DISABLE_Z_LIMIT", True)
        scoop_joint3_mode = os.getenv("RM65_SCOOP_J3_MODE", "min")
        scoop_joint3_down_thresh = _env_float("RM65_SCOOP_J3_DOWN_THRESH_RAD", 0.1)
        scoop_joint2_up_gain = _env_float("RM65_SCOOP_J2_UP_GAIN", 1.0)
        scoop_posture_reward_weight = _env_float("RM65_SCOOP_POSTURE_REWARD_WEIGHT", 0.4)
        # Keep waypoint-hold success mild; the main objective is scooping particles, not just reaching wp1.
        scoop_success_bonus_weight = _env_float("RM65_SCOOP_SUCCESS_BONUS", 0.5)
        # In semantic scooping, distance-to-path alone encourages "hovering on a good spot" without sweeping.
        # Prefer rewarding *progress* along the path, shaped by path distance.
        # Aggressive: stronger sweep/lift progress shaping once insertion is achieved.
        scoop_path_progress_weight = _env_float("RM65_SCOOP_PATH_PROGRESS_WEIGHT", 8.0)
        scoop_path_dist_weight = _env_float("RM65_SCOOP_PATH_DIST_WEIGHT", 0.0)
        scoop_path_dist_std = _env_float("RM65_SCOOP_PATH_DIST_STD", 0.08)
        scoop_goal_dist_weight = _env_float("RM65_SCOOP_GOAL_DIST_WEIGHT", 0.0)
        scoop_goal_dist_std = _env_float("RM65_SCOOP_GOAL_DIST_STD", 0.20)
        scoop_tool_align_weight = _env_float("RM65_SCOOP_TOOL_ALIGN_WEIGHT", 0.0)
        scoop_tool_align_std_deg = _env_float("RM65_SCOOP_TOOL_ALIGN_STD_DEG", 20.0)
        scoop_tool_z_align_weight = _env_float("RM65_SCOOP_TOOL_Z_WEIGHT", 0.0)
        scoop_tool_x_align_weight = _env_float("RM65_SCOOP_TOOL_X_WEIGHT", 0.0)
        scoop_depth_weight = _env_float("RM65_SCOOP_DEPTH_WEIGHT", 4.0)
        # Dense depth shaping to reliably push the tool down to the commanded insertion depth (phase 0/1 only).
        scoop_depth_dense_weight = _env_float("RM65_SCOOP_DEPTH_DENSE_WEIGHT", 8.0)
        # Depth-dense phase gating (default: insert+sweep). Set RM65_SCOOP_DEPTH_DENSE_PHASE_MAX=0 to stop
        # rewarding "stay deep" during sweep, which can create a barrier to lifting out of the bowl.
        scoop_depth_dense_phase_min = int(_env_float("RM65_SCOOP_DEPTH_DENSE_PHASE_MIN", 0))
        scoop_depth_dense_phase_max_env = os.getenv("RM65_SCOOP_DEPTH_DENSE_PHASE_MAX")
        if scoop_depth_dense_phase_max_env is None or scoop_depth_dense_phase_max_env.strip() == "":
            scoop_depth_dense_phase_max = 1
        else:
            s = scoop_depth_dense_phase_max_env.strip().lower()
            if s in ("none", "off"):
                scoop_depth_dense_phase_max = None
            else:
                scoop_depth_dense_phase_max = int(float(scoop_depth_dense_phase_max_env))
        scoop_depth_target = _env_float("RM65_SCOOP_DEPTH_TARGET_M", 0.05)
        scoop_depth_band = _env_float("RM65_SCOOP_DEPTH_BAND_M", 0.03)
        # From-scratch: do not hard-gate depth reward by path progress (the policy needs a signal to insert first).
        scoop_depth_progress_min = _env_float("RM65_SCOOP_DEPTH_PROGRESS_MIN", 0.0)
        # Depth is already phase-gated by inside-bowl + depth itself; keep command-distance gating OFF by default.
        scoop_depth_gate_dist = _env_float("RM65_SCOOP_DEPTH_GATE_DIST_M", 0.0)
        scoop_depth_gate_band = _env_float("RM65_SCOOP_DEPTH_GATE_BAND_M", 0.15)
        scoop_depth_ramp_steps = int(_env_float("RM65_SCOOP_DEPTH_RAMP_STEPS", 20000))
        scoop_enter_weight = _env_float("RM65_SCOOP_ENTER_WEIGHT", 4.0)
        # Aggressive: only pay "enter" once meaningfully inserted below the rim (avoids rim-hover local optima).
        scoop_enter_depth_min = _env_float("RM65_SCOOP_ENTER_DEPTH_MIN_M", 0.02)
        scoop_enter_z_min_offset = _env_float("RM65_SCOOP_ENTER_Z_MIN_OFFSET_M", -0.02)
        scoop_enter_z_min_band = _env_float("RM65_SCOOP_ENTER_Z_MIN_BAND_M", 0.08)
        # Aggressive: explicit insert-phase progress delta reward (phase==0 only).
        scoop_insert_progress_weight = _env_float("RM65_SCOOP_INSERT_PROGRESS_WEIGHT", 12.0)
        scoop_lift_weight = _env_float("RM65_SCOOP_LIFT_WEIGHT", 4.0)
        scoop_lift_margin = _env_float("RM65_SCOOP_LIFT_MARGIN_M", 0.01)
        scoop_lift_band = _env_float("RM65_SCOOP_LIFT_BAND_M", 0.03)
        scoop_lift_sweep_gate_start = _env_float("RM65_SCOOP_LIFT_SWEEP_GATE_START", 0.8)
        scoop_lift_sweep_gate_band = _env_float("RM65_SCOOP_LIFT_SWEEP_GATE_BAND", 0.15)
        scoop_lift_particle_gate_min_ratio = _env_float("RM65_SCOOP_LIFT_PARTICLE_GATE_MIN_RATIO", 0.0)
        scoop_lift_particle_gate_band = _env_float("RM65_SCOOP_LIFT_PARTICLE_GATE_BAND", 0.1)
        # Particle-modulation curriculum for lift shaping: start with particles ignored (mod=1),
        # then ramp toward hard particle gating (mod=0).
        scoop_lift_particle_mod_start = _env_float("RM65_SCOOP_LIFT_PARTICLE_MOD_START", 1.0)
        scoop_lift_particle_mod_end = _env_float("RM65_SCOOP_LIFT_PARTICLE_MOD_END", 0.0)
        scoop_lift_particle_mod_ramp_steps = int(_env_float("RM65_SCOOP_LIFT_PARTICLE_MOD_RAMP_STEPS", 80_000))
        scoop_lift_particle_mod_start = float(min(max(scoop_lift_particle_mod_start, 0.0), 1.0))
        scoop_lift_particle_mod_end = float(min(max(scoop_lift_particle_mod_end, 0.0), 1.0))
        scoop_lift_particle_mod_ramp_steps = max(int(scoop_lift_particle_mod_ramp_steps), 0)
        scoop_out_penalty_weight = _env_float("RM65_SCOOP_OUT_PENALTY_WEIGHT", -8.0)
        scoop_out_penalty_pow = _env_float("RM65_SCOOP_OUT_PENALTY_POW", 2.0)
        # Start at 0 to avoid early "penalty walls" before the policy can reliably enter the bowl region.
        scoop_out_penalty_scale_start = _env_float("RM65_SCOOP_OUT_PENALTY_SCALE_START", 0.0)
        # Keep the outside penalty mild for longer by default (units: common_step_counter).
        scoop_out_penalty_ramp_steps = int(_env_float("RM65_SCOOP_OUT_PENALTY_RAMP_STEPS", 80_000))
        # Apply outside-bowl penalty only in near-field by default, to avoid dominating early learning
        # when the tool is far from the waypoint/target. Set <=0 to disable gating.
        scoop_out_penalty_gate_dist = _env_float("RM65_SCOOP_OUT_PENALTY_GATE_DIST_M", 0.3)
        scoop_out_penalty_gate_band = _env_float("RM65_SCOOP_OUT_PENALTY_GATE_BAND_M", 0.08)
        scoop_out_penalty_clip_max = _env_float("RM65_SCOOP_OUT_PENALTY_CLIP_MAX", 0.3)
        # Coarse-to-fine "inside bowl" factor: start with a large effective radius to make enter/path shaping
        # learnable from scratch, then slowly shrink back to the physical bowl radius (units: common_step_counter).
        scoop_enter_radius_start = _env_float("RM65_SCOOP_ENTER_RADIUS_START", 5.0)
        scoop_enter_radius_end = _env_float("RM65_SCOOP_ENTER_RADIUS_END", 1.0)
        scoop_enter_radius_ramp_steps = int(_env_float("RM65_SCOOP_ENTER_RADIUS_RAMP_STEPS", 80_000))
        # Radius scale used for *scoop phase* gates (depth/sweep/lift/particles). Keep this close to the true bowl
        # radius to avoid rewarding "progress" while far away (projection artifacts) early in training.
        scoop_phase_radius_scale = _env_float("RM65_SCOOP_PHASE_RADIUS_SCALE", 1.3)
        scoop_hover_penalty_weight = _env_float("RM65_SCOOP_HOVER_PENALTY_WEIGHT", -1.0)
        scoop_hover_z = _env_float("RM65_SCOOP_HOVER_Z_M", 0.01)
        scoop_hover_penalty_clip_max = _env_float("RM65_SCOOP_HOVER_PENALTY_CLIP_MAX", 2.0)
        scoop_spill_weight = _env_float("RM65_SCOOP_SPILL_WEIGHT", 0.0)
        scoop_spill_cos_thresh = _env_float("RM65_SCOOP_SPILL_COS_THRESH", 0.7)
        scoop_spill_progress_min = _env_float("RM65_SCOOP_SPILL_PROGRESS_MIN", 0.2)
        scoop_bowl_radius_weight = _env_float("RM65_SCOOP_BOWL_RADIUS_WEIGHT", 0.0)
        scoop_bowl_radius_margin = _env_float("RM65_SCOOP_BOWL_RADIUS_MARGIN_M", 0.0)
        scoop_bowl_radius_progress_min = _env_float("RM65_SCOOP_BOWL_RADIUS_PROGRESS_MIN", 0.2)
        food_enable = _env_flag("RM65_FOOD_ENABLE", True)
        # PhysX particle systems/sets need to exist before simulation starts; otherwise the USD prims can be
        # authored successfully but the backend never simulates them. Keep an opt-out for old behavior.
        food_prestartup_authoring = _env_flag("RM65_FOOD_PRESTARTUP_AUTHORING", True)
        food_particle_count = int(_env_float("RM65_FOOD_PARTICLE_COUNT", 800))
        # Default particle spacing (visual/physical grain size). 5mm spheres are visually very large for the
        # RM65 spoon/bowl scale; use a smaller default and allow overriding via env var.
        food_particle_spacing = _env_float("RM65_FOOD_PARTICLE_SPACING_M", 0.003)
        food_fill_radius_ratio = _env_float("RM65_FOOD_FILL_RADIUS_RATIO", 0.9)
        food_fill_z_min = _env_float("RM65_FOOD_FILL_Z_MIN", 0.03)
        food_fill_z_max = _env_float("RM65_FOOD_FILL_Z_MAX", 0.08)
        food_fluid = _env_flag("RM65_FOOD_FLUID", True)
        food_particle_mass = _env_float("RM65_FOOD_PARTICLE_MASS", 0.0)
        food_particle_density = _env_float("RM65_FOOD_PARTICLE_DENSITY", 1000.0)
        if food_particle_mass <= 0.0:
            food_particle_mass = float(food_particle_density) * float(food_particle_spacing) ** 3
            food_particle_mass = max(food_particle_mass, 1.0e-8)
        food_solver_iters = int(_env_float("RM65_FOOD_SOLVER_ITERS", 4))
        food_max_neighborhood = int(_env_float("RM65_FOOD_MAX_NEIGHBORHOOD", 96))
        # Particle material: slightly higher friction/cohesion improves retention in the spoon bowl.
        # Keep these moderate to avoid overly "sticky" fluids.
        food_pbd_friction = _env_float("RM65_FOOD_PBD_FRICTION", 0.6)
        food_pbd_viscosity = _env_float("RM65_FOOD_PBD_VISCOSITY", 0.0005)
        food_pbd_surface_tension = _env_float("RM65_FOOD_PBD_SURFACE_TENSION", 0.05)
        food_pbd_cohesion = _env_float("RM65_FOOD_PBD_COHESION", 0.05)
        food_pbd_damping = _env_float("RM65_FOOD_PBD_DAMPING", 0.03)
        food_seed = int(_env_float("RM65_FOOD_SEED", 0))
        food_reward_weight = _env_float("RM65_FOOD_IN_SPOON_WEIGHT", 30.0)
        food_spill_weight = _env_float("RM65_FOOD_SPILL_WEIGHT", -1.0)
        # Keep at 0 by default; phase gating is handled by continuous distance/depth/lift gates.
        food_reward_progress_min = _env_float("RM65_FOOD_REWARD_PROGRESS_MIN", 0.0)
        food_reward_every = max(1, int(_env_float("RM65_FOOD_REWARD_EVERY", 1)))
        food_reward_norm_count = int(_env_float("RM65_FOOD_REWARD_NORM_COUNT", 200))
        food_ramp_steps = int(_env_float("RM65_FOOD_RAMP_STEPS", 20000))
        # Particle shaping: delta capture + retain/loss after lift.
        food_capture_delta_weight = _env_float("RM65_FOOD_CAPTURE_DELTA_WEIGHT", food_reward_weight)
        food_retain_weight = _env_float("RM65_FOOD_RETAIN_WEIGHT", 16.0)
        # Dense "carry" shaping: reward holding particles while lifting upwards.
        food_carry_weight = _env_float("RM65_FOOD_CARRY_WEIGHT", float(food_retain_weight))
        food_carry_start_below_rim = _env_float("RM65_FOOD_CARRY_START_BELOW_RIM_M", 0.03)
        food_carry_band = _env_float("RM65_FOOD_CARRY_BAND_M", 0.05)
        food_carry_sweep_gate_start = _env_float("RM65_FOOD_CARRY_SWEEP_GATE_START", 0.35)
        food_carry_sweep_gate_band = _env_float("RM65_FOOD_CARRY_SWEEP_GATE_BAND", 0.2)
        food_loss_weight = _env_float("RM65_FOOD_LOSS_WEIGHT", food_spill_weight)
        # Which waypoint to apply transport-time particle shaping (carry/retain/spill).
        # Use "none" to enable across all waypoints once the scoop gates are satisfied.
        food_transport_wp_raw = os.getenv("RM65_FOOD_TRANSPORT_WAYPOINT_IDX", "1").strip()
        if food_transport_wp_raw.lower() in ("none", "off", ""):
            food_transport_waypoint_idx = None
        else:
            try:
                food_transport_waypoint_idx = int(food_transport_wp_raw)
            except Exception:
                food_transport_waypoint_idx = 1
        # Coarse-to-fine spoon box used for particle counting (scale in tool-local coordinates).
        food_box_scale_start = _env_float("RM65_FOOD_BOX_SCALE_START", 4.0)
        food_box_scale_end = _env_float("RM65_FOOD_BOX_SCALE_END", 1.0)
        food_box_scale_ramp_steps = int(_env_float("RM65_FOOD_BOX_SCALE_RAMP_STEPS", 160_000))
        food_capture_progress_start = _env_float("RM65_FOOD_CAPTURE_PROGRESS_START", 0.0)
        food_capture_progress_end = _env_float("RM65_FOOD_CAPTURE_PROGRESS_END", 0.30)
        food_capture_progress_band = _env_float("RM65_FOOD_CAPTURE_PROGRESS_BAND", 0.10)
        food_capture_progress_ramp_steps = int(
            _env_float("RM65_FOOD_CAPTURE_PROGRESS_RAMP_STEPS", float(food_box_scale_ramp_steps))
        )
        # Phase gates for particle rewards.
        # The "near-command" gate is intentionally OFF by default: we want particles to be learnable even before
        # the policy becomes a precise pose tracker. Depth/inside/progress gates already define the scoop phase.
        food_gate_dist = _env_float("RM65_FOOD_GATE_DIST_M", 0.0)
        food_gate_band = _env_float("RM65_FOOD_GATE_BAND_M", 0.20)
        food_inside_scale = _env_float("RM65_FOOD_INSIDE_SCALE", 1.5)
        food_lift_margin = _env_float("RM65_FOOD_LIFT_MARGIN_M", 0.01)
        # By default, make carry shaping learnable by starting slightly below the rim.
        # To align carry gating with the rim-gated retain objective, set:
        #   RM65_FOOD_CARRY_ALIGN_WITH_RETAIN_GATE=1
        try:
            align_env = os.getenv("RM65_FOOD_CARRY_ALIGN_WITH_RETAIN_GATE", "0").strip().lower()
            if align_env in ("1", "true", "yes", "on"):
                # Negative => gate starts above the rim (see `food_carry_reward_gated`).
                food_carry_start_below_rim = -float(food_lift_margin)
        except Exception:
            pass
        food_lift_band = _env_float("RM65_FOOD_LIFT_BAND_M", 0.03)
        food_progress_gate_start = _env_float("RM65_FOOD_PROGRESS_GATE_START", 0.15)
        food_progress_gate_band = _env_float("RM65_FOOD_PROGRESS_GATE_BAND", 0.2)
        # Hard requirement: suppress *all* particle rewards/penalties until the policy has actually swept.
        food_require_sweep_min_progress = _env_float("RM65_FOOD_REQUIRE_SWEEP_MIN_PROGRESS", 0.0)
        food_require_sweep_band = _env_float("RM65_FOOD_REQUIRE_SWEEP_BAND", 0.05)
        physx_static_friction = _env_float("RM65_PHYSX_STATIC_FRICTION", 0.8)
        physx_dynamic_friction = _env_float("RM65_PHYSX_DYNAMIC_FRICTION", 0.6)
        physx_restitution = _env_float("RM65_PHYSX_RESTITUTION", 0.0)
        physx_friction_mode = os.getenv("RM65_PHYSX_FRICTION_COMBINE", "max").strip().lower()

        # Dense progress shaping towards the commanded waypoint.
        # This helps early exploration when far from the waypoint. Set to 0 to disable.
        reach_progress_weight = _env_float("RM65_REACH_PROGRESS_WEIGHT", 10.0)
        # Slightly larger step cap + signed variant helps avoid "wander then stall" from scratch.
        reach_progress_delta_max = _env_float("RM65_REACH_PROGRESS_DELTA_MAX_M", 0.04)
        reach_progress_signed = _env_flag("RM65_REACH_PROGRESS_SIGNED", True)
        reach_progress_wp_raw = os.getenv("RM65_REACH_PROGRESS_WAYPOINT_IDX", "1").strip()
        if reach_progress_wp_raw.lower() in ("none", "off", ""):
            reach_progress_waypoint_idx = None
        else:
            try:
                reach_progress_waypoint_idx = int(reach_progress_wp_raw)
            except Exception:
                reach_progress_waypoint_idx = 1
        physx_restitution_mode = os.getenv("RM65_PHYSX_RESTITUTION_COMBINE", "min").strip().lower()
        spoon_mesh_default = "/World/envs/env_0/Robot/Link6/ee_tool/geometry/mesh"
        # Particle counting region mode:
        # - box (default): tool-local AABB (optionally auto-derived from spoon mesh).
        # - cavity_sdf: tool-local SDF query against a pre-baked cavity volume proxy (method-3).
        food_spoon_count_mode = os.getenv("RM65_FOOD_SPOON_COUNT_MODE", "box").strip().lower()
        # Default to an authored bowl-local box for stable zero-action evaluation. Auto mesh-derived boxes can be
        # brittle (wrong axis/center) and yield 0 even when particles are visibly inside the spoon.
        food_spoon_box_mode = os.getenv("RM65_FOOD_SPOON_BOX_MODE", "bowl").strip().lower()
        legacy_x_min = _env_float("RM65_FOOD_SPOON_X_MIN", -0.03)
        legacy_x_max = _env_float("RM65_FOOD_SPOON_X_MAX", 0.09)
        legacy_y_half = _env_float("RM65_FOOD_SPOON_Y_HALF", 0.03)
        legacy_z_min = _env_float("RM65_FOOD_SPOON_Z_MIN", -0.02)
        legacy_z_max = _env_float("RM65_FOOD_SPOON_Z_MAX", 0.03)
        bowl_center_x = _env_float("RM65_FOOD_SPOON_BOWL_CENTER_X", 0.025)
        bowl_center_z = _env_float("RM65_FOOD_SPOON_BOWL_CENTER_Z", 0.0)
        bowl_len = _env_float("RM65_FOOD_SPOON_BOWL_LEN", 0.06)
        bowl_width = _env_float("RM65_FOOD_SPOON_BOWL_WIDTH", 0.035)
        bowl_height = _env_float("RM65_FOOD_SPOON_BOWL_HEIGHT", 0.025)
        bowl_x_min = bowl_center_x - 0.5 * bowl_len
        bowl_x_max = bowl_center_x + 0.5 * bowl_len
        bowl_y_half = 0.5 * bowl_width
        bowl_z_min = bowl_center_z - 0.5 * bowl_height
        bowl_z_max = bowl_center_z + 0.5 * bowl_height

        if food_spoon_count_mode in ("cavity_sdf", "sdf", "sdf_cavity", "cavity"):
            # Method-3: cavity proxy SDF. The SDF is baked in the tool-local frame.
            sdf_default = "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r64.npz"
            sdf_path = os.getenv("RM65_FOOD_CAVITY_SDF_PATH", sdf_default).strip()
            sdf_strict = _env_flag("RM65_FOOD_CAVITY_SDF_STRICT", False)
            thresh_start = _env_float("RM65_FOOD_CAVITY_SDF_THRESH_START_M", 0.0)
            thresh_end = _env_float("RM65_FOOD_CAVITY_SDF_THRESH_END_M", 0.0)
            thresh_ramp_steps = int(
                _env_float("RM65_FOOD_CAVITY_SDF_THRESH_RAMP_STEPS", float(food_box_scale_ramp_steps))
            )
            # Optional strict-inside margin: require particle centers to be deeper inside by |margin| meters.
            # - If set, effective threshold = threshold - margin (so margin>0 makes it stricter / more negative).
            # - For a "particle radius" margin, set `RM65_FOOD_CAVITY_SDF_MARGIN_PARTICLE_RAD=1`.
            margin_env = os.getenv("RM65_FOOD_CAVITY_SDF_MARGIN_M", "").strip()
            if margin_env:
                try:
                    thresh_margin = float(margin_env)
                except Exception:
                    thresh_margin = 0.0
            elif _env_flag("RM65_FOOD_CAVITY_SDF_MARGIN_PARTICLE_RAD", False):
                thresh_margin = 0.5 * float(food_particle_spacing)
            else:
                thresh_margin = 0.0
            fill_value = _env_float("RM65_FOOD_CAVITY_SDF_FILL_VALUE", 1.0)
            # NOTE:
            # The baked cavity SDF volume is authored in the spoon mesh prim frame
            # (`/Robot/Link6/ee_tool/geometry/mesh`). Runtime particle counting queries the SDF in the tool-body
            # frame (`spoon_tip`), so we need a fixed tool->SDF transform:
            #   p_sdf = quat_apply(rot_wxyz, p_tool - offset_xyz)
            #
            # These defaults are computed for the shipped RM65 spoon asset using:
            #   `scripts/compute_rm65_cavity_sdf_alignment.py --print-export`
            # If you swap the tool asset or re-bake the SDF in a different frame, override via env vars.
            # NOTE: Current shipped RM65 spoon tool has (nearly) identical orientation between `spoon_tip` and the
            # cavity SDF frame (authored in `/Robot/Link6/ee_tool/geometry/mesh`), so the default rotation is
            # identity. Keep env-var overrides for custom tools / re-baked assets.
            off_x = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_X_M", 0.00377901783)
            off_y = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_Y_M", 0.00092089409)
            off_z = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_Z_M", -0.000339361402)
            rot_w = _env_float("RM65_FOOD_CAVITY_SDF_ROT_W", 1.0)
            rot_x = _env_float("RM65_FOOD_CAVITY_SDF_ROT_X", 0.0)
            rot_y = _env_float("RM65_FOOD_CAVITY_SDF_ROT_Y", 0.0)
            rot_z = _env_float("RM65_FOOD_CAVITY_SDF_ROT_Z", 0.0)
            food_spoon_box = {
                "mode": "cavity_sdf",
                "sdf_path": sdf_path,
                "strict": bool(sdf_strict),
                "threshold_start": float(thresh_start),
                "threshold_end": float(thresh_end),
                "threshold_ramp_steps": int(thresh_ramp_steps),
                "threshold_margin": float(thresh_margin),
                "fill_value": float(fill_value),
                "offset": (float(off_x), float(off_y), float(off_z)),
                "rot_wxyz": (float(rot_w), float(rot_x), float(rot_y), float(rot_z)),
                # Safe fallback in case the SDF file is missing.
                "fallback": (bowl_x_min, bowl_x_max, bowl_y_half, bowl_z_min, bowl_z_max),
            }
        elif food_spoon_box_mode in ("auto", "mesh", "auto_mesh"):
            # The tool mesh includes the mount/handle; shrink the auto-derived box so it approximates
            # the actual spoon bowl (cavity) rather than the full tool extents.
            auto_ratio = _env_float("RM65_FOOD_SPOON_AUTO_RATIO", 0.40)
            auto_pad = _env_float("RM65_FOOD_SPOON_AUTO_PAD_M", 0.003)
            auto_yz_ratio = _env_float("RM65_FOOD_SPOON_AUTO_YZ_RATIO", 0.40)
            auto_prefer_default = spoon_mesh_default
            auto_prefer = os.getenv("RM65_FOOD_SPOON_AUTO_PRIM", auto_prefer_default).strip() or None
            food_spoon_box = {
                "mode": "auto",
                "ratio": float(auto_ratio),
                "pad": float(auto_pad),
                "yz_ratio": float(auto_yz_ratio),
                "prefer": auto_prefer,
                "fallback": (bowl_x_min, bowl_x_max, bowl_y_half, bowl_z_min, bowl_z_max),
            }
        elif food_spoon_box_mode in ("bowl", "bowl_box", "bowl_only"):
            food_spoon_box = (bowl_x_min, bowl_x_max, bowl_y_half, bowl_z_min, bowl_z_max)
        else:
            food_spoon_box = (legacy_x_min, legacy_x_max, legacy_y_half, legacy_z_min, legacy_z_max)
        self._food_enable = bool(food_enable)
        self._food_particle_count = int(food_particle_count)
        self._food_fill_z_min = float(food_fill_z_min)
        self._food_fill_z_max = float(food_fill_z_max)
        self._food_spoon_box = food_spoon_box
        self._food_reward_every = int(food_reward_every)
        self._food_reward_norm_count = int(food_reward_norm_count)
        self._scoop_bowl_radius = float(scoop_bowl_radius)
        joint5_limit_expand = _env_float("RM65_J5_LIMIT_EXPAND_RAD", 0.12)
        force_lock = os.getenv("RM65_FORCE_LOCK_WAYPOINT", "1").strip().lower() not in ("0", "false", "no", "off")
        # NOTE: keep this independent from waypoint locking; starting far away makes scoop-only learning brittle.
        photo_start = _env_flag("RM65_PHOTO_START", False)
        scene_cfg_path = os.getenv("RM65_SCENE_CFG", "").strip()
        if not scene_cfg_path:
            scene_cfg_candidates = [
                REPO_ROOT
                / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/feed/config/rm65/scene_cfg_tuned_latest.json",
                REPO_ROOT
                / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/feed/config/rm65/scene_cfg.json",
            ]
            for cand in scene_cfg_candidates:
                if cand.exists():
                    scene_cfg_path = str(cand)
                    break
        scene_cfg = None
        scene_cfg_root = None
        if scene_cfg_path:
            scene_cfg = _load_scene_cfg(scene_cfg_path)
            scene_cfg_root = scene_cfg.get("scene", scene_cfg)

        if food_enable and food_prestartup_authoring:
            # Pre-startup USD authoring for the bowl collider and food particle system requires independent env
            # instances. With replicated physics, the authored particle prims can exist in USD while never entering
            # the PhysX backend, which makes the food cloud appear frozen.
            self.scene.replicate_physics = False

        # Isaac Lab defaults (fastest): Fabric + GPU PhysX.
        #
        # For particle debugging/verification it is sometimes useful to disable either so that
        # `UsdGeom.Points.points` readback reflects the live simulation (for example when relying
        # on `--/physics/updateParticlesToUsd=true`).
        self.sim.use_fabric = _env_flag("RM65_SIM_USE_FABRIC", True)
        self.sim.physx.use_gpu = _env_flag("RM65_PHYSX_USE_GPU", True)
        if physx_friction_mode not in ("average", "min", "multiply", "max"):
            physx_friction_mode = "max"
        if physx_restitution_mode not in ("average", "min", "multiply", "max"):
            physx_restitution_mode = "min"
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            static_friction=float(physx_static_friction),
            dynamic_friction=float(physx_dynamic_friction),
            restitution=float(physx_restitution),
            friction_combine_mode=physx_friction_mode,
            restitution_combine_mode=physx_restitution_mode,
        )
        # PhysX GPU buffers for large num_envs + particles.
        self.sim.physx.gpu_found_lost_pairs_capacity = int(_env_float("RM65_PHYSX_GPU_FOUND_LOST_PAIRS", 2**23))
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = int(
            _env_float(
                "RM65_PHYSX_GPU_FOUND_LOST_AGGREGATE_PAIRS",
                float(getattr(self.sim.physx, "gpu_found_lost_aggregate_pairs_capacity", 2**25)),
            )
        )
        self.sim.physx.gpu_total_aggregate_pairs_capacity = int(
            _env_float(
                "RM65_PHYSX_GPU_TOTAL_AGGREGATE_PAIRS",
                float(getattr(self.sim.physx, "gpu_total_aggregate_pairs_capacity", 2**21)),
            )
        )
        self.sim.physx.gpu_max_rigid_contact_count = int(
            _env_float(
                "RM65_PHYSX_GPU_MAX_RIGID_CONTACT_COUNT",
                float(getattr(self.sim.physx, "gpu_max_rigid_contact_count", 2**23)),
            )
        )
        self.sim.physx.gpu_max_rigid_patch_count = int(
            _env_float(
                "RM65_PHYSX_GPU_MAX_RIGID_PATCH_COUNT",
                float(getattr(self.sim.physx, "gpu_max_rigid_patch_count", 5 * 2**15)),
            )
        )
        self.sim.physx.gpu_max_particle_contacts = int(
            _env_float(
                "RM65_PHYSX_GPU_MAX_PARTICLE_CONTACTS",
                float(getattr(self.sim.physx, "gpu_max_particle_contacts", 2**20)),
            )
        )
        self.sim.physx.gpu_collision_stack_size = int(
            _env_float(
                "RM65_PHYSX_GPU_COLLISION_STACK_SIZE",
                float(getattr(self.sim.physx, "gpu_collision_stack_size", 2**26)),
            )
        )
        self.sim.physx.gpu_heap_capacity = int(
            _env_float(
                "RM65_PHYSX_GPU_HEAP_CAPACITY",
                float(getattr(self.sim.physx, "gpu_heap_capacity", 2**26)),
            )
        )
        self.sim.physx.gpu_temp_buffer_capacity = int(
            _env_float(
                "RM65_PHYSX_GPU_TEMP_BUFFER_CAPACITY",
                float(getattr(self.sim.physx, "gpu_temp_buffer_capacity", 2**24)),
            )
        )
        self.sim.device = "cuda:0"

        # ----------------------------
        # Low-level arm servo tuning (B2)
        # ----------------------------
        # Goal: reduce steady-state tracking error under contact / tight configurations.
        # Aggressive-but-stable defaults: needed to reduce the persistent Z "hover" offset in scoop insertion
        # without destabilizing the IK/actuator loop.
        # Defaults are intentionally higher than the non-PPO env to overcome contact/friction when inserting
        # into the bowl. If you see jitter/instability, lower stiffness first, then effort, and keep damping
        # roughly ~10% of stiffness as a starting point.
        arm_effort_limit = _env_float("RM65_ARM_EFFORT_LIMIT", 1000.0)
        arm_stiffness = _env_float("RM65_ARM_STIFFNESS", 4000.0)
        arm_damping = _env_float("RM65_ARM_DAMPING", 400.0)

        self.scene.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(_rm65_preferred_usd_path()),
                activate_contact_sensors=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=int(_env_float("RM65_ARM_SOLVER_POS_ITERS", 16)),
                    solver_velocity_iteration_count=0,
                    fix_root_link=True,
                ),
            ),
            init_state=ArticulationCfg.InitialStateCfg(
                joint_pos={
                    # Non-singular home pose (slight shoulder lift + elbow bend)
                    "joint1": 0.0,
                    "joint2": -0.45,
                    "joint3": 1.0,
                    "joint4": -0.5,
                    # Bias wrist away from limits for waypoint coverage.
                    "joint5": 0.5,
                    "joint6": 0.0,
                },
                pos=(0.0, 0.0, 0.0),
                rot=(1.0, 0.0, 0.0, 0.0),
            ),
            actuators={
                "arm": ImplicitActuatorCfg(
                    joint_names_expr=["joint[1-6]"],
                    effort_limit_sim=float(arm_effort_limit),
                    stiffness=float(arm_stiffness),
                    damping=float(arm_damping),
                ),
            },
            soft_joint_pos_limit_factor=soft_limit_factor,
        )
        if joint5_limit_expand > 0.0:
            self.events.joint5_limit_expand = EventTerm(
                func=mdp.randomize_joint_parameters,
                mode="startup",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=["joint5"]),
                    "operation": "add",
                    "lower_limit_distribution_params": (-joint5_limit_expand, -joint5_limit_expand),
                    "upper_limit_distribution_params": (joint5_limit_expand, joint5_limit_expand),
                },
            )
        food_pbd_params = {}
        if food_pbd_friction >= 0.0:
            food_pbd_params["friction"] = float(food_pbd_friction)
        if food_pbd_viscosity >= 0.0:
            food_pbd_params["viscosity"] = float(food_pbd_viscosity)
        if food_pbd_surface_tension >= 0.0:
            food_pbd_params["surface_tension"] = float(food_pbd_surface_tension)
        if food_pbd_cohesion >= 0.0:
            food_pbd_params["cohesion"] = float(food_pbd_cohesion)
        if food_pbd_damping >= 0.0:
            food_pbd_params["damping"] = float(food_pbd_damping)
        self._food_pbd_params = dict(food_pbd_params)
        food_spoon_box = self._food_spoon_box
        if photo_start:
            j1 = _deg(_env_float("RM65_START_J1_DEG", -25.0))
            j2 = _deg(_env_float("RM65_START_J2_DEG", 30.0))
            j3 = _deg(_env_float("RM65_START_J3_DEG", -60.0))
            j4 = _deg(_env_float("RM65_START_J4_DEG", 15.0))
            j5 = _deg(_env_float("RM65_START_J5_DEG", 45.0))
            j6 = _deg(_env_float("RM65_START_J6_DEG", 0.0))
            self.scene.robot.init_state.joint_pos = {
                "joint1": j1,
                "joint2": j2,
                "joint3": j3,
                "joint4": j4,
                "joint5": j5,
                "joint6": j6,
            }

        # ----------------------------
        # Reset distribution (A3)
        # ----------------------------
        # From-scratch scoop learning is brittle if the robot starts too far from the bowl/entry region.
        # Default to a tighter "offset around nominal" reset when waypoint locking is enabled.
        reset_mode = os.getenv("RM65_RESET_JOINTS_MODE", "offset" if force_lock else "scale").strip().lower()
        if reset_mode in ("offset", "near", "pre_scoop"):
            reset_range = _env_float("RM65_RESET_JOINTS_RANGE_RAD", 0.05 if force_lock else 0.20)
            self.events.reset_robot_joints = EventTerm(
                func=mdp.reset_joints_by_offset,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                    ),
                    "position_range": (-float(reset_range), float(reset_range)),
                    "velocity_range": (0.0, 0.0),
                },
            )
        elif reset_mode in ("scale", "default"):
            # Keep the base behavior but optionally tighten it for scoop-only training.
            scale_lo = _env_float("RM65_RESET_JOINTS_SCALE_LO", 0.90 if force_lock else 0.50)
            scale_hi = _env_float("RM65_RESET_JOINTS_SCALE_HI", 1.10 if force_lock else 1.50)
            self.events.reset_robot_joints.func = mdp.reset_joints_by_scale
            self.events.reset_robot_joints.params["position_range"] = (float(scale_lo), float(scale_hi))
            self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)
        bowl_pos_default = (
            0.446728378534317 + BOWL_DX,
            -0.08924161642789841 + BOWL_DY,
            0.16245827078819275 + BOWL_DZ,
        )
        if photo_start:
            bx = _env_float("RM65_BOWL_X", 0.40)
            by = _env_float("RM65_BOWL_Y", -0.16)
            bz = _env_float("RM65_BOWL_Z", 0.162)
            bowl_pos = (bx, by, bz)
        else:
            bowl_pos = bowl_pos_default
        bowl_rot = (1.0, 0.0, 0.0, 0.0)
        face_scale = 0.003
        face_rot_base = (0.608976, -0.019462, -0.012018, -0.792861)
        # Target mouth point in world coordinates (used by wp2 and eval metrics).
        mouth_world_pos = (
            0.39892640709877014 + MOUTH_DX,
            -0.013288155198097229 + MOUTH_DY,
            0.2042739987373352 + MOUTH_DZ,
        )
        # Align the *visual* face mesh so its mouth/lips roughly coincide with `mouth_world_pos`.
        # This prevents MouthProxy spheres from appearing far away (e.g., inside the bowl) due to a mismatched face pose.
        # NOTE: Values are in the face asset's local coordinates (pre-scale), estimated from the mesh.
        mouth_mesh_local = (-0.8056802, 20.179655, 28.372854)
        face_pos_base = (
            torch.tensor(mouth_world_pos, dtype=torch.float32)
            - math_utils.quat_apply(
                torch.tensor(face_rot_base, dtype=torch.float32),
                torch.tensor(mouth_mesh_local, dtype=torch.float32) * float(face_scale),
            )
        ).tolist()
        face_pos_base = (float(face_pos_base[0]), float(face_pos_base[1]), float(face_pos_base[2]))
        mouth_local_cfg = None
        mouth_local_rot_cfg = None

        if scene_cfg_root is not None:
            scene_yaw_deg = _cfg_float(scene_cfg.get("scene_yaw_deg", scene_yaw_deg), scene_yaw_deg)
            scene_yaw_deg = _cfg_float(scene_cfg_root.get("scene_yaw_deg", scene_yaw_deg), scene_yaw_deg)
            bowl_cfg = scene_cfg_root.get("bowl", {})
            face_cfg = scene_cfg_root.get("face", {})
            mouth_cfg = scene_cfg_root.get("mouth", {})
            bowl_pos = _cfg_vec(bowl_cfg, "pos", 3, default=bowl_pos)
            bowl_rot = _cfg_vec(bowl_cfg, "rot", 4, default=bowl_rot)
            face_pos_base = _cfg_vec(face_cfg, "pos", 3, default=face_pos_base)
            face_rot_base = _cfg_vec(face_cfg, "rot", 4, default=face_rot_base)
            face_scale = _cfg_scale(face_cfg.get("scale", face_scale), face_scale)
            mouth_local_cfg = _cfg_vec(mouth_cfg, "local_pos", 3, default=None)
            mouth_local_rot_cfg = _cfg_vec(mouth_cfg, "local_rot", 4, default=(1.0, 0.0, 0.0, 0.0))

        bowl_pos = _rotate_xy(bowl_pos, scene_yaw_deg)
        try:
            import sys

            scene_cfg_env = os.getenv("RM65_SCENE_CFG", "").strip()
            scene_cfg_source = "env" if scene_cfg_env else "default"
            face_scale_tuple_dbg = (
                face_scale if isinstance(face_scale, tuple) else (face_scale, face_scale, face_scale)
            )
            face_pos_dbg = _rotate_xy(face_pos_base, scene_yaw_deg)
            face_rot_dbg = _quat_mul(_yaw_quat(scene_yaw_deg), face_rot_base)
            print(
                "[RM65 Scene] "
                f"cfg={scene_cfg_path or '<none>'} source={scene_cfg_source} yaw_deg={float(scene_yaw_deg):+.3f} "
                f"bowl.pos=({float(bowl_pos[0]):+.4f},{float(bowl_pos[1]):+.4f},{float(bowl_pos[2]):+.4f}) "
                f"bowl.rot=({float(bowl_rot[0]):+.4f},{float(bowl_rot[1]):+.4f},{float(bowl_rot[2]):+.4f},{float(bowl_rot[3]):+.4f}) "
                f"face.pos=({float(face_pos_dbg[0]):+.4f},{float(face_pos_dbg[1]):+.4f},{float(face_pos_dbg[2]):+.4f}) "
                f"face.rot=({float(face_rot_dbg[0]):+.4f},{float(face_rot_dbg[1]):+.4f},{float(face_rot_dbg[2]):+.4f},{float(face_rot_dbg[3]):+.4f}) "
                f"face.scale=({float(face_scale_tuple_dbg[0]):.6f},{float(face_scale_tuple_dbg[1]):.6f},{float(face_scale_tuple_dbg[2]):.6f})",
                file=sys.stderr,
                flush=True,
            )
        except Exception:
            pass
        self.scene.bowl = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Bowl",
            spawn=sim_utils.UsdFileCfg(
                usd_path="source/isaaclab_assets/data/props/bowl/bowl.usd",
                scale=(0.001, 0.001, 0.001),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.93, 0.93, 0.90),
                    roughness=0.2,
                    metallic=0.0,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=bowl_pos,
                rot=bowl_rot,
            ),
        )
        self.events.bowl_physics_material = EventTerm(
            func=bind_bowl_physics_material,
            mode="startup",
            params={
                "bowl_prim_name": "Bowl",
                "static_friction": float(physx_static_friction),
                "dynamic_friction": float(physx_dynamic_friction),
                "restitution": float(physx_restitution),
                "friction_combine_mode": physx_friction_mode,
                "restitution_combine_mode": physx_restitution_mode,
            },
        )

        # Optional: override bowl mesh collision parameters (SDF/triangleMesh) for more realistic
        # spoon/particle contact. In practice, large SDF margins can create visible "air gaps"
        # where particles appear to float above the bowl surface.
        bowl_collision_mode = os.getenv("RM65_BOWL_COLLISION_MODE", "sdf").strip().lower()
        if bowl_collision_mode not in ("none", "off", "disable"):
            bowl_sdf_resolution = int(_env_float("RM65_BOWL_SDF_RESOLUTION", 256))
            bowl_sdf_subgrid = int(_env_float("RM65_BOWL_SDF_SUBGRID", 6))
            # Default SDF params derived from particle spacing (keeps collision margin closer to particle size).
            default_bowl_margin = 0.002
            default_bowl_band = 0.01
            try:
                default_bowl_margin = max(0.5 * float(food_particle_spacing), 0.001)
                default_bowl_band = max(2.0 * float(food_particle_spacing), 0.005)
            except Exception:
                pass
            bowl_sdf_margin = _env_float("RM65_BOWL_SDF_MARGIN", float(default_bowl_margin))
            bowl_sdf_band = _env_float("RM65_BOWL_SDF_BAND", float(default_bowl_band))

            bowl_contact_offset_raw = os.getenv("RM65_BOWL_CONTACT_OFFSET", "").strip()
            bowl_rest_offset_raw = os.getenv("RM65_BOWL_REST_OFFSET", "").strip()
            bowl_contact_offset_val = float(bowl_contact_offset_raw) if bowl_contact_offset_raw else None
            bowl_rest_offset_val = float(bowl_rest_offset_raw) if bowl_rest_offset_raw else None

            self.events.bowl_mesh_collision = EventTerm(
                func=setup_spoon_mesh_collision,
                mode="prestartup" if (food_enable and food_prestartup_authoring) else "startup",
                params={
                    "mesh_prim_path": "{ENV_REGEX_NS}/Bowl/geometry/mesh",
                    "mode": bowl_collision_mode,
                    "collision_enabled": True,
                    "force_uninstanceable": False,
                    "sdf_resolution": bowl_sdf_resolution,
                    "sdf_subgrid_resolution": bowl_sdf_subgrid,
                    "sdf_narrow_band_thickness": float(bowl_sdf_band),
                    "sdf_margin": float(bowl_sdf_margin),
                    "contact_offset": bowl_contact_offset_val,
                    "rest_offset": bowl_rest_offset_val,
                },
            )
        if food_enable:
            food_params = {
                "enable": food_enable,
                "particle_count": food_particle_count,
                "particle_spacing": food_particle_spacing,
                "fill_radius_ratio": food_fill_radius_ratio,
                "fill_z_min": food_fill_z_min,
                "fill_z_max": food_fill_z_max,
                "fluid": food_fluid,
                "particle_mass": food_particle_mass,
                "density": food_particle_density,
                "solver_position_iterations": food_solver_iters,
                "max_neighborhood": food_max_neighborhood,
                "pbd_params": food_pbd_params,
                "seed": food_seed,
                "bowl_name": "bowl",
                "bowl_radius": scoop_bowl_radius,
            }
            self.events.food_particles_spawn = EventTerm(
                func=spawn_food_particles,
                mode="prestartup" if food_prestartup_authoring else "startup",
                params=food_params,
            )
            self.events.food_particles_reset = EventTerm(
                func=reset_food_particles,
                mode="reset",
                params=food_params,
            )
            # Optional: let particles settle to a stable heap before the rollout begins.
            # NOTE: safe only when resetting all envs at once; the event function will skip otherwise.
            #
            # We default to a short settling phase so particles are not initialized "floating" in the bowl volume.
            # To disable, set RM65_FOOD_SETTLE_STEPS=0.
            if os.getenv("RM65_FOOD_SETTLE_STEPS") is None:
                food_settle_steps = int(_env_float("RM65_FOOD_DEFAULT_SETTLE_STEPS", 240))
            else:
                food_settle_steps = int(_env_float("RM65_FOOD_SETTLE_STEPS", 0))
            if food_settle_steps > 0:
                self.events.food_particles_settle = EventTerm(
                    func=settle_food_particles,
                    mode="reset",
                    params={
                        "steps": int(food_settle_steps),
                        "render": _env_flag("RM65_FOOD_SETTLE_RENDER", False),
                    },
                )
        # NOTE:
        # For PhysX particles, mesh-based collisions (triangle mesh / SDF mesh) on *dynamic* actors can be
        # unreliable depending on the backend (GPU/CPU, cooking, articulation link types). Convex decomposition
        # provides a robust collider representation for the spoon that still approximates concave geometry well
        # enough to retain particles.
        spoon_collision_mode = os.getenv(
            "RM65_SPOON_COLLISION_MODE", "decomp" if food_enable else "none"
        ).strip().lower()
        spoon_collision_bake = _env_flag("RM65_SPOON_COLLISION_BAKE", True)
        spoon_uninstance_default = spoon_collision_mode in (
            "sdf",
            "triangle",
            "trimesh",
            "trianglemesh",
            "decomp",
            "decomposition",
            "convexdecomposition",
            "convex_decomposition",
        )
        spoon_collision_uninstance = _env_flag("RM65_SPOON_COLLISION_UNINSTANCE", spoon_uninstance_default)
        if spoon_collision_mode not in ("none", "off", "disable"):
            spoon_collision_prim = os.getenv("RM65_SPOON_COLLISION_PRIM", "").strip()
            if not spoon_collision_prim:
                spoon_collision_prim = os.getenv("RM65_FOOD_SPOON_AUTO_PRIM", spoon_mesh_default).strip()
            if not spoon_collision_prim:
                spoon_collision_prim = spoon_mesh_default
            spoon_sdf_resolution = int(_env_float("RM65_SPOON_SDF_RESOLUTION", 128))
            spoon_sdf_subgrid = int(_env_float("RM65_SPOON_SDF_SUBGRID", 6))
            spoon_sdf_band = _env_float("RM65_SPOON_SDF_BAND", 0.02)
            spoon_sdf_margin = _env_float("RM65_SPOON_SDF_MARGIN", 0.01)
            is_decomp = spoon_collision_mode in (
                "decomp",
                "decomposition",
                "convexdecomposition",
                "convex_decomposition",
            )
            # Convex-decomposition tuning (applies when RM65_SPOON_COLLISION_MODE=decomp).
            #
            # Defaults are biased toward *robust particle contact* (reduce "tunneling/leaks" through the spoon)
            # at the cost of a slightly heavier cooked collision mesh.
            if is_decomp:
                decomp_hull_vertex_limit = int(_env_float("RM65_SPOON_DECOMP_HULL_VERTEX_LIMIT", 64))
                # omni.convexdecomposition requires hull vertex limit in [8, 64].
                decomp_hull_vertex_limit = max(8, min(64, int(decomp_hull_vertex_limit)))
                decomp_max_convex_hulls = int(_env_float("RM65_SPOON_DECOMP_MAX_HULLS", 64))
                decomp_min_thickness = float(_env_float("RM65_SPOON_DECOMP_MIN_THICKNESS_M", 0.0015))
                decomp_voxel_resolution = int(_env_float("RM65_SPOON_DECOMP_VOXEL_RESOLUTION", 800_000))
                decomp_error_percentage = float(_env_float("RM65_SPOON_DECOMP_ERROR_PCT", 5.0))
                decomp_shrink_wrap = _env_flag("RM65_SPOON_DECOMP_SHRINK_WRAP", True)
            else:
                decomp_hull_vertex_limit = None
                decomp_max_convex_hulls = None
                decomp_min_thickness = None
                decomp_voxel_resolution = None
                decomp_error_percentage = None
                decomp_shrink_wrap = None
            if spoon_collision_bake:
                baked_path = prepare_spoon_collision_usd(
                    str(self.scene.robot.spawn.usd_path),
                    prefer_stage_mesh_path=spoon_collision_prim,
                    mode=spoon_collision_mode,
                    sdf_resolution=spoon_sdf_resolution,
                    sdf_subgrid_resolution=spoon_sdf_subgrid,
                    sdf_narrow_band_thickness=spoon_sdf_band,
                    sdf_margin=spoon_sdf_margin,
                    decomp_hull_vertex_limit=decomp_hull_vertex_limit,
                    decomp_max_convex_hulls=decomp_max_convex_hulls,
                    decomp_min_thickness=decomp_min_thickness,
                    decomp_voxel_resolution=decomp_voxel_resolution,
                    decomp_error_percentage=decomp_error_percentage,
                    decomp_shrink_wrap=decomp_shrink_wrap,
                )
                if baked_path:
                    self.scene.robot.spawn.usd_path = baked_path
                    spoon_collision_mode = "none"
            if spoon_collision_mode not in ("none", "off", "disable"):
                contact_offset_raw = os.getenv("RM65_SPOON_CONTACT_OFFSET", "").strip()
                rest_offset_raw = os.getenv("RM65_SPOON_REST_OFFSET", "").strip()
                contact_offset_val = float(contact_offset_raw) if contact_offset_raw else None
                rest_offset_val = float(rest_offset_raw) if rest_offset_raw else None
                self.events.spoon_mesh_collision = EventTerm(
                    func=setup_spoon_mesh_collision,
                    mode="startup",
                    params={
                        "mesh_prim_path": spoon_collision_prim,
                        "mode": spoon_collision_mode,
                        "collision_enabled": True,
                        "force_uninstanceable": bool(spoon_collision_uninstance),
                        "sdf_resolution": spoon_sdf_resolution,
                        "sdf_subgrid_resolution": spoon_sdf_subgrid,
                        "sdf_narrow_band_thickness": float(spoon_sdf_band),
                        "sdf_margin": float(spoon_sdf_margin),
                        "decomp_hull_vertex_limit": decomp_hull_vertex_limit,
                        "decomp_max_convex_hulls": decomp_max_convex_hulls,
                        "decomp_min_thickness": decomp_min_thickness,
                        "decomp_voxel_resolution": decomp_voxel_resolution,
                        "decomp_error_percentage": decomp_error_percentage,
                        "decomp_shrink_wrap": decomp_shrink_wrap,
                        "contact_offset": contact_offset_val,
                        "rest_offset": rest_offset_val,
                    },
                )
        face_scale_tuple = face_scale if isinstance(face_scale, tuple) else (face_scale, face_scale, face_scale)
        face_visible = _env_flag("RM65_FACE_VISIBLE", True)
        self.scene.face = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Face",
            spawn=sim_utils.UsdFileCfg(
                usd_path="source/isaaclab_assets/data/props/face/face.usd",
                # face asset is authored in meters; keep the small scale so it stays visible in scene
                scale=face_scale_tuple,
                visible=bool(face_visible),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.94, 0.80, 0.72),
                    roughness=0.45,
                    metallic=0.0,
                ),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                # Yawed scene (≈ -14.26 deg) to reduce wrist twist per reachability search.
                pos=_rotate_xy(face_pos_base, scene_yaw_deg),
                rot=_quat_mul(_yaw_quat(scene_yaw_deg), face_rot_base),
            ),
        )
        mouth_follow_face = _env_flag("RM65_MOUTH_FOLLOW_FACE", True)
        if mouth_local_cfg is not None:
            mouth_follow_face = True
        mouth_prim_path = (
            "{ENV_REGEX_NS}/Face/Mouth" if mouth_follow_face else "{ENV_REGEX_NS}/Mouth"
        )
        if mouth_follow_face:
            if mouth_local_cfg is None:
                face_pos_t = torch.tensor(face_pos_base, dtype=torch.float32)
                face_rot_t = torch.tensor(face_rot_base, dtype=torch.float32)
                mouth_world_t = torch.tensor(mouth_world_pos, dtype=torch.float32)
                face_scale_t = torch.tensor(face_scale_tuple, dtype=torch.float32)
                mouth_local_t = math_utils.quat_apply_inverse(face_rot_t, mouth_world_t - face_pos_t) / face_scale_t
                mouth_init_pos = tuple(float(x) for x in mouth_local_t.tolist())
                mouth_init_rot = (1.0, 0.0, 0.0, 0.0)
            else:
                mouth_init_pos = mouth_local_cfg
                mouth_init_rot = mouth_local_rot_cfg or (1.0, 0.0, 0.0, 0.0)
        else:
            mouth_init_pos = _rotate_xy(mouth_world_pos, scene_yaw_deg)
            mouth_init_rot = (0.988997, 0.0, 0.0, -0.147935)
        self.scene.mouth = AssetBaseCfg(
            prim_path=mouth_prim_path,
            spawn=sim_utils.SphereCfg(
                radius=0.005,
                visible=bool(_env_flag("RM65_MOUTH_VISIBLE", True)),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0)),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=mouth_init_pos,
                rot=mouth_init_rot,
            ),
        )

        # Track the spoon tip body; no flange offset needed when targeting spoon_tip.
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = ["spoon_tip"]
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"].body_names = ["spoon_tip"]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ["spoon_tip"]
        # Balance position/attitude. Make weights tunable for fast reward ablations / curricula.
        # Typical reach-only warm-start:
        #   RM65_REACH_ORI_ERR_WEIGHT=0 RM65_REACH_ORI_TANH_WEIGHT=0
        pos_err_weight = _env_float("RM65_REACH_POS_ERR_WEIGHT", -1.0)
        pos_tanh_weight = _env_float("RM65_REACH_POS_TANH_WEIGHT", 0.3)
        pos_tanh_std = _env_float("RM65_REACH_POS_TANH_STD", 0.3)
        ori_err_weight = _env_float("RM65_REACH_ORI_ERR_WEIGHT", -0.7)
        ori_tanh_weight = _env_float("RM65_REACH_ORI_TANH_WEIGHT", 1.5)
        ori_tanh_std = _env_float("RM65_REACH_ORI_TANH_STD", 0.5)
        # Turn on orientation shaping earlier (smoothly) so the policy can satisfy the wp1 ori threshold.
        ori_gate_dist = _env_float("RM65_REACH_ORI_GATE_DIST_M", 0.40)
        ori_gate_band = _env_float("RM65_REACH_ORI_GATE_BAND_M", 0.15)

        self.rewards.end_effector_position_tracking.weight = float(pos_err_weight)
        self.rewards.end_effector_position_tracking_fine_grained.weight = float(pos_tanh_weight)
        self.rewards.end_effector_position_tracking_fine_grained.params["std"] = float(pos_tanh_std)
        self.rewards.end_effector_orientation_tracking.weight = float(ori_err_weight)
        ori_tanh_func = orientation_command_error_tanh
        ori_tanh_params = {
            "asset_cfg": SceneEntityCfg("robot", body_names=["spoon_tip"]),
            "std": float(ori_tanh_std),
            "command_name": "ee_pose",
        }
        if ori_gate_dist is not None and float(ori_gate_dist) > 0.0:
            # Gate orientation terms by distance-to-command to avoid dominating early (far-field) exploration.
            self.rewards.end_effector_orientation_tracking.func = orientation_command_error_gated
            self.rewards.end_effector_orientation_tracking.params["tool_body_name"] = "spoon_tip"
            self.rewards.end_effector_orientation_tracking.params["gate_dist"] = float(ori_gate_dist)
            self.rewards.end_effector_orientation_tracking.params["gate_band"] = float(ori_gate_band)
            ori_tanh_func = orientation_command_error_tanh_gated
            ori_tanh_params["tool_body_name"] = "spoon_tip"
            ori_tanh_params["gate_dist"] = float(ori_gate_dist)
            ori_tanh_params["gate_band"] = float(ori_gate_band)
        self.rewards.end_effector_orientation_tracking_fine_grained = RewTerm(
            func=ori_tanh_func,
            weight=float(ori_tanh_weight),
            params=ori_tanh_params,
        )
        if reach_progress_weight != 0.0:
            self.rewards.reach_progress_delta = RewTerm(
                func=reach_progress_delta_reward,
                weight=reach_progress_weight,
                params={
                    "command_name": "ee_pose",
                    "tool_body_name": "spoon_tip",
                    "delta_max": reach_progress_delta_max,
                    "signed": reach_progress_signed,
                    "waypoint_idx": reach_progress_waypoint_idx,
                },
            )
        # Keep joint2 from dropping too low; encourages wrist to absorb posture changes.
        self.rewards.joint2_height_penalty = RewTerm(
            func=joint_pos_floor_penalty_conditional,
            weight=joint2_hold_weight,
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=["joint2"]),
                "min_angle": joint2_min_rad,
                "command_name": "ee_pose",
                "progress_threshold": joint2_guard_progress,
            },
        )
        bowl_z_margin_cfg = None if scoop_disable_z_limit or scoop_bowl_z_margin < 0.0 else scoop_bowl_z_margin
        if scoop_posture_weight != 0.0:
            self.rewards.scoop_posture_penalty = RewTerm(
                func=scoop_posture_penalty,
                weight=scoop_posture_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    "bowl_rim_height": scoop_bowl_rim_height,
                    "bowl_z_margin": bowl_z_margin_cfg,
                    "depth_target": scoop_depth_target,
                    "clip_max": scoop_posture_clip_max,
                    "joint2_min": scoop_joint2_min,
                    "joint3_max": scoop_joint3_max,
                    "joint3_mode": scoop_joint3_mode,
                    "joint3_down_threshold": scoop_joint3_down_thresh,
                    "joint2_up_gain": scoop_joint2_up_gain,
                    "waypoint_idx": 1,
                },
            )
        if scoop_posture_reward_weight != 0.0:
            self.rewards.scoop_posture_reward = RewTerm(
                func=scoop_posture_reward,
                weight=scoop_posture_reward_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    "bowl_rim_height": scoop_bowl_rim_height,
                    "bowl_z_margin": bowl_z_margin_cfg,
                    "joint2_min": scoop_joint2_min,
                    "joint3_down_threshold": scoop_joint3_down_thresh,
                    "joint3_mode": scoop_joint3_mode,
                    "joint2_up_gain": scoop_joint2_up_gain,
                    "waypoint_idx": 1,
                },
            )
        # Apply a stronger action penalty to reduce jitter while preserving exploration.
        action_rate_weight = _env_float("RM65_ACTION_RATE_WEIGHT", -0.001)
        self.rewards.action_rate.weight = action_rate_weight
        # Keep curriculum penalties mild to avoid destabilizing orientation learning.
        self.curriculum.action_rate.params["weight"] = action_rate_weight
        # Add a sparse success bonus with annealed orientation threshold (2.5 rad -> 0.5 rad).
        self.rewards.success_bonus = RewTerm(
            func=success_bonus,
            weight=10.0,
            params={
                "pos_threshold": 0.08,
                "ori_threshold_start": 2.5,
                "ori_threshold_end": 0.8,
                "anneal_steps": 300_000_000,
                "command_name": "ee_pose",
            },
        )
        if scoop_success_bonus_weight != 0.0:
            self.rewards.scoop_success_bonus = RewTerm(
                func=scoop_success_bonus,
                weight=scoop_success_bonus_weight,
                params={"command_name": "ee_pose", "waypoint_idx": 1},
            )
        if scoop_enter_weight != 0.0:
            self.rewards.scoop_enter = RewTerm(
                func=scoop_enter_reward,
                weight=scoop_enter_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    "rim_height": scoop_bowl_rim_height,
                    "enter_depth_min": scoop_enter_depth_min,
                    "z_min_offset": scoop_enter_z_min_offset,
                    "z_min_band": scoop_enter_z_min_band,
                    "radius_scale_start": scoop_enter_radius_start,
                    "radius_scale_end": scoop_enter_radius_end,
                    "radius_ramp_steps": scoop_enter_radius_ramp_steps,
                    "waypoint_idx": 1,
                },
            )
        if scoop_insert_progress_weight != 0.0:
            self.rewards.scoop_insert_progress = RewTerm(
                func=scoop_insert_progress_reward,
                weight=scoop_insert_progress_weight,
                params={"command_name": "ee_pose", "waypoint_idx": 1},
            )
        if scoop_lift_weight != 0.0:
            self.rewards.scoop_lift_above_rim = RewTerm(
                func=scoop_lift_above_rim_reward,
                weight=scoop_lift_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "rim_height": scoop_bowl_rim_height,
                    "lift_margin": scoop_lift_margin,
                    "lift_band": scoop_lift_band,
                    "sweep_gate_start": scoop_lift_sweep_gate_start,
                    "sweep_gate_band": scoop_lift_sweep_gate_band,
                    # Gate lift shaping by particles to avoid "lift empty spoon" local optima.
                    "particle_count": food_particle_count if food_enable else 0,
                    "spoon_box": food_spoon_box if food_enable else None,
                    "bowl_radius": scoop_bowl_radius if food_enable else None,
                    "reward_every": food_reward_every,
                    "reward_norm_count": food_reward_norm_count,
                    "box_scale_start": food_box_scale_start,
                    "box_scale_end": food_box_scale_end,
                    "box_scale_ramp_steps": food_box_scale_ramp_steps,
                    "particle_gate_min_ratio": scoop_lift_particle_gate_min_ratio,
                    "particle_gate_band": scoop_lift_particle_gate_band,
                    "particle_mod_start": scoop_lift_particle_mod_start,
                    "particle_mod_end": scoop_lift_particle_mod_end,
                    "particle_mod_ramp_steps": scoop_lift_particle_mod_ramp_steps,
                    "waypoint_idx": 1,
                },
            )
        if scoop_out_penalty_weight != 0.0:
            self.rewards.scoop_outside_penalty = RewTerm(
                func=scoop_outside_penalty,
                weight=scoop_out_penalty_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    # Only apply this penalty while inserted (phase-specific, avoids blocking lift/exit).
                    "rim_height": scoop_bowl_rim_height,
                    "depth_target": scoop_depth_target,
                    "radius_scale_start": scoop_phase_radius_scale,
                    "radius_scale_end": scoop_phase_radius_scale,
                    "radius_ramp_steps": 0,
                    "pow": scoop_out_penalty_pow,
                    "penalty_scale_start": scoop_out_penalty_scale_start,
                    "penalty_ramp_steps": scoop_out_penalty_ramp_steps,
                    "gate_dist": scoop_out_penalty_gate_dist,
                    "gate_band": scoop_out_penalty_gate_band,
                    "clip_max": scoop_out_penalty_clip_max,
                    "waypoint_idx": 1,
                },
            )
        if scoop_hover_penalty_weight != 0.0:
            self.rewards.scoop_hover_penalty = RewTerm(
                func=scoop_hover_penalty,
                weight=scoop_hover_penalty_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    "rim_height": scoop_bowl_rim_height,
                    "hover_z": scoop_hover_z,
                    "radius_scale_start": scoop_phase_radius_scale,
                    "radius_scale_end": scoop_phase_radius_scale,
                    "radius_ramp_steps": 0,
                    "clip_max": scoop_hover_penalty_clip_max,
                    "waypoint_idx": 1,
                },
            )
        if scoop_path_progress_weight != 0.0:
            self.rewards.scoop_path_progress = RewTerm(
                func=scoop_path_progress_reward,
                weight=scoop_path_progress_weight,
                params={
                    "command_name": "ee_pose",
                    "waypoint_idx": 1,
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    "radius_scale_start": scoop_phase_radius_scale,
                    "radius_scale_end": scoop_phase_radius_scale,
                    "radius_ramp_steps": 0,
                    # Only reward progress once the spoon is meaningfully inserted (phase chain: enter -> depth -> sweep/lift).
                    "rim_height": scoop_bowl_rim_height,
                    "depth_target": scoop_depth_target,
                    # Encourage progress while staying near the path (prevents hover local optima).
                    "dist_std": scoop_path_dist_std,
                },
            )
        if scoop_path_dist_weight != 0.0:
            self.rewards.scoop_path_distance = RewTerm(
                func=scoop_path_distance_reward,
                weight=scoop_path_dist_weight,
                params={
                    "command_name": "ee_pose",
                    "waypoint_idx": 1,
                    "std": scoop_path_dist_std,
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    "radius_scale_start": scoop_phase_radius_scale,
                    "radius_scale_end": scoop_phase_radius_scale,
                    "radius_ramp_steps": 0,
                    # Only shape path-following after insertion to avoid rewarding "hover above bowl".
                    "rim_height": scoop_bowl_rim_height,
                    "depth_target": scoop_depth_target,
                },
            )
        if scoop_goal_dist_weight != 0.0:
            self.rewards.scoop_goal_distance = RewTerm(
                func=scoop_goal_distance_reward,
                weight=scoop_goal_dist_weight,
                params={"command_name": "ee_pose", "waypoint_idx": 1, "std": scoop_goal_dist_std},
            )
        if scoop_tool_align_weight != 0.0:
            self.rewards.scoop_tool_align = RewTerm(
                func=scoop_tool_align_reward,
                weight=scoop_tool_align_weight,
                params={"command_name": "ee_pose", "waypoint_idx": 1, "yaw_std_deg": scoop_tool_align_std_deg},
            )
        if scoop_tool_z_align_weight != 0.0:
            self.rewards.scoop_tool_z_align = RewTerm(
                func=scoop_tool_z_align_reward,
                weight=scoop_tool_z_align_weight,
                params={"command_name": "ee_pose", "waypoint_idx": 1},
            )
        if scoop_tool_x_align_weight != 0.0:
            self.rewards.scoop_tool_x_align = RewTerm(
                func=scoop_tool_x_align_reward,
                weight=scoop_tool_x_align_weight,
                params={"command_name": "ee_pose", "waypoint_idx": 1},
            )
        if scoop_depth_weight != 0.0 and scoop_depth_target > 0.0:
            self.rewards.scoop_depth = RewTerm(
                func=scoop_depth_reward,
                weight=scoop_depth_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "rim_height": scoop_bowl_rim_height,
                    "depth_target": scoop_depth_target,
                    "depth_band": scoop_depth_band,
                    "progress_threshold": scoop_depth_progress_min,
                    "gate_dist": scoop_depth_gate_dist,
                    "gate_band": scoop_depth_gate_band,
                    "waypoint_idx": 1,
                    "ramp_steps": scoop_depth_ramp_steps,
                    "bowl_radius": scoop_bowl_radius,
                    "radius_scale_start": scoop_phase_radius_scale,
                    "radius_scale_end": scoop_phase_radius_scale,
                    "radius_ramp_steps": 0,
                    "inside_gate": True,
                },
            )
        if scoop_depth_dense_weight != 0.0 and scoop_depth_target > 0.0:
            self.rewards.scoop_depth_dense = RewTerm(
                func=scoop_depth_dense_reward,
                weight=scoop_depth_dense_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "rim_height": scoop_bowl_rim_height,
                    "depth_target": scoop_depth_target,
                    "depth_band": scoop_depth_band,
                    "progress_threshold": scoop_depth_progress_min,
                    "gate_dist": scoop_depth_gate_dist,
                    "gate_band": scoop_depth_gate_band,
                    "waypoint_idx": 1,
                    "ramp_steps": scoop_depth_ramp_steps,
                    "bowl_radius": scoop_bowl_radius,
                    "radius_scale_start": scoop_phase_radius_scale,
                    "radius_scale_end": scoop_phase_radius_scale,
                    "radius_ramp_steps": 0,
                    "inside_gate": True,
                    "phase_min": scoop_depth_dense_phase_min,
                    "phase_max": scoop_depth_dense_phase_max,
                },
            )
        if scoop_spill_weight != 0.0:
            self.rewards.scoop_spill_penalty = RewTerm(
                func=scoop_spill_penalty,
                weight=scoop_spill_weight,
                params={
                    "command_name": "ee_pose",
                    "tool_body_name": "spoon_tip",
                    "cos_threshold": scoop_spill_cos_thresh,
                    "progress_threshold": scoop_spill_progress_min,
                    "waypoint_idx": 1,
                },
            )
        if scoop_bowl_radius_weight != 0.0:
            self.rewards.scoop_bowl_radius_penalty = RewTerm(
                func=scoop_bowl_radius_penalty,
                weight=scoop_bowl_radius_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    "radius_margin": scoop_bowl_radius_margin,
                    "progress_threshold": scoop_bowl_radius_progress_min,
                    "waypoint_idx": 1,
                },
            )
        if food_enable and food_capture_delta_weight != 0.0:
            self.rewards.food_particle_scoop = RewTerm(
                func=food_capture_delta_reward_gated,
                weight=food_capture_delta_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "rim_height": scoop_bowl_rim_height,
                    "depth_target": scoop_depth_target,
                    "particle_count": food_particle_count,
                    "spoon_box": food_spoon_box,
                    "bowl_radius": scoop_bowl_radius,
                    "gate_dist": food_gate_dist,
                    "gate_band": food_gate_band,
                    "inside_scale": food_inside_scale,
                    "waypoint_idx": 1,
                    "reward_every": food_reward_every,
                    "reward_norm_count": food_reward_norm_count,
                    "box_scale_start": food_box_scale_start,
                    "box_scale_end": food_box_scale_end,
                    "box_scale_ramp_steps": food_box_scale_ramp_steps,
                    "progress_gate_start": food_capture_progress_start,
                    "progress_gate_end": food_capture_progress_end,
                    "progress_gate_band": food_capture_progress_band,
                    "progress_gate_ramp_steps": food_capture_progress_ramp_steps,
                    "require_sweep_min_progress": food_require_sweep_min_progress,
                    "require_sweep_band": food_require_sweep_band,
                    "ramp_steps": food_ramp_steps,
                },
            )
        if food_enable and food_carry_weight != 0.0:
            self.rewards.food_particle_carry = RewTerm(
                func=food_carry_reward_gated,
                weight=food_carry_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "rim_height": scoop_bowl_rim_height,
                    "particle_count": food_particle_count,
                    "spoon_box": food_spoon_box,
                    "bowl_radius": scoop_bowl_radius,
                    "waypoint_idx": food_transport_waypoint_idx,
                    "reward_every": food_reward_every,
                    "reward_norm_count": food_reward_norm_count,
                    "box_scale_start": food_box_scale_start,
                    "box_scale_end": food_box_scale_end,
                    "box_scale_ramp_steps": food_box_scale_ramp_steps,
                    "carry_start_below_rim": food_carry_start_below_rim,
                    "carry_band": food_carry_band,
                    "sweep_gate_start": food_carry_sweep_gate_start,
                    "sweep_gate_band": food_carry_sweep_gate_band,
                    "require_sweep_min_progress": food_require_sweep_min_progress,
                    "require_sweep_band": food_require_sweep_band,
                    "ramp_steps": food_ramp_steps,
                },
            )
        if food_enable and food_retain_weight != 0.0:
            self.rewards.food_particle_retain = RewTerm(
                func=food_retain_reward_gated,
                weight=food_retain_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "rim_height": scoop_bowl_rim_height,
                    "particle_count": food_particle_count,
                    "spoon_box": food_spoon_box,
                    "bowl_radius": scoop_bowl_radius,
                    "waypoint_idx": food_transport_waypoint_idx,
                    "reward_every": food_reward_every,
                    "reward_norm_count": food_reward_norm_count,
                    "box_scale_start": food_box_scale_start,
                    "box_scale_end": food_box_scale_end,
                    "box_scale_ramp_steps": food_box_scale_ramp_steps,
                    "lift_margin": food_lift_margin,
                    "lift_band": food_lift_band,
                    "progress_gate_start": food_progress_gate_start,
                    "progress_gate_band": food_progress_gate_band,
                    "require_sweep_min_progress": food_require_sweep_min_progress,
                    "require_sweep_band": food_require_sweep_band,
                    "ramp_steps": food_ramp_steps,
                },
            )
        if food_enable and food_loss_weight != 0.0:
            self.rewards.food_particle_spill = RewTerm(
                func=food_loss_penalty_gated,
                weight=food_loss_weight,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "rim_height": scoop_bowl_rim_height,
                    "particle_count": food_particle_count,
                    "spoon_box": food_spoon_box,
                    "bowl_radius": scoop_bowl_radius,
                    "waypoint_idx": food_transport_waypoint_idx,
                    "reward_every": food_reward_every,
                    "reward_norm_count": food_reward_norm_count,
                    "box_scale_start": food_box_scale_start,
                    "box_scale_end": food_box_scale_end,
                    "box_scale_ramp_steps": food_box_scale_ramp_steps,
                    "lift_margin": food_lift_margin,
                    "lift_band": food_lift_band,
                    "progress_gate_start": food_progress_gate_start,
                    "progress_gate_band": food_progress_gate_band,
                    "require_sweep_min_progress": food_require_sweep_min_progress,
                    "require_sweep_band": food_require_sweep_band,
                    "ramp_steps": food_ramp_steps,
                },
            )

        # Use relative joint position control so joints with 0 default (e.g., joint1/joint6) can still explore
        # large ranges over an episode. With absolute JointPositionAction + default-offset + small scale, these
        # joints remain effectively pinned near 0.
        arm_action_scale = _env_float("RM65_ARM_ACTION_SCALE", 0.03)
        self.actions.arm_action = mdp.RelativeJointPositionActionCfg(
            asset_name="robot",
            joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
            scale=arm_action_scale,
            use_zero_offset=True,
        )

        # Command the spoon tip body directly.
        self.commands.ee_pose.body_name = "spoon_tip"
        self.commands.ee_pose.debug_vis = False
        self.commands.ee_pose.visualizer_cfg = None
        self.commands.ee_pose.ranges.pos_x = (0.45, 0.55)
        self.commands.ee_pose.ranges.pos_y = (-0.05, 0.05)
        self.commands.ee_pose.ranges.pos_z = (0.20, 0.32)
        self.commands.ee_pose.ranges.pitch = (-math.pi / 6, math.pi / 6)
        self.commands.ee_pose.ranges.yaw = (-math.pi, math.pi)

        # ---------------------------------------------------------
        # Optional: SpoonParticleProxy (Method1, training-compatible)
        # ---------------------------------------------------------
        #
        # Enable with:
        #   RM65_SPOON_PARTICLE_PROXY_ENABLE=1
        #
        # Rationale:
        # - Particles are sensitive to collisions against articulated, concave tool meshes.
        # - We instead drive a kinematic proxy rigid body to follow Link6/spoon_tip, and let only the proxy collide
        #   with particles (source tool collisions remain enabled for bowl contact, but are filtered against particles).
        if _env_flag("RM65_SPOON_PARTICLE_PROXY_ENABLE", False):
            # Pre-startup USD authoring (proxy colliders + filtered-pairs) requires disabling physics replication.
            # Otherwise, replicated prims can share authored properties across env instances.
            self.scene.replicate_physics = False

            # Bowl collision may be re-authored via an event term. Ensure this happens in prestartup so that
            # proxy↔bowl collision filtering is parsed by PhysX before stepping.
            try:
                if (
                    hasattr(self, "events")
                    and hasattr(self.events, "bowl_mesh_collision")
                    and self.events.bowl_mesh_collision is not None
                ):
                    self.events.bowl_mesh_collision.mode = "prestartup"
            except Exception:
                pass

            # Import lazily to avoid a module-level circular import:
            # scoop_contact_eval_env_cfg imports this file for RM65WaypointIKResidualEnvCfg.
            try:
                from isaaclab.assets import RigidObjectCfg

                from .scoop_contact_eval_env_cfg import (
                    setup_spoon_particle_proxy_colliders,
                    setup_spoon_particle_proxy_filter_bowl_collisions,
                    setup_spoon_particle_proxy_follow_callback,
                    setup_spoon_particle_proxy_kinematic_root,
                )
            except Exception:
                # If the helper module can't be imported (e.g., stripped build), skip proxy setup.
                return

            proxy_attach_mode = os.getenv("RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE", "kinematic").strip().lower()
            if proxy_attach_mode not in ("link", "articulation", "robot", "kinematic"):
                proxy_attach_mode = "kinematic"
            # Training expects the stable kinematic-follow proxy; keep non-kinematic modes opt-in.
            if proxy_attach_mode != "kinematic":
                proxy_attach_mode = "kinematic"

            proxy_mode = os.getenv("RM65_SPOON_PARTICLE_PROXY_MODE", "mesh").strip() or "mesh"
            proxy_mode_norm = proxy_mode.strip().lower()
            proxy_auto_align = _env_flag("RM65_SPOON_PARTICLE_PROXY_AUTO_ALIGN", True)

            # Defaults for the kinematic-follow particle proxy.  A copied mesh
            # must follow the articulation body that owns its source mesh.  The
            # mounted-ladle source is under Robot/spoon_tip, while legacy
            # Link6/ee_tool sources continue to resolve to Link6 below.
            default_proxy_body_name = "spoon_tip"
            default_follow_target_prim = "{ENV_REGEX_NS}/Robot/spoon_tip"
            default_follow_target_body = "spoon_tip"
            if proxy_mode_norm in ("mesh", "mesh_sdf", "mesh_copy", "tool_mesh", "spoon_mesh", "cavity_shell"):
                source_mesh_template = os.getenv(
                    "RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM",
                    "{ENV_REGEX_NS}/Robot/Link6/ee_tool/geometry/mesh",
                ).strip()
                source_body_name = ""
                marker = "/Robot/"
                if marker in source_mesh_template:
                    source_body_name = source_mesh_template.split(marker, 1)[1].split("/", 1)[0].strip()
                if source_body_name:
                    default_proxy_body_name = source_body_name
                    default_follow_target_prim = f"{{ENV_REGEX_NS}}/Robot/{source_body_name}"
                    default_follow_target_body = source_body_name

            proxy_root_prim = (
                os.getenv("RM65_SPOON_PARTICLE_PROXY_KINEMATIC_ROOT", "{ENV_REGEX_NS}/SpoonParticleProxy").strip()
                or "{ENV_REGEX_NS}/SpoonParticleProxy"
            )

            # Spawn a tiny kinematic rigid body so we can drive kinematic targets via RigidObject.
            # Collisions are disabled on the base cuboid; the actual proxy colliders are added under it.
            self.scene.spoon_particle_proxy = RigidObjectCfg(
                prim_path=proxy_root_prim,
                spawn=sim_utils.CuboidCfg(
                    size=(0.001, 0.001, 0.001),
                    visible=False,
                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                    rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
                ),
            )
            # 1) Create kinematic rigid body root (USD prestartup).
            self.events.spoon_particle_proxy_kinematic_root = EventTerm(
                func=setup_spoon_particle_proxy_kinematic_root,
                mode="prestartup",
                params={
                    "prim_path": proxy_root_prim,
                },
            )
            # 2) Create proxy colliders under the kinematic root (prestartup so PhysX parses shapes).
            proxy_contact_offset_raw = os.getenv("RM65_SPOON_PARTICLE_PROXY_CONTACT_OFFSET_M", "").strip()
            proxy_rest_offset_raw = os.getenv("RM65_SPOON_PARTICLE_PROXY_REST_OFFSET_M", "").strip()
            proxy_contact_offset_val = float(proxy_contact_offset_raw) if proxy_contact_offset_raw else None
            proxy_rest_offset_val = float(proxy_rest_offset_raw) if proxy_rest_offset_raw else None
            self.events.spoon_particle_proxy_colliders = EventTerm(
                func=setup_spoon_particle_proxy_colliders,
                mode="prestartup",
                params={
                    "tool_body_prim": proxy_root_prim,
                    "tool_body_name": os.getenv("RM65_SPOON_PARTICLE_PROXY_BODY_NAME", default_proxy_body_name).strip()
                    or default_proxy_body_name,
                    "prim_group_name": os.getenv("RM65_SPOON_PARTICLE_PROXY_GROUP", "ParticleProxy").strip()
                    or "ParticleProxy",
                    "mode": proxy_mode,
                    "cavity_sdf_path": os.getenv(
                        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SDF_PATH",
                        "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
                    ).strip()
                    or "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
                    "auto_align": bool(proxy_auto_align),
                    "auto_ratio": _env_float("RM65_SPOON_PARTICLE_PROXY_AUTO_RATIO", 0.40),
                    "auto_pad": _env_float("RM65_SPOON_PARTICLE_PROXY_AUTO_PAD_M", 0.003),
                    "auto_yz_ratio": _env_float("RM65_SPOON_PARTICLE_PROXY_AUTO_YZ_RATIO", 0.40),
                    "auto_prefer_name": os.getenv("RM65_SPOON_PARTICLE_PROXY_AUTO_PREFER", "spoon").strip()
                    or "spoon",
                    # Fallback: use the same bowl-box parameters used for particle counting (tool frame).
                    "center_x": _env_float("RM65_FOOD_SPOON_BOWL_CENTER_X", 0.025),
                    "center_y": 0.0,
                    "center_z": _env_float("RM65_FOOD_SPOON_BOWL_CENTER_Z", 0.0),
                    "bowl_len": _env_float("RM65_FOOD_SPOON_BOWL_LEN", 0.06),
                    "bowl_width": _env_float("RM65_FOOD_SPOON_BOWL_WIDTH", 0.035),
                    "bowl_height": _env_float("RM65_FOOD_SPOON_BOWL_HEIGHT", 0.025),
                    "floor_thickness": _env_float("RM65_SPOON_PARTICLE_PROXY_FLOOR_THICKNESS_M", 0.002),
                    "wall_thickness": _env_float("RM65_SPOON_PARTICLE_PROXY_WALL_THICKNESS_M", 0.002),
                    "wall_height_scale": _env_float("RM65_SPOON_PARTICLE_PROXY_WALL_HEIGHT_SCALE", 1.0),
                    "front_lip_frac": _env_float("RM65_SPOON_PARTICLE_PROXY_FRONT_LIP_FRAC", 0.25),
                    "lid_frac": _env_float("RM65_SPOON_PARTICLE_PROXY_LID_FRAC", 0.0),
                    "lid_thickness": _env_float("RM65_SPOON_PARTICLE_PROXY_LID_THICKNESS_M", 0.0015),
                    "shrink_xy": _env_float("RM65_SPOON_PARTICLE_PROXY_SHRINK_XY", 0.98),
                    "shrink_z": _env_float("RM65_SPOON_PARTICLE_PROXY_SHRINK_Z", 0.98),
                    "visible": _env_flag(
                        "RM65_SPOON_PARTICLE_PROXY_VISIBLE",
                        proxy_mode_norm in ("mesh", "mesh_sdf", "mesh_copy", "tool_mesh", "spoon_mesh"),
                    ),
                    "contact_offset": proxy_contact_offset_val,
                    "rest_offset": proxy_rest_offset_val,
                    "debug": _env_flag("RM65_SPOON_PARTICLE_PROXY_DEBUG", False),
                    "collision_enabled": True,
                },
            )
            # 3) Apply proxy↔bowl collision filter (prestartup so PhysX parses it).
            self.events.spoon_particle_proxy_filter_bowl_collisions = EventTerm(
                func=setup_spoon_particle_proxy_filter_bowl_collisions,
                mode="prestartup",
                params={
                    "proxy_root_prim": proxy_root_prim,
                    "bowl_root_prim": os.getenv("RM65_SPOON_PARTICLE_PROXY_BOWL_PRIM_PATH", "{ENV_REGEX_NS}/Bowl").strip()
                    or "{ENV_REGEX_NS}/Bowl",
                    "debug": _env_flag("RM65_SPOON_PARTICLE_PROXY_DEBUG", False),
                },
            )
            # 4) Register follow callback after sim starts.
            self.events.spoon_particle_proxy_follow = EventTerm(
                func=setup_spoon_particle_proxy_follow_callback,
                mode="startup",
                params={
                    "target_prim": os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_PRIM", default_follow_target_prim).strip()
                    or default_follow_target_prim,
                    "target_body_name": os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY", default_follow_target_body).strip()
                    or default_follow_target_body,
                    "proxy_prim": proxy_root_prim,
                },
            )


@configclass
class RM65WaypointEnvCfg(RM65ReachEnvCfg):
    """RM65 feed environment with a true waypoint command term.

    Compared to :class:`RM65ReachEnvCfg`, the ee_pose command is generated by a task-specific
    :class:`~isaaclab_tasks.manager_based.manipulation.feed.mdp.commands.waypoint_pose_command.WaypointPoseCommand`,
    which maintains per-env waypoint indices and advances when tracking errors satisfy thresholds.
    """

    def __post_init__(self):
        super().__post_init__()

        import os
        import math

        food_enable = bool(getattr(self, "_food_enable", False))
        food_fill_z_min = float(getattr(self, "_food_fill_z_min", _env_float("RM65_FOOD_FILL_Z_MIN", 0.03)))
        food_fill_z_max = float(getattr(self, "_food_fill_z_max", _env_float("RM65_FOOD_FILL_Z_MAX", 0.08)))

        # DEBUG toggle via env var (default OFF)
        # 用法：RM65_WAYPOINT_EASY=1 ./isaaclab.sh -p ...
        DEBUG_EASY_MODE = os.getenv("RM65_WAYPOINT_EASY", "0") == "1"
        force_lock = os.getenv("RM65_FORCE_LOCK_WAYPOINT", "1").strip().lower() not in ("0", "false", "no", "off")
        lock_waypoint_idx = 1 if force_lock else None
        if not force_lock:
            lock_idx_raw = os.getenv("RM65_LOCK_WAYPOINT_IDX", "").strip()
            if lock_idx_raw:
                if lock_idx_raw.lower() not in ("none", "off"):
                    try:
                        lock_waypoint_idx = int(lock_idx_raw)
                    except Exception:
                        lock_waypoint_idx = None
            if lock_waypoint_idx is not None and lock_waypoint_idx < 0:
                lock_waypoint_idx = None

        # Use the spoon tip body for true tool-frame tracking.
        ee_body_name = "spoon_tip"
        # Tool orientation (deg) tuned for spoon_tip frame.
        tool_yaw_deg = _env_float("RM65_TUNE_TOOL_YAW_DEG", 56.88844657181289 + 81.0)
        tool_frame_yaw_deg = _env_float("RM65_TOOL_FRAME_YAW_DEG", 0.0)
        tool_frame_pitch_deg = _env_float("RM65_TOOL_FRAME_PITCH_DEG", 0.0)
        tool_frame_roll_deg = _env_float("RM65_TOOL_FRAME_ROLL_DEG", 0.0)
        # Tool pitch/tilt (deg about +Y in tool-local frame). For semantic scooping, a per-segment tilt profile
        # is more reliable than a single constant tilt (matches the scripted baseline).
        scoop_tilt_deg = _env_float("RM65_TUNE_SCOOP_TILT_DEG", 0.0)
        scoop_tilt_entry_deg = _env_float("RM65_SCOOP_TILT_ENTRY_DEG", 0.0)
        scoop_tilt_insert_deg = _env_float("RM65_SCOOP_TILT_INSERT_DEG", -35.0)
        scoop_tilt_sweep_deg = _env_float("RM65_SCOOP_TILT_SWEEP_DEG", -35.0)
        scoop_tilt_lift_deg = _env_float("RM65_SCOOP_TILT_LIFT_DEG", -35.0)
        # Bowl-frame XY offsets for the scoop waypoint (helps align the spoon bowl with the particle cloud).
        # These defaults come from the particle probe scan (`scripts/debug_rm65_spoon_scoop_probe.py --scan`).
        wp_bottom_x = _env_float("RM65_WP_BOTTOM_X", 0.02)
        wp_bottom_y = _env_float("RM65_WP_BOTTOM_Y", -0.01)
        wp_above_x = _env_float("RM65_WP_ABOVE_X", float(wp_bottom_x))
        wp_above_y = _env_float("RM65_WP_ABOVE_Y", float(wp_bottom_y))
        wp_above_z = _env_float("RM65_WP_ABOVE_Z", 0.15)
        wp_bottom_env = os.getenv("RM65_WP_BOTTOM_Z")
        if wp_bottom_env is not None and wp_bottom_env.strip() == "":
            wp_bottom_env = None
        if wp_bottom_env is None and food_enable:
            wp_bottom_z = 0.5 * (food_fill_z_min + food_fill_z_max)
        else:
            wp_bottom_z = _env_float("RM65_WP_BOTTOM_Z", 0.0)
        wp_offset_above = (float(wp_above_x), float(wp_above_y), float(wp_above_z))
        wp_offset_bottom = (float(wp_bottom_x), float(wp_bottom_y), float(wp_bottom_z))
        scoop_path_enable = _env_flag("RM65_SCOOP_PATH_ENABLE", True)
        scoop_path_mode = os.getenv("RM65_SCOOP_PATH_MODE", "semantic_v1")
        scoop_path_length = _env_float("RM65_SCOOP_PATH_LENGTH_M", 0.06)
        scoop_path_radius = _env_float("RM65_SCOOP_PATH_RADIUS_M", 0.05)
        scoop_insert_depth = _env_float("RM65_SCOOP_INSERT_DEPTH_M", 0.05)
        scoop_insert_drop = _env_float("RM65_SCOOP_INSERT_DROP_M", -0.06)
        scoop_arc_start_deg = _env_float("RM65_SCOOP_ARC_START_DEG", -60.0)
        scoop_arc_end_deg = _env_float("RM65_SCOOP_ARC_END_DEG", 60.0)
        scoop_inout_height = _env_float("RM65_SCOOP_INOUT_HEIGHT_M", 0.04)
        scoop_inout_fraction = _env_float("RM65_SCOOP_INOUT_FRACTION", 0.2)
        # Pull the tool along the semantic trajectory more aggressively to avoid stalling near the entry pose.
        scoop_path_lead = _env_float("RM65_SCOOP_PATH_LEAD", 0.10)
        scoop_command_mode = os.getenv("RM65_SCOOP_COMMAND_MODE", "blend").strip().lower()
        scoop_command_gate_dist = _env_float("RM65_SCOOP_COMMAND_GATE_DIST_M", 0.25)
        scoop_command_gate_band = _env_float("RM65_SCOOP_COMMAND_GATE_BAND_M", 0.10)
        # Semantic scooping phase machine: segment end tolerance and segment proximity for progress updates.
        scoop_phase_end_dist = _env_float("RM65_SCOOP_PHASE_END_DIST_M", 0.03)
        scoop_phase_end_progress = _env_float("RM65_SCOOP_PHASE_END_PROGRESS", 0.85)
        # Keep progress updates alive even when the tool is a bit off the active segment (helps early exploration).
        # NOTE: Too-large values allow "fake completion" while hovering far above the bowl. Keep this reasonably tight.
        # If strict particle gating is enabled (requires true sweep), we can safely loosen these defaults to avoid
        # deadlocks where sweep progress never updates (common when Z is slightly off due to contacts/IK).
        strict_sweep = _env_float("RM65_FOOD_REQUIRE_SWEEP_MIN_PROGRESS", 0.0) > 0.0
        scoop_phase_dist_env = os.getenv("RM65_SCOOP_PHASE_DIST_MAX_M")
        if scoop_phase_dist_env is None or scoop_phase_dist_env.strip() == "":
            scoop_phase_dist_max = 0.10 if strict_sweep else 0.05
        else:
            scoop_phase_dist_max = _env_float("RM65_SCOOP_PHASE_DIST_MAX_M", 0.05)
        # Curriculum for the phase distance gate: start wide to avoid "phase0 dead zones", then tighten.
        # Uses the env common_step_counter, so values are in "vector steps" (not total env steps).
        scoop_phase_dist_max_start_env = _env_float("RM65_SCOOP_PHASE_DIST_MAX_START_M", 0.25)
        scoop_phase_dist_max_end_env = _env_float("RM65_SCOOP_PHASE_DIST_MAX_END_M", float(scoop_phase_dist_max))
        wp_anneal_steps = int(_env_float("RM65_WP_ANNEAL_STEPS", 60_000))
        scoop_phase_dist_max_ramp_steps = int(
            _env_float("RM65_SCOOP_PHASE_DIST_MAX_RAMP_STEPS", float(wp_anneal_steps))
        )
        if scoop_phase_dist_max_ramp_steps > 0 and abs(scoop_phase_dist_max_start_env - scoop_phase_dist_max_end_env) > 1.0e-9:
            scoop_phase_dist_max_start = float(max(scoop_phase_dist_max_start_env, scoop_phase_dist_max_end_env, 0.0))
            scoop_phase_dist_max_end = float(max(scoop_phase_dist_max_end_env, 0.0))
        else:
            scoop_phase_dist_max_start = None
            scoop_phase_dist_max_end = None
            scoop_phase_dist_max_ramp_steps = 0
        # Escape hatch for early training: allow entering the sweep phase once insert progress reaches a minimum.
        scoop_phase0_min_progress = _env_float("RM65_SCOOP_PHASE0_MIN_PROGRESS", 0.20)
        # Escape hatch for phase deadlocks: force sweep->lift (and optionally lift->done) after a timeout.
        scoop_phase1_timeout_steps = int(_env_float("RM65_SCOOP_PHASE1_TIMEOUT_STEPS", 0))
        scoop_phase1_timeout_min_progress = _env_float("RM65_SCOOP_PHASE1_TIMEOUT_MIN_PROGRESS", 0.0)
        scoop_phase2_timeout_steps = int(_env_float("RM65_SCOOP_PHASE2_TIMEOUT_STEPS", 0))
        scoop_phase2_timeout_min_progress = _env_float("RM65_SCOOP_PHASE2_TIMEOUT_MIN_PROGRESS", 0.0)
        # Prevent "hover sweeping": optionally require Z alignment to the sweep segment for sweep progress updates.
        scoop_sweep_z_env = os.getenv("RM65_SCOOP_SWEEP_Z_GATE_M")
        if scoop_sweep_z_env is None or scoop_sweep_z_env.strip() == "":
            # Default: keep this fairly loose. Too-strict values can deadlock sweep progress updates when the
            # tool is close in 3D but slightly off in Z due to contacts/IK.
            scoop_sweep_z_gate = 0.03
        else:
            scoop_sweep_z_gate = _env_float("RM65_SCOOP_SWEEP_Z_GATE_M", 0.01)
        # Curriculum for sweep Z gate: keep it loose/disabled early, then ramp up to prevent hover-sweeping.
        scoop_sweep_z_gate_start_env = _env_float("RM65_SCOOP_SWEEP_Z_GATE_START_M", float(scoop_sweep_z_gate))
        scoop_sweep_z_gate_end_env = _env_float("RM65_SCOOP_SWEEP_Z_GATE_END_M", float(scoop_sweep_z_gate))
        scoop_sweep_z_gate_ramp_steps = int(
            _env_float("RM65_SCOOP_SWEEP_Z_GATE_RAMP_STEPS", float(scoop_phase_dist_max_ramp_steps))
        )
        if scoop_sweep_z_gate_ramp_steps > 0 and abs(scoop_sweep_z_gate_start_env - scoop_sweep_z_gate_end_env) > 1.0e-9:
            scoop_sweep_z_gate_start = float(max(scoop_sweep_z_gate_start_env, 0.0))
            scoop_sweep_z_gate_end = float(max(scoop_sweep_z_gate_end_env, 0.0))
        else:
            scoop_sweep_z_gate_start = None
            scoop_sweep_z_gate_end = None
            scoop_sweep_z_gate_ramp_steps = 0
        # Require the tool to actually reach the insertion depth before switching to sweep (meters along bowl +Z).
        # This avoids prematurely transitioning when XY is aligned but Z is still hovering above the food layer.
        scoop_insert_z_tol = _env_float("RM65_SCOOP_INSERT_Z_TOL_M", 0.015)
        sem_entry_env = os.getenv("RM65_SCOOP_SEM_ENTRY_HEIGHT_M")
        if sem_entry_env is not None and sem_entry_env.strip() == "":
            sem_entry_env = None
        if sem_entry_env is None and food_enable:
            scoop_sem_entry_height = max(0.02, (food_fill_z_max + 0.01) - wp_bottom_z)
        else:
            scoop_sem_entry_height = _env_float("RM65_SCOOP_SEM_ENTRY_HEIGHT_M", 0.08)

        sem_insert_env = os.getenv("RM65_SCOOP_SEM_INSERT_DEPTH_M")
        if sem_insert_env is not None and sem_insert_env.strip() == "":
            sem_insert_env = None
        # Semantic insert target can be specified either as:
        #   (A) an absolute target Z in bowl frame (meters above bowl bottom), or
        #   (B) an insert depth from wp_bottom_z (legacy behavior).
        #
        # For "visual bottom insertion", set:
        #   RM65_SCOOP_SEM_TARGET_Z_M=0.0  (will be clamped by *_BOTTOM_CLEARANCE_M)
        sem_target_z_env = os.getenv("RM65_SCOOP_SEM_TARGET_Z_M")
        if sem_target_z_env is not None and sem_target_z_env.strip() == "":
            sem_target_z_env = None
        if sem_target_z_env is not None:
            sem_bottom_clear = _env_float("RM65_SCOOP_SEM_BOTTOM_CLEARANCE_M", 0.005)
            sem_target_z = _env_float("RM65_SCOOP_SEM_TARGET_Z_M", float(food_fill_z_min))
            sem_target_z = max(float(sem_target_z), float(sem_bottom_clear))
            scoop_sem_insert_depth = max(0.005, wp_bottom_z - float(sem_target_z))
        elif sem_insert_env is None and food_enable:
            target_insert_z = max(food_fill_z_min + 0.005, food_fill_z_min)
            scoop_sem_insert_depth = max(0.005, wp_bottom_z - target_insert_z)
        else:
            scoop_sem_insert_depth = _env_float("RM65_SCOOP_SEM_INSERT_DEPTH_M", 0.035)

        # Backward-compatible alias: many experiments used *_SWEEP_LENGTH_M, but the canonical name is *_SWEEP_LEN_M.
        sweep_len_env = os.getenv("RM65_SCOOP_SEM_SWEEP_LEN_M")
        if sweep_len_env is not None and sweep_len_env.strip() == "":
            sweep_len_env = None
        if sweep_len_env is None:
            sweep_len_env = os.getenv("RM65_SCOOP_SEM_SWEEP_LENGTH_M")
            if sweep_len_env is not None and sweep_len_env.strip() == "":
                sweep_len_env = None
        if sweep_len_env is None:
            scoop_sem_sweep_length = 0.08
        else:
            try:
                scoop_sem_sweep_length = float(sweep_len_env)
            except Exception:
                scoop_sem_sweep_length = 0.08

        sem_lift_env = os.getenv("RM65_SCOOP_SEM_LIFT_HEIGHT_M")
        if sem_lift_env is not None and sem_lift_env.strip() == "":
            sem_lift_env = None
        if sem_lift_env is None and food_enable:
            insert_end_z = wp_bottom_z - scoop_sem_insert_depth
            lift_target_z = food_fill_z_max + 0.01
            # Ensure the commanded lift is large enough to reliably clear rim-gated objectives.
            scoop_sem_lift_height = max(0.08, lift_target_z - insert_end_z)
        else:
            scoop_sem_lift_height = _env_float("RM65_SCOOP_SEM_LIFT_HEIGHT_M", 0.05)
        scoop_sem_entry_back = _env_float("RM65_SCOOP_SEM_ENTRY_BACK_M", 0.04)
        scoop_sem_exit_back = _env_float("RM65_SCOOP_SEM_EXIT_BACK_M", 0.02)
        scoop_auto_calibrate = _env_flag("RM65_SCOOP_AUTO_CALIBRATE", food_enable)
        scoop_auto_calib_every = int(_env_float("RM65_SCOOP_AUTO_CALIB_EVERY", 10))
        scoop_auto_entry_margin = _env_float("RM65_SCOOP_AUTO_ENTRY_MARGIN_M", 0.01)
        # Make the semantic scoop a bit shallower by default (still inside the food volume),
        # to improve joint margin for tight scenes. Override via RM65_SCOOP_AUTO_INSERT_MARGIN_M.
        # Auto-calibration should insert close to the bottom of the food layer for reliable scooping.
        scoop_auto_insert_margin = _env_float("RM65_SCOOP_AUTO_INSERT_MARGIN_M", 0.005)
        scoop_auto_lift_margin = _env_float("RM65_SCOOP_AUTO_LIFT_MARGIN_M", 0.01)
        scoop_auto_min_insert = _env_float("RM65_SCOOP_AUTO_MIN_INSERT_M", 0.01)
        scoop_auto_max_insert = _env_float("RM65_SCOOP_AUTO_MAX_INSERT_M", 0.08)
        bowl_name = os.getenv("RM65_BOWL_NAME", "bowl").strip() or "bowl"

        # Align the commanded tool point with the visual spoon mesh tip.
        #
        # NOTE:
        # The shipped RM65 spoon asset's mesh includes a long handle; naive "mesh-tip" heuristics can pick the
        # handle end and apply a large offset, which breaks waypoint tracking and particle rewards. Keep this
        # OFF by default; enable only if you have verified the computed offset is small and correct.
        #   - enable:  RM65_ALIGN_SPOON_TIP_TO_MESH=1
        #   - safety:  RM65_MESH_TIP_MAX_NORM_M (default: 0.05)
        align_tip_to_mesh = _env_flag("RM65_ALIGN_SPOON_TIP_TO_MESH", False)
        mesh_tip_prefer_name = os.getenv("RM65_MESH_TIP_PREFER_NAME", "spoon").strip()
        if not mesh_tip_prefer_name or mesh_tip_prefer_name.lower() in ("none", "off"):
            mesh_tip_prefer_name = None
        mesh_tip_end = os.getenv("RM65_MESH_TIP_END", "max").strip() or "max"
        mesh_tip_max_norm = _env_float("RM65_MESH_TIP_MAX_NORM_M", 0.05)

        wp_pos_start = _env_float("RM65_WP_POS_START", 0.30)
        wp_pos_end = _env_float("RM65_WP_POS_END", 0.18)
        wp_ori_start = _env_float("RM65_WP_ORI_START", 1.2)
        wp_ori_end = _env_float("RM65_WP_ORI_END", 1.1)
        wp_hold_start = int(_env_float("RM65_WP_HOLD_START", 1))
        wp_hold_end = int(_env_float("RM65_WP_HOLD_END", 1))

        scoop_term_enable = _env_flag("RM65_SCOOP_TERM_ENABLE", True)
        scoop_term_progress_min = _env_float("RM65_SCOOP_TERM_PROGRESS_MIN", 0.75)
        scoop_term_particle_min = _env_float("RM65_SCOOP_TERM_PARTICLE_MIN", 0.005)
        scoop_term_hold_min = _env_float("RM65_SCOOP_TERM_HOLD_MIN", 0.4)
        scoop_term_path_dist_max = _env_float("RM65_SCOOP_TERM_PATH_DIST_MAX", 0.10)

        if DEBUG_EASY_MODE:
            self.commands.ee_pose = feed_mdp.WaypointPoseCommandCfg(
                asset_name="robot",
                body_name=ee_body_name,
                pos_threshold=1.0,
                ori_threshold=math.pi,
                hold_steps=1,
                tool_yaw_deg=tool_yaw_deg,
                tool_frame_yaw_deg=tool_frame_yaw_deg,
                tool_frame_pitch_deg=tool_frame_pitch_deg,
                tool_frame_roll_deg=tool_frame_roll_deg,
                scoop_tilt_deg=scoop_tilt_deg,
                scoop_tilt_entry_deg=scoop_tilt_entry_deg,
                scoop_tilt_insert_deg=scoop_tilt_insert_deg,
                scoop_tilt_sweep_deg=scoop_tilt_sweep_deg,
                scoop_tilt_lift_deg=scoop_tilt_lift_deg,
                scoop_path_enable=scoop_path_enable,
                scoop_path_mode=scoop_path_mode,
                scoop_path_length=scoop_path_length,
                scoop_path_radius=scoop_path_radius,
                scoop_insert_depth=scoop_insert_depth,
                scoop_insert_drop=scoop_insert_drop,
                scoop_arc_start_deg=scoop_arc_start_deg,
                scoop_arc_end_deg=scoop_arc_end_deg,
                scoop_inout_height=scoop_inout_height,
                scoop_inout_fraction=scoop_inout_fraction,
                scoop_path_lead=scoop_path_lead,
                scoop_command_mode=scoop_command_mode,
                scoop_command_gate_dist=scoop_command_gate_dist,
                scoop_command_gate_band=scoop_command_gate_band,
                scoop_phase_end_dist=scoop_phase_end_dist,
                scoop_phase_end_progress=scoop_phase_end_progress,
                scoop_phase_dist_max=scoop_phase_dist_max,
                scoop_phase_dist_max_start=scoop_phase_dist_max_start,
                scoop_phase_dist_max_end=scoop_phase_dist_max_end,
                scoop_phase_dist_max_ramp_steps=scoop_phase_dist_max_ramp_steps,
                scoop_phase0_min_progress=scoop_phase0_min_progress,
                scoop_phase1_timeout_steps=scoop_phase1_timeout_steps,
                scoop_phase1_timeout_min_progress=scoop_phase1_timeout_min_progress,
                scoop_phase2_timeout_steps=scoop_phase2_timeout_steps,
                scoop_phase2_timeout_min_progress=scoop_phase2_timeout_min_progress,
                scoop_sweep_z_gate=scoop_sweep_z_gate,
                scoop_sweep_z_gate_start=scoop_sweep_z_gate_start,
                scoop_sweep_z_gate_end=scoop_sweep_z_gate_end,
                scoop_sweep_z_gate_ramp_steps=scoop_sweep_z_gate_ramp_steps,
                scoop_insert_z_tol=scoop_insert_z_tol,
                scoop_sem_entry_height=scoop_sem_entry_height,
                scoop_sem_insert_depth=scoop_sem_insert_depth,
                scoop_sem_sweep_length=scoop_sem_sweep_length,
                scoop_sem_lift_height=scoop_sem_lift_height,
                scoop_sem_entry_back=scoop_sem_entry_back,
                scoop_sem_exit_back=scoop_sem_exit_back,
                scoop_auto_calibrate=scoop_auto_calibrate,
                scoop_auto_calib_every=scoop_auto_calib_every,
                scoop_auto_entry_margin=scoop_auto_entry_margin,
                scoop_auto_insert_margin=scoop_auto_insert_margin,
                scoop_auto_lift_margin=scoop_auto_lift_margin,
                scoop_auto_min_insert=scoop_auto_min_insert,
                scoop_auto_max_insert=scoop_auto_max_insert,
                bowl_name=bowl_name,
                wp_offset_above=wp_offset_above,
                wp_offset_bottom=wp_offset_bottom,
                align_tip_to_mesh=align_tip_to_mesh,
                mesh_tip_prefer_name=mesh_tip_prefer_name,
                mesh_tip_end=mesh_tip_end,
                mesh_tip_max_norm=mesh_tip_max_norm,
                debug_vis=False,
            )
        else:
            self.commands.ee_pose = feed_mdp.WaypointPoseCommandCfg(
                asset_name="robot",
                body_name=ee_body_name,
                pos_threshold=0.08,
                ori_threshold=0.8,
                hold_steps=3,
                tool_yaw_deg=tool_yaw_deg,
                tool_frame_yaw_deg=tool_frame_yaw_deg,
                tool_frame_pitch_deg=tool_frame_pitch_deg,
                tool_frame_roll_deg=tool_frame_roll_deg,
                scoop_tilt_deg=scoop_tilt_deg,
                scoop_tilt_entry_deg=scoop_tilt_entry_deg,
                scoop_tilt_insert_deg=scoop_tilt_insert_deg,
                scoop_tilt_sweep_deg=scoop_tilt_sweep_deg,
                scoop_tilt_lift_deg=scoop_tilt_lift_deg,
                pos_threshold_start=wp_pos_start,
                pos_threshold_end=wp_pos_end,
                ori_threshold_start=wp_ori_start,
                ori_threshold_end=wp_ori_end,
                hold_steps_start=wp_hold_start,
                hold_steps_end=wp_hold_end,
                anneal_steps=wp_anneal_steps,
                scoop_path_enable=scoop_path_enable,
                scoop_path_mode=scoop_path_mode,
                scoop_path_length=scoop_path_length,
                scoop_path_radius=scoop_path_radius,
                scoop_insert_depth=scoop_insert_depth,
                scoop_insert_drop=scoop_insert_drop,
                scoop_arc_start_deg=scoop_arc_start_deg,
                scoop_arc_end_deg=scoop_arc_end_deg,
                scoop_inout_height=scoop_inout_height,
                scoop_inout_fraction=scoop_inout_fraction,
                scoop_path_lead=scoop_path_lead,
                scoop_command_mode=scoop_command_mode,
                scoop_command_gate_dist=scoop_command_gate_dist,
                scoop_command_gate_band=scoop_command_gate_band,
                scoop_phase_end_dist=scoop_phase_end_dist,
                scoop_phase_end_progress=scoop_phase_end_progress,
                scoop_phase_dist_max=scoop_phase_dist_max,
                scoop_phase_dist_max_start=scoop_phase_dist_max_start,
                scoop_phase_dist_max_end=scoop_phase_dist_max_end,
                scoop_phase_dist_max_ramp_steps=scoop_phase_dist_max_ramp_steps,
                scoop_phase0_min_progress=scoop_phase0_min_progress,
                scoop_phase1_timeout_steps=scoop_phase1_timeout_steps,
                scoop_phase1_timeout_min_progress=scoop_phase1_timeout_min_progress,
                scoop_phase2_timeout_steps=scoop_phase2_timeout_steps,
                scoop_phase2_timeout_min_progress=scoop_phase2_timeout_min_progress,
                scoop_sweep_z_gate=scoop_sweep_z_gate,
                scoop_sweep_z_gate_start=scoop_sweep_z_gate_start,
                scoop_sweep_z_gate_end=scoop_sweep_z_gate_end,
                scoop_sweep_z_gate_ramp_steps=scoop_sweep_z_gate_ramp_steps,
                scoop_insert_z_tol=scoop_insert_z_tol,
                scoop_sem_entry_height=scoop_sem_entry_height,
                scoop_sem_insert_depth=scoop_sem_insert_depth,
                scoop_sem_sweep_length=scoop_sem_sweep_length,
                scoop_sem_lift_height=scoop_sem_lift_height,
                scoop_sem_entry_back=scoop_sem_entry_back,
                scoop_sem_exit_back=scoop_sem_exit_back,
                scoop_auto_calibrate=scoop_auto_calibrate,
                scoop_auto_calib_every=scoop_auto_calib_every,
                scoop_auto_entry_margin=scoop_auto_entry_margin,
                scoop_auto_insert_margin=scoop_auto_insert_margin,
                scoop_auto_lift_margin=scoop_auto_lift_margin,
                scoop_auto_min_insert=scoop_auto_min_insert,
                scoop_auto_max_insert=scoop_auto_max_insert,
                bowl_name=bowl_name,
                wp_offset_above=wp_offset_above,
                wp_offset_bottom=wp_offset_bottom,
                align_tip_to_mesh=align_tip_to_mesh,
                mesh_tip_prefer_name=mesh_tip_prefer_name,
                mesh_tip_end=mesh_tip_end,
                mesh_tip_max_norm=mesh_tip_max_norm,
                debug_vis=False,
            )
        if lock_waypoint_idx is not None:
            self.commands.ee_pose.lock_waypoint_idx = lock_waypoint_idx

        # Append waypoint index to policy observations (normalized scalar in [0, 1]).
        self.observations.policy.waypoint_idx = ObsTerm(
            func=feed_mdp.waypoint_index,
            params={"command_name": "ee_pose", "num_waypoints": 3},
        )
        # Add semantic-scoop command diagnostics to policy observations.
        # These reduce partial observability for the phase machine (insert/sweep/lift) and help avoid
        # the common "phase0 dead zone" where progress never starts because the tool stays too far from
        # the semantic trajectory.
        if _env_flag("RM65_POLICY_OBS_SCOOP_METRICS", True):
            # Distances are scaled to be O(1) because actor obs normalization is OFF by default.
            self.observations.policy.scoop_path_dist = ObsTerm(
                func=feed_mdp.scoop_path_dist,
                params={"command_name": "ee_pose", "scale": 0.30, "clip_max": 2.0},
            )
            self.observations.policy.tool_z_minus_rim = ObsTerm(
                func=feed_mdp.tool_z_minus_rim,
                params={"command_name": "ee_pose", "scale": 0.10, "clip_max": 3.0},
            )
            self.observations.policy.pos_err_vec = ObsTerm(
                func=feed_mdp.pos_err_vec,
                params={"command_name": "ee_pose", "scale": 0.30, "clip_max": 2.0},
            )
            self.observations.policy.scoop_phase = ObsTerm(
                func=feed_mdp.scoop_phase,
                params={"command_name": "ee_pose", "max_phase": 3},
            )
            self.observations.policy.scoop_progress = ObsTerm(
                func=feed_mdp.scoop_progress,
                params={"command_name": "ee_pose"},
            )

        if lock_waypoint_idx is None:
            # Terminate early when the final waypoint is reached (time_out remains active).
            self.terminations.final_waypoint_reached = DoneTerm(
                func=feed_mdp.final_waypoint_reached,
                params={"command_name": "ee_pose"},
                time_out=False,
            )

            # Sparse bonus when a waypoint advances (early training signal).
            self.rewards.waypoint_advance_bonus = RewTerm(
                func=waypoint_advance_bonus,
                weight=1.0,
                params={"command_name": "ee_pose"},
            )
            # Optional dense shaping to reach the final waypoint neighborhood (wp2).
            # This helps reduce the common failure mode where policies can scoop/carry but never actually get close
            # enough to the mouth to satisfy the strict ContactEval final_pos_threshold.
            wp2_dist_w = _env_float("RM65_WP2_DIST_REWARD_WEIGHT", 0.0)
            if wp2_dist_w != 0.0:
                self.rewards.wp2_tool_dist = RewTerm(
                    func=waypoint_tool_dist_reward,
                    weight=float(wp2_dist_w),
                    params={
                        "command_name": "ee_pose",
                        "dist_scale": _env_float("RM65_WP2_DIST_REWARD_SCALE_M", 0.05),
                        "waypoint_idx": 2,
                    },
                )
        elif scoop_term_enable:
            # Scoop-only semantic success termination.
            self.terminations.scoop_semantic_success = DoneTerm(
                func=scoop_semantic_success,
                params={
                    "command_name": "ee_pose",
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "particle_count": getattr(self, "_food_particle_count", 0),
                    "spoon_box": getattr(self, "_food_spoon_box", (-0.03, 0.09, 0.03, -0.02, 0.03)),
                    "bowl_radius": getattr(self, "_scoop_bowl_radius", 0.06),
                    "reward_every": getattr(self, "_food_reward_every", 1),
                    "reward_norm_count": getattr(self, "_food_reward_norm_count", 200),
                    "progress_min": scoop_term_progress_min,
                    "particle_ratio_min": scoop_term_particle_min,
                    "hold_min": scoop_term_hold_min,
                    "path_dist_max": scoop_term_path_dist_max,
                    "waypoint_idx": lock_waypoint_idx,
                },
                time_out=False,
            )


@configclass
class RM65WaypointIKEnvCfg(RM65WaypointEnvCfg):
    """RM65 waypoint env with IK (task-space) actions.

    This removes the need for PPO to learn inverse kinematics. The policy can focus on learning
    the scooping phase chain (entry -> insert -> sweep -> lift) and particle outcomes.
    """

    def __post_init__(self):
        super().__post_init__()

        # IK target frame:
        # - Prefer targeting `spoon_tip` directly when available (better for particle scooping).
        # - Fallback: target `Link6` + a fixed offset to emulate the spoon tip frame.
        #
        # Use `RM65_IK_TARGET_SPOON_TIP=0` to force the Link6+offset path.
        # Default to targeting Link6 with a fixed tool offset. In this RM65 asset, `spoon_tip` is a fixed body and
        # may not have a valid Jacobian row for differential IK on all backends, which can lead to large steady-state
        # pose errors (and prevent insertion into the bowl). Users can opt back into direct `spoon_tip` targeting via
        # RM65_IK_TARGET_SPOON_TIP=1 if their setup supports it.
        ik_target_spoon_tip = _env_flag("RM65_IK_TARGET_SPOON_TIP", False)
        spoon_tip_offset_pos = (
            _env_float("RM65_IK_SPOON_TIP_OFFSET_X_M", 0.0),
            _env_float("RM65_IK_SPOON_TIP_OFFSET_Y_M", 0.003),
            _env_float("RM65_IK_SPOON_TIP_OFFSET_Z_M", -0.190),
        )
        spoon_tip_offset_quat_wxyz = (1.0, 0.0, 0.0, 0.0)

        # ----------------------------
        # IK solver aggressiveness (B1)
        # ----------------------------
        # Lower damping helps reduce steady-state pose error, but may be less stable near singularities.
        ik_dls_lambda = _env_float("RM65_IK_DLS_LAMBDA", 0.001)
        ik_scale = _env_float("RM65_IK_ACTION_SCALE", 1.0)
        ik_relative = _env_flag("RM65_IK_ACTION_RELATIVE", False)
        if bool(ik_target_spoon_tip):
            self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                body_name="spoon_tip",
                controller=DifferentialIKControllerCfg(
                    command_type="pose",
                    use_relative_mode=ik_relative,
                    ik_method="dls",
                    ik_params={"lambda_val": float(ik_dls_lambda)},
                ),
                scale=float(ik_scale),
            )
        else:
            self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                body_name="Link6",
                body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                    pos=spoon_tip_offset_pos,
                    rot=spoon_tip_offset_quat_wxyz,
                ),
                controller=DifferentialIKControllerCfg(
                    command_type="pose",
                    use_relative_mode=ik_relative,
                    ik_method="dls",
                    ik_params={"lambda_val": float(ik_dls_lambda)},
                ),
                scale=float(ik_scale),
            )


@configclass
class RM65WaypointIKResidualEnvCfg(RM65WaypointEnvCfg):
    """RM65 waypoint env with residual IK actions around the command pose.

    The policy outputs a small 6D delta pose, which is applied on top of the current command pose
    (from :class:`WaypointPoseCommand`) before solving IK. This makes zero-action follow the
    semantic scooping trajectory, and PPO focuses on learning task-specific corrections.
    """

    def __post_init__(self):
        super().__post_init__()

        # IK target frame: see RM65WaypointIKEnvCfg.
        # Default to targeting Link6 with a fixed tool offset (more robust across backends).
        # Users can opt back into direct `spoon_tip` targeting via RM65_IK_TARGET_SPOON_TIP=1.
        ik_target_spoon_tip = _env_flag("RM65_IK_TARGET_SPOON_TIP", False)
        spoon_tip_offset_pos = (
            _env_float("RM65_IK_SPOON_TIP_OFFSET_X_M", 0.0),
            _env_float("RM65_IK_SPOON_TIP_OFFSET_Y_M", 0.003),
            _env_float("RM65_IK_SPOON_TIP_OFFSET_Z_M", -0.190),
        )
        spoon_tip_offset_quat_wxyz = (1.0, 0.0, 0.0, 0.0)

        # ----------------------------
        # IK solver aggressiveness (B1)
        # ----------------------------
        # Lower damping helps reduce steady-state pose error, but may be less stable near singularities.
        ik_dls_lambda = _env_float("RM65_IK_DLS_LAMBDA", 0.001)
        # Residual delta-pose scales: action in [-1, 1] maps to +/- scale in meters/radians.
        pos_scale = _env_float("RM65_IK_RES_POS_SCALE_M", 0.03)
        rot_scale = _env_float("RM65_IK_RES_ROT_SCALE_RAD", 0.25)
        raw_clip = _env_float("RM65_IK_RES_RAW_ACTION_CLIP", 1.0)
        # Depth-hold (B4): keep position-only IK until Z is actually reached (prevents "hovering above depth").
        # NOTE:
        #   When targeting the true tool body (spoon_tip), position-only IK can allow large orientation drift. This
        #   may swing the wrist/tool into the bowl rim and stall insertion, preventing any particle scooping.
        #   Prefer full pose-IK by default for spoon_tip targeting; keep depth-hold opt-in via env var.
        z_hold_default = not bool(ik_target_spoon_tip)
        z_hold_enable = _env_flag("RM65_IK_Z_HOLD_ENABLE", z_hold_default)
        z_hold_wp_idx = int(_env_float("RM65_IK_Z_HOLD_WAYPOINT_IDX", 1))
        z_hold_phase_max = int(_env_float("RM65_IK_Z_HOLD_PHASE_MAX", 1))
        z_hold_enter_m = _env_float("RM65_IK_Z_HOLD_ENTER_M", 0.02)
        z_hold_exit_m = _env_float("RM65_IK_Z_HOLD_EXIT_M", 0.01)
        # Orientation relaxation strategy (B3): use position-only IK during early insert (default) or blend
        # the commanded orientation toward the current orientation (more stable for scooping metrics).
        ori_relax_use_position_ik = _env_flag("RM65_IK_ORI_RELAX_USE_POSITION_IK", True)
        ori_relax_default = not bool(ik_target_spoon_tip)

        def _env_maybe_float(name: str) -> float | None:
            raw = os.getenv(name, "").strip()
            if not raw:
                return None
            try:
                return float(raw)
            except Exception:
                return None

        # Optional joint clamps (C1): keep shoulder/elbow "up" during scooping so wrist joints do insertion.
        # Set any *_DEG bound to auto-enable clamping.
        joint_clamp_enable = _env_flag("RM65_IK_JOINT_CLAMP_ENABLE", False)
        joint_clamp_wp_idx = int(_env_float("RM65_IK_JOINT_CLAMP_WAYPOINT_IDX", 1))
        joint_clamp_phase_min = int(_env_float("RM65_IK_JOINT_CLAMP_PHASE_MIN", 0))
        joint_clamp_phase_max = int(_env_float("RM65_IK_JOINT_CLAMP_PHASE_MAX", 1))
        j2_min_deg = _env_maybe_float("RM65_IK_CLAMP_J2_MIN_DEG")
        j2_max_deg = _env_maybe_float("RM65_IK_CLAMP_J2_MAX_DEG")
        j3_min_deg = _env_maybe_float("RM65_IK_CLAMP_J3_MIN_DEG")
        j3_max_deg = _env_maybe_float("RM65_IK_CLAMP_J3_MAX_DEG")
        if any(x is not None for x in (j2_min_deg, j2_max_deg, j3_min_deg, j3_max_deg)):
            joint_clamp_enable = True
        joint_pos_clamp = {}
        if joint_clamp_enable:
            if j2_min_deg is not None or j2_max_deg is not None:
                lo = _deg(j2_min_deg) if j2_min_deg is not None else -1.0e9
                hi = _deg(j2_max_deg) if j2_max_deg is not None else 1.0e9
                joint_pos_clamp["joint2"] = (float(lo), float(hi))
            if j3_min_deg is not None or j3_max_deg is not None:
                lo = _deg(j3_min_deg) if j3_min_deg is not None else -1.0e9
                hi = _deg(j3_max_deg) if j3_max_deg is not None else 1.0e9
                joint_pos_clamp["joint3"] = (float(lo), float(hi))
        joint_pos_clamp = joint_pos_clamp or None
        # Gate joint clamps on command blending progress to avoid "stuck before entry" when clamps are tight.
        joint_clamp_cmd_t_min = _env_float("RM65_IK_JOINT_CLAMP_CMD_T_MIN", 0.0)

        if bool(ik_target_spoon_tip):
            self.actions.arm_action = feed_mdp.CommandResidualIKActionCfg(
                asset_name="robot",
                joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                body_name="spoon_tip",
                controller=DifferentialIKControllerCfg(
                    command_type="pose",
                    use_relative_mode=True,
                    ik_method="dls",
                    ik_params={"lambda_val": float(ik_dls_lambda)},
                ),
                scale=(
                    float(pos_scale),
                    float(pos_scale),
                    float(pos_scale),
                    float(rot_scale),
                    float(rot_scale),
                    float(rot_scale),
                ),
                command_name="ee_pose",
                raw_action_clip=None if float(raw_clip) <= 0.0 else float(raw_clip),
                # B3: During insertion (phase 0), relax orientation tracking so IK can reliably push down to depth.
                # Once insertion progresses, gradually restore commanded orientation for sweeping/lifting.
                ori_relax_enable=_env_flag("RM65_IK_ORI_RELAX_ENABLE", ori_relax_default),
                ori_relax_waypoint_idx=int(_env_float("RM65_IK_ORI_RELAX_WAYPOINT_IDX", 1)),
                ori_relax_insert_start=_env_float("RM65_IK_ORI_RELAX_INSERT_START", 0.50),
                ori_relax_insert_band=_env_float("RM65_IK_ORI_RELAX_INSERT_BAND", 0.25),
                ori_relax_use_position_ik=bool(ori_relax_use_position_ik),
                # B4: If still above desired depth, keep using position-only IK (with hysteresis) until depth is reached.
                z_hold_enable=bool(z_hold_enable),
                z_hold_waypoint_idx=int(z_hold_wp_idx),
                z_hold_phase_max=int(z_hold_phase_max),
                z_hold_enter_m=float(z_hold_enter_m),
                z_hold_exit_m=float(z_hold_exit_m),
                # C1: Optional joint clamping (e.g., keep joint2/joint3 up during insert/sweep).
                joint_pos_clamp_enable=bool(joint_clamp_enable),
                joint_pos_clamp=joint_pos_clamp,
                joint_pos_clamp_waypoint_idx=int(joint_clamp_wp_idx),
                joint_pos_clamp_phase_min=int(joint_clamp_phase_min),
                joint_pos_clamp_phase_max=int(joint_clamp_phase_max),
                joint_pos_clamp_cmd_t_min=float(joint_clamp_cmd_t_min),
            )
        else:
            self.actions.arm_action = feed_mdp.CommandResidualIKActionCfg(
                asset_name="robot",
                joint_names=["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"],
                body_name="Link6",
                body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                    pos=spoon_tip_offset_pos,
                    rot=spoon_tip_offset_quat_wxyz,
                ),
                controller=DifferentialIKControllerCfg(
                    command_type="pose",
                    use_relative_mode=True,
                    ik_method="dls",
                    ik_params={"lambda_val": float(ik_dls_lambda)},
                ),
                scale=(
                    float(pos_scale),
                    float(pos_scale),
                    float(pos_scale),
                    float(rot_scale),
                    float(rot_scale),
                    float(rot_scale),
                ),
                command_name="ee_pose",
                raw_action_clip=None if float(raw_clip) <= 0.0 else float(raw_clip),
                # B3: During insertion (phase 0), relax orientation tracking so IK can reliably push down to depth.
                # Once insertion progresses, gradually restore commanded orientation for sweeping/lifting.
                ori_relax_enable=_env_flag("RM65_IK_ORI_RELAX_ENABLE", ori_relax_default),
                ori_relax_waypoint_idx=int(_env_float("RM65_IK_ORI_RELAX_WAYPOINT_IDX", 1)),
                ori_relax_insert_start=_env_float("RM65_IK_ORI_RELAX_INSERT_START", 0.50),
                ori_relax_insert_band=_env_float("RM65_IK_ORI_RELAX_INSERT_BAND", 0.25),
                ori_relax_use_position_ik=bool(ori_relax_use_position_ik),
                # B4: If still above desired depth, keep using position-only IK (with hysteresis) until depth is reached.
                z_hold_enable=bool(z_hold_enable),
                z_hold_waypoint_idx=int(z_hold_wp_idx),
                z_hold_phase_max=int(z_hold_phase_max),
                z_hold_enter_m=float(z_hold_enter_m),
                z_hold_exit_m=float(z_hold_exit_m),
                # C1: Optional joint clamping (e.g., keep joint2/joint3 up during insert/sweep).
                joint_pos_clamp_enable=bool(joint_clamp_enable),
                joint_pos_clamp=joint_pos_clamp,
                joint_pos_clamp_waypoint_idx=int(joint_clamp_wp_idx),
                joint_pos_clamp_phase_min=int(joint_clamp_phase_min),
                joint_pos_clamp_phase_max=int(joint_clamp_phase_max),
                joint_pos_clamp_cmd_t_min=float(joint_clamp_cmd_t_min),
            )
