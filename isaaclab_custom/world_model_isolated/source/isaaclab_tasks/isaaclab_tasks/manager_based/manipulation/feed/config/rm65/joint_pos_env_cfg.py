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
from isaaclab.utils import configclass
from isaaclab.utils import math as math_utils
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import EventTermCfg as EventTerm

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
import isaaclab_tasks.manager_based.manipulation.feed.mdp as feed_mdp
from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import ReachEnvCfg


REPO_ROOT = Path(__file__).resolve().parents[8]
RM65_USD_PATH = REPO_ROOT / "source/isaaclab_assets/data/robots/rm65/rm65_with_spoon.usd"


def _env_float(name: str, default: float) -> float:
    """Read float from env var; fall back to default on any error."""
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def _env_flag(name: str, default: bool = True) -> bool:
    v = os.getenv(name, "1" if default else "0").strip().lower()
    return v not in ("0", "false", "no", "off")


def _deg(x: float) -> float:
    return math.radians(x)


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
    bowl_pos_w = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos_w = bowl.data.root_pos_w
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos_w, _ = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos_w, _ = bowl.get_world_pose()
    if bowl_pos_w is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    if not torch.is_tensor(bowl_pos_w):
        bowl_pos_w = torch.as_tensor(bowl_pos_w, device=env.device, dtype=tool_pos_w.dtype)
    if bowl_pos_w.ndim == 1:
        bowl_pos_w = bowl_pos_w.unsqueeze(0)
    if bowl_pos_w.shape[0] == 1 and tool_pos_w.shape[0] > 1:
        bowl_pos_w = bowl_pos_w.expand(tool_pos_w.shape[0], -1)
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
    return penalty * over_bowl.float()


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
    bowl_pos_w = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos_w = bowl.data.root_pos_w
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos_w, _ = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos_w, _ = bowl.get_world_pose()
    if bowl_pos_w is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    if not torch.is_tensor(bowl_pos_w):
        bowl_pos_w = torch.as_tensor(bowl_pos_w, device=env.device, dtype=tool_pos_w.dtype)
    if bowl_pos_w.ndim == 1:
        bowl_pos_w = bowl_pos_w.unsqueeze(0)
    if bowl_pos_w.shape[0] == 1 and tool_pos_w.shape[0] > 1:
        bowl_pos_w = bowl_pos_w.expand(tool_pos_w.shape[0], -1)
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
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    hold_reached = metrics.get("hold_reached", None)
    if hold_reached is None:
        hold_reached = metrics.get("within_threshold", None)
    if hold_reached is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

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

    progress_min = float(os.getenv("RM65_SCOOP_SUCCESS_PROGRESS_MIN", "0.01"))
    if progress_min > 0.0:
        progress = metrics.get("scoop_progress", None)
        if progress is not None:
            if not torch.is_tensor(progress):
                progress = torch.as_tensor(progress, device=env.device)
            hold_reached = hold_reached & (progress >= progress_min)

    dist_limit = float(os.getenv("RM65_SCOOP_SUCCESS_PATH_DIST_M", "1.0"))
    if dist_limit > 0.0:
        dist = metrics.get("scoop_path_dist", None)
        if dist is not None:
            if not torch.is_tensor(dist):
                dist = torch.as_tensor(dist, device=env.device)
            hold_reached = hold_reached & (dist <= dist_limit)

    return hold_reached.float()


def _scoop_reward_gate(
    env,
    command_name: str,
    bowl_name: str | None,
    tool_body_name: str | None,
    bowl_radius: float,
    radius_margin: float,
    tool_z_dot_min: float | None,
    yaw_err_max_deg: float | None,
):
    """Gate scoop rewards to valid tool pose/region (inside bowl + aligned)."""
    if bowl_name is None or tool_body_name is None or bowl_radius <= 0.0:
        return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)

    robot = env.scene["robot"]
    bowl = env.scene[bowl_name]
    tool_id = robot.find_bodies(tool_body_name)[0][0]
    tool_pos_w = robot.data.body_pos_w[:, tool_id]
    bowl_pos_w = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos_w = bowl.data.root_pos_w
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos_w, _ = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos_w, _ = bowl.get_world_pose()
    if bowl_pos_w is None:
        return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
    if not torch.is_tensor(bowl_pos_w):
        bowl_pos_w = torch.as_tensor(bowl_pos_w, device=env.device, dtype=tool_pos_w.dtype)
    if bowl_pos_w.ndim == 1:
        bowl_pos_w = bowl_pos_w.unsqueeze(0)
    if bowl_pos_w.shape[0] == 1 and tool_pos_w.shape[0] > 1:
        bowl_pos_w = bowl_pos_w.expand(tool_pos_w.shape[0], -1)
    dist_xy = torch.linalg.norm(tool_pos_w[:, :2] - bowl_pos_w[:, :2], dim=1)
    inside = dist_xy <= (float(bowl_radius) + float(radius_margin))

    gate = inside.to(dtype=torch.float32)
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if isinstance(metrics, dict):
        if tool_z_dot_min is not None:
            z_dot = metrics.get("tool_z_dot", None)
            if z_dot is not None:
                if not torch.is_tensor(z_dot):
                    z_dot = torch.as_tensor(z_dot, device=env.device)
                z_dot = z_dot.to(dtype=torch.float32)
                z_min = float(tool_z_dot_min)
                z_den = max(1.0e-6, 1.0 - z_min)
                z_weight = torch.clamp((z_dot - z_min) / z_den, min=0.0, max=1.0)
                gate = gate * z_weight
        if yaw_err_max_deg is not None:
            yaw_err = metrics.get("tool_yaw_err", None)
            if yaw_err is not None:
                if not torch.is_tensor(yaw_err):
                    yaw_err = torch.as_tensor(yaw_err, device=env.device)
                yaw_err = yaw_err.to(dtype=torch.float32)
                yaw_max = max(math.radians(float(yaw_err_max_deg)), 1.0e-6)
                yaw_weight = torch.exp(-torch.abs(yaw_err) / yaw_max)
                gate = gate * yaw_weight
    return gate


def _scoop_metrics_gate(
    metrics,
    env,
    command_name: str,
    bowl_name: str | None,
    tool_body_name: str | None,
    bowl_radius: float,
    radius_margin: float,
    tool_z_dot_min: float | None,
    yaw_err_max_deg: float | None,
):
    gate_active = None
    if isinstance(metrics, dict):
        gate_active = metrics.get("scoop_gate_active", None)
    if gate_active is not None:
        if not torch.is_tensor(gate_active):
            gate_active = torch.as_tensor(gate_active, device=env.device)
        return gate_active.to(dtype=torch.float32)
    return _scoop_reward_gate(
        env,
        command_name,
        bowl_name,
        tool_body_name,
        bowl_radius,
        radius_margin,
        tool_z_dot_min,
        yaw_err_max_deg,
    )


def scoop_path_progress_reward(
    env,
    command_name: str,
    waypoint_idx: int | None = 1,
    bowl_name: str | None = None,
    tool_body_name: str | None = None,
    bowl_radius: float = 0.0,
    radius_margin: float = 0.0,
    gate_enable: bool = True,
    tool_z_dot_min: float | None = None,
    yaw_err_max_deg: float | None = None,
):
    """Reward forward progress along the explicit scoop path."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)

    delta = metrics.get("scoop_progress_delta", None)
    progress = metrics.get("scoop_progress", None)
    if delta is None and progress is None:
        return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    reward = torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)
    if delta is not None:
        if not torch.is_tensor(delta):
            delta = torch.as_tensor(delta, device=env.device)
        reward = torch.clamp(delta.to(dtype=torch.float32), min=0.0, max=1.0)
    elif progress is not None:
        if not torch.is_tensor(progress):
            progress = torch.as_tensor(progress, device=env.device)
        reward = torch.clamp(progress.to(dtype=torch.float32), min=0.0, max=1.0)

    if waypoint_idx is not None:
        idx = metrics.get("waypoint_idx", None)
        if idx is not None:
            if not torch.is_tensor(idx):
                idx = torch.as_tensor(idx, device=env.device)
            idx = idx.to(dtype=torch.long)
            reward = reward * (idx == int(waypoint_idx)).float()

    if gate_enable:
        reward = reward * _scoop_metrics_gate(
            metrics,
            env,
            command_name,
            bowl_name,
            tool_body_name,
            bowl_radius,
            radius_margin,
            tool_z_dot_min,
            yaw_err_max_deg,
        )
    return reward


def scoop_path_distance_reward(
    env,
    command_name: str,
    std: float,
    waypoint_idx: int | None = 1,
    bowl_name: str | None = None,
    tool_body_name: str | None = None,
    bowl_radius: float = 0.0,
    radius_margin: float = 0.0,
    gate_enable: bool = True,
    tool_z_dot_min: float | None = None,
    yaw_err_max_deg: float | None = None,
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
    if gate_enable:
        reward = reward * _scoop_metrics_gate(
            metrics,
            env,
            command_name,
            bowl_name,
            tool_body_name,
            bowl_radius,
            radius_margin,
            tool_z_dot_min,
            yaw_err_max_deg,
        )
    return reward


def scoop_goal_distance_reward(
    env,
    command_name: str,
    std: float,
    waypoint_idx: int | None = 1,
    bowl_name: str | None = None,
    tool_body_name: str | None = None,
    bowl_radius: float = 0.0,
    radius_margin: float = 0.0,
    gate_enable: bool = True,
    tool_z_dot_min: float | None = None,
    yaw_err_max_deg: float | None = None,
):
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
    reward = torch.exp(-0.5 * (dist / std_t) ** 2)
    if gate_enable:
        reward = reward * _scoop_metrics_gate(
            metrics,
            env,
            command_name,
            bowl_name,
            tool_body_name,
            bowl_radius,
            radius_margin,
            tool_z_dot_min,
            yaw_err_max_deg,
        )
    return reward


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
    bowl_pos_w = None
    if hasattr(bowl, "data") and hasattr(bowl.data, "root_pos_w"):
        bowl_pos_w = bowl.data.root_pos_w
    elif hasattr(bowl, "get_world_poses"):
        bowl_pos_w, _ = bowl.get_world_poses()
    elif hasattr(bowl, "get_world_pose"):
        bowl_pos_w, _ = bowl.get_world_pose()
    if bowl_pos_w is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    if not torch.is_tensor(bowl_pos_w):
        bowl_pos_w = torch.as_tensor(bowl_pos_w, device=env.device, dtype=tool_pos_w.dtype)
    if bowl_pos_w.ndim == 1:
        bowl_pos_w = bowl_pos_w.unsqueeze(0)
    if bowl_pos_w.shape[0] == 1 and tool_pos_w.shape[0] > 1:
        bowl_pos_w = bowl_pos_w.expand(tool_pos_w.shape[0], -1)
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


def waypoint_advance_bonus(env, command_name: str):
    """Reward a single-step bonus when the waypoint index advances."""
    cmd_term = env.command_manager.get_term(command_name)
    metrics = getattr(cmd_term, "metrics", None)
    if isinstance(metrics, dict):
        advance = metrics.get("advance", None)
        if advance is not None:
            return advance.float() if torch.is_tensor(advance) else torch.as_tensor(advance, device=env.device, dtype=torch.float32)
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.float32)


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
        joint2_guard_progress = _env_float("RM65_J2_GUARD_PROGRESS", 0.5)
        scoop_posture_weight = _env_float("RM65_SCOOP_POSTURE_WEIGHT", -0.6)
        scoop_joint2_min = _env_float("RM65_SCOOP_J2_MIN_RAD", joint2_min_rad)
        scoop_joint3_max = _env_float("RM65_SCOOP_J3_MAX_RAD", 0.6)
        scoop_bowl_radius = _env_float("RM65_SCOOP_BOWL_RADIUS_M", 0.06)
        scoop_bowl_rim_height = _env_float("RM65_SCOOP_BOWL_RIM_HEIGHT_M", 0.085)
        scoop_bowl_z_margin = _env_float("RM65_SCOOP_BOWL_Z_MARGIN_M", 0.05)
        scoop_disable_z_limit = _env_flag("RM65_SCOOP_DISABLE_Z_LIMIT", True)
        scoop_joint3_mode = os.getenv("RM65_SCOOP_J3_MODE", "min")
        scoop_joint3_down_thresh = _env_float("RM65_SCOOP_J3_DOWN_THRESH_RAD", 0.1)
        scoop_joint2_up_gain = _env_float("RM65_SCOOP_J2_UP_GAIN", 1.0)
        scoop_posture_reward_weight = _env_float("RM65_SCOOP_POSTURE_REWARD_WEIGHT", 0.4)
        scoop_success_bonus_weight = _env_float("RM65_SCOOP_SUCCESS_BONUS", 2.0)
        scoop_path_progress_weight = _env_float("RM65_SCOOP_PATH_PROGRESS_WEIGHT", 0.3)
        scoop_path_dist_weight = _env_float("RM65_SCOOP_PATH_DIST_WEIGHT", 0.8)
        scoop_path_dist_std = _env_float("RM65_SCOOP_PATH_DIST_STD", 0.25)
        scoop_goal_dist_weight = _env_float("RM65_SCOOP_GOAL_DIST_WEIGHT", 8.0)
        scoop_goal_dist_std = _env_float("RM65_SCOOP_GOAL_DIST_STD", 0.15)
        scoop_tool_align_weight = _env_float("RM65_SCOOP_TOOL_ALIGN_WEIGHT", 12.0)
        scoop_tool_align_std_deg = _env_float("RM65_SCOOP_TOOL_ALIGN_STD_DEG", 7.0)
        scoop_tool_z_align_weight = _env_float("RM65_SCOOP_TOOL_Z_WEIGHT", 10.0)
        scoop_tool_x_align_weight = _env_float("RM65_SCOOP_TOOL_X_WEIGHT", 5.0)
        scoop_spill_weight = _env_float("RM65_SCOOP_SPILL_WEIGHT", 0.0)
        scoop_spill_cos_thresh = _env_float("RM65_SCOOP_SPILL_COS_THRESH", 0.7)
        scoop_spill_progress_min = _env_float("RM65_SCOOP_SPILL_PROGRESS_MIN", 0.2)
        scoop_bowl_radius_weight = _env_float("RM65_SCOOP_BOWL_RADIUS_WEIGHT", -0.03)
        scoop_bowl_radius_margin = _env_float("RM65_SCOOP_BOWL_RADIUS_MARGIN_M", 0.02)
        scoop_bowl_radius_progress_min = _env_float("RM65_SCOOP_BOWL_RADIUS_PROGRESS_MIN", 0.6)
        scoop_gate_enable = _env_flag("RM65_SCOOP_GATE_ENABLE", True)
        scoop_gate_force = _env_flag("RM65_SCOOP_GATE_FORCE", True)
        if scoop_gate_force:
            scoop_gate_enable = True
        scoop_gate_tool_z_min = _env_float("RM65_SCOOP_GATE_TOOL_Z_MIN", 0.75)
        scoop_gate_yaw_err_max_deg = _env_float("RM65_SCOOP_GATE_YAW_ERR_MAX_DEG", 15.0)
        joint5_limit_expand = _env_float("RM65_J5_LIMIT_EXPAND_RAD", 0.12)
        force_lock = os.getenv("RM65_FORCE_LOCK_WAYPOINT", "0").strip().lower() not in ("0", "false", "no", "off")
        photo_start = _env_flag("RM65_PHOTO_START", force_lock)
        scene_cfg_path = os.getenv("RM65_SCENE_CFG", "").strip()
        if not scene_cfg_path:
            scene_cfg_default = REPO_ROOT / "source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/feed/config/rm65/scene_cfg.json"
            if scene_cfg_default.exists():
                scene_cfg_path = str(scene_cfg_default)
        scene_cfg = None
        scene_cfg_root = None
        if scene_cfg_path:
            scene_cfg = _load_scene_cfg(scene_cfg_path)
            scene_cfg_root = scene_cfg.get("scene", scene_cfg)

        self.sim.use_fabric = True
        self.sim.physx.use_gpu = True
        self.sim.device = "cuda:0"

        self.scene.robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(RM65_USD_PATH),
                activate_contact_sensors=False,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False, max_depenetration_velocity=5.0),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False,
                    solver_position_iteration_count=8,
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
                    effort_limit_sim=120.0,
                    stiffness=400.0,
                    damping=40.0,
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
        face_pos_base = (0.5133311748504639, 0.10757913440465927, 0.37103986740112305)
        face_rot_base = (0.608976, -0.019462, -0.012018, -0.792861)
        mouth_world_pos = (
            0.39892640709877014 + MOUTH_DX,
            -0.013288155198097229 + MOUTH_DY,
            0.2042739987373352 + MOUTH_DZ,
        )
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
                rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=True, kinematic_enabled=True),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=bowl_pos,
                rot=bowl_rot,
            ),
        )
        face_scale_tuple = face_scale if isinstance(face_scale, tuple) else (face_scale, face_scale, face_scale)
        self.scene.face = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/Face",
            spawn=sim_utils.UsdFileCfg(
                usd_path="source/isaaclab_assets/data/props/face/face.usd",
                # face asset is authored in meters; keep the small scale so it stays visible in scene
                scale=face_scale_tuple,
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
        # Balance position/attitude: keep position penalty strong, reduce dense pos reward, strengthen attitude.
        self.rewards.end_effector_position_tracking.weight = -1.0
        self.rewards.end_effector_position_tracking_fine_grained.weight = 0.3
        self.rewards.end_effector_position_tracking_fine_grained.params["std"] = 0.3
        self.rewards.end_effector_orientation_tracking.weight = -0.9
        self.rewards.end_effector_orientation_tracking_fine_grained = RewTerm(
            func=mdp.orientation_command_error_tanh,
            weight=2.0,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=["spoon_tip"]), "std": 0.4, "command_name": "ee_pose"},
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
        action_rate_weight = _env_float("RM65_ACTION_RATE_WEIGHT", -0.003)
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
                    "radius_margin": scoop_bowl_radius_margin,
                    "gate_enable": scoop_gate_enable,
                    "tool_z_dot_min": scoop_gate_tool_z_min,
                    "yaw_err_max_deg": scoop_gate_yaw_err_max_deg,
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
                    "radius_margin": scoop_bowl_radius_margin,
                    "gate_enable": scoop_gate_enable,
                    "tool_z_dot_min": scoop_gate_tool_z_min,
                    "yaw_err_max_deg": scoop_gate_yaw_err_max_deg,
                },
            )
        if scoop_goal_dist_weight != 0.0:
            self.rewards.scoop_goal_distance = RewTerm(
                func=scoop_goal_distance_reward,
                weight=scoop_goal_dist_weight,
                params={
                    "command_name": "ee_pose",
                    "waypoint_idx": 1,
                    "std": scoop_goal_dist_std,
                    "bowl_name": "bowl",
                    "tool_body_name": "spoon_tip",
                    "bowl_radius": scoop_bowl_radius,
                    "radius_margin": scoop_bowl_radius_margin,
                    "gate_enable": scoop_gate_enable,
                    "tool_z_dot_min": scoop_gate_tool_z_min,
                    "yaw_err_max_deg": scoop_gate_yaw_err_max_deg,
                },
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

        # Use relative joint position control so joints with 0 default (e.g., joint1/joint6) can still explore
        # large ranges over an episode. With absolute JointPositionAction + default-offset + small scale, these
        # joints remain effectively pinned near 0.
        arm_action_scale = _env_float("RM65_ARM_ACTION_SCALE", 0.003)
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

        # DEBUG toggle via env var (default OFF)
        # 用法：RM65_WAYPOINT_EASY=1 ./isaaclab.sh -p ...
        DEBUG_EASY_MODE = os.getenv("RM65_WAYPOINT_EASY", "0") == "1"
        force_lock = os.getenv("RM65_FORCE_LOCK_WAYPOINT", "0").strip().lower() not in ("0", "false", "no", "off")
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
        tool_yaw_deg += _env_float("RM65_TOOL_YAW_OFFSET_DEG", 0.0)
        tool_frame_yaw_deg = _env_float("RM65_TOOL_FRAME_YAW_DEG", -90.0)
        tool_frame_yaw_deg += _env_float("RM65_TOOL_FRAME_YAW_OFFSET_DEG", 0.0)
        tool_frame_pitch_deg = _env_float("RM65_TOOL_FRAME_PITCH_DEG", 0.0)
        tool_frame_pitch_deg += _env_float("RM65_TOOL_FRAME_PITCH_OFFSET_DEG", 0.0)
        tool_frame_roll_deg = _env_float("RM65_TOOL_FRAME_ROLL_DEG", 0.0)
        tool_frame_roll_deg += _env_float("RM65_TOOL_FRAME_ROLL_OFFSET_DEG", 0.0)
        # Start with zero scoop tilt for reachability; tune via env var if needed.
        scoop_tilt_deg = _env_float("RM65_TUNE_SCOOP_TILT_DEG", 0.0)
        wp_above_z = _env_float("RM65_WP_ABOVE_Z", 0.15)
        wp_bottom_z = _env_float("RM65_WP_BOTTOM_Z", 0.03)
        wp_offset_above = (0.0, 0.0, wp_above_z)
        wp_offset_bottom = (0.0, 0.0, wp_bottom_z)
        scoop_path_enable = _env_flag("RM65_SCOOP_PATH_ENABLE", True)
        scoop_path_mode = os.getenv("RM65_SCOOP_PATH_MODE", "line")
        scoop_path_length = _env_float("RM65_SCOOP_PATH_LENGTH_M", 0.06)
        scoop_path_radius = _env_float("RM65_SCOOP_PATH_RADIUS_M", 0.05)
        scoop_insert_depth = _env_float("RM65_SCOOP_INSERT_DEPTH_M", 0.025)
        scoop_insert_drop = _env_float("RM65_SCOOP_INSERT_DROP_M", 0.02)
        scoop_arc_start_deg = _env_float("RM65_SCOOP_ARC_START_DEG", -60.0)
        scoop_arc_end_deg = _env_float("RM65_SCOOP_ARC_END_DEG", 60.0)
        scoop_inout_height = _env_float("RM65_SCOOP_INOUT_HEIGHT_M", 0.04)
        scoop_inout_fraction = _env_float("RM65_SCOOP_INOUT_FRACTION", 0.2)
        scoop_path_lead = _env_float("RM65_SCOOP_PATH_LEAD", 0.0)

        wp_pos_start = _env_float("RM65_WP_POS_START", 0.30)
        wp_pos_end = _env_float("RM65_WP_POS_END", 0.15)
        wp_ori_start = _env_float("RM65_WP_ORI_START", 1.2)
        wp_ori_end = _env_float("RM65_WP_ORI_END", 0.9)
        wp_hold_start = int(_env_float("RM65_WP_HOLD_START", 1))
        wp_hold_end = int(_env_float("RM65_WP_HOLD_END", 2))
        wp_anneal_steps = int(_env_float("RM65_WP_ANNEAL_STEPS", 30_000))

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
                wp_offset_above=wp_offset_above,
                wp_offset_bottom=wp_offset_bottom,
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
                wp_offset_above=wp_offset_above,
                wp_offset_bottom=wp_offset_bottom,
                debug_vis=False,
            )
        if lock_waypoint_idx is not None:
            self.commands.ee_pose.lock_waypoint_idx = lock_waypoint_idx

        # Append waypoint index to policy observations (normalized scalar in [0, 1]).
        self.observations.policy.waypoint_idx = ObsTerm(
            func=feed_mdp.waypoint_index,
            params={"command_name": "ee_pose", "num_waypoints": 3},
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
