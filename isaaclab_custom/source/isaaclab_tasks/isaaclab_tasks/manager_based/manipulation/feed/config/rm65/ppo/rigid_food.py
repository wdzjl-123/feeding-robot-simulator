from __future__ import annotations

import math
import os

import torch
from isaaclab.assets import RigidObjectCollection
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def _env_flag(name: str, default: bool = True) -> bool:
    value = os.getenv(name, "1" if default else "0").strip().lower()
    return value not in ("0", "false", "no", "off")


def _smoothstep01(x: torch.Tensor) -> torch.Tensor:
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _resolve_env_ids(env, env_ids) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if isinstance(env_ids, slice):
        if env_ids == slice(None):
            return torch.arange(env.num_envs, device=env.device, dtype=torch.long)
        start = 0 if env_ids.start is None else int(env_ids.start)
        stop = env.num_envs if env_ids.stop is None else int(env_ids.stop)
        step = 1 if env_ids.step is None else int(env_ids.step)
        return torch.arange(start, stop, step, device=env.device, dtype=torch.long)
    if torch.is_tensor(env_ids):
        return env_ids.to(device=env.device, dtype=torch.long).view(-1)
    return torch.as_tensor([int(x) for x in env_ids], device=env.device, dtype=torch.long)


def _get_bowl_pose_w(env, bowl_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    bowl = env.scene[bowl_name]
    bowl_pos = getattr(getattr(bowl, "data", None), "root_pos_w", None)
    bowl_quat = getattr(getattr(bowl, "data", None), "root_quat_w", None)
    if bowl_pos is None or bowl_quat is None:
        try:
            cfg_scene = getattr(getattr(env, "cfg", None), "scene", None)
            cfg_bowl = getattr(cfg_scene, bowl_name, None) if cfg_scene is not None else None
            cfg_init = getattr(cfg_bowl, "init_state", None) if cfg_bowl is not None else None
            cfg_pos = getattr(cfg_init, "pos", None) if cfg_init is not None else None
            cfg_rot = getattr(cfg_init, "rot", None) if cfg_init is not None else None
            origins = getattr(env.scene, "env_origins", None)
            if cfg_pos is not None and cfg_rot is not None and origins is not None:
                origins = torch.as_tensor(origins, device=env.device, dtype=torch.float32)
                if origins.ndim == 1:
                    origins = origins.unsqueeze(0)
                bowl_pos = origins + torch.as_tensor(cfg_pos, device=env.device, dtype=torch.float32).view(1, 3)
                bowl_quat = torch.as_tensor(cfg_rot, device=env.device, dtype=torch.float32).view(1, 4)
                if bowl_quat.shape[0] == 1 and bowl_pos.shape[0] > 1:
                    bowl_quat = bowl_quat.expand(bowl_pos.shape[0], -1)
        except Exception:
            bowl_pos = None
            bowl_quat = None
    if bowl_pos is None or bowl_quat is None:
        raise RuntimeError(f"Unable to read bowl pose from scene entity '{bowl_name}'.")
    if bowl_pos.ndim == 1:
        bowl_pos = bowl_pos.unsqueeze(0)
    if bowl_quat.ndim == 1:
        bowl_quat = bowl_quat.unsqueeze(0)
    return bowl_pos, bowl_quat


def _rigid_food_cache(env) -> dict:
    cache = getattr(env, "_rigid_food_cache", None)
    if cache is None or cache["last_ratio"].shape[0] != env.num_envs:
        cache = {
            "last_ratio": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
            "peak_ratio": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
            "last_step": torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long),
            "ratio": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
            "delta": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
            "delta_pos": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
            "delta_neg": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
            "peak_delta": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
            "spill": torch.zeros(env.num_envs, device=env.device, dtype=torch.float32),
        }
        env._rigid_food_cache = cache
    return cache


def _sample_cylinder_points(
    *,
    radius: float,
    z_min: float,
    z_max: float,
    spacing_xy: float,
    spacing_z: float,
    count: int,
    device: str,
    dtype: torch.dtype,
) -> torch.Tensor:
    if count <= 0:
        return torch.zeros((0, 3), device=device, dtype=dtype)
    xs = torch.arange(-radius, radius + 1.0e-9, spacing_xy, device=device, dtype=dtype)
    ys = torch.arange(-radius, radius + 1.0e-9, spacing_xy, device=device, dtype=dtype)
    zs = torch.arange(z_min, z_max + 1.0e-9, spacing_z, device=device, dtype=dtype)
    rows = []
    r_sq = float(radius) * float(radius)
    for z in zs.tolist():
        for x in xs.tolist():
            for y in ys.tolist():
                if x * x + y * y <= r_sq:
                    rows.append((float(x), float(y), float(z)))
    if not rows:
        return torch.zeros((0, 3), device=device, dtype=dtype)
    pts = torch.as_tensor(rows, device=device, dtype=dtype)
    if pts.shape[0] >= count:
        if pts.shape[0] == count:
            return pts
        # Spread selected points over the full fill volume instead of taking the first lexicographic slab.
        idx = torch.linspace(0, pts.shape[0] - 1, count, device=device, dtype=torch.float32)
        return pts[idx.round().to(dtype=torch.long)]
    repeats = int(math.ceil(float(count) / float(pts.shape[0])))
    pts = pts.repeat((repeats, 1))
    return pts[:count]


def _food_positions_tool_frame(
    env,
    *,
    asset_name: str,
    tool_body_name: str,
) -> torch.Tensor:
    food: RigidObjectCollection = env.scene[asset_name]
    robot = env.scene["robot"]
    if not hasattr(_food_positions_tool_frame, "_tool_id_cache"):
        _food_positions_tool_frame._tool_id_cache = {}
    cache = _food_positions_tool_frame._tool_id_cache
    key = (id(robot), tool_body_name)
    if key not in cache:
        cache[key] = int(robot.find_bodies(tool_body_name)[0][0])
    tool_id = cache[key]
    tool_pos = robot.data.body_pos_w[:, tool_id]
    tool_quat = robot.data.body_quat_w[:, tool_id]
    food_pos = food.data.object_pos_w
    quat = tool_quat.unsqueeze(1).expand(-1, food_pos.shape[1], -1)
    tool_pos_exp = tool_pos.unsqueeze(1).expand_as(food_pos)
    return math_utils.quat_apply_inverse(quat, food_pos - tool_pos_exp)


def _inside_spoon_mask(
    env,
    local: torch.Tensor,
    spoon_box: tuple[float, float, float, float, float] | dict,
) -> torch.Tensor:
    """Classify tool-local grain positions using calibrated cavity SDF or legacy AABB."""
    if isinstance(spoon_box, dict) and str(spoon_box.get("mode", "")).strip().lower() == "cavity_sdf":
        from . import food_particles

        cavity_sdf = food_particles._ensure_cavity_sdf_cache(env, spoon_box)
        if cavity_sdf is not None:
            grid, origin, voxel_size = cavity_sdf
            query = local.reshape(-1, 3)
            offset = torch.as_tensor(
                spoon_box.get("offset", (0.0, 0.0, 0.0)),
                device=query.device,
                dtype=query.dtype,
            )
            query = query - offset.view(1, 3)
            rotation = torch.as_tensor(
                spoon_box.get("rot_wxyz", (1.0, 0.0, 0.0, 0.0)),
                device=query.device,
                dtype=query.dtype,
            ).view(1, 4)
            rotation = rotation / torch.linalg.vector_norm(rotation, dim=-1, keepdim=True).clamp_min(1.0e-9)
            if not (float(rotation[0, 0]) == 1.0 and float(torch.abs(rotation[0, 1:]).sum()) == 0.0):
                query = math_utils.quat_apply(rotation.expand(query.shape[0], -1), query)
            sdf_values = food_particles._trilinear_sample_sdf(
                grid,
                origin,
                voxel_size,
                query,
                fill_value=float(spoon_box.get("fill_value", 1.0)),
            )
            threshold = food_particles._sdf_threshold_from_cfg(env, spoon_box)
            return (sdf_values <= threshold).view(*local.shape[:-1])
        fallback = spoon_box.get("fallback", None)
        if isinstance(fallback, (tuple, list)) and len(fallback) == 5:
            spoon_box = tuple(float(v) for v in fallback)
        else:
            return torch.zeros(local.shape[:-1], device=local.device, dtype=torch.bool)

    x_min, x_max, y_half, z_min, z_max = (float(v) for v in spoon_box)
    return (
        (local[..., 0] >= x_min)
        & (local[..., 0] <= x_max)
        & (torch.abs(local[..., 1]) <= y_half)
        & (local[..., 2] >= z_min)
        & (local[..., 2] <= z_max)
    )


def _ratio_and_spill(
    env,
    *,
    asset_name: str,
    tool_body_name: str,
    spoon_box: tuple[float, float, float, float, float] | dict,
    spill_height_z: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    food: RigidObjectCollection = env.scene[asset_name]
    local = _food_positions_tool_frame(env, asset_name=asset_name, tool_body_name=tool_body_name)
    inside = _inside_spoon_mask(env, local, spoon_box)
    ratio = inside.to(dtype=torch.float32).mean(dim=1)
    spill = torch.zeros_like(ratio)
    if spill_height_z is not None:
        below = food.data.object_pos_w[..., 2] <= float(spill_height_z)
        spill = below.to(dtype=torch.float32).mean(dim=1)
    return ratio, spill


def _command_metric_tensor(env, command_name: str, key: str, default: float = 0.0) -> torch.Tensor:
    try:
        cmd_term = env.command_manager.get_term(command_name)
    except Exception:
        return torch.full((env.num_envs,), float(default), device=env.device, dtype=torch.float32)
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return torch.full((env.num_envs,), float(default), device=env.device, dtype=torch.float32)
    value = metrics.get(key, None)
    if value is None:
        return torch.full((env.num_envs,), float(default), device=env.device, dtype=torch.float32)
    if not torch.is_tensor(value):
        value = torch.as_tensor(value, device=env.device)
    return value.to(device=env.device, dtype=torch.float32)


def _waypoint_gate(env, command_name: str, waypoint_idx: int | None) -> torch.Tensor:
    if waypoint_idx is None:
        return torch.ones(env.num_envs, device=env.device, dtype=torch.float32)
    idx = _command_metric_tensor(env, command_name, "waypoint_idx", default=-1.0).to(dtype=torch.long)
    return (idx == int(waypoint_idx)).to(dtype=torch.float32)


def _sweep_gate(env, command_name: str, progress_min: float, progress_band: float) -> torch.Tensor:
    progress = _command_metric_tensor(env, command_name, "scoop_sweep_prog_raw_max", default=0.0)
    if float(progress_min) <= 0.0:
        return torch.ones_like(progress)
    if float(progress_band) <= 0.0:
        return (progress >= float(progress_min)).to(dtype=torch.float32)
    x = (progress - float(progress_min)) / max(float(progress_band), 1.0e-6)
    return _smoothstep01(x)


def _lift_gate(
    env,
    *,
    bowl_name: str,
    tool_body_name: str,
    rim_height: float,
    lift_margin: float,
    lift_band: float,
) -> torch.Tensor:
    bowl_pos, _ = _get_bowl_pose_w(env, bowl_name)
    robot = env.scene["robot"]
    if not hasattr(_lift_gate, "_tool_id_cache"):
        _lift_gate._tool_id_cache = {}
    cache = _lift_gate._tool_id_cache
    key = (id(robot), tool_body_name)
    if key not in cache:
        cache[key] = int(robot.find_bodies(tool_body_name)[0][0])
    tool_id = cache[key]
    tool_z = robot.data.body_pos_w[:, tool_id, 2]
    target_z = bowl_pos[:, 2] + float(rim_height) + float(lift_margin)
    if float(lift_band) <= 0.0:
        return (tool_z >= target_z).to(dtype=torch.float32)
    x = (tool_z - target_z) / max(float(lift_band), 1.0e-6)
    return _smoothstep01(x.to(dtype=torch.float32))


def _log_metrics(
    env,
    *,
    ratio: torch.Tensor,
    peak_ratio: torch.Tensor,
    spill: torch.Tensor,
    carry_ratio: torch.Tensor | None = None,
) -> None:
    try:
        cmd_term = env.command_manager.get_term("ee_pose")
    except Exception:
        return
    metrics = getattr(cmd_term, "metrics", None)
    if not isinstance(metrics, dict):
        return

    def _ensure(name: str) -> torch.Tensor:
        value = metrics.get(name, None)
        if not torch.is_tensor(value) or value.shape != ratio.shape:
            value = torch.zeros_like(ratio)
            metrics[name] = value
        return value

    # Mirror the per-env episode cache directly so CommandManager.reset() logs accurate
    # end-of-episode values and new episodes start cleanly from 0 on their first step.
    _ensure("scoop_yield_max").copy_(peak_ratio)
    _ensure("scoop_yield_end").copy_(ratio)
    _ensure("spill_rate_max").copy_(spill)
    _ensure("spill_rate_end").copy_(spill)
    carry_val = ratio if carry_ratio is None else carry_ratio
    _ensure("carry_yield_max").copy_(peak_ratio)
    _ensure("carry_yield_end").copy_(carry_val)


def _ratio_delta_cached(
    env,
    *,
    asset_name: str,
    tool_body_name: str,
    spoon_box: tuple[float, float, float, float, float] | dict,
    spill_height_z: float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cache = _rigid_food_cache(env)
    step = int(getattr(env, "common_step_counter", 0))
    stale_mask = cache["last_step"] != step
    if torch.any(stale_mask):
        ratio, spill = _ratio_and_spill(
            env,
            asset_name=asset_name,
            tool_body_name=tool_body_name,
            spoon_box=spoon_box,
            spill_height_z=spill_height_z,
        )
        # Update only stale environments so partial resets never corrupt active envs at the same step.
        delta_new = ratio - cache["last_ratio"]
        peak_delta_new = torch.clamp(ratio - cache["peak_ratio"], min=0.0)
        new_peak = torch.maximum(cache["peak_ratio"], ratio)

        cache["ratio"] = torch.where(stale_mask, ratio, cache["ratio"])
        cache["delta"] = torch.where(stale_mask, delta_new, cache["delta"])
        cache["delta_pos"] = torch.where(stale_mask, torch.clamp(delta_new, min=0.0), cache["delta_pos"])
        cache["delta_neg"] = torch.where(stale_mask, torch.clamp(-delta_new, min=0.0), cache["delta_neg"])
        cache["peak_delta"] = torch.where(stale_mask, peak_delta_new, cache["peak_delta"])
        cache["last_ratio"] = torch.where(stale_mask, ratio, cache["last_ratio"])
        cache["peak_ratio"] = torch.where(stale_mask, new_peak, cache["peak_ratio"])
        cache["spill"] = torch.where(stale_mask, spill, cache["spill"])
        cache["last_step"] = torch.where(stale_mask, torch.full_like(cache["last_step"], step), cache["last_step"])
        _log_metrics(env, ratio=cache["ratio"], peak_ratio=cache["peak_ratio"], spill=cache["spill"])
    return (
        cache["ratio"],
        cache["delta"],
        cache["delta_pos"],
        cache["delta_neg"],
        cache["peak_delta"],
        cache["spill"],
    )


def reset_rigid_food(
    env,
    env_ids,
    *,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("food_rigid"),
    bowl_name: str,
    fill_radius: float,
    fill_z_min: float,
    fill_z_max: float,
    spacing_xy: float,
    spacing_z: float,
    local_offset_xy: tuple[float, float] = (0.0, 0.0),
    default_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> None:
    env_ids_t = _resolve_env_ids(env, env_ids)
    if env_ids_t.numel() == 0:
        return
    food: RigidObjectCollection = env.scene[asset_cfg.name]
    bowl_pos, bowl_quat = _get_bowl_pose_w(env, bowl_name)
    default_state = food.data.default_object_state[env_ids_t].clone()
    num_objects = int(food.num_objects)
    local_pts = _sample_cylinder_points(
        radius=float(fill_radius),
        z_min=float(fill_z_min),
        z_max=float(fill_z_max),
        spacing_xy=float(spacing_xy),
        spacing_z=float(spacing_z),
        count=num_objects,
        device=env.device,
        dtype=default_state.dtype,
    )
    if local_pts.shape[0] != num_objects:
        raise RuntimeError(f"Rigid food reset expected {num_objects} points, got {local_pts.shape[0]}.")
    if abs(float(local_offset_xy[0])) > 1.0e-9 or abs(float(local_offset_xy[1])) > 1.0e-9:
        local_pts = local_pts.clone()
        local_pts[:, 0] += float(local_offset_xy[0])
        local_pts[:, 1] += float(local_offset_xy[1])
    quat = bowl_quat[env_ids_t].unsqueeze(1).expand(-1, num_objects, -1)
    pos = bowl_pos[env_ids_t].unsqueeze(1) + math_utils.quat_apply(quat, local_pts.unsqueeze(0).expand(len(env_ids_t), -1, -1))
    state = default_state
    state[..., :3] = pos
    state[..., 3:7] = torch.as_tensor(default_quat_wxyz, device=env.device, dtype=state.dtype).view(1, 1, 4)
    state[..., 7:13] = 0.0
    food.write_object_state_to_sim(state, env_ids=env_ids_t)
    food.reset(env_ids=env_ids_t)
    cache = _rigid_food_cache(env)
    cache["last_ratio"][env_ids_t] = 0.0
    cache["peak_ratio"][env_ids_t] = 0.0
    cache["ratio"][env_ids_t] = 0.0
    cache["delta"][env_ids_t] = 0.0
    cache["delta_pos"][env_ids_t] = 0.0
    cache["delta_neg"][env_ids_t] = 0.0
    cache["peak_delta"][env_ids_t] = 0.0
    cache["spill"][env_ids_t] = 0.0
    cache["last_step"][env_ids_t] = -1
    # NOTE: Do NOT zero cmd_term.metrics here! In ManagerBasedRLEnv._reset_idx(),
    # event_manager.apply(mode="reset") runs BEFORE command_manager.reset(), so zeroing
    # metrics here would erase episode yield metrics before they are logged to extras["log"].


def rigid_food_in_spoon_ratio(
    env,
    *,
    asset_name: str = "food_rigid",
    tool_body_name: str = "spoon_tip",
    spoon_box: tuple[float, float, float, float, float] | dict,
) -> torch.Tensor:
    ratio, _, _, _, _, _ = _ratio_delta_cached(
        env,
        asset_name=asset_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        spill_height_z=None,
    )
    return ratio


def rigid_food_centroid_rel_spoon(
    env,
    *,
    asset_name: str = "food_rigid",
    tool_body_name: str = "spoon_tip",
    scale: float = 0.25,
    clip_max: float = 2.0,
) -> torch.Tensor:
    """Mean food grain position expressed in the spoon_tip frame, scaled to O(1)."""
    local = _food_positions_tool_frame(env, asset_name=asset_name, tool_body_name=tool_body_name)
    centroid_local = local.mean(dim=1)
    denom = max(float(scale), 1.0e-6)
    obs = centroid_local / denom
    if clip_max is not None and float(clip_max) > 0.0:
        obs = torch.clamp(obs, -float(clip_max), float(clip_max))
    return obs.to(dtype=torch.float32)


def spoon_cavity_up_z(
    env,
    *,
    tool_body_name: str = "spoon_tip",
    local_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> torch.Tensor:
    """World +Z alignment of the spoon cavity's local up axis, in [-1, 1] with shape (num_envs, 1)."""
    robot = env.scene["robot"]
    if not hasattr(spoon_cavity_up_z, "_tool_id_cache"):
        spoon_cavity_up_z._tool_id_cache = {}
    cache = spoon_cavity_up_z._tool_id_cache
    key = (id(robot), tool_body_name)
    if key not in cache:
        cache[key] = int(robot.find_bodies(tool_body_name)[0][0])
    tool_id = cache[key]
    tool_quat = robot.data.body_quat_w[:, tool_id]
    up_vec = torch.as_tensor(local_up, device=tool_quat.device, dtype=tool_quat.dtype).view(1, 3)
    up_vec = up_vec / torch.linalg.vector_norm(up_vec, dim=-1, keepdim=True).clamp_min(1.0e-9)
    up_world = math_utils.quat_apply(tool_quat, up_vec.expand(tool_quat.shape[0], -1))
    return up_world[:, 2:3].clamp(-1.0, 1.0).to(dtype=torch.float32)


def rigid_food_capture_delta_reward(
    env,
    *,
    command_name: str,
    bowl_name: str,
    rim_height: float,
    lift_margin: float,
    lift_band: float,
    asset_name: str = "food_rigid",
    tool_body_name: str = "spoon_tip",
    spoon_box: tuple[float, float, float, float, float] | dict,
    progress_gate_start: float = 0.15,
    progress_gate_band: float = 0.10,
    waypoint_idx: int | None = 1,
) -> torch.Tensor:
    """Reward new high-water-mark capture ratio so oscillation inside the bowl cannot farm reward."""
    _, _, _, _, peak_delta, _ = _ratio_delta_cached(
        env,
        asset_name=asset_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        spill_height_z=None,
    )
    gate = _waypoint_gate(env, command_name, waypoint_idx) * _sweep_gate(
        env, command_name, progress_gate_start, progress_gate_band
    )
    return (peak_delta * gate).to(dtype=torch.float32)


def rigid_food_carry_reward(
    env,
    *,
    command_name: str,
    bowl_name: str,
    rim_height: float,
    lift_margin: float,
    lift_band: float,
    asset_name: str = "food_rigid",
    tool_body_name: str = "spoon_tip",
    spoon_box: tuple[float, float, float, float, float] | dict,
    progress_gate_start: float = 0.25,
    progress_gate_band: float = 0.15,
    waypoint_idx: int | None = None,
) -> torch.Tensor:
    ratio, _, _, _, _, _ = _ratio_delta_cached(
        env,
        asset_name=asset_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        spill_height_z=None,
    )
    lift = _lift_gate(
        env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        rim_height=rim_height,
        lift_margin=lift_margin,
        lift_band=lift_band,
    )
    gate = _waypoint_gate(env, command_name, waypoint_idx) * _sweep_gate(
        env, command_name, progress_gate_start, progress_gate_band
    )
    return (ratio * lift * gate).to(dtype=torch.float32)


def rigid_food_transport_reward(
    env,
    *,
    command_name: str,
    asset_name: str = "food_rigid",
    tool_body_name: str = "spoon_tip",
    spoon_box: tuple[float, float, float, float, float] | dict,
    final_gate_scale: float = 1.0,
) -> torch.Tensor:
    ratio, _, _, _, _, _ = _ratio_delta_cached(
        env,
        asset_name=asset_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        spill_height_z=None,
    )
    final_reached = _command_metric_tensor(env, command_name, "final_reached", default=0.0)
    return (ratio * final_reached * float(final_gate_scale)).to(dtype=torch.float32)


def rigid_food_loss_penalty(
    env,
    *,
    command_name: str,
    bowl_name: str,
    rim_height: float,
    lift_margin: float,
    lift_band: float,
    asset_name: str = "food_rigid",
    tool_body_name: str = "spoon_tip",
    spoon_box: tuple[float, float, float, float, float] | dict,
    progress_gate_start: float = 0.25,
    progress_gate_band: float = 0.15,
    waypoint_idx: int | None = None,
) -> torch.Tensor:
    _, _, _, delta_neg, _, _ = _ratio_delta_cached(
        env,
        asset_name=asset_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        spill_height_z=None,
    )
    lift = _lift_gate(
        env,
        bowl_name=bowl_name,
        tool_body_name=tool_body_name,
        rim_height=rim_height,
        lift_margin=lift_margin,
        lift_band=lift_band,
    )
    gate = _waypoint_gate(env, command_name, waypoint_idx) * _sweep_gate(
        env, command_name, progress_gate_start, progress_gate_band
    )
    return (delta_neg * lift * gate).to(dtype=torch.float32)


def rigid_food_transport_success(
    env,
    *,
    command_name: str,
    asset_name: str = "food_rigid",
    tool_body_name: str = "spoon_tip",
    spoon_box: tuple[float, float, float, float, float] | dict,
    ratio_threshold: float = 0.06,
) -> torch.Tensor:
    ratio, _, _, _, _, _ = _ratio_delta_cached(
        env,
        asset_name=asset_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        spill_height_z=None,
    )
    final_reached = _command_metric_tensor(env, command_name, "final_reached", default=0.0) > 0.5
    return final_reached & (ratio >= float(ratio_threshold))


def rigid_food_transport_success_bonus(
    env,
    *,
    command_name: str,
    asset_name: str = "food_rigid",
    tool_body_name: str = "spoon_tip",
    spoon_box: tuple[float, float, float, float, float] | dict,
    ratio_threshold: float = 0.06,
) -> torch.Tensor:
    """One-shot terminal bonus when food is delivered to the mouth, strictly dominating hovering."""
    ratio, _, _, _, _, _ = _ratio_delta_cached(
        env,
        asset_name=asset_name,
        tool_body_name=tool_body_name,
        spoon_box=spoon_box,
        spill_height_z=None,
    )
    final_reached = _command_metric_tensor(env, command_name, "final_reached", default=0.0) > 0.5
    success = final_reached & (ratio >= float(ratio_threshold))
    return torch.where(success, 1.0 + 4.0 * ratio, torch.zeros_like(ratio)).to(dtype=torch.float32)
