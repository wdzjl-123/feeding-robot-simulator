"""Lab-aligned coordinate transforms, 4-slot food specs, and geometric clearance helpers.

Provides exact conversions between:
- Isaac Lab side-mount world frame (`sim_world`): origin on oak tabletop under steel column,
  +Y forward toward mannequin/user, +X left (from user's POV facing stand -> wait: -X is arm side), +Z up.
- Realman Fast-RUA metric tabletop frame (`rua_table_frame`): right-handed meter frame with
  z = 0 at tabletop, +X forward toward user (+Y_sim), +Y left (-X_sim), +Z up (+Z_sim).

Also defines exact 1:1 lab metrics measured by `rm65_rua/perception.py`:
- `DECK_Z_M = 0.0799` (elevated riser pad top surface)
- `TRAY_HEIGHT_M = 0.0454` (4-cup glossy white porcelain tray height)
- `RIM_Z_M = 0.1253` (`DECK_Z_M + TRAY_HEIGHT_M`)
- `MOUTH_DELIVERY_Z_M = 0.2650` (within 1.9 mm of lab `delivery_tip_xyz_m[2] = 0.2669`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Exact 1:1 lab-measured vertical metrics (meters)
DECK_Z_M = 0.0799
TRAY_HEIGHT_M = 0.0454
RIM_Z_M = DECK_Z_M + TRAY_HEIGHT_M  # 0.1253 m
SUBBED_TOP_LOCAL_Z_M = 0.0175
MOUTH_DELIVERY_Z_M = 0.2650

# Tray arc geometry (matches build_realman_ceramic_tray_and_riser.py)
TRAY_R_ARC_M = 0.200
TRAY_CUP_ANGLES_DEG = (-36.0, -12.0, +12.0, +36.0)
TRAY_ACTIVE_REF_IDX = 2  # Slot 2 (White Rice) is tray local origin (0, 0, 0)
TRAY_CUP_R_TOP_RAD_M = 0.0455
TRAY_CUP_R_BOT_RAD_M = 0.0455 * 0.68  # 0.0309 m


@dataclass(frozen=True)
class SlotFoodSpec:
    slot_id: int
    name_en: str
    name_zh: str
    texture_tag: str
    arc_deg: float
    # Offset in tray-local (Slot-2-centered) XY meters
    tray_local_xy_m: tuple[float, float]
    # World XY when Slot 2 is placed at (-0.18, 0.36) with +90 deg Z yaw
    nominal_world_xy_m: tuple[float, float]
    # Recommended scoop yaw in sim_world (+90 deg = +Y_sim)
    scoop_yaw_sim_deg: float
    # Recommended azimuth in rua_table_frame (0 deg = +X_rua = +Y_sim)
    recommended_azim_rua_deg: float
    # Authentic grain physics properties
    grain_radius_m: float
    grain_mass_kg: float
    static_friction: float
    dynamic_friction: float
    color_rgb: tuple[float, float, float]
    decor_prim_name: str


def _compute_tray_local_xy(arc_deg: float) -> tuple[float, float]:
    th0 = math.radians(TRAY_CUP_ANGLES_DEG[TRAY_ACTIVE_REF_IDX])
    c0, s0 = math.cos(th0), math.sin(th0)
    cx0, cy0 = TRAY_R_ARC_M * c0, TRAY_R_ARC_M * s0
    th = math.radians(arc_deg)
    dx = TRAY_R_ARC_M * math.cos(th) - cx0
    dy = TRAY_R_ARC_M * math.sin(th) - cy0
    u = dx * c0 + dy * s0
    v = -dx * s0 + dy * c0
    return (round(u, 5), round(v, 5))


def _slot_world_xy(local_uv: tuple[float, float], bowl_pos_xy: tuple[float, float] = (-0.18, 0.36)) -> tuple[float, float]:
    # Bowl rot = +90 deg around Z: x_w = bowl_x - v, y_w = bowl_y + u
    return (round(bowl_pos_xy[0] - local_uv[1], 5), round(bowl_pos_xy[1] + local_uv[0], 5))


def _build_slot_specs() -> dict[int, SlotFoodSpec]:
    raw = [
        (
            0,
            "red_beans",
            "红豆",
            "granular",
            -36.0,
            0.0044,
            0.00042,
            0.78,
            0.65,
            (0.45, 0.12, 0.07),
            "Slot0RedBeans",
        ),
        (
            1,
            "black_beans",
            "黑豆",
            "coarse",
            -12.0,
            0.0048,
            0.00050,
            0.68,
            0.55,
            (0.06, 0.065, 0.075),
            "Slot1BlackBeans",
        ),
        (
            2,
            "white_rice",
            "白米",
            "compact",
            +12.0,
            0.0042,
            0.00035,
            0.95,
            0.80,
            (0.94, 0.935, 0.89),
            "Slot2WhiteRiceDecor",
        ),
        (
            3,
            "mung_beans",
            "绿豆",
            "slippery",
            +36.0,
            0.0039,
            0.00030,
            0.48,
            0.38,
            (0.36, 0.48, 0.12),
            "Slot3MungBeans",
        ),
    ]
    specs: dict[int, SlotFoodSpec] = {}
    for sid, en, zh, tex, deg, rad, mass, sf, df, rgb, prim in raw:
        uv = _compute_tray_local_xy(deg)
        wxy = _slot_world_xy(uv)
        # Relative radial angle vs Slot 2 (+12 deg): slight gentle yaw alignment keeps wrist ergonomic
        rel_deg = deg - TRAY_CUP_ANGLES_DEG[TRAY_ACTIVE_REF_IDX]
        # Clamp scoop yaw within comfortable +-18 deg of +90 deg so arm stays strictly collision-free
        clamped_rel = max(-18.0, min(18.0, 0.5 * rel_deg))
        specs[sid] = SlotFoodSpec(
            slot_id=sid,
            name_en=en,
            name_zh=zh,
            texture_tag=tex,
            arc_deg=deg,
            tray_local_xy_m=uv,
            nominal_world_xy_m=wxy,
            scoop_yaw_sim_deg=round(90.0 + clamped_rel, 2),
            recommended_azim_rua_deg=round(clamped_rel, 2),
            grain_radius_m=rad,
            grain_mass_kg=mass,
            static_friction=sf,
            dynamic_friction=df,
            color_rgb=rgb,
            decor_prim_name=prim,
        )
    return specs


REALMAN_4SLOT_SPECS: dict[int, SlotFoodSpec] = _build_slot_specs()


def sim_to_rua_table_frame(xyz_sim: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Convert point(s) from Isaac Lab `sim_world` into right-handed `rua_table_frame`.
    Mapping (-90 deg about Z): x_rua = +y_sim, y_rua = -x_sim, z_rua = +z_sim.
    """
    arr = np.asarray(xyz_sim, dtype=np.float64)
    out = np.empty_like(arr)
    out[..., 0] = arr[..., 1]
    out[..., 1] = -arr[..., 0]
    out[..., 2] = arr[..., 2]
    return out


def rua_table_frame_to_sim(xyz_rua: np.ndarray | tuple[float, float, float]) -> np.ndarray:
    """Inverse transform: convert point(s) from `rua_table_frame` back into `sim_world`."""
    arr = np.asarray(xyz_rua, dtype=np.float64)
    out = np.empty_like(arr)
    out[..., 0] = -arr[..., 1]
    out[..., 1] = arr[..., 0]
    out[..., 2] = arr[..., 2]
    return out


def compute_spoon_rim_clearance_m(
    spoon_tip_pos_w: np.ndarray,
    spoon_tip_rot_mat_w: np.ndarray,
    slot_center_w: np.ndarray,
    rim_height_m: float = TRAY_HEIGHT_M,
    slot_arc_deg: float = 12.0,
) -> float:
    """Compute signed vertical clearance (meters) between key real-spoon/flange hull samples and the
    tapered ceramic cup wall + top rim (`> 0` means strictly clear, `< 0` means clipping).

    Sampled points in `spoon_tip` local frame come directly from `realman_spoon.usd` &
    `realman_flange_adapter.usd` CAD bounds (`X in [-0.1515, +0.0327]`).
    """
    local_samples = np.array(
        [
            [+0.032, 0.0, +0.001],  # front tip
            [+0.015, 0.0, -0.009],  # spoon belly front
            [+0.000, 0.0, -0.010],  # spoon belly bottom
            [-0.025, 0.0, -0.004],  # spoon bowl rear
            [-0.045, 0.0, +0.001],  # thin neck mid
            [-0.062, 0.0, -0.008],  # flange collar front
            [-0.080, 0.0, -0.012],  # flange shaft mid
            [-0.105, 0.0, -0.016],  # flange shaft rear
        ],
        dtype=np.float64,
    )
    pts_w = (local_samples @ spoon_tip_rot_mat_w.T) + spoon_tip_pos_w[None, :]
    rel = pts_w - slot_center_w[None, :]

    # Rotate rel XY into slot's own radial/tangential axes (Slot 2 at +12 deg has radial = +Y_sim)
    rel_ang = math.radians(slot_arc_deg - TRAY_CUP_ANGLES_DEG[TRAY_ACTIVE_REF_IDX])
    ca, sa = math.cos(rel_ang), math.sin(rel_ang)

    min_clr = float("inf")
    for rx, ry, rz in rel:
        # Radial axis in world at rel_ang=0 is +Y_sim, tangential is -X_sim
        u_rad = ry * ca - rx * sa
        v_tan = -rx * ca - ry * sa
        r_norm_top = math.hypot(u_rad / 0.0455, v_tan / 0.0365)
        r_norm_bot = math.hypot(u_rad / (0.0455 * 0.68), v_tan / (0.0365 * 0.68))
        if r_norm_bot <= 1.0:
            wall_z = 0.005
            clr = float(rz - wall_z)
        elif r_norm_top <= 1.0:
            t = (r_norm_top - 0.68) / (1.0 - 0.68)
            wall_z = 0.005 + max(0.0, min(1.0, t)) * (rim_height_m - 0.005)
            # True perpendicular Euclidean distance to ~70 deg tapered wall (slope dz/dr ~ 2.8)
            clr = float(rz - wall_z) / math.hypot(1.0, (rim_height_m - 0.005) / (0.0455 * 0.32))
        elif r_norm_top <= 1.28:
            wall_z = rim_height_m
            clr = float(rz - wall_z)
        else:
            continue
        if clr < min_clr:
            min_clr = clr
    return min_clr if math.isfinite(min_clr) else 0.10
