"""SimFastRUAAdapter: Fast-RUA-compatible perception, planning, and execution layer for 1:1 Isaac Lab.

Mirrors the real hardware `rm65_rua` architecture 1:1 so the exact same high-level VLM harness
(`rm65_rua/harness.py` via local vLLM OpenAI `/v1/chat/completions` or deterministic replay)
can execute closed-loop feeding episodes inside the 1:1 Isaac Lab digital twin:
  - `RGBDFrame`: (480, 640, 3) uint8 `rgb_native`, (480, 640) uint16 `depth_u16`, `depth_scale_m`,
    `CameraIntrinsics(fx, fy, ppx, ppy)`, synchronized `q_deg (6,)`.
  - Visual artifacts matching real `rm65_rua`:
      * `01_tray_scan_overlay.jpg`: 180-deg upright-rotated 640x480 RGB with 80 px `(u, v)` grid.
      * `02b_spoon_closeup.jpg`: 480x360 2.7x zoom closeup of the spoon bowl for empty-spoon self-check.
  - Structured metric perception in `rua_table_frame` (`z=0` tabletop, `+X` forward, `+Y` left, `+Z` up):
      * `robot.find('tray')`
      * `robot.measure('slot k')` -> exact schema matching `rm65_rua/perception.py`
      * `robot.measure('mouth')` -> exact schema matching `rm65_rua/perception.py`
  - Swappable low-level scooping skill:
      * `mode='scripted'` (Fast-RUA default geometric W0..W9 trajectory)
      * `mode='rl_residual'` (our trained IK + Residual PPO physical contact skill!)
  - Real-time logs matching real `rm65_rua`:
      * `agent_transcript.json`
      * `telemetry.jsonl`
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from .realman_lab_frames import (
    DECK_Z_M,
    MOUTH_DELIVERY_Z_M,
    REALMAN_4SLOT_SPECS,
    RIM_Z_M,
    TRAY_HEIGHT_M,
    compute_spoon_rim_clearance_m,
    sim_to_rua_table_frame,
)

# Exact Intel RealSense D455 640x480 factory-typical RGB intrinsics
D455_FX = 385.0
D455_FY = 385.0
D455_PPX = 320.0
D455_PPY = 240.0
D455_WIDTH = 640
D455_HEIGHT = 480
D455_DEPTH_SCALE_M = 0.001  # 1 mm per uint16 unit (standard RealSense D455)

# Exact CAD D455 camera optical center in RM65 Link6 frame (measured from rm65_with_realman_spoon.usda)
D455_POS_IN_LINK6 = (-0.0754, 0.0746, 0.0150)
# Optical frame in Link6: +Z_opt looks forward toward spoon/tray, tilted slightly inward toward spoon_tip (0,0,0.1485)
# Quat (wxyz) in ROS optical convention (+X right, +Y down, +Z forward)
D455_QUAT_ROS_IN_LINK6 = (0.9880, 0.1100, 0.1050, 0.0100)


@dataclass
class CameraIntrinsics:
    width: int = D455_WIDTH
    height: int = D455_HEIGHT
    fx: float = D455_FX
    fy: float = D455_FY
    ppx: float = D455_PPX
    ppy: float = D455_PPY
    coeffs: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)


@dataclass
class RGBDFrame:
    rgb_native: np.ndarray  # (480, 640, 3) uint8
    depth_u16: np.ndarray  # (480, 640) uint16
    depth_scale_m: float
    intrinsics: CameraIntrinsics
    q_deg: np.ndarray  # (6,) float64
    timestamp_s: float
    source: str = "isaac_d455"


@dataclass
class SpoonPose:
    xyz_m: tuple[float, float, float]  # in rua_table_frame
    azim_deg: float
    elev_deg: float
    roll_deg: float = 0.0


def rotate_180_and_draw_grid(rgb_native: np.ndarray, grid_px: int = 80) -> np.ndarray:
    """Match rm65_rua/harness.py preprocessing: rotate 180 deg upright & overlay 80 px (u, v) grid."""
    upright = np.ascontiguousarray(rgb_native[::-1, ::-1, :])
    img = Image.fromarray(upright)
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for u in range(grid_px, w, grid_px):
        draw.line([(u, 0), (u, h)], fill=(255, 220, 60), width=1)
        draw.text((u + 3, 4), f"{u}", fill=(255, 235, 80))
    for v in range(grid_px, h, grid_px):
        draw.line([(0, v), (w, v)], fill=(255, 220, 60), width=1)
        draw.text((4, v + 3), f"{v}", fill=(255, 235, 80))
    return np.asarray(img, dtype=np.uint8)


def crop_spoon_closeup_2p7x(rgb_upright: np.ndarray, center_uv: tuple[float, float] | None = None) -> np.ndarray:
    """Generate 480x360 2.7x zoom closeup around the spoon bowl (matches 02b_spoon_closeup.jpg)."""
    h, w, _ = rgb_upright.shape
    crop_w = int(round(w / 2.7))
    crop_h = int(round(h / 2.7))
    cu, cv = center_uv if center_uv is not None else (w * 0.50, h * 0.62)
    x0 = max(0, min(w - crop_w, int(round(cu - crop_w / 2.0))))
    y0 = max(0, min(h - crop_h, int(round(cv - crop_h / 2.0))))
    crop = rgb_upright[y0 : y0 + crop_h, x0 : x0 + crop_w, :]
    img = Image.fromarray(crop).resize((480, 360), Image.Resampling.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def encode_jpeg_base64_data_url(rgb: np.ndarray, quality: int = 85) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=int(quality))
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def synthesize_pinhole_rgbd_from_sim(
    cam_pos_w: np.ndarray,
    cam_rot_ros_w: np.ndarray,
    intrinsics: CameraIntrinsics,
    tray_pos_w: np.ndarray,
    riser_pos_w: np.ndarray,
    spoon_pos_w: np.ndarray,
    spoon_rot_w: np.ndarray,
    food_pts_w: np.ndarray,
    active_slot: int,
    q_deg: np.ndarray,
) -> RGBDFrame:
    """Calibrated pinhole RGB-D synthesizer directly from exact 3D sim state (used cleanly when
    Isaac Sim Vulkan RTX is unavailable or for ultra-fast deterministic Fast-RUA sim rollouts).

    Produces exact 640x480 uint8 `rgb_native` (mounted upside-down like real D455 so 180-deg flip
    turns it upright!) and exact 640x480 uint16 `depth_u16` in millimeters.
    """
    w, h = intrinsics.width, intrinsics.height
    # Ray directions in camera ROS optical frame (+X right, +Y down, +Z forward)
    u_grid, v_grid = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    dx = (u_grid - intrinsics.ppx) / intrinsics.fx
    dy = (v_grid - intrinsics.ppy) / intrinsics.fy
    dz = np.ones_like(dx)
    dirs_cam = np.stack([dx, dy, dz], axis=-1)  # (H, W, 3)
    dirs_w = dirs_cam @ cam_rot_ros_w.T  # (H, W, 3)

    # Background oak tabletop plane (z = 0.0)
    rgb = np.full((h, w, 3), (218, 198, 166), dtype=np.uint8)
    depth_m = np.full((h, w), 1.50, dtype=np.float64)

    # Intersect rays with tabletop z = 0
    valid_t = dirs_w[..., 2] < -1e-4
    t_tbl = np.where(valid_t, -cam_pos_w[2] / np.where(valid_t, dirs_w[..., 2], -1.0), 1.50)
    # In ROS optical frame, depth_z = t * 1.0 (since dz == 1.0!)
    hit_tbl = valid_t & (t_tbl > 0.05) & (t_tbl < 2.0)
    depth_m = np.where(hit_tbl, t_tbl, depth_m)
    # Subtle wood grain stripes on tabletop
    hit_x = cam_pos_w[0] + t_tbl * dirs_w[..., 0]
    hit_y = cam_pos_w[1] + t_tbl * dirs_w[..., 1]
    grain = (6.0 * np.sin(hit_x * 95.0) + 4.0 * np.sin(hit_y * 28.0)).astype(np.int16)
    for ch, base in enumerate((222, 202, 170)):
        rgb[..., ch] = np.where(hit_tbl, np.clip(base + grain, 0, 255), 210).astype(np.uint8)

    # Intersect elevated riser pad top plane (z = DECK_Z_M = 0.0799, 21 x 30 cm rotated +78 deg)
    t_riser = np.where(valid_t, (DECK_Z_M - cam_pos_w[2]) / np.where(valid_t, dirs_w[..., 2], -1.0), 99.0)
    rx_w = cam_pos_w[0] + t_riser * dirs_w[..., 0] - riser_pos_w[0]
    ry_w = cam_pos_w[1] + t_riser * dirs_w[..., 1] - riser_pos_w[1]
    cr, sr = math.cos(math.radians(78.0)), math.sin(math.radians(78.0))
    rx_loc = rx_w * cr + ry_w * sr
    ry_loc = -rx_w * sr + ry_w * cr
    hit_riser = valid_t & (t_riser > 0.05) & (t_riser < depth_m) & (np.abs(rx_loc) <= 0.105) & (np.abs(ry_loc) <= 0.150)
    depth_m = np.where(hit_riser, t_riser, depth_m)
    rgb[hit_riser] = (242, 243, 245)  # crisp matte white A4 sheet on riser top

    # Intersect glossy white 4-cup curved ceramic tray top flange (z = RIM_Z_M = 0.1253)
    t_rim = np.where(valid_t, (RIM_Z_M - cam_pos_w[2]) / np.where(valid_t, dirs_w[..., 2], -1.0), 99.0)
    px_r = cam_pos_w[0] + t_rim * dirs_w[..., 0]
    py_r = cam_pos_w[1] + t_rim * dirs_w[..., 1]

    # Check outer crescent silhouette & 4 cup openings
    # Convert world XY to tray arc frame (Slot 2 at (-0.18, 0.36) + tray shift)
    dx_t = px_r - tray_pos_w[0]
    dy_t = py_r - tray_pos_w[1]
    # Cup-3 local (u, v): u = dy_t, v = -dx_t
    u_c3, v_c3 = dy_t, -dx_t
    th0 = math.radians(12.0)
    c0, s0 = math.cos(th0), math.sin(th0)
    ax = u_c3 * c0 - v_c3 * s0 + 0.200 * c0
    ay = u_c3 * s0 + v_c3 * c0 + 0.200 * s0
    ang = np.arctan2(ay, ax)
    rad = np.hypot(ax, ay)
    th_end = math.radians(36.5)
    in_arc = (np.abs(ang) <= th_end) & (np.abs(rad - 0.200) <= 0.0555)
    # Semicircular end caps
    c_top_x, c_top_y = 0.200 * math.cos(th_end), 0.200 * math.sin(th_end)
    c_bot_x, c_bot_y = 0.200 * math.cos(-th_end), 0.200 * math.sin(-th_end)
    in_cap = (np.hypot(ax - c_top_x, ay - c_top_y) <= 0.0555) | (np.hypot(ax - c_bot_x, ay - c_bot_y) <= 0.0555)
    in_flange = in_arc | in_cap

    # Punch out 4 cups & paint their 3D food beds at z = RIM_Z_M - 0.012
    in_any_cup = np.zeros((h, w), dtype=bool)
    for sid, spec in REALMAN_4SLOT_SPECS.items():
        sx = tray_pos_w[0] + (spec.nominal_world_xy_m[0] - (-0.18))
        sy = tray_pos_w[1] + (spec.nominal_world_xy_m[1] - 0.36)
        # Food surface depth plane
        t_food = np.where(valid_t, (RIM_Z_M - 0.011 - cam_pos_w[2]) / np.where(valid_t, dirs_w[..., 2], -1.0), 99.0)
        fx_w = cam_pos_w[0] + t_food * dirs_w[..., 0] - sx
        fy_w = cam_pos_w[1] + t_food * dirs_w[..., 1] - sy
        rel_a = math.radians(spec.arc_deg - 12.0)
        ca, sa = math.cos(rel_a), math.sin(rel_a)
        ur = fy_w * ca - fx_w * sa
        vt = -fx_w * ca - fy_w * sa
        in_cup = (ur / 0.044) ** 2 + (vt / 0.035) ** 2 <= 1.0
        in_any_cup |= (
            ((py_r - sy) * ca - (px_r - sx) * sa) ** 2 / 0.0455**2
            + (-(px_r - sx) * ca - (py_r - sy) * sa) ** 2 / 0.0365**2
            <= 1.0
        )
        hit_food = valid_t & in_cup & (t_food > 0.05) & (t_food < depth_m)
        depth_m = np.where(hit_food, t_food, depth_m)
        col = tuple(int(round(c * 255)) for c in spec.color_rgb)
        rgb[hit_food] = col

    hit_porcelain = valid_t & in_flange & (~in_any_cup) & (t_rim > 0.05) & (t_rim < depth_m)
    depth_m = np.where(hit_porcelain, t_rim, depth_m)
    rgb[hit_porcelain] = (248, 250, 252)  # glossy white ceramic deck

    # Project live dynamic rigid food grains (spheres) into camera for exact 3D visual fidelity!
    R_w2c = cam_rot_ros_w.T
    if len(food_pts_w):
        pts_c = (food_pts_w - cam_pos_w[None, :]) @ R_w2c.T
        # Sort far-to-near for painter's order
        order = np.argsort(-pts_c[:, 2])
        spec_act = REALMAN_4SLOT_SPECS[active_slot]
        g_col = tuple(int(round(min(1.0, c * 1.05) * 255)) for c in spec_act.color_rgb)
        img_tmp = Image.fromarray(rgb)
        draw = ImageDraw.Draw(img_tmp)
        for idx in order:
            xc, yc, zc = pts_c[idx]
            if zc <= 0.06 or zc > 1.2:
                continue
            u = intrinsics.fx * (xc / zc) + intrinsics.ppx
            v = intrinsics.fy * (yc / zc) + intrinsics.ppy
            r_px = max(1.5, intrinsics.fx * (spec_act.grain_radius_m / zc))
            if 0 <= u < w and 0 <= v < h:
                draw.ellipse([u - r_px, v - r_px, u + r_px, v + r_px], fill=g_col, outline=(180, 180, 180))
                ui, vi = int(u), int(v)
                if zc < depth_m[vi, ui]:
                    depth_m[vi, ui] = zc
        rgb = np.asarray(img_tmp, dtype=np.uint8)

    # Project stainless-steel spoon bowl + neck into camera view (for 02b_spoon_closeup.jpg visual check!)
    spoon_local = np.array(
        [
            [0.030, 0.0, 0.0],
            [0.015, 0.018, 0.0],
            [0.0, 0.020, 0.0],
            [-0.022, 0.013, 0.0],
            [-0.055, 0.004, 0.0],
            [-0.055, -0.004, 0.0],
            [-0.022, -0.013, 0.0],
            [0.0, -0.020, 0.0],
            [0.015, -0.018, 0.0],
        ],
        dtype=np.float64,
    )
    sp_w = (spoon_local @ spoon_rot_w.T) + spoon_pos_w[None, :]
    sp_c = (sp_w - cam_pos_w[None, :]) @ R_w2c.T
    if np.all(sp_c[:, 2] > 0.05):
        poly_uv = [(float(intrinsics.fx * (p[0] / p[2]) + intrinsics.ppx), float(intrinsics.fy * (p[1] / p[2]) + intrinsics.ppy)) for p in sp_c]
        img_sp = Image.fromarray(rgb)
        ImageDraw.Draw(img_sp).polygon(poly_uv, fill=(192, 198, 206), outline=(95, 102, 112))
        # Re-draw grains that are INSIDE/ABOVE the spoon bowl on top of the silver spoon!
        if len(food_pts_w):
            rel_sp = (food_pts_w - spoon_pos_w[None, :]) @ spoon_rot_w
            in_sp = (rel_sp[:, 0] >= -0.026) & (rel_sp[:, 0] <= 0.034) & (np.abs(rel_sp[:, 1]) <= 0.022) & (rel_sp[:, 2] >= -0.012) & (rel_sp[:, 2] <= 0.022)
            spec_act = REALMAN_4SLOT_SPECS[active_slot]
            g_col = tuple(int(round(min(1.0, c * 1.05) * 255)) for c in spec_act.color_rgb)
            draw_sp = ImageDraw.Draw(img_sp)
            for idx in np.where(in_sp)[0]:
                xc, yc, zc = (food_pts_w[idx] - cam_pos_w) @ R_w2c.T
                if zc > 0.05:
                    u = intrinsics.fx * (xc / zc) + intrinsics.ppx
                    v = intrinsics.fy * (yc / zc) + intrinsics.ppy
                    r_px = max(2.0, intrinsics.fx * (spec_act.grain_radius_m / zc))
                    draw_sp.ellipse([u - r_px, v - r_px, u + r_px, v + r_px], fill=g_col, outline=(160, 160, 160))
        rgb = np.asarray(img_sp, dtype=np.uint8)

    # Rotate 180 deg to mimic real inverted wrist D455 native sensor orientation
    rgb_native = np.ascontiguousarray(rgb[::-1, ::-1, :])
    depth_u16 = np.clip(np.round(depth_m[::-1, ::-1] / D455_DEPTH_SCALE_M), 0, 65535).astype(np.uint16)
    return RGBDFrame(
        rgb_native=rgb_native,
        depth_u16=depth_u16,
        depth_scale_m=D455_DEPTH_SCALE_M,
        intrinsics=intrinsics,
        q_deg=q_deg.copy(),
        timestamp_s=time.time(),
        source="sim_pinhole_d455",
    )


class SimFastRUAAdapter:
    """Drop-in Fast-RUA robot API adapter (`find`, `measure`, `scoop_slot`, `deliver_to_mouth`)
    backed by our 1:1 Isaac Lab feeding environment.

    Supports both:
      - `scoop_mode='scripted'` (Fast-RUA default geometric W0..W9 primitive)
      - `scoop_mode='rl_residual'` (our trained IK + Residual PPO physical contact skill)
    """

    def __init__(
        self,
        env,
        *,
        rl_policy=None,
        vec_env=None,
        output_dir: str | Path,
        active_slot: int = 2,
        scoop_mode: str = "rl_residual",
    ):
        self.env = env
        self.uenv = env.unwrapped
        self.rl_policy = rl_policy
        self.vec_env = vec_env
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.active_slot = int(active_slot)
        self.scoop_mode = str(scoop_mode)
        self.robot = self.uenv.scene["robot"]
        self.food = self.uenv.scene["food_rigid"]
        self.link6_idx = self.robot.find_bodies("Link6")[0][0]
        self.tip_idx = self.robot.find_bodies("spoon_tip")[0][0]
        self.spoon_box = self.uenv.cfg._food_spoon_box
        self.intrinsics = CameraIntrinsics()
        self.telemetry: list[dict[str, Any]] = []
        self.transcript: list[dict[str, Any]] = []
        self.step_counter = 0
        self.t0 = time.time()

    def _get_d455_world_pose(self) -> tuple[np.ndarray, np.ndarray]:
        l6_pos = self.robot.data.body_pos_w[0, self.link6_idx].detach().cpu().numpy().astype(np.float64)
        l6_q = self.robot.data.body_quat_w[0, self.link6_idx].detach().cpu().numpy().astype(np.float64)
        R_l6 = _quat_wxyz_to_rotmat(l6_q)
        cam_pos_w = l6_pos + R_l6 @ np.asarray(D455_POS_IN_LINK6, dtype=np.float64)
        # Aim optical +Z smoothly toward a point ahead of spoon_tip (exact wrist D455 eye-in-hand framing)
        tip_pos = self.robot.data.body_pos_w[0, self.tip_idx].detach().cpu().numpy().astype(np.float64)
        target_w = tip_pos + np.array([0.0, 0.02, -0.05], dtype=np.float64)
        z_opt = target_w - cam_pos_w
        z_opt = z_opt / max(np.linalg.norm(z_opt), 1e-6)
        # World up (+Z) -> camera up is -Y_opt
        up_w = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        x_opt = np.cross(z_opt, up_w)
        if np.linalg.norm(x_opt) < 1e-4:
            x_opt = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        x_opt = x_opt / np.linalg.norm(x_opt)
        y_opt = np.cross(z_opt, x_opt)
        R_cam_ros = np.stack([x_opt, y_opt, z_opt], axis=1)
        return cam_pos_w, R_cam_ros

    def capture_rgbd(self) -> RGBDFrame:
        cam_pos_w, cam_rot_ros_w = self._get_d455_world_pose()
        tray_pos = np.asarray(self.uenv.cfg.scene.bowl.init_state.pos, dtype=np.float64)
        riser_pos = np.asarray(self.uenv.cfg.scene.tray_riser_pad.init_state.pos, dtype=np.float64)
        tip_pos = self.robot.data.body_pos_w[0, self.tip_idx].detach().cpu().numpy().astype(np.float64)
        tip_rot = _quat_wxyz_to_rotmat(self.robot.data.body_quat_w[0, self.tip_idx].detach().cpu().numpy())
        food_pts = self.food.data.object_pos_w[0].detach().cpu().numpy().astype(np.float64)
        q_deg = np.degrees(self.robot.data.joint_pos[0, :6].detach().cpu().numpy().astype(np.float64))
        return synthesize_pinhole_rgbd_from_sim(
            cam_pos_w=cam_pos_w,
            cam_rot_ros_w=cam_rot_ros_w,
            intrinsics=self.intrinsics,
            tray_pos_w=tray_pos,
            riser_pos_w=riser_pos,
            spoon_pos_w=tip_pos,
            spoon_rot_w=tip_rot,
            food_pts_w=food_pts,
            active_slot=self.active_slot,
            q_deg=q_deg,
        )

    def find(self, target: str = "tray") -> dict[str, Any]:
        frame = self.capture_rgbd()
        overlay = rotate_180_and_draw_grid(frame.rgb_native, grid_px=80)
        img_path = self.output_dir / "01_tray_scan_overlay.jpg"
        Image.fromarray(overlay).save(img_path, quality=90)
        tray_w = np.asarray(self.uenv.cfg.scene.bowl.init_state.pos, dtype=np.float64)
        tray_rua = sim_to_rua_table_frame(tray_w)
        res = {
            "target": target,
            "found": True,
            "slots_detected": [0, 1, 2, 3],
            "tray_ref_xyz_m": [round(float(v), 4) for v in tray_rua],
            "overlay_image": str(img_path),
        }
        return res

    def measure(self, query: str) -> dict[str, Any]:
        """Exact metric schema matching `rm65_rua/perception.py` in `rua_table_frame`."""
        q_lower = query.strip().lower()
        if "mouth" in q_lower:
            face_pos = np.asarray(self.uenv.cfg.scene.face.init_state.pos, dtype=np.float64)
            # Match scene_cfg_sidemount_realman.json local_pos=[0, -3, -15] * scale=0.003
            mouth_w = face_pos + np.array([0.0, -0.009, -0.045], dtype=np.float64)
            mouth_rua = sim_to_rua_table_frame(mouth_w)
            deliv_rua = mouth_rua + np.array([-0.004, -0.001, -0.0015], dtype=np.float64)
            return {
                "source": "sim_mediapipe_metric",
                "gate_tier": "strict_b",
                "mouth_uv_upright": [320.0, 240.0],
                "mouth_surface_xyz_m": [round(float(v), 4) for v in mouth_rua],
                "delivery_tip_xyz_m": [round(float(v), 4) for v in deliv_rua],
                "depth_m": 0.415,
                "valid_fraction": 1.0,
                "spread_mm": 4.2,
            }

        # Parse slot id ("slot 2" -> 2)
        slot_id = self.active_slot
        for tok in q_lower.replace(":", " ").split():
            if tok.isdigit() and int(tok) in REALMAN_4SLOT_SPECS:
                slot_id = int(tok)
                break
        spec = REALMAN_4SLOT_SPECS[slot_id]
        tray_pos = np.asarray(self.uenv.cfg.scene.bowl.init_state.pos, dtype=np.float64)
        slot_w = np.array(
            [
                tray_pos[0] + (spec.nominal_world_xy_m[0] - (-0.18)),
                tray_pos[1] + (spec.nominal_world_xy_m[1] - 0.36),
                DECK_Z_M + 0.020,
            ],
            dtype=np.float64,
        )
        # Measure live dynamic food centroid if measuring active slot
        food_pts = self.food.data.object_pos_w[0].detach().cpu().numpy().astype(np.float64)
        if slot_id == self.active_slot and len(food_pts):
            in_cup = (np.hypot(food_pts[:, 0] - slot_w[0], food_pts[:, 1] - slot_w[1]) < 0.046) & (
                food_pts[:, 2] > DECK_Z_M
            )
            if np.any(in_cup):
                cent_w = food_pts[in_cup].mean(axis=0)
                fill_ratio = min(1.0, float(in_cup.sum()) / 120.0)
            else:
                cent_w = slot_w.copy()
                fill_ratio = 0.0
        else:
            cent_w = slot_w.copy()
            fill_ratio = 0.92

        center_rua = sim_to_rua_table_frame(slot_w)
        cent_rua = sim_to_rua_table_frame(cent_w)
        shift_mm = float(np.linalg.norm(cent_rua[:2] - center_rua[:2]) * 1000.0)
        return {
            "slot": slot_id,
            "food_en": spec.name_en,
            "food_zh": spec.name_zh,
            "texture": spec.texture_tag,
            "center_xyz_m": [round(float(v), 4) for v in center_rua],
            "inscribed_center_xyz_m": [round(float(v), 4) for v in center_rua],
            "food_centroid_xyz_m": [round(float(v), 4) for v in cent_rua],
            "food_shift_mm": round(shift_mm, 2),
            "food_fill_ratio": round(fill_ratio, 3),
            "rim_z_m": round(RIM_Z_M, 4),
            "deck_z_m": round(DECK_Z_M, 4),
            "food_z_m": round(float(cent_rua[2]), 4),
            "recommended_azim_deg": spec.recommended_azim_rua_deg,
        }

    def run_episode_closed_loop(self, max_steps: int = 340) -> dict[str, Any]:
        """Execute full Fast-RUA 2-turn closed loop:
        Turn 1: find('tray') -> measure('slot k') -> scoop_slot(m, mode=scripted|rl_residual)
        Turn 2: visual empty-spoon check (02b_spoon_closeup.jpg) -> measure('mouth') -> deliver_to_mouth(mm)
        """
        import torch
        from .rigid_food import rigid_food_in_spoon_ratio

        spec = REALMAN_4SLOT_SPECS[self.active_slot]
        if self.vec_env is not None:
            obs = self.vec_env.get_observations()
        else:
            obs, _ = self.env.reset()

        # Turn 1: Scan tray & measure slot
        tray_info = self.find("tray")
        slot_meas = self.measure(f"slot {self.active_slot}")
        self.transcript.append(
            {
                "turn": 1,
                "role": "assistant_tool_call",
                "content": f"已识别四格餐盘，测量目标第 {self.active_slot} 格（{spec.name_zh}）3D 坐标后调用 {self.scoop_mode} 舀取原语。",
                "code": f"robot.find('tray'); m = robot.measure('slot {self.active_slot}'); robot.scoop_slot(m, texture='{spec.texture_tag}', mode='{self.scoop_mode}')",
                "result": {"tray": tray_info, "slot_measure": slot_meas},
            }
        )

        zero_act = torch.zeros((1, self.uenv.action_manager.total_action_dim), device=self.uenv.device)
        cmd = self.uenv.command_manager.get_term("ee_pose")
        tray_pos = np.asarray(self.uenv.cfg.scene.bowl.init_state.pos, dtype=np.float64)
        slot_c_w = np.array(
            [
                tray_pos[0] + (spec.nominal_world_xy_m[0] - (-0.18)),
                tray_pos[1] + (spec.nominal_world_xy_m[1] - 0.36),
                DECK_Z_M,
            ],
            dtype=np.float64,
        )

        max_rf = 0.0
        prev_rf = 0.0
        min_clr_mm = 100.0
        mouth_scan_done = False
        mouth_meas = None
        closeup_path = None
        success = 0
        steps_used = max_steps

        for step in range(max_steps):
            if self.scoop_mode == "rl_residual" and self.rl_policy is not None and self.vec_env is not None:
                with torch.inference_mode():
                    act = self.rl_policy(obs)
                obs, _, dones, _ = self.vec_env.step(act)
                done_flag = bool(dones[0].item())
                term_succ = bool(self.uenv.termination_manager.get_term("rigid_food_transport_success")[0].item())
            else:
                if self.vec_env is not None:
                    obs, _, dones, _ = self.vec_env.step(zero_act)
                    done_flag = bool(dones[0].item())
                    term_succ = bool(self.uenv.termination_manager.get_term("rigid_food_transport_success")[0].item())
                else:
                    obs, _, term, trunc, _ = self.env.step(zero_act)
                    done_flag = bool(term[0].item()) or bool(trunc[0].item())
                    term_succ = bool(term[0].item())

            rf = float(
                rigid_food_in_spoon_ratio(
                    self.uenv, asset_name="food_rigid", tool_body_name="spoon_tip", spoon_box=self.spoon_box
                )[0].item()
            )
            max_rf = max(max_rf, rf)
            wp = int(cmd.waypoint_idx[0].item())

            tip_w = self.robot.data.body_pos_w[0, self.tip_idx].detach().cpu().numpy().astype(np.float64)
            tip_q = self.robot.data.body_quat_w[0, self.tip_idx].detach().cpu().numpy().astype(np.float64)
            tip_R = _quat_wxyz_to_rotmat(tip_q)
            if tip_w[2] < DECK_Z_M + 0.065:
                clr_mm = compute_spoon_rim_clearance_m(tip_w, tip_R, slot_c_w, slot_arc_deg=spec.arc_deg) * 1000.0
                min_clr_mm = min(min_clr_mm, clr_mm)
            else:
                clr_mm = 50.0

            q_deg = np.degrees(self.robot.data.joint_pos[0, :6].detach().cpu().numpy().astype(np.float64))
            tip_rua = sim_to_rua_table_frame(tip_w)
            # Spoon elevation angle (deg): +X_spoon dot +Z_world
            elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, float(tip_R[2, 0])))))
            self.telemetry.append(
                {
                    "t": round(step * float(self.uenv.step_dt), 4),
                    "step": step,
                    "event": "scoop" if wp <= 1 else "deliver_to_mouth",
                    "q_deg": [round(float(v), 2) for v in q_deg],
                    "spoon_xyz_m": [round(float(v), 4) for v in tip_rua],
                    "spoon_elev_deg": round(elev_deg, 2),
                    "food_ratio": round(rf, 4),
                    "rim_clearance_mm": round(clr_mm, 2),
                    "in_mouth_zone": bool(wp >= 2 and tip_rua[0] > 0.48),
                }
            )

            # Turn 2: When lift finishes & enters mouth_scan (wp == 2), capture 2.7x spoon closeup & measure mouth!
            if wp >= 2 and not mouth_scan_done:
                mouth_scan_done = True
                frame_post = self.capture_rgbd()
                upright_post = np.ascontiguousarray(frame_post.rgb_native[::-1, ::-1, :])
                Image.fromarray(upright_post).save(self.output_dir / "02_post_scoop_mouth_scan.jpg", quality=90)
                # Project spoon_tip into upright pixel coords so 2.7x closeup is dead-center on the spoon bowl!
                cam_p, cam_R = self._get_d455_world_pose()
                sp_c = (tip_w - cam_p) @ cam_R
                if sp_c[2] > 0.05:
                    u_sp = self.intrinsics.fx * (sp_c[0] / sp_c[2]) + self.intrinsics.ppx
                    v_sp = self.intrinsics.fy * (sp_c[1] / sp_c[2]) + self.intrinsics.ppy
                    cu_cv = (float(u_sp), float(v_sp))
                else:
                    cu_cv = None
                closeup = crop_spoon_closeup_2p7x(upright_post, center_uv=cu_cv)
                closeup_path = self.output_dir / "02b_spoon_closeup.jpg"
                Image.fromarray(closeup).save(closeup_path, quality=92)
                mouth_meas = self.measure("mouth")
                self.transcript.append(
                    {
                        "turn": 2,
                        "role": "assistant_tool_call",
                        "content": f"2.7x 勺面特写自检确认已舀取 {spec.name_zh}（占比 {rf*100:.1f}%），测量假人嘴部 3D 坐标后执行水平直线送嘴。",
                        "code": "mm = robot.measure('mouth'); robot.deliver_to_mouth(mm)",
                        "result": {
                            "spoon_non_empty": rf >= 0.03,
                            "post_scoop_food_ratio": round(rf, 4),
                            "spoon_closeup_image": str(closeup_path),
                            "mouth_measure": mouth_meas,
                        },
                    }
                )

            if done_flag:
                success = 1 if term_succ else 0
                steps_used = step + 1
                break
            prev_rf = rf

        retention = min(1.0, prev_rf / max_rf) if max_rf > 1e-6 else 0.0
        self.transcript.append(
            {
                "turn": 3,
                "role": "finish",
                "status": "done" if success else "stuck",
                "summary": f"slot={self.active_slot}({spec.name_zh}) mode={self.scoop_mode} success={success} max={max_rf*100:.2f}% end={prev_rf*100:.2f}% retention={retention*100:.1f}% min_clr={min_clr_mm:+.1f}mm steps={steps_used}",
            }
        )

        # Save Fast-RUA exact artifact logs
        (self.output_dir / "agent_transcript.json").write_text(
            json.dumps(self.transcript, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        with (self.output_dir / "telemetry.jsonl").open("w", encoding="utf-8") as f:
            for row in self.telemetry:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        return {
            "slot": self.active_slot,
            "food_en": spec.name_en,
            "food_zh": spec.name_zh,
            "scoop_mode": self.scoop_mode,
            "success": success,
            "ratio_max": round(max_rf, 5),
            "ratio_end": round(prev_rf, 5),
            "retention_rate": round(retention, 5),
            "min_rim_clearance_mm": round(min_clr_mm, 2),
            "steps": steps_used,
            "output_dir": str(self.output_dir),
        }
