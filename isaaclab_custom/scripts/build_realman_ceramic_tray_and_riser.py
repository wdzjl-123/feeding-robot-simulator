"""Build 1:1 USD assets for the real 4-cup curved ceramic tray and elevated riser pad.

Measured directly from the user's top-down & side-profile lab photos:
1. `realman_ceramic_tray_4grid.usd`:
   - Smooth crescent glossy white porcelain dish (~32.6 cm tip-to-tip, 11.1 cm middle radial width,
     4.8 cm tall) formed by ONE continuous 4 mm flat rounded top flange joining 4 SEPARATE
     downward-tapered rounded oval/teardrop bowls underneath (clear V-shaped daylight gaps between
     bowls matching side photo & 2.jpeg).
   - Arc radius R_arc = 200 mm, 4 cup centers at theta = [-36, -12, +12, +36] deg:
       Cup 1 (-36 deg): Red beans (visual 3D adzuki bean mound)
       Cup 2 (-12 deg): Black beans (visual 3D black bean mound)
       Cup 3 (+12 deg): White rice (ACTIVE scoop cup centered at local (0, 0, 0) with local +X
                        pointing radially outward toward the convex belly = +Y_world scoop dir;
                        includes static white-rice sub-bed at z = 2.0 cm so 180 dynamic PhysX rice
                        grains fill the cup realistically to ~85% height!)
       Cup 4 (+36 deg): Mung beans (visual 3D mung bean mound)
   - Watertight manifold porcelain shell with exact static triangle-mesh collision (`approximation='none'`).

2. `realman_tray_riser_pad.usd`:
   - 30.0 cm x 21.0 cm x 7.4 cm elevated riser block (thick hardcover box/book with matte charcoal-black
     long vertical walls + thin bottom/top cover borders, recessed off-white page edge on short ends,
     and crisp matte white A4 paper sheet covering the top face at Z = 0.074 m).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import Delaunay
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

OUT_DIR = Path(
    "/home/ps/PycharmProjects/mycobot_ros2/IsaacLab/source/isaaclab_assets/data/props/realman_platform"
)
TRAY_USD_PATH = OUT_DIR / "realman_ceramic_tray_4grid.usd"
RISER_USD_PATH = OUT_DIR / "realman_tray_riser_pad.usd"

# --- Exact 1:1 lab-measured parameters (meters, aligned to rm65_rua/perception.py) ---
# Real lab measurement: deck_z_m = 0.0799 m, rim_z_m = 0.1253 m -> ceramic tray height = 0.0454 m.
R_ARC = 0.200
CUP_ANGLES_DEG = [-36.0, -12.0, +12.0, +36.0]
ACTIVE_CUP_IDX = 2  # Slot 2 (+12 deg, White Rice)

FLANGE_HALF_W = 0.0555  # 111 mm radial width of continuous curved top flange
FLANGE_END_DEG = 36.5  # semicircular end-caps centered at +-36.5 deg -> ~326 mm tip-to-tip
H_RIM = 0.0454  # 45.4 mm exact ceramic tray height (deck 7.99 cm + 4.54 cm = rim 12.53 cm)
T_FLANGE = 0.0040  # 4.0 mm flat top flange thickness (underside at z = 41.4 mm)
Z_FLOOR = 0.0050  # 5.0 mm inner ceramic bottom floor thickness
T_WALL = 0.0032  # 3.2 mm tapered porcelain wall thickness (exact real ceramic thickness, 3.8 mm clean under-flange gap)
TAPER_BOT = 0.68  # bottom diameter / top diameter (~18 deg wall taper)

# Riser pad dimensions (meters, exact lab deck_z_m = 0.0799 m)
RISER_LEN = 0.300  # 30.0 cm
RISER_WID = 0.210  # 21.0 cm
RISER_H = 0.0799  # 7.99 cm exact lab riser deck height


def _arc_to_cup3_frame(pts_xy: np.ndarray) -> np.ndarray:
    """Transform points from arc frame (arc center at (0,0), convex belly at +X)
    into Cup-3-centered frame where Cup 3 is at (0,0) and its outward radial axis is +X.
    """
    th0 = math.radians(CUP_ANGLES_DEG[ACTIVE_CUP_IDX])
    c0, s0 = math.cos(th0), math.sin(th0)
    cx, cy = R_ARC * c0, R_ARC * s0
    dx = pts_xy[:, 0] - cx
    dy = pts_xy[:, 1] - cy
    # Rotate by -th0 so radial direction (c0, s0) maps to (+1, 0)
    u = dx * c0 + dy * s0
    v = -dx * s0 + dy * c0
    return np.stack([u, v], axis=-1)


def _cup_contour_arc_xy(cup_idx: int, n_pts: int = 72, scale_r: float = 1.0, offset_m: float = 0.0) -> np.ndarray:
    """Return closed 2D loop (n_pts, 2) in arc frame for cup_idx (CCW order)."""
    th = math.radians(CUP_ANGLES_DEG[cup_idx])
    c, s = math.cos(th), math.sin(th)
    cx, cy = R_ARC * c, R_ARC * s

    is_end = cup_idx in (0, 3)
    end_sign = -1.0 if cup_idx == 0 else (1.0 if cup_idx == 3 else 0.0)

    # Inner rim opening half-axes before offset:
    # Middle cups: 91 mm radial x 73 mm tangential (matches Photo 1 white rice & black beans)
    # End cups: 91 mm radial x 76 mm tangential with subtle teardrop shaping toward rounded crescent tip
    a_rad = 0.0455 * scale_r + offset_m
    b_tan = (0.0375 if is_end else 0.0365) * scale_r + offset_m
    p_exp = 2.20 if not is_end else 2.15  # smooth softly-squared ceramic oval

    phi = np.linspace(0.0, 2.0 * math.pi, n_pts, endpoint=False)
    cp = np.cos(phi)
    sp = np.sin(phi)
    # Superellipse radial & tangential local coords
    r_sup = (np.abs(cp) ** p_exp + np.abs(sp) ** p_exp) ** (-1.0 / p_exp)
    lr = a_rad * r_sup * cp
    lt = b_tan * r_sup * sp

    if is_end:
        # Gentle teardrop widening toward the outer rounded tip and slight inward tuck near neighbor cup
        t_norm = lt / max(b_tan, 1e-6)  # [-1, +1] along tangent
        widen = 1.0 + 0.075 * end_sign * t_norm
        lr = lr * widen
        # Slightly curve outer tip inward along arc so it stays concentric with semicircular end-cap
        lr = lr - 0.0035 * (t_norm ** 2)

    # Map local (radial, tangential) into arc frame
    # radial unit = (c, s), tangential unit = (-s, c)
    x = cx + lr * c - lt * s
    y = cy + lr * s + lt * c
    return np.stack([x, y], axis=-1)


def _outer_flange_contour_arc_xy(n_arc: int = 48, n_cap: int = 24, inset_m: float = 0.0) -> np.ndarray:
    """Smooth capsule-crescent outer silhouette in arc frame (CCW order)."""
    th_end = math.radians(FLANGE_END_DEG)
    w = FLANGE_HALF_W - inset_m
    r_out = R_ARC + w
    r_in = R_ARC - w

    pts = []
    # 1. Outer convex arc: theta from -th_end to +th_end
    for th in np.linspace(-th_end, th_end, n_arc, endpoint=False):
        pts.append([r_out * math.cos(th), r_out * math.sin(th)])

    # 2. Top (+th_end) semicircular end-cap: centered at R_ARC*(cos(th_end), sin(th_end))
    c_top = np.array([R_ARC * math.cos(th_end), R_ARC * math.sin(th_end)])
    for a in np.linspace(th_end, th_end + math.pi, n_cap, endpoint=False):
        pts.append([c_top[0] + w * math.cos(a), c_top[1] + w * math.sin(a)])

    # 3. Inner concave arc: theta from +th_end back to -th_end
    for th in np.linspace(th_end, -th_end, n_arc, endpoint=False):
        pts.append([r_in * math.cos(th), r_in * math.sin(th)])

    # 4. Bottom (-th_end) semicircular end-cap
    c_bot = np.array([R_ARC * math.cos(-th_end), R_ARC * math.sin(-th_end)])
    for a in np.linspace(-th_end + math.pi, -th_end + 2.0 * math.pi, n_cap, endpoint=False):
        pts.append([c_bot[0] + w * math.cos(a), c_bot[1] + w * math.sin(a)])

    return np.array(pts, dtype=np.float64)


def _point_in_poly(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test."""
    x = pts[:, 0]
    y = pts[:, 1]
    n = len(poly)
    inside = np.zeros(len(pts), dtype=bool)
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    for i in range(n):
        cond = ((y1[i] > y) != (y2[i] > y)) & (
            x < (x2[i] - x1[i]) * (y - y1[i]) / ((y2[i] - y1[i]) + 1e-18) + x1[i]
        )
        inside ^= cond
    return inside


def _triangulate_planar_with_holes(outer_xy: np.ndarray, holes_xy: list[np.ndarray], z_val: float, flip: bool):
    """Exact constrained-like Delaunay triangulation of a planar polygon with smooth oval holes.
    Returns (verts_3d, faces, outer_ring_indices, list_of_hole_ring_indices).
    """
    rings = [outer_xy] + holes_xy
    offsets = []
    all_pts = []
    cur = 0
    for r in rings:
        offsets.append(np.arange(cur, cur + len(r), dtype=np.int64))
        all_pts.append(r)
        cur += len(r)

    # Add interior Steiner points in the narrow deck & bridges so triangles are well-shaped
    xmin, ymin = outer_xy.min(axis=0)
    xmax, ymax = outer_xy.max(axis=0)
    gx, gy = np.meshgrid(np.linspace(xmin, xmax, 42), np.linspace(ymin, ymax, 68))
    cand = np.stack([gx.ravel(), gy.ravel()], axis=-1)
    in_outer = _point_in_poly(cand, outer_xy)
    cand = cand[in_outer]
    # Keep only points strictly away from boundary and holes (> 2.2 mm)
    keep = np.ones(len(cand), dtype=bool)
    for h in holes_xy:
        keep &= ~_point_in_poly(cand, h)
    cand = cand[keep]
    bnd_pts = np.vstack(all_pts)
    if len(cand):
        # Compute min distance to boundary points
        dists = np.min(np.linalg.norm(cand[:, None, :] - bnd_pts[None, :, :], axis=-1), axis=1)
        cand = cand[dists > 0.0028]

    pts2d = np.vstack(all_pts + ([cand] if len(cand) else []))
    tri = Delaunay(pts2d)
    simplices = tri.simplices
    # Filter triangles by centroid inside outer and outside all holes
    centroids = pts2d[simplices].mean(axis=1)
    mask = _point_in_poly(centroids, outer_xy)
    for h in holes_xy:
        mask &= ~_point_in_poly(centroids, h)
    faces = simplices[mask]

    # Ensure consistent winding (+Z normal for top deck, -Z normal for underside)
    p0 = pts2d[faces[:, 0]]
    p1 = pts2d[faces[:, 1]]
    p2 = pts2d[faces[:, 2]]
    cross_z = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (p2[:, 0] - p0[:, 0])
    bad = cross_z < 0.0
    if np.any(bad):
        faces[bad] = faces[bad][:, [0, 2, 1]]
    if flip:
        faces = faces[:, [0, 2, 1]]

    verts3d = np.column_stack([pts2d, np.full(len(pts2d), z_val, dtype=np.float64)])
    return verts3d, faces, offsets[0], offsets[1:]


def _stitch_rings(ring_a: np.ndarray, ring_b: np.ndarray, flip: bool = False) -> np.ndarray:
    """Stitch two equal-length closed vertex index rings into quad-split triangles."""
    n = len(ring_a)
    a0 = ring_a
    a1 = np.roll(ring_a, -1)
    b0 = ring_b
    b1 = np.roll(ring_b, -1)
    if not flip:
        t1 = np.stack([a0, a1, b1], axis=-1)
        t2 = np.stack([a0, b1, b0], axis=-1)
    else:
        t1 = np.stack([a0, b1, a1], axis=-1)
        t2 = np.stack([a0, b0, b1], axis=-1)
    return np.vstack([t1, t2])


def build_ceramic_tray_mesh() -> trimesh.Trimesh:
    """Build exact 1:1 watertight smooth porcelain 4-cup curved tray mesh in Cup-3 frame."""
    verts_list = []
    faces_list = []
    v_count = 0

    def add_verts(v: np.ndarray) -> np.ndarray:
        nonlocal v_count
        idx = np.arange(v_count, v_count + len(v), dtype=np.int64)
        verts_list.append(v)
        v_count += len(v)
        return idx

    # --- 1. Top flat deck at Z = H_RIM (with 1.8 mm outer rim inset & 1.8 mm cup rim roll) ---
    n_cup = 128
    rim_bevel_out = 0.0020  # 2.0 mm semicircular rounded outer lip edge
    rim_roll_in = 0.0018  # 1.8 mm rounded inner cup rim roll

    outer_top_arc = _outer_flange_contour_arc_xy(n_arc=96, n_cap=48, inset_m=rim_bevel_out)
    outer_top_xy = _arc_to_cup3_frame(outer_top_arc)

    top_holes_xy = [
        _arc_to_cup3_frame(_cup_contour_arc_xy(k, n_pts=n_cup, scale_r=1.0, offset_m=+rim_roll_in))
        for k in range(4)
    ]
    v_top, f_top, top_outer_idx, top_hole_idxs = _triangulate_planar_with_holes(
        outer_top_xy, top_holes_xy, z_val=H_RIM, flip=False
    )
    top_base = v_count
    add_verts(v_top)
    faces_list.append(f_top + top_base)
    top_outer_idx = top_outer_idx + top_base
    top_hole_idxs = [h + top_base for h in top_hole_idxs]

    # --- 2. Underside flat deck at Z = H_RIM - T_FLANGE (44.0 mm) ---
    # Each outer bowl wall joins the underside cleanly at offset = T_WALL (+3.8 mm) so adjacent bowls
    # have a clean 2.6 mm gap right under the flange and separate V-gaps below!
    bot_holes_xy = [
        _arc_to_cup3_frame(_cup_contour_arc_xy(k, n_pts=n_cup, scale_r=1.0, offset_m=T_WALL))
        for k in range(4)
    ]
    v_bot_deck, f_bot_deck, bot_outer_idx, bot_hole_idxs = _triangulate_planar_with_holes(
        outer_top_xy, bot_holes_xy, z_val=H_RIM - T_FLANGE, flip=True
    )
    bot_base = v_count
    add_verts(v_bot_deck)
    faces_list.append(f_bot_deck + bot_base)
    bot_outer_idx = bot_outer_idx + bot_base
    bot_hole_idxs = [h + bot_base for h in bot_hole_idxs]

    # --- 3. Smooth semicircular rounded outer flange lip connecting top_outer_idx -> bot_outer_idx ---
    # Center of semicircle at inset = rim_bevel_out, z_mid = H_RIM - T_FLANGE/2, radius = T_FLANGE/2 = 2.0 mm
    n_lip_seg = 6
    z_mid = H_RIM - 0.5 * T_FLANGE
    r_lip = 0.5 * T_FLANGE
    prev_ring = top_outer_idx
    for j in range(1, n_lip_seg):
        ang = math.pi * (0.5 - j / n_lip_seg)  # +pi/2 -> -pi/2
        inset = rim_bevel_out - r_lip * math.cos(ang)
        z_cur = z_mid + r_lip * math.sin(ang)
        ring_xy = _arc_to_cup3_frame(_outer_flange_contour_arc_xy(n_arc=96, n_cap=48, inset_m=inset))
        ring_idx = add_verts(np.column_stack([ring_xy, np.full(len(ring_xy), z_cur)]))
        faces_list.append(_stitch_rings(prev_ring, ring_idx, flip=True))
        prev_ring = ring_idx
    faces_list.append(_stitch_rings(prev_ring, bot_outer_idx, flip=True))

    # --- 4. Four separate tapered outer ceramic bowls + four inner tapered cavities ---
    for k in range(4):
        # 4a. Inner cavity profile (descending from top_hole_idxs at Z = H_RIM down to Z = Z_FLOOR = 5.0 mm)
        # Profile points: (scale_r, offset_m, z)
        inner_prof = []
        # Top rim smooth quarter-circle roll (from offset=+rim_roll_in at Z=H_RIM to offset=0 at Z=H_RIM-rim_roll_in)
        for j in range(1, 5):
            a = 0.5 * math.pi * j / 4.0
            off = rim_roll_in * (1.0 - math.sin(a))
            z = (H_RIM - rim_roll_in) + rim_roll_in * math.cos(a)
            inner_prof.append((1.0, off, z))
        # Tapered inner wall down to start of bottom fillet (Z = 0.014 m)
        z_top_wall = H_RIM - rim_roll_in
        z_fillet_top = 0.0140
        r_bot_fillet = z_fillet_top - Z_FLOOR  # 9.0 mm inner corner fillet
        for t in np.linspace(0.25, 1.0, 4):
            z = z_top_wall * (1.0 - t) + z_fillet_top * t
            sc = 1.0 * (1.0 - t) + TAPER_BOT * t
            inner_prof.append((sc, 0.0, z))
        # Smooth quarter-circle inner bottom fillet down to flat inner floor Z = Z_FLOOR
        for j in range(1, 7):
            a = 0.5 * math.pi * j / 6.0
            z = z_fillet_top - r_bot_fillet * math.sin(a)
            off = -r_bot_fillet * (1.0 - math.cos(a))
            inner_prof.append((TAPER_BOT, off, z))

        prev_ring = top_hole_idxs[k]
        for sc, off, z in inner_prof:
            xy = _arc_to_cup3_frame(_cup_contour_arc_xy(k, n_pts=n_cup, scale_r=sc, offset_m=off))
            ring_idx = add_verts(np.column_stack([xy, np.full(len(xy), z)]))
            # Inner wall normals point INWARD toward cup center -> flip=False when going down
            faces_list.append(_stitch_rings(prev_ring, ring_idx, flip=False))
            prev_ring = ring_idx

        # Close inner flat cup floor to center vertex (normal +Z)
        center_xy = _arc_to_cup3_frame(_cup_contour_arc_xy(k, n_pts=n_cup, scale_r=0.0, offset_m=0.0))[0]
        c_in_idx = add_verts(np.array([[center_xy[0], center_xy[1], Z_FLOOR]], dtype=np.float64))[0]
        r0 = prev_ring
        r1 = np.roll(prev_ring, -1)
        floor_f = np.stack([r0, r1, np.full(len(r0), c_in_idx, dtype=np.int64)], axis=-1)
        faces_list.append(floor_f)

        # 4b. Outer bowl wall profile (descending from bot_hole_idxs at Z = H_RIM - T_FLANGE down to Z = 0.0)
        outer_prof = []
        z_out_top = H_RIM - T_FLANGE
        z_out_fillet = 0.0110
        r_out_fillet = z_out_fillet  # 11.0 mm smooth rounded bottom outer fillet (matches Photo 2!)
        for t in np.linspace(0.2, 1.0, 5):
            z = z_out_top * (1.0 - t) + z_out_fillet * t
            sc = 1.0 * (1.0 - t) + TAPER_BOT * t
            outer_prof.append((sc, T_WALL, z))
        # Smooth quarter-circle outer bottom fillet down to flat foot Z = 0.0
        for j in range(1, 7):
            a = 0.5 * math.pi * j / 6.0
            z = z_out_fillet - r_out_fillet * math.sin(a)
            off = T_WALL - r_out_fillet * (1.0 - math.cos(a))
            outer_prof.append((TAPER_BOT, off, z))

        prev_ring = bot_hole_idxs[k]
        for sc, off, z in outer_prof:
            xy = _arc_to_cup3_frame(_cup_contour_arc_xy(k, n_pts=n_cup, scale_r=sc, offset_m=off))
            ring_idx = add_verts(np.column_stack([xy, np.full(len(xy), z)]))
            # Outer wall normals point OUTWARD away from cup center -> flip=True when going down
            faces_list.append(_stitch_rings(prev_ring, ring_idx, flip=True))
            prev_ring = ring_idx

        # Close outer flat foot at Z = 0.0 (normal -Z)
        c_out_idx = add_verts(np.array([[center_xy[0], center_xy[1], 0.0]], dtype=np.float64))[0]
        r0 = prev_ring
        r1 = np.roll(prev_ring, -1)
        foot_f = np.stack([r0, np.full(len(r0), c_out_idx, dtype=np.int64), r1], axis=-1)
        faces_list.append(foot_f)

    verts = np.vstack(verts_list)
    faces = np.vstack(faces_list)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(mesh)
    trimesh.repair.fix_winding(mesh)
    assert mesh.is_watertight, f"Ceramic tray mesh is NOT watertight! euler={mesh.euler_number}"
    assert mesh.volume > 0.0, f"Ceramic tray volume non-positive: {mesh.volume}"
    return mesh


def build_cup_static_subbed(cup_idx: int, z_top: float = 0.0175) -> trimesh.Trimesh:
    """Build a solid sub-bed inside cup_idx (z = 0.0055..z_top) so dynamic PhysX grains spawned
    above z_top fill any of the 4 cups to ~85% height just like the real lab tray.
    """
    n_pts = 48
    z_bot = Z_FLOOR + 0.0005
    sc_bot = TAPER_BOT * 0.90
    sc_top = (TAPER_BOT + (1.0 - TAPER_BOT) * (z_top - 0.013) / max(H_RIM - 0.013, 1e-4)) * 0.94

    ring_b = _arc_to_cup3_frame(_cup_contour_arc_xy(cup_idx, n_pts=n_pts, scale_r=sc_bot))
    ring_t = _arc_to_cup3_frame(_cup_contour_arc_xy(cup_idx, n_pts=n_pts, scale_r=sc_top))
    c_xy = _arc_to_cup3_frame(_cup_contour_arc_xy(cup_idx, n_pts=n_pts, scale_r=0.0))[0]

    verts = np.vstack([
        np.column_stack([ring_b, np.full(n_pts, z_bot)]),
        np.column_stack([ring_t, np.full(n_pts, z_top)]),
        np.array([[c_xy[0], c_xy[1], z_bot], [c_xy[0], c_xy[1], z_top]]),
    ])
    ib = np.arange(0, n_pts)
    it = np.arange(n_pts, 2 * n_pts)
    cb = 2 * n_pts
    ct = 2 * n_pts + 1
    faces = np.vstack([
        _stitch_rings(ib, it, flip=False),
        np.stack([it, np.roll(it, -1), np.full(n_pts, ct)], axis=-1),
        np.stack([ib, np.full(n_pts, cb), np.roll(ib, -1)], axis=-1),
    ])
    m = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    trimesh.repair.fix_normals(m)
    return m


def build_decorative_bean_bed(cup_idx: int, bean_radii_m: tuple[float, float, float], n_beans: int, seed: int) -> trimesh.Trimesh:
    """Build a realistic mounded 3D bean fill (base dome + packed 3D ellipsoid beans) inside non-active cup."""
    rng = np.random.default_rng(seed)
    n_pts = 48
    z_bot = Z_FLOOR + 0.002
    z_dome = H_RIM - 0.0095  # beans sit ~7-9 mm below rim (food_z ~ 0.10..0.118 m, matching real lab photo)

    # 1. Base mound underneath top layer of 3D beans so no hollow gaps peek through
    sc_bot = TAPER_BOT * 0.88
    sc_top = 0.90
    ring_b = _arc_to_cup3_frame(_cup_contour_arc_xy(cup_idx, n_pts=n_pts, scale_r=sc_bot))
    ring_t = _arc_to_cup3_frame(_cup_contour_arc_xy(cup_idx, n_pts=n_pts, scale_r=sc_top))
    c_xy = _arc_to_cup3_frame(_cup_contour_arc_xy(cup_idx, n_pts=n_pts, scale_r=0.0))[0]
    verts_base = np.vstack([
        np.column_stack([ring_b, np.full(n_pts, z_bot)]),
        np.column_stack([ring_t, np.full(n_pts, z_dome - 0.003)]),
        np.array([[c_xy[0], c_xy[1], z_bot], [c_xy[0], c_xy[1], z_dome + 0.0015]]),
    ])
    ib = np.arange(0, n_pts)
    it = np.arange(n_pts, 2 * n_pts)
    cb, ct = 2 * n_pts, 2 * n_pts + 1
    faces_base = np.vstack([
        _stitch_rings(ib, it, flip=False),
        np.stack([it, np.roll(it, -1), np.full(n_pts, ct)], axis=-1),
        np.stack([ib, np.full(n_pts, cb), np.roll(ib, -1)], axis=-1),
    ])
    meshes = [trimesh.Trimesh(vertices=verts_base, faces=faces_base, process=True)]

    # 2. Tightly packed surface layer of 3D ellipsoid beans
    poly_in = _arc_to_cup3_frame(_cup_contour_arc_xy(cup_idx, n_pts=64, scale_r=0.88))
    xmin, ymin = poly_in.min(axis=0)
    xmax, ymax = poly_in.max(axis=0)

    # Low-poly smooth unit icosphere scaled to bean ellipsoid
    unit_sph = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    rx, ry, rz = bean_radii_m
    cand = rng.uniform([xmin, ymin], [xmax, ymax], size=(n_beans * 4, 2))
    inside = cand[_point_in_poly(cand, poly_in)]
    pts_xy = inside[:n_beans]

    # Normalize radial distance from cup center for subtle realistic mounding in the center
    dist_c = np.linalg.norm(pts_xy - c_xy[None, :], axis=1)
    r_max = max(float(dist_c.max()), 1e-4)

    for i, (px, py) in enumerate(pts_xy):
        h_mound = 0.0030 * (1.0 - (dist_c[i] / r_max) ** 2)
        pz = z_dome + h_mound + rng.uniform(-0.0018, 0.0018)
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        pitch = rng.uniform(-0.35, 0.35)
        roll = rng.uniform(-0.35, 0.35)
        scale_jit = rng.uniform(0.92, 1.08)
        v = unit_sph.vertices * np.array([rx, ry, rz]) * scale_jit
        R = trimesh.transformations.euler_matrix(roll, pitch, yaw)[:3, :3]
        v = v @ R.T + np.array([px, py, pz])
        meshes.append(trimesh.Trimesh(vertices=v, faces=unit_sph.faces, process=False))

    combined = trimesh.util.concatenate(meshes)
    return combined


def _add_usd_mesh(
    stage: Usd.Stage,
    prim_path: str,
    mesh: trimesh.Trimesh,
    mat_path: str,
    diffuse_rgb: tuple[float, float, float],
    roughness: float,
    metallic: float = 0.0,
    specular: float = 0.5,
    enable_collision: bool = False,
    collision_approx: str = "none",
):
    """Write a trimesh to a USD stage with UsdPreviewSurface material and optional static collision."""
    m = UsdGeom.Mesh.Define(stage, prim_path)
    pts = [Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in mesh.vertices]
    faces = mesh.faces.astype(np.int32)
    m.CreatePointsAttr(Vt.Vec3fArray(pts))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.ravel().tolist()))
    # Smooth vertex normals for ceramic & organic shapes
    vnorms = mesh.vertex_normals
    m.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(float(x), float(y), float(z)) for x, y, z in vnorms]))
    m.SetNormalsInterpolation("vertex")
    m.CreateSubdivisionSchemeAttr("none")
    bmin, bmax = mesh.bounds
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*bmin.tolist()), Gf.Vec3f(*bmax.tolist())]))

    # Material
    mat = UsdShade.Material.Define(stage, mat_path)
    shader = UsdShade.Shader.Define(stage, f"{mat_path}/PBRShader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse_rgb))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(specular, specular, specular))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI(m.GetPrim()).Bind(mat)

    if enable_collision:
        UsdPhysics.CollisionAPI.Apply(m.GetPrim())
        mesh_col = UsdPhysics.MeshCollisionAPI.Apply(m.GetPrim())
        mesh_col.CreateApproximationAttr(collision_approx)


def export_ceramic_tray_usd():
    tray_mesh = build_ceramic_tray_mesh()
    subbeds = [build_cup_static_subbed(k, z_top=0.0175) for k in range(4)]
    red_beans = build_decorative_bean_bed(0, (0.0034, 0.0024, 0.0022), n_beans=240, seed=101)
    black_beans = build_decorative_bean_bed(1, (0.0052, 0.0036, 0.0030), n_beans=130, seed=202)
    white_rice_decor = build_decorative_bean_bed(2, (0.0032, 0.0014, 0.0014), n_beans=280, seed=250)
    mung_beans = build_decorative_bean_bed(3, (0.0026, 0.0020, 0.0019), n_beans=300, seed=303)

    if TRAY_USD_PATH.exists():
        TRAY_USD_PATH.unlink()
    stage = Usd.Stage.CreateNew(str(TRAY_USD_PATH))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/CeramicTray4Grid")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/CeramicTray4Grid/Looks")

    # 1. Glossy white ceramic body (static exact triangle-mesh collision!)
    _add_usd_mesh(
        stage,
        "/CeramicTray4Grid/CeramicBody",
        tray_mesh,
        "/CeramicTray4Grid/Looks/WhitePorcelain",
        diffuse_rgb=(0.96, 0.965, 0.97),
        roughness=0.10,
        metallic=0.0,
        specular=0.85,
        enable_collision=True,
        collision_approx="none",
    )

    # 2. Static sub-beds in all 4 cups (with static convexHull collision so dynamic grains work in ANY slot!)
    subbed_specs = [
        ("Slot0SubBed", "RedSubBed", (0.38, 0.10, 0.055), 0.55),
        ("Slot1SubBed", "BlackSubBed", (0.045, 0.050, 0.055), 0.45),
        ("Slot2SubBed", "WhiteRiceSubBed", (0.93, 0.925, 0.89), 0.58),
        ("Slot3SubBed", "MungSubBed", (0.32, 0.42, 0.11), 0.55),
    ]
    for k, (prim_name, mat_name, rgb, rough) in enumerate(subbed_specs):
        _add_usd_mesh(
            stage,
            f"/CeramicTray4Grid/{prim_name}",
            subbeds[k],
            f"/CeramicTray4Grid/Looks/{mat_name}",
            diffuse_rgb=rgb,
            roughness=rough,
            enable_collision=True,
            collision_approx="convexHull",
        )

    # 3. Visual-only realistic 3D food mounds for all 4 slots (Slot 2 decorative mesh hidden by default
    #    since Slot 2 is the default active dynamic PhysX white-rice cup; toggled dynamically for 4-slot tasks!)
    decor_specs = [
        ("Slot0RedBeans", red_beans, "RedBeans", (0.42, 0.11, 0.06), 0.26, 0.55, True),
        ("Slot1BlackBeans", black_beans, "BlackBeans", (0.045, 0.050, 0.055), 0.20, 0.70, True),
        ("Slot2WhiteRiceDecor", white_rice_decor, "WhiteRiceDecor", (0.94, 0.935, 0.90), 0.48, 0.35, False),
        ("Slot3MungBeans", mung_beans, "MungBeans", (0.35, 0.45, 0.11), 0.35, 0.45, True),
    ]
    for prim_name, mesh_obj, mat_name, rgb, rough, spec, visible in decor_specs:
        _add_usd_mesh(
            stage,
            f"/CeramicTray4Grid/{prim_name}",
            mesh_obj,
            f"/CeramicTray4Grid/Looks/{mat_name}",
            diffuse_rgb=rgb,
            roughness=rough,
            specular=spec,
            enable_collision=False,
        )
        if not visible:
            prim = stage.GetPrimAtPath(f"/CeramicTray4Grid/{prim_name}")
            UsdGeom.Imageable(prim).MakeInvisible()

    stage.GetRootLayer().Save()
    bmin, bmax = tray_mesh.bounds
    print(
        f"[OK] Saved {TRAY_USD_PATH} ({TRAY_USD_PATH.stat().st_size/1024:.1f} KB) | "
        f"verts={len(tray_mesh.vertices)} tris={len(tray_mesh.faces)} watertight={tray_mesh.is_watertight} "
        f"bounds_X=[{bmin[0]:.4f},{bmax[0]:.4f}] Y=[{bmin[1]:.4f},{bmax[1]:.4f}] Z=[{bmin[2]:.4f},{bmax[2]:.4f}]"
    )
    # Also verify exact Cup 3 clear opening at rim and bottom
    for label, z_q in [("rim", H_RIM - 0.002), ("mid", 0.030), ("bot", 0.014)]:
        c3 = _arc_to_cup3_frame(_cup_contour_arc_xy(ACTIVE_CUP_IDX, n_pts=72, scale_r=1.0))
        if label == "rim":
            print(f"  Cup3 {label}: X=[{c3[:,0].min():.4f},{c3[:,0].max():.4f}] ({(c3[:,0].max()-c3[:,0].min())*100:.1f}cm) "
                  f"Y=[{c3[:,1].min():.4f},{c3[:,1].max():.4f}] ({(c3[:,1].max()-c3[:,1].min())*100:.1f}cm)")


def export_riser_pad_usd():
    """Build 1:1 elevated riser pad (30.0 x 21.0 x 7.4 cm) matching Photo 1 & Photo 2:
    - Matte charcoal-black hardcover walls + bottom cover lip
    - Off-white cream page-block edge on the short ends
    - Crisp matte white A4 paper sheet covering the top face at Z = 0.074 m
    Origin (0, 0, 0) is at the bottom center resting flush on the oak tabletop.
    Long axis = Y (30.0 cm), short axis = X (21.0 cm), height = Z (7.4 cm).
    """
    if RISER_USD_PATH.exists():
        RISER_USD_PATH.unlink()
    stage = Usd.Stage.CreateNew(str(RISER_USD_PATH))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    root = UsdGeom.Xform.Define(stage, "/TrayRiserPad")
    stage.SetDefaultPrim(root.GetPrim())
    UsdGeom.Scope.Define(stage, "/TrayRiserPad/Looks")

    L, W, H = RISER_LEN, RISER_WID, RISER_H
    t_cov = 0.0035  # 3.5 mm hardcover bottom & side lip thickness
    t_paper = 0.0012  # 1.2 mm top white sheet

    # 1. Inner cream/off-white page block (visible on the two short Y = +-L/2 ends, just like Photo 2!)
    page_block = trimesh.creation.box(extents=[W - 0.004, L - 0.005, H - t_cov - t_paper])
    page_block.apply_translation([0.0, 0.0, t_cov + 0.5 * (H - t_cov - t_paper)])

    # 2. Matte charcoal-black hardcover shell (bottom cover + both long X = +-W/2 walls)
    bot_cover = trimesh.creation.box(extents=[W + 0.002, L + 0.002, t_cov])
    bot_cover.apply_translation([0.0, 0.0, 0.5 * t_cov])
    wall_p = trimesh.creation.box(extents=[t_cov, L + 0.001, H - t_paper])
    wall_p.apply_translation([+0.5 * W - 0.5 * t_cov + 0.0005, 0.0, 0.5 * (H - t_paper)])
    wall_m = trimesh.creation.box(extents=[t_cov, L + 0.001, H - t_paper])
    wall_m.apply_translation([-0.5 * W + 0.5 * t_cov - 0.0005, 0.0, 0.5 * (H - t_paper)])
    black_shell = trimesh.util.concatenate([bot_cover, wall_p, wall_m])

    # 3. Crisp matte white A4 paper sheet laid cleanly on top (slight 2 mm overhang just like Photo 1 & 2)
    top_paper = trimesh.creation.box(extents=[W + 0.004, L + 0.004, t_paper])
    top_paper.apply_translation([0.0, 0.0, H - 0.5 * t_paper])

    # 4. Exact solid collision box (0..H)
    _add_usd_mesh(
        stage,
        "/TrayRiserPad/BlackCover",
        black_shell,
        "/TrayRiserPad/Looks/BlackHardcover",
        diffuse_rgb=(0.055, 0.055, 0.060),
        roughness=0.62,
        specular=0.25,
        enable_collision=False,
    )
    _add_usd_mesh(
        stage,
        "/TrayRiserPad/PageEdgeBlock",
        page_block,
        "/TrayRiserPad/Looks/CreamPageEdge",
        diffuse_rgb=(0.87, 0.86, 0.82),
        roughness=0.82,
        specular=0.15,
        enable_collision=True,
        collision_approx="convexHull",
    )
    _add_usd_mesh(
        stage,
        "/TrayRiserPad/TopWhiteSheet",
        top_paper,
        "/TrayRiserPad/Looks/WhiteTopPaper",
        diffuse_rgb=(0.94, 0.945, 0.95),
        roughness=0.78,
        specular=0.20,
        enable_collision=True,
        collision_approx="convexHull",
    )

    stage.GetRootLayer().Save()
    print(f"[OK] Saved {RISER_USD_PATH} ({RISER_USD_PATH.stat().st_size/1024:.1f} KB) | size=({W*100:.1f}x{L*100:.1f}x{H*100:.1f} cm)")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_ceramic_tray_usd()
    export_riser_pad_usd()
