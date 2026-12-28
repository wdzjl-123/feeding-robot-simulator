#!/usr/bin/env python
"""Convert a cavity proxy authored in the tool-mesh frame into the `spoon_tip` tool frame.

Use case
--------
For strict cavity fitting, it's convenient to model the cavity volume in DCC while looking at the spoon mesh
(`spoon.usd`), which lives in the tool mesh prim frame (`Link6/ee_tool/geometry/mesh`). Runtime counting,
however, queries particles in the `spoon_tip` body frame.

This script:
  1) Launches a 1-env sim and computes the fixed transform between `spoon_tip` and the mesh prim frame.
  2) Applies the inverse transform to an input cavity proxy mesh (assumed to be authored in the mesh frame).
  3) Writes a new USD where mesh points are expressed directly in the `spoon_tip` frame
     (so runtime rot/offset can be 0).

After conversion, bake the SDF from the output USD and run with:
  RM65_FOOD_SPOON_COUNT_MODE=cavity_sdf
  RM65_FOOD_CAVITY_SDF_OFFSET_*=0
  RM65_FOOD_CAVITY_SDF_ROT_*=identity
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def _add_repo_pkgs_to_syspath() -> None:
    source_dir = REPO_ROOT / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def _eprint(*args, **kwargs):
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def _resolve_existing_usd_path(path_str: str) -> Path:
    raw = Path(str(path_str)).expanduser()
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(Path.cwd() / raw)
        candidates.append(REPO_ROOT / raw)
    if raw.suffix.lower() in (".usd", ".usda"):
        alt_suffix = ".usda" if raw.suffix.lower() == ".usd" else ".usd"
        candidates.extend([c.with_suffix(alt_suffix) for c in candidates])
    tried = []
    for c in candidates:
        tried.append(str(c))
        if c.is_file():
            return c.resolve()
    raise FileNotFoundError(f"Input USD not found. Tried: {tried}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert cavity proxy from tool-mesh frame to spoon_tip frame.")
    p.add_argument(
        "--in-usd",
        type=str,
        default="source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume_dcc.usd",
        help=(
            "Input cavity proxy USD exported from DCC (mesh frame). "
            "If you export as .usda, the script will also try it."
        ),
    )
    p.add_argument(
        "--in-prim",
        type=str,
        default="/Spoon/geometry/cavity_volume",
        help="Prim path to the cavity Mesh in the input USD.",
    )
    p.add_argument(
        "--out-usd",
        type=str,
        default="source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd",
        help="Output USD (mesh points expressed in spoon_tip frame).",
    )
    p.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-v0",
        help="Gym task to load (must include the RM65 robot).",
    )
    p.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    p.add_argument("--headless", action="store_true", help="Run Isaac Sim headless.")
    p.add_argument("--env-id", type=int, default=0, help="Env index to inspect (0-based).")
    p.add_argument("--tool-body", type=str, default="spoon_tip", help="Tool body / prim name (tool-local frame).")
    p.add_argument(
        "--ref-prim",
        type=str,
        default="Link6/ee_tool/geometry/mesh",
        help="Reference mesh prim for the input cavity frame (absolute path or robot-relative path).",
    )
    p.add_argument(
        "--apply-xform",
        action="store_true",
        help="Apply the input prim's local-to-world xform to points before conversion (useful when the DCC export "
        "has non-identity Xform ops above the Mesh).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    # Fail fast on missing/invalid input USD before launching Isaac Sim.
    in_usd = _resolve_existing_usd_path(args.in_usd)
    in_stage = None
    pts_np = None
    face_counts = None
    face_indices = None
    try:
        import numpy as np
        from pxr import Usd, UsdGeom

        in_stage = Usd.Stage.Open(str(in_usd))
        if in_stage is None:
            raise RuntimeError(f"Failed to open input USD: {in_usd}")
        in_prim = in_stage.GetPrimAtPath(str(args.in_prim))
        if in_prim is None or not in_prim.IsValid():
            raise RuntimeError(f"Missing input prim '{args.in_prim}' in {in_usd}")
        in_mesh = UsdGeom.Mesh(in_prim)
        if in_mesh is None:
            raise RuntimeError(f"Input prim '{args.in_prim}' is not a UsdGeom.Mesh: {in_usd}")

        pts = in_mesh.GetPointsAttr().Get() or []
        if not pts:
            raise RuntimeError(f"Input mesh has no points: {args.in_prim}")
        if args.apply_xform:
            in_xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            in_xform = in_xform_cache.GetLocalToWorldTransform(in_prim)
            pts = [in_xform.Transform(p) for p in pts]
        pts_np = np.asarray([[p[0], p[1], p[2]] for p in pts], dtype=np.float32)

        face_counts = in_mesh.GetFaceVertexCountsAttr().Get() or []
        face_indices = in_mesh.GetFaceVertexIndicesAttr().Get() or []
        if not face_counts or not face_indices:
            raise RuntimeError(f"Input mesh has no faces: {args.in_prim}")
    finally:
        # Drop the stage handle before starting Kit; we only needed to validate and read mesh data.
        in_stage = None

    _add_repo_pkgs_to_syspath()

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    env = None
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        import torch
        from isaaclab.utils import math as math_utils
        from pxr import Gf, Usd, UsdGeom, Vt
        import isaacsim.core.utils.stage as stage_utils

        # --- 1) Compute tool<->ref transform in the live env stage ---
        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
        env = gym.make(args.task, cfg=env_cfg)
        env.reset()
        uenv = env.unwrapped

        # Ensure USD transforms are up-to-date (give PhysX a few ticks to publish body xforms).
        dt = float(getattr(uenv, "physics_dt", 0.0) or 0.0)
        for _ in range(5):
            try:
                uenv.scene.write_data_to_sim()
            except Exception:
                pass
            try:
                uenv.sim.step(render=False)
            except Exception:
                pass
            try:
                uenv.scene.update(dt=dt)
            except Exception:
                pass
            try:
                app.update()
            except Exception:
                pass

        stage = stage_utils.get_current_stage()
        env_root = f"{uenv.scene.env_ns}/env_{int(args.env_id)}"
        robot_path = f"{env_root}/Robot"
        robot_prim = stage.GetPrimAtPath(robot_path)
        if robot_prim is None or not robot_prim.IsValid():
            raise RuntimeError(f"Robot prim not found: {robot_path}")

        ref_path = str(args.ref_prim)
        if not ref_path.startswith("/"):
            ref_path = f"{robot_path}/{ref_path}"
        ref_prim = stage.GetPrimAtPath(ref_path)
        if ref_prim is None or not ref_prim.IsValid():
            raise RuntimeError(f"Reference prim not found: {ref_path}")

        # Tool world pose from physics/articulation API (USD xforms are not reliable for fixed-joint bodies).
        robot = uenv.scene["robot"]
        tool_id = robot.find_bodies(str(args.tool_body))[0][0]
        tool_pos_w = robot.data.body_pos_w[0, tool_id]
        tool_quat_w = robot.data.body_quat_w[0, tool_id]

        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        T_ref_w = xform_cache.GetLocalToWorldTransform(ref_prim)
        # Ref rotation from USD may include scaling; orthonormalize before converting to a quaternion.
        R_ref = T_ref_w.ExtractRotationMatrix().GetOrthonormalized()
        R_ref_t = torch.tensor(
            [
                [float(R_ref[0][0]), float(R_ref[0][1]), float(R_ref[0][2])],
                [float(R_ref[1][0]), float(R_ref[1][1]), float(R_ref[1][2])],
                [float(R_ref[2][0]), float(R_ref[2][1]), float(R_ref[2][2])],
            ],
            device=tool_pos_w.device,
            dtype=tool_pos_w.dtype,
        )
        ref_quat_w = math_utils.quat_from_matrix(R_ref_t.view(1, 3, 3)).squeeze(0)
        ref_pos_w = torch.tensor(
            [float(v) for v in T_ref_w.ExtractTranslation()], device=tool_pos_w.device, dtype=tool_pos_w.dtype
        )

        q_tool_to_ref = math_utils.quat_mul(
            math_utils.quat_conjugate(ref_quat_w.view(1, 4)), tool_quat_w.view(1, 4)
        ).squeeze(0)
        t_ref = math_utils.quat_apply_inverse(ref_quat_w.view(1, 4), (tool_pos_w - ref_pos_w).view(1, 3)).squeeze(0)
        offset = -math_utils.quat_apply_inverse(q_tool_to_ref.view(1, 4), t_ref.view(1, 3)).squeeze(0)

        q_tool_to_ref = q_tool_to_ref.to(dtype=torch.float32).detach().cpu()
        offset = offset.to(dtype=torch.float32).detach().cpu()

        # --- 2) Load input cavity proxy (mesh frame) and transform points into tool frame ---
        out_usd = Path(args.out_usd).expanduser()
        if not out_usd.is_absolute():
            out_usd = (REPO_ROOT / out_usd).resolve()
        else:
            out_usd = out_usd.resolve()
        out_usd.parent.mkdir(parents=True, exist_ok=True)

        if pts_np is None or face_counts is None or face_indices is None:
            raise RuntimeError("Internal error: input mesh data was not loaded.")
        pts_t = torch.as_tensor(pts_np, dtype=torch.float32)
        quat = q_tool_to_ref.view(1, 4).expand(pts_t.shape[0], -1)
        pts_tool_t = math_utils.quat_apply_inverse(quat, pts_t) + offset.view(1, 3)
        pts_tool_np = pts_tool_t.detach().cpu().numpy()
        pts_tool = [Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in pts_tool_np]

        # --- 3) Write output USD (points directly in spoon_tip frame; no extra xforms) ---
        out_stage = Usd.Stage.CreateNew(str(out_usd))
        out_stage.SetMetadata("metersPerUnit", 1.0)
        UsdGeom.SetStageUpAxis(out_stage, UsdGeom.Tokens.z)
        UsdGeom.Xform.Define(out_stage, "/Spoon")
        UsdGeom.Xform.Define(out_stage, "/Spoon/geometry")
        out_mesh = UsdGeom.Mesh.Define(out_stage, str(args.in_prim))
        out_mesh.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
        out_mesh.CreatePointsAttr(Vt.Vec3fArray(pts_tool))
        out_mesh.CreateFaceVertexCountsAttr(Vt.IntArray([int(x) for x in face_counts]))
        out_mesh.CreateFaceVertexIndicesAttr(Vt.IntArray([int(x) for x in face_indices]))
        out_mesh.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
        out_mesh.CreateDoubleSidedAttr().Set(False)

        # extent (optional)
        mn = [min(p[i] for p in pts_tool) for i in range(3)]
        mx = [max(p[i] for p in pts_tool) for i in range(3)]
        out_mesh.CreateExtentAttr().Set(Vt.Vec3fArray([Gf.Vec3f(*mn), Gf.Vec3f(*mx)]))

        out_stage.Save()
        _eprint("[CavityProxyConvert] wrote:", str(out_usd))
        _eprint("[CavityProxyConvert] input_usd:", str(in_usd))
        _eprint("[CavityProxyConvert] input_prim:", str(args.in_prim))
        _eprint("[CavityProxyConvert] ref_prim:", ref_path)
        _eprint("[CavityProxyConvert] tool_body:", str(args.tool_body))
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        app.close()


if __name__ == "__main__":
    main()
