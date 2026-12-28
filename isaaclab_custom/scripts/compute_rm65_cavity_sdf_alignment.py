#!/usr/bin/env python
"""Compute tool->SDF alignment for method-3 (cavity_sdf) particle counting.

Why this exists
---------------
Runtime particle counting queries an SDF in *tool-local* coordinates (usually the `spoon_tip` body frame).
If you build/bake your cavity proxy in a different fixed frame (commonly the tool mesh prim frame
`Link6/ee_tool/geometry/mesh`, i.e. the frame used by `spoon.usd`), you must provide a fixed 6DoF transform
from the tool frame -> SDF frame.

This script launches a 1-env sim, reads the live USD transforms, and prints environment variables that match
the runtime semantics in `food_particles.py`:

  p_sdf = quat_apply(rot_wxyz, p_tool - offset_xyz)

The computed values are:
  - RM65_FOOD_CAVITY_SDF_ROT_[WXYZ]
  - RM65_FOOD_CAVITY_SDF_OFFSET_[XYZ]_M
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _add_repo_pkgs_to_syspath() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def _eprint(*args, **kwargs):
    kwargs.setdefault("file", sys.stderr)
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute RM65 cavity SDF alignment (tool frame -> SDF frame).")
    p.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-v0",
        help="Gym task to load (must include the RM65 robot).",
    )
    p.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    p.add_argument("--num-envs", type=int, default=1, help="Number of envs (recommended: 1).")
    p.add_argument("--env-id", type=int, default=0, help="Env index to inspect (0-based).")
    p.add_argument("--headless", action="store_true", help="Run Isaac Sim headless.")
    p.add_argument("--tool-body", type=str, default="spoon_tip", help="Tool body / prim name (tool-local frame).")
    p.add_argument(
        "--ref-prim",
        type=str,
        default="Link6/ee_tool/geometry/mesh",
        help="Reference prim for the SDF frame (absolute path or robot-relative path).",
    )
    p.add_argument("--print-export", action="store_true", help="Print as `export NAME=value` lines.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_envs != 1:
        _eprint("[WARN] Recommended: --num-envs 1 (transform query is intended for a single env).")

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
        from pxr import Usd, UsdGeom
        import isaacsim.core.utils.stage as stage_utils

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=int(args.num_envs))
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

        # Tool world pose from the physics/articulation API (USD xforms are not reliable for fixed-joint bodies).
        robot = uenv.scene["robot"]
        tool_id = robot.find_bodies(str(args.tool_body))[0][0]
        tool_pos_w = robot.data.body_pos_w[0, tool_id]
        tool_quat_w = robot.data.body_quat_w[0, tool_id]

        # Reference prim pose in world:
        # IMPORTANT: USD xforms for articulated links can be stale when Fabric is enabled.
        # Compute `ref_prim` pose from:
        #   (A) USD-authored relative transform from link-body -> ref_prim, and
        #   (B) simulated link-body pose from the articulation state.
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())

        def _prim_body_name(prim_path: str) -> str | None:
            # /.../Robot/<BodyName>/...
            try:
                rel = str(prim_path).split(robot_path + "/", 1)[1]
                return rel.split("/", 1)[0]
            except Exception:
                return None

        body_name = _prim_body_name(ref_path)
        if not body_name:
            raise RuntimeError(f"Unable to infer link body name from ref path: {ref_path}")
        body_prim = stage.GetPrimAtPath(f"{robot_path}/{body_name}")
        if body_prim is None or not body_prim.IsValid():
            raise RuntimeError(f"Body prim not found: {robot_path}/{body_name}")
        body_id = robot.find_bodies(body_name)[0][0]
        body_pos_w = robot.data.body_pos_w[0, body_id]
        body_quat_w = robot.data.body_quat_w[0, body_id]

        T_body_usd = xform_cache.GetLocalToWorldTransform(body_prim)
        T_ref_usd = xform_cache.GetLocalToWorldTransform(ref_prim)
        # `ref_to_body` maps points from ref-local -> body-local (row-vector convention in Gf.Matrix4d.Transform()).
        # We need the *ref origin in body frame* for ref world position, and the inverse rotation for ref world
        # orientation (body->ref).
        ref_to_body = T_ref_usd * T_body_usd.GetInverse()

        # Extract the ref->body rotation. Orthonormalize to remove scale/shear.
        R_rb = ref_to_body.ExtractRotationMatrix().GetOrthonormalized()
        R_rb_t = torch.tensor(
            [
                [float(R_rb[0][0]), float(R_rb[0][1]), float(R_rb[0][2])],
                [float(R_rb[1][0]), float(R_rb[1][1]), float(R_rb[1][2])],
                [float(R_rb[2][0]), float(R_rb[2][1]), float(R_rb[2][2])],
            ],
            device=tool_pos_w.device,
            dtype=tool_pos_w.dtype,
        )
        quat_ref_to_body = math_utils.quat_from_matrix(R_rb_t.view(1, 3, 3)).squeeze(0)
        quat_body_to_ref = math_utils.quat_conjugate(quat_ref_to_body)
        # Translation of ref origin expressed in body frame.
        t_body_to_ref = torch.tensor(
            [float(v) for v in ref_to_body.ExtractTranslation()],
            device=tool_pos_w.device,
            dtype=tool_pos_w.dtype,
        )

        ref_quat_w = math_utils.quat_mul(body_quat_w.view(1, 4), quat_body_to_ref.view(1, 4)).squeeze(0)
        ref_pos_w = body_pos_w + math_utils.quat_apply(body_quat_w.view(1, 4), t_body_to_ref.view(1, 3)).squeeze(0)

        # Relative transform from tool-local -> ref-local:
        #   p_ref = R_ref^T (R_tool p_tool + p_tool_w - p_ref_w)
        # => rot = q_ref^* ⊗ q_tool, and t_ref = R_ref^T (p_tool_w - p_ref_w)
        q_rel = math_utils.quat_mul(
            math_utils.quat_conjugate(ref_quat_w.view(1, 4)), tool_quat_w.view(1, 4)
        ).squeeze(0)
        t_ref = math_utils.quat_apply_inverse(ref_quat_w.view(1, 4), (tool_pos_w - ref_pos_w).view(1, 3)).squeeze(0)
        # Convert p_ref = R p_tool + t into p_ref = R (p_tool - offset) => offset = -R^T t.
        offset = -math_utils.quat_apply_inverse(q_rel.view(1, 4), t_ref.view(1, 3)).squeeze(0)

        q_rel = q_rel.to(dtype=torch.float32).detach().cpu()
        offset = offset.to(dtype=torch.float32).detach().cpu()
        w, x, y, z = (float(v) for v in q_rel.tolist())
        ox, oy, oz = (float(v) for v in offset.tolist())

        _eprint("[CavitySDFAlign] tool_body:", args.tool_body)
        _eprint("[CavitySDFAlign] ref_prim:", ref_path)
        _eprint("[CavitySDFAlign] rot_wxyz:", (w, x, y, z))
        _eprint("[CavitySDFAlign] offset_xyz_m:", (ox, oy, oz))
        _eprint("[CavitySDFAlign] semantics: p_sdf = quat_apply(rot_wxyz, p_tool - offset_xyz)")

        if args.print_export:
            _eprint(f"export RM65_FOOD_CAVITY_SDF_ROT_W={w:.9g}")
            _eprint(f"export RM65_FOOD_CAVITY_SDF_ROT_X={x:.9g}")
            _eprint(f"export RM65_FOOD_CAVITY_SDF_ROT_Y={y:.9g}")
            _eprint(f"export RM65_FOOD_CAVITY_SDF_ROT_Z={z:.9g}")
            _eprint(f"export RM65_FOOD_CAVITY_SDF_OFFSET_X_M={ox:.9g}")
            _eprint(f"export RM65_FOOD_CAVITY_SDF_OFFSET_Y_M={oy:.9g}")
            _eprint(f"export RM65_FOOD_CAVITY_SDF_OFFSET_Z_M={oz:.9g}")
    finally:
        try:
            if env is not None:
                env.close()
        except Exception:
            pass
        app.close()


if __name__ == "__main__":
    main()
