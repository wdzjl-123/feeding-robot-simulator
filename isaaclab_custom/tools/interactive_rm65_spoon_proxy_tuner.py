#!/usr/bin/env python
"""
Interactive RM65 spoon *mesh proxy* tuner (position / rotation / scale).

What it does
  - Loads an RM65 feed task scene.
  - Enables the particle mesh-proxy spoon (kinematic-follow) and makes it visible.
  - Lets you manually adjust the proxy's local transform (relative to the followed link) via a small UI.
  - Prints the updated values whenever they change so you can copy them into env vars.

Usage (GUI):
  ./isaaclab.sh -p tools/interactive_rm65_spoon_proxy_tuner.py \\
    --task Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0

Optional: start from your tuned scene config:
  RM65_SCENE_CFG=source/isaaclab_tasks/isaaclab_tasks/manager_based/manipulation/feed/config/rm65/scene_cfg_tuned_latest.json \\
  ./isaaclab.sh -p tools/interactive_rm65_spoon_proxy_tuner.py --task Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0

Notes
  - The transform you edit is the proxy group prim:
      /World/envs/env_0/SpoonParticleProxy/ParticleProxy
    (the exact path depends on env vars; it is printed on startup).
  - For mesh-copy mode, we default the kinematic follow target to Link6 so the proxy can mirror the
    `Link6/ee_tool` xform stack 1:1 (including authored `ee_tool` scale).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path


# Ensure local source packages are importable when running via kit python.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))

from isaaclab.app import AppLauncher


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive RM65 spoon mesh-proxy tuner.")
    parser.add_argument(
        "--task",
        type=str,
        default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0",
        help="Gym task to load.",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="Simulation device.")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of environments.")
    parser.add_argument("--headless", action="store_true", help="Run without viewer (no UI).")
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Optional JSON output path for the current proxy transform (overwritten on changes).",
    )
    parser.add_argument(
        "--no-default-proxy-env",
        action="store_true",
        help="Do not set default RM65_SPOON_PARTICLE_PROXY_* env vars (use your shell env as-is).",
    )
    return parser.parse_args()


def _quat_from_rpy_deg(roll_deg: float, pitch_deg: float, yaw_deg: float) -> tuple[float, float, float, float]:
    """Quaternion from XYZ Euler angles (deg), returned as (w, x, y, z)."""
    r = math.radians(float(roll_deg))
    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))
    cy = math.cos(y * 0.5)
    sy = math.sin(y * 0.5)
    cr = math.cos(r * 0.5)
    sr = math.sin(r * 0.5)
    cp = math.cos(p * 0.5)
    sp = math.sin(p * 0.5)
    qw = cy * cr * cp + sy * sr * sp
    qx = cy * sr * cp - sy * cr * sp
    qy = cy * cr * sp + sy * sr * cp
    qz = sy * cr * cp - cy * sr * sp
    return (float(qw), float(qx), float(qy), float(qz))


def main() -> None:
    args = parse_args()

    # Set sensible defaults for mesh-proxy tuning, but do not override user-provided env vars unless requested.
    if not args.no_default_proxy_env:
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_ENABLE", "1")
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE", "kinematic")
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_MODE", "mesh")
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_MESH_MIRROR_XFORMS", "1")
        # When tuning by hand, disable auto-align so it doesn't overwrite your changes each startup.
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_TO_SOURCE", "0")
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_BODY_NAME", "Link6")
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY", "Link6")
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_PRIM", "{ENV_REGEX_NS}/Robot/Link6")
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_VISIBLE", "1")
        # For 1:1 visual replacement, hide the original spoon mesh and disable its collision.
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL", "0")  # start with both visible
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_DISABLE_SOURCE_COLLISION", "1")
        os.environ.setdefault("RM65_SPOON_PARTICLE_PROXY_MESH_COLLISION_MODE", "sdf")

    # Launch app early so omni.* extensions are available.
    simulation_app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import omni.kit.app
    import omni.ui as ui

    import isaaclab.sim as sim_utils
    from isaaclab.scene import InteractiveScene
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    import isaaclab_tasks  # noqa: F401

    from pxr import Gf, UsdGeom

    def _env_flag(name: str, default: bool) -> bool:
        v = os.getenv(name, "1" if default else "0").strip().lower()
        return v not in ("0", "false", "no", "off")

    def _set_visible(prim_path: str, is_visible: bool) -> None:
        stage = sim_utils.get_current_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return
        try:
            img = UsdGeom.Imageable(prim)
            if is_visible:
                img.MakeVisible()
            else:
                img.MakeInvisible()
        except Exception:
            return

    def _ensure_clean_xform(path: str, *, translation, orientation, scale) -> None:
        stage = sim_utils.get_current_stage()
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return
        try:
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            op_t = xf.AddTranslateOp()
            op_q = xf.AddOrientOp()
            op_s = xf.AddScaleOp()
            op_t.Set(Gf.Vec3d(float(translation[0]), float(translation[1]), float(translation[2])))
            op_q.Set(
                Gf.Quatf(
                    float(orientation[0]),
                    Gf.Vec3f(float(orientation[1]), float(orientation[2]), float(orientation[3])),
                )
            )
            op_s.Set(Gf.Vec3f(float(scale[0]), float(scale[1]), float(scale[2])))
        except Exception:
            return

    def _read_local_xform(path: str) -> tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float]]:
        stage = sim_utils.get_current_stage()
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsValid():
            return (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0)
        try:
            t = prim.GetAttribute("xformOp:translate").Get()
        except Exception:
            t = None
        try:
            q = prim.GetAttribute("xformOp:orient").Get()
        except Exception:
            q = None
        try:
            s = prim.GetAttribute("xformOp:scale").Get()
        except Exception:
            s = None
        if t is None:
            t = (0.0, 0.0, 0.0)
        if q is None:
            q = Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0))
        if s is None:
            s = (1.0, 1.0, 1.0)
        try:
            q_w = float(q.GetReal())
            q_xyz = q.GetImaginary()
            quat = (q_w, float(q_xyz[0]), float(q_xyz[1]), float(q_xyz[2]))
        except Exception:
            quat = (1.0, 0.0, 0.0, 0.0)
        return (float(t[0]), float(t[1]), float(t[2])), quat, (float(s[0]), float(s[1]), float(s[2]))

    # Build scene.
    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.sim.device = args.device

    sim = sim_utils.SimulationContext(env_cfg.sim)
    if not args.headless:
        sim.set_camera_view(eye=[1.0, -0.9, 0.7], target=[0.35, 0.0, 0.25])
    scene = InteractiveScene(env_cfg.scene)

    sim.reset()
    scene.reset()
    sim_dt = sim.get_physics_dt()
    scene.update(sim_dt)

    # Resolve proxy prim paths (env_0 only for interactive tuning).
    env_root = str(scene.env_prim_paths[0]) if hasattr(scene, "env_prim_paths") and scene.env_prim_paths else "/World/envs/env_0"
    proxy_root_tmpl = os.getenv("RM65_SPOON_PARTICLE_PROXY_KINEMATIC_ROOT", "{ENV_REGEX_NS}/SpoonParticleProxy").strip() or "{ENV_REGEX_NS}/SpoonParticleProxy"
    group_name = os.getenv("RM65_SPOON_PARTICLE_PROXY_GROUP", "ParticleProxy").strip() or "ParticleProxy"
    proxy_root = proxy_root_tmpl.replace("{ENV_REGEX_NS}", env_root)
    group_path = f"{proxy_root}/{group_name}"

    # Candidate mesh paths (mirror-xforms vs fallback MeshFrame).
    mesh_candidates = [
        f"{group_path}/ee_tool/geometry/mesh",
        f"{group_path}/MeshFrame/MeshProxy",
    ]
    mesh_path = ""
    stage = sim_utils.get_current_stage()
    for p in mesh_candidates:
        prim = stage.GetPrimAtPath(p)
        if prim and prim.IsValid() and prim.IsA(UsdGeom.Mesh):
            mesh_path = p
            break

    src_mesh_path = f"{env_root}/Robot/Link6/ee_tool/geometry/mesh"
    if mesh_path:
        print(f"[ProxyTune] proxy_mesh={mesh_path}", flush=True)
    print(f"[ProxyTune] proxy_group={group_path}", flush=True)
    print(f"[ProxyTune] source_mesh={src_mesh_path}", flush=True)
    print("[ProxyTune] Tip: toggle source/proxy visibility in the UI to compare alignment.", flush=True)

    # Initial values from stage.
    (t0x, t0y, t0z), (q0w, q0x, q0y, q0z), (s0x, s0y, s0z) = _read_local_xform(group_path)
    # Ensure group has a clean editable xform stack without clobbering the current values.
    _ensure_clean_xform(
        group_path,
        translation=(t0x, t0y, t0z),
        orientation=(q0w, q0x, q0y, q0z),
        scale=(s0x, s0y, s0z),
    )
    # Convert quat -> rpy (deg) using IsaacLab math helper if available.
    roll0 = pitch0 = yaw0 = 0.0
    try:
        import torch
        from isaaclab.utils.math import euler_xyz_from_quat

        r, p, y = euler_xyz_from_quat(torch.tensor([[q0w, q0x, q0y, q0z]], dtype=torch.float32))
        roll0 = float(r.item() * 180.0 / math.pi)
        pitch0 = float(p.item() * 180.0 / math.pi)
        yaw0 = float(y.item() * 180.0 / math.pi)
    except Exception:
        roll0 = pitch0 = yaw0 = 0.0

    def _emit_snapshot(reason: str) -> None:
        (tx, ty, tz), (qw, qx, qy, qz), (sx, sy, sz) = _read_local_xform(group_path)
        # Best-effort rpy for printing.
        rdeg = pdeg = ydeg = 0.0
        try:
            import torch
            from isaaclab.utils.math import euler_xyz_from_quat

            r, p, y = euler_xyz_from_quat(torch.tensor([[qw, qx, qy, qz]], dtype=torch.float32))
            rdeg = float(r.item() * 180.0 / math.pi)
            pdeg = float(p.item() * 180.0 / math.pi)
            ydeg = float(y.item() * 180.0 / math.pi)
        except Exception:
            pass
        print(
            "[ProxyTune] "
            f"{reason} "
            f"t=({tx:+.4f},{ty:+.4f},{tz:+.4f}) "
            f"rpy_deg=({rdeg:+.2f},{pdeg:+.2f},{ydeg:+.2f}) "
            f"s=({sx:.4f},{sy:.4f},{sz:.4f})",
            flush=True,
        )
        # Also print env-var snippet (copy/paste friendly).
        print(
            "[ProxyTune] export "
            f"RM65_SPOON_PARTICLE_PROXY_GROUP_T_X_M={tx:+.6f} "
            f"RM65_SPOON_PARTICLE_PROXY_GROUP_T_Y_M={ty:+.6f} "
            f"RM65_SPOON_PARTICLE_PROXY_GROUP_T_Z_M={tz:+.6f} "
            f"RM65_SPOON_PARTICLE_PROXY_GROUP_R_ROLL_DEG={rdeg:+.3f} "
            f"RM65_SPOON_PARTICLE_PROXY_GROUP_R_PITCH_DEG={pdeg:+.3f} "
            f"RM65_SPOON_PARTICLE_PROXY_GROUP_R_YAW_DEG={ydeg:+.3f} "
            f"RM65_SPOON_PARTICLE_PROXY_GROUP_SCALE={sx:.6f}",
            flush=True,
        )
        if args.save_path:
            try:
                payload = {
                    "proxy_group_prim": group_path,
                    "proxy_mesh_prim": mesh_path or None,
                    "t_xyz_m": [tx, ty, tz],
                    "rpy_deg": [rdeg, pdeg, ydeg],
                    "scale_xyz": [sx, sy, sz],
                }
                Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
                Path(args.save_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except Exception:
                pass

    if args.headless:
        _emit_snapshot("headless_snapshot")
        simulation_app.close()
        return

    # --- UI ---
    updating_from_stage = {"flag": False}

    window = ui.Window("RM65 Spoon Proxy Tuner", width=420, height=420, visible=True)
    with window.frame:
        with ui.VStack(spacing=6):
            ui.Label("Edit proxy group local transform (relative to followed link).", height=18)

            with ui.HStack():
                show_src_cb = ui.CheckBox()
                show_src_cb.model.set_value(not _env_flag("RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL", False))
                ui.Label("Show source spoon mesh", width=240)

            with ui.HStack():
                show_proxy_cb = ui.CheckBox()
                show_proxy_cb.model.set_value(True)
                ui.Label("Show proxy mesh", width=240)

            ui.Line(height=2)

            ui.Label("Translation (m)")
            with ui.HStack():
                tx_drag = ui.FloatDrag(name="tx", width=120)
                ty_drag = ui.FloatDrag(name="ty", width=120)
                tz_drag = ui.FloatDrag(name="tz", width=120)
                tx_drag.model.set_value(t0x)
                ty_drag.model.set_value(t0y)
                tz_drag.model.set_value(t0z)

            ui.Label("Rotation RPY (deg)")
            with ui.HStack():
                rr_drag = ui.FloatDrag(name="roll", width=120)
                rp_drag = ui.FloatDrag(name="pitch", width=120)
                ry_drag = ui.FloatDrag(name="yaw", width=120)
                rr_drag.model.set_value(roll0)
                rp_drag.model.set_value(pitch0)
                ry_drag.model.set_value(yaw0)

            ui.Label("Scale (uniform)")
            with ui.HStack():
                s_drag = ui.FloatDrag(name="scale", width=120)
                s_drag.model.set_value(s0x)
                ui.Button("Reset", clicked_fn=lambda: _ensure_clean_xform(group_path, translation=(0.0, 0.0, 0.0), orientation=(1.0, 0.0, 0.0, 0.0), scale=(1.0, 1.0, 1.0)))
                ui.Button("Print", clicked_fn=lambda: _emit_snapshot("manual_print"))

    def _apply_from_ui() -> None:
        if updating_from_stage["flag"]:
            return
        tx = float(tx_drag.model.get_value_as_float())
        ty = float(ty_drag.model.get_value_as_float())
        tz = float(tz_drag.model.get_value_as_float())
        rr = float(rr_drag.model.get_value_as_float())
        rp = float(rp_drag.model.get_value_as_float())
        ry = float(ry_drag.model.get_value_as_float())
        s = float(s_drag.model.get_value_as_float())
        if not (s > 0.0):
            s = 1.0
        qw, qx, qy, qz = _quat_from_rpy_deg(rr, rp, ry)
        _ensure_clean_xform(group_path, translation=(tx, ty, tz), orientation=(qw, qx, qy, qz), scale=(s, s, s))

    tx_drag.model.add_value_changed_fn(lambda _m: _apply_from_ui())
    ty_drag.model.add_value_changed_fn(lambda _m: _apply_from_ui())
    tz_drag.model.add_value_changed_fn(lambda _m: _apply_from_ui())
    rr_drag.model.add_value_changed_fn(lambda _m: _apply_from_ui())
    rp_drag.model.add_value_changed_fn(lambda _m: _apply_from_ui())
    ry_drag.model.add_value_changed_fn(lambda _m: _apply_from_ui())
    s_drag.model.add_value_changed_fn(lambda _m: _apply_from_ui())

    def _on_toggle_src(_m) -> None:
        show = bool(show_src_cb.model.get_value_as_bool())
        _set_visible(src_mesh_path, bool(show))

    def _on_toggle_proxy(_m) -> None:
        show = bool(show_proxy_cb.model.get_value_as_bool())
        if mesh_path:
            _set_visible(mesh_path, bool(show))

    show_src_cb.model.add_value_changed_fn(_on_toggle_src)
    show_proxy_cb.model.add_value_changed_fn(_on_toggle_proxy)

    # Poll stage xform so viewport-gizmo edits are also reflected and printed.
    last_print = {"t": 0.0}
    last_state = {"val": _read_local_xform(group_path)}

    def _poll_stage_xform(_e) -> None:  # noqa: ARG001 - kit passes event payload
        cur = _read_local_xform(group_path)
        prev = last_state["val"]
        # Simple thresholding.
        if cur == prev:
            return
        last_state["val"] = cur
        updating_from_stage["flag"] = True
        try:
            (tx, ty, tz), (qw, qx, qy, qz), (sx, _sy, _sz) = cur
            tx_drag.model.set_value(float(tx))
            ty_drag.model.set_value(float(ty))
            tz_drag.model.set_value(float(tz))
            s_drag.model.set_value(float(sx))
            try:
                import torch
                from isaaclab.utils.math import euler_xyz_from_quat

                r, p, y = euler_xyz_from_quat(torch.tensor([[qw, qx, qy, qz]], dtype=torch.float32))
                rr_drag.model.set_value(float(r.item() * 180.0 / math.pi))
                rp_drag.model.set_value(float(p.item() * 180.0 / math.pi))
                ry_drag.model.set_value(float(y.item() * 180.0 / math.pi))
            except Exception:
                pass
        finally:
            updating_from_stage["flag"] = False

        now = time.time()
        if now - last_print["t"] >= 0.15:
            last_print["t"] = now
            _emit_snapshot("pose_changed")

    poll_sub = omni.kit.app.get_app().get_update_event_stream().create_subscription_to_pop(
        _poll_stage_xform, name="rm65_spoon_proxy_tuner_poll"
    )
    _ = poll_sub  # keep alive

    _emit_snapshot("ready")

    # Run until the user closes the app.
    try:
        while simulation_app.is_running():
            sim.step()
            scene.update(sim_dt)
    except KeyboardInterrupt:
        pass
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
