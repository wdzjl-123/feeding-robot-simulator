"""Evaluation-only ContactEval variant for bowl contacts during RM65 scooping.

This configuration enables PhysX contact reporting on the robot and adds a ContactSensor attached to the
robot's ``spoon_tip`` body, filtered against the bowl prim. The goal is to diagnose whether the spoon is
being blocked by collisions (e.g. rim contact) while trying to follow the semantic scoop command.

This config is intended for debugging and evaluation only; PPO training should continue to use the standard
``RM65WaypointIKResidualEnvCfg`` task.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import isaaclab.sim as sim_utils
import torch
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sensors.contact_sensor import ContactSensorCfg
from isaaclab.utils import configclass

from .joint_pos_env_cfg import RM65WaypointIKResidualEnvCfg


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return float(default)


def _env_int(name: str, default: int) -> int:
    try:
        return int(float(os.getenv(name, str(default))))
    except Exception:
        return int(default)


def _env_flag(name: str, default: bool = True) -> bool:
    v = os.getenv(name, "1" if default else "0").strip().lower()
    return v not in ("0", "false", "no", "off")


def _env_list(name: str, default: str = "") -> list[str]:
    raw = os.getenv(name, default)
    if raw is None:
        return []
    raw = str(raw).strip()
    if not raw:
        return []
    # Accept comma/semicolon-separated lists.
    parts = []
    for chunk in raw.replace(";", ",").split(","):
        chunk = chunk.strip()
        if chunk:
            parts.append(chunk)
    return parts


def set_link_collision_enabled(
    env,
    env_ids,
    *,
    link_names: list[str],
    collision_enabled: bool,
) -> None:
    """Enable/disable collision geometry under specified robot link prims (evaluation-only).

    This is a pragmatic escape hatch for debugging when the wrist/link collides with the bowl and blocks
    the spoon tip. It is intentionally opt-in via env vars.
    """
    if not link_names:
        return
    stage = sim_utils.get_current_stage()
    # For SDF meshes on dynamic bodies, some collision flags may not behave as expected. As a more robust
    # "don't care about collisions" option for debugging, we can strip collision APIs when disabling.
    strip_collision_apis = os.getenv("RM65_SCOOP_DISABLE_COLLISION_STRIP_APIS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )
    try:
        from pxr import PhysxSchema, Usd, UsdPhysics
    except Exception:  # pragma: no cover - only available inside Isaac Sim
        PhysxSchema = None
        Usd = None
        UsdPhysics = None
    env_ids_list = _resolve_env_ids(env, env_ids)
    for env_id in env_ids_list:
        try:
            env_root = str(env.scene.env_prim_paths[int(env_id)])
        except Exception:
            continue
        for link_name in link_names:
            if not link_name:
                continue
            link_name = str(link_name).strip()
            if not link_name:
                continue
            # Interpret names as "/.../Robot/<link>"-relative unless explicitly absolute.
            link_path = link_name if link_name.startswith("/") else f"{env_root}/Robot/{link_name}"
            try:
                sim_utils.modify_collision_properties(
                    link_path,
                    sim_utils.CollisionPropertiesCfg(collision_enabled=bool(collision_enabled)),
                    stage=stage,
                )
                if (
                    strip_collision_apis
                    and (not bool(collision_enabled))
                    and Usd is not None
                    and UsdPhysics is not None
                    and PhysxSchema is not None
                ):
                    prim = stage.GetPrimAtPath(link_path)
                    if prim.IsValid():
                        for child in Usd.PrimRange(prim):
                            try:
                                if UsdPhysics.CollisionAPI(child):
                                    child.RemoveAPI(UsdPhysics.CollisionAPI)
                            except Exception:
                                pass
                            try:
                                if UsdPhysics.MeshCollisionAPI(child):
                                    child.RemoveAPI(UsdPhysics.MeshCollisionAPI)
                            except Exception:
                                pass
                            try:
                                if PhysxSchema.PhysxSDFMeshCollisionAPI(child):
                                    child.RemoveAPI(PhysxSchema.PhysxSDFMeshCollisionAPI)
                            except Exception:
                                pass
                            try:
                                if PhysxSchema.PhysxCollisionAPI(child):
                                    child.RemoveAPI(PhysxSchema.PhysxCollisionAPI)
                            except Exception:
                                pass
            except Exception:
                continue


def _resolve_env_ids(env, env_ids) -> list[int]:
    if env_ids is None:
        return list(range(int(env.num_envs)))
    if isinstance(env_ids, slice):
        if env_ids == slice(None):
            return list(range(int(env.num_envs)))
        start = 0 if env_ids.start is None else int(env_ids.start)
        stop = int(env.num_envs) if env_ids.stop is None else int(env_ids.stop)
        step = 1 if env_ids.step is None else int(env_ids.step)
        return list(range(start, stop, step))
    if torch.is_tensor(env_ids):
        env_ids = env_ids.detach().to("cpu").tolist()
    return [int(x) for x in env_ids]


def setup_spoon_tip_contact_collider(
    env,
    env_ids,
    *,
    radius_m: float = 0.005,
    prim_name: str = "ContactCollider",
    collision_enabled: bool = True,
) -> None:
    """Attach a small collision sphere under the robot's spoon_tip link (evaluation-only).

    This ensures that the spoon_tip rigid body has collision geometry, so the ContactSensor can report
    contacts against the bowl even if the visual spoon mesh collider is authored on another link.
    """
    if radius_m is None or float(radius_m) <= 0.0:
        return
    stage = sim_utils.get_current_stage()
    try:
        import isaacsim.core.utils.prims as prim_utils
    except Exception:
        return

    # Optionally align the collider center with the visual spoon mesh tip.
    tip_offset_tool = (0.0, 0.0, 0.0)
    if _env_flag("RM65_ALIGN_SPOON_TIP_TO_MESH", True):
        try:
            from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

            prefer_name = os.getenv("RM65_MESH_TIP_PREFER_NAME", "spoon").strip()
            if not prefer_name or prefer_name.lower() in ("none", "off"):
                prefer_name = None
            tip_end = os.getenv("RM65_MESH_TIP_END", "max").strip() or "max"
            max_norm = _env_float("RM65_MESH_TIP_MAX_NORM_M", 0.20)
            off = food_particles.compute_spoon_mesh_tip_offset(
                env=env,
                tool_body_name="spoon_tip",
                prefer_name=prefer_name,
                tip_end=tip_end,
                max_norm=max_norm,
            )
            if off is not None:
                tip_offset_tool = (float(off[0]), float(off[1]), float(off[2]))
        except Exception:
            tip_offset_tool = (0.0, 0.0, 0.0)

    env_ids_list = _resolve_env_ids(env, env_ids)
    # Collision-only helper; hide by default so only the spoon proxy is visible in the viewer.
    collider_visible = _env_flag("RM65_SPOON_TIP_COLLIDER_VISIBLE", False)
    for env_id in env_ids_list:
        try:
            env_root = str(env.scene.env_prim_paths[int(env_id)])
        except Exception:
            continue
        spoon_tip_path = f"{env_root}/Robot/spoon_tip"
        collider_path = f"{spoon_tip_path}/{prim_name}"
        try:
            if not prim_utils.is_prim_path_valid(collider_path):
                prim_utils.create_prim(
                    collider_path,
                    prim_type="Sphere",
                    attributes={"radius": float(radius_m)},
                    translation=tip_offset_tool,
                    orientation=(1.0, 0.0, 0.0, 0.0),
                )
            # Ensure translation is correct even if the prim already existed.
            # Prefer setting the existing xformOp directly (avoids XformCommonAPI incompat warnings).
            try:
                from pxr import Gf, UsdGeom

                prim = stage.GetPrimAtPath(collider_path)
                if prim and prim.IsValid():
                    t = Gf.Vec3d(float(tip_offset_tool[0]), float(tip_offset_tool[1]), float(tip_offset_tool[2]))
                    attr = prim.GetAttribute("xformOp:translate")
                    if attr and attr.IsValid():
                        attr.Set(t)
                    else:
                        UsdGeom.XformCommonAPI(prim).SetTranslate(t)
                    try:
                        img = UsdGeom.Imageable(prim)
                        if img:
                            if bool(collider_visible):
                                img.MakeVisible()
                            else:
                                img.MakeInvisible()
                    except Exception:
                        pass
            except Exception:
                pass
            sim_utils.define_collision_properties(
                collider_path,
                sim_utils.CollisionPropertiesCfg(collision_enabled=bool(collision_enabled)),
                stage=stage,
            )
        except Exception:
            continue


def setup_spoon_particle_proxy_colliders(
    env,
    env_ids,
    *,
    tool_body_prim: str = "{ENV_REGEX_NS}/Robot/spoon_tip",
    tool_body_name: str = "spoon_tip",
    prim_group_name: str = "ParticleProxy",
    mode: str = "tray",
    cavity_sdf_path: str = "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
    cavity_volume_usd_path: str = "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd",
    visual_scoop_usd_path: str = "source/isaaclab_assets/data/props/spoon_visual_scoop/scoop.usda",
    visual_scoop_min_meshes: int = 1,
    auto_align: bool = True,
    auto_ratio: float = 0.40,
    auto_pad: float = 0.003,
    auto_yz_ratio: float = 0.40,
    auto_prefer_name: str | None = "spoon",
    center_x: float = 0.025,
    center_y: float = 0.0,
    center_z: float = 0.0,
    bowl_len: float = 0.06,
    bowl_width: float = 0.035,
    bowl_height: float = 0.025,
    floor_thickness: float = 0.002,
    wall_thickness: float = 0.002,
    wall_height_scale: float = 1.0,
    front_lip_frac: float = 0.0,
    lid_frac: float = 0.0,
    lid_thickness: float = 0.0015,
    shrink_xy: float = 0.98,
    shrink_z: float = 0.98,
    visible: bool = False,
    contact_offset: float | None = None,
    rest_offset: float | None = None,
    physics_static_friction: float = 1.20,
    physics_dynamic_friction: float = 1.00,
    physics_restitution: float = 0.0,
    physics_friction_combine_mode: str = "max",
    physics_restitution_combine_mode: str = "min",
    debug: bool = False,
    collision_enabled: bool = True,
) -> None:
    """Attach a collision shell to the spoon for particle interaction (evaluation-only).

    Why:
      - PhysX particles can be sensitive to thin/concave mesh colliders on articulated links (tunneling/leaks).
      - A small set of primitive box colliders provides robust contact so particles can be carried during lift.

    ``tray`` mode is an open-top primitive tray:
      - floor plate
      - left/right walls
      - back wall (handle side)

    Optional retention aids:
      - partial front "lip" (near floor): reduces spill-out during lift
      - partial top "lid" (near rim): keeps particles from launching out during fast motions

    ``visual_scoop_sdf`` references the same closed wall meshes used by the
    visible scoop, then cooks each wall as a PhysX SDF on the kinematic proxy.
    This retains a real open cavity instead of relying on the legacy CAD convex
    hull, which fills that cavity.

    ``cavity_shell`` builds a watertight thin shell from the checked-in
    ``spoon_cavity_volume.usd`` surface. The top cap is removed and replaced by
    a solid annular rim, so the cavity remains open while the shell itself is a
    valid SDF volume. This is the robust moving-collider path for the scripted
    rigid-food verifier.
    """
    if not bool(collision_enabled):
        return
    mode_norm = str(mode or "").strip().lower()
    if not mode_norm or mode_norm in ("none", "off", "disable"):
        return

    stage = sim_utils.get_current_stage()

    # Optionally derive an approximate cavity region from the spoon mesh extents.
    # This avoids relying on a hand-tuned tool-frame box when the tool frame is rotated/offset.
    axis_map = (0, 1, 2)
    mesh_center_tool = (0.0, 0.0, 0.0)
    # Preserve explicit (manual) parameters in case auto alignment returns unreasonable extents.
    manual_params = (float(center_x), float(center_y), float(center_z), float(bowl_len), float(bowl_width), float(bowl_height))
    auto_used = False
    if bool(auto_align):
        try:
            from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles

            prefer = str(auto_prefer_name).strip() if auto_prefer_name is not None else ""
            if not prefer or prefer.lower() in ("none", "off"):
                prefer = None
            auto_result = food_particles._compute_spoon_box_auto(
                env=env,
                tool_body_name=str(tool_body_name).strip() or "spoon_tip",
                prefer_name=prefer,
                ratio=float(auto_ratio),
                pad=float(auto_pad),
                yz_ratio=float(auto_yz_ratio),
            )
            if auto_result is not None:
                auto_box, axis_map, mesh_center_tool = auto_result
                x_min, x_max, y_half, z_min, z_max = (float(x) for x in auto_box)
                center_x = 0.5 * (x_min + x_max)
                center_y = 0.0
                center_z = 0.5 * (z_min + z_max)
                bowl_len = max(x_max - x_min, 1.0e-6)
                bowl_width = max(2.0 * y_half, 1.0e-6)
                bowl_height = max(z_max - z_min, 1.0e-6)
                # Heuristic sanity checks: prevent pathological auto boxes that would create huge proxies and
                # interfere with insertion. If out of bounds, fall back to the caller-provided "manual" box.
                if (
                    bowl_len < 0.005
                    or bowl_width < 0.005
                    or bowl_height < 0.002
                    or bowl_len > 0.25
                    or bowl_width > 0.25
                    or bowl_height > 0.20
                ):
                    center_x, center_y, center_z, bowl_len, bowl_width, bowl_height = manual_params
                    axis_map = (0, 1, 2)
                    mesh_center_tool = (0.0, 0.0, 0.0)
                else:
                    auto_used = True
        except Exception:
            pass

    bowl_len = float(bowl_len)
    bowl_width = float(bowl_width)
    bowl_height = float(bowl_height)
    if bowl_len <= 0.0 or bowl_width <= 0.0 or bowl_height <= 0.0:
        return
    floor_thickness = max(float(floor_thickness), 1.0e-4)
    wall_thickness = max(float(wall_thickness), 1.0e-4)
    wall_height_scale = float(max(float(wall_height_scale), 1.0))
    front_lip_frac = float(max(min(float(front_lip_frac), 1.0), 0.0))
    lid_frac = float(max(min(float(lid_frac), 1.0), 0.0))
    lid_thickness = max(float(lid_thickness), 1.0e-4)
    shrink_xy = float(max(min(shrink_xy, 1.0), 0.5))
    shrink_z = float(max(min(shrink_z, 1.0), 0.5))

    try:
        import isaacsim.core.utils.prims as prim_utils
    except Exception:
        return
    try:
        from pxr import Gf, PhysxSchema, Usd, UsdGeom, UsdPhysics
    except Exception:  # pragma: no cover - only available inside Isaac Sim
        return

    def _set_visible(prim_path: str, is_visible: bool) -> None:
        prim = stage.GetPrimAtPath(prim_path)
        if not prim or not prim.IsValid():
            return
        try:
            img = UsdGeom.Imageable(prim)
            if not img:
                return
            if is_visible:
                img.MakeVisible()
                # Some spawn helpers hide prims by switching the `purpose` to `guide`/`proxy` instead of
                # (or in addition to) toggling visibility. Ensure the proxy is renderable when requested.
                try:
                    img.CreatePurposeAttr().Set(UsdGeom.Tokens.default_)
                except Exception:
                    pass
            else:
                img.MakeInvisible()
        except Exception:
            return

    def _create_cuboid(
        prim_path: str,
        *,
        size_xyz: tuple[float, float, float],
        translate_xyz: tuple[float, float, float],
    ) -> None:
        sx, sy, sz = (max(float(v), 1.0e-6) for v in size_xyz)
        size = min(sx, sy, sz)
        scale = (sx / size, sy / size, sz / size)
        if not prim_utils.is_prim_path_valid(prim_path):
            prim_utils.create_prim(
                prim_path,
                prim_type="Cube",
                translation=translate_xyz,
                orientation=(1.0, 0.0, 0.0, 0.0),
                scale=scale,
                attributes={"size": float(size)},
            )
        else:
            # Update pose/scale on existing prim.
            prim = stage.GetPrimAtPath(prim_path)
            if prim and prim.IsValid():
                try:
                    UsdGeom.XformCommonAPI(prim).SetTranslate(Gf.Vec3d(*[float(x) for x in translate_xyz]))
                    UsdGeom.XformCommonAPI(prim).SetScale(Gf.Vec3f(*[float(x) for x in scale]))
                except Exception:
                    pass
                try:
                    attr = prim.GetAttribute("size")
                    if attr and attr.IsValid():
                        attr.Set(float(size))
                except Exception:
                    pass
        _set_visible(prim_path, bool(visible))
        col_cfg = sim_utils.CollisionPropertiesCfg(collision_enabled=True)
        if contact_offset is not None:
            col_cfg.contact_offset = float(contact_offset)
        if rest_offset is not None:
            col_cfg.rest_offset = float(rest_offset)
        sim_utils.define_collision_properties(prim_path, col_cfg, stage=stage)

    env_ids_list = _resolve_env_ids(env, env_ids)

    # Visual-shell SDF mode: the collision meshes and the rendered scoop use
    # the same USD source and share SpoonParticleProxy/spoon_tip coordinates.
    # Each wall is a separate closed mesh, which avoids self-intersecting a
    # single union mesh while preserving the exact open cavity between them.
    if mode_norm in ("visual_scoop_sdf", "visual_sdf", "visual_shell_sdf", "scoop_shell_sdf"):
        asset_path = Path(str(visual_scoop_usd_path or "")).expanduser()
        if not asset_path.is_file():
            repo_root = Path(__file__).resolve().parents[9]
            asset_path = (repo_root / asset_path).resolve()
        if not asset_path.is_file():
            if bool(debug):
                print(f"[SpoonProxy:VisualSDF][WARN] asset not found: {visual_scoop_usd_path}", flush=True)
            return

        sdf_resolution = max(16, int(_env_int("RM65_SPOON_SDF_RESOLUTION", 256)))
        sdf_subgrid_resolution = max(0, int(_env_int("RM65_SPOON_SDF_SUBGRID", 6)))
        sdf_narrow_band_thickness = max(0.0, float(_env_float("RM65_SPOON_SDF_BAND", 0.01)))
        sdf_margin = max(0.0, float(_env_float("RM65_SPOON_SDF_MARGIN", 0.001)))
        sdf_cfg = sim_utils.SDFMeshPropertiesCfg(
            sdf_resolution=sdf_resolution,
            sdf_subgrid_resolution=sdf_subgrid_resolution,
            sdf_narrow_band_thickness=sdf_narrow_band_thickness,
            sdf_margin=sdf_margin,
        )
        min_meshes = max(1, int(visual_scoop_min_meshes))
        shell_registry = getattr(env, "_visual_scoop_sdf_shells", None)
        if not isinstance(shell_registry, dict):
            shell_registry = {}
            env._visual_scoop_sdf_shells = shell_registry

        for env_id in env_ids_list:
            try:
                env_root = str(env.scene.env_prim_paths[int(env_id)])
            except Exception:
                continue
            tool_path = tool_body_prim.replace("{ENV_REGEX_NS}", env_root)
            group_path = f"{tool_path}/{prim_group_name}"
            shell_path = f"{group_path}/VisualSdfShell"
            if not prim_utils.is_prim_path_valid(group_path):
                prim_utils.create_prim(group_path, prim_type="Xform")
            shell_prim = stage.GetPrimAtPath(shell_path)
            if not shell_prim or not shell_prim.IsValid():
                shell_prim = UsdGeom.Xform.Define(stage, shell_path).GetPrim()
            try:
                references = shell_prim.GetReferences()
                references.ClearReferences()
                references.AddReference(str(asset_path), "/Scoop")
            except Exception:
                continue

            _set_visible(group_path, bool(visible))
            mesh_paths: list[str] = []
            for prim in Usd.PrimRange(shell_prim):
                try:
                    if not prim.IsA(UsdGeom.Mesh):
                        continue
                    mesh_path = str(prim.GetPath())
                    _set_visible(mesh_path, bool(visible))
                    col_cfg = sim_utils.CollisionPropertiesCfg(collision_enabled=True)
                    if contact_offset is not None:
                        col_cfg.contact_offset = float(contact_offset)
                    if rest_offset is not None:
                        col_cfg.rest_offset = float(rest_offset)
                    sim_utils.define_collision_properties(mesh_path, col_cfg, stage=stage)
                    sim_utils.define_mesh_collision_properties(mesh_path, sdf_cfg, stage=stage)
                    mesh_paths.append(mesh_path)
                except Exception:
                    continue
            shell_registry[int(env_id)] = {
                "asset_path": str(asset_path),
                "shell_path": shell_path,
                "mesh_paths": mesh_paths,
                "mesh_count": len(mesh_paths),
                "required_mesh_count": min_meshes,
                "sdf_resolution": sdf_resolution,
            }
            if bool(debug):
                print(
                    "[SpoonProxy:VisualSDF] "
                    f"env={int(env_id)} root={tool_path} meshes={len(mesh_paths)} "
                    f"asset={asset_path.name} resolution={sdf_resolution}",
                    flush=True,
                )
            # Do not silently continue with an empty/partial shell.  A visual
            # SDF shell that did not compose all expected meshes would make a
            # later carry result indistinguishable from a physics failure.
            if len(mesh_paths) < min_meshes:
                raise RuntimeError(
                    "Visual scoop SDF shell is incomplete: "
                    f"env={int(env_id)} expected at least {min_meshes} meshes, found {len(mesh_paths)} "
                    f"under {shell_path}."
                )
        return

    # Mesh-copy mode: create a mesh collider (1:1 with the current tool mesh geometry).
    #
    # This is useful when particles tunnel through the articulated tool mesh or when you want an exact visual
    # match for debugging. Recommended to run with:
    #   RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE=kinematic
    # so the collider is a kinematic rigid body driven to follow the spoon pose.
    if mode_norm in (
        "mesh",
        "mesh_sdf",
        "mesh_copy",
        "tool_mesh",
        "spoon_mesh",
        "cavity_shell",
        "closed_cavity",
        "cavity_mesh",
        "cavity_volume_shell",
        "cavity_shell_sdf",
    ):
        # Keep a compact runtime record for visual-verification scripts.  This
        # records the actual copied geometry and its source rather than relying
        # on the requested environment variables alone.
        mesh_shell_registry = getattr(env, "_spoon_proxy_mesh_shells", None)
        if not isinstance(mesh_shell_registry, dict):
            mesh_shell_registry = {}
            env._spoon_proxy_mesh_shells = mesh_shell_registry

        # Source mesh prim (from the robot tool).
        src_mesh_tmpl = os.getenv(
            "RM65_SPOON_PARTICLE_PROXY_MESH_SOURCE_PRIM", "{ENV_REGEX_NS}/Robot/Link6/ee_tool/geometry/mesh"
        ).strip()
        if not src_mesh_tmpl:
            return

        # Collision approximation for the proxy mesh.
        mesh_mode = os.getenv("RM65_SPOON_PARTICLE_PROXY_MESH_COLLISION_MODE", "sdf").strip().lower() or "sdf"
        mesh_scale_mul = float(_env_float("RM65_SPOON_PARTICLE_PROXY_MESH_SCALE", 1.0))
        if not (mesh_scale_mul > 0.0):
            mesh_scale_mul = 1.0
        # In mesh-copy mode, the proxy overlays the source mesh 1:1. Default to hiding the source visual so the
        # viewer only shows the proxy (users can override via env var if they want a side-by-side comparison).
        hide_source_visual_default = mode_norm in ("mesh", "mesh_sdf", "mesh_copy", "tool_mesh", "spoon_mesh")
        hide_source_visual = _env_flag("RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL", hide_source_visual_default)
        # Method1 default:
        # - keep the articulated tool collisions enabled (to collide with the bowl),
        # - filter tool↔particles separately so particles only interact with the proxy.
        disable_source_collision_default = False
        disable_source_collision = _env_flag(
            "RM65_SPOON_PARTICLE_PROXY_DISABLE_SOURCE_COLLISION", disable_source_collision_default
        )

        # Tool->mesh alignment (same convention as cavity_sdf / food counting):
        #   p_mesh = R * (p_tool - offset)
        # thus: p_tool = R^{-1} * p_mesh + offset
        #
        # When `auto_align=True` (default), compute the tool->mesh transform directly from:
        #   - articulation state (tool + link-body world poses; robust under Fabric), and
        #   - USD-authored relative xform (link-body -> mesh prim).
        #
        # Fallback: use the same env vars as cavity_sdf mode.
        off_x_default = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_X_M", 0.00377901783)
        off_y_default = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_Y_M", 0.00092089409)
        off_z_default = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_Z_M", -0.000339361402)
        rot_w_default = _env_float("RM65_FOOD_CAVITY_SDF_ROT_W", 1.0)
        rot_x_default = _env_float("RM65_FOOD_CAVITY_SDF_ROT_X", 0.0)
        rot_y_default = _env_float("RM65_FOOD_CAVITY_SDF_ROT_Y", 0.0)
        rot_z_default = _env_float("RM65_FOOD_CAVITY_SDF_ROT_Z", 0.0)
        q_inv_default = (
            float(rot_w_default),
            -float(rot_x_default),
            -float(rot_y_default),
            -float(rot_z_default),
        )
        offset_tool_default = (float(off_x_default), float(off_y_default), float(off_z_default))

        # SDF / decomp tuning (re-use the same env vars as the main spoon collision).
        sdf_resolution = int(_env_int("RM65_SPOON_SDF_RESOLUTION", 128))
        sdf_subgrid_resolution = int(_env_int("RM65_SPOON_SDF_SUBGRID", 6))
        sdf_narrow_band_thickness = float(_env_float("RM65_SPOON_SDF_BAND", 0.006))
        sdf_margin = float(_env_float("RM65_SPOON_SDF_MARGIN", 0.0015))
        decomp_hull_vertex_limit = int(_env_int("RM65_SPOON_DECOMP_HULL_VERTEX_LIMIT", 64))
        decomp_max_convex_hulls = int(_env_int("RM65_SPOON_DECOMP_MAX_HULLS", 64))
        decomp_min_thickness = float(_env_float("RM65_SPOON_DECOMP_MIN_THICKNESS_M", 0.0015))
        decomp_voxel_resolution = int(_env_int("RM65_SPOON_DECOMP_VOXEL_RESOLUTION", 800_000))
        decomp_error_percentage = float(_env_float("RM65_SPOON_DECOMP_ERROR_PCT", 5.0))
        decomp_shrink_wrap = bool(_env_flag("RM65_SPOON_DECOMP_SHRINK_WRAP", True))

        def _ensure_clean_xform(path: str, *, translation, orientation, scale=None) -> None:
            if scale is None:
                scale = (1.0, 1.0, 1.0)
            if not prim_utils.is_prim_path_valid(path):
                prim_utils.create_prim(
                    path,
                    prim_type="Xform",
                    translation=translation,
                    orientation=orientation,
                    scale=(float(scale[0]), float(scale[1]), float(scale[2])),
                )
                return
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

        def _ensure_clean_xform_matrix(path: str, matrix) -> None:
            if not prim_utils.is_prim_path_valid(path):
                prim_utils.create_prim(path, prim_type="Xform")
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                return
            try:
                xf = UsdGeom.Xformable(prim)
                xf.ClearXformOpOrder()
                op = xf.AddTransformOp()
                op.Set(matrix)
            except Exception:
                return

        def _set_visible_chain(child_path: str, stop_path: str) -> None:
            """Set visibility/purpose on `child_path` and its ancestors up to `stop_path` (inclusive).

            This prevents hidden intermediate Xforms (e.g., ee_tool/geometry) from masking the proxy mesh in the GUI.
            """
            try:
                p = str(child_path).rstrip("/")
                stop = str(stop_path).rstrip("/")
                if not p or not stop:
                    return
                # Ensure the stop prim itself is toggled too.
                while p and p.startswith(stop):
                    _set_visible(p, bool(visible))
                    if p == stop:
                        break
                    if "/" not in p:
                        break
                    p = p.rsplit("/", 1)[0]
            except Exception:
                return

        def _copy_xform_ops(src_path: str, dst_path: str) -> bool:
            """Copy xform op stack from `src_path` to `dst_path` (create dst if needed).

            Note:
              This is used for mesh-proxy mirroring so the proxy can be visually 1:1 with the source tool mesh,
              including authored scale on `ee_tool`.
            """
            try:
                src_prim = stage.GetPrimAtPath(str(src_path))
                if not (src_prim and src_prim.IsValid()):
                    return False
                if not prim_utils.is_prim_path_valid(dst_path):
                    prim_utils.create_prim(dst_path, prim_type="Xform")
                dst_prim = stage.GetPrimAtPath(str(dst_path))
                if not (dst_prim and dst_prim.IsValid()):
                    return False
                src_xf = UsdGeom.Xformable(src_prim)
                dst_xf = UsdGeom.Xformable(dst_prim)
            except Exception:
                return False
            try:
                dst_xf.ClearXformOpOrder()
            except Exception:
                pass
            try:
                dst_xf.SetResetXformStack(src_xf.GetResetXformStack())
            except Exception:
                pass
            try:
                for op in src_xf.GetOrderedXformOps() or []:
                    # Preserve suffixes like `xformOp:translate:foo` if present.
                    suffix = ""
                    try:
                        op_name = op.GetOpName()
                        if isinstance(op_name, str) and op_name.startswith("xformOp:"):
                            parts = op_name.split(":")
                            if len(parts) > 2:
                                suffix = ":".join(parts[2:])
                    except Exception:
                        suffix = ""
                    try:
                        dst_op = dst_xf.AddXformOp(op.GetOpType(), op.GetPrecision(), suffix)
                    except Exception:
                        dst_op = None
                    if dst_op is None:
                        continue
                    val = None
                    try:
                        val = op.Get()
                    except Exception:
                        val = None
                    # Optional tweak: allow uniform scale multiplier for debugging.
                    if (
                        val is not None
                        and op.GetOpType() == UsdGeom.XformOp.TypeScale
                        and float(mesh_scale_mul) != 1.0
                    ):
                        try:
                            val = Gf.Vec3f(
                                float(val[0]) * float(mesh_scale_mul),
                                float(val[1]) * float(mesh_scale_mul),
                                float(val[2]) * float(mesh_scale_mul),
                            )
                        except Exception:
                            pass
                    # Robustness: ensure the value type matches the op precision (Float vs Double).
                    try:
                        op_type = op.GetOpType()
                        prec = op.GetPrecision()
                        if val is not None and op_type in (UsdGeom.XformOp.TypeTranslate, UsdGeom.XformOp.TypeScale):
                            if prec == UsdGeom.XformOp.PrecisionFloat:
                                val = Gf.Vec3f(float(val[0]), float(val[1]), float(val[2]))
                            else:
                                val = Gf.Vec3d(float(val[0]), float(val[1]), float(val[2]))
                        elif val is not None and op_type == UsdGeom.XformOp.TypeOrient:
                            real = float(val.GetReal())
                            imag = val.GetImaginary()
                            if prec == UsdGeom.XformOp.PrecisionFloat:
                                val = Gf.Quatf(real, Gf.Vec3f(float(imag[0]), float(imag[1]), float(imag[2])))
                            else:
                                val = Gf.Quatd(real, Gf.Vec3d(float(imag[0]), float(imag[1]), float(imag[2])))
                    except Exception:
                        pass
                    try:
                        dst_op.Set(val)
                    except Exception:
                        pass
            except Exception:
                return False
            return True

        def _copy_mesh(src_path: str, dst_path: str) -> bool:
            src_prim = stage.GetPrimAtPath(src_path)
            if not (src_prim and src_prim.IsValid() and src_prim.IsA(UsdGeom.Mesh)):
                return False
            src_mesh = UsdGeom.Mesh(src_prim)
            points = src_mesh.GetPointsAttr().Get()
            counts = src_mesh.GetFaceVertexCountsAttr().Get()
            indices = src_mesh.GetFaceVertexIndicesAttr().Get()
            if points is None or counts is None or indices is None:
                return False

            if not prim_utils.is_prim_path_valid(dst_path):
                prim_utils.create_prim(dst_path, prim_type="Mesh")
            dst_prim = stage.GetPrimAtPath(dst_path)
            if not (dst_prim and dst_prim.IsValid()):
                return False
            dst_mesh = UsdGeom.Mesh(dst_prim)
            dst_mesh.GetPointsAttr().Set(points)
            dst_mesh.GetFaceVertexCountsAttr().Set(counts)
            dst_mesh.GetFaceVertexIndicesAttr().Set(indices)
            try:
                dst_mesh.GetSubdivisionSchemeAttr().Set("none")
            except Exception:
                pass
            # Copy common visual/shading attributes so the proxy can fully replace the source mesh visually.
            # (Materials/primvars are preserved in the live stage, so binding to the same targets works.)
            try:
                orient = src_mesh.GetOrientationAttr().Get()
                if orient is not None:
                    dst_mesh.GetOrientationAttr().Set(orient)
            except Exception:
                pass
            try:
                dbl = src_mesh.GetDoubleSidedAttr().Get()
                if dbl is None:
                    dbl = True
                dst_mesh.CreateDoubleSidedAttr().Set(bool(dbl))
            except Exception:
                pass
            try:
                normals = src_mesh.GetNormalsAttr().Get()
                if normals is not None:
                    dst_mesh.GetNormalsAttr().Set(normals)
                    try:
                        dst_mesh.SetNormalsInterpolation(src_mesh.GetNormalsInterpolation())
                    except Exception:
                        pass
            except Exception:
                pass
            try:
                primvars_api = UsdGeom.PrimvarsAPI(src_prim)
                dst_primvars_api = UsdGeom.PrimvarsAPI(dst_prim)
                for pv in primvars_api.GetPrimvars() or []:
                    try:
                        name = pv.GetBaseName()
                        if not name:
                            continue
                        val = pv.Get()
                        if val is None:
                            continue
                        dst_pv = dst_primvars_api.CreatePrimvar(
                            name,
                            pv.GetTypeName(),
                            pv.GetInterpolation(),
                            elementSize=pv.GetElementSize(),
                        )
                        dst_pv.Set(val)
                        if pv.IsIndexed():
                            try:
                                dst_pv.SetIndices(pv.GetIndices())
                            except Exception:
                                pass
                    except Exception:
                        continue
            except Exception:
                pass
            try:
                from pxr import UsdShade

                # Direct material binding on the mesh.
                src_bind = UsdShade.MaterialBindingAPI(src_prim)
                dst_bind = UsdShade.MaterialBindingAPI.Apply(dst_prim)
                rel = src_bind.GetDirectBindingRel()
                if rel:
                    targets = rel.GetTargets() or []
                    if targets:
                        dst_bind.GetDirectBindingRel().SetTargets(targets)

                # Copy geom subsets (face-material splits) and their bindings, if any.
                try:
                    subsets = UsdGeom.Subset.GetAllGeomSubsets(src_mesh) or []
                except Exception:
                    subsets = []
                for ss in subsets:
                    try:
                        ss_prim = ss.GetPrim()
                        if not (ss_prim and ss_prim.IsValid()):
                            continue
                        ss_name = ss_prim.GetName()
                        if not ss_name:
                            continue
                        dst_ss = UsdGeom.Subset.Define(stage, f"{dst_path}/{ss_name}")
                        try:
                            et = ss.GetElementTypeAttr().Get()
                            if et is not None:
                                dst_ss.GetElementTypeAttr().Set(et)
                        except Exception:
                            pass
                        try:
                            fam = ss.GetFamilyNameAttr().Get()
                            if fam is not None:
                                dst_ss.GetFamilyNameAttr().Set(fam)
                        except Exception:
                            pass
                        try:
                            idx = ss.GetIndicesAttr().Get()
                            if idx is not None:
                                dst_ss.GetIndicesAttr().Set(idx)
                        except Exception:
                            pass
                        try:
                            ss_bind = UsdShade.MaterialBindingAPI(ss_prim)
                            rel = ss_bind.GetDirectBindingRel()
                            if rel:
                                targets = rel.GetTargets() or []
                                if targets:
                                    UsdShade.MaterialBindingAPI.Apply(dst_ss.GetPrim()).GetDirectBindingRel().SetTargets(targets)
                        except Exception:
                            pass
                    except Exception:
                        continue
            except Exception:
                pass
            try:
                extent = src_mesh.GetExtentAttr().Get()
                if extent is not None:
                    dst_mesh.GetExtentAttr().Set(extent)
            except Exception:
                pass
            return True

        def _create_cavity_shell_mesh(
            mesh_path: str,
            *,
            asset_path: Path,
            thickness_m: float,
            inner_offset_m: float,
        ) -> dict[str, object]:
            """Create a closed, open-top ladle wall from the cavity-volume surface.

            The source cavity volume is a watertight surface made from concentric
            elliptical rings. We duplicate that surface along its outward
            normals and connect the two surfaces at the mouth. The result is a
            thin solid wall with an actual opening, rather than a filled convex
            volume or an open triangle soup.
            """
            import numpy as np
            from pxr import Vt

            if not asset_path.is_file():
                raise FileNotFoundError(f"Cavity volume USD not found: {asset_path}")
            asset_stage = Usd.Stage.Open(str(asset_path))
            if asset_stage is None:
                raise RuntimeError(f"Failed to open cavity volume USD: {asset_path}")
            cavity_prim = asset_stage.GetPrimAtPath("/Spoon/geometry/cavity_volume")
            if not (cavity_prim and cavity_prim.IsValid() and cavity_prim.IsA(UsdGeom.Mesh)):
                raise RuntimeError(f"Missing /Spoon/geometry/cavity_volume in {asset_path}")
            cavity_mesh = UsdGeom.Mesh(cavity_prim)
            point_attr = cavity_mesh.GetPointsAttr().Get() or []
            face_counts = [int(value) for value in (cavity_mesh.GetFaceVertexCountsAttr().Get() or [])]
            face_indices = [int(value) for value in (cavity_mesh.GetFaceVertexIndicesAttr().Get() or [])]
            if len(point_attr) < 16 or not face_counts or not face_indices:
                raise RuntimeError("Cavity volume mesh is empty or has no faces")
            points = np.asarray([[float(p[0]), float(p[1]), float(p[2])] for p in point_attr], dtype=np.float64)

            triangles: list[tuple[int, int, int]] = []
            cursor = 0
            for count in face_counts:
                if count < 3:
                    cursor += count
                    continue
                face = face_indices[cursor : cursor + count]
                cursor += count
                first = int(face[0])
                for index in range(1, count - 1):
                    triangles.append((first, int(face[index]), int(face[index + 1])))
            if not triangles:
                raise RuntimeError("Cavity volume mesh triangulation produced no triangles")

            # The volume asset has one top-center vertex used only by the top
            # cap. Removing those cap triangles leaves the mouth boundary; the
            # rim quads below close the shell without adding a lid.
            z_max = float(points[:, 2].max())
            top_candidates = [
                int(i) for i, point in enumerate(points) if abs(float(point[2]) - z_max) <= 1.0e-7
            ]
            top_center = None
            top_ring = list(top_candidates)
            if len(top_candidates) >= 3:
                top_xy = points[top_candidates, :2].mean(axis=0)
                top_center_candidate = min(
                    top_candidates,
                    key=lambda i: float(np.sum((points[i, :2] - top_xy) ** 2)),
                )
                # A center point is much closer to the mouth centroid than a
                # rim vertex. Custom assets without such a point retain the
                # complete top loop.
                if float(np.linalg.norm(points[top_center_candidate, :2] - top_xy)) < 1.0e-5:
                    top_center = int(top_center_candidate)
                    top_ring = [i for i in top_candidates if i != top_center]
            if len(top_ring) < 3:
                raise RuntimeError(f"Cavity volume mouth ring is incomplete (vertices={len(top_ring)})")
            ring_center = points[top_ring, :2].mean(axis=0)
            top_ring.sort(
                key=lambda i: math.atan2(
                    float(points[i, 1] - ring_center[1]), float(points[i, 0] - ring_center[0])
                )
            )

            side_triangles = [tri for tri in triangles if top_center is None or top_center not in tri]
            if not side_triangles:
                raise RuntimeError("Cavity volume has no side surface after removing the top cap")

            # Estimate outward vertex normals from the convex cavity volume.
            # The per-face sign check handles assets with opposite winding.
            volume_center = points.mean(axis=0)
            normals = np.zeros_like(points)
            for a, b, c in side_triangles:
                normal = np.cross(points[b] - points[a], points[c] - points[a])
                length = float(np.linalg.norm(normal))
                if length <= 1.0e-12:
                    continue
                face_center = (points[a] + points[b] + points[c]) / 3.0
                if float(np.dot(normal, face_center - volume_center)) < 0.0:
                    normal = -normal
                normals[a] += normal
                normals[b] += normal
                normals[c] += normal
            normal_lengths = np.linalg.norm(normals, axis=1)
            fallback_normals = points - volume_center
            fallback_lengths = np.linalg.norm(fallback_normals, axis=1)
            for index in range(len(points)):
                if normal_lengths[index] <= 1.0e-12:
                    if fallback_lengths[index] <= 1.0e-12:
                        fallback_normals[index] = np.asarray((0.0, 0.0, -1.0), dtype=np.float64)
                        fallback_lengths[index] = 1.0
                    normals[index] = fallback_normals[index]
                    normal_lengths[index] = fallback_lengths[index]
            normals /= np.maximum(normal_lengths[:, None], 1.0e-12)

            thickness = max(float(thickness_m), 2.0e-4)
            inner_offset = max(float(inner_offset_m), 0.0)
            inner_points = points + normals * inner_offset
            outer_points = points + normals * (inner_offset + thickness)
            used_indices = sorted({vertex for tri in side_triangles for vertex in tri})
            index_map = {int(original): int(local) for local, original in enumerate(used_indices)}
            inner_count = len(used_indices)
            vertices = np.concatenate((inner_points[used_indices], outer_points[used_indices]), axis=0)

            faces: list[list[int]] = []
            # Inner surface faces are reversed: their outward normal points
            # toward the free cavity. Outer surface keeps the volume winding.
            for a, b, c in side_triangles:
                ia, ib, ic = index_map[a], index_map[b], index_map[c]
                oa, ob, oc = (ia + inner_count, ib + inner_count, ic + inner_count)
                faces.append([ia, ic, ib])
                faces.append([oa, ob, oc])
            # Close only the mouth loop (an annular rim), leaving the cavity
            # open. This turns the shell into a watertight manifold.
            for ring_index, a in enumerate(top_ring):
                b = top_ring[(ring_index + 1) % len(top_ring)]
                ia, ib = index_map[a], index_map[b]
                faces.append([ia, ib, ib + inner_count, ia + inner_count])

            # Validate the generated shell as an actual closed 2-manifold before
            # handing it to PhysX. A malformed edge would make later particle
            # loss indistinguishable from a physics/contact failure.
            edge_counts: dict[tuple[int, int], int] = {}
            for face in faces:
                for edge_index, first in enumerate(face):
                    second = face[(edge_index + 1) % len(face)]
                    edge = (min(int(first), int(second)), max(int(first), int(second)))
                    edge_counts[edge] = edge_counts.get(edge, 0) + 1
            boundary_edge_count = sum(count == 1 for count in edge_counts.values())
            nonmanifold_edge_count = sum(count > 2 for count in edge_counts.values())
            watertight_shell = boundary_edge_count == 0 and nonmanifold_edge_count == 0
            if not watertight_shell:
                raise RuntimeError(
                    "Cavity shell topology is not watertight: "
                    f"boundary_edges={boundary_edge_count} nonmanifold_edges={nonmanifold_edge_count}"
                )

            mesh_prim = UsdGeom.Mesh.Define(stage, mesh_path)
            mesh_prim.CreateSubdivisionSchemeAttr().Set(UsdGeom.Tokens.none)
            mesh_prim.CreateDoubleSidedAttr().Set(False)
            mesh_prim.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
            mesh_prim.CreatePointsAttr().Set(
                Vt.Vec3fArray([Gf.Vec3f(float(p[0]), float(p[1]), float(p[2])) for p in vertices])
            )
            mesh_prim.CreateFaceVertexCountsAttr().Set(
                Vt.IntArray([3 if len(face) == 3 else 4 for face in faces])
            )
            mesh_prim.CreateFaceVertexIndicesAttr().Set(Vt.IntArray([int(v) for face in faces for v in face]))
            bounds = np.stack((vertices.min(axis=0), vertices.max(axis=0)), axis=0)
            mesh_prim.CreateExtentAttr().Set(
                Vt.Vec3fArray(
                    [
                        Gf.Vec3f(float(bounds[0, 0]), float(bounds[0, 1]), float(bounds[0, 2])),
                        Gf.Vec3f(float(bounds[1, 0]), float(bounds[1, 1]), float(bounds[1, 2])),
                    ]
                )
            )
            return {
                "asset_path": str(asset_path),
                "source_point_count": int(len(points)),
                "source_face_count": int(len(triangles)),
                "shell_point_count": int(len(vertices)),
                "shell_face_count": int(len(faces)),
                "mouth_vertex_count": int(len(top_ring)),
                "top_cap_removed": bool(top_center is not None),
                "boundary_edge_count": int(boundary_edge_count),
                "nonmanifold_edge_count": int(nonmanifold_edge_count),
                "watertight_shell": bool(watertight_shell),
                "thickness_m": float(thickness),
                "inner_offset_m": float(inner_offset),
            }

        # Closed cavity-shell mode: use the real mounted ladle as the only
        # visible model, while the kinematic proxy carries an invisible shell
        # whose curved inner surface comes from the watertight cavity asset.
        cavity_shell_modes = {
            "cavity_shell",
            "closed_cavity",
            "cavity_mesh",
            "cavity_volume_shell",
            "cavity_shell_sdf",
        }
        if mode_norm in cavity_shell_modes:
            cavity_asset = Path(str(cavity_volume_usd_path or "")).expanduser()
            if not cavity_asset.is_file():
                cavity_asset = (Path(__file__).resolve().parents[9] / cavity_asset).resolve()
            if not cavity_asset.is_file():
                raise FileNotFoundError(f"Cavity shell asset not found: {cavity_volume_usd_path}")
            shell_thickness = max(
                _env_float("RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_THICKNESS_M", 0.0012),
                2.0e-4,
            )
            shell_inner_offset = max(
                _env_float("RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_INNER_OFFSET_M", 0.0005),
                0.0,
            )
            shell_sdf_resolution = max(
                32,
                int(
                    _env_int(
                        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_RESOLUTION",
                        _env_int("RM65_SPOON_SDF_RESOLUTION", 256),
                    )
                ),
            )
            shell_sdf_subgrid = max(
                0,
                int(
                    _env_int(
                        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_SUBGRID",
                        _env_int("RM65_SPOON_SDF_SUBGRID", 6),
                    )
                ),
            )
            shell_sdf_band = max(
                0.0,
                float(
                    _env_float(
                        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_BAND",
                        _env_float("RM65_SPOON_SDF_BAND", 0.006),
                    )
                ),
            )
            shell_sdf_margin = max(
                0.0,
                float(
                    _env_float(
                        "RM65_SPOON_PARTICLE_PROXY_CAVITY_SHELL_SDF_MARGIN",
                        _env_float("RM65_SPOON_SDF_MARGIN", 0.0015),
                    )
                ),
            )
            shell_registry = getattr(env, "_spoon_proxy_mesh_shells", None)
            if not isinstance(shell_registry, dict):
                shell_registry = {}
                env._spoon_proxy_mesh_shells = shell_registry
            cavity_tool_body_name = str(tool_body_name).strip() or "spoon_tip"
            cavity_source_body_name = ""
            if "/Robot/" in src_mesh_tmpl:
                cavity_source_body_name = src_mesh_tmpl.split("/Robot/", 1)[1].split("/", 1)[0].strip()

            for env_id in env_ids_list:
                env_root = str(env.scene.env_prim_paths[int(env_id)])
                tool_path = tool_body_prim.replace("{ENV_REGEX_NS}", env_root)
                group_path = f"{tool_path}/{prim_group_name}"
                if not prim_utils.is_prim_path_valid(group_path):
                    prim_utils.create_prim(group_path, prim_type="Xform")
                _ensure_clean_xform(
                    group_path,
                    translation=(0.0, 0.0, 0.0),
                    orientation=(1.0, 0.0, 0.0, 0.0),
                    scale=(1.0, 1.0, 1.0),
                )
                _set_visible(tool_path, bool(visible))
                _set_visible(group_path, bool(visible))

                src_mesh_path = src_mesh_tmpl.replace("{ENV_REGEX_NS}", env_root)
                src_mesh_prim = stage.GetPrimAtPath(src_mesh_path)
                if not (src_mesh_prim and src_mesh_prim.IsValid() and src_mesh_prim.IsA(UsdGeom.Mesh)):
                    raise RuntimeError(f"Mounted ladle mesh is missing: {src_mesh_path}")

                # The cavity asset is authored in the spoon.usd mesh frame.
                # Mirror the mounted visual hierarchy so the generated shell
                # follows the same fixed translation/scale as the real ladle.
                src_geom_prim = src_mesh_prim.GetParent()
                src_visual_prim = src_geom_prim.GetParent() if src_geom_prim and src_geom_prim.IsValid() else None
                frame_path = f"{group_path}/CavityShellFrame"
                geom_path = f"{frame_path}/geometry"
                mirrored_frame = False
                if src_visual_prim and src_visual_prim.IsValid():
                    mirrored_frame = _copy_xform_ops(str(src_visual_prim.GetPath()), frame_path)
                    if src_geom_prim and src_geom_prim.IsValid():
                        geom_path = f"{frame_path}/{src_geom_prim.GetName() or 'geometry'}"
                        _copy_xform_ops(str(src_geom_prim.GetPath()), geom_path)
                if not mirrored_frame:
                    _ensure_clean_xform(
                        frame_path,
                        translation=offset_tool_default,
                        orientation=q_inv_default,
                        scale=(1.0, 1.0, 1.0),
                    )
                    _ensure_clean_xform(
                        geom_path,
                        translation=(0.0, 0.0, 0.0),
                        orientation=(1.0, 0.0, 0.0, 0.0),
                        scale=(1.0, 1.0, 1.0),
                    )
                shell_mesh_path = f"{geom_path}/CavityShellMesh"
                shell_info = _create_cavity_shell_mesh(
                    shell_mesh_path,
                    asset_path=cavity_asset,
                    thickness_m=shell_thickness,
                    inner_offset_m=shell_inner_offset,
                )
                _set_visible_chain(shell_mesh_path, tool_path)
                _set_visible(shell_mesh_path, bool(visible))
                _set_visible_chain(src_mesh_path, f"{env_root}/Robot/spoon_tip")
                _set_visible(src_mesh_path, True)
                if bool(disable_source_collision):
                    sim_utils.define_collision_properties(
                        src_mesh_path,
                        sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                        stage=stage,
                    )

                col_cfg = sim_utils.CollisionPropertiesCfg(collision_enabled=True)
                if contact_offset is not None:
                    col_cfg.contact_offset = float(contact_offset)
                if rest_offset is not None:
                    col_cfg.rest_offset = float(rest_offset)
                sim_utils.define_collision_properties(shell_mesh_path, col_cfg, stage=stage)
                sdf_cfg = sim_utils.SDFMeshPropertiesCfg(
                    sdf_resolution=shell_sdf_resolution,
                    sdf_subgrid_resolution=shell_sdf_subgrid,
                    sdf_narrow_band_thickness=shell_sdf_band,
                    sdf_margin=shell_sdf_margin,
                )
                sim_utils.define_mesh_collision_properties(shell_mesh_path, sdf_cfg, stage=stage)
                shell_prim = stage.GetPrimAtPath(shell_mesh_path)
                mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(shell_prim)
                mesh_collision_api.GetApproximationAttr().Set("sdf")
                sdf_collision_api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(shell_prim)
                sdf_collision_api.GetSdfResolutionAttr().Set(int(shell_sdf_resolution))
                sdf_collision_api.GetSdfSubgridResolutionAttr().Set(int(shell_sdf_subgrid))
                sdf_collision_api.GetSdfNarrowBandThicknessAttr().Set(float(shell_sdf_band))
                sdf_collision_api.GetSdfMarginAttr().Set(float(shell_sdf_margin))

                material_path = f"{tool_path}/{prim_group_name}/CavityShellPhysicsMaterial"
                material_bound = False
                try:
                    friction_mode = str(physics_friction_combine_mode).strip().lower()
                    restitution_mode = str(physics_restitution_combine_mode).strip().lower()
                    if friction_mode not in ("average", "min", "multiply", "max"):
                        friction_mode = "max"
                    if restitution_mode not in ("average", "min", "multiply", "max"):
                        restitution_mode = "min"
                    material_cfg = sim_utils.RigidBodyMaterialCfg(
                        static_friction=max(0.0, float(physics_static_friction)),
                        dynamic_friction=max(0.0, float(physics_dynamic_friction)),
                        restitution=max(0.0, float(physics_restitution)),
                        friction_combine_mode=friction_mode,
                        restitution_combine_mode=restitution_mode,
                    )
                    material_cfg.func(material_path, material_cfg)
                    # Isaac Sim versions differ in the helper's return value
                    # even when the USD relationship is authored correctly.
                    # Use that relationship as the authoritative evidence.
                    sim_utils.bind_physics_material(shell_mesh_path, material_path, stage=stage)
                    from pxr import UsdShade

                    direct_targets = UsdShade.MaterialBindingAPI(shell_prim).GetDirectBindingRel("physics").GetTargets() or []
                    material_bound = bool(any(str(target) == material_path for target in direct_targets))
                except Exception:
                    material_path = ""

                shell_registry[int(env_id)] = {
                    "source_mesh_path": str(src_mesh_path),
                    "proxy_mesh_path": str(shell_mesh_path),
                    "proxy_root_path": str(tool_path),
                    "collision_mode": "sdf",
                    "shell_kind": "cavity_volume_sdf_shell",
                    "source_body_name": str(cavity_source_body_name or cavity_tool_body_name),
                    "tool_body_name": str(cavity_tool_body_name),
                    "mirror_xforms": bool(mirrored_frame),
                    "alignment_requested": True,
                    "alignment_translation_error_m": 0.0 if mirrored_frame else None,
                    "alignment_scale_error": 0.0 if mirrored_frame else None,
                    "alignment_pass": bool(mirrored_frame),
                    "topology_identical": False,
                    "source_collision_disabled": bool(disable_source_collision),
                    "physics_material_path": str(material_path),
                    "physics_material_bound": bool(material_bound),
                    "physics_static_friction": float(physics_static_friction),
                    "physics_dynamic_friction": float(physics_dynamic_friction),
                    "physics_restitution": float(physics_restitution),
                    "physics_friction_combine_mode": str(physics_friction_combine_mode),
                    "physics_restitution_combine_mode": str(physics_restitution_combine_mode),
                    "cavity_shell_asset": str(cavity_asset),
                    **shell_info,
                }
                if bool(debug):
                    print(
                        "[SpoonProxy:CavityShell] "
                        f"env={int(env_id)} asset={cavity_asset.name} mesh={shell_mesh_path} "
                        f"points={shell_info['shell_point_count']} faces={shell_info['shell_face_count']} "
                        f"thickness={shell_thickness:.4f} inner_offset={shell_inner_offset:.4f} "
                        f"boundary_edges={shell_info['boundary_edge_count']} "
                        f"nonmanifold_edges={shell_info['nonmanifold_edge_count']} "
                        f"mirrored={int(bool(mirrored_frame))}",
                        flush=True,
                    )
            return

        def _setup_proxy_robot_collision_filter(env_root: str, *, proxy_root: str) -> None:
            # Prevent the kinematic proxy from colliding with the articulated robot (it overlaps the spoon mesh 1:1).
            # This avoids self-collision impulses that can stall IK/path tracking.
            #
            # Note:
            # - The mesh proxy is intended to overlay the tool mesh 1:1, so proxy-vs-robot collisions are almost
            #   always undesirable.
            # - We default this to enabled for this evaluation task. Users can opt out via env var if needed.
            if not _env_flag("RM65_SPOON_PARTICLE_PROXY_FILTER_ROBOT_COLLISIONS", True):
                return
            try:
                from pxr import Usd, UsdPhysics
            except Exception:  # pragma: no cover - only available inside Isaac Sim
                return
            robot_root = f"{env_root}/Robot"
            try:
                if not prim_utils.is_prim_path_valid(robot_root):
                    return
            except Exception:
                return
            try:
                # Use filtered pairs (more robust than collision groups under some PhysX configurations).
                proxy_root_prim = stage.GetPrimAtPath(str(proxy_root))
                if not (proxy_root_prim and proxy_root_prim.IsValid()):
                    return
                robot_prim = stage.GetPrimAtPath(str(robot_root))
                if not (robot_prim and robot_prim.IsValid()):
                    return

                # Collect the robot collision prims (prefer actual collider prims over link/root Xforms).
                targets = []
                try:
                    for p in Usd.PrimRange(robot_prim):
                        try:
                            if p.HasAPI(UsdPhysics.CollisionAPI):
                                targets.append(p.GetPath())
                        except Exception:
                            continue
                except Exception:
                    targets = []

                # Fallback: at least filter common link/root prims.
                if not targets:
                    candidates = [robot_root, f"{robot_root}/Link6", f"{robot_root}/spoon_tip"]
                    for p in candidates:
                        prim = stage.GetPrimAtPath(str(p))
                        if prim and prim.IsValid():
                            targets.append(prim.GetPath())
                if not targets:
                    return

                # Apply the filtered-pairs relation on the proxy rigid body and all proxy collider prims.
                proxy_filter_prims = [proxy_root_prim]
                try:
                    for p in Usd.PrimRange(proxy_root_prim):
                        try:
                            if p.HasAPI(UsdPhysics.CollisionAPI):
                                proxy_filter_prims.append(p)
                        except Exception:
                            continue
                except Exception:
                    proxy_filter_prims = [proxy_root_prim]

                targets = list(dict.fromkeys(targets))
                for proxy_prim in proxy_filter_prims:
                    try:
                        api = UsdPhysics.FilteredPairsAPI.Apply(proxy_prim)
                        rel = api.CreateFilteredPairsRel()
                        existing = rel.GetTargets() or []
                        rel.SetTargets(list(dict.fromkeys([*existing, *targets])))
                    except Exception:
                        continue
            except Exception:
                return

        def _setup_proxy_bowl_collision_filter(env_root: str, *, proxy_root: str) -> None:
            """Optionally disable proxy↔bowl rigid collisions.

            Why:
              - The particle proxy is a kinematic rigid body. If it collides with the bowl, it will not be "blocked"
                (it is teleported to follow the target pose), and can generate very large contact forces that disturb
                the particle pile.
              - Prefer using the articulated spoon mesh (robot Link6 tool collision) to enforce bowl wall constraints,
                while letting the proxy focus on particle interactions.

            Toggle:
              - RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS (default: 1)
              - Override the bowl root via RM65_SPOON_PARTICLE_PROXY_BOWL_PRIM_PATH (defaults to {ENV_REGEX_NS}/Bowl).
            """
            if not _env_flag("RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS", True):
                return
            try:
                from pxr import Usd, UsdPhysics
            except Exception:  # pragma: no cover - only available inside Isaac Sim
                return
            bowl_root = os.getenv("RM65_SPOON_PARTICLE_PROXY_BOWL_PRIM_PATH", "{ENV_REGEX_NS}/Bowl").strip()
            if not bowl_root:
                bowl_root = "{ENV_REGEX_NS}/Bowl"
            bowl_root = bowl_root.replace("{ENV_REGEX_NS}", env_root)
            try:
                if not prim_utils.is_prim_path_valid(bowl_root):
                    return
            except Exception:
                return
            try:
                proxy_root_prim = stage.GetPrimAtPath(str(proxy_root))
                if not (proxy_root_prim and proxy_root_prim.IsValid()):
                    return
                bowl_prim = stage.GetPrimAtPath(str(bowl_root))
                if not (bowl_prim and bowl_prim.IsValid()):
                    return
            except Exception:
                return

            # Collect bowl collision prims.
            targets = []
            try:
                for p in Usd.PrimRange(bowl_prim):
                    try:
                        if p.HasAPI(UsdPhysics.CollisionAPI):
                            targets.append(p.GetPath())
                    except Exception:
                        continue
            except Exception:
                targets = []
            if not targets:
                return
            targets = list(dict.fromkeys(targets))

            # Apply filtered pairs.
            #
            # NOTE:
            # Empirically, in some PhysX configurations (notably with SDF meshes / GPU pipelines),
            # filtered-pairs targeting *collider prims* can be ignored. The most robust authoring
            # seems to be filtering at the rigid-body root level.
            bowl_root_path = bowl_prim.GetPath()
            proxy_filter_prims = [proxy_root_prim]
            try:
                for p in Usd.PrimRange(proxy_root_prim):
                    try:
                        if p.HasAPI(UsdPhysics.CollisionAPI):
                            proxy_filter_prims.append(p)
                    except Exception:
                        continue
            except Exception:
                proxy_filter_prims = [proxy_root_prim]
            proxy_root_path = proxy_root_prim.GetPath()
            # Root-level filtering (primary path).
            try:
                api = UsdPhysics.FilteredPairsAPI.Apply(proxy_root_prim)
                rel = api.CreateFilteredPairsRel()
                existing = rel.GetTargets() or []
                rel.SetTargets(list(dict.fromkeys([*existing, bowl_root_path])))
            except Exception:
                pass
            try:
                api = UsdPhysics.FilteredPairsAPI.Apply(bowl_prim)
                rel = api.CreateFilteredPairsRel()
                existing = rel.GetTargets() or []
                rel.SetTargets(list(dict.fromkeys([*existing, proxy_root_path])))
            except Exception:
                pass
            # Secondary: also apply on collider prims, but only target the other *root*.
            for proxy_prim in proxy_filter_prims:
                try:
                    if proxy_prim == proxy_root_prim:
                        continue
                    api = UsdPhysics.FilteredPairsAPI.Apply(proxy_prim)
                    rel = api.CreateFilteredPairsRel()
                    existing = rel.GetTargets() or []
                    rel.SetTargets(list(dict.fromkeys([*existing, bowl_root_path])))
                except Exception:
                    continue
            for bowl_path in targets:
                try:
                    bowl_p = stage.GetPrimAtPath(bowl_path)
                    if not (bowl_p and bowl_p.IsValid()):
                        continue
                    api = UsdPhysics.FilteredPairsAPI.Apply(bowl_p)
                    rel = api.CreateFilteredPairsRel()
                    existing = rel.GetTargets() or []
                    rel.SetTargets(list(dict.fromkeys([*existing, proxy_root_path])))
                except Exception:
                    continue
            # Optional secondary guardrail: collision-group filter.
            #
            # In some PhysX configurations, filtered-pairs can be ignored for kinematic contacts (or when collision
            # shapes are re-cooked). Collision groups provide an independent coarse filter, but can trigger warnings
            # if existing assets already use collision groups. Keep this opt-in.
            if _env_flag("RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS_USE_COLLISION_GROUP", False):
                try:
                    from pxr import Sdf, Usd

                    groups_root = f"{env_root}/CollisionGroups"
                    grp_proxy_path = f"{groups_root}/SpoonProxyNoBowl"
                    grp_bowl_path = f"{groups_root}/Bowl"

                    cg_proxy = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(grp_proxy_path))
                    cg_bowl = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(grp_bowl_path))

                    def _add_colliders(cg, prim_paths: list) -> None:
                        prim = cg.GetPrim()
                        if not prim or not prim.IsValid():
                            return
                        coll = Usd.CollectionAPI.Apply(prim, "colliders")
                        try:
                            coll.CreateExpansionRuleAttr().Set(Usd.Tokens.explicitOnly)
                        except Exception:
                            pass
                        rel = coll.CreateIncludesRel()
                        existing = rel.GetTargets() or []
                        rel.SetTargets(list(dict.fromkeys([*existing, *prim_paths])))

                    proxy_collider_paths = []
                    for p in proxy_filter_prims:
                        try:
                            if p.HasAPI(UsdPhysics.CollisionAPI):
                                proxy_collider_paths.append(p.GetPath())
                        except Exception:
                            continue
                    if proxy_collider_paths:
                        _add_colliders(cg_proxy, proxy_collider_paths)
                    if targets:
                        _add_colliders(cg_bowl, targets)
                    for a, b in ((cg_proxy, cg_bowl), (cg_bowl, cg_proxy)):
                        try:
                            rel = a.CreateFilteredGroupsRel()
                            existing = rel.GetTargets() or []
                            rel.SetTargets(list(dict.fromkeys([*existing, b.GetPath()])))
                        except Exception:
                            continue
                except Exception:
                    pass

        def _try_compute_tool_to_mesh_alignment(
            env_id: int, env_root: str, *, tool_body_name: str, src_mesh_path: str
        ) -> tuple[tuple[float, float, float], tuple[float, float, float, float], tuple[float, float, float]] | None:
            # Returns (offset_tool_xyz, q_mesh_in_tool_wxyz, scale_xyz) for a child Xform that maps:
            #   p_tool = quat_apply(q_mesh_in_tool, scale_xyz * p_mesh) + offset_tool
            try:
                from isaaclab.utils import math as math_utils
                from pxr import Usd, UsdGeom
            except Exception:
                return None
            try:
                robot = env.scene["robot"]
            except Exception:
                return None
            try:
                tool_id = robot.find_bodies(str(tool_body_name).strip() or "spoon_tip")[0][0]
                tool_pos_w = robot.data.body_pos_w[int(env_id), tool_id]
                tool_quat_w = robot.data.body_quat_w[int(env_id), tool_id]
            except Exception:
                return None

            # Infer link-body name from mesh prim path:
            #   {ENV_ROOT}/Robot/<BodyName>/.../Mesh
            robot_path = f"{env_root}/Robot"
            try:
                rel = str(src_mesh_path).split(robot_path + "/", 1)[1]
                body_name = rel.split("/", 1)[0]
            except Exception:
                return None
            if not body_name:
                return None
            try:
                body_id = robot.find_bodies(body_name)[0][0]
                body_pos_w = robot.data.body_pos_w[int(env_id), body_id]
                body_quat_w = robot.data.body_quat_w[int(env_id), body_id]
            except Exception:
                return None

            body_prim = stage.GetPrimAtPath(f"{robot_path}/{body_name}")
            ref_prim = stage.GetPrimAtPath(str(src_mesh_path))
            if not (body_prim and body_prim.IsValid() and ref_prim and ref_prim.IsValid()):
                return None

            # USD-authored relative transform from body -> ref mesh (static; independent of joint state).
            xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
            try:
                t_body_usd = xform_cache.GetLocalToWorldTransform(body_prim)
                t_ref_usd = xform_cache.GetLocalToWorldTransform(ref_prim)
            except Exception:
                return None
            ref_to_body = t_ref_usd * t_body_usd.GetInverse()
            # Extract per-axis scale (assumes no shear). We compute the magnitude of transformed basis vectors.
            try:
                o = ref_to_body.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
                ex = ref_to_body.Transform(Gf.Vec3d(1.0, 0.0, 0.0))
                ey = ref_to_body.Transform(Gf.Vec3d(0.0, 1.0, 0.0))
                ez = ref_to_body.Transform(Gf.Vec3d(0.0, 0.0, 1.0))
                sx = float((ex - o).GetLength())
                sy = float((ey - o).GetLength())
                sz = float((ez - o).GetLength())
                # Guard against zeros/NaNs.
                if not (sx > 0.0 and sy > 0.0 and sz > 0.0):
                    sx, sy, sz = (1.0, 1.0, 1.0)
            except Exception:
                sx, sy, sz = (1.0, 1.0, 1.0)
            try:
                r_rb = ref_to_body.ExtractRotationMatrix().GetOrthonormalized()
                r_rb_t = torch.tensor(
                    [
                        [float(r_rb[0][0]), float(r_rb[0][1]), float(r_rb[0][2])],
                        [float(r_rb[1][0]), float(r_rb[1][1]), float(r_rb[1][2])],
                        [float(r_rb[2][0]), float(r_rb[2][1]), float(r_rb[2][2])],
                    ],
                    device=tool_pos_w.device,
                    dtype=tool_pos_w.dtype,
                )
                quat_ref_to_body = math_utils.quat_from_matrix(r_rb_t.view(1, 3, 3)).squeeze(0)
                quat_body_to_ref = math_utils.quat_conjugate(quat_ref_to_body)
                t_body_to_ref = torch.tensor(
                    [float(v) for v in ref_to_body.ExtractTranslation()],
                    device=tool_pos_w.device,
                    dtype=tool_pos_w.dtype,
                )
            except Exception:
                return None

            # Ref pose in world from body pose + static body->ref transform.
            ref_quat_w = math_utils.quat_mul(body_quat_w.view(1, 4), quat_body_to_ref.view(1, 4)).squeeze(0)
            ref_pos_w = body_pos_w + math_utils.quat_apply(body_quat_w.view(1, 4), t_body_to_ref.view(1, 3)).squeeze(0)

            # Express ref origin/orientation in tool frame.
            offset_tool = math_utils.quat_apply_inverse(
                tool_quat_w.view(1, 4), (ref_pos_w - tool_pos_w).view(1, 3)
            ).squeeze(0)
            q_mesh_in_tool = math_utils.quat_mul(
                math_utils.quat_conjugate(tool_quat_w.view(1, 4)), ref_quat_w.view(1, 4)
            ).squeeze(0)
            return (
                (float(offset_tool[0].item()), float(offset_tool[1].item()), float(offset_tool[2].item())),
                (float(q_mesh_in_tool[0].item()), float(q_mesh_in_tool[1].item()), float(q_mesh_in_tool[2].item()), float(q_mesh_in_tool[3].item())),
                (float(sx), float(sy), float(sz)),
            )

        for env_id in env_ids_list:
            try:
                env_root = str(env.scene.env_prim_paths[int(env_id)])
            except Exception:
                continue
            tool_path = tool_body_prim.replace("{ENV_REGEX_NS}", env_root)
            group_path = f"{tool_path}/{prim_group_name}"
            if not prim_utils.is_prim_path_valid(group_path):
                prim_utils.create_prim(group_path, prim_type="Xform")
            # Keep the group xform clean and apply optional manual offsets. This avoids stale transforms when
            # re-running within the same app, and provides an escape hatch for fine alignment.
            group_tx = float(_env_float("RM65_SPOON_PARTICLE_PROXY_GROUP_T_X_M", 0.0))
            group_ty = float(_env_float("RM65_SPOON_PARTICLE_PROXY_GROUP_T_Y_M", 0.0))
            group_tz = float(_env_float("RM65_SPOON_PARTICLE_PROXY_GROUP_T_Z_M", 0.0))
            group_roll = float(_env_float("RM65_SPOON_PARTICLE_PROXY_GROUP_R_ROLL_DEG", 0.0))
            group_pitch = float(_env_float("RM65_SPOON_PARTICLE_PROXY_GROUP_R_PITCH_DEG", 0.0))
            group_yaw = float(_env_float("RM65_SPOON_PARTICLE_PROXY_GROUP_R_YAW_DEG", 0.0))
            group_scale = float(_env_float("RM65_SPOON_PARTICLE_PROXY_GROUP_SCALE", 1.0))
            if not (group_scale > 0.0):
                group_scale = 1.0
            r = math.radians(group_roll)
            p = math.radians(group_pitch)
            y = math.radians(group_yaw)
            cy = math.cos(y * 0.5)
            sy = math.sin(y * 0.5)
            cr = math.cos(r * 0.5)
            sr = math.sin(r * 0.5)
            cp = math.cos(p * 0.5)
            sp = math.sin(p * 0.5)
            q_group = (
                float(cy * cr * cp + sy * sr * sp),
                float(cy * sr * cp - sy * cr * sp),
                float(cy * cr * sp + sy * sr * cp),
                float(sy * cr * cp - cy * sr * sp),
            )
            _ensure_clean_xform(
                group_path,
                translation=(group_tx, group_ty, group_tz),
                orientation=q_group,
                scale=(group_scale, group_scale, group_scale),
            )
            # Ensure the proxy root is visible; otherwise any explicit invisibility on the kinematic rigid-body prim
            # (from its spawn config) would hide the entire proxy subtree even if the mesh itself is set visible.
            _set_visible(tool_path, bool(visible))
            _set_visible(group_path, bool(visible))

            src_mesh_path = src_mesh_tmpl.replace("{ENV_REGEX_NS}", env_root)

            # Prefer mirroring the source `ee_tool` xform stack when the proxy root follows the same link body.
            #
            # This provides an exact visual match (pose + scale) without relying on tool-frame alignment math.
            tool_body_name_str = str(tool_body_name).strip()
            mesh_body_name = ""
            try:
                robot_path = f"{env_root}/Robot"
                rel = str(src_mesh_path).split(robot_path + "/", 1)[1]
                mesh_body_name = rel.split("/", 1)[0]
            except Exception:
                mesh_body_name = ""
            mirror_xforms = _env_flag("RM65_SPOON_PARTICLE_PROXY_MESH_MIRROR_XFORMS", True)
            mirror_used = False
            dst_mesh_path = ""
            offset_tool = None
            q_inv = None
            scale_xyz = None
            alignment_translation_error_m = None
            alignment_scale_error = None
            alignment_pass = False
            if bool(mirror_xforms) and mesh_body_name and tool_body_name_str and mesh_body_name == tool_body_name_str:
                try:
                    src_mesh_prim = stage.GetPrimAtPath(str(src_mesh_path))
                    src_geom_prim = src_mesh_prim.GetParent() if src_mesh_prim and src_mesh_prim.IsValid() else None
                    src_tool_prim = src_geom_prim.GetParent() if src_geom_prim and src_geom_prim.IsValid() else None
                except Exception:
                    src_geom_prim = None
                    src_tool_prim = None
                if src_tool_prim is not None and src_tool_prim.IsValid():
                    dst_tool_path = f"{group_path}/{src_tool_prim.GetName() or 'ee_tool'}"
                    if _copy_xform_ops(str(src_tool_prim.GetPath()), dst_tool_path):
                        dst_geom_path = (
                            f"{dst_tool_path}/{src_geom_prim.GetName()}"
                            if src_geom_prim and src_geom_prim.IsValid()
                            else f"{dst_tool_path}/geometry"
                        )
                        if src_geom_prim is not None and src_geom_prim.IsValid():
                            _copy_xform_ops(str(src_geom_prim.GetPath()), dst_geom_path)
                        else:
                            _ensure_clean_xform(
                                dst_geom_path,
                                translation=(0.0, 0.0, 0.0),
                                orientation=(1.0, 0.0, 0.0, 0.0),
                                scale=(1.0, 1.0, 1.0),
                            )
                        mesh_leaf = str(src_mesh_path).rstrip("/").split("/")[-1] or "mesh"
                        dst_mesh_path = f"{dst_geom_path}/{mesh_leaf}"
                        mirror_used = _copy_mesh(src_mesh_path, dst_mesh_path)
                        if bool(mirror_used):
                            # Preserve any local xform ops authored directly on the source mesh prim.
                            _copy_xform_ops(str(src_mesh_path), dst_mesh_path)

            # Fallback: place the copied mesh in the tool's "mesh frame" (tool->mesh alignment).
            if not bool(mirror_used):
                mesh_frame_path = f"{group_path}/MeshFrame"
                offset_tool = offset_tool_default
                q_inv = q_inv_default
                scale_xyz = (1.0, 1.0, 1.0)
                if bool(auto_align):
                    auto_tf = _try_compute_tool_to_mesh_alignment(
                        int(env_id), env_root, tool_body_name=str(tool_body_name), src_mesh_path=src_mesh_path
                    )
                    if auto_tf is not None:
                        offset_tool, q_inv, scale_xyz = auto_tf
                scale_xyz = (
                    float(scale_xyz[0]) * float(mesh_scale_mul),
                    float(scale_xyz[1]) * float(mesh_scale_mul),
                    float(scale_xyz[2]) * float(mesh_scale_mul),
                )
                _ensure_clean_xform(mesh_frame_path, translation=offset_tool, orientation=q_inv, scale=scale_xyz)
                dst_mesh_path = f"{mesh_frame_path}/MeshProxy"
                if not _copy_mesh(src_mesh_path, dst_mesh_path):
                    continue

            align_to_source = _env_flag("RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_TO_SOURCE", True)
            # Optional: auto-align the proxy group transform so the proxy mesh matches the source mesh relative to the
            # chosen follow body (e.g., Link6). This is a robust guardrail when users have stale group offsets/scale
            # in their shell env, or when the follow body is changed (spoon_tip vs Link6).
            if bool(align_to_source) and bool(dst_mesh_path):
                try:
                    from pxr import Usd, UsdGeom

                    proxy_prim = stage.GetPrimAtPath(str(tool_path))
                    group_prim = stage.GetPrimAtPath(str(group_path))
                    dst_prim = stage.GetPrimAtPath(str(dst_mesh_path))
                    src_prim = stage.GetPrimAtPath(str(src_mesh_path))
                    body_prim = stage.GetPrimAtPath(f"{env_root}/Robot/{tool_body_name_str}")
                    if (
                        proxy_prim
                        and proxy_prim.IsValid()
                        and group_prim
                        and group_prim.IsValid()
                        and dst_prim
                        and dst_prim.IsValid()
                        and src_prim
                        and src_prim.IsValid()
                        and body_prim
                        and body_prim.IsValid()
                    ):
                        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
                        t_proxy_w = cache.GetLocalToWorldTransform(proxy_prim)
                        t_group_w = cache.GetLocalToWorldTransform(group_prim)
                        t_dst_w = cache.GetLocalToWorldTransform(dst_prim)
                        t_src_w = cache.GetLocalToWorldTransform(src_prim)
                        t_body_w = cache.GetLocalToWorldTransform(body_prim)
                        # Relative transforms (row-vector convention): mesh->body = mesh_w * inv(body_w)
                        src_rel = t_src_w * t_body_w.GetInverse()
                        dst_rel = t_dst_w * t_proxy_w.GetInverse()
                        group_rel = t_group_w * t_proxy_w.GetInverse()
                        # Solve group_new such that the proxy mesh relative transform matches the source:
                        #   dst_rel_new = (dst_rel * inv(group_rel)) * group_new == src_rel
                        # => group_new = group_rel * inv(dst_rel) * src_rel
                        group_new = group_rel * dst_rel.GetInverse() * src_rel

                        # Write group_new back as a single matrix op. This avoids TRS decomposition pitfalls under
                        # USD's row-vector convention (and guarantees exact matching of the computed transform).
                        _ensure_clean_xform_matrix(group_path, group_new)

                        # For debug prints, extract approximate TRS.
                        t = group_new.ExtractTranslation()
                        o = group_new.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
                        ex = group_new.Transform(Gf.Vec3d(1.0, 0.0, 0.0))
                        ey = group_new.Transform(Gf.Vec3d(0.0, 1.0, 0.0))
                        ez = group_new.Transform(Gf.Vec3d(0.0, 0.0, 1.0))
                        sx = float((ex - o).GetLength())
                        sy = float((ey - o).GetLength())
                        sz = float((ez - o).GetLength())
                        if not (sx > 0.0 and sy > 0.0 and sz > 0.0):
                            sx, sy, sz = (1.0, 1.0, 1.0)
                        if bool(debug):
                            try:
                                import sys

                                print(
                                    "[SpoonProxy:MeshAlign] "
                                    f"env={int(env_id)} body={tool_body_name_str} "
                                    f"group_t=({float(t[0]):+.4f},{float(t[1]):+.4f},{float(t[2]):+.4f}) "
                                    f"group_s=({sx:.4f},{sy:.4f},{sz:.4f})",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            except Exception:
                                pass

                        # Auto align verification: always report an error metric when mesh-align is enabled so users
                        # can quickly spot scale/translation drift between source and proxy meshes.
                        if _env_flag("RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_CHECK", True):
                            try:
                                import sys

                                cache2 = UsdGeom.XformCache(Usd.TimeCode.Default())
                                t_proxy_w2 = cache2.GetLocalToWorldTransform(proxy_prim)
                                t_dst_w2 = cache2.GetLocalToWorldTransform(dst_prim)
                                t_src_w2 = cache2.GetLocalToWorldTransform(src_prim)
                                t_body_w2 = cache2.GetLocalToWorldTransform(body_prim)
                                dst_rel2 = t_dst_w2 * t_proxy_w2.GetInverse()
                                src_rel2 = t_src_w2 * t_body_w2.GetInverse()
                                err = dst_rel2 * src_rel2.GetInverse()
                                te = err.ExtractTranslation()
                                o2 = err.Transform(Gf.Vec3d(0.0, 0.0, 0.0))
                                ex2 = err.Transform(Gf.Vec3d(1.0, 0.0, 0.0))
                                ey2 = err.Transform(Gf.Vec3d(0.0, 1.0, 0.0))
                                ez2 = err.Transform(Gf.Vec3d(0.0, 0.0, 1.0))
                                sx2 = float((ex2 - o2).GetLength())
                                sy2 = float((ey2 - o2).GetLength())
                                sz2 = float((ez2 - o2).GetLength())
                                t_norm = float(te.GetLength())
                                s_err = float(max(abs(sx2 - 1.0), abs(sy2 - 1.0), abs(sz2 - 1.0)))
                                align_pass = (t_norm < 1e-3) and (s_err < 1e-3)
                                alignment_translation_error_m = t_norm
                                alignment_scale_error = s_err
                                alignment_pass = bool(align_pass)
                                print(
                                    "[SpoonProxy:MeshAlignErr] "
                                    f"env={int(env_id)} "
                                    f"t=({float(te[0]):+.6f},{float(te[1]):+.6f},{float(te[2]):+.6f}) "
                                    f"s=({sx2:.6f},{sy2:.6f},{sz2:.6f})",
                                    file=sys.stderr,
                                    flush=True,
                                )
                                print(
                                    "[SpoonProxy:MeshAlignCheck] "
                                    f"env={int(env_id)} "
                                    f"PASS={int(bool(align_pass))} "
                                    f"|t|={t_norm:.6e}m "
                                    f"|s-1|={s_err:.6e}",
                                    file=sys.stderr,
                                    flush=True,
                                )
                            except Exception:
                                pass
                except Exception:
                    pass

            # Ensure the entire chain to the proxy root is visible (intermediate Xforms can otherwise hide the mesh).
            if bool(dst_mesh_path):
                _set_visible_chain(dst_mesh_path, tool_path)
            _set_visible(dst_mesh_path, bool(visible))
            if bool(hide_source_visual):
                _set_visible(src_mesh_path, False)
            if bool(disable_source_collision):
                try:
                    sim_utils.define_collision_properties(
                        src_mesh_path,
                        sim_utils.CollisionPropertiesCfg(collision_enabled=False),
                        stage=stage,
                    )
                except Exception:
                    pass

            # Apply collision settings on the copied mesh.
            col_cfg = sim_utils.CollisionPropertiesCfg(collision_enabled=True)
            if contact_offset is not None:
                col_cfg.contact_offset = float(contact_offset)
            if rest_offset is not None:
                col_cfg.rest_offset = float(rest_offset)
            sim_utils.define_collision_properties(dst_mesh_path, col_cfg, stage=stage)

            mesh_cfg = None
            uses_sdf_mesh = False
            if mesh_mode in ("sdf", "sdfmesh", "sdf_mesh"):
                uses_sdf_mesh = True
                mesh_cfg = sim_utils.SDFMeshPropertiesCfg(
                    sdf_resolution=int(sdf_resolution),
                    sdf_subgrid_resolution=int(sdf_subgrid_resolution),
                    sdf_narrow_band_thickness=float(sdf_narrow_band_thickness),
                    sdf_margin=float(sdf_margin),
                )
            elif mesh_mode in ("tri", "triangle", "trimesh", "trianglemesh", "triangle_mesh"):
                mesh_cfg = sim_utils.TriangleMeshPropertiesCfg()
            elif mesh_mode in ("decomp", "decomposition", "convexdecomposition", "convex_decomposition"):
                mesh_cfg = sim_utils.ConvexDecompositionPropertiesCfg(
                    hull_vertex_limit=int(decomp_hull_vertex_limit),
                    max_convex_hulls=int(decomp_max_convex_hulls),
                    min_thickness=float(decomp_min_thickness),
                    voxel_resolution=int(decomp_voxel_resolution),
                    error_percentage=float(decomp_error_percentage),
                    shrink_wrap=bool(decomp_shrink_wrap),
                )
            elif mesh_mode in ("convex", "convexhull", "convex_hull"):
                mesh_cfg = sim_utils.ConvexHullPropertiesCfg()
            else:
                uses_sdf_mesh = True
                mesh_cfg = sim_utils.SDFMeshPropertiesCfg(
                    sdf_resolution=int(sdf_resolution),
                    sdf_subgrid_resolution=int(sdf_subgrid_resolution),
                    sdf_narrow_band_thickness=float(sdf_narrow_band_thickness),
                    sdf_margin=float(sdf_margin),
                )
            sim_utils.define_mesh_collision_properties(dst_mesh_path, mesh_cfg, stage=stage)
            if uses_sdf_mesh:
                # ``define_mesh_collision_properties`` applies the PhysX SDF
                # API when SDF tuning fields are supplied, but it does not also
                # author the USD mesh-collision approximation. PhysX does not
                # cook a usable SDF shape from the tuning API alone. The three
                # schemas below are the required complete authoring contract.
                proxy_mesh_prim = stage.GetPrimAtPath(dst_mesh_path)
                if not (proxy_mesh_prim and proxy_mesh_prim.IsValid()):
                    raise RuntimeError(f"Copied mounted-ladle mesh disappeared before SDF authoring: {dst_mesh_path}")
                mesh_collision_api = UsdPhysics.MeshCollisionAPI.Apply(proxy_mesh_prim)
                mesh_collision_api.GetApproximationAttr().Set("sdf")
                sdf_collision_api = PhysxSchema.PhysxSDFMeshCollisionAPI.Apply(proxy_mesh_prim)
                sdf_collision_api.GetSdfResolutionAttr().Set(int(sdf_resolution))
                sdf_collision_api.GetSdfSubgridResolutionAttr().Set(int(sdf_subgrid_resolution))
                sdf_collision_api.GetSdfNarrowBandThicknessAttr().Set(float(sdf_narrow_band_thickness))
                sdf_collision_api.GetSdfMarginAttr().Set(float(sdf_margin))

            # The copied mesh is the only collider permitted to carry rigid
            # food in the visual verifier. Bind its own material explicitly:
            # relying on the scene default can average its friction with the
            # food material and make a physically valid, sloped ladle spill
            # during an otherwise smooth lift.
            material_path = f"{tool_path}/{prim_group_name}/SpoonProxyPhysicsMaterial"
            material_bound = False
            try:
                friction_mode = str(physics_friction_combine_mode).strip().lower()
                restitution_mode = str(physics_restitution_combine_mode).strip().lower()
                if friction_mode not in ("average", "min", "multiply", "max"):
                    friction_mode = "max"
                if restitution_mode not in ("average", "min", "multiply", "max"):
                    restitution_mode = "min"
                material_cfg = sim_utils.RigidBodyMaterialCfg(
                    static_friction=max(0.0, float(physics_static_friction)),
                    dynamic_friction=max(0.0, float(physics_dynamic_friction)),
                    restitution=max(0.0, float(physics_restitution)),
                    friction_combine_mode=friction_mode,
                    restitution_combine_mode=restitution_mode,
                )
                material_cfg.func(material_path, material_cfg)
                # Verify the authored USD relationship below; the helper's
                # boolean return is not consistent across Isaac Sim versions.
                sim_utils.bind_physics_material(dst_mesh_path, material_path, stage=stage)
                # A successful helper call means the relation was authored,
                # not necessarily that it targets this exact material. Verify
                # the direct binding under its PhysX-specific purpose.
                from pxr import UsdShade

                direct_targets = UsdShade.MaterialBindingAPI(dst_prim).GetDirectBindingRel("physics").GetTargets() or []
                material_bound = bool(any(str(target) == material_path for target in direct_targets))
            except Exception:
                # The registry below makes a failed binding visible to the
                # scripted verifier instead of silently accepting default
                # material behavior.
                material_path = ""
                material_bound = False

            # Persist evidence that the collider is a copy of the robot-mounted
            # ladle mesh.  These values are intentionally gathered from the USD
            # stage after copying, so a missing or partial copy fails verification.
            source_point_count = 0
            proxy_point_count = 0
            source_face_count = 0
            proxy_face_count = 0
            topology_identical = False
            try:
                source_prim = stage.GetPrimAtPath(src_mesh_path)
                proxy_prim = stage.GetPrimAtPath(dst_mesh_path)
                if (
                    source_prim
                    and source_prim.IsValid()
                    and source_prim.IsA(UsdGeom.Mesh)
                    and proxy_prim
                    and proxy_prim.IsValid()
                    and proxy_prim.IsA(UsdGeom.Mesh)
                ):
                    source_mesh = UsdGeom.Mesh(source_prim)
                    proxy_mesh = UsdGeom.Mesh(proxy_prim)
                    source_points = source_mesh.GetPointsAttr().Get() or []
                    proxy_points = proxy_mesh.GetPointsAttr().Get() or []
                    source_counts = source_mesh.GetFaceVertexCountsAttr().Get() or []
                    proxy_counts = proxy_mesh.GetFaceVertexCountsAttr().Get() or []
                    source_indices = source_mesh.GetFaceVertexIndicesAttr().Get() or []
                    proxy_indices = proxy_mesh.GetFaceVertexIndicesAttr().Get() or []
                    source_point_count = len(source_points)
                    proxy_point_count = len(proxy_points)
                    source_face_count = len(source_counts)
                    proxy_face_count = len(proxy_counts)
                    topology_identical = bool(
                        len(source_points) == len(proxy_points)
                        and all(
                            tuple(float(value) for value in source_point)
                            == tuple(float(value) for value in proxy_point)
                            for source_point, proxy_point in zip(source_points, proxy_points, strict=True)
                        )
                        and list(source_counts) == list(proxy_counts)
                        and list(source_indices) == list(proxy_indices)
                    )
            except Exception:
                pass
            mesh_shell_registry[int(env_id)] = {
                "source_mesh_path": str(src_mesh_path),
                "proxy_mesh_path": str(dst_mesh_path),
                "proxy_root_path": str(tool_path),
                "collision_mode": str(mesh_mode),
                "source_body_name": str(mesh_body_name),
                "tool_body_name": str(tool_body_name_str),
                "mirror_xforms": bool(mirror_used),
                "alignment_requested": bool(align_to_source),
                "alignment_translation_error_m": alignment_translation_error_m,
                "alignment_scale_error": alignment_scale_error,
                "alignment_pass": bool(alignment_pass),
                "source_point_count": int(source_point_count),
                "proxy_point_count": int(proxy_point_count),
                "source_face_count": int(source_face_count),
                "proxy_face_count": int(proxy_face_count),
                "topology_identical": bool(topology_identical),
                "physics_material_path": str(material_path),
                "physics_material_bound": bool(material_bound),
                "physics_static_friction": float(physics_static_friction),
                "physics_dynamic_friction": float(physics_dynamic_friction),
                "physics_restitution": float(physics_restitution),
                "physics_friction_combine_mode": str(physics_friction_combine_mode),
                "physics_restitution_combine_mode": str(physics_restitution_combine_mode),
            }

            # Avoid proxy-vs-robot self collisions (especially important for mesh-copy mode).
            _setup_proxy_robot_collision_filter(env_root, proxy_root=tool_path)
            # Optional: avoid proxy↔bowl collision impulses (let robot tool mesh enforce bowl wall constraints).
            _setup_proxy_bowl_collision_filter(env_root, proxy_root=tool_path)

            if bool(debug):
                try:
                    import sys

                    print(
                        "[SpoonProxy:Mesh] "
                        f"env={int(env_id)} "
                        f"src={src_mesh_path} "
                        f"dst={dst_mesh_path} "
                        f"mode={mesh_mode} "
                        f"auto_align={bool(auto_align)} "
                        f"mirror_xforms={bool(mirror_used)} "
                        f"tool_body={tool_body_name_str} "
                        f"mesh_body={mesh_body_name} "
                        f"mesh_scale_mul={float(mesh_scale_mul):.3f}"
                        + (
                            ""
                            if bool(mirror_used) or offset_tool is None or q_inv is None or scale_xyz is None
                            else " "
                            + f"mesh_frame_t=({offset_tool[0]:+.4f},{offset_tool[1]:+.4f},{offset_tool[2]:+.4f}) "
                            + f"mesh_frame_q=({q_inv[0]:+.4f},{q_inv[1]:+.4f},{q_inv[2]:+.4f},{q_inv[3]:+.4f}) "
                            + f"mesh_frame_s=({scale_xyz[0]:.4f},{scale_xyz[1]:.4f},{scale_xyz[2]:.4f})"
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception:
                    pass
        return

    # Cavity-SDF aligned mode: build the proxy in the SDF frame and attach an Xform that maps SDF->tool.
    if mode_norm in ("cavity_sdf", "cavity", "sdf_cavity", "cavity_sdf_floor", "cavity_sdf_floor_only"):
        # Resolve SDF path relative to repo if needed.
        sdf_path = str(cavity_sdf_path).strip() if cavity_sdf_path is not None else ""
        if not sdf_path:
            return
        import numpy as _np
        from pathlib import Path as _Path

        repo_root = _Path(__file__).resolve().parents[9]
        sdf_file = _Path(sdf_path).expanduser()
        if not sdf_file.is_file():
            sdf_file = (repo_root / sdf_file).resolve()
        if not sdf_file.is_file():
            return
        try:
            data = _np.load(str(sdf_file))
            bounds = data["bounds"] if "bounds" in data else None
            origin = data["origin"] if "origin" in data else None
            voxel = data["voxel_size"] if "voxel_size" in data else None
            grid = data["sdf"] if "sdf" in data else None
        except Exception:
            return

        # Determine cavity AABB in SDF frame.
        # Prefer explicit 'bounds' (fast). If missing, derive from origin/voxel/grid.
        if bounds is not None and getattr(bounds, "shape", None) == (3, 2):
            mn = [float(bounds[0, 0]), float(bounds[1, 0]), float(bounds[2, 0])]
            mx = [float(bounds[0, 1]), float(bounds[1, 1]), float(bounds[2, 1])]
        elif origin is not None and voxel is not None and grid is not None and hasattr(grid, "shape"):
            nx, ny, nz = (int(grid.shape[0]), int(grid.shape[1]), int(grid.shape[2]))
            mn = [float(origin[0]), float(origin[1]), float(origin[2])]
            mx = [float(origin[0]) + (nx - 1) * float(voxel[0]), float(origin[1]) + (ny - 1) * float(voxel[1]), float(origin[2]) + (nz - 1) * float(voxel[2])]
        else:
            return

        # Shrink interior to avoid interference with spoon/bowl geometry.
        # Note: shrink_xy applies to x/y (length/width); shrink_z applies to cavity depth.
        cx = 0.5 * (mn[0] + mx[0])
        cy = 0.5 * (mn[1] + mx[1])
        cz = 0.5 * (mn[2] + mx[2])
        hx = 0.5 * (mx[0] - mn[0]) * float(shrink_xy)
        hy = 0.5 * (mx[1] - mn[1]) * float(shrink_xy)
        hz = 0.5 * (mx[2] - mn[2]) * float(shrink_z)
        mn_s = [cx - hx, cy - hy, cz - hz]
        mx_s = [cx + hx, cy + hy, cz + hz]

        # Tool->SDF alignment (same convention as food counting):
        #   p_sdf = R * (p_tool - offset)
        # thus: p_tool = R^{-1} * p_sdf + offset
        # NOTE: Current shipped RM65 spoon tool has (nearly) identical orientation between `spoon_tip` and the
        # cavity SDF frame (authored in `/Robot/Link6/ee_tool/geometry/mesh`), so the default rotation is identity.
        # Keep env-var overrides for custom tools / re-baked assets.
        off_x = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_X_M", 0.00377901783)
        off_y = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_Y_M", 0.00092089409)
        off_z = _env_float("RM65_FOOD_CAVITY_SDF_OFFSET_Z_M", -0.000339361402)
        rot_w = _env_float("RM65_FOOD_CAVITY_SDF_ROT_W", 1.0)
        rot_x = _env_float("RM65_FOOD_CAVITY_SDF_ROT_X", 0.0)
        rot_y = _env_float("RM65_FOOD_CAVITY_SDF_ROT_Y", 0.0)
        rot_z = _env_float("RM65_FOOD_CAVITY_SDF_ROT_Z", 0.0)
        # Inverse rotation (unit quaternion conjugate).
        q_inv = (float(rot_w), -float(rot_x), -float(rot_y), -float(rot_z))
        offset_tool = (float(off_x), float(off_y), float(off_z))

        inner_len_m = max(mx_s[0] - mn_s[0], 1.0e-6)
        inner_width_m = max(mx_s[1] - mn_s[1], 1.0e-6)
        inner_height_m = max(mx_s[2] - mn_s[2], 1.0e-6)
        floor_thickness_m = max(float(floor_thickness), 1.0e-4)
        wall_thickness_m = max(float(wall_thickness), 1.0e-4)
        x_min_m = float(mn_s[0])
        y_half_m = 0.5 * inner_width_m
        z_min_m = float(mn_s[2])
        z_max_m = float(mx_s[2])

        for env_id in env_ids_list:
            try:
                env_root = str(env.scene.env_prim_paths[int(env_id)])
            except Exception:
                continue
            tool_path = tool_body_prim.replace("{ENV_REGEX_NS}", env_root)
            group_path = f"{tool_path}/{prim_group_name}"
            if not prim_utils.is_prim_path_valid(group_path):
                prim_utils.create_prim(group_path, prim_type="Xform")
            _set_visible(group_path, bool(visible))
            # Create a dedicated child Xform with a *clean* op stack (translate+orient) so the SDF->tool
            # alignment is unambiguous. Avoid mutating `group_path`'s op stack, since other tools may add
            # arbitrary xformOps (leading to "incompatible xformable" warnings).
            sdf_frame_path = f"{group_path}/SdfFrame"
            if not prim_utils.is_prim_path_valid(sdf_frame_path):
                prim_utils.create_prim(
                    sdf_frame_path,
                    prim_type="Xform",
                    translation=offset_tool,
                    orientation=q_inv,
                )
            else:
                prim = stage.GetPrimAtPath(sdf_frame_path)
                if prim and prim.IsValid():
                    try:
                        from pxr import Gf

                        prim.GetAttribute("xformOp:translate").Set(
                            Gf.Vec3d(float(offset_tool[0]), float(offset_tool[1]), float(offset_tool[2]))
                        )
                        prim.GetAttribute("xformOp:orient").Set(
                            Gf.Quatf(
                                float(q_inv[0]),
                                Gf.Vec3f(float(q_inv[1]), float(q_inv[2]), float(q_inv[3])),
                            )
                        )
                    except Exception:
                        pass

            # Build in SDF frame (child local coords).
            floor_center = (float(cx), float(cy), float(z_min_m - 0.5 * floor_thickness_m))
            floor_size = (inner_len_m, inner_width_m, floor_thickness_m)
            _create_cuboid(f"{sdf_frame_path}/Floor", size_xyz=floor_size, translate_xyz=floor_center)

            if bool(debug):
                try:
                    import sys

                    print(
                        "[SpoonProxy:SDF] "
                        f"env={int(env_id)} tool={tool_path} "
                        f"sdf_frame_t=({offset_tool[0]:+.4f},{offset_tool[1]:+.4f},{offset_tool[2]:+.4f}) "
                        f"sdf_frame_q=({q_inv[0]:+.4f},{q_inv[1]:+.4f},{q_inv[2]:+.4f},{q_inv[3]:+.4f}) "
                        f"bounds_sdf=({mn[0]:+.4f},{mn[1]:+.4f},{mn[2]:+.4f})..({mx[0]:+.4f},{mx[1]:+.4f},{mx[2]:+.4f}) "
                        f"inner_lwh=({inner_len_m:.4f},{inner_width_m:.4f},{inner_height_m:.4f})",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception:
                    pass

            if mode_norm in ("cavity_sdf_floor", "cavity_sdf_floor_only"):
                continue

            base_bottom = z_min_m - 0.5 * floor_thickness_m
            base_h = (z_max_m - z_min_m) + floor_thickness_m
            wall_h = base_h * float(wall_height_scale)
            wall_zc = base_bottom + 0.5 * wall_h
            # Side walls (y +/-).
            wall_left_center = (float(cx), float(cy) + y_half_m + 0.5 * wall_thickness_m, float(wall_zc))
            wall_right_center = (float(cx), float(cy) - y_half_m - 0.5 * wall_thickness_m, float(wall_zc))
            wall_lr_size = (inner_len_m, wall_thickness_m, wall_h)
            _create_cuboid(f"{sdf_frame_path}/WallLeft", size_xyz=wall_lr_size, translate_xyz=wall_left_center)
            _create_cuboid(f"{sdf_frame_path}/WallRight", size_xyz=wall_lr_size, translate_xyz=wall_right_center)
            # Back wall (handle side, x_min).
            wall_back_center = (x_min_m - 0.5 * wall_thickness_m, float(cy), float(wall_zc))
            wall_back_size = (wall_thickness_m, inner_width_m + 2.0 * wall_thickness_m, wall_h)
            _create_cuboid(f"{sdf_frame_path}/WallBack", size_xyz=wall_back_size, translate_xyz=wall_back_center)

            # Optional: partial front "lip" to reduce spill during lift while keeping insertion open.
            if front_lip_frac > 0.0:
                lip_h = max(wall_h * front_lip_frac, floor_thickness_m)
                base_z = base_bottom
                lip_zc = base_z + 0.5 * lip_h
                wall_front_center = (float(mx_s[0]) + 0.5 * wall_thickness_m, float(cy), float(lip_zc))
                wall_front_size = (wall_thickness_m, inner_width_m + 2.0 * wall_thickness_m, lip_h)
                _create_cuboid(
                    f"{sdf_frame_path}/WallFront",
                    size_xyz=wall_front_size,
                    translate_xyz=wall_front_center,
                )

            # Optional: partial top "lid" to help retain particles during fast lift / wrist motion.
            # Lid is anchored from the back (handle side) forward by `lid_frac` of cavity length.
            if lid_frac > 0.0:
                lid_len = max(inner_len_m * float(lid_frac), wall_thickness_m)
                lid_center = (x_min_m + 0.5 * lid_len, float(cy), float(z_max_m + 0.5 * lid_thickness))
                lid_size = (lid_len, inner_width_m + 2.0 * wall_thickness_m, float(lid_thickness))
                _create_cuboid(f"{sdf_frame_path}/Lid", size_xyz=lid_size, translate_xyz=lid_center)
        return

    # axis_map maps tool axes -> mapped axes order in the particle-counting implementation:
    #   mapped = tool[axis_map]
    # Inverse permutation lets us map mapped-vectors back to tool frame.
    inv = [0, 1, 2]
    try:
        for i, a in enumerate(axis_map):
            inv[int(a)] = int(i)
    except Exception:
        inv = [0, 1, 2]

    def _mapped_center_to_tool(mx: float, my: float, mz: float) -> tuple[float, float, float]:
        tool_rel = [0.0, 0.0, 0.0]
        mapped = [float(mx), float(my), float(mz)]
        for tool_axis in range(3):
            tool_rel[tool_axis] = mapped[inv[tool_axis]] + float(mesh_center_tool[tool_axis])
        return (tool_rel[0], tool_rel[1], tool_rel[2])

    def _mapped_size_to_tool(sx: float, sy: float, sz: float) -> tuple[float, float, float]:
        tool_size = [0.0, 0.0, 0.0]
        mapped_size = [float(sx), float(sy), float(sz)]
        try:
            for i, a in enumerate(axis_map):
                tool_size[int(a)] = mapped_size[i]
        except Exception:
            tool_size = mapped_size
        return (tool_size[0], tool_size[1], tool_size[2])

    for env_id in env_ids_list:
        try:
            env_root = str(env.scene.env_prim_paths[int(env_id)])
        except Exception:
            continue
        tool_path = tool_body_prim.replace("{ENV_REGEX_NS}", env_root)
        group_path = f"{tool_path}/{prim_group_name}"
        if not prim_utils.is_prim_path_valid(group_path):
            prim_utils.create_prim(group_path, prim_type="Xform")
            _set_visible(group_path, bool(visible))

        # Build the proxy in the mapped box frame, then map it back into tool frame.
        inner_len_m = bowl_len * shrink_xy
        inner_width_m = bowl_width * shrink_xy
        inner_height_m = bowl_height * shrink_z

        x_min_m = float(center_x) - 0.5 * inner_len_m
        y_half_m = 0.5 * inner_width_m
        z_min_m = float(center_z) - 0.5 * inner_height_m
        z_max_m = float(center_z) + 0.5 * inner_height_m

        # Floor plate (under cavity).
        floor_center_tool = _mapped_center_to_tool(float(center_x), float(center_y), float(z_min_m - 0.5 * floor_thickness))
        floor_size_tool = _mapped_size_to_tool(inner_len_m, inner_width_m, floor_thickness)
        _create_cuboid(f"{group_path}/Floor", size_xyz=floor_size_tool, translate_xyz=floor_center_tool)

        if bool(debug):
            try:
                import sys

                print(
                    "[SpoonProxy] "
                    f"env={int(env_id)} "
                    f"tool={tool_path} "
                    f"mode={mode_norm} "
                    f"auto_used={auto_used} "
                    f"axis_map={tuple(int(x) for x in axis_map)} "
                    f"mesh_center_tool=({mesh_center_tool[0]:+.4f},{mesh_center_tool[1]:+.4f},{mesh_center_tool[2]:+.4f}) "
                    f"bowl_lwh=({bowl_len:.4f},{bowl_width:.4f},{bowl_height:.4f}) "
                    f"shrink_xy={shrink_xy:.3f} shrink_z={shrink_z:.3f} "
                    f"floor_center_tool=({floor_center_tool[0]:+.4f},{floor_center_tool[1]:+.4f},{floor_center_tool[2]:+.4f}) "
                    f"floor_size_tool=({floor_size_tool[0]:.4f},{floor_size_tool[1]:.4f},{floor_size_tool[2]:.4f})",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception:
                pass

        if mode_norm in ("floor", "floor_only"):
            continue

        base_bottom_m = float(z_min_m) - 0.5 * float(floor_thickness)
        base_h_m = inner_height_m + floor_thickness
        wall_h_m = base_h_m * float(wall_height_scale)
        wall_zc_m = base_bottom_m + 0.5 * wall_h_m
        wall_z_center_tool = _mapped_center_to_tool(float(center_x), float(center_y), float(wall_zc_m))

        # Side walls (y +/-).
        wall_y_pos_tool = _mapped_center_to_tool(
            float(center_x), float(center_y) + y_half_m + 0.5 * wall_thickness, float(wall_zc_m)
        )
        wall_y_neg_tool = _mapped_center_to_tool(
            float(center_x), float(center_y) - y_half_m - 0.5 * wall_thickness, float(wall_zc_m)
        )
        wall_size_lr_tool = _mapped_size_to_tool(inner_len_m, wall_thickness, wall_h_m)
        _create_cuboid(f"{group_path}/WallLeft", size_xyz=wall_size_lr_tool, translate_xyz=wall_y_pos_tool)
        _create_cuboid(f"{group_path}/WallRight", size_xyz=wall_size_lr_tool, translate_xyz=wall_y_neg_tool)

        # Back wall (handle side, x_min).
        wall_back_center_tool = _mapped_center_to_tool(x_min_m - 0.5 * wall_thickness, float(center_y), float(wall_zc_m))
        wall_back_size_tool = _mapped_size_to_tool(wall_thickness, inner_width_m + 2.0 * wall_thickness, wall_h_m)
        _create_cuboid(f"{group_path}/WallBack", size_xyz=wall_back_size_tool, translate_xyz=wall_back_center_tool)

        # Optional: partial front "lip" to reduce spill during lift while keeping insertion open.
        if front_lip_frac > 0.0:
            lip_h_m = max(wall_h_m * front_lip_frac, floor_thickness)
            x_max_m = float(center_x) + 0.5 * inner_len_m
            base_z_m = base_bottom_m
            lip_zc_m = base_z_m + 0.5 * lip_h_m
            wall_front_center_tool = _mapped_center_to_tool(
                x_max_m + 0.5 * wall_thickness,
                float(center_y),
                float(lip_zc_m),
            )
            wall_front_size_tool = _mapped_size_to_tool(wall_thickness, inner_width_m + 2.0 * wall_thickness, lip_h_m)
            _create_cuboid(
                f"{group_path}/WallFront",
                size_xyz=wall_front_size_tool,
                translate_xyz=wall_front_center_tool,
            )

        # Optional: partial top "lid" to help retain particles during lift.
        if lid_frac > 0.0:
            lid_len_m = max(inner_len_m * float(lid_frac), float(wall_thickness))
            lid_center_tool = _mapped_center_to_tool(
                float(x_min_m) + 0.5 * float(lid_len_m),
                float(center_y),
                float(z_max_m) + 0.5 * float(lid_thickness),
            )
            lid_size_tool = _mapped_size_to_tool(
                float(lid_len_m),
                float(inner_width_m + 2.0 * wall_thickness),
                float(lid_thickness),
            )
            _create_cuboid(f"{group_path}/Lid", size_xyz=lid_size_tool, translate_xyz=lid_center_tool)


def setup_spoon_particle_proxy_filter_bowl_collisions(
    env,
    env_ids,
    *,
    proxy_root_prim: str = "{ENV_REGEX_NS}/SpoonParticleProxy",
    bowl_root_prim: str = "{ENV_REGEX_NS}/Bowl",
    debug: bool = False,
) -> None:
    """Re-apply proxy↔bowl collision filtering after bowl colliders are authored.

    The proxy mesh collider is created in `prestartup` so PhysX parses it. The bowl collision representation can be
    modified/added later in `startup` (e.g., by `bowl_mesh_collision`). If we only author filtered-pairs in
    `prestartup`, we may miss the actual bowl collider prims, resulting in proxy↔bowl collisions staying enabled.
    """
    if not _env_flag("RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS", True):
        return
    stage = sim_utils.get_current_stage()
    try:
        from pxr import Sdf, Usd, UsdPhysics
    except Exception:  # pragma: no cover - only available inside Isaac Sim
        return

    env_ids_list = _resolve_env_ids(env, env_ids)
    printed = getattr(env, "_spoon_proxy_bowl_filter_printed_envs", None)
    if printed is None:
        printed = set()
        try:
            setattr(env, "_spoon_proxy_bowl_filter_printed_envs", printed)
        except Exception:
            pass

    for env_id in env_ids_list:
        try:
            env_root = str(env.scene.env_prim_paths[int(env_id)])
        except Exception:
            continue
        proxy_root = str(proxy_root_prim).replace("{ENV_REGEX_NS}", env_root)
        bowl_root = str(bowl_root_prim).replace("{ENV_REGEX_NS}", env_root)

        try:
            proxy_root_usd = stage.GetPrimAtPath(str(proxy_root))
            bowl_usd = stage.GetPrimAtPath(str(bowl_root))
        except Exception:
            continue
        if not (proxy_root_usd and proxy_root_usd.IsValid() and bowl_usd and bowl_usd.IsValid()):
            continue

        bowl_targets = []
        try:
            for p in Usd.PrimRange(bowl_usd):
                try:
                    if p.HasAPI(UsdPhysics.CollisionAPI):
                        bowl_targets.append(p.GetPath())
                except Exception:
                    continue
        except Exception:
            bowl_targets = []
        bowl_targets = list(dict.fromkeys(bowl_targets))
        bowl_filter_targets = list(bowl_targets)
        try:
            bowl_filter_targets.append(bowl_usd.GetPath())
        except Exception:
            pass
        bowl_filter_targets = list(dict.fromkeys(bowl_filter_targets))

        proxy_filter_prims = [proxy_root_usd]
        proxy_collider_targets = []
        try:
            for p in Usd.PrimRange(proxy_root_usd):
                try:
                    if p.HasAPI(UsdPhysics.CollisionAPI):
                        proxy_filter_prims.append(p)
                        proxy_collider_targets.append(p.GetPath())
                except Exception:
                    continue
        except Exception:
            proxy_filter_prims = [proxy_root_usd]
            proxy_collider_targets = []
        proxy_collider_targets = list(dict.fromkeys(proxy_collider_targets))
        proxy_filter_targets = list(proxy_collider_targets)
        try:
            proxy_filter_targets.append(proxy_root_usd.GetPath())
        except Exception:
            pass
        proxy_filter_targets = list(dict.fromkeys(proxy_filter_targets))

        ok = bool(bowl_targets) and bool(proxy_collider_targets)
        method = "FilteredPairs"

        if ok:
            # Root-level filtering (primary path).
            try:
                api = UsdPhysics.FilteredPairsAPI.Apply(proxy_root_usd)
                rel = api.CreateFilteredPairsRel()
                existing = rel.GetTargets() or []
                rel.SetTargets(list(dict.fromkeys([*existing, bowl_usd.GetPath()])))
            except Exception:
                pass
            try:
                api = UsdPhysics.FilteredPairsAPI.Apply(bowl_usd)
                rel = api.CreateFilteredPairsRel()
                existing = rel.GetTargets() or []
                rel.SetTargets(list(dict.fromkeys([*existing, proxy_root_usd.GetPath()])))
            except Exception:
                pass
            # Secondary: also apply on collider prims, but only target the other *root*.
            bowl_root_path = bowl_usd.GetPath()
            proxy_root_path = proxy_root_usd.GetPath()
            for proxy_p in proxy_filter_prims:
                try:
                    if proxy_p == proxy_root_usd:
                        continue
                    api = UsdPhysics.FilteredPairsAPI.Apply(proxy_p)
                    rel = api.CreateFilteredPairsRel()
                    existing = rel.GetTargets() or []
                    rel.SetTargets(list(dict.fromkeys([*existing, bowl_root_path])))
                except Exception:
                    continue
            for bowl_path in bowl_targets:
                try:
                    bowl_p = stage.GetPrimAtPath(bowl_path)
                    if not (bowl_p and bowl_p.IsValid()):
                        continue
                    api = UsdPhysics.FilteredPairsAPI.Apply(bowl_p)
                    rel = api.CreateFilteredPairsRel()
                    existing = rel.GetTargets() or []
                    rel.SetTargets(list(dict.fromkeys([*existing, proxy_root_path])))
                except Exception:
                    continue

        # Optional fallback: collision-group filter (single group, self-filtered).
        #
        # WARNING:
        # Collision groups can trigger PhysX warnings (e.g., "Collisions are supported currently only in one collision group")
        # depending on the overall scene setup. Keep this opt-in and disabled by default.
        if _env_flag("RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS_USE_SELF_COLLISION_GROUP", False):
            try:
                groups_root = f"{env_root}/CollisionGroups"
                grp_path = f"{groups_root}/SpoonProxyBowlNoCollision"
                cg = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(grp_path))

                def _add_colliders(cg, prim_paths: list) -> None:
                    prim = cg.GetPrim()
                    if not prim or not prim.IsValid():
                        return
                    coll = Usd.CollectionAPI.Apply(prim, "colliders")
                    try:
                        coll.CreateExpansionRuleAttr().Set(Usd.Tokens.explicitOnly)
                    except Exception:
                        pass
                    rel = coll.CreateIncludesRel()
                    existing = rel.GetTargets() or []
                    rel.SetTargets(list(dict.fromkeys([*existing, *prim_paths])))

                # Put both proxy+bowls colliders in a single group, then filter the group against itself.
                all_colliders = list(dict.fromkeys([*proxy_collider_targets, *bowl_targets]))
                if all_colliders:
                    _add_colliders(cg, all_colliders)
                    rel = cg.CreateFilteredGroupsRel()
                    existing = rel.GetTargets() or []
                    rel.SetTargets(list(dict.fromkeys([*existing, cg.GetPath()])))
                    method = f"{method}+CollisionGroupSelf"
            except Exception:
                pass

        if _env_flag("RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS_USE_COLLISION_GROUP", False):
            try:
                groups_root = f"{env_root}/CollisionGroups"
                grp_proxy_path = f"{groups_root}/SpoonProxyNoBowl"
                grp_bowl_path = f"{groups_root}/Bowl"

                cg_proxy = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(grp_proxy_path))
                cg_bowl = UsdPhysics.CollisionGroup.Define(stage, Sdf.Path(grp_bowl_path))

                def _add_colliders(cg, prim_paths: list) -> None:
                    prim = cg.GetPrim()
                    if not prim or not prim.IsValid():
                        return
                    coll = Usd.CollectionAPI.Apply(prim, "colliders")
                    try:
                        coll.CreateExpansionRuleAttr().Set(Usd.Tokens.explicitOnly)
                    except Exception:
                        pass
                    rel = coll.CreateIncludesRel()
                    existing = rel.GetTargets() or []
                    rel.SetTargets(list(dict.fromkeys([*existing, *prim_paths])))

                if proxy_collider_targets:
                    _add_colliders(cg_proxy, proxy_collider_targets)
                if bowl_targets:
                    _add_colliders(cg_bowl, bowl_targets)
                for a, b in ((cg_proxy, cg_bowl), (cg_bowl, cg_proxy)):
                    try:
                        rel = a.CreateFilteredGroupsRel()
                        existing = rel.GetTargets() or []
                        rel.SetTargets(list(dict.fromkeys([*existing, b.GetPath()])))
                    except Exception:
                        continue
                method = f"{method}+CollisionGroup"
            except Exception:
                pass

        do_print = bool(debug)
        try:
            if int(env_id) not in printed:
                printed.add(int(env_id))
                do_print = True
        except Exception:
            do_print = True
        if do_print:
            try:
                import sys

                print(
                    "[RM65 SpoonProxy][FilterBowl] "
                    f"env={int(env_id)} ok={int(bool(ok))} method={method} "
                    f"bowl_colliders={len(bowl_targets)} proxy_colliders={len(proxy_collider_targets)} "
                    f"bowl='{bowl_root}' proxy='{proxy_root}'",
                    file=sys.stderr,
                    flush=True,
                )
            except Exception:
                pass


def setup_spoon_particle_proxy_kinematic_root(
    env,
    env_ids,
    *,
    prim_path: str = "{ENV_REGEX_NS}/SpoonParticleProxy",
) -> None:
    """Create a kinematic rigid body root used for particle proxy colliders (evaluation-only).

    Why:
      Some PhysX particle configurations are more reliable against kinematic rigid bodies than articulated
      link collision shapes. This creates a dedicated kinematic body we can move to follow the spoon pose.
    """
    stage = sim_utils.get_current_stage()
    try:
        import isaacsim.core.utils.prims as prim_utils
    except Exception:
        return

    env_ids_list = _resolve_env_ids(env, env_ids)
    for env_id in env_ids_list:
        try:
            env_root = str(env.scene.env_prim_paths[int(env_id)])
        except Exception:
            continue
        proxy_root = prim_path.replace("{ENV_REGEX_NS}", env_root)
        try:
            if not prim_utils.is_prim_path_valid(proxy_root):
                prim_utils.create_prim(
                    proxy_root,
                    prim_type="Xform",
                    translation=(0.0, 0.0, 0.0),
                    orientation=(1.0, 0.0, 0.0, 0.0),
                )
            # Method1 guardrail:
            # The proxy rigid body should not impart rigid-body impulses (especially against the kinematic bowl).
            # We keep collision shapes enabled for particle contact, but cap rigid-body contact impulses to ~0.
            max_contact_impulse = None
            try:
                if _env_flag("RM65_SPOON_PARTICLE_PROXY_FILTER_BOWL_COLLISIONS", True):
                    max_contact_impulse = float(_env_float("RM65_SPOON_PARTICLE_PROXY_MAX_CONTACT_IMPULSE", 0.0))
                    if max_contact_impulse < 0.0:
                        max_contact_impulse = None
            except Exception:
                max_contact_impulse = None
            sim_utils.define_rigid_body_properties(
                proxy_root,
                sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=True,
                    kinematic_enabled=True,
                    max_contact_impulse=max_contact_impulse,
                ),
                stage=stage,
            )
        except Exception:
            continue


def setup_spoon_particle_proxy_follow_callback(
    env,
    env_ids,
    *,
    target_prim: str = "{ENV_REGEX_NS}/Robot/spoon_tip",
    target_body_name: str | None = None,
    proxy_prim: str = "{ENV_REGEX_NS}/SpoonParticleProxy",
    callback_name: str = "rm65_spoon_particle_proxy_follow",
) -> None:
    """Register a physics-step callback that moves the kinematic proxy to follow the spoon (evaluation-only)."""
    cache_key = f"_{callback_name}_registered"
    if getattr(env, cache_key, False):
        return
    # This callback runs outside the regular IsaacLab event loop.  Keep a compact
    # runtime record on the environment so a contact diagnostic can distinguish a
    # collision failure from a proxy that was never driven by PhysX.
    follow_status: dict[str, object] = {
        "registered": False,
        "registration": "",
        "callback_name": str(callback_name),
        "target_body_name": "",
        "target_body_id": None,
        "proxy_asset_name": "",
        "asset_api_present": False,
        "callback_ticks": 0,
        "write_count": 0,
        "robot_data_fallback_count": 0,
        "physx_link_transform_error_count": 0,
        "write_error_count": 0,
        "last_source": "",
        "last_error": "",
        "last_recoverable_error": "",
        "last_pose_w": None,
        "initial_sync_completed": False,
    }
    setattr(env, "_spoon_particle_proxy_follow_status", follow_status)
    warned_failures: set[str] = set()

    def _record_failure(kind: str, exc: BaseException | str, *, recoverable: bool = False) -> None:
        message = f"{type(exc).__name__}: {exc}" if isinstance(exc, BaseException) else str(exc)
        key = f"{kind}:{message}"
        if recoverable:
            follow_status["last_recoverable_error"] = f"{kind}: {message}"
        else:
            follow_status["last_error"] = f"{kind}: {message}"
        if kind == "physx_link_transform":
            follow_status["physx_link_transform_error_count"] = int(
                follow_status.get("physx_link_transform_error_count", 0)
            ) + 1
        elif kind == "proxy_pose_write":
            follow_status["write_error_count"] = int(follow_status.get("write_error_count", 0)) + 1
        # Physics callbacks must not throw into Kit, but a core failure cannot be
        # silent: print it once and leave durable evidence for the diagnostic.
        if key not in warned_failures:
            warned_failures.add(key)
            try:
                import sys

                print(f"[SpoonProxy:Follow][WARN] {kind}: {message}", file=sys.stderr, flush=True)
            except Exception:
                pass

    stage = sim_utils.get_current_stage()
    try:
        from pxr import Gf, Usd, UsdGeom
    except Exception as exc:  # pragma: no cover - only available inside Isaac Sim
        _record_failure("pxr_import", exc)
        return

    debug = os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_DEBUG", "0").strip().lower() in ("1", "true", "yes", "on")
    debug_every = _env_int("RM65_SPOON_PARTICLE_PROXY_FOLLOW_DEBUG_EVERY", 120)
    debug_every = max(int(debug_every), 1)
    # Visualization aid (off by default):
    # Some IsaacLab/IsaacSim experience settings disable USD transform authoring for performance, and GPU particle
    # pipelines often do not update USD point positions. In those cases, rely on `--physics-check` PhysX debug draw.
    #
    # Writing the proxy xform back into USD can help *some* GUI workflows, but can also conflict with existing xform
    # ops authored by the asset (leading to visible source↔proxy misalignment). Keep this opt-in.
    write_usd_xform = os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_WRITE_USD_XFORM", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    # Only register once per app/session.
    setattr(env, cache_key, True)

    try:
        env_roots = [str(p) for p in getattr(env.scene, "env_prim_paths", [])]
    except Exception:
        env_roots = []
    if not env_roots:
        _record_failure("environment_roots", "no environment prim paths were available")
        return

    # Prefer driving the proxy through IsaacLab's RigidObject interface so PhysX receives kinematic targets
    # (better than teleporting USD xforms for moving contact).
    proxy_asset_name_env = os.getenv("RM65_SPOON_PARTICLE_PROXY_KINEMATIC_ASSET_NAME", "spoon_particle_proxy").strip()
    proxy_asset_name_env = proxy_asset_name_env or "spoon_particle_proxy"
    proxy_asset_name = proxy_asset_name_env
    proxy_asset = None
    candidate_asset_names = []
    if proxy_asset_name_env:
        candidate_asset_names.append(proxy_asset_name_env)
    if "spoon_particle_proxy" not in candidate_asset_names:
        candidate_asset_names.append("spoon_particle_proxy")
    for name in candidate_asset_names:
        try:
            proxy_asset = env.scene[name]
            proxy_asset_name = str(name)
            break
        except Exception:
            proxy_asset = None
    # Last resort: search for a scene entity whose PhysX prim path matches the proxy prim.
    if proxy_asset is None:
        try:
            proxy_path0 = str(proxy_prim).replace("{ENV_REGEX_NS}", env_roots[0])
        except Exception:
            proxy_path0 = ""
        if proxy_path0:
            try:
                for key in env.scene.keys():
                    try:
                        cand = env.scene[key]
                    except Exception:
                        continue
                    if not (
                        hasattr(cand, "write_root_pose_to_sim") or hasattr(cand, "write_root_link_state_to_sim")
                    ):
                        continue
                    try:
                        prim_paths = getattr(getattr(cand, "root_physx_view", None), "prim_paths", None)
                        if prim_paths and any(str(p) == proxy_path0 for p in prim_paths):
                            proxy_asset = cand
                            proxy_asset_name = str(key)
                            break
                    except Exception:
                        continue
            except Exception:
                pass
    use_asset_api = proxy_asset is not None and (
        hasattr(proxy_asset, "write_root_pose_to_sim") or hasattr(proxy_asset, "write_root_link_state_to_sim")
    )
    follow_status["proxy_asset_name"] = str(proxy_asset_name)
    follow_status["asset_api_present"] = bool(use_asset_api)

    robot = None
    body_id = None
    target_body_name = str(target_body_name).strip() if target_body_name is not None else ""
    if not target_body_name:
        # Fall back to prim-name heuristic (last path component) for convenience.
        try:
            target_body_name = str(target_prim).rstrip("/").split("/")[-1]
        except Exception:
            target_body_name = ""
    try:
        robot = env.scene["robot"]
        body_id = robot.find_bodies(target_body_name)[0][0]
    except Exception as exc:
        robot = None
        body_id = None
        _record_failure("target_body", exc)
    follow_status["target_body_name"] = str(target_body_name)
    follow_status["target_body_id"] = None if body_id is None else int(body_id)
    if not bool(use_asset_api):
        _record_failure(
            "proxy_asset_api",
            "no RigidObject write API was found; USD transform fallback cannot prove a PhysX kinematic target",
        )

    # Resolve prim handles once.
    target_prims = []
    proxy_prims = []
    env_root_prims = []
    for env_root in env_roots:
        t_path = str(target_prim).replace("{ENV_REGEX_NS}", env_root)
        p_path = str(proxy_prim).replace("{ENV_REGEX_NS}", env_root)
        t_prim = stage.GetPrimAtPath(t_path)
        p_prim = stage.GetPrimAtPath(p_path)
        e_prim = stage.GetPrimAtPath(env_root)
        if not (t_prim and t_prim.IsValid() and p_prim and p_prim.IsValid() and e_prim and e_prim.IsValid()):
            target_prims.append(None)
            proxy_prims.append(None)
            env_root_prims.append(None)
            continue
        target_prims.append(t_prim)
        proxy_prims.append(p_prim)
        env_root_prims.append(e_prim)

    def _ensure_xform_ops(prim) -> tuple[Usd.Attribute | None, Usd.Attribute | None]:
        attr_t = prim.GetAttribute("xformOp:translate")
        attr_q = prim.GetAttribute("xformOp:orient")
        if (attr_t and attr_t.IsValid()) and (attr_q and attr_q.IsValid()):
            return attr_t, attr_q
        xf = UsdGeom.Xformable(prim)
        # Do not clear xform op order here. Clearing can wipe asset-authored offsets/scales and cause visible
        # misalignment between the proxy and the source tool mesh.
        try:
            ordered_ops = xf.GetOrderedXformOps() or []
        except Exception:
            ordered_ops = []
        # Only create translate/orient ops if the prim has no existing xform ops (safe default).
        if ordered_ops:
            return (attr_t if (attr_t and attr_t.IsValid()) else None), (attr_q if (attr_q and attr_q.IsValid()) else None)
        try:
            op_t = xf.AddTranslateOp()
            op_q = xf.AddOrientOp()
            return op_t.GetAttr(), op_q.GetAttr()
        except Exception:
            return None, None

    proxy_ops = []
    # We need xform ops when driving via USD, and also when we want to mirror PhysX-driven motion into USD for viz.
    if (not bool(use_asset_api)) or bool(write_usd_xform):
        for prim in proxy_prims:
            if prim is None:
                proxy_ops.append((None, None))
            else:
                proxy_ops.append(_ensure_xform_ops(prim))

    xform_cache = UsdGeom.XformCache()
    debug_step = {"n": 0}
    proxy_pose_w = None
    if bool(use_asset_api):
        try:
            proxy_pose_w = torch.zeros((len(env_roots), 7), device=env.device, dtype=torch.float32)
            proxy_pose_w[:, 3] = 1.0
        except Exception:
            proxy_pose_w = None

    def _physics_cb(event):  # noqa: ARG001 - Isaac Sim passes an event payload
        debug_step["n"] += 1
        follow_status["callback_ticks"] = int(debug_step["n"])
        # Preferred: use articulation state (robust under Fabric; USD link Xforms may be stale).
        if robot is not None and body_id is not None and bool(use_asset_api) and proxy_pose_w is not None:
            # NOTE: `robot.data.*` is updated at the env-step rate, so prefer
            # direct PhysX transforms for tight tracking and automatically fall
            # back to the cached articulation data if that read is unavailable.
            pos_w = None
            quat_wxyz = None
            pose_src = "physx"
            try:
                try:
                    sim_view = getattr(getattr(env, "sim", None), "physics_sim_view", None)
                    if sim_view is not None:
                        sim_view.update_articulations_kinematic()
                except Exception:
                    pass
                poses = robot.root_physx_view.get_link_transforms().clone()
                pos_w = poses[:, body_id, 0:3].to(dtype=proxy_pose_w.dtype)
                quat_xyzw = poses[:, body_id, 3:7].to(dtype=proxy_pose_w.dtype)
                # Convert (x, y, z, w) -> (w, x, y, z).
                quat_wxyz = torch.stack((quat_xyzw[:, 3], quat_xyzw[:, 0], quat_xyzw[:, 1], quat_xyzw[:, 2]), dim=-1)
            except Exception as exc:
                _record_failure("physx_link_transform", exc, recoverable=True)
                pos_w = None
                quat_wxyz = None
            if pos_w is None or quat_wxyz is None:
                try:
                    pose_src = "robot_data"
                    pos_w = robot.data.body_pos_w[:, body_id].to(dtype=proxy_pose_w.dtype)
                    quat_wxyz = robot.data.body_quat_w[:, body_id].to(dtype=proxy_pose_w.dtype)
                    follow_status["robot_data_fallback_count"] = int(
                        follow_status.get("robot_data_fallback_count", 0)
                    ) + 1
                except Exception as exc:
                    _record_failure("robot_data_fallback", exc)
                    pos_w = None
                    quat_wxyz = None
            if pos_w is None or quat_wxyz is None:
                _record_failure("target_pose", "both PhysX and robot.data target-pose reads failed")
                return
            # Optional 1-step position prediction to compensate for kinematic-target latency.
            if os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_PREDICT_POS", "0").strip().lower() in (
                "1",
                "true",
                "yes",
                "on",
            ):
                try:
                    vels = robot.root_physx_view.get_link_velocities()
                    lin_vel = vels[:, body_id, 0:3].to(dtype=proxy_pose_w.dtype)
                    dt = float(getattr(env, "physics_dt", 1.0 / 60.0))
                    try:
                        dt_mul = float(os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_PREDICT_DT_MUL", "1.0").strip())
                    except Exception:
                        dt_mul = 1.0
                    pos_w = pos_w + lin_vel * (dt * float(dt_mul))
                except Exception:
                    pass
            proxy_pose_w[:, 0:3] = pos_w
            proxy_pose_w[:, 3:7] = quat_wxyz
            try:
                # Avoid setting velocities on kinematic bodies. Writing them
                # triggers PhysX errors and is not needed for contact.
                if hasattr(proxy_asset, "write_root_pose_to_sim"):
                    proxy_asset.write_root_pose_to_sim(proxy_pose_w)
                else:
                    lin_vel = torch.zeros((proxy_pose_w.shape[0], 3), device=proxy_pose_w.device, dtype=proxy_pose_w.dtype)
                    ang_vel = torch.zeros_like(lin_vel)
                    root_state = torch.cat([proxy_pose_w, lin_vel, ang_vel], dim=1)
                    proxy_asset.write_root_link_state_to_sim(root_state)
            except Exception as exc:
                _record_failure("proxy_pose_write", exc)
                return
            follow_status["last_source"] = pose_src
            follow_status["last_error"] = ""
            follow_status["write_count"] = int(follow_status.get("write_count", 0)) + 1
            try:
                follow_status["last_pose_w"] = [float(value) for value in proxy_pose_w[0].detach().cpu().tolist()]
            except Exception:
                follow_status["last_pose_w"] = None
            # Optional: also update the USD xform for the proxy root so the
            # viewport mesh follows even when updateToUsd is disabled.
            if bool(write_usd_xform) and proxy_ops:
                try:
                    env_origins = getattr(getattr(env, "scene", None), "env_origins", None)
                    if torch.is_tensor(env_origins):
                        origins = env_origins.to(device=pos_w.device, dtype=pos_w.dtype)
                        local_pos = pos_w - origins
                    else:
                        local_pos = pos_w
                    local_pos_cpu = local_pos.detach().cpu()
                    quat_cpu = quat_wxyz.detach().cpu()
                    for i, (attr_t, attr_q) in enumerate(proxy_ops):
                        if attr_t is None or attr_q is None:
                            continue
                        try:
                            t = local_pos_cpu[i]
                            q = quat_cpu[i]
                            attr_t.Set(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
                            attr_q.Set(Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))))
                        except Exception:
                            continue
                except Exception:
                    pass
            if debug and (debug_step["n"] % debug_every == 0):
                try:
                    import sys

                    p0 = proxy_pose_w[0]
                    print(
                        "[SpoonProxy:Follow] "
                        f"tick step={int(debug_step['n'])} "
                        f"body={target_body_name} "
                        f"src={pose_src} "
                        f"pos=({p0[0]:+.3f},{p0[1]:+.3f},{p0[2]:+.3f})",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception:
                    pass
            return

        # Copy the target world pose into the proxy, expressed in env-root local coordinates.
        try:
            xform_cache.SetTime(Usd.TimeCode.Default())
        except Exception:
            pass
        if debug and (debug_step["n"] % debug_every == 0):
            try:
                import sys

                print(f"[SpoonProxy:Follow] tick step={int(debug_step['n'])}", file=sys.stderr, flush=True)
            except Exception:
                pass
        if bool(use_asset_api) and proxy_pose_w is not None:
            for i, (t_prim, _e_prim) in enumerate(zip(target_prims, env_root_prims)):
                if t_prim is None:
                    continue
                try:
                    t_w = xform_cache.GetLocalToWorldTransform(t_prim)
                    t = t_w.ExtractTranslation()
                    q = t_w.ExtractRotationQuat()
                    proxy_pose_w[i, 0] = float(t[0])
                    proxy_pose_w[i, 1] = float(t[1])
                    proxy_pose_w[i, 2] = float(t[2])
                    proxy_pose_w[i, 3] = float(q.GetReal())
                    proxy_pose_w[i, 4] = float(q.GetImaginary()[0])
                    proxy_pose_w[i, 5] = float(q.GetImaginary()[1])
                    proxy_pose_w[i, 6] = float(q.GetImaginary()[2])
                except Exception:
                    continue
            try:
                proxy_asset.write_root_pose_to_sim(proxy_pose_w)
                follow_status["last_source"] = "usd"
                follow_status["write_count"] = int(follow_status.get("write_count", 0)) + 1
            except Exception as exc:
                _record_failure("proxy_pose_write", exc)
            return

        for t_prim, p_ops, e_prim in zip(target_prims, proxy_ops, env_root_prims):
            if t_prim is None or e_prim is None:
                continue
            attr_t, attr_q = p_ops
            if attr_t is None or attr_q is None:
                continue
            try:
                t_w = xform_cache.GetLocalToWorldTransform(t_prim)
                e_w = xform_cache.GetLocalToWorldTransform(e_prim)
                local = t_w * e_w.GetInverse()
                t = local.ExtractTranslation()
                q = local.ExtractRotationQuat()
                attr_t.Set(Gf.Vec3d(float(t[0]), float(t[1]), float(t[2])))
                attr_q.Set(Gf.Quatf(float(q.GetReal()), Gf.Vec3f(*[float(x) for x in q.GetImaginary()])))
                follow_status["last_source"] = "usd_xform"
                follow_status["write_count"] = int(follow_status.get("write_count", 0)) + 1
            except Exception:
                continue

    try:
        # For mm-level tracking with predict-pos disabled, update the proxy in a post-step callback. IsaacLab's
        # `add_physics_callback` is typically pre-step, which introduces a 1-step lag (≈ v * dt) that can exceed
        # 5mm at 60Hz. Prefer a PhysX post-step subscription when available.
        use_post_step = os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_USE_POST_STEP", "1").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        registered_via = None
        if bool(use_post_step):
            try:
                import omni.physx
            except Exception:
                omni = None  # type: ignore[assignment]
            physx_iface = None
            if omni is not None:
                try:
                    if hasattr(omni.physx, "get_physx_interface"):
                        physx_iface = omni.physx.get_physx_interface()
                except Exception:
                    physx_iface = None
                if physx_iface is None:
                    try:
                        physx_iface = omni.physx.acquire_physx_interface()
                    except Exception:
                        physx_iface = None
            if physx_iface is not None:
                try:
                    if hasattr(physx_iface, "subscribe_physics_on_step_events"):
                        # Isaac Sim >= 4.5: explicit pre/post-step callbacks.
                        try:
                            # Isaac Sim 5.x requires the callback order as the
                            # third argument. Keep the compatibility fallbacks
                            # for older builds, but prefer the real post-step
                            # path so the proxy sees the current articulation
                            # pose rather than a one-step-old pose.
                            sub = physx_iface.subscribe_physics_on_step_events(
                                _physics_cb, pre_step=False, order=900
                            )
                        except TypeError:
                            # Some builds use positional args or `is_pre_step`.
                            try:
                                sub = physx_iface.subscribe_physics_on_step_events(_physics_cb, False, 900)
                            except TypeError:
                                try:
                                    sub = physx_iface.subscribe_physics_on_step_events(
                                        _physics_cb, is_pre_step=False, order=900
                                    )
                                except TypeError:
                                    try:
                                        sub = physx_iface.subscribe_physics_on_step_events(_physics_cb, pre_step=False)
                                    except TypeError:
                                        sub = physx_iface.subscribe_physics_on_step_events(_physics_cb, False)
                        setattr(env, f"_{callback_name}_physx_sub", sub)
                        registered_via = "physx_post_step"
                    elif hasattr(physx_iface, "subscribe_physics_step_events"):
                        # Fallback API (assume post-step semantics).
                        sub = physx_iface.subscribe_physics_step_events(_physics_cb)
                        setattr(env, f"_{callback_name}_physx_sub", sub)
                        registered_via = "physx_step"
                except Exception:
                    registered_via = None
        if registered_via is None:
            env.sim.add_physics_callback(callback_name, _physics_cb)
            registered_via = "isaaclab_pre_step"
        follow_status["registered"] = True
        follow_status["registration"] = str(registered_via)

        # Keep a durable handle to the exact callback closure.  Startup event
        # terms run before a later environment reset, so their one-shot write
        # can be invalidated when reset restores the articulation pose.  The
        # visual verifier calls this handle again immediately after reset to
        # make the proxy's first rendered/physical frame deterministic.
        setattr(env, f"_{callback_name}_sync", _physics_cb)

        # Best-effort: write once immediately after registering so the very first frame after reset does not start from
        # the proxy spawn pose (can cause a large transient error/impulse).
        try:
            _physics_cb(None)
            follow_status["initial_sync_completed"] = bool(
                int(follow_status.get("write_count", 0)) > 0
            )
        except Exception as exc:
            _record_failure("initial_proxy_pose_write", exc)
        if debug:
            import sys

            print(
                f"[SpoonProxy:Follow] registered callback='{callback_name}' via={registered_via}",
                file=sys.stderr,
                flush=True,
            )
            for i, (t_prim, p_prim) in enumerate(zip(target_prims, proxy_prims)):
                t_ok = bool(t_prim and t_prim.IsValid())
                p_ok = bool(p_prim and p_prim.IsValid())
                print(f"[SpoonProxy:Follow] env={i} target_ok={t_ok} proxy_ok={p_ok}", file=sys.stderr, flush=True)
    except Exception as exc:
        _record_failure("callback_registration", exc)
        return


def configure_physx_scene_for_rm65_demo(env, env_ids, *, enable_gpu_dynamics: bool | None = None) -> None:
    """Optional PhysX-scene tweaks for reproducible RM65 demo behavior (evaluation-only).

    Notes:
      - This runs in ``prestartup`` (before PhysX parses the stage).
      - Keep all changes opt-in via env vars unless explicitly required by the demo.
    """
    stage = sim_utils.get_current_stage()
    try:
        from pxr import PhysxSchema
    except Exception:  # pragma: no cover - only available inside Isaac Sim
        return
    if enable_gpu_dynamics is None:
        raw = os.getenv("RM65_PHYSX_ENABLE_GPU_DYNAMICS", "").strip().lower()
        if raw:
            enable_gpu_dynamics = raw not in ("0", "false", "no", "off")
        else:
            enable_gpu_dynamics = None
    if enable_gpu_dynamics is None:
        return
    try:
        scene_path = str(getattr(env.scene, "physics_scene_path", "/physicsScene") or "/physicsScene")
    except Exception:
        scene_path = "/physicsScene"
    try:
        scene_prim = stage.GetPrimAtPath(scene_path)
        if not (scene_prim and scene_prim.IsValid()):
            return
        api = PhysxSchema.PhysxSceneAPI.Apply(scene_prim)
        try:
            attr = api.GetEnableGPUDynamicsAttr()
            if not (attr and attr.IsValid()):
                attr = api.CreateEnableGPUDynamicsAttr()
            attr.Set(bool(enable_gpu_dynamics))
        except Exception:
            return
    except Exception:
        return


@configclass
class RM65WaypointIKResidualScoopContactEvalEnvCfg(RM65WaypointIKResidualEnvCfg):
    """RM65 waypoint env with bowl contact sensing on spoon_tip (evaluation-only)."""

    def __post_init__(self):
        super().__post_init__()

        # Optional: allow overriding PhysX scene-level settings via env vars for reproducible demos.
        self.events.rm65_physx_scene_cfg = EventTerm(
            func=configure_physx_scene_for_rm65_demo,
            mode="prestartup",
            params={},
        )

        # Method1: bowl/proxy collision filtering via USD FilteredPairsAPI is only reliably picked up by PhysX if it is
        # authored *before* the simulation starts. Therefore, ensure any bowl collision re-authoring happens in
        # `prestartup` so subsequent proxy filtering is parsed when PhysX initializes shapes.
        try:
            if hasattr(self, "events") and hasattr(self.events, "bowl_mesh_collision") and self.events.bowl_mesh_collision is not None:
                self.events.bowl_mesh_collision.mode = "prestartup"
        except Exception:
            pass

        # This evaluation/debug task uses USD-level spawn-time tweaks (e.g., adding a collider under spoon_tip).
        # These must happen before physics starts, so we disable physics replication to allow "prestartup" events.
        self.scene.replicate_physics = False

        # IsaacLab ContactSensor relies on PhysX ContactReporter being active on rigid bodies.
        self.scene.robot.spawn.activate_contact_sensors = True

        # Ensure the sensor body (spoon_tip) actually has collision geometry (evaluation-only).
        collider_prim_name = (
            os.getenv("RM65_SPOON_TIP_COLLIDER_PRIM", "ContactCollider").strip() or "ContactCollider"
        )
        self.events.spoon_tip_contact_collider = EventTerm(
            func=setup_spoon_tip_contact_collider,
            mode="prestartup",
            params={
                "radius_m": _env_float("RM65_SPOON_TIP_COLLIDER_RADIUS_M", 0.005),
                "prim_name": collider_prim_name,
                "collision_enabled": True,
            },
        )

        # Optional: robust particle-vs-spoon collision via proxy colliders.
        # Enable/disable: RM65_SPOON_PARTICLE_PROXY_ENABLE (default: on).
        proxy_enabled = False
        proxy_attach_mode = ""
        proxy_mode_norm = ""
        proxy_follow_body_for_disable = ""
        if _env_flag("RM65_SPOON_PARTICLE_PROXY_ENABLE", True):
            proxy_enabled = True
            # Default to a kinematic-follow proxy for stable particle collisions. The visual mounted ladle remains
            # authoritative; the selected proxy shell is collision-only.
            proxy_attach_mode = os.getenv("RM65_SPOON_PARTICLE_PROXY_ATTACH_MODE", "kinematic").strip().lower()
            if proxy_attach_mode not in ("link", "articulation", "robot", "kinematic"):
                proxy_attach_mode = "link"
            proxy_auto_align = _env_flag("RM65_SPOON_PARTICLE_PROXY_AUTO_ALIGN", True)
            proxy_contact_offset_raw = os.getenv("RM65_SPOON_PARTICLE_PROXY_CONTACT_OFFSET_M", "").strip()
            proxy_rest_offset_raw = os.getenv("RM65_SPOON_PARTICLE_PROXY_REST_OFFSET_M", "").strip()
            proxy_contact_offset_val = float(proxy_contact_offset_raw) if proxy_contact_offset_raw else None
            proxy_rest_offset_val = float(proxy_rest_offset_raw) if proxy_rest_offset_raw else None
            proxy_static_friction = _env_float("RM65_SPOON_PARTICLE_PROXY_STATIC_FRICTION", 1.20)
            proxy_dynamic_friction = _env_float("RM65_SPOON_PARTICLE_PROXY_DYNAMIC_FRICTION", 1.00)
            proxy_restitution = _env_float("RM65_SPOON_PARTICLE_PROXY_RESTITUTION", 0.0)
            proxy_friction_combine_mode = os.getenv(
                "RM65_SPOON_PARTICLE_PROXY_FRICTION_COMBINE", "max"
            ).strip().lower()
            proxy_restitution_combine_mode = os.getenv(
                "RM65_SPOON_PARTICLE_PROXY_RESTITUTION_COMBINE", "min"
            ).strip().lower()
            # Prefer a kinematic ladle shell by default for stable collisions against independent particles.
            proxy_mode = os.getenv("RM65_SPOON_PARTICLE_PROXY_MODE", "mesh").strip() or "mesh"
            # Auto-alignment relies on articulation state (robot.data.*), which is only guaranteed to be valid
            # after simulation startup. Use "startup" mode when auto-align is enabled.
            #
            # Exception: cavity-SDF mode does not require sim state; keep it in "prestartup" so PhysX picks up
            # the added shapes before the first step.
            proxy_mode_norm = proxy_mode.strip().lower()
            if proxy_mode_norm in (
                "cavity_sdf",
                "cavity",
                "sdf_cavity",
                "cavity_sdf_floor",
                "cavity_sdf_floor_only",
                "visual_scoop_sdf",
                "visual_sdf",
                "visual_shell_sdf",
                "scoop_shell_sdf",
                "cavity_shell",
                "closed_cavity",
                "cavity_mesh",
                "cavity_volume_shell",
                "cavity_shell_sdf",
                "mesh",
                "mesh_sdf",
                "mesh_copy",
                "tool_mesh",
                "spoon_mesh",
            ):
                proxy_event_mode = "prestartup"
            else:
                proxy_event_mode = "startup" if bool(proxy_auto_align) else "prestartup"
            if proxy_attach_mode == "kinematic":
                # Defaults for the kinematic-follow particle proxy.  A mesh
                # shell must follow the articulation body that owns its source
                # mesh.  In particular, the mounted ladle verifier sources
                # Robot/spoon_tip/ladle_visual/... and must therefore follow
                # spoon_tip, not the wrist Link6.
                default_proxy_body_name = "spoon_tip"
                default_follow_target_prim = "{ENV_REGEX_NS}/Robot/spoon_tip"
                default_follow_target_body = "spoon_tip"
                if proxy_mode_norm in ("mesh", "mesh_sdf", "mesh_copy", "tool_mesh", "spoon_mesh"):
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
                proxy_follow_body_for_disable = (
                    os.getenv("RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY", default_follow_target_body).strip()
                    or default_follow_target_body
                )

                proxy_root_prim = os.getenv("RM65_SPOON_PARTICLE_PROXY_KINEMATIC_ROOT", "{ENV_REGEX_NS}/SpoonParticleProxy").strip() or "{ENV_REGEX_NS}/SpoonParticleProxy"
                try:
                    import sys

                    mirror_xforms = _env_flag("RM65_SPOON_PARTICLE_PROXY_MESH_MIRROR_XFORMS", True)
                    align_to_source = _env_flag("RM65_SPOON_PARTICLE_PROXY_MESH_ALIGN_TO_SOURCE", True)
                    mesh_col_mode = os.getenv("RM65_SPOON_PARTICLE_PROXY_MESH_COLLISION_MODE", "sdf").strip().lower() or "sdf"
                    resolved_body = os.getenv("RM65_SPOON_PARTICLE_PROXY_BODY_NAME", default_proxy_body_name).strip() or default_proxy_body_name
                    resolved_follow_body = os.getenv(
                        "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY", default_follow_target_body
                    ).strip() or default_follow_target_body
                    resolved_visible = _env_flag(
                        "RM65_SPOON_PARTICLE_PROXY_VISIBLE",
                        proxy_mode_norm in ("mesh", "mesh_sdf", "mesh_copy", "tool_mesh", "spoon_mesh"),
                    )
                    resolved_hide_source_visual = _env_flag("RM65_SPOON_PARTICLE_PROXY_HIDE_SOURCE_VISUAL", True)
                    resolved_disable_source_collision = _env_flag("RM65_SPOON_PARTICLE_PROXY_DISABLE_SOURCE_COLLISION", False)
                    print(
                        "[RM65 SpoonProxy] "
                        f"enable=1 attach={proxy_attach_mode} mode={proxy_mode_norm} event={proxy_event_mode} "
                        f"root={proxy_root_prim} body={resolved_body} follow_body={resolved_follow_body} "
                        f"mirror_xforms={int(bool(mirror_xforms))} align={int(bool(align_to_source))} mesh_col={mesh_col_mode} "
                        f"visible={int(bool(resolved_visible))} hide_source_visual={int(bool(resolved_hide_source_visual))} "
                        f"disable_source_collision={int(bool(resolved_disable_source_collision))}",
                        file=sys.stderr,
                        flush=True,
                    )
                except Exception:
                    pass
                # Spawn a tiny kinematic rigid body so we can drive kinematic targets via RigidObject.
                # Collisions are disabled on the base cuboid; the selected ladle shell is added under it.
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
                self.events.spoon_particle_proxy_colliders = EventTerm(
                    func=setup_spoon_particle_proxy_colliders,
                    mode="prestartup",
                    params={
                        "tool_body_prim": proxy_root_prim,
                        "tool_body_name": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_BODY_NAME", default_proxy_body_name
                        ).strip()
                        or default_proxy_body_name,
                        "prim_group_name": os.getenv("RM65_SPOON_PARTICLE_PROXY_GROUP", "ParticleProxy").strip()
                        or "ParticleProxy",
                        "mode": proxy_mode,
                        "cavity_sdf_path": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_CAVITY_SDF_PATH",
                            "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
                        ).strip()
                        or "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
                        "cavity_volume_usd_path": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_CAVITY_ASSET",
                            os.getenv(
                                "RM65_SPOON_PARTICLE_PROXY_CAVITY_VOLUME_USD",
                                "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd",
                            ),
                        ).strip()
                        or "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd",
                        "visual_scoop_usd_path": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_VISUAL_SDF_ASSET",
                            "source/isaaclab_assets/data/props/spoon_visual_scoop/scoop.usda",
                        ).strip()
                        or "source/isaaclab_assets/data/props/spoon_visual_scoop/scoop.usda",
                        "visual_scoop_min_meshes": _env_int(
                            "RM65_SPOON_PARTICLE_PROXY_VISUAL_SDF_MIN_MESHES", 5
                        ),
                        "auto_align": bool(proxy_auto_align),
                        "auto_ratio": _env_float("RM65_SPOON_PARTICLE_PROXY_AUTO_RATIO", 0.40),
                        "auto_pad": _env_float("RM65_SPOON_PARTICLE_PROXY_AUTO_PAD_M", 0.003),
                        "auto_yz_ratio": _env_float("RM65_SPOON_PARTICLE_PROXY_AUTO_YZ_RATIO", 0.40),
                        "auto_prefer_name": os.getenv("RM65_SPOON_PARTICLE_PROXY_AUTO_PREFER", "spoon").strip()
                        or "spoon",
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
                        "physics_static_friction": proxy_static_friction,
                        "physics_dynamic_friction": proxy_dynamic_friction,
                        "physics_restitution": proxy_restitution,
                        "physics_friction_combine_mode": proxy_friction_combine_mode,
                        "physics_restitution_combine_mode": proxy_restitution_combine_mode,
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
                        "bowl_root_prim": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_BOWL_PRIM_PATH", "{ENV_REGEX_NS}/Bowl"
                        ).strip()
                        or "{ENV_REGEX_NS}/Bowl",
                        "debug": _env_flag("RM65_SPOON_PARTICLE_PROXY_DEBUG", False),
                    },
                )
                # 4) Register follow callback after sim starts.
                self.events.spoon_particle_proxy_follow = EventTerm(
                    func=setup_spoon_particle_proxy_follow_callback,
                    mode="startup",
                    params={
                        "target_prim": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_PRIM", default_follow_target_prim
                        ).strip()
                        or default_follow_target_prim,
                        "target_body_name": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_FOLLOW_TARGET_BODY", default_follow_target_body
                        ).strip()
                        or default_follow_target_body,
                        "proxy_prim": proxy_root_prim,
                    },
                )
            else:
                self.events.spoon_particle_proxy_colliders = EventTerm(
                    func=setup_spoon_particle_proxy_colliders,
                    mode=proxy_event_mode,
                    params={
                        "tool_body_prim": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_BODY_PRIM", "{ENV_REGEX_NS}/Robot/spoon_tip"
                        ).strip()
                        or "{ENV_REGEX_NS}/Robot/spoon_tip",
                        "tool_body_name": os.getenv("RM65_SPOON_PARTICLE_PROXY_BODY_NAME", "spoon_tip").strip()
                        or "spoon_tip",
                        "prim_group_name": os.getenv("RM65_SPOON_PARTICLE_PROXY_GROUP", "ParticleProxy").strip()
                        or "ParticleProxy",
                        "mode": proxy_mode,
                        "cavity_sdf_path": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_CAVITY_SDF_PATH",
                            "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
                        ).strip()
                        or "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_sdf_r128.npz",
                        "cavity_volume_usd_path": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_CAVITY_ASSET",
                            os.getenv(
                                "RM65_SPOON_PARTICLE_PROXY_CAVITY_VOLUME_USD",
                                "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd",
                            ),
                        ).strip()
                        or "source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd",
                        "visual_scoop_usd_path": os.getenv(
                            "RM65_SPOON_PARTICLE_PROXY_VISUAL_SDF_ASSET",
                            "source/isaaclab_assets/data/props/spoon_visual_scoop/scoop.usda",
                        ).strip()
                        or "source/isaaclab_assets/data/props/spoon_visual_scoop/scoop.usda",
                        "visual_scoop_min_meshes": _env_int(
                            "RM65_SPOON_PARTICLE_PROXY_VISUAL_SDF_MIN_MESHES", 5
                        ),
                        # Prefer auto-alignment against the spoon mesh to avoid tool-frame mismatch.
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

        # Add a ContactSensor attached to spoon_tip and filtered to the bowl.
        sensor_prim = os.getenv("RM65_SCOOP_CONTACT_SENSOR_PRIM_PATH", "{ENV_REGEX_NS}/Robot/spoon_tip").strip()
        bowl_prim = os.getenv("RM65_SCOOP_CONTACT_BOWL_PRIM_PATH", "{ENV_REGEX_NS}/Bowl").strip()
        history = _env_int("RM65_SCOOP_CONTACT_HISTORY_LENGTH", 0)
        max_ct = _env_int("RM65_SCOOP_CONTACT_MAX_COUNT_PER_PRIM", 16)
        self.scene.spoon_tip_bowl_contact = ContactSensorCfg(
            prim_path=sensor_prim,
            filter_prim_paths_expr=[bowl_prim],
            max_contact_data_count_per_prim=max(1, int(max_ct)),
            track_contact_points=False,
            update_period=0.0,
            history_length=max(0, int(history)),
        )

        # Extra bowl-filtered sensors to pinpoint which robot link is actually colliding with the bowl.
        # These are evaluation-only and do not change training behavior.
        self.scene.link6_bowl_contact = ContactSensorCfg(
            prim_path=os.getenv("RM65_SCOOP_CONTACT_LINK6_PRIM_PATH", "{ENV_REGEX_NS}/Robot/Link6").strip(),
            filter_prim_paths_expr=[bowl_prim],
            max_contact_data_count_per_prim=max(1, int(max_ct)),
            track_contact_points=False,
            update_period=0.0,
            history_length=max(0, int(history)),
        )

        # Optional: disable collisions for specified robot links (e.g., "Link6") to ignore wrist-bowl contact
        # during debugging/evaluation.
        disable_links = _env_list("RM65_SCOOP_DISABLE_COLLISION_LINKS", "")
        auto_disabled = False
        if (
            len(disable_links) == 0
            and bool(proxy_enabled)
            and str(proxy_attach_mode).strip().lower() == "kinematic"
            and str(proxy_mode_norm) in ("mesh", "mesh_sdf", "mesh_copy", "tool_mesh", "spoon_mesh")
            and _env_flag("RM65_SPOON_PARTICLE_PROXY_AUTO_DISABLE_LINK_COLLISIONS", False)
        ):
            # In mesh-proxy mode, Link6 collisions frequently block insertion (wrist/bowl rim contact) and prevent
            # the proxy from ever reaching the particle pile. Since the proxy is the intended collider, disable
            # collisions on the follow link by default unless the user explicitly provides a list.
            auto_link = str(proxy_follow_body_for_disable).strip() or "Link6"
            disable_links = [auto_link]
            auto_disabled = True
        if len(disable_links) > 0:
            if auto_disabled:
                try:
                    import sys

                    sys.stderr.write(
                        "[RM65 SpoonProxy][WARN] Auto-disabling robot link collisions for proxy insertion: "
                        f"{disable_links}. Set RM65_SPOON_PARTICLE_PROXY_AUTO_DISABLE_LINK_COLLISIONS=0 to keep all "
                        "robot↔bowl collisions enabled (may block insertion).\n"
                    )
                    sys.stderr.flush()
                except Exception:
                    pass
            self.events.disable_link_collisions = EventTerm(
                func=set_link_collision_enabled,
                mode="prestartup",
                params={
                    "link_names": disable_links,
                    "collision_enabled": False,
                },
            )

        # Optional: unfiltered whole-robot contact forces (useful to spot which link is colliding).
        if os.getenv("RM65_SCOOP_CONTACT_ENABLE_ROBOT_SENSOR", "0") == "1":
            self.scene.robot_contact = ContactSensorCfg(
                prim_path=os.getenv("RM65_SCOOP_CONTACT_ROBOT_PRIM_PATH", "{ENV_REGEX_NS}/Robot/.*").strip(),
                filter_prim_paths_expr=[],
                max_contact_data_count_per_prim=max(1, int(max_ct)),
                track_contact_points=False,
                update_period=0.0,
                history_length=max(0, int(history)),
            )
