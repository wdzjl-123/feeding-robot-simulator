#!/usr/bin/env python3
"""Minimal standalone PhysX particle-system probe."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal standalone PhysX particle probe.")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--disable-fabric", action="store_true")
    return parser.parse_args()


def _append_kit_arg(arg: str) -> None:
    if arg not in sys.argv:
        sys.argv.append(arg)


def main() -> None:
    args = parse_args()
    for arg in (
        "--/physics/suppressReadback=false",
        "--/physics/updateToUsd=true",
        "--/physics/updateParticlesToUsd=true",
        "--/physics/updateVelocitiesToUsd=true",
        "--/physics/enableParticleAuthoring=true",
    ):
        _append_kit_arg(arg)
    if bool(args.disable_fabric):
        for arg in (
            "--/physics/fabricUpdateTransformations=false",
            "--/physics/fabricUpdateVelocities=false",
            "--/physics/fabricUseGPUInterop=false",
        ):
            _append_kit_arg(arg)

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    sim = None
    try:
        import carb
        import isaacsim.core.utils.stage as stage_utils
        import omni.physx.bindings._physx as physx
        from omni.physx.scripts import particleUtils, physicsUtils
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics

        import isaaclab.sim as sim_utils

        settings = carb.settings.get_settings()
        settings.set_bool(physx.SETTING_SUPPRESS_READBACK, False)
        settings.set_bool(physx.SETTING_UPDATE_TO_USD, True)
        settings.set_bool(physx.SETTING_UPDATE_PARTICLES_TO_USD, True)
        settings.set_bool(physx.SETTING_UPDATE_VELOCITIES_TO_USD, True)
        settings.set_bool(physx.SETTING_ENABLE_PARTICLE_AUTHORING, True)

        stage_utils.create_new_stage()
        sim_cfg = sim_utils.SimulationCfg(dt=1.0 / 60.0, device=args.device, use_fabric=not bool(args.disable_fabric))
        sim = sim_utils.SimulationContext(sim_cfg)
        stage = stage_utils.get_current_stage()

        world = UsdGeom.Xform.Define(stage, "/World")
        stage.SetDefaultPrim(world.GetPrim())
        scene = UsdPhysics.Scene.Define(stage, Sdf.Path("/World/physicsScene"))
        PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()).CreateSolverTypeAttr("TGS")

        physicsUtils.add_ground_plane(stage, "/World/GroundPlane", "Z", 10.0, Gf.Vec3f(0.0), Gf.Vec3f(0.5))
        rigid_sphere = physicsUtils.add_rigid_sphere(
            stage,
            "/World/TestSphere",
            radius=0.05,
            position=Gf.Vec3f(0.2, 0.0, 0.8),
            color=Gf.Vec3f(1.0, 0.0, 0.0),
            density=1000.0,
        )

        particle_system_path = Sdf.Path("/World/ParticleSystem")
        particle_system = particleUtils.add_physx_particle_system(
            stage=stage,
            particle_system_path=particle_system_path,
            simulation_owner=scene.GetPath(),
            contact_offset=0.025,
            rest_offset=0.02,
            particle_contact_offset=0.025,
            solid_rest_offset=0.02,
            fluid_rest_offset=0.012,
            solver_position_iterations=4,
            max_neighborhood=96,
        )
        material_path = Sdf.Path("/World/PBDMaterial")
        particleUtils.add_pbd_particle_material(stage, material_path, friction=0.2, damping=0.0, viscosity=0.0, cohesion=0.0)
        physicsUtils.add_physics_material_to_prim(stage, particle_system.GetPrim(), material_path)

        positions = [Gf.Vec3f(0.0, 0.0, 0.6), Gf.Vec3f(0.0, 0.0, 0.66), Gf.Vec3f(0.0, 0.0, 0.72)]
        velocities = [Gf.Vec3f(0.0, 0.0, 0.0)] * len(positions)
        widths = [0.04] * len(positions)
        points_path = Sdf.Path("/World/Particles")
        particleUtils.add_physx_particleset_points(
            stage=stage,
            path=points_path,
            positions_list=positions,
            velocities_list=velocities,
            widths_list=widths,
            particle_system_path=particle_system_path,
            self_collision=True,
            fluid=True,
            particle_group=0,
            particle_mass=0.001,
            density=0.0,
        )

        points = UsdGeom.Points.Get(stage, points_path)
        particle_set_api = PhysxSchema.PhysxParticleSetAPI(points.GetPrim())
        sphere_prim = stage.GetPrimAtPath("/World/TestSphere")
        sphere_xform = UsdGeom.Xformable(sphere_prim)
        sim.reset()
        print(
            f"[Minimal] setup complete device={args.device} use_fabric={int(not bool(args.disable_fabric))}",
            flush=True,
        )

        prev_z = None
        for step in range(max(int(args.steps), 0) + 1):
            pts = points.GetPointsAttr().Get()
            zs = [float(p[2]) for p in (pts or [])]
            try:
                sim_pts = particle_set_api.GetSimulationPointsAttr().Get()
            except Exception:
                sim_pts = None
            if zs:
                z_min = min(zs)
                z_mean = sum(zs) / len(zs)
                z_max = max(zs)
                print(f"[Minimal][step={step:03d}] z[min/mean/max]=({z_min:+.4f},{z_mean:+.4f},{z_max:+.4f})", flush=True)
                if prev_z is not None:
                    print(f"[Minimal][step={step:03d}] delta_mean_z={z_mean - prev_z:+.6f}", flush=True)
                prev_z = z_mean
            else:
                print(f"[Minimal][step={step:03d}] no points", flush=True)
            if sim_pts is None:
                print(f"[Minimal][step={step:03d}] simulationPoints=None", flush=True)
            else:
                try:
                    sim_z = [float(p[2]) for p in sim_pts]
                except Exception:
                    sim_z = []
                print(
                    f"[Minimal][step={step:03d}] simulationPoints_len={len(sim_pts)} "
                    f"sim_z_mean={(sum(sim_z) / len(sim_z)) if sim_z else float('nan'):+.4f}",
                    flush=True,
                )
            try:
                sphere_tf = sphere_xform.ComputeLocalToWorldTransform(0.0)
                sphere_pos = sphere_tf.ExtractTranslation()
                print(f"[Minimal][step={step:03d}] sphere_z={float(sphere_pos[2]):+.4f}", flush=True)
            except Exception:
                pass
            if step < int(args.steps):
                sim.step(render=False)
    finally:
        if sim is not None:
            try:
                sim.stop()
            except Exception:
                pass
            try:
                sim.clear_all_callbacks()
            except Exception:
                pass
            try:
                sim.clear()
            except Exception:
                pass
            try:
                sim.clear_instance()
            except Exception:
                pass
        app.close()


if __name__ == "__main__":
    main()
