#!/usr/bin/env python3
"""Probe RM65 food particle state across USD and USDRT/Fabric backends."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "source"
for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
    path = SOURCE_DIR / pkg_root
    if path.exists():
        sys.path.insert(0, str(path))


def _append_kit_arg(arg: str) -> None:
    if arg not in sys.argv:
        sys.argv.append(arg)


def _configure_kit_args() -> None:
    for arg in (
        "--/physics/suppressReadback=false",
        "--/physics/fabricUpdateTransformations=true",
    ):
        _append_kit_arg(arg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe RM65 food particle backends.")
    parser.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-v0")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--headless", action="store_true")
    return parser.parse_args()


def _vec3_list_to_tensor(points, device: str) -> torch.Tensor:
    rows: list[list[float]] = []
    for p in points or []:
        try:
            rows.append([float(p[0]), float(p[1]), float(p[2])])
        except Exception:
            try:
                rows.append([float(p.x), float(p.y), float(p.z)])
            except Exception:
                continue
    if not rows:
        return torch.zeros((0, 3), device=device, dtype=torch.float32)
    return torch.as_tensor(rows, device=device, dtype=torch.float32)


def _fmt_stats(tag: str, pts_t: torch.Tensor) -> str:
    if pts_t.numel() == 0:
        return f"{tag}: n=0"
    z = pts_t[:, 2]
    first = pts_t[0]
    return (
        f"{tag}: n={pts_t.shape[0]} "
        f"first=({float(first[0]):+.4f},{float(first[1]):+.4f},{float(first[2]):+.4f}) "
        f"z[min/mean/max]=({float(z.min()):+.4f},{float(z.mean()):+.4f},{float(z.max()):+.4f})"
    )


def main() -> None:
    args = parse_args()
    _configure_kit_args()

    from isaaclab.app import AppLauncher

    print("[Probe] launching app...", flush=True)
    app = AppLauncher(headless=args.headless, enable_cameras=False).app
    env = None
    try:
        import carb
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        import omni.physx as omni_physx
        import omni.physx.bindings._physx as physx
        from pxr import PhysicsSchemaTools, Usd

        from isaaclab_tasks.manager_based.manipulation.feed.config.rm65.ppo import food_particles
        from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

        settings = carb.settings.get_settings()
        settings.set_bool(physx.SETTING_SUPPRESS_READBACK, False)
        settings.set_bool("/physics/fabricUpdateTransformations", True)

        env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        env = gym.make(args.task, cfg=env_cfg)
        env.reset()
        uenv = env.unwrapped
        cache = food_particles._ensure_cache(uenv)
        stage = food_particles._get_stage()
        points_path = cache["points_paths"].get(0, f"{uenv.scene.env_ns}/env_0/FoodParticles")
        points_prim = stage.GetPrimAtPath(str(points_path))
        scene_stats_if = None
        scene_stats = None
        scene_stage_id = None
        scene_path_int = None
        try:
            sim_if = omni_physx.get_physx_simulation_interface()
            scene_stats_if = omni_physx.get_physx_statistics_interface()
            scene_stage_id = int(sim_if.get_attached_stage())
            scene_path = str(getattr(uenv.scene, "physics_scene_path", "/physicsScene") or "/physicsScene")
            scene_path_int = int(PhysicsSchemaTools.sdfPathToInt(scene_path))
            scene_stats = physx.PhysicsSceneStats()
            print(
                f"[Probe] physx scene stats attached stage_id={scene_stage_id} scene={scene_path}",
                flush=True,
            )
        except Exception as exc:
            print(f"[Probe][WARN] physx scene stats unavailable: {type(exc).__name__}: {exc}", flush=True)

        def _sample_particle_contacts() -> float | None:
            if (
                scene_stats_if is None
                or scene_stats is None
                or scene_stage_id is None
                or scene_path_int is None
            ):
                return None
            try:
                ok = bool(
                    scene_stats_if.get_physx_scene_statistics(
                        int(scene_stage_id),
                        int(scene_path_int),
                        scene_stats,
                    )
                )
                if not ok:
                    return None
                return float(getattr(scene_stats, "gpu_mem_particle_contacts", 0.0))
            except Exception:
                return None

        print(f"[Probe] task={args.task} num_envs={args.num_envs} use_fabric={int(food_particles._is_fabric_enabled(uenv))}", flush=True)
        print(f"[Probe] points_path={points_path}", flush=True)
        try:
            prim_type = str(points_prim.GetTypeName() or "").strip()
        except Exception:
            prim_type = "<invalid>"
        print(f"[Probe] usd prim type={prim_type}", flush=True)
        try:
            applied = list(points_prim.GetAppliedSchemas() or [])
        except Exception:
            applied = []
        print(f"[Probe] usd applied_schemas={applied}", flush=True)

        try:
            rel = points_prim.GetRelationship("physxParticle:simulationPoints")
            targets = [str(t) for t in (rel.GetTargets() or [])] if rel and rel.IsValid() else []
        except Exception:
            targets = []
        print(f"[Probe] simulationPoints targets={targets}", flush=True)
        try:
            attrs = sorted(str(a.GetName()) for a in points_prim.GetAttributes())
        except Exception:
            attrs = []
        interesting_attrs = [a for a in attrs if ("particle" in a.lower()) or a in ("points", "widths", "velocities")]
        print(f"[Probe] attrs={interesting_attrs}", flush=True)
        try:
            rel_names = sorted(str(r.GetName()) for r in points_prim.GetRelationships())
        except Exception:
            rel_names = []
        print(f"[Probe] relationships={rel_names}", flush=True)
        for attr_name in (
            "physxParticle:particleEnabled",
            "physxParticle:fluid",
            "physxParticle:selfCollision",
            "physxParticle:particleGroup",
            "physxParticle:simulationPoints",
        ):
            try:
                attr = points_prim.GetAttribute(attr_name)
                value = attr.Get() if attr and attr.IsValid() else None
            except Exception:
                value = None
            print(f"[Probe] attr {attr_name}={value}", flush=True)
        for rel_name in ("physxParticle:particleSystem", "proxyPrim"):
            try:
                rel = points_prim.GetRelationship(rel_name)
                rel_targets = [str(t) for t in (rel.GetTargets() or [])] if rel and rel.IsValid() else []
            except Exception:
                rel_targets = []
            print(f"[Probe] rel {rel_name}={rel_targets}", flush=True)

        system_path = str(points_path).replace("/FoodParticles", "/FoodParticleSystem")
        system_prim = stage.GetPrimAtPath(system_path)
        try:
            system_type = str(system_prim.GetTypeName() or "").strip()
        except Exception:
            system_type = "<invalid>"
        try:
            system_schemas = list(system_prim.GetAppliedSchemas() or [])
        except Exception:
            system_schemas = []
        print(f"[Probe] system_path={system_path} type={system_type} schemas={system_schemas}", flush=True)
        try:
            system_attrs = sorted(str(a.GetName()) for a in system_prim.GetAttributes())
        except Exception:
            system_attrs = []
        print(
            f"[Probe] system attrs={[a for a in system_attrs if ('particle' in a.lower()) or ('contact' in a.lower()) or ('rest' in a.lower()) or ('solver' in a.lower()) or ('neighbor' in a.lower())]}",
            flush=True,
        )
        for attr_name in (
            "physxParticleSystem:particleSystemEnabled",
            "physxParticleSystem:contactOffset",
            "physxParticleSystem:restOffset",
            "physxParticleSystem:particleContactOffset",
            "physxParticleSystem:solidRestOffset",
            "physxParticleSystem:fluidRestOffset",
            "physxParticleSystem:solverPositionIterationCount",
            "physxParticleSystem:maxNeighborhood",
            "particleSystemEnabled",
            "contactOffset",
            "restOffset",
            "particleContactOffset",
            "solidRestOffset",
            "fluidRestOffset",
            "solverPositionIterationCount",
            "maxNeighborhood",
        ):
            try:
                attr = system_prim.GetAttribute(attr_name)
                value = attr.Get() if attr and attr.IsValid() else None
            except Exception:
                value = None
            print(f"[Probe] system attr {attr_name}={value}", flush=True)
        for rel_name in ("simulationOwner",):
            try:
                rel = system_prim.GetRelationship(rel_name)
                rel_targets = [str(t) for t in (rel.GetTargets() or [])] if rel and rel.IsValid() else []
            except Exception:
                rel_targets = []
            print(f"[Probe] system rel {rel_name}={rel_targets}", flush=True)

        try:
            points_attr = points_prim.GetAttribute("points")
            num_samples = int(points_attr.GetNumTimeSamples()) if points_attr and points_attr.IsValid() else -1
        except Exception:
            num_samples = -1
        print(f"[Probe] usd points time_samples={num_samples}", flush=True)

        prev_usd = None
        prev_usdrt = None
        prev_live = None
        usd_delta_max = 0.0
        usdrt_delta_max = 0.0
        live_delta_max = 0.0
        contacts_max = 0.0
        zero_action = torch.zeros((args.num_envs, env.action_space.shape[-1]), device=uenv.device)

        for step in range(max(int(args.steps), 0) + 1):
            usd_pts = food_particles._read_particle_positions(points_prim)
            usdrt_pts = food_particles._read_particle_positions_usdrt(uenv, str(points_path))
            live_pts = food_particles._read_particle_positions_live(uenv, str(points_path), points_prim)

            usd_t = _vec3_list_to_tensor(usd_pts, uenv.device)
            usdrt_t = _vec3_list_to_tensor(usdrt_pts, uenv.device)
            live_t = _vec3_list_to_tensor(live_pts, uenv.device)

            print(f"[Probe][step={step:03d}] {_fmt_stats('usd', usd_t)}", flush=True)
            print(f"[Probe][step={step:03d}] {_fmt_stats('usdrt', usdrt_t)}", flush=True)
            print(f"[Probe][step={step:03d}] {_fmt_stats('live', live_t)}", flush=True)

            if prev_usd is not None and usd_t.shape == prev_usd.shape and usd_t.numel() > 0:
                usd_delta = torch.linalg.norm(usd_t - prev_usd, dim=1)
                usd_delta_max = max(usd_delta_max, float(usd_delta.max()))
                print(
                    f"[Probe][step={step:03d}] usd_delta[max]={float(usd_delta.max()):.6f}",
                    flush=True,
                )
            if prev_usdrt is not None and usdrt_t.shape == prev_usdrt.shape and usdrt_t.numel() > 0:
                usdrt_delta = torch.linalg.norm(usdrt_t - prev_usdrt, dim=1)
                usdrt_delta_max = max(usdrt_delta_max, float(usdrt_delta.max()))
                print(
                    f"[Probe][step={step:03d}] usdrt_delta[max]={float(usdrt_delta.max()):.6f}",
                    flush=True,
                )
            if prev_live is not None and live_t.shape == prev_live.shape and live_t.numel() > 0:
                live_delta = torch.linalg.norm(live_t - prev_live, dim=1)
                live_delta_max = max(live_delta_max, float(live_delta.max()))
                print(
                    f"[Probe][step={step:03d}] live_delta[max]={float(live_delta.max()):.6f}",
                    flush=True,
                )

            prev_usd = usd_t.clone()
            prev_usdrt = usdrt_t.clone()
            prev_live = live_t.clone()
            contacts = _sample_particle_contacts()
            if contacts is not None:
                contacts_max = max(contacts_max, float(contacts))
                print(f"[Probe][step={step:03d}] gpu_mem_particle_contacts={float(contacts):.0f}", flush=True)

            if step < int(args.steps):
                obs, rew, terminated, truncated, info = env.step(zero_action)
                term_sum = int(torch.as_tensor(terminated).to(dtype=torch.int32).sum().item())
                trunc_sum = int(torch.as_tensor(truncated).to(dtype=torch.int32).sum().item())
                print(
                    f"[Probe][after_step={step:03d}] common_step_counter={int(getattr(uenv, 'common_step_counter', -1))} "
                    f"terminated={term_sum} truncated={trunc_sum}",
                    flush=True,
                )

        usdrt_stage = food_particles._get_usdrt_stage(uenv)
        if usdrt_stage is not None:
            try:
                usdrt_prim = usdrt_stage.GetPrimAtPath(str(points_path))
                usdrt_type = str(usdrt_prim.GetTypeName() or "").strip() if usdrt_prim and usdrt_prim.IsValid() else "<invalid>"
            except Exception:
                usdrt_type = "<error>"
            print(f"[Probe] usdrt prim type={usdrt_type}", flush=True)
        print(
            f"[Probe] summary usd_delta_max={usd_delta_max:.6f} "
            f"usdrt_delta_max={usdrt_delta_max:.6f} live_delta_max={live_delta_max:.6f} "
            f"gpu_mem_particle_contacts_max={contacts_max:.0f}",
            flush=True,
        )
        if max(usd_delta_max, usdrt_delta_max, live_delta_max) <= 1.0e-6 and contacts_max > 0.0:
            print(
                "[Probe][DIAG] Particle contacts are active in PhysX, but USD/USDRT particle positions stayed static. "
                "This indicates a stale particle visualization/readback path, not necessarily broken particle dynamics.",
                flush=True,
            )

        # Inspect nearby prims to catch alternate particle paths.
        env_root = str(Path(str(points_path)).parent)
        print(f"[Probe] scanning prims under {env_root} ...", flush=True)
        count = 0
        for prim in Usd.PrimRange(stage.GetPrimAtPath(env_root)):
            try:
                ptype = str(prim.GetTypeName() or "").strip()
                path = str(prim.GetPath())
            except Exception:
                continue
            if "Particle" in path or ptype in ("Points", "PointInstancer", "PhysxParticleSystem", "PhysxParticleSet"):
                print(f"[Probe][prim] type={ptype or '<none>'} path={path}", flush=True)
                count += 1
                if count >= 40:
                    break
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
