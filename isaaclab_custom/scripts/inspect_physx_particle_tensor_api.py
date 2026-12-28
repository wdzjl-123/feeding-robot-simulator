#!/usr/bin/env python
"""Inspect available PhysX tensor APIs for particle systems/sets in the current RM65 scene.

This is a debugging/verification utility to understand how to read particle states (positions/velocities)
without relying on USD attribute readback (which is often disabled for GPU particle pipelines).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _add_repo_to_syspath() -> None:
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
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=str, default="Isaac-Feed-RM65-Waypoint-PPO-IK-Residual-ScoopContactEval-v0")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--num-envs", type=int, default=1)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--particle-system-prim",
        type=str,
        default="/World/envs/env_.*/FoodParticleSystem",
        help="Regex prim path to the PhysxParticleSystem prim(s).",
    )
    p.add_argument(
        "--particle-points-prim",
        type=str,
        default="/World/envs/env_.*/FoodParticles",
        help="Regex prim path to the UsdGeom.Points prim(s) for particles.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    _add_repo_to_syspath()

    # Make it obvious which env vars influence behavior.
    rm65_env = {k: v for k, v in os.environ.items() if k.startswith("RM65_")}
    if rm65_env:
        _eprint("[INFO] RM65 env overrides:")
        for k in sorted(rm65_env.keys()):
            _eprint(f"  {k}={rm65_env[k]}")

    from isaaclab.app import AppLauncher

    app = AppLauncher(headless=args.headless, enable_cameras=False).app

    import gymnasium as gym
    import isaaclab_tasks  # noqa: F401
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)
    env.reset()

    # Import tensor API modules (must be after SimulationApp is started).
    try:
        from isaacsim.core.simulation_manager import SimulationManager
    except Exception as e:
        raise RuntimeError(f"Failed to import SimulationManager: {e}") from e

    sim_view = SimulationManager.get_physics_sim_view()
    _eprint(f"[Tensors] physics_sim_view type={type(sim_view)}")

    # Print candidate particle-related methods on SimulationView.
    particle_methods = [n for n in dir(sim_view) if "particle" in n.lower()]
    _eprint(f"[Tensors] SimulationView particle-related attrs ({len(particle_methods)}):")
    for n in particle_methods:
        _eprint(f"  - {n}")

    create_methods = [n for n in dir(sim_view) if n.startswith("create_") and n.endswith("_view")]
    _eprint(f"[Tensors] SimulationView create_*_view ({len(create_methods)}):")
    for n in create_methods:
        _eprint(f"  - {n}")

    # Also inspect omni.physics.tensors impl API symbols (classes/types).
    try:
        import omni.physics.tensors.impl.api as physx

        names = [n for n in dir(physx) if "particle" in n.lower() or "points" in n.lower()]
        _eprint(f"[Tensors] omni.physics.tensors.impl.api particle/points symbols ({len(names)}):")
        for n in names[:200]:
            _eprint(f"  - {n}")
    except Exception as e:
        _eprint(f"[Tensors][WARN] Failed to import omni.physics.tensors.impl.api: {e}")

    # Inspect omni.physx.scripts.particleUtils helpers (sometimes expose readback utilities).
    try:
        from omni.physx.scripts import particleUtils

        pu_names = [n for n in dir(particleUtils) if "particle" in n.lower() or "points" in n.lower() or "read" in n.lower()]
        _eprint(f"[PhysxScripts] particleUtils symbols ({len(pu_names)}):")
        for n in pu_names[:200]:
            _eprint(f"  - {n}")
    except Exception as e:
        _eprint(f"[PhysxScripts][WARN] Failed to import omni.physx.scripts.particleUtils: {e}")

    # Inspect omni.physx simulation interface for any particle readback helpers.
    try:
        import omni.physx as omni_physx

        physx_names = [n for n in dir(omni_physx) if "particle" in n.lower() or "read" in n.lower()]
        _eprint(f"[Physx] omni.physx module symbols ({len(physx_names)}):")
        for n in physx_names[:200]:
            _eprint(f"  - {n}")
        try:
            iface = omni_physx.get_physx_simulation_interface()
        except Exception:
            iface = None
        if iface is not None:
            iface_names = [n for n in dir(iface) if "particle" in n.lower() or "read" in n.lower() or "buffer" in n.lower()]
            _eprint(f"[Physx] simulation interface type={type(iface)} particle/read/buffer ({len(iface_names)}):")
            for n in iface_names[:200]:
                _eprint(f"  - {n}")
    except Exception as e:
        _eprint(f"[Physx][WARN] Failed to inspect omni.physx simulation interface: {e}")

    # Try a few known view creation patterns if they exist.
    candidates = [
        ("create_particle_system_view", args.particle_system_prim),
        ("create_particle_view", args.particle_points_prim),
        ("create_particle_set_view", args.particle_points_prim),
    ]
    for method_name, prim_expr in candidates:
        if not hasattr(sim_view, method_name):
            continue
        _eprint(f"[Tensors] Trying {method_name}('{prim_expr}') ...")
        try:
            view = getattr(sim_view, method_name)(prim_expr)
            _eprint(f"[Tensors]  -> view type={type(view)} count={getattr(view, 'count', None)}")
            # Dump a few attributes.
            for attr in ("prim_paths", "filter_paths"):
                try:
                    val = getattr(view, attr, None)
                    if val is not None:
                        _eprint(f"[Tensors]  -> {attr} (len={len(val)}): {list(val)[:3]}")
                except Exception:
                    pass
            view_attrs = [n for n in dir(view) if "pos" in n.lower() or "vel" in n.lower()]
            _eprint(f"[Tensors]  -> view attrs containing pos/vel ({len(view_attrs)}): {view_attrs[:50]}")
            callables = []
            for n in dir(view):
                if n.startswith("_"):
                    continue
                try:
                    v = getattr(view, n)
                except Exception:
                    continue
                if callable(v):
                    callables.append(n)
            _eprint(f"[Tensors]  -> public callables ({len(callables)}): {callables[:120]}")
        except Exception as e:
            _eprint(f"[Tensors][WARN]  -> failed: {e}")

    env.close()
    app.close()


if __name__ == "__main__":
    main()
