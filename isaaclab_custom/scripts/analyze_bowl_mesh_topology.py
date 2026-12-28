#!/usr/bin/env python3
"""
Analyze the bowl mesh topology to check whether it is open (has boundary edges) or watertight.

If the mesh is watertight (no boundary edges), the bowl is effectively a closed solid surface, and even
triangle-mesh / SDF collision will block the spoon from entering.

Run:
  ./isaaclab.sh -p scripts/analyze_bowl_mesh_topology.py --usd source/isaaclab_assets/data/props/bowl/bowl.usd
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--usd",
        type=str,
        default="source/isaaclab_assets/data/props/bowl/bowl.usd",
        help="Path to bowl USD (repo-relative).",
    )
    p.add_argument(
        "--mesh-prim",
        type=str,
        default="/Popcorn_bowl_v1/geometry/mesh",
        help="Mesh prim path inside the USD.",
    )
    return p.parse_args()


def _add_repo_to_syspath(repo_root: Path) -> None:
    source_dir = repo_root / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        path = source_dir / pkg_root
        if path.exists():
            sys.path.insert(0, str(path))


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    _add_repo_to_syspath(repo_root)

    usd_path = (repo_root / args.usd).resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(f"USD not found: {usd_path}")

    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=True, enable_cameras=False).app
    try:
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(str(usd_path))
        if stage is None:
            raise RuntimeError(f"Failed to open USD: {usd_path}")
        stage.Load()

        prim = stage.GetPrimAtPath(args.mesh_prim)
        if not prim or not prim.IsValid():
            raise RuntimeError(f"Mesh prim not found: {args.mesh_prim}")
        mesh = UsdGeom.Mesh(prim)
        if not mesh:
            raise RuntimeError(f"Prim is not a UsdGeom.Mesh: {args.mesh_prim}")

        pts = mesh.GetPointsAttr().Get() or []
        counts = mesh.GetFaceVertexCountsAttr().Get() or []
        indices = mesh.GetFaceVertexIndicesAttr().Get() or []
        if not pts or not counts or not indices:
            raise RuntimeError("Mesh is missing points or topology.")

        num_faces = len(counts)
        num_verts = len(pts)
        print(f"[Bowl][Topo] usd={usd_path}", flush=True)
        print(f"[Bowl][Topo] mesh={args.mesh_prim}", flush=True)
        print(f"[Bowl][Topo] verts={num_verts} faces={num_faces}", flush=True)

        # Build undirected edge counts.
        edge_counts: Counter[tuple[int, int]] = Counter()
        idx = 0
        for fv in counts:
            fv = int(fv)
            if fv < 3:
                idx += fv
                continue
            face = [int(i) for i in indices[idx : idx + fv]]
            idx += fv
            for a, b in zip(face, face[1:] + face[:1]):
                if a == b:
                    continue
                e = (a, b) if a < b else (b, a)
                edge_counts[e] += 1

        boundary = [e for e, c in edge_counts.items() if c == 1]
        print(f"[Bowl][Topo] edges={len(edge_counts)} boundary_edges={len(boundary)}", flush=True)

        # Summarize boundary Z distribution (helps detect open top).
        zs = [float(p[2]) for p in pts]
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x_min = min(xs)
        x_max = max(xs)
        y_min = min(ys)
        y_max = max(ys)
        print(f"[Bowl][Topo] x_range=[{x_min:.6f}, {x_max:.6f}] (center={(0.5*(x_min+x_max)):.6f})", flush=True)
        print(f"[Bowl][Topo] y_range=[{y_min:.6f}, {y_max:.6f}] (center={(0.5*(y_min+y_max)):.6f})", flush=True)
        z_min = min(zs)
        z_max = max(zs)
        print(f"[Bowl][Topo] z_range=[{z_min:.6f}, {z_max:.6f}]", flush=True)
        if boundary:
            bz = []
            for a, b in boundary:
                bz.append(float(pts[a][2]))
                bz.append(float(pts[b][2]))
            bz_min = min(bz)
            bz_max = max(bz)
            print(f"[Bowl][Topo] boundary_z_range=[{bz_min:.6f}, {bz_max:.6f}]", flush=True)
            # Count how many boundary vertices are near the top 5% of Z.
            z_hi = z_min + 0.95 * (z_max - z_min)
            near_top = sum(1 for z in bz if z >= z_hi)
            print(f"[Bowl][Topo] boundary_vertices_near_top={near_top}/{len(bz)} (z_hi={z_hi:.6f})", flush=True)
        else:
            print("[Bowl][Topo] Mesh is watertight (no boundary).", flush=True)
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()
