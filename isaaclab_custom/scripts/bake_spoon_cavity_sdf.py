#!/usr/bin/env python
"""Bake a node-based signed distance field (SDF) grid for a watertight spoon-cavity proxy mesh.

This is intended for RM65 feed particle counting (method-3): create a *closed* cavity volume proxy USD mesh,
bake an SDF once, then count particles by fast SDF lookup at runtime.

Outputs an .npz containing:
  - sdf: float32 array [nx, ny, nz] (signed distance in meters; negative means inside)
  - origin: float32 [3] (position of sdf[0,0,0] in tool-local frame)
  - voxel_size: float32 [3] (spacing along x/y/z)
  - bounds: float32 [3,2] (min/max along x/y/z)

Run with IsaacLab python so pxr + warp are available:
  ./isaaclab.sh -p scripts/bake_spoon_cavity_sdf.py --usd <cavity.usd> \\
    --prim /Spoon/geometry/cavity_volume --out <out.npz>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bake SDF grid for spoon cavity volume proxy mesh (USD).")
    parser.add_argument(
        "--usd",
        type=str,
        default="source/isaaclab_assets/data/props/spoon_ladle/spoon_cavity_volume.usd",
        help=(
            "USD file containing the cavity proxy mesh. If omitted, uses the default tool-frame proxy. "
            "If you export as .usda, the script will also try it."
        ),
    )
    parser.add_argument(
        "--prim",
        type=str,
        default="/Spoon/geometry/cavity_volume",
        help="Prim path to the cavity proxy mesh inside the USD.",
    )
    parser.add_argument(
        "--apply-xform",
        action="store_true",
        help="Apply the prim's local-to-world xform to mesh points before baking (useful when the DCC export "
        "has non-identity Xform ops above the Mesh).",
    )
    parser.add_argument("--out", type=str, required=True, help="Output .npz path.")
    parser.add_argument("--res", type=int, default=64, help="Uniform grid resolution along x/y/z (>=2).")
    parser.add_argument("--pad", type=float, default=0.002, help="Padding added to mesh bounds (meters).")
    parser.add_argument(
        "--max-dist",
        type=float,
        default=0.25,
        help="Max distance used by warp mesh_query_point (meters). Should exceed pad and expected query distance.",
    )
    parser.add_argument(
        "--allow-non-watertight",
        action="store_true",
        help="Allow baking even if the input mesh is not watertight (NOT recommended; SDF sign may be invalid).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Warp device: 'cuda' or 'cpu'.",
    )
    return parser.parse_args()


def _triangulate_face_indices(face_counts: list[int], face_indices: list[int]) -> np.ndarray:
    """Return (T,3) triangle indices via fan triangulation when needed."""
    tris: list[tuple[int, int, int]] = []
    cursor = 0
    for n in face_counts:
        n_i = int(n)
        if n_i < 3:
            cursor += n_i
            continue
        vs = face_indices[cursor : cursor + n_i]
        cursor += n_i
        if n_i == 3:
            tris.append((int(vs[0]), int(vs[1]), int(vs[2])))
        else:
            v0 = int(vs[0])
            for k in range(1, n_i - 1):
                tris.append((v0, int(vs[k]), int(vs[k + 1])))
    if not tris:
        return np.zeros((0, 3), dtype=np.int32)
    return np.asarray(tris, dtype=np.int32)


def _watertight_edge_stats(tris: np.ndarray) -> tuple[int, int, int, int]:
    """Return (num_edges, boundary_edges, nonmanifold_edges, max_edge_multiplicity)."""
    if tris.size == 0:
        return 0, 0, 0, 0
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    edges = np.sort(edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    boundary = int(np.sum(counts == 1))
    nonmanifold = int(np.sum(counts > 2))
    max_mult = int(counts.max()) if counts.size else 0
    return int(counts.size), boundary, nonmanifold, max_mult


def _check_watertight_or_raise(tris: np.ndarray, *, allow_non_watertight: bool) -> None:
    degenerate = int(
        np.sum((tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 2] == tris[:, 0]))
        if tris.size
        else 0
    )
    num_edges, boundary, nonmanifold, max_mult = _watertight_edge_stats(tris)
    ok = (degenerate == 0) and (boundary == 0) and (nonmanifold == 0)
    if ok:
        return
    msg = (
        "[SDF][WARN] cavity proxy mesh is not a clean watertight manifold. "
        f"degenerate_tris={degenerate} edges={num_edges} boundary_edges={boundary} "
        f"nonmanifold_edges={nonmanifold} max_edge_multiplicity={max_mult}."
    )
    if allow_non_watertight:
        print(msg, file=sys.stderr, flush=True)
        print(
            "[SDF][WARN] Continuing because --allow-non-watertight is set. "
            "Expect incorrect inside/outside sign if the mesh is open.",
            file=sys.stderr,
            flush=True,
        )
        return
    raise RuntimeError(
        msg
        + " Fix the mesh (close holes / remove non-manifold edges) or pass --allow-non-watertight to continue."
    )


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
    raise FileNotFoundError(f"USD not found. Tried: {tried}")


def main() -> None:
    args = parse_args()
    usd_path = _resolve_existing_usd_path(args.usd)
    out_path = Path(args.out).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.res < 2:
        raise ValueError("--res must be >= 2")
    if args.max_dist <= 0.0:
        raise ValueError("--max-dist must be > 0")

    # Start Isaac Sim (Kit) so pxr bindings are available.
    ROOT = Path(__file__).resolve().parents[1]
    SOURCE_DIR = ROOT / "source"
    for pkg_root in ("isaaclab", "isaaclab_tasks", "isaaclab_assets", "isaaclab_rl"):
        pkg_path = SOURCE_DIR / pkg_root
        if pkg_path.exists():
            sys.path.insert(0, str(pkg_path))
    from isaaclab.app import AppLauncher

    simulation_app = AppLauncher(headless=True, enable_cameras=False).app

    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD: {usd_path}")
    prim = stage.GetPrimAtPath(args.prim)
    if prim is None or not prim.IsValid():
        raise RuntimeError(f"Missing prim '{args.prim}' in {usd_path}")
    mesh = UsdGeom.Mesh(prim)
    if mesh is None:
        raise RuntimeError(f"Prim '{args.prim}' is not a UsdGeom.Mesh: {usd_path}")

    pts = mesh.GetPointsAttr().Get()
    if not pts:
        raise RuntimeError(f"Mesh has no points: {args.prim}")
    if args.apply_xform:
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        xform = xform_cache.GetLocalToWorldTransform(prim)
        pts_w = [xform.Transform(p) for p in pts]
        points = np.asarray([[p[0], p[1], p[2]] for p in pts_w], dtype=np.float32)
    else:
        points = np.asarray([[p[0], p[1], p[2]] for p in pts], dtype=np.float32)

    face_counts = mesh.GetFaceVertexCountsAttr().Get() or []
    face_indices = mesh.GetFaceVertexIndicesAttr().Get() or []
    if not face_counts or not face_indices:
        raise RuntimeError(f"Mesh has no faces: {args.prim}")
    tris = _triangulate_face_indices([int(x) for x in face_counts], [int(x) for x in face_indices])
    if tris.shape[0] == 0:
        raise RuntimeError(f"Mesh triangulation produced 0 triangles: {args.prim}")

    _check_watertight_or_raise(tris, allow_non_watertight=bool(args.allow_non_watertight))

    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    pad = float(args.pad)
    mins = mins - pad
    maxs = maxs + pad
    bounds = np.stack([mins, maxs], axis=1).astype(np.float32)  # [3,2]

    nx = ny = nz = int(args.res)
    xs = np.linspace(float(mins[0]), float(maxs[0]), nx, dtype=np.float32)
    ys = np.linspace(float(mins[1]), float(maxs[1]), ny, dtype=np.float32)
    zs = np.linspace(float(mins[2]), float(maxs[2]), nz, dtype=np.float32)
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    dz = float(zs[1] - zs[0])

    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    queries_np = np.stack([X, Y, Z], axis=-1).reshape(-1, 3).astype(np.float32)

    import warp as wp

    wp.init()
    device = str(args.device).strip().lower()
    if device not in ("cuda", "cpu"):
        raise ValueError("--device must be 'cuda' or 'cpu'")

    @wp.func
    def mesh_sdf(mesh_id: wp.uint64, point: wp.vec3, max_dist: float):
        face_index = int(0)
        face_u = float(0.0)
        face_v = float(0.0)
        sign = float(0.0)
        hit = wp.mesh_query_point(mesh_id, point, max_dist, sign, face_index, face_u, face_v)
        if hit:
            closest = wp.mesh_eval_position(mesh_id, face_index, face_u, face_v)
            return wp.length(point - closest) * sign
        return max_dist

    @wp.kernel
    def eval_sdf(
        mesh_id: wp.uint64,
        queries: wp.array(dtype=wp.vec3),
        out: wp.array(dtype=wp.float32),
        max_dist: float,
    ):
        tid = wp.tid()
        out[tid] = mesh_sdf(mesh_id, queries[tid], max_dist)

    wp_mesh = wp.Mesh(
        points=wp.array(points, dtype=wp.vec3, device=device),
        indices=wp.array(tris.reshape(-1), dtype=wp.int32, device=device),
    )
    queries = wp.array(queries_np, dtype=wp.vec3, device=device)
    out = wp.zeros((queries_np.shape[0],), dtype=wp.float32, device=device)
    wp.launch(
        kernel=eval_sdf,
        dim=queries_np.shape[0],
        inputs=[wp_mesh.id, queries, out, float(args.max_dist)],
        device=device,
    )
    import torch

    sdf_flat = wp.to_torch(out).detach().to(device="cpu").to(dtype=torch.float32).numpy().astype(np.float32)
    sdf = sdf_flat.reshape(nx, ny, nz)

    origin = mins.astype(np.float32)
    voxel_size = np.asarray([dx, dy, dz], dtype=np.float32)

    neg_frac = float(np.mean(sdf < 0.0))
    # NOTE: stdout is often suppressed after Kit (AppLauncher) starts; use stderr for user-facing output.
    print(
        f"[SDF] grid={sdf.shape} origin={tuple(origin)} voxel={tuple(voxel_size)} neg_frac={neg_frac:.4f}",
        file=sys.stderr,
        flush=True,
    )
    print(
        f"[SDF] min={float(sdf.min()):.6f} max={float(sdf.max()):.6f} out={out_path}",
        file=sys.stderr,
        flush=True,
    )

    np.savez_compressed(
        str(out_path),
        sdf=sdf,
        origin=origin,
        voxel_size=voxel_size,
        bounds=bounds,
    )
    try:
        simulation_app.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
