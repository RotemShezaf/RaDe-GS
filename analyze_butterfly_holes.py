#!/usr/bin/env python3
"""
Analyze butterfly-subdivided TOSCA meshes for:
  1. Hole statistics (boundary loops, planarity, fill viability) per shape
  2. pymeshfix repair safety check on gorilla5 and gorilla8
  3. Connected component analysis for gorilla shapes

Run with:
  /home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python analyze_butterfly_holes.py
"""
import sys
import pathlib
import numpy as np
from collections import defaultdict

from typing import Optional

TOSCA_PROCESSED = pathlib.Path("TrainData/TOSCA/processed")

SHAPES_WITH_HOLES = ["cat0", "cat2", "dog0", "david0",
                     "michael0", "victoria0", "gorilla5", "gorilla8"]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_butterfly_mesh(shape: str) -> Optional[pathlib.Path]:
    p = TOSCA_PROCESSED / shape
    candidates = sorted([
        x for x in p.glob("mesh_high_res_arc*_subdivide_butterfly_*.ply")
    ])
    if not candidates:
        return None
    # Prefer butterfly_3; fall back to butterfly_4 (wolf0)
    for c in candidates:
        if "butterfly_3" in c.name:
            return c
    return candidates[0]


def boundary_loops(faces: np.ndarray):
    """Return list of loops; each loop is an ordered list of vertex indices."""
    edge_count: dict[tuple, int] = {}
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            key = (int(min(a, b)), int(max(a, b)))
            edge_count[key] = edge_count.get(key, 0) + 1

    # adjacency for boundary-only vertices
    adj: dict[int, list[int]] = defaultdict(list)
    for (a, b), cnt in edge_count.items():
        if cnt == 1:
            adj[a].append(b)
            adj[b].append(a)

    visited: set[int] = set()
    loops = []
    for start in sorted(adj.keys()):
        if start in visited:
            continue
        loop = [start]
        visited.add(start)
        prev, cur = None, start
        while True:
            nxt = [v for v in adj[cur] if v != prev and v not in visited]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            visited.add(cur)
            loop.append(cur)
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def planarity_residual(verts: np.ndarray) -> float:
    """Max deviation from best-fit plane (SVD method)."""
    if len(verts) < 3:
        return 0.0
    c = verts.mean(axis=0)
    _, _, vt = np.linalg.svd(verts - c, full_matrices=False)
    normal = vt[-1]
    return float(np.abs((verts - c) @ normal).max())


def loop_perimeter(verts_3d: np.ndarray, loop: list[int]) -> float:
    pts = verts_3d[loop]
    return float(np.linalg.norm(np.diff(pts, axis=0, append=pts[:1]), axis=1).sum())


def mesh_bbox_diag(verts: np.ndarray) -> float:
    return float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))


# ---------------------------------------------------------------------------
# Part 1 — Hole statistics
# ---------------------------------------------------------------------------

def analyze_holes():
    import trimesh

    print("\n" + "=" * 90)
    print("PART 1 — HOLE STATISTICS ON BUTTERFLY MESHES")
    print("=" * 90)

    summary = []
    for shape in SHAPES_WITH_HOLES:
        mpath = find_butterfly_mesh(shape)
        if mpath is None:
            print(f"\n{shape}: [SKIP] no butterfly mesh found")
            continue

        m = trimesh.load(str(mpath), process=False)
        verts = np.asarray(m.vertices, dtype=np.float64)
        faces = np.asarray(m.faces, dtype=np.int32)
        bbox_d = mesh_bbox_diag(verts)

        loops = boundary_loops(faces)
        n_bnd_edges = sum(len(L) for L in loops)

        print(f"\n{shape}  [{mpath.name}]")
        print(f"  vertices={len(verts):,}  faces={len(faces):,}  "
              f"watertight={m.is_watertight}  bbox_diag={bbox_d:.2f}")
        print(f"  boundary edges={n_bnd_edges}  holes (loops)={len(loops)}")

        loop_rows = []
        for i, loop in enumerate(sorted(loops, key=len, reverse=True)):
            peri = loop_perimeter(verts, loop)
            plan = planarity_residual(verts[loop])
            plan_pct = plan / bbox_d * 100
            # Rule of thumb: fillable if < 200 edges AND planarity < 2% of bbox
            fillable = len(loop) <= 200 and plan_pct < 2.0
            flag = "OK" if fillable else "LARGE/CURVED"
            print(f"    loop[{i}]: edges={len(loop):4d}  perimeter={peri:8.2f}  "
                  f"planarity={plan:.4f} ({plan_pct:.3f}% bbox)  → {flag}")
            loop_rows.append({
                "edges": len(loop), "perimeter": peri,
                "planarity": plan, "planarity_pct": plan_pct,
                "fillable": fillable,
            })

        # Test trimesh.fill_holes
        try:
            m2 = trimesh.Trimesh(vertices=verts.copy(), faces=faces.copy(),
                                 process=False)
            filled = m2.fill_holes()
            print(f"  trimesh.fill_holes() → success={filled}, "
                  f"watertight_after={m2.is_watertight}")
        except Exception as exc:
            print(f"  trimesh.fill_holes() → EXCEPTION: {exc}")

        summary.append({
            "shape": shape, "holes": len(loops), "bnd_edges": n_bnd_edges,
            "loops": loop_rows, "bbox_diag": bbox_d,
        })

    return summary


# ---------------------------------------------------------------------------
# Part 2 — Component analysis for gorilla shapes
# ---------------------------------------------------------------------------

def analyze_gorilla_components():
    import trimesh

    print("\n" + "=" * 90)
    print("PART 2 — CONNECTED COMPONENTS FOR GORILLA BUTTERFLY MESHES")
    print("=" * 90)

    for shape in ["gorilla5", "gorilla8"]:
        mpath = find_butterfly_mesh(shape)
        if mpath is None:
            print(f"\n{shape}: no butterfly mesh"); continue

        m = trimesh.load(str(mpath), process=False)
        parts = sorted(m.split(only_watertight=False), key=lambda c: -len(c.faces))

        print(f"\n{shape}  [{mpath.name}]")
        print(f"  total vertices={len(m.vertices):,}  faces={len(m.faces):,}")
        print(f"  connected components={len(parts)}")

        main_verts = parts[0].vertices
        from scipy.spatial import cKDTree
        main_tree = cKDTree(main_verts)

        header = (f"  {'#':<4} {'faces':>8} {'verts':>8}  "
                  f"{'watertight':<11}  {'center (x,y,z)':^30}  {'min_dist_to_main':>16}")
        print(header)
        print("  " + "-" * (len(header) - 2))
        for i, part in enumerate(parts):
            c = part.vertices.mean(axis=0)
            if i == 0:
                min_d = 0.0
            else:
                dists, _ = main_tree.query(part.vertices, k=1)
                min_d = float(dists.min())
            print(f"  {i:<4} {len(part.faces):>8,} {len(part.vertices):>8,}  "
                  f"{str(part.is_watertight):<11}  "
                  f"({c[0]:8.1f},{c[1]:8.1f},{c[2]:8.1f})  "
                  f"{min_d:>16.4f}")


# ---------------------------------------------------------------------------
# Part 3 — pymeshfix repair safety check
# ---------------------------------------------------------------------------

def analyze_pymeshfix():
    print("\n" + "=" * 90)
    print("PART 3 — PYMESHFIX REPAIR SAFETY CHECK (gorilla5, gorilla8)")
    print("=" * 90)

    try:
        import pymeshfix
    except ImportError:
        print("  pymeshfix not installed — skipping")
        return

    import trimesh

    for shape in ["gorilla5", "gorilla8"]:
        mpath = find_butterfly_mesh(shape)
        if mpath is None:
            print(f"\n{shape}: no mesh"); continue

        print(f"\n{shape}  [{mpath.name}]")
        m = trimesh.load(str(mpath), process=False)
        orig_v = np.asarray(m.vertices, dtype=np.float64)
        orig_f = np.asarray(m.faces, dtype=np.int32)
        orig_parts = m.split(only_watertight=False)

        print(f"  Before: {len(orig_v):,} verts, {len(orig_f):,} faces, "
              f"{len(orig_parts)} components, watertight={m.is_watertight}")

        try:
            mf = pymeshfix.MeshFix(orig_v.copy(), orig_f.copy())
            mf.repair(verbose=False)
            rep_v, rep_f = mf.mesh
        except Exception as exc:
            print(f"  pymeshfix FAILED: {exc}")
            continue

        rep_m = trimesh.Trimesh(vertices=rep_v, faces=rep_f, process=False)
        rep_parts = rep_m.split(only_watertight=False)

        print(f"  After:  {len(rep_v):,} verts, {len(rep_f):,} faces, "
              f"{len(rep_parts)} components, watertight={rep_m.is_watertight}")

        # Geometry distortion: compare original vertices to nearest in repaired
        from scipy.spatial import cKDTree
        tree = cKDTree(rep_v)
        dists, _ = tree.query(orig_v, k=1)
        print(f"  Vertex displacement (orig → nearest repaired vertex):")
        print(f"    min={dists.min():.6f}  median={np.median(dists):.6f}  "
              f"mean={dists.mean():.6f}  max={dists.max():.6f}")
        print(f"    displaced > 0.1: {(dists > 0.1).sum():,}  "
              f"displaced > 1.0: {(dists > 1.0).sum():,}")

        # BBox sanity
        orig_bbox = orig_v.max(axis=0) - orig_v.min(axis=0)
        rep_bbox = rep_v.max(axis=0) - rep_v.min(axis=0)
        pct = np.abs(rep_bbox - orig_bbox) / (orig_bbox + 1e-10) * 100
        print(f"  BBox change: {pct[0]:.2f}% x, {pct[1]:.2f}% y, {pct[2]:.2f}% z")

        verdict = (
            rep_m.is_watertight
            and len(rep_parts) <= len(orig_parts)
            and dists.max() < 0.5
        )
        print(f"  VERDICT: {'SAFE ✓' if verdict else 'UNSAFE ✗'}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    analyze_holes()
    analyze_gorilla_components()
    analyze_pymeshfix()
    print("\nDone.")
