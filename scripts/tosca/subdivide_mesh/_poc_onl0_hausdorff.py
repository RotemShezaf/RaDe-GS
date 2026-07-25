#!/usr/bin/env python3
"""_poc_onl0_hausdorff.py — verify the decimate_l0 (subset-QEM) output lies ON L0
and measure the symmetric surface Hausdorff distance to L0.

Checks, for a decimated level built from the shape's existing L0:
  1. ON-L0 (vertices): max ||vertex - nearest L0 vertex||  (exact subset => ~0)
  2. ON-L0 (vertex->L0 surface): closest-point distance via CGAL AABB tree (==0 too)
  3. Hausdorff level-SURFACE -> L0 surface: sample points on level faces, project to
     L0 (how far the coarse flat triangles cut across L0 curvature)
  4. Hausdorff L0 -> level SURFACE: sample L0 vertices, closest point on the level mesh
All distances reported in absolute units AND as % of the L0 bbox diagonal.

Read-only. Usage:
    python scripts/tosca/subdivide_mesh/_poc_onl0_hausdorff.py --shape cat7 --target 12000
"""
from __future__ import annotations
import argparse, sys, os, time
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)
MESH_ROOT = "TrainData/TOSCA/mesh_multilevel"


def sample_face_points(V, F, n_per_face=2, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.random((len(F), n_per_face, 2))
    flip = b.sum(2) > 1.0
    b[flip] = 1.0 - b[flip]
    w = np.concatenate([b, (1.0 - b.sum(2))[..., None]], axis=2)  # (F,n,3)
    tv = V[F]                                                     # (F,3,3)
    pts = np.einsum("fnk,fkd->fnd", w, tv).reshape(-1, 3)
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="cat7")
    ap.add_argument("--target", type=int, default=12000)
    ap.add_argument("--sample", type=int, default=60000, help="L0 vertices to sample for L0->level")
    args = ap.parse_args()

    import trimesh
    from scipy.spatial import cKDTree
    from GenerateData.tosca_mesh.mesh_levels_lib import decimate_subset_qem
    from GenerateData.tosca_mesh.project_levels_onto_L0 import L0Projector

    mroot = Path(MESH_ROOT) / args.shape
    l0_dir = next(mroot.glob("level_0_v*"))
    m0 = trimesh.load(str(l0_dir / "mesh.ply"), process=False)
    V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    pool = np.load(l0_dir / "gt_geodesic.npz")["source_level0_indices"].astype(np.int64)
    print(f"[onl0] {args.shape} L0 V={len(V0):,} bbox_diag={diag:.3f}", flush=True)

    t0 = time.time()
    Vd, Fd, to0 = decimate_subset_qem(V0, F0, args.target, pool, edge_flip=True, verbose=True)
    print(f"[onl0] decimated to V={len(Vd):,} ({time.time()-t0:.1f}s)", flush=True)

    # 1. vertex -> nearest L0 vertex
    dvv, _ = cKDTree(V0).query(Vd, k=1)
    print(f"\n1. ON-L0 vertex->L0-vertex:  max={dvv.max():.3e} ({dvv.max()/diag*100:.5f}% diag)  "
          f"mean={dvv.mean():.3e}   [exact subset => ~0]")

    # CGAL projector for vertex/surface -> L0 surface
    proj = L0Projector(V0, F0, verbose=False)
    _, dv_surf, _ = proj.project(Vd)
    print(f"2. ON-L0 vertex->L0-surface: max={dv_surf.max():.3e} ({dv_surf.max()/diag*100:.5f}% diag)  "
          f"mean={dv_surf.mean():.3e}")

    # 3. level SURFACE -> L0 surface (sample points on level faces)
    fp = sample_face_points(Vd, Fd, n_per_face=2)
    _, dfs, _ = proj.project(fp)
    print(f"3. Hausdorff level-surface->L0: max={dfs.max():.3e} ({dfs.max()/diag*100:.4f}% diag)  "
          f"mean={dfs.mean():.3e} ({dfs.mean()/diag*100:.4f}% diag)")

    # 4. L0 -> level SURFACE (sample L0 verts, closest point on level mesh)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(V0), min(args.sample, len(V0)), replace=False)
    lm = trimesh.Trimesh(Vd, Fd, process=False)
    _, dl0, _ = trimesh.proximity.closest_point(lm, V0[idx])
    print(f"4. Hausdorff L0->level-surface: max={dl0.max():.3e} ({dl0.max()/diag*100:.4f}% diag)  "
          f"mean={dl0.mean():.3e} ({dl0.mean()/diag*100:.4f}% diag)")

    haus = max(dfs.max(), dl0.max())
    print(f"\n[onl0] SYMMETRIC surface Hausdorff ~ {haus:.3e} ({haus/diag*100:.4f}% bbox diag)")
    print(f"[onl0] ALL VERTICES ON L0: {'YES' if dvv.max()/diag < 1e-6 else 'NO'} "
          f"(max vertex offset {dvv.max()/diag*100:.6f}% diag)")


if __name__ == "__main__":
    main()
