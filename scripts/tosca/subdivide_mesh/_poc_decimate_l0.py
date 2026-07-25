#!/usr/bin/env python3
"""_poc_decimate_l0.py — PROOF OF CONCEPT for the mesh-topology fix (Idea A).

Decimate the existing L0 directly to a coarse target with the existing subset-QEM
(curvature-aware quadric + normal-flip guard + locked sources) and MEASURE residual
SHORTCUT edges, comparing to the current on-disk butterfly level of similar size.

Shortcut metric (GT-based, build-time): for a level edge (u,v) with L0 indices
(u0,v0), |Δgeo|_lb = max_s |D0[s,u0]-D0[s,v0]| LOWER-BOUNDS the true L0-surface
distance between u and v (geodesic is 1-Lipschitz in the source). ratio =
|Δgeo|_lb / chord(u,v). ratio >> 1 ⇒ the edge spans geodesically-far points = a
decimation shortcut (the welded thin feature). On the existing butterfly level the
vertices are not an exact L0 subset, so we map each level vertex to its nearest L0
vertex for the comparison (close enough since they are on L0).

Read-only; writes nothing to the dataset. Usage:
    python scripts/tosca/subdivide_mesh/_poc_decimate_l0.py --shape cat7 --target 13000
"""
from __future__ import annotations
import argparse, sys, os, time
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)

MESH_ROOT = "TrainData/TOSCA/mesh_multilevel"


def edges_of(F):
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.sort(e, axis=1)
    return np.unique(e, axis=0)


def shortcut_stats(V, edges, l0_idx, D0, name):
    """l0_idx: (V,) L0 vertex index per level vertex. Returns ratio array + prints."""
    u, v = edges[:, 0], edges[:, 1]
    chord = np.linalg.norm(V[u] - V[v], axis=1)
    # |Δgeo|_lb = max over sources of |D0[s,u0]-D0[s,v0]|
    du = D0[:, l0_idx[u]]            # (S, E)
    dv = D0[:, l0_idx[v]]
    dgeo_lb = np.abs(du - dv).max(axis=0)   # (E,)
    ratio = dgeo_lb / np.maximum(chord, 1e-9)
    finite = np.isfinite(ratio)
    r = ratio[finite]
    med = float(np.median(r))
    for thr in (3, 5, 8, 12, 20):
        n = int((r > thr).sum())
        print(f"   [{name}] edges ratio>{thr:>2}: {n:6d} ({n/len(r)*100:.4f}%)")
    print(f"   [{name}] median={med:.3f} p99={np.percentile(r,99):.2f} "
          f"p99.9={np.percentile(r,99.9):.2f} max={r.max():.2f} "
          f"(E={len(r)}, V={len(V)})")
    return ratio


def min_angles_deg(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L0 = np.linalg.norm(b - a, axis=1); L1 = np.linalg.norm(c - b, axis=1)
    L2 = np.linalg.norm(a - c, axis=1)
    def ang(x, y, opp):
        return np.degrees(np.arccos(np.clip((x**2 + y**2 - opp**2) / np.maximum(2*x*y, 1e-12), -1, 1)))
    return np.minimum.reduce([ang(L0, L2, L1), ang(L0, L1, L2), ang(L1, L2, L0)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="cat7")
    ap.add_argument("--targets", type=int, nargs="+",
                    default=[92000, 48000, 24000, 12000, 6000, 3000])
    ap.add_argument("--no_edge_flip", action="store_true")
    args = ap.parse_args()

    import trimesh
    from GenerateData.tosca_mesh.mesh_levels_lib import decimate_subset_qem

    mroot = Path(MESH_ROOT) / args.shape
    l0_dir = next(mroot.glob("level_0_v*"))
    print(f"[poc] loading L0 {l0_dir.name} ...", flush=True)
    t0 = time.time()
    m0 = trimesh.load(str(l0_dir / "mesh.ply"), process=False)
    V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
    gz = np.load(l0_dir / "gt_geodesic.npz")
    D0 = gz["dvert"].astype(np.float64)                 # (64, V0)
    pool_l0 = gz["source_level0_indices"].astype(np.int64)
    print(f"[poc] L0 V={len(V0):,} F={len(F0):,} D0={D0.shape} sources={len(pool_l0)} "
          f"({time.time()-t0:.1f}s)", flush=True)

    rows = []
    for tgt in args.targets:
        print(f"\n[poc] ===== target ~{tgt:,} =====", flush=True)
        t0 = time.time()
        Vd, Fd, to0 = decimate_subset_qem(V0, F0, tgt, pool_l0,
                                          edge_flip=not args.no_edge_flip, verbose=True)
        dt = time.time() - t0
        surv = int(np.isin(pool_l0, to0).sum())
        ed = edges_of(Fd)
        r = shortcut_stats(Vd, ed, to0, D0, f"decl0_{tgt}")
        ang = min_angles_deg(Vd, Fd)
        n_sc8 = int((r > 8).sum()); n_sc20 = int((r > 20).sum())
        rows.append((tgt, len(Vd), len(Fd), surv, n_sc8, n_sc20, float(r.max()),
                     float((ang < 10).mean() * 100), float(ang.min()), dt))
        print(f"   slivers <10deg={ (ang<10).mean()*100:.2f}%  min_ang={ang.min():.3f}  "
              f"src_survived={surv}/{len(pool_l0)}  time={dt:.1f}s", flush=True)

    print(f"\n[poc] ===== LADDER SUMMARY {args.shape} =====")
    print(f"{'target':>8} {'V':>8} {'F':>8} {'srcOK':>6} {'sc>8':>5} {'sc>20':>6} "
          f"{'maxR':>7} {'<10deg%':>8} {'minAng':>7} {'sec':>6}")
    for (tgt, nv, nf, surv, s8, s20, mr, sl, ma, dt) in rows:
        print(f"{tgt:>8} {nv:>8} {nf:>8} {surv:>6} {s8:>5} {s20:>6} {mr:>7.2f} "
              f"{sl:>8.2f} {ma:>7.3f} {dt:>6.1f}")
    print(f"\n[poc] total shortcut edges (ratio>20) across ladder: "
          f"{sum(r[5] for r in rows)}  (Idea A success = 0)")


if __name__ == "__main__":
    main()
