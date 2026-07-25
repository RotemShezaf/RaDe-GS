#!/usr/bin/env python3
"""_exp_substeps_fingers.py — does adding intermediate DECIMATION sub-steps between L0
and level_1 reduce distortion at thin features (fingers/legs)?

The cascade decimates L0->L1 in ONE big step (e.g. 3.36M->92k = 36x). Hypothesis: that
single jump distorts thin features; sub-stepping it (3.36M->...->92k, each with an
edge-flip cleanup) preserves them better. We measure the surface error specifically at
the FINGER/EXTREMITY region (top-curvature L0 vertices), at L1 and after cascading to 3k.

Read-only. Usage:
    python scripts/tosca/subdivide_mesh/_exp_substeps_fingers.py --shape michael0
"""
from __future__ import annotations
import argparse, sys, os, glob, time
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)


def slivers(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L0 = np.linalg.norm(b - a, axis=1); L1 = np.linalg.norm(c - b, axis=1); L2 = np.linalg.norm(a - c, axis=1)
    def ang(x, y, o): return np.degrees(np.arccos(np.clip((x**2+y**2-o**2)/np.maximum(2*x*y, 1e-12), -1, 1)))
    return float((np.minimum.reduce([ang(L0, L2, L1), ang(L0, L1, L2), ang(L1, L2, L0)]) < 10).mean()*100)


def cascade_decimate(V0, F0, target, sources, substeps, decimate_subset_qem):
    """Decimate V0 -> ~target through ``substeps`` intermediate geometric targets, each
    a half-edge collapse + edge-flip cleanup (sources locked). Returns (V,F,to0)."""
    n0 = len(V0)
    if substeps <= 0 or target >= n0:
        return decimate_subset_qem(V0, F0, target, sources, edge_flip=True, verbose=False)
    tgts = np.round(np.geomspace(n0, target, substeps + 2)[1:]).astype(int)
    V, F = V0, F0
    to0 = np.arange(n0, dtype=np.int64)
    src = np.asarray(sources, np.int64)
    for t in tgts:
        Vn, Fn, tn = decimate_subset_qem(V, F, int(t), src, edge_flip=True, verbose=False)
        to0 = to0[tn]
        inv = -np.ones(n0, np.int64); inv[to0] = np.arange(len(to0))
        src = inv[np.asarray(sources, np.int64)]
        V, F = Vn, Fn
    return V, F, to0


def main():
    import trimesh
    from scipy.spatial import cKDTree
    from GenerateData.tosca_mesh.mesh_levels_lib import decimate_subset_qem
    from GenerateData.tosca_mesh.decimate_l0_lib import high_curvature_l0
    from GenerateData.tosca_mesh.project_levels_onto_L0 import L0Projector
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="michael0")
    ap.add_argument("--finger_frac", type=float, default=0.02, help="top-curvature frac = 'fingers'")
    args = ap.parse_args()

    l0 = sorted(glob.glob(f"TrainData/TOSCA/mesh_multilevel/{args.shape}/level_0_v*"))[0]
    m0 = trimesh.load(l0+"/mesh.ply", process=False)
    V0 = np.asarray(m0.vertices, float); F0 = np.asarray(m0.faces, np.int64)
    diag = float(np.linalg.norm(V0.max(0)-V0.min(0)))
    pool = np.load(l0+"/gt_geodesic.npz")["source_level0_indices"].astype(np.int64)
    # FINGER region = top-curvature L0 verts (proxy for extremities/thin features)
    fingers = high_curvature_l0(V0, F0, int(len(V0)*args.finger_frac))
    Vf = V0[fingers]
    print(f"[fingers] {args.shape} L0={len(V0):,} finger_verts={len(fingers):,} (top {args.finger_frac*100:.0f}% curvature)", flush=True)

    def finger_err(V, F):
        """max & mean distance from the L0 finger verts to the decimated SURFACE (% diag)."""
        _, d, _ = trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), Vf)
        return d.max()/diag*100, d.mean()/diag*100

    print(f"\n{'build':>16} {'V':>7} {'<10deg%':>8} {'fingerHaus_max%':>15} {'fingerHaus_mean%':>16} {'sec':>5}")
    for name, ss in [("direct_1step", 0), ("substep_2", 2), ("substep_3", 3), ("substep_5", 5)]:
        t = time.time()
        V, F, to0 = cascade_decimate(V0, F0, 92000, pool, ss, decimate_subset_qem)
        fmax, fmean = finger_err(V, F)
        print(f"{name:>16} {len(V):>7} {slivers(V,F):>8.2f} {fmax:>15.4f} {fmean:>16.4f} {time.time()-t:>5.0f}", flush=True)
        # cascade this L1 down to 3k (gentle) and re-measure fingers at 3k
        Vc, Fc = _cascade_to_3k(V, F, to0, pool, V0, decimate_subset_qem)
        f3max, f3mean = finger_err(Vc, Fc)
        print(f"{'  -> 3k':>16} {len(Vc):>7} {slivers(Vc,Fc):>8.2f} {f3max:>15.4f} {f3mean:>16.4f}", flush=True)


def _inv(to0, n0):
    inv = -np.ones(n0, np.int64); inv[to0] = np.arange(len(to0)); return inv


def _cascade_to_3k(V1, F1, to0_1, pool, V0, decimate_subset_qem):
    """cascade L1 -> 48k->24k->12k->6k->3k (gentle), sources locked."""
    n0 = len(V0)
    V, F, to0 = V1, F1, to0_1
    for t in (48000, 24000, 12000, 6000, 3000):
        inv = -np.ones(n0, np.int64); inv[to0] = np.arange(len(to0))
        src = inv[pool]
        Vn, Fn, tn = decimate_subset_qem(V, F, t, src, edge_flip=True, verbose=False)
        to0 = to0[tn]; V, F = Vn, Fn
    return V, F


if __name__ == "__main__":
    main()
