#!/usr/bin/env python3
"""remesh_l0_hausdorff.py — Hausdorff between the ISOTROPICALLY-REMESHED L0 and the
ORIGINAL butterfly L0 (saved as level_0/mesh.orig.ply). Measures how far the remesh
moves the surface (should be tiny — CGAL keeps new verts on the input surface).

Symmetric: sample points on each surface, closest-point distance to the other.
Reports max / mean / p50 / p95 / p99 as % bbox-diag, both directions + combined max.

Usage:
    python scripts/tosca/subdivide_mesh/remesh_l0_hausdorff.py --shape cat0 \
        --root TrainData/TOSCA/mesh_multilevel_v2_exp_rem --n 300000
"""
from __future__ import annotations
import argparse, json, sys, os
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)


def _sample(V, F, n, rng):
    idx = rng.choice(len(F), min(n, len(F)), replace=(len(F) < n))
    Fs = F[idx]
    b = rng.random((len(Fs), 2)); flip = b.sum(1) > 1.0; b[flip] = 1.0 - b[flip]
    w = np.c_[b, 1.0 - b.sum(1)]
    return (w[:, :, None] * V[Fs]).sum(1)


def main():
    import trimesh
    from GenerateData.tosca_mesh.project_levels_onto_L0 import L0Projector
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--root", default="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2")
    ap.add_argument("--n", type=int, default=300000)
    args = ap.parse_args()

    l0 = next((Path(args.root) / args.shape).glob("level_0_v*"))
    mr = trimesh.load(str(l0 / "mesh.ply"), process=False)          # remeshed
    mb = trimesh.load(str(l0 / "mesh.orig.ply"), process=False)     # original butterfly
    Vr = np.asarray(mr.vertices, np.float64); Fr = np.asarray(mr.faces, np.int64)
    Vb = np.asarray(mb.vertices, np.float64); Fb = np.asarray(mb.faces, np.int64)
    diag = float(np.linalg.norm(Vb.max(0) - Vb.min(0)))
    rng = np.random.default_rng(0)

    # remesh -> butterfly (CGAL tree on butterfly), and butterfly -> remesh
    projB = L0Projector(Vb, Fb, verbose=False)
    _, dRB, _ = projB.project(_sample(Vr, Fr, args.n, rng))
    _, dBR, _ = trimesh.proximity.closest_point(trimesh.Trimesh(Vr, Fr, process=False),
                                                _sample(Vb, Fb, args.n, rng))
    def stats(d):
        d = np.asarray(d) / diag * 100.0
        return {"max": float(d.max()), "mean": float(d.mean()),
                "p50": float(np.percentile(d, 50)), "p95": float(np.percentile(d, 95)),
                "p99": float(np.percentile(d, 99))}
    sRB, sBR = stats(dRB), stats(dBR)
    out = {"shape": args.shape, "n_verts_butterfly": int(len(Vb)), "n_verts_remesh": int(len(Vr)),
           "densify_pct": float(len(Vr) / len(Vb) * 100 - 100), "bbox_diag": diag,
           "remesh_to_butterfly_pct": sRB, "butterfly_to_remesh_pct": sBR,
           "symmetric_hausdorff_max_pct": max(sRB["max"], sBR["max"])}
    (Path(args.root) / args.shape / "remesh_l0_hausdorff.json").write_text(json.dumps(out, indent=1))
    print(f"[remeshHaus] {args.shape:10s} V {len(Vb):,}->{len(Vr):,} (+{out['densify_pct']:.1f}%)  "
          f"R->B max={sRB['max']:.4f}% p99={sRB['p99']:.4f}% mean={sRB['mean']:.4f}%  |  "
          f"B->R max={sBR['max']:.4f}% p99={sBR['p99']:.4f}%  |  "
          f"SYMMETRIC max={out['symmetric_hausdorff_max_pct']:.4f}% bbox", flush=True)


if __name__ == "__main__":
    main()
