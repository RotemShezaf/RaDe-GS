#!/usr/bin/env python3
"""_exp_cascade_l1.py — TEST the cascade theory: build the coarsest level by decimating
the existing subset LEVEL_1 (~92k) instead of directly from the huge L0 (1.8M-3.5M). Each
step is far less aggressive (92k->3k = 30x vs 3.5M->3k = 1166x), which may yield far fewer
slivers. Stays an exact L0 vertex subset (L6 ⊂ L1 ⊂ L0), so on-L0/geodesic stay exact.

Reports, per target, the <10deg sliver % of: DIRECT (current subset Lk, decimated from L0)
vs CASCADE (decimate subset L1 -> target). Sources locked in both.

Usage: python scripts/tosca/subdivide_mesh/_exp_cascade_l1.py --shape michael0 --targets 3000 6000
"""
from __future__ import annotations
import argparse, sys, os, glob, time, json
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)
SUB = "TrainData/TOSCA/mesh_multilevel_subset"


def slivers(V, F):
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L0 = np.linalg.norm(b - a, axis=1); L1 = np.linalg.norm(c - b, axis=1); L2 = np.linalg.norm(a - c, axis=1)
    def ang(x, y, o): return np.degrees(np.arccos(np.clip((x**2 + y**2 - o**2) / np.maximum(2*x*y, 1e-12), -1, 1)))
    mn = np.minimum.reduce([ang(L0, L2, L1), ang(L0, L1, L2), ang(L1, L2, L0)])
    return float((mn < 10).mean()*100), float((mn < 5).mean()*100), float(mn.min())


def main():
    import trimesh
    from GenerateData.tosca_mesh.mesh_levels_lib import decimate_subset_qem
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--targets", type=int, nargs="+", default=[3000, 6000])
    args = ap.parse_args()
    sd = Path(SUB) / args.shape

    l1dir = sorted(glob.glob(str(sd / "level_1_v*")))[0]
    m1 = trimesh.load(str(Path(l1dir) / "mesh.ply"), process=False)
    V1 = np.asarray(m1.vertices, float); F1 = np.asarray(m1.faces, np.int64)
    src1 = np.load(Path(l1dir) / "source_map.npz")["source_local"].astype(np.int64)
    l0sz = int(sorted(glob.glob(f"TrainData/TOSCA/mesh_multilevel/{args.shape}/level_0_v*"))[0].split("_v")[-1])
    print(f"[cascade] {args.shape} L0={l0sz:,} L1={len(V1):,} sources={len(src1)}", flush=True)

    out = {"shape": args.shape, "L0": l0sz, "L1": len(V1), "rows": []}
    for tgt in args.targets:
        # DIRECT (existing subset level decimated from L0): find the level dir with ~tgt verts
        direct = None
        for d in sorted(glob.glob(str(sd / "level_*_v*"))):
            nv = int(d.split("_v")[-1])
            if d.split("/")[-1].startswith("level_0_"):
                continue
            if abs(nv - tgt) < tgt * 0.25:
                md = trimesh.load(str(Path(d) / "mesh.ply"), process=False)
                direct = slivers(np.asarray(md.vertices, float), np.asarray(md.faces, np.int64)) + (nv,)
                break
        # CASCADE: decimate L1 -> tgt
        t = time.time()
        Vc, Fc, _ = decimate_subset_qem(V1, F1, tgt, src1, edge_flip=True, verbose=False)
        cas = slivers(Vc, Fc) + (len(Vc),)
        dt = time.time() - t
        row = {"target": tgt,
               "direct_v": direct[3] if direct else None,
               "direct_sliver10": direct[0] if direct else None,
               "direct_min_ang": direct[2] if direct else None,
               "cascade_v": cas[3], "cascade_sliver10": cas[0],
               "cascade_sliver5": cas[1], "cascade_min_ang": cas[2], "sec": round(dt, 1)}
        out["rows"].append(row)
        ds = f"{direct[0]:.2f}%(v{direct[3]})" if direct else "n/a"
        print(f"  tgt={tgt}: DIRECT-from-L0 <10deg={ds}  |  CASCADE-from-L1 "
              f"<10deg={cas[0]:.2f}% (v{cas[3]}, minAng={cas[2]:.3f}) [{dt:.0f}s]", flush=True)
    Path(f"/tmp/cascade_{args.shape}.json").write_text(json.dumps(out, indent=1))
    print(f"[cascade] {args.shape} DONE", flush=True)


if __name__ == "__main__":
    main()
