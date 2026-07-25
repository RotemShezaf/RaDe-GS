#!/usr/bin/env python
"""Scan slivers on every TOSCA sweep mesh (read-only).

Reports per-sweep: V, T, n_gauss, L_median, min_angle, %<0.1deg, %<1deg, %<5deg,
n_slivers_by_factor (1e-5).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np

def stats_for_mesh(V, F):
    p0,p1,p2 = V[F[:,0]], V[F[:,1]], V[F[:,2]]
    e0 = p2-p1; e1 = p0-p2; e2 = p1-p0
    cross = np.cross(e2,-e1)
    areas = 0.5*np.linalg.norm(cross,axis=1)
    l0 = np.linalg.norm(e0,axis=1); l1 = np.linalg.norm(e1,axis=1); l2 = np.linalg.norm(e2,axis=1)
    L = float(np.median(np.concatenate([l0,l1,l2])))
    # min angle per triangle via law of cosines
    def ang(a,b,c):
        with np.errstate(invalid="ignore", divide="ignore"):
            cosA = (b*b + c*c - a*a) / (2*b*c)
        cosA = np.clip(cosA, -1.0, 1.0)
        return np.degrees(np.arccos(cosA))
    A0 = ang(l0,l1,l2); A1 = ang(l1,l2,l0); A2 = ang(l2,l0,l1)
    min_ang = np.minimum(np.minimum(A0,A1),A2)
    longest = np.maximum(np.maximum(l0, l1), l2)
    with np.errstate(divide="ignore", invalid="ignore"):
        sh = np.where(longest>0, 2.0*areas/longest, 0.0)
    a_th = (L*1e-5)**2; h_th = L*1e-5
    n_sliv = int(((areas<a_th) | (sh<h_th)).sum())
    T = len(F)
    return {
        "V": int(len(V)), "T": int(T),
        "L_median": L,
        "min_angle_deg": float(min_ang.min()),
        "pct_lt_0p1": float((min_ang<0.1).mean()*100),
        "pct_lt_1":   float((min_ang<1.0).mean()*100),
        "pct_lt_5":   float((min_ang<5.0).mean()*100),
        "n_sliver_1e-5": n_sliv,
        "pct_sliver_1e-5": n_sliv/T*100,
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    root = Path(args.root)
    sweeps = sorted({p.parents[2] for p in root.glob("*/high_res_subdivide_butterfly_3/light_0/sweep_*/geodesic_distance/embedded_mesh/geodesic_mesh_data.npz")})
    print(f"found {len(sweeps)} sweeps")
    rows = []
    t0 = time.time()
    for i, sw in enumerate(sweeps):
        npz = sw / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"
        try:
            t1 = time.time()
            z = np.load(npz, allow_pickle=True)
            V = z["vertices"]; F = z["faces"].astype(np.int64)
            n_gauss = int(z["gaussian_vertex_indices"].size)
            s = stats_for_mesh(V, F)
            s["sweep"] = str(sw.relative_to(root))
            s["n_gauss"] = n_gauss
            s["load_s"] = round(time.time()-t1, 1)
            rows.append(s)
            print(f"[{i+1:2d}/{len(sweeps)}] {s['sweep']:60s} V={s['V']:>8d} T={s['T']:>8d} "
                  f"min_ang={s['min_angle_deg']:7.3f} <1deg={s['pct_lt_1']:6.3f}% "
                  f"sliv={s['n_sliver_1e-5']:>7d} ({s['pct_sliver_1e-5']:.3f}%)")
        except Exception as e:
            print(f"[{i+1:2d}/{len(sweeps)}] {sw} FAIL: {e}", file=sys.stderr)
            rows.append({"sweep": str(sw.relative_to(root)), "error": str(e)})
    print(f"total {time.time()-t0:.1f}s")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.json_out}")

if __name__ == "__main__":
    main()
