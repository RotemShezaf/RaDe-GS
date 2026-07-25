#!/usr/bin/env python
"""Benchmark fmm / vtp / mmp local geodesic methods on the v2 mesh dataset.

Task-1 of plans/plan_pipeline_bias_fixes_2026-07-14.md (user decision: measure real
timings; NO production timeout; "record + recommend" for slow/sliver levels).

For each (shape, level) it:
  * TIMES each method on a random subset of vertices (per-vertex cost, extrapolated
    to the full level) — subset keeps the sweep tractable while representative;
  * scores ACCURACY on a small source sample vs the full-mesh EXACT oracle `gdist`
    (median / max relative error, Spearman rank correlation over ring-R);
  * records the unreachable fraction (VTP's bounded-submesh limitation).

Writes a CSV + a Markdown table next to this script. Run on a compute node for
clean timings, e.g.:
    srun -c 16 --mem=32G python plans/bench/bench_local_geodesic_methods_2026-07-14.py \
        --shapes cat0,horse0,michael0 --levels 1,2,3,4,5,6,7 \
        --time_sample 3000 --acc_sample 25 --threads 16
"""
import argparse
import os
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "distance", "external", "local_geodesic"))
sys.path.insert(0, os.path.join(REPO, "distance", "external", "vtp"))
import local_geodesic as lg  # noqa: E402

DATA = os.path.join(REPO, "TrainData", "TOSCA", "mesh_multilevel_subset_cascade_ladder_rf_v2")


def load_level(shape, level):
    import glob
    import trimesh
    hits = sorted(glob.glob(os.path.join(DATA, shape, f"level_{level}_v*")))
    if not hits:
        return None
    m = trimesh.load(os.path.join(hits[0], "mesh.ply"), process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int32)


def time_method(V, F, method, subset, threads, ring, margin):
    t0 = time.perf_counter()
    r = lg.compute_ring_geodesics(V, F, ring=ring, margin=margin, n_threads=threads,
                                  method=method, vertex_subset=subset)
    dt = time.perf_counter() - t0
    n_inf = int(r["n_unreachable"])
    nnz = int(len(r["distances"]))
    return dt, n_inf, nnz


def accuracy(V, F, method, sources, threads, ring, margin, gcache):
    """Relative error + Spearman vs the EXACT full-mesh gdist oracle.
    `gcache` maps source-id -> full gdist row (computed ONCE, reused across methods)."""
    import gdist
    from scipy.stats import spearmanr
    r = lg.compute_ring_geodesics(V, F, ring=ring, margin=margin, n_threads=threads,
                                  method=method, vertex_subset=sources.astype(np.int64))
    ip, ni, d, rv = r["indptr"], r["neighbor_indices"], r["distances"], r["row_vertices"]
    rel, sp = [], []
    for row in range(len(rv)):
        s = int(rv[row]); cols = ni[ip[row]:ip[row + 1]]; dl = d[ip[row]:ip[row + 1]]
        if len(cols) < 3:
            continue
        if s not in gcache:
            gcache[s] = np.asarray(gdist.compute_gdist(V, F.astype(np.int32),
                                                       np.array([s], np.int32)))
        ex = gcache[s][cols]
        fin = np.isfinite(dl) & np.isfinite(ex) & (ex > 1e-9)
        if fin.sum() < 3:
            continue
        rel += list(np.abs(dl[fin] - ex[fin]) / ex[fin])
        sp.append(spearmanr(dl[fin], ex[fin]).correlation)
    rel = np.array(rel) if rel else np.array([np.nan])
    return float(np.median(rel)), float(np.max(rel)), float(np.nanmean(sp) if sp else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="cat0,horse0,michael0")
    ap.add_argument("--levels", default="1,2,3,4,5,6,7")
    ap.add_argument("--methods", default="fmm,mmp,vtp")
    ap.add_argument("--ring", type=int, default=3)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--time_sample", type=int, default=3000, help="verts timed per level")
    ap.add_argument("--acc_sample", type=int, default=25, help="sources scored vs gdist")
    ap.add_argument("--acc_max_v", type=int, default=60000,
                    help="skip the (expensive) full-mesh gdist accuracy oracle above this "
                         "vertex count — timing + unreachable are still reported (MMP exactness "
                         "is unit-proven; fine-level gdist would dominate wall-clock).")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__),
                                                  "bench_local_geodesic_results_2026-07-14"))
    args = ap.parse_args()

    shapes = args.shapes.split(",")
    levels = [int(x) for x in args.levels.split(",")]
    methods = args.methods.split(",")
    rng = np.random.default_rng(0)

    rows = []
    for shape in shapes:
        for lvl in levels:
          try:
            mesh = load_level(shape, lvl)
            if mesh is None:
                print(f"[skip] {shape} level_{lvl}: not found")
                continue
            V, F = mesh
            nV = len(V)
            tsub = rng.choice(nV, size=min(args.time_sample, nV), replace=False).astype(np.int64)
            asub = rng.choice(nV, size=min(args.acc_sample, nV), replace=False)
            print(f"\n=== {shape} level_{lvl}: V={nV} F={len(F)} "
                  f"(time on {len(tsub)}, acc on {len(asub)}) ===", flush=True)
            gcache = {}  # exact gdist rows shared across methods for this (shape, level)
            for meth in methods:
                dt, n_inf, nnz = time_method(V, F, meth, tsub, args.threads, args.ring, args.margin)
                per_k = dt / max(1, len(tsub)) * 1000.0     # s per 1000 verts
                full_est = per_k * nV / 1000.0              # extrapolated full-level s
                if nV <= args.acc_max_v:
                    med, mx, sp = accuracy(V, F, meth, asub, args.threads, args.ring, args.margin, gcache)
                else:
                    med, mx, sp = float("nan"), float("nan"), float("nan")  # oracle skipped (big level)
                inf_frac = n_inf / max(1, nnz)
                rows.append(dict(shape=shape, level=lvl, V=nV, method=meth,
                                 t_sample_s=round(dt, 3), s_per_1k=round(per_k, 4),
                                 full_level_est_s=round(full_est, 1),
                                 unreach_frac=round(inf_frac, 5),
                                 med_rel=med, max_rel=mx, spearman=round(sp, 4)))
                print(f"  {meth:4s}: {dt:6.2f}s/{len(tsub)}  ~{full_est:7.1f}s/level  "
                      f"unreach={inf_frac:.3%}  medRel={med:.2%} maxRel={mx:.2%} "
                      f"rho={sp:.4f}", flush=True)
          except Exception as e:  # keep the sweep + artifact alive on a bad cell
            print(f"  [error] {shape} level_{lvl}: {type(e).__name__}: {e}", flush=True)

    # write CSV + markdown
    import csv
    keys = ["shape", "level", "V", "method", "t_sample_s", "s_per_1k",
            "full_level_est_s", "unreach_frac", "med_rel", "max_rel", "spearman"]
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    with open(args.out + ".md", "w") as f:
        f.write("| shape | lvl | V | method | full-level est (s) | unreach | med rel | max rel | Spearman |\n")
        f.write("|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['shape']} | {r['level']} | {r['V']} | {r['method']} | "
                    f"{r['full_level_est_s']} | {r['unreach_frac']:.2%} | "
                    f"{r['med_rel']:.2%} | {r['max_rel']:.2%} | {r['spearman']} |\n")
    print(f"\nWrote {args.out}.csv and {args.out}.md ({len(rows)} rows)")


if __name__ == "__main__":
    main()
