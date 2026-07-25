#!/usr/bin/env python3
"""Heat-method-only benchmark on cat0/u17 single source.

Skips gdist (slow). Loads mesh + MMP partial for src_g=10314, runs:
  - igl.heat_geodesics_precompute
  - igl.heat_geodesics_solve (single source)
Reports timing + accuracy vs MMP at non-sentinel gaussian cells.
"""
from __future__ import annotations
import os, time, sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
BASE = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
OUT = ROOT / "scripts/tosca/subdivide/geodesic/_bench_heat_only.log"


def log(msg, fp):
    s = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(s, flush=True); fp.write(s + "\n"); fp.flush()


def main():
    with OUT.open("w") as fp:
        log(f"pid={os.getpid()}", fp)
        t0 = time.time()
        m = np.load(BASE / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz")
        v = m["vertices"].astype(np.float64)
        f = m["faces"].astype(np.int32)
        gvi = m["gaussian_vertex_indices"]
        log(f"mesh loaded V={len(v)} T={len(f)} G={len(gvi)} in {time.time()-t0:.1f}s", fp)

        src_g = 10314
        partial = None
        for pf in sorted((BASE / "geodesic_distance_mmp_debug/gt_partial").glob("sources_batch_*.npz")):
            d = np.load(pf)
            if int(d["source_gaussian_indices"][0]) == src_g:
                partial = d; break
        mmp_d = partial["geodesic_distances"][0]
        src_v = int(gvi[src_g])
        mx = mmp_d.max()
        cnt_mx = int((np.abs(mmp_d - mx) < 1e-3).sum())
        sent_mask = (np.abs(mmp_d - mx) < 1e-3) if cnt_mx >= 5 else np.zeros_like(mmp_d, dtype=bool)
        log(f"src_g={src_g} src_v={src_v} sentinel_max={mx:.4g} n_at_max={cnt_mx} n_sentinel={int(sent_mask.sum())}", fp)

        import igl
        log("[heat] precompute starting", fp)
        t0 = time.time()
        data = igl.HeatGeodesicsData()
        igl.heat_geodesics_precompute(v, f, data)
        log(f"[heat] precompute done in {time.time()-t0:.1f}s", fp)

        log("[heat] solve(1 src) starting", fp)
        t0 = time.time()
        d_all = igl.heat_geodesics_solve(data, np.array([src_v], dtype=np.int32))
        log(f"[heat] solve done in {time.time()-t0:.1f}s shape={d_all.shape} min={d_all.min():.4f} max={d_all.max():.4f}", fp)

        d_g = d_all[gvi]
        # Accuracy on non-sentinel gaussian cells
        ns = ~sent_mask
        diff = np.abs(d_g[ns] - mmp_d[ns])
        rel = diff / np.maximum(mmp_d[ns], 1e-6)
        log(f"[heat] vs MMP non-sentinel: max|diff|={diff.max():.4g} mean={diff.mean():.4g} median={np.median(diff):.4g} max_rel={rel.max():.4g} mean_rel={rel.mean():.4g} p95_rel={np.percentile(rel,95):.4g} p99_rel={np.percentile(rel,99):.4g}", fp)
        if sent_mask.any():
            sv = d_g[sent_mask]
            log(f"[heat] at sentinel cells (n={int(sent_mask.sum())}): heat range [{sv.min():.4g}, {sv.max():.4g}] median={np.median(sv):.4g}", fp)

        # Solve 3 more sources to test per-source cost after precompute
        log("[heat] solving 5 additional sources (timing per solve)", fp)
        rng = np.random.default_rng(0)
        extra_srcs = rng.choice(len(v), size=5, replace=False).astype(np.int32)
        for s in extra_srcs:
            t0 = time.time()
            _ = igl.heat_geodesics_solve(data, np.array([int(s)], dtype=np.int32))
            log(f"  [heat] src={int(s)} solve in {time.time()-t0:.2f}s", fp)

        log("DONE", fp)


if __name__ == "__main__":
    main()
