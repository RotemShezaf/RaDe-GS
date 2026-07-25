#!/usr/bin/env python3
"""Bench `gdist` (exact MMP), `igl.exact_geodesic` (MMP), and `igl.heat_geodesics`.

For cat0/u17 (V=2M) on ONE source. Report:
  - elapsed time
  - count of unreachable / sentinel-like values
  - on sentinel positions (from existing MMP partial), the new distance
  - on non-sentinel positions, the max abs diff vs existing MMP (so we can judge
    whether heat method is "good enough" per user Q2)

Saves to <out>.log with per-step flush.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
BASE = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
OUT = ROOT / "scripts/tosca/subdivide/geodesic/_bench_alt_libs.log"


def log(msg, fp):
    s = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(s, flush=True)
    fp.write(s + "\n"); fp.flush()


def load_mesh_and_one_source():
    m = np.load(BASE / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz")
    v = m["vertices"].astype(np.float64)
    f = m["faces"].astype(np.int32)
    gvi = m["gaussian_vertex_indices"]

    # Pick same source as before
    src_g = 10314
    # Find the matching partial file
    partial = None
    for pf in sorted((BASE / "geodesic_distance_mmp_debug/gt_partial").glob("sources_batch_*.npz")):
        d = np.load(pf)
        if int(d["source_gaussian_indices"][0]) == src_g:
            partial = d
            break
    if partial is None:
        raise RuntimeError(f"no partial for src_g={src_g}")
    mmp_d_at_gauss = partial["geodesic_distances"][0]   # [G] distances at gaussian verts
    src_v = int(gvi[src_g])

    # Sentinel detection (same rule)
    mx = mmp_d_at_gauss.max()
    cnt_at_max = int((np.abs(mmp_d_at_gauss - mx) < 1e-3).sum())
    sentinel_g_mask = (np.abs(mmp_d_at_gauss - mx) < 1e-3) if cnt_at_max >= 5 else np.zeros_like(mmp_d_at_gauss, dtype=bool)
    return v, f, gvi, src_g, src_v, mmp_d_at_gauss, sentinel_g_mask, float(mx), cnt_at_max


def bench_gdist(v, f, src_v, mmp_d_at_gauss, sent_mask, gvi, fp):
    import gdist
    log(f"[gdist] starting compute_gdist(1 src=mesh_v={src_v})", fp)
    t0 = time.time()
    # target_indices=None → all targets
    d = gdist.compute_gdist(
        v.astype(np.float64),
        f.astype(np.int32),
        source_indices=np.array([src_v], dtype=np.int32),
    )
    elapsed = time.time() - t0
    n_inf = int(np.isinf(d).sum())
    n_huge = int((d >= 1e6).sum())
    log(f"[gdist] DONE in {elapsed:.1f}s  shape={d.shape}  min={d.min():.4f} max={d.max():.4f}  n_inf={n_inf} n_huge={n_huge}", fp)

    # at gaussian verts
    gd_at_gauss = d[gvi]
    # at sentinel positions, what does gdist say?
    if sent_mask.any():
        sent_vals_mmp = mmp_d_at_gauss[sent_mask]
        sent_vals_gdist = gd_at_gauss[sent_mask]
        log(f"[gdist] sentinel cells: n={int(sent_mask.sum())}  MMP_val(sentinel)~{sent_vals_mmp.mean():.4g}  gdist range=[{sent_vals_gdist.min():.4g}, {sent_vals_gdist.max():.4g}] median={np.median(sent_vals_gdist):.4g} n_finite={int(np.isfinite(sent_vals_gdist).sum())}", fp)
    # at NON-sentinel positions: max abs diff vs MMP
    nonsent = ~sent_mask
    diff = np.abs(gd_at_gauss[nonsent] - mmp_d_at_gauss[nonsent])
    log(f"[gdist] vs MMP on non-sentinel: max|diff|={diff.max():.4g}  mean={diff.mean():.4g}  median={np.median(diff):.4g}", fp)
    return elapsed, gd_at_gauss


def bench_heat(v, f, src_v, mmp_d_at_gauss, sent_mask, gvi, fp):
    import igl
    log(f"[heat] starting heat_geodesics_precompute (one-time)", fp)
    t0 = time.time()
    data = igl.HeatGeodesicsData()
    igl.heat_geodesics_precompute(v.astype(np.float64), f.astype(np.int32), data)
    pre_t = time.time() - t0
    log(f"[heat] precompute done in {pre_t:.1f}s", fp)

    log(f"[heat] starting heat_geodesics_solve (1 src)", fp)
    t0 = time.time()
    gamma = np.array([src_v], dtype=np.int32)
    d = igl.heat_geodesics_solve(data, gamma)
    solve_t = time.time() - t0
    log(f"[heat] solve done in {solve_t:.1f}s  shape={d.shape}  min={d.min():.4f} max={d.max():.4f}", fp)

    hm_at_gauss = d[gvi]
    if sent_mask.any():
        sent_vals_hm = hm_at_gauss[sent_mask]
        log(f"[heat] sentinel cells: n={int(sent_mask.sum())}  heat range=[{sent_vals_hm.min():.4g}, {sent_vals_hm.max():.4g}] median={np.median(sent_vals_hm):.4g}", fp)
    nonsent = ~sent_mask
    diff = np.abs(hm_at_gauss[nonsent] - mmp_d_at_gauss[nonsent])
    rel = diff / np.maximum(mmp_d_at_gauss[nonsent], 1e-6)
    log(f"[heat] vs MMP on non-sentinel: max|diff|={diff.max():.4g}  mean={diff.mean():.4g}  median={np.median(diff):.4g}  max_rel={rel.max():.4g}  mean_rel={rel.mean():.4g}", fp)
    return pre_t + solve_t, hm_at_gauss


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fp:
        log(f"pid={Path('/proc/self').resolve().name}", fp)
        log(f"loading mesh from {BASE}", fp)
        t0 = time.time()
        v, f, gvi, src_g, src_v, mmp_d_at_gauss, sent_mask, mx, cnt_mx = load_mesh_and_one_source()
        log(f"loaded V={len(v)} T={len(f)} G={len(gvi)} src_g={src_g} src_v={src_v}  sentinel_max={mx:.4g} n_at_max={cnt_mx}  n_sentinel={int(sent_mask.sum())}  in {time.time()-t0:.1f}s", fp)

        try:
            t_g, d_g = bench_gdist(v, f, src_v, mmp_d_at_gauss, sent_mask, gvi, fp)
        except Exception as e:
            log(f"[gdist] FAILED: {type(e).__name__}: {e}", fp)
            t_g = -1; d_g = None

        try:
            t_h, d_h = bench_heat(v, f, src_v, mmp_d_at_gauss, sent_mask, gvi, fp)
        except Exception as e:
            log(f"[heat] FAILED: {type(e).__name__}: {e}", fp)
            t_h = -1; d_h = None

        log(f"\n=== SUMMARY: gdist={t_g:.1f}s  heat={t_h:.1f}s ===", fp)


if __name__ == "__main__":
    main()
