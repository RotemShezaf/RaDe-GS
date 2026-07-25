#!/usr/bin/env python3
"""Benchmark FMM cold-vs-warm timing on cat0/u17 (V=2M) and a smaller shape.

Goal: isolate whether the slowness comes from
  (a) the FMM algorithm itself at V=2M (cold start, 1 source), or
  (b) the warm-start with 148k seeds in the heap.

Saves all output to a log file with periodic flushes.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS/distance/external/fmm")

import numpy as np
import fmmdist as fmm


def log(msg: str, fp):
    s = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(s, flush=True)
    fp.write(s + "\n")
    fp.flush()


def bench_one(base: str, label: str, src_g_idx: int, fp) -> None:
    m = np.load(base + "/geodesic_distance/embedded_mesh/geodesic_mesh_data.npz")
    v = m["vertices"].astype(np.float64)
    f = m["faces"].astype(np.int32)
    gvi = m["gaussian_vertex_indices"]
    log(f"=== shape={label}  V={len(v)}  T={len(f)}  G={len(gvi)} ===", fp)

    src_v = int(gvi[src_g_idx])
    log(f"src_g={src_g_idx} -> mesh_v={src_v}", fp)

    # ---- COLD: 1 source ----
    log("[COLD] starting fmm.geodesic_distance(...)", fp)
    t0 = time.time()
    d_cold = fmm.geodesic_distance(v, f, np.array([src_v], dtype=np.int32))
    cold_t = time.time() - t0
    n_inf_cold = int((d_cold >= 9999999.0).sum())
    log(f"[COLD] done in {cold_t:.2f}s   min={d_cold.min():.4f} max={d_cold.max():.4f} "
        f"n_unreach={n_inf_cold}", fp)

    # ---- WARM: 1 seed (should match cold) ----
    log("[WARM1] starting warm with single seed (init[src]=0)", fp)
    init = np.full(len(v), 9999999.0, dtype=np.float64)
    init[src_v] = 0.0
    t0 = time.time()
    d_w1 = fmm.geodesic_distance_warm(v, f, init)
    w1_t = time.time() - t0
    log(f"[WARM1] done in {w1_t:.2f}s   matches_cold={np.allclose(d_w1, d_cold)}", fp)

    # ---- WARM-MANY: seed at every gaussian vertex with cold distances ----
    init_many = np.full(len(v), 9999999.0, dtype=np.float64)
    init_many[gvi] = d_cold[gvi]   # use COLD distances as the "MMP-equivalent" warm input
    n_seeds = int((init_many < 9999999.0).sum())
    log(f"[WARM-MANY] starting warm with {n_seeds} seeds (all gaussian verts)", fp)
    t0 = time.time()
    d_wm = fmm.geodesic_distance_warm(v, f, init_many)
    wm_t = time.time() - t0
    # at gaussian verts result should equal cold; elsewhere FMM-extrapolated
    diff_at_gauss = np.abs(d_wm[gvi] - d_cold[gvi]).max()
    log(f"[WARM-MANY] done in {wm_t:.2f}s   max|diff at gaussian verts|={diff_at_gauss:.4g}", fp)

    log(f"=== SUMMARY {label}: cold={cold_t:.1f}s  warm1={w1_t:.1f}s  warm{n_seeds}={wm_t:.1f}s ===\n", fp)


def main():
    out = Path("/home/rotem.shezaf/RaDe-GS/scripts/tosca/subdivide/geodesic/_fmm_bench.log")
    with out.open("w") as fp:
        log(f"pid={Path('/proc/self').resolve().name}", fp)
        # cat0/u17 — the target shape, V=2M
        try:
            bench_one(
                "/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17",
                "cat0/u17",
                src_g_idx=10314,
                fp=fp,
            )
        except Exception as e:
            log(f"cat0/u17 FAILED: {type(e).__name__}: {e}", fp)


if __name__ == "__main__":
    main()
