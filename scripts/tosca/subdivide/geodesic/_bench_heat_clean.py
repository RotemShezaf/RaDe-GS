#!/usr/bin/env python3
"""Heat-method bench on CLEANED mesh (zero-area triangles removed)."""
import os, time
from pathlib import Path
import numpy as np

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
BASE = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
OUT = ROOT / "scripts/tosca/subdivide/geodesic/_bench_heat_clean.log"


def log(msg, fp):
    s = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(s, flush=True); fp.write(s + "\n"); fp.flush()


def main():
    with OUT.open("w") as fp:
        log(f"pid={os.getpid()}", fp)
        m = np.load(BASE / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz")
        v = m["vertices"].astype(np.float64)
        f_all = m["faces"].astype(np.int32)
        gvi = m["gaussian_vertex_indices"]
        log(f"raw: V={len(v)} T={len(f_all)}", fp)

        # Strip zero-area & near-zero-area triangles
        e1 = v[f_all[:, 1]] - v[f_all[:, 0]]
        e2 = v[f_all[:, 2]] - v[f_all[:, 0]]
        area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
        # Strip strictly degenerate (area below 1e-12) — keeps slivers, kills truly bad
        keep = area > 1e-12
        f = np.ascontiguousarray(f_all[keep])
        log(f"stripped {int((~keep).sum())} degenerate triangles -> T={len(f)}", fp)

        # Load MMP partial for src_g=10314 and the full-mesh cache
        import glob
        for pf in sorted((BASE / "geodesic_distance_mmp_debug/gt_partial").glob("sources_batch_*.npz")):
            d = np.load(pf)
            if int(d["source_gaussian_indices"][0]) == 10314:
                mmp_gauss = d["geodesic_distances"][0]; src_v = int(d["source_indices"][0]); break
        mmp_mesh = np.load(BASE / f"geodesic_distance_mmp_debug/mesh_batch_cache/mesh_batch_{src_v}_{src_v}.npz")["distances"][0]
        sent_g_mask = np.abs(mmp_gauss - mmp_gauss.max()) < 1e-3
        log(f"src_v={src_v} sentinel_g={int(sent_g_mask.sum())} mesh_inf={int(np.isinf(mmp_mesh).sum())}", fp)

        import igl
        log("[heat] precompute on cleaned mesh", fp)
        t0 = time.time()
        data = igl.HeatGeodesicsData()
        try:
            ok = igl.heat_geodesics_precompute(v, f, data)
            log(f"[heat] precompute returned {ok} in {time.time()-t0:.1f}s", fp)
        except Exception as e:
            log(f"[heat] precompute FAILED: {type(e).__name__}: {e}", fp)
            return

        log("[heat] solve(1 src)", fp)
        t0 = time.time()
        d_all = igl.heat_geodesics_solve(data, np.array([src_v], dtype=np.int32))
        log(f"[heat] solve done in {time.time()-t0:.1f}s shape={d_all.shape} min={d_all.min():.4f} max={d_all.max():.4f} n_nan={int(np.isnan(d_all).sum())} n_inf={int(np.isinf(d_all).sum())}", fp)

        # Accuracy on non-inf mesh verts
        good = np.isfinite(mmp_mesh) & np.isfinite(d_all)
        diff = np.abs(d_all[good] - mmp_mesh[good])
        # exclude src neighborhood (heat has bias near src)
        rel = diff / np.maximum(mmp_mesh[good], 1e-6)
        log(f"[heat] vs MMP on {int(good.sum())} finite mesh verts: max|diff|={diff.max():.4g} mean={diff.mean():.4g} median={np.median(diff):.4g} max_rel={rel.max():.4g} mean_rel={rel.mean():.4g} p95_rel={np.percentile(rel,95):.4g} p99_rel={np.percentile(rel,99):.4g}", fp)

        # On MMP-inf mesh verts (the 2285 problem cells), what does heat say?
        inf_mask = np.isinf(mmp_mesh)
        hv = d_all[inf_mask]
        log(f"[heat] at MMP-inf mesh verts (n={int(inf_mask.sum())}): range [{np.nanmin(hv):.4g}, {np.nanmax(hv):.4g}] median={np.nanmedian(hv):.4g} n_finite={int(np.isfinite(hv).sum())}", fp)

        # At gaussian sentinel positions
        if sent_g_mask.any():
            sv = d_all[gvi[sent_g_mask]]
            log(f"[heat] at 269 gauss-sentinel mesh verts: range [{np.nanmin(sv):.4g}, {np.nanmax(sv):.4g}] median={np.nanmedian(sv):.4g} n_finite={int(np.isfinite(sv).sum())}", fp)

        log("DONE", fp)


if __name__ == "__main__":
    main()
