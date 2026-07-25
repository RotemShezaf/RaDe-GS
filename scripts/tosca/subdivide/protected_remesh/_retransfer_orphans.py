#!/usr/bin/env python3
"""Re-transfer orphan-Gaussian geodesic distances in an existing sweep's gt_partial.

Root cause: orphan Gaussians (dup-coord, appended as ISOLATED verts) got the
finite_max*2 cap because the last-wins pos->idx map resolved their face to the
isolated index. The helper is now FIRST-wins, so the rescue's barycentric face
verts resolve to the real main-component twins.

This script reuses the existing per-batch mesh_batch_cache (raw, finite on main)
and overwrites ONLY the orphan columns of each gt_partial batch with the correct
barycentric distance. Backs up each batch to *.orphbak before writing. No VTP.

  --apply   actually write (default: dry-run, report only)
"""
import sys, os, glob, shutil, argparse
ROOT = "/home/rotem.shezaf/RaDe-GS"
sys.path.insert(0, ROOT)
import numpy as np
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)


def find_cache_for(batch_src_idx, cache_files_cache):
    """Match a gt_partial batch (by its source_indices) to a mesh_batch_cache file."""
    key = tuple(int(x) for x in batch_src_idx)
    return cache_files_cache.get(key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    gd = a.sweep + "/geodesic_distance"
    md = np.load(gd + "/embedded_mesh/geodesic_mesh_data.npz", allow_pickle=True)
    V = md["vertices"]; F = md["faces"]
    orphan = md["orphan_gaussian_mask"].astype(bool)
    if not orphan.any():
        print(f"{os.path.basename(a.sweep)}: 0 orphans — nothing to do"); return
    om = np.where(orphan)[0]

    pfiles = sorted(glob.glob(gd + "/gt_partial/sources_batch_*.npz"))
    gpos = np.load(pfiles[0])["gaussian_positions"]

    # first-wins helper -> main-component face verts + weights (constant across batches)
    fv, bw = find_closest_mesh_faces_barycentric_cgal(
        gaussian_centers=gpos[om], mesh_vertices=V, mesh_faces=F, return_distances=False)
    fv = np.asarray(fv, np.int64); bw = np.asarray(bw, np.float64)

    # index mesh_batch_cache files by their source_indices tuple
    cache_by_src = {}
    for cf in glob.glob(gd + "/mesh_batch_cache/mesh_batch_*.npz"):
        s = np.load(cf, mmap_mode="r")["source_indices"]
        cache_by_src[tuple(int(x) for x in s)] = cf

    n_fixed_batches = 0
    for pf in pfiles:
        d = dict(np.load(pf))
        bsi = d["source_indices"]
        cf = find_cache_for(bsi, cache_by_src)
        if cf is None:
            print(f"  !! no mesh_batch_cache match for {os.path.basename(pf)} — SKIP"); continue
        mdist = np.load(cf, mmap_mode="r")["distances"]            # (B, Vn) raw, finite on main
        cols = np.unique(fv)
        sub = np.asarray(mdist[:, cols])                          # (B, n_cols)
        cidx = {int(v): i for i, v in enumerate(cols)}
        def cv(vidx): return sub[:, [cidx[int(v)] for v in vidx]]
        orphan_dist = (cv(fv[:, 0]) * bw[:, 0][None, :]
                       + cv(fv[:, 1]) * bw[:, 1][None, :]
                       + cv(fv[:, 2]) * bw[:, 2][None, :])         # (B, n_orphan)
        assert np.isfinite(orphan_dist).all(), "orphan barycentric still has Inf!"
        before = d["geodesic_distances"][:, om].copy()
        d["geodesic_distances"][:, om] = orphan_dist.astype(d["geodesic_distances"].dtype)
        print(f"  {os.path.basename(pf)}: orphans {before.min():.1f}-{before.max():.1f} "
              f"-> {orphan_dist.min():.1f}-{orphan_dist.max():.1f}  (B={len(bsi)})")
        if a.apply:
            bak = pf + ".orphbak"
            if not os.path.exists(bak):
                shutil.copy2(pf, bak)
            np.savez(pf, **d)
            n_fixed_batches += 1
    print(f"{os.path.basename(a.sweep)}: orphans={len(om)} batches={'WROTE '+str(n_fixed_batches) if a.apply else 'DRY-RUN'}")


if __name__ == "__main__":
    main()
