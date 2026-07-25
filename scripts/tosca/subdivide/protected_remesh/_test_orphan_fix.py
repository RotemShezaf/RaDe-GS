#!/usr/bin/env python3
"""Dry-test the orphan re-transfer fix on one sweep (no writes).

Reuses the RAW mesh_batch_cache (pre-cap, Inf at isolated orphan verts) and
recomputes each orphan Gaussian's geodesic as the barycentric interpolation of
its nearest REAL face's vertices (CGAL projection of the orphan's Gaussian
centre). Confirms the result is finite, per-source-varying, and triangle-clean
vs the current capped values.
"""
import sys, glob, argparse
ROOT = "/home/rotem.shezaf/RaDe-GS"
sys.path.insert(0, ROOT)
import numpy as np
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    a = ap.parse_args()
    gd = a.sweep + "/geodesic_distance"
    md = np.load(gd + "/embedded_mesh/geodesic_mesh_data.npz", allow_pickle=True)
    V = md["vertices"]; F = md["faces"]
    orphan = md["orphan_gaussian_mask"].astype(bool)
    om_idx = np.where(orphan)[0]
    print(f"orphans: {orphan.sum()} -> idx {om_idx}")

    # raw gaussian centres are stored in gt_partial (gaussian_positions)
    pf = sorted(glob.glob(gd + "/gt_partial/sources_batch_*.npz"))
    gpos = np.load(pf[0])["gaussian_positions"]
    geo = np.concatenate([np.load(f)["geodesic_distances"] for f in pf], axis=0)
    si = np.concatenate([np.load(f)["source_indices"] for f in pf]).astype(np.int64)

    # CGAL project orphan centres -> nearest real face (verts + bary weights)
    fv, bw = find_closest_mesh_faces_barycentric_cgal(
        gaussian_centers=gpos[om_idx], mesh_vertices=V, mesh_faces=F,
        return_distances=False)
    fv = np.asarray(fv, np.int64); bw = np.asarray(bw, np.float64)

    # raw per-source mesh distances from mesh_batch_cache (pre-cap, with Inf)
    cfiles = sorted(glob.glob(gd + "/mesh_batch_cache/mesh_batch_*.npz"))
    rows, src_rows = [], []
    for cf in cfiles:
        d = np.load(cf, mmap_mode="r")
        rows.append(np.asarray(d["distances"][:, np.unique(fv)]))  # only needed cols
        src_rows.append(np.asarray(d["source_indices"]))
    # build per-orphan barycentric from full columns (reload precisely)
    col_index = {v: i for i, v in enumerate(np.unique(fv))}
    raw = np.concatenate(rows, axis=0)              # (S, n_uniq_cols)
    src_order = np.concatenate(src_rows)
    def colvals(vidx):  # (S,)
        return raw[:, [col_index[v] for v in vidx]]
    bary = (colvals(fv[:, 0]) * bw[:, 0][None, :]
            + colvals(fv[:, 1]) * bw[:, 1][None, :]
            + colvals(fv[:, 2]) * bw[:, 2][None, :])   # (S, n_orphan)

    # align current capped values (gt_partial rows are ordered by si; mesh_batch by src_order)
    print("\nface-vert finiteness: any Inf among orphan face verts?",
          bool(np.isinf(raw).any()), " (#inf cols:", int(np.isinf(raw).any(0).sum()), ")")
    cur = geo[:, om_idx]
    print(f"\nCURRENT (capped) orphan values: min={np.nanmin(cur):.2f} max={np.nanmax(cur):.2f} "
          f"distinct~={np.unique(np.round(cur,1)).size}")
    print(f"FIXED  (barycentric) orphan values: min={np.nanmin(bary):.2f} max={np.nanmax(bary):.2f} "
          f"finite={np.isfinite(bary).all()}  per-source-varying(std)={np.nanstd(bary,axis=0).mean():.2f}")
    print("\nexample orphan 0 — current vs fixed (first 6 sources):")
    print("  current:", np.round(cur[:6, 0], 2))
    print("  fixed:  ", np.round(bary[:6, 0], 2))
    # quick triangle sanity: orphan dist should be <= dist to any source + small
    print(f"\nfixed orphan max ({np.nanmax(bary):.1f}) vs non-orphan global max "
          f"({np.nanmax(geo[:, ~orphan]):.1f})")


if __name__ == "__main__":
    main()
