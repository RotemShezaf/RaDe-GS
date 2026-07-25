#!/usr/bin/env python3
"""Validate the orphan fix: project each orphan Gaussian onto the nearest
MAIN-component face (trimesh closest_point -> original-V face indices, which are
guaranteed main-component since isolated verts have no faces), barycentric-
interpolate the FINITE mesh_batch_cache distances. Confirm finite, per-source-
varying, bounded, and triangle-clean. NO writes.
"""
import sys, glob, argparse
ROOT = "/home/rotem.shezaf/RaDe-GS"
sys.path.insert(0, ROOT)
import numpy as np
import trimesh


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    a = ap.parse_args()
    gd = a.sweep + "/geodesic_distance"
    md = np.load(gd + "/embedded_mesh/geodesic_mesh_data.npz", allow_pickle=True)
    V = md["vertices"]; F = md["faces"].astype(np.int64)
    orphan = md["orphan_gaussian_mask"].astype(bool)
    gvi = md["gaussian_vertex_indices"].astype(np.int64)
    om = np.where(orphan)[0]

    pf = sorted(glob.glob(gd + "/gt_partial/sources_batch_*.npz"))
    gpos = np.load(pf[0])["gaussian_positions"]
    geo = np.concatenate([np.load(f)["geodesic_distances"] for f in pf], axis=0)  # (S,G) current
    src_g = np.concatenate([np.load(f)["source_gaussian_indices"] for f in pf]).astype(np.int64)

    # nearest MAIN-component face for each orphan (trimesh -> original-V indices)
    mesh = trimesh.Trimesh(vertices=V, faces=F, process=False)
    closest, pdist, fid = trimesh.proximity.closest_point(mesh, gpos[om])
    tri = V[F[fid]]                                  # (n,3,3)
    bary = trimesh.triangles.points_to_barycentric(tri, closest)  # (n,3)
    fv = F[fid]                                      # (n,3) original-V, all main-comp
    print(f"orphans={len(om)}  proj-dist mean={pdist.mean():.3f} max={pdist.max():.3f}")

    # finite mesh distances per source from mesh_batch_cache
    cols = np.unique(fv)
    cidx = {int(v): i for i, v in enumerate(cols)}
    rows = []
    src_order = []
    for cf in sorted(glob.glob(gd + "/mesh_batch_cache/mesh_batch_*.npz")):
        d = np.load(cf, mmap_mode="r")
        rows.append(np.asarray(d["distances"][:, cols]))
        src_order.append(np.asarray(d["source_indices"]))
    raw = np.concatenate(rows, 0)                    # (S, n_cols)
    print(f"any Inf among MAIN face verts? {bool(np.isinf(raw).any())}  "
          f"(#inf cols {int(np.isinf(raw).any(0).sum())})")

    def colvals(vidx): return raw[:, [cidx[int(v)] for v in vidx]]
    fixed = (colvals(fv[:, 0]) * bary[:, 0][None, :]
             + colvals(fv[:, 1]) * bary[:, 1][None, :]
             + colvals(fv[:, 2]) * bary[:, 2][None, :])  # (S, n_orphan)

    cur = geo[:, om]
    nonorph_max = float(np.nanmax(geo[:, ~orphan]))
    print(f"\nCURRENT (capped): min={np.nanmin(cur):.2f} max={np.nanmax(cur):.2f} "
          f"per-src-std(mean)={np.nanstd(cur,0).mean():.3f}")
    print(f"FIXED (main bary): finite={np.isfinite(fixed).all()} min={fixed.min():.2f} "
          f"max={fixed.max():.2f} per-src-std(mean)={fixed.std(0).mean():.3f}")
    print(f"non-orphan global max = {nonorph_max:.2f}  (fixed orphans should be <= ~this)")
    print(f"fixed exceeds non-orphan max? {bool(fixed.max() > nonorph_max*1.001)}")
    print("\nexample orphan 0: current vs fixed (first 6 sources)")
    print("  current:", np.round(cur[:6, 0], 2))
    print("  fixed:  ", np.round(fixed[:6, 0], 2))

    # quick triangle check on the source-source x fixed-orphan using fixed values
    # build a patched geo and re-run the worst direction on (i,j src, k=orphan)
    geo2 = geo.copy()
    # need src rows aligned: geo rows order == concat of pf rows == src_order? both concat same files
    geo2[:, om] = fixed
    # D_ss symmetric
    Dss = geo2[:, src_g]
    Dsym = np.minimum(Dss, Dss.T)
    # check triangle for all (i,j src, k orphan)
    worst = 0.0
    for kk in range(len(om)):
        dk = geo2[:, om[kk]]                          # (S,) src->orphan
        # viol = dk[i] - (Dsym[i,j] + dk[j]) for all i,j
        v = dk[:, None] - (Dsym + dk[None, :])
        worst = max(worst, float(np.nanmax(v)))
    print(f"\nFIXED max triangle viol over (src,src,orphan) triples: {worst:.4f}")
    # same for CURRENT
    worstc = 0.0
    for kk in range(len(om)):
        dk = geo[:, om[kk]]
        v = dk[:, None] - (Dsym + dk[None, :])
        worstc = max(worstc, float(np.nanmax(v)))
    print(f"CURRENT max triangle viol over (src,src,orphan) triples: {worstc:.4f}")


if __name__ == "__main__":
    main()
