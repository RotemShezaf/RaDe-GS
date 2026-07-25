#!/usr/bin/env python3
"""Investigate WHY orphan faces are unreachable: truly disconnected component, or
connected-but-blocked by a bad/sliver triangle? Plus overall Inf quantification.
No writes.
"""
import sys, glob, argparse
ROOT = "/home/rotem.shezaf/RaDe-GS"
sys.path.insert(0, ROOT)
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)


def tri_min_angle(V, faces):
    a = V[faces[:, 0]]; b = V[faces[:, 1]]; c = V[faces[:, 2]]
    def ang(p, q, r):
        u = q - p; w = r - p
        cu = np.linalg.norm(u, axis=1); cw = np.linalg.norm(w, axis=1)
        cs = (u * w).sum(1) / np.maximum(cu * cw, 1e-20)
        return np.degrees(np.arccos(np.clip(cs, -1, 1)))
    A = np.stack([ang(a, b, c), ang(b, a, c), ang(c, a, b)], 1)
    return A.min(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    a = ap.parse_args()
    gd = a.sweep + "/geodesic_distance"
    md = np.load(gd + "/embedded_mesh/geodesic_mesh_data.npz", allow_pickle=True)
    V = md["vertices"]; F = md["faces"].astype(np.int64)
    main_mask = md["main_component_vertex_mask"].astype(bool)
    orphan = md["orphan_gaussian_mask"].astype(bool)
    gvi = md["gaussian_vertex_indices"].astype(np.int64)
    om_idx = np.where(orphan)[0]
    Vn = len(V)
    print(f"V={Vn:,} F={len(F):,} orphans={orphan.sum()} main_mask_true={main_mask.sum():,} "
          f"off_main={(~main_mask).sum():,}")

    # connected components on vertex graph from faces
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], 0)
    g = csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(Vn, Vn))
    g = g + g.T
    ncomp, lab = connected_components(g, directed=False)
    sizes = np.bincount(lab)
    order = np.argsort(sizes)[::-1]
    main_comp = order[0]
    print(f"\nconnected components: {ncomp}  top sizes: {sizes[order[:8]].tolist()}")
    print(f"main component = label {main_comp} ({sizes[main_comp]:,} verts = "
          f"{100*sizes[main_comp]/Vn:.3f}%)")
    isolated = int((sizes == 1).sum())
    print(f"isolated singleton verts (incl. appended orphans): {isolated:,}")
    # do the off-main mask and the CC main component agree?
    agree = int((main_mask == (lab == main_comp)).sum())
    print(f"main_mask vs CC-main agreement: {agree:,}/{Vn:,} ({100*agree/Vn:.4f}%)")

    # per-vertex face incidence + min angle (for off-main, non-singleton verts)
    ang = tri_min_angle(V, F)
    print(f"\ntriangle min-angle: <1deg={int((ang<1).sum()):,}  <5deg={int((ang<5).sum()):,}  "
          f"min={ang.min():.4f}deg")

    # CGAL project orphans -> nearest face, examine the landing component
    fv, bw = find_closest_mesh_faces_barycentric_cgal(
        gaussian_centers=md_gpos(gd)[om_idx], mesh_vertices=V, mesh_faces=md["faces"],
        return_distances=False)
    fv = np.asarray(fv, np.int64)
    print(f"\nper-orphan landing face analysis:")
    for k in range(len(om_idx)):
        comps = lab[fv[k]]
        compsz = [int(sizes[c]) for c in comps]
        in_main = [bool(c == main_comp) for c in comps]
        print(f"  orphan g={om_idx[k]}: face verts {fv[k].tolist()} comp_sizes={compsz} "
              f"in_main={in_main}")

    # overall Inf across sources from mesh_batch_cache
    print(f"\noverall Inf across sources (mesh_batch_cache):")
    cfiles = sorted(glob.glob(gd + "/mesh_batch_cache/mesh_batch_*.npz"))
    inf_per_vert = np.zeros(Vn, np.int64); nrows = 0
    per_src_inf = []
    for cf in cfiles:
        d = np.load(cf, mmap_mode="r"); dist = d["distances"]; b = dist.shape[0]; nrows += b
        for s in range(b):
            m = np.isinf(dist[s])
            per_src_inf.append(int(m.sum()))
            inf_per_vert += m
    per_src_inf = np.array(per_src_inf)
    any_inf = inf_per_vert > 0
    const = inf_per_vert[any_inf]
    print(f"  sources={nrows}  per-source inf verts: min={per_src_inf.min()} "
          f"max={per_src_inf.max()} mean={per_src_inf.mean():.1f}")
    print(f"  total inf entries={int(inf_per_vert.sum())}  distinct inf verts={int(any_inf.sum())}")
    print(f"  inf verts that are Inf from ALL sources (fixed/disconnected): "
          f"{int((inf_per_vert==nrows).sum())}")
    print(f"  inf verts Inf from SOME-but-not-all sources (VTP-flaky/blocked): "
          f"{int(((inf_per_vert>0)&(inf_per_vert<nrows)).sum())}")
    inf_in_main = int((any_inf & main_mask).sum())
    print(f"  inf verts that are in MAIN component (reachable-but-unreached -> bad-triangle): {inf_in_main}")
    # component sizes of the inf verts
    if any_inf.any():
        inf_comp_sizes = sizes[lab[any_inf]]
        print(f"  inf verts component sizes: unique={np.unique(inf_comp_sizes).tolist()[:12]}")


def md_gpos(gd):
    pf = sorted(glob.glob(gd + "/gt_partial/sources_batch_*.npz"))
    return np.load(pf[0])["gaussian_positions"]


if __name__ == "__main__":
    main()
