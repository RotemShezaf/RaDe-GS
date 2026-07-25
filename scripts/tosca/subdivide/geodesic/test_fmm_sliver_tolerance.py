#!/usr/bin/env python3
"""
Quick validation: does geodesic_distance_warm hang on slivers?

Extracts the wolf0/src_1364529 sub-patch (exactly as repair_one_source would,
minus sliver splitting), runs FMM with warm-start seeds, and reports timing.
If FMM returns in under 60s — slivers are not a problem and we can remove
_split_patch_slivers from v3.

Usage:
  conda activate geo_splat
  python scripts/tosca/subdivide/geodesic/test_fmm_sliver_tolerance.py
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

SWEEP_DIR = (
    REPO_ROOT
    / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
    / "wolf0/high_res_subdivide_butterfly_4/light_0/sweep_u8"
)
MESH_NPZ = SWEEP_DIR / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"
CACHE_DIR = SWEEP_DIR / "geodesic_distance_mmp_debug/mesh_batch_cache"

SRC_V = 1364529
BUFFER_HOPS = 3


def main():
    from distance.external.fmm.fmmdist import geodesic_distance_warm, MAX_DISTANCE
    from scripts.tosca.subdivide.geodesic.compute_fmm_sentinel_repair_v3 import (
        load_mesh_and_components,
        UnionFind,
        _bfs_fixed_hops,
    )

    print(f"Loading mesh from {MESH_NPZ}")
    t0 = time.time()
    bundle = load_mesh_and_components(MESH_NPZ)
    print(f"  done in {time.time()-t0:.1f}s  V={len(bundle['vertices'])}  T={len(bundle['faces'])}")

    cache_file = CACHE_DIR / f"mesh_batch_{SRC_V}_{SRC_V}.npz"
    d = np.load(cache_file)
    dmesh = d["distances"][0].astype(np.float64)
    inf_mask = np.isinf(dmesh)
    in_main = bundle["in_main"]
    target_inf = inf_mask & in_main
    inf_idx = np.where(target_inf)[0]
    n_inf = len(inf_idx)
    print(f"  src={SRC_V}  inf_in_main={n_inf}")

    # ── Same BFS + union-find as repair_one_source ─────────────────────────
    vertices = bundle["vertices"]
    faces = bundle["faces"]
    vf_indptr = bundle["vf_indptr"]
    vf_indices = bundle["vf_indices"]
    adj_ip = bundle["adj_indptr"].tolist()
    adj_ix = bundle["adj_indices"].tolist()
    gauss_mask = bundle["gaussian_vert_mask"]
    n_v = len(vertices)

    uf = UnionFind(n_inf)
    vertex_to_ii = np.full(n_v, -1, dtype=np.int64)
    all_patch_sets = []

    t_bfs = time.time()
    for ii in range(n_inf):
        gv = int(inf_idx[ii])
        nbhd = _bfs_fixed_hops(gv, adj_ip, adj_ix, BUFFER_HOPS)
        all_patch_sets.append(nbhd)
        for v in nbhd:
            prev = int(vertex_to_ii[v])
            if prev >= 0:
                if prev != ii:
                    uf.union(ii, prev)
            else:
                vertex_to_ii[v] = ii
    print(f"  BFS done in {time.time()-t_bfs:.2f}s")

    from collections import defaultdict
    group_members = defaultdict(list)
    for ii in range(n_inf):
        group_members[uf.find(ii)].append(ii)

    surviving_groups = []
    for root, members in group_members.items():
        patch_set = set()
        for ii in members:
            patch_set.update(all_patch_sets[ii])
        patch_arr = np.fromiter(patch_set, dtype=np.int64)
        if not gauss_mask[patch_arr].any():
            continue
        surviving_groups.append((patch_arr, inf_idx[members]))

    print(f"  surviving groups: {len(surviving_groups)}")

    # ── Build unified sub-mesh (NO sliver split) ───────────────────────────
    all_patch_union = set()
    for pv, _ in surviving_groups:
        all_patch_union.update(pv.tolist())

    patch_verts_sorted = np.array(sorted(all_patch_union), dtype=np.int64)
    n_pv = len(patch_verts_sorted)
    old_to_new = np.full(n_v, -1, dtype=np.int64)
    old_to_new[patch_verts_sorted] = np.arange(n_pv, dtype=np.int64)

    f_starts = vf_indptr[patch_verts_sorted]
    f_ends = vf_indptr[patch_verts_sorted + 1]
    cand_f = np.unique(np.concatenate([vf_indices[s:e] for s, e in zip(f_starts, f_ends)]))
    sub_faces_global = faces[cand_f]
    in_patch_mask = np.zeros(n_v, dtype=bool)
    in_patch_mask[patch_verts_sorted] = True
    keep = in_patch_mask[sub_faces_global].all(axis=1)
    sub_f = old_to_new[sub_faces_global[keep]].astype(np.int32)
    sub_v = np.ascontiguousarray(vertices[patch_verts_sorted], dtype=np.float64)

    print(f"  sub_v={sub_v.shape[0]}  sub_f={sub_f.shape[0]}")

    # Count slivers
    e1 = sub_v[sub_f[:, 1]] - sub_v[sub_f[:, 0]]
    e2 = sub_v[sub_f[:, 2]] - sub_v[sub_f[:, 0]]
    area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
    all_lens = np.concatenate([
        np.linalg.norm(sub_v[sub_f[:, 1]] - sub_v[sub_f[:, 0]], axis=1),
        np.linalg.norm(sub_v[sub_f[:, 2]] - sub_v[sub_f[:, 1]], axis=1),
        np.linalg.norm(sub_v[sub_f[:, 0]] - sub_v[sub_f[:, 2]], axis=1),
    ])
    L = float(np.median(all_lens[all_lens > 0]))
    area_thresh = (L * 1e-5) ** 2
    n_slivers = int((0.5 * area2 < area_thresh).sum())
    n_zero_area = int((area2 < 1e-12).sum())
    print(f"  L={L:.4f}  area_thresh={area_thresh:.3e}")
    print(f"  slivers (area < {area_thresh:.3e}): {n_slivers} / {sub_f.shape[0]}")
    print(f"  zero-area (area2 < 1e-12): {n_zero_area}")

    # Drop zero-area faces
    keep_nz = area2 > 1e-12
    sub_f_clean = np.ascontiguousarray(sub_f[keep_nz])
    print(f"  after zero-area filter: sub_f={sub_f_clean.shape[0]}")

    # ── Warm-start init ────────────────────────────────────────────────────
    sub_init = np.where(inf_mask[patch_verts_sorted], MAX_DISTANCE,
                        dmesh[patch_verts_sorted]).astype(np.float64)
    n_seeded = int((sub_init < MAX_DISTANCE).sum())
    print(f"  seeded verts: {n_seeded} / {n_pv}")

    # ── FMM call (no sliver split) ─────────────────────────────────────────
    print(f"\nRunning FMM (sub_v={sub_v.shape[0]}, sub_f={sub_f_clean.shape[0]}, seeded={n_seeded}) ...")
    t_fmm = time.time()
    result = geodesic_distance_warm(sub_v, sub_f_clean, sub_init)
    fmm_elapsed = time.time() - t_fmm
    print(f"FMM done in {fmm_elapsed:.2f}s")

    n_repaired = int(np.sum((result < MAX_DISTANCE - 1) & inf_mask[patch_verts_sorted]))
    print(f"  repaired (inf → finite): {n_repaired}")
    print(f"  still MAX_DISTANCE: {int(np.sum(result >= MAX_DISTANCE - 1))}")
    print(f"\n{'PASS' if fmm_elapsed < 60 else 'SLOW'} — FMM on sliver-containing mesh took {fmm_elapsed:.2f}s")


if __name__ == "__main__":
    main()
