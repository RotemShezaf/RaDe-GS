#!/usr/bin/env python3
"""
Investigate why FMM hangs on wolf0/sweep_u8 sources 771554 and 789486.

Checks:
1. High-valence verts (>100 incident triangles — overflows Tind[MAX_TRI=100])
2. Non-manifold edges (shared by >2 triangles)
3. Sub-mesh stats for both hanging sources
"""
from __future__ import annotations
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from scripts.tosca.subdivide.geodesic.compute_fmm_sentinel_repair_v3 import (
    load_mesh_and_components,
    repair_one_source,
    _C_MAX_DISTANCE,
)
from distance.external.fmm.fmmdist import MAX_DISTANCE

WOLF0_BASE = Path(
    "/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData"
    "/ncc_3d_texture/wolf0/high_res_subdivide_butterfly_4/light_0/sweep_u8"
)
HANGING_SRCS = [771554, 789486]
MAX_TRI = 100  # globals.hpp #define MAX_TRI 100


def check_submesh(src_v: int, bundle: dict, dmesh_path: Path) -> None:
    print(f"\n{'='*60}")
    print(f"Source vertex: {src_v}")
    print(f"{'='*60}")

    d = np.load(dmesh_path)
    dmesh = d["distances"][0].astype(np.float64)

    vertices = bundle["vertices"]
    faces = bundle["faces"]
    n_v = len(vertices)
    adj_indptr = bundle["adj_indptr"]
    adj_indices = bundle["adj_indices"]
    vf_indptr = bundle["vf_indptr"]
    vf_indices = bundle["vf_indices"]
    in_main = bundle["in_main"]
    gaussian_vert_mask = bundle["gaussian_vert_mask"]

    # Reproduce the sub-mesh construction from repair_one_source
    inf_mask = np.isinf(dmesh)
    target_inf = inf_mask & in_main
    inf_idx = np.where(target_inf)[0]
    n_inf = len(inf_idx)
    print(f"inf verts in main: {n_inf}")

    # BFS 3 hops from each inf vert
    from scripts.tosca.subdivide.geodesic.compute_fmm_sentinel_repair_v3 import (
        _bfs_fixed_hops, UnionFind
    )
    from collections import defaultdict

    buffer_hops = 3
    adj_indptr_list = adj_indptr.tolist()
    adj_indices_list = adj_indices.tolist()
    uf = UnionFind(n_inf)
    vertex_to_ii = np.full(n_v, -1, dtype=np.int64)
    all_patch_sets: list[set] = []

    for ii in range(n_inf):
        gv = int(inf_idx[ii])
        nbhd = _bfs_fixed_hops(gv, adj_indptr_list, adj_indices_list, buffer_hops)
        all_patch_sets.append(nbhd)
        for v in nbhd:
            prev = int(vertex_to_ii[v])
            if prev >= 0:
                if prev != ii:
                    uf.union(ii, prev)
            else:
                vertex_to_ii[v] = ii

    group_members: dict[int, list[int]] = defaultdict(list)
    for ii in range(n_inf):
        group_members[uf.find(ii)].append(ii)

    surviving_groups = []
    for root, members in group_members.items():
        patch_set: set = set()
        for ii in members:
            patch_set.update(all_patch_sets[ii])
        patch_arr = np.fromiter(patch_set, dtype=np.int64)
        if not gaussian_vert_mask[patch_arr].any():
            continue
        group_inf_global = inf_idx[members]
        surviving_groups.append((patch_arr, group_inf_global))

    all_patch_verts_union: set = set()
    for pv, gi in surviving_groups:
        all_patch_verts_union.update(pv.tolist())

    patch_verts_sorted = np.array(sorted(all_patch_verts_union), dtype=np.int64)
    n_pv = len(patch_verts_sorted)
    print(f"sub-mesh verts: {n_pv}")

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
    sub_v = vertices[patch_verts_sorted]

    # Zero-area filter
    _tv = sub_v[sub_f]
    _e1 = _tv[:, 1] - _tv[:, 0]
    _e2 = _tv[:, 2] - _tv[:, 0]
    _area2 = np.linalg.norm(np.cross(_e1, _e2), axis=1)
    _keep_f = _area2 > 1e-12
    n_before = sub_f.shape[0]
    sub_f = np.ascontiguousarray(sub_f[_keep_f])
    print(f"sub-mesh faces: {n_before} -> {sub_f.shape[0]} (after zero-area filter)")

    # ── CHECK 1: High-valence vertices ────────────────────────────────────────
    print(f"\n--- CHECK 1: High-valence vertices (MAX_TRI={MAX_TRI}) ---")
    valence = np.zeros(n_pv, dtype=np.int32)
    for tri in sub_f:
        for v in tri:
            valence[v] += 1

    over_limit = np.where(valence > MAX_TRI)[0]
    print(f"Verts with valence > {MAX_TRI}: {len(over_limit)}")
    if len(over_limit) > 0:
        print(f"  Max valence: {valence.max()}")
        print(f"  Top 10: {sorted(valence[over_limit], reverse=True)[:10]}")
        print(f"  Global vertex indices: {patch_verts_sorted[over_limit[:10]]}")
    else:
        print(f"  Max valence seen: {valence.max()}")

    # ── CHECK 2: Non-manifold edges ───────────────────────────────────────────
    print(f"\n--- CHECK 2: Non-manifold edges (shared by >2 faces) ---")
    edge_count: dict[tuple[int, int], int] = {}
    for tri in sub_f:
        for i in range(3):
            a, b = int(tri[i]), int(tri[(i + 1) % 3])
            e = (min(a, b), max(a, b))
            edge_count[e] = edge_count.get(e, 0) + 1

    non_manifold = [(e, c) for e, c in edge_count.items() if c > 2]
    boundary = [(e, c) for e, c in edge_count.items() if c == 1]
    print(f"Total edges: {len(edge_count)}")
    print(f"Boundary edges (1 face): {len(boundary)}")
    print(f"Non-manifold edges (>2 faces): {len(non_manifold)}")
    if non_manifold:
        counts = [c for _, c in non_manifold]
        print(f"  Max faces per edge: {max(counts)}")
        print(f"  First 5 examples: {non_manifold[:5]}")

    # ── CHECK 3: Connected components ─────────────────────────────────────────
    print(f"\n--- CHECK 3: Connectivity ---")
    rows = np.concatenate([sub_f[:, 0], sub_f[:, 1], sub_f[:, 2]])
    cols = np.concatenate([sub_f[:, 1], sub_f[:, 2], sub_f[:, 0]])
    A = sp.coo_matrix(
        (np.ones(len(rows)), (rows, cols)), shape=(n_pv, n_pv)
    ).tocsr()
    A = A + A.T
    from scipy.sparse.csgraph import connected_components
    nc, labels = connected_components(A, directed=False)
    sizes = np.sort(np.bincount(labels))[::-1]
    print(f"Components: {nc}  sizes: {sizes[:10]}")

    # ── CHECK 4: Isolated verts (no incident faces) ───────────────────────────
    verts_with_faces = set(sub_f.ravel().tolist())
    isolated = n_pv - len(verts_with_faces)
    print(f"Isolated verts (no faces): {isolated}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n--- VERDICT ---")
    if len(over_limit) > 0:
        print(f"  [!] HIGH-VALENCE VERTS: {len(over_limit)} verts exceed MAX_TRI={MAX_TRI}")
        print(f"      This WILL corrupt Tind[] and cause hang/UB in FMM Split()")
    if non_manifold:
        print(f"  [!] NON-MANIFOLD EDGES: {len(non_manifold)} edges shared by >2 faces")
        print(f"      This can cause Split() to cycle in an infinite while-loop")
    if len(over_limit) == 0 and not non_manifold:
        print(f"  [?] No obvious structural defects found — hang may be topology-specific")
        print(f"      Consider per-source timeout as the fix")


def main():
    mesh_npz = WOLF0_BASE / "geodesic_distance" / "embedded_mesh" / "geodesic_mesh_data.npz"
    cache_dir = WOLF0_BASE / "geodesic_distance_mmp_debug" / "mesh_batch_cache"

    print(f"Loading mesh: {mesh_npz}")
    t0 = time.time()
    bundle = load_mesh_and_components(mesh_npz)
    print(f"Mesh loaded in {time.time()-t0:.1f}s  V={len(bundle['vertices'])}  T={len(bundle['faces'])}")

    for src_v in HANGING_SRCS:
        dmesh_path = cache_dir / f"mesh_batch_{src_v}_{src_v}.npz"
        if not dmesh_path.exists():
            print(f"\n[SKIP] cache file not found for src={src_v}: {dmesh_path}")
            continue
        check_submesh(src_v, bundle, dmesh_path)

    print("\nDone.")


if __name__ == "__main__":
    main()
