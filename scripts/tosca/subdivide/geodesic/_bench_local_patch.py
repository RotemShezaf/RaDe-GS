#!/usr/bin/env python3
"""Local-patch FMM repair test on cat0/u17 src_v=1007365.

Approach:
 1. Load mesh + mesh_batch_cache (full-mesh MMP, 2285 inf verts)
 2. Find MMP-inf verts in main component (~2270 cells, fake-inf due to degen tris)
 3. BFS-expand around inf clusters until boundary verts all have finite MMP dist;
    add 3-hop buffer.
 4. Extract sub-mesh patch (verts + triangles where all 3 in patch).
 5. Init patch dist = MMP value (finite verts) or MAX_DISTANCE (inf verts).
 6. Run in-house FMM warm-start on patch.
 7. Report timing + how many inf verts became finite.

This is a PROTOTYPE/bench, not the production script.
"""
from __future__ import annotations
import os, sys, time
from collections import deque
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
sys.path.insert(0, str(ROOT))
from distance.external.fmm.fmmdist import MAX_DISTANCE, geodesic_distance_warm  # noqa: E402

BASE = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
OUT = ROOT / "scripts/tosca/subdivide/geodesic/_bench_local_patch.log"
SRC_V = 1007365
BUFFER_HOPS = 3


def log(msg, fp):
    s = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(s, flush=True); fp.write(s + "\n"); fp.flush()


def build_vert_adjacency(n_v, faces):
    """Symmetric CSR adjacency from triangle edges."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    data = np.ones(len(e), dtype=np.int8)
    A = sp.coo_matrix((data, (e[:, 0], e[:, 1])), shape=(n_v, n_v)).tocsr()
    return A + A.T


def bfs_patch(adj_csr, seed_verts, finite_mask, buffer_hops, fp):
    """Multi-source BFS that expands until every frontier vert is finite,
    then adds `buffer_hops` extra rings of finite verts."""
    n_v = adj_csr.shape[0]
    in_patch = np.zeros(n_v, dtype=bool)
    hop = np.full(n_v, -1, dtype=np.int32)
    q = deque()
    for s in seed_verts:
        in_patch[s] = True; hop[s] = 0; q.append(s)
    indptr = adj_csr.indptr; indices = adj_csr.indices
    # Phase 1: expand until all newly-added verts are finite
    last_unfinished_hop = 0
    while q:
        u = q.popleft()
        h = hop[u]
        for k in range(indptr[u], indptr[u + 1]):
            w = indices[k]
            if not in_patch[w]:
                in_patch[w] = True; hop[w] = h + 1; q.append(w)
                if not finite_mask[w]:
                    last_unfinished_hop = max(last_unfinished_hop, h + 1)
    # Phase 2 not needed — BFS done; now we need to know boundary verts
    # Boundary = patch verts whose neighbors include any non-patch vert
    # But we want the patch boundary to be FINITE (Dirichlet values available).
    # Since BFS includes ALL connected verts, eventually all inf verts are in.
    # Add buffer_hops extra hops outward — but BFS already visited everything in the component.
    # So this naive BFS engulfs the whole component. We need bounded BFS.
    return in_patch, hop


def bounded_bfs_patch(adj_csr, seed_verts, finite_mask, buffer_hops, fp):
    """Grow patch ring-by-ring; stop after we've fully covered all inf clusters
    plus `buffer_hops` rings of finite verts."""
    n_v = adj_csr.shape[0]
    in_patch = np.zeros(n_v, dtype=bool)
    hop = np.full(n_v, -1, dtype=np.int32)
    cur_frontier = list(seed_verts)
    for s in seed_verts:
        in_patch[s] = True; hop[s] = 0
    indptr = adj_csr.indptr; indices = adj_csr.indices
    h = 0
    finite_buffer_hops_done = 0
    while cur_frontier:
        # Check whether current frontier has any inf vert
        frontier_arr = np.asarray(cur_frontier, dtype=np.int64)
        has_inf = bool((~finite_mask[frontier_arr]).any())
        if not has_inf:
            finite_buffer_hops_done += 1
            if finite_buffer_hops_done > buffer_hops:
                break
        # expand to next ring
        next_frontier = []
        for u in cur_frontier:
            for k in range(indptr[u], indptr[u + 1]):
                w = indices[k]
                if not in_patch[w]:
                    in_patch[w] = True; hop[w] = h + 1
                    next_frontier.append(int(w))
        h += 1
        cur_frontier = next_frontier
        if h > 500:
            log(f"  [bounded_bfs] hop>500 stopping; patch={int(in_patch.sum())}", fp)
            break
    return in_patch, hop


def main():
    with OUT.open("w") as fp:
        log(f"pid={os.getpid()}", fp)
        t0 = time.time()
        m = np.load(BASE / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz")
        v = m["vertices"].astype(np.float64)
        f = m["faces"].astype(np.int32)
        log(f"mesh V={len(v)} T={len(f)} loaded in {time.time()-t0:.1f}s", fp)

        # Load mesh_batch_cache
        e = np.load(BASE / f"geodesic_distance_mmp_debug/mesh_batch_cache/mesh_batch_{SRC_V}_{SRC_V}.npz")
        dmesh = e["distances"][0].astype(np.float64)
        inf_mask = np.isinf(dmesh)
        log(f"mesh dist loaded: n_inf={int(inf_mask.sum())} n_finite={int((~inf_mask).sum())}", fp)

        # Build adjacency, find main component
        t0 = time.time()
        adj = build_vert_adjacency(len(v), f)
        nc, labels = cg.connected_components(adj, directed=False)
        main_label = labels[SRC_V]
        in_main = labels == main_label
        log(f"adjacency+CC built in {time.time()-t0:.1f}s; n_comp={nc} main_size={int(in_main.sum())}", fp)

        # Inf verts in main component (the ones we want to fix)
        target_inf = inf_mask & in_main
        log(f"inf verts in main component: {int(target_inf.sum())}", fp)

        # Cluster inf verts via subgraph CC
        t0 = time.time()
        inf_idx = np.where(target_inf)[0]
        sub_adj = adj[inf_idx][:, inf_idx]
        sub_nc, sub_labels = cg.connected_components(sub_adj, directed=False)
        cluster_sizes = np.bincount(sub_labels)
        log(f"inf clusters in subgraph: n={sub_nc}  size stats: min={cluster_sizes.min()} max={cluster_sizes.max()} median={int(np.median(cluster_sizes))} sum={int(cluster_sizes.sum())} (in {time.time()-t0:.1f}s)", fp)
        # Pick the LARGEST cluster as test patch
        big_cluster = int(np.argmax(cluster_sizes))
        big_seed_verts = inf_idx[sub_labels == big_cluster]
        log(f"largest cluster: {len(big_seed_verts)} verts (id={big_cluster})", fp)

        # Bounded BFS around this cluster
        finite_mask = ~inf_mask
        t0 = time.time()
        in_patch, hops = bounded_bfs_patch(adj, big_seed_verts.tolist(), finite_mask, BUFFER_HOPS, fp)
        log(f"patch size={int(in_patch.sum())}  max_hop={int(hops.max())}  (in {time.time()-t0:.1f}s)", fp)

        # Extract sub-mesh
        patch_v_idx = np.where(in_patch)[0]
        n_pv = len(patch_v_idx)
        old_to_new = -np.ones(len(v), dtype=np.int64)
        old_to_new[patch_v_idx] = np.arange(n_pv)
        # Faces fully in patch
        f_in = in_patch[f].all(axis=1)
        sub_f = old_to_new[f[f_in]].astype(np.int32)
        sub_v = np.ascontiguousarray(v[patch_v_idx], dtype=np.float64)
        log(f"sub-mesh: V={n_pv} T={len(sub_f)}", fp)

        # Init: finite verts get MMP distance; inf verts get MAX_DISTANCE
        sub_init = np.where(inf_mask[patch_v_idx], MAX_DISTANCE, dmesh[patch_v_idx]).astype(np.float64)
        n_seed = int((sub_init < MAX_DISTANCE).sum())
        log(f"sub_init: seeded={n_seed}/{n_pv} ({100*n_seed/n_pv:.1f}%)", fp)

        # Run FMM warm-start
        t0 = time.time()
        sub_result = geodesic_distance_warm(sub_v, sub_f, sub_init)
        elapsed = time.time() - t0
        log(f"[FMM patch] done in {elapsed:.2f}s  shape={sub_result.shape}", fp)

        # Examine results at the inf seed verts
        seed_local = old_to_new[big_seed_verts]
        seed_vals = sub_result[seed_local]
        n_still_max = int((seed_vals >= MAX_DISTANCE - 1.0).sum())
        n_finite = int((seed_vals < MAX_DISTANCE - 1.0).sum())
        log(f"[FMM patch] at {len(seed_vals)} inf-seed verts: still_max={n_still_max}  finite={n_finite}  range=[{seed_vals[seed_vals<MAX_DISTANCE-1.0].min() if n_finite>0 else float('nan'):.4g}, {seed_vals[seed_vals<MAX_DISTANCE-1.0].max() if n_finite>0 else float('nan'):.4g}]", fp)

        # Check vs MMP on patch's finite (non-inf) verts (should agree closely)
        nonseed_patch = in_patch & finite_mask
        npatch_idx = np.where(nonseed_patch)[0]
        nlocal = old_to_new[npatch_idx]
        diff = np.abs(sub_result[nlocal] - dmesh[npatch_idx])
        log(f"[FMM patch] on {len(npatch_idx)} finite-seed verts vs MMP: max|diff|={diff.max():.4g} mean={diff.mean():.4g} median={np.median(diff):.4g}", fp)

        log("DONE", fp)


if __name__ == "__main__":
    main()
