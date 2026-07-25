#!/usr/bin/env python3
from __future__ import annotations
# Cap BLAS/OpenMP threads BEFORE numpy/scipy import to avoid 32xN oversubscription.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
"""
Script A v2 — Local-patch FMM repair for MMP-unreachable mesh vertices.

For one shape `--base`:
  1. Load embedded mesh + per-source raw mesh-vertex MMP cache
     (geodesic_distance_mmp_debug/mesh_batch_cache/mesh_batch_<src_v>_<src_v>.npz)
  2. Build adjacency + main connected component (one-time per shape).
  3. For each source in parallel:
       a. Identify inf mesh verts that lie in the main component.
       b. Cluster them via subgraph connected-components.
       c. For each cluster: bounded BFS patch (extend until current frontier
          contains no inf verts, then add `--buffer-hops` more rings of
          finite verts).
       d. Extract sub-mesh, init from MMP finite values, run warm-start FMM.
       e. Map repaired distances back to global vert indices.
  4. Save per-source sparse repair NPZ at
       <base>/geodesic_distance_mmp_debug/repair_partial/repair_<src_v>.npz
     with keys:
       source_mesh_vertex_index : int64
       repaired_vert_indices    : (K,) int64   — global mesh vert indices
       repaired_distances       : (K,) float64 — new finite values
       still_inf_vert_indices   : (M,) int64   — could not repair (rare)
       repair_method            : str
       n_clusters_repaired      : int

Does NOT modify any original file. Integration is Script B.

Usage:
  python compute_fmm_sentinel_repair.py \\
      --base /abs/path/to/sweep_dir \\
      [--buffer-hops 5] [--n-workers 8] [--only-source SRC_V] [--dry-run]
"""

import argparse
import logging
import multiprocessing as mp
import os
import sys
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from distance.external.fmm.fmmdist import (  # noqa: E402
    MAX_DISTANCE,
    geodesic_distance_warm,
)

REPAIR_METHOD_TAG = "local_patch_fmm_v1"


# ────────────────────────────────────────────────────────────────────────────
# Patch-local sliver split (does NOT touch the global mesh)
# ────────────────────────────────────────────────────────────────────────────
def _split_patch_slivers(
    sub_v: np.ndarray,
    sub_f: np.ndarray,
    max_rounds: int = 50,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Split sliver triangles inside a local FMM patch by midpoint-of-longest-edge.

    The global mesh is never touched.  New vertices are appended after the
    original vertices so that original local indices [0..n_orig) are stable.
    Caller must extend sub_init for the new vertices (set to MAX_DISTANCE so
    FMM propagates into them from the surrounding finite boundary).

    Returns:
        sub_v_ext       : (n_orig + n_new, 3) float64
        sub_f_ext       : (n_faces_new,   3) int32
        n_orig          : number of original vertices (split vertices start at n_orig)
        n_remaining     : slivers still present after all rounds (0 = fully converged)
    """
    _split_log = logging.getLogger(__name__)
    sub_v = np.array(sub_v, dtype=np.float64)
    sub_f = np.array(sub_f, dtype=np.int32)
    n_orig = sub_v.shape[0]

    if sub_f.shape[0] == 0:
        return sub_v, sub_f, n_orig, 0

    # Sliver threshold: area < (L*1e-5)^2 OR max_edge == 0.
    # NOTE: height-based criterion (height < L*1e-5) is intentionally omitted here.
    # Midpoint-splitting a thin sliver preserves height (the apex stays the same
    # distance from the base), so a height check never converges.  Area halves
    # each round, so the area check always converges within ~50 rounds.
    e0 = sub_v[sub_f[:, 1]] - sub_v[sub_f[:, 0]]
    e1 = sub_v[sub_f[:, 2]] - sub_v[sub_f[:, 1]]
    e2 = sub_v[sub_f[:, 0]] - sub_v[sub_f[:, 2]]
    all_lens = np.concatenate([
        np.linalg.norm(e0, axis=1),
        np.linalg.norm(e1, axis=1),
        np.linalg.norm(e2, axis=1),
    ])
    L = float(np.median(all_lens[all_lens > 0])) if (all_lens > 0).any() else 1.0
    area_thresh = (L * 1e-5) ** 2

    # Build edge→face lookup (undirected edge → list of face indices sharing it)
    def _build_edge_map(faces: np.ndarray) -> dict:
        em: dict[tuple[int, int], list[int]] = {}
        for fi, (a, b, c) in enumerate(faces):
            for u, v in ((a, b), (b, c), (c, a)):
                key = (min(u, v), max(u, v))
                em.setdefault(key, []).append(fi)
        return em

    def _detect_slivers(faces: np.ndarray, verts: np.ndarray) -> np.ndarray:
        """Vectorized sliver detection: area-based only (converges under midpoint split)."""
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        d01 = v1 - v0
        d02 = v2 - v0
        l01 = np.linalg.norm(d01, axis=1)
        l02 = np.linalg.norm(d02, axis=1)
        l12 = np.linalg.norm(v2 - v1, axis=1)
        max_edge = np.maximum(l01, np.maximum(l02, l12))
        area = 0.5 * np.linalg.norm(np.cross(d01, d02), axis=1)
        return (area < area_thresh) | (max_edge == 0)

    for rnd in range(max_rounds):
        sliver_mask = _detect_slivers(sub_f, sub_v)
        n_slivers = int(sliver_mask.sum())
        _split_log.debug(
            "[split] round %d: %d slivers  f=%d v=%d",
            rnd, n_slivers, sub_f.shape[0], sub_v.shape[0],
        )

        if n_slivers == 0:
            break

        edge_map = _build_edge_map(sub_f)
        faces_list = sub_f.tolist()
        processed = set()

        for fi in np.where(sliver_mask)[0]:
            if fi in processed:
                continue
            a, b, c = faces_list[fi]
            va, vb, vc = sub_v[a], sub_v[b], sub_v[c]
            lens = [
                np.linalg.norm(vb - va),  # edge a-b
                np.linalg.norm(vc - vb),  # edge b-c
                np.linalg.norm(va - vc),  # edge c-a
            ]
            # Longest edge endpoints
            longest = int(np.argmax(lens))
            pairs = [(a, b), (b, c), (c, a)]
            e0_idx, e1_idx = pairs[longest]

            # New midpoint vertex
            mid = (sub_v[e0_idx] + sub_v[e1_idx]) * 0.5
            new_vid = len(sub_v)
            sub_v = np.vstack([sub_v, mid[np.newaxis]])

            # Third vertex of the sliver (not on the longest edge)
            third = [x for x in (a, b, c) if x not in (e0_idx, e1_idx)][0]

            # Replace sliver face with two new faces
            faces_list[fi] = [new_vid, e0_idx, third]
            new_face_idx = len(faces_list)
            faces_list.append([new_vid, e1_idx, third])
            processed.add(fi)

            # Split the neighbor sharing the same edge (if any)
            key = (min(e0_idx, e1_idx), max(e0_idx, e1_idx))
            for nbr_fi in edge_map.get(key, []):
                if nbr_fi == fi or nbr_fi in processed:
                    continue
                na, nb, nc = faces_list[nbr_fi]
                nbr_third = [x for x in (na, nb, nc) if x not in (e0_idx, e1_idx)]
                if not nbr_third:
                    continue
                nbr_third = nbr_third[0]
                faces_list[nbr_fi] = [new_vid, e0_idx, nbr_third]
                faces_list.append([new_vid, e1_idx, nbr_third])
                processed.add(nbr_fi)

        sub_f = np.array(faces_list, dtype=np.int32)

    # Final residual check — caller uses this to decide whether to skip FMM
    n_remaining = int(_detect_slivers(sub_f, sub_v).sum()) if sub_f.shape[0] > 0 else 0
    if n_remaining > 0:
        _split_log.warning(
            "[split] %d slivers remain after %d rounds (f=%d v=%d) — FMM may hang",
            n_remaining, max_rounds, sub_f.shape[0], sub_v.shape[0],
        )
    return sub_v, sub_f, n_orig, n_remaining


# ────────────────────────────────────────────────────────────────────────────
# Shape-level preprocessing (once per shape, shared across all sources)
# ────────────────────────────────────────────────────────────────────────────
def load_mesh_and_components(mesh_npz: Path):
    """Load mesh, build vert adjacency, compute connected components.

    Returns dict with: vertices, faces, adj (csr), labels, main_label,
    in_main (bool array).
    """
    m = np.load(mesh_npz, allow_pickle=True)
    vertices = np.ascontiguousarray(m["vertices"], dtype=np.float64)
    faces = np.ascontiguousarray(m["faces"], dtype=np.int32)
    n_v = len(vertices)

    # Symmetric adjacency from triangle edges
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    data = np.ones(len(e), dtype=np.int8)
    A = sp.coo_matrix(
        (data, (e[:, 0], e[:, 1])), shape=(n_v, n_v)
    ).tocsr()
    A = A + A.T
    nc, labels = cg.connected_components(A, directed=False)

    sizes = np.bincount(labels)
    main_label = int(np.argmax(sizes))
    in_main = labels == main_label

    # Vertex -> incident face CSR (for fast per-patch face candidate union)
    rep = np.arange(len(faces), dtype=np.int64).repeat(3)
    vf = sp.coo_matrix(
        (np.ones(len(rep), dtype=np.int8),
         (faces.reshape(-1).astype(np.int64), rep)),
        shape=(n_v, len(faces)),
    ).tocsr()
    return {
        "vertices": vertices,
        "faces": faces,
        "adj_indptr": A.indptr,
        "adj_indices": A.indices,
        "vf_indptr": vf.indptr,
        "vf_indices": vf.indices,
        "labels": labels,
        "main_label": main_label,
        "in_main": in_main,
        "n_components": nc,
        "main_size": int(sizes[main_label]),
    }


# ────────────────────────────────────────────────────────────────────────────
# Bounded BFS patch extraction
# ────────────────────────────────────────────────────────────────────────────
def bounded_bfs_patch(
    adj_indptr: np.ndarray,
    adj_indices: np.ndarray,
    seed_verts: np.ndarray,
    cluster_inf_scratch: np.ndarray,  # bool array length n_v; True only on seed_verts (caller-managed)
    in_patch_scratch: np.ndarray,  # bool array length n_v; ASSUMED all-False on entry
    visited_list: list,             # mutable: filled with vert indices touched (for reset)
    buffer_hops: int,
    max_hops: int = 1000,
    max_patch_verts: int = 5000,
) -> tuple[np.ndarray, int]:
    """Grow patch ring-by-ring using raw CSR arrays. Uses caller-owned
    scratch buffer; caller resets it via visited_list afterwards.

    Stop criterion: the patch must contain (a) no current-cluster inf verts on
    the frontier, then (b) extend `buffer_hops` more rings. Other (non-cluster)
    inf verts on the frontier are NOT a reason to keep extending — they are
    treated as normal patch members so the BFS does not snowball across the
    mesh. Aborts with an empty patch if size exceeds `max_patch_verts`.

    Returns (patch_verts: int64 ndarray of patch vertex indices, hop count).
    """
    in_patch_scratch[seed_verts] = True
    visited_list.extend(seed_verts.tolist())
    cur = np.unique(np.asarray(seed_verts, dtype=np.int64))

    finite_buffer_done = 0
    hop = 0
    total = len(visited_list)
    while cur.size:
        # Use the per-cluster inf mask so that nearby other clusters don't
        # keep the BFS expanding indefinitely.
        if not bool(cluster_inf_scratch[cur].any()):
            finite_buffer_done += 1
            if finite_buffer_done > buffer_hops:
                break
        # Gather all neighbors of `cur` via direct CSR indptr/indices slicing
        starts = adj_indptr[cur]
        ends = adj_indptr[cur + 1]
        # Build concatenated neighbor index array
        counts = ends - starts
        if counts.sum() == 0:
            break
        nbrs_concat = np.concatenate([adj_indices[s:e] for s, e in zip(starts, ends)])
        nbrs_uniq = np.unique(nbrs_concat)
        new = nbrs_uniq[~in_patch_scratch[nbrs_uniq]]
        if new.size == 0:
            break
        in_patch_scratch[new] = True
        visited_list.extend(new.tolist())
        total += int(new.size)
        if total > max_patch_verts:
            # Abort: caller will treat as unrepairable
            return np.zeros(0, dtype=np.int64), hop
        cur = new
        hop += 1
        if hop > max_hops:
            break

    patch_verts = np.fromiter(visited_list, dtype=np.int64, count=len(visited_list))
    return patch_verts, hop


# ────────────────────────────────────────────────────────────────────────────
# Per-source repair (worker function)
# ────────────────────────────────────────────────────────────────────────────
def repair_one_source(
    src_v: int,
    dmesh: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    adj_indptr: np.ndarray,
    adj_indices: np.ndarray,
    vf_indptr: np.ndarray,
    vf_indices: np.ndarray,
    in_main: np.ndarray,
    buffer_hops: int,
    log: logging.Logger,
) -> dict:
    """Repair all main-component inf verts for one source via local patches.

    Returns dict with arrays for sparse repair file.
    """
    n_v = len(vertices)
    inf_mask = np.isinf(dmesh)
    target_inf = inf_mask & in_main
    n_target = int(target_inf.sum())

    log.info(
        "[src=%d] dmesh: V=%d  inf=%d  inf_in_main=%d  inf_singletons=%d",
        src_v, n_v, int(inf_mask.sum()), n_target,
        int(inf_mask.sum()) - n_target,
    )

    if n_target == 0:
        return {
            "source_mesh_vertex_index": np.int64(src_v),
            "repaired_vert_indices": np.zeros(0, dtype=np.int64),
            "repaired_distances": np.zeros(0, dtype=np.float64),
            "still_inf_vert_indices": np.zeros(0, dtype=np.int64),
            "repair_method": np.array(REPAIR_METHOD_TAG, dtype="U"),
            "n_clusters_repaired": np.int64(0),
            "n_clusters_total": np.int64(0),
            "elapsed_s": np.float64(0.0),
        }

    # Subgraph-CC clustering on inf verts (build sub-adj from raw CSR arrays)
    inf_idx = np.where(target_inf)[0]
    # Re-map: only consider edges to inf verts. Build COO from raw arrays.
    inf_set = np.zeros(len(in_main), dtype=np.int64)
    inf_set[inf_idx] = np.arange(len(inf_idx), dtype=np.int64) + 1  # 1-based marker
    rows_list = []
    cols_list = []
    for li, gi in enumerate(inf_idx):
        s, e = adj_indptr[gi], adj_indptr[gi + 1]
        nbrs = adj_indices[s:e]
        marks = inf_set[nbrs]
        keep = marks > 0
        if keep.any():
            rows_list.append(np.full(int(keep.sum()), li, dtype=np.int64))
            cols_list.append(marks[keep].astype(np.int64) - 1)
    if rows_list:
        rows = np.concatenate(rows_list)
        cols = np.concatenate(cols_list)
        sub_adj = sp.coo_matrix(
            (np.ones(len(rows), dtype=np.int8), (rows, cols)),
            shape=(len(inf_idx), len(inf_idx)),
        ).tocsr()
    else:
        sub_adj = sp.csr_matrix((len(inf_idx), len(inf_idx)), dtype=np.int8)
    sub_nc, sub_labels = cg.connected_components(sub_adj, directed=False)
    cluster_sizes = np.bincount(sub_labels)
    log.info(
        "[src=%d] inf clusters: n=%d  sizes min=%d max=%d median=%d",
        src_v, sub_nc, int(cluster_sizes.min()), int(cluster_sizes.max()),
        int(np.median(cluster_sizes)),
    )

    t0 = time.time()
    repaired_idx_all: list[np.ndarray] = []
    repaired_val_all: list[np.ndarray] = []
    still_inf_all: list[np.ndarray] = []
    n_clusters_repaired = 0

    # Caller-owned scratch buffers (re-used across clusters, scoped reset only)
    in_patch_scratch = np.zeros(n_v, dtype=bool)
    cluster_inf_scratch = np.zeros(n_v, dtype=bool)
    old_to_new = np.full(n_v, -1, dtype=np.int64)

    # Progress tracking
    _prog_t = time.time()
    _prog_log_every = max(20, sub_nc // 50)
    _max_patch = 0
    _max_subf = 0
    _fmm_total = 0.0
    _bfs_total = 0.0
    _aborted_patches = 0
    _tf = time.time()  # init for SLOW-cluster log safety

    for cid in range(sub_nc):
        if cid > 0 and cid % _prog_log_every == 0:
            log.info(
                "[src=%d] progress %d/%d clusters in %.1fs  "
                "max_patch_v=%d max_sub_f=%d  bfs=%.1fs fmm=%.1fs aborted=%d",
                src_v, cid, sub_nc, time.time() - _prog_t,
                _max_patch, _max_subf, _bfs_total, _fmm_total, _aborted_patches,
            )
        _t_cluster_start = time.time()
        seed = inf_idx[sub_labels == cid]
        # Per-cluster inf mask: True only for this cluster's seed verts
        cluster_inf_scratch[seed] = True
        visited: list = []
        _tb = time.time()
        patch_v_idx, _ = bounded_bfs_patch(
            adj_indptr, adj_indices, seed, cluster_inf_scratch,
            in_patch_scratch, visited, buffer_hops,
        )
        _bfs_total += time.time() - _tb
        # Scoped reset of cluster_inf mask
        cluster_inf_scratch[seed] = False
        if patch_v_idx.shape[0] == 0:
            # BFS aborted (patch too large): mark still_inf
            _aborted_patches += 1
            still_inf_all.append(seed.astype(np.int64))
            # in_patch_scratch was reset internally only for entries it added;
            # but on abort we may have entries — clean via visited list
            if visited:
                _v = np.fromiter(visited, dtype=np.int64, count=len(visited))
                in_patch_scratch[_v] = False
            continue
        if patch_v_idx.shape[0] > _max_patch:
            _max_patch = int(patch_v_idx.shape[0])

        n_pv = patch_v_idx.shape[0]
        old_to_new[patch_v_idx] = np.arange(n_pv, dtype=np.int64)

        # Candidate faces = union of incident faces of all patch verts (vf adj)
        f_starts = vf_indptr[patch_v_idx]
        f_ends = vf_indptr[patch_v_idx + 1]
        if (f_ends - f_starts).sum() == 0:
            cand_f = np.zeros(0, dtype=np.int64)
        else:
            cand_f = np.unique(
                np.concatenate([vf_indices[s:e] for s, e in zip(f_starts, f_ends)])
            )
        # Filter to faces fully inside the patch
        sub_faces = faces[cand_f]
        keep = in_patch_scratch[sub_faces].all(axis=1)
        sub_f = old_to_new[sub_faces[keep]].astype(np.int32)
        sub_v = np.ascontiguousarray(vertices[patch_v_idx], dtype=np.float64)

        if sub_f.shape[0] == 0:
            still_inf_all.append(seed.astype(np.int64))
            # Reset scratch
            in_patch_scratch[patch_v_idx] = False
            old_to_new[patch_v_idx] = -1
            continue

        # Split sliver triangles inside the local patch so FMM doesn't spin.
        # sub_v / sub_f are extended; new vertices (index >= n_orig_patch) get
        # MAX_DISTANCE init so FMM propagates into them from the finite boundary.
        # Original local indices [0..n_orig_patch) are unchanged, so seed_local
        # lookups below remain correct.
        _n_f_before = sub_f.shape[0]
        _n_v_before = sub_v.shape[0]
        sub_v, sub_f, n_orig_patch, _n_sliver_remain = _split_patch_slivers(sub_v, sub_f)
        log.info(
            "[src=%d] cid=%d: patch v=%d→%d  f=%d→%d  slivers_left=%d",
            src_v, cid, _n_v_before, sub_v.shape[0],
            _n_f_before, sub_f.shape[0], _n_sliver_remain,
        )
        if _n_sliver_remain > 0:
            log.warning(
                "[src=%d] cid=%d: %d slivers remain — skipping FMM, marking still-inf",
                src_v, cid, _n_sliver_remain,
            )
            still_inf_all.append(seed.astype(np.int64))
            in_patch_scratch[patch_v_idx] = False
            old_to_new[patch_v_idx] = -1
            continue

        # Build sub_init: original verts from MMP, new split verts = MAX_DISTANCE
        sub_init_orig = np.where(
            inf_mask[patch_v_idx], MAX_DISTANCE, dmesh[patch_v_idx]
        ).astype(np.float64)
        n_split = len(sub_v) - n_orig_patch
        if n_split > 0:
            sub_init = np.concatenate([
                sub_init_orig,
                np.full(n_split, MAX_DISTANCE, dtype=np.float64),
            ])
        else:
            sub_init = sub_init_orig
        n_seeded = int((sub_init < MAX_DISTANCE).sum())
        if n_seeded == 0:
            still_inf_all.append(seed.astype(np.int64))
            in_patch_scratch[patch_v_idx] = False
            old_to_new[patch_v_idx] = -1
            continue

        if sub_f.shape[0] > _max_subf:
            _max_subf = int(sub_f.shape[0])

        # Drop degenerate (zero-area) triangles — they cause `geodesic_distance_warm`
        # to enter an infinite loop / spin forever on the C side.
        _tri_v = sub_v[sub_f]  # (F,3,3)
        _e1 = _tri_v[:, 1] - _tri_v[:, 0]
        _e2 = _tri_v[:, 2] - _tri_v[:, 0]
        _area2 = np.linalg.norm(np.cross(_e1, _e2), axis=1)
        _keep_f = _area2 > 1e-12
        if not _keep_f.all():
            _n_drop = int((~_keep_f).sum())
            sub_f = np.ascontiguousarray(sub_f[_keep_f])
            if sub_f.shape[0] == 0:
                still_inf_all.append(seed.astype(np.int64))
                in_patch_scratch[patch_v_idx] = False
                old_to_new[patch_v_idx] = -1
                continue
            log.debug(
                "[src=%d] cid=%d dropped %d zero-area faces (kept %d)",
                src_v, cid, _n_drop, int(sub_f.shape[0]),
            )

        _tf = time.time()
        result = geodesic_distance_warm(sub_v, sub_f, sub_init)
        _fmm_total += time.time() - _tf

        seed_local = old_to_new[seed]
        seed_vals = result[seed_local]
        ok = seed_vals < MAX_DISTANCE - 1.0
        if ok.any():
            repaired_idx_all.append(seed[ok].astype(np.int64))
            repaired_val_all.append(seed_vals[ok].astype(np.float64))
            n_clusters_repaired += 1
        if (~ok).any():
            still_inf_all.append(seed[~ok].astype(np.int64))

        # Scoped reset of scratch buffers
        in_patch_scratch[patch_v_idx] = False
        old_to_new[patch_v_idx] = -1

        _cluster_dt = time.time() - _t_cluster_start
        if _cluster_dt > 2.0:
            log.info(
                "[src=%d] SLOW cluster cid=%d seed_n=%d patch_v=%d sub_f=%d "
                "fmm_dt=%.2fs total_dt=%.2fs",
                src_v, cid, int(seed.size), int(n_pv), int(sub_f.shape[0]),
                time.time() - _tf, _cluster_dt,
            )

    elapsed = time.time() - t0
    repaired_idx = (
        np.concatenate(repaired_idx_all)
        if repaired_idx_all else np.zeros(0, dtype=np.int64)
    )
    repaired_val = (
        np.concatenate(repaired_val_all)
        if repaired_val_all else np.zeros(0, dtype=np.float64)
    )
    still_inf = (
        np.concatenate(still_inf_all)
        if still_inf_all else np.zeros(0, dtype=np.int64)
    )
    log.info(
        "[src=%d] done in %.2fs  repaired=%d/%d verts (clusters %d/%d)  "
        "still_inf=%d  patch_aborts=%d  max_patch_v=%d  bfs=%.1fs fmm=%.1fs",
        src_v, elapsed, len(repaired_idx), n_target, n_clusters_repaired,
        sub_nc, len(still_inf), _aborted_patches, _max_patch,
        _bfs_total, _fmm_total,
    )

    return {
        "source_mesh_vertex_index": np.int64(src_v),
        "repaired_vert_indices": repaired_idx,
        "repaired_distances": repaired_val,
        "still_inf_vert_indices": still_inf,
        "repair_method": np.array(REPAIR_METHOD_TAG, dtype="U"),
        "n_clusters_repaired": np.int64(n_clusters_repaired),
        "n_clusters_total": np.int64(sub_nc),
        "elapsed_s": np.float64(elapsed),
    }


# ────────────────────────────────────────────────────────────────────────────
# Worker pool plumbing (multiprocessing)
# ────────────────────────────────────────────────────────────────────────────
_WORKER_CTX: dict = {}


def _worker_init(mesh_npz_str: str, log_level: str):
    """Per-worker one-time init: load mesh + adjacency."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=f"%(asctime)s [pid={os.getpid()}] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("repair_worker")
    log.info("worker init: loading mesh from %s", mesh_npz_str)
    t0 = time.time()
    bundle = load_mesh_and_components(Path(mesh_npz_str))
    log.info(
        "worker init done in %.1fs  V=%d  T=%d  n_comp=%d  main_size=%d",
        time.time() - t0,
        len(bundle["vertices"]),
        len(bundle["faces"]),
        bundle["n_components"],
        bundle["main_size"],
    )
    _WORKER_CTX["bundle"] = bundle
    _WORKER_CTX["log"] = log


def _worker_repair(args):
    """Worker entry: (src_v, dmesh_path, buffer_hops, out_path)."""
    src_v, dmesh_path, buffer_hops, out_path = args
    log = _WORKER_CTX["log"]
    bundle = _WORKER_CTX["bundle"]
    try:
        d = np.load(dmesh_path)
        dmesh = d["distances"][0].astype(np.float64)
        repair = repair_one_source(
            src_v=src_v,
            dmesh=dmesh,
            vertices=bundle["vertices"],
            faces=bundle["faces"],
            adj_indptr=bundle["adj_indptr"],
            adj_indices=bundle["adj_indices"],
            vf_indptr=bundle["vf_indptr"],
            vf_indices=bundle["vf_indices"],
            in_main=bundle["in_main"],
            buffer_hops=buffer_hops,
            log=log,
        )
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **repair)
        return {
            "src_v": src_v,
            "out_path": out_path,
            "ok": True,
            "n_repaired": int(len(repair["repaired_vert_indices"])),
            "n_still_inf": int(len(repair["still_inf_vert_indices"])),
            "elapsed_s": float(repair["elapsed_s"]),
        }
    except Exception as exc:
        log.error("[src=%d] worker exception: %s\n%s", src_v, exc, traceback.format_exc())
        return {"src_v": src_v, "ok": False, "error": str(exc)}


# ────────────────────────────────────────────────────────────────────────────
# Shape-level driver
# ────────────────────────────────────────────────────────────────────────────
def repair_shape(
    base: Path,
    buffer_hops: int,
    n_workers: int,
    only_source: int | None,
    dry_run: bool,
    log: logging.Logger,
) -> dict:
    mesh_npz = base / "geodesic_distance" / "embedded_mesh" / "geodesic_mesh_data.npz"
    cache_dir = base / "geodesic_distance_mmp_debug" / "mesh_batch_cache"
    out_dir = base / "geodesic_distance_mmp_debug" / "repair_partial"

    if not mesh_npz.exists():
        raise FileNotFoundError(f"mesh data missing: {mesh_npz}")
    if not cache_dir.exists():
        raise FileNotFoundError(f"mesh_batch_cache dir missing: {cache_dir}")

    # Enumerate cache files: mesh_batch_<src_v>_<src_v>.npz
    cache_files = sorted(cache_dir.glob("mesh_batch_*.npz"))
    log.info("base=%s  cache_files=%d", base, len(cache_files))
    if not cache_files:
        return {"base": str(base), "n_sources": 0, "error": "no cache files"}

    # Parse src_v from filename: 'mesh_batch_<a>_<b>.npz' (we expect a==b)
    tasks = []
    for f in cache_files:
        try:
            stem = f.stem  # 'mesh_batch_1007365_1007365'
            parts = stem.split("_")
            a = int(parts[-2])
            b = int(parts[-1])
            if a != b:
                log.warning("skipping non-singleton batch %s (a=%d b=%d)", f.name, a, b)
                continue
            src_v = a
        except (ValueError, IndexError):
            log.warning("can't parse src_v from %s — skipping", f.name)
            continue
        if only_source is not None and src_v != only_source:
            continue
        out_path = out_dir / f"repair_{src_v}.npz"
        tasks.append((src_v, str(f), buffer_hops, str(out_path)))

    log.info("scheduled %d source repair tasks (workers=%d)", len(tasks), n_workers)
    if dry_run:
        for src_v, f, _, op in tasks:
            log.info("DRY: would repair src=%d -> %s", src_v, op)
        return {"base": str(base), "n_sources": len(tasks), "dry_run": True}

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if n_workers <= 1:
        _worker_init(str(mesh_npz), "INFO")
        results = [_worker_repair(t) for t in tasks]
    else:
        with mp.get_context("fork").Pool(
            processes=n_workers,
            initializer=_worker_init,
            initargs=(str(mesh_npz), "INFO"),
        ) as pool:
            results = pool.map(_worker_repair, tasks)

    total = time.time() - t0
    n_ok = sum(1 for r in results if r.get("ok"))
    n_repaired = sum(r.get("n_repaired", 0) for r in results if r.get("ok"))
    n_inf = sum(r.get("n_still_inf", 0) for r in results if r.get("ok"))
    log.info(
        "shape done in %.1fs  ok=%d/%d  total_repaired=%d  total_still_inf=%d",
        total, n_ok, len(results), n_repaired, n_inf,
    )
    return {
        "base": str(base),
        "n_sources": len(results),
        "n_ok": n_ok,
        "total_repaired": n_repaired,
        "total_still_inf": n_inf,
        "elapsed_s": total,
        "results": results,
    }


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, type=Path,
                    help="Absolute path to sweep dir (parent of geodesic_distance_mmp_debug/).")
    ap.add_argument("--buffer-hops", type=int, default=3,
                    help="BFS hops of finite verts to include past the cluster boundary.")
    ap.add_argument("--n-workers", type=int, default=8,
                    help="Parallel workers (multiprocessing.Pool). 1 = no pool.")
    ap.add_argument("--only-source", type=int, default=None,
                    help="If set, repair only this source mesh-vertex index.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Enumerate sources; do NOT run FMM or save.")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("fmm_repair")

    t0 = time.time()
    summary = repair_shape(
        base=args.base,
        buffer_hops=args.buffer_hops,
        n_workers=args.n_workers,
        only_source=args.only_source,
        dry_run=args.dry_run,
        log=log,
    )
    log.info("ALL DONE in %.1fs  summary=%s",
             time.time() - t0,
             {k: v for k, v in summary.items() if k != "results"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
