#!/usr/bin/env python3
from __future__ import annotations
# Cap BLAS/OpenMP threads BEFORE numpy/scipy import to avoid 32xN oversubscription.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")
"""
Script A v3 — Unified-patch FMM repair for MMP-unreachable mesh vertices.

Key changes vs v2:
  - New BFS strategy: fixed `--buffer-hops` expansion from EACH individual inf
    vertex (not per-cluster BFS-until-clear). Default 3 hops.
  - Union-Find merges overlapping neighborhoods into groups.
  - Groups whose patch contains no Gaussian vertex are discarded (not marked
    still-inf — they are irrelevant to the final Gaussian geodesic output).
  - ONE FMM call per source on the unified sub-mesh built from all surviving
    groups. FMM handles the resulting disconnected sub-mesh correctly because
    each component self-seeds from its own finite MMP boundary.
  - Total patch vertex limit is --max-patch-verts (default 100000). If
    exceeded after discarding no-Gaussian groups, all inf verts for that
    source are marked still-inf.

For one shape `--base`:
  1. Load embedded mesh + Gaussian vertex indices + per-source MMP cache.
  2. Build adjacency (one-time per shape).
  3. For each source:
       a. Find inf mesh verts in main component.
       b. BFS exactly `buffer_hops` hops from each inf vert.
       c. Union-Find: merge neighborhoods that share any vertex.
       d. Discard groups with no Gaussian vertex in their patch.
       e. If total patch size > max_patch_verts → mark all still-inf.
       f. Build unified sub-mesh, run ONE warm-start FMM.
       g. Map repaired distances back to global vert indices.
  4. Save per-source sparse repair NPZ at
       <base>/geodesic_distance_mmp_debug/repair_partial/repair_<src_v>.npz
     (same format as v2).

Usage:
  python compute_fmm_sentinel_repair_v3.py \\
      --base /abs/path/to/sweep_dir \\
      [--buffer-hops 2] [--max-patch-verts 500000]
      [--n-workers 8] [--only-source SRC_V] [--dry-run]
"""

import argparse
import ctypes
import logging
import multiprocessing as mp
from multiprocessing.sharedctypes import RawArray
import os
import sys
import time
import traceback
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

REPAIR_METHOD_TAG = "unified_patch_fmm_v3"

# The C FMM implementation (globals.hpp) uses MAX_DISTANCE=999 internally,
# regardless of the Python-level MAX_DISTANCE=9999999. Unreachable vertices
# get U=999. We use this to distinguish truly-repaired from still-unreachable.
_C_MAX_DISTANCE = 999.0


# ────────────────────────────────────────────────────────────────────────────
# Union-Find (path-compressed, union-by-rank)
# ────────────────────────────────────────────────────────────────────────────
class UnionFind:
    __slots__ = ("parent", "rank")

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]  # path halving
            x = self.parent[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1


# ────────────────────────────────────────────────────────────────────────────
# Fixed-hop BFS from a single vertex (Python-set, small patch)
# ────────────────────────────────────────────────────────────────────────────
def _bfs_fixed_hops(
    start_v: int,
    adj_indptr,   # list (pre-converted from np array)
    adj_indices,  # list
    n_hops: int,
) -> set:
    """Return set of global vertex indices reachable in at most n_hops steps."""
    visited: set = {start_v}
    frontier = [start_v]
    for _ in range(n_hops):
        nxt = []
        for v in frontier:
            s, e = adj_indptr[v], adj_indptr[v + 1]
            for w in adj_indices[s:e]:
                if w not in visited:
                    visited.add(w)
                    nxt.append(w)
        frontier = nxt
        if not frontier:
            break
    return visited


# ────────────────────────────────────────────────────────────────────────────
# Shape-level preprocessing (once per shape, shared across all sources)
# ────────────────────────────────────────────────────────────────────────────
def load_mesh_and_components(mesh_npz: Path) -> dict:
    """Load mesh, build vert adjacency, compute connected components.

    Returns dict with: vertices, faces, adj_indptr, adj_indices,
    vf_indptr, vf_indices, labels, main_label, in_main,
    n_components, main_size, gaussian_vert_mask.
    """
    m = np.load(mesh_npz, allow_pickle=True)
    vertices = np.ascontiguousarray(m["vertices"], dtype=np.float64)
    faces = np.ascontiguousarray(m["faces"], dtype=np.int32)
    n_v = len(vertices)

    # Gaussian vertex mask
    gauss_idx = m["gaussian_vertex_indices"].astype(np.int64)
    gaussian_vert_mask = np.zeros(n_v, dtype=bool)
    gaussian_vert_mask[gauss_idx] = True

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

    # Vertex → incident face CSR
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
        "gaussian_vert_mask": gaussian_vert_mask,
    }


# ────────────────────────────────────────────────────────────────────────────
# FMM call with per-source timeout
# geodesic_distance_warm is a C extension that can hang in an infinite loop
# (Split() in globals.hpp cycles on certain mesh configurations). The only
# reliable kill is SIGKILL on the process running the C code.
# ────────────────────────────────────────────────────────────────────────────
def _fmm_target(raw: RawArray, sub_v_bytes: bytes, sub_f_bytes: bytes,
                sub_init_bytes: bytes, n_faces: int) -> None:
    """Child process: run FMM and write result to shared RawArray."""
    import numpy as np
    from distance.external.fmm.fmmdist import geodesic_distance_warm as _gdw
    sv = np.frombuffer(sub_v_bytes, dtype=np.float64).reshape(-1, 3).copy()
    sf = np.frombuffer(sub_f_bytes, dtype=np.int32).reshape(n_faces, 3).copy()
    si = np.frombuffer(sub_init_bytes, dtype=np.float64).copy()
    result = _gdw(sv, sf, si)
    np.frombuffer(raw, dtype=np.float64)[:] = result


def _call_fmm_with_timeout(
    sub_v: np.ndarray,
    sub_f: np.ndarray,
    sub_init: np.ndarray,
    timeout_s: float,
    log: logging.Logger,
    src_v: int,
) -> np.ndarray | None:
    """
    Run geodesic_distance_warm in a child process.
    Returns the result array, or None if the child timed out (all verts → still-inf).
    """
    n = len(sub_v)
    raw = RawArray(ctypes.c_double, n)
    p = mp.get_context("fork").Process(
        target=_fmm_target,
        args=(raw, sub_v.tobytes(), sub_f.tobytes(), sub_init.tobytes(), sub_f.shape[0]),
    )
    p.start()
    p.join(timeout=timeout_s)
    if p.is_alive():
        log.warning(
            "[src=%d] FMM timed out after %.0fs — killing child, marking still-inf",
            src_v, timeout_s,
        )
        p.kill()
        p.join()
        return None
    if p.exitcode != 0:
        raise RuntimeError(f"FMM child exited with code {p.exitcode}")
    return np.frombuffer(raw, dtype=np.float64).copy()


# ────────────────────────────────────────────────────────────────────────────
# Per-source repair — v3 algorithm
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
    gaussian_vert_mask: np.ndarray,
    buffer_hops: int,
    max_patch_verts: int,
    log: logging.Logger,
    fmm_timeout_s: float = 0.0,
) -> dict:
    n_v = len(vertices)
    inf_mask = np.isinf(dmesh)
    target_inf = inf_mask & in_main
    n_target = int(target_inf.sum())

    log.info(
        "[src=%d] V=%d  inf=%d  inf_in_main=%d",
        src_v, n_v, int(inf_mask.sum()), n_target,
    )

    _empty = {
        "source_mesh_vertex_index": np.int64(src_v),
        "repaired_vert_indices": np.zeros(0, dtype=np.int64),
        "repaired_distances": np.zeros(0, dtype=np.float64),
        "still_inf_vert_indices": np.zeros(0, dtype=np.int64),
        "repair_method": np.array(REPAIR_METHOD_TAG, dtype="U"),
        "n_clusters_repaired": np.int64(0),
        "n_clusters_total": np.int64(0),
        "elapsed_s": np.float64(0.0),
    }
    if n_target == 0:
        return _empty

    inf_idx = np.where(target_inf)[0]  # global indices of inf verts in main comp
    n_inf = len(inf_idx)

    # ── Step 1: fixed buffer_hops BFS from each inf vert + union-find ────────
    t_bfs = time.time()
    adj_indptr_list = adj_indptr.tolist()
    adj_indices_list = adj_indices.tolist()

    uf = UnionFind(n_inf)
    # vertex → index in inf_idx that first claimed it (-1 = unclaimed)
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

    bfs_elapsed = time.time() - t_bfs
    log.info(
        "[src=%d] BFS done in %.2fs  n_inf=%d  buffer_hops=%d",
        src_v, bfs_elapsed, n_inf, buffer_hops,
    )

    # ── Step 2: group inf verts by union-find root ────────────────────────────
    from collections import defaultdict
    group_members: dict[int, list[int]] = defaultdict(list)
    for ii in range(n_inf):
        group_members[uf.find(ii)].append(ii)

    n_groups_total = len(group_members)
    log.info("[src=%d] union-find groups: %d", src_v, n_groups_total)

    # ── Step 3: build patch per group, discard no-Gaussian groups ─────────────
    # Each group's patch = union of its members' neighborhoods.
    surviving_groups: list[tuple[np.ndarray, np.ndarray]] = []
    # (patch_verts_sorted, group_inf_global)

    for root, members in group_members.items():
        patch_set: set = set()
        for ii in members:
            patch_set.update(all_patch_sets[ii])

        # Discard groups with no Gaussian vertex in the patch
        patch_arr = np.fromiter(patch_set, dtype=np.int64)
        if not gaussian_vert_mask[patch_arr].any():
            continue

        group_inf_global = inf_idx[members]
        surviving_groups.append((patch_arr, group_inf_global))

    n_groups_surviving = len(surviving_groups)
    log.info(
        "[src=%d] surviving groups (has Gaussian): %d / %d",
        src_v, n_groups_surviving, n_groups_total,
    )

    if n_groups_surviving == 0:
        return _empty

    # ── Step 4: check total patch size ────────────────────────────────────────
    total_patch_verts = len({v for pv, _ in surviving_groups for v in pv.tolist()})
    log.info("[src=%d] total unified patch verts: %d (limit %d)", src_v, total_patch_verts, max_patch_verts)

    if total_patch_verts > max_patch_verts:
        all_inf_verts = np.concatenate([gi for _, gi in surviving_groups])
        log.warning(
            "[src=%d] patch too large (%d > %d) — marking %d inf verts as still-inf",
            src_v, total_patch_verts, max_patch_verts, len(all_inf_verts),
        )
        res = dict(_empty)
        res["still_inf_vert_indices"] = np.unique(all_inf_verts).astype(np.int64)
        res["n_clusters_total"] = np.int64(n_groups_total)
        return res

    # ── Step 5: build unified sub-mesh ───────────────────────────────────────
    t0 = time.time()

    all_patch_verts_union: set = set()
    all_inf_global: list[np.ndarray] = []
    for pv, gi in surviving_groups:
        all_patch_verts_union.update(pv.tolist())
        all_inf_global.append(gi)

    patch_verts_sorted = np.array(sorted(all_patch_verts_union), dtype=np.int64)
    n_pv = len(patch_verts_sorted)

    # Local index mapping
    old_to_new = np.full(n_v, -1, dtype=np.int64)
    old_to_new[patch_verts_sorted] = np.arange(n_pv, dtype=np.int64)

    # Candidate faces: incident faces of all patch verts (via vf CSR)
    f_starts = vf_indptr[patch_verts_sorted]
    f_ends = vf_indptr[patch_verts_sorted + 1]
    if (f_ends - f_starts).sum() > 0:
        cand_f = np.unique(
            np.concatenate([vf_indices[s:e] for s, e in zip(f_starts, f_ends)])
        )
        # Keep only faces fully inside patch
        sub_faces_global = faces[cand_f]
        in_patch_mask = np.zeros(n_v, dtype=bool)
        in_patch_mask[patch_verts_sorted] = True
        keep = in_patch_mask[sub_faces_global].all(axis=1)
        sub_f = old_to_new[sub_faces_global[keep]].astype(np.int32)
    else:
        sub_f = np.zeros((0, 3), dtype=np.int32)

    sub_v = np.ascontiguousarray(vertices[patch_verts_sorted], dtype=np.float64)

    if sub_f.shape[0] == 0:
        all_inf = np.unique(np.concatenate(all_inf_global)).astype(np.int64)
        res = dict(_empty)
        res["still_inf_vert_indices"] = all_inf
        res["n_clusters_total"] = np.int64(n_groups_total)
        elapsed = time.time() - t0
        res["elapsed_s"] = np.float64(elapsed)
        log.warning("[src=%d] no faces in unified patch — still-inf", src_v)
        return res

    # ── Step 6: build warm-start init distances ───────────────────────────────
    # MMP finite → use MMP value; inf → MAX_DISTANCE
    sub_init = np.where(
        inf_mask[patch_verts_sorted], MAX_DISTANCE, dmesh[patch_verts_sorted]
    ).astype(np.float64)

    n_seeded = int((sub_init < MAX_DISTANCE).sum())
    if n_seeded == 0:
        all_inf = np.unique(np.concatenate(all_inf_global)).astype(np.int64)
        res = dict(_empty)
        res["still_inf_vert_indices"] = all_inf
        res["n_clusters_total"] = np.int64(n_groups_total)
        res["elapsed_s"] = np.float64(time.time() - t0)
        log.warning("[src=%d] no finite seeds in unified patch — still-inf", src_v)
        return res

    # ── Step 7: drop degenerate (zero-area) triangles ────────────────────────
    n_f_before = sub_f.shape[0]
    _tv = sub_v[sub_f]
    _e1 = _tv[:, 1] - _tv[:, 0]
    _e2 = _tv[:, 2] - _tv[:, 0]
    _area2 = np.linalg.norm(np.cross(_e1, _e2), axis=1)
    _keep_f = _area2 > 1e-12
    if not _keep_f.all():
        sub_f = np.ascontiguousarray(sub_f[_keep_f])
        log.info("[src=%d] zero-area filter: %d→%d faces", src_v, n_f_before, sub_f.shape[0])
        if sub_f.shape[0] == 0:
            all_inf = np.unique(np.concatenate(all_inf_global)).astype(np.int64)
            res = dict(_empty)
            res["still_inf_vert_indices"] = all_inf
            res["n_clusters_total"] = np.int64(n_groups_total)
            res["elapsed_s"] = np.float64(time.time() - t0)
            log.warning("[src=%d] all faces degenerate after area filter", src_v)
            return res

    # ── Step 8: ONE FMM call per source ──────────────────────────────────────
    log.info(
        "[src=%d] running FMM: sub_v=%d sub_f=%d seeded=%d timeout=%.0fs",
        src_v, sub_v.shape[0], sub_f.shape[0], n_seeded,
        fmm_timeout_s if fmm_timeout_s > 0 else -1,
    )
    t_fmm = time.time()
    if fmm_timeout_s > 0:
        fmm_result = _call_fmm_with_timeout(sub_v, sub_f, sub_init, fmm_timeout_s, log, src_v)
    else:
        fmm_result = geodesic_distance_warm(sub_v, sub_f, sub_init)
    fmm_elapsed = time.time() - t_fmm

    if fmm_result is None:
        # Timeout: mark all inf verts in this source as still-inf
        all_inf = np.unique(np.concatenate(all_inf_global)).astype(np.int64)
        res = dict(_empty)
        res["still_inf_vert_indices"] = all_inf
        res["n_clusters_total"] = np.int64(n_groups_total)
        res["elapsed_s"] = np.float64(fmm_elapsed)
        log.warning("[src=%d] FMM timed out — %d verts marked still-inf", src_v, len(all_inf))
        return res

    log.info("[src=%d] FMM done in %.2fs", src_v, fmm_elapsed)

    # ── Step 9: extract repairs ───────────────────────────────────────────────
    repaired_idx_all: list[np.ndarray] = []
    repaired_val_all: list[np.ndarray] = []
    still_inf_all: list[np.ndarray] = []
    n_groups_repaired = 0

    for pv, gi in surviving_groups:
        local_idx = old_to_new[gi]
        # Some gi may have been added as split verts don't map to gi, so check -1
        valid = local_idx >= 0
        if not valid.all():
            still_inf_all.append(gi[~valid].astype(np.int64))

        valid_local = local_idx[valid]
        valid_global = gi[valid]
        if valid_local.size == 0:
            continue

        vals = fmm_result[valid_local]
        ok = vals < _C_MAX_DISTANCE
        if ok.any():
            repaired_idx_all.append(valid_global[ok].astype(np.int64))
            repaired_val_all.append(vals[ok].astype(np.float64))
            n_groups_repaired += 1
        if (~ok).any():
            still_inf_all.append(valid_global[~ok].astype(np.int64))

    elapsed = time.time() - t0
    repaired_idx = (
        np.concatenate(repaired_idx_all) if repaired_idx_all
        else np.zeros(0, dtype=np.int64)
    )
    repaired_val = (
        np.concatenate(repaired_val_all) if repaired_val_all
        else np.zeros(0, dtype=np.float64)
    )
    still_inf = (
        np.concatenate(still_inf_all) if still_inf_all
        else np.zeros(0, dtype=np.int64)
    )

    log.info(
        "[src=%d] done in %.2fs  repaired=%d/%d  groups %d/%d  still_inf=%d  "
        "bfs=%.2fs fmm=%.2fs",
        src_v, elapsed, len(repaired_idx), n_target,
        n_groups_repaired, n_groups_surviving, len(still_inf),
        bfs_elapsed, fmm_elapsed,
    )

    return {
        "source_mesh_vertex_index": np.int64(src_v),
        "repaired_vert_indices": repaired_idx,
        "repaired_distances": repaired_val,
        "still_inf_vert_indices": still_inf,
        "repair_method": np.array(REPAIR_METHOD_TAG, dtype="U"),
        "n_clusters_repaired": np.int64(n_groups_repaired),
        "n_clusters_total": np.int64(n_groups_total),
        "elapsed_s": np.float64(elapsed),
    }


# ────────────────────────────────────────────────────────────────────────────
# Worker pool plumbing
# ────────────────────────────────────────────────────────────────────────────
_WORKER_CTX: dict = {}


def _worker_init(mesh_npz_str: str, log_level: str, fmm_timeout_s: float = 0.0):
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=f"%(asctime)s [pid={os.getpid()}] %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("repair_worker_v3")
    log.info("worker init: loading mesh from %s", mesh_npz_str)
    t0 = time.time()
    bundle = load_mesh_and_components(Path(mesh_npz_str))
    log.info(
        "worker init done in %.1fs  V=%d  T=%d  n_comp=%d  main_size=%d  gauss_verts=%d",
        time.time() - t0,
        len(bundle["vertices"]),
        len(bundle["faces"]),
        bundle["n_components"],
        bundle["main_size"],
        int(bundle["gaussian_vert_mask"].sum()),
    )
    _WORKER_CTX["bundle"] = bundle
    _WORKER_CTX["log"] = log
    _WORKER_CTX["fmm_timeout_s"] = fmm_timeout_s


def _worker_repair(args):
    src_v, dmesh_path, buffer_hops, max_patch_verts, out_path = args
    log = _WORKER_CTX["log"]
    bundle = _WORKER_CTX["bundle"]
    fmm_timeout_s = _WORKER_CTX.get("fmm_timeout_s", 0.0)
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
            gaussian_vert_mask=bundle["gaussian_vert_mask"],
            buffer_hops=buffer_hops,
            max_patch_verts=max_patch_verts,
            log=log,
            fmm_timeout_s=fmm_timeout_s,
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
    max_patch_verts: int,
    n_workers: int,
    only_source: int | None,
    dry_run: bool,
    log: logging.Logger,
    fmm_timeout_s: float = 0.0,
    skip_existing: bool = False,
) -> dict:
    mesh_npz = base / "geodesic_distance" / "embedded_mesh" / "geodesic_mesh_data.npz"
    cache_dir = base / "geodesic_distance_mmp_debug" / "mesh_batch_cache"
    out_dir = base / "geodesic_distance_mmp_debug" / "repair_partial"

    if not mesh_npz.exists():
        raise FileNotFoundError(f"mesh data missing: {mesh_npz}")
    if not cache_dir.exists():
        raise FileNotFoundError(f"mesh_batch_cache dir missing: {cache_dir}")

    cache_files = sorted(cache_dir.glob("mesh_batch_*.npz"))
    # Exclude .bak files (they have extra suffixes)
    cache_files = [f for f in cache_files if f.suffix == ".npz"
                   and ".bak" not in f.name]
    log.info("base=%s  cache_files=%d", base, len(cache_files))
    if not cache_files:
        return {"base": str(base), "n_sources": 0, "error": "no cache files"}

    tasks = []
    for f in cache_files:
        try:
            stem = f.stem
            parts = stem.split("_")
            a = int(parts[-2])
            b = int(parts[-1])
            if a != b:
                log.warning("skipping non-singleton batch %s", f.name)
                continue
            src_v = a
        except (ValueError, IndexError):
            log.warning("can't parse src_v from %s — skipping", f.name)
            continue
        if only_source is not None and src_v != only_source:
            continue
        out_path = out_dir / f"repair_{src_v}.npz"
        if skip_existing and out_path.exists():
            log.info("skipping existing src=%d", src_v)
            continue
        tasks.append((src_v, str(f), buffer_hops, max_patch_verts, str(out_path)))

    log.info("scheduled %d source repair tasks (workers=%d)", len(tasks), n_workers)
    if dry_run:
        for src_v, f, _, _, op in tasks:
            log.info("DRY: would repair src=%d -> %s", src_v, op)
        return {"base": str(base), "n_sources": len(tasks), "dry_run": True}

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Pool workers are daemon processes — they cannot spawn children.
    # _call_fmm_with_timeout spawns a child, so timeout requires sequential (main process) execution.
    if fmm_timeout_s > 0 and n_workers > 1:
        log.info(
            "fmm_timeout_s=%.0f: pool workers are daemon and cannot spawn children — "
            "forcing sequential execution (n_workers=1)",
            fmm_timeout_s,
        )
        n_workers = 1

    if n_workers <= 1:
        _worker_init(str(mesh_npz), "INFO", fmm_timeout_s)
        results = [_worker_repair(t) for t in tasks]
    else:
        with mp.get_context("fork").Pool(
            processes=n_workers,
            initializer=_worker_init,
            initargs=(str(mesh_npz), "INFO", fmm_timeout_s),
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
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--base", required=True, type=Path,
                    help="Absolute path to sweep dir (parent of geodesic_distance_mmp_debug/).")
    ap.add_argument("--buffer-hops", type=int, default=2,
                    help="Fixed BFS hops from each inf vertex (default: 2).")
    ap.add_argument("--max-patch-verts", type=int, default=500000,
                    help="Max total unified patch verts per source (default: 500000).")
    ap.add_argument("--n-workers", type=int, default=8,
                    help="Parallel workers (multiprocessing.Pool). 1 = no pool.")
    ap.add_argument("--only-source", type=int, default=None,
                    help="If set, repair only this source mesh-vertex index.")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip sources that already have a repair NPZ output.")
    ap.add_argument("--fmm-timeout", type=float, default=60.0,
                    help="Per-source FMM timeout in seconds (0 = no timeout). Default: 60.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Enumerate sources; do NOT run FMM or save.")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("fmm_repair_v3")

    t0 = time.time()
    summary = repair_shape(
        base=args.base,
        buffer_hops=args.buffer_hops,
        max_patch_verts=args.max_patch_verts,
        n_workers=args.n_workers,
        only_source=args.only_source,
        dry_run=args.dry_run,
        log=log,
        fmm_timeout_s=args.fmm_timeout,
        skip_existing=args.skip_existing,
    )
    log.info(
        "ALL DONE in %.1fs  summary=%s",
        time.time() - t0,
        {k: v for k, v in summary.items() if k != "results"},
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
