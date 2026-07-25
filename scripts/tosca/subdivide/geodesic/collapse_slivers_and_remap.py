#!/usr/bin/env python
"""
Phase 2: Collapse sliver triangles in the embedded mesh, compact vertex array,
and translate all downstream geodesic artefacts.

For one sweep dir:
  --sweep TrainData/.../sweep_u17

Reads:
  <sweep>/geodesic_distance/embedded_mesh/geodesic_mesh_data.npz
  <sweep>/geodesic_distance_mmp_debug/mesh_batch_cache/mesh_batch_*.npz
  <sweep>/geodesic_distance_mmp_debug/gt_partial/sources_batch_*.npz
  <sweep>/geodesic_distance/gt_geodesic.npz                  (optional)
  <sweep>/geodesic_distance/mesh_batch_cache/source_*.npz    (optional, legacy)

Writes in-place after creating .bak_pre_collapse_<TS> copies; writes a
collapse_stats.json next to the mesh NPZ.

Algorithm (see /memories/session/plan.md "Algorithm Details"):
  - sliver iff area<(L*1e-5)**2 OR shortest_height<L*1e-5  (L=median edge len)
  - SOURCE_VERTS = union(source_indices over all mesh_batch_cache/*.npz)  HARD
  - GAUSSIAN_VERTS = gaussian_vertex_indices                              SOFT
  - per sliver: shortest legal edge; legality: both endpts not both SOURCE
  - winner priority: SOURCE > GAUSSIAN > lower-index
  - union-find -> remap[]; compact vertex array; new_v_id = old_to_new[remap[v]]
  - 1 round; if slivers remain -> exit non-zero with diag dump
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------------------
# Union-Find
# ---------------------------------------------------------------------------
class UF:
    __slots__ = ("p",)

    def __init__(self, n: int):
        self.p = np.arange(n, dtype=np.int64)

    def find(self, x: int) -> int:
        p = self.p
        # path compression (iterative)
        r = x
        while p[r] != r:
            r = p[r]
        while p[x] != r:
            nxt = p[x]
            p[x] = r
            x = nxt
        return r

    def union_loser_to_winner(self, loser: int, winner: int) -> bool:
        rl = self.find(loser)
        rw = self.find(winner)
        if rl == rw:
            return False
        self.p[rl] = rw
        return True


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def _triangle_metrics(V: np.ndarray, F: np.ndarray):
    """Return (min_angle_deg[T], edge_lens[T,3]).

    edge_lens columns correspond to edges (v1-v2, v2-v0, v0-v1) i.e. opposite vertex 0,1,2.
    Smallest angle is opposite the shortest edge.
    """
    p0 = V[F[:, 0]]
    p1 = V[F[:, 1]]
    p2 = V[F[:, 2]]
    e0 = p2 - p1  # opposite v0
    e1 = p0 - p2  # opposite v1
    e2 = p1 - p0  # opposite v2
    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)
    edge_lens = np.stack([l0, l1, l2], axis=1)
    sorted_e = np.sort(edge_lens, axis=1)  # [min, med, max]
    a = sorted_e[:, 0]
    b = sorted_e[:, 1]
    c = sorted_e[:, 2]
    # min angle is opposite shortest edge: cos = (b^2 + c^2 - a^2)/(2 b c)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos_min = np.where((b > 0) & (c > 0), (b * b + c * c - a * a) / (2.0 * b * c), 1.0)
    cos_min = np.clip(cos_min, -1.0, 1.0)
    min_ang_deg = np.degrees(np.arccos(cos_min))
    # degenerate: zero-length edges -> angle 0
    min_ang_deg = np.where((a == 0) | (b == 0) | (c == 0), 0.0, min_ang_deg)
    return min_ang_deg, edge_lens


def _all_edge_lengths(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Unique-undirected edge lengths; OK to approximate via per-face edges."""
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e = np.concatenate(
        [
            np.linalg.norm(p1 - p0, axis=1),
            np.linalg.norm(p2 - p1, axis=1),
            np.linalg.norm(p0 - p2, axis=1),
        ]
    )
    return e


# ---------------------------------------------------------------------------
# Per-shape work
# ---------------------------------------------------------------------------
def collapse_sweep(sweep: Path, angle_thresh: float, edge_guard_factor: float, max_rounds: int, dry_run: bool, debug_dir: Path | None):
    geo_dir = sweep / "geodesic_distance"
    mesh_path = geo_dir / "embedded_mesh" / "geodesic_mesh_data.npz"
    if not mesh_path.exists():
        raise FileNotFoundError(f"missing mesh: {mesh_path}")

    debug_root = sweep / "geodesic_distance_mmp_debug"
    legacy_cache = geo_dir / "mesh_batch_cache"

    cache_files: list[Path] = []
    if (debug_root / "mesh_batch_cache").exists():
        cache_files.extend(sorted((debug_root / "mesh_batch_cache").glob("*.npz")))
    if legacy_cache.exists():
        cache_files.extend(sorted(legacy_cache.glob("*.npz")))

    gt_partial_files = (
        sorted((debug_root / "gt_partial").glob("*.npz"))
        if (debug_root / "gt_partial").exists()
        else []
    )
    gt_aggregate = geo_dir / "gt_geodesic.npz"

    print(f"[{sweep.name}] mesh={mesh_path.name}  cache={len(cache_files)}  partial={len(gt_partial_files)}  agg={'yes' if gt_aggregate.exists() else 'no'}")

    # --- load mesh
    md = np.load(mesh_path, allow_pickle=True)
    V = md["vertices"]                       # (V,3) f64
    F = md["faces"].astype(np.int64)         # (T,3)
    gvi = md["gaussian_vertex_indices"].astype(np.int64)
    main_mask = md["main_component_vertex_mask"]
    Vn = int(V.shape[0])
    Tn = int(F.shape[0])
    print(f"  V={Vn}  T={Tn}  n_gauss={gvi.size}")

    # --- gather SOURCE_VERTS from caches
    SRC = set()
    for cf in cache_files:
        with np.load(cf, allow_pickle=True) as z:
            for s in np.atleast_1d(z["source_indices"]).astype(np.int64).tolist():
                SRC.add(int(s))
    GAUSS = set(gvi.tolist())
    print(f"  |SRC|={len(SRC)}  |GAUSS|={len(GAUSS)}")

    # SOURCE_VERTS in CURRENT (possibly already-translated) coordinates; updated across rounds.
    SRC_current = set(int(s) for s in SRC)
    GAUSS_current = set(gvi.tolist())

    # Running cumulative remap from original V_ids to current V_ids (after each round's compaction).
    cum_old_to_current = np.arange(Vn, dtype=np.int64)

    cur_V = V
    cur_F = F.astype(np.int64)
    cur_gvi = gvi.copy()

    # orig_for_cur[i] = index in the original V array that current vertex i came from.
    # Includes orphan vertices added in each round (Gaussian losers preserved in place).
    orig_for_cur = np.arange(Vn, dtype=np.int64)

    L_initial = float(np.median(_all_edge_lengths(cur_V, cur_F)))
    edge_bound = L_initial * edge_guard_factor
    print(f"  L_median={L_initial:.6e}  angle_thresh={angle_thresh}  edge_bound={edge_bound:.6e}  max_rounds={max_rounds}")

    rounds_log = []
    total_collapses = 0
    total_double_gauss = 0
    total_skip_all_src = 0
    total_degen_dropped = 0

    for rd in range(1, max_rounds + 1):
        min_ang_deg, edge_lens = _triangle_metrics(cur_V, cur_F)
        shortest = edge_lens.min(axis=1)
        sliver_mask = (min_ang_deg < angle_thresh) & (shortest <= edge_bound)
        n_sliver = int(sliver_mask.sum())
        n_lt_0p1 = int((min_ang_deg < 0.1).sum())
        n_lt_1 = int((min_ang_deg < 1.0).sum())
        print(f"  [round {rd}] V={cur_V.shape[0]} T={cur_F.shape[0]} slivers={n_sliver} (<0.1\u00b0={n_lt_0p1} <1\u00b0={n_lt_1})")
        if n_sliver == 0:
            rounds_log.append({"round": rd, "slivers_before": 0, "collapses": 0})
            break

        Vn_cur = cur_V.shape[0]
        uf = UF(Vn_cur)
        sliver_idx = np.flatnonzero(sliver_mask)
        n_double_gauss = 0
        n_skip = 0
        n_unioned = 0

        def prio(v: int) -> int:
            if v in SRC_current:
                return 2
            if v in GAUSS_current:
                return 1
            return 0

        for ti in sliver_idx:
            verts = cur_F[ti]
            edges = [
                (float(edge_lens[ti, 0]), int(verts[1]), int(verts[2])),
                (float(edge_lens[ti, 1]), int(verts[2]), int(verts[0])),
                (float(edge_lens[ti, 2]), int(verts[0]), int(verts[1])),
            ]
            edges.sort(key=lambda e: e[0])
            chosen = None
            for length, a, b in edges:
                pa, pb = prio(a), prio(b)
                if pa == 2 and pb == 2:
                    continue
                chosen = (length, a, b, pa, pb)
                break
            if chosen is None:
                n_skip += 1
                continue
            length, a, b, pa, pb = chosen
            if pa > pb:
                winner, loser = a, b
            elif pb > pa:
                winner, loser = b, a
            else:
                if a < b:
                    winner, loser = a, b
                else:
                    winner, loser = b, a
                if pa == 1:
                    n_double_gauss += 1
            if uf.union_loser_to_winner(loser, winner):
                n_unioned += 1

        # build round-local remap & compaction
        remap_local = np.array([uf.find(i) for i in range(Vn_cur)], dtype=np.int64)
        surviving = np.unique(remap_local)
        local_o2n = np.full(Vn_cur, -1, dtype=np.int64)
        local_o2n[surviving] = np.arange(surviving.size, dtype=np.int64)
        # update cumulative map from original ids
        cum_old_to_current = local_o2n[remap_local[cum_old_to_current]]

        new_cur_V = cur_V[surviving]
        new_orig_for_cur = orig_for_cur[surviving]
        new_F_full = local_o2n[remap_local[cur_F]]
        deg = (
            (new_F_full[:, 0] == new_F_full[:, 1])
            | (new_F_full[:, 1] == new_F_full[:, 2])
            | (new_F_full[:, 0] == new_F_full[:, 2])
        )
        new_cur_F = new_F_full[~deg]
        n_degen = int(deg.sum())

        # Preserve Gaussian losers as orphan vertices (isolated, no face connections).
        # This ensures gaussian_vertex_indices always points to the exact Gaussian position.
        gauss_del_mask = ~np.isin(cur_gvi, surviving)
        n_orphans_added = 0
        orphan_ids_cur = None
        inv_del = None
        if gauss_del_mask.any():
            del_verts_cur, inv_del = np.unique(cur_gvi[gauss_del_mask], return_inverse=True)
            orphan_pos = cur_V[del_verts_cur]
            orphan_orig = orig_for_cur[del_verts_cur]
            n_surv = len(surviving)
            orphan_ids_cur = np.arange(n_surv, n_surv + len(del_verts_cur), dtype=np.int64)
            new_cur_V = np.concatenate([new_cur_V, orphan_pos], axis=0)
            new_orig_for_cur = np.concatenate([new_orig_for_cur, orphan_orig])
            n_orphans_added = len(del_verts_cur)
            print(f"    preserved {n_orphans_added} Gaussian loser(s) as orphan vertex/vertices")

        # update gvi: survivors use compaction map, orphans get their orphan ids
        new_cur_gvi = local_o2n[remap_local[cur_gvi]]
        if gauss_del_mask.any():
            new_cur_gvi[gauss_del_mask] = orphan_ids_cur[inv_del]
        cur_gvi = new_cur_gvi

        SRC_current = set(int(x) for x in local_o2n[remap_local[np.array(sorted(SRC_current), dtype=np.int64)]] if x >= 0)
        GAUSS_current = set(cur_gvi.tolist())
        orig_for_cur = new_orig_for_cur

        cur_V = new_cur_V
        cur_F = new_cur_F

        total_collapses += n_unioned
        total_double_gauss += n_double_gauss
        total_skip_all_src += n_skip
        total_degen_dropped += n_degen
        rounds_log.append({
            "round": rd,
            "slivers_before": n_sliver,
            "collapses": n_unioned,
            "double_gauss": n_double_gauss,
            "all_src_skipped": n_skip,
            "degen_dropped": n_degen,
            "V_after": int(cur_V.shape[0]),
            "T_after": int(cur_F.shape[0]),
        })

    # final check
    min_ang_final, edge_lens_final = _triangle_metrics(cur_V, cur_F)
    shortest_final = edge_lens_final.min(axis=1)
    sliver_mask_final = (min_ang_final < angle_thresh) & (shortest_final <= edge_bound)
    n_sliver_after = int(sliver_mask_final.sum())
    print(f"  FINAL slivers={n_sliver_after}  V={cur_V.shape[0]}  T={cur_F.shape[0]}  rounds_used={len(rounds_log)}")

    new_V = cur_V
    new_F = cur_F.astype(np.int32, copy=False)
    new_gvi = cur_gvi.astype(np.int64)

    # old_v_for_new[i] = original vertex index (in the pre-collapse mesh) for new vertex i.
    # For surviving vertices this is their original index; for orphan vertices this is the
    # original Gaussian vertex that was preserved in place.
    # Used for correct column-selection when translating distance arrays.
    old_v_for_new = orig_for_cur  # shape (V_new,), dtype int64

    # cum_old_to_current is the equivalent of o2n[remap[.]] for the original V_old ids.
    remap = cum_old_to_current  # alias: maps original v -> -1 or new_v_id; >=0 since we keep survivors
    # Note: remap[v] gives the FINAL new id directly (chain of rounds composed).
    # Functions below expect a separate remap+o2n pair; we adapt by constructing identity o2n.
    final_o2n_identity = np.arange(int(new_V.shape[0]), dtype=np.int64)
    remap_for_helpers = cum_old_to_current
    o2n_for_helpers = final_o2n_identity

    new_main_mask = _recompute_main_component_mask(new_V.shape[0], new_F)
    print(f"  main_component vertices: {int(new_main_mask.sum())} / {new_V.shape[0]}")

    n_sliver = rounds_log[0]["slivers_before"] if rounds_log else 0
    stats = {
        "sweep": str(sweep),
        "status": "ok" if n_sliver_after == 0 else "slivers_remain",
        "ts": _dt.datetime.now().isoformat(),
        "n_slivers_before": n_sliver,
        "n_slivers_after": n_sliver_after,
        "n_collapses": total_collapses,
        "n_double_gauss": total_double_gauss,
        "n_skipped_all_src": total_skip_all_src,
        "V_before": Vn,
        "V_after": int(new_V.shape[0]),
        "T_before": Tn,
        "T_after": int(new_F.shape[0]),
        "n_degenerate_dropped": total_degen_dropped,
        "L_median": L_initial,
        "angle_thresh_deg": angle_thresh,
        "edge_guard_factor": edge_guard_factor,
        "edge_bound": edge_bound,
        "max_rounds": max_rounds,
        "rounds_log": rounds_log,
        "n_source_verts": len(SRC),
        "n_gaussian_verts": len(GAUSS),
        "main_component_size_after": int(new_main_mask.sum()),
    }

    if dry_run:
        print("  DRY-RUN: no files written")
        stats["dry_run"] = True
        print(json.dumps(stats, indent=2))
        return stats

    if n_sliver_after > 0:
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            dump = debug_dir / f"_collapse_DEBUG_{sweep.parts[-4]}__{sweep.name}.json"
            with open(dump, "w") as fp:
                json.dump(stats, fp, indent=2)
            print(f"  DEBUG dump: {dump}")
        raise RuntimeError(
            f"slivers remain after Round 1: {n_sliver_after} (see stats); aborting write"
        )

    # --- write everything (backups first)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak_suffix = f".bak_pre_collapse_{ts}"

    # mesh NPZ
    bak = mesh_path.with_suffix(mesh_path.suffix + bak_suffix)
    shutil.copy2(mesh_path, bak)
    print(f"  bak {bak.name}")
    np.savez(
        mesh_path,
        vertices=new_V,
        faces=new_F,
        gaussian_vertex_indices=new_gvi,
        main_component_vertex_mask=new_main_mask,
    )

    # Build old_to_new lookup for gt_partial closest_mesh_indices (Gaussian vertex indices)
    old_to_new_verts = np.full(Vn, -1, dtype=np.int64)
    old_to_new_verts[old_v_for_new] = np.arange(len(old_v_for_new), dtype=np.int64)

    # mesh_batch_cache/*.npz
    for cf in cache_files:
        _translate_mesh_batch(cf, remap_for_helpers, o2n_for_helpers, old_v_for_new, bak_suffix)

    # gt_partial/*.npz
    for gp in gt_partial_files:
        _translate_gt_partial(gp, remap_for_helpers, o2n_for_helpers, old_to_new_verts, bak_suffix)

    # gt_geodesic.npz (legacy aggregate)
    if gt_aggregate.exists():
        _translate_gt_aggregate(gt_aggregate, remap_for_helpers, o2n_for_helpers, old_v_for_new, bak_suffix)

    # stats file
    stats_path = mesh_path.parent / "collapse_stats.json"
    with open(stats_path, "w") as fp:
        json.dump(stats, fp, indent=2)
    print(f"  wrote {stats_path}")
    return stats


def _recompute_main_component_mask(n_verts: int, faces: np.ndarray) -> np.ndarray:
    """Largest connected component over face-edges."""
    # build adjacency list as CSR-like
    from collections import defaultdict
    adj = defaultdict(list)
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        adj[a].append(b); adj[b].append(a)
        adj[b].append(c); adj[c].append(b)
        adj[c].append(a); adj[a].append(c)

    visited = np.zeros(n_verts, dtype=bool)
    best_mask = np.zeros(n_verts, dtype=bool)
    best_size = 0
    for seed in range(n_verts):
        if visited[seed] or seed not in adj:
            continue
        # iterative BFS
        stack = [seed]
        visited[seed] = True
        comp = [seed]
        while stack:
            v = stack.pop()
            for u in adj[v]:
                if not visited[u]:
                    visited[u] = True
                    comp.append(u)
                    stack.append(u)
        if len(comp) > best_size:
            best_size = len(comp)
            best_mask = np.zeros(n_verts, dtype=bool)
            best_mask[comp] = True
    # isolated verts (no adj entry) → False
    return best_mask


def _translate_mesh_batch(path: Path, remap: np.ndarray, o2n: np.ndarray, old_v_for_new: np.ndarray, bak_suffix: str):
    with np.load(path, allow_pickle=True) as z:
        src = np.atleast_1d(z["source_indices"]).astype(np.int64)
        dist = z["distances"]  # (n_src, V_old)
    if dist.shape[1] != remap.size:
        print(f"  WARNING: {path.name} dist columns={dist.shape[1]} != V_original={remap.size} "
              f"— skipping (file in wrong vertex space, needs re-computation)")
        return
    # translate source_indices (sources are hard-protected, always survive)
    new_src = o2n[remap[src]]
    assert (new_src >= 0).all(), f"{path}: negative new source idx (source not hard-protected?)"
    # column-translate distances: for each new vertex i, use the distance at its original
    # old vertex old_v_for_new[i].  This correctly handles both surviving vertices and
    # orphan Gaussian vertices (which are appended and map back to their original position).
    new_dist = dist[:, old_v_for_new]
    bak = path.with_suffix(path.suffix + bak_suffix)
    shutil.copy2(path, bak)
    np.savez(path, source_indices=new_src, distances=new_dist)


def _translate_gt_partial(path: Path, remap: np.ndarray, o2n: np.ndarray, old_to_new_verts: np.ndarray, bak_suffix: str):
    with np.load(path, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    src = np.atleast_1d(data["source_indices"]).astype(np.int64)
    cmi = data["closest_mesh_indices"].astype(np.int64)
    new_src = o2n[remap[src]]
    assert (new_src >= 0).all(), f"{path}: negative new source idx"
    # closest_mesh_indices are Gaussian vertex indices; use old_to_new_verts which covers
    # both surviving vertices and orphan Gaussian vertices preserved in place.
    new_cmi = old_to_new_verts[cmi]
    assert (new_cmi >= 0).all(), f"{path}: negative closest_mesh_indices after translate (vertex not in old_to_new_verts?)"
    data["source_indices"] = new_src
    data["closest_mesh_indices"] = new_cmi
    bak = path.with_suffix(path.suffix + bak_suffix)
    shutil.copy2(path, bak)
    np.savez(path, **data)


def _translate_gt_aggregate(path: Path, remap: np.ndarray, o2n: np.ndarray, old_v_for_new: np.ndarray, bak_suffix: str):
    with np.load(path, allow_pickle=True) as z:
        data = {k: z[k] for k in z.files}
    # Build old_to_new for Gaussian vertex indices
    old_to_new_verts = np.full(remap.size, -1, dtype=np.int64)
    old_to_new_verts[old_v_for_new] = np.arange(len(old_v_for_new), dtype=np.int64)
    if "source_mesh_vertex_index" in data:
        smv = np.atleast_1d(data["source_mesh_vertex_index"]).astype(np.int64)
        new_smv = o2n[remap[smv]]
        assert (new_smv >= 0).all()
        data["source_mesh_vertex_index"] = new_smv
    if "dmesh" in data:
        dm = data["dmesh"]  # (n_src, V_old)
        assert dm.shape[1] == remap.size, f"dmesh shape {dm.shape} vs V_old {remap.size}"
        data["dmesh"] = dm[:, old_v_for_new]
    if "closest_mesh_indices" in data:
        cmi = data["closest_mesh_indices"].astype(np.int64)
        new_cmi = old_to_new_verts[cmi]
        assert (new_cmi >= 0).all()
        data["closest_mesh_indices"] = new_cmi
    bak = path.with_suffix(path.suffix + bak_suffix)
    shutil.copy2(path, bak)
    np.savez(path, **data)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True, help="Path to a sweep dir (contains geodesic_distance/)")
    ap.add_argument("--angle-thresh", type=float, default=1.0,
                    help="sliver iff min_angle_deg < this AND shortest_edge <= L*edge_guard_factor (default 1.0)")
    ap.add_argument("--edge-guard-factor", type=float, default=1.0,
                    help="shortest edge must be <= L_median * this to be eligible (default 1.0)")
    ap.add_argument("--max-rounds", type=int, default=3,
                    help="max collapse passes (each pass clears slivers including ones created by previous pass)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--debug-dir", default=None,
                    help="dir to write _collapse_DEBUG_*.json on failure")
    args = ap.parse_args()

    sweep = Path(args.sweep).resolve()
    if not sweep.is_dir():
        print(f"ERROR: sweep not a dir: {sweep}", file=sys.stderr)
        sys.exit(2)
    debug_dir = Path(args.debug_dir).resolve() if args.debug_dir else None

    try:
        stats = collapse_sweep(sweep, args.angle_thresh, args.edge_guard_factor, args.max_rounds, args.dry_run, debug_dir)
    except Exception as e:
        print(f"FAIL {sweep}: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
    if stats.get("status") != "ok" and not args.dry_run:
        sys.exit(3)


if __name__ == "__main__":
    main()
