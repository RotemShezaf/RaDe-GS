#!/usr/bin/env python
"""
B3.5 — collapse sliver triangles in a fixedB mesh (no MMP cache to remap).

Input:
  --mesh-npz <embedded_mesh_fixedB>/geodesic_mesh_data.npz

Reuses the union-find collapse algorithm from collapse_slivers_and_remap.py.
Writes in-place after creating .bak_pre_collapse_<TS> copy.
Writes collapse_stats.json next to the mesh NPZ.

No mesh_batch_cache or gt_partial files exist for fixedB; protected vertex
set is GAUSSIAN_VERTS only (gvi). No SOURCE_VERTS guard.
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

# Reuse helpers from sibling
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from collapse_slivers_and_remap import (  # type: ignore
    UF,
    _triangle_metrics,
    _all_edge_lengths,
    _recompute_main_component_mask,
)


def collapse_mesh(mesh_path: Path, angle_thresh: float, edge_guard_factor: float, max_rounds: int, dry_run: bool):
    md = np.load(mesh_path, allow_pickle=True)
    V = md["vertices"]
    F = md["faces"].astype(np.int64)
    gvi = md["gaussian_vertex_indices"].astype(np.int64)
    Vn = int(V.shape[0])
    Tn = int(F.shape[0])
    print(f"[{mesh_path}] V={Vn} T={Tn} n_gauss={gvi.size}")

    GAUSS_current = set(gvi.tolist())
    cum_old_to_current = np.arange(Vn, dtype=np.int64)

    cur_V = V
    cur_F = F.astype(np.int64)
    cur_gvi = gvi.copy()

    L_initial = float(np.median(_all_edge_lengths(cur_V, cur_F)))
    edge_bound = L_initial * edge_guard_factor
    print(f"  L_median={L_initial:.6e}  angle_thresh={angle_thresh}  edge_bound={edge_bound:.6e}  max_rounds={max_rounds}")

    rounds_log = []
    total_collapses = 0
    total_double_gauss = 0
    total_skip = 0
    total_degen_dropped = 0
    n_slivers_first = 0

    for rd in range(1, max_rounds + 1):
        min_ang_deg, edge_lens = _triangle_metrics(cur_V, cur_F)
        shortest = edge_lens.min(axis=1)
        sliver_mask = (min_ang_deg < angle_thresh) & (shortest <= edge_bound)
        n_sliver = int(sliver_mask.sum())
        n_lt_0p1 = int((min_ang_deg < 0.1).sum())
        n_lt_1 = int((min_ang_deg < 1.0).sum())
        print(f"  [round {rd}] V={cur_V.shape[0]} T={cur_F.shape[0]} slivers={n_sliver} (<0.1°={n_lt_0p1} <1°={n_lt_1})")
        if rd == 1:
            n_slivers_first = n_sliver
        if n_sliver == 0:
            rounds_log.append({"round": rd, "slivers_before": 0, "collapses": 0})
            break

        Vn_cur = cur_V.shape[0]
        uf = UF(Vn_cur)
        sliver_idx = np.flatnonzero(sliver_mask)
        n_double_gauss = 0
        n_skip = 0
        n_unioned = 0

        # priority: GAUSS=1, normal=0; no SOURCE protection for fixedB
        for ti in sliver_idx:
            verts = cur_F[ti]
            edges = [
                (float(edge_lens[ti, 0]), int(verts[1]), int(verts[2])),
                (float(edge_lens[ti, 1]), int(verts[2]), int(verts[0])),
                (float(edge_lens[ti, 2]), int(verts[0]), int(verts[1])),
            ]
            edges.sort(key=lambda e: e[0])
            # always take shortest edge — no SOURCE constraint
            length, a, b = edges[0]
            pa = 1 if a in GAUSS_current else 0
            pb = 1 if b in GAUSS_current else 0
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

        remap_local = np.array([uf.find(i) for i in range(Vn_cur)], dtype=np.int64)
        surviving = np.unique(remap_local)
        local_o2n = np.full(Vn_cur, -1, dtype=np.int64)
        local_o2n[surviving] = np.arange(surviving.size, dtype=np.int64)
        cum_old_to_current = local_o2n[remap_local[cum_old_to_current]]

        new_cur_V = cur_V[surviving]
        new_F_full = local_o2n[remap_local[cur_F]]
        deg = (
            (new_F_full[:, 0] == new_F_full[:, 1])
            | (new_F_full[:, 1] == new_F_full[:, 2])
            | (new_F_full[:, 0] == new_F_full[:, 2])
        )
        new_cur_F = new_F_full[~deg]
        n_degen = int(deg.sum())
        cur_gvi = local_o2n[remap_local[cur_gvi]]
        GAUSS_current = set(cur_gvi.tolist())

        cur_V = new_cur_V
        cur_F = new_cur_F

        total_collapses += n_unioned
        total_double_gauss += n_double_gauss
        total_skip += n_skip
        total_degen_dropped += n_degen
        rounds_log.append({
            "round": rd,
            "slivers_before": n_sliver,
            "collapses": n_unioned,
            "double_gauss": n_double_gauss,
            "degen_dropped": n_degen,
            "V_after": int(cur_V.shape[0]),
            "T_after": int(cur_F.shape[0]),
        })

    min_ang_final, edge_lens_final = _triangle_metrics(cur_V, cur_F)
    shortest_final = edge_lens_final.min(axis=1)
    sliver_mask_final = (min_ang_final < angle_thresh) & (shortest_final <= edge_bound)
    n_sliver_after = int(sliver_mask_final.sum())
    print(f"  FINAL slivers={n_sliver_after}  V={cur_V.shape[0]}  T={cur_F.shape[0]}  rounds_used={len(rounds_log)}")

    new_V = cur_V
    new_F = cur_F.astype(np.int32, copy=False)
    new_gvi = cur_gvi.astype(np.int64)
    new_main_mask = _recompute_main_component_mask(new_V.shape[0], new_F)
    print(f"  main_component vertices: {int(new_main_mask.sum())} / {new_V.shape[0]}")

    stats = {
        "mesh_npz": str(mesh_path),
        "status": "ok" if n_sliver_after == 0 else "slivers_remain",
        "ts": _dt.datetime.now().isoformat(),
        "n_slivers_before": n_slivers_first,
        "n_slivers_after": n_sliver_after,
        "n_collapses": total_collapses,
        "n_double_gauss": total_double_gauss,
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
        "n_gaussian_verts": int(gvi.size),
        "main_component_size_after": int(new_main_mask.sum()),
    }

    if dry_run:
        print("  DRY-RUN: no files written")
        stats["dry_run"] = True
        print(json.dumps(stats, indent=2))
        return stats

    if n_sliver_after > 0:
        raise RuntimeError(f"slivers remain after {len(rounds_log)} rounds: {n_sliver_after}")

    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = mesh_path.with_suffix(mesh_path.suffix + f".bak_pre_collapse_{ts}")
    shutil.copy2(mesh_path, bak)
    print(f"  bak {bak.name}")
    np.savez(
        mesh_path,
        vertices=new_V,
        faces=new_F,
        gaussian_vertex_indices=new_gvi,
        main_component_vertex_mask=new_main_mask,
    )
    stats_path = mesh_path.parent / "collapse_stats.json"
    with open(stats_path, "w") as fp:
        json.dump(stats, fp, indent=2)
    print(f"  wrote {stats_path}")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh-npz", required=True)
    ap.add_argument("--angle-thresh", type=float, default=1.0)
    ap.add_argument("--edge-guard-factor", type=float, default=1.0)
    ap.add_argument("--max-rounds", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    mesh_path = Path(args.mesh_npz).resolve()
    if not mesh_path.is_file():
        print(f"ERROR: mesh not found: {mesh_path}", file=sys.stderr)
        sys.exit(2)

    try:
        stats = collapse_mesh(mesh_path, args.angle_thresh, args.edge_guard_factor, args.max_rounds, args.dry_run)
    except Exception as e:
        print(f"FAIL {mesh_path}: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)
    if stats.get("status") != "ok" and not args.dry_run:
        sys.exit(3)


if __name__ == "__main__":
    main()
