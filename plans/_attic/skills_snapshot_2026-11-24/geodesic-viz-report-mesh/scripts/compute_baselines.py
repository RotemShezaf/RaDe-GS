"""Per-shape baseline geodesic computation worker (one srun job = one shape × method-set).

For each requested level of one shape it: resolves the eval's selected source
rows (seed replication verified against the CSV, with data-driven fallback),
finds which of those per-source rows are NOT yet in the level's
geodesic_baselines/<method>.npz cache, solves only the missing ones on that
level's own mesh, and appends them to the cache (atomic write). Re-running is
a no-op when everything is cached — safe for srun_parallel.sh resume.

Usage (normally launched by launch_baselines.sh via srun_parallel.sh):
    python compute_baselines.py --shape dog0 --methods vtp,fmm,heat \
        --levels 1-7 --eval_dir <eval_output_dir> [--mesh_root ...] \
        [--num_sources 4] [--seed 42] [--force]

A level with no eval CSV reuses the rows resolved on a sibling level of the
same shape (the eval seeds identically per level, so rows match); if no level
of the shape resolves, the shape is skipped with a warning.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_report_lib as lib


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--shape", required=True)
    ap.add_argument("--eval_dir", required=True,
                    help="Eval output tree (source of the selected-source rows)")
    ap.add_argument("--mesh_root", default=str(lib.DEFAULT_MESH_ROOT))
    ap.add_argument("--methods", default="vtp,fmm,heat",
                    help="Comma-separated subset of vtp,fmm,heat,gdist")
    ap.add_argument("--levels", default="1-7", help="e.g. '1-7' or '4,5,7' (0 never)")
    ap.add_argument("--num_sources", type=int, default=4,
                    help="num_sources the eval used (dataset config value)")
    ap.add_argument("--seed", type=int, default=42, help="eval --seed")
    ap.add_argument("--force", action="store_true",
                    help="Recompute all requested source rows even if cached")
    a = ap.parse_args(argv)

    methods = lib.parse_methods_arg(a.methods)
    want_levels = set(lib.parse_levels_arg(a.levels))

    eval_tree = lib.discover_eval(a.eval_dir).get(a.shape, {})
    ds_levels = lib.discover_dataset_levels(a.mesh_root, a.shape)
    if not ds_levels:
        print(f"[{a.shape}] ERROR: no levels under {a.mesh_root}/{a.shape}")
        return 1

    todo = {name: d for name, d in ds_levels.items()
            if lib.parse_level(name)[0] in want_levels}
    print(f"[{a.shape}] levels={sorted(todo)} methods={methods} "
          f"(eval CSVs at {sorted(eval_tree)})")

    # Resolve source rows per level (fallback: rows from a sibling level).
    rows_by_level, fallback_rows = {}, None
    for name, lvl_dir in todo.items():
        csv_path = eval_tree.get(name)
        if csv_path is None:
            continue
        try:
            rows, how = lib.resolve_source_rows(
                lvl_dir, lib.load_eval_csv(csv_path), a.num_sources, a.seed)
            rows_by_level[name] = rows
            fallback_rows = rows if fallback_rows is None else fallback_rows
            print(f"[{a.shape}/{name}] sources rows={rows.tolist()} via {how}")
        except lib.SourceResolveError as e:
            print(f"[{a.shape}/{name}] WARNING: {e}")

    n_solved = n_cached = n_skipped = 0
    for name, lvl_dir in todo.items():
        rows = rows_by_level.get(name)
        if rows is None:
            if fallback_rows is None:
                print(f"[{a.shape}/{name}] SKIP: no resolvable sources on any level")
                n_skipped += 1
                continue
            rows = fallback_rows
            print(f"[{a.shape}/{name}] no eval CSV — using sibling-level rows "
                  f"{rows.tolist()}")
        try:
            s, c = _process_level(a.shape, name, lvl_dir, rows, methods, a.force)
            n_solved += s
            n_cached += c
        except Exception:
            print(f"[{a.shape}/{name}] ERROR:\n{traceback.format_exc()}")
            n_skipped += 1

    print(f"[{a.shape}] DONE solved={n_solved} cached={n_cached} skipped={n_skipped}")
    return 0


def _process_level(shape, name, lvl_dir, rows, methods, force) -> tuple:
    _, src_verts = lib.load_gt(lvl_dir)
    src_local_all = src_verts[rows]
    mesh = None  # lazy — skip the .ply load entirely when fully cached
    n_solved = n_cached = 0

    for method in methods:
        bl = None if force else lib.load_baseline(lvl_dir, method)
        have = set() if bl is None else {int(r) for r in bl["source_rows"]}
        need = [int(r) for r in rows if int(r) not in have]
        if not need:
            print(f"[{shape}/{name}] {method}: all {len(rows)} sources cached")
            n_cached += 1
            continue

        if mesh is None:
            t0 = time.time()
            mesh = lib.load_mesh(lvl_dir)
            print(f"[{shape}/{name}] mesh loaded "
                  f"V={len(mesh[0]):,} F={len(mesh[1]):,} ({time.time()-t0:.1f}s)")
        V, F = mesh

        need_local = src_verts[np.asarray(need, dtype=np.int64)]
        t0 = time.time()
        D = lib.solve_method(method, V, F, need_local)
        dt = time.time() - t0
        secs = {r: dt / len(need) for r in need}
        print(f"[{shape}/{name}] {method}: solved {len(need)} sources in {dt:.1f}s")

        if not np.isfinite(D).all():
            frac = float((~np.isfinite(D)).mean())
            print(f"[{shape}/{name}] {method}: WARNING {frac:.2%} non-finite "
                  f"distances (disconnected patch?) — saved as-is, flagged in stats")

        if bl is None:
            all_d, all_r, all_l = D, np.asarray(need), need_local
        else:
            all_d = np.concatenate([bl["dists"].astype(np.float64), D], axis=0)
            all_r = np.concatenate([bl["source_rows"], np.asarray(need)])
            all_l = np.concatenate([bl["source_local_idx"], need_local])
        lib.save_baseline(lvl_dir, method, all_d, all_r, all_l, secs)
        n_solved += 1

    _ = src_local_all
    return n_solved, n_cached


if __name__ == "__main__":
    raise SystemExit(main())
