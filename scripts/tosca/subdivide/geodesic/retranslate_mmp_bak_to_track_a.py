#!/usr/bin/env python
"""
Re-translate mesh_batch_cache/*.npz files from pre-collapse (bak) vertex space
to Track-A (post-collapse) vertex space using KDTree-based vertex remapping.

The original collapse_slivers_and_remap.py had a bug in the multi-round case:
it used o2n=identity(V_new) causing surviving_old=[0..V_new-1] instead of the
true surviving vertex indices. This script corrects those translations.

Since Track-A collapse only merges/removes vertices (never adds new ones),
post-collapse vertices are an exact subset of pre-collapse vertices.
KDTree query of new_V against old_V gives the exact remap with zero error.

Usage:
    python scripts/tosca/subdivide/geodesic/retranslate_mmp_bak_to_track_a.py
    python scripts/tosca/subdivide/geodesic/retranslate_mmp_bak_to_track_a.py --dry_run
    python scripts/tosca/subdivide/geodesic/retranslate_mmp_bak_to_track_a.py --shapes cat0 dog0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

SHAPES_LIST = Path("DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt")
MAX_VERTEX_SNAP_DIST = 1e-6  # new vertices must lie exactly on old vertex positions


def find_bak_suffix(mesh_dir: Path) -> str | None:
    """Return the bak suffix for this sweep, or None if no bak exists."""
    candidates = sorted(mesh_dir.glob("geodesic_mesh_data.npz.bak_pre_collapse_*"))
    if not candidates:
        return None
    return candidates[0].name[len("geodesic_mesh_data.npz"):]


def load_sweep_paths(shapes_filter: list[str] | None) -> list[Path]:
    paths = []
    for line in SHAPES_LIST.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        if shapes_filter is not None:
            # match by shape directory name (second-to-last path component after ncc_3d_texture/)
            parts = p.parts
            shape_name = None
            for i, part in enumerate(parts):
                if part == "ncc_3d_texture" and i + 1 < len(parts):
                    shape_name = parts[i + 1]
                    break
            if shape_name not in shapes_filter:
                continue
        paths.append(p)
    return paths


def process_sweep(sweep: Path, dry_run: bool) -> dict:
    label = "/".join(sweep.parts[-6:-3] + sweep.parts[-1:])  # shape/sweep short label
    print(f"\n{'='*60}")
    print(f"  Sweep: {label}")

    mesh_dir = sweep / "geodesic_distance" / "embedded_mesh"
    new_mesh_path = mesh_dir / "geodesic_mesh_data.npz"

    bak_suffix = find_bak_suffix(mesh_dir)
    if bak_suffix is None:
        print(f"  SKIP — no bak mesh found in {mesh_dir}")
        return {"sweep": label, "status": "skipped_no_bak"}
    old_mesh_path = Path(str(new_mesh_path) + bak_suffix)
    print(f"  BAK suffix: {bak_suffix}")

    if not new_mesh_path.exists():
        print(f"  ERROR — new mesh missing: {new_mesh_path}")
        return {"sweep": label, "status": "error_no_new_mesh"}

    # --- Load meshes
    print(f"  Loading old mesh ({old_mesh_path.name}) ...")
    with np.load(old_mesh_path, allow_pickle=False) as z:
        old_V = z["vertices"]          # (V_old, 3) float64
        old_gvi = z["gaussian_vertex_indices"].astype(np.int64)  # (N_gauss,)

    print(f"  Loading new mesh ({new_mesh_path.name}) ...")
    with np.load(new_mesh_path, allow_pickle=False) as z:
        new_V = z["vertices"]          # (V_new, 3) float64
        new_gvi = z["gaussian_vertex_indices"].astype(np.int64)  # (N_gauss,)

    V_old = old_V.shape[0]
    V_new = new_V.shape[0]
    print(f"  V_old={V_old:,}  V_new={V_new:,}  delta={V_old - V_new:,}")

    # --- Build KDTree: old → new_to_old mapping
    print(f"  Building KDTree on old_V ({V_old:,} pts) ...")
    kdt_old = KDTree(old_V)
    print(f"  Querying new_V ({V_new:,} pts) against old KDT ...")
    snap_dists, new_to_old = kdt_old.query(new_V, workers=-1)

    max_snap = float(snap_dists.max())
    print(f"  KDT snap: max_dist={max_snap:.2e}  (threshold {MAX_VERTEX_SNAP_DIST:.0e})")
    if max_snap > MAX_VERTEX_SNAP_DIST:
        print(f"  ERROR — new vertices not exact subset of old (max_dist={max_snap:.2e})")
        return {"sweep": label, "status": "error_vertex_mismatch", "max_snap": max_snap}

    # new_to_old[i] = old vertex index for new vertex i  (shape V_new,)
    new_to_old = new_to_old.astype(np.int64)

    # --- Gaussian sanity check
    gauss_positions = old_V[old_gvi]  # Gaussian positions in old vertex space
    print(f"  Gaussian sanity: querying {len(old_gvi):,} Gaussians against new KDT ...")
    kdt_new = KDTree(new_V)
    _, expected_new_gvi = kdt_new.query(gauss_positions, workers=-1)
    expected_new_gvi = expected_new_gvi.astype(np.int64)

    n_mismatch = int((expected_new_gvi != new_gvi).sum())
    pct = 100.0 * n_mismatch / len(new_gvi)
    if n_mismatch > 0:
        print(f"  WARNING — Gaussian gvi mismatch: {n_mismatch}/{len(new_gvi)} ({pct:.2f}%)")
    else:
        print(f"  Gaussian sanity OK — all {len(new_gvi):,} match")

    # --- Find bak cache files
    cache_dir = sweep / "geodesic_distance_mmp_debug" / "mesh_batch_cache"
    if not cache_dir.exists():
        print(f"  No cache dir — skipping file translation")
        return {
            "sweep": label, "status": "ok_no_cache",
            "V_old": V_old, "V_new": V_new, "gauss_mismatch": n_mismatch,
        }

    bak_files = sorted(cache_dir.glob(f"*{bak_suffix}"))
    # only mesh_batch_*.npz.bak files (not gt_partial baks)
    bak_files = [f for f in bak_files if f.name.startswith("mesh_batch_")]
    print(f"  Found {len(bak_files)} mesh_batch bak files")

    n_translated = 0
    n_errors = 0

    for bak in bak_files:
        # target: strip .bak_pre_collapse_... suffix
        target = Path(str(bak)[: -len(bak_suffix)])
        assert target.suffix == ".npz", f"unexpected target path: {target}"

        with np.load(bak, allow_pickle=False) as z:
            old_src = np.atleast_1d(z["source_indices"]).astype(np.int64)
            old_dist = z["distances"]  # (1, V_old)

        if old_dist.shape[1] != V_old:
            print(f"  ERROR {bak.name}: dist shape {old_dist.shape} != V_old={V_old}")
            n_errors += 1
            continue

        # Translate source index: find closest new vertex to old source position
        old_src_pos = old_V[old_src[0]].reshape(1, 3)
        _, new_src_idx = kdt_new.query(old_src_pos)
        new_src = np.array([int(new_src_idx[0])], dtype=np.int64)

        # Translate distances: for each new vertex i, use distance at old vertex new_to_old[i]
        new_dist = old_dist[:, new_to_old]  # (1, V_new)
        assert new_dist.shape == (1, V_new), f"unexpected shape {new_dist.shape}"

        if dry_run:
            print(f"    DRY_RUN {target.name}: src {old_src[0]}→{new_src[0]}, "
                  f"dist ({old_dist.shape[1]}→{new_dist.shape[1]})")
        else:
            np.savez(target, source_indices=new_src, distances=new_dist)

        n_translated += 1

    print(f"  Translated: {n_translated}  Errors: {n_errors}"
          + ("  (DRY RUN)" if dry_run else ""))

    return {
        "sweep": label,
        "status": "ok" if n_errors == 0 else "partial",
        "V_old": V_old,
        "V_new": V_new,
        "gauss_mismatch": n_mismatch,
        "n_translated": n_translated,
        "n_errors": n_errors,
        "dry_run": dry_run,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true",
                        help="Print what would be done without writing files")
    parser.add_argument("--shapes", nargs="+", default=None,
                        help="Limit to these shape names (e.g. cat0 dog0)")
    args = parser.parse_args()

    if not SHAPES_LIST.exists():
        print(f"ERROR: shapes list not found: {SHAPES_LIST}", file=sys.stderr)
        sys.exit(1)

    sweeps = load_sweep_paths(args.shapes)
    print(f"Processing {len(sweeps)} sweeps" + (" (DRY RUN)" if args.dry_run else ""))

    results = []
    for sweep in sweeps:
        try:
            r = process_sweep(sweep, dry_run=args.dry_run)
        except Exception as e:
            import traceback
            print(f"  EXCEPTION: {e}")
            traceback.print_exc()
            r = {"sweep": str(sweep), "status": "exception", "error": str(e)}
        results.append(r)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in results:
        status = r.get("status", "?")
        if status.startswith("ok"):
            n_t = r.get("n_translated", 0)
            mismatch = r.get("gauss_mismatch", 0)
            tag = f"  translated={n_t}  gauss_mismatch={mismatch}"
        elif status == "skipped_no_bak":
            tag = "  (no bak — skipped)"
        else:
            tag = f"  *** {status} ***"
        print(f"  {r['sweep']:50s}  {tag}")

    n_ok = sum(1 for r in results if r.get("status", "").startswith("ok"))
    n_skip = sum(1 for r in results if r.get("status") == "skipped_no_bak")
    n_fail = len(results) - n_ok - n_skip
    print(f"\nTotal: {n_ok} ok, {n_skip} skipped (no bak), {n_fail} failed")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
