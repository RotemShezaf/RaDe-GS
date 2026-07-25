#!/usr/bin/env python
"""
Translate gt_partial/sources_batch_*.npz files from pre-collapse vertex space
to Track-A (post-collapse + orphan) vertex space.

Fields translated:
  source_indices      (1,) i64   — mesh vertex index of the source
  closest_mesh_indices (N,) i64  — mesh vertex index for each Gaussian

All other fields (gaussian_positions, geodesic_distances, etc.) are unchanged.

Per-sweep strategy:
  - If bak exists: translate from bak (pre-collapse) → current (V_new_ext)
  - If no bak:     current file is already pre-collapse → translate in-place (no new bak)

Usage:
    python scripts/tosca/subdivide/geodesic/translate_gt_partial_to_track_a.py
    python scripts/tosca/subdivide/geodesic/translate_gt_partial_to_track_a.py --dry_run
    python scripts/tosca/subdivide/geodesic/translate_gt_partial_to_track_a.py --shapes cat0 wolf0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

SHAPES_LIST = Path("DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt")
MAX_VERTEX_SNAP_DIST = 1e-6
MARKER_FILE = "gt_partial_translated_v1.json"


def find_bak_suffix(mesh_dir: Path) -> str | None:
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
    label = "/".join(p for p in sweep.parts if p not in (
        "TrainData", "TOSCA", "SyntheticColmapData", "ncc_3d_texture",
        "high_res_subdivide_butterfly_3", "high_res_subdivide_butterfly_4", "light_0"))
    print(f"\n{'='*60}")
    print(f"  Sweep: {label}")

    mesh_dir = sweep / "geodesic_distance" / "embedded_mesh"
    gt_partial_dir = sweep / "geodesic_distance_mmp_debug" / "gt_partial"

    if not gt_partial_dir.exists():
        print(f"  SKIP — no gt_partial dir")
        return {"sweep": label, "status": "skipped_no_gt_partial"}

    marker_path = gt_partial_dir / MARKER_FILE
    if marker_path.exists():
        print(f"  SKIP — already translated (marker: {MARKER_FILE})")
        return {"sweep": label, "status": "skipped_already_done"}

    bak_suffix = find_bak_suffix(mesh_dir)
    if bak_suffix is None:
        print(f"  SKIP — no bak mesh in {mesh_dir}")
        return {"sweep": label, "status": "skipped_no_bak_mesh"}

    # Load meshes
    new_mesh_path = mesh_dir / "geodesic_mesh_data.npz"
    old_mesh_path = Path(str(new_mesh_path) + bak_suffix)

    print(f"  BAK suffix: {bak_suffix}")
    with np.load(old_mesh_path, allow_pickle=False) as z:
        old_V = z["vertices"]
    with np.load(new_mesh_path, allow_pickle=False) as z:
        new_V = z["vertices"]
        # gaussian_vertex_indices is already correct (orphan fix applied) — use directly for cmi
        new_gvi = z["gaussian_vertex_indices"].astype(np.int64)

    V_old = old_V.shape[0]
    V_new = new_V.shape[0]
    n_gauss = len(new_gvi)
    print(f"  V_old={V_old:,}  V_new={V_new:,}  n_gauss={n_gauss:,}")

    # KDTree on new_V for source_indices translation only.
    # MMP sources are hard-protected (never collapsed) so they're always surviving vertices.
    # We query new_V to find their new index from their old position.
    print(f"  Building KDTree on new_V ({V_new:,} pts) for source translation ...")
    kdt_new = KDTree(new_V)

    # Find gt_partial files — translate from bak if present, else from current
    all_npz = sorted(gt_partial_dir.glob("sources_batch_*.npz"))
    all_npz = [f for f in all_npz if "bak_pre_collapse" not in f.name]
    print(f"  Found {len(all_npz)} gt_partial files")

    n_translated = 0
    n_errors = 0
    n_missing_bak = 0

    for npz_file in all_npz:
        bak_file = Path(str(npz_file) + bak_suffix)

        if bak_file.exists():
            src_path = bak_file
        else:
            # No bak: current file should already be in pre-collapse space
            src_path = npz_file
            n_missing_bak += 1

        with np.load(src_path, allow_pickle=False) as z:
            data = dict(z)

        old_src = np.atleast_1d(data["source_indices"]).astype(np.int64)

        # Verify source index is in old space
        if old_src[0] >= V_old:
            print(f"  WARNING {npz_file.name}: source_index={old_src[0]} >= V_old={V_old}, skipping")
            n_errors += 1
            continue

        # Translate source index: source is hard-protected (never collapsed), exact position match
        old_src_pos = old_V[old_src[0]].reshape(1, 3)
        snap, new_src_idx = kdt_new.query(old_src_pos)
        if float(np.atleast_1d(snap)[0]) > MAX_VERTEX_SNAP_DIST:
            print(f"  WARNING {npz_file.name}: source snap={float(snap):.2e} > threshold, skipping")
            n_errors += 1
            continue
        new_src = np.array([int(new_src_idx[0])], dtype=np.int64)

        # closest_mesh_indices: already correct in new_gvi (orphan fix applied)
        # No translation needed — just use the authoritative gaussian_vertex_indices
        new_cmi = new_gvi  # shape (n_gauss,)

        data["source_indices"] = new_src
        data["closest_mesh_indices"] = new_cmi

        if dry_run:
            print(f"    DRY_RUN {npz_file.name}: src {old_src[0]}→{new_src[0]}")
        else:
            np.savez(npz_file, **data)
        n_translated += 1

    print(f"  Translated: {n_translated}  Errors: {n_errors}  NoBak: {n_missing_bak}"
          + ("  (DRY RUN)" if dry_run else ""))

    result = {
        "sweep": label, "status": "ok" if n_errors == 0 else "partial",
        "n_translated": n_translated, "n_errors": n_errors,
        "n_missing_bak": n_missing_bak, "V_old": V_old, "V_new": V_new, "n_gauss": n_gauss,
    }
    if not dry_run:
        import json
        with open(marker_path, "w") as f:
            json.dump(result, f, indent=2)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--shapes", nargs="+", default=None)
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

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for r in results:
        s = r.get("status", "?")
        if s in ("ok", "partial"):
            tag = f"translated={r['n_translated']}  errors={r['n_errors']}  no_bak={r['n_missing_bak']}"
        elif s.startswith("skipped"):
            tag = f"({s})"
        else:
            tag = f"*** {s} ***"
        print(f"  {r['sweep']:50s}  {tag}")

    n_ok = sum(1 for r in results if r.get("status") in ("ok", "partial"))
    n_skip = sum(1 for r in results if r.get("status", "").startswith("skipped"))
    n_fail = len(results) - n_ok - n_skip
    print(f"\nTotal: {n_ok} ok, {n_skip} skipped, {n_fail} failed")
    if n_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
