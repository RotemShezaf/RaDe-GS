#!/usr/bin/env python3
"""
cleanup_wrong_mesh_geodesic.py — Remove geodesic output directories that were
computed using the wrong (non-butterfly-subdivided) base mesh.

The TOSCA pipeline originally had a regex bug: output paths containing
'high_res_subdivide_butterfly_3' were not recognized as using a butterfly
mesh, so the non-subdivided base mesh (~15K vertices) was loaded instead of
the butterfly-subdivided mesh (~1M vertices).  This script finds and removes
the stale ``geodesic_distance/`` subdirectories so they can be recomputed.

Detection:  reads ``geodesic_distance/computation_metadata.json`` and checks
the ``mesh.path`` field.  Any path NOT containing ``_subdivide_butterfly_``
is considered stale.

SAFETY:  only the ``geodesic_distance/`` subfolder is removed.  The
``point_cloud/`` Gaussian data is preserved.  Default mode is ``--dry_run``
(print only, no deletion).  Pass ``--execute`` to actually delete.

USAGE:
    # Dry run — show what would be deleted:
    python scripts/tosca/subdivide/geodesic/cleanup_wrong_mesh_geodesic.py

    # Actually delete:
    python scripts/tosca/subdivide/geodesic/cleanup_wrong_mesh_geodesic.py --execute

    # Override data root:
    python scripts/tosca/subdivide/geodesic/cleanup_wrong_mesh_geodesic.py \
        --data_root /path/to/ncc_3d_texture
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Remove stale TOSCA geodesic outputs computed with the wrong mesh.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture",
        help="Root directory to search for Gaussian output folders "
             "(default: TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture).",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete the stale directories.  "
             "Default is dry-run (list only).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
#  Helpers
# ---------------------------------------------------------------------------

def _dir_size_mb(path: Path) -> float:
    """Return approximate size of a directory tree in megabytes."""
    total = 0
    for p in path.rglob("*"):
        try:
            if p.is_file():
                total += p.stat().st_size
        except OSError:
            pass
    return total / (1024 * 1024)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    project_root = Path(__file__).resolve().parents[4]
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = project_root / data_root

    if not data_root.exists():
        print(f"ERROR: data_root not found: {data_root}", file=sys.stderr)
        sys.exit(1)

    mode = "EXECUTE" if args.execute else "DRY RUN"
    print(f"\n{'='*70}")
    print(f"  Cleanup stale TOSCA geodesic outputs ({mode})")
    print(f"{'='*70}")
    print(f"  Data root: {data_root}")
    print()

    # Find all computation_metadata.json files
    meta_files = sorted(data_root.rglob("geodesic_distance/computation_metadata.json"))

    n_stale = 0
    n_clean = 0
    n_missing_meta = 0
    n_missing_mesh_key = 0
    total_stale_mb = 0.0

    stale_dirs: list[tuple[Path, str, float]] = []  # (geodesic_dir, mesh_path, size_mb)

    for meta_file in meta_files:
        geodesic_dir = meta_file.parent  # .../geodesic_distance/

        try:
            with open(meta_file) as f:
                meta = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  WARNING: cannot read {meta_file}: {e}")
            n_missing_meta += 1
            continue

        mesh_path = meta.get("mesh", {}).get("path", None)
        if mesh_path is None:
            print(f"  WARNING: no mesh.path in {meta_file}")
            n_missing_mesh_key += 1
            continue

        if "_subdivide_butterfly_" in mesh_path:
            n_clean += 1
            continue

        # Stale: mesh was not a butterfly-subdivided mesh
        size_mb = _dir_size_mb(geodesic_dir)
        total_stale_mb += size_mb
        stale_dirs.append((geodesic_dir, mesh_path, size_mb))
        n_stale += 1

    # Print findings
    if not stale_dirs:
        print("  No stale outputs found — all existing outputs used the butterfly mesh.")
    else:
        print(f"  Found {n_stale} stale geodesic_distance/ directories "
              f"({total_stale_mb:.1f} MB total):")
        print()
        for geodesic_dir, mesh_path, size_mb in stale_dirs:
            rel = geodesic_dir.relative_to(data_root) if data_root in geodesic_dir.parents else geodesic_dir
            print(f"  [{size_mb:6.1f} MB]  {rel}")
            print(f"              mesh: {mesh_path}")

    print()
    print(f"  Summary:")
    print(f"    Stale (wrong mesh):      {n_stale}")
    print(f"    Clean (butterfly mesh):  {n_clean}")
    print(f"    Missing metadata:        {n_missing_meta}")
    print(f"    Missing mesh.path key:   {n_missing_mesh_key}")
    print(f"    Total stale size:        {total_stale_mb:.1f} MB")

    if not stale_dirs:
        return

    if not args.execute:
        print()
        print(f"  DRY RUN — to actually delete, re-run with --execute")
        return

    # Execute deletions
    print()
    print(f"  Deleting {n_stale} stale geodesic_distance/ directories ...")
    n_deleted = 0
    n_failed = 0
    for geodesic_dir, _, _ in stale_dirs:
        try:
            shutil.rmtree(geodesic_dir)
            print(f"  ✓ deleted: {geodesic_dir}")
            n_deleted += 1
        except OSError as e:
            print(f"  ✗ FAILED to delete {geodesic_dir}: {e}", file=sys.stderr)
            n_failed += 1

    print()
    print(f"  Deleted: {n_deleted},  Failed: {n_failed}")
    if n_failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
