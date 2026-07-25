#!/usr/bin/env python3
"""
Validate SDF TOSCA patch files for one animal.

Checks:
  1. Output directory exists and contains .npy files
  2. Ring-2 and ring-3 NPY files present
  3. Column counts match expected (xyz+sdf: ring-2=326, ring-3=966)
  4. No inf values anywhere in the array
  5. Target geodesic (last column) is finite and > 0
  6. SDF neighbor columns (index 3 within each 5-feature block) are finite
  7. Distribution statistics on target geodesic

Writes a JSON report to <output_dir>/<animal>_report.json.
Exit code 0 = PASS, 1 = FAIL.

Usage:
    python validate_patches_sdf.py --animal cat --output_dir reports/tosca_patches_sdf_validation
"""

import argparse
import json
import os
import sys
import glob
import numpy as np
from pathlib import Path

# Expected feature layout per neighbor: [xyz(3), sdf(1), geodesic(1)] = 5 cols
# Point features appended: [xyz(3), sdf(1)] = 4 cols
# Tail: r1_min_val(1), target_geodesic(1) = 2 cols
# Total extra: 4 + 2 = 6 cols
FEATURES_PER_NEIGHBOR = 5   # xyz(3) + sdf(1) + geodesic(1)
POINT_FEATURES = 4           # xyz(3) + sdf(1)
TAIL_COLS = 2                # r1_min_val + target_geodesic

RING_SIZES = {2: 64, 3: 192}  # max neighbors per ring
EXPECTED_COLS = {
    ring: size * FEATURES_PER_NEIGHBOR + POINT_FEATURES + TAIL_COLS
    for ring, size in RING_SIZES.items()
}
# ring-2: 64*5 + 4 + 2 = 326
# ring-3: 192*5 + 4 + 2 = 966

PATCH_BASE = "TrainData/datasets/gaussian_patches"
ANIMALS = ["cat", "centaur", "david", "dog", "horse", "michael", "victoria", "wolf"]


def find_npy_files(patch_dir: Path) -> dict:
    """Return {ring: path} for any ring-2 / ring-3 .npy files found."""
    found = {}
    for f in patch_dir.glob("*.npy"):
        for ring in [2, 3]:
            if f"ring{ring}" in f.name:
                found[ring] = f
    return found


def check_animal(animal: str, project_root: Path) -> dict:
    patch_dir = project_root / PATCH_BASE / f"tosca_{animal}_ncc_3d_subdivide_sdf"
    report = {
        "animal": animal,
        "patch_dir": str(patch_dir),
        "status": "FAIL",
        "checks": {},
        "stats": {},
        "errors": [],
    }

    # 1. Directory existence
    if not patch_dir.exists():
        report["errors"].append(f"Patch directory does not exist: {patch_dir}")
        report["checks"]["dir_exists"] = False
        return report
    report["checks"]["dir_exists"] = True

    # 2. Find NPY files
    npy_files = find_npy_files(patch_dir)
    report["checks"]["ring2_file_exists"] = 2 in npy_files
    report["checks"]["ring3_file_exists"] = 3 in npy_files

    if not npy_files:
        report["errors"].append("No ring-2 or ring-3 .npy files found")
        return report

    # 3–7. Per-ring checks
    all_rings_pass = True
    for ring, path in sorted(npy_files.items()):
        ring_report = {}
        try:
            arr = np.load(str(path))
        except Exception as e:
            report["errors"].append(f"ring{ring}: failed to load {path.name}: {e}")
            all_rings_pass = False
            continue

        n_rows, n_cols = arr.shape
        expected = EXPECTED_COLS[ring]

        ring_report["file"] = path.name
        ring_report["rows"] = int(n_rows)
        ring_report["cols"] = int(n_cols)
        ring_report["expected_cols"] = expected
        ring_report["col_count_ok"] = (n_cols == expected)

        if not ring_report["col_count_ok"]:
            report["errors"].append(
                f"ring{ring}: column count mismatch — got {n_cols}, expected {expected}"
            )
            all_rings_pass = False

        # 4. No inf in entire array
        n_inf = int(np.isinf(arr).sum())
        ring_report["n_inf_total"] = n_inf
        ring_report["no_inf"] = (n_inf == 0)
        if n_inf > 0:
            report["errors"].append(
                f"ring{ring}: found {n_inf} inf values in array"
            )
            all_rings_pass = False

        # 5. Target geodesic (last column) positive and finite
        target = arr[:, -1]
        n_inf_target = int(np.isinf(target).sum())
        n_nan_target = int(np.isnan(target).sum())
        n_nonpos_target = int((target <= 0).sum())
        ring_report["target_inf"] = n_inf_target
        ring_report["target_nan"] = n_nan_target
        ring_report["target_nonpos"] = n_nonpos_target
        ring_report["target_ok"] = (n_inf_target == 0 and n_nan_target == 0 and n_nonpos_target == 0)
        if not ring_report["target_ok"]:
            report["errors"].append(
                f"ring{ring}: target geodesic issues — inf={n_inf_target} nan={n_nan_target} nonpos={n_nonpos_target}"
            )
            all_rings_pass = False

        # 6. SDF neighbor columns (col index 3 within each 5-feature block) are finite
        ring_size = RING_SIZES[ring]
        sdf_col_indices = [3 + i * FEATURES_PER_NEIGHBOR for i in range(ring_size)]
        sdf_cols = arr[:, sdf_col_indices]  # (N, ring_size)
        n_inf_sdf = int(np.isinf(sdf_cols).sum())
        ring_report["sdf_neighbor_inf"] = n_inf_sdf
        ring_report["sdf_neighbors_ok"] = (n_inf_sdf == 0)
        if n_inf_sdf > 0:
            report["errors"].append(
                f"ring{ring}: {n_inf_sdf} inf values in SDF neighbor columns (masking not applied?)"
            )
            all_rings_pass = False

        # 7. Distribution stats on target geodesic (finite values only)
        finite_target = target[np.isfinite(target) & (target > 0)]
        if len(finite_target) > 0:
            ring_report["target_stats"] = {
                "min": float(finite_target.min()),
                "max": float(finite_target.max()),
                "mean": float(finite_target.mean()),
                "std": float(finite_target.std()),
                "p25": float(np.percentile(finite_target, 25)),
                "p50": float(np.percentile(finite_target, 50)),
                "p75": float(np.percentile(finite_target, 75)),
            }
        else:
            ring_report["target_stats"] = {}

        report["stats"][f"ring{ring}"] = ring_report

    if all_rings_pass and npy_files:
        report["status"] = "PASS"

    return report


def main():
    parser = argparse.ArgumentParser(description="Validate SDF TOSCA patch files for one animal.")
    parser.add_argument("--animal", required=True, choices=ANIMALS,
                        help="Animal name (e.g. cat, centaur, ...)")
    parser.add_argument("--output_dir", default="reports/tosca_patches_sdf_validation",
                        help="Directory to write JSON report (default: reports/tosca_patches_sdf_validation)")
    parser.add_argument("--project_root", default=None,
                        help="Project root directory (default: auto-detect from script location)")
    args = parser.parse_args()

    if args.project_root:
        project_root = Path(args.project_root).resolve()
    else:
        # Auto-detect: go up from this script's location
        project_root = Path(__file__).resolve().parents[4]

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    report = check_animal(args.animal, project_root)

    report_path = output_dir / f"{args.animal}_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    status = report["status"]
    errors = report.get("errors", [])
    print(f"[{args.animal}] {status} — {len(errors)} error(s)")
    for e in errors:
        print(f"  ERROR: {e}")
    for ring_key, stats in report.get("stats", {}).items():
        rows = stats.get("rows", "?")
        cols = stats.get("cols", "?")
        col_ok = "OK" if stats.get("col_count_ok") else f"BAD (expected {stats.get('expected_cols')})"
        print(f"  {ring_key}: {rows} examples, {cols} cols [{col_ok}]")
        if "target_stats" in stats and stats["target_stats"]:
            ts = stats["target_stats"]
            print(f"    target geodesic: min={ts['min']:.4f} mean={ts['mean']:.4f} max={ts['max']:.4f} std={ts['std']:.4f}")
    print(f"Report written to: {report_path}")

    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
