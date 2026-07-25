"""Proportional patch allocation for sphere_iso_mm_80 (Q29-Q33).

Scans the iso dataset's ACTUAL per-(shape, level) vertex counts (from the
level dirnames, Q32) and splits a fixed TOTAL example budget per ring in
EXACT proportion to V (no floor, Q31):

    alloc(shape, level) = TOTAL * V_sl / sum(V)
    num_iterations(shape, level) = round(alloc / num_train_points)   # Q33

Outputs (into the config gaussian_sources dir):
    proportional_iters.json   {"iters": {"sphere0/level_1_v435200": 2500, ...}}
    spheres_all.txt           selector (one shape/leveltag per line)

Usage:
    python scripts/sphere_mesh/iso/compute_proportional_iters.py \
        [--mesh_root TrainData/Sphere/mesh_multilevel_iso] \
        [--total 8000000] [--targets_per_iter 20] \
        [--out_dir DataSets/configs/sphere/mesh_multilevel_iso/gaussian_sources]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LEVEL_RE = re.compile(r"^level_(\d+)_v(\d+)$")


def scan_levels(mesh_root: Path) -> dict:
    """{shape/leveltag: vertex_count} from dirnames, sorted (shape, level)."""
    out = {}
    for shape_dir in sorted(mesh_root.iterdir()):
        if not (shape_dir.is_dir() and shape_dir.name.startswith("sphere")):
            continue
        for lv in sorted(shape_dir.iterdir()):
            m = LEVEL_RE.match(lv.name)
            if m and (lv / "gt_geodesic.npz").exists():
                out[f"{shape_dir.name}/{lv.name}"] = int(m.group(2))
    return out


def allocate(counts: dict, total: int, targets_per_iter: int) -> dict:
    sum_v = sum(counts.values())
    return {tag: max(0, round(total * v / sum_v / targets_per_iter))
            for tag, v in counts.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh_root",
                    default="TrainData/Sphere/mesh_multilevel_iso")
    ap.add_argument("--total", type=int, default=8_000_000,
                    help="target examples per ring across the whole dataset")
    ap.add_argument("--targets_per_iter", type=int, default=20,
                    help="num_train_points per iteration (Q33/Q34)")
    ap.add_argument("--out_dir",
                    default="DataSets/configs/sphere/mesh_multilevel_iso/"
                            "gaussian_sources")
    ap.add_argument("--expect_shapes", type=int, default=80)
    ap.add_argument("--expect_levels", type=int, default=12)
    args = ap.parse_args(argv)

    mesh_root = Path(args.mesh_root)
    counts = scan_levels(mesh_root)
    shapes = {t.split("/")[0] for t in counts}
    n_expected = args.expect_shapes * args.expect_levels
    if len(counts) != n_expected:
        raise SystemExit(
            f"SUSPICIOUS DATA: found {len(counts)} levels over {len(shapes)} "
            f"shapes; expected {n_expected} "
            f"({args.expect_shapes}x{args.expect_levels}). "
            f"Refusing to allocate on a partial dataset "
            f"(--expect_shapes/--expect_levels to override).")

    iters = allocate(counts, args.total, args.targets_per_iter)
    realized = sum(n * args.targets_per_iter for n in iters.values())
    zero = [t for t, n in iters.items() if n == 0]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "proportional_iters.json", "w") as f:
        json.dump({"total_target": args.total,
                   "targets_per_iter": args.targets_per_iter,
                   "sum_vertices": sum(counts.values()),
                   "realized_examples": realized,
                   "iters": iters}, f, indent=1)
    with open(out_dir / "spheres_all.txt", "w") as f:
        f.write("# sphere_iso_mm_80 selector (proportional patches; Q29-Q33)\n")
        for tag in counts:
            f.write(tag + "\n")

    print(f"[prop] {len(counts)} levels, sum V = {sum(counts.values()):,}")
    print(f"[prop] realized examples/ring = {realized:,} "
          f"(target {args.total:,}, drift "
          f"{100 * (realized - args.total) / args.total:+.2f}%)")
    if zero:
        print(f"[prop] WARNING: {len(zero)} levels allocated 0 iterations: "
              f"{zero[:5]}{'...' if len(zero) > 5 else ''}")
    print(f"[prop] wrote {out_dir}/proportional_iters.json + spheres_all.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
