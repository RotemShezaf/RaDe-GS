"""CLI: build sphere mesh-vertex track shapes (noisy unit spheres, pyacvd
levels, analytic geodesic GT).

Examples
--------
# one shape (the srun fan-out unit):
python -m GenerateData.sphere_mesh.create_sphere_levels --shape sphere0 --skip_existing

# a range, serially:
python -m GenerateData.sphere_mesh.create_sphere_levels --num_shapes 80

# tiny smoke ladder:
python -m GenerateData.sphere_mesh.create_sphere_levels --shape sphere0 \
    --out_root /tmp/sphere_smoke --targets 2000,1000,500 --num_sources 16
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from GenerateData.sphere_mesh import sphere_mesh_lib as sml


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape", help="single shape name, e.g. sphere0")
    g.add_argument("--shapes", help="space/comma-separated shape names")
    g.add_argument("--shapes_list", help=".txt with one shape name per line (# comments)")
    g.add_argument("--num_shapes", type=int,
                   help="build sphere0..sphere<N-1>")
    p.add_argument("--out_root", default=None,
                   help="default: TrainData/Sphere/mesh_multilevel (uv) or "
                        "TrainData/Sphere/mesh_multilevel_iso (iso modes)")
    p.add_argument("--base_mode", default="uv",
                   choices=["uv", "iso_force_rand", "iso_force_fib"],
                   help="uv = original noisy-UV+pyacvd path (unchanged); "
                        "iso_* = sphere_iso force-relaxation track")
    p.add_argument("--iso_iters", type=int, default=sml.ISO_FORCE_ITERS,
                   help="force-relaxation iterations (iso modes only)")
    p.add_argument("--targets", default=None,
                   help="comma-separated vertex targets, finest first "
                        "(default: the track's standard ladder)")
    p.add_argument("--ext_coarse", action="store_true",
                   help="append the 3 EXTRA coarse levels (108, 54, 27) to the "
                        "default ladder -> level_13/14/15, every vertex a "
                        "source (2026-07-30). Ignored when --targets is given.")
    p.add_argument("--ext_coarse14", action="store_true",
                   help="like --ext_coarse but ALSO appends the 14-vertex level "
                        "-> level_13/14/15/16 (2026-07-31). Ignored when "
                        "--targets is given; implies --ext_coarse.")
    p.add_argument("--num_sources", type=int, default=sml.DEFAULT_NUM_SOURCES)
    p.add_argument("--base_factor", type=float, default=sml.DEFAULT_BASE_FACTOR)
    p.add_argument("--base_floor", type=int, default=sml.DEFAULT_BASE_FLOOR)
    p.add_argument("--count_tol", type=float, default=sml.DEFAULT_COUNT_TOL)
    p.add_argument("--max_attempts", type=int, default=sml.DEFAULT_MAX_ATTEMPTS)
    p.add_argument("--skip_existing", action="store_true",
                   help="skip levels whose gt_geodesic.npz already exists")
    p.add_argument("--dvert_dtype", default="float32",
                   choices=["float32", "float64"],
                   help="on-disk dtype of gt_geodesic dvert (math is always "
                        "float64; float64 storage for the f64 pipeline, "
                        "plan_sphere_iso_f64_k4_2026-07-31)")
    p.add_argument("--dry_run", action="store_true")
    return p


def resolve_shapes(args) -> list:
    if args.shape:
        return [args.shape]
    if args.shapes:
        return [s for s in args.shapes.replace(",", " ").split() if s]
    if args.shapes_list:
        out = []
        for line in Path(args.shapes_list).read_text().splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                out.append(s.split()[0].split("/")[0])
        return out
    return [sml.shape_name(i) for i in range(args.num_shapes)]


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    shapes = resolve_shapes(args)
    iso = args.base_mode != "uv"
    if args.out_root is None:
        args.out_root = ("TrainData/Sphere/mesh_multilevel_iso" if iso
                         else "TrainData/Sphere/mesh_multilevel")
    if args.targets is None:
        base_targets = sml.ISO_TARGETS if iso else sml.DEFAULT_TARGETS
        if args.ext_coarse14:
            base_targets = base_targets + sml.ISO_EXT14_TARGETS
        elif args.ext_coarse:
            base_targets = base_targets + sml.ISO_EXT_TARGETS
        args.targets = ",".join(str(t) for t in base_targets)
    elif args.ext_coarse or args.ext_coarse14:
        print("[sphere_mesh] --ext_coarse/--ext_coarse14 ignored "
              "(explicit --targets given)")
    targets = [int(t) for t in args.targets.split(",") if t.strip()]
    print(f"[sphere_mesh] {len(shapes)} shape(s) -> {args.out_root} "
          f"base_mode={args.base_mode} targets={targets} "
          f"sources={args.num_sources}")
    if args.dry_run:
        for s in shapes:
            print(f"  would build {s} (seed {sml.parse_shape_name(s)})")
        return 0

    failed = []
    for s in shapes:
        try:
            sml.build_shape(
                sml.parse_shape_name(s), Path(args.out_root),
                targets=targets, num_sources=args.num_sources,
                base_factor=args.base_factor, count_tol=args.count_tol,
                max_attempts=args.max_attempts, base_floor=args.base_floor,
                skip_existing=args.skip_existing,
                base_mode=args.base_mode, iso_iters=args.iso_iters,
                dvert_dtype=args.dvert_dtype)
        except Exception:
            traceback.print_exc()
            failed.append(s)
    if failed:
        print(f"[sphere_mesh] FAILED shapes: {failed}")
        return 1
    print(f"[sphere_mesh] all {len(shapes)} shape(s) done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
