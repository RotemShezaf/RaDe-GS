"""CLI: compute ground-truth geodesics on level 0 and transfer to all levels.

Runs VTP on the level-0 mesh from ``n_sources`` FPS sources (chosen on the
lowest-res level), then writes ``gt_geodesic.npz`` into every
``<shape>/level_<N>_v<count>/`` by index subsetting.

Examples
--------
    python -m GenerateData.tosca_mesh.compute_mesh_geodesic --shape cat0 --validate
    python -m GenerateData.tosca_mesh.compute_mesh_geodesic \
        --dataset_txt DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh.txt

NOTE: VTP on a ~2M-vertex level-0 mesh is heavy — launch via SLURM. This is a
*thin* driver over ``mesh_geodesic_lib.compute_and_save``.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from GenerateData.tosca_mesh import mesh_geodesic_lib as mgl


def _read_shapes_list(path) -> list:
    out, seen = [], set()
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        shape = s.split()[0].split("/")[0]
        if shape not in seen:
            seen.add(shape)
            out.append(shape)
    return out


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Mesh geodesic GT (level 0 + transfer).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape", type=str, help="Single TOSCA shape name")
    g.add_argument("--dataset_txt", type=str,
                   help="Text file listing shapes (or <shape>/level... paths)")
    p.add_argument("--mesh_root", type=str, default="TrainData/TOSCA/mesh_multilevel",
                   help="Root holding <shape>/level_<N>_v<count>/ (from create_mesh_levels)")
    p.add_argument("--num_sources", type=int, default=64,
                   help="Total FPS source pool per shape (deterministic, resumable).")
    p.add_argument("--current_sources", type=int, default=32,
                   help="Compute this many NEW sources this run (FPS-subselected from "
                        "the not-yet-done pool, seeded by done sources). Re-run to "
                        "resume the rest. None/>=remaining computes all remaining.")
    p.add_argument("--method", choices=["vtp", "fmm", "gdist"], default="vtp")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_level0", action="store_true",
                   help="Also persist level-0 geodesic (large; off by default).")
    p.add_argument("--validate", action="store_true",
                   help="Run quick per-level geodesic checks and write a report")
    p.add_argument("--no_strict_pinned", action="store_true",
                   help="Disable the pinned-source guarantee (by default the job ABORTS "
                        "if a chosen current source is not an exact pinned pool source).")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    verbose = not args.quiet
    shapes = [args.shape] if args.shape else _read_shapes_list(args.dataset_txt)
    root = Path(args.mesh_root)

    if args.dry_run:
        print(f"[dry-run] {len(shapes)} shape(s): {shapes}")
        print(f"[dry-run] mesh_root={root} num_sources={args.num_sources} "
              f"method={args.method} seed={args.seed}")
        for s in shapes:
            sd = root / s
            print(f"  {s}: {'manifest OK' if (sd / 'manifest.json').exists() else 'MISSING manifest'} ({sd})")
        return 0

    n_ok, n_fail = 0, 0
    for s in shapes:
        sd = root / s
        if not (sd / "manifest.json").exists():
            print(f"[ERROR] {s}: no manifest at {sd} — run create_mesh_levels first")
            n_fail += 1
            continue
        try:
            mgl.compute_and_save(sd, num_sources=args.num_sources,
                                 current_sources=args.current_sources, method=args.method,
                                 seed=args.seed, save_level0=args.save_level0,
                                 validate=args.validate,
                                 strict_pinned=not args.no_strict_pinned, verbose=verbose)
            n_ok += 1
        except Exception as e:
            n_fail += 1
            print(f"[ERROR] {s}: {e}")
            traceback.print_exc()
    print(f"\n[summary] ok={n_ok} fail={n_fail} / {len(shapes)}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
