#!/usr/bin/env python
"""Merge per-shape mesh-patch outputs into one combined file per animal per ring.

The parallel launcher (generate_patches_parallel.sh) generates patches per SHAPE
into ``<out_root>/_per_shape/<shape>/`` (one ``gaussian_examples_ring{r}_n*.npy``
per ring, combining that shape's levels 2-6). This script vstacks each animal's
shapes into ``<out_root>/<animal>/gaussian_examples_ring{r}_n<total>.npy`` so the
per-animal config (a plain GaussianPatchDataset) and the main combined config load
one file per ring per animal.

Row width is constant per ring (patches are always padded to the ring_size_mapping
cap), so a straight vstack is valid. No metadata is needed at load time — the loader
globs ``gaussian_examples_ring*.npy``, computes Stage-2 normalization from the data,
and resolves ``mask_constant`` from the dataset config.

Usage:
  python merge_per_shape.py                          # merge all animals, rings 2 3
  python merge_per_shape.py --animals cat shark      # subset
  python merge_per_shape.py --delete_per_shape       # reclaim disk after merge
  python merge_per_shape.py --dry                     # plan only
"""
import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT = ROOT / "TrainData/datasets/gaussian_patches/tosca_mesh_multilevel_87"


def animal_of(shape: str) -> str:
    return re.sub(r"\d+$", "", shape)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default=str(DEFAULT_OUT))
    ap.add_argument("--per_shape_subdir", default="_per_shape")
    ap.add_argument("--rings", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--animals", nargs="*", default=None,
                    help="Subset of animals to merge (default: all found).")
    ap.add_argument("--delete_per_shape", action="store_true",
                    help="Delete per-shape dirs after a verified merge.")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    ps_root = out_root / args.per_shape_subdir
    if not ps_root.is_dir():
        raise SystemExit(f"per-shape dir not found: {ps_root}")

    # Group per-shape dirs by animal
    shape_dirs = sorted([d for d in ps_root.iterdir() if d.is_dir()])
    by_animal = defaultdict(list)
    for d in shape_dirs:
        by_animal[animal_of(d.name)].append(d)
    animals = sorted(by_animal) if not args.animals else sorted(args.animals)

    print(f"Merge | out_root={out_root}")
    print(f"  per-shape dirs: {len(shape_dirs)} across {len(by_animal)} animals; rings={args.rings}")

    grand = {"animals": {}, "totals": {f"ring{r}": 0 for r in args.rings}}
    problems = []
    for a in animals:
        dirs = by_animal.get(a, [])
        if not dirs:
            problems.append(f"{a}: no per-shape dirs")
            continue
        a_out = out_root / a
        a_info = {"n_shapes": len(dirs), "shapes": [d.name for d in dirs], "rings": {}}
        for r in args.rings:
            files = []
            for d in sorted(dirs):
                cand = sorted(d.glob(f"gaussian_examples_ring{r}_n*.npy"))
                if not cand:
                    problems.append(f"{a}/{d.name}: missing ring{r} file")
                    files = None
                    break
                files.append(cand[-1])  # latest if multiple
            if files is None:
                continue
            if args.dry:
                print(f"  [{a}] ring{r}: would vstack {len(files)} shape files -> {a_out}")
                continue
            arrs = [np.load(f) for f in files]
            widths = {x.shape[1] for x in arrs}
            if len(widths) != 1:
                problems.append(f"{a} ring{r}: inconsistent row widths {widths}")
                continue
            combined = np.vstack(arrs)
            a_out.mkdir(parents=True, exist_ok=True)
            # remove any stale merged files for this ring
            for old in a_out.glob(f"gaussian_examples_ring{r}_n*.npy"):
                old.unlink()
            out_path = a_out / f"gaussian_examples_ring{r}_n{len(combined)}.npy"
            np.save(out_path, combined)
            a_info["rings"][f"ring{r}"] = {
                "num_examples": int(len(combined)),
                "row_width": int(combined.shape[1]),
                "per_shape": {d.name: int(a.shape[0]) for d, a in zip(sorted(dirs), arrs)},
                "file": out_path.name,
            }
            grand["totals"][f"ring{r}"] += int(len(combined))
            print(f"  [{a}] ring{r}: {len(combined):,} rows x {combined.shape[1]} -> {out_path.name}")
        grand["animals"][a] = a_info
        if not args.dry and a_info["rings"]:
            with open(a_out / "merge_manifest.json", "w") as f:
                json.dump(a_info, f, indent=2)

    if problems:
        print("\nPROBLEMS (merge incomplete — investigate before training):")
        for p in problems:
            print(f"  - {p}")

    if not args.dry and not problems and args.delete_per_shape:
        print(f"\nDeleting per-shape dir tree {ps_root} ...")
        shutil.rmtree(ps_root)

    if not args.dry:
        with open(out_root / "merge_summary.json", "w") as f:
            json.dump(grand, f, indent=2)
        print(f"\nTotals: " + ", ".join(f"ring{r}={grand['totals'][f'ring{r}']:,}" for r in args.rings))
        print(f"Summary: {out_root / 'merge_summary.json'}")
        if problems:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
