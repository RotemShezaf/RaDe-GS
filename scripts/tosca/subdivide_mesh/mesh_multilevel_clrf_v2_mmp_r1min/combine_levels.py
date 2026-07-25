"""Combine per-(shape,level) patch parts into one per-shape dir per ring.

The per-level launcher writes ``_parts/<shape>/<leveltag>/gaussian_examples_ring{r}_n*.npy``.
This vstacks each shape's levels into ``_per_shape/<shape>/gaussian_examples_ring{r}_n<total>.npy``
(constant row width per ring => a straight vstack is valid), plus copies one level's
``config.yaml`` up to the shape dir (identical across levels; the loader/merge reads it).
The existing ``merge_per_shape.py`` then merges ``_per_shape`` into per-animal files.
"""
import argparse, shutil
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True)
    ap.add_argument("--per_shape", required=True)
    ap.add_argument("--rings", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    parts, ps_out = Path(a.parts), Path(a.per_shape)
    ps_out.mkdir(parents=True, exist_ok=True)
    shapes = sorted(d for d in parts.iterdir() if d.is_dir())
    print(f"combining {len(shapes)} shapes x rings {a.rings}")
    problems = []
    for sdir in shapes:
        levels = sorted(d for d in sdir.iterdir() if d.is_dir())
        out_shape = ps_out / sdir.name
        out_shape.mkdir(parents=True, exist_ok=True)
        # copy config.yaml (identical across a shape's levels) once
        for lv in levels:
            cfg = lv / "config.yaml"
            if cfg.exists():
                if not a.dry:
                    shutil.copy(cfg, out_shape / "config.yaml")
                break
        for r in a.rings:
            arrs, total = [], 0
            for lv in levels:
                fs = sorted(lv.glob(f"gaussian_examples_ring{r}_n*.npy"))
                if not fs:
                    problems.append(f"{sdir.name}/{lv.name}: ring{r} missing"); continue
                arrs.append(fs[0]); total += int(fs[0].stem.split("_n")[-1])
            if not arrs:
                problems.append(f"{sdir.name}: ring{r} NO parts"); continue
            if a.dry:
                print(f"  {sdir.name} ring{r}: {len(arrs)} levels -> {total} rows"); continue
            # verify constant width, then vstack
            w = None; stacks = []
            for f in arrs:
                x = np.load(f)
                if w is None: w = x.shape[1]
                elif x.shape[1] != w:
                    problems.append(f"{sdir.name} ring{r}: width {x.shape[1]} != {w} ({f.name})");
                stacks.append(x)
            merged = np.vstack(stacks)
            outp = out_shape / f"gaussian_examples_ring{r}_n{merged.shape[0]}.npy"
            for stale in out_shape.glob(f"gaussian_examples_ring{r}_n*.npy"):
                stale.unlink()
            np.save(outp, merged)
            print(f"  {sdir.name} ring{r}: {len(arrs)} levels -> {merged.shape} -> {outp.name}", flush=True)
    if problems:
        print(f"\nPROBLEMS ({len(problems)}):")
        for p in problems[:30]:
            print("  ", p)
        raise SystemExit(1)
    print("combine OK")


if __name__ == "__main__":
    main()
