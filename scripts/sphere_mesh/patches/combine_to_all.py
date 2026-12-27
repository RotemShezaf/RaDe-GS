"""Merge per-(shape,level) sphere patch parts into ONE `all/` file per ring (float32).

The per-level launcher writes
    _parts/<shape>/<leveltag>/gaussian_examples_ring{r}_n*.npy   (float64, as generated)
The sphere dataset has a SINGLE data source (`sphere_mm_all` -> `<out_root>/all`), and
the loader reads exactly ONE `gaussian_examples_ring{r}_*.npy` per ring from that dir, so
ALL 80 shapes x 10 levels must be vstacked into one file per ring.

Uses an open_memmap output (streamed, low-RAM) and casts float64 -> float32 on write
(the loader trains in float32 anyway; halves disk from ~70 GB to ~35 GB). Constant row
width per ring makes the straight vstack valid. Copies one part's config.yaml /
generation_metadata.json up to `all/` for convention.
"""
import argparse, shutil
from pathlib import Path
import numpy as np
from numpy.lib.format import open_memmap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", required=True, help="_parts root (<shape>/<level>/*.npy)")
    ap.add_argument("--out", required=True, help="destination `all/` dir")
    ap.add_argument("--rings", type=int, nargs="+", default=[2, 3, 4])
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    parts = Path(a.parts); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dt = np.float32 if a.dtype == "float32" else np.float64
    problems = []
    for r in a.rings:
        files = sorted(parts.glob(f"*/*/gaussian_examples_ring{r}_n*.npy"))
        if not files:
            problems.append(f"ring{r}: NO part files under {parts}"); continue
        # First pass: verify constant width, sum rows.
        width, total, shapes = None, 0, {}
        for f in files:
            arr = np.load(f, mmap_mode="r")
            if width is None:
                width = arr.shape[1]
            elif arr.shape[1] != width:
                problems.append(f"ring{r}: width {arr.shape[1]} != {width} ({f})"); continue
            total += arr.shape[0]
            shapes.setdefault(f.parts[-3], 0)
            shapes[f.parts[-3]] += arr.shape[0]
        print(f"ring{r}: {len(files)} parts, {len(shapes)} shapes, {total:,} rows x {width} "
              f"-> {a.dtype} ({total*width*np.dtype(dt).itemsize/1e9:.1f} GB)", flush=True)
        if a.dry:
            continue
        # Second pass: stream into an open_memmap output, casting to float32.
        for stale in out.glob(f"gaussian_examples_ring{r}_n*.npy"):
            stale.unlink()
        outp = out / f"gaussian_examples_ring{r}_n{total}.npy"
        mm = open_memmap(outp, mode="w+", dtype=dt, shape=(total, width))
        off = 0
        for f in files:
            arr = np.load(f, mmap_mode="r")
            mm[off:off + arr.shape[0]] = arr.astype(dt)
            off += arr.shape[0]
        mm.flush(); del mm
        assert off == total, f"ring{r}: wrote {off} != {total}"
        print(f"  ring{r} -> {outp.name}", flush=True)

    # Copy convention files (config.yaml / generation_metadata.json) from any part.
    if not a.dry:
        for name in ("config.yaml", "generation_metadata.json"):
            src = next(parts.glob(f"*/*/{name}"), None)
            if src is not None:
                shutil.copyfile(src, out / name)   # copyfile: no chmod (CIFS targets refuse it)

    if problems:
        print(f"\nPROBLEMS ({len(problems)}):")
        for p in problems[:30]:
            print("  ", p)
        raise SystemExit(1)
    print("combine_to_all OK")


if __name__ == "__main__":
    main()
