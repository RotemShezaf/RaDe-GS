#!/usr/bin/env python3
"""Merge patch parts into the single `all/` file while DELETING each part once its rows
are safely in the output, so the merge needs (almost) no extra disk.

Written 2026-12-01 after the uniform_hfmm merge hit the home-directory disk quota
(plan_haber_h_embedding_correction_2026-12-01). Same row order and output layout as
scripts/sphere_mesh/patches/combine_to_all.py (sorted glob of
<parts>/<shape>/<level>/gaussian_examples_ring<r>_n*.npy). If the process dies, the parts
already consumed are gone: regenerate the dataset (minutes on the CPU fleet).
Write <dataset>/_parts_manifest.json BEFORE running this.

    python scripts/sphere_mesh/iso_log/haber/combine_consume_parts.py \
        --parts <dataset>/_parts --out <dataset>/all --ring 4
"""
import argparse, os, shutil
from pathlib import Path
import numpy as np
from numpy.lib.format import open_memmap

ap = argparse.ArgumentParser()
ap.add_argument("--parts", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--ring", type=int, default=4)
ap.add_argument("--flush_gb", type=float, default=2.0)
a = ap.parse_args()
parts, out = Path(a.parts), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
files = sorted(parts.glob(f"*/*/gaussian_examples_ring{a.ring}_n*.npy"))
assert files, f"no parts under {parts}"
rows = [int(f.stem.split("_n")[-1]) for f in files]
width = np.load(files[0], mmap_mode="r").shape[1]
total = sum(rows)
for name in ("config.yaml", "generation_metadata.json"):
    src = next(parts.glob(f"*/*/{name}"), None)
    if src is not None:
        shutil.copy(src, out / name)
for stale in out.glob(f"gaussian_examples_ring{a.ring}_n*.npy"):
    stale.unlink()
outp = out / f"gaussian_examples_ring{a.ring}_n{total}.npy"
print(f"ring{a.ring}: {len(files)} parts, {total:,} rows x {width} -> {outp} "
      f"({total * width * 8 / 1e9:.1f} GB), consuming parts", flush=True)
mm = open_memmap(outp, mode="w+", dtype=np.float64, shape=(total, width))
off, pending, pending_bytes = 0, [], 0
for i, (f, n) in enumerate(zip(files, rows)):
    arr = np.load(f)
    assert arr.shape == (n, width) and arr.dtype == np.float64, (f, arr.shape, arr.dtype)
    mm[off:off + n] = arr
    off += n; pending.append(f); pending_bytes += arr.nbytes
    if pending_bytes >= a.flush_gb * 1e9 or i + 1 == len(files):
        mm.flush()
        os.sync()
        for g in pending:
            g.unlink()
        pending, pending_bytes = [], 0
        print(f"  {i + 1}/{len(files)} parts merged and removed ({off:,} rows)", flush=True)
mm.flush(); del mm
assert off == total
chk = np.load(outp, mmap_mode="r")
assert chk.shape == (total, width) and np.isfinite(chk[-1]).all() and np.isfinite(chk[0]).all()
print("combine_consume_parts OK")
