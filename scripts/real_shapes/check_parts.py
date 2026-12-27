#!/usr/bin/env python3
"""check_parts.py — verify the VTP part files left in `_d0_parts/` before a resume.

A part written while the home quota was full can be truncated; `vtp --skip_existing` would
keep it and `finalize` would assemble a wrong level 0. Every part must load, have the
shape (end - start, V0), dtype float32, and only finite non-negative values. With --delete
the bad parts are removed so the next `vtp --skip_existing` recomputes them.
    python scripts/real_shapes/check_parts.py --dataset SMAL_r [--delete]
"""
import argparse, numpy as np
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--delete", action="store_true")
a = ap.parse_args()
root = Path(f"TrainData/{a.dataset}/mesh_multilevel_subset_cascade_ladder_rf_v2")
shapes = [l.split()[0] for l in open(f"TrainData/{a.dataset}/shapes.txt") if l.strip() and not l.startswith("#")]
bad, tot = [], 0
for s in shapes:
    sd = root / s
    l0 = sorted(sd.glob("level_0_v*"), key=lambda d: int(d.name.split("_v")[1]))
    nv = int(l0[-1].name.split("_v")[1]) if l0 else -1
    parts = sorted((sd / "_d0_parts").glob("part_*.npy"))
    for p in parts:
        tot += 1
        st, en = (int(x) for x in p.stem.split("_")[1:3])
        try:
            D = np.load(p, mmap_mode="r")
            ok = D.shape == (en - st, nv) and D.dtype == np.float32 and bool(np.isfinite(D).all()) and bool((D >= 0).all())
            if not ok: bad.append((s, p, f"shape={D.shape} dtype={D.dtype} max={float(np.nanmax(D)):.4g}"))
        except Exception as e:
            bad.append((s, p, f"LOAD_ERROR {str(e)[:100]}"))
    if parts: print(f"{s}: {len(parts)} parts, {sum(1 for b in bad if b[0] == s)} bad", flush=True)
print(f"TOTAL parts {tot}, bad {len(bad)}")
for s, p, why in bad:
    print(f"BAD {p}: {why}")
    if a.delete: p.unlink(); print(f"  deleted")
