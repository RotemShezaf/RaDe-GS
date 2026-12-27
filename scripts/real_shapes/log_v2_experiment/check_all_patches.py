#!/usr/bin/env python3
"""check_all_patches.py — verify the merged `all/` patch files of a real-shape dataset: shape == (allocation rows,
5*cap+6), float64, finite on 200k sampled rows, non-zero tail, first rows identical to the first part file.
    srun --mem=16G python scripts/real_shapes/log_v2_experiment/check_all_patches.py <patch root> <cap3> <cap4> <proportional_iters.json>
"""
import json, sys, numpy as np
from pathlib import Path
root = Path(sys.argv[1]); caps = {3: int(sys.argv[2]), 4: int(sys.argv[3])}
alloc = json.load(open(sys.argv[4]))
exp_rows = alloc["realized_examples"]
for r, cap in caps.items():
    f = sorted((root / "all").glob(f"gaussian_examples_ring{r}_n*.npy"))[0]
    a = np.load(f, mmap_mode="r")
    cols = cap * 5 + 6
    ok_shape = a.shape == (exp_rows, cols) and a.dtype == np.float64
    rng = np.random.default_rng(0); idx = np.sort(rng.choice(a.shape[0], 200000, replace=False))
    s = np.asarray(a[idx]); fin = np.isfinite(s).all()
    tail = np.asarray(a[-5:]); tail_nonzero = bool(np.abs(tail).sum() > 0)
    # the first rows must equal the first part file of the first selector entry
    parts = sorted((root / "_parts").rglob(f"gaussian_examples_ring{r}_n*.npy"))
    p0 = np.load(parts[0], mmap_mode="r")
    first_match = bool(np.array_equal(np.asarray(a[:len(p0)]), np.asarray(p0))) if ok_shape else None
    print(f"ring {r}: {f.name} shape={a.shape} dtype={a.dtype} expected=({exp_rows},{cols}) ok_shape={ok_shape} "
          f"finite_sample={fin} tail_nonzero={tail_nonzero} first_part_match={first_match} ({parts[0].parent.parent.name}/{parts[0].parent.name}) n_parts={len(parts)}", flush=True)
