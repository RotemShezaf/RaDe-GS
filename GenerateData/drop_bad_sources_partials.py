#!/usr/bin/env python3
"""Drop a single bad source from a partial geodesic dataset.

Steps:
1. Back up gt_partial/ -> gt_partial.bak_<timestamp>/
2. For each batch NPZ, remove the row(s) belonging to the bad source
   (identified by its gaussian_index). Rewrite NPZ in-place.
3. Print before/after stats.

Targets (hard-coded from Step 3c localization):
  - ncc_3d_texture/dog0/.../sweep_u15      \u2192 bad src_row 6 \u2192 gid 76949
  - ncc_3d_texture/gorilla5/.../sweep_u14  \u2192 bad src_row 3 \u2192 gid 113011
"""
from __future__ import annotations
import datetime as dt
import shutil
import sys
from pathlib import Path

import numpy as np


TARGETS = [
    ("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/dog0/high_res_subdivide_butterfly_3/light_0/sweep_u15/geodesic_distance", 76949),
    ("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/gorilla5/high_res_subdivide_butterfly_3/light_0/sweep_u14/geodesic_distance", 113011),
]


def drop_bad_source(geo_dir: Path, bad_gid: int) -> dict:
    partial = geo_dir / "gt_partial"
    if not partial.exists():
        return {"path": str(geo_dir), "error": "no_gt_partial"}

    # 1) backup
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = geo_dir / f"gt_partial.bak_dropbad_{ts}"
    shutil.copytree(partial, backup)
    print(f"  backed up to: {backup.name}")

    # 2) scan batches and rewrite those containing the bad source
    batches = sorted(partial.glob("sources_batch_*.npz"))
    n_before = n_after = 0
    n_touched = 0
    for b in batches:
        with np.load(b, allow_pickle=False) as z:
            data = {k: z[k].copy() for k in z.files}
        # source rows in this batch
        src_g = data.get("source_gaussian_indices")
        if src_g is None:
            continue
        S = len(src_g)
        n_before += S
        keep = src_g != bad_gid
        n_drop = int((~keep).sum())
        if n_drop == 0:
            n_after += S
            continue
        # Drop rows from ALL per-source arrays.  Any array with first dim == S is a per-source array.
        new_data = {}
        for k, v in data.items():
            if hasattr(v, "shape") and len(v.shape) > 0 and v.shape[0] == S:
                new_data[k] = v[keep]
            else:
                new_data[k] = v
        n_after += int(keep.sum())
        n_touched += 1
        np.savez_compressed(b, **new_data)
        print(f"  {b.name}: {S} -> {int(keep.sum())} sources (dropped {n_drop})")

    return {"path": str(geo_dir), "bad_gid": bad_gid, "n_batches_touched": n_touched,
            "n_sources_before": n_before, "n_sources_after": n_after, "backup": str(backup)}


def main():
    for rel, gid in TARGETS:
        d = Path(rel)
        print(f"\n=== {d} ===")
        if not d.exists():
            print("  MISSING, skipping"); continue
        res = drop_bad_source(d, gid)
        print(f"  RESULT: {res}")


if __name__ == "__main__":
    sys.exit(main() or 0)
