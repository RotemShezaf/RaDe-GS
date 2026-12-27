#!/usr/bin/env python3
"""Per-row loss weights for E2(c): uniform sampling with the loss weight h^-4.

plan_experiment_run_E1_E3_2026-12-17, decision 15 / P5. On the log ladder h ~ V^(-1/2),
so h^-4 = V^2: the weight of a row is V^2 of its level divided by the dataset mean of
V^2. The mean weight is exactly 1 (loss scale and learning rate stay those of the V^2
allocation it stands for) and every row of a level has the same value. This is the loss
that the V^2 allocation samples; the allocation is the importance-sampled form of it.

The level of a row comes from the row ranges of `_parts_manifest.json`, which
make_floor_rowlists.py verifies against the data.

    python scripts/sphere_mesh/iso_log/plan/make_loss_weights.py [--power 2]

Output: TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_uniform_hfmm_w4/
            loss_weights_v2.npy (float64, one value per row of uniform_hfmm/all),
            loss_weights_summary.json
Used by `training.loss_weight_file` (models/loss_weight_utils.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
PATCHES = ROOT / "TrainData/datasets/gaussian_patches"
SRC = PATCHES / "sphere_iso_log_mm_80_uniform_hfmm"
OUT = PATCHES / "sphere_iso_log_mm_80_uniform_hfmm_w4"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--power", type=float, default=2.0,
                    help="weight = V^power (2 = h^-4, the V^2 allocation)")
    a = ap.parse_args()
    man = json.loads((SRC / "_parts_manifest.json").read_text())
    rows = np.array([int(p["rows"]) for p in man["parts"]])
    V = np.array([float(p["level"].split("_v")[1]) for p in man["parts"]])
    files = sorted((SRC / "all").glob("gaussian_examples_ring4_n*.npy"))
    n_file = int(np.load(files[0], mmap_mode="r").shape[0])
    if rows.sum() != n_file:
        raise SystemExit(f"manifest rows {rows.sum()} != file rows {n_file}")
    raw = np.repeat(V ** a.power, rows)                       # float64, one per row
    mean = float(np.sum(V ** a.power * rows) / rows.sum())
    w = raw / mean
    # exact mean 1: fold the last-bit residue of the float sum into the scale
    w = w / (np.sum(w, dtype=np.longdouble) / len(w)).astype(np.float64)
    assert w.dtype == np.float64 and len(w) == n_file and np.isfinite(w).all() and (w > 0).all()

    levels = {}
    for p, v in zip(man["parts"], V):
        levels.setdefault(p["level"], {"V": int(v), "rows": 0})["rows"] += int(p["rows"])
    start = np.concatenate([[0], np.cumsum(rows)])
    for k, p in enumerate(man["parts"]):
        seg = w[start[k]:start[k + 1]]
        lv = levels[p["level"]]
        if "weight" not in lv:
            lv["weight"] = float(seg[0])
        assert (seg == lv["weight"]).all(), "weights differ inside a level"
    total_w = float(np.sum(w, dtype=np.longdouble))
    for lv in levels.values():
        lv["loss_share_pct"] = round(100.0 * lv["weight"] * lv["rows"] / total_w, 4)
    table = sorted(({"level": k, **v} for k, v in levels.items()), key=lambda t: -t["V"])

    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"v{a.power:g}"
    np.save(OUT / f"loss_weights_{tag}.npy", w)
    summary = {"dataset": "sphere_iso_log_mm_80_uniform_hfmm", "rows": n_file,
               "rule": f"V^{a.power:g} of the row's level / dataset mean (= h^-{2 * a.power:g})",
               "mean": float(np.mean(w, dtype=np.longdouble)), "min": float(w.min()),
               "max": float(w.max()), "max_over_min": float(w.max() / w.min()),
               "per_level": table}
    (OUT / f"loss_weights_{tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{'level':16s} {'V':>6s} {'rows':>9s} {'weight':>12s} {'loss share':>11s}")
    for t in table:
        print(f"{t['level']:16s} {t['V']:6d} {t['rows']:9,d} {t['weight']:12.5e} {t['loss_share_pct']:10.3f}%")
    print(f"{n_file:,} weights, mean {summary['mean']:.15f}, max/min {summary['max_over_min']:.3e}"
          f" -> {(OUT / f'loss_weights_{tag}.npy').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
