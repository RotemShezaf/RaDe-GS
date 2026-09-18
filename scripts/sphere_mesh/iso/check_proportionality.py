"""Q45(d): verify the on-disk sphere_iso_mm_80 patch counts match the
proportional allocation EXACTLY (per (shape, level): n_examples ==
num_iterations * targets_per_iter, for every ring).

Usage:
    python scripts/sphere_mesh/iso/check_proportionality.py \
        [--parts TrainData/datasets/gaussian_patches/sphere_iso_mm_80/_parts] \
        [--alloc DataSets/configs/sphere/mesh_multilevel_iso/gaussian_sources/proportional_iters.json]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PART_RE = re.compile(r"gaussian_examples_ring(\d+)_n(\d+)\.npy$")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="TrainData/datasets/gaussian_patches/"
                                       "sphere_iso_mm_80/_parts")
    ap.add_argument("--alloc", default="DataSets/configs/sphere/"
                                       "mesh_multilevel_iso/gaussian_sources/"
                                       "proportional_iters.json")
    ap.add_argument("--rings", default="2,3,4")
    args = ap.parse_args(argv)

    alloc = json.load(open(args.alloc))
    iters, tpi = alloc["iters"], alloc["targets_per_iter"]
    # num_sources-aware allocations (sphere_iso_log) carry a per-tag
    # "examples" map (iters x EFFECTIVE examples/iter, which is < tpi on
    # levels with V - num_sources < tpi); older JSONs fall back to n_it * tpi.
    expected_examples = alloc.get("examples")
    rings = [int(r) for r in args.rings.split(",")]
    parts = Path(args.parts)

    bad, missing, total = [], [], {r: 0 for r in rings}
    for tag, n_it in iters.items():
        expected = (expected_examples[tag] if expected_examples is not None
                    else n_it * tpi)
        if expected == 0:
            continue
        shape, lv = tag.split("/")
        for r in rings:
            hits = list((parts / shape / lv).glob(f"gaussian_examples_ring{r}_n*.npy"))
            if len(hits) != 1:
                missing.append((tag, r, len(hits)))
                continue
            n = int(PART_RE.search(hits[0].name).group(2))
            total[r] += n
            if n != expected:
                bad.append((tag, r, n, expected))

    print(f"[prop-check] {len(iters)} allocations x {len(rings)} rings "
          f"(power={alloc.get('power', 1.0):g})")
    for r in rings:
        print(f"  ring{r}: on-disk total = {total[r]:,} "
              f"(allocated {alloc['realized_examples']:,})")
    if missing:
        print(f"[prop-check] MISSING part files: {len(missing)} "
              f"e.g. {missing[:5]}")
    if bad:
        print(f"[prop-check] COUNT MISMATCH: {len(bad)} e.g. {bad[:5]}")
    ok = (not missing and not bad
          and all(total[r] == alloc["realized_examples"] for r in rings))
    print(f"[prop-check] {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
