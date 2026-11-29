#!/usr/bin/env python3
"""Train / eval split, selector and V^k allocation for the TOSCA log-ladder dataset
`tosca_log_v2_k4` (plans/plan_must_run_2026-11-25.md, Phase B).

Sphere-track recipe applied to TOSCA:
  * EVAL-ONLY shapes are fenced out of training (the old TOSCA dataset trained on the
    shapes it was evaluated on). ~20% of the poses of every animal are held out; the list
    is explicit (EVAL_ONLY) so it can never drift.
  * examples per (shape, level) proportional to V^power (default 4), no floor, with the
    num_sources-aware examples-per-iteration of the sphere allocation
    (`scripts/sphere_mesh/iso/compute_proportional_iters.allocate`, reused unchanged).

Only shapes whose log-ladder build is clean (manifest `ok`) are used.

Writes into DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_log_v2_k4/gaussian_sources/:
  train_shapes.txt, eval_shapes.txt, not_ok_shapes.json,
  tosca_log_all.txt        selector: every (train shape, level) as <shape>/<level dir>
  proportional_iters.json  {"iters": {tag: n}, "examples": {tag: n}, ...} (sphere format)

    python scripts/tosca/subdivide_mesh/mesh_multilevel_log_v2/make_selectors_and_iters.py [--dry_run]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "scripts/sphere_mesh/iso"))
from compute_proportional_iters import allocate, effective_targets_per_iter  # noqa: E402

MESH_ROOT = ROOT / "TrainData/TOSCA/mesh_multilevel_log_v2"
SHAPES_84 = ROOT / "DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/gaussian_sources/_shapes.txt"
OUT = ROOT / "DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_log_v2_k4/gaussian_sources"
LEVEL_RE = re.compile(r"^level_(\d+)_v(\d+)$")
# Held-out poses: the highest-numbered ~20% of each animal (cat 2/10, centaur 1/6, david 2/8,
# dog 2/9, gorilla 1/4, horse 2/12, michael 4/19, victoria 3/13, wolf 1/3) = 18 of 84.
# NOTE: TOSCA poses of one animal are near-isometric deformations of ONE subject, so this
# tests unseen poses, not unseen subjects.
EVAL_ONLY = ["cat8", "cat10", "centaur5", "david12", "david13", "dog8", "dog10", "gorilla14",
             "horse16", "horse17", "michael16", "michael17", "michael18", "michael19",
             "victoria23", "victoria24", "victoria25", "wolf2"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--total", type=int, default=8_000_000, help="examples per ring (sphere track: 8M)")
    ap.add_argument("--targets_per_iter", type=int, default=20)
    ap.add_argument("--num_sources", type=int, default=1)
    ap.add_argument("--power", type=float, default=4.0)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)

    shapes = [l.split()[0] for l in SHAPES_84.read_text().splitlines() if l.strip() and not l.startswith("#")]
    missing = [s for s in EVAL_ONLY if s not in shapes]
    if missing:
        raise SystemExit(f"EVAL_ONLY shapes not in the 84-shape list: {missing}")
    not_ok, levels = {}, {}
    for s in shapes:
        mp = MESH_ROOT / s / "manifest_decl0_v2.json"
        if not mp.exists():
            not_ok[s] = "not built"
            continue
        man = json.loads(mp.read_text())
        if not man.get("ok"):
            not_ok[s] = f"QA failed at {man.get('failed_levels')}"
            continue
        lv = sorted(((int(m.group(1)), d.name, int(m.group(2))) for d in (MESH_ROOT / s).iterdir()
                     if (m := LEVEL_RE.match(d.name)) and int(m.group(1)) >= 1 and (d / "gt_geodesic.npz").exists()))
        if len(lv) != man["n_levels"]:
            not_ok[s] = f"{len(lv)} level dirs on disk, manifest says {man['n_levels']}"
            continue
        levels[s] = lv
    train = [s for s in shapes if s in levels and s not in EVAL_ONLY]
    evals = [s for s in shapes if s in levels and s in EVAL_ONLY]
    counts = {f"{s}/{name}": v for s in train for _n, name, v in levels[s]}
    iters = allocate(counts, a.total, a.targets_per_iter, power=a.power, num_sources=a.num_sources)
    eff = effective_targets_per_iter(counts, a.targets_per_iter, a.num_sources)
    examples = {t: iters[t] * eff[t] for t in counts}
    by_level = {}
    for t, n in examples.items():
        k = int(LEVEL_RE.match(t.split("/")[1]).group(1))
        by_level[k] = by_level.get(k, 0) + n
    tot = sum(examples.values())
    print(f"shapes: {len(shapes)} listed, {len(levels)} built clean ({len(train)} train, {len(evals)} eval-only), "
          f"{len(not_ok)} not ok: {not_ok}")
    print(f"allocation V^{a.power:g}: {tot:,} examples (target {a.total:,}); per level:")
    for k in sorted(by_level):
        print(f"  level {k:2d}: {by_level[k]:>10,} ({100 * by_level[k] / tot:6.2f}%)"
              f"  iters/shape ~ {by_level[k] // max(1, len(train)) // a.targets_per_iter}")
    if a.dry_run:
        return 0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "train_shapes.txt").write_text("\n".join(train) + "\n")
    (OUT / "eval_shapes.txt").write_text("\n".join(evals) + "\n")
    (OUT / "not_ok_shapes.json").write_text(json.dumps(not_ok, indent=1))
    (OUT / "tosca_log_all.txt").write_text(
        f"# tosca_log_v2_k4 selector ({len(train)} train shapes x 16 log levels 217600->850, power={a.power:g}, "
        f"num_sources={a.num_sources}; plans/plan_must_run_2026-11-25.md)\n" + "\n".join(counts) + "\n")
    (OUT / "proportional_iters.json").write_text(json.dumps({
        "total_target": a.total, "targets_per_iter": a.targets_per_iter, "power": a.power,
        "num_sources": a.num_sources, "n_train_shapes": len(train), "eval_only": evals,
        "realized_examples": tot, "n_zero_levels": sum(1 for v in iters.values() if v == 0),
        "examples_per_level": {str(k): v for k, v in sorted(by_level.items())},
        "iters": iters, "examples": examples}, indent=1))
    print(f"wrote selector + allocation -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
