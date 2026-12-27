#!/usr/bin/env python3
"""Train / eval split, selector and V^k allocation for a real-shape log-ladder dataset.
Copy of scripts/tosca/subdivide_mesh/mesh_multilevel_log_v2/make_selectors_and_iters.py with
the paths of _paths.py; the split comes from TrainData/<D>/splits/ (SMAL_r: 29 train / 20
held-out = cougar, hippo, horse — unseen species; user decision D2 of the plan) instead of the
TOSCA EVAL_ONLY list. Everything else is the same: examples per (shape, level) ∝ V^power, no
floor, num_sources-aware examples per iteration, only shapes whose log ladder is clean.
    python scripts/real_shapes/log_v2_experiment/make_selectors_and_iters.py --dataset SMAL_r [--dry_run]
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2] / "scripts/sphere_mesh/iso"))
from _paths import P, ROOT                                           # noqa: E402
from compute_proportional_iters import allocate, effective_targets_per_iter  # noqa: E402

LEVEL_RE = re.compile(r"^level_(\d+)_v(\d+)$")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--total", type=int, default=8_000_000, help="examples per ring (sphere / TOSCA: 8M)")
    ap.add_argument("--targets_per_iter", type=int, default=20)
    ap.add_argument("--num_sources", type=int, default=1)
    ap.add_argument("--power", type=float, default=4.0)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)
    p = P(a.dataset)
    shapes = p.read_list(p.shapes_txt)
    train_l = p.read_list(p.splits / "train.txt"); eval_l = p.read_list(p.splits / "heldout.txt")
    bad = [s for s in train_l + eval_l if s not in shapes]
    if bad or set(train_l) & set(eval_l) or len(train_l) + len(eval_l) != len(shapes):
        raise SystemExit(f"splits inconsistent with shapes.txt: unknown {bad}, overlap {set(train_l) & set(eval_l)}, "
                         f"{len(train_l)}+{len(eval_l)} != {len(shapes)}")
    not_ok, levels = {}, {}
    for s in shapes:
        mp = ROOT / p.mesh_root / s / "manifest_decl0_v2.json"
        if not mp.exists():
            not_ok[s] = "not built"; continue
        man = json.loads(mp.read_text())
        if not man.get("ok"):
            not_ok[s] = f"QA failed at {man.get('failed_levels')}"; continue
        lv = sorted(((int(m.group(1)), d.name, int(m.group(2))) for d in (ROOT / p.mesh_root / s).iterdir()
                     if (m := LEVEL_RE.match(d.name)) and int(m.group(1)) >= 1 and (d / "gt_geodesic.npz").exists()))
        if len(lv) != man["n_levels"]:
            not_ok[s] = f"{len(lv)} level dirs on disk, manifest says {man['n_levels']}"; continue
        levels[s] = lv
    train = [s for s in shapes if s in levels and s in train_l]
    evals = [s for s in shapes if s in levels and s in eval_l]
    counts = {f"{s}/{name}": v for s in train for _n, name, v in levels[s]}
    iters = allocate(counts, a.total, a.targets_per_iter, power=a.power, num_sources=a.num_sources)
    eff = effective_targets_per_iter(counts, a.targets_per_iter, a.num_sources)
    examples = {t: iters[t] * eff[t] for t in counts}
    by_level = {}
    for t, n in examples.items():
        k = int(LEVEL_RE.match(t.split("/")[1]).group(1)); by_level[k] = by_level.get(k, 0) + n
    tot = sum(examples.values())
    print(f"{a.dataset}: {len(shapes)} shapes, {len(levels)} built clean ({len(train)} train, {len(evals)} eval-only), "
          f"{len(not_ok)} not ok: {not_ok}")
    print(f"allocation V^{a.power:g}: {tot:,} examples (target {a.total:,}); per level:")
    for k in sorted(by_level):
        print(f"  level {k:2d}: {by_level[k]:>10,} ({100 * by_level[k] / tot:6.2f}%)"
              f"  iters/shape ~ {by_level[k] // max(1, len(train)) // a.targets_per_iter}")
    if a.dry_run:
        return 0
    p.sources.mkdir(parents=True, exist_ok=True)
    (p.sources / "train_shapes.txt").write_text("\n".join(train) + "\n")
    (p.sources / "eval_shapes.txt").write_text("\n".join(evals) + "\n")
    (p.sources / "not_ok_shapes.json").write_text(json.dumps(not_ok, indent=1))
    p.selector.write_text(
        f"# {p.name} selector ({len(train)} train shapes x 16 log levels 217600->850, power={a.power:g}, "
        f"num_sources={a.num_sources}; plans/plan_smal_log_v2_fig5_2026-12-23.md)\n" + "\n".join(counts) + "\n")
    (p.sources / "proportional_iters.json").write_text(json.dumps({
        "total_target": a.total, "targets_per_iter": a.targets_per_iter, "power": a.power,
        "num_sources": a.num_sources, "n_train_shapes": len(train), "eval_only": evals,
        "realized_examples": tot, "n_zero_levels": sum(1 for v in iters.values() if v == 0),
        "examples_per_level": {str(k): v for k, v in sorted(by_level.items())},
        "iters": iters, "examples": examples}, indent=1))
    print(f"wrote selector + allocation -> {p.sources.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
