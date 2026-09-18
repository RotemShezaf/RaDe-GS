"""Proportional patch allocation for the sphere_iso tracks (Q29-Q33 + power k).

Scans the iso dataset's ACTUAL per-(shape, level) vertex counts (from the
level dirnames, Q32) and splits a fixed TOTAL example budget per ring in
EXACT proportion to V^k (no floor, Q31; k=1 reproduces the original
sphere_iso_mm_80 allocation bit-for-bit):

    alloc(shape, level) = TOTAL * V_sl^k / sum(V^k)
    num_iterations(shape, level) = round(alloc / num_train_points)   # Q33

The exponent k comes from --power, or from the dataset config key
`proportional_power` via --config (both given and conflicting -> error).
With k=4 and doubling levels the weight ratio between adjacent levels is 16,
so coarse levels legitimately round to 0 iterations (D1,
plan_sphere_iso_f64_k4_2026-07-31) - they stay in the selector with 0
allocation and the launcher skips them.

--shapes_range/--levels_range fence the scan (D5: the mesh root now holds
sphere80..99 = EVAL-ONLY shapes and levels 13..16; a naive rescan would
sweep them into training).

Outputs (into the config gaussian_sources dir):
    proportional_iters.json   {"power": k, "iters": {"sphere0/level_1_v435200": N, ...}}
    spheres_all.txt           selector (one shape/leveltag per line)

Usage:
    python scripts/sphere_mesh/iso/compute_proportional_iters.py \
        [--mesh_root TrainData/Sphere/mesh_multilevel_iso] \
        [--total 8000000] [--targets_per_iter 20] [--power 4] \
        [--config DataSets/configs/sphere/.../_base_geo.yaml] \
        [--shapes_range 0-79] [--levels_range 1-16] \
        [--out_dir DataSets/configs/sphere/mesh_multilevel_iso/gaussian_sources]
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LEVEL_RE = re.compile(r"^level_(\d+)_v(\d+)$")
SHAPE_RE = re.compile(r"^sphere(\d+)$")


def _parse_range(s):
    """'A-B' -> (A, B) inclusive, or None."""
    if s is None:
        return None
    a, b = s.split("-")
    return int(a), int(b)


def scan_levels(mesh_root: Path, shapes_range=None, levels_range=None) -> dict:
    """{shape/leveltag: vertex_count} from dirnames, sorted (shape, level).

    shapes_range/levels_range are inclusive (index) fences; None = no fence.
    """
    out = {}
    for shape_dir in sorted(mesh_root.iterdir()):
        if not (shape_dir.is_dir() and shape_dir.name.startswith("sphere")):
            continue
        if shapes_range is not None:
            m = SHAPE_RE.match(shape_dir.name)
            if not m or not (shapes_range[0] <= int(m.group(1)) <= shapes_range[1]):
                continue
        for lv in sorted(shape_dir.iterdir()):
            m = LEVEL_RE.match(lv.name)
            if not m or not (lv / "gt_geodesic.npz").exists():
                continue
            if levels_range is not None and not (
                    levels_range[0] <= int(m.group(1)) <= levels_range[1]):
                continue
            out[f"{shape_dir.name}/{lv.name}"] = int(m.group(2))
    return out


def effective_targets_per_iter(counts: dict, targets_per_iter: int,
                               num_sources=None) -> dict:
    """Per-tag examples-per-iteration map.

    The generator emits one example per train point, and only
    V - num_sources points are available per iteration (the sampled sources
    are excluded) - so a 14-vertex level with num_sources=1 yields 13
    examples/iter, not targets_per_iter. num_sources=None keeps the flat
    legacy value for every tag (bit-identical to the shipped allocations).
    """
    if num_sources is None:
        return {tag: int(targets_per_iter) for tag in counts}
    return {tag: max(1, min(int(targets_per_iter), int(v) - int(num_sources)))
            for tag, v in counts.items()}


def allocate(counts: dict, total: int, targets_per_iter: int,
             power: float = 1.0, num_sources=None) -> dict:
    """Exact V^power split of `total` examples, rounded to iteration counts.

    power=1.0 reproduces the original allocation exactly (v**1.0 == v in
    float64 for these integer counts). Weights are computed in float64 -
    435200^4 ~ 3.6e22 is far inside float64 range. num_sources (opt-in)
    divides each tag's allocation by its EFFECTIVE examples-per-iteration
    (see effective_targets_per_iter) so tiny levels get proportionally more
    iterations; None = legacy flat targets_per_iter.
    """
    weights = {tag: float(v) ** float(power) for tag, v in counts.items()}
    sum_w = sum(weights.values())
    eff = effective_targets_per_iter(counts, targets_per_iter, num_sources)
    return {tag: max(0, round(total * w / sum_w / eff[tag]))
            for tag, w in weights.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh_root",
                    default="TrainData/Sphere/mesh_multilevel_iso")
    ap.add_argument("--total", type=int, default=8_000_000,
                    help="target examples per ring across the whole dataset")
    ap.add_argument("--targets_per_iter", type=int, default=20,
                    help="num_train_points per iteration (Q33/Q34)")
    ap.add_argument("--power", type=float, default=None,
                    help="allocation exponent k (examples proportional to V^k); "
                         "default: config 'proportional_power' if --config is "
                         "given, else 1.0")
    ap.add_argument("--config", default=None,
                    help="dataset config YAML; reads 'proportional_power' "
                         "(errors if it conflicts with an explicit --power)")
    ap.add_argument("--num_sources", type=int, default=None,
                    help="the dataset's num_sources; enables the per-level "
                         "EFFECTIVE examples-per-iteration correction "
                         "min(targets_per_iter, V - num_sources) so tiny "
                         "levels (V-num_sources < targets_per_iter) still hit "
                         "their allocation. Default: config 'num_sources' if "
                         "--config is given, else None = legacy flat behavior")
    ap.add_argument("--shapes_range", default=None,
                    help="inclusive sphere-index fence, e.g. 0-79 "
                         "(sphere80..99 are EVAL-ONLY)")
    ap.add_argument("--levels_range", default=None,
                    help="inclusive level-index fence, e.g. 1-16")
    ap.add_argument("--out_dir",
                    default="DataSets/configs/sphere/mesh_multilevel_iso/"
                            "gaussian_sources")
    ap.add_argument("--expect_shapes", type=int, default=80)
    ap.add_argument("--expect_levels", type=int, default=12)
    ap.add_argument("--selector_note", default=None,
                    help="override the selector header comment")
    args = ap.parse_args(argv)

    # ---- resolve power + num_sources: CLI > config (conflict -> error) ----
    cfg_power = None
    cfg_num_sources = None
    if args.config is not None:
        import yaml
        cfg = yaml.safe_load(Path(args.config).read_text()) or {}
        if cfg.get("proportional_power") is not None:
            cfg_power = float(cfg["proportional_power"])
        if cfg.get("num_sources") is not None:
            cfg_num_sources = int(cfg["num_sources"])
    if args.power is not None and cfg_power is not None \
            and float(args.power) != cfg_power:
        raise SystemExit(
            f"--power {args.power} conflicts with config proportional_power "
            f"{cfg_power} ({args.config}) - fix one of them")
    power = float(args.power if args.power is not None
                  else (cfg_power if cfg_power is not None else 1.0))
    if args.num_sources is not None and cfg_num_sources is not None \
            and args.num_sources != cfg_num_sources:
        raise SystemExit(
            f"--num_sources {args.num_sources} conflicts with config "
            f"num_sources {cfg_num_sources} ({args.config}) - fix one of them")
    num_sources = (args.num_sources if args.num_sources is not None
                   else cfg_num_sources)

    mesh_root = Path(args.mesh_root)
    shapes_range = _parse_range(args.shapes_range)
    levels_range = _parse_range(args.levels_range)
    counts = scan_levels(mesh_root, shapes_range, levels_range)
    shapes = {t.split("/")[0] for t in counts}
    n_expected = args.expect_shapes * args.expect_levels
    if len(counts) != n_expected:
        raise SystemExit(
            f"SUSPICIOUS DATA: found {len(counts)} levels over {len(shapes)} "
            f"shapes; expected {n_expected} "
            f"({args.expect_shapes}x{args.expect_levels}). "
            f"Refusing to allocate on a partial dataset "
            f"(--expect_shapes/--expect_levels to override).")

    iters = allocate(counts, args.total, args.targets_per_iter, power=power,
                     num_sources=num_sources)
    eff = effective_targets_per_iter(counts, args.targets_per_iter,
                                     num_sources)
    examples = {tag: n * eff[tag] for tag, n in iters.items()}
    realized = sum(examples.values())
    zero = [t for t, n in iters.items() if n == 0]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"total_target": args.total,
               "targets_per_iter": args.targets_per_iter,
               "power": power,
               "shapes_range": args.shapes_range,
               "levels_range": args.levels_range,
               "sum_vertices": sum(counts.values()),
               "realized_examples": realized,
               "n_zero_levels": len(zero),
               "iters": iters}
    if num_sources is not None:
        # per-tag EXPECTED example counts (iters x effective examples/iter);
        # check_proportionality.py prefers this map when present.
        payload["num_sources"] = num_sources
        payload["examples"] = examples
    with open(out_dir / "proportional_iters.json", "w") as f:
        json.dump(payload, f, indent=1)
    note = args.selector_note or (
        f"sphere_iso selector (proportional patches, power={power:g}; Q29-Q33)")
    with open(out_dir / "spheres_all.txt", "w") as f:
        f.write(f"# {note}\n")
        for tag in counts:
            f.write(tag + "\n")

    print(f"[prop] {len(counts)} levels, sum V = {sum(counts.values()):,}, "
          f"power = {power:g}")
    print(f"[prop] realized examples/ring = {realized:,} "
          f"(target {args.total:,}, drift "
          f"{100 * (realized - args.total) / args.total:+.2f}%)")
    if zero:
        print(f"[prop] NOTE: {len(zero)} levels allocated 0 iterations "
              f"(expected for power>1): {zero[:5]}{'...' if len(zero) > 5 else ''}")
    print(f"[prop] wrote {out_dir}/proportional_iters.json + spheres_all.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
