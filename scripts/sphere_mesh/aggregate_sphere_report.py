"""Aggregate per-shape validate_sphere.json into one dataset PASS/FAIL table.

Usage:
  python scripts/sphere_mesh/aggregate_sphere_report.py \
      [--root TrainData/Sphere/mesh_multilevel] [--expected 80]
Writes <root>/_validation_summary.json ; exit 1 if any shape fails/missing.

Level-scoped runs (validate_sphere.py --levels ...) write their own per-shape
report name, so aggregate them with a matching --report_name/--out, e.g.
  --report_name validate_sphere_levels_13_14_15.json \
  --out _validation_summary_levels_13_14_15.json --shapes_range 0 80
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="TrainData/Sphere/mesh_multilevel")
    ap.add_argument("--expected", type=int, default=80)
    ap.add_argument("--report_name", default="validate_sphere.json",
                    help="per-shape report filename to aggregate (level-scoped "
                         "runs write validate_sphere_levels_<a_b_c>.json)")
    ap.add_argument("--out", default="_validation_summary.json",
                    help="summary filename written under --root")
    ap.add_argument("--shapes_range", nargs=2, type=int, default=None,
                    metavar=("START", "END"),
                    help="only aggregate sphere<i> for START <= i < END")
    args = ap.parse_args(argv)
    root = Path(args.root)

    rows, ring_max = [], {}
    for sd in sorted(root.glob("sphere*"),
                     key=lambda p: int(p.name.replace("sphere", ""))):
        if args.shapes_range is not None:
            idx = int(sd.name.replace("sphere", ""))
            if not (args.shapes_range[0] <= idx < args.shapes_range[1]):
                continue
        vj = sd / args.report_name
        if not vj.exists():
            rows.append({"shape": sd.name, "status": "MISSING_VALIDATION"})
            continue
        v = json.loads(vj.read_text())
        worst_tri = max(l["triangle_max_viol"] for l in v["levels"])
        worst_unit = max(l["unit_norm_max_dev"] for l in v["levels"])
        worst_ang = min(l["min_angle_deg"] for l in v["levels"])
        rows.append({
            "shape": sd.name,
            "status": "PASS" if v["pass"] else "FAIL",
            "n_levels": v["n_levels"],
            "worst_triangle_viol": worst_tri,
            "worst_unit_dev": worst_unit,
            "worst_min_angle_deg": worst_ang,
            "failed_levels": [l["level_dir"] for l in v["levels"] if not l["pass"]],
        })
        for l in v["levels"]:
            for r, st in (l.get("ring_sizes") or {}).items():
                cur = ring_max.setdefault(int(r), 0)
                ring_max[int(r)] = max(cur, st["max"])

    n_pass = sum(r["status"] == "PASS" for r in rows)
    summary = {
        "root": str(root), "n_shapes_found": len(rows),
        "n_expected": args.expected, "n_pass": n_pass,
        "all_pass": n_pass == args.expected == len(rows),
        "exact_ring_size_max": ring_max or None,
        "shapes": rows,
    }
    summary["report_name"] = args.report_name
    with open(root / args.out, "w") as f:
        json.dump(summary, f, indent=2)

    w = max(len(r["shape"]) for r in rows) if rows else 8
    for r in rows:
        extra = ("" if r["status"] != "PASS" else
                 f"  tri={r['worst_triangle_viol']:.1e} "
                 f"unit={r['worst_unit_dev']:.1e} "
                 f"minang={r['worst_min_angle_deg']:.2f}")
        print(f"{r['shape']:<{w}}  {r['status']}{extra}")
    if ring_max:
        print(f"\nEXACT max ring sizes over the dataset: {ring_max}")
        print("  -> use these as patch_max_neighbors before patch generation.")
    print(f"\n{n_pass}/{args.expected} PASS "
          f"({len(rows)} shapes found) -> {root / args.out}")
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
