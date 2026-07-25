"""Write the sphere-track selector .txt (fully-resolved level dirs).

Globs <root>/sphere*/level_*_v*/gt_geodesic.npz and emits one line per level
dir: ``sphere<i>/level_<N>_v<count>`` (fully resolved — never a bare
``level_<N>``, which could glob-collide, e.g. level_1 vs level_10).
With --require_pass, only levels of shapes whose validate_sphere.json passes.

Usage:
  python scripts/sphere_mesh/make_selectors.py \
      [--root TrainData/Sphere/mesh_multilevel] \
      [--out DataSets/configs/sphere/mesh_multilevel/gaussian_sources/spheres_all.txt] \
      [--require_pass] [--exclude sphere3,sphere7] [--levels 1-10]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_levels(spec: str) -> set:
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        elif part:
            out.add(int(part))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="TrainData/Sphere/mesh_multilevel")
    ap.add_argument("--out", default="DataSets/configs/sphere/mesh_multilevel/"
                                     "gaussian_sources/spheres_all.txt")
    ap.add_argument("--require_pass", action="store_true")
    ap.add_argument("--exclude", default="")
    ap.add_argument("--levels", default="1-10")
    args = ap.parse_args(argv)

    root = Path(args.root)
    excl = {s.strip() for s in args.exclude.split(",") if s.strip()}
    lv = parse_levels(args.levels)

    lines, skipped = [], []
    for sd in sorted(root.glob("sphere*"),
                     key=lambda p: int(p.name.replace("sphere", ""))):
        if sd.name in excl:
            skipped.append((sd.name, "excluded"))
            continue
        if args.require_pass:
            vj = sd / "validate_sphere.json"
            if not vj.exists() or not json.loads(vj.read_text())["pass"]:
                skipped.append((sd.name, "no PASS validation"))
                continue
        for ld in sorted(sd.glob("level_*_v*"),
                         key=lambda p: int(p.name.split("_")[1])):
            if int(ld.name.split("_")[1]) not in lv:
                continue
            if (ld / "gt_geodesic.npz").exists():
                lines.append(f"{sd.name}/{ld.name}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Sphere mesh-vertex track selector — fully-resolved level dirs\n"
              f"# root: {root}  levels: {sorted(lv)}  lines: {len(lines)}\n")
    out.write_text(header + "\n".join(lines) + "\n")
    print(f"wrote {len(lines)} lines -> {out}")
    for s, why in skipped:
        print(f"  skipped {s}: {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
