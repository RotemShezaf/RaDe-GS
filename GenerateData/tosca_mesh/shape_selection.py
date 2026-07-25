"""Balanced TOSCA shape selection for the mesh-vertex dataset.

Scans the processed TOSCA pool (high-res preferred, low-res fills the gap) and
selects a category-balanced subset of a target size. High-res shapes are always
included first within a category; the rest are filled with low-res-only shapes
(which the mesh pipeline subdivides further to reach ~2M level-0 vertices).

Deterministic and reusable (the ``create_new_dataset`` skill wraps this).

CLI::

    python -m GenerateData.tosca_mesh.shape_selection --total 90 \
        --out_dir DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Tuple


def _largest_frac(path) -> float:
    """Fraction of vertices in the largest connected component (mesh quality)."""
    import trimesh
    try:
        m = trimesh.load(str(path), process=False)
        comps = m.split(only_watertight=False)
        if not comps:
            return 1.0
        return max(len(c.vertices) for c in comps) / max(1, len(m.vertices))
    except Exception:
        return 0.0


def scan_pool(data_root="TrainData/TOSCA", rank_quality: bool = True
              ) -> Dict[str, Dict[str, List[str]]]:
    """Return ``{category: {"high": [...], "low": [...]}}`` from processed/.

    Within each bucket shapes are ordered BEST-QUALITY first (largest-component
    fraction descending) when ``rank_quality`` — so filling a category with
    low-res meshes prefers the cleanest ones for each animal.
    """
    raw: Dict[str, Dict[str, List]] = {}
    base = str(Path(data_root) / "processed")
    for d in sorted(glob.glob(base + "/*/")):  # trailing slash -> dirs only, d ends with "/"
        s = os.path.basename(d.rstrip("/"))
        c = re.sub(r"\d+$", "", s)
        hi = [x for x in glob.glob(d + "mesh_high_res_*.ply") if "subdivide" not in x]
        lo = glob.glob(d + "mesh_low_res_*.ply")
        if not (hi or lo):
            continue
        raw.setdefault(c, {"high": [], "low": []})
        if hi:
            raw[c]["high"].append((s, _largest_frac(hi[0]) if rank_quality else 1.0))
        elif lo:
            raw[c]["low"].append((s, _largest_frac(lo[0]) if rank_quality else 1.0))

    def _nat(name):
        m = re.search(r"(\d+)$", name)
        return (re.sub(r"\d+$", "", name), int(m.group(1)) if m else -1)

    pool: Dict[str, Dict[str, List[str]]] = {}
    for c in raw:
        pool[c] = {}
        for b in ("high", "low"):
            items = sorted(raw[c][b], key=lambda t: (-t[1], _nat(t[0])))  # best quality first
            pool[c][b] = [name for name, _ in items]
    return pool


def select_balanced(pool: Dict[str, Dict[str, List[str]]], total: int
                    ) -> Tuple[Dict[str, List[str]], Dict[str, int]]:
    """Category-balanced selection of ``total`` shapes (high-res first, capped).

    Water-fills an even quota across categories, capped by availability, then
    distributes the remainder to the categories with the most spare capacity.
    Returns ``(selected_by_cat, quota_by_cat)``.
    """
    cats = sorted(pool)
    avail = {c: pool[c]["high"] + pool[c]["low"] for c in cats}  # high first
    sizes = {c: len(avail[c]) for c in cats}
    quota = {c: 0 for c in cats}
    remaining = min(total, sum(sizes.values()))
    active = [c for c in cats if sizes[c] > quota[c]]
    while remaining > 0 and active:
        share = remaining // len(active)
        if share == 0:
            order = sorted(active, key=lambda c: sizes[c] - quota[c], reverse=True)
            for c in order[:remaining]:
                quota[c] += 1
            remaining = 0
            break
        for c in list(active):
            add = min(share, sizes[c] - quota[c])
            quota[c] += add
            remaining -= add
        active = [c for c in cats if sizes[c] > quota[c]]
    selected = {c: avail[c][:quota[c]] for c in cats if quota[c] > 0}
    return selected, quota


def write_outputs(selected: Dict[str, List[str]], out_dir, name: str,
                  levels: List[int]) -> Dict:
    """Write the shapes txt, per-category txts, and level-entries txt."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_shapes = [s for c in sorted(selected) for s in selected[c]]

    # All 90 shape names (for mesh-gen + geodesic, which run per shape).
    (out_dir / f"{name}_shapes.txt").write_text(
        "# %s: %d shapes, balanced across categories\n" % (name, len(all_shapes))
        + "\n".join(all_shapes) + "\n")

    # Per-category LEVEL-entry txts (one dataset data_source per category).
    for c, shapes in sorted(selected.items()):
        lines = [f"{s}/level_{n}" for s in shapes for n in levels]
        (out_dir / f"{name}_{c}.txt").write_text(
            "# %s category %s: %d shapes x %d levels\n" % (name, c, len(shapes), len(levels))
            + "\n".join(lines) + "\n")

    # All level entries (single combined selector).
    lvl_lines = [f"{s}/level_{n}" for s in all_shapes for n in levels]
    (out_dir / f"{name}.txt").write_text(
        "# %s dataset entries: <shape>/level_<N> (levels %s)\n" % (name, levels)
        + "\n".join(lvl_lines) + "\n")

    summary = {"name": name, "n_shapes": len(all_shapes),
               "per_category": {c: len(v) for c, v in sorted(selected.items())},
               "shapes_by_category": {c: v for c, v in sorted(selected.items())},
               "levels": levels}
    (out_dir / f"{name}_selection.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Balanced TOSCA mesh-shape selection.")
    ap.add_argument("--name", default="tosca_mesh90")
    ap.add_argument("--total", type=int, default=90)
    ap.add_argument("--data_root", default="TrainData/TOSCA")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args(argv)

    pool = scan_pool(args.data_root)
    selected, quota = select_balanced(pool, args.total)
    summary = write_outputs(selected, args.out_dir, args.name, args.levels)
    print("Selected %d shapes across %d categories:" %
          (summary["n_shapes"], len(summary["per_category"])))
    for c, n in summary["per_category"].items():
        hi = sum(1 for s in selected[c] if s in pool[c]["high"])
        print("  %-10s %2d  (%d high + %d low)" % (c, n, hi, n - hi))
    print("Wrote txts + selection JSON to", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
