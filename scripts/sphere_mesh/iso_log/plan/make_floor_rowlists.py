#!/usr/bin/env python3
"""Row lists for the "V^4 with a 1 % floor" training set (E2 a / b) — no generation.

plan_experiment_run_E1_E3_2026-12-17, decision 14 / P4. The set has EXACTLY 8,000,000
rows, mixed from two existing datasets through fixed, seeded row lists:

  * levels 4-16 (the levels that V^4 leaves below 1 %): 80,000 rows each = 1,000 per
    training sphere and level, drawn from ``sphere_iso_log_mm_80_uniform_hfmm``;
  * levels 1-3: 6,960,000 rows from ``sphere_iso_log_mm_80_k4_hfmm`` in that dataset's
    own proportions (it holds 6,462,400 / 1,241,600 / 238,400), spread evenly over the
    80 spheres: 70,788 / 13,600 / 2,612 rows per sphere.

A row list is a strictly increasing int64 array of row indices into a dataset's
``all/gaussian_examples_ring4_n*.npy``; the loader key ``row_subset`` applies it
(DataSets/gaussian_dataset.py). The row ranges of each (sphere, level) part come from
``_parts_manifest.json`` (parts were concatenated in that order) and are VERIFIED against
the data first: the mesh size stored in the first and last row of every part must be a
vertex value of exactly that sphere and level.

    python scripts/sphere_mesh/iso_log/plan/make_floor_rowlists.py            # verify + write
    python scripts/sphere_mesh/iso_log/plan/make_floor_rowlists.py --check    # re-check the files

Outputs (TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_k4f1_hfmm/):
    rows_k4_hfmm.npy, rows_uniform_hfmm.npy, floor_mix_summary.json
and the dataset config
    DataSets/configs/sphere/mesh_multilevel_iso_log_k4f1_hfmm/combined_sphere_iso_log_mm_80_k4f1_hfmm.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
PATCHES = ROOT / "TrainData/datasets/gaussian_patches"
MESH_ROOT = ROOT / "TrainData/Sphere/mesh_multilevel_iso_log"
SRC = {"k4": PATCHES / "sphere_iso_log_mm_80_k4_hfmm",
       "uniform": PATCHES / "sphere_iso_log_mm_80_uniform_hfmm"}
OUT_NAME = "sphere_iso_log_mm_80_k4f1_hfmm"
OUT_DIR = PATCHES / OUT_NAME
CFG_DIR = ROOT / "DataSets/configs/sphere" / "mesh_multilevel_iso_log_k4f1_hfmm"
TOTAL = 8_000_000
FLOOR_PER_SPHERE = 1_000          # 80 spheres x 1,000 = 80,000 rows = 1 % per level
N_SPHERES, N_LEVELS = 80, 16
SAVED_CAP, ENTRY = 72, 8          # ring-4 row: 72 x (xyz3, geo_center, fmm, h_local, h_rel, geo)
H_LOCAL_PT = SAVED_CAP * ENTRY + 5   # point features: xyz3, geo_center, fmm, h_local, h_rel


def level_num(level: str) -> int:
    return int(level.split("_")[1])


def load_parts(variant: str):
    """[(shape, level, start, rows)] in file order + the data file path."""
    man = json.loads((SRC[variant] / "_parts_manifest.json").read_text())
    parts, start = [], 0
    for p in man["parts"]:
        parts.append((p["shape"], p["level"], start, int(p["rows"])))
        start += int(p["rows"])
    files = sorted((SRC[variant] / "all").glob("gaussian_examples_ring4_n*.npy"))
    if len(files) != 1:
        raise SystemExit(f"{variant}: expected one ring-4 file, found {files}")
    return parts, files[0], start


def vertex_h(shape: str, level: str) -> np.ndarray:
    """Per-vertex mean incident-edge length (the stored h_local) of one mesh."""
    import trimesh
    sys.path.insert(0, str(ROOT))
    from GenerateData.utils.data_generation_utils import mean_edge_length_per_vertex
    m = trimesh.load(MESH_ROOT / shape / level / "mesh.ply", process=False)
    return np.sort(np.asarray(mean_edge_length_per_vertex(
        np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces))))


def verify_ranges(variant: str, levels: set, tol: float = 1e-12) -> dict:
    """First and last row of every used part must carry a mesh size of ITS mesh,
    and must NOT match the neighbouring part's mesh (a shifted range would)."""
    parts, f, total = load_parts(variant)
    mm = np.load(f, mmap_mode="r")
    if mm.shape[0] != total:
        raise SystemExit(f"{variant}: manifest rows {total} != file rows {mm.shape[0]}")
    checked, worst = 0, 0.0
    for k, (shape, level, start, rows) in enumerate(parts):
        if rows == 0 or level_num(level) not in levels:
            continue
        hv = vertex_h(shape, level)
        for r in (start, start + rows - 1):
            h = float(mm[r, H_LOCAL_PT])
            j = np.searchsorted(hv, h)
            d = min(abs(hv[min(j, len(hv) - 1)] - h), abs(hv[max(j - 1, 0)] - h))
            worst = max(worst, d)
            if d > tol:
                raise SystemExit(f"SUSPICIOUS: {variant} {shape}/{level} row {r}: stored "
                                 f"h_local {h!r} is not a vertex value of that mesh "
                                 f"(nearest differs by {d:.3e}) — manifest ranges are wrong")
        checked += 1
    return {"parts_checked": checked, "rows_checked": 2 * checked,
            "worst_abs_difference": worst, "file": str(f.relative_to(ROOT)), "file_rows": total}


def allocate_k4(parts) -> dict:
    """Rows per (sphere, level) for levels 1-3: the dataset's own proportions,
    87,000 rows per sphere, largest-remainder rounding."""
    per_sphere = (TOTAL - (N_LEVELS - 3) * N_SPHERES * FLOOR_PER_SPHERE) // N_SPHERES   # 87,000
    held = {}
    for shape, level, _, rows in parts:
        if level_num(level) <= 3:
            held[(shape, level)] = rows
    alloc = {}
    for s in sorted({k[0] for k in held}):
        lv = sorted((k[1] for k in held if k[0] == s), key=level_num)
        h = np.array([held[(s, l)] for l in lv], dtype=np.float64)
        exact = per_sphere * h / h.sum()
        n = np.floor(exact).astype(int)
        for i in np.argsort(-(exact - n))[: per_sphere - n.sum()]:
            n[i] += 1
        for l, k in zip(lv, n):
            if k > held[(s, l)]:
                raise SystemExit(f"{s}/{l}: need {k} rows, the dataset holds {held[(s, l)]}")
            alloc[(s, l)] = int(k)
    return alloc


def draw(parts, alloc: dict, seed: int, tag: int) -> np.ndarray:
    out = []
    for shape, level, start, rows in parts:
        k = alloc.get((shape, level))
        if not k:
            continue
        rng = np.random.default_rng([seed, tag, int(shape[6:]), level_num(level)])
        out.append(start + np.sort(rng.choice(rows, size=k, replace=False)))
    idx = np.concatenate(out).astype(np.int64)
    if not (np.diff(idx) > 0).all():
        raise SystemExit("row list is not strictly increasing")
    return idx


def per_level(parts, idx: np.ndarray) -> dict:
    starts = np.array([p[2] for p in parts] + [parts[-1][2] + parts[-1][3]])
    which = np.searchsorted(starts, idx, side="right") - 1
    cnt = {}
    for w, c in zip(*np.unique(which, return_counts=True)):
        lvl = parts[w][1]
        cnt[lvl] = cnt.get(lvl, 0) + int(c)
    return cnt


def write_config() -> Path:
    base = yaml.safe_load((ROOT / "DataSets/configs/sphere/mesh_multilevel_iso_log_k4_hfmm"
                           / "combined_sphere_iso_log_mm_80_k4_hfmm.yaml").read_text())
    rel = OUT_DIR.relative_to(ROOT)
    base["data_sources"] = [
        {"name": "sphere_iso_log_mm_all_k4_hfmm_levels1to3",
         "gaussian_output": "DataSets/configs/sphere/mesh_multilevel_iso_log_k4_hfmm/gaussian_sources/spheres_all.txt",
         "geodesic_data": None, "iteration": None,
         "output_dir": "TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_k4_hfmm/all",
         "row_subset": str(rel / "rows_k4_hfmm.npy")},
        {"name": "sphere_iso_log_mm_all_uniform_hfmm_levels4to16",
         "gaussian_output": "DataSets/configs/sphere/mesh_multilevel_iso_log_uniform_hfmm/gaussian_sources/spheres_all.txt",
         "geodesic_data": None, "iteration": None,
         "output_dir": "TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_uniform_hfmm/all",
         "row_subset": str(rel / "rows_uniform_hfmm.npy")},
    ]
    base["dataset"]["name"] = (f"{OUT_NAME} (V^4 with a 1 % floor: levels 1-3 from k4_hfmm, "
                               "levels 4-16 at 80,000 rows each from uniform_hfmm; 8,000,000 rows, ring 4)")
    base["output_dir"] = str(rel)
    base["proportional_power"] = 4
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    out = CFG_DIR / f"combined_{OUT_NAME}.yaml"
    head = (f"# TRAINING config: {OUT_NAME} — V^4 allocation with a 1 % floor per level\n"
            "# (plan_experiment_run_E1_E3_2026-12-17, E2 a / b). NOTHING is generated from this\n"
            "# file: the rows are selected from two existing datasets by `row_subset` lists\n"
            "# (see floor_mix_summary.json beside them). GENERATED by\n"
            "# scripts/sphere_mesh/iso_log/plan/make_floor_rowlists.py -- DO NOT hand-edit.\n")
    out.write_text(head + yaml.safe_dump(base, sort_keys=True, default_flow_style=False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check", action="store_true", help="only re-check the written files")
    ap.add_argument("--skip_verify", action="store_true",
                    help="skip the data check of the manifest row ranges (not recommended)")
    a = ap.parse_args()

    parts_k4, _, _ = load_parts("k4")
    parts_un, _, _ = load_parts("uniform")
    alloc_k4 = allocate_k4(parts_k4)
    alloc_un = {(s, l): FLOOR_PER_SPHERE for s, l, _, r in parts_un
                if 4 <= level_num(l) <= N_LEVELS}
    for (s, l), k in alloc_un.items():
        rows = next(r for ss, ll, _, r in parts_un if (ss, ll) == (s, l))
        if rows < k:
            raise SystemExit(f"uniform {s}/{l}: {rows} rows < {k}")
    idx_k4 = draw(parts_k4, alloc_k4, a.seed, 0)
    idx_un = draw(parts_un, alloc_un, a.seed, 1)

    if a.check:
        ok = (np.array_equal(np.load(OUT_DIR / "rows_k4_hfmm.npy"), idx_k4)
              and np.array_equal(np.load(OUT_DIR / "rows_uniform_hfmm.npy"), idx_un))
        print("row lists reproduce from the seed:", "PASS" if ok else "FAIL")
        return 0 if ok else 1

    ver = {}
    if not a.skip_verify:
        ver["k4"] = verify_ranges("k4", {1, 2, 3})
        ver["uniform"] = verify_ranges("uniform", set(range(4, N_LEVELS + 1)))
        for k, v in ver.items():
            print(f"manifest ranges verified on the data ({k}): {v['parts_checked']} parts, "
                  f"worst |h_local - vertex value| = {v['worst_abs_difference']:.1e}")

    c4, cu = per_level(parts_k4, idx_k4), per_level(parts_un, idx_un)
    levels = sorted(set(c4) | set(cu), key=level_num)
    total = len(idx_k4) + len(idx_un)
    table = [{"level": l, "V": int(l.split("_v")[1]), "rows": c4.get(l, 0) + cu.get(l, 0),
              "share_pct": round(100.0 * (c4.get(l, 0) + cu.get(l, 0)) / total, 4),
              "source": "k4_hfmm" if l in c4 else "uniform_hfmm"} for l in levels]
    assert total == TOTAL, total
    assert len(levels) == N_LEVELS and not (set(c4) & set(cu))
    assert all(t["rows"] == N_SPHERES * FLOOR_PER_SPHERE for t in table if t["source"] == "uniform_hfmm")
    assert min(t["share_pct"] for t in table) >= 1.0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / "rows_k4_hfmm.npy", idx_k4)
    np.save(OUT_DIR / "rows_uniform_hfmm.npy", idx_un)
    cfg = write_config()
    summary = {"dataset": OUT_NAME, "total_rows": total, "seed": a.seed,
               "rule": "levels 4-16: 1,000 rows per sphere and level from uniform_hfmm; "
                       "levels 1-3: 87,000 rows per sphere from k4_hfmm in its own proportions",
               "rows_k4_hfmm": len(idx_k4), "rows_uniform_hfmm": len(idx_un),
               "per_sphere_levels_1_to_3": sorted({(l, k) for (s, l), k in alloc_k4.items()},
                                                  key=lambda t: level_num(t[0])),
               "per_level": table, "manifest_verification": ver,
               "config": str(cfg.relative_to(ROOT))}
    (OUT_DIR / "floor_mix_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{'level':16s} {'V':>6s} {'rows':>10s} {'share':>8s}  source")
    for t in table:
        print(f"{t['level']:16s} {t['V']:6d} {t['rows']:10,d} {t['share_pct']:7.3f}%  {t['source']}")
    print(f"total {total:,} rows -> {OUT_DIR.relative_to(ROOT)}/ ; config {cfg.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
