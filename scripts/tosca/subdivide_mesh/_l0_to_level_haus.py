"""_l0_to_level_haus.py — per-level Hausdorff measured as the CGAL closest-point (min)
distance of every L0 vertex to the COARSE LEVEL surface (cascade_ladder_rf_v2 analysis).

For each level: build an L0Projector (CGAL AABB tree) on the LEVEL mesh, project every L0
vertex onto it (closest point = min distance to the coarse surface), and report the
distribution — max (= directed Hausdorff L0->level), mean, median, p95, p99 — in % bbox.
This is the "how far did decimation move the surface" measure, using ONLY CGAL projection
(no trimesh.proximity). Runs on the remeshed L0 for the remesh variant.
"""
import sys, glob, json
sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")
import numpy as np, trimesh
from GenerateData.tosca_mesh.project_levels_onto_L0 import L0Projector

ROOT = "TrainData/TOSCA/mesh_multilevel_v2_exp_rem"
SHAPES = ["cat0", "victoria0", "centaur0", "horse0", "shark0", "david3"]


def levels_finest_first(sdir):
    lv = [d for d in glob.glob(f"{sdir}/level_*_v*") if "level_0_" not in d]
    return sorted(lv, key=lambda d: -int(d.split("_v")[-1]))


out = {}
for sh in SHAPES:
    sdir = f"{ROOT}/{sh}"
    l0 = glob.glob(f"{sdir}/level_0_v*")[0]
    V0 = np.asarray(trimesh.load(f"{l0}/mesh.ply", process=False).vertices, np.float64)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    rows = []
    for ld in levels_finest_first(sdir):
        m = trimesh.load(f"{ld}/mesh.ply", process=False)
        Vl = np.asarray(m.vertices, np.float64); Fl = np.asarray(m.faces, np.int64)
        proj = L0Projector(Vl, Fl, verbose=False)     # CGAL tree on the COARSE level
        _, d, _ = proj.project(V0)                     # every L0 vertex -> closest pt on level
        d = d / diag * 100.0
        rows.append({"level": ld.split("/")[-1], "V": int(len(Vl)),
                     "max": float(d.max()), "mean": float(d.mean()),
                     "median": float(np.median(d)), "p95": float(np.percentile(d, 95)),
                     "p99": float(np.percentile(d, 99)),
                     "frac_gt_0.5pct": float((d > 0.5).mean() * 100)})
        print(f"{sh:10s} {rows[-1]['level']:>16} V={len(Vl):>8,} | "
              f"max={rows[-1]['max']:.3f} p99={rows[-1]['p99']:.3f} p95={rows[-1]['p95']:.3f} "
              f"median={rows[-1]['median']:.3f} mean={rows[-1]['mean']:.3f} "
              f">0.5%={rows[-1]['frac_gt_0.5pct']:.3f}%", flush=True)
    out[sh] = rows
json.dump(out, open(f"{ROOT}/_l0_to_level_haus.json", "w"), indent=1)
print(f"[wrote] {ROOT}/_l0_to_level_haus.json", flush=True)
