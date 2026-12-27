#!/usr/bin/env python3
"""Fast-marching baseline on every resolution of the figure "below the trained range"
(supervisor report, Section 6.3, fig_upd_below) - added 2026-12-22.

For each held-out sphere and level on which the main V^4 model (E0) was evaluated, the repo
fast marching is taken from the SAME source vertex as that evaluation: from the cache
`geodesic_baselines/fmm.npz` of the level when it holds that source, otherwise it is solved
here (the in-between ladder and the meshes with V = 435,200 and 1,740,800 have no cache).
The error is the mean absolute difference to the analytic distance stored by the evaluation,
over all vertices but the source - the quantity the report gives for the models.
Nothing is written under TrainData. CPU only (about 2 s per 200,000 vertices).

    python scripts/sphere_mesh/iso_log/haber/fmm_below_range.py
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path.home() / ".claude/skills/geodesic-viz-report-mesh/scripts"))
import mesh_report_lib as lib          # noqa: E402  (preloads libstdc++ for the repo backends)
import numpy as np                     # noqa: E402
import trimesh                         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--eval_tree", default="geodesic_propagation/eval_propagation_debug/sphere/"
                "mesh_multilevel_iso_log/sphere_iso_log_mm_80_k4_geo_ring4/Sphere")
ap.add_argument("--roots", default="mesh_multilevel_iso_log,mesh_multilevel_iso_log_mid,"
                "mesh_multilevel_iso,mesh_multilevel_iso_fine")
ap.add_argument("--h_max_doubling", type=float, default=0.04,
                help="of the doubling ladder (mesh_multilevel_iso) keep only the levels finer than this")
ap.add_argument("--out", default="scripts/sphere_mesh/iso_log/haber/fmm_below_range.json")
a = ap.parse_args()
os.chdir(ROOT)

rows = []
for root in a.roots.split(","):
    levels = sorted({Path(p).name for p in glob.glob(f"{a.eval_tree}/{root}/sphere*/level_*")
                     if Path(p).name.count("_") == 2})          # plain runs only (no suffix)
    for lv in levels:
        H, MAE, solved = [], [], 0
        for ev in sorted(glob.glob(f"{a.eval_tree}/{root}/sphere*/{lv}/propagation_debug.npz")):
            sphere = Path(ev).parts[-3]
            mdir = Path("TrainData/Sphere") / root / sphere / lv
            z = np.load(ev)
            src, gt = int(z["source_indices"][0]), z["gt_dists"].astype(np.float64)
            hfile = mdir / "avg_edge_length.txt"
            mesh = None
            if hfile.exists():
                h = float(hfile.read_text().split("avg_edge_length:")[1].split()[0])
            else:
                mesh = trimesh.load(mdir / "mesh.ply", process=False)
                h = float(mesh.edges_unique_length.mean())
            if root == "mesh_multilevel_iso" and h >= a.h_max_doubling:
                break
            d = None
            cache = mdir / "geodesic_baselines" / "fmm.npz"
            if cache.exists():
                c = np.load(cache)
                hit = np.flatnonzero(c["source_local_idx"] == src)
                if hit.size:
                    d = c["dists"][hit[0]].astype(np.float64)
            if d is None:
                if mesh is None:
                    mesh = trimesh.load(mdir / "mesh.ply", process=False)
                d = lib.solve_method("fmm", mesh.vertices, mesh.faces, [src])[0]
                solved += 1
            keep = np.ones(len(gt), bool)
            keep[src] = False
            keep &= np.isfinite(d)
            H.append(h)
            MAE.append(float(np.abs(d[keep] - gt[keep]).mean()))
        if not H:
            continue
        rows.append(dict(root=root, level=lv, V=int(lv.split("_v")[1]), n=len(H), solved_here=solved,
                         h=float(np.mean(H)), mae=float(np.mean(MAE)), mae_std=float(np.std(MAE))))
        print(f"{root:28s} {lv:18s} n={len(H):2d} (solved {solved:2d})  h={rows[-1]['h']:.5f}  "
              f"MAE={rows[-1]['mae']:.4e} +- {rows[-1]['mae_std']:.1e}", flush=True)
rows.sort(key=lambda r: r["h"])
Path(a.out).write_text(json.dumps(dict(eval_tree=a.eval_tree, rows=rows), indent=1))
print(f"wrote {a.out} ({len(rows)} levels)")
