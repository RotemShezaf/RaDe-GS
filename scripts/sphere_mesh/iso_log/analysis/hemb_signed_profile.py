#!/usr/bin/env python3
"""Line c + a*d fitted to prediction minus truth of every h-embedding model: with the true h,
with h frozen at h_min on the finer spheres (_hfix), and with h frozen at sqrt(2) h_min on the
h_min spheres (_hfix_sqrt2, the "radius test").

Diagnostic of the h-embedding models (supervisor report, Section 6.3, point 5; 2026-12-22).
Reads propagation_debug.npz of the evaluation tree; CPU only.

    python scripts/sphere_mesh/iso_log/analysis/hemb_signed_profile.py [--out <json>]
"""
import argparse, glob, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
R = str(ROOT / "geodesic_propagation/eval_propagation_debug/sphere") + "/"
M = {
 "E0_k4":       "mesh_multilevel_iso_log/sphere_iso_log_mm_80_k4_geo_ring4",
 "E1_k4":       "mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_k4_hfmm_hemb_ring4",
 "E1L_k4":      "mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_k4_hfmm_hlin_ring4",
 "E1ft_k4":     "mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_k4_hfmm_hemb_ft_ring4",
 "E0_uniform":  "mesh_multilevel_iso_log/sphere_iso_log_mm_80_uniform_geo_ring4",
 "E1_uniform":  "mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_uniform_hfmm_hemb_ring4",
 "E1ft_uniform":"mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_uniform_hfmm_hemb_ft_ring4",
 "E2a":         "mesh_multilevel_iso_log_plan/sphere_iso_log_mm_80_k4f1_hfmm_base_ring4",
 "E2b":         "mesh_multilevel_iso_log_plan/sphere_iso_log_mm_80_k4f1_hfmm_hemb_ring4",
}
L = [("hmin", "mesh_multilevel_iso_log/sphere*/level_1_v6800"),
     ("half", "mesh_multilevel_iso/sphere*/level_5_v27200"),
     ("quarter", "mesh_multilevel_iso/sphere*/level_3_v108800"),
     ("eighth", "mesh_multilevel_iso/sphere*/level_1_v435200")]
ap = argparse.ArgumentParser()
ap.add_argument("--out", default=str(ROOT / "report_presentation/experiments_report_2026-11-24/analysis/hemb_signed_profile.json"))
a_ = ap.parse_args()
rows = []
print(f"{'model':13s} {'level':8s} {'variant':12s}  n   MAE        slope a (0.5<d<2.9)     offset c    MAE after the line")
for name, sub in M.items():
    for lv, pat in L:
        for sfx in ("", "_hfix", "_hfix_sqrt2"):
            files = sorted(glob.glob(R + sub + "/Sphere/" + pat + sfx + "/propagation_debug.npz"))
            if not files:
                continue
            mae, aa, cc, rr = [], [], [], []
            for f in files:
                z = np.load(f)
                keep = z["visited_mask"].copy(); keep[z["source_indices"]] = False
                g = z["gt_dists"][keep].astype(np.float64); e = z["distances"][keep].astype(np.float64) - g
                k = (g >= 0.5) & (g <= 2.9)
                a, c = np.polyfit(g[k], e[k], 1)
                mae.append(np.abs(e).mean()); aa.append(a); cc.append(c); rr.append(np.abs(e - (c + a * g)).mean())
            rows.append(dict(model=name, level=lv, variant=sfx or "true_h", n=len(files), mae=float(np.mean(mae)),
                             a=float(np.mean(aa)), a_std=float(np.std(aa)), c=float(np.mean(cc)), resid=float(np.mean(rr))))
            r = rows[-1]
            print(f"{name:13s} {lv:8s} {r['variant']:12s} {r['n']:2d}  {r['mae']:.3e}  {r['a']:+.3e} +- {r['a_std']:.1e}   {r['c']:+.2e}   {r['resid']:.2e}", flush=True)
Path(a_.out).write_text(json.dumps(rows, indent=1))
print("wrote", a_.out)
