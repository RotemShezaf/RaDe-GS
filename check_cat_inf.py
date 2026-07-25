#!/usr/bin/env python3
import sys, numpy as np
from pathlib import Path
sys.stdout.reconfigure(line_buffering=True)

BASE = Path("/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture")

shapes = [
    ("cat0", "high_res_subdivide_butterfly_3/light_0/sweep_u16"),
    ("cat0", "high_res_subdivide_butterfly_3/light_0/sweep_u17"),
    ("cat2", "high_res_subdivide_butterfly_3/light_0/sweep_u20"),
]

for shape, sweep in shapes:
    sweep_tag = sweep.split("/")[-1]
    repair_dir = BASE / shape / sweep / "geodesic_distance_mmp_debug/repair_partial"
    npz_path   = BASE / shape / sweep / "geodesic_distance/gt_geodesic.npz"

    print(f"\n=== {shape}/{sweep_tag} ===", flush=True)

    # --- gt_geodesic summary ---
    if npz_path.exists():
        d = np.load(str(npz_path))
        geo   = d["geodesic_distances"]
        src_g = d["source_gaussian_indices"]
        n_inf_per_src = np.isinf(geo).sum(axis=1)
        total_inf = int(n_inf_per_src.sum())
        print(f"  gt_geodesic shape={geo.shape}  total_inf={total_inf}", flush=True)
        prob = np.where(n_inf_per_src > 0)[0]
        if len(prob):
            for i in prob:
                print(f"    src_row={i} src_gauss={src_g[i]}  n_inf={n_inf_per_src[i]}", flush=True)
        else:
            print("  No problematic sources (0 inf Gaussians)", flush=True)
    else:
        print("  gt_geodesic.npz NOT FOUND", flush=True)

    # --- per-source repair files ---
    if repair_dir.exists():
        prob_repairs = []
        for f in sorted(repair_dir.glob("repair_*.npz")):
            r = np.load(str(f), allow_pickle=True)
            n_still = int(len(r.get("still_inf_vert_indices", [])))
            n_rep   = int(len(r.get("repaired_vert_indices", [])))
            if n_still > 0:
                sv = f.stem[len("repair_"):]
                prob_repairs.append((sv, n_rep, n_still))
        if prob_repairs:
            print(f"  repair_partial sources with still_inf:", flush=True)
            for sv, n_rep, n_still in prob_repairs:
                print(f"    sv={sv}: repaired={n_rep}  still_inf={n_still}", flush=True)
        else:
            print("  All repair_partial files: still_inf=0", flush=True)
    else:
        print("  repair_partial dir not found", flush=True)

print("\nDone.", flush=True)
