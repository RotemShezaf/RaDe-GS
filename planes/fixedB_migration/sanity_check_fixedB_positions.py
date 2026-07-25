#!/usr/bin/env python3
"""
Sanity check: verify that fixedB gaussian_vertex_indices represent the same
surface positions as Track A gaussian_vertex_indices.

For each MMP shape:
  V_A[gvi_A[k]] ≈ V_B[nearest fixedB vertex to V_A[gvi_A[k]]]

Uses KD-tree on fixedB vertices to find nearest fixedB vertex for each
Track A Gaussian position, then reports positional errors.
"""
import sys
import numpy as np
from pathlib import Path
from scipy.spatial import cKDTree

BASE = Path("/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture")
SUBDIV = "high_res_subdivide_butterfly_3/light_0"

SHAPES_FILE = Path("/home/rotem.shezaf/RaDe-GS/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt")

def load_shapes():
    shapes = []
    for line in SHAPES_FILE.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        shapes.append(Path(line))
    return shapes

def check_shape(sweep_path):
    geo = sweep_path / "geodesic_distance"
    mesh_a_path = geo / "embedded_mesh" / "geodesic_mesh_data.npz"
    mesh_b_path = geo / "embedded_mesh_fixedB" / "geodesic_mesh_data.npz"

    if not mesh_a_path.exists():
        return {"status": "MISSING_A"}
    if not mesh_b_path.exists():
        return {"status": "MISSING_B"}

    a = np.load(mesh_a_path)
    b = np.load(mesh_b_path)

    V_A = a["vertices"]          # (V_A, 3)
    gvi_A = a["gaussian_vertex_indices"]  # (N_gauss,)
    V_B = b["vertices"]          # (V_B, 3)
    gvi_B = b["gaussian_vertex_indices"]  # (N_gauss_B,)

    N_A = len(gvi_A)
    N_B = len(gvi_B)

    # Track A Gaussian embedded positions
    pos_A = V_A[gvi_A]  # (N_A, 3)

    # Build KD-tree on ALL fixedB vertices (not just Gaussian ones)
    tree_B = cKDTree(V_B)
    dists, nn_idx = tree_B.query(pos_A, k=1, workers=4)

    # Gaussian count difference
    n_diff = N_A - N_B
    max_dist = float(dists.max())
    mean_dist = float(dists.mean())
    p99_dist = float(np.percentile(dists, 99))
    bad_1e3 = int((dists > 1e-3).sum())
    bad_1e2 = int((dists > 1e-2).sum())

    # Also check: does nearest fixedB vertex happen to be a Gaussian vertex?
    gauss_set_B = set(gvi_B.tolist())
    nn_is_gauss = sum(1 for idx in nn_idx if idx in gauss_set_B)

    return {
        "status": "OK",
        "V_A": len(V_A), "V_B": len(V_B),
        "N_A": N_A, "N_B": N_B, "N_diff": n_diff,
        "max_dist": max_dist, "mean_dist": mean_dist, "p99_dist": p99_dist,
        "bad>1e-3": bad_1e3, "bad>1e-2": bad_1e2,
        "nn_is_gauss": nn_is_gauss,
    }

def main():
    shapes = load_shapes()
    print(f"Checking {len(shapes)} shapes...\n")
    print(f"{'Shape':<28} {'V_A':>9} {'V_B':>9} {'N_A':>8} {'N_B':>8} {'N_diff':>7} {'max_dist':>12} {'mean_dist':>11} {'bad>1e-3':>9} {'nn_gauss':>9} {'Status'}")
    print("-"*120)

    problems = []
    for sweep_path in shapes:
        shape_name = f"{sweep_path.parts[-4]}/{sweep_path.parts[-1]}"  # e.g. cat0/sweep_u16
        r = check_shape(sweep_path)
        if r["status"] == "MISSING_A":
            print(f"{shape_name:<28} MISSING Track A mesh")
            problems.append((shape_name, "MISSING_A"))
        elif r["status"] == "MISSING_B":
            print(f"{shape_name:<28} MISSING fixedB mesh")
            problems.append((shape_name, "MISSING_B"))
        else:
            flag = ""
            if r["max_dist"] > 1e-3:
                flag = " <-- DRIFT"
                problems.append((shape_name, f"max_dist={r['max_dist']:.4e}"))
            if abs(r["N_diff"]) > 50:
                flag += " <-- LARGE_NDIFF"
                if (shape_name, f"max_dist={r['max_dist']:.4e}") not in problems:
                    problems.append((shape_name, f"N_diff={r['N_diff']}"))
            print(f"{shape_name:<28} {r['V_A']:>9,} {r['V_B']:>9,} {r['N_A']:>8,} {r['N_B']:>8,} {r['N_diff']:>7} {r['max_dist']:>12.3e} {r['mean_dist']:>11.3e} {r['bad>1e-3']:>9} {r['nn_is_gauss']:>9,}{flag}")

    print()
    if problems:
        print("PROBLEMS FOUND:")
        for s, msg in problems:
            print(f"  {s}: {msg}")
    else:
        print("ALL SHAPES PASS: fixedB positions match Track A within 1e-3")

if __name__ == "__main__":
    main()
