#!/usr/bin/env python3
"""Check if all bad inf Gaussian vertices are singletons for 4 failed wolf0/u8 sources."""
import sys, os
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import scipy.sparse as sp
from pathlib import Path

BASE = Path("/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/wolf0/"
            "high_res_subdivide_butterfly_4/light_0/sweep_u8")
MESH_NPZ = BASE / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"
CACHE_DIR = BASE / "geodesic_distance_mmp_debug/mesh_batch_cache"

PROBLEM_SVS = [645638, 771554, 789486, 1401324]

print("Loading mesh...", flush=True)
m = np.load(str(MESH_NPZ), allow_pickle=True)
vertices = np.ascontiguousarray(m["vertices"], dtype=np.float64)
faces = np.ascontiguousarray(m["faces"], dtype=np.int32)
gauss_vi = m["gaussian_vertex_indices"].astype(np.int64)
in_main = m["main_component_vertex_mask"].astype(bool)

n_v = len(vertices)
gauss_mask = np.zeros(n_v, dtype=bool)
gauss_mask[gauss_vi] = True

# Build adjacency (bool only)
e0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
e1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
A = sp.coo_matrix((np.ones(len(e0), dtype=np.int8), (e0, e1)), shape=(n_v, n_v)).tocsr()
A = (A + A.T).tocsr()

print(f"V={n_v}, G={gauss_mask.sum()}, main={in_main.sum()}", flush=True)
adj_ip = A.indptr
adj_ic = A.indices

for sv in PROBLEM_SVS:
    cache_f = str(CACHE_DIR / f"mesh_batch_{sv}_{sv}.npz")
    print(f"\nLoading cache {cache_f}...", flush=True)
    c = np.load(cache_f)
    dmesh = c["distances"][0].astype(np.float64)

    inf_mask = np.isinf(dmesh)
    target_inf = inf_mask & in_main
    inf_idx = np.where(target_inf)[0]
    n_inf = len(inf_idx)
    print(f"sv={sv}: n_inf_in_main={n_inf}", flush=True)

    singletons = []
    non_singletons = []
    for v in inf_idx:
        s, e = int(adj_ip[v]), int(adj_ip[v+1])
        nbrs = adj_ic[s:e]
        if np.any(target_inf[nbrs]):
            non_singletons.append(v)
        else:
            singletons.append(v)

    singletons = np.array(singletons, dtype=np.int64)
    non_singletons = np.array(non_singletons, dtype=np.int64)

    sing_gauss_mask = gauss_mask[singletons] if len(singletons) > 0 else np.array([], dtype=bool)
    sing_is_gauss = sing_gauss_mask.sum()
    nonsingleton_is_gauss = gauss_mask[non_singletons].sum() if len(non_singletons) > 0 else 0

    # For singleton Gaussians: check finite neighbor availability
    sing_gauss_verts = singletons[sing_gauss_mask]
    no_finite = 0
    for v in sing_gauss_verts:
        s, e = int(adj_ip[v]), int(adj_ip[v+1])
        nbrs = adj_ic[s:e]
        if not np.any(~inf_mask[nbrs]):
            no_finite += 1

    print(f"  singletons (no adj inf neighbor): {len(singletons)} ({100*len(singletons)/max(n_inf,1):.1f}%)")
    print(f"    -> Gaussian vertices: {sing_is_gauss}")
    print(f"    -> singleton Gaussians with NO finite neighbor: {no_finite}")
    print(f"  non-singletons (has adj inf neighbor): {len(non_singletons)} ({100*len(non_singletons)/max(n_inf,1):.1f}%)")
    print(f"    -> Gaussian vertices in non-singletons: {nonsingleton_is_gauss}")

print("\nDone.", flush=True)
