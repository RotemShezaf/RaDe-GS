#!/usr/bin/env python3
"""Fix 4 failed wolf0/u8 sources: graph Dijkstra from finite vertices through
inf territory, then write repair_partial files for Gaussian vertices only.

For each failed source sv:
 - Load dmesh from cache (raw MMP distances)
 - Seed Dijkstra with all finite-valued vertices; propagate through inf vertices
   using actual mesh edge lengths
 - Any Gaussian vertex (in gvi) that was inf but now has a finite Dijkstra
   distance gets written to repair_{sv}.npz
 - Backs up existing (empty) repair files before overwriting
"""
import sys, heapq, shutil, time
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import scipy.sparse as sp
from pathlib import Path

BASE = Path("/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/wolf0/"
            "high_res_subdivide_butterfly_4/light_0/sweep_u8")
MESH_NPZ   = BASE / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"
CACHE_DIR  = BASE / "geodesic_distance_mmp_debug/mesh_batch_cache"
REPAIR_DIR = BASE / "geodesic_distance_mmp_debug/repair_partial"

PROBLEM_SVS = [645638, 771554, 789486, 1401324]

# ── Load mesh ────────────────────────────────────────────────────────────────
print("Loading mesh...", flush=True)
t0 = time.time()
m = np.load(str(MESH_NPZ), allow_pickle=True)
vertices = np.ascontiguousarray(m["vertices"], dtype=np.float64)
faces    = np.ascontiguousarray(m["faces"],    dtype=np.int32)
gvi      = m["gaussian_vertex_indices"].astype(np.int64)  # (G,) Gaussian→vertex
in_main  = m["main_component_vertex_mask"].astype(bool)

n_v = len(vertices)
gauss_set = set(gvi.tolist())   # fast O(1) lookup
print(f"  V={n_v}  G={len(gvi)}  main={in_main.sum()}  ({time.time()-t0:.1f}s)", flush=True)

# ── Build weighted adjacency (edge lengths) ──────────────────────────────────
print("Building weighted adjacency...", flush=True)
t1 = time.time()
i0 = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
i1 = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
ew = np.linalg.norm(vertices[i0] - vertices[i1], axis=1)
# symmetric
i0a = np.concatenate([i0, i1]); i1a = np.concatenate([i1, i0]); ewa = np.concatenate([ew, ew])
A = sp.coo_matrix((ewa, (i0a, i1a)), shape=(n_v, n_v)).tocsr()
# Build minimal CSR arrays for fast Dijkstra
adj_indptr  = A.indptr     # (n_v+1,)
adj_indices = A.indices    # edges
adj_data    = A.data       # edge lengths
print(f"  edges={len(adj_indices)//2}  ({time.time()-t1:.1f}s)", flush=True)


def graph_dijkstra_from_finite(dmesh_full: np.ndarray, inf_mask: np.ndarray):
    """Modified Dijkstra: finite vertices are seeds with their MMP distances.
    Propagates only into inf territory (inf_mask vertices).
    Returns d_out: np.ndarray shape (n_v,) with repaired distances for inf_mask vertices;
                   inf for any inf vertex that remains unreachable.
    Only vertices in inf_mask are updated (finite vertices keep dmesh_full[v]).
    """
    d_out = dmesh_full.copy()   # start from MMP distances for finite verts

    # Priority queue: (dist, vertex_id)
    # Seed: all FINITE vertices that have at least one inf neighbor
    heap = []
    for v in np.where(~inf_mask)[0]:
        # Check if any neighbour is inf
        s, e = int(adj_indptr[v]), int(adj_indptr[v+1])
        for ni in range(s, e):
            w = adj_indices[ni]
            if inf_mask[w]:
                heapq.heappush(heap, (d_out[v], int(v)))
                break   # only need to push once per finite-boundary vertex

    visited = np.zeros(n_v, dtype=bool)
    visited[~inf_mask] = True   # finite vertices are already "settled"

    while heap:
        d_v, v = heapq.heappop(heap)
        if visited[v]:
            continue
        visited[v] = True
        d_out[v] = d_v
        # Relax neighbours that are in inf territory
        s, e = int(adj_indptr[v]), int(adj_indptr[v+1])
        for ni in range(s, e):
            w = adj_indices[ni]
            if not visited[w]:
                nd = d_v + adj_data[ni]
                if nd < d_out[w]:
                    d_out[w] = nd
                    heapq.heappush(heap, (nd, int(w)))

    return d_out


# ── Process each failed source ───────────────────────────────────────────────
for sv in PROBLEM_SVS:
    print(f"\n=== sv={sv} ===", flush=True)
    t_sv = time.time()

    cache_f  = CACHE_DIR  / f"mesh_batch_{sv}_{sv}.npz"
    repair_f = REPAIR_DIR / f"repair_{sv}.npz"

    # Load raw MMP distances
    c = np.load(str(cache_f))
    dmesh = c["distances"][0].astype(np.float64)

    inf_mask = np.isinf(dmesh)
    target_inf = inf_mask & in_main
    n_inf = int(target_inf.sum())
    print(f"  n_inf_in_main={n_inf}", flush=True)

    # Run graph Dijkstra
    print("  Running graph Dijkstra...", flush=True)
    t_dijk = time.time()
    d_repaired = graph_dijkstra_from_finite(dmesh, inf_mask)
    elapsed_dijk = time.time() - t_dijk
    print(f"  Dijkstra done in {elapsed_dijk:.1f}s", flush=True)

    # Collect results for Gaussian vertices that were inf
    repaired_vi = []
    repaired_vd = []
    still_inf   = []
    for v in gvi:
        v = int(v)
        if inf_mask[v]:   # was inf in original dmesh
            d = d_repaired[v]
            if np.isfinite(d):
                repaired_vi.append(v)
                repaired_vd.append(d)
            else:
                still_inf.append(v)

    repaired_vi = np.array(repaired_vi, dtype=np.int64)
    repaired_vd = np.array(repaired_vd, dtype=np.float64)

    print(f"  Gaussian vertices: repaired={len(repaired_vi)}, still_inf={len(still_inf)}", flush=True)
    if len(repaired_vi) > 0:
        print(f"  repaired dist: min={repaired_vd.min():.4f} max={repaired_vd.max():.4f} "
              f"mean={repaired_vd.mean():.4f}", flush=True)

    # Backup existing (empty) repair file
    if repair_f.exists():
        bak = repair_f.with_suffix(".npz.empty_bak")
        shutil.copy2(repair_f, bak)
        print(f"  Backed up empty repair → {bak.name}", flush=True)

    # Write new repair file
    np.savez_compressed(
        repair_f,
        repaired_vert_indices=repaired_vi,
        repaired_distances=repaired_vd,
        method="graph_dijkstra_from_finite",
        n_inf_before=np.array(n_inf, dtype=np.int64),
        n_gauss_repaired=np.array(len(repaired_vi), dtype=np.int64),
        n_gauss_still_inf=np.array(len(still_inf), dtype=np.int64),
    )
    print(f"  Wrote {repair_f.name}  ({time.time()-t_sv:.1f}s total)", flush=True)

print("\n=== All done ===", flush=True)
