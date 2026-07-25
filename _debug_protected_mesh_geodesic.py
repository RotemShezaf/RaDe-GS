"""Standalone diagnostic: load the protected coarse victoria0 embedded mesh,
check for degeneracies, then try MMP on it directly."""
import numpy as np
import sys
import time
from pathlib import Path

PROT = Path("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/victoria0/high_res_subdivide_butterfly_3/light_0/sweep_u15/geodesic_distance/embedded_mesh/geodesic_mesh_data.npz")
OLD  = Path("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/victoria0/high_res_subdivide_butterfly_3/light_0/sweep_u15/geodesic_distance/embedded_mesh.bak_pre_protected/geodesic_mesh_data.npz")

def check(name, npz_path):
    d = np.load(npz_path)
    V = np.asarray(d['vertices'], dtype=np.float64)
    F = np.asarray(d['faces'],    dtype=np.int32)
    print(f"\n=== {name} ===")
    print(f"V={V.shape}  F={F.shape}   dtype V={V.dtype} F={F.dtype}")
    # Duplicate vertices
    uV = np.unique(V, axis=0)
    print(f"unique vertices: {uV.shape[0]} (duplicates: {V.shape[0]-uV.shape[0]})")
    # Faces with repeated indices
    F_dup_idx = (F[:,0]==F[:,1]) | (F[:,1]==F[:,2]) | (F[:,0]==F[:,2])
    print(f"faces w/ repeated vertex indices: {F_dup_idx.sum()}")
    # Out of range
    bad_idx = (F.min()<0) or (F.max()>=V.shape[0])
    print(f"face indices in range: {not bad_idx}  (min={F.min()} max={F.max()} V={V.shape[0]})")
    # Zero-area / collinear faces
    p0,p1,p2 = V[F[:,0]], V[F[:,1]], V[F[:,2]]
    n = np.cross(p1-p0, p2-p0)
    area = 0.5 * np.linalg.norm(n, axis=1)
    print(f"face area: min={area.min():.3e}  median={np.median(area):.3e}  max={area.max():.3e}")
    print(f"faces with area<1e-15: {(area<1e-15).sum()}   area==0: {(area==0).sum()}")
    print(f"faces with area<1e-10: {(area<1e-10).sum()}")
    # NaN/Inf in vertices
    print(f"NaN vertices: {np.isnan(V).any()}   Inf vertices: {np.isinf(V).any()}")
    return V, F

V, F = check("PROTECTED coarse 2.5M", PROT)
Vo, Fo = check("OLD 3.0M (pre-protected)", OLD)

print("\n=== TRY MMP on PROTECTED (1 source, source=0) ===")
try:
    from pygeodesic.geodesic import PyGeodesicAlgorithmExact
    t0 = time.time()
    algo = PyGeodesicAlgorithmExact(V, F.astype(np.int32))
    print(f"  PyGeodesicAlgorithmExact constructed in {time.time()-t0:.1f}s")
    t0 = time.time()
    dists, _ = algo.geodesicDistances(np.array([0], dtype=np.int32), None)
    print(f"  computed in {time.time()-t0:.1f}s   dist shape={dists.shape}   max={dists.max():.4f}   #inf={(np.isinf(dists)).sum()}")
except Exception as e:
    print(f"  FAILED: {type(e).__name__}: {e}")
    import traceback; traceback.print_exc()
