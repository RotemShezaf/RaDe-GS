"""Explore the geodesic transfer error for the subset-QEM model on cat0.

Key point: with each level an EXACT vertex-subset of L0, the GT transfer
``D_level = D0[:, to_level0]`` is exact by construction (pure index lookup, no
interpolation) -> ZERO interpolation error, vs the old barycentric 0.037%.

To make the *value* concrete we measure the error a naive "compute geodesics on
each level's own mesh" would incur (which exact-subset transfer eliminates):
the 64 sources are the SAME physical points in every level, so we compare the
64x64 source-to-source geodesic matrix computed on each coarse level against the
finest available reference. We also (if affordable) run L0 VTP to confirm the
transfer is bit-exact and quantify the coarse-vs-L0 bias directly.
"""
import time
import numpy as np
import trimesh
from pathlib import Path

from distance.dist import exact_geodesic_via_vtp_vertex_distance

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")


def load_level(level):
    cand = max(ROOT.glob(f"level_{level}_v*"), key=lambda p: p.stat().st_mtime)
    m = trimesh.load(str(cand / "mesh.ply"), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    sl = np.load(cand / "source_map.npz")["source_local"]
    to0 = np.load(cand / "level_map.npz")["to_level0"] if (cand / "level_map.npz").exists() else None
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), sl, to0, cand.name


def src_src_matrix(V, F, sl):
    """64x64 geodesic distance between the source vertices on this mesh."""
    D = np.asarray(exact_geodesic_via_vtp_vertex_distance(V, F, np.asarray(sl, np.int64), True), np.float64)
    return D[:, sl]   # (64, 64)


# ---- source-to-source geodesic on each level (the 64 sources are identical pts) ----
mats = {}
levels = [1, 2, 3, 4, 5, 6]
for lv in levels:
    V, F, sl, to0, name = load_level(lv)
    t = time.time()
    M = src_src_matrix(V, F, sl)
    mats[lv] = M
    print(f"L{lv} ({name}): V={len(V):,} src-src VTP {time.time()-t:.1f}s  "
          f"median d={np.median(M[M>0]):.3f}", flush=True)

ref = mats[1]   # finest available reference (160k)
iu = np.triu_indices(64, k=1)
print("\n=== source-to-source geodesic: coarse level vs L1 (160k) reference ===")
print("(this is the error 'compute geodesics on each level' would have; "
      "exact-subset transfer instead uses L0 distances at every level -> avoids it)")
for lv in levels[1:]:
    d = mats[lv][iu]; r = ref[iu]
    rel = np.abs(d - r) / np.maximum(r, 1e-9)
    print(f"  L{lv} vs L1: mean rel err {rel.mean()*100:.3f}%  p95 {np.percentile(rel,95)*100:.3f}%  "
          f"max {rel.max()*100:.3f}%  signed mean {(d-r).mean():+.4f} (coarse biased high if >0)")

# ---- (optional) confirm exact-subset transfer against direct L0 VTP ----
print("\n=== exact-subset transfer check vs L0 VTP (timed; a few sources) ===")
V0, F0, sl0, to00, n0 = load_level(0)
sub = np.asarray(sl0, np.int64)[:3]            # 3 sources
t = time.time()
D0 = np.asarray(exact_geodesic_via_vtp_vertex_distance(V0, F0, sub, True), np.float64)
print(f"L0 ({n0}) VTP {len(sub)} sources: {time.time()-t:.1f}s  ({(time.time()-t)/len(sub):.1f}s/src)", flush=True)
for lv in (1, 6):
    V, F, sl, to0, name = load_level(lv)
    D_sub = D0[:, to0]                          # exact-subset transfer (pure index lookup)
    D_dir = np.asarray(exact_geodesic_via_vtp_vertex_distance(V, F, np.asarray(sl, np.int64)[:3], True), np.float64)
    # both are (3, V_lv); D_sub is the L0-resolution truth, D_dir is this level's own mesh
    rel = np.abs(D_dir - D_sub) / np.maximum(D_sub, 1e-9)
    print(f"  L{lv}: subset-transfer is exact-by-construction; direct-L{lv} VTP vs L0-truth "
          f"mean rel err {rel.mean()*100:.3f}%  p95 {np.percentile(rel,95)*100:.3f}%")
print("\nDONE")
