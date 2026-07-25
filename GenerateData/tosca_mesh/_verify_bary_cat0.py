"""Bounded verification of barycentric geodesic transfer accuracy on cat0.

Validates the fine->coarse transfer MECHANISM without the 2.4M-vertex L0 VTP:
treat L1 (160k) as the fine reference, run exact VTP there, transfer
barycentrically to L6 (5k), and compare against direct VTP on L6 from the SAME
pinned sources. The interpolation is identical whether the fine mesh is L0 or L1.

Expectation: bary(L1->L6) ~ direct(L6), with bary slightly BELOW direct (coarse
exact-geodesic is biased high). Pinned-source self-distance must be ~0.
"""
import numpy as np
import trimesh
from pathlib import Path

from distance.dist import exact_geodesic_via_vtp_vertex_distance
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric,
)

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
N_SRC = 4


def load_level(level):
    cand = max(ROOT.glob(f"level_{level}_v*"), key=lambda p: p.stat().st_mtime)
    m = trimesh.load(str(cand / "mesh.ply"), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    sl = np.load(cand / "source_map.npz")["source_local"]
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), sl, cand.name


V1, F1, sl1, n1 = load_level(1)
V6, F6, sl6, n6 = load_level(6)
print(f"L1 {n1}: V={len(V1):,} F={len(F1):,}  L6 {n6}: V={len(V6):,} F={len(F6):,}")
print(f"pinned sources: L1={len(sl1)}  L6={len(sl6)}")

# Use the first N_SRC pinned sources (same physical points at both levels).
pick = np.arange(N_SRC)
src1 = sl1[pick].astype(np.int64)   # local L1 indices of those sources
src6 = sl6[pick].astype(np.int64)   # local L6 indices of the same sources
# sanity: same physical positions
pos_err = np.abs(V1[src1] - V6[src6]).max()
print(f"source position agreement L1 vs L6: max |dpos| = {pos_err:.2e}")

print(f"\n[VTP] L1 (fine reference) from {N_SRC} sources ...")
D1 = exact_geodesic_via_vtp_vertex_distance(V1, F1, src1, True)   # (N, V1)
D1 = np.asarray(D1, np.float64)
print(f"  D1 shape={D1.shape}  range=[{np.nanmin(D1):.3f},{np.nanmax(D1):.3f}]  "
      f"#inf={(~np.isfinite(D1)).sum()}")

print(f"[VTP] L6 (coarse direct) from same {N_SRC} sources ...")
D6_direct = np.asarray(exact_geodesic_via_vtp_vertex_distance(V6, F6, src6, True), np.float64)

print(f"[bary] closest-L1-triangle barycentric map for L6 vertices ...")
fv, bw = find_closest_mesh_faces_barycentric(V6, V1, F1)
fv = np.asarray(fv, np.int64); bw = np.asarray(bw, np.float64)
D6_bary = (bw[:, 0][None] * D1[:, fv[:, 0]]
           + bw[:, 1][None] * D1[:, fv[:, 1]]
           + bw[:, 2][None] * D1[:, fv[:, 2]])     # (N, V6)
# exact override at pinned sources (production parity): set L6 source verts to
# the exact L1 source distances.
D6_bary[:, sl6] = D1[:, sl1]

# ---- compare ----
fin = np.isfinite(D6_bary) & np.isfinite(D6_direct)
diff = D6_bary - D6_direct
scale = np.nanmedian(D6_direct[fin])
absd = np.abs(diff[fin])
rel = absd / np.maximum(D6_direct[fin], 1e-9)
print("\n=== bary(L1->L6) vs direct VTP(L6) ===")
print(f"median geodesic scale: {scale:.4f}")
print(f"mean |abs diff|: {absd.mean():.5f}  ({absd.mean()/scale*100:.3f}% of scale)")
print(f"p50 |abs diff|: {np.percentile(absd,50):.5f}   p95: {np.percentile(absd,95):.5f}   "
      f"max: {absd.max():.5f}")
print(f"mean rel err: {rel.mean()*100:.3f}%   p95 rel: {np.percentile(rel,95)*100:.3f}%")
print(f"signed mean (bary-direct): {diff[fin].mean():+.5f}  "
      f"(expect <=0: bary closer to true, coarse biased high)")
print(f"frac bary<direct: {(diff[fin]<0).mean()*100:.1f}%")

# pinned-source self distance
self_d = D6_bary[np.arange(N_SRC), src6]
print(f"\npinned source self-distance (L6, after override): max|d|={np.abs(self_d).max():.2e}")
# nonneg + euclidean lower bound
eucl = np.linalg.norm(V6[None] - V6[src6][:, None], axis=2)
slack = D6_bary - eucl
print(f"nonneg ok: {bool((D6_bary[fin] >= -1e-4).all())}   "
      f"euclid LB min slack: {np.nanmin(slack[fin]):+.5f} (>=~0 ok)")
print("\nDONE")
