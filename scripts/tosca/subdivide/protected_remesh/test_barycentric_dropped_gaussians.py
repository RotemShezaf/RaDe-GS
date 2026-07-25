#!/usr/bin/env python3
"""Quick test: barycentric transfer assigns a valid geodesic to EVERY original
Gaussian — including the ~0.04% that isotropic remesh drops (dup-coord kills) —
because it projects each Gaussian onto its closest face and interpolates the
3 face-vertex values (no mesh-vertex membership required).

Proves the dropped-Gaussian concern is a non-issue with the existing
transfer_geodesic_to_gaussians barycentric mode.
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
sys.path.insert(0, str(ROOT))
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal, transfer_geodesic_to_gaussians,
)
from GenerateData.utils.load_utils import load_gaussian_data_cpu

SW = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
EM = SW / "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"

d = np.load(EM, allow_pickle=True)
V = np.asarray(d["vertices"], np.float64); F = np.asarray(d["faces"], np.int64)
gauss_idx = np.asarray(d["gaussian_vertex_indices"], np.int64)
gpos = np.asarray(load_gaussian_data_cpu(SW).get_xyz(), np.float64)
n_orig, n_kept = len(gpos), len(gauss_idx)
print(f"isotropic mesh: V={len(V):,} F={len(F):,}")
print(f"original Gaussians={n_orig:,}  kept in mesh={n_kept:,}  DROPPED={n_orig-n_kept:,}")

# barycentric project ALL original Gaussians onto the final isotropic mesh
fv, bary = find_closest_mesh_faces_barycentric_cgal(
    gaussian_centers=gpos, mesh_vertices=V, mesh_faces=F, return_distances=False)

# synthetic 1-source geodesic field on vertices (y-coord) to exercise the transfer
dvert = V[:, 1][None, :]  # (1, V)
closest_vi = fv[:, 0]     # any anchor for vertex-snapping fallback (unused in bary mode)
dgauss = transfer_geodesic_to_gaussians(
    mesh_geodesic_distances=dvert,
    gaussian_to_mesh_indices=closest_vi,
    source_mesh_indices=np.array([0]), source_gaussian_indices=np.array([0]),
    barycentric_face_vertices=fv, barycentric_weights=bary)

finite = np.isfinite(dgauss).all(axis=0)
print(f"\nRESULT: {finite.sum():,}/{n_orig:,} Gaussians got a FINITE barycentric geodesic")
print(f"  bary weights sum≈1: min={bary.sum(1).min():.6f} max={bary.sum(1).max():.6f}")
print(f"  any NaN/Inf: {(~finite).sum()}")
# sanity: barycentric value must lie within the [min,max] of its 3 face vertices
lo = np.minimum.reduce([V[fv[:,0],1], V[fv[:,1],1], V[fv[:,2],1]])
hi = np.maximum.reduce([V[fv[:,0],1], V[fv[:,1],1], V[fv[:,2],1]])
within = (dgauss[0] >= lo - 1e-6) & (dgauss[0] <= hi + 1e-6)
print(f"  interpolated value within face-vertex range: {within.sum():,}/{n_orig:,}")
ok = (finite.sum() == n_orig) and (within.sum() == n_orig)
print(f"\n{'PASS' if ok else 'FAIL'}: every original Gaussian (incl. dropped) gets a valid interpolated geodesic.")
sys.exit(0 if ok else 1)
