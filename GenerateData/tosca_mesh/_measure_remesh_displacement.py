"""Measure how far protected-remesh vertices move from the ORIGINAL L0 vertices
(distance to nearest L0 vertex), to confirm the remesh 'almost saves' originals
-> small barycentric geodesic-transfer error. Sweeps remesh iterations to show
the smoothness <-> stay-close-to-original tradeoff.
"""
import time
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree

from GenerateData.tosca_mesh.mesh_levels_lib import target_edge_for_vertex_count, sanitize_mesh
from GenerateData.tosca_mesh._test_protected_remesh import protected_isotropic_remesh, dih, mina

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
cand = max(ROOT.glob("level_0_v*"), key=lambda p: p.stat().st_mtime)
m = trimesh.load(str(cand / "mesh.ply"), process=False)
V0 = np.asarray(m.vertices, np.float64); F0 = np.asarray(m.faces, np.int64)
L0tree = cKDTree(V0)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
src_l0 = np.load(ROOT / "sources.npz")["source_l0_indices"].astype(np.int64)
# mean L0 edge length for context
E0 = np.concatenate([F0[:, [0, 1]], F0[:, [1, 2]], F0[:, [2, 0]]], axis=0)
meanL0edge = float(np.linalg.norm(V0[E0[:, 0]] - V0[E0[:, 1]], axis=1).mean())
print(f"L0 V={len(V0):,}  bbox diag={diag:.1f}  mean L0 edge={meanL0edge:.4f}")

for target in (160000, 5000):
    te = target_edge_for_vertex_count(V0, F0, target)
    print(f"\n===== target {target} (target_edge={te:.4f}) =====")
    for iters in (1, 3):
        Vr, Fr = protected_isotropic_remesh(V0, F0, src_l0, te, iters=iters, verbose=False)
        # distance of each remesh vertex to nearest ORIGINAL L0 vertex
        d, _ = L0tree.query(Vr, k=1)
        dh = dih(Vr, Fr); ang = mina(Vr, Fr)
        print(f"  iters={iters}: V={len(Vr):,}  dist-to-nearest-L0-vert: "
              f"mean={d.mean():.4f} ({d.mean()/meanL0edge:.2f}xL0edge, {d.mean()/diag*100:.3f}%bbox)  "
              f"median={np.median(d):.4f}  p95={np.percentile(d,95):.4f}  max={d.max():.4f}")
        print(f"           coincident-w/-L0-vert (<1e-4): {(d<1e-4).mean()*100:.1f}%  "
              f"| smoothness dihedral mean={dh.mean():.2f}  <10deg={(ang<10).mean()*100:.2f}%")
print("\nDONE")
