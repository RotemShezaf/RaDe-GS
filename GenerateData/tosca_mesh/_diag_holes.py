"""Isolate the cause of holes in subset decimation: locking vs inherent QEM.
Loosest guards (ModQuadric + ModNormalFlipping only) at 5k & 160k, with and
without locking the 64 sources."""
import numpy as np, trimesh
from pathlib import Path
from scipy.spatial import cKDTree
import openmesh as om

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
ld = max(ROOT.glob("level_0_v*"), key=lambda p: p.stat().st_mtime)
m = trimesh.load(str(ld / "mesh.ply"), process=False)
V0 = np.asarray(m.vertices, np.float64); F0 = np.asarray(m.faces, np.int32)
src_l0 = np.load(ROOT / "sources.npz")["source_l0_indices"].astype(np.int64)

# baseline: is L0 itself watertight by our edge count?
def edge_bd(V, F):
    e = np.sort(np.vstack([F[:, [0,1]], F[:, [1,2]], F[:, [2,0]]]), axis=1)
    uq, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum()), int((c > 2).sum())
print("L0 boundary,nonmanifold:", edge_bd(V0, F0.astype(np.int64)))

def run(target, lock, normflip=True):
    mesh = om.TriMesh(points=V0, face_vertex_indices=F0)
    if lock:
        for i in src_l0: mesh.set_locked(mesh.vertex_handle(int(i)), True)
    mesh.request_face_normals(); mesh.request_vertex_normals(); mesh.update_normals()
    dec = om.TriMeshDecimater(mesh)
    hq = om.TriMeshModQuadricHandle(); dec.add(hq); dec.module(hq).set_binary(False)
    if normflip:
        hn = om.TriMeshModNormalFlippingHandle(); dec.add(hn); dec.module(hn).set_binary(True)
    dec.initialize(); dec.decimate_to(int(target)); mesh.garbage_collection()
    Vo = np.asarray(mesh.points(), np.float64); Fo = np.asarray(mesh.face_vertex_indices(), np.int64)
    _, to0 = cKDTree(V0).query(Vo, k=1)
    bnd, nonm = edge_bd(Vo, Fo)
    ang = np.degrees(trimesh.Trimesh(Vo, Fo, process=False).face_angles).min(axis=1)
    surv = set(to0.tolist()); src_ok = all(int(s) in surv for s in src_l0)
    print(f"  target={target} lock={lock} normflip={normflip}: V={len(Vo)} reached={len(Vo)<=target*1.02} "
          f"bnd={bnd} nonm={nonm} min_ang={ang.min():.3f} <1deg={(ang<1).mean()*100:.3f}% "
          f"<10deg={(ang<10).mean()*100:.2f}% src_exact={src_ok}")

for tgt in (160032, 5000):
    print(f"\n--- target {tgt} ---")
    run(tgt, lock=True)
    run(tgt, lock=False)
    run(tgt, lock=True, normflip=False)
print("\nDONE")
