"""Scale + quality test of the openmesh subset-QEM decimator on cat0 L0 (2.4M).

Validates: subset-of-L0 (exact positions), locked sources survive, surface
quality (min-angle / sliver fraction / components), reached-target, timing.
Compares against the current vtkQuadric (which moves vertices -> not a subset).
"""
import time
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree

import openmesh as om

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
ld = max(ROOT.glob("level_0_v*"), key=lambda p: p.stat().st_mtime)
m = trimesh.load(str(ld / "mesh.ply"), process=False)
V0 = np.asarray(m.vertices, np.float64)
F0 = np.asarray(m.faces, np.int32)
src_l0 = np.load(ROOT / "sources.npz")["source_l0_indices"].astype(np.int64)
print(f"L0 {ld.name}: V={len(V0):,} F={len(F0):,}  sources={len(src_l0)}", flush=True)


def subset_decimate(V0, F0, target, protected, min_angle=5.0, verbose=True):
    t = time.time()
    mesh = om.TriMesh(points=V0, face_vertex_indices=F0)
    for i in protected:
        mesh.set_locked(mesh.vertex_handle(int(i)), True)
    mesh.request_face_normals(); mesh.request_vertex_normals(); mesh.update_normals()
    dec = om.TriMeshDecimater(mesh)
    hq = om.TriMeshModQuadricHandle(); dec.add(hq); dec.module(hq).set_binary(False)
    hr = om.TriMeshModRoundnessHandle(); dec.add(hr); dec.module(hr).set_binary(True)
    dec.module(hr).set_min_angle(min_angle, True)
    hn = om.TriMeshModNormalFlippingHandle(); dec.add(hn); dec.module(hn).set_binary(True)
    dec.initialize()
    t_init = time.time() - t
    t2 = time.time()
    dec.decimate_to(int(target))
    mesh.garbage_collection()
    t_dec = time.time() - t2
    Vo = np.asarray(mesh.points(), np.float64)
    Fo = np.asarray(mesh.face_vertex_indices(), np.int64)
    # map survivors back to L0 indices (exact match)
    d, idx = cKDTree(V0).query(Vo, k=1)
    return Vo, Fo, idx, float(d.max()), t_init, t_dec


for target in (160032, 5000):
    Vo, Fo, to0, maxd, ti, td = subset_decimate(V0, F0, target, src_l0, min_angle=5.0)
    tm = trimesh.Trimesh(Vo, Fo, process=False)
    ang = np.degrees(tm.face_angles).min(axis=1)
    surv = set(to0.tolist())
    src_ok = all(int(s) in surv for s in src_l0)
    ncomp = len(tm.split(only_watertight=False))
    print(f"\n[subset->{target}] V={len(Vo):,} F={len(Fo):,}  reached={len(Vo)<=target*1.02} "
          f"init={ti:.1f}s decim={td:.1f}s", flush=True)
    print(f"  subset max dist={maxd:.2e}  sources_survived={src_ok}  comps={ncomp}  "
          f"watertight={tm.is_watertight}")
    print(f"  min_ang={ang.min():.3f}  <1deg={(ang<1).mean()*100:.3f}%  "
          f"<10deg={(ang<10).mean()*100:.2f}%  median_min_ang={np.median(ang):.2f}")
    # current vtkQuadric reference for the same target
    import pyvista as pv
    faces = np.hstack([np.full((len(F0), 1), 3), F0]).astype(np.int64).ravel()
    pm = pv.PolyData(V0, faces).decimate(1 - target / len(V0), volume_preservation=True)
    Vq = np.asarray(pm.points); Fq = pm.faces.reshape(-1, 4)[:, 1:]
    angq = np.degrees(trimesh.Trimesh(Vq, Fq, process=False).face_angles).min(axis=1)
    print(f"  [vtkQuadric ref] V={len(Vq):,} min_ang={angq.min():.3f} "
          f"<1deg={(angq<1).mean()*100:.3f}% <10deg={(angq<10).mean()*100:.2f}% (NOT subset)")
print("\nDONE")
