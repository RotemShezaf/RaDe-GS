"""Does Taubin smoothing (sources pinned) on the low base improve low->high L0
surface similarity? Minimal test on cat0 (high+low)."""
import numpy as np, trimesh, trimesh.smoothing as sm
from pathlib import Path
from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
h = trimesh.load(str(ROOT / "level_0_v1783088" / "mesh.ply"), process=False)
Vh0 = np.asarray(h.vertices, np.float64); Fh0 = np.asarray(h.faces, np.int64)
diag = float(np.linalg.norm(Vh0.max(0) - Vh0.min(0)))
ms = mll.list_shape_meshes("cat0", "TrainData/TOSCA")
low = min([m for m in ms if m["kind"] == "raw_low"], key=lambda m: m["n_verts"])
lo = trimesh.load(str(low["path"]), process=False)
Vl = np.asarray(lo.vertices, np.float64); Fl = np.asarray(lo.faces, np.int64)
src_pos = np.load(ROOT / "sources.npz")["source_positions"]
Vl_e, Fl_e, src_lo = mll.embed_points_in_mesh(Vl, Fl, src_pos, verbose=False)


def taubin(V, it):
    m = trimesh.Trimesh(V.copy(), Fl_e.copy(), process=False)
    for _ in range(it):
        sm.filter_taubin(m, lamb=0.5, nu=0.53, iterations=1); m.vertices[src_lo] = src_pos
    return np.asarray(m.vertices, np.float64)


def haus(Vf):
    _, _, d = find_closest_mesh_faces_barycentric_cgal(Vf, Vh0, Fh0, return_distances=True)
    d = np.asarray(d, np.float64)
    return d.max() / diag * 100, d.mean() / diag * 100


def dih(V, F):
    mm = trimesh.Trimesh(V, F, process=False); fa = mm.face_adjacency
    return float(np.degrees(np.arccos(np.clip((mm.face_normals[fa[:, 0]] *
                mm.face_normals[fa[:, 1]]).sum(1), -1, 1))).mean()) if len(fa) else 0.0


print(f"high L0 V={len(Vh0):,} low base V={len(Vl):,} bbox={diag:.1f}", flush=True)
for tag, it in [("no-taubin", 0), ("taubin10", 10), ("taubin30", 30), ("taubin60", 60)]:
    base = Vl_e if it == 0 else taubin(Vl_e, it)
    fam = mll._butterfly_family_pinned(base, Fl_e, 2, 0.4, src_lo, src_pos)
    for lvl, (Vf, Ff) in [("base3.4k", fam[0]), ("fin54k", fam[-1])]:
        hmax, hmean = haus(Vf)
        print(f"  {tag:>10} {lvl:>9} V={len(Vf):>6,} haus_to_highL0 max={hmax:.3f}% mean={hmean:.4f}%  "
              f"dih={dih(Vf, Ff):.2f}", flush=True)
print("DONE")
