"""Investigate the best alpha-wrap 'blend' for fragmented low bases.

For a fragmented low mesh, sweep alpha (= bbox_diag / alpha_div; larger alpha_div
-> FINER wrap) and report: #components after wrap (need 1 = merged watertight),
surface fidelity to the ORIGINAL (Hausdorff both ways, %bbox), vertex count.
Goal: the FINEST alpha (largest alpha_div) that still merges to ONE component
while staying faithful to the original geometry.
"""
import numpy as np
import trimesh
from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)


def alpha_wrap_once(V, F, alpha_div, offset_ratio=30.0):
    from CGAL import CGAL_Alpha_wrap_3 as AW
    from CGAL.CGAL_Kernel import Point_3
    from CGAL.CGAL_Polyhedron_3 import Polyhedron_3
    from GenerateData.tools.protected_remesh_embedded import polyhedron_to_arrays
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    pts = AW.Point_3_Vector()
    for p in V:
        pts.append(Point_3(float(p[0]), float(p[1]), float(p[2])))
    polys = AW.Polygon_Vector()
    for fc in F:
        iv = AW.Int_Vector(); [iv.append(int(x)) for x in fc]; polys.append(iv)
    alpha = diag / alpha_div; offset = alpha / offset_ratio
    Q = Polyhedron_3(); AW.alpha_wrap_3(pts, polys, alpha, offset, Q)
    Vo, Fo = polyhedron_to_arrays(Q)
    return np.asarray(Vo, np.float64), np.asarray(Fo, np.int64), diag


def haus(Va, Fa, Vb):  # max dist of Vb -> surface(Va,Fa)
    _, _, d = find_closest_mesh_faces_barycentric_cgal(Vb, Va, Fa, return_distances=True)
    return np.asarray(d, np.float64)


for shape in ["lioness2", "gorilla7", "seahorse0"]:
    ms = mll.list_shape_meshes(shape, "TrainData/TOSCA")
    rl = [m for m in ms if m["kind"] == "raw_low"]
    if not rl:
        print(f"{shape}: no low"); continue
    V, F = mll.load_mesh(min(rl, key=lambda m: m["n_verts"])["path"])
    nfc0 = mll.count_face_components(V, F); frac0 = mll.largest_component_fraction(V, F)
    print(f"\n=== {shape}: V={len(V):,} comps={nfc0} largest_frac={frac0:.3f} ===", flush=True)
    print(f"{'alpha_div':>9} {'wrapV':>8} {'comps':>6} {'orig->wrap max/mean%':>22} {'wrap->orig max/mean%':>22}")
    for ad in (80, 60, 50, 40, 30, 22, 16):
        try:
            Vo, Fo, diag = alpha_wrap_once(V, F, ad)
            nc = mll.count_face_components(Vo, Fo)
            d_ow = haus(Vo, Fo, V)            # original verts -> wrap surface
            d_wo = haus(V, F, Vo)             # wrap verts -> original surface
            print(f"{ad:>9} {len(Vo):>8,} {nc:>6} "
                  f"{d_ow.max()/diag*100:>10.3f}/{d_ow.mean()/diag*100:<10.4f} "
                  f"{d_wo.max()/diag*100:>10.3f}/{d_wo.mean()/diag*100:<10.4f}", flush=True)
        except Exception as e:
            print(f"{ad:>9}  ERROR {type(e).__name__}: {str(e)[:50]}", flush=True)
print("\nDONE")
