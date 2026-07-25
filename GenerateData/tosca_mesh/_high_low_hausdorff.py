"""Bidirectional Hausdorff between the RAW high-res and low-res base meshes for
every high+low shape. Reports % of the bbox diagonal."""
import numpy as np
import trimesh
from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

L = "DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh90_shapes.txt"
shapes = [l.strip() for l in open(L) if l.strip() and not l.startswith("#")]


def load(p):
    m = trimesh.load(str(p), process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def dist(Vq, Vt, Ft):
    _, _, d = find_closest_mesh_faces_barycentric_cgal(Vq, Vt, Ft, return_distances=True)
    return np.asarray(d, np.float64)


print(f"{'shape':>10} {'highV':>8} {'lowV':>7} {'low->high max%':>14} {'mean%':>7} "
      f"{'high->low max%':>14} {'mean%':>7} {'symHaus%':>9}")
rows = []
for s in shapes:
    ms = mll.list_shape_meshes(s, "TrainData/TOSCA")
    rh = [m for m in ms if m["kind"] == "raw_high"]
    rl = [m for m in ms if m["kind"] == "raw_low"]
    if not rh or not rl:
        continue
    Vh, Fh = load(min(rh, key=lambda m: m["n_verts"])["path"])
    Vl, Fl = load(min(rl, key=lambda m: m["n_verts"])["path"])
    diag = float(np.linalg.norm(np.vstack([Vh, Vl]).max(0) - np.vstack([Vh, Vl]).min(0)))
    d_lh = dist(Vl, Vh, Fh)          # low verts -> high surface
    d_hl = dist(Vh, Vl, Fl)          # high verts -> low surface
    lh_max, lh_mean = d_lh.max() / diag * 100, d_lh.mean() / diag * 100
    hl_max, hl_mean = d_hl.max() / diag * 100, d_hl.mean() / diag * 100
    sym = max(lh_max, hl_max)
    rows.append((s, sym))
    print(f"{s:>10} {len(Vh):>8,} {len(Vl):>7,} {lh_max:>14.3f} {lh_mean:>7.3f} "
          f"{hl_max:>14.3f} {hl_mean:>7.3f} {sym:>9.3f}", flush=True)
if rows:
    sym = np.array([r[1] for r in rows])
    print(f"\nsym Hausdorff %bbox: mean={sym.mean():.3f}  median={np.median(sym):.3f}  "
          f"min={sym.min():.3f}({rows[int(sym.argmin())][0]})  max={sym.max():.3f}({rows[int(sym.argmax())][0]})")
print("DONE")
