"""Visual inspection of the on-L0 surface-snap.  For a shape + chosen levels:
snap (normal-consistent) + edge-flip, then render ORIGINAL vs SNAPPED side by
side, flat-shaded and colored by per-face min-angle (red = sliver < 1deg, green =
healthy).  Folded faces (if any) are magenta.  Also exports colored PLYs for
opening in any viewer.

Output: TrainData/TOSCA/mesh_multilevel/<shape>/_viz_onL0/

Usage: python -m GenerateData.tosca_mesh._viz_snap_onL0 <shape> <lvl1> [lvl2 ...]
"""
import os, sys
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree
from GenerateData.tosca_mesh._snap_levels_to_L0 import (
    face_normals, min_angles_deg, geometric_vertex_normals, face_desired,
    snap_surface_normal_consistent, edge_flip_unfold)

SHAPE = sys.argv[1]
LVLS = [int(x) for x in sys.argv[2:]] or [1]
ROOT = Path("TrainData/TOSCA/mesh_multilevel") / SHAPE
OUT = ROOT / "_viz_onL0"; OUT.mkdir(exist_ok=True)
import json
man = json.loads((ROOT / "manifest.json").read_text())
levels = {r["level"]: r for r in man["levels"]}
l0 = man["levels"][0]
m0 = trimesh.load(str(ROOT / l0["dir"] / "mesh.ply"), process=False)
V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
FN0 = face_normals(V0, F0)
cen_tree = cKDTree(V0[F0].mean(1))
src_pos = np.load(ROOT / "sources.npz")["source_positions"]


def angle_colors(V, F, folds_mask=None):
    """Per-face RGB: red (<1deg) -> yellow (10deg) -> green (>=25deg)."""
    a = min_angles_deg(V, F)
    t = np.clip(a / 25.0, 0, 1)                       # 0 at 0deg, 1 at 25deg
    rgb = np.zeros((len(F), 3))
    rgb[:, 0] = np.clip(2 * (1 - t), 0, 1)            # red high when bad
    rgb[:, 1] = np.clip(2 * t, 0, 1)                  # green high when good
    if folds_mask is not None and folds_mask.any():
        rgb[folds_mask] = [1.0, 0.0, 1.0]            # magenta = folded
    return (rgb * 255).astype(np.uint8)


def render(V, F, fcol, path, title=""):
    """CPU matplotlib render (no GPU/GL needed). Two views, faces colored by fcol."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        tris = V[F]                                          # (nf,3,3)
        cols = np.c_[fcol / 255.0, np.ones(len(F))]
        fig = plt.figure(figsize=(14, 7))
        cen = V.mean(0); ext = float(np.ptp(V, 0).max()) / 2 * 1.05
        for ci, (elev, azim) in enumerate([(15, -60), (15, 30)]):
            ax = fig.add_subplot(1, 2, ci + 1, projection="3d")
            pc = Poly3DCollection(tris, facecolors=cols, edgecolors=(0, 0, 0, 0.15),
                                  linewidths=0.1)
            ax.add_collection3d(pc)
            ax.set_xlim(cen[0]-ext, cen[0]+ext); ax.set_ylim(cen[1]-ext, cen[1]+ext)
            ax.set_zlim(cen[2]-ext, cen[2]+ext)
            ax.view_init(elev=elev, azim=azim); ax.set_axis_off()
        fig.suptitle(title)
        fig.tight_layout(); fig.savefig(str(path), dpi=110); plt.close(fig)
        return True
    except Exception as e:
        return f"{type(e).__name__}: {e}"


for lvl in LVLS:
    r = levels[lvl]; ld = ROOT / r["dir"]
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
    vn = np.load(ld / "normals.npz")["normals"].astype(np.float64)
    vn = vn / np.clip(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20, None)
    sl = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)

    Vp, fixed, unfixed = snap_surface_normal_consistent(V, vn, V0, F0, FN0, cen_tree)
    Vp[sl] = src_pos
    F_fix, folds_post, hist = edge_flip_unfold(Vp, F, vn)
    folds_mask = (face_normals(Vp, F_fix) * face_desired(F_fix, vn)).sum(1) < 0

    col_o = angle_colors(V, F)
    col_s = angle_colors(Vp, F_fix, folds_mask)
    # export colored PLYs
    mo = trimesh.Trimesh(V, F, process=False); mo.visual.face_colors = np.c_[col_o, np.full(len(F), 255, np.uint8)]
    ms = trimesh.Trimesh(Vp, F_fix, process=False); ms.visual.face_colors = np.c_[col_s, np.full(len(F), 255, np.uint8)]
    mo.export(str(OUT / f"L{lvl}_orig.ply")); ms.export(str(OUT / f"L{lvl}_snapped.ply"))
    ao = min_angles_deg(V, F); asn = min_angles_deg(Vp, F_fix)
    if len(F) <= 60000:                                  # matplotlib is slow on dense meshes
        ro = render(V, F, col_o, OUT / f"L{lvl}_orig.png", f"{SHAPE} L{lvl} ORIG (red=sliver)")
        rs = render(Vp, F_fix, col_s, OUT / f"L{lvl}_snapped.png",
                    f"{SHAPE} L{lvl} SNAPPED onL0 (red=sliver, magenta=fold)")
    else:
        ro = rs = "skipped(dense; PLY only)"
    print(f"L{lvl}: verts={len(V):,}  folds_post={folds_post}  "
          f"minang {ao.min():.3f}->{asn.min():.3f}  sliver<1deg {(ao<1).sum()}->{(asn<1).sum()}  "
          f"render_o={ro} render_s={rs}", flush=True)
print(f"[done] -> {OUT}")
