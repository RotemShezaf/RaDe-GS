"""Explore methods to fix non-smooth subset-QEM surfaces on cat0.

Roughness metric = dihedral angle between adjacent faces (deg): smooth -> small.
Also reports min triangle angle / <10deg (don't reintroduce slivers), whether
the 64 sources stay EXACT, whether vertices remain a subset of L0, and the max
surface deviation from the original L0 (how far smoothing moved the surface).

Methods (all keep the 64 sources EXACT by re-snapping them after):
  base      : current subset-QEM + edge-flip (no smoothing)
  taubin    : base + Taubin smoothing + reproject onto L0  (moves verts -> not subset)
  humphrey  : base + HC-Laplacian smoothing + reproject onto L0
  quadric   : vtkQuadricDecimation (moves verts to optimal -> smooth by construction)
  quad+flip : quadric + Delaunay edge-flip
  smoothL0  : Taubin-smooth L0 first, THEN subset-QEM+flip (stays exact subset of the
              smoothed L0 -> exact geodesic preserved, surface smoothed at the source)
"""
import time
import numpy as np
import trimesh
import trimesh.smoothing as sm
from pathlib import Path
from scipy.spatial import cKDTree

from GenerateData.tosca_mesh.mesh_levels_lib import (
    decimate_subset_qem, delaunay_edge_flip, decimate_quadric)

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")


def load_level(level):
    cand = max(ROOT.glob(f"level_{level}_v*"), key=lambda p: p.stat().st_mtime)
    m = trimesh.load(str(cand / "mesh.ply"), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    sl = np.load(cand / "source_map.npz")["source_local"]
    to0 = np.load(cand / "level_map.npz")["to_level0"] if (cand / "level_map.npz").exists() else None
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), sl, to0


def dihedral_deg(V, F):
    m = trimesh.Trimesh(V, F, process=False)
    fa = m.face_adjacency
    if len(fa) == 0:
        return np.zeros(1)
    n = m.face_normals
    dot = np.clip((n[fa[:, 0]] * n[fa[:, 1]]).sum(1), -1, 1)
    return np.degrees(np.arccos(dot))


def min_angles(V, F):
    return np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(axis=1)


def report(name, V, F, src_pos, V0tree, diag, src_local=None):
    dih = dihedral_deg(V, F)
    ang = min_angles(V, F)
    # sources exact?
    se = "n/a"
    if src_local is not None and src_pos is not None:
        se = bool(np.allclose(V[src_local], src_pos, atol=1e-6))
    # surface deviation from original L0 (max dist of any vertex to nearest L0 vert,
    # as a fraction of bbox diagonal — coarse proxy for how far we moved off-surface)
    d, _ = V0tree.query(V, k=1)
    dev = d.max() / diag * 100
    print(f"  {name:10s}: dihedral mean={dih.mean():5.2f} p95={np.percentile(dih,95):6.2f} "
          f"max={dih.max():6.2f} | min_ang={ang.min():.2f} <10deg={(ang<10).mean()*100:.2f}% "
          f"| src_exact={se} maxdev={dev:.3f}%bbox")


def smooth_reproject(V, F, src_local, src_pos, L0tree_pts, kind, **kw):
    """Smooth then snap every vertex to the nearest L0 vertex (cheap reprojection),
    then restore the locked sources to exact positions."""
    m = trimesh.Trimesh(V.copy(), F.copy(), process=False)
    if kind == "taubin":
        sm.filter_taubin(m, **kw)
    elif kind == "humphrey":
        sm.filter_humphrey(m, **kw)
    Vs = np.asarray(m.vertices, np.float64)
    # reproject to nearest L0 vertex (keeps points on/near the true surface)
    _, idx = L0tree_pts.query(Vs, k=1)
    Vr = V0_pts[idx]
    if src_local is not None and src_pos is not None:
        Vr[src_local] = src_pos        # sources stay exact
    return Vr


# ---- load L0 + sources ----
V0, F0, sl0, _ = load_level(0)
V0_pts = V0
L0tree = cKDTree(V0)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
src_l0 = np.load(ROOT / "sources.npz")["source_l0_indices"].astype(np.int64)
src_pos = np.load(ROOT / "sources.npz")["source_positions"]
print(f"L0: V={len(V0):,}  bbox diag={diag:.1f}")
print(f"L0 dihedral: mean={dihedral_deg(V0,F0).mean():.2f} p95={np.percentile(dihedral_deg(V0,F0),95):.2f}")

for level in (6, 1):
    print(f"\n===== LEVEL {level} =====")
    V, F, sl, to0 = load_level(level)
    report("base", V, F, src_pos, L0tree, diag, sl)

    for it in (10, 30):
        Vt = smooth_reproject(V, F, sl, src_pos, L0tree, "taubin", lamb=0.5, nu=0.53, iterations=it)
        report(f"taubin{it}", Vt, F, src_pos, L0tree, diag, sl)
    Vh = smooth_reproject(V, F, sl, src_pos, L0tree, "humphrey", alpha=0.1, beta=0.5, iterations=20)
    report("humphrey", Vh, F, src_pos, L0tree, diag, sl)

    # quadric (moves verts; not subset) + quadric+flip
    t = time.time()
    Vq, Fq = decimate_quadric(V0, F0, len(V), verbose=False)
    report("quadric", Vq, Fq, None, L0tree, diag, None)
    Fqf = delaunay_edge_flip(Vq, Fq, passes=12)
    report("quad+flip", Vq, Fqf, None, L0tree, diag, None)
    print(f"   (quadric build {time.time()-t:.1f}s)")

print("\nDONE")
