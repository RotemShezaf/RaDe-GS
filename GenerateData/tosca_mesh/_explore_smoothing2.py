"""Round 2: vertex smoothing WITHOUT snap-back (the snap-back undid round 1).

Tests, per level, smoothness (dihedral) + slivers (<10deg) + off-surface drift
(% bbox) + whether sources can be kept exact (re-locked after). Smoothing moves
vertices, so geodesic would use barycentric transfer (sources pinned exact)."""
import numpy as np
import trimesh
import trimesh.smoothing as sm
from pathlib import Path
from scipy.spatial import cKDTree
from GenerateData.tosca_mesh.mesh_levels_lib import decimate_quadric, delaunay_edge_flip

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")


def load_level(level):
    cand = max(ROOT.glob(f"level_{level}_v*"), key=lambda p: p.stat().st_mtime)
    m = trimesh.load(str(cand / "mesh.ply"), process=False)
    sl = np.load(cand / "source_map.npz")["source_local"]
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), sl


def dih(V, F):
    m = trimesh.Trimesh(V, F, process=False); fa = m.face_adjacency
    n = m.face_normals
    return np.degrees(np.arccos(np.clip((n[fa[:, 0]] * n[fa[:, 1]]).sum(1), -1, 1)))


def mina(V, F):
    return np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(axis=1)


V0, F0, sl0 = load_level(0)
L0tree = cKDTree(V0)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
src_pos = np.load(ROOT / "sources.npz")["source_positions"]


def stat(name, V, F, sl=None):
    d = dih(V, F); a = mina(V, F)
    dev = L0tree.query(V, k=1)[0].max() / diag * 100
    se = "n/a" if sl is None else bool(np.allclose(V[sl], src_pos, atol=1e-6))
    print(f"  {name:16s}: dihedral mean={d.mean():5.2f} p95={np.percentile(d,95):6.2f} | "
          f"min_ang={a.min():.2f} <10deg={(a<10).mean()*100:5.2f}% | drift={dev:.3f}%bbox src={se}")


def taubin(V, F, sl, it):
    m = trimesh.Trimesh(V.copy(), F.copy(), process=False)
    sm.filter_taubin(m, lamb=0.5, nu=0.53, iterations=it)
    Vs = np.asarray(m.vertices, np.float64)
    if sl is not None:
        Vs[sl] = src_pos                      # re-lock sources exact
    return Vs


for level in (6, 1):
    print(f"\n===== LEVEL {level} =====")
    V, F, sl = load_level(level)
    stat("subset(base)", V, F, sl)
    for it in (10, 25, 50):
        stat(f"subset+taubin{it}", taubin(V, F, sl, it), F, sl)
    # quadric variants (not subset; sources would be pinned separately)
    Vq, Fq = decimate_quadric(V0, F0, len(V), verbose=False)
    stat("quadric", Vq, Fq)
    stat("quadric+taubin20", taubin(Vq, Fq, None, 20), Fq)
print("\nDONE")
