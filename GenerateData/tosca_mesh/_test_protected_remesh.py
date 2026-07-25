"""Test protected isotropic remeshing from L0 with the 64 sources protected.

Idea (user): isotropic remesh L0 to a coarse target edge, with the source
vertices as protected/constrained indices -> uniform SMOOTH coarse mesh
(tangential relaxation), sources byte-exact, vertices stay on the L0 surface
(geodesic via barycentric). Compare smoothness (dihedral) + slivers + sources-
exact + vertex count against subset / quadric+taubin.
"""
import time
import numpy as np
import trimesh
from pathlib import Path

from GenerateData.tosca_mesh.mesh_levels_lib import (
    target_edge_for_vertex_count, sanitize_mesh, decimate_quadric)

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")


def load_level(level):
    cand = max(ROOT.glob(f"level_{level}_v*"), key=lambda p: p.stat().st_mtime)
    m = trimesh.load(str(cand / "mesh.ply"), process=False)
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def protected_isotropic_remesh(V, F, protected_idx, target_edge, iters=3, verbose=True):
    """Isotropic remesh with the longest incident edge per protected vertex
    constrained (CGAL pins those vertices byte-exact)."""
    from CGAL import CGAL_Polygon_mesh_processing as PMP
    from GenerateData.tools.protected_remesh_embedded import build_polyhedron, polyhedron_to_arrays
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
    is_p = np.zeros(len(V), bool); is_p[np.asarray(protected_idx, np.int64)] = True
    # longest incident edge per protected vertex -> constrained edge keys (by position)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    longest = {}
    for i in range(len(E)):
        a, b = int(E[i, 0]), int(E[i, 1]); l = float(L[i])
        for u, v in ((a, b), (b, a)):
            if is_p[u] and (u not in longest or l > longest[u][0]):
                longest[u] = (l, v)
    keys = set(frozenset((tuple(V[u].tolist()), tuple(V[w].tolist()))) for u, (_, w) in longest.items())
    pset = set(map(tuple, V[is_p].tolist()))
    P = build_polyhedron(V, F)
    prot_he = []
    for he in P.halfedges():
        p = he.vertex().point(); q = he.opposite().vertex().point()
        pt = (p.x(), p.y(), p.z()); qt = (q.x(), q.y(), q.z())
        if pt not in pset and qt not in pset:
            continue
        if frozenset((pt, qt)) in keys:
            prot_he.append(he)
    t = time.time()
    PMP.isotropic_remeshing(list(P.facets()), float(target_edge), P, int(iters), prot_he, True)
    Vo, Fo = polyhedron_to_arrays(P)
    Vo, Fo = sanitize_mesh(Vo, Fo)
    if verbose:
        print(f"    remesh target_edge={target_edge:.4f} -> V={len(Vo):,} ({time.time()-t:.1f}s)")
    return Vo, Fo


def dih(V, F):
    m = trimesh.Trimesh(V, F, process=False); fa = m.face_adjacency
    n = m.face_normals
    return np.degrees(np.arccos(np.clip((n[fa[:, 0]] * n[fa[:, 1]]).sum(1), -1, 1)))


def mina(V, F):
    return np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(axis=1)


def stat(name, V, F, src_pos, tree, diag):
    d = dih(V, F); a = mina(V, F)
    # sources still exact vertices? (nearest mesh vertex to each source within tol)
    from scipy.spatial import cKDTree
    dd, _ = cKDTree(V).query(src_pos, k=1)
    src_ok = float(dd.max())
    dev = tree.query(V, k=1)[0].max() / diag * 100
    print(f"  {name:18s}: V={len(V):>7,} dihedral mean={d.mean():5.2f} p95={np.percentile(d,95):6.2f} "
          f"| <10deg={(a<10).mean()*100:5.2f}% min_ang={a.min():.2f} | src_maxdist={src_ok:.2e} drift={dev:.3f}%")


from scipy.spatial import cKDTree
V0, F0 = load_level(0)
L0tree = cKDTree(V0)
diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
src_l0 = np.load(ROOT / "sources.npz")["source_l0_indices"].astype(np.int64)
src_pos = np.load(ROOT / "sources.npz")["source_positions"]
print(f"L0 V={len(V0):,}  dihedral mean={dih(V0,F0).mean():.2f}")

for target in (160000, 5000):
    print(f"\n===== target {target} =====")
    te = target_edge_for_vertex_count(V0, F0, target)
    t = time.time()
    Vr, Fr = protected_isotropic_remesh(V0, F0, src_l0, te, iters=3)
    stat("protected_remesh", Vr, Fr, src_pos, L0tree, diag)
    print(f"   (total {time.time()-t:.1f}s)")
print("\nDONE")
