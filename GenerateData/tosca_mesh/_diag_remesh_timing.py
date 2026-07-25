"""Profile the protected-remesh build stages on the EXISTING cat0 L0 (2.4M) to
find why it was slow. Times: build_polyhedron, the Python halfedge-constraint
loop, isotropic_remeshing, extract — for an unprotected (lowest) remesh and a
protected remesh. Also times embedding."""
import time
import numpy as np
import trimesh
from pathlib import Path

from GenerateData.tosca_mesh.mesh_levels_lib import (
    target_edge_for_vertex_count, sanitize_mesh, embed_points_in_mesh)
from GenerateData.tosca_mesh.mesh_geodesic_lib import farthest_point_sample

ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
cand = max(ROOT.glob("level_0_v*"), key=lambda p: p.stat().st_mtime)
m = trimesh.load(str(cand / "mesh.ply"), process=False)
V0 = np.asarray(m.vertices, np.float64); F0 = np.asarray(m.faces, np.int64)
print(f"L0: V={len(V0):,} F={len(F0):,}", flush=True)


def timed_remesh(V, F, protected_idx, target_edge, iters=3):
    from CGAL import CGAL_Polygon_mesh_processing as PMP
    from GenerateData.tools.protected_remesh_embedded import build_polyhedron, polyhedron_to_arrays
    prot = np.asarray(protected_idx, np.int64)
    t = time.time(); P = build_polyhedron(V, F); t_build = time.time() - t
    t = time.time(); prot_he = []
    if len(prot):
        is_p = np.zeros(len(V), bool); is_p[prot] = True
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
        L = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
        longest = {}
        for i in range(len(E)):
            a, b, l = int(E[i, 0]), int(E[i, 1]), float(L[i])
            for u, w in ((a, b), (b, a)):
                if is_p[u] and (u not in longest or l > longest[u][0]):
                    longest[u] = (l, w)
        keys = set(frozenset((tuple(V[u].tolist()), tuple(V[w].tolist()))) for u, (_, w) in longest.items())
        pset = set(map(tuple, V[is_p].tolist()))
        nhe = 0
        for he in P.halfedges():
            nhe += 1
            p = he.vertex().point(); q = he.opposite().vertex().point()
            pt = (p.x(), p.y(), p.z()); qt = (q.x(), q.y(), q.z())
            if pt not in pset and qt not in pset:
                continue
            if frozenset((pt, qt)) in keys:
                prot_he.append(he)
        print(f"      [halfedge loop over {nhe:,} halfedges]", flush=True)
    t_constrain = time.time() - t
    t = time.time(); PMP.isotropic_remeshing(list(P.facets()), float(target_edge), P, int(iters), prot_he, True)
    t_remesh = time.time() - t
    t = time.time(); Vo, Fo = polyhedron_to_arrays(P); Vo, Fo = sanitize_mesh(Vo, Fo); t_extract = time.time() - t
    print(f"    build_poly={t_build:.1f}s  constrain_loop={t_constrain:.1f}s  "
          f"remesh={t_remesh:.1f}s  extract={t_extract:.1f}s  -> V={len(Vo):,}", flush=True)
    return Vo, Fo


print("\n=== unprotected remesh L0->5k (lowest level) ===", flush=True)
te5k = target_edge_for_vertex_count(V0, F0, 5000)
t = time.time(); Vlow, Flow = timed_remesh(V0, F0, [], te5k); print(f"  total {time.time()-t:.1f}s", flush=True)

print("\n=== FPS 64 sources + embed into L0 ===", flush=True)
src = farthest_point_sample(Vlow, 64, seed=0); src_pos = Vlow[src]
t = time.time(); V0e, F0e, sidx = embed_points_in_mesh(V0, F0, src_pos, verbose=False)
print(f"  embed total {time.time()-t:.1f}s -> L0e V={len(V0e):,}", flush=True)

print("\n=== PROTECTED remesh L0e->160k (1 of 5 such levels) ===", flush=True)
te160 = target_edge_for_vertex_count(V0e, F0e, 160000)
t = time.time(); timed_remesh(V0e, F0e, sidx, te160); print(f"  total {time.time()-t:.1f}s", flush=True)
print("\nDONE", flush=True)
