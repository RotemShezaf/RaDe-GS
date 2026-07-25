"""Diagnose subset-decimation slivers on cat0 L0->5k and test an edge-flip fix.

(1) watertight breakdown: boundary vs non-manifold vs winding.
(2) are the <1deg slivers incident to LOCKED source vertices?
(3) does a min-angle-improving edge-flip pass (NO vertex moves -> subset & sources
    preserved) remove them?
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
V0 = np.asarray(m.vertices, np.float64); F0 = np.asarray(m.faces, np.int32)
src_l0 = np.load(ROOT / "sources.npz")["source_l0_indices"].astype(np.int64)


def subset_decimate(target, min_angle, aspect=False):
    mesh = om.TriMesh(points=V0, face_vertex_indices=F0)
    for i in src_l0:
        mesh.set_locked(mesh.vertex_handle(int(i)), True)
    mesh.request_face_normals(); mesh.request_vertex_normals(); mesh.update_normals()
    dec = om.TriMeshDecimater(mesh)
    hq = om.TriMeshModQuadricHandle(); dec.add(hq); dec.module(hq).set_binary(False)
    hr = om.TriMeshModRoundnessHandle(); dec.add(hr); dec.module(hr).set_binary(True)
    dec.module(hr).set_min_angle(min_angle, True)
    if aspect:
        ha = om.TriMeshModAspectRatioHandle(); dec.add(ha); dec.module(ha).set_binary(True)
        dec.module(ha).set_aspect_ratio(15.0)
    hn = om.TriMeshModNormalFlippingHandle(); dec.add(hn); dec.module(hn).set_binary(True)
    dec.initialize(); dec.decimate_to(int(target)); mesh.garbage_collection()
    Vo = np.asarray(mesh.points(), np.float64)
    Fo = np.asarray(mesh.face_vertex_indices(), np.int64)
    _, to0 = cKDTree(V0).query(Vo, k=1)
    return Vo, Fo, to0


def edge_breakdown(V, F):
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uq, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum()), int((c > 2).sum())   # boundary, non-manifold


def min_angles(V, F):
    return np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(axis=1)


def delaunay_edge_flip(V, F, max_passes=6, ang_floor=12.0, verbose=True):
    """Min-angle-improving extrinsic edge flips. Vertices are NEVER moved, so a
    vertex-subset stays a subset and locked sources stay exact. Only flips edges
    whose worse incident triangle is below ``ang_floor`` and only when the flip
    raises the local min angle and does not fold the surface / duplicate an edge.
    """
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64).copy()

    def tri_min_angle(a, b, c):
        # min interior angle of triangle (a,b,c) given vertex coords
        u = np.stack([b - a, c - b, a - c]); v = np.stack([c - a, a - b, b - c])
        # angles at a,b,c
        def ang(p, q):
            cs = (p * q).sum(-1) / (np.linalg.norm(p, axis=-1) * np.linalg.norm(q, axis=-1) + 1e-30)
            return np.degrees(np.arccos(np.clip(cs, -1, 1)))
        aa = ang(b - a, c - a); ab = ang(a - b, c - b); ac = ang(a - c, b - c)
        return np.minimum.reduce([aa, ab, ac])

    for it in range(max_passes):
        # edge -> incident faces
        edges = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        fidx = np.repeat(np.arange(len(F)), 3)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges, fidx = edges[order], fidx[order]
        # group identical edges
        same = np.all(edges[1:] == edges[:-1], axis=1)
        starts = np.where(~np.concatenate([[True], same]))[0]
        flips = 0
        existing = set(map(tuple, edges.tolist()))
        used_faces = np.zeros(len(F), bool)
        for s in starts:
            grp = []
            j = s
            while j < len(edges) and np.all(edges[j] == edges[s]):
                grp.append(fidx[j]); j += 1
            if len(grp) != 2:
                continue
            f1, f2 = grp
            if used_faces[f1] or used_faces[f2]:
                continue
            a, b = edges[s]
            c = [x for x in F[f1] if x not in (a, b)]
            d = [x for x in F[f2] if x not in (a, b)]
            if len(c) != 1 or len(d) != 1:
                continue
            c, d = c[0], d[0]
            if tuple(sorted((c, d))) in existing:   # flip would duplicate an edge
                continue
            # current min angle of the two triangles
            cur = min(tri_min_angle(V[a], V[b], V[c]), tri_min_angle(V[a], V[b], V[d]))
            if cur >= ang_floor:
                continue
            new = min(tri_min_angle(V[c], V[d], V[a]), tri_min_angle(V[c], V[d], V[b]))
            if new <= cur + 1e-6:
                continue
            # foldover guard: new normals must agree with old average normal
            n_old = np.cross(V[b] - V[a], V[c] - V[a]) + np.cross(V[a] - V[b], V[d] - V[b])
            n1 = np.cross(V[d] - V[c], V[a] - V[c]); n2 = np.cross(V[b] - V[c], V[d] - V[c])
            if np.dot(n1, n_old) <= 0 or np.dot(n2, n_old) <= 0:
                continue
            # perform flip: replace edge (a,b) with (c,d)
            F[f1] = [c, d, a]; F[f2] = [d, c, b]
            used_faces[f1] = used_faces[f2] = True
            existing.add(tuple(sorted((c, d))))
            flips += 1
        if verbose:
            ang = min_angles(V, F)
            print(f"  flip pass {it}: {flips} flips | min_ang={ang.min():.3f} "
                  f"<1deg={(ang<1).mean()*100:.3f}% <10deg={(ang<10).mean()*100:.2f}%")
        if flips == 0:
            break
    return F


for cfg in [("min5", 5.0, False), ("min10", 10.0, False), ("min10+aspect", 10.0, True)]:
    name, ma, asp = cfg
    Vo, Fo, to0 = subset_decimate(5000, ma, asp)
    bnd, nonm = edge_breakdown(Vo, Fo)
    ang = min_angles(Vo, Fo)
    # slivers near locked sources?
    src_local = np.array([np.where(to0 == s)[0][0] for s in src_l0 if (to0 == s).any()])
    sliver_faces = np.where(ang < 1.0)[0]
    src_set = set(src_local.tolist())
    near = sum(bool(set(Fo[f].tolist()) & src_set) for f in sliver_faces)
    print(f"\n=== cfg {name}: V={len(Vo)} F={len(Fo)} ===")
    print(f"  boundary_edges={bnd} nonmanifold_edges={nonm}  min_ang={ang.min():.3f} "
          f"<1deg={(ang<1).mean()*100:.3f}% <10deg={(ang<10).mean()*100:.2f}%")
    print(f"  sub-1deg slivers: {len(sliver_faces)} total, {near} incident to a locked source")
    if name == "min10":
        print("  -- edge-flip cleanup on this mesh --")
        Ff = delaunay_edge_flip(Vo, Fo)
        # subset/source preserved (no vertex moves) — verify counts unchanged
        print(f"  after flip: F={len(Ff)} (verts unchanged={len(Vo)})")
print("\nDONE")
