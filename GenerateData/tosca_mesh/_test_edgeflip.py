"""Correct, vectorized Delaunay/min-angle edge-flip + test on cat0 subset.

Edge flips NEVER move vertices -> a vertex-subset stays a subset and locked
sources stay exact. Fixes the winding bug: new faces are oriented to the
original surface normal, and a convex-quad (diagonal-crossing) test prevents
foldovers.
"""
import time
import numpy as np
import trimesh
from pathlib import Path
from scipy.spatial import cKDTree
import openmesh as om


def _interior_edges(F):
    F = np.asarray(F, np.int64)
    nf = len(F)
    e = np.concatenate([F[:, [1, 2]], F[:, [2, 0]], F[:, [0, 1]]], axis=0)
    apex = np.concatenate([F[:, 0], F[:, 1], F[:, 2]])
    fid = np.tile(np.arange(nf), 3)
    key = np.sort(e, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, apex, fid = key[order], apex[order], fid[order]
    same = np.all(key[1:] == key[:-1], axis=1)
    grp_start = np.concatenate([[0], np.where(~same)[0] + 1])
    grp_len = np.diff(np.concatenate([grp_start, [len(key)]]))
    interior = grp_start[grp_len == 2]
    return (key[interior, 0], key[interior, 1], apex[interior], apex[interior + 1],
            fid[interior], fid[interior + 1])


def _angle_at(P, Q, R):
    u = Q - P; v = R - P
    cs = (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + 1e-30)
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


def _tri_min_angle(A, B, C):
    return np.minimum.reduce([_angle_at(A, B, C), _angle_at(B, A, C), _angle_at(C, A, B)])


def delaunay_edge_flip(V, F, passes=10, min_gain=0.5, verbose=True):
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64).copy()
    for it in range(passes):
        a, b, c, d, f1, f2 = _interior_edges(F)
        A, B, C, D = V[a], V[b], V[c], V[d]
        # original per-face normals (true winding) -> local surface normal
        P1 = V[F[f1]]; P2 = V[F[f2]]
        n_avg = (np.cross(P1[:, 1] - P1[:, 0], P1[:, 2] - P1[:, 0])
                 + np.cross(P2[:, 1] - P2[:, 0], P2[:, 2] - P2[:, 0]))
        nn = n_avg / (np.linalg.norm(n_avg, axis=1, keepdims=True) + 1e-30)
        # min-angle improvement of the pair (vertex sets {a,c,d},{b,c,d})
        cur = np.minimum(_tri_min_angle(A, B, C), _tri_min_angle(A, B, D))
        new = np.minimum(_tri_min_angle(A, C, D), _tri_min_angle(B, C, D))
        cand = (new - cur) > min_gain
        # convex-quad test: in the local tangent plane the diagonals a-b and c-d
        # must cross (else the flip folds / overlaps).
        ref = np.zeros((len(a), 3)); ref[:, 0] = 1.0
        flip_ref = np.abs((nn * ref).sum(1)) > 0.9
        ref[flip_ref] = [0, 1.0, 0]
        e1 = ref - (ref * nn).sum(1, keepdims=True) * nn
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-30
        e2 = np.cross(nn, e1)

        def proj(Pp):
            return np.stack([(Pp * e1).sum(1), (Pp * e2).sum(1)], 1)
        a2, b2, c2, d2 = proj(A), proj(B), proj(C), proj(D)

        def cr(o, p, q):
            return (p[:, 0] - o[:, 0]) * (q[:, 1] - o[:, 1]) - (p[:, 1] - o[:, 1]) * (q[:, 0] - o[:, 0])
        crosses = (cr(c2, d2, a2) * cr(c2, d2, b2) < 0) & (cr(a2, b2, c2) * cr(a2, b2, d2) < 0)
        cand &= crosses
        # duplicate-edge guard
        if cand.any():
            existing = set(map(tuple, np.sort(np.concatenate(
                [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1).tolist()))
            cd = np.sort(np.stack([c, d], 1), axis=1)
            cand &= ~np.array([tuple(x) in existing for x in cd.tolist()])
        idx = np.where(cand)[0]
        if len(idx) == 0:
            if verbose:
                ang = _tri_min_angle(V[F[:, 0]], V[F[:, 1]], V[F[:, 2]])
                print(f"  pass {it}: 0 flips | min={ang.min():.3f} "
                      f"<1={(ang<1).mean()*100:.3f}% <10={(ang<10).mean()*100:.2f}%")
            break
        gain = (new - cur)
        idx = idx[np.argsort(-gain[idx])]
        used = np.zeros(len(F), bool); flips = 0
        # LIVE edge set: only a-b -> c-d changes per flip; checking c-d against the
        # live set prevents two same-pass flips creating a duplicate (non-manifold) edge.
        live = set(map(tuple, np.sort(np.concatenate(
            [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1).tolist()))
        for k in idx:
            ff1, ff2 = f1[k], f2[k]
            if used[ff1] or used[ff2]:
                continue
            cd = (int(min(c[k], d[k])), int(max(c[k], d[k])))
            if cd in live:                       # would duplicate an edge -> skip
                continue
            ab = (int(min(a[k], b[k])), int(max(a[k], b[k])))
            # new faces {a,c,d} and {b,c,d}, oriented to the local normal nn[k]
            t1 = np.array([a[k], c[k], d[k]]); t2 = np.array([b[k], d[k], c[k]])
            if np.dot(np.cross(V[t1[1]] - V[t1[0]], V[t1[2]] - V[t1[0]]), nn[k]) < 0:
                t1 = t1[::-1]
            if np.dot(np.cross(V[t2[1]] - V[t2[0]], V[t2[2]] - V[t2[0]]), nn[k]) < 0:
                t2 = t2[::-1]
            F[ff1] = t1; F[ff2] = t2
            used[ff1] = used[ff2] = True
            live.discard(ab); live.add(cd)
            flips += 1
        if verbose:
            ang = _tri_min_angle(V[F[:, 0]], V[F[:, 1]], V[F[:, 2]])
            print(f"  pass {it}: {flips} flips | min={ang.min():.3f} "
                  f"<1={(ang<1).mean()*100:.3f}% <10={(ang<10).mean()*100:.2f}%")
    return F


def subset_decimate(V0, F0, target, protected):
    mesh = om.TriMesh(points=V0, face_vertex_indices=F0)
    for i in protected:
        mesh.set_locked(mesh.vertex_handle(int(i)), True)
    mesh.request_face_normals(); mesh.request_vertex_normals(); mesh.update_normals()
    dec = om.TriMeshDecimater(mesh)
    hq = om.TriMeshModQuadricHandle(); dec.add(hq); dec.module(hq).set_binary(False)
    hn = om.TriMeshModNormalFlippingHandle(); dec.add(hn); dec.module(hn).set_binary(True)
    dec.initialize(); dec.decimate_to(int(target)); mesh.garbage_collection()
    Vo = np.asarray(mesh.points(), np.float64); Fo = np.asarray(mesh.face_vertex_indices(), np.int64)
    _, to0 = cKDTree(V0).query(Vo, k=1)
    return Vo, Fo, to0


def _bd(F):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uq, cnt = np.unique(e, axis=0, return_counts=True)
    return int((cnt == 1).sum()), int((cnt > 2).sum())


if __name__ == "__main__":
    # (a) sanity: thin quad sharing the long diagonal -> must flip
    Vq = np.array([[0, 0, 0], [4, 0, 0], [2, 0.3, 0], [2, -0.3, 0]], float)
    Fq = np.array([[0, 1, 2], [1, 0, 3]], np.int64)
    Ff = delaunay_edge_flip(Vq, Fq, passes=3, verbose=False)
    print(f"(a) sanity flip: before={Fq.tolist()} after={Ff.tolist()} "
          f"flipped={not np.array_equal(np.sort(Fq.ravel()), np.sort(Ff.ravel())) or not np.array_equal(Fq,Ff)}")

    ROOT = Path("TrainData/TOSCA/mesh_multilevel/cat0")
    ld = max(ROOT.glob("level_0_v*"), key=lambda p: p.stat().st_mtime)
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    V0 = np.asarray(m.vertices, np.float64); F0 = np.asarray(m.faces, np.int32)
    src_l0 = np.load(ROOT / "sources.npz")["source_l0_indices"].astype(np.int64)
    for target in (5000, 160032):
        Vo, Fo, to0 = subset_decimate(V0, F0, target, src_l0)
        ang0 = _tri_min_angle(Vo[Fo[:, 0]], Vo[Fo[:, 1]], Vo[Fo[:, 2]])
        b0, nm0 = _bd(Fo)
        print(f"\n=== subset {target}: V={len(Vo)} ===")
        print(f"  BEFORE: min={ang0.min():.3f} <1={(ang0<1).mean()*100:.3f}% "
              f"<10={(ang0<10).mean()*100:.2f}% boundary={b0} nonman={nm0}")
        t = time.time()
        Ff = delaunay_edge_flip(Vo, Fo, passes=12)
        angf = _tri_min_angle(Vo[Ff[:, 0]], Vo[Ff[:, 1]], Vo[Ff[:, 2]])
        bf, nmf = _bd(Ff)
        src_local = np.array([np.where(to0 == s)[0][0] for s in src_l0 if (to0 == s).any()])
        src_exact = np.allclose(Vo[src_local], V0[src_l0], atol=1e-12)
        ncomp = len(trimesh.Trimesh(Vo, Ff, process=False).split(only_watertight=False))
        print(f"  AFTER ({time.time()-t:.1f}s): min={angf.min():.3f} <1={(angf<1).mean()*100:.3f}% "
              f"<10={(angf<10).mean()*100:.2f}% boundary={bf} nonman={nmf} comps={ncomp}")
        print(f"  invariants: src_exact={src_exact} boundary_unchanged={b0==bf} nonman_unchanged={nm0==nmf}")
    print("\nDONE")
