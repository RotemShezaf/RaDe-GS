"""Bottom-up ω=0 rebuild of each level's vertices ON L0 (user algo 2026-06-18).

Per family (high & low, separately), starting from the COARSEST level:
  * coarsest: snap its vertices to the closest L0 VERTEX (L0 is dense).
  * each finer level: ω=0 (interpolating) butterfly subdivision of the previous
    rebuilt level (prev vertices stay byte-fixed, new midpoints appended) ->
    project ONLY the new midpoints onto the L0 SURFACE (plain closest point) ->
    pin sources -> fold-fix (snap fold-causing verts to closest L0 vertex, iterate;
    then revert-to-reference fallback => guaranteed 0 folds).
Sources are pinned byte-exact throughout. L0 is never modified. Geodesic stays
barycentric (vertices on the L0 surface).

Overwrites <level>/mesh.ply + normals.npz in place, backing up mesh.orig.ply /
normals.orig.npz ONCE. Skips levels that already have mesh.orig.ply.

Usage: python -m GenerateData.tosca_mesh._rebuild_onL0 <shape> [--save]
"""
import json, sys, shutil, os
import numpy as np
import trimesh
from pathlib import Path
from collections import defaultdict
from scipy.spatial import cKDTree
from GenerateData.utils.mesh_subdivision import butterfly_subdivide
from GenerateData.tosca_mesh._snap_levels_to_L0 import (
    face_normals, min_angles_deg, geometric_vertex_normals, topology_report)


class L0Projector:
    """CGAL AABB tree over L0 facets, built ONCE; closest-surface-point queries."""
    def __init__(self, V0, F0):
        from CGAL.CGAL_Kernel import Point_3
        from CGAL.CGAL_AABB_tree import AABB_tree_Polyhedron_3_Facet_handle
        from GenerateData.tools.protected_remesh_embedded import build_polyhedron
        self._P3 = Point_3
        # Keep the polyhedron alive — the AABB tree holds facet handles into it;
        # if it is garbage-collected the tree dangles and queries SEGFAULT.
        self._P = build_polyhedron(np.asarray(V0, np.float64), np.asarray(F0, np.int64))
        self.tree = AABB_tree_Polyhedron_3_Facet_handle(self._P.facets())
        self.tree.accelerate_distance_queries()

    def project(self, pts):
        out = np.empty((len(pts), 3), np.float64)
        for i, q in enumerate(pts):
            p, _ = self.tree.closest_point_and_primitive(
                self._P3(float(q[0]), float(q[1]), float(q[2])))
            out[i] = (p.x(), p.y(), p.z())
        return out


def _vert_adj_csr(F, n):
    """Vertex->neighbor-vertices in CSR (indptr, indices). Duplicates allowed
    (callers dedup); avoids an expensive unique on multi-million-edge meshes."""
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]],
                        F[:, [1, 0]], F[:, [2, 1]], F[:, [0, 2]]])
    src = E[:, 0].astype(np.int64); dst = E[:, 1].astype(np.int64)
    order = np.argsort(src, kind="stable")
    indices = dst[order]
    indptr = np.zeros(n + 1, np.int64); indptr[1:] = np.cumsum(np.bincount(src, minlength=n))
    return indptr, indices


def _vert_faces_csr(f, n):
    """Vertex->incident-face indices in CSR (indptr, indices)."""
    nf = len(f)
    fv = f.ravel(); fid = np.repeat(np.arange(nf, dtype=np.int64), 3)
    order = np.argsort(fv, kind="stable")
    indices = fid[order]
    indptr = np.zeros(n + 1, np.int64); indptr[1:] = np.cumsum(np.bincount(fv, minlength=n))
    return indptr, indices


def _surface_reproject_phase(v, f, desired, V0, F0, FN0, cen_tree, pinmask, bad_fn,
                             K=48, ntry=8, iters=4):
    """Re-project folded (non-source) verts onto the nearest L0 face whose normal AGREES
    with the local target normal — the fold is a midpoint that projected to the WRONG
    SHEET of a thin feature, so a consistent-normal face is the correct sheet. Keeps the
    vertex exactly ON the L0 SURFACE (geodesic stays barycentric-exact) and fold-free,
    instead of snapping to a discrete L0 vertex or reverting OFF the surface. Accept a
    move only if it does not increase that vertex's incident fold count. Ported from
    `_snap_levels_to_L0.snap_surface_normal_consistent` but targeted at folded verts.
    Returns (v, n_reprojected)."""
    n = len(v)
    vf_indptr, vf_indices = _vert_faces_csr(f, n)

    def inc_fold(vi, pos):
        inc = vf_indices[vf_indptr[vi]:vf_indptr[vi + 1]]
        old = v[vi].copy(); v[vi] = pos
        tv = v[f[inc]]
        nr = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        a2 = np.linalg.norm(nr, axis=1)
        fn = nr / np.clip(a2[:, None], 1e-20, None)
        cnt = int(((fn * desired[inc]).sum(1) < 0).sum() + (a2 < 1e-9).sum())
        v[vi] = old
        return cnt, inc

    moved_total = 0
    for _ in range(iters):
        bad = bad_fn(v)
        if not bad.any():
            break
        badv = np.unique(f[bad]); badv = badv[~pinmask[badv]]
        if len(badv) == 0:
            break
        moved = 0
        for vi in badv:
            cur, inc = inc_fold(vi, v[vi])
            if cur == 0:
                continue
            tn = desired[inc].mean(0)
            nn = np.linalg.norm(tn)
            if nn < 1e-12:
                continue
            tn = tn / nn
            cand = np.atleast_1d(cen_tree.query(v[vi], k=K)[1])
            okf = cand[(FN0[cand] * tn).sum(1) > 0]            # consistent-normal faces
            if len(okf) == 0:
                continue
            tris = V0[F0[okf]]
            cp = trimesh.triangles.closest_point(tris, np.repeat(v[vi][None], len(okf), 0))
            order = np.argsort(np.linalg.norm(cp - v[vi], axis=1))
            for j in order[:ntry]:                             # nearest consistent faces
                new, _ = inc_fold(vi, cp[j])
                if new < cur:
                    v[vi] = cp[j]; moved += 1; break
        moved_total += moved
        if moved == 0:
            break
    return v, moved_total


def _bfs_minimax_middle(seeds, l0_indptr, l0_indices, l0_deg, masks, cap, max_visited):
    """L0 vertex minimizing the MAX hop-distance to all seed L0 vertices (the BFS
    'middle'): a synchronized multi-source BFS — all seeds expand one ring per step —
    and the FIRST L0 vertex reached by EVERY seed is exactly the minimax minimizer
    (its max-over-seeds distance == the current ring). Tie-broken by lowest L0 degree
    then index. Returns -1 if the fronts don't all meet within ``cap`` hops or more than
    ``max_visited`` vertices are touched. ``masks`` is a scratch dict reused across calls."""
    seeds = list(dict.fromkeys(int(s) for s in seeds))
    ns = len(seeds)
    if ns == 0:
        return -1
    if ns == 1:
        return seeds[0]
    full = (1 << ns) - 1
    masks.clear()
    frontiers = []
    for i, s in enumerate(seeds):
        masks[s] = masks.get(s, 0) | (1 << i)
        frontiers.append([s])
    hits = [c for c, m in masks.items() if m == full]      # a seed already covers all
    if hits:
        return min(hits, key=lambda c: (int(l0_deg[c]), c))
    for _ in range(cap):
        for i in range(ns):
            bit = 1 << i
            nf = []
            for u in frontiers[i]:
                for k in range(int(l0_indptr[u]), int(l0_indptr[u + 1])):
                    w = int(l0_indices[k])
                    mw = masks.get(w, 0)
                    if not (mw & bit):
                        masks[w] = mw | bit
                        nf.append(w)
            frontiers[i] = nf
        hits = [c for c, m in masks.items() if m == full]
        if hits:                                            # earliest ring => minimax
            return min(hits, key=lambda c: (int(l0_deg[c]), c))
        if len(masks) > max_visited:
            return -1
    return -1


def _bfs_middle_phase(v, v_revert, f, desired, V0, kdt_v, pinmask,
                      l0_indptr, l0_indices, bad_fn, cap, max_visited):
    """Relocate residual fold-causers + collision-losers onto the BFS-middle L0 vertex
    of their mesh 1-ring neighbors' L0 counterparts. Accept a placement ONLY if it
    introduces no fold/degenerate incident face AND lands on an UNUSED L0 vertex; else
    leave the vertex for the existing collision resolution / revert. Returns (v, l0map).
    """
    n = len(v)
    EPS = 1e-9
    m_indptr, m_indices = _vert_adj_csr(f, n)              # mesh 1-ring
    vf_indptr, vf_indices = _vert_faces_csr(f, n)          # incident faces
    l0_deg = (l0_indptr[1:] - l0_indptr[:-1]).astype(np.int64)
    # l0map: which mesh verts currently sit EXACTLY on an L0 vertex (placed there)
    d0, i0 = kdt_v.query(v)
    l0map = np.where(d0 <= EPS, i0, -1).astype(np.int64)
    used = set(int(p) for p in l0map[l0map >= 0])
    # problem set = fold-causers ∪ collision-losers (farther of verts on the same L0 vertex)
    bad_faces = bad_fn(v)
    fold_verts = np.unique(f[bad_faces]) if bad_faces.any() else np.empty(0, np.int64)
    fold_verts = fold_verts[~pinmask[fold_verts]]
    groups = defaultdict(list)
    for vi in np.where(l0map >= 0)[0]:
        if not pinmask[vi]:
            groups[int(l0map[vi])].append(int(vi))
    coll_losers = []
    for p, members in groups.items():
        if len(members) > 1:                               # keep nearest, relocate rest
            members.sort(key=lambda vi: float(((v_revert[vi] - V0[p]) ** 2).sum()))
            coll_losers.extend(members[1:])
    problem = list(dict.fromkeys([int(x) for x in fold_verts] + coll_losers))
    masks = {}
    dbg = {"problem": len(problem), "fold": len(fold_verts), "coll": len(coll_losers),
           "placed": 0, "rej_nomid": 0, "rej_used": 0, "rej_fold": 0, "no_nbr": 0}
    for vi in problem:
        if pinmask[vi]:
            continue
        nbrs = np.unique(m_indices[m_indptr[vi]:m_indptr[vi + 1]])
        nbrs = nbrs[nbrs != vi]
        if len(nbrs) == 0:
            dbg["no_nbr"] += 1
            continue
        seeds = kdt_v.query(v[nbrs])[1]                    # neighbors' L0 counterparts
        mid = _bfs_minimax_middle(seeds, l0_indptr, l0_indices, l0_deg,
                                  masks, cap, max_visited)
        if mid < 0:
            dbg["rej_nomid"] += 1
            continue
        if mid in used:
            dbg["rej_used"] += 1
            continue
        inc = vf_indices[vf_indptr[vi]:vf_indptr[vi + 1]]
        old = v[vi].copy(); v[vi] = V0[mid]
        tv = v[f[inc]]
        nrm = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        a2 = np.linalg.norm(nrm, axis=1)
        fn = nrm / np.clip(a2[:, None], 1e-20, None)
        ok = (not ((fn * desired[inc]).sum(1) < 0).any()) and bool((a2 > 1e-9).all())
        if ok:
            l0map[vi] = mid; used.add(int(mid)); dbg["placed"] += 1
        else:
            v[vi] = old; dbg["rej_fold"] += 1
    if os.environ.get("BFS_DEBUG"):
        print(f"    [bfs] {dbg}", flush=True)
    return v, l0map


def _fold_fix(v_start, v_revert, f, desired, new_idx, V0, kdt_v, proj, pin_idx,
              l0_indptr, l0_indices, vsnap_iters=8, revert_iters=30,
              use_bfs_middle=True, bfs_cap=6, bfs_max_visited=4000,
              F0=None, FN0=None, cen_tree=None, use_surf_reproj=True,
              use_smooth_revert=True, smooth_iters=20):
    """Project new midpoints of v_start, then guarantee 0 folds vs ``desired`` via, in
    order: (0) normal-consistent SURFACE re-projection of folded verts (keeps them on
    L0); (1) snap fold-causers to the closest L0 vertex; (2) BFS-middle relocation;
    (3) 1-ring collision resolution; (4) SMOOTH-revert (set still-folded verts to the
    L0-projection of their 1-ring neighbor mean — stays ON L0); (5) revert remaining to
    ``v_revert`` (fold-free, off-L0 backstop). Returns (v, n_reverted, residual_folds)
    where n_reverted counts ONLY the off-L0 phase-5 backstop."""
    n = len(v_start)
    pinmask = np.zeros(n, bool)
    if len(pin_idx):
        pinmask[pin_idx] = True

    def _bad(v):
        tv = v[f]
        area2 = np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
        folded = (face_normals(v, f) * desired).sum(1) < 0
        degen = area2 < 1e-9
        return folded | degen

    v = v_start.copy()
    if len(new_idx):
        v[new_idx] = proj.project(v_start[new_idx])
    # phase 0: normal-consistent SURFACE re-projection — fixes folded midpoints that
    # projected to the WRONG SHEET of a thin feature, keeping them ON the L0 surface
    # (geodesic stays exact) instead of vertex-snapping / reverting off-surface.
    if use_surf_reproj and FN0 is not None and cen_tree is not None:
        v, _ = _surface_reproject_phase(v, f, desired, V0, F0, FN0, cen_tree,
                                        pinmask, _bad)
    # phase 1: snap fold-causing verts to the closest L0 vertex; track which L0 idx
    l0map = np.full(n, -1, np.int64)
    for _ in range(vsnap_iters):
        folded = (face_normals(v, f) * desired).sum(1) < 0
        if not folded.any():
            break
        badv = np.unique(f[folded]); badv = badv[~pinmask[badv]]
        if len(badv) == 0:
            break
        idx = kdt_v.query(v[badv])[1]
        v[badv] = V0[idx]; l0map[badv] = idx

    # phase 2: BFS-MIDDLE — relocate residual fold-causers + collision-losers onto the
    # L0 vertex that is the minimax BFS middle of their mesh 1-ring neighbors' L0
    # counterparts (no-fold + unused-vertex only). Refines phase 1's crude closest-L0
    # snap so fewer verts need the phase-4 off-L0 revert.
    if use_bfs_middle:
        v, l0map = _bfs_middle_phase(v, v_revert, f, desired, V0, kdt_v, pinmask,
                                     l0_indptr, l0_indices, _bad, bfs_cap, bfs_max_visited)

    # phase 3: COLLISION RESOLUTION — two mesh verts on the SAME L0 vertex get
    # reassigned to distinct vertices of C = {that L0 vertex} ∪ its L0 neighbors,
    # choosing the placement with no fold/degenerate + lowest local roughness.
    groups = defaultdict(list)
    for vi in np.where(l0map >= 0)[0]:
        if not pinmask[vi]:
            groups[int(l0map[vi])].append(int(vi))
    collisions = {p: m for p, m in groups.items() if len(m) > 1}
    if collisions:
        vf_indptr, vf_indices = _vert_faces_csr(f, n)
        for p, members in collisions.items():
            cand = [p] + l0_indices[l0_indptr[p]:l0_indptr[p + 1]].tolist()
            used = set()
            for vi in members:
                inc = vf_indices[vf_indptr[vi]:vf_indptr[vi + 1]]
                best_c, best_r = None, None
                for c in cand:
                    if c in used:
                        continue
                    old = v[vi].copy(); v[vi] = V0[c]
                    tv = v[f[inc]]
                    nrm = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
                    a2 = np.linalg.norm(nrm, axis=1)
                    fn = nrm / np.clip(a2[:, None], 1e-20, None)
                    ok = (not ((fn * desired[inc]).sum(1) < 0).any()) and bool((a2 > 1e-9).all())
                    if ok:                                    # roughness = umbrella vs ring
                        nbr = np.unique(f[inc])
                        r = float(np.linalg.norm(V0[c] - v[nbr].mean(0)))
                        if best_r is None or r < best_r:
                            best_r, best_c = r, c
                    v[vi] = old
                if best_c is not None:
                    v[vi] = V0[best_c]; used.add(best_c); l0map[vi] = best_c

    # phase 4: SMOOTH-revert — set still-folded (non-source) verts to the L0-projection of
    # their mesh 1-ring neighbor mean (a Laplacian smooth onto the surface), keeping them ON
    # L0 instead of off-surface. Iterate (neighbors update each pass).
    if use_smooth_revert:
        sm_indptr, sm_indices = _vert_adj_csr(f, n)
        for _ in range(smooth_iters):
            bad = _bad(v)
            if not bad.any():
                break
            badv = np.unique(f[bad]); badv = badv[~pinmask[badv]]
            if len(badv) == 0:
                break
            means = np.empty((len(badv), 3), np.float64)
            for k, vi in enumerate(badv):
                nb = np.unique(sm_indices[sm_indptr[vi]:sm_indptr[vi + 1]])
                nb = nb[nb != vi]
                means[k] = v[nb].mean(0) if len(nb) else v[vi]
            v[badv] = proj.project(means)                  # neighbor centroid -> ON L0 surface

    # phase 5: backstop — revert anything STILL folded to the fold-free reference (off-L0)
    # to GUARANTEE 0 folds. Only these count as off-L0 ``reverted``.
    reverted = 0
    for _ in range(revert_iters):
        bad = _bad(v)
        if not bad.any():
            break
        badv = np.unique(f[bad]); badv = badv[~pinmask[badv]]
        if len(badv) == 0:
            break
        v[badv] = v_revert[badv]; reverted += len(badv)
    residual = int(_bad(v).sum())
    return v, reverted, residual


def _record(out, r, V, F, src_local, src_pos, reverted, folds, fam_name, mode, ROOT, SAVE):
    ld = ROOT / r["dir"]
    topo = topology_report(V, F)
    ang = min_angles_deg(V, F)
    src_err = float(np.abs(V[src_local] - src_pos).max()) if len(src_local) else 0.0
    is_clean = (folds == 0 and topo["nonmanifold_edges"] == 0
                and topo["degenerate_faces"] == 0 and topo["duplicate_faces"] == 0
                and src_err < 1e-9)
    written = False
    if is_clean and SAVE:
        VN = geometric_vertex_normals(V, F)
        if not (ld / "mesh.orig.ply").exists():
            shutil.copy(ld / "mesh.ply", ld / "mesh.orig.ply")
        if not (ld / "normals.orig.npz").exists():
            shutil.copy(ld / "normals.npz", ld / "normals.orig.npz")
        trimesh.Trimesh(V, F, vertex_normals=VN, process=False).export(str(ld / "mesh.ply"))
        np.savez_compressed(ld / "normals.npz", normals=VN.astype(np.float32))
        written = True
    out["levels"].append({
        "level": r["level"], "family": fam_name, "mode": mode, "verts": int(len(V)),
        "folds": int(folds), "nonmanifold": topo["nonmanifold_edges"],
        "degenerate": topo["degenerate_faces"], "duplicate": topo["duplicate_faces"],
        "boundary": topo["boundary_edges"], "min_angle": float(ang.min()),
        "reverted": int(reverted), "src_err": src_err,
        "is_clean": bool(is_clean), "written": bool(written)})
    tag = "WRITTEN" if written else ("CLEAN" if is_clean else "*** NOT CLEAN ***")
    print(f"L{r['level']:<3}{len(V):>9,} {fam_name:<4}{mode:<7} | folds {folds:>3} "
          f"nm {topo['nonmanifold_edges']} degen {topo['degenerate_faces']} "
          f"dup {topo['duplicate_faces']} minang {ang.min():.3f} | "
          f"reverted {reverted:>5} src_err {src_err:.0e} | {tag}", flush=True)


def _orig_path(ld):
    return str(ld / ("mesh.orig.ply" if (ld / "mesh.orig.ply").exists() else "mesh.ply"))


def iter_rebuilt(ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0_indptr, l0_indices,
                 use_bfs_middle=True, use_surf_reproj=True, use_smooth_revert=True):
    """Yield (r, V_rebuilt, F, src_local, reverted, folds, mode, fam_name) per non-L0
    level (bottom-up, per family). Pure compute — no saving."""
    FN0 = face_normals(V0, F0)                              # L0 face normals (reproject)
    cen_tree = cKDTree(V0[F0].mean(1))                      # L0 face centroids (reproject)
    fams = {}
    for r in levels:
        if r["level"] == 0:
            continue
        fams.setdefault(r.get("family", "low"), []).append(r)
    for fam in fams.values():
        fam.sort(key=lambda r: r["n_verts"])
    for fam_name, fam_levels in fams.items():
        r0 = fam_levels[0]; ld0 = ROOT / r0["dir"]
        m = trimesh.load(_orig_path(ld0), process=False)
        Vc = np.asarray(m.vertices, np.float64); Fc = np.asarray(m.faces, np.int64)
        src_local = np.load(ld0 / "source_map.npz")["source_local"].astype(np.int64)
        Vc_snap = V0[kdt_v.query(Vc)[1]]
        Vc_snap[src_local] = src_pos
        desired_c = face_normals(Vc, Fc)
        prev_V, rev0, folds0 = _fold_fix(Vc_snap, Vc, Fc, desired_c, np.empty(0, np.int64),
                                         V0, kdt_v, proj, src_local, l0_indptr, l0_indices,
                                         use_bfs_middle=use_bfs_middle, F0=F0, FN0=FN0,
                                         cen_tree=cen_tree, use_surf_reproj=use_surf_reproj,
                                         use_smooth_revert=use_smooth_revert)
        prev_V[src_local] = src_pos
        prev_F = Fc
        yield r0, prev_V, prev_F, src_local, rev0, folds0, "vsnap", fam_name
        for r in fam_levels[1:]:
            n_old = len(prev_V)
            v, f = butterfly_subdivide(prev_V, prev_F, 1, omega=0.0)
            v = np.asarray(v, np.float64); f = np.asarray(f, np.int64)
            ld = ROOT / r["dir"]
            me = trimesh.load(_orig_path(ld), process=False)
            if len(v) != len(me.vertices) or len(f) != len(me.faces):
                print(f"  L{r['level']} ABORT count: {len(v)}/{len(f)} != "
                      f"{len(me.vertices)}/{len(me.faces)}", flush=True)
                prev_V, prev_F = v, f
                continue
            v[src_local] = src_pos
            new_idx = np.arange(n_old, len(v))
            desired = face_normals(v, f)
            v_fix, rev, folds = _fold_fix(v, v, f, desired, new_idx, V0, kdt_v, proj,
                                          src_local, l0_indptr, l0_indices,
                                          use_bfs_middle=use_bfs_middle, F0=F0, FN0=FN0,
                                          cen_tree=cen_tree, use_surf_reproj=use_surf_reproj,
                                          use_smooth_revert=use_smooth_revert)
            v_fix[src_local] = src_pos
            yield r, v_fix, f, src_local, rev, folds, "subdiv", fam_name
            prev_V, prev_F = v_fix, f


def iter_perlevel_surfproj(ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0_indptr,
                           l0_indices, use_bfs_middle=True, use_surf_reproj=True,
                           use_smooth_revert=True):
    """ALTERNATIVE to the bottom-up rebuild: project EACH level's ORIGINAL mesh
    (`mesh.orig.ply`) onto the L0 SURFACE INDEPENDENTLY — no ω=0 subdivision, no
    cascading. Every vertex → closest L0 surface point; original connectivity kept;
    sources pinned byte-exact; then `_fold_fix` (normal-consistent surface re-projection
    of folded verts → revert remaining to the ORIGINAL smooth mesh). Keeps the original
    ω=0.4 smoothness while landing on L0. Same yield signature as `iter_rebuilt`."""
    FN0 = face_normals(V0, F0)
    cen_tree = cKDTree(V0[F0].mean(1))
    for r in levels:
        if r["level"] == 0:
            continue
        ld = ROOT / r["dir"]
        fam_name = r.get("family", "low")
        m = trimesh.load(_orig_path(ld), process=False)
        V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
        src_local = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)
        Vp = proj.project(V)                               # ALL verts -> L0 surface
        Vp[src_local] = src_pos
        desired = face_normals(V, F)                       # target = original (smooth) mesh
        Vf, rev, folds = _fold_fix(Vp, V, F, desired, np.empty(0, np.int64), V0, kdt_v,
                                   proj, src_local, l0_indptr, l0_indices,
                                   use_bfs_middle=use_bfs_middle, F0=F0, FN0=FN0,
                                   cen_tree=cen_tree, use_surf_reproj=use_surf_reproj,
                                   use_smooth_revert=use_smooth_revert)
        Vf[src_local] = src_pos
        yield r, Vf, F, src_local, rev, folds, "surfprj", fam_name


def load_shape_L0(SHAPE):
    """Load L0 + build the kdtree/projector/sources reused across levels."""
    ROOT = Path("TrainData/TOSCA/mesh_multilevel") / SHAPE
    man = json.loads((ROOT / "manifest.json").read_text())
    levels = man["levels"]
    m0 = trimesh.load(str(ROOT / levels[0]["dir"] / "mesh.ply"), process=False)
    V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
    kdt_v = cKDTree(V0)
    proj = L0Projector(V0, F0)
    l0_indptr, l0_indices = _vert_adj_csr(F0, len(V0))      # L0 vertex 1-ring (for C)
    src_pos = np.asarray(np.load(ROOT / "sources.npz")["source_positions"], np.float64)
    return ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0_indptr, l0_indices


def main():
    SHAPE = sys.argv[1]
    SAVE = "--save" in sys.argv[2:]
    USE_BFS = "--no_bfs_middle" not in sys.argv[2:]          # BFS-middle is on by default
    USE_REPROJ = "--no_surf_reproj" not in sys.argv[2:]      # surface re-projection on by default
    PER_LEVEL = "--bottom_up" not in sys.argv[2:]            # per-level surface projection is DEFAULT;
    #                                                          --bottom_up = old ω=0 bottom-up rebuild
    USE_SMOOTH = "--no_smooth_revert" not in sys.argv[2:]    # smooth-revert (neighbor-mean->L0) on by default
    ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0i, l0j = load_shape_L0(SHAPE)
    out = {"shape": SHAPE, "bfs_middle": bool(USE_BFS), "surf_reproj": bool(USE_REPROJ),
           "per_level": bool(PER_LEVEL), "smooth_revert": bool(USE_SMOOTH), "levels": []}
    print(f"\n### {SHAPE}  L0={levels[0]['dir']} ({len(V0):,} v)  bfs_middle={USE_BFS} "
          f"surf_reproj={USE_REPROJ} per_level={PER_LEVEL} smooth_revert={USE_SMOOTH}")
    it = (iter_perlevel_surfproj if PER_LEVEL else iter_rebuilt)(
            ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0i, l0j,
            use_bfs_middle=USE_BFS, use_surf_reproj=USE_REPROJ, use_smooth_revert=USE_SMOOTH)
    for r, V, F, sl, rev, folds, mode, fam in it:
        _record(out, r, V, F, sl, src_pos, rev, folds, fam, mode, ROOT, SAVE)
    done = [l for l in out["levels"] if "error" not in l]
    out["all_clean"] = bool(done) and all(l["is_clean"] for l in done)
    (ROOT / "rebuild_onL0.json").write_text(json.dumps(out, indent=2))
    print(f"[done] {SHAPE} all_clean={out['all_clean']} -> {ROOT/'rebuild_onL0.json'}")


if __name__ == "__main__":
    main()
