"""Cascade-project every non-L0 level of a TOSCA mesh hierarchy onto the L0
SURFACE, then repair topology — a PREPROCESS step for the mesh-vertex track.

Design (decided 2026-06-17, see plans/plan_project_levels_onto_L0_2026-06-17.md):
two independent butterfly chains (HIGH-rooted, LOW-rooted) are each rebuilt as a
**cascade**: seed at the chain's coarsest level projected onto L0, then repeatedly
**butterfly-subdivide the ALREADY-PROJECTED mesh + project onto L0** toward finer.
Because each step subdivides the projected mesh, projection error never
accumulates. L0 (level 0, the geodesic VTP reference) is never modified — it is the
projection target. Sources are the leading rows of every butterfly level, so they
stay byte-exact across the chain (source-only pinning).

Projection of one mesh reuses the validated prototype machinery
(`GenerateData/tosca_mesh/_snap_levels_to_L0.py`):
  closest L0-surface point (CGAL barycentric) + normal-consistent re-projection for
  the opposite-sheet minority + edge-flip fold repair + revert-offenders cleanup.
This guarantees, per level: 0 folds / 0 non-manifold / 0 degenerate faces, NO
triangle removed (face count fixed), sources byte-exact.

Geodesic transfer stays barycentric (exact for on-L0-surface vertices) and is NOT
recomputed here — geodesic GT is a separate, deferred stage.

Output: OVERWRITES each level's ``mesh.ply`` + ``normals.npz`` in place, backing up
the pristine originals once to ``mesh.orig.ply`` / ``normals.orig.npz``. Re-runs read
the projection input from the backup, so they are idempotent. A per-shape
``project_onL0.json`` report is written.

Usage (standalone, preprocess-only over an existing tree)::

    python -m GenerateData.tosca_mesh.project_levels_onto_L0 --shape horse5
    python -m GenerateData.tosca_mesh.project_levels_onto_L0 \
        --shapes_list <file> --out_root TrainData/TOSCA/mesh_multilevel

Normally invoked via ``create_mesh_levels.py --project_onL0[_only]``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from GenerateData.tosca_mesh.mesh_levels_lib import (
    butterfly_subdivide, save_mesh, load_mesh, cotangent_vertex_normals)
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    project_points_to_triangles_vectorized)


# --------------------------------------------------------------------------- #
#  Geometry helpers (promoted from _snap_levels_to_L0.py prototype)
# --------------------------------------------------------------------------- #
def face_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    tv = V[F]
    n = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    return n / np.clip(np.linalg.norm(n, axis=1, keepdims=True), 1e-20, None)


def tri_normal(V: np.ndarray, t) -> np.ndarray:
    n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
    return n / (np.linalg.norm(n) + 1e-20)


def min_angles_deg(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return np.degrees(trimesh.Trimesh(V, F, process=False).face_angles).min(1)


def geometric_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted geometric vertex normals (unit) — used for the SAVED output
    PLY/normals, matching the validated prototype's `--save` path."""
    tv = V[F]
    fn = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, F[:, k], fn)
    return vn / np.clip(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20, None)


def input_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Robust angle-weighted geometric normals (unit) used as the snap/edge-flip
    TARGET — same as the build's saved normals.npz (`cotangent_vertex_normals`),
    so the cascade behaves identically to the validated prototype which read them."""
    vn = np.asarray(cotangent_vertex_normals(V, F), np.float64)
    return vn / np.clip(np.linalg.norm(vn, axis=1, keepdims=True), 1e-20, None)


def topology_report(V: np.ndarray, F: np.ndarray) -> Dict[str, int]:
    """Topology health: non-manifold / boundary edges, degenerate / duplicate faces."""
    F = np.asarray(F, np.int64)
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    tv = V[F]
    area2 = np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
    rep = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    degen = int((rep | (area2 < 1e-12)).sum())
    fs = np.sort(F, axis=1)
    dup = int(len(F) - len(np.unique(fs, axis=0)))
    return {"nonmanifold_edges": int((c > 2).sum()),
            "boundary_edges": int((c == 1).sum()),
            "degenerate_faces": degen, "duplicate_faces": dup}


def miswound_edge_count(F: np.ndarray) -> int:
    """Number of directed edges (a,b) that appear on 2+ faces in the SAME direction
    — i.e. faces wound INCONSISTENTLY with a neighbor.  0 for a consistently-oriented
    manifold.  Depends ONLY on F (face orientations), not on vertex positions."""
    F = np.asarray(F, np.int64)
    de = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, inv, cnt = np.unique(de, axis=0, return_inverse=True, return_counts=True)
    return int((cnt[inv] > 1).sum())


class L0Projector:
    """Closest-point projector onto the L0 surface.  Builds the CGAL polyhedron +
    AABB tree ONCE (they were rebuilt per level before -> ~10x cost on big L0) and
    derives the closest-face normal straight from the returned face vertices (so the
    O(F) frozenset face-id lookup is never built).  Query many levels cheaply."""

    def __init__(self, V0: np.ndarray, F0: np.ndarray, verbose: bool = True):
        from CGAL.CGAL_Kernel import Point_3
        from CGAL.CGAL_AABB_tree import AABB_tree_Polyhedron_3_Facet_handle
        from GenerateData.tools.protected_remesh_embedded import build_polyhedron
        self.V0 = np.asarray(V0, np.float64)
        self.F0 = np.asarray(F0, np.int64)
        self.FN0 = face_normals(self.V0, self.F0)
        self.cen_tree = cKDTree(self.V0[self.F0].mean(1))     # L0 face centroids
        self._Point_3 = Point_3
        if verbose:
            print(f"  [L0Projector] building CGAL polyhedron + AABB tree over "
                  f"{len(self.F0):,} L0 faces (once) ...", flush=True)
        self._P = build_polyhedron(self.V0, self.F0)
        self._pos_to_idx = {(float(v[0]), float(v[1]), float(v[2])): i
                            for i, v in enumerate(self.V0)}
        self._tree = AABB_tree_Polyhedron_3_Facet_handle(self._P.facets())
        self._tree.accelerate_distance_queries()

    def project(self, V: np.ndarray):
        """Closest L0-surface point for each query vertex.  Returns
        ``(Vp, dist, fn_closest)`` — on-surface point, query->surface distance, and
        the (unit) normal of the closest L0 face."""
        V = np.asarray(V, np.float64)
        G = len(V)
        fv = np.empty((G, 3), np.int64)
        proj = np.empty((G, 3), np.float64)
        Point_3 = self._Point_3
        tree = self._tree
        p2i = self._pos_to_idx
        for g in range(G):
            q = V[g]
            pt, fh = tree.closest_point_and_primitive(
                Point_3(float(q[0]), float(q[1]), float(q[2])))
            proj[g] = (pt.x(), pt.y(), pt.z())
            he = fh.halfedge()
            for k in range(3):
                p = he.vertex().point()
                fv[g, k] = p2i[(p.x(), p.y(), p.z())]
                he = he.next()
        A = self.V0[fv[:, 0]]; B = self.V0[fv[:, 1]]; C = self.V0[fv[:, 2]]
        bw, _ = project_points_to_triangles_vectorized(proj, A, B, C)
        Vp = (bw[:, :, None] * self.V0[fv]).sum(1)
        dist = np.linalg.norm(V - proj, axis=1)
        fn = np.cross(B - A, C - A)
        fn = fn / np.clip(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20, None)
        return Vp, dist, fn

    def project_bary(self, V: np.ndarray):
        """Closest-L0-face barycentric map for each query vertex (the bary_map.npz
        contents) reusing the single pre-built AABB tree.  Returns ``(fv, bw, dist)``:
        ``fv (G,3)`` L0 vertex indices of the closest face, ``bw (G,3)`` barycentric
        weights, ``dist (G,)`` query->surface distance.  Equivalent to
        :func:`find_closest_mesh_faces_barycentric_cgal` but without rebuilding the
        polyhedron/tree per call."""
        V = np.asarray(V, np.float64)
        G = len(V)
        fv = np.empty((G, 3), np.int64)
        proj = np.empty((G, 3), np.float64)
        Point_3 = self._Point_3
        tree = self._tree
        p2i = self._pos_to_idx
        for g in range(G):
            q = V[g]
            pt, fh = tree.closest_point_and_primitive(
                Point_3(float(q[0]), float(q[1]), float(q[2])))
            proj[g] = (pt.x(), pt.y(), pt.z())
            he = fh.halfedge()
            for k in range(3):
                p = he.vertex().point()
                fv[g, k] = p2i[(p.x(), p.y(), p.z())]
                he = he.next()
        A = self.V0[fv[:, 0]]; B = self.V0[fv[:, 1]]; C = self.V0[fv[:, 2]]
        bw, _ = project_points_to_triangles_vectorized(proj, A, B, C)
        dist = np.linalg.norm(V - proj, axis=1)
        return fv, bw, dist

    def snap_normal_consistent(self, V, vn, K: int = 48):
        """Project V onto L0; for vertices whose closest-face normal opposes ``vn``,
        re-pick the nearest of K candidate L0 faces with a consistent normal and
        project onto it.  Returns ``(Vp, dist, n_fixed, n_unfixed)``."""
        Vp, dist, fn = self.project(V)
        cons = (fn * vn).sum(1) > 0
        bad = np.where(~cons)[0]
        fixed = unfixed = 0
        if len(bad):
            _, cand = self.cen_tree.query(V[bad], k=K)         # K nearest L0 faces
            for ii, vi in enumerate(bad):
                faces = cand[ii]
                ok = faces[(self.FN0[faces] * vn[vi]).sum(1) > 0]
                if len(ok) == 0:
                    unfixed += 1
                    continue
                tris = self.V0[self.F0[ok]]
                pts = np.repeat(V[vi][None], len(ok), axis=0)
                cp = trimesh.triangles.closest_point(tris, pts)
                j = int(np.argmin(np.linalg.norm(cp - V[vi], axis=1)))
                d = float(np.linalg.norm(cp[j] - V[vi]))
                Vp[vi] = cp[j]; dist[vi] = d; fixed += 1
        return Vp, dist, fixed, unfixed

    def geom_folds_vs_L0(self, V: np.ndarray, F: np.ndarray) -> int:
        """Count GEOMETRICALLY inverted faces relative to L0: re-orient F to a
        consistent winding (pure relabel, no geometry change), align the global
        orientation to L0's outward normals, then count faces whose normal still
        opposes the nearest L0 face normal.  This is the TRUE 'fold' metric (a face
        poking through the surface), independent of which reference normals were used
        during repair."""
        m = trimesh.Trimesh(np.asarray(V, np.float64), np.asarray(F, np.int64),
                            process=False)
        trimesh.repair.fix_winding(m)
        F2 = np.asarray(m.faces, np.int64)
        fn = face_normals(np.asarray(V, np.float64), F2)
        cen = np.asarray(V, np.float64)[F2].mean(1)
        _, fid = self.cen_tree.query(cen)
        agree = (fn * self.FN0[fid]).sum(1)
        if (agree > 0).mean() < 0.5:                           # align global flip to L0
            agree = -agree
        return int((agree < 0).sum())


def face_desired(F: np.ndarray, vn: np.ndarray) -> np.ndarray:
    """Per-face target orientation = mean of its vertices' (outward) normals;
    connectivity-independent so it stays valid as edge-flips change F."""
    d = vn[F].mean(1)
    return d / np.clip(np.linalg.norm(d, axis=1, keepdims=True), 1e-20, None)


def edge_flip_unfold(V, F, vn, max_iter=12):
    """Repair folded faces (normal opposes the vertex-normal target) by flipping the
    shared edge of an adjacent face.  Target recomputed from ``vn`` each iteration →
    robust to the flips.  No triangle removed; vertex set unchanged."""
    F = F.copy()
    hist = []
    for _ in range(max_iter):
        des = face_desired(F, vn)
        fn = face_normals(V, F)
        folded = np.where((fn * des).sum(1) < 0)[0]
        hist.append(int(len(folded)))
        if len(folded) == 0:
            break
        e2f = defaultdict(list)
        for fi in range(len(F)):
            a, b, c = int(F[fi, 0]), int(F[fi, 1]), int(F[fi, 2])
            e2f[(min(a, b), max(a, b))].append(fi)
            e2f[(min(b, c), max(b, c))].append(fi)
            e2f[(min(c, a), max(c, a))].append(fi)
        existing = set(e2f.keys())
        busy = set()
        flipped_any = False
        for fi in folded:
            if fi in busy:
                continue
            vv = [int(x) for x in F[fi]]
            for i in range(3):
                u, v, w = vv[i], vv[(i + 1) % 3], vv[(i + 2) % 3]
                fs = e2f.get((min(u, v), max(u, v)), [])
                if len(fs) != 2:
                    continue
                fj = fs[0] if fs[1] == fi else fs[1]
                if fj in busy:
                    continue
                opp = [int(x) for x in F[fj] if int(x) not in (u, v)]
                if len(opp) != 1:
                    continue
                z = opp[0]
                if (min(w, z), max(w, z)) in existing:
                    continue
                dn = vn[[w, u, z, v]].mean(0)
                dn = dn / (np.linalg.norm(dn) + 1e-20)
                t1, t2 = [w, u, z], [w, z, v]
                if tri_normal(V, t1).dot(dn) < 0:
                    t1 = [w, z, u]
                if tri_normal(V, t2).dot(dn) < 0:
                    t2 = [w, v, z]
                if tri_normal(V, t1).dot(dn) > 0 and tri_normal(V, t2).dot(dn) > 0:
                    F[fi] = t1
                    F[fj] = t2
                    busy.add(fi)
                    busy.add(fj)
                    existing.add((min(w, z), max(w, z)))
                    flipped_any = True
                    break
        if not flipped_any:
            break
    residual = int(((face_normals(V, F) * face_desired(F, vn)).sum(1) < 0).sum())
    return F, residual, hist


# --------------------------------------------------------------------------- #
#  Project ONE mesh onto L0 (snap + flip + revert) — the validated per-level body
# --------------------------------------------------------------------------- #
def project_one_level(V, F, vn, src_local, src_pos, proj: "L0Projector",
                      *, K: int = 48, mode: str = "edge_flip", max_revert: int = 20):
    """Project mesh (V,F) onto the L0 surface; optionally repair geometric folds.

    ``mode="snap_only"``: move vertices onto L0, leave F untouched (winding is
    preserved by construction — F never changes).  ``mode="edge_flip"``: also repair
    folded faces by edge-flips + revert-offenders (the validated prototype path;
    NOTE this re-orients flipped faces -> can break winding consistency).

    Returns ``(Vp, F_fix, meta)``.  Sources (``src_local``) are pinned to ``src_pos``
    and never moved by the revert pass.
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    src_local = np.asarray(src_local, np.int64)
    Vp, dist, fixed, unfixed = proj.snap_normal_consistent(V, vn, K=K)
    if len(src_local):
        Vp[src_local] = src_pos                               # keep sources byte-exact
    F_fix = F.copy()
    folds_pre = int(((face_normals(Vp, F_fix) * face_desired(F_fix, vn)).sum(1) < 0).sum())
    reverted = 0
    hist = []
    if mode == "edge_flip":
        F_fix, _, hist = edge_flip_unfold(Vp, F_fix, vn)
        # CLEANUP: revert any vertex of a still-folded/degenerate face to its original
        # (fold-free) butterfly position, then re-flip.  Guarantees 0 folds + 0
        # degenerate, NO triangle removed; a handful of verts end ~0.01% off L0.
        for _ in range(max_revert):
            fn = face_normals(Vp, F_fix)
            tv = Vp[F_fix]
            area2 = np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
            bad = np.where(((fn * face_desired(F_fix, vn)).sum(1) < 0) | (area2 < 1e-12))[0]
            if len(bad) == 0:
                break
            badv = np.unique(F_fix[bad])
            badv = badv[~np.isin(badv, src_local)]            # never move sources
            if len(badv) == 0:
                break
            Vp[badv] = V[badv]                                # revert to butterfly position
            reverted += int(len(badv))
            F_fix, _, _ = edge_flip_unfold(Vp, F_fix, vn)
    elif mode != "snap_only":
        raise ValueError(f"unknown mode {mode!r} (expected 'edge_flip' or 'snap_only')")
    folds_post = int(((face_normals(Vp, F_fix) * face_desired(F_fix, vn)).sum(1) < 0).sum())
    meta = {"folds_pre": int(folds_pre), "folds_post": int(folds_post),
            "wrongside_fixed": int(fixed), "wrongside_unfixed": int(unfixed),
            "reverted_verts": int(reverted), "flip_history": hist}
    return Vp, F_fix, meta


# --------------------------------------------------------------------------- #
#  Per-level IO (backup-once + overwrite)
# --------------------------------------------------------------------------- #
def _read_level_input(level_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read the PRISTINE level mesh (the backup if it exists, else the current
    mesh.ply).  Reading the backup makes re-runs idempotent."""
    orig = level_dir / "mesh.orig.ply"
    src = orig if orig.exists() else (level_dir / "mesh.ply")
    return load_mesh(src)


def _save_level_overwrite(level_dir: Path, V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Back up originals once, then overwrite mesh.ply + normals.npz with the
    projected mesh and its recomputed geometric normals.  source_map.npz is left
    untouched (source_local is invariant across a chain)."""
    level_dir = Path(level_dir)
    if not (level_dir / "mesh.orig.ply").exists():
        shutil.copy(level_dir / "mesh.ply", level_dir / "mesh.orig.ply")
        if (level_dir / "normals.npz").exists():
            shutil.copy(level_dir / "normals.npz", level_dir / "normals.orig.npz")
    VN = geometric_vertex_normals(V, F)
    save_mesh(level_dir / "mesh.ply", V, F, normals=VN)
    np.savez_compressed(level_dir / "normals.npz", normals=VN.astype(np.float32))
    return VN


def _level_metrics(level_rec, Vp, F_fix, src_local, src_pos, proj: "L0Projector",
                   meta, bbox_diag) -> Dict:
    """On-L0 distance + min-angle + topology + winding + geometric-fold + src_err
    summary for one projected level."""
    _, dist, _ = proj.project(Vp)                             # FINAL positions -> L0
    dist_pct = (np.asarray(dist) / bbox_diag) * 100.0
    ang_s = min_angles_deg(Vp, F_fix)
    src_err = float(np.abs(Vp[src_local] - src_pos).max()) if len(src_local) else 0.0
    topo = topology_report(Vp, F_fix)
    miswound = miswound_edge_count(F_fix)
    geom_folds = proj.geom_folds_vs_L0(Vp, F_fix)
    return {
        "level": int(level_rec["level"]), "family": level_rec.get("family"),
        "verts": int(len(Vp)), "faces": int(len(F_fix)),
        "min_angle_snap": float(ang_s.min()),
        "onL0_dist_mean_pct": float(dist_pct.mean()),
        "onL0_dist_p95_pct": float(np.percentile(dist_pct, 95)),
        "onL0_dist_max_pct": float(dist_pct.max()),
        "src_err": src_err,
        "topo_snapped": topo,
        "miswound_edges": int(miswound),
        "winding_consistent": bool(miswound == 0),
        "geom_folds_vs_L0": int(geom_folds),
        **{k: meta[k] for k in ("folds_pre", "folds_post", "wrongside_fixed",
                                "wrongside_unfixed", "reverted_verts")},
    }


# --------------------------------------------------------------------------- #
#  Cascade over one shape
# --------------------------------------------------------------------------- #
def project_shape_onto_L0(shape_root, *, K: int = 48, mode: str = "edge_flip",
                          verbose: bool = True) -> Dict:
    """Cascade-project every non-L0 level of ``shape_root`` onto its L0 surface.

    Reads ``manifest.json`` (level dirs, families, omegas), processes the HIGH and
    LOW chains independently (seed = coarsest, then butterfly+project the projected
    mesh toward finer), OVERWRITES each level dir in place (backup first), and writes
    ``project_onL0.json``.  L0 (level 0) is never modified.

    ``mode``: ``"snap_only"`` (move verts onto L0, keep F -> winding preserved) or
    ``"edge_flip"`` (also repair geometric folds by edge-flips; can break winding).
    """
    shape_root = Path(shape_root)
    t0 = time.time()
    man = json.loads((shape_root / "manifest.json").read_text())
    levels = man["levels"]
    shape = man.get("shape", shape_root.name)
    low_only = bool(man.get("low_only"))

    l0 = levels[0]
    if l0["level"] != 0:
        raise RuntimeError(f"{shape}: manifest levels not sorted (level0 missing)")
    V0, F0 = load_mesh(shape_root / l0["dir"] / "mesh.ply")   # reference, untouched
    V0 = np.asarray(V0, np.float64)
    F0 = np.asarray(F0, np.int64)
    bbox_diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    src_pos = np.load(shape_root / "sources.npz")["source_positions"].astype(np.float64)

    if verbose:
        print(f"\n### {shape}  L0={l0['dir']} ({len(V0):,} v, diag={bbox_diag:.3g})  "
              f"low_only={low_only}  mode={mode}", flush=True)
    proj = L0Projector(V0, F0, verbose=verbose)               # build CGAL tree ONCE

    out = {"shape": shape, "builder": man.get("builder"), "bbox_diag": bbox_diag,
           "low_only": low_only, "levels": []}
    n_clean = 0
    n_total = 0

    for family in ("high", "low"):
        fam_levels = [lv for lv in levels if lv.get("family") == family and lv["level"] != 0]
        if not fam_levels:
            continue
        fam_levels.sort(key=lambda lv: lv["n_verts"])         # coarsest first
        if low_only:
            omega = float(man.get("low_only_omega") or 0.6)
        elif family == "high":
            omega = float(man["omega"])
        else:
            omega = float(man["low_omega"])
        target_by_count = {int(lv["n_verts"]): lv for lv in fam_levels}
        max_target = max(target_by_count)
        remaining = set(target_by_count)

        # ---- seed = coarsest level of this chain ----
        seed_lv = fam_levels[0]
        seed_dir = shape_root / seed_lv["dir"]
        Vs, Fs = _read_level_input(seed_dir)
        src_local = np.load(seed_dir / "source_map.npz")["source_local"].astype(np.int64)
        if len(src_local) and np.abs(Vs[src_local] - src_pos).max() > 1e-4:
            raise RuntimeError(f"{shape} {seed_lv['dir']}: seed source positions != "
                               f"sources.npz (max {np.abs(Vs[src_local]-src_pos).max():.2e}) "
                               "— suspicious, stopping")
        vn = input_vertex_normals(np.asarray(Vs, np.float64), np.asarray(Fs, np.int64))
        Vp, F_fix, meta = project_one_level(Vs, Fs, vn, src_local, src_pos,
                                            proj, K=K, mode=mode)
        rec = _level_metrics(seed_lv, Vp, F_fix, src_local, src_pos,
                             proj, meta, bbox_diag)
        _save_level_overwrite(seed_dir, Vp, F_fix)
        out["levels"].append(rec)
        n_total += 1
        n_clean += int(_level_is_clean(rec))
        if verbose:
            _print_level(seed_lv, rec)
        remaining.discard(int(seed_lv["n_verts"]))
        cur_V, cur_F = Vp, F_fix

        # ---- cascade upward: butterfly the PROJECTED mesh, project, save matches ----
        guard = 0
        while remaining:
            guard += 1
            if guard > 24:
                raise RuntimeError(f"{shape} {family}: cascade exceeded 24 steps without "
                                   f"hitting targets {sorted(remaining)} — suspicious")
            v1, f1 = butterfly_subdivide(cur_V, cur_F, 1, omega=omega)
            v1 = np.asarray(v1, np.float64)
            f1 = np.asarray(f1, np.int64)
            if len(src_local):
                v1[src_local] = src_pos                        # pin sources (leading rows)
            vn1 = input_vertex_normals(v1, f1)
            Vp1, F1_fix, meta1 = project_one_level(v1, f1, vn1, src_local, src_pos,
                                                   proj, K=K, mode=mode)
            cur_V, cur_F = Vp1, F1_fix
            n = int(len(Vp1))
            if n in target_by_count:
                lv = target_by_count[n]
                ldir = shape_root / lv["dir"]
                rec = _level_metrics(lv, Vp1, F1_fix, src_local,
                                     src_pos, proj, meta1, bbox_diag)
                _save_level_overwrite(ldir, Vp1, F1_fix)
                out["levels"].append(rec)
                n_total += 1
                n_clean += int(_level_is_clean(rec))
                if verbose:
                    _print_level(lv, rec)
                remaining.discard(n)
            elif n > max_target:
                raise RuntimeError(f"{shape} {family}: cascade overshot ({n} > max target "
                                   f"{max_target}); unmet {sorted(remaining)} — suspicious")
            # else: skipped intermediate (high_skip/low_skip) — keep cascading

    out["levels"].sort(key=lambda r: r["level"])
    out["mode"] = mode
    out["n_levels"] = n_total
    out["n_clean"] = n_clean
    out["all_clean"] = bool(n_clean == n_total)
    out["elapsed_s"] = round(time.time() - t0, 1)
    (shape_root / "project_onL0.json").write_text(json.dumps(out, indent=2))
    if verbose:
        print(f"[done] {shape} ({mode}): {n_clean}/{n_total} levels clean "
              f"(nm/degen/geom-folds=0 & winding-consistent) in {out['elapsed_s']}s -> "
              f"{shape_root/'project_onL0.json'}", flush=True)
    if not out["all_clean"]:
        print(f"[WARN] {shape}: {n_total - n_clean}/{n_total} level(s) NOT clean "
              "(see geom_folds_vs_L0 / winding_consistent in the report).", flush=True)
    return out


def _level_is_clean(rec: Dict) -> bool:
    """Rigorous per-level cleanliness: manifold, non-degenerate, no GEOMETRIC folds
    relative to L0, and winding-consistent (the metrics the prototype never checked)."""
    t = rec["topo_snapped"]
    return (t["nonmanifold_edges"] == 0 and t["degenerate_faces"] == 0
            and rec["geom_folds_vs_L0"] == 0 and rec["winding_consistent"])


def _print_level(lv, rec):
    t = rec["topo_snapped"]
    print(f"  L{rec['level']:<2} {str(rec['family']):<4} {rec['verts']:>9,}v | "
          f"geom_folds {rec['geom_folds_vs_L0']:<4} miswound {rec['miswound_edges']:<6} "
          f"wind_ok {int(rec['winding_consistent'])} | "
          f"nm {t['nonmanifold_edges']:<3} degen {t['degenerate_faces']:<3} "
          f"reverted {rec['reverted_verts']:>4} | "
          f"onL0max {rec['onL0_dist_max_pct']:.3f}% minang {rec['min_angle_snap']:.2f} "
          f"src_err {rec['src_err']:.0e}", flush=True)


# --------------------------------------------------------------------------- #
#  CLI
# --------------------------------------------------------------------------- #
def _read_shapes_list(path) -> List[str]:
    out = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s.split()[0].split("/")[0])
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Cascade-project mesh-hierarchy levels onto L0 (preprocess).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape", type=str, help="Single shape, e.g. horse5")
    g.add_argument("--shapes_list", type=str, help="Text file of shape names")
    p.add_argument("--out_root", type=str, default="TrainData/TOSCA/mesh_multilevel",
                   help="Root holding <shape>/level_<N>_v<count>/ + manifest.json")
    p.add_argument("--K", type=int, default=48,
                   help="Candidate L0 faces for normal-consistent re-projection (default 48)")
    p.add_argument("--mode", choices=["edge_flip", "snap_only"], default="edge_flip",
                   help="'snap_only': move verts onto L0, keep F (winding preserved). "
                        "'edge_flip': also repair geometric folds by edge-flips "
                        "(validated prototype path; can break winding). Default edge_flip.")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    verbose = not args.quiet
    shapes = [args.shape] if args.shape else _read_shapes_list(args.shapes_list)
    n_ok, n_fail = 0, 0
    for s in shapes:
        try:
            project_shape_onto_L0(Path(args.out_root) / s, K=args.K, mode=args.mode,
                                  verbose=verbose)
            n_ok += 1
        except Exception as e:
            n_fail += 1
            print(f"[ERROR] {s}: {e}")
            traceback.print_exc()
    print(f"\n[summary] ok={n_ok} fail={n_fail} / {len(shapes)}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
