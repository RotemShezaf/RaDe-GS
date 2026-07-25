"""decimate_l0_lib.py — build the multi-level mesh hierarchy by DECIMATING the
clean L0 surface directly (Idea A) + a flagged delete-bad-vertices / fill-with-L0
residual cleanup (Idea B).  Topology-correct replacement for the butterfly low-family
build, whose welded low base produced SHORTCUT edges (a level edge between two
vertices that are Euclidean-close but geodesically far on L0 — see
plans/report_mesh_outlier_analysis_2026-06-25.md §5.1 and
plans/plan_mesh_topology_fix_2026-06-25.md).

Why this is correct
-------------------
* Every non-L0 level is built with :func:`mesh_levels_lib.decimate_subset_qem`
  (openmesh QEM half-edge collapse: ``ModQuadric`` curvature metric + ``ModNormalFlipping``
  anti-fold guard + **locked sources**).  Half-edge collapse NEVER moves a vertex, so
  every level vertex is an EXACT L0 vertex ⇒ trivially **on L0**, sources are **pinned
  byte-exact**, and a shortcut edge cannot be synthesised (it only collapses existing
  edges, and the normal-flip guard rejects neck collapses).  Verified on cat7: 0
  shortcut edges across the whole {92k..3k} ladder, all 64 sources survived, all
  vertices on L0 to machine-zero (Hausdorff ~0.6% bbox diag = the coarse-triangle
  approximation error).
* Geodesic GT is **reused** from the existing L0 ``dvert`` (D0) — NO VTP, L0 untouched —
  transferred to each level by CGAL closest-face **barycentric** interpolation (exact for
  on-L0 subset vertices) with an **exact override at the pinned sources**.

Idea B (cleanup, default on) is a residual safety pass: detect any remaining bad
vertices (degenerate / non-manifold faces ∪ shortcut-edge endpoints, via the existing
D0), DELETE them, and FILL the holes with the L0 vertices that fall inside the hole's
(near-planar) surface patch.  On clean subset-QEM output it is a no-op (0 bad).

REUSES decimate_subset_qem / level_bary_map / barycentric_transfer / save_geodesic.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from GenerateData.tosca_mesh.mesh_levels_lib import (
    load_mesh, save_mesh, decimate_subset_qem, decimate_quadric, pin_sources,
    keep_top_k_components,
)
from GenerateData.tosca_mesh.mesh_geodesic_lib import (
    level_bary_map, barycentric_transfer, save_geodesic, quick_validate_record,
)
from GenerateData.tosca_mesh.project_levels_onto_L0 import (
    geometric_vertex_normals, topology_report, L0Projector,
)

# Default doubling ladder (approximate; subset-QEM may stop a little above target).
DEFAULT_DECL0_TARGETS: Tuple[int, ...] = (92_000, 48_000, 24_000, 12_000, 6_000, 3_000)

# V2 scheme (2026-06-27, plan_cascade_ladder_rf): coarsest 3400, x2 up, 7 USED levels
# (level_1=finest=217600 ... level_7=coarsest=3400). See compute_ladder_targets for the
# per-shape in-memory cascade ladder between L0 and level_1.
DEFAULT_DECL0_TARGETS_V2: Tuple[int, ...] = (217_600, 108_800, 54_400, 27_200,
                                             13_600, 6_800, 3_400)


def compute_ladder_targets(l0_n: int, l1: int = 217_600,
                           k_lo: float = 2.0, k_hi: float = 3.5) -> List[int]:
    """In-memory cascade-parent ladder counts strictly between ``l0_n`` and the finest USED
    level ``l1``.  ``k = log2(l0_n/l1)``; insert ``0`` (k<=k_lo), ``1`` (k<=k_hi) or ``2``
    ladder levels, **geometrically** spaced (equal log-ratio steps).  Returned finest->coarsest
    (largest first), all > ``l1`` and < ``l0_n``.  These are decimated as cascade parents but
    NOT written to disk."""
    if l0_n <= l1:
        return []
    k = np.log2(l0_n / float(l1))
    n_lad = 0 if k <= k_lo else (1 if k <= k_hi else 2)
    if n_lad == 0:
        return []
    # n_lad interior points of a geometric progression from l0_n down to l1
    ratio = (l0_n / float(l1)) ** (1.0 / (n_lad + 1))
    out = []
    for i in range(1, n_lad + 1):
        c = int(round(l0_n / (ratio ** i)))
        if l1 < c < l0_n:
            out.append(c)
    return out  # already finest->coarsest (descending)


def boundary_vertex_mask(F: np.ndarray, n: int) -> np.ndarray:
    """Bool mask (len ``n``) of vertices incident to a boundary edge (edge used by exactly
    one triangle)."""
    de = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(de, axis=0, return_counts=True)
    be = ue[cnt == 1]
    m = np.zeros(n, bool)
    if len(be):
        m[np.unique(be)] = True
    return m


def new_boundary_fraction(F: np.ndarray, to0: np.ndarray, l0_boundary_mask: np.ndarray
                          ) -> float:
    """Fraction of level vertices that are on a NEW boundary (boundary in the level mesh but
    whose L0 counterpart is interior on L0).  Measures holes opened by the cleanup."""
    n = len(to0)
    bm = boundary_vertex_mask(F, n)
    if not bm.any():
        return 0.0
    l0_b = l0_boundary_mask[np.asarray(to0, np.int64)]   # was this vert boundary already on L0?
    new_b = bm & (~l0_b)
    return float(new_b.sum()) / float(n)


# ---------------------------------------------------------------------------
#  Geometry helpers
# ---------------------------------------------------------------------------

def undirected_edges(F: np.ndarray) -> np.ndarray:
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    return np.unique(np.sort(e, axis=1), axis=0)


def min_angles_deg(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    L0 = np.linalg.norm(b - a, axis=1); L1 = np.linalg.norm(c - b, axis=1)
    L2 = np.linalg.norm(a - c, axis=1)
    def ang(x, y, opp):
        return np.degrees(np.arccos(np.clip(
            (x**2 + y**2 - opp**2) / np.maximum(2 * x * y, 1e-12), -1, 1)))
    return np.minimum.reduce([ang(L0, L2, L1), ang(L0, L1, L2), ang(L1, L2, L0)])


def shortcut_edge_ratio(V: np.ndarray, edges: np.ndarray, to0: np.ndarray,
                        D0: np.ndarray) -> np.ndarray:
    """Per-edge ``|Δgeo|_lb / chord`` where ``|Δgeo|_lb = max_s |D0[s,u0]-D0[s,v0]|``
    LOWER-BOUNDS the true L0-surface distance between the two endpoints (geodesic is
    1-Lipschitz in the source).  ratio ≫ 1 ⇒ a decimation SHORTCUT (welded thin
    feature)."""
    u, v = edges[:, 0], edges[:, 1]
    chord = np.linalg.norm(V[u] - V[v], axis=1)
    dgeo_lb = np.abs(D0[:, to0[u]] - D0[:, to0[v]]).max(axis=0)
    return dgeo_lb / np.maximum(chord, 1e-9)


# ---------------------------------------------------------------------------
#  Idea B — detect bad vertices + delete + fill-with-L0
# ---------------------------------------------------------------------------

def _greedy_vertex_cover(bad_edges: np.ndarray, forbidden: np.ndarray) -> List[int]:
    """Smallest-ish vertex set covering every edge in ``bad_edges`` (greedy by
    descending incidence), never picking a ``forbidden`` (source) vertex."""
    if len(bad_edges) == 0:
        return []
    forb = set(int(x) for x in np.where(forbidden)[0])
    remaining = [(int(a), int(b)) for a, b in bad_edges]
    cover: List[int] = []
    while remaining:
        deg: Dict[int, int] = {}
        for a, b in remaining:
            if a not in forb:
                deg[a] = deg.get(a, 0) + 1
            if b not in forb:
                deg[b] = deg.get(b, 0) + 1
        if not deg:                      # every remaining bad edge is source–source
            break
        pick = max(deg, key=deg.get)
        cover.append(pick)
        remaining = [(a, b) for a, b in remaining if a != pick and b != pick]
    return cover


def detect_bad_vertices(V: np.ndarray, F: np.ndarray, to0: np.ndarray, D0: np.ndarray,
                        protected_local: np.ndarray, *, ratio_mult: float = 8.0,
                        ratio_floor: float = 5.0, min_angle_deg: float = 0.01
                        ) -> Tuple[np.ndarray, Dict]:
    """Bad vertices = endpoints of SHORTCUT edges ∪ vertices on degenerate / non-manifold
    faces, with the pinned sources protected.  Returns ``(bad_idx, info)``."""
    n = len(V)
    prot = np.zeros(n, bool); prot[np.asarray(protected_local, np.int64)] = True

    edges = undirected_edges(F)
    ratio = shortcut_edge_ratio(V, edges, to0, D0)
    finite = np.isfinite(ratio)
    med = float(np.median(ratio[finite])) if finite.any() else 1.0
    thr = max(ratio_mult * med, ratio_floor)
    sc_mask = ratio > thr
    cover = _greedy_vertex_cover(edges[sc_mask], prot)

    tv = V[F]
    area2 = np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1)
    rep = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    ang = min_angles_deg(V, F)
    degen_faces = rep | (area2 < 1e-12) | (ang < min_angle_deg)
    degen_v = np.unique(F[degen_faces]) if degen_faces.any() else np.empty(0, np.int64)

    de = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    ue, cnt = np.unique(de, axis=0, return_counts=True)
    nm_v = np.unique(ue[cnt > 2]) if (cnt > 2).any() else np.empty(0, np.int64)

    bad = set(int(x) for x in cover)
    bad |= set(int(x) for x in degen_v if not prot[int(x)])
    bad |= set(int(x) for x in nm_v if not prot[int(x)])
    bad_idx = np.array(sorted(bad), np.int64)
    info = {"shortcut_edges": int(sc_mask.sum()), "ratio_thr": float(thr),
            "ratio_med": med, "ratio_max": float(ratio.max()) if len(ratio) else 0.0,
            "cover_verts": len(cover), "degen_verts": int(len(degen_v)),
            "nonmanifold_verts": int(len(nm_v)), "bad_total": int(len(bad_idx))}
    return bad_idx, info


def _boundary_loops(F: np.ndarray) -> List[List[int]]:
    """Ordered boundary loops (each a list of vertex indices) of a triangle mesh."""
    de = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(de, axis=1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    be = de[cnt[inv] == 1]                       # boundary directed edges
    if len(be) == 0:
        return []
    nxt = {int(a): int(b) for a, b in be}
    loops, seen = [], set()
    for a0 in list(nxt):
        if a0 in seen:
            continue
        loop, a = [], a0
        while a in nxt and a not in seen:
            seen.add(a); loop.append(a); a = nxt[a]
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def delete_and_fill_with_L0(V, F, to0, V0, F0, D0, protected_local, bad_idx, *,
                            planarity_tol: float = 0.25, ring_pad: float = 1.5,
                            guard_ratio: float = 20.0, projector=None,
                            fill_fallback: bool = False, target_loops=None,
                            verbose: bool = True) -> Tuple[np.ndarray, np.ndarray,
                                                           np.ndarray, Dict]:
    """Delete ``bad_idx`` vertices + their incident faces; fill each resulting hole with
    the L0 vertices that lie inside the hole's (near-planar) surface patch, then
    constrained-Delaunay-triangulate.  Non-planar (neck) holes are left open and reported
    (re-bridging a neck is exactly the failure we are removing).  New fill vertices are
    L0 vertices, so ``to0`` is extended and the geodesic stays exact-on-L0.

    ``fill_fallback`` + ``projector`` (an :class:`L0Projector`): when NO interior L0 vertex
    is found for a hole, fall back to fanning the boundary loop to the **L0-projected hole
    centroid** — also GUARDED (rejected if any new edge has ``|Δgeo|/chord > guard_ratio``,
    i.e. it would bridge a neck → leave the hole open).  Used by the clean-butterfly track;
    the subset track keeps ``fill_fallback=False`` so every vertex stays an exact L0 vertex.

    Returns ``(V', F', to0', report)``.
    """
    from scipy.spatial import cKDTree, Delaunay
    import matplotlib.path as mpath

    n = len(V)
    keep = np.ones(n, bool); keep[np.asarray(bad_idx, np.int64)] = False
    face_keep = keep[F].all(axis=1)
    F_open = F[face_keep]

    if target_loops is not None:
        # Fill the GIVEN existing boundary loops (e.g. decimation-torn holes) directly —
        # delete nothing, fill exactly these. Same guarded planar-patch fill below.
        new_loops = [list(lp) for lp in target_loops]
    else:
        pre_bverts = set()
        for lp in _boundary_loops(F):
            pre_bverts.update(lp)
        new_loops = [lp for lp in _boundary_loops(F_open)
                     if not set(lp).issubset(pre_bverts)]

    used_l0 = set(int(x) for x in to0)
    l0_tree = cKDTree(V0)
    add_pos: List[np.ndarray] = []
    add_l0: List[int] = []
    add_faces: List[Tuple[int, int, int]] = []
    filled = unfilled = filled_fb = 0

    def _try_centroid_fan(loop_v, P):
        """Fallback: fan the loop to the L0-projected centroid (guarded). Returns True
        if it added a valid (non-neck) fill. Mutates add_pos/add_l0/add_faces/used_l0."""
        if not (fill_fallback and projector is not None):
            return False
        c = P.mean(0)
        cproj, _, _ = projector.project(c[None, :])      # on the L0 surface
        cpos = cproj[0]
        c_l0 = int(l0_tree.query(cpos[None, :], k=1)[1][0])
        # GUARD: every new edge (loop vertex -> centroid) must not bridge a geodesic gap
        chord = np.linalg.norm(P - cpos, axis=1)
        rr = np.abs(D0[:, to0[loop_v]] - D0[:, c_l0][:, None]).max(0) / np.maximum(chord, 1e-9)
        if float(rr.max()) > guard_ratio:
            return False                                 # would re-bridge a neck
        add_pos.append(cpos); add_l0.append(c_l0); used_l0.add(c_l0)
        cid = -(len(add_pos))
        mm = len(loop_v)
        for i in range(mm):
            add_faces.append((int(loop_v[i]), int(loop_v[(i + 1) % mm]), cid))
        return True

    for lp in new_loops:
        loop_v = np.asarray(lp, np.int64)
        P = V[loop_v]; c = P.mean(0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        e1, e2, normal = vt[0], vt[1], vt[2]
        diam = float(np.linalg.norm(P - c, axis=1).max()) + 1e-9
        off = float(np.abs((P - c) @ normal).max()) / diam
        if off > planarity_tol:
            unfilled += 1; continue
        cand = np.asarray(l0_tree.query_ball_point(c, diam * ring_pad), np.int64)
        if len(cand) == 0:
            if _try_centroid_fan(loop_v, P): filled_fb += 1
            else: unfilled += 1
            continue
        Q = V0[cand]
        slab = np.abs((Q - c) @ normal) < (off * diam + 0.5 * diam / max(len(loop_v), 1))
        cand = cand[slab]
        P2 = np.c_[(P - c) @ e1, (P - c) @ e2]
        poly = mpath.Path(P2)
        Q2 = np.c_[(V0[cand] - c) @ e1, (V0[cand] - c) @ e2]
        inside = poly.contains_points(Q2)
        cand, Q2 = cand[inside], Q2[inside]
        keepc = np.array([int(x) not in used_l0 for x in cand], bool)
        cand, Q2 = cand[keepc], Q2[keepc]
        pts2 = np.vstack([P2, Q2])
        if len(pts2) < 3:
            if _try_centroid_fan(loop_v, P): filled_fb += 1
            else: unfilled += 1
            continue
        try:
            tri = Delaunay(pts2)
        except Exception:
            if _try_centroid_fan(loop_v, P): filled_fb += 1
            else: unfilled += 1
            continue
        good = poly.contains_points(pts2[tri.simplices].mean(1))
        simp = tri.simplices[good]
        if len(simp) == 0:
            if _try_centroid_fan(loop_v, P): filled_fb += 1
            else: unfilled += 1
            continue
        m = len(loop_v)
        # SHORTCUT GUARD: reject this fill if any new edge bridges a geodesic gap
        # (a neck cross-section is ~planar, so the planarity test alone lets the fill
        # span a thin feature — re-creating shortcuts). loc_l0/loc_pos per pts2 point.
        loc_l0 = np.concatenate([to0[loop_v], cand]).astype(np.int64)
        loc_pos = np.vstack([P, V0[cand]])
        se = np.unique(np.sort(np.vstack([simp[:, [0, 1]], simp[:, [1, 2]], simp[:, [2, 0]]]), 1), axis=0)
        ch = np.linalg.norm(loc_pos[se[:, 0]] - loc_pos[se[:, 1]], axis=1)
        rr = np.abs(D0[:, loc_l0[se[:, 0]]] - D0[:, loc_l0[se[:, 1]]]).max(0) / np.maximum(ch, 1e-9)
        if rr.max() > guard_ratio:
            unfilled += 1; continue          # would bridge a neck -> leave the hole open
        local_id = []
        for li in range(len(pts2)):
            if li < m:
                local_id.append(int(loop_v[li]))
            else:
                ci = int(cand[li - m]); add_pos.append(V0[ci]); add_l0.append(ci)
                used_l0.add(ci); local_id.append(-(len(add_pos)))
        for a, b, cc in simp:
            add_faces.append((local_id[a], local_id[b], local_id[cc]))
        filled += 1

    old_keep_idx = np.where(keep)[0]
    remap = -np.ones(n, np.int64); remap[old_keep_idx] = np.arange(len(old_keep_idx))
    n_keep = len(old_keep_idx)
    V_new = np.vstack([V[old_keep_idx]] + ([np.asarray(add_pos)] if add_pos else []))
    to0_new = np.concatenate([to0[old_keep_idx],
                              np.asarray(add_l0, np.int64) if add_l0 else np.empty(0, np.int64)])

    def resolve(idv):
        return int(remap[idv]) if idv >= 0 else n_keep + (-idv - 1)

    F_keep = remap[F_open]
    extra = (np.array([[resolve(a), resolve(b), resolve(cc)] for a, b, cc in add_faces],
                      np.int64) if add_faces else np.empty((0, 3), np.int64))
    F_new = np.vstack([F_keep, extra]) if len(extra) else F_keep

    report = {"deleted": int((~keep).sum()), "new_loops": len(new_loops),
              "holes_filled": filled, "holes_filled_fallback": filled_fb,
              "holes_unfilled_neck": unfilled,
              "verts_added": len(add_pos), "V_before": n, "V_after": int(len(V_new))}
    if verbose:
        print(f"    [fill] deleted={report['deleted']} holes={len(new_loops)} "
              f"filled={filled} fallback={filled_fb} neck_unfilled={unfilled} "
              f"added={len(add_pos)} V {n}->{len(V_new)}", flush=True)
    return V_new, F_new, to0_new, report


def fill_torn_holes(V, F, to0, V0, F0, D0, source_local, l0_boundary_mask, *,
                    guard_ratio: float = 20.0, max_loop: int = 4000,
                    verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict]:
    """Close DECIMATION-TORN holes (planar L0-interior boundary loops the QEM collapse
    dropped on slivery patches) by re-inserting the L0 vertices inside each loop's planar
    patch — same guarded planar fill as :func:`delete_and_fill_with_L0` (a fill that would
    bridge a thin feature is rejected, leaving that loop open). A "torn" loop = a boundary
    loop whose vertices are all L0-INTERIOR (i.e. it is NOT part of L0's own open boundary,
    which is preserved). Added vertices are exact L0 vertices ⇒ geodesic stays exact-on-L0.

    DEAD-END for the 3.48M sliver-heavy family (horse9/12/13/16, 2026-06-27): the torn loops
    there are ~120-vert non-convex polygons in a min-angle-0.06° patch; every closure tried
    (this interior-L0 fill, loop-only Delaunay, trimesh.repair.fill_holes) closes the loop but
    introduces folds + non-manifold edges — WORSE than the clean open boundary (0 folds/0 nm,
    geodesic valid). Hence ``fill_new_boundary`` defaults OFF and the open-hole mesh ships;
    kept for the record / a future constrained-Delaunay (CDT) experiment."""
    n = len(V)
    loops = _boundary_loops(F)
    torn = []
    for lp in loops:
        lv = np.asarray(lp, np.int64)
        if len(lv) > max_loop:
            continue                                      # too big to be a torn-sliver hole
        if not l0_boundary_mask[to0[lv]].any():           # no L0-boundary vert ⇒ torn hole
            torn.append(lp)
    if not torn:
        return V, F, to0, {"torn_loops": 0, "holes_filled": 0, "verts_added": 0,
                           "holes_unfilled_neck": 0}
    Vn, Fn, to0n, rep = delete_and_fill_with_L0(
        V, F, to0, V0, F0, D0, source_local, np.empty(0, np.int64),
        guard_ratio=guard_ratio, target_loops=torn, verbose=False)
    out = {"torn_loops": len(torn), "holes_filled": rep["holes_filled"],
           "verts_added": rep["verts_added"], "holes_unfilled_neck": rep["holes_unfilled_neck"]}
    if verbose:
        print(f"    [torn-fill] torn_loops={len(torn)} filled={out['holes_filled']} "
              f"neck_left_open={out['holes_unfilled_neck']} added={out['verts_added']} "
              f"V {n}->{len(Vn)}", flush=True)
    return Vn, Fn, to0n, out


# ---------------------------------------------------------------------------
#  Build one level from L0  (decimate -> [cleanup] -> bary_map -> geodesic)
# ---------------------------------------------------------------------------

def _miswound_edges(F: np.ndarray) -> int:
    de = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, inv, cnt = np.unique(de, axis=0, return_inverse=True, return_counts=True)
    return int((cnt[inv] > 1).sum())


def compute_perlevel_ratio_params(shape_root, V0, D0, l0_vtree, used_targets, *,
                                  floor_lo: float = 8.0, floor_hi: float = 20.0,
                                  mult_lo: float = 4.0, mult_hi: float = 12.0,
                                  verbose: bool = True) -> List[Dict]:
    """Per-(shape, used level) cleanup thresholds from the FOLD-FREE butterfly reference.

    For each USED target, pick the reference level of **nearest vertex count** (log space),
    preferring its ``mesh.orig.ply`` (TRUE butterfly) but FALLING BACK to the fold-free v5
    ``mesh.ply`` if that orig level has folds (some shapes' orig fine levels do). Map its
    vertices to L0 by nearest vertex (the same metric ``validate_decimate_l0`` uses for
    shortcuts), compute ``r = |Δgeo|_lb/chord`` per edge, then

        floor = clip(max(r), floor_lo, floor_hi)        # absolute shortcut threshold
        mult  = clip(max(r)/median(r), mult_lo, mult_hi) # relative (× current median) term
        guard = floor                                    # fill neck-bridging guard

    Returns one ``{count, ref, floor, mult, guard, ref_max, ref_med, ref_folds}`` per used
    target (same order as ``used_targets``). Clamp [8,20] makes this robust to a reference
    that still carries a welded edge or a residual fold."""
    from pathlib import Path as _P
    shape_root = _P(shape_root)
    ref_dirs = sorted([d for d in shape_root.glob("level_*_v*")
                       if not d.name.startswith("level_0_")],
                      key=lambda d: int(d.name.split("_v")[-1]))
    # Build a reference table keyed by vertex count -> (max_ratio, median_ratio, source_file).
    table: Dict[int, Tuple[float, float, str]] = {}
    for d in ref_dirs:
        cnt = int(d.name.split("_v")[-1])
        orig = d / "mesh.orig.ply"
        v5 = d / "mesh.ply"
        chosen = None
        if orig.exists():
            Vo, Fo = load_mesh(orig)
            if _miswound_edges(Fo) == 0:
                chosen = (Vo, Fo, "orig")
        if chosen is None and v5.exists():            # orig folded (or missing) -> fold-free v5
            Vv, Fv = load_mesh(v5)
            chosen = (Vv, Fv, "v5")
        if chosen is None:
            continue
        Vc, Fc, src = chosen
        to0 = l0_vtree.query(Vc, k=1)[1].astype(np.int64)
        edges = undirected_edges(Fc)
        r = shortcut_edge_ratio(Vc, edges, to0, D0)
        rf = r[np.isfinite(r)]
        if len(rf) == 0:
            continue
        table[len(Vc)] = (float(rf.max()), float(np.median(rf)), src)
    counts = np.array(sorted(table)) if table else np.array([])
    params: List[Dict] = []
    for t in used_targets:
        if len(counts) == 0:                          # no reference -> global default
            params.append({"count": int(t), "ref": None, "floor": floor_hi,
                           "mult": 8.0, "guard": floor_hi, "ref_max": None,
                           "ref_med": None, "ref_src": None})
            continue
        nc = int(counts[np.argmin(np.abs(np.log(counts) - np.log(t)))])
        mx, med, src = table[nc]
        floor = float(np.clip(mx, floor_lo, floor_hi))
        mult = float(np.clip(mx / max(med, 1e-6), mult_lo, mult_hi))
        params.append({"count": int(t), "ref": nc, "floor": floor, "mult": mult,
                       "guard": floor, "ref_max": mx, "ref_med": med, "ref_src": src})
    if verbose:
        for t, p in zip(used_targets, params):
            print(f"    [ratio] used {t:7d} -> ref {p['ref']} ({p['ref_src']}) "
                  f"max={p['ref_max']} med={p['ref_med']} => floor={p['floor']:.1f} "
                  f"mult={p['mult']:.1f}", flush=True)
    return params


def high_curvature_l0(V0, F0, n: int) -> np.ndarray:
    """Top-``n`` highest-curvature L0 vertices (proxy = 1 - |mean incident face normal|;
    sharp features → spread normals → small mean length → high score).  Cheap, used to
    LOCK feature vertices during curvature-aware subset decimation (Fix-2)."""
    if n <= 0:
        return np.empty(0, np.int64)
    tv = V0[F0]
    fn = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
    fn = fn / np.clip(np.linalg.norm(fn, axis=1, keepdims=True), 1e-20, None)
    acc = np.zeros((len(V0), 3)); cnt = np.zeros(len(V0))
    for k in range(3):
        np.add.at(acc, F0[:, k], fn); np.add.at(cnt, F0[:, k], 1.0)
    score = 1.0 - np.linalg.norm(acc, axis=1) / np.maximum(cnt, 1.0)
    return np.argsort(score)[-int(min(n, len(V0))):].astype(np.int64)


def build_level_from_L0(V0, F0, D0, pool_l0, pool_pos, target, *, method: str = "subset",
                        cleanup: bool = True, edge_flip: bool = True,
                        ratio_mult: float = 8.0, ratio_floor: float = 5.0,
                        guard_ratio: float = 20.0, l0_boundary_mask=None,
                        fill_new_boundary: bool = False,
                        projector=None, l0_vtree=None, min_roundness=None,
                        protect_l0=None, src_V=None, src_F=None, src_to0=None,
                        src_source_local=None, verbose: bool = True) -> Dict:
    """Build one non-L0 level from L0.

    ``method='subset'``       — :func:`decimate_subset_qem`: exact L0 VERTEX subset
                                (vertices are L0 vertices ⇒ on-L0 exact, geodesic exact).
    ``method='quadric_proj'`` — :func:`decimate_quadric` (off-vertex optimal placement,
                                lower Hausdorff) + :func:`pin_sources` + project every
                                non-source vertex onto the L0 SURFACE (on the surface,
                                NOT L0 vertices; geodesic barycentric).

    Then optional Idea-B cleanup, ``bary_map`` + barycentric geodesic transfer (exact at
    sources).  ``projector`` (CGAL tree) and ``l0_vtree`` (cKDTree over V0) are built once
    per shape and reused."""
    from scipy.spatial import cKDTree
    pool_l0 = np.asarray(pool_l0, np.int64)
    if l0_vtree is None:
        l0_vtree = cKDTree(V0)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))

    if method == "subset":
        # CASCADE: decimate the parent level (src_*) instead of L0 directly — each step is
        # far less aggressive (e.g. 92k->48k vs 3.5M->48k) ⇒ far fewer slivers, ~30x faster,
        # still an EXACT L0 subset (Lk ⊂ ... ⊂ L1 ⊂ L0). src_to0 maps src verts -> L0; the
        # geodesic/bary_map below still use the REAL L0 (V0,F0,D0). Default src = L0.
        dV = V0 if src_V is None else src_V
        dF = F0 if src_F is None else src_F
        dto0 = (np.arange(len(V0), dtype=np.int64) if src_to0 is None
                else np.asarray(src_to0, np.int64))
        dsrc = pool_l0 if src_source_local is None else np.asarray(src_source_local, np.int64)
        if target >= len(dV):                            # parent already at/under target
            Vd, Fd, l0_idx = dV.copy(), dF.copy(), dto0.copy()
        else:
            # Fix-2: optional high-curvature lock (capped) + anti-sliver guard.
            locked = dsrc
            if protect_l0 is not None and len(protect_l0) and src_V is None:
                cap = max(0, int(target) // 5 - len(pool_l0))
                locked = np.union1d(dsrc, np.asarray(protect_l0, np.int64)[:cap]) if cap > 0 else dsrc
            Vd, Fd, to0_src = decimate_subset_qem(dV, dF, target, locked, edge_flip=edge_flip,
                                                  min_roundness=min_roundness, verbose=verbose)
            l0_idx = dto0[to0_src]                        # compose parent->L0 indices
        to0 = l0_idx
        inv = -np.ones(len(V0), np.int64); inv[l0_idx] = np.arange(len(l0_idx))
        source_local = inv[pool_l0]
        if (source_local < 0).any():
            raise RuntimeError(f"{(source_local < 0).sum()} sources did not survive decimation")
        l0_idx = to0
    elif method == "quadric_proj":
        if projector is None:
            raise ValueError("method='quadric_proj' requires a projector")
        Vq, Fq = decimate_quadric(V0, F0, target, verbose=verbose)
        Vq, Fq, _ = keep_top_k_components(Vq, Fq, 1)
        Vd, Fd, source_local = pin_sources(Vq, Fq, pool_pos, verbose=verbose)
        Vproj, _, _ = projector.project(Vd)         # closest L0-surface point
        nonsrc = np.ones(len(Vd), bool); nonsrc[source_local] = False
        Vd = Vd.copy(); Vd[nonsrc] = Vproj[nonsrc]  # sources stay byte-exact
        l0_idx = l0_vtree.query(Vd, k=1)[1].astype(np.int64)
    else:
        raise ValueError(f"unknown method {method!r}")

    bad_info = {"bad_total": 0}
    fill_report = {"deleted": 0, "holes_filled": 0, "holes_unfilled_neck": 0, "verts_added": 0}
    if cleanup:
        # ITERATE detect -> delete -> guarded-fill: each pass removes shortcut-edge
        # endpoints (and degenerate/non-manifold verts); the guarded fill never
        # re-bridges a neck. Converges (each pass deletes >=1 coverable vertex, or
        # the only residual shortcuts are source-source and stop being coverable).
        max_cleanup_iters = 8
        for _it in range(max_cleanup_iters):
            bad_idx, bi = detect_bad_vertices(Vd, Fd, l0_idx, D0, source_local,
                                              ratio_mult=ratio_mult, ratio_floor=ratio_floor)
            if _it == 0:
                bad_info = bi
            if len(bad_idx) == 0:
                break
            Vd, Fd, l0_idx, fr = delete_and_fill_with_L0(
                Vd, Fd, l0_idx, V0, F0, D0, source_local, bad_idx,
                guard_ratio=guard_ratio, verbose=verbose)
            for k in fill_report:
                fill_report[k] += fr[k]
            sd, sl = cKDTree(Vd).query(pool_pos, k=1)        # relocate sources in Vd
            source_local = sl.astype(np.int64)
            if float(sd.max()) > 1e-6:
                raise RuntimeError(f"a source moved/lost during cleanup (max {sd.max():.2e})")
        fill_report["iters"] = _it + 1
        # Winding/dedup repair: the L0-fill faces can be wound inconsistently with the
        # surrounding mesh (miswound edges) or duplicate a rim face. Fix WITHOUT moving
        # any vertex (geodesic / bary_map / sources are per-vertex, so they stay valid).
        if fill_report["deleted"] > 0:
            import trimesh as _tm
            _m = _tm.Trimesh(Vd, Fd, process=False)
            _m.update_faces(_m.unique_faces())
            _m.update_faces(_m.nondegenerate_faces())
            _tm.repair.fix_winding(_m)
            Fd = np.asarray(_m.faces, np.int64)

    # The UNFILLED decimated+cleaned mesh is the CASCADE PARENT (openmesh-safe): a torn-hole
    # fill can introduce fill edges that openmesh's next QEM pass rejects ("complex edge"),
    # so the cascade MUST decimate from the unfilled mesh. The fill applies ONLY to THIS
    # level's saved output + geodesic.
    cas_V, cas_F, cas_to0, cas_src = Vd, Fd, l0_idx, source_local

    # TORN-HOLE FILL (saved output only): close decimation-torn planar holes (QEM dropped a
    # slivery patch ⇒ an L0-interior boundary loop) by re-inserting interior L0 verts
    # (guarded). No-op on clean shapes; added verts are exact L0 verts ⇒ geodesic stays exact.
    Vs, Fs, l0s, src_s = Vd, Fd, l0_idx, source_local
    torn_report = {"torn_loops": 0, "holes_filled": 0, "verts_added": 0,
                   "holes_unfilled_neck": 0}
    if fill_new_boundary and l0_boundary_mask is not None:
        Vs, Fs, l0s, torn_report = fill_torn_holes(
            Vd, Fd, l0_idx, V0, F0, D0, source_local, l0_boundary_mask,
            guard_ratio=guard_ratio, verbose=verbose)
        if torn_report["verts_added"] > 0:
            import trimesh as _tm
            _m = _tm.Trimesh(Vs, Fs, process=False)
            _m.update_faces(_m.unique_faces()); _m.update_faces(_m.nondegenerate_faces())
            _tm.repair.fix_winding(_m)
            Fs = np.asarray(_m.faces, np.int64)
            sd, sl = cKDTree(Vs).query(pool_pos, k=1)     # sources keep position (verts appended)
            src_s = sl.astype(np.int64)
            if float(sd.max()) > 1e-6:
                raise RuntimeError(f"a source moved during torn-fill (max {sd.max():.2e})")

    # geodesic / bary_map / normals / stats on the SAVED (filled) mesh
    if projector is not None:
        fv, bw, _ = projector.project_bary(Vs)
    else:
        fv, bw = level_bary_map(Vs, V0, F0, cache_path=None, verbose=False)
    dvert = barycentric_transfer(D0, fv, bw)
    dvert[:, src_s] = D0[:, pool_l0]                   # exact override at sources
    dvert = dvert.astype(np.float32)
    normals = geometric_vertex_normals(Vs, Fs)

    # fold/winding-defect proxy = miswound directed edges (0 for a consistently-wound
    # manifold; >0 signals genuine folds/tears). geom_folds_vs_L0 was dropped — it
    # over-counts on coarse meshes wherever L0 has curvature (false positives).
    _de = np.concatenate([Fs[:, [0, 1]], Fs[:, [1, 2]], Fs[:, [2, 0]]])
    _, _inv, _cnt = np.unique(_de, axis=0, return_inverse=True, return_counts=True)
    n_folds = int((_cnt[_inv] > 1).sum())
    onl0 = l0_vtree.query(Vs, k=1)[0]
    edges = undirected_edges(Fs)
    ratio = shortcut_edge_ratio(Vs, edges, l0s, D0)
    ang = min_angles_deg(Vs, Fs)
    src_err = float(np.abs(Vs[src_s] - pool_pos).max())
    new_b_frac = (new_boundary_fraction(Fs, l0s, l0_boundary_mask)
                  if l0_boundary_mask is not None else 0.0)
    stats = {"target": int(target), "V": int(len(Vs)), "F": int(len(Fs)),
             "method": method, "sources_survived": int(len(src_s)),
             "src_max_err": src_err,
             "shortcut_edges_gt20": int((ratio > 20).sum()),
             "shortcut_edges_gt8": int((ratio > 8).sum()),
             "shortcut_edges_gt_floor": int((ratio > ratio_floor).sum()),
             "ratio_floor": float(ratio_floor), "ratio_mult": float(ratio_mult),
             "guard_ratio": float(guard_ratio),
             "new_boundary_frac": float(new_b_frac),
             "max_ratio": float(ratio.max()) if len(ratio) else 0.0,
             "n_folds": n_folds,
             "onL0_max_pct": float(onl0.max() / diag * 100),
             "onL0_mean_pct": float(onl0.mean() / diag * 100),
             "frac_below_10deg": float((ang < 10).mean()),
             "min_angle": float(ang.min()) if len(ang) else 0.0,
             "bad_detected": bad_info, "fill": fill_report, "torn_fill": torn_report,
             **topology_report(Vs, Fs)}
    return {"V": Vs, "F": Fs, "to0": l0s, "normals": normals, "dvert": dvert,
            "fv": fv, "bw": bw, "source_local": src_s,
            "cas_V": cas_V, "cas_F": cas_F, "cas_to0": cas_to0, "cas_src": cas_src,
            "stats": stats}


# ---------------------------------------------------------------------------
#  Rebuild one shape  (reuse existing L0 + D0; never recompute VTP)
# ---------------------------------------------------------------------------

def _find_l0_dir(shape_root: Path) -> Path:
    cands = sorted(shape_root.glob("level_0_v*"))
    if not cands:
        raise FileNotFoundError(f"no level_0_v* under {shape_root}")
    return cands[0]


def _level_stats(V, F, to0, D0, source_local, pool_pos, l0_vtree, fill_report,
                 bad_info) -> Dict:
    diag = float(np.linalg.norm(V.max(0) - V.min(0)) + 1e-12)
    _de = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    _, _inv, _cnt = np.unique(_de, axis=0, return_inverse=True, return_counts=True)
    n_folds = int((_cnt[_inv] > 1).sum())
    onl0 = l0_vtree.query(V, k=1)[0]
    edges = undirected_edges(F)
    ratio = shortcut_edge_ratio(V, edges, to0, D0)
    ang = min_angles_deg(V, F)
    return {"V": int(len(V)), "F": int(len(F)),
            "sources_survived": int(len(source_local)),
            "src_max_err": float(np.abs(V[source_local] - pool_pos).max()),
            "shortcut_edges_gt20": int((ratio > 20).sum()),
            "shortcut_edges_gt8": int((ratio > 8).sum()),
            "max_ratio": float(ratio.max()) if len(ratio) else 0.0,
            "n_folds": n_folds,
            "onL0_max_pct": float(onl0.max() / diag * 100),
            "frac_below_10deg": float((ang < 10).mean()),
            "min_angle": float(ang.min()) if len(ang) else 0.0,
            "bad_detected": bad_info, "fill": fill_report,
            **topology_report(V, F)}


def clean_butterfly_shape(shape: str, in_root, out_root, *, ratio_mult: float = 8.0,
                          ratio_floor: float = 5.0, guard_ratio: float = 20.0,
                          max_iters: int = 8, verbose: bool = True) -> Dict:
    """Fix 1 — clean the ORIGINAL butterfly+project levels of ``shape`` in place of
    rebuilding: delete shortcut/degenerate/non-manifold vertices, fill holes with L0
    vertices (else the GUARDED midpoint-project fallback), then regenerate the bary_map +
    barycentric geodesic transfer (exact at sources, reused L0 D0, NO VTP).  Writes a NEW
    folder (L0 symlinked).  Butterfly meshes keep their good Hausdorff/slivers; only the
    shortcuts are surgically removed."""
    from scipy.spatial import cKDTree
    in_root, out_root = Path(in_root), Path(out_root)
    sin, sout = in_root / shape, out_root / shape
    sout.mkdir(parents=True, exist_ok=True)
    l0_dir = _find_l0_dir(sin)
    t0 = time.time()
    V0, F0 = load_mesh(l0_dir / "mesh.ply")
    gz = np.load(l0_dir / "gt_geodesic.npz")
    D0 = gz["dvert"].astype(np.float64)
    pool_l0 = gz["source_level0_indices"].astype(np.int64)
    pool_pos = gz["source_positions"].astype(np.float64)
    if verbose:
        print(f"[clean] {shape}: L0={l0_dir.name} V0={len(V0):,}; CGAL tree ...", flush=True)
    projector = L0Projector(V0, F0, verbose=False)
    l0_vtree = cKDTree(V0)
    if out_root != in_root and not (sout / l0_dir.name).exists():
        (sout / l0_dir.name).symlink_to(l0_dir.resolve())

    in_levels = sorted([d for d in sin.glob("level_*_v*") if not d.name.startswith("level_0_")],
                       key=lambda d: int(d.name.split("_")[1]))
    level_recs, all_stats = [], []
    for ld_in in in_levels:
        k = int(ld_in.name.split("_")[1])
        V, F = load_mesh(ld_in / "mesh.ply")
        bz = np.load(ld_in / "bary_map.npz")
        fv0 = bz["face_vertices"].astype(np.int64); bw0 = bz["bary_weights"].astype(np.float64)
        to0 = fv0[np.arange(len(fv0)), bw0.argmax(1)].astype(np.int64)   # dominant L0 vertex
        src_loc = np.load(ld_in / "source_map.npz")["source_local"].astype(np.int64)

        fill_report = {"deleted": 0, "holes_filled": 0, "holes_filled_fallback": 0,
                       "holes_unfilled_neck": 0, "verts_added": 0, "iters": 0}
        bad_idx, bad_info = detect_bad_vertices(V, F, to0, D0, src_loc,
                                                ratio_mult=ratio_mult, ratio_floor=ratio_floor)
        if len(bad_idx):
            for _it in range(max_iters):
                bad_idx, _bi = detect_bad_vertices(V, F, to0, D0, src_loc,
                                                   ratio_mult=ratio_mult, ratio_floor=ratio_floor)
                if len(bad_idx) == 0:
                    break
                V, F, to0, fr = delete_and_fill_with_L0(
                    V, F, to0, V0, F0, D0, src_loc, bad_idx, guard_ratio=guard_ratio,
                    projector=projector, fill_fallback=True, verbose=verbose)
                for key in ("deleted", "holes_filled", "holes_filled_fallback",
                            "holes_unfilled_neck", "verts_added"):
                    fill_report[key] += fr[key]
                sd, sl = cKDTree(V).query(pool_pos, k=1)
                src_loc = sl.astype(np.int64)
                if float(sd.max()) > 1e-6:
                    raise RuntimeError(f"{shape} L{k}: a source moved during clean ({sd.max():.2e})")
            fill_report["iters"] = _it + 1
            if fill_report["deleted"] > 0:
                import trimesh as _tm
                _m = _tm.Trimesh(V, F, process=False)
                _m.update_faces(_m.unique_faces()); _m.update_faces(_m.nondegenerate_faces())
                _tm.repair.fix_winding(_m)
                F = np.asarray(_m.faces, np.int64)

        fv, bw, _ = projector.project_bary(V)
        dvert = barycentric_transfer(D0, fv, bw)
        dvert[:, src_loc] = D0[:, pool_l0]
        dvert = dvert.astype(np.float32)
        normals = geometric_vertex_normals(V, F)
        stats = _level_stats(V, F, to0, D0, src_loc, pool_pos, l0_vtree, fill_report, bad_info)

        nv = len(V)
        ld = sout / f"level_{k}_v{nv}"
        for stale in sout.glob(f"level_{k}_v*"):
            if stale != ld:
                shutil.rmtree(stale, ignore_errors=True)
        ld.mkdir(parents=True, exist_ok=True)
        save_mesh(ld / "mesh.ply", V, F, normals=normals)
        np.savez_compressed(ld / "normals.npz", normals=normals.astype(np.float32))
        np.savez_compressed(ld / "source_map.npz", source_local=src_loc.astype(np.int64))
        np.savez_compressed(ld / "bary_map.npz", face_vertices=fv.astype(np.int64),
                            bary_weights=bw.astype(np.float64))
        rec = {"level": k, "dvert": dvert, "source_vertex_indices": src_loc.astype(np.int64),
               "source_positions": pool_pos, "source_level0_indices": pool_l0,
               "all_source_level0_indices": pool_l0}
        save_geodesic(ld, rec)
        vr = quick_validate_record(rec, V)
        stats.update({"dir": ld.name, "level": k, "geo_ok": bool(vr["ok"]),
                      "frac_inf": float(vr["frac_inf"])})
        all_stats.append(stats)
        level_recs.append({"level": k, "dir": ld.name, "n_verts": nv,
                           "n_faces": int(len(F))})
        if verbose:
            print(f"[clean] {shape} L{k} v={nv}: sc>20={stats['shortcut_edges_gt20']} "
                  f"folds={stats['n_folds']} onL0max={stats['onL0_max_pct']:.4f}% "
                  f"<10deg={stats['frac_below_10deg']*100:.2f}% del={fill_report['deleted']} "
                  f"fill={fill_report['holes_filled']} fb={fill_report['holes_filled_fallback']} "
                  f"neck={fill_report['holes_unfilled_neck']} geo_ok={stats['geo_ok']}", flush=True)

    total_sc = sum(s["shortcut_edges_gt20"] for s in all_stats)
    total_folds = sum(max(s["n_folds"], 0) for s in all_stats)
    max_src_err = max((s["src_max_err"] for s in all_stats), default=0.0)
    manifest = {"shape": shape, "builder": "clean_butterfly", "l0_dir": l0_dir.name,
                "n_sources": int(len(pool_l0)),
                "geodesic_transfer": "barycentric+exact_sources (reused L0 D0, no VTP)",
                "levels": level_recs, "level_stats": all_stats,
                "total_shortcut_gt20": int(total_sc), "total_folds": int(total_folds),
                "max_src_err": float(max_src_err),
                "ok": bool(total_sc == 0 and total_folds == 0 and max_src_err < 1e-6
                           and all(s["geo_ok"] for s in all_stats)),
                "build_s": round(time.time() - t0, 1)}
    (sout / "manifest_decl0.json").write_text(json.dumps(manifest, indent=1))
    if verbose:
        print(f"[clean] {shape}: DONE {len(level_recs)} levels in {manifest['build_s']}s "
              f"shortcut(>20)={total_sc} folds={total_folds} ok={manifest['ok']}", flush=True)
    return manifest


def rebuild_shape(shape: str, in_root, out_root, *, method: str = "subset",
                  targets=DEFAULT_DECL0_TARGETS, cleanup: bool = True,
                  edge_flip: bool = True, ratio_mult: float = 8.0, ratio_floor: float = 5.0,
                  backup: bool = True, curvature: bool = False, min_roundness: float = 0.15,
                  protect_curv_n: int = 0, cascade: bool = False, ladder: bool = False,
                  perlevel_ratio: bool = False, max_boundary_frac: float = 0.04,
                  l1_anchor: int = 217_600, verbose: bool = True) -> Dict:
    """Rebuild every non-L0 level of ``shape`` by decimating its existing L0
    (``method`` ∈ {``subset``, ``quadric_proj``}).  L0 is NEVER modified; its stored
    ``dvert`` (D0) is reused (no VTP).  Writes per level: ``mesh.ply``, ``normals.npz``,
    ``source_map.npz``, ``gt_geodesic.npz``, ``bary_map.npz`` + ``manifest_decl0.json``.

    V2 (2026-06-27) opt-in refinements (require ``cascade and method=='subset'``):
    ``ladder``       — insert per-shape in-memory cascade parents between L0 and the finest
                       USED level (``l1_anchor``); count from ``k=log2(|L0|/l1_anchor)`` via
                       :func:`compute_ladder_targets`. They are decimated but NOT written.
    ``perlevel_ratio`` — per-(shape, used level) ``ratio_floor``/``ratio_mult``/``guard_ratio``
                       from the fold-free butterfly reference (:func:`compute_perlevel_ratio_params`).
    ``max_boundary_frac`` — accept up to this fraction of NEW boundary verts per level (the
                       guarded cleanup leaves necks OPEN rather than re-bridging); manifest
                       ``ok`` requires every saved level under it."""
    from scipy.spatial import cKDTree
    in_root, out_root = Path(in_root), Path(out_root)
    sin, sout = in_root / shape, out_root / shape
    sout.mkdir(parents=True, exist_ok=True)
    l0_dir = _find_l0_dir(sin)
    t0 = time.time()
    if verbose:
        print(f"[rebuild] {shape}: L0={l0_dir.name} method={method}", flush=True)
    V0, F0 = load_mesh(l0_dir / "mesh.ply")
    gz = np.load(l0_dir / "gt_geodesic.npz")
    D0 = gz["dvert"].astype(np.float64)
    pool_l0 = gz["source_level0_indices"].astype(np.int64)
    pool_pos = gz["source_positions"].astype(np.float64)
    if verbose:
        print(f"[rebuild] {shape}: V0={len(V0):,} D0={D0.shape} sources={len(pool_l0)} "
              f"loaded {time.time()-t0:.1f}s; building CGAL tree + L0 kd-tree ...", flush=True)
    projector = L0Projector(V0, F0, verbose=False)
    l0_vtree = cKDTree(V0)
    l0_boundary_mask = boundary_vertex_mask(F0, len(V0))
    mr = float(min_roundness) if (curvature and min_roundness and min_roundness > 0) else None
    protect = (high_curvature_l0(V0, F0, protect_curv_n)
               if (curvature and protect_curv_n > 0) else None)
    if curvature and verbose:
        print(f"[rebuild] {shape}: curvature-aware (min_roundness={mr} "
              f"protect_top={protect_curv_n})", flush=True)

    # V2: in-memory ladder cascade parents + per-(shape,level) cleanup thresholds.
    use_v2 = bool(cascade and method == "subset")
    ladder_targets = (compute_ladder_targets(len(V0), l1_anchor)
                      if (ladder and use_v2) else [])
    plevel = (compute_perlevel_ratio_params(sin, V0, D0, l0_vtree, list(targets),
                                            verbose=verbose)
              if (perlevel_ratio and use_v2) else None)
    if verbose and ladder_targets:
        print(f"[rebuild] {shape}: ladder (in-memory, not saved) {ladder_targets}", flush=True)

    if backup and out_root == in_root:
        bdir = sout / "_prebuild_decl0"
        if not bdir.exists():
            bdir.mkdir()
            for d in sorted(sin.glob("level_*")):
                if d.name.startswith("level_0_"):
                    continue
                shutil.move(str(d), str(bdir / d.name))
            if verbose:
                print(f"[rebuild] {shape}: backed up old non-L0 levels -> {bdir.name}",
                      flush=True)

    # If L0 lives in a different in_root, expose it in out_root so the tree is
    # self-contained for downstream validators (symlink, no copy of the big files).
    if out_root != in_root and not (sout / l0_dir.name).exists():
        (sout / l0_dir.name).symlink_to(l0_dir.resolve())

    level_recs, all_stats = [], []
    cas_V = cas_F = cas_to0 = cas_src = None      # cascade parent (None ⇒ decimate from L0)

    # Ladder pre-pass: decimate L0 -> ... -> l1_anchor through the in-memory ladder targets
    # (NOT saved). Each becomes the cascade parent of the next; uses the GLOBAL cleanup floor.
    for lt in ladder_targets:
        # Ladder levels are cascade-only (never saved) ⇒ no torn-hole fill (fill goes into the
        # saved output only; an unfilled mesh is what openmesh decimates next).
        lo = build_level_from_L0(V0, F0, D0, pool_l0, pool_pos, lt, method=method,
                                 cleanup=cleanup, edge_flip=edge_flip, ratio_mult=ratio_mult,
                                 ratio_floor=ratio_floor, guard_ratio=20.0,
                                 l0_boundary_mask=l0_boundary_mask, fill_new_boundary=False,
                                 projector=projector,
                                 l0_vtree=l0_vtree, min_roundness=mr, protect_l0=protect,
                                 src_V=cas_V, src_F=cas_F, src_to0=cas_to0,
                                 src_source_local=cas_src, verbose=verbose)
        cas_V, cas_F, cas_to0, cas_src = lo["cas_V"], lo["cas_F"], lo["cas_to0"], lo["cas_src"]
        if verbose:
            print(f"[rebuild] {shape} ladder v={lo['cas_V'].shape[0]} (parent, not saved)",
                  flush=True)

    for k, tgt in enumerate(targets, start=1):
        rf, rm, gr = ratio_floor, ratio_mult, 20.0
        if plevel is not None:
            p = plevel[k - 1]; rf, rm, gr = p["floor"], p["mult"], p["guard"]
        out = build_level_from_L0(V0, F0, D0, pool_l0, pool_pos, tgt, method=method,
                                  cleanup=cleanup, edge_flip=edge_flip, ratio_mult=rm,
                                  ratio_floor=rf, guard_ratio=gr,
                                  l0_boundary_mask=l0_boundary_mask, projector=projector,
                                  l0_vtree=l0_vtree, min_roundness=mr, protect_l0=protect,
                                  src_V=cas_V, src_F=cas_F, src_to0=cas_to0,
                                  src_source_local=cas_src, verbose=verbose)
        if cascade and method == "subset":        # next level decimates the UNFILLED parent
            cas_V, cas_F, cas_to0, cas_src = (out["cas_V"], out["cas_F"], out["cas_to0"],
                                              out["cas_src"])
        nv = out["V"].shape[0]
        ld = sout / f"level_{k}_v{nv}"
        for stale in sout.glob(f"level_{k}_v*"):
            if stale != ld:
                shutil.rmtree(stale, ignore_errors=True)
        ld.mkdir(parents=True, exist_ok=True)
        save_mesh(ld / "mesh.ply", out["V"], out["F"], normals=out["normals"])
        np.savez_compressed(ld / "normals.npz", normals=out["normals"].astype(np.float32))
        np.savez_compressed(ld / "source_map.npz",
                            source_local=out["source_local"].astype(np.int64))
        np.savez_compressed(ld / "bary_map.npz",
                            face_vertices=out["fv"].astype(np.int64),
                            bary_weights=out["bw"].astype(np.float64))
        rec = {"level": k, "dvert": out["dvert"],
               "source_vertex_indices": out["source_local"].astype(np.int64),
               "source_positions": pool_pos, "source_level0_indices": pool_l0,
               "all_source_level0_indices": pool_l0}
        save_geodesic(ld, rec)
        vr = quick_validate_record(rec, out["V"])
        out["stats"].update({"dir": ld.name, "geo_ok": bool(vr["ok"]),
                             "self_zero_ok": bool(vr["self_zero_ok"]),
                             "frac_inf": float(vr["frac_inf"])})
        all_stats.append(out["stats"])
        level_recs.append({"level": k, "dir": ld.name, "n_verts": nv,
                           "n_faces": int(out["F"].shape[0])})
        if verbose:
            s = out["stats"]
            print(f"[rebuild] {shape} L{k} v={nv}: floor={s['ratio_floor']:.1f} "
                  f"sc>20={s['shortcut_edges_gt20']} sc>floor={s['shortcut_edges_gt_floor']} "
                  f"maxR={s['max_ratio']:.2f} folds={s['n_folds']} onL0max={s['onL0_max_pct']:.4f}% "
                  f"srcErr={s['src_max_err']:.1e} <10deg={s['frac_below_10deg']*100:.2f}% "
                  f"newBnd={s['new_boundary_frac']*100:.2f}% nm={s['nonmanifold_edges']} "
                  f"geo_ok={s['geo_ok']} neck={s['fill']['holes_unfilled_neck']}", flush=True)

    total_sc = sum(s["shortcut_edges_gt20"] for s in all_stats)
    total_folds = sum(max(s["n_folds"], 0) for s in all_stats)
    max_src_err = max(s["src_max_err"] for s in all_stats) if all_stats else 0.0
    max_new_bnd = max((s.get("new_boundary_frac", 0.0) for s in all_stats), default=0.0)
    bnd_ok = bool(max_new_bnd <= max_boundary_frac)
    manifest = {"shape": shape, "builder": "decimate_l0", "method": method,
                "cascade": bool(cascade and method == "subset"),
                "ladder": list(ladder_targets), "perlevel_ratio": bool(plevel is not None),
                "perlevel_params": plevel, "max_boundary_frac": float(max_boundary_frac),
                "targets": list(targets), "cleanup": bool(cleanup),
                "edge_flip": bool(edge_flip), "l0_dir": l0_dir.name,
                "n_sources": int(len(pool_l0)),
                "geodesic_transfer": "barycentric+exact_sources (reused L0 D0, no VTP)",
                "levels": level_recs, "level_stats": all_stats,
                "total_shortcut_gt20": int(total_sc), "total_folds": int(total_folds),
                "max_src_err": float(max_src_err), "max_new_boundary_frac": float(max_new_bnd),
                "ok": bool(total_sc == 0 and total_folds == 0 and max_src_err < 1e-6
                           and bnd_ok and all(s["geo_ok"] for s in all_stats)),
                "build_s": round(time.time() - t0, 1)}
    (sout / "manifest_decl0.json").write_text(json.dumps(manifest, indent=1))
    if verbose:
        print(f"[rebuild] {shape}: DONE {len(level_recs)} levels in {manifest['build_s']}s  "
              f"method={method} shortcut(>20)={total_sc} folds={total_folds} "
              f"maxSrcErr={max_src_err:.1e} maxNewBnd={max_new_bnd*100:.2f}% ok={manifest['ok']}",
              flush=True)
    return manifest
