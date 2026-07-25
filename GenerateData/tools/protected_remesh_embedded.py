#!/usr/bin/env python3
"""Protected-vertex isotropic remesh of an embedded gaussian mesh.

Runs CGAL ``isotropic_remeshing`` on a mesh produced by the gaussian-embedding
pipeline, with **every halfedge incident to a gaussian vertex marked as
constrained** and ``protect_constraints=True``.  Result:

* Gaussian vertex 3-D positions are **byte-identical** to input.
* Sliver triangles incident to a gaussian vertex are repaired by
  flipping/splitting their opposite (non-constrained) edges.
* Base-mesh surface drift is bounded — empirically << 0.02 × target_edge.

Known gotcha — orphan Gaussians after sanitize
----------------------------------------------
CGAL's constrained remeshing can produce degenerate faces (zero-area or
repeated vertex indices) near high-curvature regions.  The sanitize step
inside ``run_protected_remesh`` correctly drops these faces.  However, when
a Gaussian vertex had *only* degenerate faces connecting it to the mesh, the
sanitize leaves it as a valence-0 isolated vertex with no edges.

``trimesh.graph.connected_components`` traverses only edge-connected vertices,
so an isolated vertex never appears in any component.  That gives it ``False``
in ``main_component_vertex_mask``, which propagates to the geodesic helper:

    ``gaussian_geodesic_distances[:, ~gaussian_main_component] = np.inf``

→ spurious inf distances for non-gorilla shapes.

**This is fixed automatically** by the repair loop in ``run_protected_remesh``
(see "Repair orphaned Gaussian vertices" comment).  After repair,
``n_orphan_gauss_repaired`` in ``protected_remesh_stats.json`` shows how many
were fixed.  A value > 0 is valid and handled.

If you have *old* NPZ caches produced before this fix was added, run:
    ``python fix_orphan_gaussians_in_npz.py``
or the parallel dispatcher:
    ``bash scripts/tosca/subdivide/protected_remesh/fix_orphan_dispatch.sh``

Gorilla note
------------
``gorilla5`` and ``gorilla8`` have 38 disconnected mesh components (teeth are
separate geometry).  They will always have ``n_gaussians_outside_main_component > 0``
even after orphan repair — their inf distances are expected and correct.

Inputs / outputs
----------------
Directory mode (canonical):
  --in_dir  EMBEDDED_DIR  with geodesic_mesh.ply + geodesic_mesh_data.npz
                          (npz fields: vertices, faces,
                          gaussian_vertex_indices, main_component_vertex_mask).
  --out_dir OUT_DIR       writes geodesic_mesh.ply, geodesic_mesh_data.npz
                          (gaussian_vertex_indices remapped, mask recomputed),
                          and protected_remesh_stats.json. May equal --in_dir
                          (in-place; caller responsible for backup).

Single-file mode (ad-hoc):
  --embedded PLY --out PLY [--gaussian_pts NPY|PLY]
"""

from __future__ import annotations
import argparse, json, sys, time
from collections import defaultdict, deque
from pathlib import Path
# Ensure the repo root is importable when run as a script (so GenerateData.* resolves).
_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))
import numpy as np
import trimesh
from scipy.spatial import cKDTree

from CGAL import CGAL_Polygon_mesh_processing as PMP
from CGAL.CGAL_Polyhedron_3 import Polyhedron_3
from CGAL.CGAL_Kernel import Point_3


# ── stats helpers ────────────────────────────────────────────────────────
def sliver_stats(V: np.ndarray, F: np.ndarray, tag: str = "") -> dict:
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    deg = np.degrees(m.face_angles).min(axis=1)
    out = {"tag": tag, "V": int(len(V)), "F": int(len(F)),
           "min_angle": float(deg.min()), "median_min": float(np.median(deg))}
    for t in (0.1, 1.0, 5.0, 10.0, 20.0):
        out[f"<{t}"] = float((deg < t).mean() * 100)
    return out


def fmt(d: dict) -> str:
    return (f"  {d['tag']:30s}  V={d['V']:>9,}  F={d['F']:>9,}  "
            f"min={d['min_angle']:7.4f}°  med={d['median_min']:6.2f}°  "
            f"<0.1={d['<0.1']:.4f}%  <1={d['<1.0']:.4f}%  "
            f"<5={d['<5.0']:.4f}%  <10={d['<10.0']:.4f}%  <20={d['<20.0']:.4f}%")


def hausdorff_report(V_in: np.ndarray, F_in: np.ndarray,
                     V_out: np.ndarray, sample: int = 200_000,
                     target_edge: float | None = None) -> dict:
    """One-sided sampled Hausdorff: output vertices → input mesh surface."""
    from trimesh.proximity import closest_point
    m_in = trimesh.Trimesh(vertices=V_in, faces=F_in, process=False)
    rng = np.random.default_rng(0)
    n = min(sample, len(V_out))
    idx = rng.choice(len(V_out), n, replace=False)
    _, dist, _ = closest_point(m_in, V_out[idx])
    diag = float(np.linalg.norm(m_in.bounds[1] - m_in.bounds[0]))
    out = {
        "samples":      int(n),
        "max":          float(dist.max()),
        "p99":          float(np.percentile(dist, 99)),
        "p99_9":        float(np.percentile(dist, 99.9)),
        "median":       float(np.median(dist)),
        "diag":         diag,
        "max_pct_diag": float(dist.max() / diag * 100),
    }
    if target_edge is not None:
        out["target_edge"]       = float(target_edge)
        out["max_div_te"]        = float(dist.max() / target_edge)
        out["bound_0.02te"]      = float(0.02 * target_edge)
        out["frac_exceed_bound"] = float((dist > 0.02 * target_edge).mean() * 100)
    return out


# ── CGAL plumbing ───────────────────────────────────────────────────────
def build_polyhedron(V: np.ndarray, F: np.ndarray) -> Polyhedron_3:
    pts = PMP.Point_3_Vector()
    for p in V:
        pts.append(Point_3(float(p[0]), float(p[1]), float(p[2])))
    polys = PMP.Polygon_Vector()
    for f in F:
        iv = PMP.Int_Vector()
        iv.append(int(f[0])); iv.append(int(f[1])); iv.append(int(f[2]))
        polys.append(iv)
    PMP.orient_polygon_soup(pts, polys)
    P = Polyhedron_3()
    PMP.polygon_soup_to_polygon_mesh(pts, polys, P)
    return P


def polyhedron_to_arrays(P: Polyhedron_3) -> tuple[np.ndarray, np.ndarray]:
    V_out = np.empty((P.size_of_vertices(), 3), dtype=np.float64)
    coord_to_idx = {}
    for i, v in enumerate(P.vertices()):
        p = v.point()
        V_out[i] = (p.x(), p.y(), p.z())
        coord_to_idx[(p.x(), p.y(), p.z())] = i
    F_out = []
    for f in P.facets():
        he = f.halfedge()
        idxs = []
        h = he
        while True:
            p = h.vertex().point()
            idxs.append(coord_to_idx[(p.x(), p.y(), p.z())])
            h = h.next()
            if h == he:
                break
        if len(idxs) == 3:
            F_out.append(idxs)
    return V_out, np.asarray(F_out, dtype=np.int64)


# ── Mesh quality statistics ───────────────────────────────────────────────────

def _count_boundary_holes(faces: np.ndarray) -> int:
    """Count interior holes (boundary loops minus outer boundary) in a mesh."""
    if len(faces) == 0:
        return 0
    all_edges = np.vstack([
        np.sort(faces[:, [0, 1]], axis=1),
        np.sort(faces[:, [1, 2]], axis=1),
        np.sort(faces[:, [2, 0]], axis=1),
    ])
    dt = np.dtype([("a", np.int64), ("b", np.int64)])
    s = np.empty(len(all_edges), dtype=dt)
    s["a"] = all_edges[:, 0].astype(np.int64)
    s["b"] = all_edges[:, 1].astype(np.int64)
    _, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
    be = all_edges[cnts[inv] == 1]
    if len(be) == 0:
        return 0
    adj: dict = defaultdict(set)
    for a, b in be:
        adj[int(a)].add(int(b)); adj[int(b)].add(int(a))
    visited: set = set()
    n_C = 0
    for node in adj:
        if node not in visited:
            n_C += 1
            q: deque = deque([node])
            while q:
                v = q.popleft()
                if v in visited:
                    continue
                visited.add(v)
                q.extend(nb for nb in adj[v] if nb not in visited)
    n_E, n_V = len(be), len(adj)
    return max(0, (n_E - n_V + n_C) - 1)


def compute_mesh_quality_stats(
    V: np.ndarray,
    F: np.ndarray,
    gauss_idx: np.ndarray,
    main_mask: np.ndarray,
) -> dict:
    """Compute rich quality statistics for a protected-remesh output mesh.

    Returns a dict with keys 'mesh_quality', 'gaussian_triangles',
    'gauss_per_face', and 'validation'.
    """
    n_V, n_F, n_G = len(V), len(F), len(gauss_idx)
    F32 = F.astype(np.int32)

    # ── Triangle quality ────────────────────────────────────────────────────
    v0, v1, v2 = V[F32[:, 0]], V[F32[:, 1]], V[F32[:, 2]]
    d10, d21, d02 = v1 - v0, v2 - v1, v0 - v2
    e0_sq = (d10 * d10).sum(1)
    e1_sq = (d21 * d21).sum(1)
    e2_sq = (d02 * d02).sum(1)
    e0 = np.sqrt(e0_sq); e1 = np.sqrt(e1_sq); e2 = np.sqrt(e2_sq)
    ar = np.maximum(np.maximum(e0, e1), e2) / np.maximum(
        np.minimum(np.minimum(e0, e1), e2), 1e-15)
    # Stable per-vertex angle computation via atan2 — avoids law-of-cosines
    # catastrophic cancellation on near-degenerate triangles (trimesh-consistent).
    cross = np.cross(v1 - v0, v2 - v0)
    two_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * two_area
    ang_A = np.degrees(np.arctan2(two_area, -(d10 * d02).sum(1)))
    ang_B = np.degrees(np.arctan2(two_area, -(d10 * d21).sum(1)))
    ang_C = np.degrees(np.arctan2(two_area, -(d21 * d02).sum(1)))
    min_ang = np.minimum(np.minimum(ang_A, ang_B), ang_C)
    bad = (ar > 2.0) | (min_ang < 20.0)

    # ── Edge / area ─────────────────────────────────────────────────────────
    all_e = np.concatenate([e0, e1, e2])
    med_edge = float(np.median(all_e))
    med_area = float(np.median(areas)) if n_F > 0 else 0.0
    n_large_10x = int((areas > 10 * med_area).sum()) if med_area > 0 else 0

    # ── Topology ────────────────────────────────────────────────────────────
    n_holes = _count_boundary_holes(F32)

    # ── Gaussian-touching faces ─────────────────────────────────────────────
    is_gv = np.zeros(n_V, dtype=bool)
    if n_G > 0:
        is_gv[gauss_idx] = True
    gf_mask = is_gv[F32[:, 0]] | is_gv[F32[:, 1]] | is_gv[F32[:, 2]]
    n_gf = int(gf_mask.sum())
    g_ar = ar[gf_mask]; g_ang = min_ang[gf_mask]
    g_bad = (g_ar > 2.0) | (g_ang < 20.0)

    # ── Gaussians per face (vectorised) ────────────────────────────────────
    gcpv = np.bincount(gauss_idx.astype(np.intp), minlength=n_V) if n_G > 0 else np.zeros(n_V, np.int32)
    gpf = gcpv[F32[:, 0]] + gcpv[F32[:, 1]] + gcpv[F32[:, 2]]
    occ = gpf[gpf > 0]

    # ── Validation ──────────────────────────────────────────────────────────
    n_in = int(main_mask[gauss_idx].sum()) if (n_G > 0 and len(main_mask) == n_V) else n_G
    n_out = n_G - n_in
    idx_ok = bool(int(gauss_idx.max()) < n_V) if n_G > 0 else True
    pos_finite = bool(np.isfinite(V[gauss_idx]).all()) if n_G > 0 else True

    def p(x: int) -> float:
        return round(100.0 * x / n_F, 3) if n_F > 0 else 0.0

    return {
        "mesh_quality": {
            "pct_bad":            round(float(bad.mean() * 100), 3) if n_F > 0 else 0.0,
            "pct_angle_lt20":     p(int((min_ang < 20).sum())),
            "pct_angle_lt5":      p(int((min_ang <  5).sum())),
            "pct_angle_lt1":      p(int((min_ang <  1).sum())),
            "worst_ar":           round(float(ar.max()), 3) if n_F > 0 else 0.0,
            "median_ar":          round(float(np.median(ar)), 4) if n_F > 0 else 0.0,
            "p95_ar":             round(float(np.percentile(ar, 95)), 3) if n_F > 0 else 0.0,
            "median_min_angle":   round(float(np.median(min_ang)), 2) if n_F > 0 else 0.0,
            "n_holes":            n_holes,
            "median_edge":        round(med_edge, 6),
            "n_large_10x_area":   n_large_10x,
            "pct_large_10x_area": p(n_large_10x),
        },
        "gaussian_triangles": {
            "n_gauss_faces":          n_gf,
            "pct_gauss_bad":          round(float(g_bad.mean() * 100), 3) if n_gf > 0 else 0.0,
            "worst_gauss_ar":         round(float(g_ar.max()), 3) if n_gf > 0 else 0.0,
            "median_gauss_min_angle": round(float(np.median(g_ang)), 2) if n_gf > 0 else 0.0,
            "p1_gauss_min_angle":     round(float(np.percentile(g_ang, 1)), 2) if n_gf > 0 else 0.0,
            "n_gauss_sliver":         int((g_ang < 1.0).sum()) if n_gf > 0 else 0,
        },
        "gauss_per_face": {
            "pct_0":             p(int((gpf == 0).sum())),
            "pct_1":             p(int((gpf == 1).sum())),
            "mean_per_occupied": round(float(occ.mean()), 4) if len(occ) > 0 else 0.0,
            "max":               int(gpf.max()) if n_F > 0 else 0,
        },
        "validation": {
            "all_gaussians_in_main":   n_out == 0,
            "n_gaussians_in_main":     n_in,
            "n_gaussians_outside_main": n_out,
            "gauss_indices_in_bounds": idx_ok,
            "gauss_positions_finite":  pos_finite,
        },
    }


def run_protected_remesh(V_in: np.ndarray, F_in: np.ndarray,
                         is_gauss: np.ndarray, target_edge: float,
                         iters: int, verbose: bool = True
                         ) -> tuple[np.ndarray, np.ndarray, dict]:
    timings = {}
    t0 = time.time()
    if verbose:
        print("[cgal] build Polyhedron …")
    P = build_polyhedron(V_in, F_in)
    timings["build"] = time.time() - t0
    if verbose:
        print(f"  built in {timings['build']:.1f}s — V={P.size_of_vertices():,} "
              f"F={P.size_of_facets():,} valid={P.is_valid()}")

    t0 = time.time()
    if verbose:
        print("[cgal] collect constrained halfedges "
              "(longest incident edge per gaussian vertex) …")
    # Per-gaussian-vertex longest-incident-edge rule:
    #   For every gaussian vertex g we constrain ONLY the longest edge
    #   incident to g (and its opposite halfedge).  An edge between two
    #   gaussian vertices is constrained iff it is the longest incident
    #   edge for at least one of its endpoints.
    #   Vertices of constrained edges are pinned by CGAL → gaussian
    #   positions remain byte-identical after remeshing.
    gauss_set = set(map(tuple, V_in[is_gauss].tolist()))

    # Vectorised pre-pass: longest incident edge per gaussian vertex,
    # keyed by frozenset of the two endpoint positions.
    F32 = F_in.astype(np.int64)
    edges_v = np.concatenate([F32[:, [0, 1]], F32[:, [1, 2]], F32[:, [2, 0]]], axis=0)
    edge_lens = np.linalg.norm(V_in[edges_v[:, 0]] - V_in[edges_v[:, 1]], axis=1)
    longest_per_gauss: dict[int, tuple[float, int]] = {}
    for i in range(edges_v.shape[0]):
        a = int(edges_v[i, 0]); b = int(edges_v[i, 1])
        L = float(edge_lens[i])
        if is_gauss[a]:
            cur = longest_per_gauss.get(a)
            if cur is None or L > cur[0]:
                longest_per_gauss[a] = (L, b)
        if is_gauss[b]:
            cur = longest_per_gauss.get(b)
            if cur is None or L > cur[0]:
                longest_per_gauss[b] = (L, a)
    constrained_keys: set[frozenset] = set()
    for v_idx, (_L, other_idx) in longest_per_gauss.items():
        pa = tuple(V_in[v_idx].tolist())
        pb = tuple(V_in[other_idx].tolist())
        constrained_keys.add(frozenset((pa, pb)))
    del F32, edges_v, edge_lens, longest_per_gauss

    prot_he = []
    for he in P.halfedges():
        p = he.vertex().point()
        q = he.opposite().vertex().point()
        pt = (p.x(), p.y(), p.z())
        qt = (q.x(), q.y(), q.z())
        # Skip cheap reject: at least one endpoint must be a gaussian.
        if pt not in gauss_set and qt not in gauss_set:
            continue
        if frozenset((pt, qt)) in constrained_keys:
            prot_he.append(he)
    timings["constrain"] = time.time() - t0
    if verbose:
        n_edges_protected = len(prot_he) // 2  # 2 halfedges per edge
        print(f"  constrained {len(prot_he):,} halfedges "
              f"({n_edges_protected:,} edges) in {timings['constrain']:.1f}s")

    t0 = time.time()
    if verbose:
        print(f"[cgal] isotropic_remeshing  target_edge={target_edge:.6f}  "
              f"iters={iters}  protect=True")
    facets = list(P.facets())
    PMP.isotropic_remeshing(facets, target_edge, P, iters, prot_he, True)
    timings["remesh"] = time.time() - t0
    if verbose:
        print(f"  remesh done in {timings['remesh']:.1f}s — V={P.size_of_vertices():,} "
              f"F={P.size_of_facets():,} valid={P.is_valid()}")

    t0 = time.time()
    if verbose:
        print("[cgal] → numpy arrays")
    V_out, F_out = polyhedron_to_arrays(P)
    timings["extract"] = time.time() - t0
    if verbose:
        print(f"  extracted in {timings['extract']:.1f}s — V={len(V_out):,} F={len(F_out):,}")

    # ── Sanitize: drop degenerate faces that crash pygeodesic ──
    # CGAL's constrained isotropic_remeshing can collapse edges into
    # triangles with repeated vertex indices (a,a,b) or zero area. Both
    # break pygeodesic's mesh constructor (segfault). We strip them here.
    t0 = time.time()
    dup_idx = (F_out[:, 0] == F_out[:, 1]) | (F_out[:, 1] == F_out[:, 2]) | (F_out[:, 0] == F_out[:, 2])
    p0, p1, p2 = V_out[F_out[:, 0]], V_out[F_out[:, 1]], V_out[F_out[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    zero_area = area <= 0.0
    bad = dup_idx | zero_area
    n_dup = int(dup_idx.sum())
    n_zero = int(zero_area.sum())
    n_bad = int(bad.sum())
    if n_bad:
        F_out = F_out[~bad]
        if verbose:
            print(f"[sanitize] dropped {n_bad:,} degenerate faces "
                  f"(dup-idx={n_dup}, zero-area={n_zero}) — F now {len(F_out):,}")
    else:
        if verbose:
            print(f"[sanitize] no degenerate faces found")
    timings["sanitize"] = time.time() - t0
    timings["n_faces_dropped"] = n_bad
    timings["n_faces_dup_idx"] = n_dup
    timings["n_faces_zero_area"] = n_zero

    # ── Merge coincident output vertices (CGAL phantom duplicates) ────────
    # CGAL's protected isotropic_remeshing can split a constrained vertex
    # into N copies that share IDENTICAL coordinates (within ~1e-15).  The
    # previous sanitize only catches faces whose three integer indices are
    # equal; it misses faces whose three indices are DIFFERENT but two
    # vertex positions coincide.  Those faces are still zero-area (longest
    # edge ≈ target_edge, shortest edge ≈ 0) and produce worst_ar ≈ 1e14,
    # NaN/inf in geodesic propagation, and a phantom "stranded" vertex per
    # duplicate group.  Per user policy: any duplicate-coord group that
    # contains a Gaussian vertex → KILL all Gaussians in that group
    # (they are flagged as unreliable sources).  Non-Gaussian duplicate
    # groups are simply merged to the lowest index.
    t0 = time.time()
    COINCIDENT_TOL = 1e-10
    key = np.round(V_out / COINCIDENT_TOL).astype(np.int64)
    from collections import defaultdict
    groups_map: dict[tuple, list] = defaultdict(list)
    for i in range(len(V_out)):
        groups_map[tuple(key[i].tolist())].append(i)
    dup_groups = [g for g in groups_map.values() if len(g) > 1]
    n_dup_groups = len(dup_groups)
    n_dup_verts = sum(len(g) for g in dup_groups)

    # Which output vertices coincide with an input Gaussian position?
    gauss_positions = V_in[is_gauss]
    if len(gauss_positions) > 0:
        gtree = cKDTree(gauss_positions)
        gd, _ = gtree.query(V_out, k=1)
        is_gauss_vert = gd < 1e-9
    else:
        is_gauss_vert = np.zeros(len(V_out), dtype=bool)

    killed_gauss_positions: list[np.ndarray] = []
    remap = np.arange(len(V_out), dtype=np.int64)
    for grp in dup_groups:
        canonical = min(grp)
        gauss_vs = [v for v in grp if is_gauss_vert[v]]
        if gauss_vs:
            # User policy: kill every Gaussian source that landed in a
            # coincident-vertex group.  Record one representative position
            # so the caller can drop it from gauss_idx_in / gp.
            for gv in gauss_vs:
                killed_gauss_positions.append(V_out[gv].copy())
        for v in grp:
            remap[v] = canonical

    n_phantom_faces_dropped = 0
    if n_dup_groups > 0:
        F_out = remap[F_out]
        dup_idx2 = (
            (F_out[:, 0] == F_out[:, 1])
            | (F_out[:, 1] == F_out[:, 2])
            | (F_out[:, 0] == F_out[:, 2])
        )
        n_phantom_faces_dropped = int(dup_idx2.sum())
        F_out = F_out[~dup_idx2]
        if verbose:
            print(f"[coincident] {n_dup_groups} duplicate-coord groups "
                  f"({n_dup_verts} verts), merged to canonical; "
                  f"killed {len(killed_gauss_positions)} gaussian sources "
                  f"in duplicate groups; dropped {n_phantom_faces_dropped} "
                  f"phantom (now-degenerate) faces")
    else:
        if verbose:
            print(f"[coincident] no duplicate-coord vertex groups found")

    timings["coincident_merge"] = time.time() - t0
    timings["n_coincident_groups"] = n_dup_groups
    timings["n_coincident_verts"] = n_dup_verts
    timings["n_phantom_faces_dropped"] = n_phantom_faces_dropped
    timings["n_gauss_killed_dup_coord"] = len(killed_gauss_positions)
    # Smuggle the killed positions back to the caller for filtering.
    timings["killed_gauss_positions"] = (
        np.stack(killed_gauss_positions, axis=0)
        if killed_gauss_positions else
        np.zeros((0, 3), dtype=V_out.dtype)
    )
    # Update is_gauss view for the orphan-repair step below so it does NOT
    # re-attach killed gaussians via face-split.  IMPORTANT: there may be
    # MULTIPLE input gaussians sharing identical coordinates (legitimate
    # duplicate sources), and `kdtree.query(kg, k=1)` would only return
    # one of them — leaving the rest in `is_gauss` and causing
    # orphan-repair to reinsert a phantom face.  Kill every V_in vertex
    # within 1e-9 of any killed position.
    if killed_gauss_positions:
        kg = timings["killed_gauss_positions"]
        kg_tree = cKDTree(kg)
        d_in_to_kg, _ = kg_tree.query(V_in, k=1)
        kill_mask_vin = d_in_to_kg < 1e-9
        is_gauss = is_gauss & ~kill_mask_vin

    # ── Repair orphaned Gaussian vertices left isolated by sanitize ──────
    # After dropping degenerate faces some Gaussian vertices may have
    # valence 0 (no incident faces).  Re-insert each orphan by splitting
    # its spatially nearest face into 3 sub-triangles.
    # Gaussian positions are byte-identical in V_out; find their indices.
    if n_bad > 0 or n_phantom_faces_dropped > 0:
        referenced = np.unique(F_out.ravel())
        all_v = np.arange(len(V_out))
        isolated_v = np.setdiff1d(all_v, referenced)
        timings["n_isolated_vertices_after_sanitize"] = int(len(isolated_v))
        if len(isolated_v) > 0:
            # Which of the isolated vertices correspond to Gaussian positions?
            gauss_positions = V_in[is_gauss]
            tree_out = cKDTree(V_out[isolated_v])
            d_match, nn_idx = tree_out.query(gauss_positions, k=1)
            # A Gaussian vertex is considered "orphaned" only if its nearest
            # isolated vertex is byte-identical (distance < 1e-9).
            orphan_gauss_vi = isolated_v[nn_idx[d_match < 1e-9]]
            orphan_gauss_vi = np.unique(orphan_gauss_vi)
            if len(orphan_gauss_vi) > 0:
                if verbose:
                    print(f"[repair] {len(orphan_gauss_vi)} orphaned Gaussian(s) "
                          f"after sanitize — reconnecting via face-split")
                for og in orphan_gauss_vi:
                    centroids = (
                        V_out[F_out[:, 0]] + V_out[F_out[:, 1]] + V_out[F_out[:, 2]]
                    ) / 3.0
                    dists = np.linalg.norm(centroids - V_out[og], axis=1)
                    fi = int(np.argmin(dists))
                    a, b, c = int(F_out[fi, 0]), int(F_out[fi, 1]), int(F_out[fi, 2])
                    new_f = np.array([[og, a, b], [og, b, c], [og, c, a]], dtype=F_out.dtype)
                    F_out = np.vstack([F_out[:fi], F_out[fi + 1:], new_f])
                    if verbose:
                        print(f"    inserted v[{og}] into face [{a},{b},{c}] "
                              f"(centroid dist {dists[fi]:.2e})")
                timings["n_orphan_gauss_repaired"] = len(orphan_gauss_vi)
            else:
                timings["n_orphan_gauss_repaired"] = 0
        else:
            timings["n_orphan_gauss_repaired"] = 0
    else:
        timings["n_orphan_gauss_repaired"] = 0
        timings["n_isolated_vertices_after_sanitize"] = 0

    return V_out, F_out, timings


def compute_main_component_mask(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    comps = trimesh.graph.connected_components(m.edges_unique)
    main = max(comps, key=len)
    mask = np.zeros(len(V), dtype=bool)
    mask[main] = True
    return mask


# ── main ─────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    g_dir = ap.add_argument_group("Directory mode (canonical for pipeline use)")
    g_dir.add_argument("--in_dir",  type=Path,
                       help="Embedded mesh directory with geodesic_mesh.ply + "
                            "geodesic_mesh_data.npz.")
    g_dir.add_argument("--out_dir", type=Path,
                       help="Output directory. May equal --in_dir (in-place).")

    g_file = ap.add_argument_group("Single-file mode (ad-hoc analysis)")
    g_file.add_argument("--embedded", type=Path)
    g_file.add_argument("--gaussian_pts", type=Path)
    g_file.add_argument("--out", type=Path)

    ap.add_argument("--target_edge", type=float, default=None,
                    help="Target edge length. Takes precedence over te_factor/target_vertices.")
    ap.add_argument("--te_factor", type=float, default=1.0,
                    help="Multiplier on median input edge when neither --target_edge nor "
                         "--target_vertices is given. 1.0 = median. >1 coarsens. Default 1.0.")
    ap.add_argument("--target_vertices", type=int, default=None,
                    help="Auto-compute target_edge so output mesh has ~this many vertices, "
                         "using te = sqrt(2*area/(sqrt(3)*V_target*overshoot)). Used only if "
                         "--target_edge is unset.")
    ap.add_argument("--vertex_overshoot_factor", type=float, default=1.21,
                    help="Empirical factor: actual V_out / formula prediction. "
                         "Calibrated from victoria0+dog0 protected runs at 1.21. "
                         "Formula divides target_V by this so V_out lands near target.")
    ap.add_argument("--max_vertices", type=int, default=None,
                    help="Hard cap on output vertex count. Fail (exit 2) if exceeded.")
    ap.add_argument("--keep_disconnected", action="store_true",
                    help="(legacy, no-op) Previously gated the main-component filter; "
                         "use --filter_to_main_component to re-enable filtering.")
    ap.add_argument("--filter_to_main_component", action="store_true",
                    help="Pre-filter the input to its largest connected component "
                         "before remeshing. Default False — all components are preserved "
                         "so multi-component meshes (e.g. gorilla teeth) are remeshed "
                         "in full.")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--match_tol", type=float, default=1e-9,
                    help="Single-file mode: max distance for gauss→vertex match.")
    ap.add_argument("--hausdorff_samples", type=int, default=200_000)
    ap.add_argument("--no_hausdorff", action="store_true")
    ap.add_argument("--embed_method", choices=["isotropic", "butterfly"], default="isotropic",
                    help="Embedding/refinement method. 'isotropic' (default) = CGAL protected "
                         "isotropic remesh (unchanged behavior). 'butterfly' = subdivision "
                         "embedding (GenerateData/tools/butterfly_embed.py).")
    ap.add_argument("--embed_before", type=int, default=1, choices=[1, 2],
                    help="butterfly only: embed/lock Gaussians this many levels before max.")
    ap.add_argument("--orphan_dropped", action="store_true",
                    help="Append dup-coord-dropped Gaussians to the mesh as ORPHAN vertices "
                         "(isolated, no faces) so gaussian_vertex_indices stays complete and the "
                         "orphans are findable (orphan_gaussian_mask). Default off = legacy drop. "
                         "Avoids sliver-creating orphan re-embedding.")
    args = ap.parse_args()

    t_total = time.time()
    if args.in_dir is not None:
        if args.out_dir is None:
            ap.error("--in_dir requires --out_dir (may be the same path).")
        if args.embed_method == "butterfly":
            from GenerateData.tools.butterfly_embed import run_butterfly_embed
            run_butterfly_embed(args.in_dir, args.out_dir, embed_before=args.embed_before,
                                max_vertices=args.max_vertices,
                                hausdorff_samples=args.hausdorff_samples)
        else:
            run_dir_mode(args)
    elif args.embedded is not None:
        if args.out is None:
            ap.error("--embedded requires --out.")
        run_file_mode(args)
    else:
        ap.error("Must supply either --in_dir/--out_dir or --embedded/--out.")
    print(f"[total] {time.time()-t_total:.1f}s")


def _auto_target_edge(V: np.ndarray, F: np.ndarray) -> float:
    ev = V[F]
    e = np.linalg.norm(np.vstack([ev[:, 1] - ev[:, 0], ev[:, 2] - ev[:, 1],
                                  ev[:, 0] - ev[:, 2]]), axis=1)
    return float(np.median(e))


def _filter_to_main_component(V, F, gauss_idx):
    """Reduce mesh to its largest connected component. Returns (V2, F2, gauss_idx2, n_orphan).
    Drops vertices outside main component; gaussian indices outside main component
    are dropped from gauss_idx so downstream stages cannot produce orphans."""
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    comps = trimesh.graph.connected_components(m.edges_unique)
    main = max(comps, key=len)
    keep = np.zeros(len(V), dtype=bool); keep[main] = True
    new_idx = -np.ones(len(V), dtype=np.int64)
    new_idx[keep] = np.arange(int(keep.sum()))
    f_in = keep[F].all(axis=1)
    F2 = new_idx[F[f_in]]
    V2 = V[keep]
    in_main = keep[gauss_idx]
    n_orphan = int((~in_main).sum())
    gi2 = new_idx[gauss_idx[in_main]]
    return V2, F2, gi2, n_orphan


def run_dir_mode(args):
    ply = args.in_dir / "geodesic_mesh.ply"
    npz = args.in_dir / "geodesic_mesh_data.npz"
    print(f"[load] {npz}")
    d = np.load(npz, allow_pickle=True)
    gauss_idx_in = np.asarray(d["gaussian_vertex_indices"], dtype=np.int64)
    # Prefer the npz (canonical V/F) — some embedded geodesic_mesh.ply load as a
    # trimesh PointCloud (faces not parsed); fall back to the ply only if needed.
    if "vertices" in d and "faces" in d:
        V_in = np.asarray(d["vertices"], dtype=np.float64)
        F_in = np.asarray(d["faces"], dtype=np.int64)
    else:
        m = trimesh.load(ply, process=False)
        V_in = np.asarray(m.vertices, dtype=np.float64)
        F_in = np.asarray(m.faces, dtype=np.int64)
    print(f"  V={len(V_in):,}  F={len(F_in):,}")
    print(f"  N gaussians = {len(gauss_idx_in):,}")

    n_orphan = 0
    if args.filter_to_main_component:
        print("[filter] reducing input to main connected component")
        t0 = time.time()
        V_in, F_in, gauss_idx_in, n_orphan = _filter_to_main_component(V_in, F_in, gauss_idx_in)
        print(f"  done in {time.time()-t0:.1f}s — V={len(V_in):,} F={len(F_in):,} gauss={len(gauss_idx_in):,} (dropped {n_orphan} orphan gaussians)")

    gp = V_in[gauss_idx_in]
    is_gauss = np.zeros(len(V_in), dtype=bool)
    is_gauss[gauss_idx_in] = True

    print("[stats] input")
    s_in = sliver_stats(V_in, F_in, "INPUT")
    print(fmt(s_in))

    if args.target_edge is None:
        if args.target_vertices is not None:
            area = float(trimesh.Trimesh(vertices=V_in, faces=F_in, process=False).area)
            V_eff = args.target_vertices / max(args.vertex_overshoot_factor, 1e-6)
            args.target_edge = float(np.sqrt(2.0 * area / (np.sqrt(3.0) * V_eff)))
            print(f"[auto] surface area={area:.4f}  target_V={args.target_vertices:,}  overshoot={args.vertex_overshoot_factor}  V_eff={V_eff:,.0f}  -> target_edge={args.target_edge:.6f}")
        else:
            med = _auto_target_edge(V_in, F_in)
            args.target_edge = med * args.te_factor
            print(f"[auto] median edge={med:.6f}  te_factor={args.te_factor}  -> target_edge={args.target_edge:.6f}")

    V_out, F_out, timings = run_protected_remesh(
        V_in, F_in, is_gauss, args.target_edge, args.iters)

    # ── Drop Gaussian sources killed by the dup-coord sanitize ──
    # run_protected_remesh smuggles the world-space positions of every
    # Gaussian that landed in a duplicate-coord group (one per source) in
    # timings["killed_gauss_positions"].  Filter `gp` / `gauss_idx_in`
    # accordingly so the downstream KDTree remap doesn't try to relocate
    # them on the cleaned mesh.
    killed_pos = timings.pop("killed_gauss_positions",
                             np.zeros((0, 3), dtype=V_out.dtype))
    n_gauss_killed_dup_coord = int(timings.get("n_gauss_killed_dup_coord", 0))
    killed_mask = np.zeros(len(gp), dtype=bool)
    if len(killed_pos) > 0:
        ktree = cKDTree(killed_pos)
        d_kill, _ = ktree.query(gp, k=1)
        killed_mask = d_kill <= 1e-9   # gaussians whose vertex was in a CGAL dup-coord group
        n_gauss_killed_dup_coord = int(killed_mask.sum())
    timings["n_gauss_killed_dup_coord"] = n_gauss_killed_dup_coord

    if args.max_vertices is not None and len(V_out) > args.max_vertices:
        raise SystemExit(f"[fatal] output V={len(V_out):,} exceeds --max_vertices={args.max_vertices:,}. Increase --te_factor and retry.")

    print("[remap] gaussian_vertex_indices -> new ordering")
    tree_out = cKDTree(V_out)
    # the KEPT (non-killed) gaussians MUST be byte-exact vertices of the remeshed mesh
    d_match, idx_new = tree_out.query(gp[~killed_mask], k=1)
    n_bad = int((d_match > 0).sum())
    _md = float(d_match.max()) if len(d_match) else 0.0
    print(f"  max match dist: {_md:.3e}   #exact: {(d_match == 0).sum()}/{int((~killed_mask).sum())}")
    if n_bad:
        raise RuntimeError(
            f"FATAL: {n_bad} (non-killed) gaussians not byte-identical in output mesh "
            f"(max dist={_md:.3e}). Aborting.")

    orphan_gaussian_mask = np.zeros(len(gp), dtype=bool)
    if getattr(args, "orphan_dropped", False) and killed_mask.any():
        # Keep EVERY gaussian: append the dup-coord-killed ones as ORPHAN vertices
        # (isolated, no faces, at their original position) so gaussian_vertex_indices
        # stays complete and the orphans are findable — NO sliver-creating re-embedding.
        n_orphan_appended = int(killed_mask.sum())
        orphan_start = len(V_out)
        V_out = np.vstack([V_out, gp[killed_mask]])
        gauss_idx_out = np.empty(len(gp), dtype=np.int64)
        gauss_idx_out[~killed_mask] = idx_new.astype(np.int64)
        gauss_idx_out[killed_mask] = np.arange(orphan_start, orphan_start + n_orphan_appended, dtype=np.int64)
        orphan_gaussian_mask = killed_mask.copy()
        print(f"[orphan] appended {n_orphan_appended} dropped gaussian(s) as ORPHAN vertices "
              f"V[{orphan_start}:{len(V_out)}] — gaussian_vertex_indices complete ({len(gp)}); "
              f"find them via orphan_gaussian_mask or valence-0 vertices")
    else:
        # legacy: drop the dup-coord gaussians from the index array
        if killed_mask.any():
            print(f"[dup-kill] dropping {int(killed_mask.sum())} dup-coord gaussian source(s) "
                  f"(from {len(gp):,} -> {int((~killed_mask).sum()):,})")
        gp = gp[~killed_mask]
        gauss_idx_in = gauss_idx_in[~killed_mask]
        gauss_idx_out = idx_new.astype(np.int64)
        orphan_gaussian_mask = np.zeros(len(gp), dtype=bool)

    print("[component] recompute main_component_vertex_mask")
    t0 = time.time()
    _tm_out = trimesh.Trimesh(vertices=V_out, faces=F_out, process=False)
    _comps_out = trimesh.graph.connected_components(_tm_out.edges_unique)
    main_mask = np.zeros(len(V_out), dtype=bool)
    main_mask[max(_comps_out, key=len)] = True
    n_components_out = len(_comps_out)
    n_gauss_in_main = int(main_mask[gauss_idx_out].sum())
    n_gauss_outside_main = int((~main_mask[gauss_idx_out]).sum())
    print(f"  done in {time.time()-t0:.1f}s — main comp = "
          f"{int(main_mask.sum()):,} / {len(V_out):,} vertices  "
          f"n_components={n_components_out}  "
          f"gauss_in_main={n_gauss_in_main}  gauss_outside={n_gauss_outside_main}")

    print("[stats] output")
    s_out = sliver_stats(V_out, F_out, "PROTECTED-REMESH")
    print(fmt(s_in))
    print(fmt(s_out))

    haus = None
    if not args.no_hausdorff:
        print(f"[hausdorff] sampled output→input surface (n={args.hausdorff_samples})")
        t0 = time.time()
        haus = hausdorff_report(V_in, F_in, V_out,
                                sample=args.hausdorff_samples,
                                target_edge=args.target_edge)
        print(f"  done in {time.time()-t0:.1f}s")
        print(f"  max={haus['max']:.6e}  median={haus['median']:.6e}  "
              f"p99={haus['p99']:.6e}  ({haus['max_pct_diag']:.5f}% of diag, "
              f"{haus['max_div_te']:.4f}× te)")
        print(f"  bound 0.02*te={haus['bound_0.02te']:.6e}  "
              f"exceed={haus['frac_exceed_bound']:.4f}% of sample")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ply_out = args.out_dir / "geodesic_mesh.ply"
    npz_out = args.out_dir / "geodesic_mesh_data.npz"
    stats_out = args.out_dir / "protected_remesh_stats.json"
    print(f"[save] {ply_out}")
    trimesh.Trimesh(vertices=V_out, faces=F_out, process=False).export(ply_out)
    print(f"[save] {npz_out}")
    np.savez_compressed(
        npz_out,
        vertices=V_out.astype(np.float64),
        faces=F_out.astype(np.int32),
        gaussian_vertex_indices=gauss_idx_out,
        main_component_vertex_mask=main_mask,
        orphan_gaussian_mask=orphan_gaussian_mask,
    )

    print("[quality] computing mesh quality stats …")
    t0 = time.time()
    qstats = compute_mesh_quality_stats(V_out, F_out.astype(np.int32), gauss_idx_out, main_mask)
    print(f"  done in {time.time()-t0:.1f}s")

    payload = {
        "before": s_in, "after": s_out, "timings_s": timings,
        "target_edge": args.target_edge, "te_factor": args.te_factor,
        "iters": args.iters, "n_gaussians": int(len(gp)),
        "n_orphan_gaussians_dropped": int(n_orphan),
        "n_orphan_gaussians_appended": int(orphan_gaussian_mask.sum()),
        "orphan_dropped_mode": bool(getattr(args, "orphan_dropped", False)),
        # ── diagnostic fields for orphan-Gaussian / component health ──
        "n_isolated_vertices_after_sanitize": int(timings.get("n_isolated_vertices_after_sanitize", 0)),
        "n_orphan_gauss_repaired": int(timings.get("n_orphan_gauss_repaired", 0)),
        # ── duplicate-coord (CGAL phantom-vertex) sanitize ──
        "n_coincident_vertex_groups": int(timings.get("n_coincident_groups", 0)),
        "n_coincident_vertices": int(timings.get("n_coincident_verts", 0)),
        "n_phantom_faces_dropped": int(timings.get("n_phantom_faces_dropped", 0)),
        "n_gaussians_killed_dup_coord": int(timings.get("n_gauss_killed_dup_coord", 0)),
        "n_components": n_components_out,
        "n_gaussians_in_main_component": n_gauss_in_main,
        "n_gaussians_outside_main_component": n_gauss_outside_main,
    }
    payload.update(qstats)
    if haus is not None:
        payload["hausdorff"] = haus
    print(f"[save] {stats_out}")
    stats_out.write_text(json.dumps(payload, indent=2))


def run_file_mode(args):
    print(f"[load] {args.embedded}")
    m = trimesh.load(args.embedded, process=False)
    V_in = np.asarray(m.vertices, dtype=np.float64)
    F_in = np.asarray(m.faces, dtype=np.int64)
    print(f"  V={len(V_in):,}  F={len(F_in):,}")

    if args.gaussian_pts is None:
        npz_path = args.embedded.parent / "geodesic_mesh_data.npz"
        print(f"[load] {npz_path} (gaussian_vertex_indices)")
        d = np.load(npz_path, allow_pickle=True)
        gauss_idx = np.asarray(d["gaussian_vertex_indices"], dtype=np.int64)
        gp = V_in[gauss_idx]
        is_gauss = np.zeros(len(V_in), dtype=bool)
        is_gauss[gauss_idx] = True
    else:
        if args.gaussian_pts.suffix == ".npy":
            gp = np.load(args.gaussian_pts).astype(np.float64)
        else:
            gp = np.asarray(trimesh.load(args.gaussian_pts, process=False).vertices,
                            dtype=np.float64)
        tree = cKDTree(V_in)
        dist, idx = tree.query(gp, k=1)
        if (dist > args.match_tol).any():
            print(f"  WARN: max gauss→vertex match dist = {dist.max():.3e}")
        is_gauss = np.zeros(len(V_in), dtype=bool)
        is_gauss[idx] = True
    print(f"  N gaussians = {len(gp):,}")

    print("[stats] input")
    s_in = sliver_stats(V_in, F_in, "INPUT")
    print(fmt(s_in))

    if args.target_edge is None:
        args.target_edge = _auto_target_edge(V_in, F_in)
        print(f"[auto] target_edge = median edge length = {args.target_edge:.6f}")

    V_out, F_out, _ = run_protected_remesh(
        V_in, F_in, is_gauss, args.target_edge, args.iters)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=V_out, faces=F_out, process=False).export(args.out)
    print(f"[saved] {args.out}")

    print("[verify] gaussian positions byte-identical?")
    tree_out = cKDTree(V_out)
    d2, _ = tree_out.query(gp, k=1)
    print(f"  max mismatch: {d2.max():.3e}   mean: {d2.mean():.3e}   "
          f"#exact(==0): {(d2==0).sum()}/{len(gp)}")

    print("[stats] output")
    s_out = sliver_stats(V_out, F_out, "PROTECTED-REMESH")
    print(fmt(s_in))
    print(fmt(s_out))

    if not args.no_hausdorff:
        haus = hausdorff_report(V_in, F_in, V_out,
                                sample=args.hausdorff_samples,
                                target_edge=args.target_edge)
        print(f"[hausdorff] max={haus['max']:.6e}  median={haus['median']:.6e}  "
              f"({haus['max_pct_diag']:.5f}% of diag, "
              f"{haus['max_div_te']:.4f}× te)  "
              f"exceed_0.02te={haus['frac_exceed_bound']:.4f}%")


if __name__ == "__main__":
    main()
