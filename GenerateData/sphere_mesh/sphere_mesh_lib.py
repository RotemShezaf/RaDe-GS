"""Sphere mesh-vertex track: noisy unit-sphere meshes + analytic geodesic GT.

Per shape ``sphere<i>`` (seed = ``i``), each ladder level is built INDEPENDENTLY:

    pyvista UV sphere (~3x level target, per-shape aspect ratio)
      -> Gaussian xyz noise (sigma ~ U[0.1, 0.5] x mean edge length, per shape)
      -> radial re-projection to radius 1
      -> pyacvd ACVD clustering to the level target (+-2 %)
      -> radial re-projection to radius 1 (float64, EXACT unit norm)
      -> quality gate (manifold / single component / Euler 2 / counts),
         retry with a bumped child seed on failure
      -> 128 analytic-geodesic FPS sources (independent per level)
      -> dvert = arccos(clip(u . v)) computed in float64, stored float32

Levels are NOT nested (unlike the TOSCA v2 subset-QEM ladder) and there is no
``level_0`` VTP reference: the geodesic is analytic, so no transfer exists.
``source_level0_indices`` is the nearest FINEST-level vertex per source —
BOOKKEEPING ONLY (schema parity with the TOSCA mesh track), not an exact pin.

Output layout (mirrors ``TrainData/TOSCA/mesh_multilevel*``):

    <out_root>/sphere<i>/level_<N>_v<actual>/
        mesh.ply          float64 binary PLY, vertices + outward normals (= positions)
        gt_geodesic.npz   dvert (S,V) f32, source_vertex_indices (S,) i64,
                          source_positions (S,3) f64, source_level0_indices (S,) i64,
                          all_source_level0_indices (S,) i64
        normals.npz       normals (V,3) f32
        source_map.npz    source_local (S,) i64
    <out_root>/sphere<i>/manifest_sphere.json

See plans/plan_sphere_mesh_track_2026-07-16.md.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# 10-level pure-doubling ladder (finest -> coarsest); level_1 = 435200.
DEFAULT_TARGETS: Tuple[int, ...] = (
    435200, 217600, 108800, 54400, 27200, 13600, 6800, 3400, 1700, 850)
DEFAULT_NUM_SOURCES = 128
DEFAULT_BASE_FACTOR = 3.0     # base vertices ~ 3x the level target
DEFAULT_BASE_FLOOR = 20_000   # min base vertices (coarse levels need >>3x
                              # the target or pyacvd drops whole regions)
DEFAULT_COUNT_TOL = 0.02      # +-2 % of target
DEFAULT_MAX_ATTEMPTS = 4
UNIT_NORM_TOL = 1e-12
SIGMA_REL_RANGE = (0.1, 0.5)  # noise sigma in units of base mean edge length
ASPECT_RANGE = (0.7, 1.4)     # UV theta/phi resolution ratio


def shape_name(shape_idx: int) -> str:
    return f"sphere{shape_idx}"


def parse_shape_name(name: str) -> int:
    if not name.startswith("sphere"):
        raise ValueError(f"shape name must look like 'sphere<i>', got {name!r}")
    return int(name[len("sphere"):])


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng(list(key))


def draw_shape_params(shape_idx: int) -> Dict[str, float]:
    """Per-shape identity params (stable regardless of which levels run)."""
    r = _rng(shape_idx, 0xC0FFEE)
    return {
        "sigma_rel": float(r.uniform(*SIGMA_REL_RANGE)),
        "aspect": float(r.uniform(*ASPECT_RANGE)),
    }


# ---------------------------------------------------------------------------
#  Base mesh + noise
# ---------------------------------------------------------------------------

def _project_unit(V: np.ndarray) -> np.ndarray:
    """Radially project rows of ``V`` onto the exact float64 unit sphere."""
    V = np.asarray(V, np.float64)
    n = np.linalg.norm(V, axis=1, keepdims=True)
    if np.any(n == 0):
        raise ValueError("zero-norm vertex cannot be projected to the sphere")
    return V / n


def mean_edge_length(V: np.ndarray, F: np.ndarray) -> float:
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    return float(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).mean())


def untangle_and_orient(V: np.ndarray, F: np.ndarray, max_iter: int = 200
                        ) -> Tuple[np.ndarray, np.ndarray, int]:
    """Make a noisy sphere mesh fold-free with consistent outward winding.

    Gaussian noise (and, downstream, pyacvd on a noisy base) leaves a few
    folded/flipped triangles that break watertightness. On a unit sphere the
    correct orientation is unambiguous (face normal radially outward), so:
    per iteration (1) flip the winding of faces with ``n . centroid < 0``,
    (2) find duplicated DIRECTED edges — adjacent faces traversing a shared
    edge in the same direction = a genuine geometric fold — and Laplacian-
    smooth only the involved vertices, re-projecting to the unit sphere.

    Returns ``(V, F, n_iters)``; raises if not converged (caller retries).
    """
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64).copy()
    e_und = np.unique(np.sort(np.concatenate(
        [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    best_dup, stall = None, 0
    for it in range(max_iter):
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        c = V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]
        inward = np.einsum("ij,ij->i", n, c) < 0
        if inward.any():
            F[inward] = F[inward][:, ::-1]
        de = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        _, inv, cnt = np.unique(de, axis=0, return_inverse=True,
                                return_counts=True)
        dup = cnt[inv].reshape(3, -1).T.max(axis=1) > 1  # per-face any dup edge
        if not dup.any():
            return V, F, it
        # stall detection: smoothing only the offending vertices can oscillate;
        # when the dup count stops improving, widen the smoothed set by 1-ring.
        n_dup = int(dup.sum())
        if best_dup is None or n_dup < best_dup:
            best_dup, stall = n_dup, 0
        else:
            stall += 1
        bad = np.zeros(len(V), bool)
        bad[np.unique(F[dup])] = True
        for _ in range(min(stall // 3, 4)):
            grow = bad.copy()
            grow[e_und[:, 1][bad[e_und[:, 0]]]] = True
            grow[e_und[:, 0][bad[e_und[:, 1]]]] = True
            bad = grow
        acc = np.zeros_like(V)
        deg = np.zeros(len(V))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(acc, e_und[:, a], V[e_und[:, b]])
            np.add.at(deg, e_und[:, a], 1)
        mean = acc / np.maximum(deg, 1)[:, None]
        V[bad] = mean[bad]
        V = _project_unit(V)
    raise RuntimeError(f"untangle_and_orient did not converge in {max_iter} iters")


def build_noisy_base(target_points: int, sigma_rel: float, aspect: float,
                     rng: np.random.Generator):
    """UV sphere (~``target_points``) + Gaussian xyz noise + unit re-projection.

    Returns a pyvista ``PolyData`` (float64 points) ready for pyacvd.
    """
    import pyvista as pv

    # points = theta_res * (phi_res - 2) + 2 ; theta/phi = aspect
    phi = max(8, int(round(np.sqrt(target_points / aspect))) + 2)
    theta = max(8, int(round(target_points / (phi - 2))))
    sphere = pv.Sphere(radius=1.0, theta_resolution=theta,
                       phi_resolution=phi).triangulate()
    V = np.asarray(sphere.points, np.float64)
    F = sphere.faces.reshape(-1, 4)[:, 1:].astype(np.int64)
    h = mean_edge_length(V, F)
    V = V + rng.normal(0.0, sigma_rel * h, size=V.shape)
    V = _project_unit(V)
    V, F, _ = untangle_and_orient(V, F)  # noise folds break pyacvd otherwise
    out = pv.PolyData(V, np.hstack([np.full((len(F), 1), 3, np.int64),
                                    F]).ravel())
    return out


# ---------------------------------------------------------------------------
#  Isotropic base builders (sphere_iso track, 2026-07-25)
#  See plans/plan_sphere_iso_track_2026-07-25.md — Phase 1 benchmark candidates.
# ---------------------------------------------------------------------------

ISO_MIN_BASE_RATIO = 1.5   # smallest icosphere with V >= ratio * target


def _icosphere_subdivisions_for(target_points: int,
                                min_ratio: float = ISO_MIN_BASE_RATIO,
                                base_floor: int = DEFAULT_BASE_FLOOR) -> int:
    """Smallest subdivision k with 10*4^k+2 >= max(min_ratio*target, floor)."""
    need = max(min_ratio * target_points, float(base_floor))
    k = 0
    while 10 * 4 ** k + 2 < need:
        k += 1
    return k


def build_icosphere_base(target_points: int, sigma_rel: float,
                         rng: np.random.Generator,
                         min_ratio: float = ISO_MIN_BASE_RATIO,
                         base_floor: int = DEFAULT_BASE_FLOOR):
    """Icosphere base + light Gaussian noise + unit re-projection (iso track).

    A subdivided icosahedron (near-perfect valence-6, no UV poles) replaces the
    UV sphere of :func:`build_noisy_base`; noise is measured in units of the
    base mean edge length exactly as in the UV path. Returns a pyvista
    ``PolyData`` ready for pyacvd. Counts are 10*4^k+2, so the caller still
    clusters to the exact level target.
    """
    import pyvista as pv
    import trimesh

    k = _icosphere_subdivisions_for(target_points, min_ratio, base_floor)
    ico = trimesh.creation.icosphere(subdivisions=k, radius=1.0)
    V = np.asarray(ico.vertices, np.float64)
    F = np.asarray(ico.faces, np.int64)
    V = _project_unit(V)
    if sigma_rel > 0.0:
        h = mean_edge_length(V, F)
        V = V + rng.normal(0.0, sigma_rel * h, size=V.shape)
        V = _project_unit(V)
        V, F, _ = untangle_and_orient(V, F)
    return pv.PolyData(V, np.hstack([np.full((len(F), 1), 3, np.int64),
                                     F]).ravel())


def _hull_faces(V: np.ndarray) -> np.ndarray:
    """Convex-hull triangulation of unit-sphere points (every point is a hull
    vertex, so the count is exact)."""
    from scipy.spatial import ConvexHull

    hull = ConvexHull(V)
    if len(hull.vertices) != len(V):
        raise RuntimeError(
            f"convex hull dropped {len(V) - len(hull.vertices)} points "
            "(coincident points on the sphere?)")
    return hull.simplices.astype(np.int64)


def _dual_cell_centroids(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Area-weighted barycentric dual-cell centroid per vertex.

    Each incident face contributes its (area, centroid); the fixed point of
    moving every vertex to this centroid (re-projected to the sphere) is a
    centroidal (CVT-like) configuration — this is what equalizes point DENSITY,
    which plain 1-ring averaging (Tutte equilibrium) does not.
    """
    n = len(V)
    fc = (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]]) / 3.0
    fa = 0.5 * np.linalg.norm(
        np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    w = np.zeros(n)
    acc = np.zeros_like(V)
    for k in range(3):
        w += np.bincount(F[:, k], weights=fa, minlength=n)
        for d in range(3):
            acc[:, d] += np.bincount(F[:, k], weights=fa * fc[:, d],
                                     minlength=n)
    return acc / np.maximum(w, 1e-300)[:, None]


def lloyd_polish(V: np.ndarray, F: np.ndarray, n_iters: int = 30,
                 step: float = 1.0) -> np.ndarray:
    """Fixed-connectivity spherical Lloyd polish: move each vertex toward its
    area-weighted dual-cell centroid, re-projecting to the unit sphere.
    Improves edge-length isotropy without changing the mesh topology."""
    V = np.asarray(V, np.float64).copy()
    for _ in range(int(n_iters)):
        c = _dual_cell_centroids(V, F)
        V = _project_unit(V + step * (c - V))
    return V


def build_cvt_sphere(target: int, rng: np.random.Generator,
                     n_iters: int = 60, rehull_every: int = 5,
                     step: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate spherical CVT: random unit points + Lloyd on hull dual cells.

    Random points on the sphere are moved to their area-weighted dual-cell
    centroid (projected back to the unit sphere) with the hull re-triangulated
    every ``rehull_every`` iterations so connectivity can change as points
    move — Lloyd's method with barycentric dual cells, whose fixed point is a
    centroidal (CVT) configuration with seed-dependent random topology.
    Returns ``(V float64 unit-norm, F int64 outward-wound)`` with EXACTLY
    ``target`` vertices.
    """
    V = _project_unit(rng.normal(size=(int(target), 3)))
    F = None
    for it in range(int(n_iters)):
        if F is None or it % int(rehull_every) == 0:
            F = _hull_faces(V)
        c = _dual_cell_centroids(V, F)
        V = _project_unit(V + step * (c - V))
    F = _hull_faces(V)
    V, F, _ = untangle_and_orient(V, F)
    return V, F


def fibonacci_sphere(n: int) -> np.ndarray:
    """Fibonacci (golden-angle) lattice on the unit sphere — arbitrary count,
    near-uniform spacing by construction."""
    i = np.arange(int(n), dtype=np.float64)
    ga = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    th = ga * i
    return np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)


def force_relax_sphere(V: np.ndarray, n_iters: int = 200,
                       rehull_every: int = 2, fscale: float = 1.2,
                       dt: float = 0.3) -> Tuple[np.ndarray, np.ndarray]:
    """DistMesh-style repulsive edge-spring relaxation on the unit sphere.

    Each hull edge shorter than ``fscale * mean`` pushes its endpoints apart
    (repulsion only), vertices are re-projected to the sphere and the hull is
    re-triangulated every ``rehull_every`` iterations so topology reorganizes.
    Unlike Lloyd (which equalizes dual-cell AREAS and stalls at edge-CV ~0.16
    from random inits), this directly minimizes edge-length variance — the
    production CV<10% gate quantity. Measured (2026-07-25 probes): random init,
    200 iters -> CV ~0.072, min angle ~38deg, val6 ~0.81 at 850 and 27200.
    """
    V = np.asarray(V, np.float64).copy()
    n = len(V)
    e = None
    for it in range(int(n_iters)):
        if e is None or it % int(rehull_every) == 0:
            F = _hull_faces(V)
            e = np.unique(np.sort(np.concatenate(
                [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
        d = V[e[:, 1]] - V[e[:, 0]]
        L = np.linalg.norm(d, axis=1)
        h0 = fscale * L.mean()
        fmag = np.maximum(0.0, h0 - L) / np.maximum(L, 1e-300)
        f = fmag[:, None] * d
        disp = np.zeros_like(V)
        for c in range(3):
            disp[:, c] = (np.bincount(e[:, 1], weights=f[:, c], minlength=n)
                          - np.bincount(e[:, 0], weights=f[:, c], minlength=n))
        V = _project_unit(V + dt * disp)
    F = _hull_faces(V)
    V, F, _ = untangle_and_orient(V, F)
    return V, F


# --- sphere_iso production settings (Phase-1 benchmark, 2026-07-25) --------
# 12-level ladder (Q2): the 10 doubling levels + two new coarse levels.
ISO_TARGETS: Tuple[int, ...] = DEFAULT_TARGETS + (425, 212)
# 3 EXTRA coarse levels (2026-07-30): level_13/14/15. Every vertex becomes a
# source (analytic_fps caps at min(num_sources, |V|)); the hard iso gates hold
# with 0 retries (edge-CV 0.066-0.085, min angle 42-52 deg over seeds 0..4).
ISO_EXT_TARGETS: Tuple[int, ...] = (108, 54, 27)
ISO_TARGETS_EXT: Tuple[int, ...] = ISO_TARGETS + ISO_EXT_TARGETS
# One MORE coarse level (2026-07-31): level_16 at 14 vertices, the coarsest the
# ladder goes. NB force relaxation converges to the SAME optimal 14-point
# configuration for every seed (12 valence-5 + 2 valence-6; edge-CV 0.0679,
# min angle 50.44 deg, attempt 0), so level_16 is identical across shapes up to
# a rotation -- it probes the coarse-mesh limit, not shape diversity.
ISO_EXT14_TARGETS: Tuple[int, ...] = ISO_EXT_TARGETS + (14,)
ISO_TARGETS_EXT14: Tuple[int, ...] = ISO_TARGETS + ISO_EXT14_TARGETS
ISO_FORCE_ITERS = 200        # benchmark winner (worst-seed CV 0.073-0.078)
ISO_FIB_JITTER = 0.15        # fib-init jitter, in units of the lattice spacing
ISO_EDGE_CV_MAX = 0.10       # HARD gate (Q14): edge-length CV < 10%
ISO_MIN_ANGLE_DEG = 25.0     # HARD gate (Q15): worst passing combo was 31.4deg


def build_iso_base(target: int, rng: np.random.Generator,
                   base_mode: str = "iso_force_rand",
                   n_iters: int = ISO_FORCE_ITERS
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """Isotropic sphere mesh at EXACTLY ``target`` vertices (every point of a
    spherical point set is a hull vertex, so force relaxation preserves the
    count). ``iso_force_rand`` = i.i.d. random init (production default:
    independent random topology per seed); ``iso_force_fib`` = jittered
    Fibonacci-lattice init (tighter CV, seeds share the spiral backbone)."""
    if base_mode == "iso_force_rand":
        V0 = _project_unit(rng.normal(size=(int(target), 3)))
    elif base_mode == "iso_force_fib":
        from scipy.spatial import cKDTree
        fib = fibonacci_sphere(int(target))
        h = float(np.mean(cKDTree(fib).query(fib, k=2)[0][:, 1]))
        V0 = _project_unit(fib + rng.normal(0.0, ISO_FIB_JITTER * h,
                                            size=fib.shape))
    else:
        raise ValueError(f"unknown iso base_mode {base_mode!r}")
    return force_relax_sphere(V0, n_iters=int(n_iters))


# ---------------------------------------------------------------------------
#  Isotropy + topology-variance metrics (sphere_iso track)
# ---------------------------------------------------------------------------

def edge_length_metrics(V: np.ndarray, F: np.ndarray) -> Dict:
    """Euclidean edge-length isotropy metrics (Q3/Q4: CV, max-dev, max/min)."""
    e = np.unique(np.sort(np.concatenate(
        [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    L = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    mean = float(L.mean())
    return {
        "n_edges": int(len(L)),
        "edge_mean": mean,
        "edge_cv": float(L.std() / mean),
        "edge_max_dev": float(np.abs(L - mean).max() / mean),
        "edge_max_min_ratio": float(L.max() / L.min()),
    }


def valence_histogram(V: np.ndarray, F: np.ndarray, max_val: int = 12) -> Dict:
    """Vertex-valence distribution (fractions; valences > max_val binned)."""
    e = np.unique(np.sort(np.concatenate(
        [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    val = (np.bincount(e[:, 0], minlength=len(V))
           + np.bincount(e[:, 1], minlength=len(V)))
    val = np.clip(val, 0, max_val)
    hist = np.bincount(val, minlength=max_val + 1) / len(V)
    return {str(k): float(hist[k]) for k in range(3, max_val + 1)
            if hist[k] > 0.0}


def valence_hist_l1(hist_a: Dict, hist_b: Dict) -> float:
    """L1 distance between two valence histograms (same keys or missing=0)."""
    keys = set(hist_a) | set(hist_b)
    return float(sum(abs(hist_a.get(k, 0.0) - hist_b.get(k, 0.0))
                     for k in keys))


def edge_overlap_fraction(VA: np.ndarray, FA: np.ndarray,
                          VB: np.ndarray, FB: np.ndarray) -> float:
    """Cross-seed topology overlap: map A's vertices to nearest B vertices and
    measure the fraction of A's edges that exist in B's edge set. 1.0 = same
    connectivity up to vertex positions; low values = genuinely random topology."""
    from scipy.spatial import cKDTree

    def _edges(F):
        return np.unique(np.sort(np.concatenate(
            [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)

    ea, eb = _edges(FA), _edges(FB)
    m = cKDTree(VB).query(VA)[1]
    mapped = np.sort(m[ea], axis=1)
    mapped = mapped[mapped[:, 0] != mapped[:, 1]]  # collapsed edges can't match
    set_b = set(map(tuple, eb.tolist()))
    hits = sum(1 for ab in map(tuple, mapped.tolist()) if ab in set_b)
    return float(hits / len(ea))


# ---------------------------------------------------------------------------
#  pyacvd clustering -> one level
# ---------------------------------------------------------------------------

def repair_output_topology(V: np.ndarray, F: np.ndarray,
                           max_rounds: int = 10) -> np.ndarray:
    """Fix rare pyacvd topology defects: extra faces on incidence-3 edges and
    tiny holes (boundary loops). Returns the repaired face array.

    At an edge with >=3 incident faces the smallest-area extras are dropped;
    boundary loops (expected only a handful of edges long) are fan-filled.
    Raises RuntimeError when the defect is not of this simple kind (caller
    retries with a bumped seed).
    """
    F = np.asarray(F, np.int64).copy()
    for _ in range(max_rounds):
        e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        es = np.sort(e, axis=1)
        ue, inv, cnt = np.unique(es, axis=0, return_inverse=True,
                                 return_counts=True)
        face_edge_cnt = cnt[inv].reshape(3, -1).T  # (F,3) incidence per edge
        if (face_edge_cnt == 2).all():
            return F

        over = np.where(cnt > 2)[0]
        if len(over):
            areas = 0.5 * np.linalg.norm(
                np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]),
                axis=1)
            drop = np.zeros(len(F), bool)
            edge_of_face = inv.reshape(3, -1).T
            for eid in over:
                faces = np.unique(np.where((edge_of_face == eid).any(axis=1))[0])
                extras = faces[np.argsort(areas[faces])][:len(faces) - 2]
                drop[extras] = True
            F = F[~drop]
            continue

        # only boundary defects remain -> fan-fill each loop
        bnd = ue[cnt == 1]
        if not len(bnd):
            raise RuntimeError("inconsistent incidence state during repair")
        nxt: Dict[int, List[int]] = {}
        for a, b in bnd:
            nxt.setdefault(int(a), []).append(int(b))
            nxt.setdefault(int(b), []).append(int(a))
        if any(len(v) != 2 for v in nxt.values()):
            raise RuntimeError("boundary is not a set of simple loops")
        seen = set()
        new_faces = []
        for start in list(nxt):
            if start in seen:
                continue
            loop = [start]
            seen.add(start)
            prev, cur = None, start
            while True:
                a, b = nxt[cur]
                nxt_v = a if a != prev else b
                if nxt_v == start:
                    break
                loop.append(nxt_v)
                seen.add(nxt_v)
                prev, cur = cur, nxt_v
            if len(loop) < 3 or len(loop) > 16:
                raise RuntimeError(f"unexpected boundary loop of length {len(loop)}")
            for i in range(1, len(loop) - 1):
                new_faces.append([loop[0], loop[i], loop[i + 1]])
        F = np.concatenate([F, np.asarray(new_faces, np.int64)], axis=0)
    raise RuntimeError(f"topology repair did not converge in {max_rounds} rounds")


def keep_largest_component(V: np.ndarray, F: np.ndarray
                           ) -> Tuple[np.ndarray, np.ndarray]:
    """Drop tiny disconnected debris (pyacvd/repair can seal off a bubble)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])),
                      shape=(len(V), len(V)))
    n, lab = connected_components(A + A.T, directed=False)
    if n == 1:
        return V, F
    keep = lab == np.bincount(lab).argmax()
    F = F[keep[F].all(axis=1)]
    used = np.unique(F)
    remap = -np.ones(len(V), np.int64)
    remap[used] = np.arange(len(used))
    return V[used], remap[F]


def cluster_to_target(base_polydata, target: int) -> Tuple[np.ndarray, np.ndarray]:
    """ACVD-cluster ``base_polydata`` to ~``target`` vertices.

    Returns ``(V float64 unit-norm, F int64 outward-wound)``. Drops
    unreferenced vertices, enforces triangles, fixes global orientation.
    """
    import pyacvd

    clus = pyacvd.Clustering(base_polydata)
    clus.cluster(int(target))
    m = clus.create_mesh().triangulate()
    V = np.asarray(m.points, np.float64)
    faces = m.faces.reshape(-1, 4)
    if not np.all(faces[:, 0] == 3):
        raise RuntimeError("pyacvd returned non-triangular faces")
    F = faces[:, 1:].astype(np.int64)

    used = np.unique(F)
    if len(used) != len(V):
        remap = -np.ones(len(V), np.int64)
        remap[used] = np.arange(len(used))
        V, F = V[used], remap[F]

    V = _project_unit(V)
    # pyacvd occasionally emits a few flipped/folded faces (and, rarely, a
    # tiny hole / an extra face / a sealed-off bubble) on a noisy base —
    # repair all three defect kinds; the quality gate re-checks everything.
    F = repair_output_topology(V, F)
    V, F = keep_largest_component(V, F)
    V, F, _ = untangle_and_orient(V, F)
    return V, F


# ---------------------------------------------------------------------------
#  Quality gate
# ---------------------------------------------------------------------------

def face_min_angles_deg(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Per-face minimum interior angle in degrees."""
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    angs = []
    for p, q, r in ((a, b, c), (b, c, a), (c, a, b)):
        u, w = q - p, r - p
        cosang = np.einsum("ij,ij->i", u, w) / (
            np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-300)
        angs.append(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
    return np.min(np.stack(angs, axis=1), axis=1)


def check_level_quality(V: np.ndarray, F: np.ndarray, target: int,
                        count_tol: float = DEFAULT_COUNT_TOL) -> Dict:
    """Hard gate: unit-norm, count, manifold, single component, Euler 2,
    consistent winding, no degenerate faces. Min-angle stats are WARN-only."""
    import trimesh

    tm = trimesh.Trimesh(vertices=V, faces=F, process=False)
    n_edges = len(tm.edges_unique)
    euler = len(V) - n_edges + len(F)
    unit_dev = float(np.abs(np.linalg.norm(V, axis=1) - 1.0).max())
    count_err = abs(len(V) - target) / target
    areas = tm.area_faces
    min_angles = face_min_angles_deg(V, F)

    rep = {
        "n_vertices": int(len(V)),
        "n_faces": int(len(F)),
        "target": int(target),
        "count_rel_err": float(count_err),
        "unit_norm_max_dev": unit_dev,
        "euler": int(euler),
        "watertight": bool(tm.is_watertight),
        "winding_consistent": bool(tm.is_winding_consistent),
        "n_components": int(tm.body_count),
        "n_degenerate_faces": int((areas <= 0).sum()),
        "min_angle_deg": float(min_angles.min()),
        "frac_angle_lt10": float((min_angles < 10.0).mean()),
    }
    rep["pass"] = bool(
        count_err <= count_tol
        and unit_dev < UNIT_NORM_TOL
        and euler == 2
        and rep["watertight"]
        and rep["winding_consistent"]
        and rep["n_components"] == 1
        and rep["n_degenerate_faces"] == 0
    )
    return rep


def check_level_quality_iso(V: np.ndarray, F: np.ndarray, target: int,
                            count_tol: float = DEFAULT_COUNT_TOL,
                            edge_cv_max: float = ISO_EDGE_CV_MAX,
                            min_angle_deg: float = ISO_MIN_ANGLE_DEG) -> Dict:
    """sphere_iso gate: the base topology gate PLUS hard edge-length-CV and
    min-face-angle thresholds (Q14/Q15). All three isotropy metrics are
    reported (Q3); max-dev and max/min stay warn-only."""
    rep = check_level_quality(V, F, target, count_tol)
    rep.update(edge_length_metrics(V, F))
    rep["valence_hist"] = valence_histogram(V, F)
    rep["edge_cv_gate"] = float(edge_cv_max)
    rep["min_angle_gate_deg"] = float(min_angle_deg)
    rep["pass"] = bool(rep["pass"]
                       and rep["edge_cv"] <= edge_cv_max
                       and rep["min_angle_deg"] >= min_angle_deg)
    return rep


def build_level_iso(shape_idx: int, level_idx: int, target: int,
                    base_mode: str, n_iters: int = ISO_FORCE_ITERS,
                    count_tol: float = DEFAULT_COUNT_TOL,
                    max_attempts: int = DEFAULT_MAX_ATTEMPTS
                    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Build one iso level (retry with a bumped child seed on gate failure;
    a retry re-draws the random init, which is the whole state here)."""
    last = None
    for attempt in range(max_attempts):
        rng = _rng(shape_idx, level_idx, attempt)
        V, F = build_iso_base(target, rng, base_mode, n_iters)
        rep = check_level_quality_iso(V, F, target, count_tol)
        rep["attempt"] = attempt
        rep["base_points"] = int(target)
        if rep["pass"]:
            return V, F, rep
        last = rep
    raise RuntimeError(
        f"{shape_name(shape_idx)} level_{level_idx} (target {target}, "
        f"{base_mode}) failed the iso quality gate after {max_attempts} "
        f"attempts; last report: {last}")


# ---------------------------------------------------------------------------
#  Analytic geodesic + FPS
# ---------------------------------------------------------------------------

def analytic_fps(V: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Farthest-point sampling under the analytic great-circle metric."""
    V = np.asarray(V, np.float64)
    n = int(min(n, len(V)))
    start = int(rng.integers(len(V)))
    sel = [start]
    min_ang = np.arccos(np.clip(V @ V[start], -1.0, 1.0))
    while len(sel) < n:
        nxt = int(np.argmax(min_ang))
        sel.append(nxt)
        min_ang = np.minimum(min_ang, np.arccos(np.clip(V @ V[nxt], -1.0, 1.0)))
    return np.asarray(sel, np.int64)


def analytic_geodesic(src_pos: np.ndarray, V: np.ndarray,
                      chunk: int = 16, out_dtype=np.float32) -> np.ndarray:
    """Great-circle distance rows ``arccos(clip(u . v))``: float64 math,
    ``out_dtype`` storage (f32 default; f64 for the float64 pipeline —
    plan_sphere_iso_f64_k4_2026-07-31)."""
    src_pos = np.asarray(src_pos, np.float64)
    V = np.asarray(V, np.float64)
    out = np.empty((len(src_pos), len(V)), out_dtype)
    for i in range(0, len(src_pos), chunk):
        d = np.arccos(np.clip(src_pos[i:i + chunk] @ V.T, -1.0, 1.0))
        out[i:i + chunk] = d.astype(out_dtype)
    return out


# ---------------------------------------------------------------------------
#  IO — float64 PLY with embedded normals + npz side files
# ---------------------------------------------------------------------------

def save_mesh_f64(path: Path, V: np.ndarray, F: np.ndarray,
                  normals: np.ndarray) -> None:
    """Binary little-endian PLY with DOUBLE vertex coords + normals.

    trimesh's exporter writes float32; the unit-norm < 1e-12 gate requires
    float64, hence this writer. ``trimesh.load`` reads it back losslessly.
    """
    V = np.asarray(V, np.float64)
    normals = np.asarray(normals, np.float64)
    F = np.asarray(F, np.int32)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment sphere_mesh_lib float64 unit-sphere mesh\n"
        f"element vertex {len(V)}\n"
        "property double x\nproperty double y\nproperty double z\n"
        "property double nx\nproperty double ny\nproperty double nz\n"
        f"element face {len(F)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    vert = np.hstack([V, normals]).astype("<f8")
    face = np.empty(len(F), dtype=[("n", "u1"), ("v", "<i4", (3,))])
    face["n"] = 3
    face["v"] = F
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(vert.tobytes())
        f.write(face.tobytes())


def save_level(level_dir: Path, V: np.ndarray, F: np.ndarray,
               src_idx: np.ndarray, dvert: np.ndarray,
               src_l0_idx: np.ndarray, dvert_dtype=np.float32) -> None:
    level_dir.mkdir(parents=True, exist_ok=True)
    normals = _project_unit(V)  # exact outward normals on the unit sphere
    save_mesh_f64(level_dir / "mesh.ply", V, F, normals)
    np.savez(level_dir / "normals.npz", normals=normals.astype(np.float32))
    np.savez(level_dir / "source_map.npz",
             source_local=np.asarray(src_idx, np.int64))
    np.savez(
        level_dir / "gt_geodesic.npz",
        dvert=dvert.astype(dvert_dtype),
        source_vertex_indices=np.asarray(src_idx, np.int64),
        source_positions=np.asarray(V[src_idx], np.float64),
        source_level0_indices=np.asarray(src_l0_idx, np.int64),
        all_source_level0_indices=np.asarray(src_l0_idx, np.int64),
    )


# ---------------------------------------------------------------------------
#  Per-shape driver
# ---------------------------------------------------------------------------

def _existing_level_dir(shape_dir: Path, level_idx: int) -> Optional[Path]:
    hits = sorted(shape_dir.glob(f"level_{level_idx}_v*"))
    for h in hits:
        if (h / "gt_geodesic.npz").exists() and (h / "mesh.ply").exists():
            return h
    return None


def build_level(shape_idx: int, level_idx: int, target: int,
                params: Dict[str, float], base_factor: float,
                count_tol: float, max_attempts: int,
                base_floor: int = DEFAULT_BASE_FLOOR
                ) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Build one level (retry with bumped child seed on gate failure)."""
    last = None
    for attempt in range(max_attempts):
        rng = _rng(shape_idx, level_idx, attempt)
        try:
            # +7%/attempt base-density bump: ACVD hits razor-thin
            # (grid, n_clusters) RESONANCES that shred the output with giant
            # holes; the same aspect/target is clean at +-15% density, so a
            # retry must vary the GRID, not just the noise seed.
            base_target = max(int(round(base_factor * target)), int(base_floor))
            base_target = int(round(base_target * (1.0 + 0.07 * attempt)))
            base = build_noisy_base(base_target,
                                    params["sigma_rel"], params["aspect"], rng)
            V, F = cluster_to_target(base, target)
        except RuntimeError as exc:  # unrepairable defect -> bump seed
            last = {"repair_error": str(exc)}
            continue
        rep = check_level_quality(V, F, target, count_tol)
        rep["attempt"] = attempt
        rep["base_points"] = int(base.n_points)
        if rep["pass"]:
            return V, F, rep
        last = rep
    raise RuntimeError(
        f"{shape_name(shape_idx)} level_{level_idx} (target {target}) failed the "
        f"quality gate after {max_attempts} attempts; last report: {last}")


def build_shape(shape_idx: int, out_root: Path,
                targets: Sequence[int] = DEFAULT_TARGETS,
                num_sources: int = DEFAULT_NUM_SOURCES,
                base_factor: float = DEFAULT_BASE_FACTOR,
                count_tol: float = DEFAULT_COUNT_TOL,
                max_attempts: int = DEFAULT_MAX_ATTEMPTS,
                base_floor: int = DEFAULT_BASE_FLOOR,
                skip_existing: bool = False,
                base_mode: str = "uv",
                iso_iters: int = ISO_FORCE_ITERS,
                dvert_dtype: str = "float32",
                verbose: bool = True) -> Dict:
    """Build all levels of one sphere shape. Returns the manifest dict.

    ``base_mode="uv"`` (default) is the original v2 noisy-UV + pyacvd path,
    byte-identical to pre-iso behavior. ``iso_force_rand`` / ``iso_force_fib``
    build the sphere_iso track (force relaxation, hard CV/min-angle gates,
    no sigma/aspect draw — Q8)."""
    from scipy.spatial import cKDTree

    name = shape_name(shape_idx)
    shape_dir = Path(out_root) / name
    shape_dir.mkdir(parents=True, exist_ok=True)
    iso = base_mode != "uv"
    params = None if iso else draw_shape_params(shape_idx)
    targets = sorted((int(t) for t in targets), reverse=True)

    manifest: Dict = {
        "shape": name, "seed": shape_idx, "generator": "sphere_mesh_lib v2",
        "radius": 1.0, "num_sources": int(num_sources),
        "base_factor": base_factor, "base_floor": int(base_floor),
        "count_tol": count_tol,
        **({"base_mode": base_mode, "iso_iters": int(iso_iters),
            "edge_cv_gate": ISO_EDGE_CV_MAX,
            "min_angle_gate_deg": ISO_MIN_ANGLE_DEG} if iso else
           {"sigma_rel": params["sigma_rel"], "aspect": params["aspect"]}),
        "targets": list(targets), "nested_levels": False,
        "geodesic": "analytic great-circle arccos(u.v)",
        "dvert_dtype": str(dvert_dtype),
        "levels": [],
    }
    if str(dvert_dtype) not in ("float32", "float64"):
        raise ValueError(f"dvert_dtype must be float32|float64, got {dvert_dtype}")
    _dvert_np = np.float32 if str(dvert_dtype) == "float32" else np.float64

    # Carry forward the previous manifest's per-level reports for levels we skip
    # (extending the ladder must not erase the gate metrics of levels already
    # built — the manifest is what validate_sphere.py reads the gates from).
    prev_levels: Dict[int, Dict] = {}
    prev_manifest_path = shape_dir / "manifest_sphere.json"
    if skip_existing and prev_manifest_path.exists():
        try:
            prev = json.loads(prev_manifest_path.read_text())
            prev_levels = {int(lv["level"]): lv for lv in prev.get("levels", [])
                           if "level" in lv}
        except (ValueError, KeyError, TypeError):
            prev_levels = {}

    finest_tree: Optional[cKDTree] = None
    for li, target in enumerate(targets, start=1):
        t0 = time.time()
        existing = _existing_level_dir(shape_dir, li) if skip_existing else None
        if existing is not None:
            if verbose:
                print(f"[{name}] level_{li} exists -> skip ({existing.name})")
            if finest_tree is None:  # finest level: still need it for the KDTree
                import trimesh
                m = trimesh.load(str(existing / "mesh.ply"), process=False)
                finest_tree = cKDTree(np.asarray(m.vertices, np.float64))
            carried = dict(prev_levels.get(li, {}))
            carried.update({"level": li, "dir": existing.name,
                            "skipped_existing": True})
            manifest["levels"].append(carried)
            continue

        if iso:
            V, F, rep = build_level_iso(shape_idx, li, target, base_mode,
                                        n_iters=iso_iters,
                                        count_tol=count_tol,
                                        max_attempts=max_attempts)
        else:
            V, F, rep = build_level(shape_idx, li, target, params,
                                    base_factor, count_tol, max_attempts,
                                    base_floor=base_floor)
        if finest_tree is None:
            finest_tree = cKDTree(V)
        src = analytic_fps(V, num_sources, _rng(shape_idx, li, 999))
        dvert = analytic_geodesic(V[src], V, out_dtype=_dvert_np)
        dvert[np.arange(len(src)), src] = 0.0
        src_l0 = finest_tree.query(V[src])[1].astype(np.int64)

        level_dir = shape_dir / f"level_{li}_v{len(V)}"
        save_level(level_dir, V, F, src, dvert, src_l0, dvert_dtype=_dvert_np)
        rep.update({"level": li, "dir": level_dir.name,
                    "seconds": round(time.time() - t0, 2)})
        manifest["levels"].append(rep)
        if verbose:
            print(f"[{name}] level_{li}_v{len(V)} target={target} "
                  f"attempt={rep['attempt']} min_angle={rep['min_angle_deg']:.2f} "
                  f"({rep['seconds']}s)")

    manifest["ok"] = True
    with open(shape_dir / "manifest_sphere.json", "w") as f:
        json.dump(manifest, f, indent=2)
    return manifest
