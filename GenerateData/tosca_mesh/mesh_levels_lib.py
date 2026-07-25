"""Multi-level mesh hierarchy for the TOSCA mesh-vertex geodesic track.

Per-shape pipeline
------------------
1. :func:`select_or_build_base` — choose the base mesh (~``base_target`` verts,
   ``<= max_verts``). Prefer the existing subdivided mesh whose vertex count is
   closest to the target *as-is*; high-res base preferred, else low-res. If no
   existing mesh is close enough, subdivide (butterfly default, √3 optional,
   ``auto`` picks whichever scheme lands closest to the target under the cap).
2. :func:`remesh_to_level0` — CGAL ``isotropic_remeshing`` (this is the
   "anisotropic remeshing" step requested for the butterfly mesh). CGAL keeps
   the new vertices on the input surface. The result is **level 0**.
3. :func:`build_level_hierarchy` — nested subset decimation via
   ``vtkDecimatePro`` (pyvista) to ``160k/80k/40k/20k/10k/5k``. Each level's
   vertices are a **strict subset** of the level above (snapped to the exact
   parent positions), hence of level 0, so every vertex lies exactly on the
   level-0 surface and geodesic transfer is pure index subsetting.
4. :func:`cotangent_vertex_normals` — per-level cotangent-Laplacian
   (mean-curvature) normals with an area-weighted fallback.

Output layout (per shape, under ``out_root``)::

    <shape>/level_<N>_v<count>/
        mesh.ply         # triangle mesh
        normals.npz      # normals (V,3) f32
        level_map.npz    # to_level0 (V,) i64
    <shape>/manifest.json

Reuses CGAL plumbing from ``GenerateData/tools/protected_remesh_embedded.py``
and subdivision from ``GenerateData/utils/mesh_subdivision.py``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import trimesh

from GenerateData.utils.mesh_subdivision import (
    butterfly_subdivide,
    sqrt3_subdivide,
    compute_subdivision_steps,
)

# Default downsample targets for levels 1..6 (vertex counts).
DEFAULT_TARGETS: Tuple[int, ...] = (160_000, 80_000, 40_000, 20_000, 10_000, 5_000)
DEFAULT_BASE_TARGET = 2_000_000
DEFAULT_MAX_VERTS = 3_300_000
# An existing mesh at >= BASE_FLOOR vertices (and <= max_verts) is used as the
# base as-is rather than subdividing a smaller one.
BASE_FLOOR = 1_000_000


# ---------------------------------------------------------------------------
#  Mesh I/O helpers
# ---------------------------------------------------------------------------

def load_mesh(path) -> Tuple[np.ndarray, np.ndarray]:
    """Load a triangle mesh as ``(V (n,3) f64, F (m,3) i64)`` (no processing)."""
    m = trimesh.load(str(path), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    V = np.asarray(m.vertices, dtype=np.float64)
    F = np.asarray(m.faces, dtype=np.int64)
    return V, F


def save_mesh(path, V: np.ndarray, F: np.ndarray, normals: Optional[np.ndarray] = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = trimesh.Trimesh(vertices=np.asarray(V, dtype=np.float64),
                        faces=np.asarray(F, dtype=np.int64), process=False)
    if normals is not None:
        # Write per-vertex normals into the PLY (nx,ny,nz) so 3D viewers shade the
        # mesh smoothly/consistently with the raw inputs (geometry is unchanged).
        m.vertex_normals = np.asarray(normals, dtype=np.float64)
    m.export(str(path))


def ply_vertex_count(path) -> int:
    """Read just the ``element vertex N`` count from a PLY header (cheap)."""
    n = -1
    with open(path, "rb") as fh:
        for _ in range(60):
            line = fh.readline()
            if not line:
                break
            s = line.strip().decode("ascii", "ignore")
            if s.startswith("element vertex"):
                n = int(s.split()[-1])
            elif s == "end_header":
                break
    return n


def surface_area(V: np.ndarray, F: np.ndarray) -> float:
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1).sum())


def boundary_edge_count(F: np.ndarray) -> int:
    """Number of boundary edges (edges incident to exactly one face) = open holes."""
    F = np.asarray(F, np.int64)
    if len(F) == 0:
        return 0
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c == 1).sum())


def target_edge_for_vertex_count(V: np.ndarray, F: np.ndarray, target_verts: int) -> float:
    """Uniform edge length whose isotropic mesh has ~``target_verts`` vertices.

    For a closed triangulated surface of total area ``A`` tiled by ~equilateral
    triangles of edge ``L``: faces ``F ≈ A / ((√3/4) L²)`` and verts ``V ≈ F/2``
    (Euler), hence ``L ≈ sqrt(2 A / (√3 · V))``.
    """
    A = surface_area(V, F)
    target_verts = max(int(target_verts), 1)
    return float(np.sqrt(2.0 * A / (np.sqrt(3.0) * target_verts)))


# ---------------------------------------------------------------------------
#  Base-mesh selection / construction
# ---------------------------------------------------------------------------

def list_shape_meshes(shape: str, data_root) -> List[Dict]:
    """Enumerate candidate mesh PLYs for ``shape`` with cheap vertex counts.

    Returns a list of dicts: ``{path, kind, res, n_verts}`` where ``kind`` is
    one of ``raw_high``/``raw_low``/``subdiv`` and ``res`` is ``high``/``low``.
    """
    shape_dir = Path(data_root) / "processed" / shape
    out: List[Dict] = []
    if not shape_dir.is_dir():
        return out
    for p in sorted(shape_dir.glob("mesh_*_res*.ply")):
        name = p.name
        res = "high" if "high_res" in name else ("low" if "low_res" in name else "?")
        if "subdivide" in name:
            kind = "subdiv"
        else:
            kind = f"raw_{res}"
        out.append({"path": p, "kind": kind, "res": res,
                    "n_verts": ply_vertex_count(p)})
    return out


def _best_existing(meshes: List[Dict], target: int, max_verts: int) -> Optional[Dict]:
    eligible = [m for m in meshes if 0 < m["n_verts"] <= max_verts]
    if not eligible:
        return None
    return min(eligible, key=lambda m: abs(m["n_verts"] - target))


def _smallest_base(meshes: List[Dict], prefer: str) -> Optional[Dict]:
    """Pick the un-subdivided base mesh to subdivide from."""
    raws = [m for m in meshes if m["kind"].startswith("raw")]
    if not raws:
        return None
    if prefer in ("high", "low"):
        cand = [m for m in raws if m["res"] == prefer]
        if cand:
            return min(cand, key=lambda m: m["n_verts"])
    # auto: prefer high-res raw if present, else low-res
    highs = [m for m in raws if m["res"] == "high"]
    if highs:
        return min(highs, key=lambda m: m["n_verts"])
    return min(raws, key=lambda m: m["n_verts"])


def _plan_subdivision(n_start: int, target: int, max_verts: int,
                      scheme: str) -> Tuple[str, int, int]:
    """Choose (scheme, steps, predicted_verts) landing closest to target ≤ cap."""
    schemes = ["butterfly", "sqrt3"] if scheme == "auto" else [scheme]
    best = None
    for sch in schemes:
        factor = 4 if sch == "butterfly" else 3
        v = max(int(n_start), 1)
        steps = 0
        # consider every step count whose result is <= max_verts, plus the
        # first one that exceeds it (in case it's closest while still <= cap).
        candidates = [(0, v)]
        while v * factor <= max_verts and steps < 12:
            v *= factor
            steps += 1
            candidates.append((steps, v))
        for st, pv in candidates:
            score = abs(pv - target)
            if best is None or score < best[0]:
                best = (score, sch, st, pv)
    _, sch, st, pv = best
    return sch, st, pv


def select_or_build_base(shape: str, data_root, *, base_target: int = DEFAULT_BASE_TARGET,
                         max_verts: int = DEFAULT_MAX_VERTS, scheme: str = "auto",
                         steps: Optional[int] = None, prefer: str = "auto",
                         verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Return ``(V, F, info)`` for the pre-remesh base mesh of ``shape``."""
    meshes = list_shape_meshes(shape, data_root)
    if not meshes:
        raise FileNotFoundError(
            f"No mesh PLYs found for shape {shape!r} under {data_root}/processed/{shape}")
    info: Dict = {"shape": shape, "candidates": [
        {"name": m["path"].name, "n_verts": m["n_verts"], "kind": m["kind"]} for m in meshes]}

    # Problematic (multi-component) sources: alpha-wrap the raw mesh into ONE
    # clean watertight manifold first (connecting the separated pieces), then
    # subdivide normally. Trigger = raw source has > 1 connected component
    # (e.g. gorilla 24-38, lioness ~63 separated scan pieces). This avoids the
    # cached butterfly mesh (also broken) and the butterfly-shattering problem.
    raw_base = _smallest_base(meshes, prefer)
    if raw_base is not None:
        Vr, Fr = load_mesh(raw_base["path"])
        frac = largest_component_fraction(Vr, Fr)
        if frac < FRAG_THRESHOLD:  # genuinely fragmented (largest comp < 97%)
            n_comp = count_face_components(Vr, Fr)
            if verbose:
                print(f"[base] {shape}: raw {raw_base['path'].name} fragmented "
                      f"(largest_frac={frac:.3f}, {n_comp} components) -> alpha-wrap "
                      f"to a single clean manifold, then subdivide")
            Vw, Fw = alpha_wrap_mesh(Vr, Fr, verbose=verbose)
            sch = scheme if scheme in ("butterfly", "sqrt3") else "butterfly"
            st = steps if (steps is not None and steps >= 0) else \
                _plan_subdivision(len(Vw), base_target, max_verts, sch)[1]
            V, F = _apply_subdivision(Vw, Fw, sch, st)
            info.update(source=raw_base["path"].name, mode="alpha_wrap_subdivided",
                        scheme=sch, steps=st, repaired=f"alpha_wrap({n_comp}->1)",
                        n_verts=len(V))
            if verbose:
                print(f"[base] {shape}: alpha-wrapped ({n_comp}->1) + {st}x {sch} "
                      f"-> {len(V):,} verts")
            return V, F, info

    # Explicit subdivision steps override everything.
    if steps is not None and steps >= 0:
        base = _smallest_base(meshes, prefer) or _best_existing(meshes, base_target, 10**12)
        V, F = load_mesh(base["path"])
        sch = scheme if scheme in ("butterfly", "sqrt3") else "butterfly"
        V, F = _apply_subdivision(V, F, sch, steps)
        info.update(source=base["path"].name, mode="explicit_steps",
                    scheme=sch, steps=steps, n_verts=len(V))
        if verbose:
            print(f"[base] {shape}: {base['path'].name} + {steps}x {sch} -> {len(V):,} verts")
        return V, F, info

    best = _best_existing(meshes, base_target, max_verts)
    if best is not None and best["n_verts"] >= BASE_FLOOR:
        V, F = load_mesh(best["path"])
        info.update(source=best["path"].name, mode="existing_as_is", scheme=None,
                    steps=0, n_verts=len(V))
        if verbose:
            print(f"[base] {shape}: use existing {best['path'].name} as-is "
                  f"({len(V):,} verts, target {base_target:,}, cap {max_verts:,})")
        return V, F, info

    # Need to subdivide a small base toward the target.
    base = _smallest_base(meshes, prefer)
    if base is None:
        # No raw base; fall back to the largest eligible existing mesh.
        base = best or max(meshes, key=lambda m: m["n_verts"])
    sch, st, pv = _plan_subdivision(base["n_verts"], base_target, max_verts, scheme)
    V, F = load_mesh(base["path"])
    V, F = _apply_subdivision(V, F, sch, st)
    info.update(source=base["path"].name, mode="subdivided", scheme=sch, steps=st,
                predicted_verts=pv, n_verts=len(V))
    if verbose:
        print(f"[base] {shape}: {base['path'].name} ({base['n_verts']:,}) "
              f"+ {st}x {sch} -> {len(V):,} verts (target {base_target:,}, cap {max_verts:,})")
    return V, F, info


def _apply_subdivision(V, F, scheme: str, steps: int):
    if steps <= 0:
        return np.asarray(V, np.float64), np.asarray(F, np.int64)
    if scheme == "butterfly":
        V, F = butterfly_subdivide(V, F, steps, omega=0.0)
    elif scheme == "sqrt3":
        V, F = sqrt3_subdivide(V, F, steps)
    else:
        raise ValueError(f"Unknown subdivision scheme: {scheme!r}")
    return np.asarray(V, np.float64), np.asarray(F, np.int64)


# ---------------------------------------------------------------------------
#  CGAL isotropic remesh  ->  level 0
# ---------------------------------------------------------------------------

def sanitize_mesh(V: np.ndarray, F: np.ndarray, tol: float = 1e-10
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Drop degenerate faces, merge coincident vertices, drop unused vertices."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    if len(F) == 0:
        return V, F
    # drop dup-index / zero-area faces
    dup = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    F = F[~(dup | (area <= 0.0))]
    # merge coincident vertices (CGAL can emit byte-distinct duplicates)
    key = np.round(V / tol).astype(np.int64)
    _, first_idx, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    Vn = V[first_idx]
    Fn = inv[F]
    dup = (Fn[:, 0] == Fn[:, 1]) | (Fn[:, 1] == Fn[:, 2]) | (Fn[:, 0] == Fn[:, 2])
    Fn = Fn[~dup]
    # drop unused vertices
    used = np.unique(Fn)
    remap = -np.ones(len(Vn), np.int64)
    remap[used] = np.arange(len(used))
    return Vn[used], remap[Fn]


def cgal_isotropic_remesh(V: np.ndarray, F: np.ndarray, target_edge: float,
                          iters: int = 3, verbose: bool = True
                          ) -> Tuple[np.ndarray, np.ndarray]:
    """Run CGAL ``isotropic_remeshing`` with no protected edges; sanitize output.

    Reuses the CGAL plumbing (``build_polyhedron`` / ``polyhedron_to_arrays``)
    from ``GenerateData.tools.protected_remesh_embedded``.
    """
    from CGAL import CGAL_Polygon_mesh_processing as PMP  # heavy import, lazy
    from GenerateData.tools.protected_remesh_embedded import (
        build_polyhedron, polyhedron_to_arrays,
    )
    t0 = time.time()
    P = build_polyhedron(np.asarray(V, np.float64), np.asarray(F, np.int64))
    if verbose:
        print(f"[cgal] polyhedron V={P.size_of_vertices():,} F={P.size_of_facets():,} "
              f"valid={P.is_valid()}  ({time.time()-t0:.1f}s)")
    facets = list(P.facets())
    t0 = time.time()
    # signature matches the working call in run_protected_remesh (empty
    # protected-halfedge list, protect_constraints=True is a no-op then).
    PMP.isotropic_remeshing(facets, float(target_edge), P, int(iters), [], True)
    if verbose:
        print(f"[cgal] remesh target_edge={target_edge:.6f} iters={iters} -> "
              f"V={P.size_of_vertices():,} F={P.size_of_facets():,}  ({time.time()-t0:.1f}s)")
    Vo, Fo = polyhedron_to_arrays(P)
    Vo, Fo = sanitize_mesh(Vo, Fo)
    if verbose:
        print(f"[cgal] sanitized -> V={len(Vo):,} F={len(Fo):,}")
    return Vo, Fo


def alpha_wrap_mesh(V: np.ndarray, F: np.ndarray, *, alpha_div: float = 40.0,
                    offset_ratio: float = 30.0, verbose: bool = True
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """CGAL alpha-wrap a (possibly broken / multi-component / non-manifold) mesh
    into a single clean WATERTIGHT MANIFOLD.

    Used for problematic source meshes (>1 connected component — e.g. the
    gorilla/lioness TOSCA scans are in 24-63 separated pieces). Alpha wrapping
    bridges the gaps between pieces, producing one manifold surface that then
    butterfly-subdivides cleanly. ``alpha`` (offset distance) is set relative to
    the bbox diagonal; if the wrap still yields >1 component the alpha is coarsened
    until it merges.
    """
    from CGAL import CGAL_Alpha_wrap_3 as AW
    from CGAL.CGAL_Kernel import Point_3
    from CGAL.CGAL_Polyhedron_3 import Polyhedron_3
    from GenerateData.tools.protected_remesh_embedded import polyhedron_to_arrays
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    pts = AW.Point_3_Vector()
    for p in V:
        pts.append(Point_3(float(p[0]), float(p[1]), float(p[2])))
    polys = AW.Polygon_Vector()
    for fc in F:
        iv = AW.Int_Vector()
        iv.append(int(fc[0])); iv.append(int(fc[1])); iv.append(int(fc[2]))
        polys.append(iv)
    Vo, Fo = V, F
    for ad in (alpha_div, 30.0, 22.0, 16.0, 12.0):
        alpha = diag / ad
        offset = alpha / offset_ratio
        Q = Polyhedron_3()
        AW.alpha_wrap_3(pts, polys, alpha, offset, Q)
        Vo, Fo = polyhedron_to_arrays(Q)
        nc = count_face_components(Vo, Fo)
        if verbose:
            print(f"[alpha_wrap] alpha=diag/{ad:g}={alpha:.4f} -> V={len(Vo):,} components={nc}")
        if nc <= 1:
            break
    return Vo, np.asarray(Fo, np.int64)


def remesh_to_level0(V: np.ndarray, F: np.ndarray, *, target_verts: int = DEFAULT_BASE_TARGET,
                     max_verts: int = DEFAULT_MAX_VERTS, iters: int = 3,
                     verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Anisotropic (CGAL isotropic) remesh of the base to ~``target_verts`` -> level 0."""
    info: Dict = {"target_verts": int(target_verts)}
    te = target_edge_for_vertex_count(V, F, target_verts)
    V0, F0 = cgal_isotropic_remesh(V, F, te, iters=iters, verbose=verbose)
    tries = 0
    # If we overshoot the hard cap, coarsen the target edge and retry.
    while len(V0) > max_verts and tries < 3:
        te *= 1.18
        tries += 1
        if verbose:
            print(f"[cgal] level0 {len(V0):,} > cap {max_verts:,}; retry te={te:.6f}")
        V0, F0 = cgal_isotropic_remesh(V, F, te, iters=iters, verbose=verbose)
    info.update(target_edge=float(te), retries=tries, n_verts=int(len(V0)),
                n_faces=int(len(F0)))
    return V0, F0, info


def _mean_edge_len(V: np.ndarray, F: np.ndarray) -> float:
    e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
    return float(np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1).mean())


def _frac_below_deg(V: np.ndarray, F: np.ndarray, deg: float = 10.0) -> float:
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    l0 = np.linalg.norm(b - a, axis=1); l1 = np.linalg.norm(c - b, axis=1)
    l2 = np.linalg.norm(a - c, axis=1)
    def ang(x, y, opp):
        return np.degrees(np.arccos(np.clip((x**2 + y**2 - opp**2) / np.maximum(2*x*y, 1e-12), -1, 1)))
    mn = np.minimum.reduce([ang(l0, l2, l1), ang(l0, l1, l2), ang(l1, l2, l0)])
    return float((mn < deg).mean())


def remesh_l0_isotropic(V: np.ndarray, F: np.ndarray, *, densify_frac: float = 0.0,
                        iters: int = 3, verbose: bool = True
                        ) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Isotropic-remesh an existing L0 mesh to REMOVE SLIVERS (cascade_ladder_rf_v2).

    CGAL ``isotropic_remeshing`` keeps new vertices ON the input surface (Hausdorff
    drift ≪ target_edge) and does NOT close holes (open boundaries are preserved —
    border edges are resampled along the boundary, never filled). ``densify_frac``
    grows the vertex budget: target_verts = |V| · (1 + densify_frac) (e.g. 0.15–0.20
    for ~1M-vert L0s, 0.05–0.07 for >2M). No source pinning — sources are FPS'd on
    the coarsest level AFTER decimation (they are then a subset of every level + L0).

    Returns ``(V', F', stats)`` with before/after sliver + Hausdorff-proxy stats.
    """
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    target_verts = int(round(len(V) * (1.0 + max(densify_frac, 0.0))))
    te = target_edge_for_vertex_count(V, F, target_verts)
    sliv_before = _frac_below_deg(V, F, 10.0)
    # CGAL's verts≈faces/2 estimate OVERSHOOTS on open/curved TOSCA meshes (wolf: +37% for a
    # +17% request). Correct target_edge (verts ∝ 1/edge²) until actual is within the band
    # [req, req+0.06] or 2 retries are used — so the densify budget is actually respected.
    hi_frac = max(densify_frac, 0.0) + 0.06
    Vo, Fo = cgal_isotropic_remesh(V, F, te, iters=iters, verbose=verbose)
    for _ in range(2):
        act = len(Vo) / max(len(V), 1) - 1.0
        if act <= hi_frac:
            break
        te *= float(np.sqrt(len(Vo) / max(target_verts, 1)))   # coarsen to shed the overshoot
        if verbose:
            print(f"[remesh_l0] overshoot +{act*100:.1f}% > +{hi_frac*100:.0f}%; "
                  f"retry target_edge={te:.6f}", flush=True)
        Vo, Fo = cgal_isotropic_remesh(V, F, te, iters=iters, verbose=verbose)
    sliv_after = _frac_below_deg(Vo, Fo, 10.0)
    stats = {"n_verts_in": int(len(V)), "n_verts_out": int(len(Vo)),
             "densify_frac_req": float(densify_frac),
             "densify_frac_act": float(len(Vo) / max(len(V), 1) - 1.0),
             "target_edge": float(te), "mean_edge_in": _mean_edge_len(V, F),
             "iters": int(iters), "bbox_diag": diag,
             "sliver10_pct_in": 100 * sliv_before, "sliver10_pct_out": 100 * sliv_after}
    if verbose:
        print(f"[remesh_l0] V {len(V):,}->{len(Vo):,} (+{stats['densify_frac_act']*100:.1f}%) "
              f"<10deg {100*sliv_before:.2f}%->{100*sliv_after:.2f}%", flush=True)
    return Vo, np.asarray(Fo, np.int64), stats


# ---------------------------------------------------------------------------
#  Nested subset decimation (level 1..N)
# ---------------------------------------------------------------------------

def _to_pv(V: np.ndarray, F: np.ndarray):
    import pyvista as pv
    F = np.asarray(F, np.int64)
    faces = np.empty((len(F), 4), dtype=np.int64)
    faces[:, 0] = 3
    faces[:, 1:] = F
    return pv.PolyData(np.asarray(V, np.float64), faces.ravel())


def _pv_faces(mesh) -> np.ndarray:
    try:
        return np.asarray(mesh.regular_faces, dtype=np.int64)
    except Exception:
        f = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 4)
        return f[:, 1:]


def decimate_subset(V: np.ndarray, F: np.ndarray, target_verts: int, *,
                    tol: float = 0.02, max_tries: int = 8, verbose: bool = True
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decimate to ~``target_verts`` keeping a STRICT subset of input vertices.

    Uses ``vtkDecimatePro`` (vertex removal, ``splitting=False`` so no new
    points). Output vertices are snapped back to the exact input positions and
    indices, guaranteeing nesting. Returns ``(Vsub, Fsub, to_parent)`` where
    ``to_parent[i]`` is the index in the input mesh of output vertex ``i`` and
    ``Vsub[i] == V[to_parent[i]]`` exactly.
    """
    from scipy.spatial import cKDTree
    Vin = np.asarray(V, np.float64)
    Fin = np.asarray(F, np.int64)
    n_in = len(Vin)
    if target_verts >= n_in:
        return Vin.copy(), Fin.copy(), np.arange(n_in, dtype=np.int64)

    tree = cKDTree(Vin)
    target_ratio = target_verts / n_in
    red = 1.0 - target_ratio
    best = None
    pdata = _to_pv(Vin, Fin)
    for it in range(max_tries):
        red = float(min(max(red, 1e-4), 0.9995))
        dec = None
        for preserve in (True, False):
            d = pdata.decimate_pro(red, splitting=False, preserve_topology=preserve,
                                   boundary_vertex_deletion=False)
            nout = d.n_points
            dec = d
            # preserve_topology=True may refuse to reach the target; if it
            # leaves too many verts, retry the same reduction without it.
            if not (preserve and nout > target_verts * (1 + tol)):
                break
        nout = dec.n_points
        err = (nout - target_verts) / max(target_verts, 1)
        if best is None or abs(err) < abs(best[1]):
            best = (dec, err)
        if abs(err) <= tol:
            break
        # proportional correction on the kept fraction
        kept = max(nout, 1) / n_in
        red = 1.0 - target_ratio * (kept / max(1.0 - red, 1e-6))
    dec, err = best
    Vd = np.asarray(dec.points, np.float64)
    Fd = _pv_faces(dec)
    dist, parent = tree.query(Vd, k=1)
    parent = parent.astype(np.int64)
    if len(np.unique(parent)) != len(parent):
        # extremely rare: two output verts snap to the same parent — collapse.
        uniq, inv = np.unique(parent, return_inverse=True)
        parent = uniq
        Fd = inv[Fd]
        Vd = Vin[parent]
        dup = (Fd[:, 0] == Fd[:, 1]) | (Fd[:, 1] == Fd[:, 2]) | (Fd[:, 0] == Fd[:, 2])
        Fd = Fd[~dup]
    Vsub = Vin[parent]  # exact subset positions
    # Drop duplicate faces (snap-to-parent can make two faces coincide). This
    # only removes redundant faces — vertices and the parent map are untouched,
    # so nesting stays exact.
    Fd = np.asarray(Fd, np.int64)
    if len(Fd):
        _, uniq = np.unique(np.sort(Fd, axis=1), axis=0, return_index=True)
        n_dup = len(Fd) - len(uniq)
        if n_dup:
            Fd = Fd[np.sort(uniq)]
    else:
        n_dup = 0
    if verbose:
        print(f"[decimate] {n_in:,} -> {len(Vsub):,} (target {target_verts:,}, "
              f"err {err*100:+.2f}%, snap_max {float(dist.max()):.2e}, "
              f"dup_faces_dropped {n_dup})")
    return Vsub, Fd, parent


# ---------------------------------------------------------------------------
#  Quadric decimation + pinned sources  (clean surfaces; barycentric geodesic)
# ---------------------------------------------------------------------------

def decimate_quadric(V: np.ndarray, F: np.ndarray, target_verts: int,
                     verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Quadric (vtkQuadricDecimation) decimation to ~``target_verts``.

    Produces HIGH-QUALITY triangles (few slivers) but MOVES vertices to
    error-optimal positions — so the output is NOT a vertex subset of the input
    (geodesic is transferred barycentrically instead of by index subsetting).
    """
    import pyvista as pv
    Vin = np.asarray(V, np.float64)
    Fin = np.asarray(F, np.int64)
    if target_verts >= len(Vin):
        return Vin.copy(), Fin.copy()
    red = float(min(max(1.0 - target_verts / len(Vin), 0.0), 0.9999))
    d = _to_pv(Vin, Fin).decimate(red, volume_preservation=True)
    Vo = np.asarray(d.points, np.float64)
    Fo = _pv_faces(d)
    if verbose:
        err = (len(Vo) - target_verts) / max(target_verts, 1) * 100
        print(f"[quadric] {len(Vin):,} -> {len(Vo):,} (target {target_verts:,}, "
              f"err {err:+.2f}%)")
    return Vo, np.asarray(Fo, np.int64)


def decimate_pro_manifold(V: np.ndarray, F: np.ndarray, target_verts: int,
                          verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Topology-PRESERVING decimation to ~``target_verts`` (vtkDecimatePro with
    ``preserve_topology=True``, ``splitting=False``).

    Unlike :func:`decimate_quadric` (vtkQuadricDecimation), this never collapses
    through a topological feature, so it does NOT introduce non-manifold edges.
    Used for the alpha-wrap LOW base, where the wrapped surface is a clean closed
    manifold and must stay manifold through butterfly subdivision (quadric
    decimation could re-inject a non-manifold edge — e.g. gorilla20). It does not
    snap to parent indices (the wrapped base need not be a vertex subset)."""
    import pyvista as pv
    Vin = np.asarray(V, np.float64)
    Fin = np.asarray(F, np.int64)
    if target_verts >= len(Vin):
        return Vin.copy(), Fin.copy()
    red = float(min(max(1.0 - target_verts / len(Vin), 0.0), 0.9999))
    d = _to_pv(Vin, Fin).decimate_pro(red, preserve_topology=True, splitting=False,
                                      boundary_vertex_deletion=False)
    Vo = np.asarray(d.points, np.float64)
    Fo = np.asarray(_pv_faces(d), np.int64)
    if verbose:
        err = (len(Vo) - target_verts) / max(target_verts, 1) * 100
        print(f"[decimate_pro] {len(Vin):,} -> {len(Vo):,} (target {target_verts:,}, "
              f"err {err:+.2f}%, nm_edges {count_nonmanifold_edges(Vo, Fo)})")
    return Vo, Fo


def pin_sources(V: np.ndarray, F: np.ndarray, source_positions: np.ndarray,
                verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pin each source so it is an EXACT vertex of the mesh.

    The 64 FPS sources must be identical exact vertices in EVERY level (the
    surrounding geometry is quadric/barycentric, but the sources are exact).
    Each source is snapped onto a unique nearest level vertex, which is then
    moved to the exact source position. Returns ``(V', F', source_local_idx)``.
    """
    from scipy.spatial import cKDTree
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64)
    S = np.asarray(source_positions, np.float64)
    if len(S) == 0:
        return V, F, np.empty(0, np.int64)
    k = int(min(16, len(V)))
    dist, idxs = cKDTree(V).query(S, k=k)
    if idxs.ndim == 1:
        idxs = idxs[:, None]
        dist = dist[:, None]
    src_local = np.full(len(S), -1, np.int64)
    used = set()
    for j in range(len(S)):
        for cand in idxs[j]:
            ci = int(cand)
            if ci not in used:
                used.add(ci)
                V[ci] = S[j]          # move to exact source position
                src_local[j] = ci
                break
    if (src_local < 0).any():  # extremely rare: fall back to appending a vertex
        for j in np.where(src_local < 0)[0]:
            src_local[j] = len(V)
            V = np.vstack([V, S[j].reshape(1, 3)])
    if verbose:
        diag = float(np.linalg.norm(V.max(0) - V.min(0)))
        print(f"[pin] {len(S)} sources pinned exact "
              f"(max snap move {float(dist[:, 0].max()):.4f}, diag {diag:.1f})")
    return V, F, src_local


def build_quadric_levels(V0: np.ndarray, F0: np.ndarray, *,
                         targets: Tuple[int, ...] = DEFAULT_TARGETS,
                         source_positions: Optional[np.ndarray] = None,
                         source_l0_indices: Optional[np.ndarray] = None,
                         n_components: Optional[int] = 1,
                         verbose: bool = True) -> List[Dict]:
    """Build levels 0..N by QUADRIC-decimating L0 independently per level (clean
    surfaces). The 64 ``source_positions`` are pinned EXACT in every level.

    Levels are NOT vertex-subsets of L0 (geodesic is transferred barycentrically
    via each vertex's closest L0 triangle). Each level dict carries ``V``, ``F``
    and ``source_local`` (the local indices of the pinned sources).
    """
    V0 = np.asarray(V0, np.float64)
    F0 = np.asarray(F0, np.int64)
    # Level 0: sources are exact L0 vertices already.
    levels: List[Dict] = [{
        "level": 0, "V": V0, "F": F0,
        "source_local": (np.asarray(source_l0_indices, np.int64)
                         if source_l0_indices is not None else np.empty(0, np.int64)),
    }]
    for li, t in enumerate(targets, start=1):
        if t >= len(V0):
            Vp, Fp = V0.copy(), F0.copy()
            sl = (np.asarray(source_l0_indices, np.int64)
                  if source_l0_indices is not None else np.empty(0, np.int64))
        else:
            Vq, Fq = decimate_quadric(V0, F0, t, verbose=verbose)
            if n_components is not None:
                Vq, Fq, _ = keep_top_k_components(Vq, Fq, n_components)
            if source_positions is not None and len(source_positions):
                Vp, Fp, sl = pin_sources(Vq, Fq, source_positions, verbose=verbose)
            else:
                Vp, Fp, sl = Vq, Fq, np.empty(0, np.int64)
        levels.append({"level": li, "V": Vp, "F": Fp, "source_local": sl})
    return levels


# ---------------------------------------------------------------------------
#  Subset QEM decimation (openmesh, locked sources) + Delaunay edge-flip
#  -> vertices are an EXACT subset of L0, so geodesic transfer is pure index
#     subsetting (zero interpolation error); edge-flip removes the slivers that
#     vertex-constrained decimation leaves, without moving any vertex.
# ---------------------------------------------------------------------------

def _interior_edges(F: np.ndarray):
    """Per interior manifold edge return (a,b,c,d,f1,f2): edge a-b shared by
    triangles (a,b,c)=f1 and (a,b,d)=f2."""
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


def delaunay_edge_flip(V: np.ndarray, F: np.ndarray, *, passes: int = 12,
                       min_gain: float = 0.5, verbose: bool = False) -> np.ndarray:
    """Min-angle-improving extrinsic edge flips. Vertices are NEVER moved, so a
    vertex-subset stays a subset and locked sources stay exact. Each flip
    replaces edge a-b with c-d only when (1) it raises the pair's min angle by
    ``min_gain`` deg, (2) the quad is convex in the local tangent plane (diagonals
    cross -> no foldover), and (3) c-d is not already an edge (a live edge set
    keeps this true across same-pass flips -> manifoldness preserved). Returns the
    new face array (same vertices)."""
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64).copy()
    for it in range(passes):
        a, b, c, d, f1, f2 = _interior_edges(F)
        A, B, C, D = V[a], V[b], V[c], V[d]
        P1 = V[F[f1]]; P2 = V[F[f2]]
        n_avg = (np.cross(P1[:, 1] - P1[:, 0], P1[:, 2] - P1[:, 0])
                 + np.cross(P2[:, 1] - P2[:, 0], P2[:, 2] - P2[:, 0]))
        nn = n_avg / (np.linalg.norm(n_avg, axis=1, keepdims=True) + 1e-30)
        cur = np.minimum(_tri_min_angle(A, B, C), _tri_min_angle(A, B, D))
        new = np.minimum(_tri_min_angle(A, C, D), _tri_min_angle(B, C, D))
        cand = (new - cur) > min_gain
        # convex-quad (diagonal-crossing) test in the local tangent plane
        ref = np.zeros((len(a), 3)); ref[:, 0] = 1.0
        ref[np.abs((nn * ref).sum(1)) > 0.9] = [0, 1.0, 0]
        e1 = ref - (ref * nn).sum(1, keepdims=True) * nn
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-30
        e2 = np.cross(nn, e1)

        def _proj(Pp):
            return np.stack([(Pp * e1).sum(1), (Pp * e2).sum(1)], 1)
        a2, b2, c2, d2 = _proj(A), _proj(B), _proj(C), _proj(D)

        def _cr(o, p, q):
            return (p[:, 0] - o[:, 0]) * (q[:, 1] - o[:, 1]) - (p[:, 1] - o[:, 1]) * (q[:, 0] - o[:, 0])
        cand &= (_cr(c2, d2, a2) * _cr(c2, d2, b2) < 0) & (_cr(a2, b2, c2) * _cr(a2, b2, d2) < 0)
        if cand.any():
            existing = set(map(tuple, np.sort(np.concatenate(
                [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1).tolist()))
            cd = np.sort(np.stack([c, d], 1), axis=1)
            cand &= ~np.array([tuple(x) in existing for x in cd.tolist()])
        idx = np.where(cand)[0]
        if len(idx) == 0:
            break
        gain = new - cur
        idx = idx[np.argsort(-gain[idx])]
        used = np.zeros(len(F), bool); flips = 0
        live = set(map(tuple, np.sort(np.concatenate(
            [F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1).tolist()))
        for k in idx:
            ff1, ff2 = f1[k], f2[k]
            if used[ff1] or used[ff2]:
                continue
            cdk = (int(min(c[k], d[k])), int(max(c[k], d[k])))
            if cdk in live:                       # would duplicate an edge -> skip
                continue
            abk = (int(min(a[k], b[k])), int(max(a[k], b[k])))
            t1 = np.array([a[k], c[k], d[k]]); t2 = np.array([b[k], d[k], c[k]])
            if np.dot(np.cross(V[t1[1]] - V[t1[0]], V[t1[2]] - V[t1[0]]), nn[k]) < 0:
                t1 = t1[::-1]
            if np.dot(np.cross(V[t2[1]] - V[t2[0]], V[t2[2]] - V[t2[0]]), nn[k]) < 0:
                t2 = t2[::-1]
            F[ff1] = t1; F[ff2] = t2
            used[ff1] = used[ff2] = True
            live.discard(abk); live.add(cdk)
            flips += 1
        if verbose:
            ang = _tri_min_angle(V[F[:, 0]], V[F[:, 1]], V[F[:, 2]])
            print(f"  [flip] pass {it}: {flips} flips | min={ang.min():.3f} "
                  f"<10deg={(ang < 10).mean() * 100:.2f}%")
        if flips == 0:
            break
    return F


def decimate_subset_qem(V0: np.ndarray, F0: np.ndarray, target_verts: int,
                        protected_l0_idx: np.ndarray, *, edge_flip: bool = True,
                        flip_passes: int = 12, min_roundness: Optional[float] = None,
                        aspect_ratio: Optional[float] = None, verbose: bool = True
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """QEM half-edge-collapse decimation to ``target_verts`` with ``protected_l0_idx``
    vertices LOCKED (never collapsed -> survive EXACT). Survivors keep their exact
    L0 positions (half-edge collapse never moves vertices), so the result is an
    exact vertex-subset of L0. Optionally cleans slivers with Delaunay edge flips
    (no vertex moves). Returns ``(V', F', to_level0)`` where ``to_level0`` are the
    L0 vertex indices of the survivors.

    ``min_roundness`` (0..1) / ``aspect_ratio`` add openmesh ``ModRoundness`` /
    ``ModAspectRatio`` BINARY anti-sliver guards (Fix-2): a collapse is rejected if it
    would produce a degenerate/slivery triangle, so the output has far fewer slivers.
    NOTE: a tight guard can STALL decimation a little above ``target_verts`` (no valid
    collapse remains) — acceptable since the targets are approximate.  Protecting
    high-curvature verts is done by the CALLER via ``protected_l0_idx`` (lock them).
    """
    import openmesh as om
    from scipy.spatial import cKDTree
    V0 = np.asarray(V0, np.float64); F0 = np.asarray(F0, np.int64)
    if target_verts >= len(V0):
        to0 = np.arange(len(V0), dtype=np.int64)
        return V0.copy(), F0.copy(), to0
    mesh = om.TriMesh(points=V0, face_vertex_indices=F0.astype(np.int32))
    for i in np.asarray(protected_l0_idx, np.int64):
        mesh.set_locked(mesh.vertex_handle(int(i)), True)

    def _run(rd, ar):
        """One decimation pass on the current (possibly already-decimated) ``mesh``
        with optional anti-sliver guards. Returns the live vertex count after collapse."""
        mesh.request_face_normals(); mesh.request_vertex_normals(); mesh.update_normals()
        dec = om.TriMeshDecimater(mesh)
        hq = om.TriMeshModQuadricHandle(); dec.add(hq); dec.module(hq).set_binary(False)
        hn = om.TriMeshModNormalFlippingHandle(); dec.add(hn); dec.module(hn).set_binary(True)
        if rd is not None:
            hr = om.TriMeshModRoundnessHandle(); dec.add(hr); dec.module(hr).set_binary(True)
            dec.module(hr).set_min_roundness(float(rd), True)
        if ar is not None:
            ha = om.TriMeshModAspectRatioHandle(); dec.add(ha); dec.module(ha).set_binary(True)
            dec.module(ha).set_aspect_ratio(float(ar))
        dec.initialize(); dec.decimate_to(int(target_verts)); mesh.garbage_collection()
        return mesh.n_vertices()

    live = _run(min_roundness, aspect_ratio)
    # RELAXATION: a tight anti-sliver guard stalls aggressive decimation (can't reach the
    # coarse target without making a sliver). Progressively relax the guard and continue
    # collapsing the partially-decimated mesh until the target is (approximately) met —
    # giving max sliver-reduction subject to actually reaching ``target_verts``.
    if (min_roundness is not None or aspect_ratio is not None):
        rd, ar = min_roundness, aspect_ratio
        for _ in range(10):
            if live <= int(target_verts) * 1.1:
                break
            rd = (rd * 0.5 if (rd is not None and rd > 0.02) else None)
            ar = (ar * 2.0 if (ar is not None and ar < 50) else None)
            if rd is None and ar is None:
                live = _run(None, None); break
            live = _run(rd, ar)
    Vo = np.asarray(mesh.points(), np.float64)
    Fo = np.asarray(mesh.face_vertex_indices(), np.int64)
    dist, to0 = cKDTree(V0).query(Vo, k=1)
    maxd = float(dist.max())
    if maxd > 1e-6:  # survivors must be EXACT L0 vertices
        raise RuntimeError(f"subset decimation moved a vertex (max dist {maxd:.2e}); "
                           "expected exact subset of L0")
    to0 = to0.astype(np.int64)
    if edge_flip:
        Fo = delaunay_edge_flip(Vo, Fo, passes=flip_passes, verbose=False)
    if verbose:
        ang = _tri_min_angle(Vo[Fo[:, 0]], Vo[Fo[:, 1]], Vo[Fo[:, 2]])
        print(f"[subset-qem] {len(V0):,} -> {len(Vo):,} (target {target_verts:,})  "
              f"min_ang={ang.min():.3f} <10deg={(ang < 10).mean() * 100:.2f}%  subset_exact")
    return Vo, Fo, to0


def build_subset_levels(V0: np.ndarray, F0: np.ndarray, *,
                        targets: Tuple[int, ...] = DEFAULT_TARGETS,
                        source_l0_indices: Optional[np.ndarray] = None,
                        n_components: Optional[int] = 1,
                        edge_flip: bool = True, verbose: bool = True) -> List[Dict]:
    """Build levels 0..N as exact vertex-SUBSETS of L0 via QEM half-edge collapse
    (locked sources) + Delaunay edge-flip cleanup. Each level dict carries ``V``,
    ``F``, ``to_level0`` (L0 indices of survivors) and ``source_local`` (local
    indices of the pinned sources). Geodesic transfer is exact: ``D_level =
    D0[:, to_level0]``."""
    V0 = np.asarray(V0, np.float64); F0 = np.asarray(F0, np.int64)
    src = (np.asarray(source_l0_indices, np.int64) if source_l0_indices is not None
           else np.empty(0, np.int64))
    n0 = len(V0)
    levels: List[Dict] = [{
        "level": 0, "V": V0, "F": F0,
        "to_level0": np.arange(n0, dtype=np.int64), "source_local": src.copy(),
    }]
    for li, t in enumerate(targets, start=1):
        if t >= n0:
            Vk, Fk, to0 = V0.copy(), F0.copy(), np.arange(n0, dtype=np.int64)
        else:
            Vk, Fk, to0 = decimate_subset_qem(V0, F0, t, src, edge_flip=edge_flip,
                                              verbose=verbose)
        # locked sources always survive; map them to local indices in this level
        inv = -np.ones(n0, dtype=np.int64); inv[to0] = np.arange(len(to0))
        sl = inv[src] if len(src) else np.empty(0, np.int64)
        if len(src) and (sl < 0).any():
            raise RuntimeError(f"level {li}: {(sl < 0).sum()} locked sources did not "
                               "survive decimation")
        levels.append({"level": li, "V": Vk, "F": Fk, "to_level0": to0, "source_local": sl})
    return levels


# ---------------------------------------------------------------------------
#  Protected isotropic remesh (SMOOTH levels; sources byte-exact)
#  -> CGAL isotropic_remeshing with the longest incident edge of each protected
#     vertex constrained (CGAL pins those vertices). Tangential relaxation makes
#     triangles uniform + smooth while keeping every vertex ON the L0 surface
#     (remesh verts land within ~0.3x an L0 edge of an original vertex -> the
#     barycentric geodesic transfer is near-exact). Sources are chosen on the
#     UNPROTECTED lowest level then embedded into L0 + protected in other levels.
# ---------------------------------------------------------------------------

def protected_isotropic_remesh(V: np.ndarray, F: np.ndarray, protected_idx,
                               target_edge: float, iters: int = 3,
                               verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Isotropic remesh to ``target_edge`` with the longest incident edge of each
    ``protected_idx`` vertex constrained (CGAL pins those vertices byte-exact).
    ``protected_idx=[]`` -> plain (unprotected) isotropic remesh."""
    from CGAL import CGAL_Polygon_mesh_processing as PMP
    from GenerateData.tools.protected_remesh_embedded import (
        build_polyhedron, polyhedron_to_arrays)
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
    prot = np.asarray(protected_idx, np.int64)
    P = build_polyhedron(V, F)
    prot_he = []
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
        keys = set(frozenset((tuple(V[u].tolist()), tuple(V[w].tolist())))
                   for u, (_, w) in longest.items())
        pset = set(map(tuple, V[is_p].tolist()))
        for he in P.halfedges():
            p = he.vertex().point(); q = he.opposite().vertex().point()
            pt = (p.x(), p.y(), p.z()); qt = (q.x(), q.y(), q.z())
            if pt not in pset and qt not in pset:
                continue
            if frozenset((pt, qt)) in keys:
                prot_he.append(he)
    t = time.time()
    PMP.isotropic_remeshing(list(P.facets()), float(target_edge), P, int(iters),
                            prot_he, True)
    Vo, Fo = polyhedron_to_arrays(P)
    Vo, Fo = sanitize_mesh(Vo, Fo)
    if verbose:
        print(f"[remesh] target_edge={target_edge:.4f} iters={iters} "
              f"prot={len(prot)} -> V={len(Vo):,} F={len(Fo):,}  ({time.time()-t:.1f}s)")
    return Vo, np.asarray(Fo, np.int64)


def embed_points_in_mesh(V: np.ndarray, F: np.ndarray, points: np.ndarray,
                         verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Insert ``points`` (assumed on/near the surface) as EXACT new vertices by
    splitting the containing triangle into 3. Returns ``(V', F', point_idx)``.
    FPS sources are far apart vs the L0 edge, so no two land in the same triangle
    (asserted)."""
    import trimesh
    V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
    pts = np.asarray(points, np.float64)
    m = trimesh.Trimesh(V, F, process=False)
    _, _, tid = trimesh.proximity.closest_point(m, pts)    # containing face id
    tid = np.asarray(tid, np.int64)
    if len(np.unique(tid)) != len(tid):
        raise RuntimeError("two embed points share a triangle; sequential split "
                           "not implemented (FPS sources should be well-separated)")
    base = len(V)
    new_idx = np.arange(base, base + len(pts), dtype=np.int64)
    Vout = np.vstack([V, pts])     # insert the EXACT source positions (already on surface)
    keep = np.ones(len(F), bool); keep[tid] = False
    nf = []
    for i in range(len(pts)):
        a, b, c = F[tid[i]]; p = int(new_idx[i])
        nf += [[a, b, p], [b, c, p], [c, a, p]]
    Fout = np.vstack([F[keep], np.asarray(nf, np.int64)])
    if verbose:
        print(f"[embed] inserted {len(pts)} source vertices -> V={len(Vout):,}")
    return Vout, Fout, new_idx


def build_remesh_levels(V0: np.ndarray, F0: np.ndarray, *,
                        targets: Tuple[int, ...] = DEFAULT_TARGETS,
                        num_sources: int = 64, source_seed: int = 0,
                        iters: int = 3, n_components: Optional[int] = 1,
                        verbose: bool = True):
    """SMOOTH multi-level build (protected isotropic remesh).

    1. Remesh L0 -> lowest target UNPROTECTED (cleanest coarse mesh).
    2. FPS ``num_sources`` sources on that lowest level's vertices.
    3. Embed the sources into L0 -> ``L0e`` (exact source vertices for VTP).
    4. Other levels = protected isotropic remesh of L0e (sources constrained -> exact).

    Levels are NOT subsets of L0 (vertices are resampled but stay ~0.3x an L0 edge
    from an original -> geodesic via barycentric, near-exact). Returns
    ``(levels, V0e, F0e, src_pos, src_l0e)``; each level dict has ``V,F,source_local``.
    """
    from GenerateData.tosca_mesh.mesh_geodesic_lib import farthest_point_sample
    from scipy.spatial import cKDTree
    V0 = np.asarray(V0, np.float64); F0 = np.asarray(F0, np.int64)
    low_t = targets[-1]
    # 1. lowest level, unprotected
    te_low = target_edge_for_vertex_count(V0, F0, low_t)
    V_low, F_low = protected_isotropic_remesh(V0, F0, [], te_low, iters=iters, verbose=verbose)
    if n_components:
        V_low, F_low, _ = keep_top_k_components(V_low, F_low, n_components)
    # 2. sources on the lowest level
    src_low = farthest_point_sample(V_low, num_sources, seed=source_seed)
    src_pos = V_low[src_low]
    # 3. embed sources into L0
    V0e, F0e, src_l0e = embed_points_in_mesh(V0, F0, src_pos, verbose=verbose)
    # 4. levels
    levels = [{"level": 0, "V": V0e, "F": F0e, "source_local": src_l0e}]
    for li, t in enumerate(targets, start=1):
        if t == low_t:
            Vk, Fk, sl = V_low, F_low, np.asarray(src_low, np.int64)
        else:
            te = target_edge_for_vertex_count(V0e, F0e, t)
            Vk, Fk = protected_isotropic_remesh(V0e, F0e, src_l0e, te, iters=iters,
                                                verbose=verbose)
            if n_components:
                Vk, Fk, _ = keep_top_k_components(Vk, Fk, n_components)
            d, sl = cKDTree(Vk).query(src_pos, k=1)
            if float(d.max()) > 1e-5:
                raise RuntimeError(f"level {li}: protected source drifted "
                                   f"(max {float(d.max()):.2e}) — constraint failed")
            sl = np.asarray(sl, np.int64)
        levels.append({"level": li, "V": Vk, "F": Fk, "source_local": sl})
    return levels, V0e, F0e, src_pos, src_l0e


# --------------------------------------------------------------------------- #
#  BUTTERFLY level builder (ACTIVE) — source-only pinning, two families
# --------------------------------------------------------------------------- #
def _butterfly_family_pinned(V0, F0, steps: int, omega: float,
                             pin_idx, pin_pos) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Butterfly-subdivide ``steps`` times, resetting ``pin_idx`` rows to
    ``pin_pos`` after every step (SOURCE-ONLY pinning).  Butterfly keeps input
    vertices as the LEADING rows, so a base index stays valid in every level →
    the pinned sources are held byte-exact while all other vertices smooth.
    Returns ``[(V,F), ...]`` coarse→fine (index 0 = base)."""
    fam = [(np.asarray(V0, np.float64), np.asarray(F0, np.int64))]
    pin_idx = np.asarray(pin_idx, np.int64)
    pin_pos = np.asarray(pin_pos, np.float64)
    for _ in range(int(steps)):
        v, f = butterfly_subdivide(fam[-1][0], fam[-1][1], 1, omega=omega)
        v = np.asarray(v, np.float64)
        if len(pin_idx):
            v[pin_idx] = pin_pos
        fam.append((v, np.asarray(f, np.int64)))
    return fam


def butterfly_to_target(V, F, *, target: int = 2_000_000, lo: int = 1_500_000,
                        hi: int = 3_500_000, omega: float = 0.4, max_steps: int = 7,
                        verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Butterfly-subdivide a (clean, single-component, manifold) low-res mesh until its
    vertex count is CLOSEST to ``target`` within ``[lo, hi]`` — the L0 for an
    augmentation / low_only shape (cascade_ladder_rf_v2). No source pinning (sources are
    FPS'd on the coarsest level after decimation). Returns ``(V', F', stats)``."""
    fam = [(np.asarray(V, np.float64), np.asarray(F, np.int64))]
    counts = [len(V)]
    while counts[-1] < hi and (len(fam) - 1) < max_steps:
        v, f = butterfly_subdivide(fam[-1][0], fam[-1][1], 1, omega=omega)
        fam.append((np.asarray(v, np.float64), np.asarray(f, np.int64)))
        counts.append(len(v))
    inband = [i for i, c in enumerate(counts) if lo <= c <= hi]
    pool = inband if inband else list(range(len(counts)))
    best = min(pool, key=lambda i: abs(counts[i] - target))
    Vb, Fb = fam[best]
    stats = {"steps": int(best), "counts": [int(c) for c in counts],
             "chosen_verts": int(counts[best]), "in_band": bool(inband and best in inband),
             "omega": float(omega)}
    if verbose:
        print(f"[butterfly_to_target] base={counts[0]:,} counts={counts} -> step {best} "
              f"V={counts[best]:,} (target {target:,}, band=[{lo:,},{hi:,}])", flush=True)
    return Vb, Fb, stats


def select_butterfly_sources(Vh, Fh, Vl, Fl, num_sources: int, *, seed: int = 0,
                             bary_lo: float = 0.2, pool_factor: int = 12,
                             verbose: bool = True):
    """Pick ``num_sources`` source vertices on the HIGH mesh that ALSO embed
    cleanly into the LOW mesh.

    1. FPS a pool (``pool_factor*num_sources``) of HIGH vertices.
    2. Project each onto the LOW mesh (CGAL barycentric); keep candidates whose
       low-projection barycentric coords are all ≥ ``bary_lo`` — i.e. EXCLUDE any
       point whose projection has a coord < ``bary_lo`` or > ``1-bary_lo`` (too
       close to a low vertex/edge). With ``bary_lo=0.2`` this is the user spec
       "drop projections with a barycentric coord <0.2 or >0.8" → all coords in
       [0.2,0.6] ⊂ [0.2,0.8], well inside a low triangle so a 3-split embed makes
       NO slivers — and that land in DISTINCT low faces (so all sources embed at
       once without collision).
    3. FPS-subselect ``num_sources`` of the survivors for spatial spread.

    Returns ``(src_high_idx, src_pos_high, src_proj_low)``:
      * ``src_high_idx`` (S,) vertex indices into Vh (pinned in the high family),
      * ``src_pos_high`` = Vh[src_high_idx] (canonical source positions, on the
        high surface = the geodesic L0),
      * ``src_proj_low`` (S,3) the on-low-surface projection to embed into low.
    """
    from GenerateData.tosca_mesh.mesh_geodesic_lib import farthest_point_sample
    from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
        find_closest_mesh_faces_barycentric_cgal,
    )
    Vh = np.asarray(Vh, np.float64); Vl = np.asarray(Vl, np.float64)
    Fl = np.asarray(Fl, np.int64)
    # ADAPTIVE: prefer the strict bary_lo (interior, sliver-safe) with a modest pool;
    # if a shape can't supply ``num_sources`` with DISTINCT low faces, escalate the
    # pool and progressively relax bary_lo. Robust across small-high-mesh shapes
    # (centaur/horse/wolf) where the strict [0.2,0.8] interior is sparse.
    for bl, pf in ((bary_lo, pool_factor), (bary_lo, 30), (bary_lo, 50),
                   (0.15, 50), (0.10, 60)):
        pool_n = min(len(Vh), int(pf * num_sources))
        pool = np.asarray(farthest_point_sample(Vh, pool_n, seed=seed), np.int64)
        fv, bary, fids = find_closest_mesh_faces_barycentric_cgal(
            Vh[pool], Vl, Fl, return_face_ids=True)
        bary = np.asarray(bary, np.float64)
        proj = (bary[:, :, None] * Vl[np.asarray(fv, np.int64)]).sum(axis=1)
        ok = bary.min(axis=1) >= bl
        cand = pool[ok]; cand_pos = Vh[cand]; cand_proj = proj[ok]
        cand_fid = np.asarray(fids, np.int64)[ok]
        # FPS over survivors, greedily keeping DISTINCT low faces
        order = np.asarray(farthest_point_sample(cand_pos, len(cand_pos), seed=seed), np.int64) \
            if len(cand_pos) else np.empty(0, np.int64)
        sel, used = [], set()
        for j in order:
            fid = int(cand_fid[j])
            if fid in used:
                continue
            used.add(fid); sel.append(int(j))
            if len(sel) == num_sources:
                break
        if len(sel) == num_sources:
            if verbose:
                print(f"[src] bary_lo={bl} pool={len(pool)} interior={int(ok.sum())} "
                      f"-> {num_sources} sources (distinct low faces)")
            sel = np.asarray(sel, np.int64)
            return cand[sel], cand_pos[sel], cand_proj[sel]
    raise RuntimeError(f"could not find {num_sources} low-embeddable sources for this "
                       f"shape even after relaxing bary_lo->0.10 and pool->60x; "
                       f"low base too coarse (got {len(sel)})")


def _make_low_base(Vh, Fh, Vl, Fl, *, target_verts: int = 3400,
                   wrap_alpha_div: float = 120.0, verbose: bool = True):
    """Construct the LOW base mesh for the butterfly low family:

    * **high+low** (``Vh`` given): DECIMATE the HIGH mesh to ~``target_verts``
      (quadric). Clean + faithful to high (~0.06-0.09% bbox) -> kills the raw
      low-res ⊄ high mismatch (e.g. victoria0's 7.3% garbage low scan).
    * **low-only, NOT clean** (largest comp < ``FRAG_THRESHOLD``, OR >1 face-component,
      OR any non-manifold edge): FINE alpha-wrap (``wrap_alpha_div``) to merge the
      pieces into ONE watertight manifold, then **topology-preserving** decimate
      (``decimate_pro_manifold``) to ~``target_verts`` so the base stays manifold
      through butterfly subdivision (quadric decimation could re-inject a
      non-manifold edge — e.g. gorilla20).
    * **low-only, clean**: the raw low mesh as-is.

    The wrap trigger fires on non-manifold edges / extra face-components even when
    the largest component is >= ``FRAG_THRESHOLD`` (e.g. david7 frac=0.9997 + 1 nm
    edge, seahorse4 frac=0.974 + 1 nm edge): butterfly multiplies a single base
    non-manifold edge into thousands at the finest level (VTP reference), so the
    base must be repaired here.

    Returns ``(Vlb, Flb)`` — a clean ~``target_verts``-vertex single-component base.
    """
    if Vh is not None:
        Vh = np.asarray(Vh, np.float64); Fh = np.asarray(Fh, np.int64)
        Vd, Fd = decimate_quadric(Vh, Fh, target_verts, verbose=False)
        Vd, Fd, _ = keep_top_k_components(Vd, Fd, 1)
        if verbose:
            print(f"[low-base] decimate-from-high {len(Vh):,} -> {len(Vd):,} (1 comp)")
        return Vd, Fd
    Vl = np.asarray(Vl, np.float64); Fl = np.asarray(Fl, np.int64)
    frac = largest_component_fraction(Vl, Fl)
    n_nm = count_nonmanifold_edges(Vl, Fl)
    n_fc = count_face_components(Vl, Fl)
    if frac < FRAG_THRESHOLD or n_nm > 0 or n_fc > 1:
        Vw, Fw = alpha_wrap_mesh(Vl, Fl, alpha_div=wrap_alpha_div, verbose=False)
        Vd, Fd = decimate_pro_manifold(Vw, Fw, target_verts, verbose=False)
        Vd, Fd, _ = keep_top_k_components(Vd, Fd, 1)
        if verbose:
            print(f"[low-base] not-clean low {len(Vl):,} (frac={frac:.4f} comps={n_fc} "
                  f"nm={n_nm}) -> wrap(a/{wrap_alpha_div:g}) {len(Vw):,} -> "
                  f"decimate_pro {len(Vd):,} (1 comp, nm={count_nonmanifold_edges(Vd, Fd)})")
        return Vd, Fd
    if verbose:
        print(f"[low-base] clean low-only raw base {len(Vl):,}")
    return Vl, Fl


def build_butterfly_levels(Vh, Fh, Vl, Fl, *, num_sources: int = 64,
                           omega: float = 0.4, low_omega: float = 0.5,
                           high_steps: int = 2, low_steps: int = 3,
                           low_only_omega: float = 0.6, low_only_steps: int = 5,
                           low_base_target: int = 3400, wrap_alpha_div: float = 120.0,
                           seed: int = 0,
                           high_skip: Tuple[int, ...] = (), low_skip: Tuple[int, ...] = (),
                           verbose: bool = True):
    """ACTIVE multi-level builder: butterfly subdivision (ω) with SOURCE-ONLY
    pinning.  Two families share the same sources:

      * HIGH family (from the high-res base): sources = FPS on high, pinned →
        the FINE levels; the finest is L0 (geodesic VTP reference).
      * LOW family (from the low-res base): the SAME sources embedded into low
        (sliver-safe via :func:`select_butterfly_sources`), pinned → the COARSE
        levels.

    Low-res-only shapes (``Vh is None``): low family only, sources FPS on low,
    a higher ``low_only_omega`` for extra smoothing.

    Geodesic transfer is barycentric for non-source verts (ω>0 moves them) and
    EXACT at the pinned sources — handled by the shared ``compute_and_save``.

    Returns ``(levels, V0, F0, src_pos, src_l0)`` like :func:`build_remesh_levels`:
    ``levels`` = ``[{level, V, F, source_local, family}, ...]`` sorted FINEST
    (level 0) → coarsest; L0 = ``levels[0]``; ``src_l0`` = source indices in L0.
    """
    from GenerateData.tosca_mesh.mesh_geodesic_lib import farthest_point_sample

    high_skip = set(int(i) for i in high_skip); low_skip = set(int(i) for i in low_skip)
    if Vh is None:                                  # low-res-only shape
        # Build a CLEAN ~low_base_target low base: raw if clean, else fine-wrap +
        # decimate (fragmented). Then FPS sources on it and butterfly-subdivide the
        # LOW base FULLY (``low_only_steps``) so it supplies the whole hierarchy
        # incl. the fine finest level (L0, the geodesic VTP reference).
        Vl, Fl = _make_low_base(None, None, Vl, Fl, target_verts=low_base_target,
                                wrap_alpha_div=wrap_alpha_div, verbose=verbose)
        src_lo = np.asarray(farthest_point_sample(Vl, num_sources, seed=seed), np.int64)
        src_pos = np.asarray(Vl, np.float64)[src_lo]
        fam = _butterfly_family_pinned(Vl, Fl, low_only_steps, low_only_omega, src_lo, src_pos)
        members = [(v, f, src_lo, "low") for i, (v, f) in enumerate(fam) if i not in low_skip]
        if verbose:
            print(f"[butterfly] low-only: {num_sources} sources, omega={low_only_omega}, "
                  f"steps={low_only_steps} skip={sorted(low_skip)} "
                  f"(finest V={len(members[-1][0]) if members else 0:,})")
    else:
        # LOW base = DECIMATE the HIGH mesh (clean + faithful to high; avoids the
        # raw low-res ⊄ high mismatch). Sources are still FPS on the full high mesh.
        Vl, Fl = _make_low_base(Vh, Fh, Vl, Fl, target_verts=low_base_target, verbose=verbose)
        src_hi, src_pos, src_proj = select_butterfly_sources(
            Vh, Fh, Vl, Fl, num_sources, seed=seed, verbose=verbose)
        hi_fam = _butterfly_family_pinned(Vh, Fh, high_steps, omega, src_hi, src_pos)
        # high_skip drops intermediate high levels (e.g. {2}=446k) while still
        # subdividing through them to reach the finest (L0 geodesic reference).
        members = [(v, f, src_hi, "high") for i, (v, f) in enumerate(hi_fam) if i not in high_skip]
        # Embed the HIGH source position AS-IS into the low base (the [0.2,0.8]
        # barycentric filter guarantees it lands in a low-triangle interior -> the
        # 3-split is sliver-safe). The source is then BYTE-IDENTICAL across both
        # families; the low source vertex sits ~0.1% bbox off the low surface
        # (the low⊄high gap), which is harmless (geodesic VTP runs on high).
        Vl_e, Fl_e, src_lo = embed_points_in_mesh(Vl, Fl, src_pos, verbose=verbose)
        # Low family uses its OWN omega (low_omega) — smoother than the high omega.
        lo_fam = _butterfly_family_pinned(Vl_e, Fl_e, low_steps, low_omega, src_lo, src_pos)
        members += [(v, f, src_lo, "low") for i, (v, f) in enumerate(lo_fam) if i not in low_skip]
        if verbose:
            print(f"[butterfly] high steps={high_steps} skip={sorted(high_skip)} omega={omega} + "
                  f"low steps={low_steps} skip={sorted(low_skip)} low_omega={low_omega}, "
                  f"{len(src_hi)} shared sources")

    members.sort(key=lambda m: -len(m[0]))          # finest first (level 0)
    levels = [{"level": i, "V": v, "F": f,
               "source_local": np.asarray(sl, np.int64), "family": fam_tag}
              for i, (v, f, sl, fam_tag) in enumerate(members)]
    V0, F0 = levels[0]["V"], levels[0]["F"]
    src_l0 = np.asarray(levels[0]["source_local"], np.int64)
    return levels, V0, F0, src_pos, src_l0


def _face_component_labels(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """FACE-adjacency connected-component label per face (matches trimesh.split).

    Face adjacency = faces sharing a manifold edge. Non-manifold "flap"
    triangles (vtkDecimatePro debris: face-isolated single triangles attached
    via a non-manifold edge, sharing vertices but no edge with the surface) get
    their own labels — a vertex-graph notion would miss them.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    nf = len(F)
    if nf == 0:
        return np.empty(0, dtype=np.int64)
    m = trimesh.Trimesh(V, F, process=False)
    adj = np.asarray(m.face_adjacency, dtype=np.int64)
    if len(adj) == 0:
        return np.arange(nf, dtype=np.int64)
    A = coo_matrix((np.ones(len(adj)), (adj[:, 0], adj[:, 1])), shape=(nf, nf)).tocsr()
    A = A + A.T
    _, flabels = connected_components(A, directed=False)
    return flabels


def count_face_components(V: np.ndarray, F: np.ndarray) -> int:
    """Number of face-adjacency connected components."""
    if len(F) == 0:
        return 0
    return int(len(np.unique(_face_component_labels(V, F))))


def count_nonmanifold_edges(V: np.ndarray, F: np.ndarray) -> int:
    """Number of non-manifold edges (shared by >2 faces). Matches the definition
    used by the mesh validator (``_validate_mesh_only.py``)."""
    F = np.asarray(F, np.int64)
    if len(F) == 0:
        return 0
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    return int((c > 2).sum())


# A source is "fragmented" (-> alpha-wrap repair) when its largest connected
# component is below this fraction of vertices; otherwise extra components are
# tiny debris specks that are simply dropped (keep_top_k of the significant ones).
FRAG_THRESHOLD = 0.97
SIGNIFICANT_FRAC = 1.0 - FRAG_THRESHOLD  # a component is "significant" if >= 3% of verts


def _component_vertex_sizes(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Vertex count of each face-component (descending)."""
    flabels = _face_component_labels(V, F)
    if len(flabels) == 0:
        return np.array([len(V)])
    sizes = []
    for lbl in np.unique(flabels):
        sizes.append(int(len(np.unique(F[flabels == lbl]))))
    return np.array(sorted(sizes, reverse=True))


def largest_component_fraction(V: np.ndarray, F: np.ndarray) -> float:
    """Fraction of vertices in the largest face-component (1.0 if single/empty)."""
    if len(F) == 0:
        return 1.0
    sizes = _component_vertex_sizes(V, F)
    return float(sizes[0] / max(1, len(V)))


def count_significant_components(V: np.ndarray, F: np.ndarray,
                                 min_frac: float = SIGNIFICANT_FRAC) -> int:
    """Number of components with >= ``min_frac`` of the vertices (ignores tiny
    debris specks). Used as the keep_top_k target so specks are dropped while
    genuine geometry is preserved."""
    if len(F) == 0:
        return 1
    sizes = _component_vertex_sizes(V, F)
    thresh = max(1, int(min_frac * len(V)))
    return int(max(1, (sizes >= thresh).sum()))


def keep_top_k_components(V: np.ndarray, F: np.ndarray, k: int
                          ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the ``k`` LARGEST face-adjacency components; drop the rest.

    ``k`` = the source mesh's component count. This removes only the spurious
    flap/debris components that decimation ADDS (the smallest ones beyond ``k``)
    while preserving every genuine source component — so the component count is
    held equal to the original (gorilla/lioness keep all their fragments; clean
    meshes with k=1 just shed decimation flaps).

    Returns ``(V', F', kept_vert_idx)`` (indices into input ``V``; only vertices
    used by kept faces survive). Vertex positions/order are preserved, so applied
    along the chain it keeps nesting exact.
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    n = len(V)
    if len(F) == 0:
        return V, F, np.arange(n, dtype=np.int64)
    flabels = _face_component_labels(V, F)
    counts = np.bincount(flabels)
    k = max(1, int(k))
    if len(counts) <= k:  # already <= k components — nothing spurious to drop
        return V, F, np.arange(n, dtype=np.int64)
    top = set(np.argsort(counts)[::-1][:k].tolist())
    keep_faces = np.array([lbl in top for lbl in flabels], dtype=bool)
    Fk = F[keep_faces]
    used = np.unique(Fk)
    new = -np.ones(n, dtype=np.int64)
    new[used] = np.arange(len(used))
    return V[used], new[Fk], used


def keep_largest_component(V: np.ndarray, F: np.ndarray
                           ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Back-compat: keep only the largest face-component (== keep_top_k_components k=1)."""
    return keep_top_k_components(V, F, 1)


def build_level_hierarchy(V0: np.ndarray, F0: np.ndarray, *,
                          targets: Tuple[int, ...] = DEFAULT_TARGETS,
                          tol: float = 0.02, n_components: Optional[int] = 1,
                          verbose: bool = True) -> List[Dict]:
    """Build levels 0..len(targets); each level's verts ⊆ the level above.

    When ``n_components`` is set (the source mesh's component count), each
    decimated level keeps its ``n_components`` largest face-components — removing
    only the spurious flap/debris components that decimation adds, while
    preserving every genuine source component (so the component count is held
    equal to the original). Applied IN THE CHAIN (the cleaned level feeds the
    next decimation), so nesting stays exact. ``None`` disables cleanup.
    """
    levels: List[Dict] = [{
        "level": 0, "V": np.asarray(V0, np.float64), "F": np.asarray(F0, np.int64),
        "to_level0": np.arange(len(V0), dtype=np.int64),
    }]
    Vp, Fp = levels[0]["V"], levels[0]["F"]
    to0_parent = levels[0]["to_level0"]
    for li, t in enumerate(targets, start=1):
        if t >= len(Vp):
            if verbose:
                print(f"[level {li}] target {t:,} >= parent {len(Vp):,}; copying parent")
            Vs, Fs, to_parent = Vp.copy(), Fp.copy(), np.arange(len(Vp), dtype=np.int64)
        else:
            Vs, Fs, to_parent = decimate_subset(Vp, Fp, t, tol=tol, verbose=verbose)
        if n_components is not None:
            Vs, Fs, kept = keep_top_k_components(Vs, Fs, n_components)
            if len(kept) != len(to_parent) and verbose:
                print(f"[level {li}] dropped {len(to_parent) - len(kept)} flap-component "
                      f"verts (keep top-{n_components}) -> {len(Vs):,}")
            to_parent = to_parent[kept]
        to_level0 = to0_parent[to_parent]
        levels.append({"level": li, "V": Vs, "F": Fs, "to_level0": to_level0})
        Vp, Fp, to0_parent = Vs, Fs, to_level0
    return levels


# ---------------------------------------------------------------------------
#  Cotangent-Laplacian normals
# ---------------------------------------------------------------------------

def _area_weighted_vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Sum of incident face normals (each scaled by 2*area via the raw cross
    product) per vertex — robust on slivers (tiny-area faces contribute little).
    Not normalized."""
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # (m,3), |fn|=2*area
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N


def cotangent_vertex_normals(V: np.ndarray, F: np.ndarray,
                             eps: float = 1e-12) -> np.ndarray:
    """Per-vertex GEOMETRIC surface normals (angle-weighted face-normal average),
    unit length, outward for consistently-wound meshes.

    NOTE: despite the legacy name, this returns the robust *geometric* surface
    normal — NOT the cotangent-Laplacian / mean-curvature normal, which spikes at
    sliver / high-curvature / discontinuity vertices (``L·V`` blows up there) and
    produced visible spikes when written into the mesh PLY. The geometric normal
    agrees with the mean-curvature direction on smooth regions but is stable on
    slivery low-res meshes. Falls back to area-weighted then +Z for degenerate
    rows so nothing is NaN.
    """
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    N = np.array(m.vertex_normals, dtype=np.float64, copy=True)   # angle-weighted, robust (writable copy)
    if N.shape != V.shape or not np.isfinite(N).all():
        N = _area_weighted_vertex_normals(V, F)
    nrm = np.linalg.norm(N, axis=1)
    bad = ~np.isfinite(nrm) | (nrm <= eps)
    if bad.any():                                              # area-weighted fallback
        Na = _area_weighted_vertex_normals(V, F)
        na = np.linalg.norm(Na, axis=1)
        use = bad & (na > eps)
        N[use] = Na[use]
        nrm = np.linalg.norm(N, axis=1)
        bad = ~np.isfinite(nrm) | (nrm <= eps)
    N[~bad] = N[~bad] / nrm[~bad, None]
    N[bad] = np.array([0.0, 0.0, 1.0])                         # last-resort, avoid NaN
    return N.astype(np.float32)


# ---------------------------------------------------------------------------
#  Saving
# ---------------------------------------------------------------------------

def level_dirname(level: int, n_verts: int) -> str:
    return f"level_{level}_v{int(n_verts)}"


def save_level(out_dir: Path, level: int, V: np.ndarray, F: np.ndarray,
               normals: np.ndarray, source_local: np.ndarray,
               to_level0: Optional[np.ndarray] = None) -> Path:
    out_dir = Path(out_dir)
    ldir = out_dir / level_dirname(level, len(V))
    ldir.mkdir(parents=True, exist_ok=True)
    save_mesh(ldir / "mesh.ply", V, F, normals=normals)   # embed normals in the ply too
    np.savez_compressed(ldir / "normals.npz", normals=np.asarray(normals, np.float32))
    # local vertex indices of the pinned sources for THIS level (exact across levels)
    np.savez_compressed(ldir / "source_map.npz",
                        source_local=np.asarray(source_local, np.int64))
    # L0 index of each vertex -> exact geodesic transfer D_level = D0[:, to_level0]
    if to_level0 is not None:
        np.savez_compressed(ldir / "level_map.npz",
                            to_level0=np.asarray(to_level0, np.int64))
    return ldir


def _process_shape_butterfly(shape: str, data_root, out_dir: Path, manifest_path: Path, *,
                             num_sources: int = 64, omega: float = 0.4, low_omega: float = 0.5,
                             high_steps: int = 2, low_steps: int = 3,
                             low_only_omega: float = 0.6, low_only_steps: int = 5,
                             source_seed: int = 0,
                             high_skip: Tuple[int, ...] = (), low_skip: Tuple[int, ...] = (),
                             verbose: bool = True) -> Dict:
    """ACTIVE builder: butterfly subdivision (ω) + source-only pinning, two
    families (high→fine, low→coarse).  Geodesic = VTP on L0 (high finest) +
    barycentric transfer + exact pinned sources (shared ``compute_and_save``)."""
    t_start = time.time()
    meshes = list_shape_meshes(shape, data_root)
    if not meshes:
        raise RuntimeError(f"no meshes found for {shape} under {data_root}/processed")
    raw_low = [m for m in meshes if m["kind"] == "raw_low"]
    raw_high = [m for m in meshes if m["kind"] == "raw_high"]
    low = min(raw_low or meshes, key=lambda m: m["n_verts"])
    Vl, Fl = load_mesh(low["path"])
    if raw_high:
        high = min(raw_high, key=lambda m: m["n_verts"])
        Vh, Fh = load_mesh(high["path"])
    else:
        high, Vh, Fh = None, None, None

    levels, V0, F0, src_pos, src_l0 = build_butterfly_levels(
        Vh, Fh, Vl, Fl, num_sources=num_sources, omega=omega, low_omega=low_omega,
        high_steps=high_steps, low_steps=low_steps, low_only_omega=low_only_omega,
        low_only_steps=low_only_steps, seed=source_seed,
        high_skip=high_skip, low_skip=low_skip, verbose=verbose)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "sources.npz", source_positions=src_pos,
                        source_l0_indices=np.asarray(src_l0, np.int64))

    level_records = []
    for lv in levels:
        normals = cotangent_vertex_normals(lv["V"], lv["F"])
        ldir = save_level(out_dir, lv["level"], lv["V"], lv["F"], normals,
                          lv["source_local"], to_level0=None)  # not nested → barycentric
        be = boundary_edge_count(lv["F"])
        nc = count_face_components(lv["V"], lv["F"])
        mm = trimesh.Trimesh(lv["V"], lv["F"], process=False)
        ang = np.degrees(mm.face_angles).min(axis=1)
        level_records.append({
            "level": lv["level"], "dir": ldir.name, "family": lv["family"],
            "n_verts": int(len(lv["V"])), "n_faces": int(len(lv["F"])),
            "boundary_edges": be, "n_components": nc,
            "min_angle": float(ang.min()), "frac_below_10deg": float((ang < 10).mean()),
        })
        if verbose:
            print(f"[saved] {shape} L{lv['level']} {lv['family']}: {len(lv['V']):,} verts "
                  f"(min_ang {ang.min():.2f}deg, <10deg {(ang < 10).mean() * 100:.1f}%, "
                  f"{nc} comp) -> {ldir}")

    manifest = {
        "shape": shape, "created_s": round(time.time() - t_start, 1),
        "builder": "butterfly", "omega": float(omega), "low_omega": float(low_omega),
        "high_steps": int(high_steps), "low_steps": int(low_steps),
        "high_skip": sorted(int(i) for i in high_skip),
        "low_skip": sorted(int(i) for i in low_skip),
        "low_only": bool(high is None),
        "low_only_omega": (float(low_only_omega) if high is None else None),
        "low_only_steps": (int(low_only_steps) if high is None else None),
        "geodesic_transfer": "barycentric", "sources_on": "high_fps_pinned",
        "n_sources": int(len(src_l0)),
        "low_mesh": low["path"].name, "high_mesh": (high["path"].name if high else None),
        "surface": {"worst_min_angle_deg": min(r["min_angle"] for r in level_records),
                    "per_level_frac_below_10deg": [r["frac_below_10deg"] for r in level_records]},
        "components": {"per_level": [r["n_components"] for r in level_records]},
        "levels": level_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if verbose:
        print(f"[done] {shape}: butterfly {len(levels)} levels (L0={len(V0):,}) "
              f"in {manifest['created_s']}s -> {manifest_path}")
    return manifest


def process_shape(shape: str, data_root, out_root, *,
                  base_target: int = DEFAULT_BASE_TARGET, max_verts: int = DEFAULT_MAX_VERTS,
                  targets: Tuple[int, ...] = DEFAULT_TARGETS, scheme: str = "auto",
                  steps: Optional[int] = None, prefer: str = "auto",
                  remesh_iters: int = 3, tol: float = 0.02, keep_largest: bool = True,
                  num_sources: int = 64, source_seed: int = 0,
                  builder: str = "butterfly", omega: float = 0.4, low_omega: float = 0.5,
                  high_steps: int = 2, low_steps: int = 3, low_only_omega: float = 0.6,
                  low_only_steps: int = 5,
                  high_skip: Tuple[int, ...] = (), low_skip: Tuple[int, ...] = (),
                  overwrite: bool = False, verbose: bool = True) -> Dict:
    """Full mesh-creation pipeline for one shape; returns + writes a manifest.

    ``builder="butterfly"`` (ACTIVE, default): butterfly subdivision (ω) with
    source-only pinning, high family (fine) + low family (coarse). Geodesic via
    barycentric transfer from the high finest (L0) with exact pinned sources.

    ``builder="remesh"`` (legacy): CGAL-remeshed L0 + protected-isotropic-remesh
    levels (kept for comparison).
    """
    out_dir = Path(out_root) / shape
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists() and not overwrite:
        if verbose:
            print(f"[skip] {shape}: manifest exists ({manifest_path}); use --overwrite")
        return json.loads(manifest_path.read_text())

    if builder == "butterfly":
        return _process_shape_butterfly(
            shape, data_root, out_dir, manifest_path, num_sources=num_sources,
            omega=omega, low_omega=low_omega, high_steps=high_steps, low_steps=low_steps,
            low_only_omega=low_only_omega, low_only_steps=low_only_steps,
            source_seed=source_seed,
            high_skip=high_skip, low_skip=low_skip, verbose=verbose)

    t_start = time.time()
    Vb, Fb, base_info = select_or_build_base(
        shape, data_root, base_target=base_target, max_verts=max_verts,
        scheme=scheme, steps=steps, prefer=prefer, verbose=verbose)
    V0, F0, l0_info = remesh_to_level0(
        Vb, Fb, target_verts=base_target, max_verts=max_verts,
        iters=remesh_iters, verbose=verbose)
    # Component count of the source/base mesh — preserved through the pipeline
    # (fragmented shapes like lioness/gorilla keep ALL their genuine fragments;
    # only spurious decimation flaps are removed).
    # Preserve only the SIGNIFICANT components (>=3% of verts); tiny debris specks
    # are dropped (keep_top_k). Fragmented sources were alpha-wrapped to 1 above.
    n_comp_src = count_significant_components(Vb, Fb) if keep_largest else None
    base_info["n_components"] = (int(n_comp_src) if n_comp_src is not None
                                 else int(count_face_components(Vb, Fb)))
    base_info["n_components_total"] = int(count_face_components(Vb, Fb))
    if n_comp_src is not None:
        _n0 = len(V0)
        V0, F0, _ = keep_top_k_components(V0, F0, n_comp_src)
        if len(V0) != _n0:
            print(f"[level 0] dropped {_n0 - len(V0)} flap-component verts "
                  f"(keep top-{n_comp_src}) -> {len(V0):,}")
        l0_info["n_verts"] = int(len(V0))
        l0_info["n_faces"] = int(len(F0))
    l0_info["n_components"] = int(count_face_components(V0, F0))
    # Boundary (open-hole) topology — must match the source mesh (we never close
    # or open holes). boundary_vertex_deletion=False keeps boundary vertices at
    # every level, so all levels share the same boundary as the source.
    be_base = boundary_edge_count(Fb)
    be_l0 = boundary_edge_count(F0)
    base_info["boundary_edges"] = be_base
    l0_info["boundary_edges"] = be_l0

    # SMOOTH levels via protected isotropic remesh. Sources are chosen on the
    # UNPROTECTED lowest level (cleanest), embedded into L0 (-> L0e, exact source
    # vertices for VTP), and protected (constrained -> exact) in every other level.
    # Vertices are resampled (not an L0 subset) but stay ~0.3x an L0 edge from an
    # original -> geodesic via barycentric transfer is near-exact.
    levels, V0, F0, src_pos, src_l0 = build_remesh_levels(
        V0, F0, targets=targets, num_sources=num_sources, source_seed=source_seed,
        iters=3, n_components=(n_comp_src or 1), verbose=verbose)
    l0_info["n_verts"] = int(len(V0))          # L0e (with embedded sources)
    l0_info["n_faces"] = int(len(F0))
    l0_info["n_sources"] = int(len(src_l0))

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "sources.npz", source_positions=src_pos,
                        source_l0_indices=np.asarray(src_l0, np.int64))

    level_records = []
    for lv in levels:
        normals = cotangent_vertex_normals(lv["V"], lv["F"])
        ldir = save_level(out_dir, lv["level"], lv["V"], lv["F"], normals,
                          lv["source_local"], to_level0=lv.get("to_level0"))
        be = boundary_edge_count(lv["F"])
        nc = count_face_components(lv["V"], lv["F"])
        # surface quality (min triangle angle / sliver fraction)
        mm = trimesh.Trimesh(lv["V"], lv["F"], process=False)
        ang = np.degrees(mm.face_angles).min(axis=1)
        # sources exact?
        sl = np.asarray(lv["source_local"], np.int64)
        src_exact = bool(len(sl) == 0 or np.allclose(lv["V"][sl], src_pos, atol=1e-6))
        level_records.append({
            "level": lv["level"], "dir": ldir.name,
            "n_verts": int(len(lv["V"])), "n_faces": int(len(lv["F"])),
            "boundary_edges": be, "n_components": nc,
            "min_angle": float(ang.min()), "frac_below_10deg": float((ang < 10).mean()),
            "sources_exact": src_exact,
        })
        if verbose:
            print(f"[saved] {shape} L{lv['level']}: {len(lv['V']):,} verts "
                  f"(min_ang {ang.min():.2f}deg, <10deg {(ang<10).mean()*100:.1f}%, "
                  f"{nc} comp, src_exact={src_exact}) -> {ldir}")

    levels_nc = [r["n_components"] for r in level_records]
    sources_ok = all(r["sources_exact"] for r in level_records)
    worst_minang = min(r["min_angle"] for r in level_records)
    if verbose:
        print(f"[surface] min_angle(worst)={worst_minang:.3f}deg  sources_exact_all={sources_ok}")

    manifest = {
        "shape": shape, "created_s": round(time.time() - t_start, 1),
        "base": base_info, "level0": l0_info, "targets": list(targets),
        "decimation": "protected_remesh", "geodesic_transfer": "barycentric",
        "sources_on": "lowest_level", "n_sources": int(len(src_l0)),
        "sources_exact_all_levels": bool(sources_ok),
        "surface": {"worst_min_angle_deg": worst_minang,
                    "per_level_frac_below_10deg": [r["frac_below_10deg"] for r in level_records]},
        "components": {"source": base_info["n_components"], "per_level": levels_nc},
        "levels": level_records,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    if verbose:
        print(f"[done] {shape}: {len(levels)} levels in {manifest['created_s']}s "
              f"-> {manifest_path}")
    return manifest
