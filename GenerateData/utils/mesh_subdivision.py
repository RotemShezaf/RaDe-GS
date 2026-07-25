"""Mesh subdivision utilities with caching helpers.

Two subdivision schemes are implemented:

1. **√3 (Kobbelt 2000)** — :func:`sqrt3_subdivide`.
   Each step inserts one new vertex at the centroid of every triangle,
   splits each triangle into three, then flips every interior original
   edge so the new centroids on either side are connected. Original
   vertices are smoothed with the per-valence weight
   ``α(n) = (4 − 2 cos(2π/n)) / 9``. Boundary edges are not flipped
   (Kobbelt 2000, Sec. 5). Each step grows the face count by ×3.

2. **Modified butterfly approximating (MBASS)** — :func:`butterfly_subdivide`.
   From Jeong, Kim, Yoon, *Construction of a modified butterfly subdivision
   scheme with C² smoothness*, Appl. Math. Lett. 154 (2024) 109087.
   Each step inserts one new vertex per edge using the 8-point butterfly
   stencil with tension parameter ω, and adjusts each existing vertex
   using a 7-point stencil. ω = 0 reduces to the classical interpolatory
   butterfly scheme (Dyn–Levin–Gregory 1990). Each step grows the face
   count by ×4.

Common helpers:
    - ``compute_subdivision_steps``    — estimate √3 steps for a target.
    - ``downsample_mesh_to_target``    — quadric decimation to a target.
    - ``subdivide_mesh_to_target``     — convenience: subdivide then opt-decimate.
    - ``compute_mean_arc_length``      — mean edge length.
    - ``subdivided_mesh_filename`` / ``find_cached_subdivided_mesh`` /
      ``load_or_create_subdivided_mesh`` — cache helpers using the naming
      convention ``[original_name]_subdivide[_butterfly]_[steps]_res_[metric].ply``.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
#  Core subdivision
# ---------------------------------------------------------------------------

def _sqrt3_subdivide_step(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """One step of √3 (Kobbelt) subdivision.

    Args:
        vertices: (V, 3) vertex positions.
        faces:    (F, 3) triangle indices.

    Returns:
        new_vertices (V + F, 3), new_faces (3F, 3) for closed manifold meshes.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    n_verts = vertices.shape[0]
    n_faces = faces.shape[0]

    # Centroid of each face (one new vertex per face)
    centroids = vertices[faces].mean(axis=1)

    # edge -> list of (face_idx, u, v) where u->v is the directed edge in the face
    edge_to_faces: "defaultdict[Tuple[int, int], list]" = defaultdict(list)
    for fi in range(n_faces):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_to_faces[key].append((fi, u, v))

    new_faces: list = []
    for face_list in edge_to_faces.values():
        if len(face_list) == 2:
            (f1, u1, v1), (f2, _u2, _v2) = face_list
            # For a manifold mesh with consistent winding, the directed edge
            # appears as (u1, v1) in f1 and as (v1, u1) in f2 — i.e.
            # u1 == _v2 and v1 == _u2. Both endpoints (u1 and v1) of the
            # original edge are kept; the edge is FLIPPED so the new
            # diagonal connects the two centroids M1 and M2 instead.
            M1 = n_verts + f1
            M2 = n_verts + f2
            new_faces.append((u1, M2, M1))   # corner u1
            new_faces.append((v1, M1, M2))   # corner v1 (the OTHER endpoint)
        elif len(face_list) == 1:
            f, u, v = face_list[0]
            M = n_verts + f
            new_faces.append((u, v, M))
        else:
            # Non-manifold edge — fall back to the trivial 3-split.
            for f, u, v in face_list:
                M = n_verts + f
                new_faces.append((u, v, M))

    # Vertex-vertex adjacency for smoothing original vertices
    neighbors = [set() for _ in range(n_verts)]
    for a, b, c in faces.tolist():
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))

    smoothed = vertices.copy()
    for vi in range(n_verts):
        nb = list(neighbors[vi])
        n = len(nb)
        if n == 0:
            continue
        alpha = (4.0 - 2.0 * np.cos(2.0 * np.pi / n)) / 9.0
        smoothed[vi] = (1.0 - alpha) * vertices[vi] + alpha * vertices[nb].mean(axis=0)

    new_vertices = np.vstack([smoothed, centroids])
    new_faces_arr = np.asarray(new_faces, dtype=np.int32)
    return new_vertices, new_faces_arr


def sqrt3_subdivide(
    vertices: np.ndarray,
    faces: np.ndarray,
    steps: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply ``steps`` iterations of √3 subdivision."""
    if steps <= 0:
        return (
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int32),
        )
    v, f = vertices, faces
    for _ in range(int(steps)):
        v, f = _sqrt3_subdivide_step(v, f)
    return v, f


# ---------------------------------------------------------------------------
#  Modified butterfly approximating subdivision (MBASS, Jeong et al. 2024)
# ---------------------------------------------------------------------------

def _butterfly_subdivide_step(
    vertices: np.ndarray,
    faces: np.ndarray,
    omega: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """One step of the modified butterfly approximating scheme (MBASS).

    Implements the regular-grid edge rule (eq. 3) and vertex rule (eq. 2)
    from Jeong, Kim, Yoon, Appl. Math. Lett. 154 (2024) 109087:

        f_v = (1 - 3ω/8) · f_0 + (ω/16) · Σ_{i=1..6} f_i               (regular vertex)
        f_e = (1/2 - ω/8)(f_{u}+f_{v}) + (1/8)(f_{a}+f_{b})
              + (-1/16 + ω/16) · Σ_{i=1..4} f_{w_i}                    (regular edge)

    For ω = 0 these reduce exactly to the classical interpolatory butterfly
    scheme (Dyn–Levin–Gregory 1990): the vertex rule becomes the identity,
    and the edge rule uses the standard 8-point stencil
    ``{1/2, 1/2, 1/8, 1/8, -1/16, -1/16, -1/16, -1/16}``.

    Extraordinary handling (paper does not specify):
      * Irregular interior vertex of valence n ≠ 6 — same form, weight on
        self ``(1 - 3ω/8)``, weight on each neighbor ``(3ω/8)/n`` (so
        weights sum to 1 and ω = 0 still preserves the vertex exactly).
      * Boundary vertex — kept fixed (ω is set to 0 locally).
      * Boundary edge — 4-point cubic interpolatory along the boundary
        polygon: ``f_e = (9/16)(p_u + p_v) − (1/16)(p_{u-1} + p_{v+1})``.
        Falls back to the midpoint when the four-point stencil cannot be
        formed.
      * Interior edge with one or more missing wing vertices — falls back
        to the boundary 4-point stencil using the two opposing apices
        (``f_e = (9/16)(p_u+p_v) − (1/16)(p_a+p_b)``).
      * Non-manifold edge (>2 incident faces) — midpoint.

    Args:
        vertices: (V, 3) vertex positions.
        faces:    (F, 3) triangle indices (must be a manifold or
            near-manifold triangle mesh).
        omega:    tension parameter ω ≥ 0. ω = 0 → classical butterfly
            (interpolatory). The paper recommends ω = τ · 2^{-2k₀}
            with τ > 0 for a sample density of 2^{-k₀}.

    Returns:
        ``(new_vertices, new_faces)`` with shape ``(V + E, 3)`` and
        ``(4F, 3)`` for a closed manifold mesh.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int64)
    V = vertices.shape[0]
    F = faces.shape[0]

    # edge -> list of (face_idx, third_vertex_in_that_face)
    edge_faces: "defaultdict[Tuple[int, int], list]" = defaultdict(list)
    # directed boundary half-edges: u -> v (along boundary polygon)
    boundary_next: dict = {}
    boundary_prev: dict = {}

    for fi in range(F):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_faces[key].append((fi, w))

    # Identify boundary directed half-edges (edges with exactly one incident
    # face). The directed orientation is taken from that single face.
    for fi in range(F):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            if len(edge_faces[key]) == 1:
                boundary_next[u] = v
                boundary_prev[v] = u

    # Stable edge ordering -> new vertex index for each edge midpoint.
    edge_keys = list(edge_faces.keys())
    edge_index = {k: V + i for i, k in enumerate(edge_keys)}
    E = len(edge_keys)

    # Vertex-vertex adjacency (used by the vertex rule).
    neighbors = [set() for _ in range(V)]
    for a, b, c in faces.tolist():
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))

    is_boundary = np.zeros(V, dtype=bool)
    for u in boundary_next:
        is_boundary[u] = True
    for v in boundary_next.values():
        is_boundary[v] = True

    new_pos = np.zeros((V + E, 3), dtype=np.float64)

    # ---- Vertex rule (eq. 2) ----
    omega = float(omega)
    self_w = 1.0 - 3.0 * omega / 8.0
    nb_total_w = 3.0 * omega / 8.0  # sum of all neighbor weights
    for vi in range(V):
        if is_boundary[vi]:
            new_pos[vi] = vertices[vi]
            continue
        nb = list(neighbors[vi])
        n = len(nb)
        if n == 0:
            new_pos[vi] = vertices[vi]
            continue
        new_pos[vi] = self_w * vertices[vi] + (nb_total_w / n) * vertices[nb].sum(axis=0)

    # ---- Edge rule (eq. 3) ----
    edge_w_endpoints = 0.5 - omega / 8.0
    edge_w_apex = 1.0 / 8.0
    edge_w_wing = -1.0 / 16.0 + omega / 16.0

    def _wing(x: int, y: int, exclude_face: int):
        ek = (x, y) if x < y else (y, x)
        for fi, w in edge_faces[ek]:
            if fi != exclude_face:
                return w
        return None

    for key, lst in edge_faces.items():
        u, v = key
        ei = edge_index[key]
        if len(lst) == 2:
            (f1, a), (f2, b) = lst
            w1 = _wing(u, a, f1)
            w2 = _wing(v, a, f1)
            w3 = _wing(u, b, f2)
            w4 = _wing(v, b, f2)
            if None not in (w1, w2, w3, w4):
                new_pos[ei] = (
                    edge_w_endpoints * (vertices[u] + vertices[v])
                    + edge_w_apex * (vertices[a] + vertices[b])
                    + edge_w_wing * (
                        vertices[w1] + vertices[w2] + vertices[w3] + vertices[w4]
                    )
                )
            else:
                # Missing wings — use 4-point cubic interpolatory analog
                # using only the two apices.
                new_pos[ei] = (9.0 / 16.0) * (vertices[u] + vertices[v]) - (
                    1.0 / 16.0
                ) * (vertices[a] + vertices[b])
        elif len(lst) == 1:
            # Boundary edge: 4-point cubic interpolatory along boundary polygon.
            if boundary_next.get(u) == v:
                p_prev = boundary_prev.get(u)
                p_next = boundary_next.get(v)
            elif boundary_next.get(v) == u:
                p_prev = boundary_prev.get(v)
                p_next = boundary_next.get(u)
            else:
                p_prev = p_next = None
            if p_prev is not None and p_next is not None:
                new_pos[ei] = (9.0 / 16.0) * (vertices[u] + vertices[v]) - (
                    1.0 / 16.0
                ) * (vertices[p_prev] + vertices[p_next])
            else:
                new_pos[ei] = 0.5 * (vertices[u] + vertices[v])
        else:
            # Non-manifold edge — midpoint fallback.
            new_pos[ei] = 0.5 * (vertices[u] + vertices[v])

    # ---- Build new faces: each triangle (a,b,c) -> 4 sub-triangles ----
    new_faces = np.empty((4 * F, 3), dtype=np.int32)
    for fi in range(F):
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        e_ab = edge_index[(a, b) if a < b else (b, a)]
        e_bc = edge_index[(b, c) if b < c else (c, b)]
        e_ca = edge_index[(c, a) if c < a else (a, c)]
        new_faces[4 * fi]     = (a, e_ab, e_ca)
        new_faces[4 * fi + 1] = (b, e_bc, e_ab)
        new_faces[4 * fi + 2] = (c, e_ca, e_bc)
        new_faces[4 * fi + 3] = (e_ab, e_bc, e_ca)

    return new_pos, new_faces


def butterfly_subdivide(
    vertices: np.ndarray,
    faces: np.ndarray,
    steps: int,
    omega: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply ``steps`` iterations of MBASS (modified butterfly) subdivision."""
    if steps <= 0:
        return (
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int32),
        )
    v, f = vertices, faces
    for _ in range(int(steps)):
        v, f = _butterfly_subdivide_step(v, f, omega=omega)
    return v, f


# ---------------------------------------------------------------------------
#  FPS that preserves the original (pre-subdivision) vertices
# ---------------------------------------------------------------------------

def fps_preserving_originals(
    points: np.ndarray,
    n_originals: int,
    target: int,
    *,
    device: str = "cuda",
) -> np.ndarray:
    """Indices of ``target`` selected points that always include the originals.

    The first ``n_originals`` rows of ``points`` are assumed to be the
    original (pre-subdivision) control points — this is exactly the layout
    produced by :func:`butterfly_subdivide` with ``omega=0`` (interpolatory
    butterfly), where each subdivision step preserves all input vertices
    as the leading rows of the new vertex array.

    Selection rule (matches the user-requested behaviour for the synthetic
    COLMAP pipeline):

    * ``target >= len(points)`` → return all indices.
    * ``target >= n_originals``  → keep all ``n_originals`` originals as
      *protected*, then FPS-pick the remaining ``target - n_originals``
      from the densified tail. Delegates to
      :func:`utils.misc.fps_gs` with ``protected_indices``.
    * ``target <  n_originals``  → ignore the densified tail entirely and
      FPS-pick ``target`` indices from the first ``n_originals`` only.

    Args:
        points: (N, 3) point cloud.  First ``n_originals`` rows are the
            originals.
        n_originals: Number of leading rows that are protected/preserved.
        target: Desired output point count.
        device: Backend device for the underlying CUDA FPS (when used).

    Returns:
        ``(target,)`` int64 indices into ``points`` (sorted).
    """
    from utils.misc import fps_gs

    pts = np.asarray(points, dtype=np.float32)
    N = len(pts)
    n_originals = int(n_originals)
    target = int(target)

    if target <= 0:
        return np.empty(0, dtype=np.int64)
    if target >= N:
        return np.arange(N, dtype=np.int64)

    if target >= n_originals:
        protected = np.arange(n_originals, dtype=np.int64)
        return fps_gs(
            pts, n=target, attributes=["xyz"],
            protected_indices=protected, device=device,
        )

    # target < n_originals: only sample from the originals (densified tail
    # vertices were created by subdivision and are not "real" inputs).
    sub_idx = fps_gs(
        pts[:n_originals], n=target, attributes=["xyz"], device=device,
    )
    return np.sort(np.asarray(sub_idx, dtype=np.int64))


# ---------------------------------------------------------------------------
#  Step estimation & downsampling
# ---------------------------------------------------------------------------

def compute_subdivision_steps(
    current_count: int, target_count: int, scheme: str = "sqrt3"
) -> int:
    """Number of subdivision steps to reach or exceed ``target_count`` vertices.

    Per-step vertex growth factor:
      * ``"sqrt3"``     — each step approximately triples vertex count
        (V_new = V + F ≈ 3V for closed meshes).
      * ``"butterfly"`` — each step approximately quadruples vertex count
        (V_new = V + E ≈ 4V for closed meshes).

    Returns 0 when the mesh already meets the target.
    """
    if target_count <= 0 or current_count >= target_count:
        return 0
    if scheme == "sqrt3":
        factor = 3
    elif scheme == "butterfly":
        factor = 4
    else:
        raise ValueError(f"Unknown subdivision scheme: {scheme!r}")
    steps = 0
    v = max(1, int(current_count))
    while v < target_count:
        v *= factor
        steps += 1
    return steps


def downsample_mesh_to_target(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_vertex_count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Quadric-decimate the mesh to roughly ``target_vertex_count`` vertices.

    Uses Open3D's ``simplify_quadric_decimation``. Targets ``2 * V`` triangles
    (closed-manifold heuristic). Returns the input mesh unchanged when it
    already has fewer vertices than the target.
    """
    if target_vertex_count <= 0 or len(vertices) <= target_vertex_count:
        return (
            np.asarray(vertices, dtype=np.float64),
            np.asarray(faces, dtype=np.int32),
        )

    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(faces, dtype=np.int32)),
    )
    target_triangles = max(4, int(2 * target_vertex_count))
    mesh = mesh.simplify_quadric_decimation(target_number_of_triangles=target_triangles)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    out_v = np.asarray(mesh.vertices, dtype=np.float64)
    out_f = np.asarray(mesh.triangles, dtype=np.int32)
    return out_v, out_f


def subdivide_mesh_to_target(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_vertex_count: int,
    downsample: bool = True,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Subdivide (and optionally downsample) a mesh to ``target_vertex_count``.

    Returns ``(new_vertices, new_faces, steps_applied)``.
    """
    steps = compute_subdivision_steps(len(vertices), target_vertex_count)
    v, f = sqrt3_subdivide(vertices, faces, steps)
    if downsample and steps > 0 and len(v) > target_vertex_count:
        v, f = downsample_mesh_to_target(v, f, target_vertex_count)
    return v, f, steps


# ---------------------------------------------------------------------------
#  Mean arc length
# ---------------------------------------------------------------------------

def compute_mean_arc_length(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Mean unique-edge length of the mesh."""
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return 0.0
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    edges = np.unique(edges, axis=0)
    vec = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    return float(np.linalg.norm(vec, axis=1).mean())


# ---------------------------------------------------------------------------
#  Caching helpers
# ---------------------------------------------------------------------------

def subdivided_mesh_filename(
    original_name: str,
    steps: int,
    new_metric: float,
    scheme: str = "sqrt3",
) -> str:
    """``[original_name]_subdivide[_butterfly]_[steps]_res_[new_metric].ply``.

    The ``_butterfly`` infix is added only for the butterfly scheme so the
    historical √3 cache filenames remain backwards-compatible.
    """
    stem = Path(original_name).stem if original_name.endswith(".ply") else original_name
    tag = "_butterfly" if scheme == "butterfly" else ""
    return f"{stem}_subdivide{tag}_{steps}_res_{new_metric:.6f}.ply"


def find_cached_subdivided_mesh(
    cache_dir: Path,
    original_name: str,
    steps: int,
    scheme: str = "sqrt3",
) -> Optional[Path]:
    """Return a cached subdivided mesh if one exists for the given scheme."""
    cache_dir = Path(cache_dir)
    if not cache_dir.exists():
        return None
    stem = Path(original_name).stem if original_name.endswith(".ply") else original_name
    tag = "_butterfly" if scheme == "butterfly" else ""
    matches = sorted(cache_dir.glob(f"{stem}_subdivide{tag}_{steps}_res_*.ply"))
    return matches[0] if matches else None


def load_or_create_subdivided_mesh(
    source_mesh_path: Path,
    cache_dir: Path,
    target_vertex_count: int = 0,
    num_subdivide_steps: int = 0,
    verbose: bool = True,
    scheme: str = "sqrt3",
    butterfly_omega: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, int, Path]:
    """Load (or compute and cache) a subdivided version of a mesh.

    Exactly one of ``target_vertex_count`` and ``num_subdivide_steps`` must be
    > 0.

    The subdivided mesh is **never** post-decimated. Quadric decimation of
    a subdivided mesh produces sliver triangles and duplicated vertices,
    collapsing surface area to a fraction of the original. Callers that
    need a sparser point set should FPS the *vertex cloud* afterwards
    instead.

    Args:
        source_mesh_path: Path to the original PLY mesh.
        cache_dir: Directory in which subdivided meshes are stored.
        target_vertex_count: Desired vertex count after subdivision. Used
            only to *approximate* the number of subdivision steps via
            :func:`compute_subdivision_steps`. The mesh is **not** decimated
            after subdivision.
        num_subdivide_steps: Apply this many subdivision steps directly.
        verbose: Print cache hit / miss information.
        scheme: ``"sqrt3"`` (Kobbelt 2000) or ``"butterfly"`` (MBASS,
            Jeong et al. 2024).
        butterfly_omega: tension parameter ω for the butterfly scheme
            (ignored when ``scheme == "sqrt3"``). ω = 0 → classical
            interpolatory butterfly.

    Returns:
        (vertices, faces, steps_applied, cached_path)
    """
    import trimesh

    if (target_vertex_count > 0) == (num_subdivide_steps > 0):
        raise ValueError(
            "Pass exactly one of target_vertex_count or num_subdivide_steps."
        )
    if scheme not in ("sqrt3", "butterfly"):
        raise ValueError(f"Unknown subdivision scheme: {scheme!r}")

    source_mesh_path = Path(source_mesh_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    src_mesh = trimesh.load(str(source_mesh_path), process=False)
    if not isinstance(src_mesh, trimesh.Trimesh):
        raise ValueError(
            f"Expected trimesh.Trimesh from {source_mesh_path}, got {type(src_mesh)}"
        )
    src_v = np.asarray(src_mesh.vertices, dtype=np.float64)
    src_f = np.asarray(src_mesh.faces, dtype=np.int32)

    if num_subdivide_steps > 0:
        steps = int(num_subdivide_steps)
    else:
        steps = compute_subdivision_steps(len(src_v), target_vertex_count, scheme=scheme)

    cached = find_cached_subdivided_mesh(
        cache_dir, source_mesh_path.name, steps, scheme=scheme
    )
    if cached is not None:
        if verbose:
            print(f"  [cache hit] subdivided mesh ({scheme}): {cached}")
        m = trimesh.load(str(cached), process=False)
        return (
            np.asarray(m.vertices, dtype=np.float64),
            np.asarray(m.faces, dtype=np.int32),
            steps,
            cached,
        )

    if verbose:
        scheme_label = (
            f"butterfly(ω={butterfly_omega:g})" if scheme == "butterfly" else "√3"
        )
        if num_subdivide_steps > 0:
            print(
                f"  [cache miss] subdividing {source_mesh_path.name} "
                f"({len(src_v)} verts) with {steps} {scheme_label} step(s)"
            )
        else:
            print(
                f"  [cache miss] subdividing {source_mesh_path.name} "
                f"({len(src_v)} verts) → target {target_vertex_count} verts "
                f"with {steps} {scheme_label} step(s) (no post-decimation)"
            )

    if scheme == "butterfly":
        new_v, new_f = butterfly_subdivide(src_v, src_f, steps, omega=butterfly_omega)
    else:
        new_v, new_f = sqrt3_subdivide(src_v, src_f, steps)
    new_metric = compute_mean_arc_length(new_v, new_f)
    out_name = subdivided_mesh_filename(
        source_mesh_path.name, steps, new_metric, scheme=scheme
    )
    out_path = cache_dir / out_name
    trimesh.Trimesh(vertices=new_v, faces=new_f, process=False).export(str(out_path))
    if verbose:
        print(
            f"  [cache write] {out_path}  ({len(new_v)} verts, "
            f"mean arc {new_metric:.6f})"
        )
    return new_v, new_f, steps, out_path


# ---------------------------------------------------------------------------
#  Isotropic remeshing (CGAL-equivalent, via pymeshlab) — sliver removal
# ---------------------------------------------------------------------------
#
# Modified-butterfly subdivision (MBASS, ω = 0.4, 3 levels) produces meshes
# in which a large fraction of faces have near-zero minimum angle.  These
# slivers cause MMP geodesic computation to hang indefinitely.
#
# `optimize_mesh_isotropic_remesh` runs MeshLab's
# `meshing_isotropic_explicit_remeshing` filter, which is the published
# CGAL-style isotropic remeshing algorithm (Botsch & Kobbelt 2004 / CGAL
# Polygon_mesh_processing).  It iteratively splits long edges, collapses
# short edges, swaps to improve valence, smooths tangentially, and
# reprojects vertices onto the original surface.  With ``checksurfdist=True``
# and a Hausdorff bound, shape is preserved within the specified tolerance
# while every output edge has length in roughly [4/5·L, 4/3·L] for target
# edge length L — eliminating the possibility of slivers.

def _preload_libopengl() -> None:
    """Pre-load ``libOpenGL.so.0`` globally so pymeshlab's plugins can
    resolve it at ``dlopen`` time.

    pymeshlab ships plugin .so files (``filter_meshing.so`` etc.) that
    depend on ``libOpenGL.so.0``.  In our ``geo_splat`` conda env this
    library is at ``$CONDA_PREFIX/lib/libOpenGL.so.0`` but is not on
    ld.so's search path; modifying ``LD_LIBRARY_PATH`` after process
    start is ineffective because glibc caches its search path.

    The fix is to ``dlopen`` libOpenGL with ``RTLD_GLOBAL`` before
    importing pymeshlab — the symbol table then satisfies subsequent
    plugin loads.

    No-op if the library can't be located or is already loaded.
    """
    import ctypes
    import os
    import sys

    prefix = os.environ.get("CONDA_PREFIX") or sys.exec_prefix
    candidates = []
    if prefix:
        candidates.append(Path(prefix) / "lib" / "libOpenGL.so.0")
    candidates.extend(
        [Path("/usr/lib/x86_64-linux-gnu/libOpenGL.so.0"),
         Path("/usr/lib64/libOpenGL.so.0")]
    )
    for lib in candidates:
        if lib.exists():
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue
            return


def optimize_mesh_isotropic_remesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    target_edge_length: Optional[float] = None,
    max_hausdorff: Optional[float] = None,
    feature_angle_deg: float = 30.0,
    iterations: int = 3,
    preserve_boundary: bool = True,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """CGAL-style isotropic remeshing via pymeshlab.

    Removes sliver triangles by splitting long edges, collapsing short
    edges, swapping to improve valence, smoothing tangentially, and
    reprojecting onto the original surface — all bounded by a Hausdorff
    distance constraint so shape is preserved within tolerance.

    Args:
        vertices: (V, 3) input vertex positions.
        faces:    (F, 3) input triangle indices.
        target_edge_length: target edge length in mesh units (absolute).
            Output edges will lie in roughly [4/5·L, 4/3·L].
            ``None`` (default) ⇒ use the input mesh's mean edge length
            (pure cleanup, no global refinement / coarsening).
        max_hausdorff: maximum allowed Hausdorff distance between input
            and output surfaces (absolute, mesh units).  The filter
            rejects collapses that would exceed this bound.
            ``None`` (default) ⇒ 10 % of the effective ``target_edge_length``.
        feature_angle_deg: dihedral angle (deg) above which an edge is
            tagged as a feature edge and frozen.  Default 30° matches
            MeshLab's UI default.
        iterations: number of remeshing iterations.  3 is usually
            sufficient; more can drive face count higher without further
            quality gain.
        preserve_boundary: leave True; boundary preservation is implicit
            in the pymeshlab implementation (boundary vertices are not
            relocated). The flag is kept for API readability.
        verbose: print before/after stats.

    Returns:
        ``(v_out, f_out, stats)`` where ``stats`` is a dict containing
        ``n_verts_in/out``, ``n_faces_in/out``, ``min_angle_in/out``
        (degrees), ``mean_edge_in/out``, ``observed_hausdorff`` (approx,
        sampled), ``algorithm``, and the resolved parameters.

    Raises:
        ImportError: if pymeshlab is not installed in the active env.
        RuntimeError: if the isotropic remesh filter is not available
            (typically means pymeshlab's filter_meshing plugin failed to
            load — usually a missing libOpenGL).
    """
    _preload_libopengl()
    try:
        import pymeshlab
    except ImportError as e:
        raise ImportError(
            "pymeshlab is required for mesh isotropic remeshing. "
            "Install with: pip install pymeshlab"
        ) from e
    import trimesh

    v_in = np.asarray(vertices, dtype=np.float64)
    f_in = np.asarray(faces, dtype=np.int32)

    # --- input quality stats (for the returned dict) -----------------------
    def _min_angle_deg(v: np.ndarray, f: np.ndarray) -> float:
        if len(f) == 0:
            return 0.0
        tri = v[f]  # (F,3,3)
        e0 = tri[:, 1] - tri[:, 0]
        e1 = tri[:, 2] - tri[:, 1]
        e2 = tri[:, 0] - tri[:, 2]
        l0 = np.linalg.norm(e0, axis=1)
        l1 = np.linalg.norm(e1, axis=1)
        l2 = np.linalg.norm(e2, axis=1)
        # angle at each vertex via cos law
        with np.errstate(invalid="ignore", divide="ignore"):
            a0 = np.arccos(np.clip((l0**2 + l2**2 - l1**2) / (2 * l0 * l2 + 1e-30), -1, 1))
            a1 = np.arccos(np.clip((l0**2 + l1**2 - l2**2) / (2 * l0 * l1 + 1e-30), -1, 1))
            a2 = np.arccos(np.clip((l1**2 + l2**2 - l0**2) / (2 * l1 * l2 + 1e-30), -1, 1))
        angles = np.stack([a0, a1, a2], axis=1)
        return float(np.degrees(np.nanmin(angles)))

    mean_edge_in = compute_mean_arc_length(v_in, f_in)
    min_ang_in = _min_angle_deg(v_in, f_in)

    # Resolve defaults from input mesh stats.
    #   target_edge_length = 0.85 * mean_edge  (slight decimation; gives the
    #     remesher enough room to swap/collapse slivers without inflating
    #     face count meaningfully)
    #   max_hausdorff      = 0.02 * target_edge_length  (tightest bound that
    #     does not regress the sliver fraction noticeably; values much below
    #     ~0.02*te begin to hurt sliver removal because the optimizer has
    #     too little freedom to relocate vertices during swaps).
    if target_edge_length is None:
        target_edge_length = 0.85 * float(mean_edge_in)
    if max_hausdorff is None:
        max_hausdorff = 0.02 * float(target_edge_length)

    if verbose:
        print(
            f"  [remesh] input: {len(v_in)} verts, {len(f_in)} faces, "
            f"mean_edge={mean_edge_in:.6f}, min_angle={min_ang_in:.4f}°"
        )
        print(
            f"  [remesh] params: target_edge={target_edge_length:.6f}, "
            f"max_hausdorff={max_hausdorff:.6f}, "
            f"feature_angle={feature_angle_deg:g}°, iterations={iterations}"
        )

    # --- run pymeshlab filter ----------------------------------------------
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(vertex_matrix=v_in, face_matrix=f_in.astype(np.int32)))

    filter_methods = [m for m in dir(ms) if m == "meshing_isotropic_explicit_remeshing"]
    if not filter_methods:
        raise RuntimeError(
            "pymeshlab filter 'meshing_isotropic_explicit_remeshing' is not "
            "available. The filter_meshing plugin likely failed to load — "
            "this is usually caused by a missing libOpenGL.so.0 on the loader "
            "path.  Try: conda install -c conda-forge libopengl"
        )

    ms.meshing_isotropic_explicit_remeshing(
        iterations=int(iterations),
        adaptive=False,
        selectedonly=False,
        targetlen=pymeshlab.PureValue(float(target_edge_length)),
        featuredeg=float(feature_angle_deg),
        checksurfdist=True,
        maxsurfdist=pymeshlab.PureValue(float(max_hausdorff)),
        splitflag=True,
        collapseflag=True,
        swapflag=True,
        smoothflag=True,
        reprojectflag=True,
    )

    out = ms.current_mesh()
    v_out = np.asarray(out.vertex_matrix(), dtype=np.float64)
    f_out = np.asarray(out.face_matrix(), dtype=np.int32)

    mean_edge_out = compute_mean_arc_length(v_out, f_out)
    min_ang_out = _min_angle_deg(v_out, f_out)

    # --- sampled Hausdorff (output → input surface) ------------------------
    # MeshLab enforces the Hausdorff bound internally, but we measure it on
    # a vertex sample to populate the stats dict.
    observed_hausdorff = float("nan")
    try:
        tm_in = trimesh.Trimesh(vertices=v_in, faces=f_in, process=False)
        rng = np.random.default_rng(0)
        n_sample = min(20000, len(v_out))
        sample_idx = rng.choice(len(v_out), size=n_sample, replace=False)
        _, dist, _ = trimesh.proximity.closest_point(tm_in, v_out[sample_idx])
        observed_hausdorff = float(np.max(dist))
    except Exception:
        pass

    if verbose:
        print(
            f"  [remesh] output: {len(v_out)} verts, {len(f_out)} faces, "
            f"mean_edge={mean_edge_out:.6f}, min_angle={min_ang_out:.4f}°, "
            f"hausdorff~{observed_hausdorff:.6f}"
        )

    stats = {
        "algorithm": "meshlab_meshing_isotropic_explicit_remeshing",
        "target_edge_length": float(target_edge_length),
        "max_hausdorff": float(max_hausdorff),
        "feature_angle_deg": float(feature_angle_deg),
        "iterations": int(iterations),
        "n_verts_in": int(len(v_in)),
        "n_verts_out": int(len(v_out)),
        "n_faces_in": int(len(f_in)),
        "n_faces_out": int(len(f_out)),
        "mean_edge_in": float(mean_edge_in),
        "mean_edge_out": float(mean_edge_out),
        "min_angle_deg_in": float(min_ang_in),
        "min_angle_deg_out": float(min_ang_out),
        "observed_hausdorff": observed_hausdorff,
    }
    return v_out, f_out, stats


def remeshed_mesh_filename(
    source_path: Path | str,
    target_edge_length: float,
    max_hausdorff: float,
) -> str:
    """Filename for a remeshed (sliver-cleaned) variant of *source_path*.

    Pattern: ``<source-stem>_remeshed_te<edge>_h<hausdorff>.ply`` — matches
    the project-wide ``*subdivide_remeshed*`` glob convention.
    """
    stem = Path(source_path).stem
    return f"{stem}_remeshed_te{target_edge_length:.4f}_h{max_hausdorff:.4f}.ply"


def _resolve_remesh_params(
    source_mesh_path: Path | str,
    target_edge_length: Optional[float],
    max_hausdorff: Optional[float],
) -> Tuple[float, float]:
    """Resolve ``None`` defaults for the remesh parameters by inspecting
    the source mesh's mean edge length.  Mirrors the same auto-default
    logic used inside :func:`optimize_mesh_isotropic_remesh` so that the
    cache filename is fully determined before the (expensive) remesh
    is run.
    """
    if target_edge_length is not None and max_hausdorff is not None:
        return float(target_edge_length), float(max_hausdorff)
    import trimesh
    m = trimesh.load(str(source_mesh_path), process=False)
    mean_edge = compute_mean_arc_length(
        np.asarray(m.vertices), np.asarray(m.faces, dtype=np.int64)
    )
    te = float(target_edge_length) if target_edge_length is not None else 0.85 * float(mean_edge)
    h = float(max_hausdorff) if max_hausdorff is not None else 0.02 * te
    return te, h


def find_cached_remeshed_mesh(
    source_path: Path | str,
    target_edge_length: Optional[float] = None,
    max_hausdorff: Optional[float] = None,
) -> Optional[Path]:
    """Return the cached remeshed PLY path if it exists, else None.

    ``None`` parameters are resolved against the source mesh's mean
    edge length, matching :func:`load_or_create_remeshed_mesh`.
    """
    te, h = _resolve_remesh_params(source_path, target_edge_length, max_hausdorff)
    out_path = Path(source_path).parent / remeshed_mesh_filename(source_path, te, h)
    return out_path if out_path.exists() else None


def load_or_create_remeshed_mesh(
    source_mesh_path: Path | str,
    target_edge_length: Optional[float] = None,
    max_hausdorff: Optional[float] = None,
    feature_angle_deg: float = 30.0,
    iterations: int = 3,
    force: bool = False,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Path, dict]:
    """Load (or compute and cache) a sliver-cleaned remeshed variant of
    *source_mesh_path*.

    The cache lives **next to the source mesh** (same directory).  Cache
    filename follows :func:`remeshed_mesh_filename`.  A JSON sidecar with
    optimization stats is written alongside.

    ``target_edge_length=None`` ⇒ default to the input mesh's mean edge
    length (pure cleanup, no global refinement).  ``max_hausdorff=None``
    ⇒ 10 % of the resolved ``target_edge_length``.

    Args:
        source_mesh_path: PLY to remesh (typically a butterfly-subdivided
            TOSCA mesh).
        target_edge_length: passed to :func:`optimize_mesh_isotropic_remesh`.
        max_hausdorff: passed to :func:`optimize_mesh_isotropic_remesh`.
        feature_angle_deg: passed through.
        iterations: passed through.
        force: when True, rebuild even if cache exists.
        verbose: print cache hit/miss info.

    Returns:
        ``(vertices, faces, cached_path, stats)``.  When loading from
        cache, ``stats`` is read from the JSON sidecar (or returned as
        an empty dict if missing).
    """
    import json
    import trimesh

    source_mesh_path = Path(source_mesh_path)
    te, h = _resolve_remesh_params(source_mesh_path, target_edge_length, max_hausdorff)
    out_name = remeshed_mesh_filename(source_mesh_path, te, h)
    out_path = source_mesh_path.parent / out_name
    stats_path = out_path.with_suffix(".stats.json")

    if out_path.exists() and not force:
        if verbose:
            print(f"  [cache hit] remeshed mesh: {out_path}")
        m = trimesh.load(str(out_path), process=False)
        v = np.asarray(m.vertices, dtype=np.float64)
        f = np.asarray(m.faces, dtype=np.int32)
        stats: dict = {}
        if stats_path.exists():
            try:
                stats = json.loads(stats_path.read_text())
            except Exception:
                stats = {}
        return v, f, out_path, stats

    if verbose:
        print(f"  [cache miss] remeshing {source_mesh_path.name}")

    src = trimesh.load(str(source_mesh_path), process=False)
    if not isinstance(src, trimesh.Trimesh):
        raise ValueError(
            f"Expected trimesh.Trimesh from {source_mesh_path}, got {type(src)}"
        )
    src_v = np.asarray(src.vertices, dtype=np.float64)
    src_f = np.asarray(src.faces, dtype=np.int32)

    v_out, f_out, stats = optimize_mesh_isotropic_remesh(
        src_v, src_f,
        target_edge_length=te,
        max_hausdorff=h,
        feature_angle_deg=feature_angle_deg,
        iterations=iterations,
        verbose=verbose,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=v_out, faces=f_out, process=False).export(str(out_path))
    stats["source_mesh_path"] = str(source_mesh_path)
    stats["output_mesh_path"] = str(out_path)
    try:
        stats_path.write_text(json.dumps(stats, indent=2))
    except Exception:
        pass

    if verbose:
        print(f"  [cache write] {out_path}")
        print(f"  [cache write] {stats_path}")

    return v_out, f_out, out_path, stats
