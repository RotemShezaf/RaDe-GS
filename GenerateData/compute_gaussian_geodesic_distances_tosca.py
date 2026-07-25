#!/usr/bin/env python3
"""
Compute geodesic distances on Gaussian splats from TOSCA meshes.

This script calculates ground truth geodesic distances on a Gaussian splatting
reconstruction of TOSCA shapes.  It supports two mesh modes:

  1. **Ground truth mesh** (``--mesh_type gt``): uses the high-resolution TOSCA
     mesh from ``TrainData/TOSCA/processed/{shape}/mesh_high_res_*.ply``.
  2. **Reconstructed mesh** (``--mesh_type reconstructed``): uses a user-supplied
     mesh (e.g., extracted from the Gaussian reconstruction).

Sources are selected as *mesh vertices that are close to Gaussians* and then
sub-sampled uniformly (farthest-point sampling on the mesh surface) to cover
the shape evenly.

WORKFLOW:
---------
1. Load Gaussian splat from output folder (point_cloud/iteration_X/point_cloud.ply)
2. Load mesh (ground truth or reconstructed)
3. Select candidate source vertices: mesh vertices within a proximity threshold
   of at least one Gaussian
4. Sub-sample candidates uniformly via farthest-point sampling (FPS)
5. Compute exact geodesic distances on the mesh using MMP algorithm (VTP/gdist)
6. Transfer geodesic distances from mesh to Gaussians via barycentric interpolation
7. Save results in a structured format

TOSCA DATA LAYOUT:
------------------
TrainData/TOSCA/processed/
    ├── cat0/
    │   ├── mesh_high_res_arc*.ply
    │   ├── mesh_low_res_arc*.ply
    │   └── ...
    └── ...

TrainData/TOSCA/SyntheticColmapData/
    └── <texture>_texture/<shape>/<resolution>/light_<id>/output/
        └── point_cloud/iteration_<N>/point_cloud.ply

OUTPUT STRUCTURE:
-----------------
{output_folder}/
    geodesic_distance/
        gt_partial/
            sources_range_{start}_{end}.npz    # Partial results for source range
        gt_geodesic.npz                         # Complete merged ground truth

Each .npz file contains:
    - gaussian_positions: (N_gaussians, 3) Gaussian center positions
    - source_indices: (N_sources,) mesh vertex indices of sources
    - source_positions: (N_sources, 3) positions of source vertices
    - geodesic_distances: (N_sources, N_gaussians) geodesic distances
    - closest_mesh_indices: (N_gaussians,) nearest mesh vertex for each Gaussian
    - closest_mesh_distances: (N_gaussians,) Euclidean distance to nearest vertex
    - source_gaussian_indices: (N_sources,) Gaussian index closest to each source

USAGE:
------
# Compute geodesic distances using the ground truth TOSCA mesh:
python compute_gaussian_geodesic_distances_tosca.py \\
    --gaussian_output TrainData/TOSCA/SyntheticColmapData/colors_texture/cat0/high_res/light_0/output \\
    --shape cat0 \\
    --mesh_type gt \\
    --num_sources 200

# Use a reconstructed mesh:
python compute_gaussian_geodesic_distances_tosca.py \\
    --gaussian_output <output_path> \\
    --mesh_type reconstructed \\
    --mesh_path path/to/reconstructed_mesh.ply \\
    --num_sources 200

# Compute partial results (for parallelization):
python compute_gaussian_geodesic_distances_tosca.py \\
    --gaussian_output <output_path> \\
    --shape cat0 --mesh_type gt \\
    --num_sources 200 \\
    --source_start 0 --source_end 100

# Merge partial results:
python compute_gaussian_geodesic_distances_tosca.py \\
    --gaussian_output <output_path> \\
    --merge_only
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Tuple, Optional, Union
import numpy as np
from scipy.spatial import KDTree
import json
from datetime import datetime
from tqdm import tqdm

# Ensure project root is in sys.path for module imports
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from GenerateData.utils.load_utils import (
    find_available_iterations,
    load_gaussian_data_cpu,
    load_ply,
)
from GenerateData.utils.geodesic_mesh_utils import (
    fix_face_winding,
    save_geodesic_mesh,
    load_geodesic_mesh,
    _count_mesh_holes,
    _detect_non_manifold_edges,
    _triangle_quality,
    repair_orphan_gaussians,
)
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    compute_geodesic_distances_for_sources,
    compute_and_save_geodesic_pipeline,
    find_closest_mesh_vertices,
    find_closest_mesh_faces_barycentric,
    find_closest_mesh_faces_barycentric_cgal,
    transfer_geodesic_to_gaussians,
    save_partial_results,
    merge_partial_results,
)
from utils.misc import fps_gs


# ---------------------------------------------------------------------------
#  Mesh preprocessing (adapted from eval_tnt/cull_mesh.py)
# ---------------------------------------------------------------------------

def preprocess_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    keep_largest_component: bool = True,
    decimate_target: Optional[int] = None,
    merge_vertices: bool = True,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean and optionally decimate a mesh before geodesic computation.

    Follows the strategy used in ``eval_tnt/cull_mesh.py``:

    1. ``process=True`` + ``merge_vertices()`` to weld duplicates.
    2. Keep only the largest connected component (by area) to remove
       tiny floating fragments that cause ``inf`` in geodesic distances.
    3. Optionally decimate with Open3D quadric decimation to reduce
       vertex count for faster geodesic computation.

    Args:
        vertices:               (V, 3) vertex positions.
        faces:                  (F, 3) face indices.
        keep_largest_component: If *True*, discard all but the largest
                                connected component (by surface area).
        decimate_target:        If given, decimate to this many faces.
                                ``None`` = keep original resolution.
        merge_vertices:         Merge duplicate / near-duplicate vertices.
        verbose:                Print statistics.

    Returns:
        (vertices, faces) after preprocessing.
    """
    import trimesh
    import open3d as o3d

    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    if merge_vertices:
        mesh.merge_vertices()

    if verbose:
        print(f"\n  Mesh preprocessing:")
        print(f"    After merge: {len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces")

    # ── Keep largest connected component ──────────────────────────────
    if keep_largest_component:
        components = mesh.split(only_watertight=False)
        if len(components) > 1:
            areas = np.array([c.area for c in components])
            largest_idx = areas.argmax()
            removed_verts = sum(len(c.vertices) for i, c in enumerate(components) if i != largest_idx)
            mesh = components[largest_idx]
            if verbose:
                print(f"    Connected components: {len(components)} "
                      f"(kept largest with area={areas[largest_idx]:.2f}, "
                      f"removed {removed_verts} vertices in {len(components)-1} fragments)")
        else:
            if verbose:
                print(f"    Connected components: 1 (no fragments to remove)")

    # ── Decimate ──────────────────────────────────────────────────────
    if decimate_target is not None and len(mesh.faces) > decimate_target:
        mesh_o3d = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
            o3d.utility.Vector3iVector(np.asarray(mesh.faces)),
        )
        mesh_o3d = mesh_o3d.simplify_quadric_decimation(
            target_number_of_triangles=decimate_target
        )
        mesh_o3d.remove_unreferenced_vertices()
        mesh_o3d.remove_degenerate_triangles()
        vertices_out = np.asarray(mesh_o3d.vertices, dtype=np.float64)
        faces_out = np.asarray(mesh_o3d.triangles, dtype=np.int32)
        if verbose:
            print(f"    Decimated: {len(mesh.faces):,} → {len(faces_out):,} faces "
                  f"({len(mesh.vertices):,} → {len(vertices_out):,} vertices)")
        return vertices_out, faces_out

    vertices_out = np.asarray(mesh.vertices, dtype=np.float64)
    faces_out = np.asarray(mesh.faces, dtype=np.int32)
    if verbose:
        print(f"    Final: {len(vertices_out):,} vertices, {len(faces_out):,} faces")
    return vertices_out, faces_out


# ---------------------------------------------------------------------------
#  Curvature-aware projection via PN Triangles
# ---------------------------------------------------------------------------

def project_pn_triangle(
    face_vertex_positions: np.ndarray,  # (G, 3, 3)
    bary_weights: np.ndarray,           # (G, 3)
    vertex_normals_at_face: np.ndarray, # (G, 3, 3)
) -> np.ndarray:
    """Evaluate a PN-triangle (curved patch) at the given barycentric coords.

    Uses the *Curved PN Triangles* method (Vlachos et al., 2001) to compute
    curvature-corrected surface points.  Each flat mesh triangle is replaced
    by a cubic Bézier patch whose 10 control points are derived purely from
    the three vertex positions and their normals — no explicit curvature
    estimation is needed.  The patch interpolates vertex positions exactly and
    is tangent to the vertex normals at the corners, yielding a C⁰ surface
    approximation that is second-order accurate in curvature.

    Advantages over normal-ray projection:
    * **Always succeeds** — no ray–triangle misses, no fallback needed.
    * Fully vectorised (no per-Gaussian loops).
    * On flat mesh regions the result is identical to linear interpolation.

    Parameters
    ----------
    face_vertex_positions : (G, 3, 3)
        Triangle vertices per Gaussian: ``[:, 0]`` = P₁, etc.
    bary_weights : (G, 3)
        Barycentric coordinates (u, v, w) from orthogonal projection.
    vertex_normals_at_face : (G, 3, 3)
        Vertex normals at the three triangle corners.

    Returns
    -------
    proj_points : (G, 3)
        Points on the cubic Bézier patch (curved triangle surface).

    References
    ----------
    Vlachos, A., Peters, J., Boyd, C., & Mitchell, J. L. (2001).
    *Curved PN Triangles.* Proc. ACM SIGGRAPH Symposium on Interactive 3D
    Graphics (I3D).
    """
    P1 = face_vertex_positions[:, 0]  # (G, 3)
    P2 = face_vertex_positions[:, 1]
    P3 = face_vertex_positions[:, 2]

    N1 = vertex_normals_at_face[:, 0]
    N2 = vertex_normals_at_face[:, 1]
    N3 = vertex_normals_at_face[:, 2]

    # Normalise vertex normals
    N1 = N1 / np.maximum(np.linalg.norm(N1, axis=1, keepdims=True), 1e-12)
    N2 = N2 / np.maximum(np.linalg.norm(N2, axis=1, keepdims=True), 1e-12)
    N3 = N3 / np.maximum(np.linalg.norm(N3, axis=1, keepdims=True), 1e-12)

    # Edge projection coefficients:
    #   w_ij = dot(Pj − Pi, Ni) — component of edge along vertex normal
    w12 = np.einsum('ij,ij->i', P2 - P1, N1)
    w21 = np.einsum('ij,ij->i', P1 - P2, N2)
    w23 = np.einsum('ij,ij->i', P3 - P2, N2)
    w32 = np.einsum('ij,ij->i', P2 - P3, N3)
    w31 = np.einsum('ij,ij->i', P1 - P3, N3)
    w13 = np.einsum('ij,ij->i', P3 - P1, N1)

    # 10 control points of the cubic Bézier triangle
    # Corner control points (interpolate vertices exactly)
    b300 = P1
    b030 = P2
    b003 = P3

    # Edge control points (tangent-plane constrained)
    b210 = (2 * P1 + P2 - w12[:, None] * N1) / 3
    b120 = (P1 + 2 * P2 - w21[:, None] * N2) / 3
    b021 = (2 * P2 + P3 - w23[:, None] * N2) / 3
    b012 = (P2 + 2 * P3 - w32[:, None] * N3) / 3
    b102 = (2 * P3 + P1 - w31[:, None] * N3) / 3
    b201 = (P3 + 2 * P1 - w13[:, None] * N1) / 3

    # Centre control point
    E = (b210 + b120 + b021 + b012 + b102 + b201) / 6
    V = (P1 + P2 + P3) / 3
    b111 = E + (E - V) / 2

    # Evaluate the cubic Bézier triangle at (u, v, w)
    u = bary_weights[:, 0:1]  # (G, 1)
    v = bary_weights[:, 1:2]
    w = bary_weights[:, 2:3]

    proj = (b300 * u**3 + b030 * v**3 + b003 * w**3
            + 3 * b210 * u**2 * v + 3 * b120 * u * v**2
            + 3 * b021 * v**2 * w + 3 * b012 * v * w**2
            + 3 * b102 * w**2 * u + 3 * b201 * w * u**2
            + 6 * b111 * u * v * w)

    return proj


# ---------------------------------------------------------------------------
#  Normal-guided surface projection (legacy — kept for comparison)
# ---------------------------------------------------------------------------

def project_along_surface_normal(
    gaussian_positions: np.ndarray,    # (G, 3)
    face_vertex_positions: np.ndarray, # (G, 3, 3) — v0, v1, v2 per Gaussian
    bary_weights: np.ndarray,          # (G, 3) — from orthogonal projection
    vertex_normals_at_face: np.ndarray,# (G, 3, 3) — normals at v0, v1, v2
    parallel_threshold: float = 1e-6,
    bary_tolerance: float = -1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-project Gaussians onto mesh faces along the interpolated surface normal.

    Instead of orthogonal closest-point projection, this casts a ray from each
    Gaussian centre along the interpolated mesh normal at the initial projection
    point.  The intersection of the ray with the face plane gives a projection
    that better respects the local surface geometry — especially on curved
    regions where the face normal and the true surface normal diverge.

    Falls back to the original orthogonal projection when the ray is nearly
    parallel to the face or the intersection falls outside the triangle.

    Parameters
    ----------
    gaussian_positions : (G, 3)
    face_vertex_positions : (G, 3, 3)
        Triangle vertices per Gaussian: ``[:, 0]`` = v0, etc.
    bary_weights : (G, 3)
        Barycentric coordinates from the initial orthogonal projection.
    vertex_normals_at_face : (G, 3, 3)
        Vertex normals at the three triangle corners (same ordering as
        ``face_vertex_positions``).
    parallel_threshold : float
        Minimum ``|dot(n_surf, n_face)|`` to accept the ray–plane
        intersection.  Below this the ray is considered parallel.
    bary_tolerance : float
        Negative tolerance for accepting a barycentric coordinate as
        "inside" the triangle (accounts for floating-point noise).

    Returns
    -------
    proj_points : (G, 3)
        Re-projected surface points.
    new_bary : (G, 3)
        Updated barycentric coordinates.
    valid_mask : (G,) bool
        ``True`` where the normal-guided projection was used, ``False``
        where the function fell back to the orthogonal projection.
    """
    v0 = face_vertex_positions[:, 0]  # (G, 3)
    v1 = face_vertex_positions[:, 1]
    v2 = face_vertex_positions[:, 2]

    # Interpolated surface normal at the orthogonal projection point
    n_surf = (bary_weights[:, 0:1] * vertex_normals_at_face[:, 0] +
              bary_weights[:, 1:2] * vertex_normals_at_face[:, 1] +
              bary_weights[:, 2:3] * vertex_normals_at_face[:, 2])
    n_surf_len = np.linalg.norm(n_surf, axis=1, keepdims=True)
    n_surf = n_surf / np.maximum(n_surf_len, 1e-12)

    # Face normal (defines the plane equation)
    edge1 = v1 - v0
    edge2 = v2 - v0
    face_normal = np.cross(edge1, edge2)
    face_normal /= np.maximum(
        np.linalg.norm(face_normal, axis=1, keepdims=True), 1e-12
    )

    # Ray: P(t) = gauss_pos + t * n_surf
    # Plane: dot(X - v0, face_normal) = 0
    # => t = dot(v0 - gauss_pos, face_normal) / dot(n_surf, face_normal)
    denom = np.einsum('ij,ij->i', n_surf, face_normal)       # (G,)
    numer = np.einsum('ij,ij->i', v0 - gaussian_positions, face_normal)

    safe_denom = np.where(np.abs(denom) > parallel_threshold, denom, 1.0)
    t = numer / safe_denom

    new_proj = gaussian_positions + t[:, np.newaxis] * n_surf

    # Barycentric coordinates of *new_proj* on the triangle via Cramer's rule.
    dp  = new_proj - v0
    d00 = np.einsum('ij,ij->i', edge1, edge1)
    d01 = np.einsum('ij,ij->i', edge1, edge2)
    d11 = np.einsum('ij,ij->i', edge2, edge2)
    d20 = np.einsum('ij,ij->i', dp, edge1)
    d21 = np.einsum('ij,ij->i', dp, edge2)

    bary_denom = d00 * d11 - d01 * d01
    safe_bary_denom = np.where(np.abs(bary_denom) > 1e-12, bary_denom, 1.0)
    new_v = (d11 * d20 - d01 * d21) / safe_bary_denom   # weight for v1
    new_w = (d00 * d21 - d01 * d20) / safe_bary_denom   # weight for v2
    new_u = 1.0 - new_v - new_w                          # weight for v0

    new_bary = np.column_stack([new_u, new_v, new_w])

    # Valid if ray not parallel, triangle non-degenerate, and point inside
    valid = (
        (np.abs(denom) > parallel_threshold) &
        (np.abs(bary_denom) > 1e-12) &
        (new_u >= bary_tolerance) &
        (new_v >= bary_tolerance) &
        (new_w >= bary_tolerance)
    )

    # Clamp & re-normalise bary for valid projections
    new_bary_clamped = np.maximum(new_bary, 0.0)
    bary_sum = np.maximum(new_bary_clamped.sum(axis=1, keepdims=True), 1e-12)
    new_bary_clamped /= bary_sum

    new_proj_clamped = (new_bary_clamped[:, 0:1] * v0 +
                        new_bary_clamped[:, 1:2] * v1 +
                        new_bary_clamped[:, 2:3] * v2)

    # Orthogonal fallback
    ortho_proj = (bary_weights[:, 0:1] * v0 +
                  bary_weights[:, 1:2] * v1 +
                  bary_weights[:, 2:3] * v2)

    out_bary = np.where(valid[:, np.newaxis], new_bary_clamped, bary_weights)
    out_proj = np.where(valid[:, np.newaxis], new_proj_clamped, ortho_proj)

    return out_proj, out_bary, valid


# ---------------------------------------------------------------------------
#  Gaussian embedding into mesh
# ---------------------------------------------------------------------------

def embed_gaussians_in_mesh(
    mesh_vertices: np.ndarray,
    mesh_faces: np.ndarray,
    gaussian_positions: np.ndarray,
    snap_threshold: float = 0.995,
    snap_dist_threshold: float = 0.001,
    use_curvature_projection: bool = True,
    verbose: bool = True,
    return_distances: bool = False,
    backend: str = "cgal",
) -> Union[Tuple[np.ndarray, np.ndarray, np.ndarray],
           Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Project Gaussians onto the mesh surface and insert as new vertices.

    For each Gaussian centre the nearest mesh face is found and its
    barycentric projection computed.  The projected point is then
    *inserted directly into the mesh* as a new vertex, splitting the
    containing face into sub-triangles.  This guarantees that every
    Gaussian maps to an *exact* mesh vertex and eliminates barycentric
    interpolation error when reading off geodesic distances.

    This mirrors the strategy used by
    ``compute_geodesic_mesh_for_gaussians.py`` for polynomial surfaces
    (where Gaussians are placed as Delaunay vertices on the analytic
    surface).

    Special cases
    -------------
    * If the projection lies very close to an existing vertex
      (``max(bary) >= snap_threshold``), the Gaussian is *snapped* to
      that vertex — no new vertex or face is created.  When multiple
      Gaussians compete for the same vertex, only the closest one (by
      projection distance) wins; the others are inserted as new vertices.
    * When multiple Gaussians project onto the *same* face a local 2-D
      Delaunay triangulation is used to split the face correctly.

    Parameters
    ----------
    mesh_vertices : (V, 3)
        Mesh vertex positions.
    mesh_faces : (F, 3)
        Face (triangle) indices.
    gaussian_positions : (G, 3)
        Gaussian centre positions (world space).
    snap_threshold : float
        If the largest barycentric coordinate of the projection exceeds
        this value AND the Gaussian is within ``snap_dist_threshold`` of
        the mesh surface, the Gaussian is mapped to the corresponding
        vertex without mesh modification.
    snap_dist_threshold : float
        Maximum Euclidean distance from Gaussian to mesh surface for
        snapping to apply.  Prevents numerically-close-but-far-in-3D
        projections from incorrectly snapping to a corner vertex.
    use_curvature_projection : bool
        If ``True`` (default), use PN-triangle curvature-aware projection
        (Vlachos et al. 2001) instead of flat barycentric interpolation.
        The PN triangle replaces each flat triangle with a cubic Bézier
        patch derived from vertex positions and normals, giving a
        second-order surface approximation that always succeeds (no
        ray-miss fallback needed).
    verbose : bool
        Print progress information.

    Returns
    -------
    new_vertices : (V', 3)
        Augmented vertex array.
    new_faces : (F', 3)
        Augmented face array.
    gaussian_vertex_indices : (G,)
        For each Gaussian, the index into *new_vertices* of its
        on-surface vertex.
    gaussian_mesh_distances : (G,)
        Euclidean distance from each Gaussian centre to the mesh surface
        (only returned when ``return_distances=True``).
    """
    from collections import defaultdict
    from scipy.spatial import Delaunay

    n_gauss = len(gaussian_positions)
    n_orig_verts = len(mesh_vertices)
    n_orig_faces = len(mesh_faces)

    if verbose:
        print(f"\n  Embedding {n_gauss:,} Gaussians into mesh ...")
        print(f"    Original mesh: {n_orig_verts:,} vertices, "
              f"{n_orig_faces:,} faces")

    # Closest mesh vertex for each Gaussian — still needed for snap fallback.
    tree = KDTree(mesh_vertices)
    _, closest_vi = tree.query(gaussian_positions)

    # Closest face + barycentric coordinates + projection distances.
    # Default backend is CGAL (AABB tree); 'scipy' uses the legacy
    # trimesh.proximity backend.
    if backend == "cgal":
        _find_closest = find_closest_mesh_faces_barycentric_cgal
    elif backend == "scipy":
        _find_closest = find_closest_mesh_faces_barycentric
    else:
        raise ValueError(
            f"embed_gaussians_in_mesh: unknown backend {backend!r} "
            f"(expected 'cgal' or 'scipy')"
        )
    face_verts_per_gauss, bary_per_gauss, g2mesh_dists = \
        _find_closest(
        gaussian_centers=gaussian_positions,
        mesh_vertices=mesh_vertices,
        mesh_faces=mesh_faces,
        return_distances=True,
    )

    # 3. Projection points on the surface
    proj_points = (
        bary_per_gauss[:, 0:1] * mesh_vertices[face_verts_per_gauss[:, 0]] +
        bary_per_gauss[:, 1:2] * mesh_vertices[face_verts_per_gauss[:, 1]] +
        bary_per_gauss[:, 2:3] * mesh_vertices[face_verts_per_gauss[:, 2]]
    )

    # 3b. (Optional) Curvature-aware projection via PN Triangles
    if use_curvature_projection:
        import trimesh
        tm = trimesh.Trimesh(vertices=mesh_vertices, faces=mesh_faces,
                             process=False)
        all_vertex_normals = np.asarray(tm.vertex_normals, dtype=np.float64)

        face_vertex_pos = np.stack([
            mesh_vertices[face_verts_per_gauss[:, 0]],
            mesh_vertices[face_verts_per_gauss[:, 1]],
            mesh_vertices[face_verts_per_gauss[:, 2]],
        ], axis=1)  # (G, 3, 3)

        vtx_normals_at_face = np.stack([
            all_vertex_normals[face_verts_per_gauss[:, 0]],
            all_vertex_normals[face_verts_per_gauss[:, 1]],
            all_vertex_normals[face_verts_per_gauss[:, 2]],
        ], axis=1)  # (G, 3, 3)

        proj_points = project_pn_triangle(
            face_vertex_positions=face_vertex_pos,
            bary_weights=bary_per_gauss,
            vertex_normals_at_face=vtx_normals_at_face,
        )

        if verbose:
            # Report displacement from flat projection
            flat_proj = (
                bary_per_gauss[:, 0:1] * mesh_vertices[face_verts_per_gauss[:, 0]] +
                bary_per_gauss[:, 1:2] * mesh_vertices[face_verts_per_gauss[:, 1]] +
                bary_per_gauss[:, 2:3] * mesh_vertices[face_verts_per_gauss[:, 2]]
            )
            displacement = np.linalg.norm(proj_points - flat_proj, axis=1)
            print(f"    PN-triangle curvature correction: "
                  f"mean={displacement.mean():.6f}  "
                  f"max={displacement.max():.6f}")

    # 4. Classify: snap to existing vertex vs. insert new vertex -----------
    gaussian_vertex_indices = np.full(n_gauss, -1, dtype=np.intp)
    max_bary = bary_per_gauss.max(axis=1)
    snap_vertex_col = np.argmax(bary_per_gauss, axis=1)

    # vertex_index -> (gauss_idx, dist) for snap conflict resolution:
    # only the closest Gaussian (by projection distance) wins the snap.
    snap_candidates: dict[int, tuple] = {}  # vi -> (gauss_idx, dist)

    for g in range(n_gauss):
        if (max_bary[g] >= snap_threshold
                and g2mesh_dists[g] <= snap_dist_threshold):
            vi = int(face_verts_per_gauss[g, snap_vertex_col[g]])
            dist = float(g2mesh_dists[g])
            if vi not in snap_candidates or dist < snap_candidates[vi][1]:
                snap_candidates[vi] = (g, dist)

    snapped_updates: dict[int, np.ndarray] = {}
    for vi, (g, _) in snap_candidates.items():
        gaussian_vertex_indices[g] = vi
        snapped_updates[vi] = proj_points[g]

    n_snapped = int((gaussian_vertex_indices >= 0).sum())
    n_to_insert = n_gauss - n_snapped
    if verbose:
        print(f"    Snapped to existing vertex: {n_snapped:,} "
              f"({100 * n_snapped / n_gauss:.1f}%)")
        print(f"    New vertices to insert: {n_to_insert:,}")

    # 5. Build face lookup: frozenset(vertex_ids) → face_index -----------
    face_lookup: dict[frozenset, int] = {}
    for fi in range(n_orig_faces):
        key = frozenset(mesh_faces[fi].tolist())
        face_lookup[key] = fi

    # 6. Group non-snapped Gaussians by their target face ----------------
    face_insertions: dict[int, list] = defaultdict(list)
    #   face_idx → [(gauss_idx, bary (3,), proj_point (3,)), ...]

    for g in range(n_gauss):
        if gaussian_vertex_indices[g] >= 0:
            continue  # snapped
        face_key = frozenset(face_verts_per_gauss[g].tolist())
        fi = face_lookup.get(face_key)
        if fi is None:
            # Fallback: snap to nearest vertex
            gaussian_vertex_indices[g] = closest_vi[g]
            continue
        face_insertions[fi].append((g, bary_per_gauss[g], proj_points[g]))

    faces_to_split = set(face_insertions.keys())

    if verbose:
        print(f"    Faces to split: {len(faces_to_split):,}")
        if face_insertions:
            counts = [len(v) for v in face_insertions.values()]
            print(f"    Insertions per face: "
                  f"max={max(counts)}, mean={np.mean(counts):.2f}")

    # 7. Build augmented mesh -------------------------------------------
    new_vertices_list = list(mesh_vertices)
    # Replace each snapped-to vertex position with the Gaussian's projected
    # point so that the Gaussian's location is embedded in the mesh rather
    # than the Gaussian being forced to the original vertex position.
    for vi, proj in snapped_updates.items():
        new_vertices_list[vi] = proj
    new_faces_list: list[list[int]] = []

    # Keep un-split original faces
    for fi in range(n_orig_faces):
        if fi not in faces_to_split:
            new_faces_list.append(mesh_faces[fi].tolist())

    # Split faces that have insertions
    for fi, insertions in face_insertions.items():
        orig_face = mesh_faces[fi]
        v0, v1, v2 = int(orig_face[0]), int(orig_face[1]), int(orig_face[2])

        # Assign new vertex indices and record them
        local_vert_indices = [v0, v1, v2]  # local idx 0,1,2
        # 2-D coordinates in the barycentric frame of the face:
        #   v0 → (0,0), v1 → (1,0), v2 → (0,1)
        points_2d = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]

        # Clamp barycentric coords away from triangle boundary BEFORE
        # inserting projection point, to avoid degenerate sub-tris when a
        # Gaussian projects exactly onto an edge or vertex of its host face.
        # The 3-D position is recomputed from the clamped bary so the mesh
        # stays consistent (displacement ~ EPS x edge_length, negligible).
        _EPS_BARY_INSERT = 1e-6
        face_v_pos = np.stack(
            [mesh_vertices[v0], mesh_vertices[v1], mesh_vertices[v2]], axis=0
        )
        clamped_insertions = []
        for g, bary, proj in insertions:
            b = np.asarray(bary, dtype=np.float64)
            if (b < _EPS_BARY_INSERT).any():
                b = np.maximum(b, _EPS_BARY_INSERT)
                b = b / b.sum()
                proj = b.dot(face_v_pos)
            clamped_insertions.append((g, b, proj))
        insertions = clamped_insertions

        for g, bary, proj in insertions:
            new_vi = len(new_vertices_list)
            new_vertices_list.append(proj)
            gaussian_vertex_indices[g] = new_vi
            local_vert_indices.append(new_vi)
            points_2d.append([float(bary[1]), float(bary[2])])

        if len(insertions) == 1:
            # Simple case: split triangle into 3 sub-triangles
            p_vi = local_vert_indices[3]
            new_faces_list.append([v0, v1, p_vi])
            new_faces_list.append([v1, v2, p_vi])
            new_faces_list.append([v2, v0, p_vi])
        else:
            # Multiple points: Delaunay in 2-D barycentric coords.
            #
            # IMPORTANT: if any inserted point has bary[i] ≈ 0 for some i,
            # its 2-D coordinate lies on the boundary of the right triangle
            # {(0,0),(1,0),(0,1)}.  scipy.Delaunay would then treat it as a
            # hull vertex, splitting the original edge and creating a
            # T-junction against the adjacent unsplit face (→ hole).
            # Fix: clamp interior points strictly inside the triangle.  The
            # 3-D vertex positions are already stored in new_vertices_list
            # and are NOT affected by this clamping.
            _EPS_BARY = 1e-7
            pts_2d = np.array(points_2d, dtype=np.float64)
            for k in range(3, len(pts_2d)):   # skip corners 0,1,2
                u, v = pts_2d[k, 0], pts_2d[k, 1]
                w = 1.0 - u - v
                if u < _EPS_BARY or v < _EPS_BARY or w < _EPS_BARY:
                    u = max(u, _EPS_BARY)
                    v = max(v, _EPS_BARY)
                    w = max(w, _EPS_BARY)
                    s = u + v + w
                    pts_2d[k] = [u / s, v / s]
            tri = Delaunay(pts_2d)
            for simplex in tri.simplices:
                new_faces_list.append(
                    [local_vert_indices[s] for s in simplex]
                )

    new_vertices = np.array(new_vertices_list, dtype=np.float64)
    new_faces = np.array(new_faces_list, dtype=np.int32)

    # Safety: handle any remaining unmapped Gaussians
    unmapped = int((gaussian_vertex_indices < 0).sum())
    if unmapped > 0:
        if verbose:
            print(f"    WARNING: {unmapped} Gaussians could not be mapped — "
                  f"falling back to nearest vertex")
        for g in range(n_gauss):
            if gaussian_vertex_indices[g] < 0:
                gaussian_vertex_indices[g] = closest_vi[g]

    if verbose:
        print(f"    Augmented mesh: {len(new_vertices):,} vertices, "
              f"{len(new_faces):,} faces")
        print(f"    Added {len(new_vertices) - n_orig_verts:,} vertices, "
              f"{len(new_faces) - n_orig_faces + len(faces_to_split):,} "
              f"net new faces")

    if return_distances:
        return new_vertices, new_faces, gaussian_vertex_indices, g2mesh_dists
    return new_vertices, new_faces, gaussian_vertex_indices


# ---------------------------------------------------------------------------
#  TOSCA-specific helpers
# ---------------------------------------------------------------------------

_SUBDIVIDE_DIR_RE = re.compile(
    r"^(?P<res>high_res|low_res)_subdivide_(?P<butterfly>butterfly_)?(?P<steps>\d+)$"
)


def detect_subdivide_steps_from_path(path: Path) -> Tuple[int, bool]:
    """Detect subdivision step count and type from a synthetic-COLMAP output path.

    Synthetic TOSCA datasets are written under
    ``.../<shape>/<colmap_res>_subdivide_<N>/...`` (√3 subdivision) or
    ``.../<shape>/<colmap_res>_subdivide_butterfly_<N>/...`` (butterfly subdivision).

    Returns:
        (steps, is_butterfly) — steps=0 means no subdivision was detected.
    """
    for part in Path(path).resolve().parts:
        m = _SUBDIVIDE_DIR_RE.match(part)
        if m:
            return int(m.group("steps")), m.group("butterfly") is not None
    return 0, False


def find_subdivided_gt_mesh(
    data_root: Path,
    shape: str,
    resolution: str,
    steps: int,
    butterfly: bool = False,
) -> Optional[Path]:
    """Locate the cached subdivided GT mesh for a (shape, resolution, steps).

    When *butterfly* is True, searches for butterfly-subdivided meshes
    (``mesh_{resolution}_*_subdivide_butterfly_{steps}_res_*.ply``).
    Otherwise searches for √3-subdivided meshes
    (``mesh_{resolution}_*_subdivide_{steps}_res_*.ply``).

    Returns ``None`` if no matching cache file exists.
    """
    shape_dir = data_root / shape
    if not shape_dir.exists():
        return None
    prefix = "butterfly_" if butterfly else ""
    matches = sorted(
        shape_dir.glob(f"mesh_{resolution}_*_subdivide_{prefix}{steps}_res_*.ply")
    )
    return matches[0] if matches else None


def load_tosca_gt_mesh(
    data_root: Path,
    shape: str,
    resolution: str = "high_res",
    target_vertex_count: int = 0,
    subdivide_steps: int = 0,
    subdivide_butterfly: bool = False,
    num_subdivide_steps: int = 0,
    optimize_mesh: bool = False,
    optimize_target_edge_length: Optional[float] = None,
    optimize_max_hausdorff: Optional[float] = None,
    optimize_feature_angle_deg: float = 30.0,
    optimize_iterations: int = 3,
    force_optimize_mesh: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a ground-truth TOSCA mesh.

    Args:
        data_root: Root of the *processed* TOSCA directory
                   (e.g., ``TrainData/TOSCA/processed``).
        shape:     Shape name (e.g. ``cat0``).
        resolution: ``'high_res'`` or ``'low_res'``.
        target_vertex_count: When > 0, return a √3-subdivided version of the
            mesh with at least this many vertices (downsampled back to the
            target). The result is cached next to the original mesh under
            ``<original_name>_subdivide_<steps>_res_<arc>.ply``.
        subdivide_steps: When > 0, look up the cached subdivided mesh that was
            built with this many steps (no recompute). Takes precedence
            over ``target_vertex_count``. Typically auto-detected from the
            gaussian output path via ``detect_subdivide_steps_from_path``.
        subdivide_butterfly: When True, the ``subdivide_steps`` value refers
            to a butterfly-subdivided mesh (``_subdivide_butterfly_<N>_res_``
            naming) rather than a √3-subdivided mesh.  Has no effect when
            ``subdivide_steps`` is 0.
        num_subdivide_steps: When > 0, build (or load from cache) a √3-
            subdivided mesh with exactly this many steps applied (no
            decimation). Use this to opt into a uniform step count instead of
            a vertex-count target. Takes precedence over ``target_vertex_count``
            and ``subdivide_steps``.

    Returns:
        vertices (V, 3), faces (F, 3), mesh_path (Path) — actual PLY loaded
    """
    shape_dir = data_root / shape
    candidates = sorted(shape_dir.glob(f"mesh_{resolution}_*.ply"))
    # Drop subdivided variants from the "original" candidate list so we never
    # treat a cache file as the source mesh.
    candidates = [p for p in candidates if "_subdivide_" not in p.name]
    if not candidates:
        raise FileNotFoundError(
            f"No mesh for shape={shape} resolution={resolution} under {shape_dir}"
        )
    mesh_path = candidates[0]

    if num_subdivide_steps and num_subdivide_steps > 0:
        from GenerateData.utils.mesh_subdivision import load_or_create_subdivided_mesh
        print(f"  Loading GT mesh (with {num_subdivide_steps} √3 step(s)): {mesh_path}")
        v, f, steps, cached_path = load_or_create_subdivided_mesh(
            source_mesh_path=mesh_path,
            cache_dir=shape_dir,
            num_subdivide_steps=num_subdivide_steps,
            verbose=True,
        )
        print(f"    Subdivision steps: {steps},  cached at: {cached_path}")
        print(f"    Vertices: {len(v)},  Faces: {len(f)}")
        return v, f, Path(cached_path)

    if subdivide_steps and subdivide_steps > 0:
        cached = find_subdivided_gt_mesh(data_root, shape, resolution, subdivide_steps,
                                         butterfly=subdivide_butterfly)
        kind = "butterfly" if subdivide_butterfly else "√3"
        if cached is None:
            prefix = "butterfly_" if subdivide_butterfly else ""
            raise FileNotFoundError(
                f"Auto-detected subdivide steps={subdivide_steps} ({kind}) but no cached "
                f"mesh matching mesh_{resolution}_*_subdivide_{prefix}{subdivide_steps}_res_*.ply "
                f"was found under {shape_dir}.  Re-run "
                f"create_synthetic_colmap_dataset_from_mesh_tosca.py with "
                f"--target_vertex_count to populate the cache."
            )
        print(f"  Loading subdivided GT mesh ({subdivide_steps} {kind} steps): {cached}")
        if optimize_mesh:
            from GenerateData.utils.mesh_subdivision import load_or_create_remeshed_mesh
            print(f"  [optimize_mesh] running CGAL/pymeshlab isotropic remesh on cached subdivided mesh")
            v, f, remeshed_path, _stats = load_or_create_remeshed_mesh(
                source_mesh_path=cached,
                target_edge_length=optimize_target_edge_length,
                max_hausdorff=optimize_max_hausdorff,
                feature_angle_deg=optimize_feature_angle_deg,
                iterations=optimize_iterations,
                force=force_optimize_mesh,
                verbose=True,
            )
            print(f"    Remeshed mesh: {remeshed_path}")
            print(f"    Vertices: {len(v)},  Faces: {len(f)}")
            return v, f, Path(remeshed_path)
        v, f = load_ply(str(cached))
        print(f"    Vertices: {len(v)},  Faces: {len(f)}")
        return v, f, Path(cached)

    if target_vertex_count and target_vertex_count > 0:
        from GenerateData.utils.mesh_subdivision import load_or_create_subdivided_mesh

        # Read just the vertex count cheaply via trimesh (also used by the helper).
        import trimesh as _tm
        n_verts = len(_tm.load(str(mesh_path), process=False).vertices)
        if target_vertex_count > n_verts:
            print(f"  Loading GT mesh (with √3 subdivision → {target_vertex_count} verts): {mesh_path}")
            v, f, steps, cached_path = load_or_create_subdivided_mesh(
                source_mesh_path=mesh_path,
                cache_dir=shape_dir,
                target_vertex_count=target_vertex_count,
                verbose=True,
            )
            print(f"    Subdivision steps: {steps},  cached at: {cached_path}")
            print(f"    Vertices: {len(v)},  Faces: {len(f)}")
            return v, f, Path(cached_path)

    print(f"  Loading GT mesh: {mesh_path}")
    vertices, faces = load_ply(str(mesh_path))
    print(f"    Vertices: {len(vertices)},  Faces: {len(faces)}")
    return vertices, faces, mesh_path


def _compute_bad_source_vertex_mask(
    vertices: np.ndarray,
    faces: np.ndarray,
    sliver_angle_deg: float = 1.0,
) -> np.ndarray:
    """Flag mesh vertices that are unsafe to use as MMP geodesic sources.

    A vertex is flagged "bad" if ANY of the following hold:
      * it is incident on a boundary edge (edge with exactly 1 face), OR
      * it is incident on a non-manifold edge (edge with >2 faces), OR
      * it is incident on a sliver triangle (min interior angle <
        ``sliver_angle_deg``).

    These categories are derived from the Phase 1 diagnostic
    (``diagnose_stuck_sources.py``). The filter is conservative — Phase 1
    showed the affected vertex fraction is sub-permille on stuck shapes —
    but it provides a defensive layer alongside the per-source MMP timeout.

    Parameters
    ----------
    vertices : (V, 3) float
    faces    : (F, 3) int
    sliver_angle_deg : float, default 1.0
        Triangle min-angle threshold (degrees) below which a face is a sliver.

    Returns
    -------
    bad : (V,) bool array, True for vertices to exclude from FPS candidates.
    """
    n_verts = len(vertices)
    n_faces = len(faces)
    if n_faces == 0:
        return np.zeros(n_verts, dtype=bool)

    # ── Edge-face incidence ───────────────────────────────────────────
    e0 = np.sort(faces[:, [0, 1]], axis=1)
    e1 = np.sort(faces[:, [1, 2]], axis=1)
    e2 = np.sort(faces[:, [2, 0]], axis=1)
    edges = np.concatenate([e0, e1, e2], axis=0)
    edges = np.ascontiguousarray(edges)
    edges_view = edges.view([('a', edges.dtype), ('b', edges.dtype)]).reshape(-1)
    uniq, inv, counts = np.unique(edges_view, return_inverse=True, return_counts=True)
    boundary_edges = uniq[counts == 1]
    nonmanifold_edges = uniq[counts > 2]

    bad = np.zeros(n_verts, dtype=bool)
    if len(boundary_edges) > 0:
        be = np.asarray(boundary_edges.tolist(), dtype=edges.dtype).reshape(-1, 2)
        bad[be[:, 0]] = True
        bad[be[:, 1]] = True
    if len(nonmanifold_edges) > 0:
        nme = np.asarray(nonmanifold_edges.tolist(), dtype=edges.dtype).reshape(-1, 2)
        bad[nme[:, 0]] = True
        bad[nme[:, 1]] = True

    # ── Sliver-incident vertices: faces with min angle below threshold ──
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    a = np.linalg.norm(v1 - v0, axis=1)
    b = np.linalg.norm(v2 - v1, axis=1)
    c = np.linalg.norm(v0 - v2, axis=1)
    # Law of cosines per corner; clamp to [-1, 1] for stability.
    eps = 1e-30
    cosA = np.clip((b * b + c * c - a * a) / (2.0 * b * c + eps), -1.0, 1.0)
    cosB = np.clip((a * a + c * c - b * b) / (2.0 * a * c + eps), -1.0, 1.0)
    cosC = np.clip((a * a + b * b - c * c) / (2.0 * a * b + eps), -1.0, 1.0)
    angA = np.degrees(np.arccos(cosA))
    angB = np.degrees(np.arccos(cosB))
    angC = np.degrees(np.arccos(cosC))
    min_angle = np.minimum(np.minimum(angA, angB), angC)
    sliver_faces = np.where(min_angle < sliver_angle_deg)[0]
    if len(sliver_faces) > 0:
        bad[faces[sliver_faces].ravel()] = True

    return bad


def select_sources_near_gaussians(
    mesh_vertices: np.ndarray,
    gaussian_positions: np.ndarray,
    num_sources: int,
    proximity_factor: float = 3.0,
    seed: int = 42,
    gaussian_vertex_indices: np.ndarray = None,
    gaussian_mesh_distances: np.ndarray = None,
    max_gauss_mesh_dist_for_source: Optional[float] = None,
    gaussian_main_component_mask: Optional[np.ndarray] = None,
    bad_source_vertex_mask: Optional[np.ndarray] = None,
    fps_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Select source vertices for geodesic computation, via FPS.

    If *gaussian_vertex_indices* is provided (from ``embed_gaussians_in_mesh``),
    the FPS candidates are exactly those embedded mesh vertices.  This
    guarantees every selected source IS a Gaussian footprint on the mesh,
    giving zero transfer error for the source distance.

    Otherwise falls back to the legacy approach: proximity-filtered mesh
    vertices sub-sampled with FPS.

    Args:
        mesh_vertices:                (V, 3)
        gaussian_positions:           (G, 3)
        num_sources:                  Desired number of source vertices.
        proximity_factor:             Multiplier on median nearest-Gaussian distance
                                      (legacy mode only).
        seed:                         Random seed for the initial FPS point.
        gaussian_vertex_indices:      (G,) mesh vertex index for each Gaussian,
                                      as returned by ``embed_gaussians_in_mesh``.
        gaussian_mesh_distances:      (G,) Euclidean distance from each Gaussian
                                      centre to the mesh surface (embedded mode
                                      only).  Required when
                                      ``max_gauss_mesh_dist_for_source`` is set.
        max_gauss_mesh_dist_for_source: When set, Gaussians whose
                                      ``gaussian_mesh_distances`` value exceeds
                                      this threshold are excluded from the FPS
                                      candidate pool (embedded mode only).

    Returns:
        source_indices:   (S,)  mesh vertex indices of selected sources
        source_positions: (S, 3) positions of selected sources
    """
    if gaussian_vertex_indices is not None:
        # ── Embedded-Gaussian mode: FPS over the Gaussian mesh vertices ──
        candidate_indices = gaussian_vertex_indices.astype(np.intp)

        # Optional: filter out Gaussians that are far from the mesh surface.
        if (max_gauss_mesh_dist_for_source is not None
                and gaussian_mesh_distances is not None):
            close_mask = gaussian_mesh_distances <= max_gauss_mesh_dist_for_source
            n_filtered = int((~close_mask).sum())
            if n_filtered:
                print(f"\n  Distance filter: excluding {n_filtered} / {len(candidate_indices)} "
                      f"Gaussians with mesh distance > {max_gauss_mesh_dist_for_source:.4f}")
            candidate_indices = candidate_indices[close_mask]

        # Filter out Gaussians not in the main connected component.
        if gaussian_main_component_mask is not None:
            in_main = gaussian_main_component_mask[candidate_indices]
            n_excluded = int((~in_main).sum())
            if n_excluded:
                print(f"  Component filter: excluding {n_excluded} / {len(candidate_indices)} "
                      f"Gaussians not in main mesh component")
            candidate_indices = candidate_indices[in_main]

        # Optional: filter out vertices flagged as "bad" by mesh topology
        # (boundary, non-manifold, or sliver-incident). Opt-in via
        # --filter_bad_source_vertices.
        if bad_source_vertex_mask is not None:
            keep = ~bad_source_vertex_mask[candidate_indices]
            n_bad = int((~keep).sum())
            if n_bad:
                print(f"  Bad-vertex filter: excluding {n_bad} / {len(candidate_indices)} "
                      f"Gaussians on boundary / non-manifold / sliver-incident vertices")
            candidate_indices = candidate_indices[keep]

        # Remove duplicates (multiple Gaussians may snap to the same vertex)
        candidate_indices = np.unique(candidate_indices)
        n_candidates = len(candidate_indices)
        print(f"\n  Selecting {num_sources} sources from {n_candidates} "
              f"embedded-Gaussian mesh vertices (FPS) ...")

        if n_candidates <= num_sources:
            selected = candidate_indices
        else:
            candidate_positions = mesh_vertices[candidate_indices]
            fps_local_indices = fps_gs(
                positions=candidate_positions,
                n=num_sources,
                attributes=["xyz"],
                device="cpu",
                seed=fps_seed,
            )
            selected = candidate_indices[fps_local_indices]

        source_positions = mesh_vertices[selected]
        print(f"    Selected {len(selected)} sources via FPS on embedded vertices")
        return selected, source_positions

    # ── Legacy mode: proximity-filtered mesh vertices ─────────────────
    print(f"\n  Selecting {num_sources} source vertices close to Gaussians ...")
    gauss_tree = KDTree(gaussian_positions)
    dists_to_gauss, _ = gauss_tree.query(mesh_vertices)

    median_dist = np.median(dists_to_gauss)
    threshold = proximity_factor * median_dist

    # Gradually relax if we don't get enough candidates
    for factor in [proximity_factor, proximity_factor * 2, proximity_factor * 5, np.inf]:
        threshold = factor * median_dist
        candidate_mask = dists_to_gauss <= threshold
        n_candidates = candidate_mask.sum()
        if n_candidates >= num_sources:
            break
    candidate_indices = np.where(candidate_mask)[0]
    print(f"    Proximity threshold: {threshold:.6f}  ({n_candidates} candidates "
          f"from {len(mesh_vertices)} mesh vertices)")

    if n_candidates <= num_sources:
        # Use all candidates
        selected = candidate_indices
    else:
        # Farthest-point sampling among candidates using shared FPS utility
        candidate_positions = mesh_vertices[candidate_indices]
        fps_local_indices = fps_gs(
            positions=candidate_positions,
            n=num_sources,
            attributes=["xyz"],
            device="cpu",
            seed=fps_seed,
        )
        selected = candidate_indices[fps_local_indices]

    source_positions = mesh_vertices[selected]
    print(f"    Selected {len(selected)} sources via FPS")
    return selected, source_positions


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute geodesic distances on Gaussian splats from TOSCA meshes",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- required (unless merge_only) ---
    parser.add_argument(
        "--gaussian_output", type=str, required=True,
        help="Path to Gaussian splatting output folder",
    )
    parser.add_argument(
        "--mesh_type", type=str, choices=["gt", "reconstructed"], default="gt",
        help="Which mesh to compute geodesics on: 'gt' = ground-truth TOSCA mesh, "
             "'reconstructed' = user-supplied mesh.",
    )

    # GT mesh options
    parser.add_argument(
        "--shape", type=str, default=None,
        help="TOSCA shape name (e.g. cat0).  Required when --mesh_type gt.",
    )
    parser.add_argument(
        "--data_root", type=str, default="TrainData/TOSCA/processed",
        help="Root of the preprocessed TOSCA directory.",
    )
    parser.add_argument(
        "--mesh_resolution", type=str, choices=["high_res", "low_res"],
        default="high_res",
        help="Resolution of the GT mesh (default: high_res).",
    )
    parser.add_argument(
        "--target_vertex_count", type=int, default=0,
        help="If > 0 and --mesh_type gt, apply √3 subdivision (with on-disk "
             "caching next to the original mesh) so the GT mesh has at least "
             "this many vertices, then downsample back to the target. "
             "Cached as [original_name]_subdivide_[steps]_res_[arc].ply.",
    )
    parser.add_argument(
        "--num_subdivide_steps", type=int, default=0,
        help="If > 0 and --mesh_type gt, apply exactly this many √3 steps to "
             "the GT mesh (no decimation). Mutually exclusive with "
             "--target_vertex_count. Cached as "
             "[original_name]_subdivide_[steps]_res_[arc].ply.",
    )

    # Reconstructed mesh options
    parser.add_argument(
        "--mesh_path", type=str, default=None,
        help="Explicit path to a PLY mesh (overrides --mesh_type / --shape).",
    )

    # Source selection
    parser.add_argument(
        "--num_sources", type=int, default=200,
        help="Number of source vertices to sample.",
    )
    parser.add_argument(
        "--proximity_factor", type=float, default=3.0,
        help="Multiplier on median nearest-Gaussian distance for candidate "
             "vertex filtering (default: 3.0).",
    )
    parser.add_argument(
        "--source_start", type=int, default=None,
        help="Start index of source range (partial computation).",
    )
    parser.add_argument(
        "--source_end", type=int, default=None,
        help="End index of source range (exclusive).",
    )
    parser.add_argument(
        "--current_sources", type=int, default=None,
        help="FPS-subselect this many sources from the global --num_sources pool "
             "(after excluding sources already computed in gt_partial/). Enables "
             "incremental runs: first pass computes N sources; a subsequent run "
             "without --current_sources auto-resumes the remainder.",
    )

    # Iteration
    parser.add_argument(
        "--iteration", type=int, default=None,
        help="Gaussian training iteration to use (default: highest).",
    )

    # Merge mode
    parser.add_argument(
        "--merge_only", action="store_true",
        help="Only merge existing partial results.",
    )

    # Mesh preprocessing
    parser.add_argument(
        "--no_preprocess", action="store_true",
        help="Skip mesh preprocessing (keep all components, no decimation).",
    )
    parser.add_argument(
        "--decimate_target", type=int, default=None,
        help="Decimate mesh to this many faces before geodesic computation. "
             "Reduces runtime for large meshes. None = keep original.",
    )
    parser.add_argument(
        "--embed_gaussians", action="store_true",
        help="Project each Gaussian onto the mesh surface and insert the "
             "projection as a new mesh vertex.  This eliminates barycentric "
             "interpolation error when transferring geodesic distances and "
             "ensures each Gaussian maps to an exact on-surface vertex.",
    )
    parser.add_argument(
        "--snap_threshold", type=float, default=0.99,
        help="When --embed_gaussians is used, if the largest barycentric "
             "coordinate of the projection exceeds this value AND the "
             "Gaussian is within --snap_dist_threshold of the mesh surface, "
             "the Gaussian is snapped to the existing vertex.  Default: 0.99.",
    )
    parser.add_argument(
        "--snap_dist_threshold", type=float, default=None,
        help="Maximum Euclidean distance from Gaussian to mesh surface for "
             "snapping to apply.  Default: None → 1%% of the mean edge length "
             "of the input GT mesh.",
    )
    parser.add_argument(
        "--fps_seed", type=int, default=0,
        help="Deterministic seed for the FPS starting point.  Makes source "
             "selection reproducible across runs (e.g. so a 1-source debug "
             "run picks the same first source as a 32-source full run with "
             "the same seed).  Default: 0.",
    )
    parser.add_argument(
        "--output_subdir", type=str, default="geodesic_distance",
        help="Subdirectory under --gaussian_output where per-run results are "
             "written (computation_metadata.json, gt_partial/, mesh_batch_cache/). "
             "NOTE: the input embedded mesh is ALWAYS read from "
             "<gaussian_output>/geodesic_distance/embedded_mesh/ regardless "
             "of this flag, so VTP/MMP debug runs share one Phase-A mesh "
             "but write to separate result dirs (e.g. "
             "--output_subdir geodesic_distance_mmp_debug).  Default: "
             "geodesic_distance.",
    )
    parser.add_argument(
        "--embed_backend", type=str, default="cgal",
        choices=["cgal", "scipy"],
        help="Backend used by --embed_gaussians for the closest-face / "
             "barycentric projection step.  'cgal' (default) uses a CGAL "
             "AABB tree over the polyhedron facets; 'scipy' uses the "
             "legacy trimesh.proximity backend.  Mesh-edit logic (face "
             "split + 2D Delaunay) is identical for both backends.",
    )
    parser.add_argument(
        "--max_gauss_mesh_dist_for_source", type=float, default=None,
        help="When --embed_gaussians is used, exclude Gaussians whose "
             "Euclidean distance to the mesh surface exceeds this value "
             "from the FPS source-selection candidate pool.  "
             "Default: None (no filtering).",
    )
    parser.add_argument(
        "--per_source_timeout", type=int, default=None,
        help="When set (seconds), each MMP source vertex is computed in an "
             "isolated subprocess with this wall-clock limit. Sources that "
             "exceed the limit are killed and assigned inf distances. "
             "Recommended: 9000  for stuck-mesh shapes. Default: None (off).",
    )
    parser.add_argument(
        "--filter_bad_source_vertices", action="store_true",
        help="Exclude mesh vertices that are on a boundary edge, incident on "
             "a non-manifold edge, or incident on a sliver triangle from the "
             "FPS source-selection candidate pool. Conservative defensive "
             "filter; combine with --per_source_timeout for full safety.",
    )
    parser.add_argument(
        "--bad_source_sliver_angle_deg", type=float, default=1.0,
        help="Triangle min-angle threshold (degrees) below which a face is "
             "considered a sliver for --filter_bad_source_vertices. Default: 1.0.",
    )

    # Mesh optimization (CGAL/pymeshlab isotropic remeshing — removes
    # near-degenerate sliver triangles that hang MMP).  Opt-in; result is
    # cached next to the source subdivided mesh under
    # ``*_remeshed_te<edge>_h<hausdorff>.ply``.
    parser.add_argument(
        "--optimize_mesh", action="store_true",
        help="Run CGAL-equivalent isotropic remeshing on the loaded GT mesh "
             "before embedding/geodesic computation.  Removes slivers; cached "
             "next to the source mesh (subdivide_remeshed naming).",
    )
    parser.add_argument(
        "--optimize_target_edge_length", type=float, default=None,
        help="Target edge length for isotropic remeshing.  Default (None) auto-"
             "detects 0.85 * input mesh mean edge length.",
    )
    parser.add_argument(
        "--optimize_max_hausdorff", type=float, default=None,
        help="Max Hausdorff distance bound for remeshing (surface fidelity). "
             "Default (None) auto-detects 2%% of target_edge_length.",
    )
    parser.add_argument(
        "--optimize_feature_angle_deg", type=float, default=30.0,
        help="Feature angle (degrees) for crease preservation during remeshing.",
    )
    parser.add_argument(
        "--optimize_iterations", type=int, default=3,
        help="Iteration count for isotropic remeshing (default 3).",
    )
    parser.add_argument(
        "--force_optimize_mesh", action="store_true",
        help="Force re-running the remesh even if a cached *_remeshed_*.ply exists.",
    )

    # Mesh cache / mesh-only mode
    parser.add_argument(
        "--mesh_only", action="store_true",
        help="Build and save the embedded mesh (with statistics) then exit. "
             "Does not compute geodesic distances.  If the mesh cache already "
             "exists and --force_mesh is not given, loads the cache and "
             "re-prints statistics.",
    )
    parser.add_argument(
        "--force_mesh", action="store_true",
        help="Force mesh rebuild even if a cached embedded mesh already exists "
             "at geodesic_distance/embedded_mesh/geodesic_mesh_data.npz.",
    )

    # Misc
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed.")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--geodesic_method", type=str, choices=["vtp", "mmp", "fmm"], default="mmp",
        help="Geodesic computation method: 'vtp' (exact, requires manifold mesh), "
             "'mmp' (MMP via pygeodesic, works on non-manifold meshes), "
             "or 'fmm' (fast marching). Default: mmp.",
    )
    parser.add_argument(
        "--n_jobs", type=int, default=None,
        help="Number of parallel jobs for geodesic computation.",
    )

    args = parser.parse_args()

    # Validation
    if not args.merge_only:
        if args.mesh_type == "gt" and args.shape is None:
            parser.error("--shape is required when --mesh_type is 'gt'")

    if args.source_start is not None and args.source_end is None:
        parser.error("--source_end must be specified with --source_start")
    if args.source_end is not None and args.source_start is None:
        parser.error("--source_start must be specified with --source_end")
    if (args.source_start is not None and args.source_end is not None
            and args.source_start >= args.source_end):
        parser.error("--source_start must be less than --source_end")

    return args


# ---------------------------------------------------------------------------
#  Embedded mesh statistics
# ---------------------------------------------------------------------------

def _compute_embedded_mesh_statistics(
    vertices: np.ndarray,
    faces: np.ndarray,
    gauss_vi: np.ndarray,
    gauss_positions: np.ndarray,
    gauss_dists: np.ndarray,
    n_orig_verts: int = 0,
    gt_n_holes: int = 0,
    gt_n_components: int = 1,
) -> dict:
    """Compute quality statistics for the embedded mesh.

    Parameters
    ----------
    vertices : (V, 3) float64
        Mesh vertices after Gaussian embedding.
    faces : (F, 3) int32
        Triangle faces.
    gauss_vi : (G,) int
        For each Gaussian, the index of its vertex in *vertices*.
    gauss_positions : (G, 3) float64
        Original 3-D Gaussian centre positions.
    gauss_dists : (G,) float64
        Euclidean distance from each Gaussian to the mesh surface, as
        returned by ``embed_gaussians_in_mesh``.

    Returns
    -------
    dict
        Statistics dict following the same structure as
        ``compute_geodesic_mesh_for_gaussians.py``.
    """
    import trimesh

    n_verts = len(vertices)
    n_faces = len(faces)
    n_gauss = len(gauss_vi)

    # ── Connected components ──────────────────────────────────────────
    tm = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    vcc = trimesh.graph.connected_components(tm.edges_unique)
    n_components = len(vcc)
    component_sizes = sorted([len(c) for c in vcc], reverse=True)[:5]

    # ── Snapped vs inserted ───────────────────────────────────────────
    # Snapped Gaussians map to original vertices (index < n_orig_verts);
    # inserted Gaussians get new vertices (index >= n_orig_verts).
    n_snapped = int((gauss_vi < n_orig_verts).sum()) if n_orig_verts > 0 else 0
    n_inserted = n_gauss - n_snapped

    # ── Holes and non-manifold edges ──────────────────────────────────
    n_holes = _count_mesh_holes(faces)
    n_nm_edges, _ = _detect_non_manifold_edges(faces)

    # ── Triangle quality ──────────────────────────────────────────────
    ar, min_angle, longest_edge = _triangle_quality(vertices, faces)

    # ── Edge lengths ──────────────────────────────────────────────────
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    e0 = np.linalg.norm(v1 - v0, axis=1)
    e1 = np.linalg.norm(v2 - v1, axis=1)
    e2 = np.linalg.norm(v0 - v2, axis=1)
    all_edges = np.concatenate([e0, e1, e2])
    med_edge = float(np.median(all_edges))

    # ── Area outliers ─────────────────────────────────────────────────
    cross = np.cross(v1 - v0, v2 - v0)
    tri_areas = 0.5 * np.linalg.norm(cross, axis=1)
    med_area = float(np.median(tri_areas)) if len(tri_areas) > 0 else 0.0
    n_large_10x = int((tri_areas > 10.0 * med_area).sum()) if med_area > 0 else 0
    n_large_50x = int((tri_areas > 50.0 * med_area).sum()) if med_area > 0 else 0
    pct_large_10x = round(100.0 * n_large_10x / n_faces, 3) if n_faces > 0 else 0.0

    # ── Overall quality ───────────────────────────────────────────────
    bad_overall = (ar > 2.0) | (min_angle < 20.0)
    pct_bad = round(100.0 * bad_overall.sum() / n_faces, 2) if n_faces > 0 else 0.0

    # ── Gaussian-touching triangles ───────────────────────────────────
    is_gauss_vert = np.zeros(n_verts, dtype=bool)
    is_gauss_vert[gauss_vi] = True
    gauss_face_mask = (
        is_gauss_vert[faces[:, 0]] |
        is_gauss_vert[faces[:, 1]] |
        is_gauss_vert[faces[:, 2]]
    )
    n_gauss_faces = int(gauss_face_mask.sum())
    gauss_ar = ar[gauss_face_mask]
    gauss_min_angle = min_angle[gauss_face_mask]
    bad_gauss = (gauss_ar > 2.0) | (gauss_min_angle < 20.0)
    pct_gauss_bad = round(100.0 * bad_gauss.sum() / n_gauss_faces, 2) if n_gauss_faces > 0 else 0.0
    n_gauss_sliver = int((gauss_min_angle < 1.0).sum()) if len(gauss_min_angle) > 0 else 0

    # ── Gaussians-per-face distribution ───────────────────────────────
    face_count = np.zeros(n_faces, dtype=np.int32)
    for gi in range(n_gauss):
        vi = int(gauss_vi[gi])
        # Count each face that touches this Gaussian's vertex
        # Use a fast face-vertex lookup
    # Build vertex → face index  (trimesh edges_unique already loaded above)
    vert_to_face_count = np.zeros(n_verts, dtype=np.int32)
    np.add.at(vert_to_face_count, faces[:, 0], 1)
    np.add.at(vert_to_face_count, faces[:, 1], 1)
    np.add.at(vert_to_face_count, faces[:, 2], 1)
    # Face-level Gaussian count: count how many distinct Gaussians land in each face
    # Two Gaussians on the same face vertex count separately, but we need
    # "Gaussians assigned to this face" = faces touching gauss_vi[g].
    # Use find_closest_mesh_faces_barycentric approach: assign each Gaussian to
    # exactly one face (its embedding face).  Since after embedding each Gaussian
    # IS a vertex, "its face" = the set of incident faces.
    # Simpler and more useful: count Gaussians per face = how many Gaussians have
    # at least one of their embedding vertices in this face.
    gauss_per_face = np.zeros(n_faces, dtype=np.int32)
    # Build vertex → list of incident face indices
    vert_faces: list[list[int]] = [[] for _ in range(n_verts)]
    for fi in range(n_faces):
        for col in range(3):
            vert_faces[int(faces[fi, col])].append(fi)
    for gi in range(n_gauss):
        vi = int(gauss_vi[gi])
        for fi in vert_faces[vi]:
            gauss_per_face[fi] += 1
    n_zero_faces = int((gauss_per_face == 0).sum())
    n_one_faces = int((gauss_per_face == 1).sum())
    n_two_faces = int((gauss_per_face == 2).sum())
    n_5plus_faces = int((gauss_per_face >= 5).sum())
    occupied = gauss_per_face[gauss_per_face > 0]
    mean_per_occupied = round(float(occupied.mean()), 4) if len(occupied) > 0 else 0.0
    max_per_face = int(gauss_per_face.max()) if n_faces > 0 else 0

    # ── gauss_to_mesh_vertex_distance: Gaussian → its embedding vertex ─
    # This verifies: gauss_vi[i] is truly the nearest surface point.
    mesh_verts_at_gauss = vertices[gauss_vi]
    g2v_dist = np.linalg.norm(gauss_positions - mesh_verts_at_gauss, axis=1)

    # ── gauss_to_proj_distance: Gaussian → closest surface point (=gauss_dists)
    # gauss_dists already IS this distance from embed_gaussians_in_mesh.

    def _scalar_stats(arr: np.ndarray) -> dict:
        if len(arr) == 0:
            return {}
        return {
            "min": float(np.min(arr)),
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "max": float(np.max(arr)),
        }

    return {
        "n_vertices": n_verts,
        "n_faces": n_faces,
        "n_gaussians": n_gauss,
        "topology": {
            "n_holes": n_holes,
            "n_holes_gt": gt_n_holes,
            "holes_match_gt": n_holes == gt_n_holes,
            "n_non_manifold_edges": n_nm_edges,
            "n_connected_components": n_components,
            "n_connected_components_gt": gt_n_components,
            "components_match_gt": n_components == gt_n_components,
            "component_sizes": component_sizes,
        },
        "overall": {
            "pct_bad": pct_bad,
            "pct_angle_lt20": round(100.0 * (min_angle < 20.0).sum() / n_faces, 2) if n_faces > 0 else 0.0,
            "pct_angle_lt5": round(100.0 * (min_angle < 5.0).sum() / n_faces, 3) if n_faces > 0 else 0.0,
            "pct_angle_lt1": round(100.0 * (min_angle < 1.0).sum() / n_faces, 4) if n_faces > 0 else 0.0,
            "worst_ar": round(float(ar.max()), 2) if n_faces > 0 else 0.0,
            "median_ar": round(float(np.median(ar)), 4) if n_faces > 0 else 0.0,
            "p95_ar": round(float(np.percentile(ar, 95)), 3) if n_faces > 0 else 0.0,
            "median_min_angle": round(float(np.median(min_angle)), 2) if n_faces > 0 else 0.0,
        },
        "gaussian_triangles": {
            "n_gauss_faces": n_gauss_faces,
            "pct_gauss_bad": pct_gauss_bad,
            "worst_gauss_ar": round(float(gauss_ar.max()), 2) if len(gauss_ar) > 0 else 0.0,
            "median_gauss_min_angle": round(float(np.median(gauss_min_angle)), 2) if len(gauss_min_angle) > 0 else 0.0,
            "p1_gauss_min_angle": round(float(np.percentile(gauss_min_angle, 1)), 2) if len(gauss_min_angle) > 0 else 0.0,
            "n_gauss_sliver": n_gauss_sliver,
        },
        "coverage": {
            "median_edge": round(med_edge, 6),
            "max_edge": round(float(all_edges.max()), 6) if len(all_edges) > 0 else 0.0,
            "n_large_10x": n_large_10x,
            "pct_large_10x": pct_large_10x,
            "n_large_50x": n_large_50x,
        },
        "gauss_per_face": {
            "pct_0": round(100.0 * n_zero_faces / n_faces, 2) if n_faces > 0 else 0.0,
            "pct_1": round(100.0 * n_one_faces / n_faces, 2) if n_faces > 0 else 0.0,
            "pct_2": round(100.0 * n_two_faces / n_faces, 2) if n_faces > 0 else 0.0,
            "pct_5plus": round(100.0 * n_5plus_faces / n_faces, 2) if n_faces > 0 else 0.0,
            "mean_per_occupied": mean_per_occupied,
            "max": max_per_face,
        },
        "gauss_to_mesh_vertex_distance": {
            **_scalar_stats(g2v_dist),
            "pct_exact_match": round(
                100.0 * (g2v_dist < 1e-10).sum() / max(n_gauss, 1), 2
            ),
            "n_mismatch_gt_1e6": int((g2v_dist > 1e-6).sum()),
        },
        "gauss_to_surface_distance": {
            **_scalar_stats(gauss_dists),
            "p95": round(float(np.percentile(gauss_dists, 95)), 6) if len(gauss_dists) > 0 else 0.0,
            "p99": round(float(np.percentile(gauss_dists, 99)), 6) if len(gauss_dists) > 0 else 0.0,
            "pct_lt_1e3": round(100.0 * (gauss_dists < 1e-3).sum() / max(n_gauss, 1), 2),
            "pct_lt_1e6": round(100.0 * (gauss_dists < 1e-6).sum() / max(n_gauss, 1), 2),
        },
        "embedding": {
            "n_snapped": n_snapped,
            "n_inserted": n_inserted,
            "pct_snapped": round(100.0 * n_snapped / max(n_gauss, 1), 2),
        },
    }


def _print_mesh_stats_summary(stats: dict) -> None:
    """Print a condensed mesh quality summary to stdout."""
    topo = stats.get("topology", {})
    ov = stats.get("overall", {})
    gt = stats.get("gaussian_triangles", {})
    cov = stats.get("coverage", {})
    gpf = stats.get("gauss_per_face", {})
    g2v = stats.get("gauss_to_mesh_vertex_distance", {})
    g2s = stats.get("gauss_to_surface_distance", {})
    emb = stats.get("embedding", {})

    print(f"\n  ── Embedded mesh statistics ──────────────────────────────────")
    print(f"  Vertices: {stats.get('n_vertices', '?'):,}   "
          f"Faces: {stats.get('n_faces', '?'):,}   "
          f"Gaussians: {stats.get('n_gaussians', '?'):,}")
    n_holes    = topo.get('n_holes', '?')
    n_holes_gt = topo.get('n_holes_gt', '?')
    n_cc       = topo.get('n_connected_components', '?')
    n_cc_gt    = topo.get('n_connected_components_gt', '?')
    holes_ok   = '✓' if topo.get('holes_match_gt', False) else '✗'
    cc_ok      = '✓' if topo.get('components_match_gt', False) else '✗'
    print(f"  Topology : holes={n_holes} (GT={n_holes_gt} {holes_ok}), "
          f"non-manifold edges={topo.get('n_non_manifold_edges', '?')}, "
          f"components={n_cc} (GT={n_cc_gt} {cc_ok})")
    print(f"  Quality  : bad={ov.get('pct_bad', '?')}%, "
          f"<20°={ov.get('pct_angle_lt20', '?')}%, "
          f"<1°={ov.get('pct_angle_lt1', '?')}%, "
          f"median AR={ov.get('median_ar', '?')}, "
          f"worst AR={ov.get('worst_ar', '?')}")
    if gt:
        print(f"  Gauss tri: {gt.get('n_gauss_faces', '?'):,} faces, "
              f"bad={gt.get('pct_gauss_bad', '?')}%, "
              f"slivers={gt.get('n_gauss_sliver', '?')}, "
              f"p1 angle={gt.get('p1_gauss_min_angle', '?')}°")
    if emb:
        print(f"  Embedding: snapped={emb.get('n_snapped', '?')} "
              f"({emb.get('pct_snapped', '?')}%), "
              f"inserted={emb.get('n_inserted', '?')}")
    if gpf:
        print(f"  Gauss/face: 0={gpf.get('pct_0', '?')}%, "
              f"1={gpf.get('pct_1', '?')}%, "
              f"mean/occ={gpf.get('mean_per_occupied', '?')}, "
              f"max={gpf.get('max', '?')}")
    if g2v:
        print(f"  Gauss→vertex: mean={g2v.get('mean', '?'):.2e}, "
              f"max={g2v.get('max', '?'):.2e}, "
              f"exact={g2v.get('pct_exact_match', '?')}%, "
              f"mismatch_gt_1e-6={g2v.get('n_mismatch_gt_1e6', '?')}")
    if g2s:
        print(f"  Gauss→surf: mean={g2s.get('mean', '?'):.2e}, "
              f"max={g2s.get('max', '?'):.2e}, "
              f"p95={g2s.get('p95', '?'):.2e}, "
              f"p99={g2s.get('p99', '?'):.2e}, "
              f"<1e-3={g2s.get('pct_lt_1e3', '?')}%")
    print(f"  Coverage : median_edge={cov.get('median_edge', '?')}, "
          f">10x={cov.get('n_large_10x', '?')} ({cov.get('pct_large_10x', '?')}%)")


# ---------------------------------------------------------------------------
#  Metadata
# ---------------------------------------------------------------------------

def _save_computation_metadata(
    output_folder: Path,
    args: argparse.Namespace,
    num_gaussians: int,
    num_sources: int,
    mesh_path: str,
    num_mesh_vertices: int,
    num_mesh_faces: int,
) -> None:
    metadata = {
        "computation_info": {
            "timestamp": datetime.now().isoformat(),
            "script": "compute_gaussian_geodesic_distances_tosca.py",
            "description": "Ground truth geodesic distances on TOSCA Gaussian splats",
        },
        "mesh": {
            "type": args.mesh_type,
            "shape": args.shape,
            "path": mesh_path,
            "resolution": getattr(args, "mesh_resolution", None),
            "vertices": num_mesh_vertices,
            "faces": num_mesh_faces,
            "optimized": getattr(args, "optimize_mesh", False),
            "optimize_target_edge_length": getattr(args, "optimize_target_edge_length", None),
            "optimize_max_hausdorff": getattr(args, "optimize_max_hausdorff", None),
            "optimize_feature_angle_deg": getattr(args, "optimize_feature_angle_deg", None) if getattr(args, "optimize_mesh", False) else None,
            "optimize_iterations": getattr(args, "optimize_iterations", None) if getattr(args, "optimize_mesh", False) else None,
            "optimize_algorithm": "isotropic_explicit_remesh" if getattr(args, "optimize_mesh", False) else None,
        },
        "gaussian_data": {
            "source_folder": str(args.gaussian_output),
            "iteration": args.iteration if args.iteration else "auto (highest)",
            "num_gaussians": num_gaussians,
        },
        "source_selection": {
            "method": (
                "farthest_point_sampling_on_embedded_gaussian_vertices"
                if args.embed_gaussians
                else "farthest_point_sampling_near_gaussians"
            ),
            "num_sources": num_sources,
            "proximity_factor": args.proximity_factor,
        },
        "parameters": {
            "seed": args.seed,
            "source_start": args.source_start,
            "source_end": args.source_end,
            "n_jobs": args.n_jobs,
            "embed_gaussians": args.embed_gaussians,
            "snap_threshold": args.snap_threshold if args.embed_gaussians else None,
            "snap_dist_threshold": args.snap_dist_threshold if args.embed_gaussians else None,
            "embed_backend": args.embed_backend if args.embed_gaussians else None,
            "fps_seed": args.fps_seed,
            "geodesic_method": args.geodesic_method,
        },
    }
    out = output_folder / args.output_subdir / "computation_metadata.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"\n  Metadata saved to: {out}")


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    print(f"\n{'#'*80}")
    print(f"# TOSCA — Gaussian Splat Geodesic Distance Computation")
    print(f"{'#'*80}")

    output_folder = Path(args.gaussian_output)

    # ── Merge-only mode ───────────────────────────────────────────────
    if args.merge_only:
        merge_partial_results(output_folder, verbose=args.verbose)
        return

    # ── 1. Load Gaussians ─────────────────────────────────────────────
    gaussian_data = load_gaussian_data_cpu(output_folder, args.iteration)
    gaussian_positions = gaussian_data.get_xyz()
    gaussian_scales = gaussian_data.get_scaling()
    gaussian_rotations = gaussian_data.get_rotation()
    n_gauss = len(gaussian_positions)
    print(f"  {n_gauss} Gaussians loaded")

    # ── 2. Load mesh ──────────────────────────────────────────────────
    if args.mesh_path is not None:
        # Explicit mesh path provided — use its parent as output folder
        mesh_path_resolved = Path(args.mesh_path)
        mesh_path_str = str(mesh_path_resolved)
        output_folder = mesh_path_resolved.parent
        print(f"\n  Loading mesh from explicit path: {mesh_path_str}")
        print(f"  Output folder overridden to: {output_folder}")
        mesh_vertices, mesh_faces = load_ply(mesh_path_str)
        print(f"    Vertices: {len(mesh_vertices)},  Faces: {len(mesh_faces)}")
        if not args.no_preprocess:
            mesh_vertices, mesh_faces = preprocess_mesh(
                mesh_vertices, mesh_faces,
                keep_largest_component=True,
                decimate_target=args.decimate_target,
                verbose=True,
            )
    elif args.mesh_type == "gt":
        data_root = Path(args.data_root)
        if not data_root.is_absolute():
            data_root = project_root / data_root
        # Auto-detect subdivision steps (and type) from the gaussian output path.
        # Synthetic datasets are written under:
        #   .../<shape>/<colmap_res>_subdivide_<N>/...          (√3)
        #   .../<shape>/<colmap_res>_subdivide_butterfly_<N>/... (butterfly)
        auto_steps, auto_butterfly = detect_subdivide_steps_from_path(Path(args.gaussian_output))
        if auto_steps > 0:
            kind = "butterfly" if auto_butterfly else "√3"
            print(f"\n  Detected {kind} subdivide_steps={auto_steps} from gaussian output path.")
        mesh_vertices, mesh_faces, loaded_mesh_path = load_tosca_gt_mesh(
            data_root, args.shape, args.mesh_resolution,
            target_vertex_count=getattr(args, "target_vertex_count", 0) or 0,
            subdivide_steps=auto_steps,
            subdivide_butterfly=auto_butterfly,
            num_subdivide_steps=getattr(args, "num_subdivide_steps", 0) or 0,
            optimize_mesh=getattr(args, "optimize_mesh", False),
            optimize_target_edge_length=getattr(args, "optimize_target_edge_length", None),
            optimize_max_hausdorff=getattr(args, "optimize_max_hausdorff", None),
            optimize_feature_angle_deg=getattr(args, "optimize_feature_angle_deg", 30.0),
            optimize_iterations=getattr(args, "optimize_iterations", 3),
            force_optimize_mesh=getattr(args, "force_optimize_mesh", False),
        )
        mesh_path_str = str(loaded_mesh_path)
    else:
        # Reconstructed mesh — default to gaussian_output/recon.ply
        mesh_path_resolved = output_folder / "recon.ply"
        mesh_path_str = str(mesh_path_resolved)
        print(f"\n  No --mesh_path provided; defaulting to: {mesh_path_str}")
        if not mesh_path_resolved.exists():
            raise FileNotFoundError(
                f"Reconstructed mesh not found at {mesh_path_str}.\n"
                f"Provide --mesh_path explicitly or place the mesh at "
                f"{output_folder}/recon.ply"
            )
        mesh_vertices, mesh_faces = load_ply(mesh_path_str)
        print(f"    Vertices: {len(mesh_vertices)},  Faces: {len(mesh_faces)}")
        if not args.no_preprocess:
            mesh_vertices, mesh_faces = preprocess_mesh(
                mesh_vertices, mesh_faces,
                keep_largest_component=True,
                decimate_target=args.decimate_target,
                verbose=True,
            )

    # Snapshot GT mesh counts before any embedding augmentation so that
    # metadata reflects the actual GT mesh loaded from disk.
    num_gt_mesh_vertices = len(mesh_vertices)
    num_gt_mesh_faces = len(mesh_faces)

    # Compute GT mesh topology (holes, components) before any augmentation.
    # Used later to compare with the embedded mesh and to identify the main
    # connected component (for source filtering and geodesic inf semantics).
    import trimesh as _trimesh_gt
    _gt_tm = _trimesh_gt.Trimesh(vertices=mesh_vertices, faces=mesh_faces, process=False)
    gt_n_holes = _count_mesh_holes(mesh_faces)
    _gt_comps = _trimesh_gt.graph.connected_components(_gt_tm.edges_unique)
    gt_n_components = len(_gt_comps)
    del _gt_tm, _gt_comps
    print(f"\n  GT mesh topology: holes={gt_n_holes}, components={gt_n_components}")

    # ── 3. (Optional) Embed Gaussians into mesh ─────────────────────
    gaussian_vertex_indices = None
    gaussian_mesh_distances = None
    main_component_vertex_mask = None
    orphan_gaussian_mask = None
    if args.embed_gaussians:
        embedded_mesh_dir = output_folder / "geodesic_distance" / "embedded_mesh"
        cache_npz = embedded_mesh_dir / "geodesic_mesh_data.npz"

        # Determine whether the cache is valid (exists + same Gaussian count).
        _cache_valid = False
        if cache_npz.exists() and not getattr(args, "force_mesh", False):
            _peek = np.load(str(cache_npz))
            _cached_g = int(_peek["gaussian_vertex_indices"].shape[0])
            if _cached_g == n_gauss:
                _cache_valid = True
            else:
                print(
                    f"\n  WARNING: cached embedded mesh has {_cached_g} Gaussian "
                    f"entries but {n_gauss} Gaussians loaded — cache is stale, "
                    f"rebuilding."
                )

        if _cache_valid:
            # ── Load cached embedded mesh ─────────────────────────────
            print(f"\n  Loading cached embedded mesh from: {cache_npz}")
            mesh_vertices, mesh_faces, gaussian_vertex_indices = load_geodesic_mesh(
                embedded_mesh_dir
            )
            gaussian_mesh_distances = np.linalg.norm(
                gaussian_positions - mesh_vertices[gaussian_vertex_indices], axis=1
            )
            # Load main component mask from NPZ (backward-compatible).
            #
            # IMPORTANT — stale-cache risk:
            #   This path trusts the cached main_component_vertex_mask as-is.
            #   No orphan-Gaussian repair runs here.  If the NPZ was produced
            #   by an old version of protected_remesh_embedded.py (before the
            #   orphan-repair fix), Gaussian vertices that were left valence-0
            #   by the sanitize step will have False in this mask and receive
            #   inf distances — which is WRONG for non-gorilla shapes.
            #
            #   Remedy: run  fix_orphan_gaussians_in_npz.py  on the embedded
            #   mesh directory to repair the NPZ and PLY in-place, then
            #   delete gt_geodesic.npz / gt_partial/ and relaunch this job.
            #   See: scripts/tosca/subdivide/protected_remesh/fix_orphan_dispatch.sh
            #
            #   Gorilla shapes (gorilla5, gorilla8) legitimately have many
            #   Gaussians outside the main component (38 mesh components —
            #   teeth are separate).  Their inf distances are expected / correct.
            _npz_data = np.load(str(cache_npz))
            if "orphan_gaussian_mask" in _npz_data:
                orphan_gaussian_mask = np.asarray(_npz_data["orphan_gaussian_mask"]).astype(bool)
                print(f"  Loaded orphan_gaussian_mask: {int(orphan_gaussian_mask.sum())} orphan(s) "
                      f"→ will get barycentric-fallback geodesic")
            if "main_component_vertex_mask" in _npz_data:
                main_component_vertex_mask = _npz_data["main_component_vertex_mask"]
            else:
                # Recompute if not in cache (old NPZ without this field)
                import trimesh as _trimesh_emb
                _emb_tm = _trimesh_emb.Trimesh(vertices=mesh_vertices, faces=mesh_faces, process=False)
                _emb_comps = _trimesh_emb.graph.connected_components(_emb_tm.edges_unique)
                _main_verts = max(_emb_comps, key=len)
                main_component_vertex_mask = np.zeros(len(mesh_vertices), dtype=bool)
                main_component_vertex_mask[_main_verts] = True
            if getattr(args, "mesh_only", False):
                stats_path = embedded_mesh_dir / "mesh_statistics.json"
                if stats_path.exists():
                    stats = json.loads(stats_path.read_text())
                    _print_mesh_stats_summary(stats)
                else:
                    print("  (no mesh_statistics.json found in cache)")
                return
        else:
            # ── Build embedded mesh ───────────────────────────────────
            # If a protected-remesh PLY already exists in the embedded_mesh dir
            # (but the NPZ is absent or stale), load that mesh instead of the
            # raw GT mesh so we preserve its improved quality.
            _existing_ply = embedded_mesh_dir / "geodesic_mesh.ply"
            if _existing_ply.exists():
                print(
                    f"\n  Stale/absent NPZ but remeshed PLY found — loading "
                    f"existing PLY: {_existing_ply}"
                )
                from plyfile import PlyData as _PlyData
                _pdata = _PlyData.read(str(_existing_ply))
                mesh_vertices = np.stack(
                    [
                        _pdata["vertex"]["x"].astype(np.float64),
                        _pdata["vertex"]["y"].astype(np.float64),
                        _pdata["vertex"]["z"].astype(np.float64),
                    ],
                    axis=1,
                )
                mesh_faces = np.vstack(
                    [f.tolist() for f in _pdata["face"]["vertex_indices"]]
                ).astype(np.int32)
                del _pdata
            n_orig_verts_before_embed = len(mesh_vertices)
            # Compute mean edge length of the GT mesh → used as the unit for the
            # snap distance threshold (1% of mean edge by default).
            _e0 = mesh_vertices[mesh_faces[:, 0]]
            _e1 = mesh_vertices[mesh_faces[:, 1]]
            _e2 = mesh_vertices[mesh_faces[:, 2]]
            _edge_lens = np.concatenate([
                np.linalg.norm(_e1 - _e0, axis=1),
                np.linalg.norm(_e2 - _e1, axis=1),
                np.linalg.norm(_e0 - _e2, axis=1),
            ])
            _mean_edge = float(_edge_lens.mean())
            del _e0, _e1, _e2, _edge_lens
            _user_snap_dist = getattr(args, "snap_dist_threshold", None)
            _snap_dist = (
                _user_snap_dist if _user_snap_dist is not None
                else 0.01 * _mean_edge
            )
            print(
                f"  Embedding: mean_edge={_mean_edge:.6g}, "
                f"snap_threshold={args.snap_threshold}, "
                f"snap_dist_threshold={_snap_dist:.6g} "
                f"({'user' if _user_snap_dist is not None else '1% of mean_edge'})"
            )
            mesh_vertices, mesh_faces, gaussian_vertex_indices, gaussian_mesh_distances = \
                embed_gaussians_in_mesh(
                    mesh_vertices=mesh_vertices,
                    mesh_faces=mesh_faces,
                    gaussian_positions=gaussian_positions,
                    snap_threshold=args.snap_threshold,
                    snap_dist_threshold=_snap_dist,
                    verbose=True,
                    return_distances=True,
                    backend=args.embed_backend,
                )
            # Always fix face winding for VTP compatibility (baked into cache)
            print("\n  Fixing face winding for VTP compatibility ...")
            mesh_faces = fix_face_winding(mesh_faces, len(mesh_vertices), verbose=True)
            # Repair orphaned Gaussian vertices (valence-0 after embedding/winding)
            print("\n  Repairing orphaned Gaussian vertices ...")
            mesh_faces = repair_orphan_gaussians(
                mesh_vertices, mesh_faces, gaussian_vertex_indices, verbose=True
            )
            # Compute main component vertex mask for the embedded mesh
            import trimesh as _trimesh_emb
            _emb_tm = _trimesh_emb.Trimesh(vertices=mesh_vertices, faces=mesh_faces, process=False)
            _emb_comps = _trimesh_emb.graph.connected_components(_emb_tm.edges_unique)
            _main_verts = max(_emb_comps, key=len)
            main_component_vertex_mask = np.zeros(len(mesh_vertices), dtype=bool)
            main_component_vertex_mask[_main_verts] = True
            del _emb_tm, _emb_comps, _main_verts
            # Compute statistics
            print("  Computing embedded mesh statistics ...")
            stats = _compute_embedded_mesh_statistics(
                vertices=mesh_vertices,
                faces=mesh_faces,
                gauss_vi=gaussian_vertex_indices,
                gauss_positions=gaussian_positions,
                gauss_dists=gaussian_mesh_distances,
                n_orig_verts=n_orig_verts_before_embed,
                gt_n_holes=gt_n_holes,
                gt_n_components=gt_n_components,
            )
            # Save mesh + statistics (include main_component_vertex_mask in NPZ)
            embedded_mesh_dir.mkdir(parents=True, exist_ok=True)
            save_geodesic_mesh(
                output_dir=embedded_mesh_dir,
                vertices=mesh_vertices,
                faces=mesh_faces,
                gaussian_vertex_indices=gaussian_vertex_indices,
                metadata={"main_component_vertex_mask": main_component_vertex_mask},
            )
            stats_path = embedded_mesh_dir / "mesh_statistics.json"
            stats_path.write_text(json.dumps(stats, indent=2))
            _print_mesh_stats_summary(stats)
            print(f"  Embedded mesh saved to: {embedded_mesh_dir}")
            if getattr(args, "mesh_only", False):
                return

    # ── 4. Select source vertices ─────────────────────────────────────
    # Compute per-Gaussian main-component membership for source filtering
    gaussian_in_main_component = None
    if main_component_vertex_mask is not None and gaussian_vertex_indices is not None:
        gaussian_in_main_component = main_component_vertex_mask[gaussian_vertex_indices]

    # Optional: compute bad-vertex mask (boundary / non-manifold / sliver-incident)
    bad_vertex_mask = None
    if getattr(args, "filter_bad_source_vertices", False):
        print("\n  Computing bad-source-vertex mask "
              f"(sliver angle < {args.bad_source_sliver_angle_deg}°) ...")
        bad_vertex_mask = _compute_bad_source_vertex_mask(
            mesh_vertices, mesh_faces,
            sliver_angle_deg=args.bad_source_sliver_angle_deg,
        )
        n_bad = int(bad_vertex_mask.sum())
        print(f"    {n_bad} / {len(mesh_vertices)} vertices flagged "
              f"({100.0 * n_bad / max(len(mesh_vertices), 1):.3f}%)")

    all_source_indices, all_source_positions = select_sources_near_gaussians(
        mesh_vertices=mesh_vertices,
        gaussian_positions=gaussian_positions,
        num_sources=args.num_sources,
        proximity_factor=args.proximity_factor,
        seed=args.seed,
        gaussian_vertex_indices=gaussian_vertex_indices,
        gaussian_mesh_distances=gaussian_mesh_distances,
        max_gauss_mesh_dist_for_source=args.max_gauss_mesh_dist_for_source,
        gaussian_main_component_mask=main_component_vertex_mask,
        bad_source_vertex_mask=bad_vertex_mask,
        fps_seed=args.fps_seed,
    )
    total_sources = len(all_source_indices)

    # Determine source range for this run
    if args.source_start is not None and args.source_end is not None:
        source_start = args.source_start
        source_end = min(args.source_end, total_sources)
    else:
        source_start = 0
        source_end = total_sources

    source_indices = all_source_indices[source_start:source_end]
    source_positions = all_source_positions[source_start:source_end]
    print(f"  Source range: [{source_start}, {source_end}) "
          f"({len(source_indices)} sources)")

    # ── 5. Map sources → nearest Gaussian, then get consistent mesh indices ──
    # First find which Gaussian is nearest to each source position.  Then
    # override source_indices with the mesh vertex closest to THAT Gaussian.
    # This guarantees source_indices[i] is the mesh footprint of Gaussian
    # source_gaussian_indices[i], so geodesic distance from the source to
    # that Gaussian will be ~0.
    gauss_tree = KDTree(gaussian_positions)
    _, source_gaussian_indices = gauss_tree.query(source_positions)
    source_gaussian_indices = source_gaussian_indices.astype(np.intp)
    # Update source_indices and source_positions to be consistent with the
    # nearest Gaussian's mesh footprint.
    source_indices, _ = find_closest_mesh_vertices(
        gaussian_centers=gaussian_positions[source_gaussian_indices],
        mesh_vertices=mesh_vertices,
    )
    source_positions = mesh_vertices[source_indices]

    # ── 5b. Resume: skip sources already computed in gt_partial/ ──────────────
    #    Also collect the *positions* of already-done sources so that step 5c
    #    can seed FPS with them — this makes new sub-batches FPS-distributed
    #    across the FULL pool (done ∪ remaining), not just the remaining set.
    gt_partial_dir = output_folder / args.output_subdir / "gt_partial"
    already_done_gauss: set = set()
    done_source_positions_list: list = []
    if gt_partial_dir.exists():
        for _pf in gt_partial_dir.glob("sources_batch_*.npz"):
            try:
                _pdata = np.load(_pf)
                already_done_gauss.update(int(x) for x in _pdata['source_gaussian_indices'])
                if 'source_positions' in _pdata.files:
                    done_source_positions_list.append(
                        np.asarray(_pdata['source_positions'], dtype=np.float64)
                    )
            except Exception as _exc:
                print(f"  [resume] warning: could not read {_pf.name}: {_exc}")
    if already_done_gauss:
        print(f"  [resume] {len(already_done_gauss)} sources already computed — skipping")
        _remaining = ~np.isin(source_gaussian_indices, list(already_done_gauss))
        source_indices          = source_indices[_remaining]
        source_positions        = source_positions[_remaining]
        source_gaussian_indices = source_gaussian_indices[_remaining]

    # ── 5c. --current_sources N: FPS sub-select N from remaining ──────────────
    #    Seed FPS with already-done source positions (as protected indices) so
    #    the new sub-batch is FPS-spread across done ∪ remaining. Without this
    #    seeding, FPS over the remaining-only pool can cluster new sources
    #    near already-done ones, wasting coverage.
    if args.current_sources is not None and args.current_sources < len(source_indices):
        n_remaining = len(source_positions)
        if done_source_positions_list:
            done_positions_arr = np.concatenate(done_source_positions_list, axis=0)
            # Pack [done; remaining] so FPS sees the full coverage state.
            combined_positions = np.concatenate(
                [done_positions_arr, source_positions], axis=0
            )
            n_done = len(done_positions_arr)
            protected = np.arange(n_done, dtype=np.int64)
            _fps_combined = fps_gs(
                positions=combined_positions,
                n=min(args.current_sources, n_done + n_remaining),
                attributes=["xyz"],
                protected_indices=protected,
                device="cpu",
                seed=args.fps_seed,
            )
            # Keep only the newly-selected indices (those beyond the protected
            # prefix), shift back into the remaining-pool index space.
            _new_mask = _fps_combined >= n_done
            _fps_idx = (_fps_combined[_new_mask] - n_done).astype(np.int64)
            print(
                f"  [current_sources] FPS-seeded with {n_done} done positions; "
                f"sub-selected {len(_fps_idx)} new sources spread across done∪remaining"
            )
        else:
            _fps_idx = fps_gs(
                positions=source_positions,
                n=args.current_sources,
                attributes=["xyz"],
                device="cpu",
                seed=args.fps_seed,
            )
            print(f"  [current_sources] sub-selected {len(_fps_idx)} sources via FPS (no done seed)")
        source_indices          = source_indices[_fps_idx]
        source_positions        = source_positions[_fps_idx]
        source_gaussian_indices = source_gaussian_indices[_fps_idx]

    if len(source_indices) == 0:
        print("  All sources already computed — nothing to do.")
        return

    # ── 6. Find closest mesh vertex / face for each Gaussian ──────────
    gaussian_to_mesh_indices, gaussian_to_mesh_distances = find_closest_mesh_vertices(
        gaussian_centers=gaussian_positions,
        mesh_vertices=mesh_vertices,
    )

    if gaussian_vertex_indices is not None:
        # Embedded path: transfer is EXACT at each Gaussian's own vertex.
        barycentric_face_vertices = None
        barycentric_weights = None
        # Override closest-mesh mapping with the exact embedded indices
        gaussian_to_mesh_indices = gaussian_vertex_indices
        gaussian_to_mesh_distances = np.linalg.norm(
            gaussian_positions - mesh_vertices[gaussian_vertex_indices], axis=1
        )
        # ORPHAN fallback: dup-coord-dropped Gaussians were appended as ISOLATED
        # vertices (unreachable → inf).  Compute a barycentric projection onto the
        # nearest REAL face for ONLY those, so they get a valid geodesic.  Cheap:
        # CGAL projects just the handful of orphan points.
        if orphan_gaussian_mask is not None and orphan_gaussian_mask.any():
            _om = orphan_gaussian_mask.astype(bool)
            _fv, _bw = find_closest_mesh_faces_barycentric_cgal(
                gaussian_centers=gaussian_positions[_om],
                mesh_vertices=mesh_vertices, mesh_faces=mesh_faces,
                return_distances=False)
            barycentric_face_vertices = np.zeros((len(gaussian_positions), 3), dtype=np.int64)
            barycentric_weights = np.zeros((len(gaussian_positions), 3), dtype=np.float64)
            barycentric_face_vertices[_om] = np.asarray(_fv, np.int64)
            barycentric_weights[_om] = np.asarray(_bw, np.float64)
            print(f"  [orphan] barycentric fallback prepared for {int(_om.sum())} orphan Gaussian(s)")
    else:
        barycentric_face_vertices, barycentric_weights = (
            find_closest_mesh_faces_barycentric(
                gaussian_centers=gaussian_positions,
                mesh_vertices=mesh_vertices,
                mesh_faces=mesh_faces,
            )
        )

    # ── 7–9. Compute geodesics, transfer to Gaussians, and save ─────
    #         All done in parallel batches via the unified pipeline.
    compute_and_save_geodesic_pipeline(
        vertices=mesh_vertices,
        faces=mesh_faces,
        source_indices=source_indices,
        source_positions=source_positions,
        source_gaussian_indices=source_gaussian_indices,
        gaussian_positions=gaussian_positions,
        gaussian_to_mesh_indices=gaussian_to_mesh_indices,
        gaussian_to_mesh_distances=gaussian_to_mesh_distances,
        geodesic_method=args.geodesic_method,
        n_jobs=args.n_jobs,
        partial_save_dir=str(output_folder / args.output_subdir / "mesh_batch_cache"),
        output_dir=str(output_folder / args.output_subdir / "gt_partial"),
        barycentric_face_vertices=barycentric_face_vertices,
        barycentric_weights=barycentric_weights,
        gaussian_vertex_indices=gaussian_vertex_indices,
        gaussian_main_component=gaussian_in_main_component,
        orphan_gaussian_mask=orphan_gaussian_mask,
        verbose=args.verbose,
        per_source_timeout=args.per_source_timeout,
    )

    _save_computation_metadata(
        output_folder=output_folder,
        args=args,
        num_gaussians=n_gauss,
        num_sources=total_sources,
        mesh_path=mesh_path_str,
        num_mesh_vertices=num_gt_mesh_vertices,
        num_mesh_faces=num_gt_mesh_faces,
    )

    print(f"\n{'#'*80}")
    print(f"# Computation Complete")
    print(f"{'#'*80}")
    print(f"\nPartial results saved to:")
    print(f"  {output_folder / 'geodesic_distance' / 'gt_partial'}")
    print(f"\nTo merge all partial results, run:")
    print(f"  python {Path(__file__).name} --gaussian_output {args.gaussian_output} --merge_only")


if __name__ == "__main__":
    main()
