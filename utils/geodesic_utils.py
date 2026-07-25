"""
Utility functions for geodesic distance computation on triangular meshes.
Provides functions for loading/saving PLY files, building geodesic meshes,
computing distances, and generating test meshes.
"""

import numpy as np
import trimesh
import pygeodesic.geodesic as geodesic
from typing import Tuple, Optional
import open3d as o3d
from tqdm import tqdm
from joblib import Parallel, delayed
import multiprocessing
from multiprocessing.shared_memory import SharedMemory as _SharedMemory


# ---------------------------------------------------------------------------
# Subprocess worker for per-source geodesic timeout (must be module-level
# so it is picklable / accessible after fork)
# ---------------------------------------------------------------------------

def _geodesic_worker_proc(
    vtx_shm_name: str,
    vtx_shape: tuple,
    vtx_dtype: str,
    face_shm_name: str,
    face_shape: tuple,
    face_dtype: str,
    n_vtx: int,
    src_id: int,
    result_shm_name: str,
) -> None:
    """Subprocess worker: attach to shared mesh arrays, compute geodesic for
    one source vertex, and write the result into *result_shm_name*.

    Designed to run inside a ``multiprocessing.Process``.  The mesh data is
    read from pre-existing shared-memory blocks (names passed as arguments)
    so no large array copy happens between processes.
    """
    import numpy as np
    import pygeodesic.geodesic as _geo
    from multiprocessing.shared_memory import SharedMemory

    vtx_shm = SharedMemory(name=vtx_shm_name, create=False)
    face_shm = SharedMemory(name=face_shm_name, create=False)
    res_shm = SharedMemory(name=result_shm_name, create=False)
    try:
        verts = np.ndarray(vtx_shape, dtype=vtx_dtype, buffer=vtx_shm.buf)
        fcs = np.ndarray(face_shape, dtype=face_dtype, buffer=face_shm.buf)
        result = np.ndarray(n_vtx, dtype=np.float64, buffer=res_shm.buf)

        pts = verts.astype(np.float64).tolist()
        fl = fcs.astype(np.int32).tolist()
        geoalg = _geo.PyGeodesicAlgorithmExact(pts, fl)
        dist, _ = geoalg.geodesicDistances([int(src_id)], None)
        result[:] = dist
    finally:
        vtx_shm.close()
        face_shm.close()
        res_shm.close()


def _compute_exact_geodesic_with_timeout(
    vertices: np.ndarray,
    faces: np.ndarray,
    sources_id: list,
    target_ids: Optional[list],
    timeout_secs: int,
) -> np.ndarray:
    """Run MMP geodesic per source in an isolated subprocess with a hard
    timeout.  Any source that exceeds *timeout_secs* is killed and receives
    ``inf`` distances.  The mesh arrays are shared once via shared memory
    and reused across all sources in the call.
    """
    vtx = np.asarray(vertices, dtype=np.float64)
    fac = np.asarray(faces, dtype=np.int32)
    n_vtx = len(vtx)
    n_targets = n_vtx if target_ids is None else len(target_ids)

    # Allocate shared memory for the mesh once — reused for every source.
    vtx_shm = _SharedMemory(create=True, size=vtx.nbytes)
    face_shm = _SharedMemory(create=True, size=fac.nbytes)
    np.ndarray(vtx.shape, dtype=vtx.dtype, buffer=vtx_shm.buf)[:] = vtx
    np.ndarray(fac.shape, dtype=fac.dtype, buffer=face_shm.buf)[:] = fac

    distances = np.full((len(sources_id), n_targets), np.inf, dtype=np.float64)
    try:
        for i, src_id in enumerate(tqdm(sources_id, desc="Computing exact geodesics")):
            res_shm = _SharedMemory(create=True, size=n_vtx * 8)  # float64
            p = multiprocessing.Process(
                target=_geodesic_worker_proc,
                args=(
                    vtx_shm.name, vtx.shape, str(vtx.dtype),
                    face_shm.name, fac.shape, str(fac.dtype),
                    n_vtx, int(src_id), res_shm.name,
                ),
            )
            p.start()
            p.join(timeout=timeout_secs)
            if p.is_alive():
                p.kill()
                p.join()
                print(
                    f"\n  WARNING: geodesic for source vertex {src_id} timed out "
                    f"({timeout_secs}s) — using inf distances for this source."
                )
            elif p.exitcode == 0:
                raw = np.ndarray(n_vtx, dtype=np.float64,
                                 buffer=res_shm.buf).copy()
                distances[i] = raw if target_ids is None else raw[target_ids]
            else:
                print(
                    f"\n  WARNING: geodesic for source vertex {src_id} failed "
                    f"(exit code {p.exitcode}) — using inf distances."
                )
            res_shm.close()
            res_shm.unlink()
    finally:
        vtx_shm.close()
        vtx_shm.unlink()
        face_shm.close()
        face_shm.unlink()

    return distances


def load_ply(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load a PLY mesh file and return vertices and faces.
    
    Args:
        path: Path to the PLY file
        
    Returns:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of triangle indices
    """
    mesh = trimesh.load(path, process=False)
    
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)


def save_ply(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    """
    Save a mesh to a PLY file.
    
    Args:
        path: Output path for the PLY file
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of triangle indices
    """
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
    mesh.export(path)
    print(f"Mesh saved to {path}")


def build_geodesic_mesh(vertices: np.ndarray, faces: np.ndarray) -> geodesic.PyGeodesicAlgorithmExact:
    """
    Build a geodesic mesh object from vertex and face arrays.
    
    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of triangle indices
        
    Returns:
        Geodesic mesh object ready for distance computation
    """
    # Flatten arrays for the geodesic library
    points = vertices.flatten().tolist()
    faces_flat = faces.flatten().tolist()
    
    # Create geodesic mesh
    geoalg = geodesic.PyGeodesicAlgorithmExact(points, faces_flat)
    
    return geoalg


def compute_exact_geodesic(vertices: np.ndarray,
                           faces: np.ndarray,
                           sources_id: int,
                           sources_are_disjoint: bool = True,
                           target_ids: Optional[list] = None,
                           per_source_timeout: Optional[int] = None,
                           ) -> np.ndarray:
    """
    Compute exact geodesic distances using the MMP algorithm.

    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of triangle indices
        sources_id: Indexes of the sources vertexes
        target_ids: Optional list of target vertex indices. If None, computes to all vertices.
        sources_are_disjoint: If True, computing distances for best source
    Returns:
        Array of geodesic distances from source to all/specified vertices
    """
    if sources_id.__class__ != list:
        sources_id = np.array(sources_id, dtype=np.int32).tolist()
    sources_id = np.array(sources_id, dtype=np.int32).tolist()

    # Per-source subprocess path: each source runs in an isolated process with
    # a hard timeout so a hung MMP wavefront cannot stall the whole pipeline.
    if sources_are_disjoint and per_source_timeout is not None:
        return _compute_exact_geodesic_with_timeout(
            vertices, faces, sources_id, target_ids, per_source_timeout
        )

    points = np.asarray(vertices, dtype=np.float64).tolist()
    faces_flat = np.asarray(faces, dtype=np.int32).tolist()

    # Pre-allocate distance array
    num_targets = len(vertices) if target_ids is None else len(target_ids)
    distances = np.zeros((len(sources_id), num_targets), dtype=np.float64)
    geoalg = geodesic.PyGeodesicAlgorithmExact(points, faces_flat)
    if sources_are_disjoint:
        for i, src_id in enumerate(tqdm(sources_id, desc="Computing exact geodesics")):
            dist, _ = geoalg.geodesicDistances([src_id], target_ids)
            distances[i, :] = dist

        return distances
    
    # Non-disjoint sources - compute all at once
    geoalg = geodesic.PyGeodesicAlgorithmExact(points, faces_flat)
    dist, _ = geoalg.geodesicDistances(sources_id, target_ids)
    return np.array(dist)


def compute_fmm_geodesic(vertices: np.ndarray,
                        faces: np.ndarray,
                        source_id: int,
                        target_ids: Optional[list] = None) -> np.ndarray:
    """
    Compute approximate geodesic distances using the Fast Marching Method.
    
    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of triangle indices
        source_id: Index of the source vertex
        target_ids: Optional list of target vertex indices. If None, computes to all vertices.
        
    Returns:
        Array of geodesic distances from source to all/specified vertices
    """
    # Flatten arrays for the geodesic library
    points = vertices.tolist()
    faces_flat = faces.tolist()
    
    # Create Fast Marching Method algorithm
    geoalg = geodesic.PyGeodesicAlgorithmFastMarching(points, faces_flat)
    
    distances, _ = geoalg.geodesicDistances([source_id], target_ids)
    
    return np.array(distances)


def post_process_mesh(vertices: np.ndarray, faces: np.ndarray, cluster_to_keep: int = 1000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Post-process a mesh: normalize scale, center, and clean up disconnected components.
    Similar to mesh_utils.post_process_mesh but adapted for geodesic computation.
    
    Args:
        vertices: (N, 3) array of vertex coordinates
        faces: (M, 3) array of triangle indices
        cluster_to_keep: Number of largest clusters to keep
        
    Returns:
        Tuple of (processed_vertices, faces)
    """
    import copy
    print("Post-processing mesh...")
    print(f"  - Original: {len(vertices)} vertices, {len(faces)} faces")
    
    # Convert to Open3D mesh for cleaning
    mesh_o3d = o3d.geometry.TriangleMesh()
    mesh_o3d.vertices = o3d.utility.Vector3dVector(vertices)
    mesh_o3d.triangles = o3d.utility.Vector3iVector(faces)
    
    # Remove disconnected components
    mesh_clean = copy.deepcopy(mesh_o3d)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error) as cm:
        triangle_clusters, cluster_n_triangles, cluster_area = mesh_clean.cluster_connected_triangles()
    
    triangle_clusters = np.asarray(triangle_clusters)
    cluster_n_triangles = np.asarray(cluster_n_triangles)
    
    if len(cluster_n_triangles) > 0:
        n_cluster = np.sort(cluster_n_triangles.copy())[-min(cluster_to_keep, len(cluster_n_triangles))]
        n_cluster = max(n_cluster, 50)  # Filter meshes smaller than 50 triangles
        triangles_to_remove = cluster_n_triangles[triangle_clusters] < n_cluster
        mesh_clean.remove_triangles_by_mask(triangles_to_remove)
    
    mesh_clean.remove_unreferenced_vertices()
    mesh_clean.remove_degenerate_triangles()
    
    # Get cleaned vertices and faces
    vertices_clean = np.asarray(mesh_clean.vertices)
    faces_clean = np.asarray(mesh_clean.triangles)
    
    # Center the mesh
    centroid = np.mean(vertices_clean, axis=0)
    vertices_centered = vertices_clean - centroid
    
    # Normalize scale to fit in unit sphere
    max_dist = np.max(np.linalg.norm(vertices_centered, axis=1))
    if max_dist > 0:
        vertices_normalized = vertices_centered / max_dist
    else:
        vertices_normalized = vertices_centered
    
    print(f"  - Cleaned: {len(vertices_clean)} vertices, {len(faces_clean)} faces")
    print(f"  - Centered mesh at origin")
    print(f"  - Normalized scale (max radius: {max_dist:.4f} -> 1.0)")
    
    return vertices_normalized, faces_clean


def generate_test_mesh(mesh_type: str = "sphere") -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a simple test mesh for debugging using trimesh primitives.
    
    Args:
        mesh_type: Type of mesh to generate ("sphere" or "plane")
        
    Returns:
        Tuple of (vertices, faces)
    """
    if mesh_type == "sphere":
        # Create an icosphere using trimesh
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
        print(f"Generated test sphere: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    elif mesh_type == "plane":
        # Create a grid plane using trimesh
        mesh = trimesh.creation.box(extents=[2.0, 2.0, 0.01])
        # Flatten to make it more like a plane
        mesh.vertices[:, 2] = 0
        # Subdivide for more vertices
        mesh = mesh.subdivide()
        print(f"Generated test plane: {len(mesh.vertices)} vertices, {len(mesh.faces)} faces")
    else:
        raise ValueError(f"Unknown mesh type: {mesh_type}")
    
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int32)
