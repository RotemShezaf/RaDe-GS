from dataclasses import dataclass
import numpy as np
import open3d as o3d
import math
from typing import Tuple
import argparse

@dataclass
class CameraSample:
    image_id: int
    camera_id: int
    image_name: str
    qvec: np.ndarray  # (4,)
    tvec: np.ndarray  # (3,)


@dataclass
class CameraIntrinsics:
    camera_id: int
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

def _rotation_matrix_from_quaternion(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _random_rotation_matrix(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u1, u2, u3 = rng.random(3)
    q = np.array(
        [
            math.sqrt(1 - u1) * math.sin(2 * math.pi * u2),
            math.sqrt(1 - u1) * math.cos(2 * math.pi * u2),
            math.sqrt(u1) * math.sin(2 * math.pi * u3),
            math.sqrt(u1) * math.cos(2 * math.pi * u3),
        ]
    )
    # Reorder to w, x, y, z for conversion
    quat = np.array([q[3], q[0], q[1], q[2]])
    R = _rotation_matrix_from_quaternion(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-8)
    assert np.isclose(np.linalg.det(R), 1.0)
    return _rotation_matrix_from_quaternion(quat)


def _fibonacci_sphere(num_views: int) -> np.ndarray:
    """
    Generate points uniformly distributed on the surface of a unit sphere
    using the Fibonacci sphere algorithm.

    Args:
        num_views (int): Number of points to generate on the sphere.

    Returns:
        np.ndarray: Array of shape (num_views, 3) with (x, y, z) coordinates.
    """
    # Create indices 0.5, 1.5, 2.5, ..., num_views - 0.5
    # The 0.5 offset centers points in each interval to avoid clustering at poles
    i = np.arange(num_views, dtype=np.float64) + 0.5

    # Compute polar angle (from z-axis) for each point
    # 1 - 2*i/num_views linearly spaces values from 1 to -1
    # arccos converts to angle phi
    phi = np.arccos(1 - 2 * i / num_views)

    # Compute azimuthal angle using the golden angle to evenly distribute points
    # The golden angle ~137.5° ensures minimal overlap/spiral pattern
    theta = math.pi * (1 + math.sqrt(5)) * i

    # Convert spherical coordinates (phi, theta) to Cartesian coordinates (x, y, z)
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)

    # Stack coordinates into a (num_views, 3) array
    return np.stack([x, y, z], axis=1)


def align_mesh_principal_axes(mesh: o3d.geometry.TriangleMesh, return_matrix: bool = False, major_to: str = "z"):
    """Rotate mesh in-place so its principal axes align with specified world axes.

    By default maps the largest principal axis (max eigenvalue) to the world
    Z axis, the second to Y and the third to X. Returns (R, centroid) if
    `return_matrix` is True.

    Args:
        mesh: Open3D TriangleMesh to rotate in-place.
        return_matrix: If True, return (R, centroid) instead of None.
        major_to: target axis for the major principal component: 'x','y', or 'z'.
                  Currently only 'z' is used by callers.
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    centroid = verts.mean(axis=0)
    pts = verts - centroid
    cov = np.cov(pts.T)
    w, v = np.linalg.eigh(cov)
    # Sort eigenvectors by descending eigenvalue (principal components)
    order = np.argsort(w)[::-1]
    V = v[:, order]  # columns: principal axes (major, mid, minor)

    # Build target basis T where columns are target world axes for (major, mid, minor)
    if major_to == "z":
        t_major = np.array([0.0, 0.0, 1.0])
        t_mid = np.array([1.0, 0.0, 0.0])
        t_minor = np.array([0.0, 1.0, 0.0])
    elif major_to == "y":
        t_major = np.array([0.0, 1.0, 0.0])
        t_mid = np.array([0.0, 0.0, 1.0])
        t_minor = np.array([1.0, 0.0, 0.0])
    else:
        t_major = np.array([1.0, 0.0, 0.0])
        t_mid = np.array([0.0, 0.0, 1.0])
        t_minor = np.array([0.0, 1.0, 0.0])

    T = np.column_stack([t_major, t_mid, t_minor])

    # Rotation R should satisfy: R @ V = T  =>  R = T @ V^T
    R = T @ V.T

    # Ensure right-handed rotation (determinant positive)
    if np.linalg.det(R) < 0:
        # Flip minor axis in T and recompute
        T[:, 2] *= -1
        R = T @ V.T

    # Apply rotation about centroid
    rotated = (R @ (verts - centroid).T).T + centroid
    mesh.vertices = o3d.utility.Vector3dVector(rotated)

    # Rotate normals if present
    try:
        if mesh.has_vertex_normals():
            normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
            normals_rot = (R @ normals.T).T
            mesh.vertex_normals = o3d.utility.Vector3dVector(normals_rot)
    except Exception:
        pass

    if return_matrix:
        return R, centroid
    return None


def apply_rotation_to_mesh(mesh: o3d.geometry.TriangleMesh, R: np.ndarray, centroid: np.ndarray):
    """Apply rotation R about centroid to mesh vertices and normals (in-place)."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    rotated = (R @ (verts - centroid).T).T + centroid
    mesh.vertices = o3d.utility.Vector3dVector(rotated)
    try:
        if mesh.has_vertex_normals():
            normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
            normals_rot = (R @ normals.T).T
            mesh.vertex_normals = o3d.utility.Vector3dVector(normals_rot)
    except Exception:
        pass


def _compute_camera_centers(
    mesh: o3d.geometry.TriangleMesh,
    num_views: int,
    args: argparse.Namespace,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    bbox = mesh.get_axis_aligned_bounding_box()
    bbox_min = np.asarray(bbox.min_bound)
    bbox_max = np.asarray(bbox.max_bound)
    center = (bbox_min + bbox_max) * 0.5
    extent = np.linalg.norm(bbox_max - bbox_min)

    if getattr(args, 'auto_camera_radius', False):
        # Compute the smallest camera radius so that every mesh vertex projects
        # inside the image from every possible viewing direction.
        # The bounding sphere radius gives the worst-case angular extent;
        # we need  radius > bounding_radius / sin(half_fov_min)  so that
        # all vertices fit within the narrower FOV dimension.
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        bounding_radius = np.max(np.linalg.norm(vertices - center, axis=1))
        half_fov_v = math.radians(args.vertical_fov / 2.0)
        aspect = args.image_width / args.image_height
        half_fov_h = math.atan(math.tan(half_fov_v) * aspect)
        min_half_fov = min(half_fov_v, half_fov_h)
        radius = bounding_radius / math.sin(min_half_fov)
        print(f"[Auto radius] bounding_radius={bounding_radius:.3f}, "
              f"FOV_v={args.vertical_fov:.1f}\u00b0, aspect={aspect:.2f} "
              f"=> camera_radius={radius:.3f}")
    elif args.camera_radius is not None:
        radius = args.camera_radius
    else:
        radius = extent * args.orbit_radius_scale

    if args.camera_distribution == "uniform_sphere":
        directions = _fibonacci_sphere(num_views)
        rot = _random_rotation_matrix(seed)
        directions = directions @ rot.T
        centers = center[None, :] + radius * directions
    elif args.camera_distribution == "surface_bubble":
        # Surface-bubble cameras live on a smoothed offset of the mesh and
        # always look inward. They produce dense, near-frontal coverage at
        # constant standoff (constant ~zoom across views), with small adjacent
        # baselines that play nicely with NCC / multi-view photometric losses.
        # See ``_compute_surface_bubble_centers`` for the algorithm.
        centers, targets = _compute_surface_bubble_centers(mesh, num_views, args, seed)
        # Optional close-up second ring: places `bubble_second_num_views`
        # extra cameras at `bubble_second_radius_scale` x the main bubble
        # radius, each looking at its closest surface patch (per-camera
        # local target instead of the global centroid). Designed to add
        # detailed coverage of off-centre thin/concave features (e.g.
        # centaur tail, cat ear) where the main far-ring rarely places a
        # camera frontally.
        if getattr(args, 'bubble_second_ring', False):
            n2 = int(getattr(args, 'bubble_second_num_views', 50) or 0)
            scale2 = float(getattr(args, 'bubble_second_radius_scale', 0.4) or 0.0)
            if n2 > 0 and scale2 > 0.0:
                centers2, targets2 = _compute_second_bubble_centers(
                    mesh, n2, args, seed + 1,
                    radius_scale=scale2,
                )
                if len(centers2) > 0:
                    centers = np.concatenate([centers, centers2], axis=0)
                    targets = np.concatenate([targets, targets2], axis=0)
        # Targets array length already matches centers; skip the
        # repeat-centroid step below.
        return centers, targets
    else:
        if getattr(args, 'camera_distribution', 'orbit') == 'n_circles':
            # N concentric circular orbits at different elevation angles
            # Expected arg: args.circle_elevations as comma-separated degrees, e.g. "25,55,85"
            elevs_arg = getattr(args, 'circle_elevations', None)
            if elevs_arg is None:
                raise ValueError("camera_distribution='n_circles' requires --circle_elevations")
            parts = [p.strip() for p in str(elevs_arg).split(',') if p.strip()]
            if len(parts) < 2:
                raise ValueError("--circle_elevations expects at least two comma-separated elevation degrees, e.g. '25,55,85'")
            n_circles = len(parts)
            elev_rads = [math.radians(float(p)) for p in parts]

            # Split views as evenly as possible across circles
            base_n = num_views // n_circles
            remainder = num_views % n_circles
            views_per_circle = [base_n + (1 if i < remainder else 0) for i in range(n_circles)]

            centers_list = []
            for ci, (elev, nv) in enumerate(zip(elev_rads, views_per_circle)):
                theta = np.linspace(0, 2 * math.pi, nv, endpoint=False)
                for angle in theta:
                    cx = center[0] + radius * math.cos(angle) * math.sin(elev)
                    cy = center[1] + radius * math.sin(angle) * math.sin(elev)
                    cz = center[2] + radius * math.cos(elev)
                    centers_list.append([cx, cy, cz])

            centers = np.asarray(centers_list)
        else:
            theta = np.linspace(0, 2 * math.pi, num_views, endpoint=False)
            rng = np.random.default_rng(seed)
            rng.shuffle(theta)
            elevation = math.radians(args.elevation_deg)
            centers = []
            for angle in theta:
                x = center[0] + radius * math.cos(angle) * math.sin(elevation)
                y = center[1] + radius * math.sin(angle) * math.sin(elevation)
                z = center[2] + radius * math.cos(elevation)
                centers.append([x, y, z])
            centers = np.asarray(centers)

    # Ensure targets array length matches the actual number of centers
    n_centers = centers.shape[0]
    targets = np.repeat(center[None, :], n_centers, axis=0)
    return centers, targets


def _compute_visibility_from_cameras(
    mesh: o3d.geometry.TriangleMesh,
    camera_centers: np.ndarray,
    half_fov_v: float,
    half_fov_h: float,
) -> np.ndarray:
    """Return a boolean array of length len(mesh.vertices) where True means the
    vertex is visible from at least one of ``camera_centers`` (i.e., the first
    ray-mesh hit from the camera in the direction of the vertex is at the
    vertex itself, AND the vertex projects inside the camera FOV).

    The cameras are assumed to all look at the mesh AABB centre (matches
    ``_compute_camera_centers`` behaviour).
    """
    V = np.asarray(mesh.vertices, dtype=np.float64)
    if len(V) == 0:
        return np.zeros(0, dtype=bool)
    bbox = mesh.get_axis_aligned_bounding_box()
    target = (np.asarray(bbox.min_bound) + np.asarray(bbox.max_bound)) * 0.5

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    visible = np.zeros(len(V), dtype=bool)
    tan_h = math.tan(half_fov_h)
    tan_v = math.tan(half_fov_v)
    for C in np.asarray(camera_centers, dtype=np.float64):
        d = target - C
        nrm = np.linalg.norm(d)
        if nrm < 1e-9:
            continue
        forward = d / nrm
        world_up = np.array([0.0, 1.0, 0.0])
        if abs(np.dot(forward, world_up)) > 0.999:
            world_up = np.array([1.0, 0.0, 0.0])
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right) + 1e-12
        up = np.cross(right, forward)

        diff = V - C[None, :]
        z_cam = diff @ forward
        x_cam = diff @ right
        y_cam = diff @ up
        in_fov = (z_cam > 1e-6) & \
                 (np.abs(x_cam) <= tan_h * z_cam) & \
                 (np.abs(y_cam) <= tan_v * z_cam)
        if not in_fov.any():
            continue

        dists = np.linalg.norm(diff, axis=1)
        dirs = diff / np.maximum(dists[:, None], 1e-9)
        rays = np.concatenate(
            [np.broadcast_to(C[None, :], (len(V), 3)), dirs], axis=1
        ).astype(np.float32)
        ans = scene.cast_rays(o3d.core.Tensor(rays))
        t_hit = ans['t_hit'].numpy()
        not_occluded = np.abs(t_hit - dists) < 0.01 * dists + 1e-3
        visible |= (in_fov & not_occluded)
    return visible



def _greedy_path_order(points: np.ndarray, start: int = 0) -> np.ndarray:
    """Greedy nearest-neighbour ordering (open-loop TSP heuristic) over
    ``points`` starting from index ``start``. Returns the visit order.

    Used to sequence ``surface_bubble`` cameras so that adjacent indices are
    spatial neighbours, which mimics smoothly-moving photogrammetry rigs and
    helps the multi-view loss find good neighbour pairs without blowing the
    NCC patch-warp baseline budget.
    """
    n = len(points)
    if n <= 1:
        return np.arange(n)
    order = np.empty(n, dtype=np.int64)
    visited = np.zeros(n, dtype=bool)
    order[0] = start
    visited[start] = True
    last = points[start]
    for k in range(1, n):
        # Distance from the most recently visited point to every point;
        # mask out everything we've already visited so they can't win
        # argmin. (Tracking minimum across ALL visited points is wrong
        # for NN-TSP — it makes argmin keep returning the closest
        # unvisited neighbour of any past pick, which collapses the
        # path back into the starting cluster.)
        d2 = np.sum((points - last[None, :]) ** 2, axis=1)
        d2[visited] = np.inf
        nxt = int(np.argmin(d2))
        order[k] = nxt
        visited[nxt] = True
        last = points[nxt]
    return order


def _compute_surface_bubble_centers(
    mesh: o3d.geometry.TriangleMesh,
    num_views: int,
    args: argparse.Namespace,
    seed: int,
    radius_scale: float = 1.0,
    target_mode: str = "centroid",
) -> Tuple[np.ndarray, np.ndarray]:
    """Place ``num_views`` cameras on a smoothed offset 'bubble' around the
    mesh; each camera looks inward at the closest visible surface patch.

    Algorithm
    ---------
    1. **Smoothed blob**. A copy of the mesh is heavily smoothed via Taubin's
       λ/μ filter (volume-preserving low-pass on the mesh Laplacian, see
       Taubin 1995). This rounds out cavities so the offset surface no
       longer self-intersects in concavities. Smoothing is done on a copy;
       the original mesh is untouched.
    2. **Inflate along normals**. Each smoothed vertex is moved outward
       along its (smoothed) vertex normal by a constant ``standoff``
       distance, producing the bubble vertex set. Standoff is expressed
       as a fraction of the mesh AABB diagonal — same fraction across all
       shapes guarantees comparable framing / scale of the rendered patch.
    3. **Farthest-point thinning**. The bubble vertex set is FPS-thinned to
       ``num_views`` positions for spatial uniformity (key for matching the
       known-good "smooth COLMAP tour" sampling pattern).
    4. **Inward look-at with safety raycast**. For each chosen bubble vertex
       the camera looks back along ``-smoothed_normal``. We cast that ray
       against the *original* mesh; the hit point becomes the camera target
       (so the picture is centred on real, not smoothed, geometry). If the
       ray misses (extremely flat region or numeric edge case) we fall back
       to the nearest mesh vertex. Cameras whose target ends up inside the
       mesh's AABB but the eye sits inside the mesh occupancy field are
       discarded as a safety net.
    5. **Path ordering**. Cameras are reordered with a greedy nearest-
       neighbour TSP heuristic so adjacent indices in the output are spatial
       neighbours, which improves multi-view neighbour selection downstream.

    Why this matches good COLMAP data
    ---------------------------------
    Real photogrammetry datasets typically have many overlapping near-
    frontal views taken at roughly constant distance from the subject (the
    photographer keeps the object framed in the viewfinder). Both
    properties are achieved here by construction:
      - Constant standoff ⇒ constant zoom / scale ⇒ photometric and
        scale-invariant losses see consistent inputs across views.
      - Adjacent bubble vertices ⇒ small baselines ⇒ NCC patch warps stay
        in their valid regime (``baseline / depth < ~0.1``).
      - The bubble naturally bends *into* concavities (because the smoothed
        normals point outward from the smoothed surface), giving cameras
        that look directly into the cavities — the same coverage the
        previous probe mechanism provided, but as a single, uniform sampling
        rather than a hand-bolted second pass.

    Args:
        mesh: Original (non-smoothed) triangle mesh.
        num_views: Target number of cameras.
        args: Argparse namespace; reads
              ``--bubble_standoff_factor`` (default 0.25, fraction of bbox
              diagonal),
              ``--bubble_smoothing_iters`` (default 80),
              ``--bubble_smoothing_lambda`` (default 0.5),
              ``--bubble_smoothing_mu`` (default -0.53).
        seed: RNG seed (FPS picks the first index deterministically).

    Returns:
        ``(centers, targets)`` arrays of shape ``(N, 3)`` where N <= num_views.
    """
    bbox = mesh.get_axis_aligned_bounding_box()
    diag = float(np.linalg.norm(np.asarray(bbox.max_bound) - np.asarray(bbox.min_bound)))
    if diag < 1e-9:
        raise ValueError("surface_bubble: mesh bounding box has zero diagonal")

    # Compute mesh centre and tight bounding sphere radius around it. We
    # use the AABB midpoint (not the vertex mean) so the *visual* centre
    # of the shape lands at the frame centre — the vertex mean is biased
    # toward dense regions (e.g. a gorilla's torso) and produces visibly
    # off-centred framing.
    mesh_v_all = np.asarray(mesh.vertices, dtype=np.float64)
    centroid = 0.5 * (np.asarray(bbox.max_bound) + np.asarray(bbox.min_bound))
    R_bound = float(np.linalg.norm(mesh_v_all - centroid, axis=1).max())

    # FOV-aware standoff: place each camera at distance ``D`` from centroid
    # such that the bounding sphere of radius R fills ``fill_fraction`` of
    # the smaller image dimension at the given vertical FOV.
    #     D = R / (fill_fraction * tan(half_vfov))
    vfov_deg = float(getattr(args, 'vertical_fov', 45.0) or 45.0)
    fill_fraction = float(getattr(args, 'bubble_fill_fraction', 0.7) or 0.7)
    fill_fraction = max(0.1, min(fill_fraction, 0.95))
    half_vfov = math.radians(vfov_deg) * 0.5
    sphere_radius = R_bound / (fill_fraction * math.tan(half_vfov))
    # Optional uniform scale of the camera distance (used by the close-up
    # second bubble ring, which sits at e.g. 0.4 x the main ring radius).
    sphere_radius *= max(1e-6, radius_scale)
    standoff = sphere_radius  # legacy variable name kept for prints/checks

    # Legacy override: if a user explicitly sets a positive standoff factor
    # AND turns off auto FOV fitting via fill_fraction <= 0, use the old
    # surface-offset placement. Default behaviour is the FOV-fitted sphere.
    standoff_factor = float(getattr(args, 'bubble_standoff_factor', 0.0) or 0.0)
    smooth_iters = int(getattr(args, 'bubble_smoothing_iters', 5) or 0)
    lam = float(getattr(args, 'bubble_smoothing_lambda', 0.5))
    mu = float(getattr(args, 'bubble_smoothing_mu', -0.53))

    # ------------------------------------------------------------------
    # 1. Smoothed blob (Taubin filter on a fresh copy).
    # ------------------------------------------------------------------
    blob = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.triangles)),
    )
    if smooth_iters > 0:
        try:
            blob = blob.filter_smooth_taubin(
                number_of_iterations=smooth_iters,
                lambda_filter=lam,
                mu=mu,
            )
        except TypeError:
            # Older Open3D builds use a different keyword name.
            blob = blob.filter_smooth_taubin(
                number_of_iterations=smooth_iters,
            )
    blob.compute_vertex_normals()
    blob_v = np.asarray(blob.vertices, dtype=np.float64)
    blob_n = np.asarray(blob.vertex_normals, dtype=np.float64)

    # Robustness: Open3D's Taubin filter occasionally produces NaN vertices
    # on meshes with non-manifold edges or isolated vertices, and any vertex
    # whose smoothed normal collapses to zero length yields a degenerate
    # camera direction. Mask those out BEFORE FPS so the thinning step does
    # not pick (and duplicate) NaN/degenerate seeds.
    n_len = np.linalg.norm(blob_n, axis=1)
    finite_v = np.all(np.isfinite(blob_v), axis=1)
    finite_n = np.all(np.isfinite(blob_n), axis=1) & (n_len > 1e-9)
    valid = finite_v & finite_n
    n_invalid = int((~valid).sum())
    if n_invalid:
        print(
            f"[surface_bubble] dropped {n_invalid}/{len(blob_v)} smoothed vertices "
            f"with NaN/inf coords or zero-length normals"
        )
    if not valid.any():
        # Smoothing failed wholesale (shouldn't happen for clean meshes);
        # fall back to the original mesh's vertex normals.
        print("[surface_bubble] all smoothed vertices invalid — falling back to original mesh normals")
        blob_v = np.asarray(mesh.vertices, dtype=np.float64)
        m2 = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(blob_v),
            o3d.utility.Vector3iVector(np.asarray(mesh.triangles)),
        )
        m2.compute_vertex_normals()
        blob_n = np.asarray(m2.vertex_normals, dtype=np.float64)
        n_len = np.linalg.norm(blob_n, axis=1)
        valid = np.all(np.isfinite(blob_v), axis=1) & (n_len > 1e-9)
    blob_v = blob_v[valid]
    blob_n = blob_n[valid]
    n_len = n_len[valid]
    blob_n = blob_n / n_len[:, None]

    # Sanity check: if Taubin over-smoothed and collapsed the mesh into a
    # small region (bbox shrunk to <40% of the original), the bubble built
    # on top of it would be tiny and centered on a single point. Fall back
    # to the original mesh's vertices/normals in that case.
    blob_bb = blob_v.max(axis=0) - blob_v.min(axis=0)
    orig_bb = np.asarray(bbox.max_bound) - np.asarray(bbox.min_bound)
    shrink_ratio = float(np.linalg.norm(blob_bb) / max(np.linalg.norm(orig_bb), 1e-9))
    if shrink_ratio < 0.4:
        print(
            f"[surface_bubble] Taubin smoothing collapsed bbox "
            f"(ratio={shrink_ratio:.3f}); falling back to original mesh normals"
        )
        blob_v = np.asarray(mesh.vertices, dtype=np.float64)
        m2 = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(blob_v),
            o3d.utility.Vector3iVector(np.asarray(mesh.triangles)),
        )
        m2.compute_vertex_normals()
        blob_n = np.asarray(m2.vertex_normals, dtype=np.float64)
        n_len = np.linalg.norm(blob_n, axis=1)
        valid = np.all(np.isfinite(blob_v), axis=1) & (n_len > 1e-9)
        blob_v = blob_v[valid]
        blob_n = blob_n[valid] / n_len[valid][:, None]

    # ------------------------------------------------------------------
    # 2. Camera positions on an FOV-fitted sphere around the centroid.
    #    Direction of each camera is taken from a smoothed-mesh vertex
    #    normal so the angular distribution still benefits from the mesh
    #    structure, but the *distance* is constant and chosen so that the
    #    bounding sphere subtends the configured fill fraction of frame.
    # ------------------------------------------------------------------
    if standoff_factor > 0.0:
        # Legacy mode: surface-offset placement (kept for backwards-compat
        # with older configs / tests that explicitly set the factor).
        bubble_v = blob_v + blob_n * (standoff_factor * diag * radius_scale)
    else:
        bubble_v = centroid[None, :] + blob_n * sphere_radius
    look_dirs = -blob_n  # cameras look inward toward the centroid

    # ------------------------------------------------------------------
    # 3. Farthest-point thinning to ``num_views`` cameras.
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    N = len(bubble_v)
    if N == 0:
        raise ValueError("surface_bubble: smoothed mesh has no vertices")
    if num_views >= N:
        sel = np.arange(N)
    else:
        first = int(rng.integers(0, N))
        picks = [first]
        d2 = np.sum((bubble_v - bubble_v[first][None, :]) ** 2, axis=1)
        d2[first] = -1.0
        for _ in range(num_views - 1):
            nxt = int(np.argmax(d2))
            picks.append(nxt)
            new_d2 = np.sum((bubble_v - bubble_v[nxt][None, :]) ** 2, axis=1)
            d2 = np.minimum(d2, new_d2)
            d2[nxt] = -1.0
        sel = np.asarray(picks, dtype=np.int64)

    centers = bubble_v[sel]
    sel_look_dirs = look_dirs[sel]

    # ------------------------------------------------------------------
    # 4. Build raycasting scene (used for occupancy + optional local target).
    # ------------------------------------------------------------------
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    if target_mode == 'local':
        # Per-camera local target: cast a ray from the camera position
        # along the inward normal; the first hit on the ORIGINAL mesh
        # becomes the target. (The dedicated second-ring helper uses a
        # shrunk-mesh target instead -- see ``_compute_second_bubble_centers``.)
        ray_origins = centers.astype(np.float32)
        ray_dirs = sel_look_dirs.astype(np.float32)
        rays = np.concatenate([ray_origins, ray_dirs], axis=1)
        hits = scene.cast_rays(o3d.core.Tensor(rays))
        t_hit = hits['t_hit'].numpy()
        finite = np.isfinite(t_hit) & (t_hit > 0)
        targets = np.where(
            finite[:, None],
            ray_origins + ray_dirs * t_hit[:, None],
            centroid[None, :].astype(np.float32),
        ).astype(np.float64)
    else:
        # All cameras look at the mesh centroid → subject is always centred in
        # the frame regardless of the local surface direction. This is what
        # photographers do when capturing a COLMAP dataset (they keep the
        # subject in the viewfinder), and it eliminates the off-centre /
        # cropped-edge framing you get when targeting a single surface hit.
        targets = np.broadcast_to(centroid[None, :], centers.shape).copy()

    # ------------------------------------------------------------------
    # 4b. Safety filtering against the ORIGINAL mesh (drop rare cameras
    #     that ended up inside the mesh, or whose look direction is
    #     degenerate).
    # ------------------------------------------------------------------
    # Drop cameras whose eye sits inside the mesh (occupancy ≥ 0.5). This
    # only happens for very thin standoffs against very concave geometry;
    # we keep it as a safety net.
    occ = scene.compute_occupancy(o3d.core.Tensor(centers.astype(np.float32))).numpy()
    keep = occ < 0.5
    # Also drop cameras whose target is degenerate (eye≈target → zero forward
    # direction → look_at returns NaN). This happens for vertices with zero
    # smoothed normals (degenerate triangles) or where the inward raycast
    # hit at t≈0.
    fwd_len = np.linalg.norm(targets - centers, axis=1)
    nonzero_fwd = fwd_len > max(1e-6, 1e-4 * standoff)
    n_zero_fwd = int((~nonzero_fwd).sum())
    if n_zero_fwd:
        print(f"[surface_bubble] dropped {n_zero_fwd} cameras with degenerate look direction")
    keep &= nonzero_fwd
    n_dropped = int((~keep).sum())
    if n_dropped:
        print(f"[surface_bubble] dropped {n_dropped}/{len(centers)} cameras total (inside-mesh + degenerate)")
    centers = centers[keep]
    targets = targets[keep]

    # ------------------------------------------------------------------
    # 5. Path ordering for smooth adjacent-camera neighbourhoods.
    # ------------------------------------------------------------------
    if len(centers) >= 2:
        order = _greedy_path_order(centers, start=0)
        centers = centers[order]
        targets = targets[order]

    print(
        f"[surface_bubble] R_bound={R_bound:.3f}, vfov={vfov_deg:.1f}°, "
        f"fill={fill_fraction:.2f}, scale={radius_scale:.2f}, target={target_mode} → "
        f"sphere_radius={sphere_radius:.3f} "
        f"(legacy_factor={standoff_factor:.2f}, smoothing iters={smooth_iters}), "
        f"kept {len(centers)}/{num_views} cameras"
    )
    return centers, targets


def _compute_second_bubble_centers(
    mesh: o3d.geometry.TriangleMesh,
    num_views: int,
    args: argparse.Namespace,
    seed: int,
    radius_scale: float = 0.4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Place ``num_views`` close-up cameras for the second bubble ring.

    Pipeline (Option A — pure normal flow on the cleaned mesh):

    1. **Cleanup**: clean the butterfly mesh (remove duplicate /
       degenerate / unreferenced geometry). Camera-placement only; the
       renderer still rasterises the untouched original mesh.
    2. **Optional rounding (Option D, default OFF)**: with
       ``--bubble_round_iters > 0`` we run mean-curvature flow on a
       cheap decimated proxy and transfer per-vertex offsets back by NN.
       Empirically this perturbs full-mesh vertex positions enough to
       scramble local normals and HURTS shell quality, so it is OFF by
       default. Set ``--bubble_round_iters > 0`` to opt back in.
    3. **Build the EXPANDED shell** (where cameras live): vertex normals
       are computed ONCE on the (optionally-rounded) base mesh and every
       vertex is offset outward linearly by
       ``radius_scale * R_bound * --bubble_normal_flow_iters``.
    4. **Build the SHRUNK shell** (where look-at targets live):
       symmetric inward offset along the same normals.
    5. **Selection**: pick ``num_views`` *vertex indices* by FPS on the
       cleaned-mesh vertex positions for uniform angular coverage.
    6. **Raycast normals through both shells**: for each picked vertex
       we cast its (rounded-base) normal outward to find the camera
       position (first hit on the expanded shell) and inward to find
       the look-at target (first hit on the shrunk shell).
    7. **Safety**: drop cameras that ended up inside the cleaned mesh
       or whose forward direction collapsed.

    Look directions still use the LIGHTLY-smoothed Taubin blob normals
    (``--bubble_smoothing_iters``, default 2) — same as the main ring.

    Returns ``(centers, targets)`` arrays of shape ``(N, 3)`` with
    ``N <= num_views``.
    """
    # ------------------------------------------------------------------
    # 1. Clean the butterfly mesh (camera-placement copy only). Removes
    #    the duplicate vertices and zero-area triangles that otherwise
    #    poison the umbrella Laplacian with 0/0 NaNs.
    # ------------------------------------------------------------------
    cleaned = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(mesh.vertices)),
        o3d.utility.Vector3iVector(np.asarray(mesh.triangles)),
    )
    n_v_before = len(cleaned.vertices)
    n_t_before = len(cleaned.triangles)
    cleaned.remove_duplicated_vertices()
    cleaned.remove_degenerate_triangles()
    cleaned.remove_duplicated_triangles()
    cleaned.remove_unreferenced_vertices()
    n_v_after = len(cleaned.vertices)
    n_t_after = len(cleaned.triangles)
    if n_v_after != n_v_before or n_t_after != n_t_before:
        print(f"[second_bubble] cleaned mesh: "
              f"verts {n_v_before}→{n_v_after}, tris {n_t_before}→{n_t_after}")

    bbox = cleaned.get_axis_aligned_bounding_box()
    diag = float(np.linalg.norm(np.asarray(bbox.max_bound) - np.asarray(bbox.min_bound)))
    if diag < 1e-9:
        raise ValueError("second_bubble: mesh bounding box has zero diagonal")
    centroid = 0.5 * (np.asarray(bbox.max_bound) + np.asarray(bbox.min_bound))
    cleaned_v = np.asarray(cleaned.vertices, dtype=np.float64)
    R_bound = float(np.linalg.norm(cleaned_v - centroid, axis=1).max())

    lam = float(getattr(args, 'bubble_smoothing_lambda', 0.5))
    mu = float(getattr(args, 'bubble_smoothing_mu', -0.53))

    # ------------------------------------------------------------------
    # 2. Lightly-smoothed blob → look-direction normals (same as main ring).
    # ------------------------------------------------------------------
    smooth_iters = int(getattr(args, 'bubble_smoothing_iters', 2) or 0)
    blob = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(cleaned_v),
        o3d.utility.Vector3iVector(np.asarray(cleaned.triangles)),
    )
    if smooth_iters > 0:
        try:
            blob = blob.filter_smooth_taubin(
                number_of_iterations=smooth_iters, lambda_filter=lam, mu=mu,
            )
        except TypeError:
            blob = blob.filter_smooth_taubin(number_of_iterations=smooth_iters)
        bv = np.asarray(blob.vertices, dtype=np.float64)
        bad = ~np.all(np.isfinite(bv), axis=1)
        if bad.any():
            bv[bad] = cleaned_v[bad]
            blob.vertices = o3d.utility.Vector3dVector(bv)
            print(f"[second_bubble] repaired {int(bad.sum())}/{len(bv)} "
                  f"NaN vertices in blob mesh")
    blob.compute_vertex_normals()
    blob_n_full = np.asarray(blob.vertex_normals, dtype=np.float64)
    n_len = np.linalg.norm(blob_n_full, axis=1)
    bad_n = ~np.isfinite(n_len) | (n_len < 1e-9)
    if bad_n.any():
        # Fallback: use radial direction from centroid for any degenerate normal.
        radial = cleaned_v - centroid[None, :]
        rl = np.linalg.norm(radial, axis=1)
        rl = np.where(rl > 1e-9, rl, 1.0)
        blob_n_full[bad_n] = radial[bad_n] / rl[bad_n, None]
        n_len = np.linalg.norm(blob_n_full, axis=1)
    blob_n_full = blob_n_full / np.maximum(n_len, 1e-9)[:, None]

    # ------------------------------------------------------------------
    # 3. Build a ROUNDED base for the shells (Option D, opt-in).
    #    Decimate to a coarse proxy and run cotangent-Laplacian (implicit
    #    mean-curvature flow) on it for ``--bubble_round_iters`` steps.
    #    Per-vertex offsets are then transferred back to the full mesh by
    #    nearest neighbour. Cotangent weights respect triangle shape and
    #    so round concavities much more cleanly than uniform Taubin on
    #    the anisotropic butterfly tessellation.
    # ------------------------------------------------------------------
    round_iters = int(getattr(args, 'bubble_round_iters', 0) or 0)
    proxy_tris = int(getattr(args, 'bubble_round_proxy_tris', 60000) or 0)
    rounded_v = cleaned_v.copy()
    if round_iters > 0 and proxy_tris > 0 and len(cleaned.triangles) > proxy_tris:
        try:
            import igl
            from scipy.spatial import cKDTree
            from scipy.sparse import diags as _sp_diags
            from scipy.sparse.linalg import spsolve as _spsolve
            proxy = cleaned.simplify_quadric_decimation(
                target_number_of_triangles=proxy_tris,
            )
            pv0 = np.asarray(proxy.vertices, dtype=np.float64)
            pf = np.asarray(proxy.triangles, dtype=np.int32)
            # Implicit cotangent mean-curvature flow:
            #   (M - dt * L) V_new = M V_old
            # dt is scaled by the squared average edge length so it is
            # dimensionally consistent with the cotmatrix.
            avg_e = float(igl.avg_edge_length(pv0, pf))
            dt = max(1e-12, avg_e * avg_e)
            L_p = igl.cotmatrix(pv0, pf)
            pv1 = pv0.copy()
            for _ in range(round_iters):
                M_p = igl.massmatrix(pv1, pf, igl.MASSMATRIX_TYPE_VORONOI)
                A = (M_p - dt * L_p).tocsc()
                rhs = M_p @ pv1
                pv1 = np.column_stack([_spsolve(A, rhs[:, k]) for k in range(3)])
            bad = ~np.all(np.isfinite(pv1), axis=1)
            if bad.any():
                pv1[bad] = pv0[bad]
            tree = cKDTree(pv0)
            _, nn_idx = tree.query(cleaned_v, k=1)
            offset = pv1[nn_idx] - pv0[nn_idx]
            rounded_v = cleaned_v + offset
            print(f"[second_bubble] cotan rounding (proxy {len(pv0)} v, "
                  f"{round_iters} implicit MCF iters): mean offset "
                  f"{float(np.linalg.norm(offset, axis=1).mean()):.3f} "
                  f"({100*float(np.linalg.norm(offset, axis=1).mean())/R_bound:.1f}% of R)")
        except (ImportError, RuntimeError, Exception) as exc:  # noqa: BLE001
            print(f"[second_bubble] cotan rounding failed ({exc!r}); "
                  f"using cleaned mesh as rounded base")
            rounded_v = cleaned_v.copy()

    # ------------------------------------------------------------------
    # 4. Vertex normals on the (optionally-rounded) base — AREA-WEIGHTED
    #    via libigl. Area-weighted normals are dramatically more stable
    #    than Open3D's uniform vertex_normals on anisotropic meshes (the
    #    butterfly tessellation has highly irregular triangle aspect
    #    ratios near thin features). Empirically this alone lifts the
    #    cam-target p10 from ~0.07 to ~4 on gorilla8 (with scale=0.05).
    # ------------------------------------------------------------------
    tris_arr = np.asarray(cleaned.triangles, dtype=np.int32)
    try:
        import igl
        N_true = igl.per_vertex_normals(
            rounded_v, tris_arr,
            weighting=igl.PER_VERTEX_NORMALS_WEIGHTING_TYPE_AREA,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[second_bubble] igl normals failed ({exc!r}); "
              f"falling back to Open3D uniform normals")
        rounded_legacy_tmp = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(rounded_v),
            o3d.utility.Vector3iVector(tris_arr),
        )
        rounded_legacy_tmp.compute_vertex_normals()
        N_true = np.asarray(rounded_legacy_tmp.vertex_normals, dtype=np.float64)
    nl = np.linalg.norm(N_true, axis=1)
    bad_n = ~np.isfinite(nl) | (nl < 1e-9)
    if bad_n.any():
        N_true[bad_n] = blob_n_full[bad_n]
        nl = np.linalg.norm(N_true, axis=1)
    N_true = N_true / np.maximum(nl, 1e-9)[:, None]
    flip = (N_true * blob_n_full).sum(axis=1) < 0.0
    if flip.any():
        N_true[flip] = -N_true[flip]

    # ------------------------------------------------------------------
    # 5. Build EXPANDED and SHRUNK shells via fixed-direction offset
    #    along the TRUE per-vertex normal. Total offset =
    #    ``radius_scale * R_bound * --bubble_normal_flow_iters``.
    # ------------------------------------------------------------------
    nf_iters = int(getattr(args, 'bubble_normal_flow_iters', 1) or 1)
    step_size = max(1e-6, radius_scale) * R_bound
    total_step = step_size * max(1, nf_iters)
    expanded_v = rounded_v + N_true * total_step
    shrunk_v = rounded_v - N_true * total_step

    expanded_legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(expanded_v),
        o3d.utility.Vector3iVector(tris_arr),
    )
    target_mesh_legacy = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(shrunk_v),
        o3d.utility.Vector3iVector(tris_arr),
    )

    # ------------------------------------------------------------------
    # 6. Cotangent-Laplacian normal smoothing for the RAYCAST direction.
    #    Shells are extruded along the TRUE normals (above) so they
    #    remain a faithful offset surface. The DIRECTION cast from each
    #    anchor, however, is gently smoothed: this lets rays from
    #    anchors deep in concavities point through the gap opening
    #    rather than into a neighbouring finger / limb. Uses cotangent-
    #    weighted Laplacian via libigl + diagonal Voronoi mass.
    # ------------------------------------------------------------------
    nsm_iters = int(getattr(args, 'bubble_normal_smoothing_iters', 1) or 0)
    nsm_alpha = float(getattr(args, 'bubble_normal_smoothing_alpha', 0.5))
    N_ray = N_true.copy()
    if nsm_iters > 0:
        try:
            import igl
            from scipy.sparse import diags as _sp_diags
            L_full = igl.cotmatrix(rounded_v, tris_arr)
            M_full = igl.massmatrix(
                rounded_v, tris_arr, igl.MASSMATRIX_TYPE_VORONOI,
            )
            Mdiag = np.asarray(M_full.diagonal(), dtype=np.float64)
            Minv = _sp_diags(1.0 / np.maximum(Mdiag, 1e-12))
            for _ in range(nsm_iters):
                delta = Minv @ (L_full @ N_ray)
                N_ray = N_ray + nsm_alpha * delta
                ln = np.linalg.norm(N_ray, axis=1)
                bad = ~np.isfinite(ln) | (ln < 1e-12)
                if bad.any():
                    N_ray[bad] = N_true[bad]
                    ln = np.linalg.norm(N_ray, axis=1)
                N_ray = N_ray / np.maximum(ln, 1e-12)[:, None]
            # Keep smoothed normals on the same hemisphere as N_true
            flip2 = (N_ray * N_true).sum(axis=1) < 0.0
            if flip2.any():
                N_ray[flip2] = -N_ray[flip2]
        except Exception as exc:  # noqa: BLE001
            print(f"[second_bubble] cotan normal smoothing failed "
                  f"({exc!r}); raycasting with true normals")
            N_ray = N_true.copy()

    # ------------------------------------------------------------------
    # 7. FPS-pick num_views vertex indices on the cleaned mesh.
    # ------------------------------------------------------------------
    rng = np.random.default_rng(seed)
    n_v = len(cleaned_v)
    if num_views >= n_v:
        sel = np.arange(n_v)
    else:
        first = int(rng.integers(0, n_v))
        picks = [first]
        d2 = np.sum((cleaned_v - cleaned_v[first][None, :]) ** 2, axis=1)
        d2[first] = -1.0
        for _ in range(num_views - 1):
            nxt = int(np.argmax(d2))
            picks.append(nxt)
            d2 = np.minimum(d2, np.sum((cleaned_v - cleaned_v[nxt][None, :]) ** 2, axis=1))
            d2[nxt] = -1.0
        sel = np.asarray(picks, dtype=np.int64)

    anchors = cleaned_v[sel]
    out_n = N_ray[sel]
    fallback_n = N_true[sel]

    # ------------------------------------------------------------------
    # 8. Raycast: cast smoothed-normal direction outward → camera
    #    (first hit on expanded shell); inward → look-at target (first
    #    hit on shrunk shell). For any anchor whose smoothed-direction
    #    ray misses one of the shells (rays through concavity openings
    #    can miss the offset surface entirely), retry that anchor with
    #    the TRUE normal as the raycast direction.
    # ------------------------------------------------------------------
    eps = 1e-4 * R_bound

    def _cast(dirs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ro = (anchors + dirs * eps).astype(np.float32)
        ri = (anchors - dirs * eps).astype(np.float32)
        rays_o = np.concatenate([ro, dirs.astype(np.float32)], axis=1)
        rays_i = np.concatenate([ri, (-dirs).astype(np.float32)], axis=1)
        t_o = expanded_scene.cast_rays(o3d.core.Tensor(rays_o))['t_hit'].numpy()
        t_i = target_scene.cast_rays(o3d.core.Tensor(rays_i))['t_hit'].numpy()
        return t_o, t_i

    expanded_scene = o3d.t.geometry.RaycastingScene()
    expanded_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(expanded_legacy))
    target_scene = o3d.t.geometry.RaycastingScene()
    target_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(target_mesh_legacy))

    t_out, t_in = _cast(out_n)
    finite = (np.isfinite(t_out) & (t_out > 0) &
              np.isfinite(t_in) & (t_in > 0))
    miss = ~finite
    n_fallback = 0
    if nsm_iters > 0 and miss.any():
        # Retry missing anchors with the unsmoothed true normals.
        n_fallback = int(miss.sum())
        anchors_full = anchors
        anchors = anchors[miss]
        t_out_b, t_in_b = _cast(fallback_n[miss])
        # Restore arrays
        anchors = anchors_full
        t_out_full, t_in_full = t_out.copy(), t_in.copy()
        out_n_full = out_n.copy()
        t_out_full[miss] = t_out_b
        t_in_full[miss] = t_in_b
        out_n_full[miss] = fallback_n[miss]
        t_out, t_in, out_n = t_out_full, t_in_full, out_n_full
        finite = (np.isfinite(t_out) & (t_out > 0) &
                  np.isfinite(t_in) & (t_in > 0))

    centers = anchors + out_n * t_out[:, None]
    targets = anchors + (-out_n) * t_in[:, None]
    out_finite = np.isfinite(t_out) & (t_out > 0)
    in_finite = np.isfinite(t_in) & (t_in > 0)

    # ------------------------------------------------------------------
    # 9. Safety: drop cameras inside the cleaned mesh and degenerate
    #    forward directions.
    # ------------------------------------------------------------------
    orig_scene = o3d.t.geometry.RaycastingScene()
    orig_scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(cleaned))
    occ = orig_scene.compute_occupancy(o3d.core.Tensor(centers.astype(np.float32))).numpy()
    keep = (occ < 0.5) & finite
    fwd_len = np.linalg.norm(targets - centers, axis=1)
    keep &= fwd_len > max(1e-6, 1e-4 * R_bound)
    n_dropped = int((~keep).sum())
    if n_dropped:
        print(f"[second_bubble] dropped {n_dropped}/{len(centers)} cameras "
              f"(inside-mesh / degenerate / missed-shell)")
    centers = centers[keep]
    targets = targets[keep]

    if len(centers) >= 2:
        order = _greedy_path_order(centers, start=0)
        centers = centers[order]
        targets = targets[order]

    expand_offset = float(np.linalg.norm(expanded_v - rounded_v, axis=1).mean())
    shrink_offset = float(np.linalg.norm(rounded_v - shrunk_v, axis=1).mean())
    print(
        f"[second_bubble] R_bound={R_bound:.3f}, round_iters={round_iters}, "
        f"normal_flow_iters={nf_iters}, normal_smoothing_iters={nsm_iters}, "
        f"step={step_size:.3f} ({100*step_size/R_bound:.1f}% of R), "
        f"total_step={total_step:.3f}, "
        f"mean_expand_offset={expand_offset:.3f}, "
        f"mean_shrink_offset={shrink_offset:.3f}, "
        f"camera_hits={int(out_finite.sum())}/{len(out_finite)}, "
        f"target_hits={int(in_finite.sum())}/{len(in_finite)}, "
        f"raycast_fallback={n_fallback}, "
        f"kept {len(centers)}/{num_views} cameras"
    )
    return centers, targets
