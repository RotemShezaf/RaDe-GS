
import struct
import numpy as np
import cv2
import open3d as o3d
from typing import Tuple
import math
from GenerateData.utils.camera_utils import CameraSample, CameraIntrinsics
import argparse
from pathlib import Path
import imageio.v2 as imageio
from typing import List, Optional
from utils.io_utils import _load_texture_image, _find_texture_file
import open3d.visualization.rendering as rendering
from scene.colmap_loader import rotmat2qvec
from PIL import Image
import os
import sys
from GenerateData.utils.lighting import get_lighting_config


def _adjust_eye_to_fit_mesh(
    eye: np.ndarray,
    target: np.ndarray,
    vertices: np.ndarray,
    half_fov_v: float,
    half_fov_h: float,
    margin: float = 0.02,
    z_near: float = 0.25,
) -> np.ndarray:
    """Move the eye along (eye - target) to the smallest radius such that
    every mesh vertex projects strictly inside the image frame.

    Geometry: with eye = target + r * d (d = normalized eye-target dir) and the
    camera looking at ``target``, for each vertex v with
        s = (v - target) . d                  (signed depth-shift toward camera)
        x = (v - target) . right
        y = (v - target) . up
    the camera-space depth is z_cam = r - s and the projection bounds give
        r >= s + |x| / tan(half_fov_h * (1 - margin))
        r >= s + |y| / tan(half_fov_v * (1 - margin))
        r >= s + z_near
    The returned eye is target + r_min * d (always >= z_near in front of mesh).
    """
    d = eye - target
    nrm = np.linalg.norm(d)
    if nrm < 1e-9:
        return eye
    d = d / nrm

    # Build an orthonormal camera basis (right, up) perpendicular to d.
    world_up = np.array([0.0, 1.0, 0.0])
    if abs(np.dot(d, world_up)) > 0.999:
        world_up = np.array([1.0, 0.0, 0.0])
    right = np.cross(d, world_up)
    right /= np.linalg.norm(right) + 1e-12
    up = np.cross(right, d)
    up /= np.linalg.norm(up) + 1e-12

    diff = vertices - target[None, :]
    s = diff @ d
    x = np.abs(diff @ right)
    y = np.abs(diff @ up)

    tan_h = math.tan(half_fov_h * (1.0 - margin))
    tan_v = math.tan(half_fov_v * (1.0 - margin))
    r_required = np.maximum.reduce([
        s + x / max(tan_h, 1e-9),
        s + y / max(tan_v, 1e-9),
        s + z_near,
    ])
    r_min = float(r_required.max())
    return target + r_min * d


def _sample_points(mesh: o3d.geometry.TriangleMesh, thresh: Optional[float], seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample exact mesh vertices using radius-based thinning for uniform distribution.
    
    Uses greedy Poisson disk sampling: iteratively selects vertices ensuring 
    no two selected points are closer than the specified radius threshold.
    If thresh is None, returns all mesh vertices without downsampling.
    
    Args:
        mesh: Triangle mesh to sample from
        thresh: Minimum distance between sampled points (radius threshold), or None for no downsampling
        seed: Random seed for reproducibility
    
    Returns:
        Tuple of (vertices, colors, normals)
    """
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    colors = np.asarray(mesh.vertex_colors, dtype=np.float64)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    
    # If no threshold specified, return all vertices
    if thresh is None:
        sampled_vertices = vertices
        sampled_colors = colors
        sampled_normals = normals
    else:
        import sklearn.neighbors as skln
        
        # Random shuffle vertices
        rng = np.random.default_rng(seed)
        shuffle_order = np.arange(len(vertices))
        rng.shuffle(shuffle_order)
        vertices_shuffled = vertices[shuffle_order]
        
        # Build KD-tree and find neighbors within radius
        nn_engine = skln.NearestNeighbors(n_neighbors=1, radius=thresh, algorithm='kd_tree', n_jobs=-1)
        nn_engine.fit(vertices_shuffled)
        rnn_idxs = nn_engine.radius_neighbors(vertices_shuffled, radius=thresh, return_distance=False)
        
        # Greedy selection: keep point if not already masked, mask its neighbors
        mask = np.ones(len(vertices_shuffled), dtype=bool)
        for curr, neighbor_idxs in enumerate(rnn_idxs):
            if mask[curr]:
                mask[neighbor_idxs] = False
                mask[curr] = True
        
        # Map back to original indices
        selected_shuffled = np.where(mask)[0]
        selected_indices = shuffle_order[selected_shuffled]
        
        sampled_vertices = vertices[selected_indices]
        sampled_colors = colors[selected_indices]
        sampled_normals = normals[selected_indices]
    
    # Convert to uint8 [0-255] range
    if sampled_colors.max() <= 1.0:
        sampled_colors = (sampled_colors * 255.0).astype(np.uint8)
    else:
        sampled_colors = sampled_colors.astype(np.uint8)
    
    return sampled_vertices, sampled_colors, sampled_normals


def _render_images(mesh: o3d.geometry.TriangleMesh, centers: np.ndarray, targets: np.ndarray, args: argparse.Namespace, output_dir: Path, texture_folder: str, texture_name: str) -> List[CameraSample]:
    """Render images using Open3D's offscreen renderer.

    Uses Open3D's EGL-based headless rendering for GPU-accelerated image generation.
    """
    print("🎨 Using Open3D for headless rendering...")
    use_decoupled_appearance = getattr(args, 'use_decoupled_appearance', False)
    light_id = getattr(args, 'light_id', None)
    return _render_images_open3d(mesh, centers, targets, args, output_dir, texture_folder, texture_name, use_decoupled_appearance, light_id)


def _render_images_open3d(mesh: o3d.geometry.TriangleMesh, centers: np.ndarray, targets: np.ndarray, args: argparse.Namespace, output_dir: Path, texture_folder: str, texture_name: str, use_decoupled_appearance: bool = False, light_id: int = None) -> List[CameraSample]:
    """Render images using Open3D renderer.

    The camera sampling (centers/targets) is preserved from the original
    implementation; rendering is done directly with Open3D mesh.
    
    Args:
        use_decoupled_appearance: If True, varies lighting across view groups to simulate
                                 appearance variations for training appearance networks.
        light_id: If specified (0-4) and use_decoupled_appearance=False, uses one of 5 fixed
                 lighting configurations for consistent but varied lighting setups.
    """
    '''

    def fov2focal(fov, pixels):
        return pixels / (2 * math.tan(fov / 2))

    def focal2fov(focal, pixels):
        return 2*math.atan(pixels/(2*focal))
    '''
    width = args.image_width
    height = args.image_height
    yfov = math.radians(args.vertical_fov)
    fy = (height / 2.0) / math.tan(yfov / 2.0)
    fx = fy * (width / height)
    cx = width / 2.0
    cy = height / 2.0

    samples: List[CameraSample] = []
    camera_intrinsics: List[CameraIntrinsics] = []

    # Load texture if it exists
    texture_folder_path = Path(__file__).parent / texture_folder
    texture_path = _find_texture_file(texture_folder_path, texture_name)
    has_texture = texture_path is not None
    
    # Create renderer once outside the loop
    renderer = rendering.OffscreenRenderer(width, height)
    material = rendering.MaterialRecord()
    material.shader = "defaultLit"

   
    
    # Apply texture if available
    if has_texture:
        print(f"Loading texture from {texture_path}")
        texture_image = _load_texture_image(texture_path)
        material.albedo_img = texture_image
        material.shader = "defaultLit"
    material.base_metallic = 0.0  # Non-metallic for better diffuse shading
    material.base_roughness = 0.95  # Very rough/matte for clear geometry shading
    material.base_reflectance = 0.0 # No specular reflections
        #print(f"Texture loaded: {texture_image.width}x{texture_image.height}")
    
    # Add geometry once
    renderer.scene.add_geometry("mesh", mesh, material)
    
    # Set camera intrinsics once. All cameras share the same intrinsics
    # (single CAMERA_ID per shape) which keeps the COLMAP file compact and
    # downstream multi-view code consistent.
    intrinsic_orbit = o3d.camera.PinholeCameraIntrinsic(
        width=width,
        height=height,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy
    )
    renderer.setup_camera(intrinsic_orbit, np.eye(4))
    
    # Debug mesh before rendering
    print(f"Mesh has {len(mesh.vertices)} vertices, {len(mesh.triangles)} triangles")
    print(f"Mesh has colors: {mesh.has_vertex_colors()}")
    if mesh.has_vertex_colors():
        colors_arr = np.asarray(mesh.vertex_colors)
        print(f"Color range: [{colors_arr.min():.4f}, {colors_arr.max():.4f}]")
    
    # Set dark background for clear foreground/background separation
    renderer.scene.set_background([0, 0, 0, 0])
    
    # Track light setup counter for unique naming
    light_setup_counter = [0]  # Use list to allow mutation in nested function
    
    # LIGHTING SETUP FUNCTION
    def setup_lighting_for_group(group_id: int):
        """Setup lighting configuration for a specific view group.
        
        Args:
            group_id: Lighting group ID
                     -1 = default/standard lighting
                     0-4 = fixed light ID presets (when not use_decoupled_appearance)
                     0-9 = appearance variation groups (when use_decoupled_appearance)
        """
        # Clear existing lights
        renderer.scene.scene.enable_sun_light(False)
        
        # Get lighting configuration from lighting module
        light_configs, indirect_intensity = get_lighting_config(group_id, use_decoupled_appearance)
        
        # Use unique light names to avoid "already been added" warnings
        # Open3D doesn't support removing lights, so we use unique names each time
        counter = light_setup_counter[0]
        light_setup_counter[0] += 1
        
        # Apply all lights from configuration
        for name_suffix, color, direction, intensity in light_configs:
            unique_name = f"{name_suffix}_{counter}"
            renderer.scene.scene.add_directional_light(
                unique_name, color, direction, intensity, False
            )
        
        # Enable indirect lighting
        try:
            renderer.scene.scene.enable_indirect_light(True)
            renderer.scene.scene.set_indirect_light_intensity(indirect_intensity)
            if use_decoupled_appearance:
                print(f"  Indirect lighting: {indirect_intensity}")
            else:
                print(f"Indirect lighting enabled with intensity {indirect_intensity}")
        except Exception as e:
            print(f"Warning: Could not enable indirect lighting: {e}")
    
    # Calculate number of views per group if using appearance variation
    num_views = len(centers)
    if use_decoupled_appearance:
        # Split views into 10 groups for appearance diversity
        num_groups = 10
        views_per_group = num_views // num_groups
        
        # Create random shuffled indices for view assignment
        # This ensures lighting variation is distributed randomly across viewpoints
        rng = np.random.default_rng(seed=42)  # Fixed seed for reproducibility
        view_indices = np.arange(num_views)
        rng.shuffle(view_indices)
        
        # Create mapping: shuffled_index -> lighting_group
        view_to_group = {}
        for i, view_idx in enumerate(view_indices):
            group_id = i // views_per_group
            group_id = min(group_id, num_groups - 1)  # Clamp to valid range
            view_to_group[view_idx] = group_id
        
        print(f"\n🎨 APPEARANCE VARIATION MODE: {num_groups} lighting groups, ~{views_per_group} views per group")
        print(f"   Views randomly shuffled with seed=42 for diverse appearance training")
    elif light_id is not None:
        # FIXED LIGHTING ID MODE: Use one of 5 preset lighting configurations
        # This allows generating datasets with different but consistent lighting
        num_groups = 1
        view_to_group = None
        if light_id < 0 or light_id > 5:
            print(f"⚠️  Warning: light_id={light_id} out of range [0-5], clamping to valid range")
            light_id = max(0, min(5, light_id))
        print(f"\n🎨 FIXED LIGHTING MODE: Using lighting preset {light_id} (0=default balanced)")
    else:
        # Single lighting setup for all views
        num_groups = 1
        view_to_group = None
        print("\n🎨 STANDARD MODE: Consistent lighting for all views")
    
    # Initialize with appropriate lighting setup
    if use_decoupled_appearance:
        setup_lighting_for_group(0)
        last_group = 0
    elif light_id is not None:
        # Map light_id to specific lighting configuration
        # light_id 0 = default balanced (same as standard mode)
        # light_id 1-4 = variations of the default
        setup_lighting_for_group(light_id if light_id > 0 else -1)  # -1 for default
        last_group = None
    else:
        setup_lighting_for_group(-1)  # Default lighting
        last_group = None

    # Pre-compute mesh vertex array & per-axis half-FOVs for --adjust mode.
    use_adjust = bool(getattr(args, 'adjust', False))
    mesh_vertices_np = np.asarray(mesh.vertices, dtype=np.float64)
    half_fov_v = math.radians(args.vertical_fov / 2.0)
    aspect = width / height
    half_fov_h = math.atan(math.tan(half_fov_v) * aspect)
    adjust_margin = float(getattr(args, 'adjust_margin', 0.02))
    if use_adjust:
        print(f"\n📐 PER-IMAGE RADIUS ADJUSTMENT enabled (margin={adjust_margin:.3f})")

    # ``surface_bubble`` cameras (when active) are placed close to the surface
    # at a constant standoff and MUST NOT be ``--adjust``-pushed back to fit
    # the entire mesh — that would undo the close-range placement. The
    # orchestrator advertises the cap via ``args._adjust_skip_after``; values
    # at and beyond that index skip --adjust. By default (legacy orbit) the
    # cap is len(centers) so every camera is adjusted.
    adjust_skip_after = int(getattr(args, '_adjust_skip_after', len(centers)))

    # Storage for the eyes actually used (so the COLMAP extrinsics reflect the
    # per-image adjusted radius rather than the originally-sampled centers).
    centers = np.asarray(centers, dtype=np.float64).copy()
    targets = np.asarray(targets, dtype=np.float64)

    for idx, (eye, target) in enumerate(zip(centers, targets), start=1):
        # Per-image radius adjustment: pull/push the eye along (eye - target)
        # so the mesh fits the frame as tightly as possible. Skipped for
        # close-range bubble cameras (see ``adjust_skip_after`` above).
        if use_adjust and (idx - 1) < adjust_skip_after:
            eye_adj = _adjust_eye_to_fit_mesh(
                eye=np.asarray(eye, dtype=np.float64),
                target=np.asarray(target, dtype=np.float64),
                vertices=mesh_vertices_np,
                half_fov_v=half_fov_v,
                half_fov_h=half_fov_h,
                margin=adjust_margin,
            )
            centers[idx - 1] = eye_adj
            eye = eye_adj

        # Update lighting if using appearance variation
        if use_decoupled_appearance:
            # Get the lighting group for this view (using shuffled assignment)
            current_group = view_to_group[idx - 1]
            
            # Change lighting when entering a new group
            if current_group != last_group:
                # Clear and reset lighting for new group
                # Note: Open3D doesn't have remove_light, so we just set new lights
                # They will override the previous configuration
                setup_lighting_for_group(current_group)
                last_group = current_group
        
        # Set the camera pose in the renderer using the c2w matrix.
        # Pick an ``up`` vector that is NOT parallel to the camera forward
        # direction; otherwise Open3D's look_at returns a degenerate (NaN)
        # rotation. surface_bubble cameras frequently look straight up/down
        # along ±Y because their direction follows the surface normal.
        _fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
        _fwd_n = np.linalg.norm(_fwd)
        if _fwd_n > 1e-12:
            _fwd /= _fwd_n
            _up = np.array([0.0, 1.0, 0.0])
            if abs(float(np.dot(_fwd, _up))) > 0.99:
                _up = np.array([0.0, 0.0, 1.0])
                if abs(float(np.dot(_fwd, _up))) > 0.99:
                    _up = np.array([1.0, 0.0, 0.0])
        else:
            _up = np.array([0.0, 1.0, 0.0])
        renderer.scene.camera.look_at(target, eye, _up.tolist())

        # Get c2w camera ematrix from the renderer
        c2w = np.linalg.inv(renderer.scene.camera.get_view_matrix())

       
        # change from OpenGL/Blender camera axes (Y up, Z back) to COLMAP (Y down, Z forward)
        c2w[:3, 1:3] *= -1
    
        # get the world-to-camera transform and set R, T
        w2c = np.linalg.inv(c2w)
        #R_w2c = np.transpose(w2c[:3,:3])  # R is stored transposed due to 'glm' in CUDA code
        R_w2c = w2c[:3,:3]
        tvec = w2c[:3, 3]


        
        # Transform mesh vertices to camera coordinates and check minimum z value
        vertices_world = np.asarray(mesh.vertices)
        vertices_camera = (R_w2c @ vertices_world.T).T + tvec
        min_z = vertices_camera[:, 2].min()
        max_z = vertices_camera[:, 2].max()
        print(f"Camera {idx}: Z range = [{min_z:.4f}, {max_z:.4f}]")
        # For close-range cameras (e.g. ``surface_bubble``) the camera can
        # sit inside the mesh's bounding sphere, so some vertices are behind
        # it (negative z). Skip the global mesh-in-front-of-camera assertion
        # in that case; the renderer's own near-plane handles back-of-camera
        # geometry. ``_adjust_skip_after`` flags those cameras.
        is_close_range = (idx - 1) >= adjust_skip_after
        if not is_close_range:
            assert min_z >= 0.2, f"Camera {idx}: Minimum z value ({min_z:.4f}) is less than 0.2 - mesh too close to camera!"

        # ------------------------------------------------------------------
        # Two-background alpha recovery (replaces the binary depth mask).
        #
        # Open3D's offscreen renderer returns a colour image that has already
        # been alpha-blended with the scene background. With background=black
        # and a binary depth mask the silhouette inherits a dark anti-aliased
        # fringe (the "spike" artefacts visible at edges/limbs). To recover
        # the true non-premultiplied colour and a proper anti-aliased alpha
        # we render the same view twice — once with a dark bg, once with a
        # bright bg — then solve, per pixel and per channel:
        #     img_b  = α · rgb_obj + (1 − α) · BG_b
        #     img_w  = α · rgb_obj + (1 − α) · BG_w
        #   ⇒ img_w − img_b = (1 − α) · (BG_w − BG_b)
        #   ⇒ α       = 1 − mean_c (img_w − img_b) / (BG_w − BG_b)
        #   ⇒ rgb_obj = (img_b − (1 − α) · BG_b) / α  (where α > eps)
        #
        # We measure BG_b / BG_w empirically from a small corner patch (the
        # mesh never reaches the corners with sane camera placement). This
        # absorbs any tonemapping / colour management Filament applies to
        # the clear colour, which would otherwise leave a uniform 18/255
        # alpha bias across the whole image.
        # ------------------------------------------------------------------
        renderer.scene.set_background([0.0, 0.0, 0.0, 1.0])
        img_b = np.asarray(renderer.render_to_image(), dtype=np.float32)
        renderer.scene.set_background([1.0, 1.0, 1.0, 1.0])
        img_w = np.asarray(renderer.render_to_image(), dtype=np.float32)

        # Open3D / Filament output is sRGB-encoded but the alpha blending
        # happens in *linear* light space, so we must linearise before solving
        # the un-premultiply equation, and re-encode the result.
        def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
            x = x / 255.0
            return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)

        def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
            x = np.clip(x, 0.0, 1.0)
            srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * (x ** (1.0 / 2.4)) - 0.055)
            return srgb * 255.0

        lin_b = _srgb_to_linear(img_b)
        lin_w = _srgb_to_linear(img_w)

        # Empirical bg colour from the four image corners (5x5 patches).
        def _corner_mean(arr: np.ndarray) -> np.ndarray:
            h, w = arr.shape[:2]
            k = max(2, min(5, h // 16, w // 16))
            patches = np.concatenate([
                arr[:k, :k].reshape(-1, 3),
                arr[:k, -k:].reshape(-1, 3),
                arr[-k:, :k].reshape(-1, 3),
                arr[-k:, -k:].reshape(-1, 3),
            ], axis=0)
            return patches.mean(axis=0)

        bg_b_lin = _corner_mean(lin_b)
        bg_w_lin = _corner_mean(lin_w)
        bg_diff_lin = bg_w_lin - bg_b_lin
        with np.errstate(divide='ignore', invalid='ignore'):
            scale = np.where(np.abs(bg_diff_lin) > 1e-6, bg_diff_lin, 1.0)
            one_minus_alpha = ((lin_w - lin_b) / scale[None, None, :]).mean(axis=2)
        alpha_f = np.clip(1.0 - one_minus_alpha, 0.0, 1.0)

        # Backup foreground from the depth buffer for the safety net.
        depth = np.asarray(renderer.render_to_depth_image(), dtype=np.float32)
        depth_fg = depth < 1.0

        eps = 4.0 / 255.0
        rgb_obj_lin = np.zeros_like(lin_b)
        valid = alpha_f > eps
        # Subtract the contribution of the dark background from img_b (linear),
        # then un-premultiply.
        lin_b_unbg = lin_b - (1.0 - alpha_f[..., None]) * bg_b_lin[None, None, :]
        rgb_obj_lin[valid] = lin_b_unbg[valid] / alpha_f[valid, None]
        rgb_obj_lin = np.clip(rgb_obj_lin, 0.0, 1.0)
        rgb_obj = _linear_to_srgb(rgb_obj_lin)

        # Clamp sub-noise alpha to zero: ~1-2/255 spurious values appear in
        # true-bg regions due to per-channel quantisation in the dual render
        # difference. Without this, the saved mask has thousands of α=1/2
        # pixels with rgb=0 polluting the silhouette.
        alpha_clean = np.where(alpha_f >= eps, alpha_f, 0.0)

        # Final foreground includes anti-aliased α plus the depth safety net.
        is_foreground = depth_fg | (alpha_clean > 0.0)
        alpha_mask = (alpha_clean * 255.0).astype(np.uint8)
        # Force opacity on depth-foreground pixels missed by the alpha solve.
        alpha_mask[depth_fg & (alpha_mask == 0)] = 255
        # Drop colour where alpha is zero so RGBA stays consistent.
        rgb_obj[alpha_clean == 0.0] = 0.0

        img_np = rgb_obj
        img_np_uint8 = np.clip(img_np, 0.0, 255.0).astype(np.uint8)

        # Create RGBA image with the recovered straight (non-premultiplied) RGB
        img_rgba = np.dstack([img_np_uint8, alpha_mask])

        # Debug first image
        if idx == 1:
            print(f"First image stats: shape={img_np.shape}, range=[{img_np.min():.4f}, {img_np.max():.4f}], mean={img_np.mean():.4f}")
            print(f"  bg_b(srgb)={(bg_b_lin*255).round(2)}  bg_w(srgb)={(bg_w_lin*255).round(2)}  fg-coverage(α>eps): {(alpha_f > eps).mean()*100:.2f}%")
            if img_np.mean() > 250 or img_np.mean() < 1:
                print("WARNING: Image appears blank/uniform - mesh may not be visible!")
        
        # Save as PNG with alpha channel to preserve the mask
        image_name = f"view_{idx:03d}.png"
        imageio.imwrite(str(output_dir / "images" / image_name), img_rgba)

        camera_intrinsics.append(
            CameraIntrinsics(
                camera_id=idx,
                width=width,
                height=height,
                fx=fx,
                fy=fy,
                cx=cx,
                cy=cy,
            )
        )

        qvec = rotmat2qvec(R_w2c)
        samples.append(CameraSample(image_id=idx, camera_id=idx, image_name=image_name, qvec=qvec, tvec=tvec))

    return samples, camera_intrinsics


def _generate_uv_coordinates(vertices: np.ndarray) -> np.ndarray:
    """Generate UV coordinates for vertices based on x,y positions.
    
    Maps x,y coordinates to [0,1] range for texture mapping.
    
    Args:
        vertices: (N, 3) array of vertex positions
    
    Returns:
        uv_coords: (N, 2) array of UV coordinates in [0, 1]
    """
    x = vertices[:, 0]
    y = vertices[:, 1]
    
    # Normalize x and y to [0, 1] range
    u = (x - x.min()) / (np.ptp(x) + 1e-8)
    v = (y - y.min()) / (np.ptp(y) + 1e-8)
    return np.column_stack([u, v])


def _sample_colors_from_texture(texture_path: Path, uv_coords: np.ndarray) -> np.ndarray:
    """Sample RGB colors from texture image at given UV coordinates.
    
    Args:
        texture_path: Path to texture image file
        uv_coords: (N, 2) array of UV coordinates in [0, 1] range
    
    Returns:
        colors: (N, 3) array of RGB colors in [0, 1] range
    """
    # Load texture image
    
    pil_image = Image.open(texture_path).convert('RGB')
    img_array = np.array(pil_image, dtype=np.float32) / 255.0  # Normalize to [0, 1]
    
    height, width = img_array.shape[:2]
    
    # Convert UV coordinates to pixel coordinates
    # UV (0,0) is typically bottom-left, but image (0,0) is top-left
    # So we flip V coordinate
    u = np.clip(uv_coords[:, 0], 0, 1)
    v = np.clip(1.0 - uv_coords[:, 1], 0, 1)  # Flip V
    
    # Convert to pixel indices
    x_pixels = (u * (width - 1)).astype(np.int32)
    y_pixels = (v * (height - 1)).astype(np.int32)
    
    # Sample colors from texture
    colors = img_array[y_pixels, x_pixels, :]
    
    return colors
