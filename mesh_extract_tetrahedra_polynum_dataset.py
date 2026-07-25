"""Surface-aware alpha integration for polynomial-surface and mesh datasets.

Provides :func:`evaluage_alpha_surface_aware`, a unified function that:

1. Selects only cameras on the **outside** (positive outward-normal side) of
   the surface and uses those views for alpha integration.
2. Optionally (``filter_centers=True``) also restricts updates to Gaussian
   centers that are on the outside.

Side detection
--------------
Camera/center side = sign of ``(x − proj(x)) · N(proj(x))``:

- **surface_type only** (analytical):
    N = (−∂f/∂x, −∂f/∂y, 1) / ‖…‖  at the closest-point projection.

- **raw_data_path + surface_type** (cameras only; centers use analytical):
    Loads ``mesh_level2_*.ply`` from ``raw_data_path/{surface_type}/`` and
    uses ``trimesh.proximity.closest_point`` for camera projection.

- **mesh_path** (e.g. TOSCA; both cameras and centers when filter_centers):
    Loads the mesh with trimesh and uses ``closest_point`` for both.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent / "GenerateData"))
from GenerateRawPolynomialMesh import evaluate_polynomial           # noqa: E402
from utils.geodesic_mesh_utils import project_gaussians_to_surface  # noqa: E402

from gaussian_renderer import integrate  # noqa: E402


# ---------------------------------------------------------------------------
# Normal helpers — polynomial surface (analytical)
# ---------------------------------------------------------------------------

def _surface_outward_normal(proj: np.ndarray, surface_type: str) -> np.ndarray:
    """Unit outward normals of z=f(x,y) at projected points.

    'Outward' = gradient of F(x,y,z) = z - f(x,y), i.e. toward z > f(x,y).
    N = (-∂f/∂x, -∂f/∂y, 1) / ‖…‖

    Parameters
    ----------
    proj : (N, 3) closest-surface points (only x, y used).
    surface_type : 'Paraboloid', 'Saddle', or 'HyperbolicParaboloid'.

    Returns
    -------
    (N, 3) unit float32 normals.
    """
    px, py = proj[:, 0], proj[:, 1]
    if surface_type == 'Paraboloid':
        # f = x² + y²
        nx, ny = -2.0 * px, -2.0 * py
    elif surface_type == 'Saddle':
        # f = x² - y²
        nx, ny = -2.0 * px, 2.0 * py
    elif surface_type == 'HyperbolicParaboloid':
        # f = x² - y² + xy;  ∂f/∂x = 2x+y,  ∂f/∂y = x-2y
        nx = -(2.0 * px + py)
        ny = -(px - 2.0 * py)
    else:
        raise ValueError(f"Unknown surface_type: '{surface_type}'")
    nz = np.ones(len(px), dtype=np.float64)
    n = np.stack([np.asarray(nx, np.float64), np.asarray(ny, np.float64), nz], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return n.astype(np.float32)


def _side_polynomial(xyz: np.ndarray, surface_type: str) -> np.ndarray:
    """Return +1 / -1 per point via outward-normal dot product (polynomial surface)."""
    proj = project_gaussians_to_surface(xyz, surface_type)
    diff = xyz.astype(np.float64) - proj.astype(np.float64)
    normal = _surface_outward_normal(proj, surface_type).astype(np.float64)
    dot = np.einsum('ij,ij->i', diff, normal)
    side = np.sign(dot).astype(np.float32)
    side[side == 0] = 1.0
    return side


def _cam_side_polynomial(cam_pos: np.ndarray, surface_type: str) -> float:
    """Camera side relative to a polynomial surface (normal dot product)."""
    return float(_side_polynomial(cam_pos.reshape(1, 3), surface_type)[0])


# ---------------------------------------------------------------------------
# Helpers — trimesh-based side detection
# ---------------------------------------------------------------------------

def _load_trimesh(mesh_path: str):
    """Load a triangle mesh with trimesh."""
    import trimesh
    return trimesh.load(str(mesh_path), force='mesh')


def _find_level2_mesh(raw_data_path: str, surface_type: str) -> str:
    """Return the mesh_level2_*.ply path in raw_data_path/{surface_type}/."""
    pattern = str(Path(raw_data_path) / surface_type / "mesh_level2_*.ply")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No mesh_level2 file found: {pattern}")
    return matches[0]


def _side_trimesh(xyz: np.ndarray, tm_mesh) -> np.ndarray:
    """Return +1/-1 per point using trimesh closest_point and face normals."""
    import trimesh
    pts = xyz.astype(np.float32)
    closest_pts, _, tri_ids = trimesh.proximity.closest_point(tm_mesh, pts)
    normals = tm_mesh.face_normals[tri_ids].astype(np.float32)
    diff = pts - closest_pts
    dot = np.einsum('ij,ij->i', diff, normals)
    side = np.sign(dot).astype(np.float32)
    side[side == 0] = 1.0
    return side


# ---------------------------------------------------------------------------
# Unified surface-aware integration
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluage_alpha_surface_aware(
    points: torch.Tensor,
    views,
    gaussians,
    pipeline,
    background: torch.Tensor,
    kernel_size: float,
    surface_type: Optional[str] = None,
    mesh_path: Optional[str] = None,
    raw_data_path: Optional[str] = None,
    side_override: Optional[str] = None,
    tau: float = 0.5,
) -> torch.Tensor:
    """Alpha-SDF using only cameras on the **majority side** of the surface.

    Camera side is determined by sign of ``(x − proj(x)) · N(proj(x))``.  The
    **majority side** (the side where more than half the cameras sit) is then
    selected as the reference side.  This handles cases like Paraboloid where
    the mathematical outward normal points upward but ~90 % of cameras are
    below — in that case the below-side cameras are selected automatically.

    Camera side detection (precedence):

    1. ``raw_data_path`` + ``surface_type`` → trimesh on ``mesh_level2_*.ply``
       (for views only; centers still use the analytical normal).
    2. ``mesh_path``                         → trimesh on the given mesh.
    3. ``surface_type`` only                 → analytical outward normal.

    Parameters
    ----------
    surface_type : 'Paraboloid', 'Saddle', or 'HyperbolicParaboloid'.
    mesh_path : path to a GT triangle mesh (e.g. TOSCA .off file).
    raw_data_path : root of the raw polynomial data tree
        (e.g. 'TrainData/Polynomial/raw').  When given with ``surface_type``,
        ``mesh_level2_*.ply`` is loaded for camera side detection via trimesh.
    """
    # ---- Build mesh for camera side detection --------------------------------
    cam_mesh = None
    if raw_data_path and surface_type:
        level2_path = _find_level2_mesh(raw_data_path, surface_type)
        print(f"  [surface-aware] Camera mesh (level2): {Path(level2_path).name}")
        cam_mesh = _load_trimesh(level2_path)
    elif mesh_path:
        print(f"  [surface-aware] Mesh: {Path(mesh_path).name}")
        cam_mesh = _load_trimesh(mesh_path)

    # ---- Camera side detection (batched over all views) ----------------------
    cam_positions = np.array(
        [v.camera_center.cpu().numpy() for v in views], dtype=np.float32
    )  # (V, 3)

    if cam_mesh is not None:
        cam_sides = _side_trimesh(cam_positions, cam_mesh)
    else:
        cam_sides = np.array(
            [_cam_side_polynomial(cp, surface_type) for cp in cam_positions],
            dtype=np.float32,
        )

    # ---- Determine which camera side to use ---------------------------------
    # `side_override` values:
    #   'all_cameras' → use every camera (for the derivative zero-crossing mode)
    #   'above'/'below' → cone: cameras on that side of the surface only
    #   None → majority side
    if side_override == 'all_cameras':
        selected_views = list(views)
        print(
            f"  [surface-aware] all cameras (all_cameras mode): "
            f"{len(selected_views)}/{len(views)} cameras selected"
        )
    elif side_override in ('below', 'above'):
        chosen_side = 1.0 if side_override == 'above' else -1.0
        selected_views = [v for v, s in zip(views, cam_sides) if s == chosen_side]
        side_label = "above (outward)" if chosen_side > 0 else "below (inward)"
        print(
            f"  [surface-aware] override side: {side_label}  "
            f"{len(selected_views)}/{len(views)} cameras selected"
        )
    else:
        n_positive = int((cam_sides > 0).sum())
        chosen_side = 1.0 if n_positive >= len(cam_sides) / 2 else -1.0
        selected_views = [v for v, s in zip(views, cam_sides) if s == chosen_side]
        side_label = "above (outward)" if chosen_side > 0 else "below (inward)"
        print(
            f"  [surface-aware] majority side: {side_label}  "
            f"{len(selected_views)}/{len(views)} cameras selected"
        )

    # ---- Integration over selected-side cameras ------------------------------
    # MIN aggregation (standard): a point is "outside" if ANY selected camera
    # sees it cleanly (low alpha wins).  final_weight = min over views.
    final_weight = torch.ones(points.shape[0], dtype=torch.float32, device="cuda")

    for view in tqdm(selected_views, desc="Rendering progress (surface-aware)"):
        ret = integrate(points, view, gaussians, pipeline, background, kernel_size)
        final_weight = torch.where(
            ret["inside"],
            torch.min(ret["alpha_integrated"], final_weight),
            final_weight,
        )

    n_unseen = (final_weight == 1.0).sum().item()
    if n_unseen > 0:
        print(f"  [surface-aware] {n_unseen} points unseen by selected cameras → sdf=+{tau:.2f}")

    return tau - final_weight

