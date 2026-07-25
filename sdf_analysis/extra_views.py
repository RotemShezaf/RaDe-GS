"""Generate synthetic Fibonacci-sphere viewpoints for alpha probing.

These views are used ONLY for rendering (alpha integration); they are not
training cameras.  The goal is to densify the angular coverage so the alpha
field around each Gaussian center is sampled from many directions, which
reduces own-opacity dominance and improves SDF magnitude / sign accuracy.
"""
from __future__ import annotations

import math
import torch
import numpy as np

from scene.cameras import MiniCam
from utils.graphics_utils import getWorld2View2, getProjectionMatrix


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Uniform points on the unit sphere via the golden-angle Fibonacci spiral."""
    i = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * i
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.stack([x, y, z], axis=1)


def _look_at_RT(eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray):
    """Build the COLMAP-style world-to-camera (R, T) for an eye looking at a
    target. Returns (R, T) such that getWorld2View2(R, T) gives the correct
    world->view matrix used elsewhere in this codebase.

    COLMAP convention: camera looks down +z in camera space, with +x right,
    +y down. world_view_transform[:3,:3] = R^T (R is camera-to-world rotation)
    and translation is in camera coordinates.
    """
    eye = eye.astype(np.float64)
    target = target.astype(np.float64)
    f = target - eye
    f /= np.linalg.norm(f) + 1e-12
    # right = f x up_hint
    r = np.cross(f, up_hint)
    if np.linalg.norm(r) < 1e-6:
        # eye on poles wrt up_hint -> use a different up
        up_hint = np.array([1.0, 0.0, 0.0]) if abs(up_hint[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        r = np.cross(f, up_hint)
    r /= np.linalg.norm(r)
    u = np.cross(f, r)               # camera-down direction
    # camera-to-world rotation: columns are camera axes in world coords
    Rc2w = np.column_stack([r, u, f])
    # COLMAP `R` passed to getWorld2View2 is camera-to-world (function uses Rt = R.T).
    R = Rc2w
    # T such that getWorld2View2 gives world->view: Rt @ X_w + (Rt @ -eye) = X_c
    # getWorld2View2 puts T directly into the translation column of view matrix as
    # Rt @ ... + T -> we need T = -Rt @ eye, but that function already negates inside.
    # Looking at getWorld2View2: it builds Rt = R.T, then sets translation = -Rt @ eye? No,
    # it just uses T directly as the translation in camera frame. So pass T = -Rt @ eye.
    T = -R.T @ eye
    return R.astype(np.float32), T.astype(np.float32)


@torch.no_grad()
def make_extra_fibonacci_views(
    n: int,
    real_views: list,
    target: np.ndarray | None = None,
    radius: float | None = None,
    fov_x: float | None = None,
    fov_y: float | None = None,
    width: int | None = None,
    height: int | None = None,
    znear: float = 0.01,
    zfar: float = 100.0,
    hemisphere: str = 'full',  # 'full' | 'below' | 'above'
    up_axis: int = 2,           # 0=x, 1=y, 2=z
):
    """Return ``n`` MiniCam viewpoints on a Fibonacci sphere around ``target``.

    Defaults are inferred from the provided real cameras: target = mean
    camera_center, radius = mean ‖center − target‖, FOV/size = first camera.
    """
    if n <= 0:
        return []

    # Infer parameters from real cameras
    cam_centers = np.stack([v.camera_center.detach().cpu().numpy() for v in real_views], axis=0)
    if target is None:
        # Look at the centroid of the GAUSSIAN cloud area, approximated by the
        # mean of the camera-look directions.  We just use the camera-center
        # centroid (the look point is roughly there for orbits).
        target = cam_centers.mean(axis=0)
    target = np.asarray(target, dtype=np.float64)
    dists = np.linalg.norm(cam_centers - target[None, :], axis=1)
    if radius is None:
        radius = float(np.median(dists))
    sample = real_views[0]
    if fov_x is None: fov_x = float(sample.FoVx)
    if fov_y is None: fov_y = float(sample.FoVy)
    if width  is None: width  = int(sample.image_width)
    if height is None: height = int(sample.image_height)

    dirs = _fibonacci_sphere(n)
    if hemisphere == 'below':
        dirs = dirs[dirs[:, up_axis] < 0]
    elif hemisphere == 'above':
        dirs = dirs[dirs[:, up_axis] > 0]
    eyes = target[None, :] + radius * dirs
    up_hint = np.array([0.0, 0.0, 1.0])

    extra: list[MiniCam] = []
    for eye in eyes:
        R, T = _look_at_RT(eye, target, up_hint)
        world_view = torch.tensor(getWorld2View2(R, T)).transpose(0, 1).float().cuda()
        proj = getProjectionMatrix(znear=znear, zfar=zfar, fovX=fov_x, fovY=fov_y).transpose(0, 1).float().cuda()
        full_proj = (world_view.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
        cam = MiniCam(width, height, fov_y, fov_x, znear, zfar, world_view, full_proj)
        extra.append(cam)

    print(f"  [extra-views] generated {len(extra)} Fibonacci viewpoints  "          f"(hemisphere={hemisphere})  "          f"target=({target[0]:.3f},{target[1]:.3f},{target[2]:.3f})  radius={radius:.3f}  "
          f"fov=({math.degrees(fov_x):.1f}\u00b0,{math.degrees(fov_y):.1f}\u00b0)  size={width}x{height}")
    return extra
