"""Tests for the per-image --adjust radius feature and the two-background
alpha-recovery mask in GenerateData/utils/rendering_utils.py.

These tests render a tiny synthetic mesh with Open3D's OffscreenRenderer
(EGL).  When run on a node without a GPU the renderer initialisation will
fail; in that case the suite is skipped.

Run on gipdeep10 with:
    srun --nodelist=gipdeep10 --gres=gpu:1 --pty bash -c \
        "cd /home/rotem.shezaf/RaDe-GS && \
         /home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python -m \
         pytest GenerateData/tests/test_render_adjust_and_mask.py -v"
"""
from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import open3d as o3d  # noqa: E402

from GenerateData.utils.rendering_utils import (  # noqa: E402
    _adjust_eye_to_fit_mesh,
    _render_images_open3d,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_test_mesh() -> o3d.geometry.TriangleMesh:
    """A small mesh with two well-separated lobes — easy to put parts off-screen."""
    a = o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=20)
    a.translate([-1.5, 0.0, 0.0])
    b = o3d.geometry.TriangleMesh.create_sphere(radius=0.5, resolution=20)
    b.translate([1.5, 0.0, 0.0])
    mesh = a + b
    mesh.compute_vertex_normals()
    mesh.paint_uniform_color([0.2, 0.6, 0.9])  # blue, like the TOSCA renders
    return mesh


def _base_args(out_dir: Path, width: int = 256, height: int = 256, *, adjust: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        image_width=width,
        image_height=height,
        vertical_fov=45.0,
        adjust=adjust,
        adjust_margin=0.02,
        # Lighting: tests don't read these but _render_images_open3d expects
        # the attributes to exist on args via getattr.
        use_decoupled_appearance=False,
        light_id=None,
    )


def _render_or_skip(mesh, centers, targets, args, tmp: Path):
    """Try to render; skip the test gracefully on machines without an EGL GPU."""
    (tmp / "images").mkdir(parents=True, exist_ok=True)
    try:
        return _render_images_open3d(
            mesh, centers, targets, args, tmp,
            texture_folder="textures", texture_name="nonexistent_so_no_texture",
            use_decoupled_appearance=False, light_id=None,
        )
    except Exception as exc:  # noqa: BLE001
        # OffscreenRenderer needs an EGL context on Linux; if it can't be
        # created (no GPU) we skip rather than fail.
        msg = str(exc)
        if any(k in msg.lower() for k in ("egl", "offscreen", "headless", "display")):
            pytest.skip(f"Open3D OffscreenRenderer unavailable: {msg}")
        raise


# ---------------------------------------------------------------------------
# 1. Pure-geometry tests for _adjust_eye_to_fit_mesh (no GPU required)
# ---------------------------------------------------------------------------

class TestAdjustGeometry:
    def setup_method(self):
        self.target = np.array([0.0, 0.0, 0.0])
        self.eye = np.array([0.0, 0.0, 5.0])
        self.vertices = np.asarray(_make_test_mesh().vertices, dtype=np.float64)
        self.half_v = math.radians(45.0 / 2.0)
        self.half_h = math.atan(math.tan(self.half_v) * 1.0)  # square aspect

    def _all_inside(self, eye: np.ndarray, margin_rel: float = 0.0) -> bool:
        """Project vertices into the camera at ``eye`` looking at target;
        check that |x|/z <= tan(half_h) and |y|/z <= tan(half_v)."""
        d = (eye - self.target) / np.linalg.norm(eye - self.target)
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(d, world_up); right /= np.linalg.norm(right)
        up = np.cross(right, d);       up /= np.linalg.norm(up)
        diff = self.vertices - self.target
        z = np.linalg.norm(eye - self.target) - diff @ d  # depth from camera
        x = diff @ right
        y = diff @ up
        tan_h = math.tan(self.half_h * (1 - margin_rel))
        tan_v = math.tan(self.half_v * (1 - margin_rel))
        return bool(np.all(z > 0) and np.all(np.abs(x) <= z * tan_h + 1e-6)
                    and np.all(np.abs(y) <= z * tan_v + 1e-6))

    def test_close_eye_is_pushed_back(self):
        # Start absurdly close — the mesh would clip — and ensure --adjust pushes back.
        too_close = np.array([0.0, 0.0, 0.1])
        eye_adj = _adjust_eye_to_fit_mesh(
            too_close, self.target, self.vertices, self.half_v, self.half_h, margin=0.02,
        )
        assert np.linalg.norm(eye_adj - self.target) > np.linalg.norm(too_close - self.target)
        assert self._all_inside(eye_adj)

    def test_far_eye_is_pulled_in(self):
        far = np.array([0.0, 0.0, 50.0])
        eye_adj = _adjust_eye_to_fit_mesh(
            far, self.target, self.vertices, self.half_v, self.half_h, margin=0.02,
        )
        assert np.linalg.norm(eye_adj - self.target) < np.linalg.norm(far - self.target)
        assert self._all_inside(eye_adj)

    def test_minimal_radius_is_tight(self):
        # The chosen radius should be ε-close to the constraint boundary
        # (i.e. at least one vertex must sit near the frustum boundary).
        eye_adj = _adjust_eye_to_fit_mesh(
            self.eye, self.target, self.vertices, self.half_v, self.half_h, margin=0.02,
        )
        d = (eye_adj - self.target) / np.linalg.norm(eye_adj - self.target)
        world_up = np.array([0.0, 1.0, 0.0])
        right = np.cross(d, world_up); right /= np.linalg.norm(right)
        up = np.cross(right, d);       up /= np.linalg.norm(up)
        diff = self.vertices - self.target
        z = np.linalg.norm(eye_adj - self.target) - diff @ d
        ratio_h = np.abs(diff @ right) / np.maximum(z, 1e-9) / math.tan(self.half_h * 0.98)
        ratio_v = np.abs(diff @ up)    / np.maximum(z, 1e-9) / math.tan(self.half_v * 0.98)
        max_ratio = max(ratio_h.max(), ratio_v.max())
        # The tightest projecting vertex should sit *exactly* on the (margin-shrunk)
        # boundary (ratio = 1) or within numerical tolerance.
        assert 0.99 <= max_ratio <= 1.01, f"max ratio = {max_ratio}"

    def test_direction_preserved(self):
        eye_adj = _adjust_eye_to_fit_mesh(
            self.eye, self.target, self.vertices, self.half_v, self.half_h, margin=0.02,
        )
        d_orig = (self.eye - self.target) / np.linalg.norm(self.eye - self.target)
        d_adj = (eye_adj - self.target) / np.linalg.norm(eye_adj - self.target)
        np.testing.assert_allclose(d_orig, d_adj, atol=1e-9)


# ---------------------------------------------------------------------------
# 2. End-to-end render tests (require EGL GPU)
# ---------------------------------------------------------------------------

class TestRenderingWithAdjust:
    def setup_method(self):
        self.mesh = _make_test_mesh()
        # Two cameras at very different distances; the closer one would clip
        # without --adjust, the farther one would be too small.
        self.centers = np.array([
            [0.0, 0.0, 0.5],
            [0.0, 0.0, 30.0],
        ])
        self.targets = np.zeros_like(self.centers)

    def test_adjust_keeps_silhouette_inside_frame(self, tmp_path):
        args = _base_args(tmp_path, adjust=True)
        samples, intr = _render_or_skip(self.mesh, self.centers, self.targets, args, tmp_path)
        assert len(samples) == 2

        import imageio.v2 as imageio
        for s in samples:
            img = imageio.imread(tmp_path / "images" / s.image_name)
            alpha = img[..., 3]
            # No silhouette pixel may touch the image border with --adjust.
            # Allow tiny α (≤ 4) from quantisation noise; treat ≥ 5 as fg.
            assert alpha[0, :].max() < 5
            assert alpha[-1, :].max() < 5
            assert alpha[:, 0].max() < 5
            assert alpha[:, -1].max() < 5
            # Mesh must actually be visible.
            assert (alpha >= 5).sum() > 100

    def test_two_bg_alpha_has_no_dark_silhouette_fringe(self, tmp_path):
        # Render a single 2-triangle quad facing the camera. A flat surface
        # has uniform Lambertian shading across its visible area, so any
        # darkening at the silhouette rim is a pure rendering-pipeline
        # artefact (alpha pre-multiplication leaking into a binary mask).
        # With the new two-bg alpha recovery the rim must match the interior.
        plane = o3d.geometry.TriangleMesh()
        plane.vertices = o3d.utility.Vector3dVector(np.array([
            [-1.0, -1.0, 0.0],
            [ 1.0, -1.0, 0.0],
            [ 1.0,  1.0, 0.0],
            [-1.0,  1.0, 0.0],
        ]))
        plane.triangles = o3d.utility.Vector3iVector(np.array([[0, 1, 2], [0, 2, 3]]))
        plane.compute_vertex_normals()
        plane.paint_uniform_color([0.2, 0.6, 0.9])

        args = _base_args(tmp_path, adjust=False)
        centers = np.array([[0.0, 0.0, 5.0]])
        targets = np.zeros_like(centers)
        samples, _ = _render_or_skip(plane, centers, targets, args, tmp_path)

        import imageio.v2 as imageio
        from scipy.ndimage import binary_dilation

        img = imageio.imread(tmp_path / "images" / samples[0].image_name)
        rgb = img[..., :3].astype(np.float32)
        alpha = img[..., 3]
        # Use α >= 5 as the foreground predicate to ignore quantisation noise
        # at the 1-2/255 level that would otherwise pollute the rim with
        # bg-coloured pixels.
        fg = alpha >= 5
        assert fg.any(), "Mesh did not render at all"

        interior = ~binary_dilation(~fg, iterations=3) & fg
        rim = fg & ~interior
        assert interior.any() and rim.any(), "Plane silhouette not detected"

        lum = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2])
        gap = lum[interior].mean() - lum[rim].mean()
        # On a flat-facing 2-triangle quad with uniform shading the rim must
        # match the interior — a positive gap indicates fringe darkening.
        assert gap < 8.0, (
            f"Rim still darker than interior by {gap:.1f} luminance units on "
            "a flat-facing quad — alpha recovery is not eliminating the "
            "silhouette fringe."
        )

        # The mask must include genuinely partial-alpha pixels (anti-aliasing).
        partial = ((alpha >= 5) & (alpha < 250)).sum()
        assert partial > 0, f"Expected anti-aliased rim pixels, got {partial}"

        # Image corners must be pure background (alpha = 0).
        assert alpha[0, 0] == 0 and alpha[-1, -1] == 0
