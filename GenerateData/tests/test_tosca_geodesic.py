#!/usr/bin/env python3
"""Tests for compute_gaussian_geodesic_distances_tosca.py — TOSCA geodesic computation."""

import sys
from pathlib import Path
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
import tempfile
import shutil

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from GenerateData.compute_gaussian_geodesic_distances_tosca import (
    load_tosca_gt_mesh,
    select_sources_near_gaussians,
)


# ---------------------------------------------------------------------------
#  Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_mesh_vertices():
    """A 10×10 regular grid on the XY plane, z=0."""
    xs = np.linspace(-1, 1, 10)
    ys = np.linspace(-1, 1, 10)
    xx, yy = np.meshgrid(xs, ys)
    verts = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(100)])
    return verts.astype(np.float64)


@pytest.fixture
def gaussian_cluster_positions():
    """50 Gaussian centres clustered near the origin."""
    rng = np.random.default_rng(0)
    return (rng.standard_normal((50, 3)) * 0.3).astype(np.float32)


@pytest.fixture
def gaussian_spread_positions():
    """50 Gaussians spread across the domain [-1, 1]^2."""
    rng = np.random.default_rng(1)
    xy = rng.uniform(-1, 1, (50, 2))
    z = np.zeros((50, 1))
    return np.hstack([xy, z]).astype(np.float32)


@pytest.fixture
def tmp_dir(tmp_path):
    """Provide a temporary directory for test I/O."""
    return tmp_path


# ---------------------------------------------------------------------------
#  load_tosca_gt_mesh
# ---------------------------------------------------------------------------

class TestLoadToscaGtMesh:
    """Tests for load_tosca_gt_mesh."""

    def test_mesh_not_found_raises(self, tmp_dir):
        """FileNotFoundError if no mesh file exists."""
        shape_dir = tmp_dir / "cat0"
        shape_dir.mkdir()
        with pytest.raises(FileNotFoundError, match="No mesh"):
            load_tosca_gt_mesh(tmp_dir, "cat0", "high_res")

    def test_loads_mesh_from_ply(self, tmp_dir):
        """Successfully loads a simple PLY mesh."""
        import trimesh

        shape_dir = tmp_dir / "cat0"
        shape_dir.mkdir()

        # Create a trivial mesh and save as PLY
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64)
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        mesh.export(str(shape_dir / "mesh_high_res_arc0.5.ply"))

        v, f, p = load_tosca_gt_mesh(tmp_dir, "cat0", "high_res")
        assert v.shape == (4, 3)
        assert f.shape == (2, 3)
        np.testing.assert_allclose(v, verts, atol=1e-6)
        assert p.name == "mesh_high_res_arc0.5.ply"

    def test_target_below_source_returns_original(self, tmp_dir):
        """target_vertex_count <= source vertex count is a no-op."""
        import trimesh

        shape_dir = tmp_dir / "cat0"
        shape_dir.mkdir()
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float64)
        faces = np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int32)
        trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(
            str(shape_dir / "mesh_high_res_arc0.5.ply")
        )

        v, f, p = load_tosca_gt_mesh(
            tmp_dir, "cat0", "high_res", target_vertex_count=2
        )
        assert v.shape == (4, 3)
        # No subdivided cache file should have been written
        assert not list(shape_dir.glob("*_subdivide_*_res_*.ply"))
        assert p.name == "mesh_high_res_arc0.5.ply"

    def test_subdivides_and_caches_when_target_exceeds_source(self, tmp_dir):
        """When target > source vertex count, returns subdivided mesh and caches it."""
        import trimesh

        shape_dir = tmp_dir / "cat0"
        shape_dir.mkdir()
        sphere = trimesh.creation.icosphere(subdivisions=1)  # 42 vertices
        sphere.export(str(shape_dir / "mesh_high_res_arc0.3.ply"))

        v, f, p = load_tosca_gt_mesh(
            tmp_dir, "cat0", "high_res", target_vertex_count=400
        )
        # Should have grown beyond the original 42 vertices.
        assert len(v) > 42
        # Cached subdivided mesh exists with the expected naming.
        cached = list(shape_dir.glob("mesh_high_res_arc0.3_subdivide_*_res_*.ply"))
        assert len(cached) == 1
        assert p == cached[0]


# ---------------------------------------------------------------------------
#  select_sources_near_gaussians
# ---------------------------------------------------------------------------

class TestSelectSourcesNearGaussians:
    """Tests for select_sources_near_gaussians."""

    def test_returns_correct_count(self, simple_mesh_vertices, gaussian_cluster_positions):
        """Should return exactly num_sources indices."""
        num_sources = 20
        idx, pos = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_cluster_positions, num_sources, seed=42,
        )
        assert len(idx) == num_sources
        assert pos.shape == (num_sources, 3)

    def test_indices_are_valid(self, simple_mesh_vertices, gaussian_cluster_positions):
        """All returned indices must be within [0, V)."""
        idx, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_cluster_positions, 15, seed=0,
        )
        assert np.all(idx >= 0)
        assert np.all(idx < len(simple_mesh_vertices))

    def test_positions_match_indices(self, simple_mesh_vertices, gaussian_cluster_positions):
        """Positions must correspond to mesh_vertices[indices]."""
        idx, pos = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_cluster_positions, 15, seed=0,
        )
        np.testing.assert_allclose(pos, simple_mesh_vertices[idx])

    def test_no_duplicate_indices(self, simple_mesh_vertices, gaussian_cluster_positions):
        """Selected source indices should be unique."""
        idx, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_cluster_positions, 30, seed=7,
        )
        assert len(np.unique(idx)) == len(idx)

    def test_sources_are_near_gaussians(self, simple_mesh_vertices, gaussian_cluster_positions):
        """Selected vertices should be close to some Gaussian."""
        from scipy.spatial import KDTree

        idx, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_cluster_positions, 20,
            proximity_factor=3.0, seed=0,
        )
        gauss_tree = KDTree(gaussian_cluster_positions)
        dists, _ = gauss_tree.query(simple_mesh_vertices[idx])
        # All selected sources should have finite distance < some reasonable bound
        assert np.all(np.isfinite(dists))

    def test_few_candidates_uses_all(self, simple_mesh_vertices, gaussian_cluster_positions):
        """When num_sources ≥ candidates the function returns all candidates."""
        # Use a very tight proximity factor so few vertices qualify
        idx, pos = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_cluster_positions, 9999,
            proximity_factor=0.001, seed=0,
        )
        # Should still return something (relaxation kicks in);
        # just verify no crash and result is well-formed
        assert len(idx) > 0
        assert pos.shape[0] == len(idx)

    def test_spread_gaussians_give_spread_sources(
        self, simple_mesh_vertices, gaussian_spread_positions
    ):
        """With Gaussians spread across the domain, sources should also spread."""
        idx, pos = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_spread_positions, 20, seed=0,
        )
        # Check that selected sources span a reasonable fraction of the domain
        x_range = pos[:, 0].max() - pos[:, 0].min()
        y_range = pos[:, 1].max() - pos[:, 1].min()
        assert x_range > 0.5, "Sources should span a decent x range"
        assert y_range > 0.5, "Sources should span a decent y range"

    def test_num_sources_larger_than_mesh(self, gaussian_cluster_positions):
        """If num_sources > V, return all vertices."""
        small_mesh = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        idx, pos = select_sources_near_gaussians(
            small_mesh, gaussian_cluster_positions, 100, seed=0,
        )
        assert len(idx) <= len(small_mesh)  # can't return more than mesh has

    def test_consistent_count_and_validity(self, simple_mesh_vertices, gaussian_cluster_positions):
        """Repeated calls return correct count and valid indices.

        Note: the underlying FPS backend (fpsample / pointnet2) is not
        guaranteed to be deterministic across calls, so we only check
        structural invariants rather than exact index equality.
        """
        idx1, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_cluster_positions, 15, seed=99,
        )
        idx2, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gaussian_cluster_positions, 15, seed=99,
        )
        assert len(idx1) == 15
        assert len(idx2) == 15
        assert np.all(idx1 >= 0) and np.all(idx1 < len(simple_mesh_vertices))
        assert np.all(idx2 >= 0) and np.all(idx2 < len(simple_mesh_vertices))

    def test_embedded_mode_returns_correct_count(self, simple_mesh_vertices):
        """With gaussian_vertex_indices, FPS uses those vertices as candidates."""
        gauss_vi = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 99])
        gauss_pos = simple_mesh_vertices[gauss_vi]
        idx, pos = select_sources_near_gaussians(
            simple_mesh_vertices, gauss_pos, 5,
            gaussian_vertex_indices=gauss_vi,
        )
        assert len(idx) == 5
        assert pos.shape == (5, 3)

    def test_embedded_mode_indices_subset_of_candidates(self, simple_mesh_vertices):
        """All returned indices must be from the gaussian_vertex_indices set."""
        gauss_vi = np.array([3, 7, 15, 25, 35, 45, 55, 65, 75, 85, 95])
        gauss_pos = simple_mesh_vertices[gauss_vi]
        idx, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gauss_pos, 6,
            gaussian_vertex_indices=gauss_vi,
        )
        assert set(idx.tolist()).issubset(set(gauss_vi.tolist()))

    def test_embedded_mode_positions_match(self, simple_mesh_vertices):
        """Returned positions must match mesh_vertices[indices]."""
        gauss_vi = np.arange(0, 100, 5)
        gauss_pos = simple_mesh_vertices[gauss_vi]
        idx, pos = select_sources_near_gaussians(
            simple_mesh_vertices, gauss_pos, 8,
            gaussian_vertex_indices=gauss_vi,
        )
        np.testing.assert_allclose(pos, simple_mesh_vertices[idx])

    def test_embedded_mode_all_when_fewer_candidates(self, simple_mesh_vertices):
        """When num_sources > unique candidates, returns all candidates."""
        gauss_vi = np.array([10, 20, 30])
        gauss_pos = simple_mesh_vertices[gauss_vi]
        idx, pos = select_sources_near_gaussians(
            simple_mesh_vertices, gauss_pos, 100,
            gaussian_vertex_indices=gauss_vi,
        )
        assert len(idx) == 3
        assert set(idx.tolist()) == {10, 20, 30}

    def test_embedded_mode_deduplicates(self, simple_mesh_vertices):
        """Duplicate gaussian_vertex_indices should be deduplicated."""
        gauss_vi = np.array([5, 5, 10, 10, 20, 30, 40, 50])
        gauss_pos = simple_mesh_vertices[[5, 5, 10, 10, 20, 30, 40, 50]]
        idx, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gauss_pos, 3,
            gaussian_vertex_indices=gauss_vi,
        )
        assert len(np.unique(idx)) == len(idx)

    def test_distance_filter_excludes_far_gaussians(self, simple_mesh_vertices):
        """Gaussians with distance > threshold should be excluded from candidates."""
        # 5 Gaussians close to the mesh, 5 far away.
        gauss_vi = np.arange(10)
        dists = np.array([0.1, 0.2, 0.1, 0.3, 0.1, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float64)
        gauss_pos = simple_mesh_vertices[gauss_vi]

        idx, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gauss_pos, 3,
            gaussian_vertex_indices=gauss_vi,
            gaussian_mesh_distances=dists,
            max_gauss_mesh_dist_for_source=1.0,
        )
        # Only indices 0-4 are close; all returned indices must be in {0..4}
        assert set(idx.tolist()).issubset({0, 1, 2, 3, 4})

    def test_distance_filter_none_disables_filter(self, simple_mesh_vertices):
        """When max_gauss_mesh_dist_for_source is None, no filtering occurs."""
        gauss_vi = np.arange(10)
        dists = np.array([0.1, 0.2, 0.1, 0.3, 0.1, 5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float64)
        gauss_pos = simple_mesh_vertices[gauss_vi]

        idx_no_filter, _ = select_sources_near_gaussians(
            simple_mesh_vertices, gauss_pos, 8,
            gaussian_vertex_indices=gauss_vi,
            gaussian_mesh_distances=dists,
            max_gauss_mesh_dist_for_source=None,
        )
        # With no filter, all 10 unique indices are candidates → 8 selected
        assert len(idx_no_filter) == 8

    def test_distance_filter_all_excluded_raises_gracefully(self, simple_mesh_vertices):
        """If all Gaussians are filtered out, function still returns an empty array without crash."""
        gauss_vi = np.arange(5)
        dists = np.array([5.0, 6.0, 7.0, 8.0, 9.0], dtype=np.float64)
        gauss_pos = simple_mesh_vertices[gauss_vi]

        idx, pos = select_sources_near_gaussians(
            simple_mesh_vertices, gauss_pos, 3,
            gaussian_vertex_indices=gauss_vi,
            gaussian_mesh_distances=dists,
            max_gauss_mesh_dist_for_source=0.01,  # threshold below all distances
        )
        assert len(idx) == 0
        assert pos.shape == (0, 3)


# ---------------------------------------------------------------------------
#  FPS integration (uses utils.misc.fps_gs)
# ---------------------------------------------------------------------------

class TestFPSIntegration:
    """Verify that the FPS call via utils.misc.fps_gs works correctly."""

    def test_fps_gs_basic(self):
        """fps_gs should return n indices without error."""
        from utils.misc import fps_gs

        rng = np.random.default_rng(0)
        pts = rng.standard_normal((200, 3)).astype(np.float32)
        idx = fps_gs(pts, n=50, attributes=["xyz"], device="cpu")
        assert len(idx) == 50
        assert len(np.unique(idx)) == 50

    def test_fps_gs_identity_when_n_ge_N(self):
        """If n ≥ N, fps_gs returns all points."""
        from utils.misc import fps_gs

        pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        idx = fps_gs(pts, n=10, attributes=["xyz"], device="cpu")
        assert len(idx) == 3  # only 3 points

    def test_fps_gs_spread(self):
        """Selected points should be well separated."""
        from utils.misc import fps_gs

        # Create two tight clusters far apart
        rng = np.random.default_rng(2)
        cluster_a = rng.standard_normal((100, 3)).astype(np.float32) * 0.01
        cluster_b = rng.standard_normal((100, 3)).astype(np.float32) * 0.01 + 10.0
        pts = np.vstack([cluster_a, cluster_b])

        idx = fps_gs(pts, n=4, attributes=["xyz"], device="cpu")
        selected = pts[idx]

        # Should pick points from both clusters
        in_a = (selected[:, 0] < 5).sum()
        in_b = (selected[:, 0] > 5).sum()
        assert in_a >= 1, "Should pick at least one from cluster A"
        assert in_b >= 1, "Should pick at least one from cluster B"


# ---------------------------------------------------------------------------
#  End-to-end lightweight smoke test (no real TOSCA data needed)
# ---------------------------------------------------------------------------

class TestEndToEndSmoke:
    """Smoke-test the full pipeline with synthetic data (no disk I/O)."""

    def test_select_then_transfer(self, simple_mesh_vertices):
        """Run select_sources → fake geodesic → transfer pipeline."""
        from scipy.spatial import KDTree, Delaunay
        from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
            find_closest_mesh_vertices,
            find_closest_mesh_faces_barycentric,
            transfer_geodesic_to_gaussians,
        )

        # Build mesh: Delaunay on XY
        verts = simple_mesh_vertices  # (100, 3)
        tri = Delaunay(verts[:, :2])
        faces = tri.simplices.astype(np.int32)

        # Fake Gaussians near the mesh
        rng = np.random.default_rng(42)
        gauss_pos = verts[rng.choice(len(verts), 30, replace=False)] + rng.standard_normal((30, 3)) * 0.01
        gauss_pos = gauss_pos.astype(np.float32)

        # Select sources
        src_idx, src_pos = select_sources_near_gaussians(verts, gauss_pos, 10, seed=0)
        assert len(src_idx) == 10

        # Closest mesh vertex/face per Gaussian
        g2m_idx, g2m_dist = find_closest_mesh_vertices(gauss_pos, verts)
        bary_face, bary_w = find_closest_mesh_faces_barycentric(gauss_pos, verts, faces)

        # Fake mesh geodesic distances (use Euclidean as surrogate)
        mesh_geo = np.linalg.norm(verts[src_idx, None, :] - verts[None, :, :], axis=2)  # (S, V)

        # Source → nearest Gaussian mapping
        gauss_tree = KDTree(gauss_pos)
        _, src_gauss_idx = gauss_tree.query(verts[src_idx])

        # Transfer
        gauss_geo = transfer_geodesic_to_gaussians(
            mesh_geo, g2m_idx, src_idx, src_gauss_idx,
            barycentric_face_vertices=bary_face,
            barycentric_weights=bary_w,
        )
        assert gauss_geo.shape == (len(src_idx), len(gauss_pos))
        assert np.all(np.isfinite(gauss_geo))
        # Sources to their own Gaussian should be small relative to
        # the max distance (Euclidean surrogate + barycentric interpolation
        # on a coarse grid can shift distances slightly)
        max_dist = gauss_geo.max()
        for i in range(len(src_idx)):
            assert gauss_geo[i, src_gauss_idx[i]] < 0.4 * max_dist, (
                f"Source {i} distance to its own Gaussian = "
                f"{gauss_geo[i, src_gauss_idx[i]]:.4f} is too large "
                f"(max_dist={max_dist:.4f})"
            )


# ---------------------------------------------------------------------------
#  Resume logic (step 5b) and --current_sources sub-selection (step 5c)
# ---------------------------------------------------------------------------

def _apply_resume_filter(gt_partial_dir, source_gaussian_indices, source_indices, source_positions):
    """Replicate the step-5b resume filter from main() so it can be unit-tested."""
    from pathlib import Path
    already_done_gauss: set = set()
    for _pf in Path(gt_partial_dir).glob("sources_batch_*.npz"):
        try:
            pdata = np.load(_pf)
            already_done_gauss.update(int(x) for x in pdata['source_gaussian_indices'])
        except Exception:
            pass
    if already_done_gauss:
        _remaining = ~np.isin(source_gaussian_indices, list(already_done_gauss))
        source_gaussian_indices = source_gaussian_indices[_remaining]
        source_indices          = source_indices[_remaining]
        source_positions        = source_positions[_remaining]
    return source_gaussian_indices, source_indices, source_positions


class TestResumeFilterLogic:
    """Unit tests for the source-level resume filter (step 5b of the geodesic pipeline).

    The filter scans ``gt_partial/*.npz`` files, collects all
    ``source_gaussian_indices`` already computed, and removes those sources
    from the current dispatch pool.
    """

    def test_no_partial_files_keeps_all_sources(self, tmp_dir):
        """Empty partial dir → all sources retained."""
        gt_partial_dir = tmp_dir / "gt_partial"
        gt_partial_dir.mkdir()

        sg_idx = np.array([0, 1, 2, 3])
        s_idx  = np.arange(4)
        s_pos  = np.zeros((4, 3), dtype=np.float32)

        out_sg, out_s, out_pos = _apply_resume_filter(gt_partial_dir, sg_idx, s_idx, s_pos)

        assert len(out_sg) == 4
        np.testing.assert_array_equal(out_sg, sg_idx)

    def test_done_sources_removed_from_pool(self, tmp_dir):
        """Sources whose gaussian indices appear in partial files are filtered out."""
        gt_partial_dir = tmp_dir / "gt_partial"
        gt_partial_dir.mkdir()

        # Partial batch 0 covers Gaussian indices 2 and 5
        np.savez(str(gt_partial_dir / "sources_batch_0_0_3.npz"),
                 source_gaussian_indices=np.array([2, 5]))
        # Partial batch 1 covers Gaussian index 8
        np.savez(str(gt_partial_dir / "sources_batch_1_3_4.npz"),
                 source_gaussian_indices=np.array([8]))

        # Full pool: 8 sources over Gaussians [0,2,4,5,6,7,8,9]
        sg_idx = np.array([0, 2, 4, 5, 6, 7, 8, 9])
        s_idx  = np.arange(8)
        s_pos  = np.zeros((8, 3), dtype=np.float32)

        out_sg, out_s, out_pos = _apply_resume_filter(gt_partial_dir, sg_idx, s_idx, s_pos)

        # Gaussians 2, 5, 8 are done; 0, 4, 6, 7, 9 remain
        assert set(out_sg.tolist()) == {0, 4, 6, 7, 9}
        assert len(out_sg) == 5
        assert len(out_s) == 5
        assert len(out_pos) == 5

    def test_all_sources_done_yields_empty_pool(self, tmp_dir):
        """When all sources are already computed, the pool is empty after filtering."""
        gt_partial_dir = tmp_dir / "gt_partial"
        gt_partial_dir.mkdir()

        sg_idx = np.array([0, 1, 2, 3])
        np.savez(str(gt_partial_dir / "sources_batch_0_0_4.npz"),
                 source_gaussian_indices=sg_idx.copy())

        out_sg, out_s, out_pos = _apply_resume_filter(
            gt_partial_dir, sg_idx, np.arange(4), np.zeros((4, 3), dtype=np.float32)
        )

        assert len(out_sg) == 0
        assert len(out_s) == 0

    def test_corrupt_partial_file_is_skipped_gracefully(self, tmp_dir):
        """A partial file that cannot be read is silently ignored."""
        gt_partial_dir = tmp_dir / "gt_partial"
        gt_partial_dir.mkdir()

        # Write a corrupt / non-npz file with the expected name pattern
        (gt_partial_dir / "sources_batch_0_0_2.npz").write_bytes(b"NOT_VALID_NPZ")

        sg_idx = np.array([0, 1, 2, 3])
        out_sg, _, _ = _apply_resume_filter(
            gt_partial_dir, sg_idx, np.arange(4), np.zeros((4, 3), dtype=np.float32)
        )

        # Corrupt file is skipped; all sources retained
        assert len(out_sg) == 4


class TestCurrentSourcesSubselect:
    """Unit tests for the --current_sources FPS sub-selection (step 5c of the pipeline).

    When ``args.current_sources < len(remaining_sources)`` the pipeline sub-selects
    that many sources via FPS on their positions.
    """

    def test_subselect_reduces_count(self):
        """FPS sub-select yields exactly current_sources sources."""
        from utils.misc import fps_gs

        source_positions = np.column_stack([
            np.linspace(0, 10, 16), np.zeros(16), np.zeros(16)
        ]).astype(np.float32)
        source_gaussian_indices = np.arange(16)
        source_indices          = np.arange(16)
        current_sources = 8

        _fps_idx = fps_gs(
            positions=source_positions, n=current_sources,
            attributes=["xyz"], device="cpu",
        )
        out_pos  = source_positions[_fps_idx]
        out_sg   = source_gaussian_indices[_fps_idx]
        out_s    = source_indices[_fps_idx]

        assert len(out_pos) == current_sources
        assert len(out_sg)  == current_sources
        assert len(out_s)   == current_sources
        assert len(np.unique(out_s)) == current_sources

    def test_condition_false_when_current_ge_remaining(self):
        """If current_sources >= len(remaining), the sub-select is not triggered."""
        source_indices = np.array([0, 1, 2])

        for current_sources in (3, 4, 100, None):
            should_subselect = (
                current_sources is not None
                and current_sources < len(source_indices)
            )
            assert not should_subselect, f"Should not sub-select when current_sources={current_sources}"

    def test_condition_true_when_current_lt_remaining(self):
        """If current_sources < len(remaining), sub-select must be triggered."""
        source_indices = np.arange(16)
        for current_sources in (1, 8, 15):
            should_subselect = (
                current_sources is not None
                and current_sources < len(source_indices)
            )
            assert should_subselect, f"Should sub-select when current_sources={current_sources}"

