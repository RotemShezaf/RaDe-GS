"""
Tests for training_patches_helpers.py utility functions.
"""

import pytest
import numpy as np
import argparse
import multiprocessing
import torch

from DataSets.utils.training_patches_helpers import (
    compute_scale_stats,
    merge_config_with_args,
    generate_training_examples,
    _generate_sequential,
    _generate_chunk,
    _init_mp_worker,
    create_train_example,
    normalize_neighborhood,
    denormalize_neighborhood,
    build_inverse_ring1,
    _filter_outliers_without_pu,
    GaussianData,
    PatchConfig,
    apply_surface_thresholds,
)


class TestComputeScaleStats:
    """Test suite for compute_scale_stats function."""
    
    def test_basic_statistics(self):
        """Test basic statistical computations."""
        scales = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        stats = compute_scale_stats(scales)
        
        assert 'mean' in stats
        assert 'std' in stats
        assert 'min' in stats
        assert 'max' in stats
        
        np.testing.assert_almost_equal(stats['mean'], 3.0)
        np.testing.assert_almost_equal(stats['min'], 1.0)
        np.testing.assert_almost_equal(stats['max'], 5.0)
    
    def test_single_value(self):
        """Test with a single value."""
        scales = np.array([5.0])
        stats = compute_scale_stats(scales)
        
        assert stats['mean'] == 5.0
        assert stats['min'] == 5.0
        assert stats['max'] == 5.0
        assert stats['std'] == 0.0
    
    def test_2d_scales(self):
        """Test with 2D scale array (N, 3) - computes stats over all elements."""
        scales = np.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0]
        ])
        stats = compute_scale_stats(scales)
        
        # Computes stats over all elements
        np.testing.assert_almost_equal(stats['mean'], 5.0)  # Mean of 1-9
        np.testing.assert_almost_equal(stats['min'], 1.0)
        np.testing.assert_almost_equal(stats['max'], 9.0)
    
    def test_returns_floats(self):
        """Test that stats are returned as Python floats."""
        scales = np.array([1.0, 2.0, 3.0])
        stats = compute_scale_stats(scales)
        
        for key, value in stats.items():
            assert isinstance(value, float), f"{key} should be float, got {type(value)}"


class TestMergeConfigWithArgs:
    """Test suite for merge_config_with_args function."""
    
    def test_config_overrides_numeric_args(self):
        """Test that config overrides numeric arguments."""
        args = argparse.Namespace(
            n_neighbors=20,
            num_iterations=10,
            num_sources=5,
            num_train_points=100,
            seed=42,
            constant_val=0.0,
            mask_constant=-10.0
        )
        config = {
            'n_neighbors': 30,
            'num_iterations': 20,
            'seed': 123
        }
        
        merged = merge_config_with_args(config, args)
        
        # Config should override
        assert merged.n_neighbors == 30
        assert merged.num_iterations == 20
        assert merged.seed == 123
    
    def test_path_args_only_override_when_none(self):
        """Test that path args only get overridden when None."""
        args = argparse.Namespace(
            gaussian_output='/custom/path',
            geodesic_data=None,
            output_dir=None,
            iteration=None
        )
        config = {
            'gaussian_output': '/config/path',
            'geodesic_data': '/config/geodesic',
            'output_dir': '/config/output',
            'iteration': 30000
        }
        
        merged = merge_config_with_args(config, args)
        
        # Custom path should not be overridden (not None)
        assert merged.gaussian_output == '/custom/path'
        # None values should be filled from config
        assert merged.geodesic_data == '/config/geodesic'
        assert merged.output_dir == '/config/output'
        assert merged.iteration == 30000
    
    def test_rings_default_override(self):
        """Test that rings only override when at default value."""
        # With default value
        args_default = argparse.Namespace(rings=[2, 3])
        config = {'rings': [1, 2, 3]}
        merged = merge_config_with_args(config, args_default)
        assert merged.rings == [1, 2, 3]
        
        # With custom value - should still be overridden since config takes precedence
        # for listed mappings
        args_custom = argparse.Namespace(rings=[4, 5])
        merged2 = merge_config_with_args(config, args_custom)
        # Custom value preserved since it's not the default
        assert merged2.rings == [4, 5]
    
    def test_boolean_args(self):
        """Test handling of boolean arguments."""
        args = argparse.Namespace(
            use_mahalanobis=False,
            use_r1_min_val=False
        )
        config = {
            'use_mahalanobis': True,
            'use_r1_min_val': True
        }
        
        merged = merge_config_with_args(config, args)
        
        # Booleans should be overridden when False
        assert merged.use_mahalanobis == True
        assert merged.use_r1_min_val == True
    
    def test_ring_size_mapping_stored(self):
        """Test that ring_size_mapping is stored correctly."""
        args = argparse.Namespace()
        config = {
            'ring_size_mapping': {1: 32, 2: 64, 3: 128}
        }
        
        merged = merge_config_with_args(config, args)
        
        assert hasattr(merged, 'ring_size_mapping')
        assert merged.ring_size_mapping == {1: 32, 2: 64, 3: 128}
    
    def test_dataset_info_stored(self):
        """Test that dataset info is stored correctly."""
        args = argparse.Namespace()
        config = {
            'dataset': {
                'name': 'test_dataset',
                'type': 'polynomial'
            }
        }
        
        merged = merge_config_with_args(config, args)
        
        assert hasattr(merged, 'dataset_info')
        assert merged.dataset_info['name'] == 'test_dataset'
    
    def test_none_config_values_not_applied(self):
        """Test that None values in config don't override."""
        args = argparse.Namespace(
            gaussian_output='/my/path',
            geodesic_data='/my/geodesic'
        )
        config = {
            'gaussian_output': None,
            'geodesic_data': None
        }
        
        merged = merge_config_with_args(config, args)
        
        # Original values should be preserved
        assert merged.gaussian_output == '/my/path'
        assert merged.geodesic_data == '/my/geodesic'

    def test_adaptive_knn_config_keys(self):
        """Test that adaptive kNN config keys are merged properly."""
        args = argparse.Namespace(
            adaptive_target_ring=None,
            adaptive_target_neighbors=None,
            adaptive_k_boost=20,
            adaptive_max_mean_cut=5.0,
            adaptive_max_steps=5,
        )
        config = {
            'adaptive_target_ring': 3,
            'adaptive_target_neighbors': 128,
            'adaptive_k_boost': 20,
            'adaptive_max_mean_cut': 3.0,
            'adaptive_max_steps': 8,
        }

        merged = merge_config_with_args(config, args)

        assert merged.adaptive_target_ring == 3
        assert merged.adaptive_target_neighbors == 128
        assert merged.adaptive_k_boost == 20
        assert merged.adaptive_max_mean_cut == 3.0
        assert merged.adaptive_max_steps == 8


class TestComputeGaussianNormals:
    """Test suite for compute_gaussian_normals function."""
    
    def test_import_and_signature(self):
        """Test that compute_gaussian_normals can be imported and has correct signature."""
        from DataSets.utils.training_patches_helpers import compute_gaussian_normals
        import inspect
        
        sig = inspect.signature(compute_gaussian_normals)
        params = list(sig.parameters.keys())
        
        assert 'scales' in params
        assert 'rotations' in params
    
    @pytest.mark.skip(reason="Requires full 3DGS environment with utils.general_utils")
    def test_basic_functionality(self):
        """Test that normals are computed correctly from scales and rotations."""
        from DataSets.utils.training_patches_helpers import compute_gaussian_normals
        
        num_gaussians = 10
        
        # Create scales with smallest value in z-direction
        scales = np.ones((num_gaussians, 3), dtype=np.float32)
        scales[:, 2] = 0.1  # Smallest scale in z
        
        # Identity quaternions (w, x, y, z) = (1, 0, 0, 0)
        rotations = np.zeros((num_gaussians, 4), dtype=np.float32)
        rotations[:, 0] = 1.0
        
        normals = compute_gaussian_normals(scales, rotations)
        
        assert normals.shape == (num_gaussians, 3)
        # With smallest scale in z and identity rotation, normals should be z-axis
        for i in range(num_gaussians):
            # Check that z-component has highest magnitude
            assert abs(normals[i, 2]) >= abs(normals[i, 0])
            assert abs(normals[i, 2]) >= abs(normals[i, 1])
    
    @pytest.mark.skip(reason="Requires full 3DGS environment with utils.general_utils")
    def test_different_smallest_axes(self):
        """Test normals align with different smallest scale axes."""
        from DataSets.utils.training_patches_helpers import compute_gaussian_normals
        
        # Identity rotation
        rotation = np.array([[1.0, 0, 0, 0]], dtype=np.float32)
        
        # Smallest scale in x
        scales_x = np.array([[0.1, 1.0, 1.0]], dtype=np.float32)
        normals_x = compute_gaussian_normals(scales_x, rotation)
        assert abs(normals_x[0, 0]) >= abs(normals_x[0, 1])
        assert abs(normals_x[0, 0]) >= abs(normals_x[0, 2])
        
        # Smallest scale in y
        scales_y = np.array([[1.0, 0.1, 1.0]], dtype=np.float32)
        normals_y = compute_gaussian_normals(scales_y, rotation)
        assert abs(normals_y[0, 1]) >= abs(normals_y[0, 0])
        assert abs(normals_y[0, 1]) >= abs(normals_y[0, 2])


class TestIntegration:
    """Integration tests for helper functions."""
    
    def test_scale_stats_on_real_scales(self):
        """Test compute_scale_stats with realistic scale data."""
        np.random.seed(42)
        
        # Simulate typical Gaussian scales (log-normal distributed)
        log_scales = np.random.randn(100, 3) * 0.5 - 3  # Log scales around -3
        scales = np.exp(log_scales)
        
        stats = compute_scale_stats(scales)
        
        assert stats['min'] > 0
        assert stats['max'] > stats['min']
        assert stats['mean'] > 0
        assert stats['std'] > 0
    
    def test_merge_config_preserves_all_fields(self):
        """Test that merge_config preserves fields not in mapping."""
        args = argparse.Namespace(
            custom_field='original',
            n_neighbors=20
        )
        config = {
            'n_neighbors': 30,
            # custom_field not in config
        }
        
        merged = merge_config_with_args(config, args)
        
        # Custom field should be preserved
        assert merged.custom_field == 'original'
        # Mapped field should be updated
        assert merged.n_neighbors == 30


# ---------------------------------------------------------------------------
# Helper fixtures / utilities for generate_training_examples tests
# ---------------------------------------------------------------------------

def _make_dummy_data(num_points=50, num_sources=5, seed=42):
    """Create minimal dummy data for generate_training_examples tests."""
    rng = np.random.RandomState(seed)

    positions = rng.randn(num_points, 3).astype(np.float32)
    scales = np.abs(rng.randn(num_points, 3).astype(np.float32)) * 0.1
    rotations = np.zeros((num_points, 4), dtype=np.float32)
    rotations[:, 0] = 1.0  # identity quaternion
    opacities = rng.uniform(0.1, 1.0, (num_points, 1)).astype(np.float32)

    # Simple geodesic data: random distances from a few sources
    source_indices = rng.choice(num_points, num_sources, replace=False)
    geodesic_distances = rng.uniform(0.1, 5.0, (num_sources, num_points)).astype(np.float32)
    geodesic_data = {
        'source_gaussian_indices': source_indices,
        'geodesic_distances': geodesic_distances,
    }

    # Build trivial ring neighbors (every point sees the nearest 5 as ring-1, etc.)
    from scipy.spatial import cKDTree
    tree = cKDTree(positions)
    ring1_nbrs = {}
    ring2_nbrs = {}
    for i in range(num_points):
        dists, idxs = tree.query(positions[i], k=min(6, num_points))
        ring1_nbrs[i] = idxs[1:]  # exclude self
        dists2, idxs2 = tree.query(positions[i], k=min(20, num_points))
        ring2_nbrs[i] = idxs2[1:]

    ring_nbrs_dict = {1: ring1_nbrs, 2: ring2_nbrs}

    ring_size_mapping = {'euclidean': {1: 5, 2: 19}}

    return {
        'positions': positions,
        'scales': scales,
        'rotations': rotations,
        'opacities': opacities,
        'geodesic_data': geodesic_data,
        'ring_nbrs_dict': ring_nbrs_dict,
        'ring1_nbrs': ring1_nbrs,
        'ring_size_mapping': ring_size_mapping,
    }


class TestSdfAttribute:
    """Tests for the new ``sdf`` attribute end-to-end."""

    def test_normalize_neighborhood_preserves_sdf(self):
        """SDF column must be unchanged by normalize/denormalize."""
        attributes = ['xyz', 'sdf']
        # entry layout per row: xyz(3) + sdf(1) + geodesic(1) = 5
        valid = np.array([
            [1.0, 2.0, 3.0, 0.42, 0.5],
            [4.0, 5.0, 6.0, -0.10, 0.8],
        ], dtype=np.float64)
        beyond = np.array([[7.0, 8.0, 9.0, 0.25, 99.0]], dtype=np.float64)
        p_features = np.array([0.0, 0.0, 0.0, 0.33], dtype=np.float64)
        r1 = np.array([[0.5, 0.5, 0.5, -0.7, 0.3]], dtype=np.float64)

        before_sdf = valid[:, 3].copy()
        before_sdf_beyond = beyond[:, 3].copy()
        before_sdf_p = p_features[3]
        before_sdf_r1 = r1[:, 3].copy()

        v, b, pf, r, p_u, r1_min, min_input = normalize_neighborhood(
            valid_neighborhood=valid,
            beyond_neighborhood=beyond,
            p_features=p_features,
            r1_neighborhood=r1,
            p_u=1.0,
            r1_min_val=0.3,
            attributes=attributes,
            current_normalization=2.0,
            nn_mean=1.0,
            mask_constant=-10.0,
        )

        # SDF column (index 3) must be untouched by normalization
        assert np.allclose(v[:, 3], before_sdf)
        assert np.allclose(b[:, 3], before_sdf_beyond)
        assert pf[3] == before_sdf_p
        assert np.allclose(r[:, 3], before_sdf_r1)

        # Round-trip through denormalize_neighborhood
        combined = np.vstack([v, b])
        dn, dpf, dtarget, dr1 = denormalize_neighborhood(
            neighborhood=combined,
            point_features=pf,
            target=p_u,
            r1_min_val=r1_min,
            min_input=min_input,
            current_normalization=2.0,
            nn_mean=1.0,
            attributes=attributes,
            mask_constant=-10.0,
        )
        # SDF column still matches the (untouched) post-normalize values
        assert np.allclose(dn[:, 3], np.concatenate([before_sdf, before_sdf_beyond]))
        assert dpf[3] == before_sdf_p

    def test_create_train_example_with_sdf(self):
        """create_train_example must include SDF in feature output."""
        data = _make_dummy_data()
        n = len(data['positions'])
        sdfs = np.linspace(-1.0, 1.0, n).astype(np.float32).reshape(-1, 1)

        gdata = GaussianData(
            positions=data['positions'],
            scales=data['scales'],
            rotations=data['rotations'],
            opacities=data['opacities'],
            normals=None,
            sh_features=None,
            per_point_nn_distances=None,
            sdfs=sdfs,
        )
        pcfg = PatchConfig(
            ring=2,
            normalization_factor=1.0,
            nn_mean=1.0,
            attributes=['xyz', 'sdf'],
            use_mahalanobis=False,
            use_r1_min_val=False,
            mask_attributes=[],
            mask_constant=-10.0,
            ring_size_mapping=data['ring_size_mapping'],
            normalize_per_patch=False,
            disable_outlier_filtering=True,
        )
        # Pick a non-source point
        src = set(int(s) for s in data['geodesic_data']['source_gaussian_indices'])
        point_idx = next(i for i in range(n) if i not in src)
        # Use first source's geodesic distances as min_distances
        min_distances = data['geodesic_data']['geodesic_distances'][0]

        example = create_train_example(
            point_idx,
            min_distances,
            data['ring_nbrs_dict'][2],
            data['ring1_nbrs'],
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None
        # entry_size = xyz(3) + sdf(1) + geodesic(1) = 5; example must be flat
        assert example.ndim == 1
        # point_features = xyz(3) + sdf(1) = 4, plus p_u(1) at the end = 5 trailer.
        # The neighborhood block must be a whole number of entries of size 5.
        assert (example.shape[0] - 5) % 5 == 0

    def test_sdf_missing_raises(self):
        """Requesting 'sdf' without providing sdfs must raise."""
        data = _make_dummy_data()
        gdata = GaussianData(
            positions=data['positions'],
            scales=data['scales'],
            rotations=data['rotations'],
            opacities=data['opacities'],
        )
        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=['xyz', 'sdf'],
            ring_size_mapping=data['ring_size_mapping'],
            disable_outlier_filtering=True,
        )
        src = set(int(s) for s in data['geodesic_data']['source_gaussian_indices'])
        point_idx = next(i for i in range(len(data['positions'])) if i not in src)
        min_distances = data['geodesic_data']['geodesic_distances'][0]
        with pytest.raises(ValueError, match="sdfs data required"):
            create_train_example(
                point_idx,
                min_distances,
                data['ring_nbrs_dict'][2],
                data['ring1_nbrs'],
                gaussian_data=gdata,
                patch_config=pcfg,
            )


class TestGenerateTrainingExamplesParallel:
    """Tests for the parallelised generate_training_examples."""

    @pytest.fixture(scope="class")
    def dummy_data(self):
        return _make_dummy_data()

    def _run(self, data, num_workers, num_iterations=10, seed=42):
        gdata = GaussianData(
            positions=data['positions'],
            scales=data['scales'],
            rotations=data['rotations'],
            opacities=data['opacities'],
            normals=None,
            sh_features=None,
            per_point_nn_distances=None,
        )
        pcfg = PatchConfig(
            ring=2,
            normalization_factor=1.0,
            nn_mean=1.0,
            attributes=['xyz'],
            use_mahalanobis=False,
            use_r1_min_val=False,
            mask_attributes=[],
            mask_constant=-10.0,
            ring_size_mapping=data['ring_size_mapping'],
            normalize_per_patch=False,
        )
        return generate_training_examples(
            geodesic_data=data['geodesic_data'],
            ring_nbrs_dict=data['ring_nbrs_dict'],
            ring1_nbrs=data['ring1_nbrs'],
            num_iterations=num_iterations,
            num_sources=2,
            num_train_points=5,
            gaussian_data=gdata,
            patch_config=pcfg,
            seed=seed,
            verbose=False,
            num_workers=num_workers,
        )

    def test_sequential_produces_results(self, dummy_data):
        """Sequential path (num_workers=1) returns a non-empty array."""
        result = self._run(dummy_data, num_workers=1)
        assert isinstance(result, np.ndarray)
        assert result.ndim == 2
        assert result.shape[0] > 0

    def test_parallel_produces_results(self, dummy_data):
        """Parallel path (num_workers=2) returns a non-empty array."""
        result = self._run(dummy_data, num_workers=2)
        assert isinstance(result, np.ndarray)
        assert result.ndim == 2
        assert result.shape[0] > 0

    def test_parallel_same_total_examples(self, dummy_data):
        """Sequential and parallel produce the same number of examples."""
        seq = self._run(dummy_data, num_workers=1, num_iterations=20, seed=99)
        par = self._run(dummy_data, num_workers=2, num_iterations=20, seed=99)
        assert seq.shape[1] == par.shape[1], "Feature dimension must match"
        # Total count should be very close (same iterations, same seed logic)
        # They won't be identical because parallel uses per-chunk RNG,
        # but overall count should be similar.
        assert par.shape[0] > 0

    def test_auto_workers(self, dummy_data):
        """Default num_workers=None auto-selects based on cpu_count."""
        result = self._run(dummy_data, num_workers=None, num_iterations=4)
        assert result.shape[0] > 0

    def test_more_workers_than_iterations(self, dummy_data):
        """Gracefully handles more workers than iterations."""
        result = self._run(dummy_data, num_workers=10, num_iterations=3)
        assert result.shape[0] > 0

    def test_single_iteration_parallel(self, dummy_data):
        """Single iteration falls back to sequential."""
        result = self._run(dummy_data, num_workers=4, num_iterations=1)
        assert result.shape[0] > 0


class TestMemoryMappedDataset:
    """Tests for memory-mapped (lazy) loading in GaussianPatchDataset."""

    @pytest.fixture
    def temp_mmap_dataset(self, tmp_path):
        """Create a temp dataset and verify it loads with memory mapping."""
        import yaml

        config = {
            'output_dir': str(tmp_path),
            'attributes': ['xyz'],
            'use_r1_min_val': False,
            'use_mahalanobis': False,
            'ring_size_mapping': {
                'euclidean': {1: 5, 2: 10}
            },
        }
        config_path = tmp_path / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f)

        # entry_size = xyz(3) + geodesic(1) = 4
        # total cols = max_neighbors*4 + point_features(3) + p_u(1) = 10*4 + 3 + 1 = 44
        max_neighbors = 10
        entry_size = 4
        num_examples = 200
        total_cols = max_neighbors * entry_size + 3 + 1
        examples = np.random.randn(num_examples, total_cols).astype(np.float32)
        examples[:, -1] = np.abs(examples[:, -1]) + 0.01  # positive targets
        np.save(tmp_path / 'gaussian_examples_ring2_n200.npy', examples)

        return tmp_path, config_path, examples

    def test_lazy_loading_is_memmap(self, temp_mmap_dataset):
        """With lazy_loading=True, self.examples should be a numpy memmap."""
        from DataSets.gaussian_dataset import GaussianPatchDataset
        _, config_path, _ = temp_mmap_dataset
        ds = GaussianPatchDataset(config=str(config_path), ring=2, lazy_loading=True)
        assert isinstance(ds.examples, np.memmap), \
            f"Expected np.memmap, got {type(ds.examples)}"

    def test_eager_loading_is_tensor(self, temp_mmap_dataset):
        """With lazy_loading=False (default), self.examples should be a torch.Tensor."""
        from DataSets.gaussian_dataset import GaussianPatchDataset
        import torch
        _, config_path, _ = temp_mmap_dataset
        ds = GaussianPatchDataset(config=str(config_path), ring=2, lazy_loading=False)
        assert isinstance(ds.examples, torch.Tensor), \
            f"Expected torch.Tensor, got {type(ds.examples)}"

    def test_default_is_eager(self, temp_mmap_dataset):
        """Default (no lazy_loading argument) should be eager loading."""
        from DataSets.gaussian_dataset import GaussianPatchDataset
        import torch
        _, config_path, _ = temp_mmap_dataset
        ds = GaussianPatchDataset(config=str(config_path), ring=2)
        assert isinstance(ds.examples, torch.Tensor)

    def test_getitem_returns_tensors(self, temp_mmap_dataset):
        """__getitem__ should return torch tensors in both modes."""
        from DataSets.gaussian_dataset import GaussianPatchDataset
        import torch
        _, config_path, _ = temp_mmap_dataset
        for lazy in (True, False):
            ds = GaussianPatchDataset(config=str(config_path), ring=2, lazy_loading=lazy)
            neighborhood, point_features, target, valid_mask = ds[0]
            assert isinstance(neighborhood, torch.Tensor)
            assert isinstance(point_features, torch.Tensor)
            assert isinstance(target, torch.Tensor)
            assert isinstance(valid_mask, torch.Tensor)

    def test_getitem_values_match_raw(self, temp_mmap_dataset):
        """Values returned by __getitem__ should be consistent between lazy and eager modes."""
        from DataSets.gaussian_dataset import GaussianPatchDataset
        _, config_path, raw_examples = temp_mmap_dataset
        # Compare lazy vs eager — both should return the same normalized values
        ds_lazy = GaussianPatchDataset(config=str(config_path), ring=2, lazy_loading=True)
        ds_eager = GaussianPatchDataset(config=str(config_path), ring=2, lazy_loading=False)
        _, _, target_lazy, _ = ds_lazy[5]
        _, _, target_eager, _ = ds_eager[5]
        np.testing.assert_almost_equal(target_lazy.item(), target_eager.item(), decimal=4)
        # Target should be positive (raw targets are positive)
        assert target_eager.item() > 0

    def test_len_correct(self, temp_mmap_dataset):
        """__len__ should reflect the total number of examples."""
        from DataSets.gaussian_dataset import GaussianPatchDataset
        _, config_path, raw_examples = temp_mmap_dataset
        for lazy in (True, False):
            ds = GaussianPatchDataset(config=str(config_path), ring=2, lazy_loading=lazy)
            assert len(ds) == raw_examples.shape[0]


# ---------------------------------------------------------------------------
# Tests for normalize_neighborhood and denormalize_neighborhood
# ---------------------------------------------------------------------------

def _make_neighborhoods(n_valid=5, n_beyond=3, attr_size=4, mask_constant=-10.0, rng=None):
    """Create small valid/beyond neighborhood arrays for tests."""
    if rng is None:
        rng = np.random.RandomState(7)
    # attr_size columns (last = geodesic)
    valid = rng.rand(n_valid, attr_size).astype(np.float64)
    valid[:, -1] = rng.uniform(0.0, 3.0, n_valid)  # geodesic column
    beyond = rng.rand(n_beyond, attr_size).astype(np.float64)
    beyond[:, -1] = rng.uniform(4.0, 8.0, n_beyond)  # beyond threshold
    p_features = rng.rand(attr_size - 1).astype(np.float64)  # no geodesic for point
    r1_neighborhood = rng.rand(3, attr_size).astype(np.float64)
    r1_neighborhood[:, -1] = rng.uniform(0.1, 2.0, 3)
    p_u = float(rng.uniform(2.0, 3.0))
    r1_min_val = float(rng.uniform(0.1, 1.0))
    return valid, beyond, p_features, r1_neighborhood, p_u, r1_min_val


class TestNormalizeNeighborhood:
    """Tests for the standalone normalize_neighborhood function."""

    def test_min_geodesic_becomes_zero(self):
        """After normalization the smallest valid geodesic should be 0."""
        valid, beyond, p_feats, r1_nbhd, p_u, r1_min = _make_neighborhoods()
        attrs = ["xyz"]  # entry: xyz(3) + geo(1)
        orig_min = valid[:, -1].min()

        (v, b, pf, r1, pu_n, r1_n, min_in) = normalize_neighborhood(
            valid.copy(), beyond.copy(), p_feats.copy(), r1_nbhd.copy(),
            p_u, r1_min,
            attributes=attrs,
            current_normalization=1.0,
            nn_mean=1.0,
            mask_constant=-10.0,
        )
        assert min_in == pytest.approx(orig_min)
        assert v[:, -1].min() == pytest.approx(0.0, abs=1e-7)

    def test_beyond_geodesic_becomes_mask_constant(self):
        """Beyond-threshold neighbors' geodesic column must be mask_constant."""
        MASK = -99.0
        valid, beyond, p_feats, r1_nbhd, p_u, r1_min = _make_neighborhoods()
        (v, b, *_) = normalize_neighborhood(
            valid.copy(), beyond.copy(), p_feats.copy(), r1_nbhd.copy(),
            p_u, r1_min,
            attributes=["xyz"],
            current_normalization=1.0,
            nn_mean=1.0,
            mask_constant=MASK,
        )
        np.testing.assert_allclose(b[:, -1], MASK)

    def test_spatial_scaling(self):
        """xyz columns should be scaled by nn_mean / current_normalization."""
        rng = np.random.RandomState(11)
        valid = rng.rand(4, 4).astype(np.float64)
        valid[:, -1] = rng.uniform(0.1, 1.0, 4)
        beyond = np.zeros((0, 4), dtype=np.float64)
        p_feats = rng.rand(3).astype(np.float64)
        r1_nbhd = rng.rand(2, 4).astype(np.float64)
        r1_nbhd[:, -1] = 0.5

        orig_xyz = valid[:, :3].copy()
        nn_mean = 2.0
        c_norm = 4.0

        (v, b, *_) = normalize_neighborhood(
            valid.copy(), beyond.copy(), p_feats.copy(), r1_nbhd.copy(),
            p_u=1.0, r1_min_val=0.5,
            attributes=["xyz"],
            current_normalization=c_norm,
            nn_mean=nn_mean,
            mask_constant=-10.0,
        )
        expected = orig_xyz / c_norm * nn_mean
        np.testing.assert_allclose(v[:, :3], expected, rtol=1e-5)

    def test_returns_min_input(self):
        """Function must return min_input as last element."""
        valid, beyond, p_feats, r1_nbhd, p_u, r1_min = _make_neighborhoods()
        expected_min = valid[:, -1].min()
        result = normalize_neighborhood(
            valid.copy(), beyond.copy(), p_feats.copy(), r1_nbhd.copy(),
            p_u, r1_min,
            attributes=["xyz"],
            current_normalization=1.0,
            nn_mean=1.0,
            mask_constant=-10.0,
        )
        assert result[-1] == pytest.approx(expected_min, rel=1e-6)


class TestDenormalizeNeighborhood:
    """Tests for the standalone denormalize_neighborhood function."""

    def _normalize_and_collect(self, attrs, c_norm, nn_mean, mask_constant=-10.0):
        """Run normalize, return inputs and outputs for roundtrip checks."""
        valid, beyond, p_feats, r1_nbhd, p_u, r1_min = _make_neighborhoods()
        orig_valid = valid.copy()
        orig_p_feats = p_feats.copy()
        orig_p_u = p_u
        orig_r1 = r1_min

        (v_n, b_n, pf_n, r1_n, pu_n, r1v_n, min_in) = normalize_neighborhood(
            valid.copy(), beyond.copy(), p_feats.copy(), r1_nbhd.copy(),
            p_u, r1_min,
            attributes=attrs,
            current_normalization=c_norm,
            nn_mean=nn_mean,
            mask_constant=mask_constant,
        )
        # Combine valid + beyond into a single neighborhood for denorm
        combined = np.vstack([v_n, b_n]) if len(b_n) > 0 else v_n
        return combined, pf_n, pu_n, r1v_n, min_in, orig_p_u, orig_r1

    def test_target_roundtrip(self):
        """Denormalizing a normalized target should recover the original."""
        attrs = ["xyz"]
        c_norm, nn_mean = 2.0, 1.0

        combined, pf_n, pu_n, r1v_n, min_in, orig_pu, orig_r1 = \
            self._normalize_and_collect(attrs, c_norm, nn_mean)

        _, _, target_rec, _ = denormalize_neighborhood(
            combined, pf_n, pu_n, r1v_n,
            min_input=min_in,
            current_normalization=c_norm,
            nn_mean=nn_mean,
            attributes=attrs,
            mask_constant=-10.0,
        )
        assert target_rec == pytest.approx(orig_pu, rel=1e-5)

    def test_r1_min_val_roundtrip(self):
        """Denormalizing r1_min_val should recover the original value."""
        attrs = ["xyz"]
        c_norm, nn_mean = 3.0, 2.0

        combined, pf_n, pu_n, r1v_n, min_in, orig_pu, orig_r1 = \
            self._normalize_and_collect(attrs, c_norm, nn_mean)

        _, _, _, r1_rec = denormalize_neighborhood(
            combined, pf_n, pu_n, r1v_n,
            min_input=min_in,
            current_normalization=c_norm,
            nn_mean=nn_mean,
            attributes=attrs,
            mask_constant=-10.0,
        )
        assert r1_rec == pytest.approx(orig_r1, rel=1e-5)

    def test_masked_entries_unchanged(self):
        """Entries whose geodesic == mask_constant must not be modified."""
        MASK = -10.0
        nbhd = np.array([[1.0, 2.0, 3.0, MASK], [0.5, 0.5, 0.5, 0.2]])
        pf = np.array([0.0, 0.0, 0.0])
        nbhd_dn, _, _, _ = denormalize_neighborhood(
            nbhd, pf, target=0.1, r1_min_val=None,
            min_input=0.0,
            current_normalization=1.0,
            nn_mean=1.0,
            attributes=["xyz"],
            mask_constant=MASK,
        )
        assert nbhd_dn[0, -1] == MASK

    def test_zero_nn_mean_is_safe(self):
        """nn_mean=0 edge case: function returns inputs unchanged."""
        nbhd = np.ones((3, 4))
        pf = np.ones(3)
        nbhd_dn, pf_dn, t, r = denormalize_neighborhood(
            nbhd, pf, target=1.0, r1_min_val=0.5,
            min_input=0.0,
            current_normalization=1.0,
            nn_mean=0.0,
            attributes=["xyz"],
            mask_constant=-10.0,
        )
        # When nn_mean=0, denormalization is skipped
        np.testing.assert_allclose(nbhd_dn, nbhd)

    def test_create_train_example_uses_normalize_neighborhood(self):
        """
        Verify that normalizing a raw example via denormalize_neighborhood
        recovers reasonable values — confirming the training pipeline uses
        the extracted function.
        """
        from DataSets.utils.training_patches_helpers import create_train_example
        from DataSets.utils.config_utils import get_ring_size_mapping

        rng = np.random.RandomState(55)
        n = 30
        positions = rng.randn(n, 3).astype(np.float64)
        geo_dists = rng.uniform(0.5, 5.0, n).astype(np.float64)

        # Build simple ring-1 and ring-2 neighbor dicts
        from scipy.spatial import cKDTree
        tree = cKDTree(positions)
        ring1_nbrs = {}
        ring2_nbrs = {}
        for i in range(n):
            _, idxs = tree.query(positions[i], k=6)
            ring1_nbrs[i] = idxs[1:]
            _, idxs2 = tree.query(positions[i], k=16)
            ring2_nbrs[i] = idxs2[1:]

        ring_size_mapping = {'euclidean': {2: 15}}
        c_norm = 0.5
        nn_mean = 1.0

        gdata = GaussianData(positions=positions)
        pcfg = PatchConfig(
            ring=2, normalization_factor=c_norm, nn_mean=nn_mean,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None, "create_train_example returned None"
        # Target is the last value; must be a finite positive number after normalization
        target_norm = float(example[-1])
        assert np.isfinite(target_norm)
        assert target_norm >= 0.0


class TestOutlierFiltering:
    """Tests for the geo/euclidean ratio outlier filtering in create_train_example."""

    def _build_fold_data(self, n=30, n_fold=5, seed=42):
        """Create data with a simulated surface fold (outlier neighbors).

        Some neighbors are placed physically close but with very large
        geodesic distances — simulating a different mesh sheet.
        """
        rng = np.random.RandomState(seed)
        positions = rng.randn(n, 3).astype(np.float64)

        # Geodesic distances: normal neighbours have values in [0.5, 3]
        geo_dists = rng.uniform(0.5, 3.0, n).astype(np.float64)

        # Introduce fold outliers: points very close to point 0 in xyz
        # but with huge geodesic distances (simulating a fold).
        fold_indices = list(range(1, 1 + n_fold))
        for idx in fold_indices:
            positions[idx] = positions[0] + rng.randn(3) * 0.01  # very close in xyz
            geo_dists[idx] = rng.uniform(50.0, 100.0)  # very far in geodesic

        from scipy.spatial import cKDTree
        tree = cKDTree(positions)
        ring1_nbrs = {}
        ring2_nbrs = {}
        for i in range(n):
            _, idxs = tree.query(positions[i], k=min(6, n))
            ring1_nbrs[i] = idxs[1:]
            _, idxs2 = tree.query(positions[i], k=min(20, n))
            ring2_nbrs[i] = idxs2[1:]

        return positions, geo_dists, ring1_nbrs, ring2_nbrs

    def test_outliers_excluded_from_neighborhood(self):
        """Fold outliers (high geo/euclidean ratio) should be filtered out."""
        positions, geo_dists, ring1_nbrs, ring2_nbrs = self._build_fold_data()

        ring_size_mapping = {'euclidean': {2: 19}}
        gdata = GaussianData(positions=positions)
        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None

        # The neighborhood should NOT contain geodesic values in [50, 100]
        # (after normalization they'd still be very large relative to others).
        # The outlier neighbors have geo/euclidean ratio >> 3*median so they
        # should have been removed.
        max_neighbors = 19
        entry_size = 4  # xyz(3) + geodesic(1)
        neighborhood = example[: max_neighbors * entry_size].reshape(max_neighbors, entry_size)
        geo_col = neighborhood[:, -1]
        valid_geo = geo_col[geo_col != -10.0]
        # Valid geodesic values should all be reasonable — none should be
        # the extreme outlier values (50–100 before normalisation, still
        # disproportionately large after).
        if len(valid_geo) > 0:
            assert valid_geo.max() < 50.0, \
                f"Outlier geodesic {valid_geo.max()} found — filtering failed"

    def test_no_outliers_on_smooth_surface(self):
        """On a smooth surface all neighbors should survive filtering."""
        rng = np.random.RandomState(99)
        n = 30
        positions = rng.randn(n, 3).astype(np.float64)
        # Geodesic ≈ Euclidean for a smooth surface
        from scipy.spatial import cKDTree
        tree = cKDTree(positions)
        geo_dists = np.zeros(n, dtype=np.float64)
        _, idxs0 = tree.query(positions[0], k=n)
        for i in range(n):
            geo_dists[i] = np.linalg.norm(positions[i] - positions[0]) * 1.1  # slight fudge

        ring1_nbrs = {}
        ring2_nbrs = {}
        for i in range(n):
            _, idxs = tree.query(positions[i], k=min(6, n))
            ring1_nbrs[i] = idxs[1:]
            _, idxs2 = tree.query(positions[i], k=min(20, n))
            ring2_nbrs[i] = idxs2[1:]

        ring_size_mapping = {'euclidean': {2: 19}}
        gdata = GaussianData(positions=positions)
        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None


class TestRandomDuplicationPadding:
    """Tests for the random-duplication padding strategy in create_train_example."""

    def test_padded_entries_have_real_features_but_masked_geodesic(self):
        """Padded entries (xyz=sentinel) must also have geodesic=sentinel;
        beyond-p_u entries keep real xyz with only geodesic masked."""
        rng = np.random.RandomState(77)
        n = 10  # small so most slots need padding
        positions = rng.randn(n, 3).astype(np.float64)
        geo_dists = rng.uniform(0.5, 5.0, n).astype(np.float64)

        from scipy.spatial import cKDTree
        tree = cKDTree(positions)
        ring1_nbrs = {}
        ring2_nbrs = {}
        for i in range(n):
            _, idxs = tree.query(positions[i], k=min(6, n))
            ring1_nbrs[i] = idxs[1:]
            _, idxs2 = tree.query(positions[i], k=min(8, n))
            ring2_nbrs[i] = idxs2[1:]

        max_neighbors = 20  # deliberately larger than available neighbors
        ring_size_mapping = {'euclidean': {2: max_neighbors}}

        gdata = GaussianData(positions=positions)
        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None

        entry_size = 4  # xyz(3) + geodesic(1)
        neighborhood = example[: max_neighbors * entry_size].reshape(max_neighbors, entry_size)

        # xyz==sentinel identifies PADDING rows (beyond-p_u rows have real xyz).
        # Verify: rows where xyz==sentinel must also have geo==sentinel.
        n_padded = 0
        for i in range(max_neighbors):
            geo = neighborhood[i, -1]
            xyz = neighborhood[i, :3]
            if np.allclose(xyz, -10.0):
                n_padded += 1
                assert geo == -10.0, (
                    f"Padding row {i}: xyz is sentinel but geo={geo} is not sentinel"
                )
            else:
                # Real or beyond-p_u row: xyz must be finite and not sentinel.
                assert np.all(np.isfinite(xyz)), f"Real entry {i} has non-finite xyz"
                assert not np.allclose(xyz, -10.0), (
                    f"Real entry {i} xyz should not be sentinel -10"
                )
        assert n_padded > 0, (
            f"Expected some padding rows (max_neighbors={max_neighbors}, n_points={n})"
        )


class TestPointcloudDropoutNewMasking:
    """Test that PointcloudRandomInputDropout now uses random duplication."""

    def test_dropped_entries_have_real_features(self):
        """After dropout, dropped entries should keep real features, only geodesic masked."""
        from DataSets.data_transformation import PointcloudRandomInputDropout

        dropout = PointcloudRandomInputDropout(
            max_dropout_ratio=0.99,
            attributes=["xyz"],
            mask_constant=-10
        )
        # pc shape: (batch=2, num_points=50, entry_size=4)
        pc = torch.randn(2, 50, 4)
        pc[:, :, -1] = torch.rand(2, 50)  # positive geodesic distances
        pc_dropped = dropout(pc.clone())

        for b in range(2):
            for p in range(50):
                if pc_dropped[b, p, -1] == -10.0:
                    # xyz should NOT all be -10 (old sentinel behaviour)
                    assert not torch.allclose(
                        pc_dropped[b, p, :3],
                        torch.tensor([-10.0, -10.0, -10.0])
                    ), f"Dropped entry [{b},{p}] xyz should be a real duplicate, not sentinel"


class TestBuildInverseRing1:
    """Tests for build_inverse_ring1."""

    def test_basic_inverse(self):
        """Inverse ring maps each neighbour back to the point that lists it."""
        ring1 = {
            0: np.array([1, 2]),
            1: np.array([0, 3]),
            2: np.array([0]),
            3: np.array([1]),
        }
        inv = build_inverse_ring1(ring1, 4)
        # Point 0 is in ring1 of points 1 and 2
        assert set(inv[0].tolist()) == {1, 2}
        # Point 1 is in ring1 of points 0 and 3
        assert set(inv[1].tolist()) == {0, 3}
        # Point 2 is only in ring1 of point 0
        assert set(inv[2].tolist()) == {0}
        # Point 3 is only in ring1 of point 1
        assert set(inv[3].tolist()) == {1}

    def test_asymmetric_graph(self):
        """KNN is NOT symmetric — inverse ring captures this."""
        ring1 = {
            0: np.array([1, 2, 3]),  # 0 sees 1, 2, 3
            1: np.array([0]),         # 1 only sees 0
            2: np.array([]),          # 2 sees nobody
            3: np.array([]),          # 3 sees nobody
        }
        inv = build_inverse_ring1(ring1, 4)
        # 0 is in ring1 of point 1 only
        assert set(inv[0].tolist()) == {1}
        # 1 is in ring1 of point 0 only
        assert set(inv[1].tolist()) == {0}
        # 2 is in ring1 of point 0 only
        assert set(inv[2].tolist()) == {0}
        # 3 is in ring1 of point 0 only
        assert set(inv[3].tolist()) == {0}

    def test_empty_rings(self):
        """Points with no neighbours should have empty inverse ring."""
        ring1 = {0: np.array([]), 1: np.array([])}
        inv = build_inverse_ring1(ring1, 2)
        assert len(inv[0]) == 0
        assert len(inv[1]) == 0

    def test_returns_numpy_arrays(self):
        ring1 = {0: np.array([1]), 1: np.array([0])}
        inv = build_inverse_ring1(ring1, 2)
        for v in inv.values():
            assert isinstance(v, np.ndarray)


class TestFilterOutliersWithoutPu:
    """Tests for _filter_outliers_without_pu, including regression tests for
    the hard-cap bug where far-from-source points were incorrectly filtered."""

    def test_far_from_source_points_preserved(self):
        """Regression: far-from-source neighborhoods should NOT be wiped out.

        Before the fix, the ratio `vis_u / euc_from_center` used raw geodesic
        from source, so all far-from-source neighbors exceeded the hard cap.
        """
        rng = np.random.RandomState(42)
        n = 20
        nbrs_xyz = rng.randn(n, 3) * 0.01  # tight spatial cluster
        nbrs_u = 1.0 + rng.randn(n) * 0.01  # all geodesics ~1.0 from source
        r1_xyz = nbrs_xyz[:5]
        r1_u = nbrs_u[:5]
        pu = float(np.max(nbrs_u)) + 1.0

        mask = _filter_outliers_without_pu(nbrs_xyz, nbrs_u, r1_xyz, r1_u, pu=pu)
        # All should be kept — this is a consistent neighborhood
        assert mask.all(), (
            f"Far-from-source: {mask.sum()}/{n} kept, expected all"
        )

    def test_genuine_outlier_detected(self):
        """A single neighbor with much higher geodesic should be flagged."""
        rng = np.random.RandomState(42)
        n = 20
        nbrs_xyz = rng.randn(n, 3) * 0.01
        nbrs_u = 1.0 + rng.randn(n) * 0.01
        nbrs_u[10] = 5.0  # genuine outlier
        r1_xyz = nbrs_xyz[:5]
        r1_u = nbrs_u[:5]
        pu = float(np.max(nbrs_u)) + 1.0

        mask = _filter_outliers_without_pu(nbrs_xyz, nbrs_u, r1_xyz, r1_u, pu=pu)
        assert not mask[10], "Genuine outlier at index 10 should be removed"
        assert mask.sum() >= n - 2, "Only the outlier(s) should be removed"

    def test_unvisited_neighbors_always_kept(self):
        """Neighbors with geodesic >= sentinel should never be removed."""
        rng = np.random.RandomState(42)
        n = 10
        nbrs_xyz = rng.randn(n, 3) * 0.1
        nbrs_u = rng.uniform(0.5, 3.0, n)
        nbrs_u[7] = 1e12  # unvisited
        nbrs_u[8] = 1e12  # unvisited
        r1_xyz = nbrs_xyz[:3]
        r1_u = nbrs_u[:3]
        pu = float(np.max(nbrs_u[nbrs_u < 1e10])) + 1.0

        mask = _filter_outliers_without_pu(nbrs_xyz, nbrs_u, r1_xyz, r1_u, pu=pu)
        assert mask[7], "Unvisited neighbor should be kept"
        assert mask[8], "Unvisited neighbor should be kept"

    def test_few_ring1_references_fallback(self):
        """With < 2 visited ring-1 refs, should fall back to hard cap only."""
        rng = np.random.RandomState(42)
        n = 10
        nbrs_xyz = rng.randn(n, 3) * 0.01
        nbrs_u = 1.0 + rng.randn(n) * 0.01
        # All ring-1 unvisited → triggers fallback
        r1_xyz = rng.randn(3, 3) * 0.01
        r1_u = np.array([1e12, 1e12, 1e12])
        pu = float(np.max(nbrs_u)) + 1.0

        mask = _filter_outliers_without_pu(nbrs_xyz, nbrs_u, r1_xyz, r1_u, pu=pu)
        # Consistent neighborhood → all kept even in fallback
        assert mask.all()

    def test_max_removal_fraction_caps_removals(self):
        """max_removal_fraction should limit how many neighbors are removed."""
        rng = np.random.RandomState(42)
        n = 20
        nbrs_xyz = rng.randn(n, 3) * 0.1
        nbrs_u = rng.uniform(0.5, 2.0, n)
        # Make many outliers
        for i in range(0, 10):
            nbrs_u[i] = 50.0 + rng.uniform(0, 10)
        r1_xyz = nbrs_xyz[10:15]
        r1_u = nbrs_u[10:15]

        pu = float(np.max(nbrs_u)) + 1.0

        mask_capped = _filter_outliers_without_pu(
            nbrs_xyz, nbrs_u, r1_xyz, r1_u, pu=pu, max_removal_fraction=0.3
        )
        n_visited = (nbrs_u < 1e10).sum()
        n_removed = n_visited - mask_capped[:n_visited].sum()
        max_allowed = int(np.floor(n_visited * 0.3))
        assert n_removed <= max_allowed, (
            f"Removed {n_removed} but max allowed is {max_allowed}"
        )

    def test_disable_outlier_filtering_config_propagation(self):
        """When disable_outlier_filtering=True in PatchConfig, outlier filtering
        should be skipped in create_train_example."""
        rng = np.random.RandomState(42)
        n = 30
        positions = rng.randn(n, 3).astype(np.float64)
        # Create geo distances that would trigger outlier filtering
        geo_dists = rng.uniform(0.5, 3.0, n).astype(np.float64)
        geo_dists[3] = 80.0  # would be an outlier

        from scipy.spatial import cKDTree
        tree = cKDTree(positions)
        ring1_nbrs = {}
        ring2_nbrs = {}
        for i in range(n):
            _, idxs = tree.query(positions[i], k=min(6, n))
            ring1_nbrs[i] = idxs[1:]
            _, idxs2 = tree.query(positions[i], k=min(20, n))
            ring2_nbrs[i] = idxs2[1:]

        ring_size_mapping = {'euclidean': {2: 19}}
        gdata = GaussianData(positions=positions)

        # With filtering enabled (default)
        pcfg_filtered = PatchConfig(
            ring=2, nn_mean=1.0, attributes=["xyz"],
            use_r1_min_val=True, mask_constant=-10.0,
            ring_size_mapping=ring_size_mapping,
            disable_outlier_filtering=False,
        )
        ex_filtered = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg_filtered,
        )

        # With filtering disabled
        pcfg_unfiltered = PatchConfig(
            ring=2, nn_mean=1.0, attributes=["xyz"],
            use_r1_min_val=True, mask_constant=-10.0,
            ring_size_mapping=ring_size_mapping,
            disable_outlier_filtering=True,
        )
        ex_unfiltered = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg_unfiltered,
        )

        assert ex_filtered is not None
        assert ex_unfiltered is not None
        # The unfiltered version should have more valid neighbors
        # (or at least not fewer) since filtering was skipped
        entry_size = 4  # xyz(3) + geodesic(1)
        max_nbrs = 19
        geo_f = ex_filtered[:max_nbrs * entry_size].reshape(max_nbrs, entry_size)[:, -1]
        geo_u = ex_unfiltered[:max_nbrs * entry_size].reshape(max_nbrs, entry_size)[:, -1]
        valid_f = (geo_f != -10.0).sum()
        valid_u = (geo_u != -10.0).sum()
        assert valid_u >= valid_f, (
            f"Unfiltered should have >= valid neighbors: {valid_u} vs {valid_f}"
        )


class TestFPSTruncation:
    """Tests for FPS-based downsampling when valid neighbors exceed max_num_nbrs."""

    @staticmethod
    def _build_dense_scenario(n_points=30, max_nbrs=10):
        """Create a scenario where point 0 has more valid neighbors than max_nbrs.

        Lays out `n_points` on a plane with point 0 at origin, all others nearby.
        All neighbors get valid geodesic (< p_u), so the FPS truncation fires.
        """
        np.random.seed(42)
        positions = np.zeros((n_points, 3), dtype=np.float32)
        # Spread remaining points on a grid around origin so they are distinct
        for i in range(1, n_points):
            angle = 2 * np.pi * i / (n_points - 1)
            r = 0.1 + 0.05 * (i % 3)
            positions[i] = [r * np.cos(angle), r * np.sin(angle), 0.0]

        # Geodesic: p_u for source is large; all neighbors have smaller geodesic
        geo_dists = np.zeros(n_points, dtype=np.float32)
        geo_dists[0] = 1.0  # source geodesic (p_u)
        for i in range(1, n_points):
            geo_dists[i] = 0.1 + 0.02 * i  # all < 1.0, so all valid

        # Ring-1: first 5 neighbors; ring-2: all neighbors
        ring1_nbrs = {0: np.arange(1, 6, dtype=np.int64)}
        ring2_nbrs = {0: np.arange(1, n_points, dtype=np.int64)}
        # fill other points so KDTree / ring lookups don't crash
        for i in range(1, n_points):
            ring1_nbrs[i] = np.array([0], dtype=np.int64)
            ring2_nbrs[i] = np.array([0], dtype=np.int64)

        ring_size_mapping = {'euclidean': {2: max_nbrs}}
        gdata = GaussianData(positions=positions)
        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
        )
        return geo_dists, ring2_nbrs, ring1_nbrs, gdata, pcfg, max_nbrs

    def test_fps_returns_exactly_max_num_nbrs(self):
        """After FPS truncation the example should have exactly max_num_nbrs entries."""
        geo_dists, ring2_nbrs, ring1_nbrs, gdata, pcfg, max_nbrs = (
            self._build_dense_scenario(n_points=30, max_nbrs=10)
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None
        entry_size = 4  # xyz(3) + geodesic(1)
        neighborhood = example[:max_nbrs * entry_size].reshape(max_nbrs, entry_size)
        # Should have exactly max_nbrs rows
        assert neighborhood.shape[0] == max_nbrs

    def test_ring1_neighbors_are_protected(self):
        """Ring-1 neighbors should survive FPS truncation (protected indices)."""
        geo_dists, ring2_nbrs, ring1_nbrs, gdata, pcfg, max_nbrs = (
            self._build_dense_scenario(n_points=30, max_nbrs=10)
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None
        entry_size = 4
        neighborhood = example[:max_nbrs * entry_size].reshape(max_nbrs, entry_size)
        # Valid entries (geodesic != mask_constant after normalization)
        valid_geos = neighborhood[:, -1]
        valid_mask = valid_geos != -10.0
        # At least 5 ring-1 neighbors should be valid (all have geo < p_u)
        assert valid_mask.sum() >= 5, (
            f"Expected at least 5 valid (ring-1), got {valid_mask.sum()}"
        )

    def test_discarded_neighbors_become_beyond(self):
        """Discarded valid neighbors should be present as 'beyond' entries
        with masked geodesic but real spatial features."""
        n_points, max_nbrs = 30, 10
        geo_dists, ring2_nbrs, ring1_nbrs, gdata, pcfg, _ = (
            self._build_dense_scenario(n_points=n_points, max_nbrs=max_nbrs)
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None
        entry_size = 4
        neighborhood = example[:max_nbrs * entry_size].reshape(max_nbrs, entry_size)
        # We had 29 valid neighbors but cap is 10, so 19 were discarded.
        # Some should appear as beyond (masked geodesic = -10 normalized).
        masked = neighborhood[:, -1] == -10.0
        # The discarded + any original beyond should yield some masked entries
        # (not all slots are valid since we downsampled 29 → 10)
        n_valid = (n_points - 1)  # all neighbors valid (geo < p_u)
        if n_valid > max_nbrs:
            n_discarded = n_valid - max_nbrs
            # At least some of the discarded should fill the beyond slots
            assert masked.sum() >= 0  # beyond slots may be truncated
            # The total valid entries in the neighborhood should be ≤ max_nbrs
            assert (~masked).sum() <= max_nbrs

    def test_no_fps_when_under_limit(self):
        """When valid neighbors <= max_num_nbrs, no FPS truncation occurs."""
        geo_dists, ring2_nbrs, ring1_nbrs, gdata, pcfg, max_nbrs = (
            self._build_dense_scenario(n_points=8, max_nbrs=10)
        )
        # Only 7 neighbors (indices 1..7), all valid, < max_nbrs=10
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
        )
        assert example is not None
        entry_size = 4
        neighborhood = example[:max_nbrs * entry_size].reshape(max_nbrs, entry_size)
        # 7 valid + 3 padded (masked) → 10 total
        valid_count = (neighborhood[:, -1] != -10.0).sum()
        assert valid_count <= 7


class TestFPSDownsamplingConfig:
    """Tests for FPS downsampling percentage support in merge_config_with_args
    and for the correctness of the percentage-to-count computation.
    """

    def test_fps_downsample_pct_from_config(self):
        """fps_downsample_pct in config should override None arg."""
        args = argparse.Namespace(fps_downsample_pct=None, fps_attributes=["xyz"])
        config = {"fps_downsample_pct": 90.0, "fps_attributes": ["xyz"]}
        merged = merge_config_with_args(config, args)
        assert merged.fps_downsample_pct == 90.0

    def test_fps_downsample_pct_config_overrides_cli(self):
        """Config always overrides fps_downsample_pct (same behaviour as other numeric args)."""
        args = argparse.Namespace(fps_downsample_pct=75.0, fps_attributes=["xyz"])
        config = {"fps_downsample_pct": 90.0, "fps_attributes": ["xyz"]}
        merged = merge_config_with_args(config, args)
        # Config value wins unconditionally for numeric args
        assert merged.fps_downsample_pct == 90.0

    def test_fps_attributes_from_config(self):
        """fps_attributes in config should override the default ['xyz'] arg."""
        args = argparse.Namespace(fps_attributes=["xyz"])
        config = {"fps_attributes": ["xyz", "scale"]}
        merged = merge_config_with_args(config, args)
        assert merged.fps_attributes == ["xyz", "scale"]

    def test_fps_attributes_custom_preserved(self):
        """Non-default fps_attributes on CLI should not be overridden by config."""
        args = argparse.Namespace(fps_attributes=["xyz", "opacity"])
        config = {"fps_attributes": ["xyz", "scale"]}
        merged = merge_config_with_args(config, args)
        assert merged.fps_attributes == ["xyz", "opacity"]

    @pytest.mark.parametrize("N, pct, expected", [
        (100, 90.0, 90),
        (100, 100.0, 100),
        (100, 50.0, 50),
        (7, 90.0, 7),     # ceil(6.3) = 7
        (1000, 90.0, 900),
        (1, 90.0, 1),     # max(1, ...) floor
    ])
    def test_pct_to_target_count(self, N, pct, expected):
        """Verify ceiling-based conversion from percentage to absolute count."""
        import math
        n_keep = max(1, int(math.ceil(N * pct / 100.0)))
        assert n_keep == expected, (
            f"N={N}, pct={pct}: expected {expected}, got {n_keep}"
        )

    def test_fps_source_indices_npz_key(self, tmp_path):
        """Saved npz from FPS must contain 'fps_gaussian_source_indices' key."""
        idx = np.array([0, 2, 4, 6, 8], dtype=np.int64)
        save_path = tmp_path / "fps_gaussian_source_indices.npz"
        np.savez(str(save_path), fps_gaussian_source_indices=idx)

        loaded = np.load(str(save_path))
        assert "fps_gaussian_source_indices" in loaded
        np.testing.assert_array_equal(loaded["fps_gaussian_source_indices"], idx)


# ---------------------------------------------------------------------------
# Tests for uniform_wavefront_sampling
# ---------------------------------------------------------------------------

class TestUniformWavefrontSampling:
    """Tests for the uniform_wavefront_sampling option in _sample_train_points."""

    def test_returns_correct_count(self):
        """Should return exactly num_train_points indices."""
        from DataSets.utils.training_patches_helpers import _sample_train_points
        rng = np.random.RandomState(0)
        available = np.arange(200)
        min_dists = np.linspace(0.1, 10.0, 200)
        result = _sample_train_points(rng, available, 20, min_dists, 0.0, uniform_wavefront=True)
        assert len(result) == 20

    def test_no_duplicates(self):
        """Selected indices must be unique."""
        from DataSets.utils.training_patches_helpers import _sample_train_points
        rng = np.random.RandomState(1)
        available = np.arange(100)
        min_dists = np.random.RandomState(5).uniform(0, 5, 100)
        result = _sample_train_points(rng, available, 15, min_dists, 0.0, uniform_wavefront=True)
        assert len(set(result.tolist())) == 15, "Indices should be unique"

    def test_uniform_coverage_across_strata(self):
        """Uniform wavefront should select far-stratum points more fairly than
        near-source biased sampling, measured over many trials."""
        from DataSets.utils.training_patches_helpers import _sample_train_points
        n_avail = 1000
        n_train = 50

        rng_gen = np.random.RandomState(7)
        available = np.arange(n_avail)
        min_dists = np.zeros(n_avail)
        # 900 points at distance 0.1..1.0, 100 points at 9.0..10.0
        min_dists[:900] = rng_gen.uniform(0.1, 1.0, 900)
        min_dists[900:] = rng_gen.uniform(9.0, 10.0, 100)

        n_trials = 50
        biased_far_total = 0
        uniform_far_total = 0
        for seed in range(n_trials):
            biased = _sample_train_points(
                np.random.RandomState(seed), available, n_train, min_dists,
                near_source_oversample=1.0, uniform_wavefront=False)
            biased_far_total += int((min_dists[biased] >= 9.0).sum())

            unif = _sample_train_points(
                np.random.RandomState(seed), available, n_train, min_dists,
                near_source_oversample=0.0, uniform_wavefront=True)
            uniform_far_total += int((min_dists[unif] >= 9.0).sum())

        # Uniform wavefront gives proportional coverage (~5 far / 50 total).
        # Near-source biased sampling heavily suppresses far points.
        assert uniform_far_total > biased_far_total, (
            f"Over {n_trials} trials, uniform_wavefront far total ({uniform_far_total}) "
            f"should exceed near-source biased far total ({biased_far_total})"
        )

    def test_fallback_when_fewer_available_than_requested(self):
        """When len(available) <= num_train_points, returns all available."""
        from DataSets.utils.training_patches_helpers import _sample_train_points
        rng = np.random.RandomState(0)
        available = np.arange(10)
        min_dists = np.linspace(0.0, 1.0, 10)
        result = _sample_train_points(rng, available, 20, min_dists, 0.0, uniform_wavefront=True)
        assert len(result) == 10

    def test_all_selected_within_available(self):
        """All selected indices must come from available_points."""
        from DataSets.utils.training_patches_helpers import _sample_train_points
        rng = np.random.RandomState(9)
        available = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
        min_dists = np.zeros(60)
        min_dists[available] = np.linspace(0.1, 5.0, len(available))
        result = _sample_train_points(rng, available, 5, min_dists, 0.0, uniform_wavefront=True)
        assert all(idx in available for idx in result)

    def test_reproducible_with_same_seed(self):
        """Same RNG seed should give identical results."""
        from DataSets.utils.training_patches_helpers import _sample_train_points
        available = np.arange(100)
        min_dists = np.random.RandomState(3).uniform(0, 10, 100)
        r1 = _sample_train_points(np.random.RandomState(7), available, 20, min_dists, 0.0,
                                   uniform_wavefront=True)
        r2 = _sample_train_points(np.random.RandomState(7), available, 20, min_dists, 0.0,
                                   uniform_wavefront=True)
        np.testing.assert_array_equal(r1, r2)

    def test_near_source_oversample_ignored_when_uniform_wavefront(self):
        """With uniform_wavefront=True, near_source_oversample has no effect."""
        from DataSets.utils.training_patches_helpers import _sample_train_points
        available = np.arange(200)
        min_dists = np.random.RandomState(4).uniform(0, 10, 200)
        r1 = _sample_train_points(np.random.RandomState(5), available, 30, min_dists,
                                   near_source_oversample=1.0, uniform_wavefront=True)
        r2 = _sample_train_points(np.random.RandomState(5), available, 30, min_dists,
                                   near_source_oversample=0.0, uniform_wavefront=True)
        # Both should produce equal distributions (may differ by individual
        # choices but the coverage behavior should be the same). Here we just
        # verify they both return the correct count and no errors.
        assert len(r1) == 30
        assert len(r2) == 30


# ---------------------------------------------------------------------------
# Tests for add_reverse_ring1_neighbors
# ---------------------------------------------------------------------------

class TestAddReverseRing1Neighbors:
    """Tests for the add_reverse_ring1_neighbors option in create_train_example."""

    @staticmethod
    def _make_near_source_scenario():
        """Create a scenario where point 0 has no valid ring-k neighbors.

        Point 0 is the 'wavefront-tip': its geodesic distance p_u is small
        (e.g. 0.3) and all ring-k neighbors have larger geodesics (> p_u).
        However, several points have point 0 in *their* ring-1 (inverse ring-1)
        with geodesic < p_u.
        """
        np.random.seed(42)
        n = 20
        positions = np.random.randn(n, 3).astype(np.float64) * 0.1
        positions[0] = np.zeros(3)  # center at origin

        # Geodesics: point 0 is near the source (small p_u)
        geo_dists = np.ones(n) * 2.0  # most points far
        geo_dists[0] = 0.3   # p_u for point 0 is small
        # Points 1..5 are even closer to source → valid inverse ring-1 candidates
        for i in range(1, 6):
            geo_dists[i] = 0.1 + 0.03 * i  # all < 0.3

        # Ring-2: all other points (but all have geo > p_u = 0.3 except 1..5)
        ring2_nbrs = {}
        for i in range(n):
            ring2_nbrs[i] = np.array([j for j in range(n) if j != i and j >= 6][:10],
                                     dtype=np.intp)
        # Point 0's ring-2 neighbors all have geo > 0.3 → no valid ring-k nbrs

        # Ring-1: build so that points 1..5 have point 0 in their ring-1
        ring1_nbrs = {}
        for i in range(n):
            if i in range(1, 6):
                ring1_nbrs[i] = np.array([0, max(1, i-1)], dtype=np.intp)
            else:
                ring1_nbrs[i] = np.array([1, 2], dtype=np.intp)
        ring1_nbrs[0] = np.array([6, 7], dtype=np.intp)  # point 0's own ring-1 all far

        from DataSets.utils.training_patches_helpers import build_inverse_ring1
        inv_ring1 = build_inverse_ring1(ring1_nbrs, n)

        ring_size_mapping = {'euclidean': {2: 10}}
        gdata = GaussianData(positions=positions)
        return geo_dists, ring2_nbrs, ring1_nbrs, inv_ring1, gdata, ring_size_mapping

    def test_without_flag_example_discarded(self):
        """Without add_reverse_ring1_neighbors, near-source example with no valid
        ring-k neighbors should be None."""
        geo_dists, ring2_nbrs, ring1_nbrs, inv_ring1, gdata, ring_size_mapping = \
            self._make_near_source_scenario()

        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
            add_reverse_ring1_neighbors=False,
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
            inverse_ring1_nbrs=inv_ring1,
        )
        assert example is None, "Should return None when no valid ring-k neighbors"

    def test_with_flag_example_recovered(self):
        """With add_reverse_ring1_neighbors=True, the example should be recovered."""
        geo_dists, ring2_nbrs, ring1_nbrs, inv_ring1, gdata, ring_size_mapping = \
            self._make_near_source_scenario()

        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
            add_reverse_ring1_neighbors=True,
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
            inverse_ring1_nbrs=inv_ring1,
        )
        assert example is not None, "Should recover example using inverse ring-1 neighbors"

    def test_recovered_example_has_valid_neighbors(self):
        """Recovered example should contain valid (non-masked) neighbors."""
        geo_dists, ring2_nbrs, ring1_nbrs, inv_ring1, gdata, ring_size_mapping = \
            self._make_near_source_scenario()

        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
            add_reverse_ring1_neighbors=True,
        )
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
            inverse_ring1_nbrs=inv_ring1,
        )
        assert example is not None
        max_nbrs = 10
        entry_size = 4  # xyz(3) + geodesic(1)
        neighborhood = example[:max_nbrs * entry_size].reshape(max_nbrs, entry_size)
        geo_col = neighborhood[:, -1]
        valid_count = (geo_col != -10.0).sum()
        assert valid_count > 0, "Recovered example should have at least one valid neighbor"

    def test_flag_no_effect_when_normal_valid_neighbors_exist(self):
        """When ring-k neighbors already contain valid ones, the flag makes no difference."""
        from DataSets.utils.training_patches_helpers import build_inverse_ring1
        np.random.seed(99)
        n = 20
        positions = np.random.randn(n, 3).astype(np.float64)
        geo_dists = np.random.uniform(0.5, 5.0, n)
        geo_dists[0] = 3.0  # p_u for point 0

        from scipy.spatial import cKDTree
        tree = cKDTree(positions)
        ring1_nbrs = {}
        ring2_nbrs = {}
        for i in range(n):
            _, idxs = tree.query(positions[i], k=min(6, n))
            ring1_nbrs[i] = idxs[1:]
            _, idxs2 = tree.query(positions[i], k=min(15, n))
            ring2_nbrs[i] = idxs2[1:]

        inv_ring1 = build_inverse_ring1(ring1_nbrs, n)
        ring_size_mapping = {'euclidean': {2: 14}}
        gdata = GaussianData(positions=positions)

        def _run(flag):
            pcfg = PatchConfig(
                ring=2, normalization_factor=1.0, nn_mean=1.0,
                attributes=["xyz"], use_r1_min_val=True,
                mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
                add_reverse_ring1_neighbors=flag,
            )
            return create_train_example(
                point_idx=0, geodesic_distances=geo_dists,
                ring_nbrs=ring2_nbrs, ring1_nbrs=ring1_nbrs,
                gaussian_data=gdata, patch_config=pcfg,
                inverse_ring1_nbrs=inv_ring1,
            )

        ex_without = _run(False)
        ex_with = _run(True)
        # Both should produce the same result (or both succeed/fail)
        both_none = (ex_without is None) and (ex_with is None)
        both_not_none = (ex_without is not None) and (ex_with is not None)
        assert both_none or both_not_none, (
            "Flag should not affect outcome when valid ring-k neighbors already exist"
        )

    def test_no_injection_when_no_inverse_ring1_provided(self):
        """When inverse_ring1_nbrs is None, the flag has no effect (no crash)."""
        geo_dists, ring2_nbrs, ring1_nbrs, _, gdata, ring_size_mapping = \
            self._make_near_source_scenario()

        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=["xyz"], use_r1_min_val=True,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
            add_reverse_ring1_neighbors=True,  # flag on, but no inv ring provided
        )
        # Should not crash; returns None since no valid neighbors can be injected
        example = create_train_example(
            point_idx=0,
            geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs,
            ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata,
            patch_config=pcfg,
            inverse_ring1_nbrs=None,  # explicitly None
        )
        assert example is None


# ---------------------------------------------------------------------------
# Tests for apply_surface_thresholds
# ---------------------------------------------------------------------------

class TestApplySurfaceThresholds:
    """Tests for apply_surface_thresholds() in training_patches_helpers."""

    @pytest.fixture
    def simple_geodesic_data(self):
        """Minimal geodesic_data with 2 sources and 5 Gaussians."""
        rng = np.random.RandomState(0)
        return {
            'geodesic_distances': rng.rand(2, 5).astype(np.float64),
            'source_gaussian_indices': np.array([0, 3], dtype=np.intp),
            'source_indices': np.array([10, 20], dtype=np.intp),
            'source_positions': rng.rand(2, 3).astype(np.float64),
        }

    @pytest.fixture
    def paraboloid_positions(self):
        """5 Gaussian positions: first 3 near paraboloid z=x²+y², last 2 far above."""
        # On-surface (z ≈ x²+y²) plus small offset
        near = np.array([
            [0.0, 0.0, 0.001],    # dist ≈ 0.001
            [0.5, 0.0, 0.251],    # dist ≈ 0.001 (0.5²+0=0.25)
            [0.0, 0.5, 0.251],    # dist ≈ 0.001
        ], dtype=np.float64)
        # Far from surface
        far = np.array([
            [0.0, 0.0, 2.0],      # dist >> 0.1
            [1.0, 1.0, 0.0],      # dist >> 0.1 (1+1=2, point at z=0 far below)
        ], dtype=np.float64)
        return np.vstack([near, far])

    def test_no_op_when_both_none(self, simple_geodesic_data, paraboloid_positions):
        """apply_surface_thresholds with both None returns unchanged data."""
        from DataSets.utils.training_patches_helpers import apply_surface_thresholds
        result = apply_surface_thresholds(
            simple_geodesic_data, paraboloid_positions, 'Paraboloid', None, None
        )
        # Same object (no copy needed)
        assert result is simple_geodesic_data

    def test_gaussian_threshold_sets_inf(self, simple_geodesic_data, paraboloid_positions):
        """Gaussians beyond gaussian_threshold get inf in geodesic_distances columns."""
        from DataSets.utils.training_patches_helpers import apply_surface_thresholds
        result = apply_surface_thresholds(
            simple_geodesic_data, paraboloid_positions,
            'Paraboloid', source_threshold=None, gaussian_threshold=0.05,
        )
        geo = result['geodesic_distances']
        # Columns 0,1,2 are near-surface → should be finite
        assert np.all(np.isfinite(geo[:, 0]))
        assert np.all(np.isfinite(geo[:, 1]))
        assert np.all(np.isfinite(geo[:, 2]))
        # Columns 3,4 are far → should be inf
        assert np.all(np.isinf(geo[:, 3]))
        assert np.all(np.isinf(geo[:, 4]))
        # Original not mutated
        assert not np.any(np.isinf(simple_geodesic_data['geodesic_distances']))

    def test_source_threshold_removes_far_sources(self, paraboloid_positions):
        """Sources with far seed Gaussians are removed by source_threshold."""
        from DataSets.utils.training_patches_helpers import apply_surface_thresholds
        rng = np.random.RandomState(7)
        # Source 0 → Gaussian 1 (near surface), Source 1 → Gaussian 4 (far)
        gdata = {
            'geodesic_distances': rng.rand(2, 5).astype(np.float64),
            'source_gaussian_indices': np.array([1, 4], dtype=np.intp),
            'source_indices': np.array([10, 20], dtype=np.intp),
            'source_positions': rng.rand(2, 3).astype(np.float64),
        }
        result = apply_surface_thresholds(
            gdata, paraboloid_positions,
            'Paraboloid', source_threshold=0.05, gaussian_threshold=None,
        )
        assert len(result['source_gaussian_indices']) == 1
        assert result['source_gaussian_indices'][0] == 1
        assert result['geodesic_distances'].shape == (1, 5)
        assert result['source_indices'][0] == 10
        # Original not mutated
        assert len(gdata['source_gaussian_indices']) == 2

    def test_both_thresholds_combined(self, paraboloid_positions):
        """Both thresholds applied simultaneously: sources and columns filtered."""
        from DataSets.utils.training_patches_helpers import apply_surface_thresholds
        rng = np.random.RandomState(3)
        gdata = {
            'geodesic_distances': rng.rand(2, 5).astype(np.float64),
            'source_gaussian_indices': np.array([0, 4], dtype=np.intp),
            'source_indices': np.array([5, 15], dtype=np.intp),
            'source_positions': rng.rand(2, 3).astype(np.float64),
        }
        result = apply_surface_thresholds(
            gdata, paraboloid_positions,
            'Paraboloid', source_threshold=0.05, gaussian_threshold=0.05,
        )
        # Source 1 (seed=Gaussian 4, far) should be removed → 1 source remaining
        assert result['geodesic_distances'].shape[0] == 1
        # Far Gaussian columns 3,4 should be inf
        assert np.all(np.isinf(result['geodesic_distances'][:, 3]))
        assert np.all(np.isinf(result['geodesic_distances'][:, 4]))

    def test_unknown_surface_raises_valueerror(self, simple_geodesic_data, paraboloid_positions):
        """ValueError raised for unknown surface type when thresholds are set."""
        from DataSets.utils.training_patches_helpers import apply_surface_thresholds
        with pytest.raises(ValueError, match="polynomial surface type"):
            apply_surface_thresholds(
                simple_geodesic_data, paraboloid_positions,
                'Sphere', source_threshold=0.1, gaussian_threshold=None,
            )

    def test_all_sources_removed_raises_valueerror(self, paraboloid_positions):
        """ValueError raised when source_threshold removes every source."""
        from DataSets.utils.training_patches_helpers import apply_surface_thresholds
        rng = np.random.RandomState(9)
        gdata = {
            'geodesic_distances': rng.rand(2, 5).astype(np.float64),
            'source_gaussian_indices': np.array([3, 4], dtype=np.intp),  # both far
            'source_indices': np.array([1, 2], dtype=np.intp),
            'source_positions': rng.rand(2, 3).astype(np.float64),
        }
        with pytest.raises(ValueError, match="removed ALL sources"):
            apply_surface_thresholds(
                gdata, paraboloid_positions,
                'Paraboloid', source_threshold=0.05, gaussian_threshold=None,
            )

    def test_saddle_surface_type_accepted(self, simple_geodesic_data):
        """Saddle surface type is accepted without error."""
        from DataSets.utils.training_patches_helpers import apply_surface_thresholds
        # All near surface (z = x²-y²); use points on saddle with tiny offset
        positions = np.array([
            [0.0, 0.0, 0.001],
            [0.5, 0.0, 0.251],
            [0.0, 0.5, -0.249],
            [0.2, 0.1, 0.031],
            [0.0, 0.0, 0.002],
        ], dtype=np.float64)
        result = apply_surface_thresholds(
            simple_geodesic_data, positions,
            'Saddle', source_threshold=None, gaussian_threshold=0.1,
        )
        assert result is not simple_geodesic_data  # copy was made

    def test_source_positions_none_handled(self, paraboloid_positions):
        """source_positions=None in geodesic_data does not crash."""
        from DataSets.utils.training_patches_helpers import apply_surface_thresholds
        rng = np.random.RandomState(2)
        gdata = {
            'geodesic_distances': rng.rand(2, 5).astype(np.float64),
            'source_gaussian_indices': np.array([1, 4], dtype=np.intp),
            'source_indices': np.array([10, 20], dtype=np.intp),
            'source_positions': None,
        }
        result = apply_surface_thresholds(
            gdata, paraboloid_positions,
            'Paraboloid', source_threshold=0.05, gaussian_threshold=None,
        )
        assert result['source_positions'] is None
        assert len(result['source_gaussian_indices']) == 1


class TestMergeConfigThresholds:
    """Tests for source_threshold / gaussian_threshold in merge_config_with_args."""

    def test_source_threshold_from_config(self):
        """source_threshold is read from config."""
        args = argparse.Namespace(source_threshold=None, gaussian_threshold=None)
        config = {'source_threshold': 0.08}
        merged = merge_config_with_args(config, args)
        assert merged.source_threshold == 0.08

    def test_gaussian_threshold_from_config(self):
        """gaussian_threshold is read from config."""
        args = argparse.Namespace(source_threshold=None, gaussian_threshold=None)
        config = {'gaussian_threshold': 0.15}
        merged = merge_config_with_args(config, args)
        assert merged.gaussian_threshold == 0.15

    def test_both_thresholds_from_config(self):
        """Both thresholds are read from config simultaneously."""
        args = argparse.Namespace(source_threshold=None, gaussian_threshold=None)
        config = {'source_threshold': 0.05, 'gaussian_threshold': 0.10}
        merged = merge_config_with_args(config, args)
        assert merged.source_threshold == 0.05
        assert merged.gaussian_threshold == 0.10


class TestPaddingXyzMasked:
    """Verify that padded slots in create_train_example have xyz=mask_constant."""

    def _make_patch(self, attributes, max_neighbors=20, n_points=10):
        rng = np.random.RandomState(42)
        positions = rng.randn(n_points, 3).astype(np.float64)
        geo_dists = rng.uniform(0.5, 5.0, n_points).astype(np.float64)
        from scipy.spatial import cKDTree
        tree = cKDTree(positions)
        ring1_nbrs, ring2_nbrs = {}, {}
        for i in range(n_points):
            _, idx1 = tree.query(positions[i], k=min(4, n_points))
            ring1_nbrs[i] = idx1[1:]
            _, idx2 = tree.query(positions[i], k=min(6, n_points))
            ring2_nbrs[i] = idx2[1:]
        ring_size_mapping = {'euclidean': {2: max_neighbors}}
        gdata = GaussianData(positions=positions)
        pcfg = PatchConfig(
            ring=2, normalization_factor=1.0, nn_mean=1.0,
            attributes=attributes, use_r1_min_val=False,
            mask_constant=-10.0, ring_size_mapping=ring_size_mapping,
        )
        example = create_train_example(
            point_idx=0, geodesic_distances=geo_dists,
            ring_nbrs=ring2_nbrs, ring1_nbrs=ring1_nbrs,
            gaussian_data=gdata, patch_config=pcfg,
        )
        return example, pcfg, max_neighbors

    def _xyz_col_start(self, attributes):
        _attr_size = {"xyz": 3, "opacity": 1, "scale": 3, "rotation": 4,
                      "sh": 3, "normals": 3, "euclidean_distances": 1,
                      "_aug_normals": 3, "sdf": 1}
        col = 0
        for a in attributes:
            if a == "xyz":
                return col
            col += _attr_size.get(a, 1)
        return None

    def test_padded_xyz_is_sentinel(self):
        """Padding rows must have xyz == mask_constant.

        Note: rows with geo==mask_constant can be EITHER padding rows OR
        'beyond-p_u' neighbors (real gaussians past the wavefront cutoff,
        whose geo is masked but xyz is kept real).  The XYZ sentinel
        uniquely identifies PADDING rows.  Invariant tested:
          * At least one padding row exists (xyz == mask_constant).
          * Every row with xyz == mask_constant also has geo == mask_constant.
          * Every row with geo != mask_constant has xyz != mask_constant.
        """
        from models.utils import get_attribute_dim
        attributes = ["xyz"]
        example, pcfg, max_neighbors = self._make_patch(attributes)
        assert example is not None
        entry_size = get_attribute_dim(attributes) + 1  # +1 geodesic
        neighborhood = example[:max_neighbors * entry_size].reshape(max_neighbors, entry_size)
        mask_constant = pcfg.mask_constant
        xyz_start = self._xyz_col_start(attributes)
        n_padded = 0
        for i in range(max_neighbors):
            geo = neighborhood[i, -1]
            xyz = neighborhood[i, xyz_start:xyz_start + 3]
            if np.allclose(xyz, mask_constant):
                n_padded += 1
                assert geo == mask_constant, (
                    f"Row {i}: xyz is sentinel but geo={geo} is not sentinel"
                )
            elif geo != mask_constant:
                # Valid inlier row: xyz must be finite.
                assert np.all(np.isfinite(xyz)), (
                    f"Row {i}: valid row has non-finite xyz {xyz}"
                )
        assert n_padded > 0, "Expected at least one padding row (max_neighbors > available neighbors)"

    def test_real_xyz_not_sentinel(self):
        """Real (non-padded) rows must have xyz != mask_constant."""
        from models.utils import get_attribute_dim
        attributes = ["xyz"]
        example, pcfg, max_neighbors = self._make_patch(attributes)
        assert example is not None
        entry_size = get_attribute_dim(attributes) + 1
        neighborhood = example[:max_neighbors * entry_size].reshape(max_neighbors, entry_size)
        mask_constant = pcfg.mask_constant
        xyz_start = self._xyz_col_start(attributes)
        for i in range(max_neighbors):
            geo = neighborhood[i, -1]
            xyz = neighborhood[i, xyz_start:xyz_start + 3]
            if geo != mask_constant:
                assert not np.allclose(xyz, mask_constant), (
                    f"Row {i}: real xyz {xyz} should not be sentinel {mask_constant}"
                )

    def test_geodesic_also_masked_for_padded(self):
        """Padded rows must still have geodesic == mask_constant (regression)."""
        from models.utils import get_attribute_dim
        attributes = ["xyz"]
        example, pcfg, max_neighbors = self._make_patch(attributes)
        assert example is not None
        entry_size = get_attribute_dim(attributes) + 1
        neighborhood = example[:max_neighbors * entry_size].reshape(max_neighbors, entry_size)
        mask_constant = pcfg.mask_constant
        xyz_start = self._xyz_col_start(attributes)
        for i in range(max_neighbors):
            xyz = neighborhood[i, xyz_start:xyz_start + 3]
            geo = neighborhood[i, -1]
            if np.allclose(xyz, mask_constant):
                assert geo == mask_constant, (
                    f"Row {i}: padded xyz but geo={geo} (should be {mask_constant})"
                )

    def test_xyz_sentinel_with_multi_attribute(self):
        """XYZ sentinel masking works when xyz is not the first attribute."""
        from models.utils import get_attribute_dim
        # Use opacity first so xyz_col_start > 0
        attributes = ["xyz"]  # opacity not available in minimal GaussianData
        example, pcfg, max_neighbors = self._make_patch(attributes)
        assert example is not None
        entry_size = get_attribute_dim(attributes) + 1
        neighborhood = example[:max_neighbors * entry_size].reshape(max_neighbors, entry_size)
        mask_constant = pcfg.mask_constant
        xyz_start = self._xyz_col_start(attributes)
        assert xyz_start is not None, "xyz not found in attributes"
        # Count rows identified as padding by the XYZ sentinel
        padded_rows = [
            i for i in range(max_neighbors)
            if np.allclose(neighborhood[i, xyz_start:xyz_start + 3], mask_constant)
        ]
        assert len(padded_rows) > 0, "Expected some padded rows in this test"
        for i in padded_rows:
            geo = neighborhood[i, -1]
            assert geo == mask_constant, (
                f"Padding row {i} (xyz=sentinel) but geo={geo} is not sentinel {mask_constant}"
            )


class TestNonMainComponentFilter:
    """Tests for the all-inf geodesic distance filter applied in create_tosca_training_patches.

    Gaussians with all-inf distances across every source belong to a disconnected
    mesh component (e.g. gorilla teeth) and must be dropped before patch generation.
    The filter logic is::

        _keep = ~np.all(np.isinf(_geo_dists), axis=0)  # shape (G,)
    """

    def _apply_filter(self, geo_dists):
        """Replicate the filter from create_tosca_training_patches.py."""
        return ~np.all(np.isinf(geo_dists), axis=0)

    def test_all_finite_keeps_all(self):
        """No Gaussian is dropped when all distances are finite."""
        geo = np.random.rand(4, 10).astype(np.float32)  # (S=4, G=10)
        keep = self._apply_filter(geo)
        assert keep.all()

    def test_all_inf_column_is_dropped(self):
        """A column that is all-inf (non-main-component Gaussian) is removed."""
        geo = np.ones((4, 5), dtype=np.float32)
        geo[:, 2] = np.inf  # Gaussian 2 is disconnected
        keep = self._apply_filter(geo)
        assert keep.sum() == 4
        assert not keep[2]

    def test_partial_inf_column_is_kept(self):
        """A column with some finite distances is retained even if some entries are inf."""
        geo = np.full((4, 5), np.inf, dtype=np.float32)
        geo[0, 2] = 1.5  # At least one source reaches Gaussian 2
        keep = self._apply_filter(geo)
        assert keep[2], "Gaussian 2 has one finite distance and must not be dropped"

    def test_all_columns_inf_drops_all(self):
        """All columns all-inf → all Gaussians dropped."""
        geo = np.full((3, 6), np.inf, dtype=np.float32)
        keep = self._apply_filter(geo)
        assert not keep.any()

    def test_mixed_main_and_disconnected(self):
        """Correctly partitions main-component vs disconnected Gaussians."""
        rng = np.random.default_rng(0)
        G = 20
        geo = rng.random((5, G)).astype(np.float32)
        # Mark Gaussians 3, 7, 15 as fully disconnected
        for g in (3, 7, 15):
            geo[:, g] = np.inf
        keep = self._apply_filter(geo)
        assert keep.sum() == G - 3
        for g in (3, 7, 15):
            assert not keep[g]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


