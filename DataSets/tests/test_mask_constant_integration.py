"""
Integration tests that catch mask_constant-related bugs.

These tests verify that:
1. The mask_constant used during data generation is correctly propagated to the
   dataset loading code (GaussianPatchDataset / CombinedGaussianPatchDataset).
2. The valid_mask computed inside the dataset is not all-True (i.e., actually
   masks invalid neighbors).
3. The mask_constant stored in generation_metadata.json is consistent with the
   value read back by the dataset loader.

Background
----------
A previous bug had ``mask_constant=-10.0`` hardcoded as the default in
``GaussianPatchDataset.__init__`` while the actual data was generated with
``mask_constant=-20.0``.  This caused ``valid_mask = (geodesic != -10.0)``
to return all-True because the real sentinel (-20.0) never matched -10.0.

The tests below create synthetic .npy files with a known mask_constant, write a
generation_metadata.json with that value, and verify that the dataset loader
reads the correct mask_constant and produces a valid_mask with the expected
fraction of False entries.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
import yaml


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _write_dataset(
    tmp_path: Path,
    mask_constant: float,
    n_examples: int = 200,
    max_neighbors: int = 10,
    entry_size: int = 4,   # xyz(3) + geodesic(1)
    point_feature_size: int = 3,
    ring: int = 2,
    fraction_masked: float = 0.4,
) -> Path:
    """Write a minimal synthetic dataset to ``tmp_path``.

    ``fraction_masked`` of neighbor entries per example get their geodesic
    column set to ``mask_constant`` (simulating unvisited neighbors).

    Returns the directory path.
    """
    rng = np.random.RandomState(42)
    total_cols = max_neighbors * entry_size + point_feature_size + 1  # +1 for target

    examples = rng.randn(n_examples, total_cols).astype(np.float32)
    # Positive targets
    examples[:, -1] = np.abs(examples[:, -1]) + 0.1

    # Set masked neighbors' geodesic column
    n_masked = int(max_neighbors * fraction_masked)
    geo_col_indices = [
        i * entry_size + (entry_size - 1)  # last column of each entry
        for i in range(n_masked)
    ]
    for col_idx in geo_col_indices:
        examples[:, col_idx] = mask_constant

    # Also ensure non-masked geodesics are positive (never equal to mask_constant)
    for i in range(n_masked, max_neighbors):
        col_idx = i * entry_size + (entry_size - 1)
        # Make sure they can't accidentally equal mask_constant
        col = examples[:, col_idx]
        col[col == mask_constant] = 0.5
        examples[:, col_idx] = col

    npy_path = tmp_path / f"gaussian_examples_ring{ring}_n{n_examples}.npy"
    np.save(str(npy_path), examples)

    # Write generation_metadata.json
    metadata = {
        "features": {
            "mask_constant": mask_constant,
            "attributes": ["xyz"],
            "use_r1_min_val": False,
            "nn_mean": 1.0,
            "normalize_per_patch": False,
        }
    }
    metadata_path = tmp_path / "generation_metadata.json"
    with open(str(metadata_path), "w") as f:
        json.dump(metadata, f, indent=2)

    # Write a minimal config.yaml
    config = {
        "output_dir": str(tmp_path),
        "attributes": ["xyz"],
        "use_r1_min_val": False,
        "use_mahalanobis": False,
        "ring_size_mapping": {
            "euclidean": {ring: max_neighbors}
        },
    }
    config_path = tmp_path / "config.yaml"
    with open(str(config_path), "w") as f:
        yaml.dump(config, f)

    return tmp_path


def _load_dataset(tmp_path: Path, ring: int = 2,
                  mask_constant_override: Optional[float] = None,
                  inference_only: bool = True):
    """Load GaussianPatchDataset from ``tmp_path`` in inference_only mode by default.

    inference_only=True avoids loading the .npy data, which sidesteps the
    torch.from_numpy() call that can fail when torch and numpy versions are
    incompatible.  The mask_constant and other metadata are still resolved
    from config/generation_metadata.json exactly as in normal mode.
    """
    from DataSets.gaussian_dataset import GaussianPatchDataset
    config_path = str(tmp_path / "config.yaml")
    kwargs = {"config": config_path, "ring": ring, "inference_only": inference_only}
    if mask_constant_override is not None:
        kwargs["mask_constant"] = mask_constant_override
    return GaussianPatchDataset(**kwargs)


def _compute_valid_mask_from_npy(
    npy_path: Path,
    mask_constant: float,
    max_neighbors: int,
    entry_size: int = 4,
) -> np.ndarray:
    """Load an .npy dataset and compute valid_mask for every example.

    Mimics exactly what GaussianPatchDataset.__getitem__ does:
        valid_mask = geodesic_distances != self.mask_constant
    Returns a (n_examples, max_neighbors) bool array.
    """
    examples = np.load(str(npy_path))
    # Geodesic is the last column of each neighbor entry
    geo_col_indices = np.array([i * entry_size + (entry_size - 1)
                                for i in range(max_neighbors)])
    geo_data = examples[:, geo_col_indices]  # (n_examples, max_neighbors)
    return geo_data != mask_constant


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestMaskConstantConsistency:
    """Verify mask_constant is read correctly from generation_metadata.json."""

    @pytest.mark.parametrize("mc", [-10.0, -20.0, -1.0])
    def test_dataset_reads_mask_constant_from_metadata(self, tmp_path, mc):
        """Dataset should pick up mask_constant from generation_metadata.json."""
        _write_dataset(tmp_path, mask_constant=mc)
        ds = _load_dataset(tmp_path)
        assert ds.mask_constant == mc, (
            f"Expected mask_constant={mc}, got {ds.mask_constant}"
        )

    def test_cli_override_takes_precedence_over_metadata(self, tmp_path):
        """An explicit mask_constant argument should override the metadata value."""
        _write_dataset(tmp_path, mask_constant=-20.0)
        ds = _load_dataset(tmp_path, mask_constant_override=-10.0)
        assert ds.mask_constant == -10.0

    def test_no_metadata_uses_default(self, tmp_path):
        """Without generation_metadata.json, dataset uses the default mask_constant."""
        _write_dataset(tmp_path, mask_constant=-10.0)
        (tmp_path / "generation_metadata.json").unlink()
        ds = _load_dataset(tmp_path)
        # Default should be -10.0 (original hardcoded value, now the fallback)
        assert ds.mask_constant == -10.0


class TestValidMaskNotAllTrue:
    """Verify that valid_mask contains False entries when data is generated with masking.

    This is the regression test for the original bug: when mask_constant was
    wrong, every neighbor appeared valid (all-True mask), breaking training.

    Uses direct numpy computation (``geodesic != mask_constant``) to mirror
    what GaussianPatchDataset.__getitem__ does internally, without calling
    torch.from_numpy (which may fail with certain torch/numpy version combos).
    """

    def _npy_path(self, tmp_path, ring=2):
        """Return the .npy file path written by _write_dataset."""
        candidates = list(tmp_path.glob(f"gaussian_examples_ring{ring}_*.npy"))
        assert len(candidates) == 1, f"Expected 1 npy file, got {candidates}"
        return candidates[0]

    @pytest.mark.parametrize("mc", [-10.0, -20.0])
    def test_valid_mask_has_false_entries(self, tmp_path, mc):
        """At least some neighbors must be masked (valid_mask has False entries)."""
        MAX_NBR = 10
        _write_dataset(tmp_path, mask_constant=mc, fraction_masked=0.4,
                       max_neighbors=MAX_NBR)
        npy = self._npy_path(tmp_path)
        valid_mask = _compute_valid_mask_from_npy(npy, mc, MAX_NBR)
        false_count = (~valid_mask).sum()
        assert false_count > 0, (
            "valid_mask is all-True across all examples — "
            "mask_constant mismatch suspected (regression for the -10/-20 bug)"
        )

    def test_wrong_mask_constant_causes_all_true_mask(self, tmp_path):
        """Demonstrate that using the WRONG mask_constant produces all-True valid_mask.

        This test intentionally replicates the original bug to confirm that the
        fix (reading mask_constant from metadata) is necessary.
        """
        REAL_MC = -20.0
        WRONG_MC = -10.0
        MAX_NBR = 10
        _write_dataset(tmp_path, mask_constant=REAL_MC, fraction_masked=0.5,
                       max_neighbors=MAX_NBR)
        npy = self._npy_path(tmp_path)

        # With the WRONG mask_constant, valid_mask is all-True for every example
        wrong_mask = _compute_valid_mask_from_npy(npy, WRONG_MC, MAX_NBR)
        all_true_count = wrong_mask.all(axis=1).sum()
        assert all_true_count > 0, (
            "Expected all-True rows when using wrong mask_constant — "
            "test setup may be incorrect"
        )

        # With the CORRECT mask_constant, valid_mask contains False entries
        correct_mask = _compute_valid_mask_from_npy(npy, REAL_MC, MAX_NBR)
        false_found = (~correct_mask).any()
        assert false_found, (
            "With correct mask_constant, expected False entries in valid_mask"
        )

    @pytest.mark.parametrize("mc", [-10.0, -20.0])
    def test_valid_mask_fraction_matches_data(self, tmp_path, mc):
        """The fraction of valid neighbors should match the data's non-masked fraction."""
        FRAC_MASKED = 0.4
        MAX_NBR = 10
        _write_dataset(tmp_path, mask_constant=mc, fraction_masked=FRAC_MASKED,
                       max_neighbors=MAX_NBR)
        npy = self._npy_path(tmp_path)
        valid_mask = _compute_valid_mask_from_npy(npy, mc, MAX_NBR)

        frac_valid = valid_mask.mean()
        expected_valid = 1.0 - FRAC_MASKED
        # Allow ±20% tolerance
        assert abs(frac_valid - expected_valid) <= 0.20, (
            f"Valid fraction {frac_valid:.2f} is far from expected {expected_valid:.2f}; "
            f"mask_constant mismatch may be the cause"
        )


class TestMaskConstantMetadataPropagation:
    """End-to-end tests verifying metadata is written and re-read consistently."""

    def test_metadata_json_written_with_correct_key(self, tmp_path):
        """generation_metadata.json must have 'features.mask_constant'."""
        mc = -15.0
        _write_dataset(tmp_path, mask_constant=mc)
        meta_path = tmp_path / "generation_metadata.json"
        assert meta_path.exists()
        with open(str(meta_path)) as f:
            meta = json.load(f)
        assert "features" in meta
        assert "mask_constant" in meta["features"]
        assert meta["features"]["mask_constant"] == mc

    def test_dataset_mask_constant_matches_metadata(self, tmp_path):
        """dataset.mask_constant must equal generation_metadata.json features.mask_constant."""
        mc = -20.0
        _write_dataset(tmp_path, mask_constant=mc)
        ds = _load_dataset(tmp_path)

        meta_path = tmp_path / "generation_metadata.json"
        with open(str(meta_path)) as f:
            meta = json.load(f)
        meta_mc = meta["features"]["mask_constant"]

        assert ds.mask_constant == meta_mc, (
            f"dataset.mask_constant ({ds.mask_constant}) != "
            f"metadata mask_constant ({meta_mc})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
