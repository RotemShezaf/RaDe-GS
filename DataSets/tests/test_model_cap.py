"""Task 3 — saved-vs-model neighbour cap (geo-cap at load).

plan_pipeline_bias_fixes_2026-07-14. These test the core reduction logic
(GaussianPatchDataset._model_cap_indices) directly: keep the closest model_max
neighbours by distance-from-center among the post-dropout survivors, drop the
farthest (or a random subset), padding rows sort last. Full end-to-end (config
resolution + patch-gen + training) is covered by the E2E smoke.
"""
import torch
import pytest

from DataSets.gaussian_dataset import GaussianPatchDataset as G


class _Fake:
    """Minimal stand-in carrying just the attributes _model_cap_indices reads."""
    def __init__(self, model_max, geo_off=3, xyz_off=0, policy="farthest", mask=-10.0):
        self.max_neighbors = model_max
        self._geo_center_off = geo_off
        self._xyz_off = xyz_off
        self.cap_drop_policy = policy
        self.mask_constant = mask


def _nbhd(geo, labels):
    # entry = [x, y, z, geodesic_center, label]
    rows = [[0, 0, 0, g, l] for g, l in zip(geo, labels)]
    return torch.tensor(rows, dtype=torch.float32)


def test_farthest_keeps_closest_valid():
    f = _Fake(model_max=3)
    nb = _nbhd([5, 1, 9, 2, 7, 3], [1, 1, 1, 1, 1, 1])
    keep = G._model_cap_indices(f, nb, torch.zeros(4))
    assert len(keep) == 3
    assert set(keep.tolist()) == {1, 3, 5}          # geo 1,2,3 are the closest


def test_invalid_rows_excluded_and_sort_last():
    f = _Fake(model_max=3)
    # geo 1 is closest but MASKED -> must be excluded; keep next-closest valid (2,3,5)
    nb = _nbhd([5, 1, 9, 2, 7, 3], [1, -10.0, 1, 1, 1, 1])
    keep = G._model_cap_indices(f, nb, torch.zeros(4))
    assert 1 not in keep.tolist()
    assert set(keep.tolist()) == {3, 5, 0}          # geo 2,3,5 (closest valid)


def test_fewer_valid_than_model_pads_with_invalid():
    f = _Fake(model_max=4)
    nb = _nbhd([5, 1, 9, 2, 7, 3], [1, 1, -10.0, -10.0, -10.0, -10.0])  # only 2 valid
    keep = G._model_cap_indices(f, nb, torch.zeros(4))
    assert len(keep) == 4                            # exactly model_max rows
    valid_kept = [i for i in keep.tolist() if nb[i, -1] != f.mask_constant]
    assert set(valid_kept) == {0, 1}                # both valid kept, rest are padding


def test_euclidean_fallback_when_no_geo_center():
    f = _Fake(model_max=2, geo_off=None)             # no geodesic_center column
    # xyz at cols 0:3; center (point) at origin -> distance = norm(xyz)
    nb = torch.tensor([
        [3, 0, 0, 0, 1.0],   # dist 3
        [1, 0, 0, 0, 1.0],   # dist 1  (closest)
        [2, 0, 0, 0, 1.0],   # dist 2
    ], dtype=torch.float32)
    keep = G._model_cap_indices(f, nb, torch.zeros(3))
    assert set(keep.tolist()) == {1, 2}              # closest two by euclidean


def test_random_policy_keeps_model_max_valid():
    f = _Fake(model_max=3, policy="random")
    nb = _nbhd([5, 1, 9, 2, 7, 3], [1, 1, 1, 1, 1, 1])
    keep = G._model_cap_indices(f, nb, torch.zeros(4))
    assert len(keep) == 3
    # random keeps VALID rows (all valid here) — just check count + validity
    assert all(nb[i, -1] != f.mask_constant for i in keep.tolist())


def test_deterministic_overrides_random_policy():
    f = _Fake(model_max=3, policy="random")
    nb = _nbhd([5, 1, 9, 2, 7, 3], [1, 1, 1, 1, 1, 1])
    keep = G._model_cap_indices(f, nb, torch.zeros(4), deterministic=True)
    assert set(keep.tolist()) == {1, 3, 5}          # closest by geo, ignoring 'random'
