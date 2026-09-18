"""geo_center_norm_scale — geo-PE factor applied at Stage-2 normalization (D6).

plan_sphere_iso_f64_k4_2026-07-31 Phase 8. The opt-in dataset-config key moves
the geodesic-PE input factor (model ``geo_pe_scale``) into the DATA path: the
loader multiplies the ``geodesic_center`` column by the resolved factor right
after the ``/= max_dist`` of Stage-2 normalization — at the dataset dtype, i.e.
in float64 on a ``dtype: float64`` dataset, BEFORE any model boundary cast —
and divides it back out in ``_denormalize_results``. Absent key ⇒ 1.0 ⇒
byte-identical; ``'max_neighbors'`` resolves to the SAVED per-ring cap.
"""
import numpy as np
import pytest
import torch

from DataSets.gaussian_dataset import GaussianPatchDataset
from DataSets.utils.config_utils import SHARED_CONFIG_KEYS

SAVED = 6      # saved neighbour cap (on-disk rows per patch)
ENTRY = 5      # xyz(3) + geodesic_center(1) + source_geo(1)
GC_COL = 3     # geodesic_center offset inside the extracted entry
GEO_COL = 4    # source-geodesic (label distance) offset inside the entry
MASK = -10.0
N_EXAMPLES = 16
RING = 2


def _make_rows(n, rng, pad_last_neighbor=False):
    rows = []
    for i in range(n):
        row = []
        for j in range(SAVED):
            if pad_last_neighbor and j == SAVED - 1:
                row += [MASK] * ENTRY                      # padded neighbour
                continue
            row += list(rng.normal(size=3) * 0.1)          # xyz
            row.append(0.1 * (j + 1) + 0.01 * i)           # geodesic_center
            row.append(0.5 + 0.01 * j)                     # source geodesic
        row += [0.0, 0.0, 0.0, 0.0]                        # point features
        row.append(0.7 + 0.001 * i)                        # target
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


@pytest.fixture
def disk_ds(tmp_path):
    rng = np.random.default_rng(0)
    arr = _make_rows(N_EXAMPLES, rng)
    np.save(tmp_path / f"gaussian_examples_ring{RING}_n{N_EXAMPLES}.npy", arr)

    def make_config(**extra):
        cfg = {
            "output_dir": str(tmp_path),
            "attributes": ["xyz", "geodesic_center"],
            "ring_size_mapping": {"euclidean": {RING: SAVED}},
            "mask_constant": MASK,
            "nn_mean": 1,
            "normalize_per_patch": False,
            "normalize_from_center": True,
            "use_r1_min_val": False,
            "input_type": "mesh",
        }
        cfg.update(extra)
        return cfg

    return arr, make_config


# ---------------------------------------------------------------- resolution

def test_absent_key_resolves_to_1(disk_ds):
    _, make_config = disk_ds
    ds = GaussianPatchDataset(config=make_config(), ring=RING)
    assert ds.geo_center_norm_scale == 1.0


def test_max_neighbors_preset_resolves_to_saved_cap(disk_ds):
    _, make_config = disk_ds
    ds = GaussianPatchDataset(
        config=make_config(geo_center_norm_scale="max_neighbors"), ring=RING)
    assert ds.geo_center_norm_scale == float(SAVED)


def test_numeric_value(disk_ds):
    _, make_config = disk_ds
    ds = GaussianPatchDataset(
        config=make_config(geo_center_norm_scale=7.5), ring=RING)
    assert ds.geo_center_norm_scale == 7.5


def test_invalid_values_raise(disk_ds):
    _, make_config = disk_ds
    for bad in (0.0, -3.0, "bogus"):
        with pytest.raises(ValueError):
            GaussianPatchDataset(
                config=make_config(geo_center_norm_scale=bad), ring=RING)


def test_requires_geodesic_center_attribute(disk_ds):
    _, make_config = disk_ds
    with pytest.raises(ValueError):
        GaussianPatchDataset(
            config=make_config(geo_center_norm_scale="max_neighbors"),
            ring=RING, attributes=["xyz"])


def test_key_in_shared_config_keys():
    assert "geo_center_norm_scale" in SHARED_CONFIG_KEYS


# ---------------------------------------------------------------- behaviour

def test_explicit_1_is_bitwise_identical(disk_ds):
    _, make_config = disk_ds
    ds_plain = GaussianPatchDataset(config=make_config(), ring=RING)
    ds_one = GaussianPatchDataset(
        config=make_config(geo_center_norm_scale=1.0), ring=RING)
    for i in range(N_EXAMPLES):
        for a, b in zip(ds_plain[i], ds_one[i]):
            assert torch.equal(a, b)


@pytest.mark.parametrize("dtype", [None, "float64"])
def test_scale_multiplies_only_gc_column(disk_ds, dtype):
    _, make_config = disk_ds
    extra = {} if dtype is None else {"dtype": dtype}
    scale = 7.0
    ds_plain = GaussianPatchDataset(config=make_config(**extra), ring=RING)
    ds_scaled = GaussianPatchDataset(
        config=make_config(geo_center_norm_scale=scale, **extra), ring=RING)
    for i in range(N_EXAMPLES):
        nb_p, pf_p, tg_p, vm_p = ds_plain[i]
        nb_s, pf_s, tg_s, vm_s = ds_scaled[i]
        # gc column = plain gc × scale (same op order ⇒ bitwise equal)
        assert torch.equal(nb_s[:, GC_COL], nb_p[:, GC_COL] * scale)
        # every other column, the point features, target and mask are untouched
        other = [c for c in range(ENTRY) if c != GC_COL]
        assert torch.equal(nb_s[:, other], nb_p[:, other])
        assert torch.equal(pf_s, pf_p)
        assert torch.equal(tg_s, tg_p)
        assert torch.equal(vm_s, vm_p)


def test_padded_rows_keep_mask_constant(tmp_path):
    rng = np.random.default_rng(1)
    arr = _make_rows(N_EXAMPLES, rng, pad_last_neighbor=True)
    np.save(tmp_path / f"gaussian_examples_ring{RING}_n{N_EXAMPLES}.npy", arr)
    cfg = {
        "output_dir": str(tmp_path),
        "attributes": ["xyz", "geodesic_center"],
        "ring_size_mapping": {"euclidean": {RING: SAVED}},
        "mask_constant": MASK,
        "nn_mean": 1,
        "normalize_per_patch": False,
        "normalize_from_center": True,
        "use_r1_min_val": False,
        "input_type": "mesh",
        "geo_center_norm_scale": 7.0,
    }
    ds = GaussianPatchDataset(config=cfg, ring=RING)
    nb, _, _, vm = ds[0]
    assert not vm[SAVED - 1]
    assert nb[SAVED - 1, GC_COL] == MASK  # padded gc untouched by the scale


def test_get_item_from_raw_parity(disk_ds):
    arr, make_config = disk_ds
    ds = GaussianPatchDataset(
        config=make_config(geo_center_norm_scale="max_neighbors",
                           dtype="float64"), ring=RING)
    for i in (0, N_EXAMPLES - 1):
        for a, b in zip(ds[i], ds.get_item_from_raw(arr[i])):
            assert torch.equal(a, b)


def test_denormalize_round_trip(disk_ds):
    arr, make_config = disk_ds
    ds = GaussianPatchDataset(
        config=make_config(geo_center_norm_scale="max_neighbors",
                           dtype="float64"), ring=RING)
    raw = arr[0]
    nb, pf, tg, vm, params = ds.get_item_from_raw(raw, return_norm_params=True)
    nb_dn, pf_dn, tg_dn = ds._denormalize_results(nb, pf, tg, params)
    raw_gc = torch.from_numpy(
        raw[: SAVED * ENTRY].reshape(SAVED, ENTRY)[:, GC_COL].copy())
    # scale divided back out ⇒ the ORIGINAL (pre-Stage-2) gc values return
    assert torch.allclose(nb_dn[:, GC_COL], raw_gc, atol=1e-12, rtol=0)
    # the label distance and target round-trip too
    raw_geo = torch.from_numpy(
        raw[: SAVED * ENTRY].reshape(SAVED, ENTRY)[:, GEO_COL].copy())
    assert torch.allclose(nb_dn[:, GEO_COL], raw_geo, atol=1e-12, rtol=0)
    assert torch.allclose(tg_dn, torch.tensor(raw[-1]), atol=1e-12, rtol=0)


def test_scaling_runs_at_data_precision(disk_ds):
    """The D6 point: on a float64 dataset the ×scale product is float64."""
    _, make_config = disk_ds
    ds = GaussianPatchDataset(
        config=make_config(geo_center_norm_scale="max_neighbors",
                           dtype="float64"), ring=RING)
    nb, _, _, _ = ds[0]
    assert nb.dtype == torch.float64
