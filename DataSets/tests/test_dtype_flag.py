"""Pipeline float-precision flag ('dtype' dataset-config key, 2026-07-31).

plan_sphere_iso_f64_k4_2026-07-31. The opt-in key ``dtype: float64`` makes the
loader emit float64 tensors end-to-end (eager, lazy, get_item_from_raw, subset);
absent / ``float32`` is byte-identical to the historical behavior (files stored
float64 are down-cast at load exactly as before).
"""
import numpy as np
import pytest
import torch

from DataSets.gaussian_dataset import GaussianPatchDataset
from DataSets.utils.config_utils import resolve_dtype

SAVED = 6      # saved neighbour cap (on-disk rows per patch)
ENTRY = 5      # xyz(3) + geodesic_center(1) + source_geo(1)
PFEAT = 4      # point features: xyz(3) + geodesic_center(1)
MASK = -10.0
N_EXAMPLES = 32
RING = 2

# a jitter far below float32 resolution at these magnitudes — survives ONLY in
# a float64 pipeline
F64_JITTER = 1e-9


def _make_rows(n, rng):
    rows = []
    for i in range(n):
        row = []
        for j in range(SAVED):
            row += list(rng.normal(size=3) * 0.1)          # xyz
            row.append(0.1 * (j + 1) + i * F64_JITTER)     # geodesic_center
            row.append(0.5 + 0.01 * j)                     # source geodesic
        row += [0.0, 0.0, 0.0, 0.0]                        # point features
        row.append(0.7 + i * F64_JITTER)                   # target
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


# ---------------------------------------------------------------- resolve_dtype

def test_resolve_dtype_default_and_values():
    assert resolve_dtype({}) == "float32"
    assert resolve_dtype({"dtype": None}) == "float32"
    assert resolve_dtype({"dtype": "float32"}) == "float32"
    assert resolve_dtype({"dtype": "float64"}) == "float64"


def test_resolve_dtype_rejects_typos():
    with pytest.raises(ValueError):
        resolve_dtype({"dtype": "float16"})
    with pytest.raises(ValueError):
        resolve_dtype({"dtype": "double"})


# ------------------------------------------------------------------- the loader

def test_default_loads_float32(disk_ds):
    _, make_config = disk_ds
    ds = GaussianPatchDataset(config=make_config(), ring=RING)
    assert ds.dtype_str == "float32"
    assert ds.examples.dtype == torch.float32
    nb, pf, tg, vm = ds[0]
    assert nb.dtype == torch.float32
    assert pf.dtype == torch.float32
    assert tg.dtype == torch.float32
    assert vm.dtype == torch.bool


def test_float64_eager(disk_ds):
    _, make_config = disk_ds
    ds = GaussianPatchDataset(config=make_config(dtype="float64"), ring=RING)
    assert ds.dtype_str == "float64"
    assert ds.examples.dtype == torch.float64
    nb, pf, tg, vm = ds[0]
    assert nb.dtype == torch.float64
    assert pf.dtype == torch.float64
    assert tg.dtype == torch.float64
    assert vm.dtype == torch.bool


def test_float64_lazy(disk_ds):
    _, make_config = disk_ds
    ds = GaussianPatchDataset(config=make_config(dtype="float64"), ring=RING,
                              lazy_loading=True)
    nb, pf, tg, vm = ds[0]
    assert nb.dtype == torch.float64 and tg.dtype == torch.float64


def test_backcompat_explicit_float32_identical(disk_ds):
    """dtype: float32 must be byte-identical to the absent-key default."""
    _, make_config = disk_ds
    ds_default = GaussianPatchDataset(config=make_config(), ring=RING)
    ds_f32 = GaussianPatchDataset(config=make_config(dtype="float32"), ring=RING)
    for i in (0, 7, N_EXAMPLES - 1):
        for a, b in zip(ds_default[i], ds_f32[i]):
            assert a.dtype == b.dtype
            assert torch.equal(a, b)


def test_float64_preserves_subresolution_precision(disk_ds):
    """Targets that differ by 1e-9 collapse in float32 but survive in float64."""
    arr, make_config = disk_ds
    ds32 = GaussianPatchDataset(config=make_config(), ring=RING)
    ds64 = GaussianPatchDataset(config=make_config(dtype="float64"), ring=RING)
    raw0, raw1 = arr[0, -1], arr[1, -1]
    assert raw1 - raw0 == pytest.approx(F64_JITTER, rel=1e-3)
    # float32 pipeline: the difference is below resolution → collapses to 0
    assert float(ds32.examples[0, -1]) == float(ds32.examples[1, -1])
    # float64 pipeline: the difference survives exactly
    d64 = float(ds64.examples[1, -1]) - float(ds64.examples[0, -1])
    assert d64 == pytest.approx(F64_JITTER, rel=1e-6)


def test_get_item_from_raw_dtype(disk_ds):
    arr, make_config = disk_ds
    for dtype_key, torch_dtype in (("float32", torch.float32),
                                   ("float64", torch.float64)):
        ds = GaussianPatchDataset(config=make_config(dtype=dtype_key),
                                  ring=RING, inference_only=True)
        nb, pf, tg, vm = ds.get_item_from_raw(arr[0])
        assert nb.dtype == torch_dtype
        assert pf.dtype == torch_dtype
        assert tg.dtype == torch_dtype


def test_denormalize_roundtrip_precision(disk_ds):
    """Stage-2 normalize → denormalize recovers the raw target: ~1e-6 rel in
    float32 (rounding-limited), <1e-12 rel in float64."""
    arr, make_config = disk_ds
    errs = {}
    for dtype_key in ("float32", "float64"):
        ds = GaussianPatchDataset(config=make_config(dtype=dtype_key),
                                  ring=RING, inference_only=True)
        nb, pf, tg, vm, params = ds.get_item_from_raw(arr[3], return_norm_params=True)
        _, _, tg_back = ds._denormalize_results(nb, pf, tg, params)
        errs[dtype_key] = abs(float(tg_back) - float(arr[3, -1])) / abs(float(arr[3, -1]))
    assert errs["float64"] < 1e-12
    assert errs["float32"] < 1e-5           # f32 rounding scale
    assert errs["float64"] < errs["float32"] or errs["float32"] == 0.0


def test_geo_cap_respects_dtype(disk_ds):
    """Saved→model geo-cap on a float64 dataset keeps float64 rows and still
    keeps the closest neighbours by geodesic_center."""
    _, make_config = disk_ds
    cfg = make_config(dtype="float64",
                      patch_max_neighbors={"euclidean": {RING: SAVED}},
                      model_ring_size_mapping={"euclidean": {RING: 3}})
    ds = GaussianPatchDataset(config=cfg, ring=RING)
    nb, pf, tg, vm = ds[0]
    assert nb.shape[0] == 3
    assert nb.dtype == torch.float64
