"""Opt-in LOAD-time keys `row_subset` and `sidecar_columns`, and the `src_euclid`
attribute (2026-12-17, plan_experiment_run_E1_E3).

* absent keys => the dataset is the same object state and returns the same items;
* `row_subset` keeps exactly the listed rows, in order (eager, lazy, subset class,
  combined per-source), and rejects unsorted / repeated / out-of-range lists;
* a side-car column gives the same items as the same column stored in the row;
* `src_euclid` is scaled like a distance in both normalization stages.
"""
import numpy as np
import pytest
import torch
import yaml

from DataSets.gaussian_dataset import (CombinedGaussianPatchDataset, GaussianPatchDataset,
                                       GaussianPatchSubsetDataset)
from DataSets.utils.config_utils import PER_SOURCE_LOAD_KEYS, merge_source_config
from DataSets.utils.training_patches_helpers import (denormalize_neighborhood,
                                                     normalize_neighborhood)

CAP, MASK, N = 6, -10.0, 40
FULL = ["xyz", "h_local", "src_euclid"]        # src_euclid LAST before the geodesic
DISK = ["xyz", "h_local"]


def _rows(seed=0):
    """Rows in the FULL layout: CAP x (xyz3, h_local, src_euclid, geo), point (xyz3,
    h_local, src_euclid), r1_min, target."""
    g = np.random.default_rng(seed)
    nb = g.normal(size=(N, CAP, 6))
    nb[:, :, 3] = g.uniform(0.05, 0.2, size=(N, CAP))
    nb[:, :, 5] = g.uniform(0.0, 3.0, size=(N, CAP))
    nb[:, -2:, 5] = MASK                                    # two masked slots
    pt = np.zeros((N, 5)); pt[:, 3] = g.uniform(0.05, 0.2, size=N)
    r1 = g.uniform(0.0, 1.0, size=(N, 1))
    tgt = (np.arange(N, dtype=np.float64) + 1.0).reshape(N, 1)   # row id in the label
    full = np.concatenate([nb.reshape(N, -1), pt, r1, tgt], axis=1)
    disk = np.concatenate([np.delete(nb, 4, axis=2).reshape(N, -1), np.delete(pt, 4, axis=1),
                           r1, tgt], axis=1)
    side = np.concatenate([nb[:, :, 4], pt[:, 4:5]], axis=1)   # (N, CAP + 1)
    return full, disk, side


def _cfg(path, attrs, **extra):
    c = {"output_dir": str(path), "attributes": list(attrs), "dtype": "float64",
         "use_mahalanobis": False, "use_r1_min_val": True, "mask_constant": MASK,
         "nn_mean": 1, "ring_size_mapping": {"euclidean": {2: CAP}}}
    c.update(extra)
    return c


@pytest.fixture()
def dirs(tmp_path):
    full, disk, side = _rows()
    d_full, d_disk = tmp_path / "full", tmp_path / "disk"
    d_full.mkdir(); d_disk.mkdir()
    np.save(d_full / f"gaussian_examples_ring2_n{N}.npy", full)
    np.save(d_disk / f"gaussian_examples_ring2_n{N}.npy", disk)
    np.save(tmp_path / "side.npy", side)
    return tmp_path, d_full, d_disk


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


def _ds(cfg, attrs, cls=GaussianPatchDataset, **kw):
    return cls(config=cfg, attributes=list(attrs), ring=2, use_r1_min=True, **kw)


def test_absent_keys_leave_the_dataset_unchanged(dirs):
    tmp, d_full, _ = dirs
    ds = _ds(_cfg(d_full, FULL), FULL)
    assert ds._row_index is None and ds._sidecar is None and ds._sidecar_attrs == []
    assert len(ds) == N
    allrows = tmp / "all.npy"
    np.save(allrows, np.arange(N, dtype=np.int64))
    ds2 = _ds(_cfg(d_full, FULL, row_subset=str(allrows)), FULL)
    assert all(_same(ds[i], ds2[i]) for i in range(N))


@pytest.mark.parametrize("lazy", [False, True])
def test_row_subset_keeps_the_listed_rows(dirs, lazy):
    tmp, d_full, _ = dirs
    idx = np.array([1, 4, 5, 17, 39], dtype=np.int64)
    np.save(tmp / "idx.npy", idx)
    full = _ds(_cfg(d_full, FULL), FULL)
    sub = _ds(_cfg(d_full, FULL, row_subset=str(tmp / "idx.npy")), FULL, lazy_loading=lazy)
    assert len(sub) == len(idx) and sub.ring_info["num_examples"] == len(idx)
    for i, r in enumerate(idx):
        assert _same(sub[i], full[int(r)])


@pytest.mark.parametrize("bad", [[3, 2, 5], [2, 2, 5], [0, N], [-1, 3], []])
def test_row_subset_rejects_bad_lists(dirs, bad):
    tmp, d_full, _ = dirs
    np.save(tmp / "bad.npy", np.array(bad, dtype=np.int64))
    with pytest.raises(ValueError):
        _ds(_cfg(d_full, FULL, row_subset=str(tmp / "bad.npy")), FULL)


@pytest.mark.parametrize("lazy", [False, True])
@pytest.mark.parametrize("subset", [False, True])
def test_sidecar_column_equals_the_stored_column(dirs, lazy, subset):
    tmp, d_full, d_disk = dirs
    extra = {}
    idx = np.arange(N)
    if subset:
        idx = np.array([0, 3, 8, 21, 22, 38], dtype=np.int64)
        np.save(tmp / "idx.npy", idx)
        extra["row_subset"] = str(tmp / "idx.npy")
    ref = _ds(_cfg(d_full, FULL), FULL)
    ds = _ds(_cfg(d_disk, FULL, sidecar_columns={"src_euclid": str(tmp / "side.npy")}, **extra),
             FULL, lazy_loading=lazy)
    assert len(ds) == len(idx)
    for i, r in enumerate(idx):
        assert _same(ds[i], ref[int(r)])
    # a raw example built at inference holds the column in place: same parser as before
    full_rows, _, _ = _rows()
    assert _same(ds.get_item_from_raw(full_rows[7].copy()), ref.get_item_from_raw(full_rows[7].copy()))


def test_sidecar_follows_the_subset_class_and_checks_its_shape(dirs):
    tmp, d_full, d_disk = dirs
    cfg = _cfg(d_disk, FULL, sidecar_columns={"src_euclid": str(tmp / "side.npy")})
    ref = _ds(_cfg(d_full, FULL), FULL, cls=GaussianPatchSubsetDataset, max_examples=9, subset_seed=3)
    for lazy in (False, True):
        ds = _ds(cfg, FULL, cls=GaussianPatchSubsetDataset, max_examples=9, subset_seed=3,
                 lazy_loading=lazy)
        assert len(ds) == 9 and all(_same(ds[i], ref[i]) for i in range(9))
    np.save(tmp / "short.npy", np.zeros((N - 1, CAP + 1)))
    with pytest.raises(ValueError):
        _ds(_cfg(d_disk, FULL, sidecar_columns={"src_euclid": str(tmp / "short.npy")}), FULL)
    with pytest.raises(ValueError):
        _ds(_cfg(d_disk, DISK, sidecar_columns={"src_euclid": str(tmp / "side.npy")}), DISK)


def test_inference_only_dataset_ignores_the_sidecar(dirs):
    tmp, _, d_disk = dirs
    ds = _ds(_cfg(d_disk, FULL, sidecar_columns={"src_euclid": "/nonexistent.npy"}), FULL,
             inference_only=True)
    full_rows, _, _ = _rows()
    nb, pf, tgt, vm = ds.get_item_from_raw(full_rows[2].copy())
    assert nb.shape == (CAP, 6) and pf.shape == (5,)


def test_per_source_keys_reach_the_sub_datasets(dirs):
    tmp, d_full, d_disk = dirs
    assert set(PER_SOURCE_LOAD_KEYS) == {"row_subset", "sidecar_columns"}
    a, b = np.array([0, 2, 9], dtype=np.int64), np.array([5, 6, 30, 31], dtype=np.int64)
    np.save(tmp / "a.npy", a); np.save(tmp / "b.npy", b)
    master = _cfg(tmp / "unused", FULL)
    master.pop("output_dir")
    master["data_sources"] = [
        {"name": "s_full", "output_dir": str(d_full), "gaussian_output": None,
         "row_subset": str(tmp / "a.npy")},
        {"name": "s_disk", "output_dir": str(d_disk), "gaussian_output": None,
         "row_subset": str(tmp / "b.npy"),
         "sidecar_columns": {"src_euclid": str(tmp / "side.npy")}},
    ]
    m = merge_source_config(master, master["data_sources"][1])
    assert m["row_subset"].endswith("b.npy") and "src_euclid" in m["sidecar_columns"]
    assert "row_subset" not in merge_source_config(master, {"name": "x", "output_dir": "y"})
    (tmp / "combined.yaml").write_text(yaml.safe_dump(master))
    comb = CombinedGaussianPatchDataset(config=tmp / "combined.yaml", attributes=list(FULL),
                                        ring=2, use_r1_min=True)
    ref = _ds(_cfg(d_full, FULL), FULL)
    assert len(comb) == 7
    for i, r in enumerate(list(a) + list(b)):
        assert _same(comb[i], ref[int(r)])


def test_src_euclid_is_scaled_like_a_distance():
    # Stage 1 (generation / inference): scale only, no shift by min_input
    attrs = ["xyz", "src_euclid"]
    g = np.random.default_rng(1)
    valid = np.concatenate([g.normal(size=(3, 3)), g.normal(size=(3, 1)),
                            np.array([[2.0], [2.5], [3.0]])], axis=1)
    beyond = np.concatenate([g.normal(size=(2, 3)), g.normal(size=(2, 1)),
                             np.array([[9.0], [9.5]])], axis=1)
    r1 = valid.copy()
    pf = np.zeros(4)
    v0, b0 = valid.copy(), beyond.copy()
    vn, bn, pfn, r1n, p_u, r1min, m = normalize_neighborhood(
        valid_neighborhood=valid, beyond_neighborhood=beyond, p_features=pf,
        r1_neighborhood=r1, p_u=3.5, r1_min_val=2.0, attributes=attrs,
        current_normalization=0.25, nn_mean=1.0, mask_constant=MASK, sh_features=None)
    assert m == 2.0
    assert np.allclose(vn[:, 3], v0[:, 3] / 0.25) and np.allclose(bn[:, 3], b0[:, 3] / 0.25)
    assert np.allclose(vn[:, 4], (v0[:, 4] - 2.0) / 0.25) and pfn[3] == 0.0
    nb = np.vstack([vn, bn])
    back, pf_back, t_back, _ = denormalize_neighborhood(
        nb, pfn, p_u, r1min, min_input=m, current_normalization=0.25, nn_mean=1.0,
        attributes=attrs, mask_constant=MASK, sh_features=None)
    assert np.allclose(back[:3, 3], v0[:, 3]) and np.allclose(back[3:, 3], b0[:, 3])
    assert t_back == pytest.approx(3.5)


def test_src_euclid_stage2_divides_by_max_dist(tmp_path):
    cfg = _cfg(tmp_path, ["xyz", "src_euclid"])
    ds = GaussianPatchDataset(config=cfg, attributes=["xyz", "src_euclid"], ring=2,
                              use_r1_min=True, inference_only=True)
    g = torch.Generator().manual_seed(0)
    nb = torch.randn((CAP, 5), generator=g, dtype=torch.float64)
    nb[:, 4] = torch.rand(CAP, generator=g, dtype=torch.float64)
    pf = torch.zeros(4, dtype=torch.float64)
    nb0 = nb.clone()
    n2, p2, t2, _, par = ds._normalize_patches(nb.clone(), pf.clone(),
                                               torch.tensor(1.5, dtype=torch.float64))
    md = float(par["max_dist"])
    assert torch.allclose(n2[:, 3], nb0[:, 3] / md) and float(p2[3]) == 0.0
    assert torch.allclose(n2[:, 4], nb0[:, 4] / md)
    n3, p3, t3 = ds._denormalize_results(n2, p2, t2, par)
    assert torch.allclose(n3[:, 3], nb0[:, 3]) and float(t3) == pytest.approx(1.5)
