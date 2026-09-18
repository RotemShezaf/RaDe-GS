"""DeepAccurateSolver at inference: ModelHandler loading/inference + Fast Marching.

plan_deep_accurate_solver_2026-09-18.md (D25 state-dict inference, D26 --no_floor,
D38 FM tests). Seed-repeatable via SOLVER_TEST_SEED (default 0).
"""
import os

import numpy as np
import pytest
import torch
import yaml

from geodesic_propagation.fast_marching import FastMarchingPropagator, create_propagator
from geodesic_propagation.input_builder import GaussianInputBuilder
from geodesic_propagation.utils.model_handler import ModelHandler
from models.deep_accurate_solver import DeepAccurateSolver

SEED = int(os.environ.get("SOLVER_TEST_SEED", "0"))
ATTRS = ["xyz", "geodesic_center"]
ENTRY = 5
PFEAT = 4
NNB = 6
TINY_SOLVER = dict(solver_stage_widths=[8, 8], solver_blocks_per_stage=1,
                   solver_latent_dim=8, solver_head_dims=[8])
TINY_CTOR = dict(stage_widths=(8, 8), blocks_per_stage=1, latent_dim=8, head_dims=(8,))


@pytest.fixture(autouse=True)
def _seed_everything():
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def _inputs(dtype=torch.float32, b=3, entry=ENTRY, n=NNB):
    nb = torch.rand(b, n, entry, dtype=dtype)
    pf = torch.zeros(b, entry - 1, dtype=dtype)
    vm = torch.ones(b, n, dtype=torch.bool)
    vm[:, -1] = False
    return nb, pf, vm


# ═════════════════════════════════════════════════════════════════════════
# ModelHandler
# ═════════════════════════════════════════════════════════════════════════

def test_create_model_routes_to_solver():
    mh = ModelHandler(device="cpu")
    mh.create_model({"architecture": "deep_solver", "attributes": ATTRS, "max_neighbors": NNB, **TINY_SOLVER})
    assert isinstance(mh.model, DeepAccurateSolver)
    nb, pf, vm = _inputs()
    out = mh.predict(nb, pf, vm)
    assert out.shape == (3, 1) and torch.isfinite(out).all()
    assert mh.get_attributes() == ATTRS and mh.get_max_neighbors() == NNB


def test_config_in_checkpoint_roundtrip(tmp_path):
    ref = DeepAccurateSolver(attributes=ATTRS, max_neighbors=NNB, preset="model2", **TINY_CTOR).eval()
    cfg = {"architecture": "deep_solver", "attributes": ATTRS, "max_neighbors": NNB,
           "solver_preset": "model2", **TINY_SOLVER}
    p = tmp_path / "solver.pth"
    torch.save({"model_state_dict": ref.state_dict(), "config": cfg}, p)
    mh = ModelHandler(model_path=p, device="cpu")
    assert isinstance(mh.model, DeepAccurateSolver) and mh.model.hparams["pool"] == "avg"
    nb, pf, vm = _inputs()
    with torch.no_grad():
        assert torch.allclose(mh.predict(nb, pf, vm), ref(nb, pf, vm))


def test_state_dict_only_checkpoint_infers_structure(tmp_path):
    """Trainer checkpoints carry no config; without a YAML the structural keys
    come from tensor shapes and attributes fall back to the input-width map."""
    ref = DeepAccurateSolver(attributes=["xyz"], **TINY_CTOR).eval()
    p = tmp_path / "best_model.pth"
    torch.save({"model_state_dict": ref.state_dict(), "epoch": 3}, p)
    mh = ModelHandler(model_path=p, device="cpu")
    assert isinstance(mh.model, DeepAccurateSolver)
    assert mh.config["architecture"] == "deep_solver"
    assert mh.model.hparams["stage_widths"] == (8, 8) and mh.model.hparams["latent_dim"] == 8
    assert mh.model.hparams["head_dims"] == (8,) and mh.get_attributes() == ["xyz"]
    for k, v in ref.state_dict().items():
        assert torch.equal(mh.model.state_dict()[k], v)
    nb, pf, vm = _inputs(entry=4)
    with torch.no_grad():
        assert torch.allclose(mh.predict(nb, pf, vm), ref(nb, pf, vm))


def _write_yamls(tmp_path, attributes, preset="model3"):
    ds = {
        "output_dir": str(tmp_path), "attributes": attributes, "nn_mean": 1.0,
        "mask_constant": -10.0, "use_r1_min_val": False, "use_mahalanobis": False,
        "ring_size_mapping": {"euclidean": {2: 9}},
        "model_ring_size_mapping": {"euclidean": {2: NNB}},
    }
    ds_path = tmp_path / "dataset.yaml"
    ds_path.write_text(yaml.safe_dump(ds))
    train = {
        "dataset": {"dataset_config": str(ds_path), "ring": 2},
        "model": {"architecture": "deep_solver", "solver_preset": preset,
                  "point_attributes": [], "compute_dtype": "float32", **TINY_SOLVER},
    }
    tr_path = tmp_path / "train.yaml"
    tr_path.write_text(yaml.safe_dump(train))
    return tr_path


def test_training_yaml_resolves_attributes_cap_and_preset(tmp_path):
    ref = DeepAccurateSolver(attributes=ATTRS, preset="model3", **TINY_CTOR).eval()
    p = tmp_path / "best_model.pth"
    torch.save({"model_state_dict": ref.state_dict()}, p)
    tr_path = _write_yamls(tmp_path, ATTRS, preset="model3")
    mh = ModelHandler(model_path=p, train_config_path=tr_path, device="cpu")
    assert mh.get_attributes() == ATTRS
    assert mh.get_max_neighbors() == NNB                      # model cap from model_ring_size_mapping
    assert mh.model.hparams["negative_slope"] == pytest.approx(0.001)   # preset honoured (non-structural)
    assert mh.get_ring() == 2 and mh.get_dataset_config_path().endswith("dataset.yaml")
    nb, pf, vm = _inputs()
    with torch.no_grad():
        assert torch.allclose(mh.predict(nb, pf, vm), ref(nb, pf, vm))


def test_training_yaml_attribute_mismatch_raises(tmp_path):
    ref = DeepAccurateSolver(attributes=ATTRS, **TINY_CTOR)          # input width 4
    p = tmp_path / "best_model.pth"
    torch.save({"model_state_dict": ref.state_dict()}, p)
    tr_path = _write_yamls(tmp_path, ["xyz", "opacity", "scale"])   # width 8
    with pytest.raises(ValueError, match="input width"):
        ModelHandler(model_path=p, train_config_path=tr_path, device="cpu")


def test_float64_solver_checkpoint_loads_as_float64(tmp_path):
    ref = DeepAccurateSolver(attributes=ATTRS, **TINY_CTOR).double()
    p = tmp_path / "m64.pth"
    torch.save({"model_state_dict": ref.state_dict(),
                "config": {"architecture": "deep_solver", "attributes": ATTRS, **TINY_SOLVER}}, p)
    mh = ModelHandler(model_path=p, device="cpu")
    assert next(mh.model.parameters()).dtype == torch.float64
    out = mh.predict(*_inputs(torch.float64))
    assert out.dtype == torch.float64 and torch.isfinite(out).all()


def test_float32_solver_boundary_casts_float64_inputs(tmp_path):
    ref = DeepAccurateSolver(attributes=ATTRS, **TINY_CTOR)
    p = tmp_path / "m32.pth"
    torch.save({"model_state_dict": ref.state_dict(),
                "config": {"architecture": "deep_solver", "attributes": ATTRS, **TINY_SOLVER}}, p)
    mh = ModelHandler(model_path=p, device="cpu")
    assert next(mh.model.parameters()).dtype == torch.float32
    out = mh.predict(*_inputs(torch.float64))
    assert out.dtype == torch.float64 and torch.isfinite(out).all()


# ═════════════════════════════════════════════════════════════════════════
# Fast Marching with a tiny solver
# ═════════════════════════════════════════════════════════════════════════

def _chain(n):
    pos = np.zeros((n, 3), dtype=np.float32)
    pos[:, 0] = np.arange(n, dtype=np.float32)
    nbrs = {}
    for i in range(n):
        ns = []
        if i > 0:
            ns.append(i - 1)
        if i < n - 1:
            ns.append(i + 1)
        nbrs[i] = np.array(ns, dtype=np.int64)
    return pos, nbrs


def _grid(rows, cols):
    pos = np.array([[r, c, 0] for r in range(rows) for c in range(cols)], dtype=np.float32)
    nbrs = {}
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        ns = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols:
                ns.append(nr * cols + nc)
        nbrs[idx] = np.array(ns, dtype=np.int64)
    return pos, nbrs


def _xyz_config(max_neighbors=4, ring=1):
    return {
        "output_dir": "/tmp/test_deep_solver_fm", "attributes": ["xyz"], "nn_mean": 1.0,
        "mask_constant": -10.0, "use_r1_min_val": False, "use_mahalanobis": False,
        "n_neighbors": 3,
        "ring_size_mapping": {"euclidean": {ring: max_neighbors}},
    }


def _builder(positions, max_neighbors=4, ring=1):
    return GaussianInputBuilder(positions=positions, dataset_config=_xyz_config(max_neighbors, ring),
                                ring=ring, normalization_factor=1.0, device="cpu")


def _solver_handler(max_neighbors=4):
    mh = ModelHandler(device="cpu")
    mh.create_model({"architecture": "deep_solver", "attributes": ["xyz"],
                     "max_neighbors": max_neighbors, **TINY_SOLVER})
    return mh


def _prop(positions, ring1, handler=None, use_floors=True):
    return FastMarchingPropagator(
        model_handler=handler or _solver_handler(), input_builder=_builder(positions),
        ring1_neighbors=ring1, ring=1, verbose=False, use_floors=use_floors)


@pytest.mark.parametrize("method", ["propagate", "propagate_batch"])
def test_fm_chain_visits_all_with_solver(method):
    pos, nbrs = _chain(10)
    p = _prop(pos, nbrs)
    d = p.propagate([0]) if method == "propagate" else p.propagate_batch([0], batch_size=4)
    assert d.shape == (10,) and np.all(np.isfinite(d))
    assert d[0] == 0.0 and np.all(d >= 0)
    assert p.visited_mask.all()


def test_fm_grid_visits_all_with_solver():
    pos, nbrs = _grid(5, 5)
    p = _prop(pos, nbrs)
    d = p.propagate_batch([12], batch_size=8)
    assert np.all(np.isfinite(d)) and d[12] == 0.0 and np.all(d >= 0)


def test_fm_multi_source_zero_at_every_source():
    pos, nbrs = _chain(12)
    p = _prop(pos, nbrs)
    d = p.propagate_batch([0, 7], batch_size=4)
    assert d[0] == 0.0 and d[7] == 0.0 and np.all(np.isfinite(d))


def test_fm_result_invariant_to_neighbor_list_order():
    """A set model must give the same FM field whatever order the neighbour
    lists come in (the transformer sorts; the solver needs no sort)."""
    pos, nbrs = _grid(4, 5)
    rev = {k: v[::-1].copy() for k, v in nbrs.items()}
    h = _solver_handler()
    d1 = _prop(pos, nbrs, handler=h).propagate_batch([0], batch_size=8)
    d2 = _prop(pos, rev, handler=h).propagate_batch([0], batch_size=8)
    assert np.allclose(d1, d2, atol=1e-5), np.abs(d1 - d2).max()


def test_use_floors_default_true_and_settable():
    pos, nbrs = _chain(5)
    assert _prop(pos, nbrs).use_floors is True
    assert _prop(pos, nbrs, use_floors=False).use_floors is False


def test_no_floor_never_clamps_and_still_visits_all():
    pos, nbrs = _chain(10)
    p = _prop(pos, nbrs, use_floors=False)
    d = p.propagate_batch([0], batch_size=4)
    assert np.all(np.isfinite(d)) and d[0] == 0.0
    assert p._stats_floor_wins == 0 and p._stats_model_wins > 0
    p2 = _prop(pos, nbrs, use_floors=False)
    d2 = p2.propagate([0])
    assert np.all(np.isfinite(d2)) and p2._stats_floor_wins == 0
    p3 = _prop(pos, nbrs, use_floors=False)
    d3 = p3.propagate_batch([0], batch_size=4, refine_passes=1)
    assert np.all(np.isfinite(d3)) and p3._stats_floor_wins == 0


def test_denormalize_clamp_min_input_flag():
    pos, nbrs = _chain(6)
    ib = _builder(pos)
    dist = np.full(6, np.inf, dtype=np.float32)
    dist[0] = 0.0
    visited = np.zeros(6, dtype=bool)
    visited[0] = True
    res = ib.build_input(point_idx=1, all_neighbor_indices=np.array([0, 2]), neighbor_distances=dist,
                         ring1_neighbor_indices=nbrs[1], visited_mask=visited)
    assert res is not None
    _, _, _, info = res
    raw = -1000.0
    clamped = ib.denormalize_result(raw, info)
    unclamped = ib.denormalize_result(raw, info, clamp_min_input=False)
    assert clamped == pytest.approx(max(unclamped, info["min_input"]))
    assert clamped >= info["min_input"] and unclamped < clamped
    assert ib.denormalize_result(raw, info, clamp_min_input=True) == clamped   # default == True


def test_create_propagator_passes_use_floors(tmp_path):
    pos, _ = _chain(30)
    ref = DeepAccurateSolver(attributes=["xyz"], max_neighbors=4, **TINY_CTOR)
    p = tmp_path / "solver.pth"
    torch.save({"model_state_dict": ref.state_dict(),
                "config": {"architecture": "deep_solver", "attributes": ["xyz"], "max_neighbors": 4, **TINY_SOLVER}}, p)
    prop = create_propagator(model_path=str(p), gaussian_data={"positions": pos},
                             dataset_config=_xyz_config(), ring=1, device="cpu", verbose=False,
                             use_floors=False)
    assert isinstance(prop.model_handler.model, DeepAccurateSolver) and prop.use_floors is False
    d = prop.propagate_batch([0], batch_size=8)
    assert d[0] == 0.0 and np.isfinite(d).sum() > 1
    prop_default = create_propagator(model_path=str(p), gaussian_data={"positions": pos},
                                     dataset_config=_xyz_config(), ring=1, device="cpu", verbose=False)
    assert prop_default.use_floors is True
