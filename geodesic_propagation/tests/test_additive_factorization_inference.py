"""Train / inference parity of the `src_euclid` attribute and the additive
factorization u = |x - x0| + u1 (2026-12-17, plan_experiment_run_E1_E3, E3 b).

On a unit icosphere with the analytic distance as "ground truth":
* the builder needs the source position and accepts exactly one source;
* the inference patch of a vertex equals the training patch of the same vertex;
* the stored column decodes to e(neighbour) - e(target), the target's value is 0;
* the EXACT smooth part u1, pushed through the model's formula (and through the real
  model class with an oracle head) and the propagator's denormalization, returns u.
"""
import numpy as np
import pytest
import torch
import torch.nn as nn
import trimesh

from DataSets.utils.training_patches_helpers import create_train_example
from geodesic_propagation.input_builder import GaussianInputBuilder
from models.GaussianPatchTransformer import create_gaussian_patch_transformer

ATTRS = ["xyz", "src_euclid"]
I_SE, I_GEO = 3, 4                      # neighbour entry: xyz(3) src_euclid geo


def _cfg():
    return {
        "output_dir": "/tmp/_addfac_builder_none",
        "attributes": list(ATTRS),
        "input_type": "mesh",
        "dtype": "float64",
        "use_mahalanobis": False,
        "use_r1_min_val": False,
        "disable_outlier_filtering": True,
        "normalize_per_patch": False,
        "mask_constant": -10.0,
        "nn_mean": 1,
        "ring_size_mapping": {"euclidean": {2: 64}},
    }


@pytest.fixture(scope="module")
def setup():
    m = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    V = np.asarray(m.vertices, np.float64)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = np.asarray(m.faces, np.int64)
    src = 7
    u = np.arccos(np.clip(V @ V[src], -1.0, 1.0))
    e = np.linalg.norm(V - V[src], axis=1)
    b = GaussianInputBuilder(positions=V, dataset_config=_cfg(), ring=2, faces=F, device="cpu")
    b.set_src_euclid_distances(V[src])
    return V, F, src, u, e, b


def _pick_points(u, n=6):
    order = np.argsort(u)
    return [int(order[k]) for k in np.linspace(len(u) * 0.15, len(u) * 0.9, n).astype(int)]


def _build(b, p, u, visited):
    return b.build_input(point_idx=p, all_neighbor_indices=b.ring_neighbors[p],
                         neighbor_distances=u, ring1_neighbor_indices=b.ring1_neighbors[p],
                         visited_mask=visited)


def test_chord_of_the_unit_sphere(setup):
    V, F, src, u, e, b = setup
    assert np.allclose(b.src_euclid_distances, e, atol=0, rtol=0)
    assert np.allclose(e, 2.0 * np.sin(u / 2.0), atol=1e-12)
    assert (u - e >= -1e-15).all()                       # u1 >= 0 on a sphere


def test_builder_requires_one_source(setup):
    V, F, src, u, e, _ = setup
    b2 = GaussianInputBuilder(positions=V, dataset_config=_cfg(), ring=2, faces=F, device="cpu")
    p = _pick_points(u)[2]
    with pytest.raises(ValueError):
        _build(b2, p, u, u < u[p])                       # distances not set
    with pytest.raises(ValueError):
        b2.set_src_euclid_distances(V[[3, 9]])           # two sources
    b2.set_src_euclid_distances(V[3])
    b2.set_src_euclid_distances(None)
    assert b2.src_euclid_distances is None


def test_column_decodes_and_exact_u1_returns_u(setup):
    V, F, src, u, e, b = setup
    u1 = u - e
    for p in _pick_points(u):
        nb, pf, vm, info = _build(b, p, u, u < u[p])
        assert nb.dtype == torch.float64
        scale = float(info["max_dist"]) * float(info["current_normalization"]) / b.nn_mean
        nbrs = np.asarray(b.ring_neighbors[p])
        vis = nbrs[u[nbrs] < u[p]]
        assert float(pf[I_SE]) == 0.0
        # every real slot holds e(neighbour) - e(target) in the patch scale
        got = np.sort((nb[:len(nbrs), I_SE] * scale).numpy())
        assert got == pytest.approx(np.sort(e[nbrs] - e[p]), abs=1e-12)
        # the model's formula, by hand, with the exact smooth part
        w = (nb[vm, I_GEO] - nb[vm, I_SE]).numpy()
        w_min = w.min()
        assert np.sort((w - w_min) * scale) == pytest.approx(
            np.sort(u1[vis] - u1[vis].min()), abs=1e-12)       # the encoder sees u1 - min u1
        raw = (u1[p] - u1[vis].min()) / scale                  # what the head should output
        pred = torch.tensor(raw + w_min + float(pf[I_SE]), dtype=torch.float64)
        assert float(b.denormalize_result(pred, info)) == pytest.approx(u[p], abs=1e-12)


def test_inference_patch_equals_training_patch(setup):
    V, F, src, u, e, b = setup
    for p in _pick_points(u):
        visited = u <= u[p]
        visited[p] = False
        np.random.seed(123)
        nb_i, pf_i, vm_i, _ = _build(b, p, u, visited)
        np.random.seed(123)
        raw = create_train_example(
            p, u, {p: b.ring_neighbors[p]}, {p: b.ring1_neighbors[p]},
            gaussian_data=b._gaussian_data, patch_config=b._patch_config,
            skip_fold_check=None, src_euclid_distances=e)
        nb_t, pf_t, target, vm_t = b.dataset.get_item_from_raw(raw)
        assert torch.equal(vm_i, vm_t)
        assert torch.allclose(nb_i[vm_i], nb_t[vm_t], atol=1e-12, rtol=0)
        assert torch.allclose(pf_i, pf_t, atol=1e-12, rtol=0)


def test_generation_requires_the_distances(setup):
    V, F, src, u, e, b = setup
    p = _pick_points(u)[1]
    with pytest.raises(ValueError):
        create_train_example(p, u, {p: b.ring_neighbors[p]}, {p: b.ring1_neighbors[p]},
                             gaussian_data=b._gaussian_data, patch_config=b._patch_config,
                             skip_fold_check=None)


class _Oracle(nn.Module):
    """Stands in for the prediction head: returns a value set from outside."""
    value = None

    def forward(self, x):
        return self.value.expand(x.shape[0], 1).to(x.dtype)


def test_real_model_with_oracle_head_returns_u(setup):
    V, F, src, u, e, b = setup
    u1 = u - e
    model = create_gaussian_patch_transformer(
        attributes=list(ATTRS), point_attributes=[], max_neighbors=64, embed_dim=32,
        encoder_depth=1, num_heads=4, mlp_ratio=2.0, dropout=0.0, attn_dropout=0.0,
        drop_path_rate=0.0, encoder_type="linear", pool="max", pos_encoding_type="index",
        formulation="additive_factorization").double().eval()
    head = _Oracle()
    model.prediction_head = head
    for p in _pick_points(u):
        nb, pf, vm, info = _build(b, p, u, u < u[p])
        scale = float(info["max_dist"]) * float(info["current_normalization"]) / b.nn_mean
        nbrs = np.asarray(b.ring_neighbors[p])
        vis = nbrs[u[nbrs] < u[p]]
        head.value = torch.tensor([[(u1[p] - u1[vis].min()) / scale]], dtype=torch.float64)
        with torch.no_grad():
            pred = model(nb.unsqueeze(0), pf.unsqueeze(0), vm.unsqueeze(0))[0, 0]
        assert float(b.denormalize_result(pred, info)) == pytest.approx(u[p], abs=1e-12)
