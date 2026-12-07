"""Train / inference parity of the opt-in columns fmm / h_local / h_rel
(2026-12-01, plan_haber_h_embedding_correction; correction u = u_FMM + h * u_C).

On a unit icosphere with the analytic distance as "ground truth":
* the inference patch of a vertex equals the training patch of the same vertex;
* the point's own values decode to u_FMM(target) and to the local mesh size;
* the EXACT correction u_C = (u - u_FMM) / h, pushed through the model's formula
  F + c * u_C and the propagator's denormalization, returns u to round-off.
"""
import numpy as np
import pytest
import torch
import trimesh

from DataSets.utils.fmm_utils import compute_fmm_rows
from DataSets.utils.training_patches_helpers import create_train_example
from geodesic_propagation.input_builder import GaussianInputBuilder

ATTRS = ["xyz", "fmm", "h_local", "h_rel"]
I_FMM, I_HL, I_HR, I_GEO = 3, 4, 5, 6       # neighbour entry: xyz(3) fmm h_local h_rel geo


def _cfg():
    return {
        "output_dir": "/tmp/_haber_builder_none",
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
    fmm = compute_fmm_rows(V, F, [src])[0]
    b = GaussianInputBuilder(positions=V, dataset_config=_cfg(), ring=2, faces=F, device="cpu")
    b.set_fmm_distances(fmm)
    return V, F, src, u, fmm, b


def _pick_points(u, n=6):
    order = np.argsort(u)
    return [int(order[k]) for k in np.linspace(len(u) * 0.15, len(u) * 0.9, n).astype(int)]


def test_fmm_is_a_first_order_overestimate(setup):
    V, F, src, u, fmm, b = setup
    assert fmm[src] == 0.0
    err = fmm - u
    assert 0 < np.abs(err).mean() < 0.05 and err.mean() > 0


def test_builder_requires_the_fmm_solution(setup):
    V, F, src, u, fmm, _ = setup
    b2 = GaussianInputBuilder(positions=V, dataset_config=_cfg(), ring=2, faces=F, device="cpu")
    p = _pick_points(u)[2]
    with pytest.raises(ValueError):
        b2.build_input(point_idx=p, all_neighbor_indices=b2.ring_neighbors[p],
                       neighbor_distances=u, ring1_neighbor_indices=b2.ring1_neighbors[p],
                       visited_mask=u < u[p])
    with pytest.raises(ValueError):
        b2.set_fmm_distances(np.zeros(3))


def test_point_values_decode_and_exact_correction_returns_u(setup):
    V, F, src, u, fmm, b = setup
    h = b.per_point_nn_distances
    for p in _pick_points(u):
        nb, pf, vm, info = b.build_input(
            point_idx=p, all_neighbor_indices=b.ring_neighbors[p], neighbor_distances=u,
            ring1_neighbor_indices=b.ring1_neighbors[p], visited_mask=u < u[p])
        assert nb.dtype == torch.float64 and pf.dtype == torch.float64
        scale = float(info["max_dist"]) * float(info["current_normalization"]) / b.nn_mean
        F_n, hl, c = float(pf[I_FMM]), float(pf[I_HL]), float(pf[I_HR])
        assert hl == pytest.approx(h[p], rel=0, abs=0)                 # absolute, untouched
        assert F_n * scale + info["min_input"] == pytest.approx(fmm[p], abs=1e-12)
        assert c * scale == pytest.approx(h[p], abs=1e-13)
        # exact correction through the model formula and the propagator's denormalization
        u_c = (u[p] - fmm[p]) / h[p]
        pred = torch.tensor(F_n + c * u_c, dtype=torch.float64)
        assert float(b.denormalize_result(pred, info)) == pytest.approx(u[p], abs=1e-12)
        # visited neighbours: (u - u_FMM) survives both normalization stages
        got = np.sort(((nb[vm, I_GEO] - nb[vm, I_FMM]) * scale).numpy())
        nbrs = np.asarray(b.ring_neighbors[p])
        vis = nbrs[u[nbrs] < u[p]]
        assert got == pytest.approx(np.sort(u[vis] - fmm[vis]), abs=1e-12)
        # neighbours' h_local are absolute mesh sizes of mesh vertices
        assert np.isin(np.round(nb[:len(nbrs), I_HL].numpy(), 12), np.round(h, 12)).all()


def test_inference_patch_equals_training_patch(setup):
    V, F, src, u, fmm, b = setup
    for p in _pick_points(u):
        # training keeps neighbours with u <= u(p): the icosphere has exact ties
        # (symmetric vertices), so the visited set uses the same rule here.
        visited = u <= u[p]
        visited[p] = False
        # Padding rows are random duplicates of real neighbours and enter the patch
        # centre used for the Stage-2 scale (normalize_from_center), so both paths
        # must draw the same padding to be comparable.
        np.random.seed(123)
        nb_i, pf_i, vm_i, _ = b.build_input(
            point_idx=p, all_neighbor_indices=b.ring_neighbors[p], neighbor_distances=u,
            ring1_neighbor_indices=b.ring1_neighbors[p], visited_mask=visited)
        np.random.seed(123)
        raw = create_train_example(
            p, u, {p: b.ring_neighbors[p]}, {p: b.ring1_neighbors[p]},
            gaussian_data=b._gaussian_data, patch_config=b._patch_config,
            skip_fold_check=None, fmm_distances=fmm)
        nb_t, pf_t, target, vm_t = b.dataset.get_item_from_raw(raw)
        assert torch.equal(vm_i, vm_t)
        assert torch.allclose(nb_i[vm_i], nb_t[vm_t], atol=1e-12, rtol=0)
        assert torch.allclose(pf_i, pf_t, atol=1e-12, rtol=0)
        # and the training label is exactly F + c * u_C
        h = b.per_point_nn_distances[p]
        assert float(target) == pytest.approx(
            float(pf_t[I_FMM]) + float(pf_t[I_HR]) * (u[p] - fmm[p]) / h, abs=1e-12)
