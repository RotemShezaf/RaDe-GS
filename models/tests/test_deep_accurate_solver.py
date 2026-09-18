"""DeepAccurateSolver unit tests (arXiv:2602.22275v1 §4.1 / Fig. 3 / Table 4).

plan_deep_accurate_solver_2026-09-18.md (D33–D38). Seed-repeatable: every test
seeds torch/numpy from ``SOLVER_TEST_SEED`` (default 0); the plan's repeat
matrix runs this file with SOLVER_TEST_SEED=0,1,2.
"""
import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from models.deep_accurate_solver import (
    DEFAULT_PRESET,
    SOLVER_PRESETS,
    DeepAccurateSolver,
    PointResidualBlock,
    infer_solver_structure_from_state_dict,
    is_deep_solver_state_dict,
    resolve_solver_hparams,
    solver_input_dim,
)
from models.GaussianPatchTransformer import (
    GaussianPatchTransformer,
    create_gaussian_patch_transformer,
)
from models.trainer import Trainer

SEED = int(os.environ.get("SOLVER_TEST_SEED", "0"))
ATTRS = ["xyz", "geodesic_center"]   # mesh/sphere patches: xyz(3) + geodesic_center(1) + u(1)
ENTRY = 5
PFEAT = 4
NNB = 12
MASK = -10.0
PAPER_PARAMS_4DIM = 1_676_161        # Fig. 3 layout with a 4-dim input (see expected_param_count)


@pytest.fixture(autouse=True)
def _seed_everything():
    torch.manual_seed(SEED)
    np.random.seed(SEED)


def _batch(B=4, N=NNB, dtype=torch.float32, n_invalid=3):
    nb = torch.randn(B, N, ENTRY, dtype=dtype)
    vm = torch.ones(B, N, dtype=torch.bool)
    if n_invalid:
        vm[:, N - n_invalid:] = False
    u = torch.rand(B, N, dtype=dtype)
    nb[..., -1] = torch.where(vm, u, torch.full_like(u, MASK))
    pf = torch.zeros(B, PFEAT, dtype=dtype)
    return nb, pf, vm


def _tiny(**kw):
    cfg = dict(attributes=ATTRS, max_neighbors=NNB, stage_widths=(8, 16),
               blocks_per_stage=1, latent_dim=16, head_dims=(16, 8))
    cfg.update(kw)
    return DeepAccurateSolver(**cfg)


def _lin(i, o):
    return i * o + o


def expected_param_count(input_dim, widths, blocks, latent, head):
    """Analytic Fig.-3 parameter count (independent of the module code)."""
    n, d = 0, input_dim
    for w in widths:
        n += _lin(d, w) + blocks * 2 * _lin(w, w)     # proj + `blocks` Pres blocks (2 Linear each)
        d = w
    n += _lin(d, latent)                              # final Linear(-> latent), no activation
    d = latent
    for h in head:
        n += _lin(d, h)
        d = h
    return n + _lin(d, 1)


# ═════════════════════════════════════════════════════════════════════════
# Paper layout (Fig. 3 / Table 4 Model 1)
# ═════════════════════════════════════════════════════════════════════════

def test_default_matches_paper_fig3_layout():
    m = DeepAccurateSolver(attributes=ATTRS)
    assert m.input_dim == 4 and m.entry_size == 5          # (x, y, z, u); geodesic_center dropped
    st = m.encoder.stages
    assert len(st) == 2
    assert tuple(st[0].proj.weight.shape) == (128, 4)
    assert tuple(st[1].proj.weight.shape) == (256, 128)
    assert len(st[0].blocks) == 2 and len(st[1].blocks) == 2
    assert all(isinstance(b, PointResidualBlock) and b.residual for s in st for b in s.blocks)
    assert tuple(m.encoder.out.weight.shape) == (512, 256)
    # activations: encoder LeakyReLU(0.2), head LeakyReLU(0.001)
    assert isinstance(st[0].act, nn.LeakyReLU) and st[0].act.negative_slope == pytest.approx(0.2)
    assert isinstance(st[0].blocks[0].act1, nn.LeakyReLU) and st[0].blocks[0].act1.negative_slope == pytest.approx(0.2)
    lin = [l for l in m.head if isinstance(l, nn.Linear)]
    acts = [l for l in m.head if isinstance(l, nn.LeakyReLU)]
    assert [tuple(l.weight.shape) for l in lin] == [(1024, 512), (512, 1024), (256, 512), (1, 256)]
    assert len(acts) == 3 and all(a.negative_slope == pytest.approx(0.001) for a in acts)
    assert not isinstance(m.head[-1], (nn.LeakyReLU, nn.ReLU, nn.Softplus))  # raw linear output
    assert m.hparams["pool"] == "max" and m.hparams["residual"] is True
    assert m.hparams["preset"] == DEFAULT_PRESET == "model1"


def test_param_count_matches_paper_default():
    m = DeepAccurateSolver(attributes=ATTRS)
    expected = expected_param_count(4, (128, 256), 2, 512, (1024, 512, 256))
    assert expected == PAPER_PARAMS_4DIM
    assert m.num_parameters() == expected


def test_param_count_lpk_latent_1024():
    m = DeepAccurateSolver(attributes=ATTRS, preset="lpk")
    assert m.hparams["latent_dim"] == 1024
    assert m.num_parameters() == expected_param_count(4, (128, 256), 2, 1024, (1024, 512, 256))


def test_param_count_generic_widths():
    m = _tiny(stage_widths=(8, 16, 32), blocks_per_stage=3, latent_dim=24, head_dims=(10,))
    assert m.num_parameters() == expected_param_count(4, (8, 16, 32), 3, 24, (10,))


def test_input_dim_generic_attributes():
    assert solver_input_dim(["xyz"]) == 4
    assert solver_input_dim(["xyz", "geodesic_center"]) == 4
    assert solver_input_dim(["xyz", "geodesic_center"], drop_geodesic_center=False) == 5
    assert solver_input_dim(["xyz", "opacity", "scale"]) == 8
    m = DeepAccurateSolver(attributes=["xyz", "opacity", "scale", "rotation", "sh"],
                           stage_widths=(8,), blocks_per_stage=1, latent_dim=8, head_dims=(8,))
    assert m.input_dim == 15 and m.entry_size == 15 and m._geo_center_cols is None


# ═════════════════════════════════════════════════════════════════════════
# Forward semantics
# ═════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_forward_shape_and_dtype(dtype):
    m = _tiny()
    if dtype == torch.float64:
        m = m.double()
    nb, pf, vm = _batch(dtype=dtype)
    out = m(nb, pf, vm)
    assert out.shape == (4, 1) and out.dtype == dtype and torch.isfinite(out).all()


def test_permutation_invariance():
    m = _tiny().eval()
    nb, pf, vm = _batch(n_invalid=4)
    perm = torch.randperm(NNB)
    with torch.no_grad():
        a = m(nb, pf, vm)
        b = m(nb[:, perm], pf, vm[:, perm])
    assert torch.allclose(a, b, atol=1e-6, rtol=1e-6)


def test_invalid_neighbors_do_not_affect_output():
    m = _tiny().eval()
    nb, pf, vm = _batch(n_invalid=4)
    nb2 = nb.clone()
    nb2[~vm] = torch.randn_like(nb2[~vm]) * 100.0
    with torch.no_grad():
        assert torch.equal(m(nb, pf, vm), m(nb2, pf, vm))


def test_zero_valid_neighbors_is_finite_and_equals_head_of_zero():
    m = _tiny().eval()
    nb, pf, vm = _batch()
    vm_none = torch.zeros_like(vm)
    with torch.no_grad():
        out = m(nb, pf, vm_none)
        ref = m.head(torch.zeros(4, m.hparams["latent_dim"]))
    assert torch.isfinite(out).all()
    assert torch.allclose(out, ref)


def test_geodesic_center_column_is_ignored():
    m = _tiny().eval()
    nb, pf, vm = _batch()
    g0, g1 = m._geo_center_cols
    assert (g0, g1) == (3, 4)
    nb2 = nb.clone()
    nb2[..., g0:g1] = torch.randn_like(nb2[..., g0:g1]) * 50.0
    with torch.no_grad():
        assert torch.equal(m(nb, pf, vm), m(nb2, pf, vm))


def test_geodesic_center_kept_when_not_dropped():
    m = _tiny(drop_geodesic_center=False).eval()
    assert m.input_dim == 5 and m._geo_center_cols is None
    nb, pf, vm = _batch()
    nb2 = nb.clone()
    nb2[..., 3] += 1.0
    with torch.no_grad():
        assert not torch.equal(m(nb, pf, vm), m(nb2, pf, vm))


def test_point_features_are_ignored():
    m = _tiny().eval()
    nb, pf, vm = _batch()
    with torch.no_grad():
        a = m(nb, pf, vm)
        b = m(nb, torch.randn_like(pf) * 10, vm)
        c = m(nb, None, vm)
    assert torch.equal(a, b) and torch.equal(a, c)


def test_none_valid_mask_means_all_valid():
    m = _tiny().eval()
    nb, pf, _ = _batch(n_invalid=0)
    with torch.no_grad():
        assert torch.equal(m(nb, pf, None), m(nb, pf, torch.ones(4, NNB, dtype=torch.bool)))


def test_wrong_row_width_raises():
    m = _tiny()
    with pytest.raises(ValueError):
        m(torch.randn(2, NNB, ENTRY + 1), None, None)


def test_gradient_flows_to_every_parameter():
    m = _tiny()
    nb, pf, vm = _batch()
    loss = m(nb, pf, vm).pow(2).mean()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name


# ═════════════════════════════════════════════════════════════════════════
# Table 4 presets / flags
# ═════════════════════════════════════════════════════════════════════════

@pytest.mark.parametrize("preset,residual,act,slope,pool,latent", [
    ("model1", True,  "leaky_relu", 0.2,   "max", 512),
    ("model2", True,  "leaky_relu", 0.2,   "avg", 512),
    ("model3", True,  "leaky_relu", 0.001, "max", 512),
    ("model4", True,  "relu",       0.0,   "max", 512),
    ("model5", False, "relu",       0.0,   "max", 512),
    ("lpk",    False, "relu",       0.0,   "max", 1024),
])
def test_presets_match_table4(preset, residual, act, slope, pool, latent):
    hp = resolve_solver_hparams(preset)
    assert hp == dict(residual=residual, activation=act, negative_slope=slope, pool=pool, latent_dim=latent)
    m = DeepAccurateSolver(attributes=ATTRS, preset=preset, stage_widths=(8,), blocks_per_stage=1, head_dims=(8,))
    assert m.hparams["residual"] is residual and m.hparams["pool"] == pool
    assert m.hparams["latent_dim"] == latent
    blk = m.encoder.stages[0].blocks[0]
    assert blk.residual is residual
    expected_act = nn.ReLU if act == "relu" else nn.LeakyReLU
    assert isinstance(blk.act1, expected_act) and isinstance(m.encoder.stages[0].act, expected_act)


def test_explicit_flags_override_preset():
    hp = resolve_solver_hparams("model1", pool="avg", negative_slope=0.05, latent_dim=64)
    assert hp["pool"] == "avg" and hp["negative_slope"] == 0.05 and hp["latent_dim"] == 64
    assert hp["residual"] is True and hp["activation"] == "leaky_relu"
    m = DeepAccurateSolver(attributes=ATTRS, preset="lpk", residual=True, stage_widths=(8,),
                           blocks_per_stage=1, head_dims=(8,))
    assert m.encoder.stages[0].blocks[0].residual is True and m.hparams["latent_dim"] == 1024


def test_invalid_preset_pool_activation_raise():
    with pytest.raises(ValueError):
        resolve_solver_hparams("model9")
    with pytest.raises(ValueError):
        resolve_solver_hparams("model1", pool="sum")
    with pytest.raises(ValueError):
        resolve_solver_hparams("model1", activation="gelu")
    with pytest.raises(ValueError):
        resolve_solver_hparams("model1", nonsense=1)
    with pytest.raises(ValueError):
        DeepAccurateSolver(attributes=ATTRS, stage_widths=())


def test_residual_flag_changes_output_with_same_weights():
    a = _tiny(residual=True).eval()
    b = _tiny(residual=False).eval()
    b.load_state_dict(a.state_dict())          # identical parameter layout (Table 4 ✗ rows)
    nb, pf, vm = _batch()
    with torch.no_grad():
        assert not torch.allclose(a(nb, pf, vm), b(nb, pf, vm))


def test_avg_pool_differs_from_max_with_same_weights():
    a = _tiny(pool="max").eval()
    b = _tiny(pool="avg").eval()
    b.load_state_dict(a.state_dict())
    nb, pf, vm = _batch()
    with torch.no_grad():
        assert not torch.allclose(a(nb, pf, vm), b(nb, pf, vm))


def test_relu_equals_leaky_relu_with_zero_slope():
    a = _tiny(activation="relu").eval()
    b = _tiny(activation="leaky_relu", negative_slope=0.0).eval()
    b.load_state_dict(a.state_dict())
    nb, pf, vm = _batch()
    with torch.no_grad():
        assert torch.allclose(a(nb, pf, vm), b(nb, pf, vm), atol=1e-6)


def test_pres_block_is_identity_plus_activation_when_fc_weights_are_zero():
    blk = PointResidualBlock(8, "leaky_relu", 0.2, residual=True)
    for lin in (blk.fc1, blk.fc2):
        nn.init.zeros_(lin.weight)
        nn.init.zeros_(lin.bias)
    x = torch.randn(5, 8)
    assert torch.allclose(blk(x), torch.nn.functional.leaky_relu(x, 0.2))
    blk.residual = False
    assert torch.allclose(blk(x), torch.zeros_like(x))


# ═════════════════════════════════════════════════════════════════════════
# Diagnostics (§7 sparsity, Fig. 16 attention map)
# ═════════════════════════════════════════════════════════════════════════

def test_return_embeddings_diagnostics():
    m = _tiny().eval()
    nb, pf, vm = _batch(n_invalid=4)
    with torch.no_grad():
        out = m(nb, pf, vm, return_embeddings=True)
    assert set(out) >= {"prediction", "neighbor_tokens", "pooled", "latent_nonzero", "argmax_share", "attention_mask"}
    L = m.hparams["latent_dim"]
    assert out["neighbor_tokens"].shape == (4, NNB, L) and out["pooled"].shape == (4, L)
    share = out["argmax_share"]
    assert share.shape == (4, NNB)
    assert torch.allclose(share.sum(dim=1), torch.ones(4))          # every latent feature is won by one neighbour
    assert torch.all(share[~vm] == 0)                              # invalid neighbours never win
    assert torch.all((out["latent_nonzero"] >= 0) & (out["latent_nonzero"] <= L))
    with torch.no_grad():
        out_avg = _tiny(pool="avg")(nb, pf, vm, return_embeddings=True)
    assert out_avg["argmax_share"] is None


def test_return_embeddings_zero_valid_has_zero_share():
    m = _tiny().eval()
    nb, pf, vm = _batch()
    with torch.no_grad():
        out = m(nb, pf, torch.zeros_like(vm), return_embeddings=True)
    assert torch.all(out["argmax_share"] == 0) and torch.all(out["latent_nonzero"] == 0)


# ═════════════════════════════════════════════════════════════════════════
# Factory routing, loss/metrics parity, trainer, state-dict introspection
# ═════════════════════════════════════════════════════════════════════════

def test_factory_routes_architecture_key():
    m = create_gaussian_patch_transformer(config={
        "architecture": "deep_solver", "attributes": ATTRS, "max_neighbors": NNB,
        "solver_preset": "model2", "solver_stage_widths": [8], "solver_blocks_per_stage": 1,
        "solver_latent_dim": 8, "solver_head_dims": [8],
        "embed_dim": 999, "pos_encoding_type": "geodesic_center",   # transformer knobs: ignored
    })
    assert isinstance(m, DeepAccurateSolver)
    assert m.hparams["pool"] == "avg" and m.hparams["stage_widths"] == (8,) and m.hparams["latent_dim"] == 8
    assert m.max_neighbors == NNB and m.attributes == ATTRS


def test_factory_default_and_explicit_transformer_unchanged():
    base = dict(attributes=ATTRS, max_neighbors=NNB, embed_dim=16, encoder_depth=1, num_heads=2,
                encoder_type="linear", point_attributes=[])
    torch.manual_seed(0)
    t0 = create_gaussian_patch_transformer(config=dict(base))
    torch.manual_seed(0)
    t1 = create_gaussian_patch_transformer(config=dict(base, architecture="transformer", solver_preset="lpk"))
    assert isinstance(t0, GaussianPatchTransformer) and isinstance(t1, GaussianPatchTransformer)
    for (k0, v0), (k1, v1) in zip(t0.state_dict().items(), t1.state_dict().items()):
        assert k0 == k1 and torch.equal(v0, v1)


def test_factory_unknown_architecture_raises():
    with pytest.raises(ValueError):
        create_gaussian_patch_transformer(config={"architecture": "pointnet", "attributes": ATTRS})


def test_loss_and_metrics_parity_with_transformer():
    m = _tiny()
    t = GaussianPatchTransformer(attributes=ATTRS, point_attributes=[], max_neighbors=NNB,
                                 embed_dim=16, encoder_depth=1, num_heads=2, encoder_type="linear")
    pred = torch.rand(6, 1) + 0.1
    tgt = torch.rand(6) + 0.1
    for lt, kw in (("mse", {}), ("l1", {}), ("huber", {"huber_delta": 0.5}), ("log_mse", {}),
                   ("blended_mse", {"blended_mse_lambda": 0.3})):
        assert torch.equal(m.get_loss(pred, tgt, loss_type=lt, **kw), t.get_loss(pred, tgt, loss_type=lt, **kw))
    assert m.get_metrics(pred, tgt) == t.get_metrics(pred, tgt)


def _synthetic_dataset(n=512, N=NNB):
    """Target = mean u of the valid neighbours + 0.25·mean |xyz| — permutation invariant."""
    nb = torch.randn(n, N, ENTRY)
    vm = torch.rand(n, N) > 0.3
    vm[:, 0] = True
    u = torch.rand(n, N)
    nb[..., -1] = torch.where(vm, u, torch.full_like(u, MASK))
    mean_u = (u * vm).sum(1) / vm.sum(1)
    mean_r = (nb[..., :3].norm(dim=-1) * vm).sum(1) / vm.sum(1)
    tgt = mean_u + 0.25 * mean_r
    return nb, torch.zeros(n, PFEAT), tgt, vm


def test_trainer_mini_fit_reduces_loss():
    m = _tiny(stage_widths=(16, 32), latent_dim=32, head_dims=(32, 16))
    nb, pf, tgt, vm = _synthetic_dataset()
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    tr = Trainer(model=m, optimizer=opt, device=torch.device("cpu"), loss_type="mse")
    bs, losses = 64, []
    for epoch in range(6):
        perm = torch.randperm(nb.shape[0])
        for i in range(0, nb.shape[0], bs):
            idx = perm[i:i + bs]
            out = tr.train_batch(nb[idx], pf[idx], tgt[idx], vm[idx])
            losses.append(out["loss"])
    first, last = np.mean(losses[:4]), np.mean(losses[-4:])
    assert np.isfinite(last) and last < 0.5 * first, (first, last)
    val = tr.validate_batch(nb[:64], pf[:64], tgt[:64], vm[:64])
    assert np.isfinite(val["loss"])


def test_trainer_boundary_cast_f64_data_through_f32_solver():
    m = _tiny()
    tr = Trainer(model=m, device=torch.device("cpu"), loss_type="mse")
    nb, pf, vm = _batch(dtype=torch.float64)
    out = tr.train_batch(nb, pf, torch.rand(4, dtype=torch.float64), vm)
    assert np.isfinite(out["loss"]) and next(m.parameters()).dtype == torch.float32


def test_full_float64_solver_training_step():
    m = _tiny().double()
    tr = Trainer(model=m, device=torch.device("cpu"), loss_type="mse")
    nb, pf, vm = _batch(dtype=torch.float64)
    out = tr.train_batch(nb, pf, torch.rand(4, dtype=torch.float64), vm)
    assert np.isfinite(out["loss"]) and next(m.parameters()).dtype == torch.float64


def test_state_dict_introspection_roundtrip():
    m = _tiny(stage_widths=(8, 16, 12), blocks_per_stage=2, latent_dim=20, head_dims=(24, 8))
    sd = m.state_dict()
    assert is_deep_solver_state_dict(sd)
    st = infer_solver_structure_from_state_dict(sd)
    assert st == dict(input_dim=4, stage_widths=(8, 16, 12), blocks_per_stage=2, latent_dim=20, head_dims=(24, 8))
    rebuilt = DeepAccurateSolver(attributes=ATTRS, stage_widths=st["stage_widths"],
                                 blocks_per_stage=st["blocks_per_stage"], latent_dim=st["latent_dim"],
                                 head_dims=st["head_dims"])
    rebuilt.load_state_dict(sd, strict=True)
    t = GaussianPatchTransformer(attributes=ATTRS, point_attributes=[], max_neighbors=NNB,
                                 embed_dim=16, encoder_depth=1, num_heads=2, encoder_type="linear")
    assert not is_deep_solver_state_dict(t.state_dict())


def test_from_config_accepts_lists_and_ignores_transformer_keys():
    m = DeepAccurateSolver.from_config({
        "attributes": ATTRS, "max_neighbors": 7, "point_attributes": [],
        "solver_stage_widths": [8, 8], "solver_blocks_per_stage": 1, "solver_latent_dim": 8,
        "solver_head_dims": [8], "solver_preset": "model4",
        "embed_dim": 128, "encoder_depth": 4, "pool": "max_mean", "geo_pe_scale": "learnable",
    })
    assert m.hparams["stage_widths"] == (8, 8) and m.hparams["activation"] == "relu" and m.max_neighbors == 7


def test_print_model_info_runs(capsys):
    _tiny().print_model_info()
    out = capsys.readouterr().out
    assert "DeepAccurateSolver" in out and "Total parameters" in out
