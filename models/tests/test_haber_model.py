"""h-embedding + FMM-correction formulation in the transformer
(2026-12-01, plan_haber_h_embedding_correction). Strictly opt-in:

* a model given the aux columns but with h_embedding='none' / formulation='full'
  is the SAME function as the baseline model on the baseline columns;
* a zero-initialised h-embedding does not change the prediction;
* the correction formulation returns u_FMM + h_rel * u_C and has no Softplus.
"""
import pytest
import torch

from models.GaussianPatchTransformer import create_gaussian_patch_transformer

BASE = ["xyz", "geodesic_center"]
FULL = ["xyz", "geodesic_center", "fmm", "h_local", "h_rel"]
NNB = 7
COMMON = dict(point_attributes=[], max_neighbors=NNB, embed_dim=32, encoder_depth=2,
              num_heads=4, mlp_ratio=2.0, dropout=0.0, attn_dropout=0.0,
              drop_path_rate=0.0, encoder_type="linear", pool="max",
              pos_encoding_type="geodesic_center", geo_center_mode="drop")


def _data(b=5, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    xyz = torch.rand((b, NNB, 3), generator=g) - 0.5
    gc = torch.rand((b, NNB, 1), generator=g)
    fmm = torch.rand((b, NNB, 1), generator=g)
    hl = torch.rand((b, NNB, 1), generator=g) * 0.5 + 0.01
    hr = torch.rand((b, NNB, 1), generator=g)
    u = torch.rand((b, NNB, 1), generator=g)
    vm = torch.ones((b, NNB), dtype=torch.bool)
    vm[:, -2:] = False
    u[~vm] = -10.0
    nb_full = torch.cat([xyz, gc, fmm, hl, hr, u], dim=2).to(dtype)
    nb_base = torch.cat([xyz, gc, u], dim=2).to(dtype)
    pf_full = torch.cat([torch.zeros(b, 4), torch.rand((b, 1), generator=g),
                         torch.rand((b, 1), generator=g) * 0.5 + 0.01,
                         torch.rand((b, 1), generator=g) + 0.1], dim=1).to(dtype)
    pf_base = pf_full[:, :4].clone()
    return nb_full, pf_full, nb_base, pf_base, vm


def _model(attrs, **kw):
    torch.manual_seed(1)
    m = create_gaussian_patch_transformer(attributes=attrs, **COMMON, **kw)
    return m.eval()


def test_aux_columns_are_ignored_by_default():
    base = _model(BASE)
    full = _model(FULL)                       # h_embedding none, formulation full
    assert {k: v.shape for k, v in base.state_dict().items()} == \
           {k: v.shape for k, v in full.state_dict().items()}
    full.load_state_dict(base.state_dict())
    nb_full, pf_full, nb_base, pf_base, vm = _data()
    with torch.no_grad():
        a = base(nb_base, pf_base, vm)
        b = full(nb_full, pf_full, vm)
    assert torch.equal(a, b)
    # and the stored aux values really do not matter
    nb2 = nb_full.clone(); nb2[:, :, 4:7] = 123.0
    pf2 = pf_full.clone(); pf2[:, 4:] = -7.0
    with torch.no_grad():
        assert torch.equal(full(nb2, pf2, vm), b)


@pytest.mark.parametrize("mode", ["sinusoidal_log", "linear"])
def test_zero_init_h_embedding_is_identity_then_trains(mode):
    base = _model(FULL)
    emb = _model(FULL, h_embedding=mode)
    missing = emb.load_state_dict(base.state_dict(), strict=False)
    assert all(k.startswith("h_embed.") for k in missing.missing_keys)
    assert not missing.unexpected_keys
    nb_full, pf_full, _, _, vm = _data()
    with torch.no_grad():
        assert torch.equal(emb(nb_full, pf_full, vm), base(nb_full, pf_full, vm))
    # once the last layer is non-zero the prediction depends on h_local of the POINT
    torch.nn.init.normal_(emb.h_embed.mlp[-1].weight, std=0.5)
    pf2 = pf_full.clone(); pf2[:, 5] *= 3.0
    with torch.no_grad():
        p1, p2 = emb(nb_full, pf_full, vm), emb(nb_full, pf2, vm)
    assert not torch.allclose(p1, p2)
    # ... and not on the neighbours' h_local / h_rel columns
    nb2 = nb_full.clone(); nb2[:, :, 5:7] = 9.0
    with torch.no_grad():
        assert torch.equal(emb(nb2, pf_full, vm), p1)
    # inference control: frozen h
    emb.h_override = 0.05
    with torch.no_grad():
        assert torch.equal(emb(nb_full, pf_full, vm), emb(nb_full, pf2, vm))


def test_h_embedding_features_are_smooth_outside_the_trained_range():
    from models.utils import MeshSizeEmbedding
    e = MeshSizeEmbedding(16, "sinusoidal_log")
    h = torch.logspace(-2.6, 0, 200)          # 0.0025 .. 1 (h_min/16 .. h_max)
    f = e.features(h)
    assert torch.isfinite(f).all() and f.shape == (200, 17)
    # no feature completes a full period over the evaluated range
    span = float(torch.log(h[-1]) - torch.log(h[0]))
    assert float(e.omega.max()) * span < 2 * 3.141592653589793


def test_correction_formulation_output():
    m = _model(FULL, formulation="fmm_correction")
    assert not any(isinstance(l, torch.nn.Softplus) for l in m.prediction_head)
    nb_full, pf_full, _, _, vm = _data()
    with torch.no_grad():
        out = m(nb_full, pf_full, vm, return_embeddings=True)
    assert out["u_c"].shape == (5, 1)
    expected = pf_full[:, 4:5] + pf_full[:, 6:7] * out["u_c"]
    assert torch.equal(out["prediction"], expected)
    assert (out["u_c"] < 0).any() or (out["u_c"] > 0).any()
    # the neighbour FMM column IS an input now
    nb2 = nb_full.clone(); nb2[:, :, 4] += 0.3
    with torch.no_grad():
        assert not torch.allclose(m(nb2, pf_full, vm, return_embeddings=True)["u_c"], out["u_c"])
    # masked neighbours do not leak through the derived u - u_FMM column
    nb3 = nb_full.clone(); nb3[:, -2:, 4] = 55.0
    with torch.no_grad():
        assert torch.allclose(m(nb3, pf_full, vm, return_embeddings=True)["u_c"], out["u_c"], atol=1e-6)


def test_options_require_their_columns():
    with pytest.raises(ValueError):
        _model(BASE, h_embedding="sinusoidal_log")
    with pytest.raises(ValueError):
        _model(BASE, formulation="fmm_correction")
    with pytest.raises(ValueError):
        _model(FULL, h_embedding="cosine")


def test_float64_model_runs():
    m = _model(FULL, formulation="fmm_correction", h_embedding="sinusoidal_log").double()
    nb_full, pf_full, _, _, vm = _data(dtype=torch.float64)
    with torch.no_grad():
        out = m(nb_full, pf_full, vm)
    assert out.dtype == torch.float64 and torch.isfinite(out).all()
