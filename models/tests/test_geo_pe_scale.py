"""geo_pe_scale (2026-07-25, sphere_iso track): multiplier on the normalized
geodesic_center scalar INSIDE the GeodesicScalarEncoding sinusoid.

Contract (plans/plan_sphere_iso_track_2026-07-25.md Q17-Q27):
  * absent key / 1.0 + not-learnable  -> byte-identical to the old module
    (same state_dict keys, same forward output);
  * the scale affects ONLY the geodesic PE — sort order, features, labels and
    the CLS/prefix-PE rule are untouched;
  * 'learnable' -> softplus-positive nn.Parameter initialized at the resolved
    preset value;
  * checkpoint round-trip preserves the learned value.
"""
import torch
import pytest

from models.GaussianPatchTransformer import create_gaussian_patch_transformer as mk
from models.utils import GeodesicScalarEncoding

COMMON = dict(attributes=["xyz", "geodesic_center"], point_attributes=[], embed_dim=32,
              encoder_depth=2, num_heads=4, mlp_ratio=2.0, pool="max",
              pos_encoding_type="geodesic_center", sort_by="geodesic",
              encoder_type="linear")


def _batch(B=4, N=16, seed=0):
    torch.manual_seed(seed)
    nb = torch.randn(B, N, 5)                    # xyz(0:3), geodesic_center(3), source_geo(4)
    nb[:, :, 3] = torch.rand(B, N) * 3
    vm = torch.ones(B, N, dtype=torch.bool); vm[:, -3:] = False
    nb[:, :, 4] = torch.where(vm, torch.rand(B, N) * 5, torch.full((B, N), -10.0))
    return nb, torch.zeros(B, 0), vm


# ── back-compat ─────────────────────────────────────────────────────────────

def test_default_scale_1_state_dict_unchanged():
    enc_old_keys = set(GeodesicScalarEncoding(embed_dim=32).state_dict().keys())
    enc_new = GeodesicScalarEncoding(embed_dim=32, scale=1.0, learnable_scale=False)
    assert set(enc_new.state_dict().keys()) == enc_old_keys  # no new entries


def test_default_model_forward_byte_identical():
    torch.manual_seed(0)
    m1 = mk(**COMMON)                       # absent key
    torch.manual_seed(0)
    m2 = mk(**COMMON, geo_pe_scale=1.0, geo_pe_scale_learnable=False)
    nb, pf, vm = _batch()
    m1.eval(); m2.eval()
    with torch.no_grad():
        assert torch.equal(m1(nb, pf, vm), m2(nb, pf, vm))


def test_old_checkpoint_loads_into_default_model():
    m1 = mk(**COMMON)
    m2 = mk(**COMMON, geo_pe_scale=1.0)
    m2.load_state_dict(m1.state_dict(), strict=True)  # keys identical


# ── scale semantics ─────────────────────────────────────────────────────────

def test_scale_changes_pe_output():
    enc = GeodesicScalarEncoding(embed_dim=32, scale=108.0)
    g = torch.rand(2, 8, 1) * 0.02
    ref = GeodesicScalarEncoding(embed_dim=32)
    ref.load_state_dict(enc.state_dict())
    assert not torch.allclose(enc(g), ref(g))
    assert torch.allclose(enc(g), ref(g * 108.0))     # scale == input multiply


def test_scale_does_not_change_sort_or_features():
    """Same weights, different scale: predictions differ ONLY through the PE —
    zeroing the geodesic column path (mask identical) keeps sort identical, so
    a scale change must not affect models with a non-geodesic PE."""
    torch.manual_seed(0)
    m1 = mk(**{**COMMON, "pos_encoding_type": "none"}, geo_pe_scale=50.0)
    torch.manual_seed(0)
    m2 = mk(**{**COMMON, "pos_encoding_type": "none"})
    nb, pf, vm = _batch()
    m1.eval(); m2.eval()
    with torch.no_grad():
        assert torch.equal(m1(nb, pf, vm), m2(nb, pf, vm))


def test_invalid_scale_raises():
    with pytest.raises(ValueError):
        mk(**COMMON, geo_pe_scale=0.0)
    with pytest.raises(ValueError):
        mk(**COMMON, geo_pe_scale=-3.0)


# ── learnable variant ───────────────────────────────────────────────────────

def test_learnable_init_matches_preset_and_positive():
    enc = GeodesicScalarEncoding(embed_dim=32, scale=108.0, learnable_scale=True)
    assert isinstance(enc._scale_raw, torch.nn.Parameter)
    assert float(enc.scale_value) == pytest.approx(108.0, rel=1e-5)
    with torch.no_grad():
        enc._scale_raw.fill_(-50.0)           # extreme raw value
    assert float(enc.scale_value) > 0.0       # softplus keeps it positive


def test_learnable_gradient_flows():
    m = mk(**COMMON, geo_pe_scale=10.0, geo_pe_scale_learnable=True)
    nb, pf, vm = _batch()
    m.train()
    m(nb, pf, vm).sum().backward()
    g = m.geo_center_pos_embed._scale_raw.grad
    assert g is not None and torch.isfinite(g)


def test_learnable_checkpoint_roundtrip():
    m = mk(**COMMON, geo_pe_scale=10.0, geo_pe_scale_learnable=True)
    with torch.no_grad():
        m.geo_center_pos_embed._scale_raw.fill_(3.21)
    m2 = mk(**COMMON, geo_pe_scale=10.0, geo_pe_scale_learnable=True)
    m2.load_state_dict(m.state_dict(), strict=True)
    assert float(m2.geo_center_pos_embed.scale_value) == pytest.approx(
        float(m.geo_center_pos_embed.scale_value))


# ── factory / config path (inference mirror) ────────────────────────────────

def test_factory_config_dict_path():
    cfg = dict(COMMON)
    cfg.update(geo_pe_scale=71.0, geo_pe_scale_learnable=False)
    m = mk(config=cfg)
    assert m.geo_pe_scale == 71.0
    assert float(m.geo_center_pos_embed.scale_value) == pytest.approx(71.0)


def test_factory_old_config_without_keys():
    m = mk(config=dict(COMMON))               # old checkpoint YAML: keys absent
    assert m.geo_pe_scale == 1.0 and not m.geo_pe_scale_learnable


# ── inference-path resolution (ModelHandler) ────────────────────────────────
# Regression for the 2026-07-29 crash: a training YAML carrying the PRESET
# STRING `geo_pe_scale: learnable` reached the model constructor verbatim and
# blew up with "could not convert string to float: 'learnable'". Inference must
# resolve the preset exactly like training does.

def _write_iso_like_configs(tmp_path, preset):
    """Minimal (dataset config, train config) pair mimicking the iso track."""
    import yaml
    ds = tmp_path / "dataset.yaml"
    ds.write_text(yaml.safe_dump({
        "attributes": ["xyz", "geodesic_center"],
        "use_mahalanobis": False,
        "patch_max_neighbors": {"euclidean": {4: 73}},   # SAVED cap
        "ring_size_mapping": {"euclidean": {4: 73}},
        "model_ring_size_mapping": {"euclidean": {4: 57}},  # MODEL cap
    }))
    tc = tmp_path / "train.yaml"
    tc.write_text(yaml.safe_dump({
        "dataset": {"dataset_config": str(ds), "ring": 4},
        "model": {**{k: v for k, v in COMMON.items()},
                  "geo_pe_scale": preset, "max_neighbors": 8},
    }))
    return tc


def _save_ckpt(tmp_path, model):
    p = tmp_path / "best_model.pth"
    torch.save({"model_state_dict": model.state_dict()}, p)
    return p


@pytest.mark.parametrize("preset,expect_scale,expect_learnable", [
    ("learnable", 73.0, True),
    ("max_neighbors", 73.0, False),
    (5.0, 5.0, False),
])
def test_model_handler_resolves_preset(tmp_path, preset, expect_scale, expect_learnable):
    from geodesic_propagation.utils.model_handler import ModelHandler

    model = mk(config={**COMMON, "max_neighbors": 8,
                       "geo_pe_scale": expect_scale,
                       "geo_pe_scale_learnable": expect_learnable})
    ckpt = _save_ckpt(tmp_path, model)
    tc = _write_iso_like_configs(tmp_path, preset)

    mh = ModelHandler(model_path=ckpt, train_config_path=tc, device="cpu")
    pe = mh.model.geo_center_pos_embed
    assert pe.learnable_scale is expect_learnable
    assert float(pe.scale_value) == pytest.approx(expect_scale, rel=1e-5)


def test_model_handler_restores_trained_learnable_value(tmp_path):
    """The preset only seeds the INIT; the checkpoint's trained value must win."""
    from geodesic_propagation.utils.model_handler import ModelHandler

    model = mk(config={**COMMON, "max_neighbors": 8,
                       "geo_pe_scale": 73.0, "geo_pe_scale_learnable": True})
    with torch.no_grad():   # simulate training drifting the scale away from init
        model.geo_center_pos_embed._scale_raw.fill_(
            torch.log(torch.expm1(torch.tensor(12.5))))
    ckpt = _save_ckpt(tmp_path, model)
    tc = _write_iso_like_configs(tmp_path, "learnable")

    mh = ModelHandler(model_path=ckpt, train_config_path=tc, device="cpu")
    assert float(mh.model.geo_center_pos_embed.scale_value) == pytest.approx(12.5, rel=1e-4)


def test_model_handler_absent_key_stays_1(tmp_path):
    """No geo_pe_scale in the YAML => constant 1.0 (old checkpoints unaffected)."""
    import yaml
    from geodesic_propagation.utils.model_handler import ModelHandler

    model = mk(config={**COMMON, "max_neighbors": 8})
    ckpt = _save_ckpt(tmp_path, model)
    tc = tmp_path / "train_nokey.yaml"
    tc.write_text(yaml.safe_dump({"dataset": {"ring": 4},
                                  "model": {**COMMON, "max_neighbors": 8}}))

    mh = ModelHandler(model_path=ckpt, train_config_path=tc, device="cpu")
    pe = mh.model.geo_center_pos_embed
    assert pe.learnable_scale is False and float(pe.scale_value) == 1.0


def test_resolve_helper_matches_training(tmp_path):
    """The shared helper is what BOTH training and inference call."""
    from models.utils import resolve_geo_pe_scale
    ds = {"patch_max_neighbors": {"euclidean": {4: 73}},
          "ring_size_mapping": {"euclidean": {4: 99}}}
    assert resolve_geo_pe_scale(None, ds, 4) == (1.0, False)
    assert resolve_geo_pe_scale("max_neighbors", ds, 4) == (73.0, False)   # SAVED cap
    assert resolve_geo_pe_scale("learnable", ds, 4) == (73.0, True)
    assert resolve_geo_pe_scale(2.5, ds, 4) == (2.5, False)
    with pytest.raises(ValueError):
        resolve_geo_pe_scale(0.0, ds, 4)
