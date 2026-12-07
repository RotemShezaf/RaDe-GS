"""Inference-side dtype handling (2026-07-31, plan_sphere_iso_f64_k4).

ModelHandler must (1) run float64-trained checkpoints in float64 — the saved
weights are authoritative and are doubled BEFORE load_state_dict so nothing is
silently downcast; (2) boundary-cast float64 inputs through a float32 model and
return predictions in the input (data) dtype.
"""
import numpy as np
import pytest
import torch

from geodesic_propagation.utils.model_handler import ModelHandler
from models.GaussianPatchTransformer import create_gaussian_patch_transformer

ATTRS = ["xyz", "geodesic_center"]
NNB = 6
ENTRY = 5
PFEAT = 4

MODEL_CFG = dict(attributes=ATTRS, point_attributes=[], max_neighbors=NNB,
                 embed_dim=16, encoder_depth=1, num_heads=2, mlp_ratio=1.0,
                 dropout=0.0, attn_dropout=0.0, drop_path_rate=0.0,
                 encoder_type="linear", pool="max", pos_encoding_type="index")


def _inputs(dtype, b=3):
    g = torch.Generator().manual_seed(1)
    nb = torch.rand((b, NNB, ENTRY), generator=g).to(dtype)
    pf = torch.zeros((b, PFEAT), dtype=dtype)
    vm = torch.ones((b, NNB), dtype=torch.bool)
    return nb, pf, vm


def _save_ckpt(tmp_path, double):
    model = create_gaussian_patch_transformer(**MODEL_CFG)
    if double:
        model = model.double()
    p = tmp_path / ("m64.pth" if double else "m32.pth")
    torch.save({"model_state_dict": model.state_dict(), "config": dict(MODEL_CFG)}, p)
    return p, model


def test_float64_checkpoint_loads_as_float64(tmp_path):
    p, ref = _save_ckpt(tmp_path, double=True)
    mh = ModelHandler(device="cpu")
    mh.load_model(p)
    assert next(mh.model.parameters()).dtype == torch.float64
    # weights survive bit-exact (no downcast round-trip)
    for k, v in ref.state_dict().items():
        assert torch.equal(mh.model.state_dict()[k], v)
    nb, pf, vm = _inputs(torch.float64)
    out = mh.predict(nb, pf, vm)
    assert out.dtype == torch.float64
    assert torch.isfinite(out).all()


def test_float32_checkpoint_stays_float32(tmp_path):
    p, _ = _save_ckpt(tmp_path, double=False)
    mh = ModelHandler(device="cpu")
    mh.load_model(p)
    assert next(mh.model.parameters()).dtype == torch.float32


def test_boundary_cast_f64_inputs_through_f32_model(tmp_path):
    p, _ = _save_ckpt(tmp_path, double=False)
    mh = ModelHandler(device="cpu")
    mh.load_model(p)
    nb, pf, vm = _inputs(torch.float64)
    out = mh.predict(nb, pf, vm)
    # prediction returns in the DATA dtype for downstream float64 denormalization
    assert out.dtype == torch.float64
    assert torch.isfinite(out).all()


def test_default_f32_path_unchanged(tmp_path):
    p, _ = _save_ckpt(tmp_path, double=False)
    mh = ModelHandler(device="cpu")
    mh.load_model(p)
    nb, pf, vm = _inputs(torch.float32)
    out = mh.predict(nb, pf, vm)
    assert out.dtype == torch.float32


# --- arith_dtype override (2026-12-01, plan_haber_h_embedding_correction E-1) ---

def test_arith_override_runs_f32_weights_in_f64(tmp_path):
    p, ref = _save_ckpt(tmp_path, double=False)
    mh = ModelHandler(device="cpu", arith_dtype="float64")
    mh.load_model(p)
    assert next(mh.model.parameters()).dtype == torch.float64
    # the trained float32 values are kept EXACTLY (upcast after loading)
    for k, v in ref.state_dict().items():
        if v.is_floating_point():
            assert torch.equal(mh.model.state_dict()[k], v.double())
    nb, pf, vm = _inputs(torch.float64)
    out64 = mh.predict(nb, pf, vm)
    assert out64.dtype == torch.float64
    # agrees with the float32 run of the same weights to float32 rounding
    mh32 = ModelHandler(device="cpu")
    mh32.load_model(p)
    out32 = mh32.predict(nb, pf, vm)
    assert torch.allclose(out64, out32, atol=1e-4, rtol=1e-4)
    assert not torch.equal(out64, out32)  # really a different arithmetic


def test_arith_override_default_is_unchanged(tmp_path):
    p, _ = _save_ckpt(tmp_path, double=False)
    a = ModelHandler(device="cpu"); a.load_model(p)
    b = ModelHandler(device="cpu", arith_dtype=None); b.load_model(p)
    nb, pf, vm = _inputs(torch.float32)
    assert torch.equal(a.predict(nb, pf, vm), b.predict(nb, pf, vm))


def test_arith_override_rejects_bad_values(tmp_path):
    with pytest.raises(ValueError):
        ModelHandler(device="cpu", arith_dtype="float16")
    p, _ = _save_ckpt(tmp_path, double=True)
    mh = ModelHandler(device="cpu", arith_dtype="float32")
    with pytest.raises(ValueError):
        mh.load_model(p)
