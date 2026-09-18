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
