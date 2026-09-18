"""compute_dtype / float64 training modes (2026-07-31).

plan_sphere_iso_f64_k4_2026-07-31. Two supported float64 modes:
  * FULL float64: model.double(), float64 batches — everything float64.
  * BOUNDARY-CAST: float32 model + float64 batches — Trainer casts inputs to
    the model dtype at the boundary and casts predictions back to the data
    dtype so the loss/metrics run at data precision.
Default float32/float32 must be a no-op path.
"""
import numpy as np
import pytest
import torch

from models.GaussianPatchTransformer import create_gaussian_patch_transformer
from models.trainer import Trainer

ATTRS = ["xyz", "geodesic_center"]
NNB = 6
ENTRY = 5      # xyz3 + geodesic_center + source_geo
PFEAT = 4


def _tiny_model(**over):
    cfg = dict(attributes=ATTRS, point_attributes=[], max_neighbors=NNB,
               embed_dim=16, encoder_depth=1, num_heads=2, mlp_ratio=1.0,
               dropout=0.0, attn_dropout=0.0, drop_path_rate=0.0,
               encoder_type="linear", pool="max", pos_encoding_type="index")
    cfg.update(over)
    return create_gaussian_patch_transformer(**cfg)


def _batch(dtype, b=4):
    g = torch.Generator().manual_seed(0)
    nb = torch.rand((b, NNB, ENTRY), generator=g).to(dtype)
    pf = torch.zeros((b, PFEAT), dtype=dtype)
    tg = torch.rand((b,), generator=g).to(dtype)
    vm = torch.ones((b, NNB), dtype=torch.bool)
    return nb, pf, tg, vm


def _trainer(model):
    return Trainer(model=model, device=torch.device("cpu"), loss_type="mse")


def test_default_float32_stays_float32():
    model = _tiny_model()
    tr = _trainer(model)
    out = tr.train_batch(*_batch(torch.float32))
    assert np.isfinite(out["loss"])
    assert next(model.parameters()).dtype == torch.float32


def test_full_float64_training_step():
    model = _tiny_model().double()
    tr = _trainer(model)
    out = tr.train_batch(*_batch(torch.float64))
    assert np.isfinite(out["loss"])
    assert next(model.parameters()).dtype == torch.float64
    # gradients exist and are float64
    g = next(p.grad for p in model.parameters() if p.grad is not None)
    assert g.dtype == torch.float64


def test_boundary_cast_f64_data_f32_model():
    model = _tiny_model()                      # float32 model
    tr = _trainer(model)
    out = tr.train_batch(*_batch(torch.float64))   # float64 batch
    assert np.isfinite(out["loss"])
    # the model must NOT have been promoted
    assert next(model.parameters()).dtype == torch.float32


def test_boundary_cast_validation_and_predict():
    model = _tiny_model()
    tr = _trainer(model)
    out = tr.validate_batch(*_batch(torch.float64))
    assert np.isfinite(out["loss"])

    class _DL:
        def __iter__(self):
            yield _batch(torch.float64)

        def __len__(self):
            return 1

    preds = tr.predict(_DL(), show_progress=False)
    assert preds.shape[0] == 4


def test_geodesic_center_pe_under_double():
    """geo_pe_scale (constant + learnable) must survive model.double()."""
    for learnable in (False, True):
        model = _tiny_model(pos_encoding_type="geodesic_center",
                            sort_by="geodesic",
                            geo_pe_scale=73.0,
                            geo_pe_scale_learnable=learnable).double()
        nb, pf, tg, vm = _batch(torch.float64)
        preds = model(nb, pf, vm)
        assert preds.dtype == torch.float64
        assert torch.isfinite(preds).all()


def test_full_f64_more_precise_than_boundary():
    """The same weights in float64 reproduce the float32 forward to ~1e-6 —
    the two modes are numerically consistent, not divergent."""
    model32 = _tiny_model()
    model64 = _tiny_model()
    model64.load_state_dict(model32.state_dict())
    model64 = model64.double()
    nb, pf, tg, vm = _batch(torch.float64)
    with torch.no_grad():
        p32 = model32(nb.float(), pf.float(), vm).double()
        p64 = model64(nb, pf, vm)
    assert torch.allclose(p32, p64, atol=1e-5)
