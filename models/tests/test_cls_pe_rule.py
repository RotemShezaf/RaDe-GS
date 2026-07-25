"""Task 2b — CLS / point-token positional-encoding rule.

plan_pipeline_bias_fixes_2026-07-14. The rule (uniform across every PE-adding
branch, implemented by GaussianPatchTransformer._prefix_pe):

  * NO point token   -> CLS PE = 0  (fixes 'index' silently giving the CLS pe[0]).
  * point token too  -> point PE = 0, CLS PE = a LEARNED vector (cls_pos).

`cls_pos` exists only when BOTH a CLS and a point token are present, so configs
without a point token (the active geodesic_center configs) are byte-identical.
"""
import torch
import pytest

from models.GaussianPatchTransformer import GaussianPatchTransformer
from models.utils import get_attribute_dim


def _inputs(model, attributes, max_neighbors=12, batch=3):
    ndim = get_attribute_dim(attributes) + 1          # +1 geodesic-from-source label
    pdim = get_attribute_dim(attributes)
    nb = torch.randn(batch, max_neighbors, ndim)
    pf = torch.randn(batch, pdim)
    vm = torch.ones(batch, max_neighbors, dtype=torch.bool)
    vm[:, -2:] = False
    return nb, pf, vm


# ---- cls_pos existence ------------------------------------------------------
def test_cls_pos_absent_without_point_token():
    m = GaussianPatchTransformer(attributes=["xyz"], point_attributes=[],
                                 max_neighbors=8, embed_dim=32, encoder_depth=1, num_heads=4)
    assert m.use_cls_token and not m.use_point_token
    assert m.cls_pos is None


def test_cls_pos_present_with_point_token():
    m = GaussianPatchTransformer(attributes=["xyz", "opacity"], point_attributes=["xyz"],
                                 max_neighbors=8, embed_dim=32, encoder_depth=1, num_heads=4)
    assert m.use_cls_token and m.use_point_token
    assert isinstance(m.cls_pos, torch.nn.Parameter)
    assert torch.count_nonzero(m.cls_pos) > 0  # trunc_normal init, not all-zero


# ---- _prefix_pe values ------------------------------------------------------
@pytest.mark.parametrize("pe", ["index", "spatial"])
def test_prefix_pe_zero_without_point_token(pe):
    m = GaussianPatchTransformer(attributes=["xyz"], point_attributes=[], pos_encoding_type=pe,
                                 max_neighbors=8, embed_dim=32, encoder_depth=1, num_heads=4)
    pp = m._prefix_pe(batch_size=2, device=torch.device("cpu"))
    assert pp.shape == (2, 1, 32)            # single CLS prefix token
    assert torch.allclose(pp, torch.zeros_like(pp)), "CLS PE must be zero with no point token"


def test_prefix_pe_cls_learned_point_zero_with_point_token():
    m = GaussianPatchTransformer(attributes=["xyz", "opacity"], point_attributes=["xyz"],
                                 pos_encoding_type="spatial",
                                 max_neighbors=8, embed_dim=32, encoder_depth=1, num_heads=4)
    pp = m._prefix_pe(batch_size=2, device=torch.device("cpu"))
    assert pp.shape == (2, 2, 32)            # [CLS, point]
    # CLS row == cls_pos (broadcast), point row == 0
    assert torch.allclose(pp[:, 0, :], m.cls_pos.expand(2, 1, 32)[:, 0, :])
    assert torch.allclose(pp[:, 1, :], torch.zeros(2, 32))


# ---- forward smoke across PE types x prefix configs -------------------------
@pytest.mark.parametrize("pe,attrs", [
    ("index", ["xyz"]),
    ("spatial", ["xyz"]),
    ("geodesic_center", ["xyz", "geodesic_center"]),
    ("none", ["xyz"]),
])
@pytest.mark.parametrize("point_attrs", [[], ["xyz"]])
def test_forward_runs(pe, attrs, point_attrs):
    m = GaussianPatchTransformer(attributes=attrs, point_attributes=point_attrs,
                                 pos_encoding_type=pe, max_neighbors=10,
                                 embed_dim=32, encoder_depth=1, num_heads=4)
    nb, pf, vm = _inputs(m, attrs, max_neighbors=10)
    out = m(nb, pf, vm)
    assert out.shape[0] == nb.shape[0]
    assert torch.isfinite(out).all()


# ---- cls_pos actually trains when a point token exists ----------------------
def test_cls_pos_receives_gradient():
    m = GaussianPatchTransformer(attributes=["xyz", "opacity"], point_attributes=["xyz"],
                                 pos_encoding_type="index", max_neighbors=10,
                                 embed_dim=32, encoder_depth=1, num_heads=4)
    nb, pf, vm = _inputs(m, ["xyz", "opacity"], max_neighbors=10)
    m(nb, pf, vm).sum().backward()
    assert m.cls_pos.grad is not None and torch.count_nonzero(m.cls_pos.grad) > 0
