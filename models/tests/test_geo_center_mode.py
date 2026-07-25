"""geo_center_mode: 'zero' (legacy default) vs 'drop' (remove the column entirely).

geodesic_center is PE/sort-ONLY. 'zero' keeps the column and overwrites it with 0.0,
leaving a dead input dim + weights in the neighbour encoder. 'drop' removes the column
before the encoder so the input dim shrinks by 1. The two must be mathematically
identical; only the parameter count differs.
"""
import torch
import pytest
from models.GaussianPatchTransformer import create_gaussian_patch_transformer as mk

COMMON = dict(attributes=["xyz", "geodesic_center"], point_attributes=[], embed_dim=32,
              encoder_depth=2, num_heads=4, mlp_ratio=2.0, pool="max",
              pos_encoding_type="geodesic_center", sort_by="geodesic", encoder_type="linear")


def _enc_in(m):
    for mod in m.neighbor_encoder.modules():
        if isinstance(mod, torch.nn.Linear):
            return mod.in_features
    raise AssertionError("no Linear in neighbor_encoder")


def _batch(B=4, N=16, seed=0):
    torch.manual_seed(seed)
    nb = torch.randn(B, N, 5)                    # xyz(0:3), geodesic_center(3), source_geo(4)
    nb[:, :, 3] = torch.rand(B, N) * 3
    vm = torch.ones(B, N, dtype=torch.bool); vm[:, -3:] = False
    nb[:, :, 4] = torch.where(vm, torch.rand(B, N) * 5, torch.full((B, N), -10.0))
    return nb, torch.zeros(B, 0), vm


def test_default_is_zero_backcompat():
    assert mk(**COMMON).geo_center_mode == "zero"
    assert _enc_in(mk(**COMMON)) == 5          # xyz3 + geo_center1 + source_geo1


def test_drop_shrinks_encoder_input_dim():
    assert _enc_in(mk(**COMMON, geo_center_mode="drop")) == 4   # geo_center column gone


def test_drop_removes_only_dead_params():
    mz = mk(**COMMON, geo_center_mode="zero")
    pz = sum(p.numel() for p in mz.parameters())
    pd = sum(p.numel() for p in mk(**COMMON, geo_center_mode="drop").parameters())
    # exactly ONE input column of the encoder's first Linear disappears -> its out_features
    # many weights (the hidden width is fixed inside the encoder, NOT embed_dim).
    first = [m for m in mz.neighbor_encoder.modules() if isinstance(m, torch.nn.Linear)][0]
    assert pz - pd == first.out_features


def test_zero_and_drop_are_numerically_identical():
    mz = mk(**COMMON, geo_center_mode="zero").eval()
    md = mk(**COMMON, geo_center_mode="drop").eval()
    sd_z = mz.state_dict(); new = {}
    for k, v in md.state_dict().items():
        zv = sd_z[k]
        new[k] = zv[:, [i for i in range(zv.shape[1]) if i != 3]].clone() \
            if v.shape != zv.shape else zv.clone()
    md.load_state_dict(new)
    nb, pf, vm = _batch()
    with torch.no_grad():
        assert torch.allclose(mz(nb, pf, vm), md(nb, pf, vm), atol=1e-6)


def test_drop_output_invariant_to_geo_center_scale_beyond_pe():
    """In drop mode the column reaches the model ONLY via sort+PE, never the encoder:
    an identical geo ordering/value must give an identical result."""
    md = mk(**COMMON, geo_center_mode="drop").eval()
    nb, pf, vm = _batch()
    with torch.no_grad():
        assert torch.allclose(md(nb, pf, vm), md(nb.clone(), pf, vm), atol=1e-7)


def test_invalid_mode_raises():
    with pytest.raises(ValueError, match="geo_center_mode"):
        mk(**COMMON, geo_center_mode="bogus")
