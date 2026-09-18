"""Model-side contract of geo_center_norm_scale (D6, plan_sphere_iso_f64_k4).

When the DATASET config carries ``geo_center_norm_scale`` (the loader applies
the geo-PE factor to the ``geodesic_center`` column at Stage-2 normalization,
at data precision), ``resolve_geo_pe_scale`` must resolve the model presets
``'max_neighbors'`` / ``'learnable'`` to **1.0** (learnable keeps its
learnability — it now trains around 1 instead of around the saved cap), and an
explicit numeric ``geo_pe_scale != 1`` must raise (double-scaling guard).
Without the key the resolution is unchanged.

Also proves the mathematical equivalence the move relies on:
``GeodesicScalarEncoding(scale=1)(x·cap) == GeodesicScalarEncoding(scale=cap)(x)``.
"""
import pytest
import torch

from models.utils import GeodesicScalarEncoding, resolve_geo_pe_scale

RING = 4
CAP = 73.0


def _ds_cfg(**extra):
    cfg = {
        "patch_max_neighbors": {"euclidean": {RING: int(CAP)}},
        "ring_size_mapping": {"euclidean": {RING: int(CAP)}},
    }
    cfg.update(extra)
    return cfg


# ---------------------------------------------------- without the dataset key

def test_no_key_presets_unchanged():
    assert resolve_geo_pe_scale("max_neighbors", _ds_cfg(), RING) == (CAP, False)
    assert resolve_geo_pe_scale("learnable", _ds_cfg(), RING) == (CAP, True)
    assert resolve_geo_pe_scale(None, _ds_cfg(), RING) == (1.0, False)
    assert resolve_geo_pe_scale(12.5, _ds_cfg(), RING) == (12.5, False)


# ------------------------------------------------------- with the dataset key

def test_presets_resolve_to_1_when_data_scaled():
    cfg = _ds_cfg(geo_center_norm_scale="max_neighbors")
    assert resolve_geo_pe_scale("max_neighbors", cfg, RING) == (1.0, False)
    assert resolve_geo_pe_scale("learnable", cfg, RING) == (1.0, True)
    assert resolve_geo_pe_scale(None, cfg, RING) == (1.0, False)


def test_numeric_dataset_scale_also_neutralizes_presets():
    cfg = _ds_cfg(geo_center_norm_scale=10.0)
    assert resolve_geo_pe_scale("max_neighbors", cfg, RING) == (1.0, False)
    assert resolve_geo_pe_scale("learnable", cfg, RING) == (1.0, True)


def test_dataset_scale_of_1_keeps_old_resolution():
    cfg = _ds_cfg(geo_center_norm_scale=1.0)
    assert resolve_geo_pe_scale("max_neighbors", cfg, RING) == (CAP, False)
    assert resolve_geo_pe_scale("learnable", cfg, RING) == (CAP, True)


def test_double_scaling_numeric_raises():
    cfg = _ds_cfg(geo_center_norm_scale="max_neighbors")
    with pytest.raises(ValueError, match="double-scale"):
        resolve_geo_pe_scale(73.0, cfg, RING)


def test_numeric_1_is_allowed_with_data_scale():
    # A checkpoint companion config stores the RESOLVED numeric (1.0 under D6);
    # re-resolving it must not trip the guard.
    cfg = _ds_cfg(geo_center_norm_scale="max_neighbors")
    assert resolve_geo_pe_scale(1.0, cfg, RING) == (1.0, False)


# --------------------------------------------------------------- equivalence

def test_pe_equivalence_scale_in_data_vs_in_model():
    torch.manual_seed(0)
    enc_model = GeodesicScalarEncoding(embed_dim=32, scale=CAP)
    enc_data = GeodesicScalarEncoding(embed_dim=32, scale=1.0)
    enc_data.load_state_dict(enc_model.state_dict())  # same projection weights
    x = torch.rand(4, 16, 1) * 0.05                   # normalized gc values << 1
    assert torch.equal(enc_data(x * CAP), enc_model(x))
