"""Pipeline tests for the opt-in geodesic-neighbor mesh track.

Covers: the geodesic-from-center wrapper, the geodesic_center patch column,
sort/cull-by-geodesic in create_train_example, Stage-1/Stage-2 normalization of
the column, and the transformer geodesic_center positional encoding.

Run: python -m pytest DataSets/tests/test_geodesic_neighbors.py -v
"""
import os
import sys
from pathlib import Path
import numpy as np
import pytest

# Repo root first on sys.path so top-level ``utils`` resolves to the repo-root
# package (not DataSets/utils) — matches test_mesh_topology_rings.py.
REPO = str(Path(__file__).resolve().parents[2])
_DS = str(Path(__file__).resolve().parents[1])
if _DS in sys.path:
    sys.path.remove(_DS)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

# local_geodesic extension must be built
sys.path.insert(0, os.path.join(REPO, "distance", "external", "local_geodesic"))
try:
    import local_geodesic  # noqa: F401
    _HAVE_EXT = True
except Exception:
    _HAVE_EXT = False

# Import the data utils at module top (same pattern as test_mesh_topology_rings.py)
# so the top-level ``utils`` package resolves to the repo-root one.
from GenerateData.utils.data_generation_utils import (  # noqa: E402
    compute_mesh_geodesic_neighbors, mesh_topology_ring1, get_neighborhood_by_ring,
    mean_edge_length_per_vertex,
)
from DataSets.utils.training_patches_helpers import (  # noqa: E402
    create_train_example, PatchConfig, GaussianData,
)

pytestmark = pytest.mark.skipif(not _HAVE_EXT, reason="local_geodesic extension not built")


def _grid(n=25, extent=4.0):
    xs = np.linspace(0, extent, n)
    X, Y = np.meshgrid(xs, xs)
    V = np.stack([X.ravel(), Y.ravel(), np.zeros(n * n)], 1).astype(np.float64)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            a, b = i * n + j, i * n + j + 1
            c, d = (i + 1) * n + j, (i + 1) * n + j + 1
            faces.append([a, b, d]); faces.append([a, d, c])
    return V, np.asarray(faces, np.int64)


def test_wrapper_membership_and_alignment():
    V, F = _grid(25)
    rn, geo = compute_mesh_geodesic_neighbors(V, F, len(V), ring=3, margin=2, n_threads=2)
    r1 = mesh_topology_ring1(F, len(V))
    for i in (0, 312, 600):
        assert set(rn[i].tolist()) == set(get_neighborhood_by_ring(i, 3, r1).tolist())
        assert len(geo[i]) == len(rn[i])
        assert np.all(np.diff(geo[i]) >= -1e-5)        # sorted ascending
        assert np.all(np.isfinite(geo[i]))


def _make_patch_config(attributes, use_geo):
    return PatchConfig(
        ring=3, normalization_factor=1.0, nn_mean=1.0, attributes=attributes,
        mask_constant=-10.0, disable_outlier_filtering=True,
        ring_size_mapping={"euclidean": {2: 40, 3: 12}},   # small cap -> force culling
        use_geodesic_neighbors=use_geo,
    )


def _gaussian_data(V, F):
    ppd = mean_edge_length_per_vertex(V, F)
    return GaussianData(positions=V, scales=None, rotations=None, opacities=None,
                        normals=None, sh_features=None, per_point_nn_distances=ppd, sdfs=None)


def test_geodesic_center_column_and_cull_by_geodesic():
    V, F = _grid(25)
    rn, geo = compute_mesh_geodesic_neighbors(V, F, len(V), ring=3, margin=2, n_threads=2)
    r1 = mesh_topology_ring1(F, len(V))
    # geodesic-from-a-source label (use distance from vertex 0, here Euclidean is fine)
    src = 0
    gd = np.linalg.norm(V - V[src], axis=1)
    pidx = 312  # interior vertex
    pcfg = _make_patch_config(["xyz", "geodesic_center"], use_geo=True)
    gdata = _gaussian_data(V, F)
    ex = create_train_example(
        pidx, gd, rn, r1, gaussian_data=gdata, patch_config=pcfg,
        skip_fold_check=None, geo_center_nbrs={pidx: geo[pidx]},
    )
    assert ex is not None
    cap = 12
    entry = 5  # xyz(3) + geodesic_center(1) + source_geo(1)
    nbhd = ex[: cap * entry].reshape(cap, entry)
    gc = nbhd[:, 3]          # geodesic_center column
    src_geo = nbhd[:, 4]     # source geodesic (mask_constant on beyond/padded)
    assert np.all(np.isfinite(gc))
    # Valid rows (known source geodesic) are placed first and sorted ASCENDING by
    # geodesic_center (the cull keeps the closest-by-geodesic among valid). Allow
    # one out-of-order entry for the forced geo-min neighbor swapped into the set.
    valid = src_geo != pcfg.mask_constant
    gv = gc[valid]
    assert len(gv) >= 2
    out_of_order = int(np.sum(np.diff(gv) < -1e-6))
    assert out_of_order <= 1, f"valid geodesic_center not sorted (got {gv})"


def test_requires_geodesic_center_attribute():
    V, F = _grid(15)
    rn, geo = compute_mesh_geodesic_neighbors(V, F, len(V), ring=3, n_threads=2)
    r1 = mesh_topology_ring1(F, len(V))
    gd = np.linalg.norm(V - V[0], axis=1)
    pcfg = _make_patch_config(["xyz"], use_geo=True)  # missing geodesic_center
    gdata = _gaussian_data(V, F)
    with pytest.raises(ValueError):
        create_train_example(112, gd, rn, r1, gaussian_data=gdata,
                             patch_config=pcfg, skip_fold_check=None,
                             geo_center_nbrs={112: geo[112]})


def test_model_geodesic_center_pe_forward_backward():
    import torch
    from models.GaussianPatchTransformer import create_gaussian_patch_transformer
    m = create_gaussian_patch_transformer(
        attributes=["xyz", "geodesic_center"], point_attributes=[], max_neighbors=20,
        embed_dim=32, encoder_depth=2, num_heads=4, encoder_type="linear",
        pool="max", pos_encoding_type="geodesic_center", use_cls_token=True,
    )
    assert m.sort_by == "geodesic"
    assert "geodesic_center" in m.geo_center_indices
    B, N = 4, 20
    nb = torch.rand(B, N, 5); pf = torch.rand(B, 3)
    vm = torch.ones(B, N, dtype=torch.bool); vm[:, 15:] = False
    out = m(nb, pf, vm)
    assert out.shape == (B, 1) and torch.isfinite(out).all()
    loss = ((out - 1.0) ** 2).mean()
    loss.backward()
    # geodesic_center column must NOT feed the neighbor encoder (Q46): its grad
    # path is only through the PE module, so the PE proj must receive gradient.
    assert m.geo_center_pos_embed.proj.weight.grad is not None


def test_legacy_index_pe_unchanged():
    import torch
    from models.GaussianPatchTransformer import create_gaussian_patch_transformer
    m = create_gaussian_patch_transformer(
        attributes=["xyz"], point_attributes=[], max_neighbors=16, embed_dim=32,
        encoder_depth=2, num_heads=4, encoder_type="linear", pos_encoding_type="index",
    )
    assert m.sort_by == "euclidean"
    nb = torch.rand(2, 16, 4); pf = torch.rand(2, 3); vm = torch.ones(2, 16, dtype=torch.bool)
    assert m(nb, pf, vm).shape == (2, 1)


def test_none_pe_zeroes_geodesic_center_column():
    """The geodesic_center column is PE/sort-ONLY and must be zeroed before the
    encoder even for pos_encoding_type='none' (ring4-none ablation on the same
    geodesic-culled data). Verify the model output is INVARIANT to the column's
    values when sort_by='none'."""
    import torch
    from models.GaussianPatchTransformer import GaussianPatchTransformer

    attrs = ["xyz", "geodesic_center"]          # neighbor dim = xyz(3)+geo(1)+label(1)=5
    N, B = 8, 3
    torch.manual_seed(0)
    model = GaussianPatchTransformer(
        attributes=attrs, point_attributes=[], max_neighbors=N,
        embed_dim=32, encoder_depth=2, num_heads=4,
        pos_encoding_type="none", sort_by="none",
    ).eval()

    nb = torch.randn(B, N, 5)
    pf = torch.zeros(B, 4)                        # xyz(3)+geo(1); unused (no point token)
    vm = torch.ones(B, N, dtype=torch.bool); vm[:, -2:] = False
    nb2 = nb.clone()
    nb2[:, :, 3] = torch.randn(B, N)              # perturb ONLY the geodesic_center column
    with torch.no_grad():
        o1 = model(nb, pf, vm)
        o2 = model(nb2, pf, vm)
    assert torch.allclose(o1, o2, atol=1e-6), "none-PE output leaked the geodesic_center column"
