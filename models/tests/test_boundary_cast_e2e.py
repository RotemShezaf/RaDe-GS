"""End-to-end boundary-cast placement (D7e, plan_sphere_iso_f64_k4 Phase 9).

User requirement for the f32c (boundary-cast) training mode: the f64→f32 cast
must happen ONLY at the model boundary — AFTER every dataset-side stage
(dropout, geo-cap, Stage-2 normalization incl. the D6 geo_center_norm_scale
multiply, and the post-norm transforms) — and predictions must be cast back to
float64 BEFORE the loss (training) and BEFORE denormalization (inference).

Dropout runs before normalization inside ``__getitem__``, so proving the
DATASET OUTPUT is float64 with the post-norm transform active proves every
transform ran pre-cast; the Trainer/ModelHandler hooks then pin down where the
cast actually happens.
"""
import numpy as np
import pytest
import torch

from DataSets.gaussian_dataset import GaussianPatchDataset
from DataSets.data_transformation import GaussianPatchCanonicalRotate
from models.GaussianPatchTransformer import create_gaussian_patch_transformer
from models.trainer import Trainer
from geodesic_propagation.input_builder import GaussianInputBuilder

SAVED = 6
ENTRY = 5      # xyz(3) + geodesic_center(1) + source_geo(1)
MASK = -10.0
N_EXAMPLES = 8
RING = 2
ATTRS = ["xyz", "geodesic_center"]


def _make_rows(n, rng):
    rows = []
    for i in range(n):
        row = []
        for j in range(SAVED):
            row += list(rng.normal(size=3) * 0.1)
            row.append(0.1 * (j + 1) + 0.01 * i)     # geodesic_center
            row.append(0.5 + 0.01 * j)               # source geodesic
        row += [0.0, 0.0, 0.0, 0.0]                  # point features
        row.append(0.7 + 0.001 * i)                  # target
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


@pytest.fixture
def f64_ds(tmp_path):
    rng = np.random.default_rng(0)
    arr = _make_rows(N_EXAMPLES, rng)
    np.save(tmp_path / f"gaussian_examples_ring{RING}_n{N_EXAMPLES}.npy", arr)
    cfg = {
        "output_dir": str(tmp_path),
        "attributes": ATTRS,
        "ring_size_mapping": {"euclidean": {RING: SAVED}},
        "mask_constant": MASK,
        "nn_mean": 1,
        "normalize_per_patch": False,
        "normalize_from_center": True,
        "use_r1_min_val": False,
        "input_type": "mesh",
        "dtype": "float64",
        "geo_center_norm_scale": "max_neighbors",
    }
    return GaussianPatchDataset(
        config=cfg, ring=RING,
        transform=GaussianPatchCanonicalRotate(attributes=ATTRS,
                                               mask_constant=MASK))


def test_dataset_output_is_f64_after_all_transforms(f64_ds):
    """Transforms + normalization (incl. D6 gc scaling) all run at float64 —
    nothing dataset-side ever touches float32."""
    nb, pf, tg, vm = f64_ds[0]
    assert nb.dtype == torch.float64
    assert pf.dtype == torch.float64
    assert tg.dtype == torch.float64
    assert vm.dtype == torch.bool


def test_cast_at_model_boundary_and_loss_at_f64(f64_ds):
    """Trainer: the f32 model receives f32 exactly at its forward boundary;
    predictions are cast back so the LOSS sees float64 on both sides."""
    model = create_gaussian_patch_transformer(
        attributes=ATTRS, point_attributes=[], max_neighbors=SAVED,
        embed_dim=16, encoder_depth=1, num_heads=2, mlp_ratio=1.0,
        dropout=0.0, attn_dropout=0.0, drop_path_rate=0.0,
        encoder_type="linear", pool="max", pos_encoding_type="index")

    seen = {}

    def pre_hook(module, args):
        seen["model_input"] = (args[0].dtype, args[1].dtype)
    model.register_forward_pre_hook(pre_hook)

    orig_get_loss = model.get_loss

    def loss_spy(predictions, targets, **kw):
        seen["loss"] = (predictions.dtype, targets.dtype)
        return orig_get_loss(predictions, targets, **kw)
    model.get_loss = loss_spy

    loader = torch.utils.data.DataLoader(f64_ds, batch_size=4)
    nb, pf, tg, vm = next(iter(loader))
    assert nb.dtype == torch.float64 and tg.dtype == torch.float64

    tr = Trainer(model=model, device=torch.device("cpu"), loss_type="mse")
    out = tr.train_batch(nb, pf, tg, vm)

    assert seen["model_input"] == (torch.float32, torch.float32)  # boundary
    assert seen["loss"] == (torch.float64, torch.float64)         # data prec.
    assert np.isfinite(out["loss"])
    assert next(model.parameters()).dtype == torch.float32        # not promoted

    seen.clear()
    tr.validate_batch(nb, pf, tg, vm)
    assert seen["model_input"] == (torch.float32, torch.float32)
    assert seen["loss"] == (torch.float64, torch.float64)


def test_inference_denormalization_runs_at_f64():
    """GaussianInputBuilder on a float64 config: build_input emits f64 and
    denormalize_result inverts at float64 precision (a float32 hop anywhere in
    raw_pred × max_dist × current_normalization would err at ~1e-8)."""
    rng = np.random.RandomState(7)
    positions = rng.randn(20, 3).astype(np.float64)
    cfg = {
        "output_dir": "/tmp/nonexistent_fake_dir_for_tests",
        "attributes": ["xyz"],
        "nn_mean": 1.0,
        "mask_constant": MASK,
        "use_r1_min_val": False,
        "use_mahalanobis": False,
        "ring_size_mapping": {"euclidean": {2: 8}},
        "dtype": "float64",
    }
    builder = GaussianInputBuilder(
        positions=positions, dataset_config=cfg, ring=2,
        normalization_factor=1.0, device="cpu")

    nbrs = np.array([1, 2, 3, 4, 5])
    dists = np.full(builder.num_points, 1e12, dtype=np.float64)
    dists[nbrs] = [0.1, 0.2, 0.3, 0.4, 0.5]
    result = builder.build_input(
        point_idx=0, all_neighbor_indices=nbrs, neighbor_distances=dists,
        visited_mask=np.ones(builder.num_points, dtype=bool))
    assert result is not None
    neighborhood, pf, vm, build_info = result
    assert neighborhood.dtype == torch.float64

    raw_pred = 1.0 / 3.0  # not representable in f32: rounding error ~1e-8
    out = builder.denormalize_result(raw_pred, build_info)

    max_dist = float(build_info["max_dist"])
    expected = (raw_pred * max_dist
                * float(build_info["current_normalization"]) / builder.nn_mean
                + float(build_info["min_input"]))
    expected = max(expected, float(build_info["min_input"]))
    assert abs(out - expected) <= 1e-12 * max(1.0, abs(expected))
