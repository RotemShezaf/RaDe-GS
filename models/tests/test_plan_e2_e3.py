"""Opt-in training / model keys of plan_experiment_run_E1_E3_2026-12-17:

* `training.loss_weight_file` — per-example loss weights (E2 c);
* `model.uc_bound`            — bounded correction u_C = C tanh(raw / C) (E3 a);
* `formulation: additive_factorization` — u = |x - x0| + u1 (E3 b).

Each key is strictly opt-in: without it the model / trainer is the same function as
before.
"""
import math

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset, random_split

from models.GaussianPatchTransformer import create_gaussian_patch_transformer
from models.loss_weight_utils import (RowWeightedDataset, load_loss_weights, per_example_loss,
                                      weighted_loss, weighted_sums)
from models.trainer import Trainer

BASE = ["xyz", "geodesic_center"]
HFMM = ["xyz", "geodesic_center", "fmm", "h_local", "h_rel"]
SE = HFMM + ["src_euclid"]
NNB = 7
COMMON = dict(point_attributes=[], max_neighbors=NNB, embed_dim=32, encoder_depth=2,
              num_heads=4, mlp_ratio=2.0, dropout=0.0, attn_dropout=0.0,
              drop_path_rate=0.0, encoder_type="linear", pool="max",
              pos_encoding_type="geodesic_center", geo_center_mode="drop")


def _model(attrs, seed=1, **kw):
    torch.manual_seed(seed)
    return create_gaussian_patch_transformer(attributes=attrs, **COMMON, **kw).eval()


def _data(attrs, b=6, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    cols = [torch.rand((b, NNB, 3), generator=g) - 0.5, torch.rand((b, NNB, 1), generator=g)]
    for a in attrs[2:]:
        cols.append(torch.rand((b, NNB, 1), generator=g) * 0.5 + 0.05)
    u = torch.rand((b, NNB, 1), generator=g)
    vm = torch.ones((b, NNB), dtype=torch.bool)
    vm[:, -2:] = False
    u[~vm] = -10.0
    nb = torch.cat(cols + [u], dim=2).to(dtype)
    pf = torch.cat([torch.zeros(b, 4)] + [torch.rand((b, 1), generator=g) * 0.5 + 0.05
                                         for _ in attrs[2:]], dim=1).to(dtype)
    return nb, pf, vm


# ───────────────────────────── uc_bound (E3 a) ─────────────────────────────

def test_uc_bound_absent_is_the_unbounded_correction():
    a = _model(HFMM, formulation="fmm_correction")
    b = _model(HFMM, formulation="fmm_correction", uc_bound=None)
    assert a.uc_bound is None and b.uc_bound is None
    nb, pf, vm = _data(HFMM)
    with torch.no_grad():
        assert torch.equal(a(nb, pf, vm), b(nb, pf, vm))


def test_uc_bound_is_a_smooth_bound_with_the_same_parameters():
    free = _model(HFMM, formulation="fmm_correction")
    C = 0.78
    bnd = _model(HFMM, formulation="fmm_correction", uc_bound=C)
    assert {k: v.shape for k, v in free.state_dict().items()} == \
           {k: v.shape for k, v in bnd.state_dict().items()}
    bnd.load_state_dict(free.state_dict())
    nb, pf, vm = _data(HFMM, b=64)
    with torch.no_grad():
        of = free(nb, pf, vm, return_embeddings=True)
        ob = bnd(nb, pf, vm, return_embeddings=True)
    raw = of["u_c"]
    assert torch.allclose(ob["u_c"], C * torch.tanh(raw / C), atol=1e-7)
    assert float(ob["u_c"].abs().max()) < C
    assert torch.allclose(ob["prediction"], pf[:, 4:5] + pf[:, 6:7] * ob["u_c"], atol=1e-7)
    # far outside the bound the correction saturates at +-C
    with torch.no_grad():
        for p in bnd.prediction_head[-1].parameters():
            p.mul_(1e4)
        big = bnd(nb, pf, vm, return_embeddings=True)["u_c"]
    assert float(big.abs().max()) <= C and float(big.abs().max()) > 0.99 * C


@pytest.mark.parametrize("kw", [dict(formulation="full", uc_bound=0.5),
                                dict(formulation="fmm_correction", uc_bound=0.0),
                                dict(formulation="fmm_correction", uc_bound=-1.0)])
def test_uc_bound_is_validated(kw):
    with pytest.raises(ValueError):
        _model(HFMM, **kw)


# ─────────────────────── additive factorization (E3 b) ───────────────────────

def test_src_euclid_column_is_ignored_by_the_full_formulation():
    base = _model(BASE)
    full = _model(SE)                        # formulation full: aux columns unused
    assert {k: v.shape for k, v in base.state_dict().items()} == \
           {k: v.shape for k, v in full.state_dict().items()}
    full.load_state_dict(base.state_dict())
    nb, pf, vm = _data(SE)
    nb_base = torch.cat([nb[:, :, :4], nb[:, :, -1:]], dim=2)
    with torch.no_grad():
        assert torch.equal(base(nb_base, pf[:, :4], vm), full(nb, pf, vm))


def test_additive_factorization_needs_the_column_and_keeps_the_parameter_count():
    with pytest.raises(ValueError):
        _model(HFMM, formulation="additive_factorization")
    base = _model(BASE)
    af = _model(SE, formulation="additive_factorization")
    assert sum(p.numel() for p in af.parameters()) == sum(p.numel() for p in base.parameters())
    assert not isinstance(af.prediction_head[-1], nn.Softplus)      # signed output


def test_additive_factorization_is_the_base_network_on_u1():
    """prediction = net(u1 shifted to min 0) + offset, with the SAME network weights."""
    af = _model(SE, formulation="additive_factorization").double()
    nb, pf, vm = _data(SE, dtype=torch.float64)
    geo, e = nb[:, :, -1], nb[:, :, 7]
    w = geo - e
    w_min = torch.where(vm, w, torch.full_like(w, float("inf"))).amin(dim=1, keepdim=True)
    with torch.no_grad():
        out = af(nb, pf, vm, return_embeddings=True)
    assert torch.allclose(out["prediction"], out["u_1"] + w_min + pf[:, 7:8], atol=1e-14)
    # the same weights in a 'full' model (minus its Softplus) on the transformed input
    full = _model(SE).double()
    full.prediction_head = nn.Sequential(*list(full.prediction_head.children())[:-1])
    full.load_state_dict(af.state_dict())
    nb2 = nb.clone()
    nb2[:, :, -1] = torch.where(vm, w - w_min, geo)
    with torch.no_grad():
        assert torch.allclose(full(nb2, pf, vm), out["u_1"], atol=1e-13)


def test_additive_factorization_gauge_invariances():
    af = _model(SE, formulation="additive_factorization").double()
    nb, pf, vm = _data(SE, dtype=torch.float64)
    with torch.no_grad():
        ref = af(nb, pf, vm)
        # (1) a common shift of the Euclidean column (neighbours and point) changes nothing
        nb1, pf1 = nb.clone(), pf.clone()
        nb1[:, :, 7] += 0.37
        pf1[:, 7] += 0.37
        assert torch.allclose(af(nb1, pf1, vm), ref, atol=1e-13)
        # (2) shifting every visited u by c shifts the prediction by exactly c
        nb2 = nb.clone()
        nb2[:, :, -1] = torch.where(vm, nb[:, :, -1] + 0.81, nb[:, :, -1])
        assert torch.allclose(af(nb2, pf, vm), ref + 0.81, atol=1e-13)
        # (3) values of unvisited neighbours do not matter
        nb3 = nb.clone()
        nb3[:, -2:, 7] = 55.0
        assert torch.allclose(af(nb3, pf, vm), ref, atol=1e-13)


def test_additive_factorization_with_the_exact_u1_returns_u():
    """u = e + u1 with an arbitrary smooth part: feeding the head the exact
    u1(target) - min u1(visited) must return the label, whatever the frame shift."""
    af = _model(SE, formulation="additive_factorization").double()
    g = torch.Generator().manual_seed(5)
    b = 9
    nb, pf, vm = _data(SE, b=b, dtype=torch.float64)
    e_n = torch.rand((b, NNB), generator=g, dtype=torch.float64) * 2.0
    e_t = torch.rand((b, 1), generator=g, dtype=torch.float64) * 2.0
    u1_n = torch.rand((b, NNB), generator=g, dtype=torch.float64) * 0.3
    u1_t = torch.rand((b, 1), generator=g, dtype=torch.float64) * 0.3
    u_n, u_t = e_n + u1_n, e_t + u1_t
    m = torch.where(vm, u_n, torch.full_like(u_n, float("inf"))).amin(dim=1, keepdim=True)
    scale = 0.123                                   # Stage-1 x Stage-2 scale of the patch
    nb[:, :, -1] = torch.where(vm, (u_n - m) / scale, torch.full_like(u_n, -10.0))
    nb[:, :, 7] = (e_n - e_t) / scale               # the stored column: relative to the target
    pf[:, 7] = 0.0
    target = (u_t - m) / scale
    m1 = torch.where(vm, u1_n, torch.full_like(u1_n, float("inf"))).amin(dim=1, keepdim=True)

    class Oracle(nn.Module):
        def forward(self, x):
            return (u1_t - m1) / scale
    af.prediction_head = Oracle()
    with torch.no_grad():
        assert torch.allclose(af(nb, pf, vm), target, atol=1e-12)


# ───────────────────────────── loss weights (E2 c) ─────────────────────────────

@pytest.mark.parametrize("loss_type", ["mse", "l1", "smooth_l1", "huber"])
def test_unit_weights_reproduce_the_unweighted_loss(loss_type):
    m = _model(BASE).double()
    g = torch.Generator().manual_seed(0)
    p = torch.rand((33, 1), generator=g, dtype=torch.float64)
    t = torch.rand(33, generator=g, dtype=torch.float64)
    ref = m.get_loss(p, t, loss_type=loss_type, huber_delta=0.3)
    got = weighted_loss(p, t, torch.ones(33, dtype=torch.float64), loss_type, huber_delta=0.3)
    assert got.dtype == torch.float64
    assert float(got) == pytest.approx(float(ref), rel=1e-14, abs=1e-16)


def test_weighted_loss_is_the_plain_mean_of_w_times_l_in_float64():
    p = torch.tensor([[1.0], [2.0], [4.0]], dtype=torch.float32)
    t = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
    w = torch.tensor([3.0, 1e-5, 0.5], dtype=torch.float64)
    got = weighted_loss(p, t, w, "mse")
    assert got.dtype == torch.float64
    assert float(got) == pytest.approx((3.0 * 1 + 1e-5 * 4 + 0.5 * 16) / 3, rel=1e-15)
    s = weighted_sums(p, t, w, "mse")
    assert s["w_abs_sum"] == pytest.approx(3.0 + 2e-5 + 2.0) and s["w_sum"] == pytest.approx(3.50001)
    with pytest.raises(ValueError):
        per_example_loss(p, t, "log_mse")


def test_weight_file_is_validated(tmp_path):
    np.save(tmp_path / "ok.npy", np.linspace(0.5, 1.5, 10))
    assert load_loss_weights(str(tmp_path / "ok.npy"), 10).dtype == torch.float64
    np.save(tmp_path / "f32.npy", np.ones(10, dtype=np.float32))
    np.save(tmp_path / "neg.npy", np.r_[np.ones(9), -1.0])
    for name, n in (("ok.npy", 11), ("f32.npy", 10), ("neg.npy", 10)):
        with pytest.raises(ValueError):
            load_loss_weights(str(tmp_path / name), n)


class _Toy(Dataset):
    """Patches whose label is the row id, so a weight can be traced to its row."""

    def __init__(self, n=96, seed=0):
        self.nb, self.pf, self.vm = _data(BASE, b=n, seed=seed, dtype=torch.float64)
        self.t = torch.arange(n, dtype=torch.float64)

    def __len__(self):
        return len(self.t)

    def __getitem__(self, i):
        return self.nb[i], self.pf[i], self.t[i], self.vm[i]


def test_weights_follow_their_rows_through_split_and_subset():
    from models.train_gaussian_patch_transformer import collate_fn
    base = _Toy()
    w = torch.arange(len(base), dtype=torch.float64) * 10.0 + 1.0     # weight = 10 * row + 1
    ds = RowWeightedDataset(base, w)
    tr, va = random_split(ds, [70, 26], generator=torch.Generator().manual_seed(3))
    sub = Subset(ds, [5, 80, 81])
    for part in (tr, va, sub):
        for batch in DataLoader(part, batch_size=16, shuffle=True, collate_fn=collate_fn):
            assert len(batch) == 5
            assert torch.equal(batch[4], batch[2] * 10.0 + 1.0)
    # without weights the batch keeps its four elements
    assert len(next(iter(DataLoader(base, batch_size=4, collate_fn=collate_fn)))) == 4
    with pytest.raises(ValueError):
        RowWeightedDataset(base, w[:-1])


def _trainer(model, **kw):
    return Trainer(model=model, optimizer=torch.optim.SGD(model.parameters(), lr=1e-3),
                   device=torch.device("cpu"), loss_type="mse", **kw)


def test_trainer_without_weights_is_unchanged_and_with_unit_weights_identical():
    from models.train_gaussian_patch_transformer import collate_fn
    base = _Toy(n=64)
    base.t = torch.rand(64, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    plain = DataLoader(base, batch_size=16, shuffle=False, collate_fn=collate_fn)
    ones = DataLoader(RowWeightedDataset(base, torch.ones(64, dtype=torch.float64)),
                      batch_size=16, shuffle=False, collate_fn=collate_fn)
    ma, mb = _model(BASE).double(), _model(BASE).double()
    ta, tb = _trainer(ma), _trainer(mb)
    va, vb = ta.validate_epoch(plain, show_progress=False), tb.validate_epoch(ones, show_progress=False)
    assert set(va) == {"loss", "mae", "mse", "rmse", "relative_error_pct"}      # as before
    assert vb["loss"] == pytest.approx(va["loss"], rel=1e-13)
    assert vb["wmae"] == pytest.approx(va["mae"], rel=1e-13)
    assert vb["wloss"] == pytest.approx(va["loss"], rel=1e-13)
    ra, rb = ta.train_epoch(plain, show_progress=False), tb.train_epoch(ones, show_progress=False)
    assert rb["loss"] == pytest.approx(ra["loss"], rel=1e-12)
    for pa, pb in zip(ma.parameters(), mb.parameters()):
        assert torch.allclose(pa, pb, rtol=0, atol=1e-14)
    assert ta._selection_value(va) == va["mae"]


def test_trainer_selects_on_the_weighted_validation_value():
    from models.train_gaussian_patch_transformer import collate_fn
    base = _Toy(n=64)
    base.t = torch.rand(64, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    w = torch.rand(64, generator=torch.Generator().manual_seed(2), dtype=torch.float64) * 5 + 1e-3
    loader = DataLoader(RowWeightedDataset(base, w), batch_size=10, shuffle=False,
                        collate_fn=collate_fn)
    m = _model(BASE).double()
    tr = _trainer(m)
    v = tr.validate_epoch(loader, show_progress=False)
    with torch.no_grad():
        err = (m(base.nb, base.pf, base.vm).squeeze(1) - base.t).abs()
    assert v["wmae"] == pytest.approx(float((w * err).sum() / w.sum()), rel=1e-12)
    assert v["wloss"] == pytest.approx(float((w * err ** 2).sum() / 64), rel=1e-12)
    assert tr._selection_value(v) == v["wmae"]
    assert _trainer(m, weighted_selection="weighted_loss")._selection_value(v) == v["wloss"]
    with pytest.raises(ValueError):
        _trainer(m, weighted_selection="loss")
    hist = tr.fit(loader, loader, num_epochs=2, show_progress=False, verbose=False)
    assert len(hist["val_wmae"]) == 2 and hist["val_select"] == hist["val_wmae"]
    assert tr.best_val_mae == pytest.approx(min(hist["val_wmae"]))
    assert math.isfinite(hist["train_loss"][-1])
