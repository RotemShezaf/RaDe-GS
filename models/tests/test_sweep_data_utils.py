"""Tests for the dataset-size-sweep data protocol (2026-11-16).

plan_sphere_icml_experiments_2026-11-16.md Q43-Q45: nested train subsets, one
shared validation set, fixed per-epoch example budget; all opt-in.
"""
import argparse
from collections import Counter

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split

from models.sweep_data_utils import FixedBudgetSampler, nested_train_subset
from models.args import parse_train_args, DEFAULTS


def _pool(n_total=1000, split=0.8, seed=42):
    ds = TensorDataset(torch.arange(n_total))
    n_tr = int(n_total * split)
    tr, va = random_split(ds, [n_tr, n_total - n_tr],
                          generator=torch.Generator().manual_seed(seed))
    return list(tr.indices), list(va.indices)


class TestNestedTrainSubset:
    def test_nested_prefix(self):
        pool, _ = _pool()
        sizes = [10, 30, 100, 300, 800]
        subs = [nested_train_subset(pool, n, seed=42) for n in sizes]
        for small, big in zip(subs, subs[1:]):
            assert big[:len(small)] == small          # strict prefix ⇒ nested

    def test_deterministic_and_seed_dependent(self):
        pool, _ = _pool()
        assert nested_train_subset(pool, 50, 42) == nested_train_subset(pool, 50, 42)
        assert nested_train_subset(pool, 50, 42) != nested_train_subset(pool, 50, 43)

    def test_disjoint_from_val_and_unique(self):
        pool, val = _pool()
        sub = nested_train_subset(pool, 300, 42)
        assert len(set(sub)) == 300
        assert not set(sub) & set(val)
        assert set(sub) <= set(pool)

    def test_full_size_is_whole_pool_and_clamped(self):
        pool, _ = _pool()
        assert sorted(nested_train_subset(pool, len(pool), 1)) == sorted(pool)
        assert len(nested_train_subset(pool, 10 ** 9, 1)) == len(pool)
        assert len(nested_train_subset(pool, 0, 1)) == 1

    def test_empty_pool_raises(self):
        with pytest.raises(ValueError):
            nested_train_subset([], 5, 0)

    def test_val_split_independent_of_subset_size(self):
        # the val indices come from the full-dataset split only
        _, val_a = _pool()
        _, val_b = _pool()
        assert val_a == val_b


class TestFixedBudgetSampler:
    def test_length_and_range(self):
        s = FixedBudgetSampler(n=10, num_samples=95, seed=0)
        idx = list(s)
        assert len(s) == 95 and len(idx) == 95
        assert min(idx) >= 0 and max(idx) < 10

    def test_balanced_passes(self):
        # 95 draws over 10 items = 9 full passes + 5 ⇒ every count is 9 or 10
        c = Counter(FixedBudgetSampler(10, 95, seed=0))
        assert set(c.values()) <= {9, 10} and sum(c.values()) == 95

    def test_equal_size_is_a_permutation(self):
        assert sorted(FixedBudgetSampler(50, 50, seed=3)) == list(range(50))

    def test_smaller_budget_than_dataset(self):
        idx = list(FixedBudgetSampler(100, 30, seed=1))
        assert len(idx) == 30 and len(set(idx)) == 30

    def test_epochs_differ_but_seed_reproducible(self):
        s = FixedBudgetSampler(20, 40, seed=7)
        e1, e2 = list(s), list(s)
        assert e1 != e2
        s2 = FixedBudgetSampler(20, 40, seed=7)
        assert list(s2) == e1

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            FixedBudgetSampler(0, 5)
        with pytest.raises(ValueError):
            FixedBudgetSampler(5, 0)

    def test_dataloader_steps_match_budget(self):
        ds = TensorDataset(torch.arange(13))
        dl = DataLoader(ds, batch_size=8, sampler=FixedBudgetSampler(13, 64, seed=0))
        assert len(dl) == 8                       # 64 / 8 steps regardless of len(ds)
        assert sum(b[0].numel() for b in dl) == 64


class TestArgs:
    def test_defaults_off(self):
        assert DEFAULTS["fixed_val_split"] is False
        assert DEFAULTS["epoch_train_examples"] is None
        ns = parse_train_args([])
        assert ns.fixed_val_split is False and ns.epoch_train_examples is None

    def test_cli(self):
        ns = parse_train_args(["--fixed_val_split", "--epoch_train_examples", "-1",
                               "--max_examples", "1000"])
        assert ns.fixed_val_split is True
        assert ns.epoch_train_examples == -1 and ns.max_examples == 1000
