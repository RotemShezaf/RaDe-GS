"""Data-subsetting helpers for dataset-size scaling experiments (2026-11-16).

plan_sphere_icml_experiments_2026-11-16.md (decisions Q43-Q45). Used by
``train_gaussian_patch_transformer.create_dataloaders`` when the opt-in keys
``fixed_val_split`` / ``epoch_train_examples`` are set; absent keys never reach
this module (legacy behaviour byte-identical).

Protocol
--------
1. The train/val split is taken on the FULL dataset exactly as in a full-data run
   (``random_split`` with ``seed``), so every dataset size shares ONE validation
   set — the same one the full-data run uses.
2. The training subset of size N is the first N entries of ONE seeded permutation
   of the train pool ⇒ subsets are NESTED (10k ⊂ 30k ⊂ 100k ⊂ ...) and never
   touch the validation set.
3. ``FixedBudgetSampler`` draws a fixed number of examples per epoch by cycling
   through fresh random passes over the subset, so every dataset size gets the
   same number of optimizer steps per epoch (and hence the same LR schedule and
   total step budget) as the full-data run.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
from torch.utils.data import Sampler


def nested_train_subset(pool_indices: Sequence[int], target: int, seed: int) -> List[int]:
    """First ``target`` entries of the seeded permutation of ``pool_indices``.

    Deterministic in ``(pool_indices, seed)``; for a fixed pool and seed the
    result for a smaller ``target`` is a PREFIX of the result for a larger one.
    ``target`` is clamped to ``[1, len(pool_indices)]``.
    """
    n = len(pool_indices)
    if n == 0:
        raise ValueError("empty train pool")
    target = max(1, min(int(target), n))
    gen = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=gen)[:target].tolist()
    return [int(pool_indices[i]) for i in perm]


class FixedBudgetSampler(Sampler[int]):
    """Yield exactly ``num_samples`` indices in ``range(n)`` per epoch.

    Indices come from consecutive fresh random permutations of ``range(n)``
    (every example is seen once before any repeats, pass after pass), truncated
    to ``num_samples``. With ``num_samples == n`` this is an ordinary shuffle.
    """

    def __init__(self, n: int, num_samples: int, seed: int = 0):
        if n <= 0 or num_samples <= 0:
            raise ValueError(f"n and num_samples must be positive (got {n}, {num_samples})")
        self.n = int(n)
        self.num_samples = int(num_samples)
        self.generator = torch.Generator().manual_seed(int(seed))

    def __iter__(self):
        remaining = self.num_samples
        while remaining > 0:
            perm = torch.randperm(self.n, generator=self.generator)
            take = perm[:remaining].tolist()
            remaining -= len(take)
            yield from take

    def __len__(self) -> int:
        return self.num_samples
