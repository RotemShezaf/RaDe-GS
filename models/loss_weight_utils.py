"""Per-example loss weights (opt-in ``training.loss_weight_file``, 2026-12-17).

plan_experiment_run_E1_E3_2026-12-17, experiment E2(c): uniform sampling with the loss
weight h^-4 of Eldad Haber's write-up, instead of allocating the examples in proportion
to V^2. The weight file holds ONE float64 value per dataset row (dataset order, after any
``row_subset``), normalised to a dataset mean of 1 so that the loss scale — and with it
the learning rate — stays that of the allocation it stands for.

    loss = (1 / B) * sum_i  w_i * l_i        accumulated in float64

No per-batch normalisation: with mean-1 weights the batch loss is an unbiased estimate of
the allocated loss, whatever else is in the batch.

Absent key => nothing here is used and training is byte-identical.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset

PER_EXAMPLE_LOSSES = ("mse", "l1", "smooth_l1", "huber")


def load_loss_weights(path: str, n_rows: int) -> torch.Tensor:
    """Load and validate a weight file: (n_rows,) float64, finite, > 0."""
    w = np.load(path)
    if w.ndim != 1 or len(w) != n_rows:
        raise ValueError(f"loss_weight_file {path}: shape {w.shape}, expected ({n_rows},) "
                         "= one weight per dataset row")
    if w.dtype != np.float64:
        raise ValueError(f"loss_weight_file {path}: dtype {w.dtype}, expected float64")
    if not np.isfinite(w).all() or not (w > 0).all():
        raise ValueError(f"loss_weight_file {path}: weights must be finite and > 0")
    return torch.from_numpy(w)


class RowWeightedDataset(Dataset):
    """Wrap a patch dataset so every item carries its row's loss weight (5th element).

    Wrap the FULL dataset before any subset / train-val split: ``Subset`` and
    ``random_split`` index through this wrapper, so a weight always follows its row.
    """

    def __init__(self, base: Dataset, weights: torch.Tensor):
        if len(weights) != len(base):
            raise ValueError(f"{len(weights)} weights for {len(base)} examples")
        self.base = base
        self.weights = weights

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, idx):
        return (*self.base[idx], self.weights[idx])

    def __getattr__(self, name):          # dataset attributes (attributes, ring, ...)
        if name in ("base", "weights"):
            raise AttributeError(name)
        return getattr(self.base, name)


def per_example_loss(predictions: torch.Tensor, targets: torch.Tensor,
                     loss_type: str = "mse", huber_delta: float = 1.0) -> torch.Tensor:
    """(B,) per-example loss, the unreduced form of ``model.get_loss``."""
    if targets.dim() == 1:
        targets = targets.unsqueeze(1)
    F = torch.nn.functional
    if loss_type == "mse":
        per = (predictions - targets) ** 2
    elif loss_type == "l1":
        per = (predictions - targets).abs()
    elif loss_type == "smooth_l1":
        per = F.smooth_l1_loss(predictions, targets, reduction="none")
    elif loss_type == "huber":
        per = F.huber_loss(predictions, targets, delta=huber_delta, reduction="none")
    else:
        raise ValueError(f"loss weights are implemented for {PER_EXAMPLE_LOSSES}, "
                         f"not loss_type='{loss_type}'")
    return per.reshape(per.shape[0], -1).mean(dim=1)


def weighted_loss(predictions: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor,
                  loss_type: str = "mse", huber_delta: float = 1.0) -> torch.Tensor:
    """mean_i(w_i * l_i) over the batch, accumulated in float64."""
    per = per_example_loss(predictions, targets, loss_type, huber_delta).double()
    return (weights.double() * per).sum() / per.shape[0]


def weighted_sums(predictions: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor,
                  loss_type: str = "mse", huber_delta: float = 1.0) -> Dict[str, float]:
    """Float64 sums of one batch, for exact epoch-level weighted metrics."""
    if targets.dim() == 1:
        targets = targets.unsqueeze(1)
    w = weights.double()
    err = (predictions.double() - targets.double()).abs().reshape(len(w), -1).mean(dim=1)
    per = per_example_loss(predictions, targets, loss_type, huber_delta).double()
    return {"n": float(len(w)), "w_sum": float(w.sum()),
            "w_abs_sum": float((w * err).sum()), "w_loss_sum": float((w * per).sum())}
