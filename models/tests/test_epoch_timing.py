"""Epoch phase timing (2026-12-25): the Trainer records the wall time of the training and the
validation phase of every epoch (`history['train_time_s']`, `history['val_time_s']`) and logs
them; the training-time table of the experiments report is built from these numbers."""
import logging
import os
import sys
import torch
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from trainer import Trainer
from GaussianPatchTransformer import GaussianPatchTransformer


def _model():
    return GaussianPatchTransformer(attributes=['xyz', 'opacity'], point_attributes=['xyz'],
                                    embed_dim=32, encoder_depth=1, num_heads=4, mlp_ratio=2.0,
                                    max_neighbors=16, dropout=0.0)


def _loader(n=16):
    g = torch.Generator().manual_seed(0)
    mask = torch.ones(n, 16, dtype=torch.bool)
    ds = TensorDataset(torch.randn(n, 16, 5, generator=g), torch.randn(n, 4, generator=g),
                       torch.rand(n, generator=g), mask)
    return DataLoader(ds, batch_size=8)


def test_history_has_one_positive_time_per_epoch_and_phase(tmp_path):
    t = Trainer(model=_model(), device=torch.device('cpu'), save_dir=str(tmp_path))
    h = t.fit(_loader(), _loader(), num_epochs=3, show_progress=False, verbose=False)
    assert len(h['train_time_s']) == 3 and len(h['val_time_s']) == 3
    assert all(x > 0 for x in h['train_time_s']) and all(x > 0 for x in h['val_time_s'])


def test_time_line_is_logged(tmp_path, caplog):
    logger = logging.getLogger('test_epoch_timing')
    logger.setLevel(logging.INFO)
    t = Trainer(model=_model(), device=torch.device('cpu'), save_dir=str(tmp_path), logger=logger)
    with caplog.at_level(logging.INFO, logger='test_epoch_timing'):
        t.fit(_loader(), _loader(), num_epochs=1, show_progress=False, verbose=True)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().lstrip().startswith('Time  - train:')]
    assert len(lines) == 1 and 'val:' in lines[0] and 'epoch:' in lines[0]
