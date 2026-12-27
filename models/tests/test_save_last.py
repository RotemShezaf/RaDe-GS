"""save_last (opt-in, 2026-12-18): a last_model.pth after every epoch, and the choice of
the checkpoint a resumed run starts from. Absent flag => nothing new on disk."""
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


def _fit(tmp_path, save_last, epochs=3):
    t = Trainer(model=_model(), device=torch.device('cpu'), save_dir=str(tmp_path), save_last=save_last)
    t.fit(_loader(), _loader(), num_epochs=epochs, show_progress=False, verbose=False)
    return t


def test_absent_flag_writes_no_last_checkpoint(tmp_path):
    _fit(tmp_path, save_last=False)
    assert (tmp_path / 'best_model.pth').exists()
    assert not (tmp_path / 'last_model.pth').exists()
    assert not list(tmp_path.glob('*.tmp'))


def test_last_checkpoint_is_the_last_epoch_and_carries_the_full_state(tmp_path):
    t = _fit(tmp_path, save_last=True, epochs=3)
    ck = torch.load(tmp_path / 'last_model.pth', map_location='cpu', weights_only=False)
    assert ck['epoch'] == 2
    assert len(ck['history']['val_mae']) == 3                  # early-stopping counter is rebuilt from it
    assert ck['best_val_mae'] == t.best_val_mae                # a resumed run cannot overwrite a better best
    assert not list(tmp_path.glob('*.tmp'))


def _write(path, epoch):
    torch.save({'epoch': epoch}, path)


def test_resume_prefers_the_newer_last_checkpoint(tmp_path):
    _write(tmp_path / 'best_model.pth', 4)
    _write(tmp_path / 'last_model.pth', 9)
    assert Trainer.resume_checkpoint_path(tmp_path, use_last=True).name == 'last_model.pth'
    # without the flag a last_model.pth left by some other run is never used
    assert Trainer.resume_checkpoint_path(tmp_path, use_last=False).name == 'best_model.pth'


def test_resume_falls_back_to_best(tmp_path):
    _write(tmp_path / 'best_model.pth', 9)
    assert Trainer.resume_checkpoint_path(tmp_path, use_last=True).name == 'best_model.pth'   # no last
    _write(tmp_path / 'last_model.pth', 4)                                                     # older last
    assert Trainer.resume_checkpoint_path(tmp_path, use_last=True).name == 'best_model.pth'
    (tmp_path / 'last_model.pth').write_bytes(b'truncated')                                    # unreadable last
    assert Trainer.resume_checkpoint_path(tmp_path, use_last=True).name == 'best_model.pth'


def test_resumed_trainer_continues_from_the_last_epoch(tmp_path):
    _fit(tmp_path, save_last=True, epochs=3)
    t = Trainer(model=_model(), device=torch.device('cpu'), save_dir=str(tmp_path), save_last=True)
    t.load_checkpoint(str(Trainer.resume_checkpoint_path(tmp_path, use_last=True)))
    assert t.current_epoch == 2
    t.fit(_loader(), _loader(), num_epochs=5, show_progress=False, verbose=False, start_epoch=3)
    assert torch.load(tmp_path / 'last_model.pth', map_location='cpu', weights_only=False)['epoch'] == 4
