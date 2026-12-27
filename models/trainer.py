"""
Trainer class for GaussianPatchTransformer with early stopping and batch training.
"""

import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Any, Optional, Callable, List
import logging


class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving.
    
    Args:
        patience: Number of epochs to wait for improvement before stopping
        min_delta: Minimum change to qualify as an improvement
        mode: 'min' for metrics that should decrease, 'max' for metrics that should increase
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min',
        restore_best_weights: bool = False,
        logger: Optional[Callable[[str], None]] = None
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        # restore_best_weights accepted for API compat but ignored
        
        self.best_score = None
        self.best_epoch = 0
        self.counter = 0
        self.should_stop = False
    
    def __call__(self, score: float, model: nn.Module, epoch: int) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current validation metric value
            model: Model (unused, kept for API compat)
            epoch: Current epoch number
            
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        improved = False
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:  # mode == 'max'
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        
        return self.should_stop


class Trainer:
    """
    Trainer class for GaussianPatchTransformer with early stopping support.
    
    Args:
        model: GaussianPatchTransformer model
        optimizer: Optimizer (if None, AdamW is used)
        scheduler: Learning rate scheduler (optional)
        device: Device to use (if None, auto-detected)
        loss_type: Type of loss ('mse', 'l1', 'smooth_l1')
        early_stopping: EarlyStopping instance (optional)
        save_dir: Directory to save checkpoints
        use_wandb: Whether to log to wandb
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        device: Optional[torch.device] = None,
        loss_type: str = 'mse',
        huber_delta: float = 1.0,
        blended_mse_lambda: float = 0.5,
        gradient_clip_norm: float = 0.0,
        early_stopping: Optional[EarlyStopping] = None,
        save_dir: Optional[str] = None,
        use_wandb: bool = False,
        logger: Optional[logging.Logger] = None,
        weighted_selection: str = "weighted_mae",
        save_last: bool = False,
    ):
        # save_last (opt-in, 2026-12-18): also write last_model.pth after EVERY epoch,
        # so a run killed by preemption resumes from its last finished epoch instead of
        # from the last validation improvement. Absent/False => no extra file.
        self.save_last = bool(save_last)
        # Per-example loss weights (opt-in training.loss_weight_file, 2026-12-17):
        # active only when the loaders yield a 5th batch element. The best
        # checkpoint / early stopping then follow the WEIGHTED validation MAE
        # (default; 'weighted_loss' = the weighted validation loss) — the value a
        # run with the equivalent example allocation would have selected on.
        if weighted_selection not in ("weighted_mae", "weighted_loss"):
            raise ValueError("weighted_selection must be weighted_mae|weighted_loss, "
                             f"got '{weighted_selection}'")
        self.weighted_selection = weighted_selection
        self.model = model
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self.model.to(self.device)
        
        self.optimizer = optimizer or torch.optim.AdamW(model.parameters(), lr=1e-4)
        self.scheduler = scheduler
        self.loss_type = loss_type
        self.huber_delta = huber_delta
        self.blended_mse_lambda = blended_mse_lambda
        self.gradient_clip_norm = gradient_clip_norm
        self.early_stopping = early_stopping
        self.save_dir = Path(save_dir) if save_dir else None
        self.use_wandb = use_wandb
        self.logger = logger
        # Training history
        self.history: Dict[str, List[float]] = {
            'train_loss': [],
            'train_mae': [],
            'train_mse': [],
            'val_loss': [],
            'val_mae': [],
            'val_mse': [],
            'learning_rate': []
        }
        
        self.current_epoch = 0
        self.best_val_mae = float('inf')
        self.best_val_metrics: Optional[Dict[str, float]] = None

    def _model_dtype(self) -> torch.dtype:
        """The model's parameter dtype (float32 unless model.double() was applied)."""
        return next(self.model.parameters()).dtype

    def _boundary_cast(self, neighborhood, point_features, targets):
        """Cast float inputs to the MODEL dtype at the model boundary.

        float64-data / float32-model (boundary-cast mode,
        plan_sphere_iso_f64_k4_2026-07-31): the batch arrives in the dataset
        dtype; the model computes in its own precision; ``targets`` keep the
        DATA dtype so the loss/metrics are computed at data precision (the
        prediction is up-cast back before the loss). When batch and model
        dtypes match (the default) every cast is a no-op.
        """
        mdt = self._model_dtype()
        if neighborhood.is_floating_point() and neighborhood.dtype != mdt:
            neighborhood = neighborhood.to(mdt)
        if point_features.is_floating_point() and point_features.dtype != mdt:
            point_features = point_features.to(mdt)
        return neighborhood, point_features, targets

    def train_batch(
        self,
        neighborhood: torch.Tensor,
        point_features: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Train on a single batch.
        
        Args:
            neighborhood: Neighbor features (batch, max_neighbors, entry_size)
            point_features: Point features (batch, point_feature_dim)
            targets: Target geodesic distances (batch,)
            valid_mask: Valid neighbor mask (batch, max_neighbors)
            
        Returns:
            Dictionary with loss and metrics
        """
        
        
        # Move to device
        neighborhood = neighborhood.to(self.device)
        point_features = point_features.to(self.device)
        targets = targets.to(self.device)
        valid_mask = valid_mask.to(self.device)
        neighborhood, point_features, targets = self._boundary_cast(
            neighborhood, point_features, targets)

        # Forward pass
        self.optimizer.zero_grad()
        predictions = self.model(neighborhood, point_features, valid_mask)
        if predictions.dtype != targets.dtype:
            predictions = predictions.to(targets.dtype)  # loss at DATA precision

        # Compute loss
        if weights is None:
            loss = self.model.get_loss(predictions, targets, loss_type=self.loss_type, huber_delta=self.huber_delta, blended_mse_lambda=self.blended_mse_lambda)
        else:
            from models.loss_weight_utils import weighted_loss
            loss = weighted_loss(predictions, targets, weights.to(self.device),
                                 loss_type=self.loss_type, huber_delta=self.huber_delta)
        
        # Backward pass
        loss.backward()
        if self.gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.gradient_clip_norm)
        self.optimizer.step()
        
        # Compute metrics
        with torch.no_grad():
            metrics = self.model.get_metrics(predictions, targets)
        
        return {
            'loss': loss.item(),
            'mae': metrics['mae'],
            'mse': metrics['mse'],
            'rmse': metrics['rmse'],
            'relative_error_pct': metrics['relative_error_pct']
        }
    
    def validate_batch(
        self,
        neighborhood: torch.Tensor,
        point_features: torch.Tensor,
        targets: torch.Tensor,
        valid_mask: torch.Tensor,
        weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """
        Validate on a single batch.
        
        Args:
            neighborhood: Neighbor features
            point_features: Point features
            targets: Target geodesic distances
            valid_mask: Valid neighbor mask
            
        Returns:
            Dictionary with loss and metrics
        """
        
        # Move to device
        neighborhood = neighborhood.to(self.device)
        point_features = point_features.to(self.device)
        targets = targets.to(self.device)
        valid_mask = valid_mask.to(self.device)
        neighborhood, point_features, targets = self._boundary_cast(
            neighborhood, point_features, targets)

        with torch.no_grad():
            predictions = self.model(neighborhood, point_features, valid_mask)
            if predictions.dtype != targets.dtype:
                predictions = predictions.to(targets.dtype)
            sums = None
            if weights is None:
                loss = self.model.get_loss(predictions, targets, loss_type=self.loss_type, huber_delta=self.huber_delta, blended_mse_lambda=self.blended_mse_lambda)
            else:
                from models.loss_weight_utils import weighted_loss, weighted_sums
                _w = weights.to(self.device)
                loss = weighted_loss(predictions, targets, _w,
                                     loss_type=self.loss_type, huber_delta=self.huber_delta)
                sums = weighted_sums(predictions, targets, _w,
                                     loss_type=self.loss_type, huber_delta=self.huber_delta)
            metrics = self.model.get_metrics(predictions, targets)
        
        out = {
            'loss': loss.item(),
            'mae': metrics['mae'],
            'mse': metrics['mse'],
            'rmse': metrics['rmse'],
            'relative_error_pct': metrics['relative_error_pct']
        }
        if sums is not None:
            out['_sums'] = sums
        return out
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        show_progress: bool = True
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary of average metrics
        """
        total_loss = 0.0
        total_mae = 0.0
        total_mse = 0.0
        total_rmse = 0.0
        total_rel_error = 0.0
        num_batches = 0
        
        iterator = tqdm(train_loader, desc="Training") if show_progress else train_loader
        self.model.train()
        for batch in iterator:
            # optional 5th element = per-example loss weights (loss_weight_file)
            batch_metrics = self.train_batch(*batch)
            
            total_loss += batch_metrics['loss']
            total_mae += batch_metrics['mae']
            total_mse += batch_metrics['mse']
            total_rmse += batch_metrics['rmse']
            total_rel_error += batch_metrics['relative_error_pct']
            num_batches += 1
            
            if show_progress:
                iterator.set_postfix({
                    'loss': f"{batch_metrics['loss']:.4f}",
                    'mae': f"{batch_metrics['mae']:.4f}",
                    'mse': f"{batch_metrics['mse']:.4f}"
                })
        
        return {
            'loss': total_loss / num_batches,
            'mae': total_mae / num_batches,
            'mse': total_mse / num_batches,
            'rmse': total_rmse / num_batches,
            'relative_error_pct': total_rel_error / num_batches
        }
    
    def validate_epoch(
        self,
        val_loader: DataLoader,
        show_progress: bool = True
    ) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Args:
            val_loader: Validation data loader
            show_progress: Whether to show progress bar
            
        Returns:
            Dictionary of average metrics
        """
        total_loss = 0.0
        total_mae = 0.0
        total_mse = 0.0
        total_rmse = 0.0
        total_rel_error = 0.0
        num_batches = 0

        self.model.eval()
        
        iterator = tqdm(val_loader, desc="Validation") if show_progress else val_loader
        self.model.eval()
        wsum = None
        for batch in iterator:
            batch_metrics = self.validate_batch(*batch)
            if '_sums' in batch_metrics:
                _s = batch_metrics.pop('_sums')
                wsum = _s if wsum is None else {k: wsum[k] + v for k, v in _s.items()}
            
            total_loss += batch_metrics['loss']
            total_mae += batch_metrics['mae']
            total_mse += batch_metrics['mse']
            total_rmse += batch_metrics['rmse']
            total_rel_error += batch_metrics['relative_error_pct']
            num_batches += 1
            
            if show_progress:
                iterator.set_postfix({
                    'loss': f"{batch_metrics['loss']:.4f}",
                    'mae': f"{batch_metrics['mae']:.4f}",
                    'mse': f"{batch_metrics['mse']:.4f}"
                })
        
        out = {
            'loss': total_loss / num_batches,
            'mae': total_mae / num_batches,
            'mse': total_mse / num_batches,
            'rmse': total_rmse / num_batches,
            'relative_error_pct': total_rel_error / num_batches
        }
        if wsum is not None:
            # Exact weighted means over the whole validation set (float64 sums):
            #   wmae  = sum(w |e|) / sum(w)      wloss = sum(w l) / N
            out['wmae'] = wsum['w_abs_sum'] / wsum['w_sum']
            out['wloss'] = wsum['w_loss_sum'] / wsum['n']
        return out

    def _selection_value(self, val_metrics: Dict[str, float]) -> float:
        """Validation value that selects the best checkpoint and drives early stopping:
        the validation MAE, or — with per-example loss weights — its weighted form."""
        if 'wmae' in val_metrics:
            return (val_metrics['wloss'] if self.weighted_selection == "weighted_loss"
                    else val_metrics['wmae'])
        return val_metrics['mae']
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_epochs: int,
        show_progress: bool = True,
        verbose: bool = True,
        start_epoch: int = 0,
    ) -> Dict[str, List[float]]:
        """
        Full training loop with early stopping.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Maximum number of epochs
            show_progress: Whether to show progress bars
            verbose: Whether to print epoch summaries
            start_epoch: First epoch index (used when resuming from a checkpoint)

        Returns:
            Training history dictionary
        """
        if self.use_wandb:
            try:
                import wandb
                wandb.watch(self.model, log='all')
            except ImportError:
                self.use_wandb = False

        for epoch in range(start_epoch, num_epochs):
            self.current_epoch = epoch
            
            if verbose:
                if self.logger:
                    self.logger.info(f"\n{'='*60}")
                    self.logger.info(f"[Training] Epoch {epoch + 1}/{num_epochs}")
                    self.logger.info(f"{'='*60}")
                else:
                    print(f"\n{'='*60}")
                    print(f"[Training] Epoch {epoch + 1}/{num_epochs}")
                    print(f"{'='*60}")
            
            # Train (phase wall times are measured for the training-time table of the
            # experiments report, 2026-12-25; logged, kept in `history`, sent to W&B)
            _t0 = time.perf_counter()
            train_metrics = self.train_epoch(train_loader, show_progress)
            _t1 = time.perf_counter()
            
            # Validate
            val_metrics = self.validate_epoch(val_loader, show_progress)
            _t2 = time.perf_counter()
            train_time_s, val_time_s = _t1 - _t0, _t2 - _t1
            self.history.setdefault('train_time_s', []).append(train_time_s)
            self.history.setdefault('val_time_s', []).append(val_time_s)
            
            # Update learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.scheduler:
                self.scheduler.step()
            
            # Record history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_mae'].append(train_metrics['mae'])
            self.history['train_mse'].append(train_metrics['mse'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_mae'].append(val_metrics['mae'])
            self.history['val_mse'].append(val_metrics['mse'])
            self.history['learning_rate'].append(current_lr)
            if 'wmae' in val_metrics:
                self.history.setdefault('val_wmae', []).append(val_metrics['wmae'])
                self.history.setdefault('val_wloss', []).append(val_metrics['wloss'])
                self.history.setdefault('val_select', []).append(self._selection_value(val_metrics))
                _msg = (f" Val (weighted) - MAE: {val_metrics['wmae']:.6f}, "
                        f"Loss: {val_metrics['wloss']:.6e}  [selection: {self.weighted_selection}]")
                if self.logger:
                    self.logger.info(_msg)
                elif verbose:
                    print(_msg)
            
            if verbose:
                if self.logger:
                    self.logger.info(f"\n[Training] EPOCH {epoch + 1} Train - Loss: {train_metrics['loss']:.4f}, MAE: {train_metrics['mae']:.4f}, MSE: {train_metrics['mse']:.4f}, Rel Error: {train_metrics['relative_error_pct']:.2f}%")
                    self.logger.info(f" Val   - Loss: {val_metrics['loss']:.4f}, MAE: {val_metrics['mae']:.4f}, MSE: {val_metrics['mse']:.4f}, Rel Error: {val_metrics['relative_error_pct']:.2f}%")
                    self.logger.info(f" Time  - train: {train_time_s:.1f}s, val: {val_time_s:.1f}s, epoch: {train_time_s + val_time_s:.1f}s")
                else:
                    print(f"\n[Training] EPOCH {epoch + 1} Train - Loss: {train_metrics['loss']:.4f}, MAE: {train_metrics['mae']:.4f}, MSE: {train_metrics['mse']:.4f}, Rel Error: {train_metrics['relative_error_pct']:.2f}%")
                    print(f"Val   - Loss: {val_metrics['loss']:.4f}, MAE: {val_metrics['mae']:.4f}, MSE: {val_metrics['mse']:.4f}, Rel Error: {val_metrics['relative_error_pct']:.2f}%")
                    print(f"Time  - train: {train_time_s:.1f}s, val: {val_time_s:.1f}s, epoch: {train_time_s + val_time_s:.1f}s")
            
            # Learnable geodesic-PE scale (geo_pe_scale, 2026-07-25): track its value
            _geo_pe = getattr(self.model, "geo_center_pos_embed", None)
            _geo_pe_scale = (float(_geo_pe.scale_value)
                             if _geo_pe is not None
                             and getattr(_geo_pe, "learnable_scale", False)
                             else None)
            if _geo_pe_scale is not None and self.logger:
                self.logger.info(f" geo_pe_scale (learned): {_geo_pe_scale:.4f}")

            # Log to wandb
            if self.use_wandb:
                import wandb
                wandb.log({
                    'epoch': epoch,
                    'train/loss': train_metrics['loss'],
                    'train/mae': train_metrics['mae'],
                    'train/mse': train_metrics['mse'],
                    'train/relative_error_pct': train_metrics['relative_error_pct'],
                    'val/loss': val_metrics['loss'],
                    'val/mae': val_metrics['mae'],
                    'val/mse': val_metrics['mse'],
                    'val/relative_error_pct': val_metrics['relative_error_pct'],
                    'learning_rate': current_lr,
                    'time/train_s': train_time_s,
                    'time/val_s': val_time_s,
                    'time/epoch_s': train_time_s + val_time_s,
                    **({'geo_pe_scale': _geo_pe_scale}
                       if _geo_pe_scale is not None else {}),
                    **({'val/weighted_mae': val_metrics['wmae'],
                        'val/weighted_loss': val_metrics['wloss']}
                       if 'wmae' in val_metrics else {}),
                })
            
            # Save best model (tracked by validation MAE; with per-example loss
            # weights by the weighted validation value, see _selection_value)
            _sel = self._selection_value(val_metrics)
            if _sel < self.best_val_mae:
                self.best_val_mae = _sel
                self.best_val_metrics = dict(val_metrics)
                if self.save_dir:
                    self._save_checkpoint('best_model.pth', epoch, val_metrics)
                    if verbose:
                        if self.logger:
                            self.logger.info(f"✓ Saved best model (val MAE: {self.best_val_mae:.6f}, val MSE: {val_metrics['mse']:.6f})")
                        else:
                            print(f"✓ Saved best model (val MAE: {self.best_val_mae:.6f}, val MSE: {val_metrics['mse']:.6f})")

            # Last finished epoch (opt-in save_last): the restart point after a kill
            if self.save_last and self.save_dir:
                self._save_checkpoint(self.LAST_CHECKPOINT, epoch, val_metrics)
            
            # Early stopping check
            if self.early_stopping:
                should_stop = self.early_stopping(_sel, self.model, epoch)
                if should_stop:
                    if verbose:
                        if self.logger:
                            self.logger.info(f"\nEarly stopping triggered at epoch {epoch + 1}.")
                            self.logger.info(f"  Best epoch: {self.early_stopping.best_epoch + 1}")
                            self.logger.info(f"  Best val MAE: {self.early_stopping.best_score:.4f}")
                        else:
                            print(f"\nEarly stopping triggered at epoch {epoch + 1}.")
                            print(f"  Best epoch: {self.early_stopping.best_epoch + 1}")
                            print(f"  Best val MAE: {self.early_stopping.best_score:.4f}")
                    break
        
        if verbose:
            if self.logger:
                self.logger.info(f"\n{'='*60}")
                self.logger.info(f"Training complete! Best validation MAE: {self.best_val_mae:.6f}")
                if self.best_val_metrics:
                    self.logger.info(f"  Best val MSE: {self.best_val_metrics['mse']:.6f}, RMSE: {self.best_val_metrics['rmse']:.6f}, Rel Error: {self.best_val_metrics.get('relative_error_pct', 0):.2f}%")
                self.logger.info(f"{'='*60}")
            else:
                print(f"\n{'='*60}")
                print(f"Training complete! Best validation MAE: {self.best_val_mae:.6f}")
                if self.best_val_metrics:
                    print(f"  Best val MSE: {self.best_val_metrics['mse']:.6f}, RMSE: {self.best_val_metrics['rmse']:.6f}, Rel Error: {self.best_val_metrics.get('relative_error_pct', 0):.2f}%")
                print(f"{'='*60}")
        
        return self.history
    
    def _save_checkpoint(self, filename: str, epoch: int, metrics: Dict[str, float]) -> None:
        """Save a checkpoint."""
        if self.save_dir:
            self.save_dir.mkdir(parents=True, exist_ok=True)
            save_path = self.save_dir / filename
            ckpt = {
                'epoch': epoch,
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'metrics': metrics,
                'history': self.history,
                'best_val_mae': self.best_val_mae,
                'best_val_metrics': self.best_val_metrics,
            }
            if self.scheduler is not None:
                ckpt['scheduler_state_dict'] = self.scheduler.state_dict()
            # Write to a side file, then rename: a kill in the middle of the write must
            # not leave a truncated checkpoint under the real name.
            tmp_path = save_path.with_name(save_path.name + '.tmp')
            torch.save(ckpt, tmp_path)
            os.replace(tmp_path, save_path)

    LAST_CHECKPOINT = 'last_model.pth'
    BEST_CHECKPOINT = 'best_model.pth'

    @classmethod
    def resume_checkpoint_path(cls, save_dir, use_last: bool = False) -> Path:
        """The checkpoint a resumed run starts from.

        ``best_model.pth`` unless ``use_last`` (the run writes ``last_model.pth``) AND a
        readable ``last_model.pth`` exists whose epoch is not older than the best one's.
        A last checkpoint that cannot be read falls back to the best one.
        """
        save_dir = Path(save_dir)
        best, last = save_dir / cls.BEST_CHECKPOINT, save_dir / cls.LAST_CHECKPOINT
        if not (use_last and last.exists()):
            return best
        try:
            last_epoch = torch.load(last, map_location='cpu', weights_only=False).get('epoch', -1)
        except Exception:
            return best
        if not best.exists():
            return last
        best_epoch = torch.load(best, map_location='cpu', weights_only=False).get('epoch', -1)
        return last if last_epoch >= best_epoch else best
    
    def load_checkpoint(self, checkpoint_path: str) -> Dict[str, Any]:
        """
        Load a checkpoint and restore full trainer state for resuming training.

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            Checkpoint dictionary
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.current_epoch = checkpoint.get('epoch', 0)
        self.history = checkpoint.get('history', self.history)
        # Restore best metrics so we do not over-write a better checkpoint
        self.best_val_mae = checkpoint.get('best_val_mae', checkpoint.get('metrics', {}).get('mae', float('inf')))
        self.best_val_metrics = checkpoint.get('best_val_metrics', checkpoint.get('metrics', None))
        # Restore scheduler state if present
        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            try:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            except (KeyError, ValueError) as e:
                print(f"Warning: could not restore scheduler state ({e}). Scheduler will start fresh.")
        return checkpoint
    
    def predict(
        self,
        dataloader: DataLoader,
        show_progress: bool = True
    ) -> torch.Tensor:
        """
        Generate predictions for a dataloader.
        
        Args:
            dataloader: DataLoader to predict on
            show_progress: Whether to show progress bar
            
        Returns:
            Tensor of predictions
        """
        self.model.eval()
        predictions = []
        
        iterator = tqdm(dataloader, desc="Predicting") if show_progress else dataloader
        
        with torch.no_grad():
            for neighborhood, point_features, targets, valid_mask, *_ in iterator:
                neighborhood = neighborhood.to(self.device)
                point_features = point_features.to(self.device)
                valid_mask = valid_mask.to(self.device)
                neighborhood, point_features, _ = self._boundary_cast(
                    neighborhood, point_features, targets)

                preds = self.model(neighborhood, point_features, valid_mask)
                predictions.append(preds.cpu())
        
        return torch.cat(predictions, dim=0)
