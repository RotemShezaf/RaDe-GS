"""
Training script for GaussianPatchTransformer

Trains the GaussianPatchTransformer model on Gaussian patch data
for geodesic distance prediction.

Usage:
    # Minimal – only CLI args
    python models/train_gaussian_patch_transformer.py \
        --dataset_config DataSets/configs/polynomial/saddle_all.yaml --ring 2

    # With training config file
    python models/train_gaussian_patch_transformer.py \
        --train_config models/configs/default_train.yaml \
        --dataset_config DataSets/configs/polynomial/saddle_all.yaml --ring 2

    # Override any value from CLI
    python models/train_gaussian_patch_transformer.py \
        --train_config models/configs/default_train.yaml \
        --dataset_config DataSets/configs/polynomial/saddle_all.yaml \
        --ring 3 --batch_size 64 --use_wandb
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
import logging
import yaml
import sys

sys.path.append(str(Path(__file__).parent))
sys.path.append(str(Path(__file__).parent.parent))

from args import parse_train_args, args_to_dict
from const import build_transforms
from GaussianPatchTransformer import create_gaussian_patch_transformer
from deep_accurate_solver import SOLVER_CONFIG_KEYS  # DeepAccurateSolver knobs (2026-09-18)
from trainer import Trainer, EarlyStopping
from utils import resolve_geo_pe_scale
from DataSets.gaussian_dataset import (
    GaussianPatchDataset,
    GaussianPatchSubsetDataset,
    CombinedGaussianPatchDataset,
)


# ───────────────────────────── helpers ───────────────────────────────

def setup_logger(log_file: str = None) -> logging.Logger:
    """Create a logger that writes to console and optionally to a file."""
    logger = logging.getLogger("train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler
    if log_file:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="a")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    return logger


def collate_fn(batch):
    """Collate (neighborhood, point_features, target, valid_mask) tuples."""
    neighborhoods = torch.stack([item[0] for item in batch])
    point_features = torch.stack([item[1] for item in batch])
    targets = torch.stack([item[2] for item in batch])
    valid_masks = torch.stack([item[3] for item in batch])
    if len(batch[0]) > 4:
        # per-example loss weights (opt-in training.loss_weight_file, 2026-12-17)
        weights = torch.stack([item[4] for item in batch])
        return neighborhoods, point_features, targets, valid_masks, weights
    return neighborhoods, point_features, targets, valid_masks


def create_dataloaders(args, dataset_config):
    """
    Create train / val DataLoaders from dataset config.

    Returns:
        (train_loader, val_loader)
    """
    attributes = dataset_config.get("attributes", ["xyz"])
    # Exclude internal-only attributes (prefixed with _) from model features;
    # these are kept in the data on disk and handled separately by the dataset.
    attributes = [a for a in attributes if not a.startswith('_')]
    mask_constant = dataset_config.get("mask_constant", -10.0)

    dataset_class_name = dataset_config.get("dataset_class", "GaussianPatchDataset")
    _DATASET_CLASSES = {
        "GaussianPatchDataset": GaussianPatchDataset,
        "GaussianPatchSubsetDataset": GaussianPatchSubsetDataset,
        "CombinedGaussianPatchDataset": CombinedGaussianPatchDataset,
    }

    # Dataset-size-sweep protocol (2026-11-16, plan_sphere_icml_experiments Q43-Q45;
    # opt-in, absent ⇒ unchanged): split train/val on the FULL dataset first (one
    # shared val set == the full-data run's), then take max_examples as a NESTED
    # prefix of a seeded permutation of the TRAIN pool. See models/sweep_data_utils.py.
    fixed_val = bool(getattr(args, "fixed_val_split", False))
    wants_subset = getattr(args, "max_examples", None) is not None or \
                   getattr(args, "subset_fraction", None) is not None

    # Auto-upgrade to subset class when max_examples / subset_fraction is set
    # (legacy path: subset FIRST, then split — not used with fixed_val_split).
    need_subset = wants_subset and not fixed_val
    if need_subset and dataset_class_name == "GaussianPatchDataset":
        dataset_class_name = "GaussianPatchSubsetDataset"

    if dataset_class_name not in _DATASET_CLASSES:
        raise ValueError(
            f"Unknown dataset_class '{dataset_class_name}' in config. "
            f"Supported: {list(_DATASET_CLASSES)}"
        )
    DatasetClass = _DATASET_CLASSES[dataset_class_name]

    # GaussianPatchDataset / Subset uses 'config_path'; Combined uses 'config'
    config_kwarg = "config" if DatasetClass is CombinedGaussianPatchDataset else "config_path"

    # Build data augmentation transform from args.transforms
    transform = build_transforms(
        getattr(args, "transforms", None),
        attributes=attributes,
        mask_constant=mask_constant,
    )

    # Extra kwargs for GaussianPatchSubsetDataset
    subset_kwargs = {}
    if DatasetClass is GaussianPatchSubsetDataset:
        if getattr(args, "max_examples", None) is not None:
            subset_kwargs["max_examples"] = args.max_examples
        if getattr(args, "subset_fraction", None) is not None:
            subset_kwargs["subset_fraction"] = args.subset_fraction
        subset_kwargs["subset_seed"] = getattr(args, "subset_seed", 42)

    dataset = DatasetClass(
        **{config_kwarg: args.dataset_config},
        attributes=attributes,
        ring=args.ring,
        use_r1_min=args.use_r1_min,
        transform=transform,
        **subset_kwargs,
    )

    # ── Per-example loss weights (opt-in training.loss_weight_file, 2026-12-17) ──
    # One float64 weight per dataset row. The FULL dataset is wrapped before any
    # subsetting / splitting, so a weight always follows its row.
    loss_weights = None
    _lw_file = getattr(args, "loss_weight_file", None)
    if _lw_file:
        if DatasetClass is GaussianPatchSubsetDataset:
            raise ValueError("loss_weight_file is not supported with GaussianPatchSubsetDataset "
                             "(it re-orders rows internally); use a Combined / plain dataset")
        from models.loss_weight_utils import (PER_EXAMPLE_LOSSES, RowWeightedDataset,
                                              load_loss_weights)
        if args.loss_type not in PER_EXAMPLE_LOSSES:
            raise ValueError(f"loss_weight_file needs loss_type in {PER_EXAMPLE_LOSSES}, "
                             f"got '{args.loss_type}'")
        loss_weights = load_loss_weights(_lw_file, len(dataset))
        dataset = RowWeightedDataset(dataset, loss_weights)
        print(f"loss_weight_file: {_lw_file} ({len(loss_weights):,} weights, "
              f"mean {float(loss_weights.mean()):.6f}, min {float(loss_weights.min()):.3e}, "
              f"max {float(loss_weights.max()):.3e})")

    # ── Post-creation subsetting for datasets that don't support it natively ──
    # GaussianPatchSubsetDataset handles subsetting internally.
    # For other dataset classes (e.g. CombinedGaussianPatchDataset), we apply
    # a torch.utils.data.Subset wrapper after creation.
    if need_subset and DatasetClass is not GaussianPatchSubsetDataset:
        full_len = len(dataset)
        max_ex = getattr(args, "max_examples", None)
        frac = getattr(args, "subset_fraction", None)
        if max_ex is not None:
            target_len = min(max_ex, full_len)
        elif frac is not None:
            target_len = max(1, int(full_len * frac))
        else:
            target_len = full_len

        if target_len < full_len:
            subset_seed = getattr(args, "subset_seed", 42)
            gen = torch.Generator().manual_seed(subset_seed)
            indices = torch.randperm(full_len, generator=gen)[:target_len].sort()[0]
            dataset = torch.utils.data.Subset(dataset, indices.tolist())
            print(
                f"Subset: kept {target_len:,} / {full_len:,} examples "
                f"({target_len / full_len:.1%}, seed={subset_seed})"
            )

    total = len(dataset)
    train_size = int(total * args.train_split)
    val_size = total - train_size

    generator = torch.Generator().manual_seed(args.seed)
    train_ds, val_ds = torch.utils.data.random_split(
        dataset, [train_size, val_size], generator=generator
    )

    train_pool_size = len(train_ds)
    if fixed_val:
        if DatasetClass is GaussianPatchSubsetDataset:
            raise ValueError("fixed_val_split is not supported with GaussianPatchSubsetDataset")
        from models.sweep_data_utils import nested_train_subset
        pool = list(train_ds.indices)
        max_ex = getattr(args, "max_examples", None)
        frac = getattr(args, "subset_fraction", None)
        if max_ex is not None:
            target = max_ex
        elif frac is not None:
            target = max(1, int(len(pool) * frac))
        else:
            target = len(pool)
        subset_seed = getattr(args, "subset_seed", 42)
        if subset_seed is None:
            subset_seed = 42
        chosen = nested_train_subset(pool, target, subset_seed)
        train_ds = torch.utils.data.Subset(dataset, chosen)
        print(
            f"fixed_val_split: val = {len(val_ds):,} (shared, seed={args.seed}); "
            f"train = {len(train_ds):,} / {len(pool):,} pool examples "
            f"(nested prefix, subset_seed={subset_seed})"
        )

    # Build a deterministic-only val dataset so val metrics are not polluted by
    # stochastic transforms (SparseContextDropout, augmentation).
    # Loaded EAGER (lazy_loading=False): the patch files live on NFS, and mmap
    # validation issued a random-access network read per __getitem__ — the
    # "disk call" cost that dominates when several jobs share a node's NFS
    # bandwidth. Eager loads the ring once (sequential read) into RAM, after
    # which every val fetch is a pure in-memory index. Cost is one extra ring
    # copy in RAM (train already holds one); fine on the large-RAM GPU nodes.
    # Only applied when there is no post-split subsetting (otherwise val_ds.indices
    # refer to a Subset view, not the full dataset).
    _STOCHASTIC_TRANSFORM_NAMES = {
        'SparseContextDropout',
        'GaussianPatchRandomRotation',
        'GaussianPatchSurfacePerturb',
        'GeodesicNoiseAugmentation',
    }
    if not need_subset:
        _transforms_cfg = getattr(args, 'transforms', None) or []
        _val_transforms_cfg = [
            t for t in _transforms_cfg
            if t.get('name') not in _STOCHASTIC_TRANSFORM_NAMES
        ]
        val_transform = build_transforms(
            _val_transforms_cfg or None, attributes=attributes, mask_constant=mask_constant
        )
        print(
            f"\nVal dataset: stochastic transforms removed "
            f"({[t['name'] for t in _transforms_cfg if t.get('name') in _STOCHASTIC_TRANSFORM_NAMES]}), "
            f"lazy_loading=False (eager, in-RAM — no per-item NFS reads)"
        )
        val_dataset = DatasetClass(
            **{config_kwarg: args.dataset_config},
            attributes=attributes,
            ring=args.ring,
            use_r1_min=args.use_r1_min,
            transform=val_transform,
            lazy_loading=False,
        )
        if loss_weights is not None:
            val_dataset = RowWeightedDataset(val_dataset, loss_weights)
        val_ds = torch.utils.data.Subset(val_dataset, val_ds.indices)

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        # Avoid re-forking workers at every epoch; each fork would re-trigger
        # COW page-breaking on the large eager-loaded tensors and balloon RSS.
        persistent_workers=args.num_workers > 0,
        # Modest prefetch reduces RAM pressure compared to PyTorch's default (2).
        prefetch_factor=2 if args.num_workers > 0 else None,
    )

    # Fixed per-epoch example budget (opt-in, 2026-11-16): every epoch draws
    # `epoch_train_examples` training examples (-1 = the FULL train-pool size) by
    # cycling fresh shuffled passes over train_ds, so a small subset gets the same
    # number of optimizer steps per epoch as the full-data run.
    epoch_examples = getattr(args, "epoch_train_examples", None)
    if epoch_examples is not None:
        from models.sweep_data_utils import FixedBudgetSampler
        epoch_examples = int(epoch_examples)
        if epoch_examples < 0:
            epoch_examples = train_pool_size
        sampler = FixedBudgetSampler(len(train_ds), epoch_examples, seed=args.seed)
        print(f"epoch_train_examples: {epoch_examples:,} per epoch "
              f"({epoch_examples / len(train_ds):.2f} passes over {len(train_ds):,} examples)")
        train_loader = DataLoader(train_ds, sampler=sampler, **loader_kwargs)
    else:
        train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=True, **loader_kwargs)

    return train_loader, val_loader


# ──────────────────────────── main ────────────────────────────────────

def main():
    args = parse_train_args()

    # ── Logger ────────────────────────────────────────────────────────
    logger = setup_logger(args.log_file)

    # ── Device ────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # ── Dataset config ────────────────────────────────────────────────
    if args.dataset_config is None:
        raise ValueError("--dataset_config is required")

    with open(args.dataset_config, "r") as f:
        dataset_config = yaml.safe_load(f)

    attributes = dataset_config.get("attributes", ["xyz"])
    attributes = [a for a in attributes if not a.startswith('_')]
    use_mahalanobis = dataset_config.get("use_mahalanobis", False)
    method = "mahalanobis" if use_mahalanobis else "euclidean"
    # MODEL cap (transformer seq-len). Task 3: model_ring_size_mapping (opt-in) sizes
    # the model to the reduced neighbour count; absent ⇒ the saved ring_size_mapping.
    _model_map = dataset_config.get("model_ring_size_mapping")
    if _model_map and method in _model_map and args.ring in _model_map[method]:
        max_neighbors = _model_map[method][args.ring]
    else:
        max_neighbors = dataset_config["ring_size_mapping"][method][args.ring]

    # geo_pe_scale resolution (2026-07-25, sphere_iso track): YAML model.geo_pe_scale
    # accepts a number, 'max_neighbors' (the SAVED per-ring cap — patch_max_neighbors,
    # NOT the model cap) or 'learnable' (softplus scalar, init = the resolved
    # 'max_neighbors' preset). Absent key ⇒ 1.0 ⇒ byte-identical old behavior.
    # Shared with inference: ModelHandler.load_model calls the SAME
    # resolve_geo_pe_scale on the training YAML it's given, so a checkpoint
    # trained with a preset re-resolves consistently instead of crashing on
    # the raw string (there is no separate "companion YAML" — inference reuses
    # this exact train_config file via --train_config).
    _raw_scale = getattr(args, "geo_pe_scale", None)
    geo_pe_scale, geo_pe_scale_learnable = resolve_geo_pe_scale(
        _raw_scale, dataset_config, args.ring, method)
    args.geo_pe_scale_preset = _raw_scale if isinstance(_raw_scale, str) else None
    args.geo_pe_scale = geo_pe_scale
    args.geo_pe_scale_learnable = geo_pe_scale_learnable

    # ── Pipeline precision (2026-07-31, plan_sphere_iso_f64_k4) ───────
    # data_dtype: the dataset config 'dtype' key (float32 unless it opts in).
    # compute_dtype: model precision — model config 'compute_dtype' if set,
    # else follows data_dtype. float64-data + float32-compute = boundary-cast
    # mode (the Trainer casts inputs at the model boundary and computes the
    # loss in the data dtype). float32-data + float64-compute is rejected —
    # it cannot add precision and would only slow training.
    from DataSets.utils.config_utils import resolve_dtype
    data_dtype = resolve_dtype(dataset_config)
    compute_dtype = getattr(args, "compute_dtype", None) or data_dtype
    if compute_dtype not in ("float32", "float64"):
        raise ValueError(f"compute_dtype must be float32|float64, got {compute_dtype}")
    if compute_dtype == "float64" and data_dtype == "float32":
        raise ValueError(
            "compute_dtype: float64 with a float32 dataset adds no precision "
            "(labels/features are already float32); set the dataset config "
            "'dtype: float64' first")
    args.data_dtype = data_dtype
    args.compute_dtype = compute_dtype

    # Resolve point_attributes
    point_attributes = args.point_attributes  # None | [] | list-of-strings

    logger.info(f"\nDataset configuration:")
    logger.info(f"  Config:          {args.dataset_config}")
    logger.info(f"  Attributes:      {attributes}")
    logger.info(f"  Point attrs:     {point_attributes}")
    logger.info(f"  Ring:            {args.ring}")
    logger.info(f"  Max neighbors:   {max_neighbors}")
    transforms_cfg = getattr(args, "transforms", None)
    logger.info(f"  Transforms:      {transforms_cfg if transforms_cfg else 'none'}")
    if getattr(args, "max_examples", None):
        logger.info(f"  Max examples:    {args.max_examples:,}")
    elif getattr(args, "subset_fraction", None):
        logger.info(f"  Subset fraction: {args.subset_fraction}")

    # ── Data loaders ──────────────────────────────────────────────────
    logger.info("\nCreating dataloaders...")
    train_loader, val_loader = create_dataloaders(args, dataset_config)
    logger.info(f"  Train batches: {len(train_loader)}")
    logger.info(f"  Val batches:   {len(val_loader)}")

    # ── Model ─────────────────────────────────────────────────────────
    logger.info("\nCreating model...")
    model = create_gaussian_patch_transformer(
        attributes=attributes,
        point_attributes=point_attributes,
        max_neighbors=max_neighbors,
        embed_dim=args.embed_dim,
        encoder_depth=args.encoder_depth,
        num_heads=args.num_heads,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        attn_dropout=args.attn_dropout,
        drop_path_rate=args.drop_path_rate,
        pool=args.pool,
        pos_encoding_type=args.pos_encoding_type,
        encoder_type=args.encoder_type,
        attention_type=args.attention_type,
        decoder_depth=args.decoder_depth,
        use_cls_token=args.use_cls_token,
        sort_by=getattr(args, "sort_by", None),
        geo_center_mode=getattr(args, "geo_center_mode", "zero"),
        h_embedding=getattr(args, "h_embedding", None) or "none",
        formulation=getattr(args, "formulation", None) or "full",
        uc_bound=getattr(args, "uc_bound", None),
        geo_pe_scale=args.geo_pe_scale,
        geo_pe_scale_learnable=args.geo_pe_scale_learnable,
        # Architecture family + DeepAccurateSolver knobs (2026-09-18,
        # plan_deep_accurate_solver). 'transformer' (default) ⇒ the factory drops
        # the solver_* keys via its signature filter; 'deep_solver' ⇒ the
        # transformer knobs above are ignored by DeepAccurateSolver.from_config.
        architecture=getattr(args, "architecture", None) or "transformer",
        **{k: getattr(args, k, None) for k in SOLVER_CONFIG_KEYS},
    )
    logger.info(f"  Architecture:    {getattr(args, 'architecture', None) or 'transformer'}")
    if args.geo_pe_scale != 1.0 or args.geo_pe_scale_learnable:
        logger.info(f"  geo_pe_scale:    {args.geo_pe_scale:g}"
                    f"{' (learnable init)' if args.geo_pe_scale_learnable else ''}"
                    f"{f' [preset {args.geo_pe_scale_preset}]' if args.geo_pe_scale_preset else ''}")
    # Cast the model to the compute precision BEFORE the optimizer is built so
    # AdamW state tensors match the parameter dtype. float32 (the default) is
    # a no-op; the Trainer handles the float64-data/float32-model boundary.
    if args.compute_dtype == "float64":
        model = model.double()
    if args.data_dtype != "float32" or args.compute_dtype != "float32":
        logger.info(f"  data_dtype:      {args.data_dtype}")
        logger.info(f"  compute_dtype:   {args.compute_dtype}"
                    + ("  (boundary-cast mode: float64 data, float32 model)"
                       if args.compute_dtype == "float32" and args.data_dtype == "float64"
                       else ""))
    model.print_model_info()

    # ── Optional warm start from another run's weights (opt-in, 2026-12-01) ──
    # training.init_from: <checkpoint>. Loads the model weights ONLY (fresh optimizer,
    # schedule and epoch counter) — used for the fine-tune PREVIEW of the h-embedding
    # arms, which start from the trained no-embedding model
    # (plan_haber_h_embedding_correction_2026-12-01, step E-8). Only parameters that
    # the source run cannot have (the zero-initialised h-embedding) may be missing.
    init_from = getattr(args, "init_from", None)
    if init_from:
        _ck = torch.load(init_from, map_location="cpu")
        _sd = _ck.get("model_state_dict", _ck.get("state_dict", _ck))
        _sd = {k: (v.to(next(model.parameters()).dtype)
                   if torch.is_tensor(v) and v.is_floating_point() else v)
               for k, v in _sd.items()}
        _res = model.load_state_dict(_sd, strict=False)
        _bad = [k for k in _res.missing_keys if not k.startswith("h_embed.")]
        if _bad or _res.unexpected_keys:
            raise ValueError(f"init_from={init_from}: incompatible checkpoint "
                             f"(missing {_bad}, unexpected {list(_res.unexpected_keys)})")
        logger.info(f"  init_from:       {init_from} "
                    f"({len(_sd)} tensors loaded; new: {sorted(_res.missing_keys)})")

    # ── Optimizer & scheduler ─────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    warmup_epochs = getattr(args, "warmup_epochs", 0) or 0
    cosine_epochs = max(1, args.num_epochs - warmup_epochs)
    cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cosine_epochs,
        eta_min=args.min_learning_rate,
    )
    if warmup_epochs > 0:
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = cosine_scheduler

    # ── Early stopping (no weight restore – just track best) ──────────
    early_stopping = None
    if args.early_stopping:
        early_stopping = EarlyStopping(
            patience=args.patience,
            min_delta=args.min_delta,
            mode="min",
            restore_best_weights=False,
        )

    # ── W&B ───────────────────────────────────────────────────────────
    if args.use_wandb:
        import wandb
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=args_to_dict(args),       # save full training args
        )

    # ── Trainer ───────────────────────────────────────────────────────
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        loss_type=args.loss_type,
        huber_delta=getattr(args, 'huber_delta', 1.0),
        blended_mse_lambda=getattr(args, 'blended_mse_lambda', 0.5),
        gradient_clip_norm=getattr(args, 'gradient_clip_norm', 0.0),
        early_stopping=early_stopping,
        save_dir=args.save_dir,
        use_wandb=args.use_wandb,
        logger=logger,
        weighted_selection=getattr(args, "loss_weight_selection", None) or "weighted_mae",
        save_last=bool(getattr(args, "save_last", False)),
    )

    # ── Resume from checkpoint ────────────────────────────────────────
    start_epoch = 0
    if getattr(args, "resume", False):
        # best_model.pth, or (opt-in --save_last) the newer last_model.pth
        ckpt_path = Trainer.resume_checkpoint_path(
            args.save_dir, use_last=bool(getattr(args, "save_last", False)))
        if ckpt_path.exists():
            logger.info(f"\nResuming training from checkpoint: {ckpt_path}")
            checkpoint = trainer.load_checkpoint(str(ckpt_path))
            start_epoch = trainer.current_epoch + 1
            logger.info(f"  Resumed from epoch {trainer.current_epoch + 1}")
            logger.info(f"  Best val MAE so far: {trainer.best_val_mae:.6f}")

            # ── Rebuild LR scheduler so cosine T_max covers only the
            # remaining epochs.  load_checkpoint restored the optimizer LR
            # (eta_min from the previous run) and the OLD scheduler state,
            # which had a smaller T_max — leaving it in place causes
            # CosineAnnealingLR to oscillate the LR back up toward base_lr
            # past its old T_max (PyTorch does not clamp).  We rebuild the
            # scheduler from scratch with a fresh T_max, anchored to the
            # current optimizer LR as the new base_lr.
            remaining_epochs = max(1, args.num_epochs - start_epoch)
            # Use resume_learning_rate if provided (Phase 2 warm restart),
            # otherwise fall back to the LR saved in the checkpoint.
            resume_lr = getattr(args, "resume_learning_rate", None)
            current_lr = resume_lr if resume_lr is not None else float(optimizer.param_groups[0]['lr'])
            for g in optimizer.param_groups:
                g['lr'] = current_lr
                g['initial_lr'] = current_lr
            new_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=remaining_epochs,
                eta_min=args.min_learning_rate,
            )
            scheduler = new_cosine
            trainer.scheduler = new_cosine
            logger.info(
                f"  Rebuilt scheduler: CosineAnnealingLR T_max={remaining_epochs}, "
                f"base_lr={current_lr:.2e}, eta_min={args.min_learning_rate:.2e}"
                + (" [resume_learning_rate override]" if resume_lr is not None else " [from checkpoint]")
            )

            # Restore early-stopping counter from history if available
            if early_stopping is not None and trainer.history.get("val_mae"):
                # with per-example loss weights the selection value is the weighted one
                val_maes = trainer.history.get("val_select") or trainer.history["val_mae"]
                best_mae = min(val_maes)
                early_stopping.best_score = best_mae
                early_stopping.best_epoch = val_maes.index(best_mae)
                # Approximate counter from epochs since last improvement
                last_improvement = max(
                    i for i, v in enumerate(val_maes) if v <= best_mae + early_stopping.min_delta
                )
                early_stopping.counter = len(val_maes) - 1 - last_improvement
                logger.info(
                    f"  Early-stopping counter restored: {early_stopping.counter}/{args.patience}"
                )
        else:
            logger.warning(
                f"--resume requested but no checkpoint found at {ckpt_path}. "
                "Starting from scratch."
            )

    # ── Train ─────────────────────────────────────────────────────────
    if start_epoch >= args.num_epochs:
        logger.info(
            f"\nCheckpoint epoch ({start_epoch}) >= num_epochs ({args.num_epochs}). "
            "Nothing to train – increase --num_epochs to continue."
        )
    else:
        logger.info(f"\nStarting training from epoch {start_epoch + 1}/{args.num_epochs}...")
        history = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            num_epochs=args.num_epochs,
            start_epoch=start_epoch,
        )

    if args.use_wandb:
        import wandb
        wandb.finish()


if __name__ == "__main__":
    main()
