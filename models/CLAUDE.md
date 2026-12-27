# models/ — GaussianPatchTransformer Training

Trains a Transformer to predict the geodesic distance from a source to a target Gaussian, given the target's neighborhood (ring-k Gaussians with known geodesic distances from the source).

## Current Best Configuration

```
models/configs/combined_polynomial_ring3.yaml          ← main active config
models/configs/new_data_4_sources/combined_polynomial_ring3.yaml   ← 4-source variant
```

Key hyperparameters from current configs:
- `embed_dim: 128`, `encoder_depth: 4`, `num_heads: 8`
- `encoder_type: linear` (MLP encoder, not Conv1d)
- `pool: max`, `pos_encoding_type: index`
- `loss_type: blended_mse` (check `models/GaussianPatchTransformer.py` for exact formula)
- `ring: 3`, `dataset: new_data_4_sources`
- Checkpoints: `./checkpoints/down_sample_dataset/new_data_4_sources/combined_polynomial_ring3/`

---

## Architecture

```
Input: neighborhood (max_neighbors, feature_dim), point_features (feature_dim), valid_mask (max_neighbors,)
  │
  ├─ Encode neighbors → neighbor_tokens (batch, max_neighbors, embed_dim)
  │   encoder_type: "linear" → MLP (Linear + LayerNorm + GELU)
  │   encoder_type: "conv"   → Conv1d PointNet (GroupNorm + LeakyReLU)  [older]
  │   encoder_type: "residual" → MLP with skip connection
  │
  ├─ Sort neighbors by Euclidean distance from target point
  ├─ Prepend learnable CLS token
  ├─ Apply positional encoding (index/spatial/relative_bias)
  │
  ▼
[CLS, neighbor_1, …, neighbor_N]  (sorted by distance)
  │
  ▼
Transformer Encoder (encoder_depth blocks, num_heads, embed_dim)
  │
  ├─ Extract CLS output
  ├─ Pool neighbor features (max / mean / max_mean)
  │
  ▼
Prediction Head (MLP) → geodesic distance (scalar)
```

### Positional Encoding Options
| Type | Description | Requires |
|------|-------------|----------|
| `index` | Sinusoidal on sorted neighbor order | Nothing extra |
| `spatial` | Sinusoidal on relative 3D XYZ | `xyz` in attributes |
| `relative_bias` | Per-head learnable bias at each layer | `xyz` in attributes |
| `none` | No PE (permutation-invariant set; optional segment marker) | Nothing extra |
| `geodesic_center` | Sort by + sinusoidal PE of the per-neighbor **geodesic-from-center** column (mesh track) | `geodesic_center` in attributes |

**`geodesic_center` PE (2026-06-30):** sets `sort_by=geodesic` (sort neighbors by
the `geodesic_center` column) and adds a 1-D sinusoidal encoding of that scalar
(`GeodesicScalarEncoding` in `utils.py`). The `geodesic_center` column is **zeroed
before the neighbor encoder whenever it is present** (2026-07-01: made unconditional,
was gated on `pos_encoding_type==geodesic_center`) so it drives sort + PE ONLY — never
a learned feature, in ANY `pos_encoding_type` (incl. `none`). This enables a clean
**`none`-PE ablation on the SAME geodesic-culled data** (test
`test_none_pe_zeroes_geodesic_center_column`). A separate `sort_by` arg
`{euclidean (default), geodesic, none}` controls the in-model neighbor sort
(auto = `geodesic` for this PE). Requires patches generated with
`use_geodesic_neighbors: true` (see DataSets/CLAUDE.md). Strictly opt-in.
Plan/report: `plans/{plan,report}_local_geodesic_neighbors_2026-06-30.md`.

**CLS/point-token PE rule (2026-07-14, `_prefix_pe`):** every PE-adding branch
(`index`/`spatial`/`geodesic_center`) treats the special prefix tokens uniformly:
**no point token → CLS PE = 0** (fixes `index` silently adding `pe[0]` to the CLS);
**point token present → point PE = 0 and CLS gets a learned `cls_pos` vector**
(created only when both a CLS and a point token exist). Active configs have
`point_attributes: []` ⇒ CLS PE = 0, byte-identical to before. Tests:
`models/tests/test_cls_pe_rule.py`. Plan/report: `plans/{plan,report}_pipeline_bias_fixes_2026-07-14.md`.

**`tosca_mm_clrf_81_tight` models (2026-07-01):** 4 configs
`combined_tosca_mm_clrf_81_tight_{geo_ring3,geo_ring4,geo_ring3_2layer,none_ring4}.yaml`
(geodesic_center PE + `none` ablation; caps 60/80/46; warmup 10, lr 2e-4, patience 20).
Scripts: `scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/`. Report:
`plans/report_clrf81_geodesic_pe_2026-06-30.md`.

### compute_dtype (2026-07-31, sphere_iso_f64_k4 track)

`model.compute_dtype` (also `--compute_dtype` CLI) sets the MODEL's precision,
decoupled from the dataset's `dtype` (see DataSets/CLAUDE.md → "Pipeline float
precision"). Absent ⇒ follows the dataset dtype. Modes:
- **`float64`** (only valid on a `dtype: float64` dataset): `model.double()` runs
  BEFORE the optimizer is built — true end-to-end f64. **12.4× slower** on the
  gipdeep GPUs (A40/A6000/L40S/3090 are 1/32–1/64 FP64;
  `scripts/sphere_mesh/iso_f64_k4/benchmark_dtype.py`,
  `plans/benchmark_dtype_f64_k4_2026-07-31.json`).
- **`float32` on a float64 dataset = BOUNDARY-CAST mode (~free, 1.01×)**: the
  Trainer's `_boundary_cast` casts inputs to the model dtype at the model boundary
  and casts predictions back, so the loss/metrics run at DATA (f64) precision.
- `float64` compute on a `float32` dataset is REJECTED (adds no precision).
Inference needs no flag: `ModelHandler.load_model` reads the CHECKPOINT WEIGHTS'
dtype and doubles the module BEFORE `load_state_dict` (else `copy_` silently
downcasts a f64-trained model); `predict()` boundary-casts and returns the input
dtype. Tests: `models/tests/test_dtype_training.py`,
`geodesic_propagation/tests/test_dtype_inference.py`.

### geo_pe_scale (2026-07-26, sphere_iso track)

`model.geo_pe_scale` multiplies the LOAD-NORMALIZED `geodesic_center` scalar inside
`GeodesicScalarEncoding.forward` BEFORE the sinusoid (sort/features/labels/loss
untouched). Values: float | `max_neighbors` (resolves to the SAVED per-ring cap =
`patch_max_neighbors`, NOT the model cap) | `learnable` (softplus-positive scalar,
init = resolved preset, logged during training). **Absent ⇒ 1.0 ⇒ byte-identical.**
Resolution in `train_gaussian_patch_transformer.py`; the RESOLVED numeric is saved
to the checkpoint companion YAML so ModelHandler/FM inference mirror it
automatically (conflicting manual override raises). CLS/prefix-PE rule unchanged
(neighbor tokens only). Tests: `models/tests/test_geo_pe_scale.py` (11).

**Dataset-side factor (`geo_center_norm_scale`, D6, 2026-08-01):** when the DATASET
config sets `geo_center_norm_scale` (the loader multiplies the `geodesic_center`
column by the factor at Stage-2 normalization, at DATA precision — see
DataSets/CLAUDE.md), `resolve_geo_pe_scale` resolves the `max_neighbors`/`learnable`
presets to **1.0** (learnable keeps learnability, init 1 — trains around 1 instead
of around the cap) and RAISES on an explicit numeric `geo_pe_scale ≠ 1`
(double-scaling guard; numeric 1.0 is allowed since checkpoint companion configs
store the resolved numeric). Effective PE input is identical —
`enc(scale=1)(x·cap) == enc(scale=cap)(x)` bitwise; the point is running the ×cap
product in f64 BEFORE the `_f32c` boundary cast. Used by the
`sphere_iso_mm_80_f64_k4` configs. Tests:
`models/tests/test_geo_center_norm_scale_model.py` (8).

**`sphere_iso_log` models (2026-08-05):** four ring-4 configs under
`models/configs/sphere/mesh_multilevel_iso_log/` (one per allocation variant
`uniform/k1/k2/k4` — the allocation-power study,
plan_sphere_iso_log16_2026-08-04). **`encoder_depth: 2`** is the only
architecture delta; `compute_dtype: float32` boundary-cast on the f64 datasets,
`geo_pe_scale: learnable` (init resolves to 1.0 via the dataset-side factor),
seq-len 1 CLS + 60 (model cap), hyperparams = the f64_k4 recipe. The datasets
differ only in `proportional_power` (0/1/2/4) and use `num_sources: 1`.

### Attention Types
- `standard` — Vanilla multi-head (default, current best)
- `geodesic` — Graph-based geodesic distance score (NeurIPS 2022 approach)
- `split` / `split_enc_dec` — Split embedding (attribute/geodesic tokens interleaved) — experimental

---

## DeepAccurateSolver — `model.architecture: deep_solver` (2026-09-18)

A SECOND model family: a replication of the neural local solver of Huberman, Bracha,
Kimmel, *Deep Accurate Solver for the Geodesic Problem* (arXiv:2602.22275v1 §4.1 /
Fig. 3 / Table 4; PDF at `geodesic_propagation/2602.22275v1.pdf`). File:
`models/deep_accurate_solver.py`. Plan/report:
`plans/{plan,report}_deep_accurate_solver_2026-09-18.md`. Diagram:
`models/DeepAccurateSolver_architecture.png` (`python models/generate_architecture_diagrams.py deep_solver`).

```
Input rows [attributes…, u]  (B, N, attr_dim+1)          point_features: IGNORED
  │  drop the geodesic_center column (sort/cull helper) → (B, N, 4) = paper v_i = (x, y, z, u)
  ▼
Shared-weight residual MLP, applied to every neighbour row (Fig. 3 "MLP"):
  Linear(4→128)+LeakyReLU(0.2) → Pres(128)×2 → Linear(128→256)+LeakyReLU(0.2) → Pres(256)×2 → Linear(256→512)
  Pres ("point residual block") = Linear → act → Linear → ⊕ skip → act
  ▼
Masked per-feature MAX pooling over the valid neighbours → (B, 512)      [0 valid neighbours → zeros]
  ▼
Regression head Linear(512→1024)+LReLU(0.001) → 512 → 256 → Linear(256→1)   (raw output, no Softplus)
```
**1,676,161 parameters** (4-dim input; asserted by the tests). No attention, no CLS,
no positional encoding, no neighbour sort — a permutation-invariant set model. Same
`forward(neighborhood, point_features, valid_mask, return_embeddings)` contract and the
same `get_loss` / `get_metrics` as the transformer (`loss_type: mse` = paper Eq. 11).
Init = PyTorch default. Normalization pipeline UNCHANGED (repo Stage-1/2 +
`GaussianPatchCanonicalRotate`), so the architecture is the only delta vs the transformer.

**Selecting it:** `model.architecture: deep_solver` in the training YAML (or
`--architecture deep_solver`). Absent / `transformer` ⇒ byte-identical old behaviour.
The factory `create_gaussian_patch_transformer` routes on this key, so the Trainer,
`ModelHandler`, `FastMarchingPropagator`, `run_eval_propagation.py` and
`evaluate_model_vs_gt.py` work unchanged; transformer knobs (`embed_dim`, `num_heads`,
`pos_encoding_type`, `geo_pe_scale`, …) are ignored by the solver.

**Knobs (`solver_*`, all optional — Table 4 of the paper):**

| Key | Default (Model 1) | Notes |
|---|---|---|
| `solver_preset` | `model1` | `model2` avg-pool · `model3` slope 0.001 · `model4` ReLU · `model5` no skip + ReLU · `lpk` no skip + ReLU + latent 1024 (Lichtenstein et al. baseline) |
| `solver_residual` | `true` | Pres skip connections; explicit flags override the preset |
| `solver_activation` / `solver_negative_slope` | `leaky_relu` / `0.2` | encoder activation; the head is always LeakyReLU(`solver_head_negative_slope` = 0.001) |
| `solver_pool` | `max` | `avg` = Model 2 |
| `solver_stage_widths` / `solver_blocks_per_stage` / `solver_latent_dim` | `[128, 256]` / `2` / `512` | Fig. 3 encoder |
| `solver_head_dims` | `[1024, 512, 256]` | Fig. 3 head |

**Inference / checkpoints:** Trainer checkpoints carry no config. `ModelHandler`
recognises the solver's state-dict layout (`encoder.stages.*` + `head.*`), infers the
STRUCTURE (input width, stage widths, latent, head) from tensor shapes, takes the
non-structural preset flags (residual / activation / slope / pool leave no parameter
footprint) from the training YAML, resolves `attributes` from the YAML's
`dataset_config` and VALIDATES them against the input width (mismatch raises).
Without any YAML it assumes Model 1 + `["xyz"]` (warning). f64 checkpoints load in f64
(same rule as the transformer). `return_embeddings=True` adds the paper's §7 / Fig. 16
diagnostics: `pooled` latent, `latent_nonzero` (sparsity) and `argmax_share` (per-neighbour
share of the max-pool arg-max — the "attention map").

**Configs (prepared 2026-09-18, NOT launched):**
`models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_{uniform,k1,k2,k4}_deep_ring4[_f32c].yaml`
— the same four iso_log datasets as the `geo_ring4` transformers (ring 4, model cap 60,
CanonicalRotate + SparseContextDropout `use_r1_min`), bare name = FULL-f64 model, `_f32c`
= boundary-cast f32; MLP-tuned recipe (AdamW lr 1e-3, batch 1024, 200 epochs, no warmup,
cosine → 1e-6, wd 1e-4, clip 1.0, patience 30, MSE, seed 42).
Launch: `bash scripts/sphere_mesh/iso_log/train/train_geo_ring4_tmux.sh --variant k1 --model deep_ring4_f32c`.
Paper-faithful FM (no floors on the solver output): `run_eval_propagation.py --no_floor`
(geodesic_propagation/CLAUDE.md). Tests: `models/tests/test_deep_accurate_solver.py`
(seed-repeatable via `SOLVER_TEST_SEED`), `geodesic_propagation/tests/test_deep_solver_inference.py`.

### Dataset-size-sweep data protocol (opt-in, 2026-11-16)

Two trainer keys (`dataset.fixed_val_split`, `dataset.epoch_train_examples`; CLI
`--fixed_val_split`, `--epoch_train_examples N`), helpers in `models/sweep_data_utils.py`,
tests `models/tests/test_sweep_data_utils.py` (15). **Absent ⇒ byte-identical.**
- `fixed_val_split: true` — the train/val split is taken on the FULL dataset first (same
  split as a full-data run ⇒ ONE shared, deterministic-transform val set), then
  `max_examples` / `subset_fraction` selects a **nested** prefix of a `subset_seed`
  permutation of the TRAIN pool (10k ⊂ 30k ⊂ …). Without the flag `max_examples` keeps
  its legacy meaning (subset first, then split; val keeps the stochastic transforms).
- `epoch_train_examples: N` (−1 = the full train-pool size) — every epoch draws N examples
  by cycling fresh shuffled passes over the training set (`FixedBudgetSampler`), so every
  dataset size gets the same optimizer steps per epoch, LR schedule and early-stopping clock.
Used by `scripts/sphere_mesh/iso_log/sweep/` (W&B sweep `sphere-iso-log-k4-datasize`);
see `plans/plan_sphere_icml_experiments_2026-11-16.md`.

**Ring-3 Huberman configs (2026-11-16):**
`combined_sphere_iso_log_mm_80_{uniform,k4}_deep_ring3_f32c.yaml` — the paper's 3-ring
support (model cap 35). First-wave Huberman trainings (uniform/k4 × ring 3/4, `_f32c`)
launched 2026-11-16 via `scripts/sphere_mesh/iso_log/train/train_and_eval_chain.sh`.

---

### Preemption-safe training: `--save_last` (opt-in, 2026-12-18)

`infrastructure.save_last: true` / `--save_last` writes `last_model.pth` after EVERY epoch
(the best checkpoint is still written only on a validation improvement). All checkpoint
writes are atomic (`<name>.tmp` then `os.replace`). With `--resume`, the run restarts from
the NEWER of `last_model.pth` / `best_model.pth` (`Trainer.resume_checkpoint_path`); without
`--save_last` it restarts from the best one, as before. **Absent ⇒ unchanged.** Why: on a
preempted allocation a training that has stopped improving loses every epoch since its best
one at each restart (E2a restarted three times from epoch 78, 2026-12-18). `--resume` rebuilds
the cosine schedule over the REMAINING epochs from the checkpoint's learning rate, so a resumed
run is not identical to an uninterrupted one. Tests: `models/tests/test_save_last.py` (5).

### Keys of the experiment plan E2 / E3 (opt-in, 2026-12-17)

Full table and caveats: `scripts/sphere_mesh/iso_log/plan/README.md`. Absent ⇒ unchanged.
- `training.loss_weight_file` (+ `loss_weight_selection`): one float64 weight per dataset row,
  loss = mean of weight × per-example loss (`models/loss_weight_utils.py`). With weights the
  best checkpoint is selected by the WEIGHTED validation MAE, so `best_val_mae` of such a run
  is not comparable with other runs.
- `model.uc_bound: C` with `formulation: fmm_correction`: u_C = C·tanh(raw / C).
- `model.formulation: additive_factorization`: u = ‖x − x₀‖ + u₁, u₁ in and u₁ out (needs the
  `src_euclid` attribute; one source per example).
- Dataset side: `row_subset`, `sidecar_columns` (DataSets side, same README).
Result (2026-12-21): only the weighted loss on uniform data is worth keeping; see
`plans/report_experiment_run_E1_E3_2026-12-17.md`.

---

## Key Classes (`GaussianPatchTransformer.py`)

- `GaussianPatchTransformer` — Main model (2018 lines, all variants)
- `GaussianPatchSplitTransformer` — Split-embedding encoder-only variant
- `GeodesicEncoderDecoderTransformer` — Encoder-decoder with geodesic attention
- `DeepAccurateSolver` (`deep_accurate_solver.py`) — residual point-MLP + max-pool local solver (paper replication, `architecture: deep_solver`; see the section above)

---

## Training

```bash
# Train with a YAML config
python models/train_gaussian_patch_transformer.py \
    --train_config models/configs/new_data_4_sources/combined_polynomial_ring3.yaml

# Override specific args
python models/train_gaussian_patch_transformer.py \
    --train_config models/configs/new_data_4_sources/combined_polynomial_ring3.yaml \
    --learning_rate 3e-4 --num_epochs 200

# On SLURM GPU node
bash scripts/polynomial/new_data_4_sources/train_model/train_combined_polynomial.sh
```

Three config layers (later overrides earlier):
1. Built-in defaults in `args.py`
2. YAML config file
3. CLI arguments

---

## Model Config Structure

```yaml
dataset:
  dataset_config: DataSets/configs/polynomial/new_data_4_sources/combined_polynomial_all.yaml
  ring: 3
  train_split: 0.8
  use_r1_min: true                  # SparseContextDropout uses ring-1 min as threshold
  transforms:
    - name: GaussianPatchCanonicalRotate   # PCA-align neighborhood
    - name: SparseContextDropout
      min_valid: 1
      max_valid_ratio: 1.00
      p: 0.5
      p_dropout: 0.8
      max_dropout_ratio: 1.00

model:
  # architecture: deep_solver      # optional (2026-09-18): DeepAccurateSolver instead of the transformer
  embed_dim: 128
  encoder_depth: 4
  num_heads: 8
  encoder_type: linear
  pool: max
  pos_encoding_type: index
  point_attributes: []              # [] = no separate point token (point = CLS only)

training:
  num_epochs: 150
  batch_size: 512
  learning_rate: 6.0e-4
  loss_type: blended_mse

infrastructure:
  save_dir: ./checkpoints/…        # ← checkpoint location
  num_workers: 6
  
logging:
  use_wandb: true
  wandb_project: gaussian-patch-transformer
```

---

## Checkpoint Format

Each checkpoint contains:
- Model weights (`state_dict`)
- Training config (attributes, ring, dataset config path, transforms)
- `mask_constant` — must match dataset config at inference

The companion YAML (`<save_dir>/config.yaml`) is read automatically by `ModelHandler` and `create_propagator()` — so `dataset_config` and `ring` can be resolved without manual passing.

---

## Loss Functions

| Type | Description |
|------|-------------|
| `mse` | Mean squared error |
| `l1` | L1 loss |
| `smooth_l1` | Smooth L1 |
| `log_mse` | Log-space MSE (penalizes relative error equally) |
| `blended_mse` | MSE blended with another term (check code for current formula; `blended_mse_lambda` controls weight) — note: may not be actively used in newest experiments |

## Metrics

MAE, RMSE, `relative_error_pct`, `max_error` — reported on validation set each epoch.

---

## GaussianPatchCanonicalRotate

PCA-aligns the neighborhood: computes principal axes of the k-NN point cloud, rotates so PC1=X, PC2=Y, PC3=Z. This removes arbitrary frame orientation and makes the model rotation-invariant in the learned-PCA sense.

---

## Transforms Available (`const.py`)

| Name | Description |
|------|-------------|
| `GaussianPatchCanonicalRotate` | PCA axis alignment |
| `GaussianPatchRandomRotation` | Random SO(3) rotation (augmentation) |
| `SparseContextDropout` | Neighbor dropout (standard + sparse-context modes) |
| `GaussianPatchSurfacePerturb` | Isotropic/normal-guided XYZ perturbation |
| `GeodesicNoiseAugmentation` | Simulate min_input prediction error |

---

## Deprecated Model Variants

- `models/configs/combined_polynomial_ring2*.yaml` — Ring-2 configs (ring-3 performs better)
- `models/configs/geodesic_attention/` — Geodesic attention configs (experimental, not current focus)
- `models/configs/split_enc_dec/` — Split encoder-decoder configs (experimental)
- `models/configs/outlier_filtering/` — Old outlier experiments

---

## Evaluating a Trained Model

```bash
# Per-point model vs GT (bypass FM — tests model intrinsic accuracy)
python geodesic_propagation/evaluate_model_vs_gt.py \
    --train_config models/configs/combined_polynomial_ring3.yaml

# Full FM propagation + GT comparison
python -m geodesic_propagation.evaluate_geodesic \
    --model_path checkpoints/…/best_model.pth \
    --gaussian_output TrainData/…/output \
    --source_indices 0
```
