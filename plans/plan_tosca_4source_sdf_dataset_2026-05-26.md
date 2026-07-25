# Plan: TOSCA 4-Source SDF Dataset, Distributed Generation, and SDF-Feature Model

---

## Metadata

| field          | value |
|----------------|-------|
| author         | Claude (agent session) |
| created        | 2026-05-26 |
| status         | APPROVED — awaiting implementation |
| workspace      | `/home/rotem.shezaf/RaDe-GS` |
| runtime env    | conda `geo_splat` |
| conda python   | `/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python` |
| GPU            | `srun --nodelist=gipdeep10 --gres=gpu:1` for training |

---

## TL;DR

Three phases to go from current TOSCA pipeline (xyz-only, subdivide) to a 4-source SDF-feature model trained on 600k+ examples per animal:

1. **Source lists, dataset configs, model config, scripts** — create all YAML/txt/sh files for the SDF variant without modifying any existing file.
2. **Code fix** — add `filename` param to `load_sdf_values()`, propagate `sdf_ply_filename` from config, add SDF-inf neighbor masking in `create_train_example()`.
3. **Distributed execution** — parallel generation (one srun per animal, auto-detect nodes), comprehensive per-shape validation writing JSON+PDF reports, auto-launch training when all shapes pass.

---

## Decisions (from Q&A)

| Question | Decision |
|----------|----------|
| SDF PLY filename | Configurable: new `sdf_ply_filename` YAML field; `load_sdf_values()` gets `filename` param defaulting to `centers_sdf.ply` (backward compat); new configs set `centers_sdf_mode_a_k2_rec.ply` explicitly |
| `num_iterations` / `num_train_points` | `num_iterations: 1000`, `num_train_points: 150` → 600k examples per animal |
| Ring-1 KNN | `n_neighbors: 10`, `adaptive_k_boost: 4` → ring-1 k ∈ [10, 14]; `adaptive_target_ring: 3`, `adaptive_target_neighbors: 128` |
| SDF inf-neighbor masking | Mask the **entire** neighbor row (all features + geodesic → `mask_constant`); center point SDF=inf is allowed |
| Source list scope | Create new `tosca_XXX_ncc_3d_sdf.txt` files per animal listing only the 16 paths that have valid `centers_sdf_mode_a_k2_rec.ply`; existing files unchanged |
| Config location | `DataSets/configs/tosca/subdivide/` with `_sdf` suffix on all new files |
| Node selection | Auto-detect via `snode`; round-robin dispatch |
| Validation | Comprehensive: existence + shape + SDF masking + neighbor counts + distribution stats; one srun per shape; reports in `reports/tosca_patches_sdf_validation/` |
| Validation jobs | Separate srun per shape after all generation completes |
| Training trigger | Auto-launch after all validation reports pass |
| Training LR | `learning_rate: 6e-4`, `warmup_epochs: 20`, `min_learning_rate: 3e-6`, `num_epochs: 200`, cosine annealing |

---

## Valid Shapes for SDF Dataset

Shapes confirmed to have `centers_sdf_mode_a_k2_rec.ply` (16 paths, 8 animals, NO gorilla):

| Animal   | Paths |
|----------|-------|
| cat      | cat0/sweep_u17, cat0/sweep_u16, cat2/sweep_u20 |
| centaur  | centaur0/sweep_u8, centaur0/sweep_u17, centaur5/sweep_u14, centaur5/sweep_u19 |
| david    | david0/sweep_u17 |
| dog      | dog0/sweep_u15, dog0/sweep_u17 |
| horse    | horse0/sweep_u8, horse10/sweep_u14 |
| michael  | michael2/sweep_u14, michael2/sweep_u17 |
| victoria | victoria0/sweep_u15 |
| wolf     | wolf0/sweep_u8 (butterfly_4!) |

Excluded: gorilla (no valid geodesic data), centaur1/sweep_u14 (no repair_partial), michael0/michael16, victoria2, all david/horse/dog paths except those listed.

---

## Phase 1 — Source Lists, Configs, Scripts

### 1.1 New Per-Animal SDF Source Lists

Create 8 new txt files in `DataSets/configs/tosca/subdivide/gaussian_sources/`:

| File | Paths listed |
|------|-------------|
| `tosca_cat_ncc_3d_sdf.txt` | cat0/u17, cat0/u16, cat2/u20 |
| `tosca_centaur_ncc_3d_sdf.txt` | centaur0/u8, centaur0/u17, centaur5/u14, centaur5/u19 |
| `tosca_david_ncc_3d_sdf.txt` | david0/u17 |
| `tosca_dog_ncc_3d_sdf.txt` | dog0/u15, dog0/u17 |
| `tosca_horse_ncc_3d_sdf.txt` | horse0/u8, horse10/u14 |
| `tosca_michael_ncc_3d_sdf.txt` | michael2/u14, michael2/u17 |
| `tosca_victoria_ncc_3d_sdf.txt` | victoria0/u15 |
| `tosca_wolf_ncc_3d_sdf.txt` | wolf0/u8 (butterfly_4) |

Format: identical to `tosca_all_ncc_3d.txt` — header comment block, absolute paths, no trailing `/output`.

### 1.2 Per-Animal Dataset YAML Configs

Create 8 files in `DataSets/configs/tosca/subdivide/`:
`tosca_cat_ncc_3d_sdf.yaml`, `tosca_centaur_ncc_3d_sdf.yaml`, `tosca_david_ncc_3d_sdf.yaml`, `tosca_dog_ncc_3d_sdf.yaml`, `tosca_horse_ncc_3d_sdf.yaml`, `tosca_michael_ncc_3d_sdf.yaml`, `tosca_victoria_ncc_3d_sdf.yaml`, `tosca_wolf_ncc_3d_sdf.yaml`

Based on the existing per-animal `tosca_XXX_ncc_3d.yaml`. **Changes vs current:**

```yaml
# Changed fields:
gaussian_output: "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_{animal}_ncc_3d_sdf.txt"
output_dir: "TrainData/datasets/gaussian_patches/tosca_{animal}_ncc_3d_subdivide_sdf"
num_sources: 4           # was 2
num_train_points: 150    # was 50
n_neighbors: 10          # was 6
adaptive_k_boost: 4      # was 16
adaptive_target_neighbors: 128  # was 192
attributes:
  - xyz
  - sdf                  # NEW
sdf_ply_filename: centers_sdf_mode_a_k2_rec.ply  # NEW field
```

Everything else (rings, ring_size_mapping, nn_mean, mask_constant, use_r1_min_val, etc.) is unchanged.

### 1.3 Combined Dataset YAML Config

Create `DataSets/configs/tosca/subdivide/combined_tosca_all_ncc_3d_sdf.yaml`

Based on `combined_tosca_all_ncc_3d.yaml`. Changes:
- 8 `data_sources` entries (cat, centaur, david, dog, horse, michael, victoria, wolf) — **exclude gorilla**
- Each source's `output_dir` → `tosca_{animal}_ncc_3d_subdivide_sdf`
- Shared params updated: `num_sources: 4`, `num_train_points: 150`, `n_neighbors: 10`, `adaptive_k_boost: 4`, `adaptive_target_neighbors: 128`, `attributes: [xyz, sdf]`, `sdf_ply_filename: centers_sdf_mode_a_k2_rec.ply`

### 1.4 Model Training Config

Create `models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml`

Based on `combined_tosca_subdivide_ring3.yaml`. Changes:

```yaml
dataset:
  dataset_config: DataSets/configs/tosca/subdivide/combined_tosca_all_ncc_3d_sdf.yaml

training:
  num_epochs: 200              # was 100
  learning_rate: 6.0e-4        # was 3.0e-4 — polynomial active LR
  warmup_epochs: 20            # NEW
  min_learning_rate: 3.0e-6    # was 1.0e-6
  batch_size: 512              # was 256

infrastructure:
  save_dir: ./checkpoints/tosca_subdivide_sdf/combined_tosca_subdivide_sdf_ring3

logging:
  wandb_run_name: combined-tosca-subdivide-sdf-ring3
  log_file: ./checkpoints/tosca_subdivide_sdf/combined_tosca_subdivide_sdf_ring3/train.log
```

Model architecture fields are unchanged (same embed_dim: 128, encoder_depth: 4, encoder_type: linear, pool: max). No architecture change needed — input dimension is inferred from `attributes: [xyz, sdf]` automatically.

### 1.5 Scripts

Create in `scripts/tosca/subdivide/`:

```
patches/generate_patches_parallel_sdf.sh    ← distributed dispatcher (Phase 3)
validate/validate_patches_sdf.py            ← per-shape Python validator
validate/validate_patches_sdf.sh            ← srun launcher per shape
train_model/train_combined_tosca_subdivide_sdf.sh  ← training launcher
```

`train_combined_tosca_subdivide_sdf.sh` — copy of `train_combined_tosca_subdivide.sh` with:
- default config: `models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml`
- default session: `train_gpt_tosca_subdivide_sdf`

---

## Phase 2 — Code Changes

### 2.1 `load_sdf_values()` — Add `filename` Parameter

**File:** `DataSets/utils/training_patches_helpers.py`, lines 54–87

Change signature:
```python
def load_sdf_values(
    gaussian_output,
    iteration: Optional[int] = None,
    filename: str = "centers_sdf.ply",   # NEW — backward compat default
) -> np.ndarray:
```

Change line 79:
```python
# Before:
sdf_path = out / "point_cloud" / f"iteration_{iteration}" / "centers_sdf.ply"
# After:
sdf_path = out / "point_cloud" / f"iteration_{iteration}" / filename
```

Update error message to include the actual filename.

### 2.2 Propagate `sdf_ply_filename` from Config

**Files:** `DataSets/create_tosca_training_patches.py` and `DataSets/create_gaussian_training_patches.py`

In `parse_args()`, add:
```python
parser.add_argument(
    "--sdf_ply_filename", type=str, default="centers_sdf.ply",
    help="Filename of the SDF PLY file inside point_cloud/iteration_*/",
)
```

In `process_single_gaussian_output()` (tosca) and equivalent (polynomial), change the `load_sdf_values` call:
```python
sdfs = load_sdf_values(gaussian_output, iteration, filename=args.sdf_ply_filename)
```

`merge_config_with_args()` in `training_patches_helpers.py` already picks up unknown config keys into args — verify `sdf_ply_filename` flows through correctly (or add explicit handling if needed).

### 2.3 SDF Inf-Neighbor Masking

**File:** `DataSets/utils/training_patches_helpers.py`, inside `create_train_example()`

Location: after SDF values are loaded into `sdfs_arr` (around line 1056–1061), before the feature assembly loop.

Add a check: for each neighbor in `nbrs`, if `np.isinf(sdfs_arr[nbr])`, flag that neighbor for whole-row masking.

Implementation approach — add a `sdf_inf_mask` boolean array for the neighbor set, then apply it when constructing the neighborhood array:

```python
# After collecting sdf values for all neighbors:
if sdfs is not None and "sdf" in attributes:
    sdfs_arr = sdfs.reshape(-1, 1) if sdfs.ndim == 1 else sdfs
    sdf_inf_nbr_mask = np.isinf(sdfs_arr[nbrs].ravel())  # True = inf SDF
    # Neighbors with inf SDF get geodesic → mask_constant (whole row masked)
    # Center point (point_idx) exempt — only neighbor rows affected
    nbrs_u = nbrs_u.copy()  # don't mutate in place
    nbrs_u[sdf_inf_nbr_mask] = mask_constant  # mask geodesic → rest of row follows
```

The existing code already gates whole-row masking on `geodesic == mask_constant`, so setting `nbrs_u[idx] = mask_constant` for the SDF-inf neighbors will cause those neighbors to be treated as padded/invalid in the output array.

**Note:** The center point's SDF value (`sdfs_arr[point_idx]`) is packed into `point_features` separately and is NOT subject to this masking check.

---

## Phase 3 — Distributed Execution

### 3.1 Parallel Generation Dispatcher

**File:** `scripts/tosca/subdivide/patches/generate_patches_parallel_sdf.sh`

Logic:
1. Parse `snode` output to find available `gipdeep` nodes (lines like `gipdeepNN  IDLE`).
2. Build list of 8 animals with their per-animal SDF config paths.
3. For each animal, pick a node (round-robin from available list) and launch:
   ```bash
   srun --nodelist=<node> --cpus-per-task=35 --time=24:00:00 \
       bash -c "cd $PROJECT_ROOT && conda activate geo_splat && \
       python DataSets/create_tosca_training_patches.py \
           --config DataSets/configs/tosca/subdivide/tosca_{animal}_ncc_3d_sdf.yaml \
           --num_output_workers 4" &
   ```
4. Store PIDs, `wait` for all to complete.
5. On completion, check exit codes and print summary.
6. If all exit 0, launch validation dispatcher.

**Notes:**
- `--num_output_workers 4` enables internal parallelism for multi-sweep animals (cat has 3 sweeps, centaur has 4).
- Falls back to sequential (single node) if only one node is available.

### 3.2 Validation Script (Per Shape)

**File:** `scripts/tosca/subdivide/validate/validate_patches_sdf.py`

Per-shape Python validator. Called via srun with `--shape <animal>` argument. Checks:

1. **Existence**: `TrainData/datasets/gaussian_patches/tosca_{animal}_ncc_3d_subdivide_sdf/gaussian_examples_ring2_n*.npy` and `ring3_n*.npy` exist.
2. **Shape**: array has columns matching expected `n_features + 2` (geodesic + r1_min). For `xyz+sdf` ring-3: 192 neighbors × 5 cols + 2 = 962 columns.
3. **SDF masking**: Load raw SDF values for each sweep; identify inf-SDF Gaussians; verify in the patches that neighbor rows corresponding to inf-SDF positions have all non-geodesic columns ≠ finite-SDF values.
4. **Neighbor count range**: mean ring-1 size derived from valid-neighbor counts ∈ [10, 14].
5. **Distribution stats**: SDF value range, inf fraction, geodesic distribution (mean, std, max).
6. **Ring size histogram**: plot ring-2 and ring-3 valid neighbor count distributions.

Writes report to `reports/tosca_patches_sdf_validation/{animal}_report.json` and `{animal}_report.pdf` (histograms).

**File:** `scripts/tosca/subdivide/validate/validate_patches_sdf.sh`

Dispatcher that launches one srun per animal:
```bash
for animal in cat centaur david dog horse michael victoria wolf; do
    srun --nodelist=<auto-detected> --cpus-per-task=4 --time=01:00:00 \
        python scripts/tosca/subdivide/validate/validate_patches_sdf.py \
            --shape "$animal" \
            --report_dir reports/tosca_patches_sdf_validation/ &
done
wait
```

After all complete, print aggregated pass/fail, and optionally auto-trigger training.

### 3.3 Auto-Launch Training

At the end of `validate_patches_sdf.sh`:
```bash
# Aggregate JSON reports
all_passed=true
for animal in cat centaur ...; do
    status=$(jq -r '.status' reports/tosca_patches_sdf_validation/${animal}_report.json)
    if [ "$status" != "PASS" ]; then
        echo "FAIL: $animal"
        all_passed=false
    fi
done

if $all_passed; then
    echo "All shapes passed — launching training..."
    bash scripts/tosca/subdivide/train_model/train_combined_tosca_subdivide_sdf.sh
fi
```

---

## Files Created (Phase 1)

### Source list txt files (8 new)
```
DataSets/configs/tosca/subdivide/gaussian_sources/tosca_cat_ncc_3d_sdf.txt
DataSets/configs/tosca/subdivide/gaussian_sources/tosca_centaur_ncc_3d_sdf.txt
DataSets/configs/tosca/subdivide/gaussian_sources/tosca_david_ncc_3d_sdf.txt
DataSets/configs/tosca/subdivide/gaussian_sources/tosca_dog_ncc_3d_sdf.txt
DataSets/configs/tosca/subdivide/gaussian_sources/tosca_horse_ncc_3d_sdf.txt
DataSets/configs/tosca/subdivide/gaussian_sources/tosca_michael_ncc_3d_sdf.txt
DataSets/configs/tosca/subdivide/gaussian_sources/tosca_victoria_ncc_3d_sdf.txt
DataSets/configs/tosca/subdivide/gaussian_sources/tosca_wolf_ncc_3d_sdf.txt
```

### Dataset YAML configs (9 new)
```
DataSets/configs/tosca/subdivide/tosca_cat_ncc_3d_sdf.yaml
DataSets/configs/tosca/subdivide/tosca_centaur_ncc_3d_sdf.yaml
DataSets/configs/tosca/subdivide/tosca_david_ncc_3d_sdf.yaml
DataSets/configs/tosca/subdivide/tosca_dog_ncc_3d_sdf.yaml
DataSets/configs/tosca/subdivide/tosca_horse_ncc_3d_sdf.yaml
DataSets/configs/tosca/subdivide/tosca_michael_ncc_3d_sdf.yaml
DataSets/configs/tosca/subdivide/tosca_victoria_ncc_3d_sdf.yaml
DataSets/configs/tosca/subdivide/tosca_wolf_ncc_3d_sdf.yaml
DataSets/configs/tosca/subdivide/combined_tosca_all_ncc_3d_sdf.yaml
```

### Model config (1 new)
```
models/configs/tosca/combined_tosca_subdivide_sdf_ring3.yaml
```

### Scripts (4 new)
```
scripts/tosca/subdivide/patches/generate_patches_parallel_sdf.sh
scripts/tosca/subdivide/validate/validate_patches_sdf.py
scripts/tosca/subdivide/validate/validate_patches_sdf.sh
scripts/tosca/subdivide/train_model/train_combined_tosca_subdivide_sdf.sh
```

## Files Modified (Phase 2)

```
DataSets/utils/training_patches_helpers.py    — load_sdf_values filename param + SDF inf masking
DataSets/create_tosca_training_patches.py     — sdf_ply_filename arg + pass to load_sdf_values
DataSets/create_gaussian_training_patches.py  — same (for consistency)
```

---

## Completion Criteria

- [ ] All 8 source txt files exist with correct absolute paths, no `/output`, proper comment headers
- [ ] All 9 dataset YAML configs exist with correct `attributes: [xyz, sdf]` and `sdf_ply_filename`
- [ ] Model config exists with 200-epoch cosine schedule
- [ ] `load_sdf_values()` accepts `filename` parameter, backward compat preserved
- [ ] `sdf_ply_filename` propagates from config → CLI args → `load_sdf_values()` call
- [ ] SDF-inf neighbor masking implemented: whole row → `mask_constant`; center point exempt
- [ ] Parallel generation script auto-detects idle nodes via `snode`
- [ ] Validation script produces JSON + PDF reports per shape in `reports/tosca_patches_sdf_validation/`
- [ ] Auto-training launch fires only when all 8 shapes pass validation
- [ ] No existing files are modified except the 3 code files listed above

---

## Non-Obvious Implementation Notes

- **Wolf uses butterfly_4**: `high_res_subdivide_butterfly_4` not butterfly_3. The SDF file path and geodesic path both use this variant. The txt file must reflect this exact path.
- **`merge_config_with_args` and unknown keys**: this function in `training_patches_helpers.py` uses `setattr(args, key, val)` for unknown keys from the config dict. The `sdf_ply_filename` key will be picked up automatically — verify it's not silently ignored by checking the function implementation before coding.
- **Column count for validation**: With `attributes: [xyz, sdf]` and ring-3 (192 neighbors max): each neighbor has 4 feature cols + 1 geodesic col = 5 cols × 192 + 1 target geo + 1 r1_min = 962 total columns.
- **`num_sources: 2` in old per-animal configs**: The old per-animal configs had `num_sources: 2`. The new SDF configs use `num_sources: 4` (as requested). This increases examples per iteration from 2×150=300 to 4×150=600 per iteration.
- **Gorilla exclusion**: Do not include gorilla in the combined SDF config. The existing `combined_tosca_all_ncc_3d.yaml` includes gorilla (with no-op output), but the SDF combined config should simply omit it rather than include an empty source.
