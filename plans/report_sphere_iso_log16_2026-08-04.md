# Report: `sphere_iso_log` track — 16 LOG-spaced levels + 4-way allocation-power study — 2026-08-05

Plan: [plan_sphere_iso_log16_2026-08-04.md](plan_sphere_iso_log16_2026-08-04.md).
Branch: `feat/sphere-iso`. Everything through TRAINING LAUNCH is complete; the four
trainings are running (ETA ~14 h from 2026-08-05 01:35); FM eval is deferred.

## What was built

A complete new track to isolate the **allocation-power** effect found in the
f64_k4 study (Phase 10: V⁴'s zero-allocation at unseen levels — not float
precision — caused the 5–13× fine-level eval regression):

1. **Geometry** `TrainData/Sphere/mesh_multilevel_iso_log/` — 100 `iso_force_rand`
   spheres × **16 levels LOG-spaced INCLUSIVE between the old level-7 resolution
   (6800) and the old level-16 resolution (14)**, ratio r = (6800/14)^(1/15) ≈
   1.5104: `6800, 4502, 2981, 1973, 1306, 865, 573, 379, 251, 166, 110, 73, 48,
   32, 21, 14`. dvert **float64 at build time** (`--dvert_dtype float64` — no
   upgrade pass), 128 analytic-FPS sources/level (capped at V).
   **Result: 1600/1600 level gates PASS** (1598 attempt-0, 2 attempt-1), worst
   edge-CV 0.0940 (<0.10), worst min-angle 34.85° (≥25°), exact counts, ~20 min
   wall on 20 CPU slots. Validation 100/100 PASS; triangle-inequality violations
   at f64 precision (~1e-16..1e-13).

2. **Caps re-derived exactly** (decision L11): saved `{2:22, 3:44, 4:72}` = exact
   dataset-wide ring maxima over all 1600 levels (⇒ 0 culling; widths cap×5+6 =
   116/226/366); model `{2:17, 3:35, 4:60}` = p99.9 of the valid-neighbour
   distribution (12 shapes × 16 levels × 1200 pts = 12.9M patches;
   `_valid_count_isolog.json`). Near-identical to the iso ladder's 23/45/73 →
   16/34/57, confirming isotropy dominates ring growth, not resolution.

3. **Four patch datasets** `sphere_iso_log_mm_80_{uniform,k1,k2,k4}` — identical
   except `proportional_power` (0/1/2/4). Budget 8M examples/ring, EXACT no floor
   (L6), spheres 0..79 (80..99 EVAL-ONLY), rings 2/3/4, **`num_sources: 1`**
   (L9), `dtype: float64`, mmp `geodesic_center` PE, `use_r1_min_val: true`, D6
   `geo_center_norm_scale: max_neighbors`. Per-shape iters at level_1:
   312 / 1692 / 2808 / 4039 (uniform/k1/k2/k4); zero cells 0 / 0 / 400 (levels
   12–16) / 800 (levels 7–16). On-disk counts EXACTLY match the allocations
   (7,988,240 / 7,997,200 / 8,000,000 / 7,998,400; ~43 GB f64 each).
   `validate_dataset.py` PASS ×4, `check_proportionality.py` PASS ×4.
   Generation: 3920 srun jobs over 4 concurrent fleets, ~2 h wall.

4. **Allocation-math extension** (`compute_proportional_iters.py --num_sources`):
   with `num_sources: 1`, a level with V − 1 < 20 produces fewer than
   `num_train_points` examples per iteration (level_16: 13). The script now
   computes per-tag effective examples/iter = min(tpi, V − ns), sizes iterations
   to hit each cell's allocation (level_16 uniform: 481 iters × 13 = 6253 ≈ the
   6250 cell share), and records a per-tag `examples` map that
   `check_proportionality.py` prefers. Legacy behavior bit-identical when the
   flag is absent. Tests: `test_proportional_alloc.py` 14/14 PASS. A single-job
   smoke (uniform level_16) produced exactly 6253 f64 examples of widths
   116/226/366, 0 NaN/Inf, before any fleet launched.

5. **Four ring-4 training configs**
   (`models/configs/sphere/mesh_multilevel_iso_log/`): **encoder_depth 2** (only
   architecture delta — embed 128 / 8 heads / mlp 4.0 unchanged),
   `compute_dtype: float32` (boundary-cast on f64 data — benchmarked FREE),
   `geo_pe_scale: learnable` (init resolves to 1.0 via D6), hyperparams identical
   to the f64_k4 recipe (150 epochs, batch 512, lr 1.5e-4, warmup 10, patience
   30, mse, seed 42), num_workers 30.

## Training launch (2026-08-05 ~01:29)

All four launched concurrently on **gipdeep13**, 1 GPU + 32 CPU each (the trainer
is single-GPU; decision L14), tmux `train_sphisolog_{uniform,k1,k2,k4}`, SLURM
jobs 100787–100790, wandb on.

First-epoch sanity — **PASS on all four**:

| arm | epoch-1 train MAE | epoch-1 val MAE | geo_pe_scale (learned) | best ckpt |
|---|---|---|---|---|
| uniform | 0.0092 | 0.003891 | 0.9973 | saved |
| k1 | 0.0044 | 0.001558 | 0.9978 | saved |
| k2 | 0.0033 | 0.000946 | 1.0002 | saved |
| k4 | 0.0027 | 0.001390 | 0.9978 | saved |

~5.5 min/epoch ⇒ 150 epochs ≈ 13–14 h (earlier if early stopping fires).
**Caveat:** epoch-1 val MAE is NOT comparable across arms — each arm's val split
mirrors its own train distribution (k4's val is 81% finest-level patches, which
are intrinsically easier). The real comparison is the FM eval on the 20 unseen
spheres across all 16 levels.

## Deferred / next steps

- **FM eval** (after training): spheres 80..99, all 16 levels, via
  `scripts/sphere_mesh/iso/eval/run_eval_propagation_mesh_tmux.sh` with each
  arm's combined config + best_model.pth. Expected picture per the f64_k4
  lesson: uniform/k1 dominate at coarse levels (k2 never saw levels 12–16, k4
  never saw 7–16); the open question is how much the fine-level concentration
  helps at fine levels.
- `_parts/` dirs (~43 GB × 4) were kept for provenance; delete after eval if
  space is needed (the `all/` files are what the loader reads).

## Deliverables index

| What | Where |
|---|---|
| Geometry + manifests + validation | `TrainData/Sphere/mesh_multilevel_iso_log/` (`_validation_summary.json`, `_valid_count_isolog.json`) |
| Dataset configs ×4 (base + GENERATED combined + selector + allocation JSON) | `DataSets/configs/sphere/mesh_multilevel_iso_log_{uniform,k1,k2,k4}/` |
| Patches ×4 | `TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_{variant}/` |
| Model configs ×4 | `models/configs/sphere/mesh_multilevel_iso_log/` |
| Scripts + README | `scripts/sphere_mesh/iso_log/` |
| Allocation-math extension + tests | `scripts/sphere_mesh/iso/{compute_proportional_iters,check_proportionality}.py`, `GenerateData/sphere_mesh/tests/test_proportional_alloc.py` |
| Checkpoints (training) | `checkpoints/sphere/mesh_multilevel_iso_log/sphere_iso_log_mm_80_{variant}_geo_ring4/` |
| Docs | root/DataSets/models/scripts/GenerateData `CLAUDE.md` |
