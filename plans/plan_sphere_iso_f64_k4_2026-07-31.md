# Plan: float64 pipeline flag + proportional-power k + `sphere_iso_mm_80_f64_k4` dataset — 2026-07-31

Status: **DONE** (2026-08-01). Branch: `feat/sphere-iso`.
Final report: [report_sphere_iso_f64_k4_2026-07-31.md](report_sphere_iso_f64_k4_2026-07-31.md).
Predecessors: [plan_sphere_iso_track_2026-07-25.md](plan_sphere_iso_track_2026-07-25.md),
[plan_sphere_iso_coarse_levels_eval_2026-07-30.md](plan_sphere_iso_coarse_levels_eval_2026-07-30.md).

## Goal

1. **`dtype` flag** (dataset config, `float32|float64`, absent ⇒ `float32` byte-identical):
   float64 through the ENTIRE pipeline — patch generation → combine → loader →
   normalization/denormalization → training → FM inference.
2. **`compute_dtype`** (model config): the MODEL's compute precision, decoupled from the
   data dtype (user decision D3: implement BOTH modes + a quick throughput benchmark).
3. **`proportional_power` (k) flag**: per-(shape,level) patch allocation ∝ V^k
   (k=1 = existing exact-proportional behavior).
4. **New dataset `sphere_iso_mm_80_f64_k4`**: identical to `sphere_iso_mm_80` except
   `dtype: float64` + allocation ∝ V⁴, selector covering levels 1..**16**,
   shapes `sphere0..79` ONLY (`sphere80..99` are eval-only, D5).
5. Tests for every new flag; docs; final report.

## Decisions (user, 2026-07-31)

- **D1 — k=4 zero levels**: EXACT ∝V⁴, **no floor** (consistent with the no-floor
  design). With the 8M/ring budget: L1 93.75%, L2 5.86%, L3 0.37%, L4 ~1 iter,
  **levels 5..16 get 0 examples** (they stay in the selector with 0 allocation and in
  the raw data for eval).
- **D2 — GT float64**: raw meshes are already float64 but `gt_geodesic.npz:dvert` is
  stored float32 (`sphere_mesh_lib.py` computes f64, casts f32 at save). Fix =
  **in-place dvert upgrade**: recompute `arccos(clip(u·v))` in float64 from the
  existing float64 mesh + SAME `source_vertex_indices`, rewrite `gt_geodesic.npz`
  (all other keys preserved), for **all 100 spheres × 16 levels**. Meshes untouched.
  Disk ~44→~89 GB. Backed by a `dvert_dtype` option in the builder for future builds.
  Verification: new f64 dvert must match old f32 within f32 rounding (~1.2e-7) and be
  0 on the diagonal.
- **D3 — dtype scope**: implement BOTH (a) full float64 end-to-end
  (`compute_dtype: float64`, model.double()) and (b) f64 data + f32 model compute
  (cast at the model boundary, loss/denorm in f64). Default `compute_dtype` = data
  `dtype`. Add a **quick throughput/precision benchmark** (gipdeep GPUs are
  A40/A6000/L40S/3090 = 1/32–1/64 FP64 rate) before committing training time.
- **D4 — no floor ⇒ generation cost**: only levels 1–4 carry patches; per-shape L1 =
  4688 iters (vs 2501 in `sphere_iso_mm_80`) — L1 MMP dominates; total ≈ iso-run cost.
- **D5 — eval split**: `sphere80..99` (seeds 80..99, built 2026-07-30) are EVAL-ONLY.
  The new selector/allocation MUST filter shapes 0..79 — the mesh root now holds 100
  spheres × 16 levels, so a naive re-scan would sweep in the eval shapes
  (`--shapes_range` + `--levels_range` guards in `compute_proportional_iters.py`).

## Design

### `dtype` (dataset config; SHARED_CONFIG_KEYS)
| Stage | File | Change |
|---|---|---|
| Patch gen | `DataSets/create_tosca_training_patches.py` + `DataSets/utils/training_patches_helpers.py` | parts already f64 internally; save parts in config dtype (default path byte-identical: parts stay f64, combine casts f32) |
| Combine | `scripts/sphere_mesh/patches/combine_to_all.py` | `--dtype` exists; launcher passes it from the base config |
| Loader | `DataSets/gaussian_dataset.py` | `self.np_dtype/self.torch_dtype` from config; replace hard f32 casts (eager ~316, sort keys ~551, lazy ~585, `get_item_from_raw` ~1066, subset ~1231); normalization stats keep dtype |
| Config plumbing | `DataSets/utils/config_utils.py` | add `dtype` to `SHARED_CONFIG_KEYS` |
| Training | `models/train_gaussian_patch_transformer.py`, `models/trainer.py`, `models/utils.py` | resolve `(data_dtype, compute_dtype)`; `model.to(f64)` when compute f64; boundary cast input→compute / output→data when they differ; `geo_pe_scale` tensor follows model dtype; resolved dtypes saved to checkpoint companion YAML |
| Inference | `geodesic_propagation/utils/model_handler.py`, `fast_marching.py`, `input_builder.py` | honor companion-YAML dtypes: FM bookkeeping in data dtype, model called in compute dtype |
| Validators | `scripts/sphere_mesh/patches/validate_dataset.py` | expected on-disk dtype from config, not hardcoded f32 |

### `proportional_power` (k)
- `compute_proportional_iters.py`: `--power K` (float, default 1.0) ⇒ alloc ∝ V^K
  (float64 accumulation), plus `--shapes_range A-B`, `--levels_range A-B`, `--config`
  (reads `proportional_power` from a dataset config; CLI/config mismatch ⇒ error).
  JSON records `power`. `check_proportionality.py` is JSON-driven — unchanged
  semantics (echo power).
- Dataset config key `proportional_power` (documentation + single source of truth
  for the compute script; absent ⇒ 1).

### New dataset `sphere_iso_mm_80_f64_k4`
- Configs `DataSets/configs/sphere/mesh_multilevel_iso_f64_k4/`:
  `_base_geo.yaml` = iso base + `dtype: float64` + `proportional_power: 4`
  + 16-level selector (shapes 0..79); `gaussian_sources/{spheres_all.txt,
  proportional_iters.json}` (k=4, 8M/ring, no floor); combined GENERATED via
  `make_combined_config.py`.
- Caps: saved 23/45/73 / model 16/34/57 carried over — allocated levels (1..4) are
  inside the original 960-level exact scan; levels 13..16 get 0 patches (D1) but are
  scanned once (`validate_sphere --ring_sizes`) for the record; bump saved caps only
  if a scanned max exceeds them.
- Scripts `scripts/sphere_mesh/iso_f64_k4/`: patch-gen fan-out (sibling of
  `generate_patches_perlevel_iso.sh`, passes `--dtype float64` to combine), train
  scripts (NOT launched), eval launcher for `sphere80..99`.
- Model configs `models/configs/sphere/mesh_multilevel_iso_f64_k4/`:
  ring4 (+ring3) with `compute_dtype: float64` and a `_f32compute` sibling.
- Patches: 8M/ring float64 ⇒ widths 121/231/371 ⇒ ~46 GB total.
- GENERATE the data (tmux fan-out over free nodes) → combine (f64) → validate
  (`validate_dataset.py` + `check_proportionality.py`).

### Quick dtype benchmark
`scripts/sphere_mesh/iso_f64_k4/benchmark_dtype.py`: N training steps (real ring-4
batches, production model shape) × {f32/f32, f64/f64, f64-data/f32-compute} on one
GPU → it/s + loss-precision sanity; run via srun; table into the final report.

## Phases

- **Phase 0** — this plan. ✅
- **Phase 1** — `dtype`/`compute_dtype` code (strictly opt-in, default byte-identical).
- **Phase 2** — dtype tests: loader round-trip f32/f64, back-compat identity,
  training smoke both modes (CPU), inference/FM smoke, on-disk dtype validators.
- **Phase 3** — `proportional_power` code + tests (k=1 reproduces the shipped
  `proportional_iters.json`; k=4 expected shares; range guards).
- **Phase 4** — dvert f64 in-place upgrade (builder option + upgrade script + tests),
  run on 100×16, spot-validate (`validate_sphere.py` on a few shapes).
- **Phase 5** — new dataset configs/scripts; cap scan of levels 13..16; allocation
  JSON; GENERATE patches (fan-out) → combine f64 → validate + proportionality.
- **Phase 6** — dtype throughput benchmark on a GPU node.
- **Phase 7** — docs (root/DataSets/models/scripts/GenerateData CLAUDE.md) + final
  report `plans/report_sphere_iso_f64_k4_2026-07-31.md` + ASK about README updates.

## Phase results (running log)

- **Phase 1 (2026-07-31) — DONE.** `dtype` resolved in `config_utils.resolve_dtype`
  (+`SHARED_CONFIG_KEYS`); loader (`gaussian_dataset.py`: eager/lazy/`get_item_from_raw`/
  subset/geo-cap keys/`_normalize_patches` ones) emits config-dtype tensors; transforms
  dtype-follow (`flip_mask`, CanonicalRotate `target_direction`); patch gen echoes
  `dtype`+`proportional_power` into the merged config.yaml and casts the saved parts
  when `dtype` is set; `models/args.py --compute_dtype` + train-script resolution
  (f64-compute-on-f32-data rejected; model.double() BEFORE the optimizer); Trainer
  `_boundary_cast` (loss/metrics at DATA precision); ModelHandler doubles the model
  from the CHECKPOINT WEIGHT dtype before load_state_dict + predict boundary-cast;
  `input_builder` per_point_nn_distances follow `dataset.np_dtype`;
  `patches/validate_dataset.py` expects the config dtype.
- **Phase 2 — DONE.** `DataSets/tests/test_dtype_flag.py` (10: resolve, eager/lazy
  dtypes, back-compat bitwise identity, sub-f32-resolution precision survives,
  raw-path dtypes, denorm round-trip <1e-12 rel in f64 vs ~1e-5 in f32, geo-cap),
  `models/tests/test_dtype_training.py` (7: full-f64 step, boundary-cast
  train/val/predict, geo_pe_scale under double, f32 default untouched, f32-vs-f64
  consistency), `geodesic_propagation/tests/test_dtype_inference.py` (4: f64 ckpt
  loads f64 bit-exact, f32 stays f32, boundary predict returns data dtype). All PASS;
  existing suites green (test_model_cap, geo_pe_scale, cls_pe_rule, trainer suite —
  2 pre-existing stale EarlyStopping.restore_weights failures unrelated).
- **Phase 3 — DONE.** `compute_proportional_iters.py --power/--config/--shapes_range/
  --levels_range` (V^k in float64, k=1 bit-identical, JSON records power);
  `check_proportionality.py` echoes power; tests extended (8 PASS: power1 identity,
  V^4 shares 93.75%/16x-ratio/zeros>=L5, budget drift <0.1%, range fences).
- **Phase 4 — DONE (2026-08-01).** Builder `dvert_dtype` option (lib + CLI, manifest
  provenance) + `iso/upgrade_dvert_f64.py` (verify-before-write <=2e-7, atomic
  tmp+rename, resumable, refuses mismatches). Tests 4 PASS. Full run: **1600/1600
  files (100 spheres x 16 levels) upgraded, 0 mismatches, 1364 s**; every stored f32
  dvert equaled the f32-rounding of the f64 recompute EXACTLY (max diff 0.0).
  Dataset 49 -> 91 GB. Spot validation (sphere0, levels 1/4/12/16, level-scoped
  report): PASS with **triangle-inequality violation now 0.0** (was ~2.4e-7 f32
  rounding) — the expected precision gain, meshes untouched.
- **Phase 5 — DONE (2026-08-01, incl. GENERATION).** Patches: 320/320 jobs, 0
  failures, ~35 min wall on 43 CPU slots; combine --dtype float64 ->
  7,998,400 x 121/231/371 f64 per ring (46.2 GB all/, parts kept, 87 GB total).
  `validate_dataset.py` PASS (f64 on-disk + torch.float64 loader items, 0 NaN/Inf,
  geo-cap monotonic) + `check_proportionality.py` PASS (exact V^4 counts).
- **Phase 5 (config side) — DONE.** `DataSets/configs/sphere/mesh_multilevel_iso_f64_k4/`
  (`_base_geo.yaml` dtype+power, combined GENERATED via extended
  `make_combined_config.py --name/--header/--source_name`); V^4 allocation:
  **4687/293/18/1 iters (levels 1..4), 0 for 5..16; 320 non-zero jobs;
  7,998,400 examples/ring (-0.02%)**; selector fenced to spheres 0..79 x levels
  1..16. Coarse-level cap scan (ALL 100 spheres, levels 13..16, exact BFS):
  ring maxima 13/18/22 at L13 down to 6/2/0 at L16 — far below saved 23/45/73
  ⇒ caps carried over unchanged. Scripts `scripts/sphere_mesh/iso_f64_k4/`
  (gen launcher DTYPE=float64, train scripts x3, README). Model configs
  `models/configs/sphere/mesh_multilevel_iso_f64_k4/` (ring4 f64, ring4_f32c
  boundary-cast, ring3 f64). GENERATION pending the Phase-4 upgrade.
- **Phase 6 — DONE.** `iso_f64_k4/benchmark_dtype.py` on gipdeep13 L40S
  (batch 512, production ring-4 shape): **f32/f32 54.2 steps/s; f64/f32
  (boundary-cast) 53.9 steps/s = 1.01x — FREE; f64/f64 4.37 steps/s = 12.4x
  slower.** Same-weights eval-mode consistency on GPU: max|Δpred| 1.7e-7 (pure
  f32 rounding). JSON: `plans/benchmark_dtype_f64_k4_2026-07-31.json`.
  (First run showed 2e-2 — that was train-mode dropout noise in the check,
  fixed to eval(); CPU eval still shows ~9e-4 from CPU-kernel differences.)

## Phase 8 — geo-PE factor moved into Stage-2 normalization (user, 2026-08-01)

**D6 — `geo_center_norm_scale` (dataset config, opt-in).** For the boundary-cast
mode (f64 data → normalization/transforms in f64 → cast f32 at the model boundary
→ cast back before denormalization) the user wants the geodesic-PE input factor
applied at DATA precision, not inside the (possibly f32) model:

- NEW dataset-config key `geo_center_norm_scale: float | max_neighbors` (absent ⇒
  1.0, byte-identical). The loader multiplies the `geodesic_center` column by the
  resolved factor at Stage-2 normalization (right after the `/= max_dist`), at the
  dataset dtype — i.e. in f64 BEFORE any boundary cast — and divides it back out
  in `_denormalize_results`. `max_neighbors` = the SAVED per-ring cap (same preset
  semantics as `model.geo_pe_scale`). In `SHARED_CONFIG_KEYS`; mirrored at
  inference automatically (`get_item_from_raw` shares `_normalize_patches`).
- `resolve_geo_pe_scale` becomes dataset-aware: when the dataset config resolves
  `geo_center_norm_scale != 1`, the `max_neighbors`/`learnable` presets resolve
  the PE scale/INIT to **1.0** (the factor already lives in the data — this is
  the user's "initial parameter of the geo positional encoding = 1"); an explicit
  numeric `geo_pe_scale != 1` combined with a dataset scale != 1 RAISES
  (double-scaling guard). Applies uniformly at train and inference (shared
  helper).
- Applied DATASET-WIDE for `sphere_iso_mm_80_f64_k4` (the combined config is
  shared by all three model configs): `_base_geo.yaml` gets
  `geo_center_norm_scale: max_neighbors`, combined regenerated; all three model
  configs keep `geo_pe_scale: learnable`, whose init now resolves to 1.0.
  Mathematically identical for the full-f64 configs (sort is scale-invariant;
  PE input value unchanged: normalized_gc × cap either way). Since the key is
  LOAD-time, the generated patches need NO regeneration.
- Equivalence note: `GeodesicScalarEncoding(scale=1)(x·cap) == 
  GeodesicScalarEncoding(scale=cap)(x)` exactly (same product before the
  sinusoid); the delta is only WHERE (and at what precision) the product runs,
  plus the learnable scalar now training around 1 instead of around the cap.

### Phase 8 results (2026-08-01) — DONE

- **Loader** (`gaussian_dataset.py`): `self.geo_center_norm_scale` resolved in
  `__init__` (absent→1.0; `max_neighbors`→`saved_max_neighbors`; positive float;
  raises on non-positive/bogus/`geodesic_center`-less attributes); applied in
  `_normalize_patches` right after the gc `/= max_dist` (guarded `!= 1.0` ⇒
  default path byte-identical), divided back out in `_denormalize_results`.
  `get_item_from_raw` shares the path ⇒ FM inference mirrors automatically.
- **Config plumbing**: key added to `SHARED_CONFIG_KEYS`; echoed into the merged
  generation `config.yaml` (`training_patches_helpers` + `create_tosca_training_
  patches` source_config) for provenance.
- **`resolve_geo_pe_scale`** (models/utils.py) is dataset-aware: dataset factor
  ≠1 ⇒ presets `max_neighbors`/`learnable` resolve to 1.0 (learnable keeps
  learnability, init 1); explicit numeric ≠1 raises (double-scaling guard);
  numeric 1.0 allowed (checkpoint companion configs store the resolved numeric).
  ModelHandler needs no change: numerics return early (`isinstance(raw, str)`
  gate), preset strings re-resolve through the same helper.
- **Configs**: `_base_geo.yaml` + regenerated combined get
  `geo_center_norm_scale: max_neighbors`; all 3 model configs keep
  `geo_pe_scale: learnable` (comments updated — init resolves to 1.0).
  LOAD-time key ⇒ the generated f64 patches were NOT regenerated.
- **Tests**: `DataSets/tests/test_geo_center_norm_scale.py` (12: resolution +
  errors, explicit-1.0 bitwise identity, gc-column-only scaling f32+f64, padded
  rows untouched, raw-path parity, denorm round-trip <1e-12, f64 dtype) +
  `models/tests/test_geo_center_norm_scale_model.py` (8: preset resolution
  with/without the key, double-scaling guard, numeric-1 allowed, PE equivalence
  `enc(scale=1)(x·cap) == enc(scale=cap)(x)` bitwise). **20/20 PASS.**
  Regression: test_dtype_flag / test_model_cap / test_geodesic_neighbors /
  test_geo_pe_scale / test_dtype_training / test_geo_center_mode /
  test_dtype_inference (55) + multi_source / data_transformation /
  input_builder / mesh_input_builder / cls_pe_rule (173) — all green except 2
  failures REPRODUCED AT CLEAN HEAD in a scratch worktree (SurfacePerturb
  isotropic no-op, input_builder zero-visited fallback) ⇒ pre-existing,
  unrelated.
- **End-to-end resolution check** on the real configs: f64_k4 ring3/ring4
  `learnable` → (1.0, True); old iso track (no key) unchanged → (73.0, True) /
  (73.0, False); loader on the f64_k4 combined resolves factor 73.0, dtype
  float64.

## Phase 9 — TRAINING: dtype-isolation pair (user Q&A 2026-08-01, 20 questions)

**D7 — the experiment.** Train TWO ring-4 V⁴ models that differ ONLY in pipeline
dtype, to isolate the float-precision impact from the V⁴-allocation impact
(user hypothesis: f32 applied after per-patch scale normalization hurts finer
levels' convergence as much as the coarsest):
1. `sphere_iso_mm_80_f64_k4_geo_ring4_f32c` — existing config (f64 data /
   normalization / loss, f32 model via boundary-cast).
2. **NEW `sphere_iso_mm_80_f32_k4_geo_ring4`** — plain float32 pipeline on the
   SAME V⁴ patches. Sibling `_f32_k4` dirs (DataSets/models/scripts +
   `TrainData/datasets/gaussian_patches/sphere_iso_mm_80_f32_k4/`).

Decisions:
- **D7a — f32 patches = re-combine, not regenerate**: `combine_to_all.py
  --dtype float32` over the EXISTING f64_k4 `_parts` (44 GB) → identical
  training examples, only stored dtype differs (~23 GB). Validate with
  `validate_dataset.py` (+ counts == V⁴ allocation).
- **D7b — identical configs except dtype**: f32_k4 gets `dtype: float32`
  (explicit), `proportional_power: 4`, `geo_center_norm_scale: max_neighbors`
  (D6 — the ×cap then simply runs in f32, which is the point), same caps /
  selector / r1_min; model config mirrors `_f32c` (geo_pe_scale: learnable →
  init 1) with `compute_dtype: float32`.
- **D7c — resources**: BOTH trainings on **gipdeep13**, 1 GPU + **50 CPU**
  each (num_workers **48** = cpus−2; f32c config updated 34→48), concurrent,
  separate tmux, srun `--time 48:00:00`. NOT gipdeep9.
- **D7d — hyperparams IDENTICAL to the trained iso ring4 baseline** (150
  epochs, batch 512, lr 1.5e-4, warmup 10, patience 30, mse, seed 42); wandb
  ON (`sphere-iso-f64k4-ring4-f32c`, `sphere-iso-f32k4-ring4`).
- **D7e — boundary-cast verification (user requirement)**: audit that the
  f64→f32 cast happens ONLY at the model boundary, AFTER all transforms +
  Stage-2 normalization (incl. the D6 gc scaling), and that predictions are
  cast back to f64 BEFORE the loss and BEFORE denormalization — plus a new
  end-to-end pytest asserting every stage's dtype (train + inference paths).
- **D7f — launch directly** once tests are green; sanity-check the first
  epochs (finite loss, expected speed, learned geo_pe_scale ≈ 1, checkpoints
  appearing), then hand off. **EVAL IS DEFERRED** (user: "eval later") with
  conventions locked: spheres 80..99, levels 3..16, num_sources 4, seed_mode
  none, `--level_major`, `--skip_existing`, standard eval_output tree.

### Phase 9 results (2026-08-01)

- **D7e audit + fix.** Training path verified correct by inspection: dataset
  `__getitem__` runs dropout → geo-cap → Stage-2 normalization (incl. D6 gc
  scaling) → post-norm transforms ALL at the data dtype; `Trainer._boundary_cast`
  casts inputs to the model dtype only at the forward boundary (targets stay
  f64); predictions up-cast to f64 BEFORE loss+metrics (train_batch:189-190,
  validate_batch:243-244). Inference: `ModelHandler.predict` casts back to the
  input dtype before returning; all FM/boost call sites flow through it. **ONE
  LEAK FOUND AND FIXED**: `input_builder.denormalize_result` built the target
  via `torch.tensor(float(raw_pred))` — dtype defaults to float32, rounding a
  f64 pipeline's prediction BEFORE the max_dist multiply; now anchored to the
  neighborhood's (data) dtype. New e2e test
  `models/tests/test_boundary_cast_e2e.py` (3): dataset output f64 after all
  transforms; forward-pre-hook proves the model receives f32 exactly at the
  boundary while the loss sees (f64, f64), in train AND validate; inference
  denorm reproduces the exact f64 chain to <1e-12 (the old f32 hop errs ~1e-8).
- **D7a/D7b — f32_k4 control built.** `_parts` re-combined `--dtype float32` →
  `sphere_iso_mm_80_f32_k4/all` 7,998,400 × 121/231/371 f32 (~23 GB, ~7 min);
  spot-check 50 rows bitwise == f32-cast of the f64 files; provenance
  config.yaml patched to float32. Configs: `mesh_multilevel_iso_f32_k4/`
  base + GENERATED combined (dtype float32, power 4, D6 key, same caps/selector);
  model config `mesh_multilevel_iso_f32_k4/…_geo_ring4.yaml` (compute_dtype
  float32; hyperparams identical); scripts `scripts/sphere_mesh/iso_f32_k4/`
  (combine + train + README). f32c config num_workers 34→48.
  `validate_dataset.py` **PASS** (f32 on-disk, widths, counts, loader model-cap
  rows, 0 NaN/Inf, geo-cap monotonic).
- **Tests**: 101/102 green across the dtype/cast/norm-scale/input-builder
  suites; the 1 failure is the KNOWN pre-existing `test_no_visited_gives_at_
  most_one_valid` (reproduced at clean HEAD earlier this session; my
  input_builder change touches denormalize_result, not build_input).
- **LAUNCHED 2026-08-01 ~17:55**: both arms on gipdeep13, 1 GPU + 50 CPU each,
  48 h, tmux `train_sphf32k4_ring4` (job 96524) + `train_sphf64k4_ring4_f32c`
  (job 96525), wandb on.
- **First-epoch sanity (PASS, 2026-08-01 ~18:02)**: both resolved
  `geo_pe_scale: 1 (learnable init) [preset learnable]` (D6 ✓) and both saved a
  best checkpoint after epoch 1.
  | arm | epoch-1 wall | train MAE | val MAE | geo_pe_scale (learned) |
  |---|---|---|---|---|
  | f32_k4 (f32 control) | 5.3 min | 0.0029 | 0.001241 | 1.0001 |
  | f64_k4 f32c (boundary-cast) | 5.6 min | 0.0026 | 0.000738 | 0.9994 |
  Boundary-cast ≈ f32 speed in production (1.05×, matching the benchmark);
  ~5.5 min/epoch ⇒ 150 epochs ≈ 14 h, ETA ~08:00 2026-08-02 (earlier if
  early-stopping fires). The f64 arm's epoch-1 val MAE is ~40% below the f32
  arm's — suggestive but epoch-1-noisy; judge at convergence + FM eval.
## Phase 10 — eval: f64_k4 f32c on unseen spheres 80..99, levels 16→9 (2026-08-02)

User request: FM-propagation eval of `sphere_iso_mm_80_f64_k4_geo_ring4_f32c`
(the boundary-cast arm; training completed 150/150 epochs, best val MAE
0.000032) on the 20 EVAL-ONLY spheres, levels 16 down to 9, **level-major**
(every sphere finishes a level before the next finer level starts), on
gipdeep13 with **4 GPU / 120 CPU** (node was fully free: 8 GPU/128 CPU idle).

- Launched via `scripts/sphere_mesh/iso/eval/run_eval_propagation_mesh_tmux.sh
  --session eval_sphf64k4_ring4_f32c --node gipdeep13 --gpus 4 --cpus 120
  --time 24:00:00 --train_config .../combined_sphere_iso_mm_80_f64_k4_geo_ring4_f32c.yaml
  --model_path checkpoints/.../sphere_iso_mm_80_f64_k4_geo_ring4_f32c/best_model.pth
  --ring 4 --shapes sphere80,...,sphere99 --levels 16,15,14,13,12,11,10,9
  --level_major --seed_mode none --skip_existing` (job 96636).
- **160/160 jobs (20 spheres × 8 levels), 0 failed, 18m 34s wall.** Output dir
  auto-namespaced by checkpoint path (`_extract_model_name`) to
  `geodesic_propagation/eval_propagation_debug/sphere/mesh_multilevel_iso_f64_k4/
  sphere_iso_mm_80_f64_k4_geo_ring4_f32c/` — does NOT collide with the existing
  f32-baseline eval tree under `.../mesh_multilevel_iso/sphere_iso_mm_80_geo_ring4/`.

### Results — f64_k4 f32c vs the f32-∝V baseline (same 20 unseen spheres, same levels)

| level | verts | **f64_k4 f32c** mean MAE | f32 baseline (∝V) mean MAE | ratio (f64/f32) |
|---|---|---|---|---|
| 16 | 14 | 0.040777 | 0.040691 | 1.00× |
| 15 | 27 | 0.038019 | 0.038365 | 0.99× |
| 14 | 54 | 0.048784 | 0.025645 | **1.90×** |
| 13 | 108 | 0.030059 | 0.002767 | **10.9×** |
| 12 | 212 | 0.014260 | 0.001094 | **13.0×** |
| 11 | 425 | 0.005204 | 0.000632 | **8.2×** |
| 10 | 850 | 0.001932 | 0.000309 | **6.3×** |
| 9 | 1700 | 0.000758 | 0.000155 | **4.9×** |

**The f64_k4 (V⁴) model is WORSE than the f32 ∝V baseline at every level from
13 down to 9** (5–13×), despite carrying full float64 precision + the D6
data-side geo-PE scaling. Levels 15/16 are ~tied (both models see near-zero
allocation there either way). This is the OPPOSITE of the user's hypothesis
that float64 + moving the geo-PE scale to the data path would fix fine-level
convergence. Read cautiously: **two variables changed at once** (dtype AND
`proportional_power: 4` — the V⁴ budget gives 93.75%/5.86%/0.37%/~0.02% of
examples to levels 1–4 and ZERO to levels 5–16, so this model has never seen a
single training example at levels 9–16; the f32 baseline's ∝V allocation at
least puts some examples at every level). **The f32_k4 control run (Phase 9,
same V⁴ data, plain float32) is needed to isolate whether this regression is
the dtype or the V⁴ allocation** — check its eval next before drawing the
dtype conclusion.

### Phase 10 results — CONCLUSIVE (2026-08-02)

Both trainings had actually already finished by the time the f64_k4 eval was
launched (f32_k4: best val MAE 0.000030, essentially tied with f64_k4's
0.000032), so the f32_k4 control eval was launched immediately after on the
same node/grid (job 96637, gipdeep13, 4 GPU/120 CPU, 160/160 jobs, 0 failed,
19m 6s). Three-way table, same 20 unseen spheres (80..99), levels 16→9:

| level | verts | **f64_k4 f32c** | **f32_k4 (V⁴)** | f32 baseline (∝V) | f32k4/baseline | f64k4/f32k4 |
|---|---|---|---|---|---|---|
| 16 | 14 | 0.040777 | 0.041253 | 0.040691 | 1.01× | 0.99× |
| 15 | 27 | 0.038019 | 0.037251 | 0.038365 | 0.97× | 1.02× |
| 14 | 54 | 0.048784 | 0.048198 | 0.025645 | 1.88× | 1.01× |
| 13 | 108 | 0.030059 | 0.031167 | 0.002767 | **11.26×** | 0.96× |
| 12 | 212 | 0.014260 | 0.014819 | 0.001094 | **13.54×** | 0.96× |
| 11 | 425 | 0.005204 | 0.005317 | 0.000632 | **8.42×** | 0.98× |
| 10 | 850 | 0.001932 | 0.001977 | 0.000309 | **6.41×** | 0.98× |
| 9 | 1700 | 0.000758 | 0.000800 | 0.000155 | **5.15×** | 0.95× |

**Isolation result: `f64k4/f32k4` ≈ 0.95–1.02× at every level — the dtype has
essentially NO effect.** `f32_k4` (V⁴, plain float32, identical training
examples to f64_k4) matches f64_k4 within noise. Both are 5–13.5× worse than
the f32 baseline at levels 9–13. **This refutes the user's hypothesis**
(that float32 applied after per-patch scale normalization was the cause of
fine-level degradation, and that moving to float64 + a data-side geo-PE scale
would fix it) — **the regression is caused by the `proportional_power: 4`
allocation, not pipeline float precision.** The V⁴ budget gives levels 1–4
93.75%/5.86%/0.37%/~0.02% of examples and **zero** to levels 5–16 (confirmed
in Phase 3/5: "levels 5..16 = 0"), so neither V⁴ model has ever seen a single
training example at levels 9–16 — they are extrapolating far outside their
training distribution, while the f32 baseline's `sphere_iso_mm_80` (∝V, power
1) puts examples at every level. D6 (moving the geo-PE ×cap to the data path,
PE init 1) is validated as harmless/correct (both arms train and eval
identically) but does not address this allocation gap.
- Full-f64 ring4 (true end-to-end, not boundary-cast) was never launched
  (Phase 9 scope was f32_k4 + f64_k4-f32c only, per the user's answers) — not
  needed now that dtype is ruled out as the cause.
- **Open question for the user**: retrain with a floor on `proportional_power`
  (Phase 8-style ≥1 iteration/level, as originally offered and declined) or
  accept V⁴ as a fine-level-only allocation and restrict its eval/claims to
  levels 1–4.

## Risks / notes
- Default-path regression is the top risk: every change is keyed on config flags that
  are ABSENT in all existing configs; Phase 2 includes an explicit f32 byte-identity
  test (same seed ⇒ identical batches) and the existing suites must stay green.
- `sphere_iso_mm_80` (f32) patches/configs are NOT touched.
- In-place `gt_geodesic.npz` rewrite touches 1600 files ⇒ upgrade script verifies
  f32-consistency BEFORE overwriting and is resumable; interrupted-write risk
  mitigated by writing `gt_geodesic.npz.tmp` + atomic rename.
- The eval track (`sphere80..99`) gets f64 dvert too, so future f64 evals are
  label-consistent.
