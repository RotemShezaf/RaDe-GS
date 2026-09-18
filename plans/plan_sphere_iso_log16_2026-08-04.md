# Plan: `sphere_iso_log` track — 16 LOG-spaced levels (6800→14) + 4-way allocation-power training study — 2026-08-04

Status: **PHASES 0-7 DONE** (2026-08-05) — trainings RUNNING on gipdeep13 (jobs 100787-100790, ETA ~14 h), FM eval deferred. Branch: `feat/sphere-iso`.
Final report: [report_sphere_iso_log16_2026-08-04.md](report_sphere_iso_log16_2026-08-04.md).
Predecessor: [plan_sphere_iso_f64_k4_2026-07-31.md](plan_sphere_iso_f64_k4_2026-07-31.md)
(whose Phase-10 conclusion — the V⁴ zero-allocation at fine levels, not dtype, caused the
5–13× eval regression — motivates this systematic allocation-power study).

## Goal

1. **New geometry** `TrainData/Sphere/mesh_multilevel_iso_log/`: 100 iso_force_rand
   spheres (sphere0..99, seed = index) × **16 levels log-spaced INCLUSIVE between the
   old level-7 resolution (6,800 verts) and the old level-16 resolution (14 verts)**,
   ratio r = (6800/14)^(1/15) ≈ 1.510. Analytic great-circle GT, **dvert float64 from
   the start** (`--dvert_dtype float64`), 128 FPS sources/level (capped at V).
2. **Four patch datasets** on that geometry — identical except allocation power:
   `sphere_iso_log_mm_80_{uniform,k1,k2,k4}` = examples ∝ V⁰ (uniform per level),
   V¹, V², V⁴. Budget **8M examples/ring each**, EXACT **no floor**, spheres 0..79
   only (80..99 EVAL-ONLY), rings 2/3/4, **num_sources: 1**, float64, mmp
   geodesic_center PE, `use_r1_min_val: true`, D6 `geo_center_norm_scale: max_neighbors`.
3. **Four ring-4 training configs** (one per dataset): **encoder_depth: 2** (rest of the
   architecture unchanged), `compute_dtype: float32` (boundary-cast — benchmarked FREE),
   hyperparams identical to the f64_k4 recipe. LAUNCH all four on gipdeep13.
4. Caps **re-derived exactly** on the new geometry (exact ring scan → saved caps;
   valid-neighbour ~p99.9 → model caps).
5. Docs + final report.

## Decisions (user Q&A 2026-08-04, 16 questions)

- **L1 — ladder**: 16 levels, inclusive endpoints, geometric between 6,800 (= old
  level_7 res; user revised from the initially proposed level_6/13,600) and 14:
  `6800, 4502, 2981, 1973, 1306, 865, 573, 379, 251, 166, 110, 73, 48, 32, 21, 14`
  (level_1 finest → level_16 coarsest, r ≈ 1.5104).
- **L2 — shapes**: 100 spheres; sphere0..79 train selector, sphere80..99 EVAL-ONLY
  (same fence as f64_k4).
- **L3 — naming**: geometry `TrainData/Sphere/mesh_multilevel_iso_log/`; configs
  `DataSets/configs/sphere/mesh_multilevel_iso_log_{uniform,k1,k2,k4}/` (4 sibling
  dirs); datasets `sphere_iso_log_mm_80_{uniform,k1,k2,k4}` under
  `TrainData/datasets/gaussian_patches/`; model configs
  `models/configs/sphere/mesh_multilevel_iso_log/`; scripts `scripts/sphere_mesh/iso_log/`.
- **L4 — dtype**: f64 data pipeline (dvert f64 at build time — no upgrade pass;
  `dtype: float64` configs; combine `--dtype float64`) + `compute_dtype: float32`
  boundary-cast models (FREE per the f64_k4 benchmark; full-f64 12.4× slower and
  dtype was ruled out as a factor in Phase 10).
- **L5 — "no k"**: uniform per level = `proportional_power: 0` (equal examples per
  (shape,level) cell).
- **L6 — no floor**: pure ∝V^k, EXACT largest-remainder rounding, levels legitimately
  round to 0 (k4 zeroes roughly levels 7..16, k2 roughly 12..16, k1 none — every
  level ≥ ~2 iters). The 4-way contrast vs uniform is the point of the study.
- **L7 — budget**: 8,000,000 examples/ring per dataset (~46 GB f64 per dataset in
  the f64_k4 widths ballpark; actual widths follow the re-derived caps).
- **L8 — rings**: generate 2/3/4; the four training configs all train **ring 4**.
- **L9 — 1 source**: dataset-config `num_sources: 1` (one source sampled per
  generation iteration; examples/iter and the allocation JSONs derived accordingly).
- **L10 — model**: `encoder_depth: 2`; keep embed 128 / 8 heads / mlp 4.0 / linear
  encoder / max pool / geodesic_center PE / `geo_pe_scale: learnable` (init → 1.0
  via D6) / `geo_center_mode: drop`.
- **L11 — caps**: re-derive exactly (never trust the old-ladder caps on unscanned
  intermediate resolutions).
- **L12 — hyperparams**: identical to f64_k4 ring4 — 150 epochs, batch 512,
  lr 1.5e-4, warmup 10, patience 30, mse, seed 42, CanonicalRotate +
  SparseContextDropout p0.5 `use_r1_min: true`, wandb on.
- **L13 — plan file**: this file; final report at the end.
- **L14 — scope**: everything INCLUDING launching the four trainings on
  **gipdeep13** using its GPUs + 128 CPUs → 4 concurrent jobs × 1 GPU + 32 CPU
  (the trainer is single-GPU; "128 gpu" in the answer read as "the GPUs at
  gipdeep13 and the 128 CPUs").
- **L15 — generation resources**: auto-pick free CPU nodes via snode, srun fan-out
  in detached tmux (iso-track pattern).
- **L16 — plan**: yes (this file) + report + ask about README/CLAUDE.md updates at
  the end (docs phase is in scope per the user's "document and check when finished").

## Expected allocation shapes (8M/ring, 80 shapes, per-shape budget 100k examples)

Adjacent-level count ratio r ≈ 1.510 ⇒ per-step allocation ratio r^k.
- **uniform (k=0)**: 6,250 examples per (shape,level) at every level.
- **k=1**: shares ≈ 33.8% → 0.03% (L1→L16); every level non-zero.
- **k=2**: L1 ≈ 56%, tail levels ~12..16 round to 0.
- **k=4**: L1 ≈ 81%, levels ~7..16 round to 0.
(Exact numbers come from `compute_proportional_iters.py --power {0,1,2,4}` and are
recorded in each dataset's `gaussian_sources/proportional_iters.json`.)

## Phases

- **Phase 0** — this plan. ✅
- **Phase 1** — geometry: builder invocation with explicit `--targets` (the 16 log
  counts), `--base_mode iso_force_rand --dvert_dtype float64 --num_sources 128`,
  out_root `mesh_multilevel_iso_log`; per-shape srun fan-out over free nodes
  (`scripts/sphere_mesh/iso_log/generate_iso_log_tmux.sh`); 100 shapes.
- **Phase 2** — validation (`validate_sphere.py` incl. `--ring_sizes` exact cap scan
  over all 1600 levels) + aggregate; derive saved caps (exact maxima) + model caps
  (~p99.9 valid-neighbour via `_valid_count_topo.py`).
- **Phase 3** — allocation JSONs ×4 (`compute_proportional_iters.py --power {0,1,2,4}
  --shapes_range 0-79 --levels_range 1-16`, budget 8M, examples/iter per
  `num_sources: 1` semantics — verified against the generation code).
- **Phase 4** — configs: 4× dataset dirs (base + GENERATED combined + selector +
  allocation JSON), 4× model configs (depth 2, f32c), scripts
  `scripts/sphere_mesh/iso_log/` (gen fan-out, combine, validate, train ×4, README).
- **Phase 5** — patch generation ×4 (per-(shape,level) srun fan-out, non-zero cells
  only) → combine `--dtype float64` → `validate_dataset.py` +
  `check_proportionality.py` per dataset.
- **Phase 6** — launch 4 trainings on gipdeep13 (1 GPU + 32 CPU each, tmux + srun,
  wandb on); first-epoch sanity (finite loss, geo_pe_scale init 1, checkpoints).
- **Phase 7** — docs (root/DataSets/models/scripts/GenerateData CLAUDE.md + READMEs)
  + final report `plans/report_sphere_iso_log16_2026-08-04.md`.

## Risks / notes

- The 16 log targets are NEW resolutions (except 6800≈old L7 count and 14): the
  iso force-relaxation gates (edge-CV<10%, min-angle≥25°) have only been exercised
  on the doubling ladder + 425/212/108/54/27/14 — watch attempt counts at the new
  in-between counts (Suspicious-Data policy: stop and report on gate failures).
- `num_sources: 1` changes examples-per-iteration bookkeeping — verify against
  `generate_training_examples` before computing the allocation JSONs, or budgets
  will be off by the sources factor.
- 4 × ~46 GB f64 datasets (+parts) ≈ 370 GB peak — check filesystem headroom before
  generation; parts can be deleted after validation if space is tight.
- Levels with V < 128 get num_sources = V (every vertex a source) — established
  ext_coarse behavior; verify the builder handles the new counts the same way.
- level_16 (14 verts) force-relaxation converges to the same polyhedron across
  shapes (known from f64_k4) — fine, kept for ladder completeness.

## Phase results (running log)

- **Phase 1 — geometry DONE (2026-08-05).** sphere0 smoke: 16/16 levels attempt-0,
  all gates PASS. Full fleet (tmux `sphere_isolog_gen`, gipdeep7/9/12, 20 slots):
  **100 shapes × 16 levels = 1600/1600 PASS, 1598 attempt-0 + 2 attempt-1, worst
  edge-CV 0.0940 (<0.10), worst min-angle 34.85° (≥25°)**, exact ladder counts,
  dvert float64, ~20 min wall.
- **Phase 2 — validation + caps DONE (2026-08-05).** `validate_spheres_tmux
  --ring_sizes` (100 shapes): **100/100 PASS**, triangle-inequality violations at
  f64 precision (~1e-16..1e-13). EXACT dataset-wide ring maxima **{1:7, 2:22,
  3:44, 4:72}** ⇒ saved caps 22/44/72 (widths 116/226/366). Valid-neighbour scan
  (`_valid_count_isolog.json`, 12 shapes × 16 levels × 1200 pts = 12.9M patches):
  ring2 mean 9.0 max 21 p99.9 **17**; ring3 mean 18.1 max 42 p99.9 **35**; ring4
  mean 30.1 max 68 p99.9 **60** ⇒ model caps 17/35/60.
- **Phase 3 — allocations DONE (2026-08-05).** `compute_proportional_iters.py`
  extended with `--num_sources` (effective examples/iter = min(tpi, V−ns); per-tag
  `examples` map in the JSON; config cross-check like power) +
  `check_proportionality.py` honors the map; **14/14 tests PASS**
  (`test_proportional_alloc.py`, incl. legacy bit-identity). Four JSONs (8M/ring,
  spheres 0..79, levels 1..16, num_sources 1): uniform realized 7,988,240
  (−0.15%, systematic 312.5→312 rounding, level_16 = 481 iters × 13), k1
  7,997,200 (−0.04%, every level ≥5 iters), k2 8,000,000 exact (**zero levels
  12..16**, 400 cells), k4 7,998,400 (−0.02%, **zero levels 7..16**, 800 cells).
  sphere0 iters L1: 312 / 1692 / 2808 / 4039 (uniform/k1/k2/k4).
- **Phase 4 — configs DONE (2026-08-05).** 4 dataset dirs
  `mesh_multilevel_iso_log_{uniform,k1,k2,k4}` (base + GENERATED combined via
  `make_combined_config.py`; num_sources 1, dtype float64, power 0/1/2/4, D6
  `geo_center_norm_scale: max_neighbors`, caps 22/44/72 → 17/35/60); 4 model
  configs `models/configs/sphere/mesh_multilevel_iso_log/` (encoder_depth 2,
  compute_dtype float32 boundary-cast, num_workers 30, hyperparams = f64_k4
  recipe); scripts `scripts/sphere_mesh/iso_log/` (geometry launcher, variant
  patch launcher, train pair, README). Single-job smoke (uniform level_16, 481
  iters): **6253 = 481×13 examples exactly, f64, widths 116/226/366, 0 NaN/Inf**
  — validates the num_sources-1 eff-tpi premise end-to-end.
- **Phase 5 — patches DONE (2026-08-05).** Four concurrent fleets (uniform
  gipdeep7:20 / k1 gipdeep9:20 / k2 gipdeep12:12 / k4 gipdeep13:24, geo_threads
  4): 1280+1280+880+480 = 3920 jobs, ~2h wall, 0 aborts (three logs show benign
  SLURM io/pmi2 noise only). Combines `--dtype float64`: on-disk totals EXACTLY
  = allocations (7,988,240 / 7,997,200 / 8,000,000 / 7,998,400), ~43 GB/dataset.
  `check_proportionality.py` **PASS ×4** (per-cell exact) +
  `validate_dataset.py` **PASS ×4** (f64 on-disk, widths == saved caps, loader
  model-cap rows, 0 NaN/Inf).
- **Phase 6 — trainings LAUNCHED (2026-08-05 ~01:29).** gipdeep13, 4 × (1 GPU +
  32 CPU), tmux `train_sphisolog_{uniform,k1,k2,k4}`, jobs 100787–100790, wandb
  on. First-epoch sanity PASS ×4: geo_pe_scale resolved `1 (learnable init)` and
  learned 0.997–1.000; finite losses (epoch-1 val MAE 0.0039/0.0016/0.0009/0.0014
  for uniform/k1/k2/k4 — NOT cross-comparable, val mirrors each arm's train
  distribution); best_model.pth saved by all arms; ~5.5 min/epoch ⇒ ETA ~14 h.
- **Phase 7 — docs DONE (2026-08-05).** Root/DataSets/models/scripts/GenerateData
  CLAUDE.md + `scripts/sphere_mesh/iso_log/README.md` + final report
  `plans/report_sphere_iso_log16_2026-08-04.md` + memory. FM eval deferred.
