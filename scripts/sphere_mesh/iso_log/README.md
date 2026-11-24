# `sphere_iso_log` — 16 LOG-spaced levels + 4-way allocation-power study

Plan: [plans/plan_sphere_iso_log16_2026-08-04.md](../../../plans/plan_sphere_iso_log16_2026-08-04.md)

The track: 100 `iso_force_rand` spheres × **16 levels log-spaced INCLUSIVE
between the old level-7 resolution (6800) and the old level-16 resolution (14)**
(ratio ≈1.510: 6800, 4502, 2981, 1973, 1306, 865, 573, 379, 251, 166, 110, 73,
48, 32, 21, 14), analytic GT with **dvert float64 at build time**, 128 FPS
sources/level (capped at V). On top of it, FOUR patch datasets that differ ONLY
in allocation power — `sphere_iso_log_mm_80_{uniform,k1,k2,k4}` = examples
∝ V⁰/V¹/V²/V⁴ (8M/ring each, EXACT no floor) — and four ring-4 training configs
(**2 encoder layers**, **num_sources 1**, f64 data + boundary-cast f32 model).

Geometry root: `TrainData/Sphere/mesh_multilevel_iso_log/`
Configs: `DataSets/configs/sphere/mesh_multilevel_iso_log_{uniform,k1,k2,k4}/`
Models:  `models/configs/sphere/mesh_multilevel_iso_log/`
Patches: `TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_{variant}/`

Caps (re-derived EXACTLY on this geometry, 2026-08-05): saved **22/44/72**
(= exact ring maxima over all 1600 levels ⇒ 0 culling; widths cap×5+6 =
116/226/366), model **17/35/60** (p99.9 of the valid-neighbour distribution,
`_valid_count_isolog.json`, 12.9M sampled patches).

`num_sources: 1` ⇒ the per-iteration example count is `min(20, V-1)` (13 at the
14-vertex level_16); `compute_proportional_iters.py --num_sources 1` accounts
for this (per-tag `examples` map in the JSON, honored by
`check_proportionality.py`).

## Workflow

```bash
# 1. Geometry (100 shapes, srun fan-out, resumable):
bash scripts/sphere_mesh/iso_log/generate_iso_log_tmux.sh --num_shapes 100

# 2. Validate + exact cap scan + aggregate:
bash scripts/sphere_mesh/validate_spheres_tmux.sh \
    --root TrainData/Sphere/mesh_multilevel_iso_log --num_shapes 100 --ring_sizes
python scripts/sphere_mesh/aggregate_sphere_report.py --expected 100 \
    --root TrainData/Sphere/mesh_multilevel_iso_log
python scripts/sphere_mesh/patches/_valid_count_topo.py \
    --root TrainData/Sphere/mesh_multilevel_iso_log \
    --out TrainData/Sphere/mesh_multilevel_iso_log/_valid_count_isolog.json

# 3. Allocations (one per variant; power 0/1/2/4):
python scripts/sphere_mesh/iso/compute_proportional_iters.py \
    --mesh_root TrainData/Sphere/mesh_multilevel_iso_log \
    --total 8000000 --power <P> --num_sources 1 \
    --shapes_range 0-79 --levels_range 1-16 --expect_shapes 80 --expect_levels 16 \
    --out_dir DataSets/configs/sphere/mesh_multilevel_iso_log_<variant>/gaussian_sources

# 4. Patches (one fleet per variant; per-(shape,level) srun jobs + f64 combine):
bash scripts/sphere_mesh/iso_log/generate_patches_perlevel_iso_log.sh \
    --variant k1 --node_slots "gipdeep7:20"

# 5. Validate each dataset + proportionality:
python scripts/sphere_mesh/patches/validate_dataset.py \
    --combined DataSets/configs/sphere/mesh_multilevel_iso_log_k1/combined_sphere_iso_log_mm_80_k1.yaml \
    --n_shapes 80 --n_levels 16 --out /tmp/val_isolog_k1.json
python scripts/sphere_mesh/iso/check_proportionality.py \
    --parts TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_k1/_parts \
    --alloc DataSets/configs/sphere/mesh_multilevel_iso_log_k1/gaussian_sources/proportional_iters.json

# 6. Train (all four concurrently on gipdeep13, 1 GPU + 32 CPU each):
for v in uniform k1 k2 k4; do
  bash scripts/sphere_mesh/iso_log/train/train_geo_ring4_tmux.sh --variant $v
done
```

Eval (later): spheres 80..99 (EVAL-ONLY), reuse
`scripts/sphere_mesh/iso/eval/run_eval_propagation_mesh_tmux.sh` with
`--train_config`/`--model_path` pointed at the iso_log configs.

## DeepAccurateSolver configs + eval scripts (2026-09-18)

Plan: [plans/plan_deep_accurate_solver_2026-09-18.md](../../../plans/plan_deep_accurate_solver_2026-09-18.md).
A second model family — `DeepAccurateSolver` (`models/deep_accurate_solver.py`,
`model.architecture: deep_solver`; the residual point-MLP + max-pool local solver of
arXiv:2602.22275v1 Fig. 3) — trained on the SAME four iso_log datasets. Eight configs
`models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_<variant>_deep_ring4[_f32c].yaml`
(bare = full-f64 model, `_f32c` = boundary-cast f32; MLP-tuned recipe: AdamW 1e-3, batch
1024, 200 epochs, no warmup, cosine→1e-6, wd 1e-4, clip 1.0, patience 30, MSE).
**Prepared, not launched.**

```bash
# Train (one job per variant x model; the transformer stays the default --model):
bash scripts/sphere_mesh/iso_log/train/train_geo_ring4_tmux.sh --variant k1 --model deep_ring4_f32c
bash scripts/sphere_mesh/iso_log/train/train_geo_ring4_tmux.sh --variant k1 --model deep_ring4        # full f64
bash scripts/sphere_mesh/iso_log/train/train_geo_ring4_tmux.sh --variant k1                           # = --model geo_ring4

# FM eval on the EVAL-ONLY spheres (80..99), all 16 levels, one srun split across GPUs:
bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_tmux.sh \
    --variant k1 --model deep_ring4_f32c --eval_shapes --node gipdeep13 --gpus 4
# Paper-faithful Algorithm 1 (no floors on the model output; _nofloor output/log suffix):
bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_tmux.sh \
    --variant k1 --model deep_ring4_f32c --eval_shapes --no_floor --node gipdeep13 --gpus 4
# Transformer baseline on the same spheres for the comparison:
bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_tmux.sh --variant k1 --model geo_ring4 --eval_shapes
```

`run_eval_propagation_mesh_all.sh` is the SRUN_GPU_SPLIT worker (runs inside the
allocation); `--variant` picks the dataset, `--model` the architecture/precision,
`--eval_shapes` = sphere80..sphere99, `--no_floor` forwards the FM flag. Logs:
`geodesic_propagation/eval_propagation_debug/_logs_sphere_iso_log_mm_80_<variant>_<model>_prop[_nofloor]/`.

## ICML experiments (2026-11-16)

Plan: [plans/plan_sphere_icml_experiments_2026-11-16.md](../../../plans/plan_sphere_icml_experiments_2026-11-16.md).
Registry, protocol and the Markdown mirror of the paper tables: **[EXPERIMENTS.md](EXPERIMENTS.md)**.

| Script | Purpose |
|---|---|
| `train/train_and_eval_chain.sh --variant <v> --model <m> [--no_floor_too]` | Train one model, then auto-chain its FM evals (floors, and `--no_floor`). Runs INSIDE an existing GPU allocation (no srun) — the account QOS `fourgpu` caps us at 4 GPUs, so several jobs share one 1-GPU allocation per node |
| `eval/eval_checkpoint_fleet.py --train_config … --model_path … --ring N --tag T [--no_floor]` | FM-evaluate ANY checkpoint on spheres 80–99 × 16 levels (resumable, `--parallel` jobs on the shared GPU); used for the ring-3 Huberman runs and the sweep trials |
| `sweep/sweep_datasize.yaml`, `sweep/run_datasize_trial.py`, `sweep/launch_agent.sh`, `sweep/agent_after_chain.sh` | W&B dataset-size sweep (2 families × 7 sizes): fixed shared val set, nested subsets, fixed step budget; each trial trains → FM-evals → writes `fm_summary.json` + `TRIAL_DONE` |
| `tables/make_icml_tables.py` (+ `tables/experiments.yaml`) | ICML tables (LaTeX → `report_presentation/icml_tables/`, Markdown → `EXPERIMENTS.md`); pending experiments render as `--` and fill automatically |

New configs: `combined_sphere_iso_log_mm_80_{uniform,k4}_deep_ring3_f32c.yaml` (the paper's
3-ring support; model cap 35). The four first-wave Huberman configs use `num_workers: 44`.
