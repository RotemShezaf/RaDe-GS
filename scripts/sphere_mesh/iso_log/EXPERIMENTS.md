# `sphere_iso_log` — ICML experiment registry (started 2026-11-16)

Plan: [plans/plan_sphere_icml_experiments_2026-11-16.md](../../../plans/plan_sphere_icml_experiments_2026-11-16.md).
This file is the living record of the sphere experiments that feed the paper tables:
what was run, where the results are, how to reproduce them, and a Markdown mirror of the
LaTeX tables in [report_presentation/icml_tables/](../../../report_presentation/icml_tables/).
The table block at the bottom is **generated** — regenerate it, do not edit it.

```bash
# Regenerate every table (LaTeX + the Markdown block below); pending cells stay `--`
python scripts/sphere_mesh/iso_log/tables/make_icml_tables.py
```

## 1. Evaluation protocol (all rows of all tables)

- Test set: spheres 80–99 (EVAL-ONLY, never in any training set) × all 16 levels of
  `TrainData/Sphere/mesh_multilevel_iso_log` = 320 meshes; 1 source per mesh, the same
  source for every method (seed 42).
- GT: analytic great-circle distance (float64).
- Learned methods: `geodesic_propagation/run_eval_propagation.py --input_type mesh
  --seed_mode none`, full propagation. Default = FM with the three floors
  (Euclidean-to-source, max-visited, min-visited-neighbour); "Alg. 1 (no floors)" =
  `--no_floor` (paper-faithful, results in sibling dirs `level_<N>_v<V>_nofloor/`).
- Classical baselines (FMM, heat, exact polyhedral VTP): `geodesic-viz-report-mesh`
  skill caches under each level's `geodesic_baselines/`.
- Statistics: per-shape MAE / L∞ → mean ± sample std over the 20 spheres.

## 2. Experiments

Eval trees live under `geodesic_propagation/eval_propagation_debug/sphere/mesh_multilevel_iso_log/`,
checkpoints under `checkpoints/sphere/mesh_multilevel_iso_log/` (same directory name).

| Experiment | Directory name | Trained | FM eval |
|---|---|---|---|
| Ours, V⁴ data (main result) | `sphere_iso_log_mm_80_k4_geo_ring4` | 2026-08-05 | done 2026-08-06 |
| Ours, V² data | `sphere_iso_log_mm_80_k2_geo_ring4` | 2026-08-05 | launched 2026-11-16 |
| Ours, V¹ data | `sphere_iso_log_mm_80_k1_geo_ring4` | 2026-08-05 | launched 2026-11-16 |
| Ours, uniform data | `sphere_iso_log_mm_80_uniform_geo_ring4` | 2026-08-05 | launched 2026-11-16 |
| Huberman†, ring 3, V⁴ data — **current main baseline** | `sphere_iso_log_mm_80_k4_deep_ring3_f32c` | done 2026-11-17 (200 epochs, best val MAE 7.0e-5) | running (floors, then no floors) |
| Huberman†, ring 4, V⁴ data — FIRST RUN, not used | `sphere_iso_log_mm_80_k4_deep_ring4_f32c_earlystop69` | cut by early stopping at epoch 69 (unstable high-LR phase: loss spikes to 764, best val MAE 2.1e-4) | done; kept only as a flagged row (‡) |
| Huberman†, ring 4, V⁴ data — RERUN, early stopping off | `sphere_iso_log_mm_80_k4_deep_ring4_f32c` | launched 2026-11-17 16:21 (gipdeep9) | auto-chained; becomes the main baseline when complete |
| Huberman†, ring 4, V² and V¹ data (early stopping off) | `sphere_iso_log_mm_80_{k2,k1}_deep_ring4_f32c` | queued (V² behind the rerun on gipdeep9; V¹ on gipdeep11 behind uniform/ring 3) | auto-chained |
| Huberman†, ring 4, uniform data | `sphere_iso_log_mm_80_uniform_deep_ring4_f32c` | launched 2026-11-16 (gipdeep9) | auto-chained |
| Huberman†, ring 3, uniform data | `sphere_iso_log_mm_80_uniform_deep_ring3_f32c` | launched 2026-11-16 (gipdeep10), preempted at epoch 32, **restarted from scratch 21:37 on gipdeep6** | auto-chained |
| Dataset-size sweep (14 runs) | `sweep_datasize/k4_{geo_ring4,deep_ring3_f32c}_n{10k,30k,100k,300k,1M,3M,full}` | W&B sweep `ugef7aja`; Huberman trials at **ring 3, early stopping off** (changed 2026-11-17 before any of them started) | per trial, automatic |
| Huberman†, full-float64 model | `…_deep_ring4` (configs exist) | **not launched** (second wave) | — |
| Second table set: doubling ladder | `../mesh_multilevel_iso_f64_k4/sphere_iso_mm_80_f64_k4_geo_ring4_f32c` | 2026-08-01 | done 2026-08; no Huberman run on this dataset |

† Huberman, Bracha, Kimmel, *Deep Accurate Solver for the Geodesic Problem* (arXiv:2602.22275) —
**our reimplementation** (`model.architecture: deep_solver`, Table-4 Model 1, 1,676,161
parameters), trained on our patches. Deviations from the paper, all deliberate and
documented in the hyper-parameter table: repo normalization (max-radius instead of
unit-mean-norm scaling), float32 model on float64 data (`_f32c`), ~8M examples instead
of 100k (the 100k point is part of the dataset-size sweep), and our own optimization
recipe (the paper states none). "ring 3" is the paper's support; "ring 4" matches ours.
The paper states no per-resolution weighting of its sphere training set, so the
**uniform** allocation is the paper-style arm and **V⁴** is the same-data-as-ours arm.

### 2.1 Huberman baseline — how it was run

```bash
# inside a 1-GPU allocation (one per node; QOS fourgpu caps the account at 4 GPUs):
nohup bash scripts/sphere_mesh/iso_log/train/train_and_eval_chain.sh \
    --variant k4 --model deep_ring4_f32c --no_floor_too > <log> 2>&1 &
```
Train (AdamW 1e-3, batch 1024, ≤200 epochs, cosine → 1e-6, patience 30, 44 workers) →
FM eval with floors → FM eval `--no_floor`, all 320 meshes each
(`scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py`, resumable).

### 2.2 Dataset-size sweep — protocol

W&B project `gaussian-patch-transformer`, sweep `sphere-iso-log-k4-datasize`
(ID in [sweep/SWEEP_ID](sweep/SWEEP_ID)); grid = {Ours, Huberman†} × N ∈ {10k, 30k, 100k,
300k, 1M, 3M, full = 6,398,720} training examples of the V⁴ ring-4 dataset.

- **One shared validation set**: the 80/20 split is taken on the full dataset first
  (seed 42), exactly as in a full-data run (`fixed_val_split`).
- **Nested subsets**: N = the first N entries of one seeded permutation of the train pool
  (10k ⊂ 30k ⊂ … ⊂ full).
- **Same optimizer-step budget**: every epoch draws as many examples as the full pool
  (`epoch_train_examples: -1`), so the LR schedule, epoch count and early-stopping
  clock are identical for every N.
- Each trial then runs the standard 320-mesh FM eval (Huberman also `--no_floor`) and
  writes `fm_summary.json`; `TRIAL_DONE` marks completion.

```bash
wandb sweep --project gaussian-patch-transformer scripts/sphere_mesh/iso_log/sweep/sweep_datasize.yaml
nohup bash scripts/sphere_mesh/iso_log/sweep/launch_agent.sh "$(cat scripts/sphere_mesh/iso_log/sweep/SWEEP_ID)" --workers 24 > <log> 2>&1 &
```

### 2.2b Preemption handling

Our jobs run in the `all` partition and can be preempted by the node owners' partitions
(gipdeep10 was, 2026-11-16 20:35 — the Huberman uniform/ring-3 run was lost at epoch 32
and restarted from scratch on gipdeep6). Since then:

- `sweep/icml_watchdog.py` (tmux `icml_watchdog`, log `_logs_icml_hosts/watchdog.log`)
  replaces a dead host allocation and restarts its Huberman chain from scratch (the dead
  run's checkpoints are kept as `<dir>.preempted_<stamp>`; never resumed).
- `sweep/run_missing_trials.py` reruns sweep trials that died with a host. Those reruns
  are ordinary W&B runs in the same project (group `sphere-iso-log-k4-datasize`, tag
  `datasize-retry`), **not** part of the sweep page — W&B does not let a run join an
  existing sweep from outside its agent. The tables read results from disk
  (`TRIAL_DONE` + `fm_summary.json`), so they are unaffected.

### 2.3 Plots

`geodesic-viz-report-mesh` skill with the new opt-in `--extra_model "LABEL=EVAL_DIR[@SUFFIX]"`
(aggregate step) adds any learned method to every graph / table / the docx:

```bash
S=~/.claude/skills/geodesic-viz-report-mesh/scripts
E=geodesic_propagation/eval_propagation_debug/sphere/mesh_multilevel_iso_log
python $S/aggregate_metrics.py --eval_dir $E/sphere_iso_log_mm_80_k4_geo_ring4 \
    --mesh_root TrainData/Sphere/mesh_multilevel_iso_log --num_sources 1 \
    --extra_model "Huberman et al. (our reimpl.)=$E/sphere_iso_log_mm_80_k4_deep_ring4_f32c" \
    --extra_model "Huberman et al. (our reimpl., no floors)=$E/sphere_iso_log_mm_80_k4_deep_ring4_f32c@_nofloor"
python $S/graphs.py  --eval_dir $E/sphere_iso_log_mm_80_k4_geo_ring4
python $S/tables.py  --eval_dir $E/sphere_iso_log_mm_80_k4_geo_ring4
```

### 2.4 Paper output

The `geodesic-paper-report` skill turns these results into the paper's tables, figures and
number macros (registry [report_presentation/paper_registry.yaml](../../../report_presentation/paper_registry.yaml),
output [report_presentation/paper_generated/](../../../report_presentation/paper_generated/), preview
`main.pdf`; Overleaf branch `auto-results` once the project is cloned to `~/overleaf/geodesic_paper`):

```bash
python ~/.claude/skills/geodesic-paper-report/scripts/paper_report.py --stage coverage   # what is pending
python ~/.claude/skills/geodesic-paper-report/scripts/paper_report.py --stage all        # tables + figures + preview
```

### 2.5 Order of accuracy and the float32 control (2026-11-17)

- **Asymptotic range.** Fitted by the report skill's rule (`graphs.auto_asymptotic_mask`).
  Since 2026-11-17 it excludes a *collapse jump*: an interval between two adjacent levels
  whose local order is a high outlier (ours V⁴: 4e-2 → 2e-1 between levels 12 and 13, local
  order 7.6). Before, that interval sat inside the range and inflated the order (V⁴ 3.83 →
  now 3.63 on levels 3–12; V² 4.30 → 2.68 on levels 5–11). The jump is in neither the
  asymptotic nor the pre-asymptotic range. `graphs.py --auto_jump_k 0` gives the old rule.
- **Both orders are always quoted** (all levels | asymptotic) — in the tables and in the
  legends of the paper figures.
- **float32 control** (`mesh_multilevel_iso_f32_k4/sphere_iso_mm_80_f32_k4_geo_ring4`, doubling
  ladder) is evaluated on levels 9–16 only; its float64 sibling on levels 2–16. The tables
  keep `--` for float32 levels 2–8. To fill them (the float64 run needed 944 min on 4 GPUs
  for the same levels; run it when the Huberman campaign has released the GPUs):

  ```bash
  srun --nodelist=<node> --gres=gpu:4 --cpus-per-task=120 --time=48:00:00 --pty bash -c \
   'cd ~/RaDe-GS && source ~/miniconda3/etc/profile.d/conda.sh && conda activate geo_splat && \
    bash scripts/sphere_mesh/iso/eval/run_eval_propagation_mesh_all.sh --model geo_ring4 --ring 4 --gpus 4 \
      --train_config models/configs/sphere/mesh_multilevel_iso_f32_k4/combined_sphere_iso_mm_80_f32_k4_geo_ring4.yaml \
      --mesh_root TrainData/Sphere/mesh_multilevel_iso --levels 8,7,6,5,4,3,2 --seed_mode none \
      --refine_passes 0 --max_parallel 4 --shapes $(seq -s, -f "sphere%g" 80 99) \
      --model_path checkpoints/sphere/mesh_multilevel_iso_f32_k4/sphere_iso_mm_80_f32_k4_geo_ring4/best_model.pth \
      --skip_existing --level_major'
  ```

### 2.6 Status 2026-11-24: all runs done

Every chain (7/7) and sweep trial (14/14) is finished and evaluated; no allocation is held.

- Supervisor report: [report.pdf](../../../report_presentation/experiments_report_2026-11-24/report.pdf)
  (`python scripts/sphere_mesh/iso_log/report/build_experiments_report.py`).
- Project record: [plans/report_sphere_icml_experiments_2026-11-16.md](../../../plans/report_sphere_icml_experiments_2026-11-16.md).
- Next round: [plans/handoff_sphere_next_round_2026-11-24.md](../../../plans/handoff_sphere_next_round_2026-11-24.md).
- Verified model table: `python scripts/sphere_mesh/iso_log/tables/collect_models.py`
  (registry `models:` in `report_presentation/paper_registry.yaml`).
- Precision-limit check: `python scripts/sphere_mesh/iso_log/analysis/precision_limit.py`.
- Orders in all tables now carry ± = the standard error of the fitted slope.
- **Caveats found while verifying:** the Huberman ring-3 UNIFORM run was cut by early stopping
  at epoch 95/200 (rerun before using it as the paper-style row); the Huberman recipe is
  unstable (training-loss spikes up to 2e9); three different networks appear in the results
  (572,162 / 968,706 / 968,705 parameters).

### 2.7 Experiment plan E1–E3 (2026-12-17 → 21): below the trained range, weighting, correction

Run by the `geodesic-experiment-run` skill from the registry
[experiment_plan.yaml](experiment_plan.yaml); helper scripts in [plan/](plan/README.md).
Checkpoints under `checkpoints/sphere/mesh_multilevel_iso_log_plan/`, evaluation trees under
`geodesic_propagation/eval_propagation_debug/sphere/mesh_multilevel_iso_log_plan/` (same directory
name). Record: [plans/report_experiment_run_E1_E3_2026-12-17.md](../../../plans/report_experiment_run_E1_E3_2026-12-17.md);
notes and `results.json`: [report_presentation/experiments_E1_E3_2026-12/](../../../report_presentation/experiments_E1_E3_2026-12/).

| Experiment | Directory name | Trained | FM eval (spheres 80–99) | MAE at h_min / h_min/8 |
|---|---|---|---|---|
| E1: reference (ours, V⁴) below the trained range | `../mesh_multilevel_iso_log/sphere_iso_log_mm_80_k4_geo_ring4` | 2026-08-05 (no new training) | 640/640, to h_min/16 (spheres) and h_min/32 (caps) | 1.41e-5 / 1.06e-5 |
| E2a: V⁴ + 1 % floor | `sphere_iso_log_mm_80_k4f1_hfmm_base_ring4` | done 2026-12-19, 150 epochs, 6 resumes | 610/610, to h_min/8 | 4.60e-5 / 6.57e-5 |
| E2b: E2a + h embedding | `sphere_iso_log_mm_80_k4f1_hfmm_hemb_ring4` | done 2026-12-19, 150 epochs, 7 resumes | 610/610 | 3.35e-5 / 7.08e-4 |
| E2c: uniform data, loss weight h⁻⁴ — **the variant to keep** | `sphere_iso_log_mm_80_uniform_hfmm_w4_ring4` | done 2026-12-20, 150 epochs, 4 resumes | 610/610 | 2.06e-5 / 1.22e-5 |
| E3a: u_FMM + h·u_C, bounded | `sphere_iso_log_mm_80_k4_hfmm_corrb_ring4` | done 2026-12-19, 150 epochs, uninterrupted | 1130/1130 (floors and `--no_floor`) | 1.75e-4 / 3.08e-4 |
| E3b: \|x − x₀\| + u₁ — negative (propagation unstable) | `sphere_iso_log_mm_80_k4_hfmm_addfac_ring4` | done 2026-12-19, early stopping at epoch 104 (best 74), 5 resumes | 1130/1130 | 7.63e-2 / 4.22e-1 |

Resumed trainings had their cosine schedule rebuilt at each resume (preemption); only E3a is an
uninterrupted run. Status and reruns: `python ~/.claude/skills/geodesic-experiment-run/scripts/exp_run.py --stage status`.

## 3. Tables

<!-- TABLES:BEGIN (generated by make_icml_tables.py — do not edit) -->

### sphere_iso_log (16 log-spaced levels, V = 6800 -> 14)

Rows pending (no complete result yet): **0** of 19. Mean ± sample std over the 20 held-out spheres; each column scaled by the power of ten in its header; best per column in bold.

**MAE per level**

| Method | L1<br>V=6800<br>h=0.047<br>×1e-5 | L2<br>V=4502<br>h=0.057<br>×1e-5 | L3<br>V=2981<br>h=0.070<br>×1e-5 | L4<br>V=1973<br>h=0.086<br>×1e-5 | L5<br>V=1306<br>h=0.106<br>×1e-5 | L6<br>V=865<br>h=0.130<br>×1e-5 | L7<br>V=573<br>h=0.160<br>×1e-4 | L8<br>V=379<br>h=0.197<br>×1e-4 | L9<br>V=251<br>h=0.242<br>×1e-4 | L10<br>V=166<br>h=0.297<br>×1e-4 | L11<br>V=110<br>h=0.364<br>×1e-4 | L12<br>V=73<br>h=0.446<br>×1e-4 | L13<br>V=48<br>h=0.548<br>×1e-4 | L14<br>V=32<br>h=0.666<br>×1e-4 | L15<br>V=21<br>h=0.817<br>×1e-4 | L16<br>V=14<br>h=0.985<br>×1e-4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMM | 1149 ± 50.1 | 1326 ± 55.9 | 1493 ± 87.4 | 1666 ± 127 | 1818 ± 125 | 1955 ± 151 | 211 ± 11.4 | 230 ± 22.9 | 244 ± 22.9 | 233 ± 19.3 | 236 ± 19.8 | 251 ± 31.8 | 231 ± 12.4 | 291 ± 46.8 | 407 ± 38.3 | 545 ± 0.00 |
| Heat method | 1140 ± 79.7 | 1250 ± 86.3 | 1352 ± 102 | 1471 ± 73.6 | 1631 ± 148 | 1879 ± 115 | 217 ± 7.86 | 264 ± 26.6 | 311 ± 31.9 | 377 ± 15.5 | 474 ± 28.4 | 626 ± 56.6 | 756 ± 12.2 | 1068 ± 96.7 | 1378 ± 104 | 1825 ± 0.00 |
| Exact polyhedral (VTP) | 35.0 ± 0.47 | 52.8 ± 0.66 | 79.5 ± 0.96 | 120 ± 2.13 | 180 ± 2.20 | 270 ± 3.03 | 40.5 ± 0.16 | 60.8 ± 0.30 | 90.7 ± 0.51 | 136 ± 0.77 | 201 ± 1.64 | 297 ± 3.28 | 437 ± 4.34 | 619 ± 26.2 | 924 ± 17.6 | 1328 ± 0.00 |
| Huberman et al.† (ring 3, V^4 data) — current baseline | 4.05 ± 0.55 | 5.66 ± 0.79 | 7.99 ± 0.99 | 11.8 ± 1.52 | 23.9 ± 2.75 | 100 ± 10.9 | 33.7 ± 1.20 | 82.8 ± 2.60 | 173 ± 5.04 | 319 ± 9.51 | 533 ± 18.3 | 837 ± 43.1 | 1264 ± 58.2 | 1713 ± 50.8 | 2314 ± 79.9 | 2494 ± 15.9 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 4.11 ± 0.59 | 5.83 ± 0.85 | 8.15 ± 1.02 | 12.0 ± 1.57 | 24.2 ± 2.80 | 101 ± 10.8 | 33.8 ± 1.19 | 82.9 ± 2.63 | 173 ± 5.08 | 319 ± 9.49 | 533 ± 18.3 | 838 ± 43.1 | 1264 ± 58.3 | 1716 ± 51.1 | 2314 ± 79.7 | 2497 ± 15.3 |
| Huberman et al.† (ring 3, uniform data) | 29.2 ± 7.02 | 33.5 ± 6.30 | 40.2 ± 6.78 | 51.0 ± 10.0 | 48.0 ± 6.22 | 49.7 ± 8.47 | 5.84 ± 1.28 | 6.46 ± 1.34 | 7.14 ± 1.13 | 9.54 ± 1.72 | 11.7 ± 2.68 | 13.8 ± 1.93 | 14.1 ± 2.57 | 15.3 ± 3.96 | 15.4 ± 5.42 | 28.8 ± 6.48 |
| &nbsp;&nbsp;+ Alg. 1 (no floors; paper-style setup) | 27.1 ± 5.47 | 30.7 ± 5.43 | 37.0 ± 6.73 | 45.8 ± 6.01 | 45.1 ± 5.19 | 48.1 ± 8.46 | 5.59 ± 1.03 | 6.30 ± 1.27 | 7.12 ± 0.99 | 9.09 ± 1.69 | 11.7 ± 2.71 | 13.8 ± 1.94 | 14.4 ± 2.80 | 16.9 ± 3.57 | 16.2 ± 4.90 | 28.9 ± 6.48 |
| Huberman et al.† (ring 4, uniform data) | 9.61 ± 1.21 | 10.3 ± 0.96 | 13.6 ± 2.08 | 15.5 ± 2.97 | 18.4 ± 2.30 | 22.0 ± 4.51 | 2.72 ± 0.43 | 3.75 ± 0.64 | 3.75 ± 0.51 | 4.75 ± 0.86 | 5.28 ± 0.84 | 5.56 ± 0.60 | 6.03 ± 1.05 | 8.38 ± 2.39 | 9.35 ± 3.48 | 9.33 ± 6.39 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 9.76 ± 1.34 | 10.5 ± 0.98 | 12.9 ± 1.89 | 14.9 ± 2.53 | 17.6 ± 2.57 | 20.8 ± 3.93 | 2.58 ± 0.30 | 3.54 ± 0.43 | 3.65 ± 0.44 | 4.53 ± 0.76 | 5.21 ± 0.81 | 5.57 ± 0.59 | 6.05 ± 1.07 | 8.91 ± 2.61 | 9.40 ± 3.48 | 9.44 ± 6.45 |
| Huberman et al.† (ring 4, V^4 data) — rerun, early stopping off | 3.81 ± 0.41 | 5.80 ± 0.66 | 8.71 ± 1.12 | 18.3 ± 2.14 | 31.2 ± 4.83 | 121 ± 12.1 | 44.9 ± 1.98 | 119 ± 3.72 | 262 ± 9.87 | 503 ± 22.6 | 860 ± 35.6 | 1365 ± 73.5 | 1936 ± 43.1 | 2245 ± 32.5 | 2388 ± 37.4 | 2458 ± 7.79 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 3.80 ± 0.39 | 5.83 ± 0.65 | 8.74 ± 1.08 | 18.4 ± 2.15 | 31.5 ± 4.94 | 121 ± 12.1 | 45.0 ± 1.99 | 119 ± 3.75 | 263 ± 9.82 | 503 ± 22.5 | 861 ± 35.5 | 1366 ± 72.9 | 1936 ± 43.1 | 2246 ± 32.1 | 2389 ± 37.6 | 2458 ± 7.78 |
| Huberman et al.† (ring 4, V^2 data) | 9.05 ± 1.10 | 11.2 ± 1.40 | 14.8 ± 2.32 | 17.8 ± 3.06 | 22.4 ± 3.39 | 29.9 ± 5.55 | 4.63 ± 0.71 | 6.60 ± 1.08 | 10.8 ± 1.62 | 17.5 ± 3.46 | 27.7 ± 3.96 | 76.4 ± 17.6 | 415 ± 41.3 | 948 ± 60.4 | 1366 ± 38.9 | 1656 ± 41.0 |
| Huberman et al.† (ring 4, V^1 data) | 13.3 ± 1.75 | 15.0 ± 1.65 | 17.6 ± 2.13 | 20.4 ± 3.51 | 25.5 ± 3.55 | 28.1 ± 2.96 | 3.51 ± 0.58 | 4.49 ± 0.69 | 6.09 ± 0.83 | 7.24 ± 0.95 | 10.4 ± 1.59 | 14.2 ± 2.23 | 21.0 ± 3.09 | 27.4 ± 4.45 | 46.0 ± 9.43 | 75.7 ± 9.80 |
| Huberman et al.† (ring 4, V^4 data) ‡ early-stopped at epoch 69 | 27.9 ± 4.45 | 21.4 ± 2.64 | 32.5 ± 5.06 | 96.2 ± 9.00 | 253 ± 11.6 | 564 ± 16.7 | 116 ± 3.21 | 211 ± 3.97 | 367 ± 10.8 | 596 ± 22.3 | 914 ± 36.3 | 1409 ± 69.9 | 1937 ± 43.7 | 2276 ± 37.6 | 2416 ± 46.3 | 2473 ± 15.6 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) ‡ | 24.6 ± 3.92 | 20.9 ± 2.05 | 37.3 ± 6.30 | 104 ± 8.23 | 262 ± 12.2 | 573 ± 17.2 | 117 ± 3.23 | 212 ± 3.94 | 368 ± 10.7 | 597 ± 22.6 | 916 ± 36.1 | 1411 ± 70.0 | 1939 ± 43.8 | 2283 ± 35.7 | 2424 ± 48.9 | 2489 ± 20.6 |
| Ours (V^4 data) | **1.41 ± 0.19** | 2.07 ± 0.24 | 4.35 ± 0.48 | 10.5 ± 0.79 | 21.2 ± 1.34 | 45.7 ± 3.89 | 8.99 ± 0.61 | 17.4 ± 1.10 | 35.2 ± 2.71 | 84.7 ± 9.21 | 190 ± 21.0 | 404 ± 67.8 | 1952 ± 58.5 | 2190 ± 34.2 | 2266 ± 50.8 | 2314 ± 51.6 |
| Ours (V^2 data) | 1.72 ± 0.29 | **2.00 ± 0.33** | **2.71 ± 0.44** | **3.72 ± 0.41** | **6.24 ± 0.59** | 11.2 ± 1.31 | 2.00 ± 0.17 | 3.29 ± 0.39 | 5.71 ± 0.52 | 9.72 ± 0.80 | 17.8 ± 1.67 | 90.5 ± 23.3 | 1141 ± 107 | 1891 ± 54.3 | 2129 ± 64.3 | 2247 ± 36.8 |
| Ours (V^1 data) | 3.02 ± 0.55 | 3.54 ± 0.65 | 4.16 ± 1.02 | 4.75 ± 0.94 | 6.83 ± 1.31 | **8.25 ± 1.76** | **1.13 ± 0.17** | **1.64 ± 0.14** | 2.47 ± 0.28 | 3.50 ± 0.46 | 4.66 ± 0.56 | 6.60 ± 0.84 | 9.46 ± 1.18 | 15.5 ± 3.77 | 26.6 ± 6.27 | 48.2 ± 1.99 |
| Ours (uniform data) | 7.53 ± 1.27 | 8.46 ± 1.80 | 9.57 ± 1.71 | 10.6 ± 2.87 | 13.4 ± 2.18 | 15.4 ± 3.41 | 1.84 ± 0.40 | 2.21 ± 0.42 | **2.37 ± 0.48** | **3.06 ± 0.48** | **3.16 ± 0.53** | **3.22 ± 0.40** | **3.21 ± 0.75** | **4.71 ± 1.85** | **4.61 ± 2.73** | **4.60 ± 3.08** |

**L∞ per level**

| Method | L1<br>V=6800<br>h=0.047<br>×1e-4 | L2<br>V=4502<br>h=0.057<br>×1e-4 | L3<br>V=2981<br>h=0.070<br>×1e-4 | L4<br>V=1973<br>h=0.086<br>×1e-4 | L5<br>V=1306<br>h=0.106<br>×1e-4 | L6<br>V=865<br>h=0.130<br>×1e-4 | L7<br>V=573<br>h=0.160<br>×1e-4 | L8<br>V=379<br>h=0.197<br>×1e-3 | L9<br>V=251<br>h=0.242<br>×1e-3 | L10<br>V=166<br>h=0.297<br>×1e-3 | L11<br>V=110<br>h=0.364<br>×1e-3 | L12<br>V=73<br>h=0.446<br>×1e-3 | L13<br>V=48<br>h=0.548<br>×1e-3 | L14<br>V=32<br>h=0.666<br>×1e-3 | L15<br>V=21<br>h=0.817<br>×1e-3 | L16<br>V=14<br>h=0.985<br>×1e-3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMM | 169 ± 12.4 | 201 ± 17.3 | 230 ± 24.9 | 262 ± 17.8 | 290 ± 18.9 | 337 ± 31.3 | 372 ± 30.8 | 42.6 ± 5.67 | 50.7 ± 4.68 | 51.3 ± 5.33 | 59.5 ± 5.97 | 70.3 ± 8.68 | 79.0 ± 12.9 | 107 ± 15.1 | 144 ± 26.5 | 118 ± 0.00 |
| Heat method | 223 ± 14.3 | 239 ± 21.3 | 257 ± 19.4 | 272 ± 18.7 | 304 ± 29.6 | 331 ± 37.2 | 362 ± 34.0 | 44.6 ± 5.30 | 51.0 ± 8.09 | 60.7 ± 6.41 | 74.2 ± 7.32 | 98.4 ± 14.3 | 114 ± 10.1 | 186 ± 41.0 | 223 ± 37.8 | 245 ± 0.00 |
| Exact polyhedral (VTP) | 7.48 ± 0.14 | 11.2 ± 0.15 | 17.1 ± 0.29 | 25.7 ± 0.51 | 38.9 ± 0.74 | 58.0 ± 1.56 | 87.6 ± 2.36 | 13.1 ± 0.32 | 19.5 ± 0.62 | 29.7 ± 0.99 | 43.8 ± 1.90 | 65.5 ± 3.44 | 98.7 ± 4.50 | 147 ± 7.94 | 212 ± 12.4 | 267 ± 0.00 |
| Huberman et al.† (ring 3, V^4 data) — current baseline | 3.06 ± 1.18 | 4.01 ± 1.65 | 4.71 ± 1.51 | 6.13 ± 1.74 | 12.8 ± 6.57 | 33.4 ± 4.67 | 91.8 ± 5.62 | 20.4 ± 1.12 | 40.6 ± 2.86 | 73.4 ± 5.67 | 118 ± 7.97 | 197 ± 18.3 | 315 ± 26.8 | 464 ± 47.2 | 697 ± 97.4 | 725 ± 4.37 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 3.03 ± 1.19 | 4.02 ± 1.61 | 4.80 ± 1.52 | 6.14 ± 1.76 | 12.8 ± 6.55 | 33.6 ± 4.65 | 91.7 ± 5.77 | 20.4 ± 1.11 | 40.8 ± 2.92 | 73.6 ± 5.88 | 118 ± 7.99 | 197 ± 18.3 | 315 ± 26.8 | 464 ± 46.7 | 697 ± 97.4 | 725 ± 4.77 |
| Huberman et al.† (ring 3, uniform data) | 12.4 ± 1.91 | 15.2 ± 2.45 | 16.7 ± 2.48 | 22.7 ± 3.43 | 24.0 ± 4.50 | 26.4 ± 9.92 | 36.5 ± 10.0 | 4.14 ± 1.21 | 4.76 ± 1.44 | 5.45 ± 1.74 | 6.53 ± 1.75 | 5.92 ± 2.23 | 5.40 ± 1.69 | 4.47 ± 1.44 | 4.99 ± 1.75 | 10.2 ± 3.04 |
| &nbsp;&nbsp;+ Alg. 1 (no floors; paper-style setup) | 12.2 ± 1.79 | 14.3 ± 2.48 | 16.0 ± 2.87 | 22.2 ± 3.72 | 23.6 ± 5.22 | 25.9 ± 10.6 | 36.5 ± 9.99 | 4.14 ± 1.20 | 4.76 ± 1.44 | 5.35 ± 1.70 | 6.48 ± 1.82 | 5.92 ± 2.23 | 5.43 ± 1.78 | 4.97 ± 1.29 | 5.16 ± 1.69 | 10.2 ± 3.04 |
| Huberman et al.† (ring 4, uniform data) | 10.9 ± 4.55 | 13.3 ± 7.46 | 18.4 ± 7.87 | 18.7 ± 10.6 | 32.0 ± 11.0 | 39.2 ± 10.5 | 43.7 ± 12.4 | 4.95 ± 1.25 | 3.89 ± 1.52 | 4.12 ± 1.06 | 3.29 ± 1.28 | 2.25 ± 0.52 | 2.16 ± 0.58 | 2.88 ± 0.93 | 3.57 ± 1.56 | **3.80 ± 2.40** |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 10.4 ± 4.65 | 12.4 ± 7.65 | 17.7 ± 8.54 | 17.8 ± 11.0 | 30.8 ± 12.3 | 38.8 ± 10.7 | 43.7 ± 12.4 | 4.84 ± 1.29 | 3.85 ± 1.54 | 3.92 ± 1.14 | 3.27 ± 1.29 | 2.25 ± 0.52 | 2.16 ± 0.58 | 3.05 ± 1.00 | 3.57 ± 1.56 | 3.80 ± 2.40 |
| Huberman et al.† (ring 4, V^4 data) — rerun, early stopping off | 2.87 ± 1.08 | 4.39 ± 1.26 | 4.67 ± 1.15 | 8.12 ± 1.69 | 12.6 ± 2.58 | 34.0 ± 3.42 | 108 ± 6.42 | 27.3 ± 1.93 | 62.5 ± 5.84 | 132 ± 17.7 | 248 ± 19.0 | 389 ± 32.9 | 611 ± 63.2 | 809 ± 66.9 | 927 ± 142 | 715 ± 1.43 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 2.78 ± 1.04 | 4.53 ± 1.49 | 4.73 ± 1.08 | 8.16 ± 1.67 | 12.8 ± 2.37 | 34.2 ± 3.50 | 108 ± 6.26 | 27.4 ± 1.94 | 62.4 ± 5.83 | 132 ± 17.6 | 248 ± 20.2 | 389 ± 33.2 | 611 ± 63.2 | 809 ± 66.9 | 927 ± 142 | 715 ± 1.43 |
| Huberman et al.† (ring 4, V^2 data) | 4.64 ± 0.96 | 6.18 ± 1.50 | 7.16 ± 1.40 | 8.90 ± 1.67 | 9.99 ± 2.22 | 14.3 ± 7.37 | 20.3 ± 5.24 | 3.01 ± 1.36 | 5.00 ± 3.20 | 6.95 ± 1.56 | 12.0 ± 4.76 | 47.3 ± 20.1 | 195 ± 41.7 | 427 ± 120 | 643 ± 140 | 467 ± 16.2 |
| Huberman et al.† (ring 4, V^1 data) | 6.10 ± 1.20 | 6.78 ± 1.58 | 7.59 ± 1.61 | 7.76 ± 1.27 | 11.1 ± 2.21 | 13.0 ± 4.83 | 15.3 ± 3.43 | 2.01 ± 0.83 | 2.72 ± 1.95 | 2.88 ± 0.51 | 4.17 ± 0.97 | 6.82 ± 4.86 | 6.76 ± 0.97 | 8.56 ± 2.36 | 14.1 ± 2.73 | 27.7 ± 0.83 |
| Huberman et al.† (ring 4, V^4 data) ‡ early-stopped at epoch 69 | 14.4 ± 4.64 | 13.4 ± 1.81 | 19.0 ± 2.82 | 39.0 ± 5.84 | 79.6 ± 11.1 | 159 ± 14.7 | 309 ± 28.1 | 52.4 ± 3.55 | 88.7 ± 5.86 | 148 ± 16.9 | 238 ± 19.9 | 399 ± 30.1 | 580 ± 54.2 | 785 ± 76.8 | 918 ± 144 | 703 ± 3.95 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) ‡ | 13.7 ± 4.82 | 13.5 ± 2.87 | 19.7 ± 3.16 | 40.7 ± 5.68 | 80.9 ± 11.0 | 160 ± 15.0 | 307 ± 22.4 | 53.2 ± 3.60 | 89.3 ± 6.45 | 148 ± 16.5 | 239 ± 20.5 | 400 ± 30.1 | 580 ± 54.1 | 784 ± 77.1 | 918 ± 144 | 704 ± 3.76 |
| Ours (V^4 data) | **1.48 ± 0.58** | 2.01 ± 0.93 | **2.45 ± 0.77** | 3.75 ± 0.73 | 7.85 ± 1.97 | 14.1 ± 2.77 | 28.9 ± 7.43 | 5.64 ± 1.94 | 14.5 ± 3.62 | 42.1 ± 10.2 | 84.7 ± 14.2 | 229 ± 110 | 968 ± 71.9 | 1044 ± 104 | 948 ± 141 | 730 ± 0.00 |
| Ours (V^2 data) | 1.61 ± 0.61 | **1.81 ± 0.63** | 2.46 ± 1.50 | **2.31 ± 0.71** | **3.62 ± 1.44** | **5.36 ± 2.75** | **8.44 ± 2.22** | 1.31 ± 0.49 | 2.58 ± 2.75 | 3.29 ± 0.59 | 6.09 ± 1.22 | 77.3 ± 28.3 | 567 ± 112 | 807 ± 91.5 | 947 ± 140 | 730 ± 0.00 |
| Ours (V^1 data) | 2.99 ± 1.27 | 3.22 ± 1.13 | 4.35 ± 2.07 | 4.48 ± 1.82 | 6.84 ± 2.00 | 7.61 ± 4.39 | 8.74 ± 3.11 | **1.24 ± 0.38** | **1.89 ± 1.32** | **1.80 ± 0.27** | **1.79 ± 0.24** | 2.86 ± 1.86 | 3.92 ± 1.09 | 6.89 ± 1.58 | 12.8 ± 2.97 | 27.8 ± 1.14 |
| Ours (uniform data) | 10.9 ± 4.46 | 13.5 ± 7.39 | 18.1 ± 8.10 | 18.6 ± 10.8 | 31.8 ± 11.4 | 38.9 ± 10.1 | 43.3 ± 12.5 | 4.93 ± 1.26 | 3.81 ± 1.56 | 4.08 ± 1.05 | 3.06 ± 1.41 | **1.82 ± 0.54** | **1.52 ± 0.55** | **2.57 ± 1.00** | **3.12 ± 1.92** | 3.81 ± 2.46 |

**Order of accuracy** (log–log slope vs mean edge length; asymptotic range auto-detected on the MAE curve by the report skill's rule — since 2026-11-17 it EXCLUDES the one-level collapse jump of a learned solver outside its training resolutions; pre-asymptotic = coarser levels; a row evaluated on part of the ladder is fitted on those levels only; ± = standard error of the fitted slope)

| Method | MAE all | MAE asympt. (levels) | MAE pre-as. (levels) | L∞ all | L∞ asympt. | L∞ pre-as. |
|---|---|---|---|---|---|---|
| FMM | 0.37 ± 0.04 | 0.60 ± 0.03 (L1--4) | 0.35 ± 0.06 (L4--16) | 0.66 ± 0.02 | 0.71 ± 0.03 | 0.68 ± 0.04 |
| Heat method | 0.91 ± 0.05 | 1.13 ± 0.04 (L6--16) | -- | 0.82 ± 0.05 | 1.06 ± 0.05 | -- |
| Exact polyhedral (VTP) | 1.94 ± 0.01 | 1.94 ± 0.01 (L1--16) | -- | 1.96 ± 0.01 | 1.96 ± 0.01 | -- |
| Huberman et al.† (ring 3, V^4 data) — current baseline | 3.27 ± 0.17 | 2.31 ± 0.14 (L8--15) | 0.40 (L15--16) | 2.92 ± 0.12 | 2.45 ± 0.08 | 0.21 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 3.27 ± 0.17 | 2.31 ± 0.14 (L8--15) | 0.41 (L15--16) | 2.92 ± 0.11 | 2.45 ± 0.08 | 0.21 |
| Huberman et al.† (ring 3, uniform data) | 0.66 ± 0.04 | 0.90 ± 0.08 (L1--4) | 0.68 ± 0.05 (L4--16) | 0.56 ± 0.06 | 0.92 ± 0.13 | 0.46 ± 0.08 |
| &nbsp;&nbsp;+ Alg. 1 (no floors; paper-style setup) | 0.70 ± 0.03 | 0.92 ± 0.06 (L7--12) | 0.80 ± 0.29 (L12--16) | 0.59 ± 0.06 | 0.54 ± 0.09 | 0.52 ± 0.46 |
| Huberman et al.† (ring 4, uniform data) | 0.78 ± 0.02 | 0.96 ± 0.07 (L3--8) | 0.63 ± 0.05 (L8--16) | 0.25 ± 0.10 | 1.07 ± 0.16 | -0.21 ± 0.17 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 0.80 ± 0.02 | 0.95 ± 0.07 (L3--8) | 0.68 ± 0.05 (L8--16) | 0.27 ± 0.10 | 1.10 ± 0.17 | -0.18 ± 0.17 |
| Huberman et al.† (ring 4, V^4 data) — rerun, early stopping off | 3.32 ± 0.20 | 3.89 ± 0.17 (L1--13) | 0.40 ± 0.10 (L13--16) | 3.09 ± 0.16 | 3.48 ± 0.15 | 0.32 ± 0.44 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) | 3.32 ± 0.20 | 3.89 ± 0.17 (L1--13) | 0.40 ± 0.10 (L13--16) | 3.08 ± 0.16 | 3.48 ± 0.15 | 0.32 ± 0.44 |
| Huberman et al.† (ring 4, V^2 data) | 2.63 ± 0.20 | 2.07 ± 0.07 (L5--11) | 2.31 ± 0.51 (L13--16) | 2.55 ± 0.21 | 2.00 ± 0.06 | 1.56 ± 0.88 |
| Huberman et al.† (ring 4, V^1 data) | 1.27 ± 0.07 | 1.64 ± 0.08 (L7--16) | -- | 1.18 ± 0.06 | 1.45 ± 0.11 | -- |
| Huberman et al.† (ring 4, V^4 data) ‡ early-stopped at epoch 69 | 2.60 ± 0.16 | 3.03 ± 0.18 (L3--13) | 0.40 ± 0.11 (L13--16) | 2.41 ± 0.11 | 2.78 ± 0.08 | 0.38 ± 0.47 |
| &nbsp;&nbsp;+ Alg. 1 (no floors) ‡ | 2.60 ± 0.16 | 2.98 ± 0.17 (L3--13) | 0.41 ± 0.11 (L13--16) | 2.41 ± 0.11 | 2.76 ± 0.08 | 0.38 ± 0.46 |
| Ours (V^4 data) | 3.53 ± 0.11 | 3.63 ± 0.04 (L3--12) | 0.28 ± 0.08 (L13--16) | 3.38 ± 0.16 | 3.75 ± 0.13 | -0.48 ± 0.28 |
| Ours (V^2 data) | 3.50 ± 0.24 | 2.68 ± 0.03 (L5--11) | 1.10 ± 0.38 (L13--16) | 3.24 ± 0.30 | 2.30 ± 0.08 | 0.47 ± 0.50 |
| Ours (V^1 data) | 1.63 ± 0.07 | 1.86 ± 0.06 (L7--15) | -- | 1.31 ± 0.09 | 1.46 ± 0.17 | -- |
| Ours (uniform data) | 0.63 ± 0.03 | 0.82 ± 0.03 (L5--8) | 0.48 ± 0.06 (L8--16) | 0.19 ± 0.12 | 0.69 ± 0.07 | -0.27 ± 0.24 |

### sphere_iso doubling ladder (15 evaluated levels, V = 217600 -> 14)

Rows pending (no complete result yet): **1** of 6. Mean ± sample std over the 20 held-out spheres; each column scaled by the power of ten in its header; best per column in bold.

**MAE per level**

| Method | L2<br>V=217600<br>h=0.008<br>×1e-6 | L3<br>V=108800<br>h=0.012<br>×1e-5 | L4<br>V=54400<br>h=0.016<br>×1e-5 | L5<br>V=27200<br>h=0.023<br>×1e-5 | L6<br>V=13600<br>h=0.033<br>×1e-5 | L7<br>V=6800<br>h=0.047<br>×1e-4 | L8<br>V=3400<br>h=0.066<br>×1e-4 | L9<br>V=1700<br>h=0.093<br>×1e-4 | L10<br>V=850<br>h=0.131<br>×1e-3 | L11<br>V=425<br>h=0.186<br>×1e-3 | L12<br>V=212<br>h=0.263<br>×1e-3 | L13<br>V=108<br>h=0.368<br>×1e-2 | L14<br>V=54<br>h=0.517<br>×1e-2 | L15<br>V=27<br>h=0.724<br>×1e-2 | L16<br>V=14<br>h=0.985<br>×1e-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMM | 3223 ± 71.1 | 421 ± 7.22 | 544 ± 12.0 | 696 ± 21.9 | 878 ± 26.6 | 110 ± 4.95 | 135 ± 3.86 | 163 ± 5.31 | 19.1 ± 0.91 | 21.5 ± 1.23 | 23.4 ± 1.76 | 2.50 ± 0.22 | 2.68 ± 0.32 | **2.26 ± 0.27** | **4.22 ± 0.37** |
| Heat method | 4777 ± 297 | 513 ± 42.1 | 545 ± 33.4 | 599 ± 68.9 | 645 ± 48.7 | 76.2 ± 5.88 | 91.2 ± 5.83 | 116 ± 8.88 | 15.3 ± 0.88 | 20.7 ± 0.98 | 29.9 ± 1.44 | 4.52 ± 0.25 | -- | -- | 17.7 ± 0.45 |
| Exact polyhedral (VTP) | **5.71 ± 0.41** | 1.18 ± 0.11 | 2.34 ± 0.19 | 4.82 ± 0.68 | 9.18 ± 0.86 | 1.82 ± 0.17 | 3.66 ± 0.37 | **7.19 ± 0.81** | **1.42 ± 0.21** | **2.79 ± 0.38** | **5.50 ± 1.04** | **1.04 ± 0.14** | **1.87 ± 0.34** | 3.09 ± 0.49 | 5.09 ± 1.21 |
| Huberman et al.† | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Ours (V^4 data, f64 pipeline) | 11.2 ± 1.07 | **1.04 ± 0.15** | **1.26 ± 0.14** | **2.73 ± 0.37** | **6.10 ± 0.57** | **1.40 ± 0.13** | **3.08 ± 0.34** | 7.60 ± 1.77 | 1.94 ± 0.88 | 5.25 ± 1.66 | 14.5 ± 3.94 | 3.12 ± 0.59 | 5.27 ± 1.96 | 4.46 ± 1.75 | 5.71 ± 2.19 |
| Ours (V^4 data, f32 pipeline) | -- | -- | -- | -- | -- | -- | -- | 8.02 ± 1.64 | 1.99 ± 0.80 | 5.37 ± 1.53 | 15.1 ± 3.54 | 3.24 ± 0.52 | 5.21 ± 2.26 | 4.37 ± 1.79 | 5.78 ± 2.15 |

**L∞ per level**

| Method | L2<br>V=217600<br>h=0.008<br>×1e-5 | L3<br>V=108800<br>h=0.012<br>×1e-5 | L4<br>V=54400<br>h=0.016<br>×1e-5 | L5<br>V=27200<br>h=0.023<br>×1e-4 | L6<br>V=13600<br>h=0.033<br>×1e-4 | L7<br>V=6800<br>h=0.047<br>×1e-4 | L8<br>V=3400<br>h=0.066<br>×1e-4 | L9<br>V=1700<br>h=0.093<br>×1e-3 | L10<br>V=850<br>h=0.131<br>×1e-3 | L11<br>V=425<br>h=0.186<br>×1e-3 | L12<br>V=212<br>h=0.263<br>×1e-2 | L13<br>V=108<br>h=0.368<br>×1e-2 | L14<br>V=54<br>h=0.517<br>×1e-2 | L15<br>V=27<br>h=0.724<br>×1e-2 | L16<br>V=14<br>h=0.985<br>×1e-2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FMM | 446 ± 22.5 | 601 ± 29.1 | 777 ± 34.2 | 105 ± 8.01 | 135 ± 6.13 | 179 ± 9.89 | 223 ± 9.95 | 28.4 ± 0.83 | 36.9 ± 3.19 | 45.6 ± 3.06 | 5.31 ± 0.58 | 6.72 ± 0.81 | 8.26 ± 0.79 | 7.12 ± 2.07 | **6.06 ± 1.01** |
| Heat method | 1067 ± 115 | 1141 ± 116 | 1160 ± 122 | 126 ± 17.8 | 131 ± 13.0 | 150 ± 14.0 | 170 ± 13.1 | 20.3 ± 1.83 | 25.7 ± 2.33 | 33.3 ± 3.07 | 4.61 ± 0.39 | 6.80 ± 0.68 | -- | -- | 19.7 ± 0.98 |
| Exact polyhedral (VTP) | **1.31 ± 0.16** | **2.69 ± 0.30** | **5.27 ± 0.66** | **1.09 ± 0.18** | **2.11 ± 0.28** | **4.19 ± 0.48** | **8.73 ± 1.05** | **1.68 ± 0.27** | **3.46 ± 0.60** | **6.69 ± 1.05** | **1.36 ± 0.26** | **2.56 ± 0.44** | **4.46 ± 0.90** | **7.00 ± 1.48** | 10.1 ± 5.88 |
| Huberman et al.† | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- | -- |
| Ours (V^4 data, f64 pipeline) | 16.2 ± 6.80 | 22.5 ± 11.9 | 27.9 ± 7.93 | 4.11 ± 1.38 | 6.61 ± 2.09 | 14.5 ± 7.43 | 51.0 ± 104 | 36.6 ± 40.0 | 54.3 ± 60.0 | 142 ± 70.2 | 20.7 ± 3.64 | 21.4 ± 2.01 | 21.8 ± 9.27 | 18.2 ± 8.31 | 15.0 ± 12.5 |
| Ours (V^4 data, f32 pipeline) | -- | -- | -- | -- | -- | -- | -- | 35.3 ± 38.9 | 51.2 ± 56.6 | 134 ± 68.2 | 20.5 ± 3.01 | 22.2 ± 1.77 | 22.0 ± 10.0 | 18.2 ± 8.32 | 15.0 ± 12.5 |

**Order of accuracy** (log–log slope vs mean edge length; asymptotic range auto-detected on the MAE curve by the report skill's rule — since 2026-11-17 it EXCLUDES the one-level collapse jump of a learned solver outside its training resolutions; pre-asymptotic = coarser levels; a row evaluated on part of the ladder is fitted on those levels only; ± = standard error of the fitted slope)

| Method | MAE all | MAE asympt. (levels) | MAE pre-as. (levels) | L∞ all | L∞ asympt. | L∞ pre-as. |
|---|---|---|---|---|---|---|
| FMM | 0.48 ± 0.03 | 0.67 ± 0.02 (L2--9) | 0.29 ± 0.07 (L9--16) | 0.61 ± 0.04 | 0.76 ± 0.01 | 0.38 ± 0.09 |
| Heat method | 0.70 ± 0.07 | 1.09 ± 0.07 (L8--16) | -- | 0.56 ± 0.06 | 0.92 ± 0.05 | -- |
| Exact polyhedral (VTP) | 1.92 ± 0.02 | 1.92 ± 0.02 (L2--16) | -- | 1.92 ± 0.03 | 1.92 ± 0.03 | -- |
| Huberman et al.† | -- | -- | -- | -- | -- | -- |
| Ours (V^4 data, f64 pipeline) | 2.13 ± 0.09 | 2.54 ± 0.04 (L5--14) | 0.11 ± 0.37 (L14--16) | 1.82 ± 0.16 | 2.32 ± 0.24 | -0.58 ± 0.03 |
| Ours (V^4 data, f32 pipeline) | 1.87 ± 0.24 (L9--16) | 2.52 ± 0.13 (L9--14) | 0.15 ± 0.41 (L14--16) | 0.64 ± 0.23 | 1.17 ± 0.24 | -0.59 ± 0.02 |

### Dataset-size scaling (W&B sweep `sphere-iso-log-k4-datasize`)

N = number of training examples (nested subsets of one fixed train pool; shared validation set; identical optimizer-step budget). FM = full fast-marching eval on the 20 held-out spheres. A cell is filled only when the trial finished and all 320 eval meshes exist.

| N (train examples) | Ours: val MAE | Ours: FM MAE (all levels) | Ours: FM MAE L1 | Ours: FM MAE L6 | Ours: FM MAE L11 | Ours: FM MAE L16 | Huberman et al.†: val MAE | Huberman et al.†: FM MAE (all levels) | Huberman et al.†: FM MAE L1 | Huberman et al.†: FM MAE L6 | Huberman et al.†: FM MAE L11 | Huberman et al.†: FM MAE L16 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10k | 1.56e-04 | 8.53e-02 | 1.47e-04 | 1.39e-03 | 1.05e-01 | 2.56e-01 | 2.12e-04 | 6.76e-02 | 2.33e-04 | 4.80e-03 | 6.31e-02 | 2.44e-01 |
| 30k | 6.60e-05 | 7.72e-02 | 5.39e-05 | 7.99e-04 | 6.44e-02 | 2.55e-01 | 1.47e-04 | 6.27e-02 | 1.32e-04 | 3.90e-03 | 5.53e-02 | 2.42e-01 |
| 100k | 4.40e-05 | 7.33e-02 | 2.81e-05 | 6.26e-04 | 4.43e-02 | 2.55e-01 | 1.56e-04 | 6.46e-02 | 1.27e-04 | 4.59e-03 | 5.49e-02 | 2.54e-01 |
| 300k | 3.30e-05 | 7.45e-02 | 1.88e-05 | 5.75e-04 | 5.24e-02 | 2.55e-01 | 1.14e-04 | 6.40e-02 | 1.03e-04 | 3.72e-03 | 5.70e-02 | 2.52e-01 |
| 1M | 3.20e-05 | 5.57e-02 | 1.89e-05 | 5.60e-04 | 1.95e-02 | 2.23e-01 | 1.25e-04 | 6.17e-02 | 1.07e-04 | 4.04e-03 | 5.21e-02 | 2.47e-01 |
| 3M | 2.90e-05 | 5.58e-02 | 1.34e-05 | 5.35e-04 | 2.71e-02 | 2.27e-01 | 1.55e-04 | 6.05e-02 | 1.33e-04 | 4.05e-03 | 5.50e-02 | 2.44e-01 |
| 6.4M (full) | 3.10e-05 | 5.80e-02 | 2.34e-05 | 6.07e-04 | 1.97e-02 | 2.35e-01 | 6.90e-05 | 6.28e-02 | 4.50e-05 | 1.01e-03 | 5.71e-02 | 2.50e-01 |

### Hyper-parameters

**Training**

|  | Ours (transformer) | Huberman et al.† |
|---|---|---|
| Architecture | Transformer encoder, 2 layers, width 128, 8 heads, MLP ratio 4, CLS + max pool | residual point-MLP 4→128→256→512, max pool, MLP head 1024/512/256/1 |
| Parameters | 572,162 | 1,676,161 |
| Input per neighbour | (x,y,z,u) of visited neighbours, sorted by geodesic-from-centre | (x,y,z,u) of visited neighbours |
| Positional encoding | sinusoidal, geodesic-from-centre (learnable scale) | none (permutation-invariant set) |
| Neighbourhood | ring 4 (max. 60 neighbours) | ring 3 (max. 35 neighbours) |
| Model precision | float32 (float64 data, normalization and loss) | float32 (float64 data, normalization and loss) |
| Optimizer | AdamW | AdamW |
| Learning rate | 0.00015 | 0.001 |
| Schedule | 10-epoch linear warm-up, cosine to 5e-07 | cosine to 1e-06 |
| Batch size | 512 | 1024 |
| Epochs (max) | 150 | 200 |
| Early stopping | patience 30 epochs (val. MAE) | patience 30 epochs (val. MAE) |
| Weight decay | 5e-05 | 0.0001 |
| Gradient clipping | 1 | 1 |
| Dropout | 0.0001 | none |
| Loss | MSE | MSE |
| Augmentation | canonical (PCA) rotation; context dropout (p=0.5) that never removes neighbours closer than the nearest ring-1 neighbour | canonical (PCA) rotation; context dropout (p=0.5) that never removes neighbours closer than the nearest ring-1 neighbour |
| Train / val split | 80 / 20 | 80 / 20 |
| Seed | 42 | 42 |

**Data (`sphere_iso_log`)**

| Item | Value |
|---|---|
| Surfaces | 100 unit spheres, isotropic force-relaxed triangulations (edge-length CV <10%, min. angle ≥25^\circ) |
| Train / held-out | spheres 0–79 / spheres 80–99 |
| Mesh levels | 16, log-spaced: V = 6800, 4502, 2981, 1973, 1306, 865, 573, 379, 251, 166, 110, 73, 48, 32, 21, 14 |
| Ground truth | analytic great-circle distance arccos(u· v), float64 |
| Sources per (sphere, level) | 1 per patch-generation iteration (farthest-point sampled pool of 128) |
| Targets per iteration | 20 |
| Examples | ≈ 8.0×10^6 per ring (7,998,400 for V^4) |
| Allocation across levels | ∝ V^{k}, k∈{0,1,2,4} (uniform, V^1, V^2, V^4); no floor |
| Neighbourhood | mesh k-ring; neighbours ranked by exact (MMP) geodesic distance from the centre |
| Stored / model neighbour cap | ring 3: 44 / 35; ring 4: 72 / 60 |
| Normalization | two-stage: shift by the minimum visited distance and scale by the mean edge length; then per-patch centring and max-radius scaling; canonical (PCA) rotation |
| Precision | float64 patches, labels and normalization |

**Inference / evaluation**

| Item | Value |
|---|---|
| Propagation | fast marching (heap-ordered front); learned local solver replaces the update step |
| Front expansion | 1-ring of each accepted vertex; all front vertices whose stencil contains it are re-predicted |
| Source initialization | source at 0; its 1-ring enters the front with the Euclidean distance as initial estimate and is re-predicted by the solver |
| Floors on the solver output (default) | max with the Euclidean distance to the source, the largest accepted distance, and the smallest visited-neighbour distance |
| Algorithm 1 variant (no floors) | solver output accepted as is, as in Huberman et al. |
| Batching | 64 front vertices per forward pass |
| Refinement passes | none |
| Sources per test mesh | 1 (fixed across methods) |
| Test meshes | 20 held-out spheres × 16 levels = 320 |
| Classical baselines | FMM, heat method, exact polyhedral geodesics (VTP), each on the same mesh and source |

<!-- TABLES:END -->
