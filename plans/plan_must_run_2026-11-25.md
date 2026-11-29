# Plan: must-run batch + TOSCA log-ladder rebuild + SMAL/SMPL datasets — 2026-11-25

Status: **IN PROGRESS** (started 2026-11-25).
Context: [report.pdf](../report_presentation/experiments_report_2026-11-24/report.pdf),
[handoff_sphere_next_round_2026-11-24.md](handoff_sphere_next_round_2026-11-24.md).

## Request (user, 2026-11-25)

"Run now the must-run experiments on the GPUs available to me (gipdeep12 and gipdeep11,
4 GPUs); then do the TOSCA rebuild to log space (like the current TOSCA, but with a
log-space ladder like the spheres, float32 [network] and outward float64, and k4 like the
spheres) — basically add to TOSCA all the last sphere improvements; then start generating
the butterfly dataset from SMAL and SMPL exactly like TOSCA. Work." The user will ask the
supervisor for more GPUs.

## Phase A — must-run batch on spheres (RUNNING)

Ten trainings, each a copy of an already-run config with only the named keys changed
(`scripts/sphere_mesh/iso_log/mustrun/make_configs.py`). Every chain = train → FM eval on
spheres 80–99 × 16 levels (`train/train_and_eval_chain.sh` via `mustrun/chain_after.sh`).

| Host (tmux / node / CPUs) | Chain (`<variant>:<model>`) | Purpose |
|---|---|---|
| `must_host_a` gipdeep12 / 62 | `k4:geo_ring4_s43`, `k4:geo_ring4_s44` | seed repeats of ours V⁴ |
| `must_host_b` gipdeep12 / 62 | `k4:geo_ring3`, `k4:none_ring4` | ours with ring 3; ours without positional encoding |
| `must_host_c` gipdeep11 / 50 | `k4:deep_ring3_f32c_s43`, `k4:deep_ring3_f32c_s44`; then `k4:deep_ring3_f32c_lr1e4w10` | seed repeats of the main baseline; baseline tuning |
| `must_host_d` gipdeep11 / 50 | `uniform:deep_ring3_f32c_noes` (+ `--no_floor`), `k4:deep_ring3_f32c_lr3e4w10`; then `k4:deep_ring3_f32c_lr1e3w10` | paper-style run without early stopping; baseline tuning |

- Launched 2026-11-25 00:40; jobs 124528–124531. Logs:
  `geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/chain_<variant>_<model>.log`.
- Watchdog: tmux `icml_watchdog` (state `watchdog_state.json`; the previous campaign's state
  is saved as `watchdog_state.campaign_2026-11-16.json`). A preempted chain restarts from scratch.
- All new Huberman runs have early stopping OFF. `training.seed` seeds the train/val split
  only (the trainer does not seed initialisation or data order) — a "seed repeat" is another
  split + another initialisation + another data order.
- NOT in this batch: a Euclidean-distance positional encoding (needs a small model change;
  `none` is the ablation that runs now).
- When a run finishes: its row appears in the paper output by itself (registry rows added,
  hidden while empty). The early-stopped `uniform_deep_ring3_f32c` stays in place until the
  `_noes` rerun is complete, then the registry rows `hub_uni_r3*` switch to it.

## Phase B — TOSCA with the sphere recipe

Decisions (user): log-spaced ladder like the spheres; float64 data path with a float32
network; examples ∝ V⁴; otherwise "like the current TOSCA".

Decisions taken while building (2026-11-25; the user said "work"):

| # | Decision | Why |
|---|---|---|
| B1 | New geometry root `TrainData/TOSCA/mesh_multilevel_log_v2`: 16 levels, V = 217,600 → 850 in geometric progression (ratio 1.447): 217600, 150352, 103887, 71781, 49598, 34270, 23679, 16361, 11305, 7811, 5397, 3729, 2577, 1780, 1230, 850 | same range as the evaluated v2 levels, 16 levels like the spheres |
| B2 | L0, the 64 sources and the VTP distances are REUSED (L0 dir symlinked; level 1 = the existing `level_1_v217600`, hard-linked); levels 2–16 = cascade `decimate_subset_qem` with the sources LOCKED + index transfer. No new VTP. Builder `scripts/tosca/subdivide_mesh/build_log_ladder_v2.py` (reuses `extend_coarse_levels_v2.py` helpers) | re-running the v2 builder would re-select the sources and invalidate the ground truth |
| B3 | A level that fails the build gate (a shortcut edge, non-manifold edge, >4% new boundary) is retried without edge flips, then with the target moved by 1…16%; the first clean attempt is kept | 82/84 shapes were clean at attempt 0; `centaur5` level 10 → 8,748 (target 7,811), `michael12` level 3 → 109,081 (target 103,887) |
| B4 | 18 EVAL-ONLY shapes (≈20% of each animal's poses): cat8, cat10, centaur5, david12, david13, dog8, dog10, gorilla14, horse16, horse17, michael16–19, victoria23–25, wolf2; 66 train | sphere recipe (the old TOSCA model was evaluated on its training shapes). Poses of one animal are one subject: this tests unseen poses |
| B5 | Dataset `tosca_log_v2_k4`: `dtype: float64`, `proportional_power: 4` (8M examples/ring → levels 1–7 only: 77.2 / 17.6 / 4.0 / 0.9 / 0.2 / 0.05 / 0.02 %), `num_sources: 1`, `geo_center_norm_scale: max_neighbors`, `use_r1_min_val`, mmp PE, rings 3 and 4 only | "all the last sphere improvements" |
| B6 | Models = the sphere configs with the dataset swapped: 2-layer transformer ring 4 (f64 data / f32 network) and Huberman ring 3 (early stopping off) | one network for spheres and TOSCA |
| B7 | The ground truth and the mesh coordinates stay float32 ON DISK | float64 labels would need new VTP on L0 (≈4 h per shape); errors on TOSCA are ≥1e-2, five orders above float32 resolution |

Scripts: `scripts/tosca/subdivide_mesh/build_log_ladder_v2{.py,_fanout.sh}`,
`scripts/tosca/subdivide_mesh/mesh_multilevel_log_v2/` (`make_selectors_and_iters.py`,
`make_dataset_configs.py`, `make_model_configs.py`, `generate_patches_perlevel_log_v2.sh`,
`fanout_per_shape.sh`). Configs: `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_log_v2_k4/`,
`models/configs/tosca/mesh_multilevel_log_v2/`.

## Phase C — SMAL / SMPL datasets "exactly like TOSCA"

BLOCKED on input: no SMAL or SMPL model file exists on this machine and both are
licence-gated downloads (registration at the MPI sites). The user must place the files.

## Log

- 2026-11-25 00:40 — Phase A launched (8 chains running, 2 queued behind them).
- 2026-11-25 01:15 — Phase B geometry: 84/84 shapes built clean (20 CPU jobs, ≈2.5 min/shape).
- 2026-11-25 01:20 — launched `validate_l0_v2.py` (all levels) and the exact ring-size scan
  (levels 1–7, rings 3/4) for all 84 shapes (tmux `tosca_log_validate`, `tosca_log_rings`).
- 2026-11-25 01:47 — validation: **84/84 ALL PASS** on all 16 levels (`<shape>/validate_v2.json`).
  Exact ring maxima over 84 shapes × levels 1–7: ring 3 = **114**, ring 4 = **198**
  (`_ring_stats/aggregate.json`) → saved caps 114 / 198; model caps provisional 32 / 64
  (re-derive from the valid-neighbour count after generation, sphere rule ≈ p99.9).
- 2026-11-25 01:50 — selector + V⁴ allocation written (66 train / 18 eval-only; 8,000,240
  examples/ring); patch generation launched: 462 (shape, level) jobs, 53 concurrent CPU
  slots on gipdeep7/9/10/13, tmux `toscapatch_log_k4`, then `combine_to_all.py --dtype float64`
  → `TrainData/datasets/gaussian_patches/tosca_log_v2_k4/all/` (≈37 GB ring 3 + ≈64 GB ring 4).
- Bug fixed on the way: `fanout_per_shape.sh` — `srun` inside a `while read` loop consumed the
  shape list from stdin (only the first batch ran); `< /dev/null` added.

- 2026-11-25 02:24 — patches DONE: 462/462 jobs, 0 errors, 8,000,240 rows/ring == the
  allocation; `all/gaussian_examples_ring3_n8000240.npy` (576 cols, 36.9 GB) and `ring4`
  (996 cols, 63.7 GB), float64; 200k sampled rows per ring: 0 non-finite values.
- 2026-11-25 02:28 — valid-neighbour count (600k sampled patches/ring,
  `_logs/valid_count_stats.json`): ring 3 mean 19.8 / p99.9 40 / max 74; ring 4 mean 34.3 /
  p99.9 69 / max 116 → MODEL caps **40 / 69** (sphere rule ≈ p99.9; a valid neighbour is lost
  in 0.09% / ≈0.08% of patches). Configs regenerated (`--model 40 69 --model_measured`).
- 2026-11-25 02:30 — both TOSCA chains QUEUED (`train_and_eval_chain_tosca.sh`): ours
  `geo_ring4` on `must_host_a` after `chain_k4_geo_ring4_s43`, Huberman `deep_ring3_f32c`
  (+ no-floor eval) on `must_host_b` after `chain_k4_geo_ring3`. Each then evaluates on the
  18 eval-only shapes × 16 levels. NOT covered by the watchdog (a preempted host loses them:
  relaunch by hand with the same command).
- Pace seen at 02:30: transformers ≈6.9 min/epoch (≈17 h per run), Huberman ≈13.7 min/epoch
  (≈46 h per run) with two trainings per GPU and 21–27 data-loader workers each.

## Status 2026-11-29 20:50

| Run | Training | Evaluation |
|---|---|---|
| ours V⁴ seed 43, seed 44 | done (150 epochs) | 320/320 |
| ours ring 3 | done | 320/320 |
| ours without positional encoding (`none_ring4`) | done | **failed 0/320** (inference bug, fixed — see below); re-running since 20:50 on `icml_host_r21` (gipdeep9) |
| Huberman ring-3 V⁴ seed 43, seed 44 | done (200 epochs) | 320/320 |
| Huberman ring-3 V⁴, lr 3e-4 / 1e-4 / 1e-3 with 10 warm-up epochs | done | 320/320 each |
| Huberman ring-3 uniform, no early stopping (`_noes`) | done (200 epochs) | 320/320 floors + 320/320 no floors |
| TOSCA `tosca_log_v2_k4_geo_ring4` (ours) | done | 288/288 (18 held-out shapes × 16 levels) |
| TOSCA `tosca_log_v2_k4_deep_ring3_f32c` (Huberman) | done | 288/288 floors; no floors 240/288, resuming since 20:50 |

- Hosts `must_host_a`, `_b`, `_d` ended on 2026-11-28 15:42–15:53 (after their trainings and
  floor evaluations); the watchdog opened `icml_host_r21` on gipdeep9 for the unfinished
  `none_ring4` chain. One GPU allocation is held now (job 125287).
- **Bug found and fixed (2026-11-29):** `ModelHandler` inferred `attributes: [xyz]` for a
  transformer trained with `pos_encoding_type: none` + `geo_center_mode: drop` (encoder width
  4), while the input builder feeds the dataset's 5 columns → every forward failed
  ("1020x5 and 4x128"). `geodesic_propagation/utils/model_handler.py` now restores the
  dataset attribute list in that case; both the `none` and the geodesic-PE checkpoints load
  and run (22 related tests pass).
- NOT yet done: classical baselines (VTP / FMM / heat) on the 18 × 16 TOSCA eval meshes;
  `tosca_log` dataset entry in `paper_registry.yaml`; switching `hub_uni_r3*` to the `_noes`
  run; seed-spread numbers in the paper output; SMAL / SMPL (blocked on licensed files).

### First results (2026-11-29; MAE, held-out shapes; not yet in the paper tables)

Spheres (`sphere_iso_log`, 20 held-out spheres), finest level / level 8 / order over all levels:

| Run | L1 (V=6800) | L8 | order ± SE |
|---|---|---|---|
| ours V⁴ (main, seed 42) | 1.41e-5 | 1.74e-3 | 3.53 ± 0.11 |
| ours V⁴ seed 43 | 1.53e-5 | 2.05e-3 | 3.49 ± 0.09 |
| ours V⁴ seed 44 | 1.62e-5 | 2.09e-3 | 3.39 ± 0.10 |
| ours V⁴, ring 3 | 2.82e-5 | 2.51e-3 | 3.07 ± 0.07 |
| Huberman r3 V⁴ (main, seed 42) | 4.05e-5 | 8.28e-3 | 3.27 ± 0.17 |
| Huberman r3 V⁴ seed 43 | 3.89e-5 | 7.33e-3 | 3.34 ± 0.18 |
| Huberman r3 V⁴ seed 44 | 1.31e-4 | 1.49e-2 | 2.52 ± 0.12 |
| Huberman r3 V⁴, lr 3e-4 + warm-up | 4.23e-5 | 8.37e-3 | 3.22 ± 0.16 |
| Huberman r3 V⁴, lr 1e-4 + warm-up | 5.36e-5 | 9.94e-3 | 3.20 ± 0.18 |
| Huberman r3 V⁴, lr 1e-3 + warm-up | 1.28e-4 | 1.59e-2 | 2.50 ± 0.13 |
| Huberman r3 uniform, no early stopping | 1.22e-4 | 4.72e-4 | 0.86 ± 0.09 |
| same, no floors (paper-style) | 1.20e-4 | 4.14e-4 | 0.88 ± 0.08 |

- Ours is stable across seeds (finest level 1.41–1.62e-5); the baseline is not (3.9e-5,
  4.1e-5, 1.3e-4). No learning-rate / warm-up setting beats the original baseline recipe.
- Ours with ring 3 still beats the ring-3 baseline at the finest level (2.8e-5 vs 4.1e-5) and
  at level 8, but NOT at level 4 (2.19e-4 vs 1.18e-4) — check per level before claiming.
- The paper-style baseline without early stopping improves from 2.9e-4 to 1.2e-4 at the
  finest level; its order stays below 1.

TOSCA log ladder (`tosca_log_v2_k4`, 18 held-out shapes × 16 levels, floors):

| Level | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|---|---|---|---|
| ours (2 layers, ring 4) | 8.67e-3 | 1.19e-2 | 2.66e-2 | 6.67e-2 | 1.56e-1 | 3.97e-1 | 6.82e-1 | 1.20 | 2.17 |
| Huberman ring 3 | 2.10e-2 | 2.49e-2 | 4.60e-2 | 1.05e-1 | 2.30e-1 | 5.52e-1 | 7.67e-1 | 1.54 | 2.49 |

Ours is lower at all 16 levels (2.4× at the finest). Orders and the comparison with exact
polyhedral distances need the classical baselines on these meshes (not run yet).

### Phase B — still to do (in order)

1. (done) dataset validation + final model caps.
2. (queued) train + evaluate `tosca_log_v2_k4_geo_ring4` and `..._deep_ring3_f32c`
   (`eval_checkpoint_fleet.py --shape_names @eval_shapes.txt --mesh_root TrainData/TOSCA/mesh_multilevel_log_v2`).
3. After the first evaluation exists: classical baselines (VTP / FMM / heat) on the 18 × 16
   eval meshes (report-skill launcher, CPU), then add a `tosca_log` dataset to
   `report_presentation/paper_registry.yaml` (ground-truth caveat: section 5 of the report).
