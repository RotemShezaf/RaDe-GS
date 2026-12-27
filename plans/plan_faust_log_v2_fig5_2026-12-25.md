# Plan: Figure-5/6 local-solver experiment replicated on FAUST_r (2026-12-25)

**Status: IN PROGRESS** — patches generating (560 srun jobs), launcher waiting in tmux `faust_launcher`.

Request (user, 2026-12-25, pasted objective): replicate the local-solver experiment of Figure 5 (TOSCA,
`tosca_log_v2_k4`) and Figure 6 (SMAL_r, `smal_log_v2_k4`) of
`report_presentation/experiments_report_2026-11-24/report.tex` on `TrainData/FAUST_r/mesh_multilevel_log_v2`,
directly comparable to both; persist the model artefacts for the transfer experiments (E5); save the average
training / validation time of one epoch of both methods and an estimate of the total training time on TOSCA,
FAUST_r, SMAL_r in a new LaTeX file in the report folder; add the FAUST_r experiment to the report with a dated
entry like the one of 25.12; plan + questions policy (10 questions asked and answered before starting).
Previous run: [plan_smal_log_v2_fig5_2026-12-23.md](plan_smal_log_v2_fig5_2026-12-23.md) /
[report_smal_log_v2_fig5_2026-12-23.md](report_smal_log_v2_fig5_2026-12-23.md).

## Audit (requirement 1)

- **TOSCA vs SMAL_r alignment:** `diff` of the dataset configs (`DataSets/configs/{tosca/subdivide_mesh,smal_r}/
  mesh_multilevel_log_v2_k4/`) and of the model configs (`models/configs/{tosca,smal_r}/mesh_multilevel_log_v2/`)
  shows ONLY dataset-specific values: mesh root, shape counts (66/18 vs 29/20), split (unseen poses vs unseen
  species), neighbour caps measured on each dataset by the same rule (saved = exact ring maxima over the training
  shapes × levels 1–7: 114/198 vs 103/166; model = p99.9 of the valid-neighbour count on the generated patches:
  40/69 vs 39/67), output paths, W&B names. Identical: networks (2-layer geo-PE transformer 572,162 params, ring 4;
  `deep_solver` model1 1,676,161 params, ring 3), seed 42, batch 512 / 1024, lr 1.5e-4 / 1e-3, cosine to
  5e-7 / 1e-6, warm-up 10 / 0, wd 5e-5 / 1e-4, 150 / 200 epochs, early stopping on (patience 30) / off, MSE,
  CanonicalRotate + SparseContextDropout (p 0.5, r1_min), float64 data + float32 network (boundary cast),
  8.0 M examples per ring ∝ V⁴ on levels 1–7 (`num_sources: 1`, 20 points per iteration, mmp geodesic-centre PE,
  `geo_center_norm_scale: max_neighbors`, `cap_drop_policy: farthest`), evaluation on the held-out shapes × 16
  levels with the floors (baseline also `--no_floor`), classical baselines VTP / FMM / heat from the mesh-report
  skill. **No discrepancy to stop for.** Minor: TOSCA realised 8,000,240 examples, SMAL 7,999,820 (rounding of the
  allocation); the TOSCA Huberman config says 44 loader workers, both SMAL chains ran with 30 (speed only).
- **FAUST_r readiness:** same layout as SMAL_r (100 shapes × `level_<1..16>_v<count>/{mesh.ply, gt_geodesic.npz,
  source_map.npz, bary_map.npz}`, validated 100/100 on 2026-12-25; faust22 level 13 has 2,500 vertices instead of
  2,577 — a training shape, level without training examples, so irrelevant). Splits `TrainData/FAUST_r/splits/`:
  80 train (subjects 0–7, all poses) / 20 held-out (subjects 8 and 9, all ten poses) = **unseen bodies**.
  Adjustments: caps re-derived; `n_categories` from `name_map.tsv` (10 subjects; the digit-strip rule gave 1 —
  `_paths.py` fixed 2026-12-25, SMAL_r still 8); eval set 20 × 16 = 320 propagations per model.
- Note: the user's `experiment_plan.tex` (15 Dec) had cancelled the old E5 trainings and lets FAUST/SMAL enter as
  test sets only; the user asked explicitly for this training (Task 2 on SMAL, now FAUST). Figure 5 = TOSCA,
  Figure 6 = SMAL in the current report.pdf.

## Decisions (10 questions, user 2026-12-25)

| # | question | decision |
|---|---|---|
| 1 | split | 80 / 20 by subject (held-out = subjects 8, 9) |
| 2 | launcher | `scripts/real_shapes/log_v2_experiment/` chain as SMAL (the run skill's registry hard-codes `sphere<i>`) |
| 3 | GPUs | open 2 hosts now on gipdeep12 + gipdeep11 — overtaken by events: both nodes lost all free GPUs to the owner's jobs at 23:30; hosts are opened by the launcher on the highest-numbered nodes with a free GPU + 34 CPUs when the patches are merged |
| 4 | timing | trainer logs train / validation phase times per epoch (log, history, W&B); TOSCA / SMAL totals from their logs, split with the FAUST ratio |
| 5 | time .tex | `training_time.tex` in the report folder, `\input` in the FAUST subsection |
| 6 | no-floor | yes, Huberman also with `--no_floor` |
| 7 | caps | re-derived on FAUST by the same rule |
| 8 | storage | netapp share behind the symlink `TrainData/datasets/gaussian_patches/faust_log_v2_k4` |
| 9 | report | full 25.12-style entry (`\updf`, Summary item 16, subsection after SMAL, model rows, sources list, header, date line) + push to the paper repository |
| 10 | plan/docs | plan + final report + CLAUDE.md / README / memory; **plus a hyper-parameter table for TOSCA, SMAL_r and FAUST_r in the report** (user) |

## Steps

| # | step | tool | state |
|---|---|---|---|
| 0 | trainer phase timing (`models/trainer.py`: `time/train_s`, `time/val_s`, `time/epoch_s`; " Time  - train: …" log line; `history['train_time_s'/'val_time_s']`) + `models/tests/test_epoch_timing.py` | — | DONE (7 trainer tests pass) |
| 1 | exact ring scan, 80 train shapes × levels 1–7, rings 3/4 | `fanout_per_shape.sh` + `_ring_size_exact_v2.py`, `_ring_size_aggregate_v2.py` | DONE: 52.1 M vertices, ring 3 max **97** (mean 39.4, p99.9 55), ring 4 max **154** (mean 67.8, p99.9 94) |
| 2 | split / selector / V⁴ allocation | `make_selectors_and_iters.py --dataset FAUST_r` | DONE: 8,000,000 examples per ring, levels 1–7 = 77.2 / 17.6 / 4.0 / 0.9 / 0.2 / 0.04 / 0.02 %, 560 non-zero (shape, level) jobs, level 1 = 3,860 iterations per shape |
| 3 | dataset configs (saved 97/154, model provisional 40/69) | `make_dataset_configs.py` | DONE (`DataSets/configs/faust_r/mesh_multilevel_log_v2_k4/`) |
| 4 | patches: 560 srun jobs, 4 threads, 69 slots on gipdeep11/12/9/1/13/10/7, float64 parts → combine | `generate_patches_perlevel.sh --dataset FAUST_r` (tmux `patch_faust_log_v2_k4`) | RUNNING (23:35 →) |
| 5 | verify merged files; model caps = p99.9 valid count; regenerate configs `--model_measured` | `after_patches_launch.sh` (tmux `faust_launcher`) | WAITING for `_COMBINE_DONE` |
| 6 | model configs (copies of the TOSCA configs, paths swapped) | `make_model_configs.py --dataset FAUST_r` | DONE (`models/configs/faust_r/mesh_multilevel_log_v2/`) |
| 7 | hosts + chains + watchdog | `after_patches_launch.sh` → `open_gpu_host.sh`, `train_and_eval_chain.sh`, `watchdog.sh FAUST_r` | pending |
| 8 | classical baselines VTP / FMM / heat on the 20 held-out shapes, `metrics.csv` | mesh-report skill `launch_baselines.sh`, `aggregate_metrics.py` | pending |
| 9 | report: `FAUST_LOG` in `report_update.py`, section + dated entry, registry rows `fl_ours` / `fl_hub`, `training_time.tex`, hyper-parameter table, rebuild, publish | `build_experiments_report.py`, `paper_report.py --stage publish` | pending |
| 10 | plan report, CLAUDE.md, README, memory | — | pending |

Rules: Suspicious Data Policy; never edit a running fleet's script; `--mem` on CPU sruns; home quota (patches on
netapp); ≤ 4 GPUs (SMAL no-floor host + 2 FAUST hosts = 3).

## Log

- 2026-12-25 23:10 — audit done (no discrepancy), 10 questions answered (table above).
- 2026-12-25 23:25 — trainer phase timing added + test; exact ring scan launched (80 shapes, 60 slots) and
  finished within minutes; aggregate: saved caps 97 / 154.
- 2026-12-25 23:33 — selector + allocation + dataset configs + model configs written; `_paths.py` category fix
  (FAUST 10 subjects); netapp dir + symlink; patch generation dispatched (560 jobs, 69 slots).
- 2026-12-25 23:30 — (SMAL) both SMAL hosts PREEMPTED by the owner's jobs on gipdeep12/13 (sacct); the Huberman
  no-floor pass stopped at 280/320; the SMAL watchdog found no node with a free GPU + 34 CPUs (the patch jobs hold
  the CPUs). 23:42 — `smal_host_b` reopened by hand on gipdeep10 with 16 CPUs, chain relaunched
  `--skip_train --no_floor_too` (resumes the 40 missing meshes). My request `faust_host_a` on gipdeep12 pended
  (`ReqNodeNotAvail`: no free GPU) and was cancelled.
- 2026-12-25 23:45 — `after_patches_launch.sh` written (dry run OK) and started in tmux `faust_launcher`: waits for
  the merge, verifies, measures model caps, regenerates configs, opens two hosts, launches chains + watchdog.
- 2026-12-25 23:50 — report code prepared: `report_update.py` `FAUST_LOG` + `faust_log()` (skipped until
  `metrics.csv` exists) wired into `write()`; `fl_*` counted as new models; NEW
  `scripts/sphere_mesh/iso_log/report/real_shapes_report_tables.py` (called by the build) writes
  `gen/tab_upd_real_hparams.tex` (recipe on TOSCA / SMAL_r / FAUST_r from the configs + allocation JSONs) and
  `training_time.tex` (report folder root; mean epoch time, train / val phases, measured and estimated totals,
  `\Tt…` macros; FAUST cells `--` until its logs exist). Registry `overleaf_extra.files` += `training_time.tex`.
  Trainer tests (`test_epoch_timing`, `test_save_last`, `test_dtype_training`) pass.
- 2026-12-26 00:00 — INCIDENT: 12 patch jobs pended with `ReqNodeNotAvail, UnavailableNodes:gipdeep11` (node
  MIXED/up, but SLURM would not start new `all`-partition jobs there); 13 of 560 parts missing. The fan-out was
  killed BEFORE its automatic combine (an incomplete merge would have been caught by `check_all_patches.py`, but
  only after the fact), the jobs cancelled, the half-written `faust75/level_1` part removed, and the 13 missing
  (shape, level) jobs re-dispatched with `--skip_existing` on gipdeep9/13/12 (14 slots); the combine follows.
  Launcher `faust_launcher` unaffected (waits on `_COMBINE_DONE`). Background waiters set for the launcher and
  for the SMAL no-floor chain (SMAL: 180/320 skipped-through at 23:55, the 40 missing meshes follow).
- 2026-12-26 00:06 — step 4 done: 560/560 parts (13 re-dispatched), `combine_to_all.py --dtype float64` →
  `all/gaussian_examples_ring3_n8000000.npy` (491 cols, 31.4 GB) and `ring4_n8000000.npy` (776 cols, 49.7 GB) =
  the allocation exactly; verified by `check_all_patches.py` (shape, float64, 200 k sampled rows finite, first
  part identical, n_parts 560) — both rings OK.
- 2026-12-26 00:14 — step 5 done (launcher): valid-neighbour count on 600 k sampled patches per ring: ring 3
  max 56, p99.9 **37**; ring 4 max 97, p99.9 **65** → model caps 37 / 65 (TOSCA 40 / 69, SMAL 39 / 67);
  configs regenerated `--model_measured`. Hosts opened: `faust_host_a` gipdeep13 (job 139475, L40S),
  `faust_host_b` gipdeep11 (job 139476, A40; the node accepted jobs again), 34 CPUs each.
- 2026-12-26 00:18 — step 7 launched: chains `--dataset FAUST_r --model geo_ring4 --workers 30 --eval_parallel 6`
  (host a) and `--model deep_ring3_f32c --workers 30 --eval_parallel 6 --no_floor_too` (host b); `watchdog.sh
  FAUST_r 600` in tmux `faust_watchdog`. 00:20 Huberman at epoch 1/200 (6250 train / 1563 val batches of 1024);
  ours loading the examples (cap 65). GPUs held: 3 of 4 (incl. `smal_host_b`).
- 2026-12-26 00:26 — BOTH FAUST hosts PREEMPTED 10 min after the start (gipdeep13 / gipdeep11, owner jobs; sacct
  PREEMPTED). The watchdog reopened hosts at 00:28 on the only nodes with a free GPU + 34 CPUs — gipdeep7 (RTX
  3090) and gipdeep1 (RTX 2080 Ti) — and relaunched `--resume` (no checkpoint yet ⇒ clean start). Epoch 1 there:
  ours 738 s (train 603 s, val 135 s), Huberman 753 s (train 605 s, val 148 s) = 12.3 / 12.5 min, twice the
  L40S / A40 epoch of TOSCA / SMAL (6.4 / 6.2 and 5.8 / 5.7 min) ⇒ 31 h + 42 h of training. Epoch-1 MAEs in line
  with SMAL / TOSCA (ours 0.0068, Huberman 0.0103; val 2.5e-3 both).
- 2026-12-26 00:48 — DECISION (node rule of 2026-12-18: highest-numbered node with a free GPU; and an uninterrupted
  schedule for comparability): gipdeep12 / gipdeep11 had free GPUs again ⇒ watchdog stopped, both slow-node runs
  killed and set aside under `checkpoints/faust_r/mesh_multilevel_log_v2/_aborted_slow_nodes_2026-12-26/` (their
  train.log keep the slow-node epoch-1 timings), chain logs `.aborted_slow_nodes`; hosts reopened `faust_host_a`
  gipdeep12 (job 139509, L40S) and `faust_host_b` gipdeep11 (job 139510, A40); both chains restarted FROM SCRATCH
  at 00:49 (no `--resume`); watchdog restarted. New ETA: training ~15 h / ~20 h → 26 Dec ~16:00 / ~21:00.
- 2026-12-26 01:13 — epoch times on the new hosts: ours (gipdeep12, L40S) 343 / 339 s (train 275 s, val 66 s)
  = 5.7 min, as on SMAL; Huberman (gipdeep11, A40) 611 / 606 s (train 489 s, val 120 s) = 10.1 min, 1.8× the
  SMAL L40S epoch ⇒ 34 h. DECISION: Huberman moved to gipdeep13 (L40S, the highest-numbered node with a free GPU)
  and restarted from scratch at 01:15 (job 139511); the 24-min A40 run set aside under
  `checkpoints/faust_r/mesh_multilevel_log_v2/_aborted_a40_gipdeep11_2026-12-26/` (its log keeps the A40 epoch
  timings). All six runs of the three datasets now have the same GPU class (L40S) except TOSCA (host not
  recorded). ETA: ours ~15:10, Huberman ~21:30 (26 Dec), then the evaluations.
- 2026-12-26 01:20 — hardware of the six runs for the time table: TOSCA ours / Huberman ran on `must_host_a` /
  `must_host_b` = gipdeep12 (L40S, 62 CPUs) sharing each GPU with a second training (plan_must_run, 25 Nov); SMAL
  both on L40S (gipdeep13 / 12, 34 CPUs, one training per GPU); FAUST ours gipdeep12 L40S, Huberman gipdeep13 L40S
  (34 CPUs, one training per GPU). The slow-node timings (3090 / 2080 Ti: 12.3 / 12.5 min; A40: 10.1 min) are kept
  in the `_aborted_*` logs as a hardware note.
- 2026-12-26 01:30 — Huberman on gipdeep13 (L40S): 336 / 331 s per epoch (train 269 s, val 65 s) = 5.6 min, as on
  SMAL; ours 338 s. ETA ours ~15:10, Huberman ~20:00 (26 Dec). SMAL no-floor pass complete (0/320 diverged), its
  host released ⇒ 2 GPUs held (the two FAUST hosts).
- 2026-12-26 03:05 — status (session restarted; waiter re-armed): ours epoch 24/150 (5.6 min/epoch, train 273 s /
  val 64 s; best val MAE 4.91e-4 at epoch 23), Huberman epoch 20/200 (5.5 min/epoch; best val 1.09e-3 at epoch 19);
  no preemption since the restarts of 00:49 / 01:15; validation trajectories match TOSCA / SMAL at the same epochs
  (ours 1.0e-3 vs 0.7e-3 / 0.9e-3; Huberman 2.5e-3 vs 2.5e-3 / 1.5e-3). ETA ours ~14:50, Huberman ~19:30.
- 2026-12-26 14:59 / 19:30 — BOTH TRAININGS COMPLETE without a restart: ours 150/150 epochs, best val MAE
  **1.32e-4** (TOSCA 2.51e-4, SMAL 1.76e-4), 5.6 min/epoch (train 274 s, val 64 s), 14.1 h; Huberman 200/200,
  best val **5.12e-4** at epoch 199 (TOSCA 8.03e-4, SMAL 6.30e-4), 5.5 min/epoch (train 264 s, val 64 s), 18.2 h.
  `training_time.tex` regenerated: six measured runs, training share 81 % of an epoch for both methods, totals
  TOSCA 36.6 h / SMAL 33.3 h / FAUST 32.3 h = **102 h (4.3 GPU-days)** for the three datasets. Eval fleets started
  automatically (6 parallel each, floors; Huberman also no-floor afterwards).
- 2026-12-27 01:19 — `faust_host_a` PREEMPTED (gipdeep12) during ours' eval fleet (~150/320 done); the watchdog
  reopened a host on gipdeep12 at 01:25 and relaunched `--skip_train` (finished results are skipped). 02:20:
  ours 156/320, Huberman floors 143/320 (0 failed). ETA floors ~09:30 / ~09:50, Huberman no-floor ~03:00 28 Dec.
  Classical baselines (`launch_baselines.sh`) resolve the source rows from the evaluation CSVs ⇒ launched when
  ours' fleet is complete.
