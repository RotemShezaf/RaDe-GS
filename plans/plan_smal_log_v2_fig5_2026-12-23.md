# Plan: Figure 5 (local solver on the TOSCA log ladder) replicated on SMAL_r (2026-12-23)

## Metadata

| field | value |
|---|---|
| created | 2026-12-23 |
| status | **DONE 2026-12-26** (no-floor baseline pass complete 320/320, 0 diverged; report rebuilt and published) — see `report_smal_log_v2_fig5_2026-12-23.md` |
| request | user, 2026-12-23: "Replicate the exact local solver experiment shown in Figure 5 on SMAL_r": same hyper-parameters, configs and metrics as the TOSCA run; save the trained models in a clear persistent place for the transferability experiments (E5); document following the experiment-report conventions |
| reference | `report_presentation/experiments_report_2026-11-24/report.tex` Figure 5 = `fig:upd_tosca` (Section "TOSCA* with the sphere recipe"): convergence of FMM / heat / exact polyhedral / Huberman 3-ring V⁴ / ours V⁴ on the 18 held-out TOSCA shapes × 16 log levels; tables `tab_upd_tl_mae`, `tab_upd_tl_order`; built by `scripts/sphere_mesh/iso_log/report/report_update.py` (`TOSCA_LOG`) from `report_mesh/metrics.csv` |
| TOSCA record | `plans/plan_must_run_2026-11-25.md` Phase B (decisions B1–B7, timings); scripts `scripts/tosca/subdivide_mesh/mesh_multilevel_log_v2/` |
| input | `TrainData/SMAL_r/mesh_multilevel_log_v2/` (49 shapes × 16 levels 217,600 → 850, built + validated 2026-12-23, `plans/report_faust_smal_log_v2_2026-12-20.md`) |
| env | conda `geo_splat`; CPU steps via `srun`; GPU steps inside tmux hosts (`srun --gres=gpu:1`), ≤ 4 GPUs (QOS `fourgpu`) |

## The Figure-5 recipe (extracted; everything below is copied, only the dataset changes)

| item | TOSCA `tosca_log_v2_k4` value | source |
|---|---|---|
| geometry | 16 log levels 217,600 → 850 (ratio 1.447), VTP-on-L0 ground truth, 64 sources, index transfer | B1–B2 |
| split | 66 train / 18 held-out (~20 % of the poses of each animal; unseen poses) | B4 |
| examples | 8,000,240 per ring, allocation ∝ V⁴, no floor → levels 1–7 only (77.2 / 17.6 / 4.0 / 0.9 / 0.2 / 0.05 / 0.02 %); `num_sources: 1`, 20 targets per iteration | B5, `make_selectors_and_iters.py` |
| patch recipe | `input_type: mesh`, `dtype: float64`, `use_r1_min_val: true`, `use_geodesic_neighbors: true` + `geodesic_method: mmp` (margin 2), `geo_center_norm_scale: max_neighbors`, `normalize_from_center`, `cap_drop_policy: farthest`, attributes `xyz` + `geodesic_center`, rings 3 and 4 | `_base_geo.yaml` |
| caps | saved = EXACT ring maxima over the training levels 1–7 (TOSCA 114 / 198, `_ring_size_exact_v2.py`); model = p99.9 of the valid-neighbour count measured on the generated patches (TOSCA 40 / 69, `_valid_count_topo.py`, 600 k sampled patches per ring) | log 2026-11-25 01:47 / 02:28 |
| ours | 2-layer transformer, ring 4: `embed_dim 128, heads 8, depth 2, mlp 4, pool max, pos_encoding geodesic_center, geo_pe_scale learnable, sort_by geodesic, geo_center_mode drop, compute_dtype float32` (boundary cast); 572,162 parameters; `batch 512, lr 1.5e-4, min_lr 5e-7, warmup 10, wd 5e-5, 150 epochs, mse, clip 1.0, seed 42, train_split 0.8, CanonicalRotate + SparseContextDropout p 0.5, early stopping patience 30` | `combined_tosca_log_v2_k4_geo_ring4.yaml` |
| baseline | `architecture: deep_solver, solver_preset model1` (1,676,161 parameters), ring 3, `batch 1024, lr 1e-3, min_lr 1e-6, warmup 0, wd 1e-4, 200 epochs, mse, seed 42`, **early stopping off**, same transforms | `combined_tosca_log_v2_k4_deep_ring3_f32c.yaml` |
| evaluation | `eval_checkpoint_fleet.py --shape_names @eval_shapes.txt --levels 1-16` on the held-out shapes; floors on; the baseline also `--no_floor` (Algorithm 1); output tree `eval_propagation_debug/<mesh_root rel TrainData>/<tag>/` | `train_and_eval_chain_tosca.sh` |
| classical | VTP / FMM / heat on every eval mesh, same source as the evaluation (`report_mesh/_baseline_logs/`), `launch_baselines.sh` (CPU) → `aggregate_metrics.py` → `report_mesh/metrics.csv` (methods fmm / heat / vtp / ours; Huberman rows from its own eval dir) | report-skill |
| metrics | per (shape, level): MAE, std, L∞ over non-source vertices; averaged over shapes per level; order = slope of log MAE vs log mean edge length ± standard error, over all 16 levels and over the trained levels 1–7; ratios ours / baseline / VTP; divergence count without floors | `report_update.py tosca_log()` |
| timings seen | ours 16.2 h / 150 epochs and baseline 20.6 h / 200 epochs (two trainings sharing one GPU); ours eval 288 runs ≈ 34 h at parallel 3 (level-1 meshes dominate); baselines minutes–hours per shape | train.log, `_logs_*` |

## Decisions (user, 2026-12-23 — the proposed defaults were all accepted)

| # | question | options | default proposed |
|---|---|---|---|
| D1 | scope | (a) full Figure 5: ours + Huberman (floors and no floors) + classical baselines; (b) ours only | (a) |
| D2 | held-out split | (a) the dataset's split, 29 train / 20 held-out = cougar, hippo, horse (unseen SPECIES; plan_faust_smal decision 6, experiment plan Appendix F); (b) TOSCA-like: ~20 % of the poses of EVERY species held out (unseen poses of seen species, 39 / 10) | (a) |
| D3 | patch storage | (a) netapp share behind a symlink (`TrainData/datasets/gaussian_patches/smal_log_v2_k4` → `/mnt/gipnetapp_public/rotem.shezaf/...`; ~190 GB during generation, ~95 GB after the parts are deleted); (b) home (needs that much headroom) | (a) |
| D4 | GPUs | (a) two hosts, one GPU each (ours and the baseline in parallel, evaluation after each training on the same host); (b) one shared host | (a) |

## Steps

| # | step | tool | output / check |
|---|---|---|---|
| 1 | exact ring-size scan, train shapes, levels 1–7, rings 3/4 (CPU fan-out) | `_ring_size_exact_v2.py --root TrainData/SMAL_r/mesh_multilevel_log_v2`, `_ring_size_aggregate_v2.py` | `TrainData/SMAL_r/mesh_multilevel_log_v2/_ring_stats/aggregate.json` → saved caps |
| 2 | split, selector, V⁴ allocation | `scripts/real_shapes/log_v2_experiment/make_selectors_and_iters.py` (SMAL_r variant: split from `splits/`) | `DataSets/configs/smal_r/mesh_multilevel_log_v2_k4/gaussian_sources/{train,eval}_shapes.txt, smal_log_all.txt, proportional_iters.json` (8,000,000 ± per ring) |
| 3 | dataset configs | `.../make_dataset_configs.py --saved R3 R4` | `DataSets/configs/smal_r/mesh_multilevel_log_v2_k4/{_base_geo,combined_smal_log_v2_k4}.yaml` |
| 4 | patches: one srun per non-zero (shape, level), 4 threads, float64 parts → combine | `.../generate_patches_perlevel.sh` (path variant of the TOSCA script) | `all/gaussian_examples_ring{3,4}_n*.npy`, rows == allocation, 0 non-finite in a sample |
| 5 | model caps from the valid-neighbour count (p99.9) → regenerate configs `--model_measured` | `scripts/sphere_mesh/patches/_valid_count_topo.py` | `_logs/valid_count_stats.json` |
| 6 | model configs = TOSCA configs with dataset + paths swapped | `.../make_model_configs.py` | `models/configs/smal_r/mesh_multilevel_log_v2/combined_smal_log_v2_k4_{geo_ring4,deep_ring3_f32c}.yaml`; `save_dir: checkpoints/smal_r/mesh_multilevel_log_v2/<name>/` |
| 7 | train + evaluate (held-out × 16 levels; baseline also no floors) inside GPU hosts | `.../train_and_eval_chain.sh` (TOSCA chain, parameterized), hosts opened like the experiment-run skill's (`srun --gres=gpu:1`, tmux, mount test) | `checkpoints/smal_r/mesh_multilevel_log_v2/<name>/best_model.pth` + `train.log`; `eval_propagation_debug/SMAL_r/mesh_multilevel_log_v2/<tag>/` 320 results each |
| 8 | classical baselines on the eval meshes + metrics | `launch_baselines.sh --mesh_root ... --levels 1-16`, `aggregate_metrics.py --extra_model` | `report_mesh/metrics.csv` complete for fmm / heat / vtp / ours (+ Huberman) |
| 9 | report: `SMAL_LOG` dataset in `report_update.py` → `tab_upd_sl_{mae,order}.tex`, `fig_upd_smal_log.pdf`, macros; new dated subsection in the supervisor report; `paper_registry.yaml` model rows; plan report | `build_experiments_report.py` | `report.pdf` rebuilt; `plans/report_smal_log_v2_fig5_2026-12-23.md` |

Rules: Suspicious Data Policy (stop on NaN / missing / count mismatch); never edit a running fleet's script; `--mem` on every CPU srun; test the quota head-room before any new file in home; never exceed 4 GPUs.

## Log

- 2026-12-23 — recipe extracted (table above); plan written; D1–D4 answered by the user: (a) in every case.
- 2026-12-23 — step 1 launched: exact ring scan of the 29 training shapes, levels 1–7, rings 3/4 (tmux `smal_rings`).
- 2026-12-23 — step 1 done: exact ring maxima over the 29 training shapes × levels 1–7 (18.9 M vertices):
  ring 3 max **103** (mean 39.5, p99.9 59), ring 4 max **166** (mean 68.1, p99.9 102) → saved caps 103 / 166
  (TOSCA: 114 / 198). Step 2 done: 29 train / 20 held-out, allocation V⁴ = 7,999,820 examples per ring
  (levels 1–7: 77.3 / 17.5 / 4.0 / 0.9 / 0.2 / 0.05 / 0.01 %; level 1 ≈ 10,661 iterations per shape).
  Steps 3 + 6 done: configs written by `scripts/real_shapes/log_v2_experiment/make_{dataset,model}_configs.py`;
  `diff` against the TOSCA configs shows only paths, caps and shape counts (model caps provisional 40 / 69
  until measured). Step 4 launched: 203 (shape, level) srun jobs, 4 threads each, 108 slots on
  gipdeep12/11/9/1/13/7, tmux `patch_smal_log_v2_k4`, parts + logs on the netapp root.
- 2026-12-23 21:10 — step 4 done: 203/203 jobs, 0 errors; `combine_to_all.py --dtype float64` wrote
  `all/gaussian_examples_ring3_n7999820.npy` (521 cols, 33.3 GB) and `ring4` (836 cols, 53.5 GB) = the
  allocation exactly; verified (shape, float64, 200 k sampled rows finite, first part identical). The
  combine then FAILED at the convention-file copy (`shutil.copy` → `chmod` on CIFS: `Operation not
  permitted`) — files copied by hand, `combine_to_all.py` now uses `copyfile`. `_parts` (41 GB, netapp)
  kept until the trainings have read the data.
- 2026-12-23 21:25 — step 5 done: valid-neighbour count on 600 k sampled patches per ring: ring 3 max 66,
  p99.9 **39**; ring 4 max 108, p99.9 **67** → model caps 39 / 67 (TOSCA 40 / 69, spheres 35 / 60);
  configs regenerated `--model_measured`. GPU hosts opened (`open_gpu_host.sh`): `smal_host_a` on
  gipdeep13 (job 137603), `smal_host_b` on gipdeep12 (job 137604), 1 L40S + 34 CPUs each.
- 2026-12-23 21:30 — step 7 launched: `train_and_eval_chain.sh --dataset SMAL_r --model geo_ring4
  --workers 30 --eval_parallel 6` on host a; `--model deep_ring3_f32c --workers 30 --no_floor_too
  --eval_parallel 6` on host b. Checkpoints → `checkpoints/smal_r/mesh_multilevel_log_v2/<name>/best_model.pth`.
- 2026-12-23 21:40 — both trainings run at 5.9 min/epoch (ours → ~15 h, baseline → ~20 h); epoch 1
  train MAE 0.0062 (ours; TOSCA 0.0071) and 0.0109 (baseline; TOSCA 0.0108), val MAE after epoch 1
  2.47e-3 / 2.56e-3. `_parts` deleted after the trainers loaded `all/` (netapp: 87 GB left).
- 2026-12-23 21:50 — RESTART of both trainings 20 min in (first start set aside under
  `<ckpt dir>/_aborted_first_start_2026-12-23/`): the chain now runs the trainer with `--save_last`
  (last_model.pth every epoch) and accepts `--resume`, and strips progress-bar lines from the chain log
  (home-quota lesson). `watchdog.sh SMAL_r 600` runs in tmux `smal_watchdog`: when a host job disappears
  (preemption) it reopens a host on the highest-numbered node with a free GPU and relaunches the chain
  (`--resume`, or `--skip_train` once the training had finished). Training math unchanged.
- 2026-12-25 01:50 — both trainings COMPLETE without preemption: ours 150 epochs, best val MAE 1.76e-4 (12:15, 24 Dec;
  TOSCA 2.51e-4); Huberman 200 epochs, best val 6.30e-4 (16:37; TOSCA 8.03e-4). Eval fleets running in the chains
  (6 parallel each): ours 200/320, Huberman 160/320, 0 failed; results under
  `eval_propagation_debug/smal_r/mesh_multilevel_log_v2/<tag>/SMAL_r/mesh_multilevel_log_v2/<shape>/level_N_v*/`
  (note the extra `SMAL_r/mesh_multilevel_log_v2` layer = mesh-root path). First look (13 / 11 shapes): ours
  6.8e-5 (L1) → 5.8e-3 (L16), Huberman 1.5–2.4× higher at every level. ETA floors passes ~09:00–10:00, then the
  Huberman `--no_floor` pass (~17 h).
- 2026-12-25 17:30 — evaluations: ours 320/320 (CHAIN DONE 09:50, 21.6 h), Huberman floors 320/320 (16.4 h), Huberman
  `--no_floor` 160/320 running (ETA ~02:00 26 Dec; results in `level_N_v*_nofloor/` dirs beside the floors ones).
  Final MAE (20 held-out shapes): ours 4.7e-5 (L1) … 5.1e-3 (L16); Huberman 1.4e-4 … 8.0e-3 = 1.5–2.9× ours at
  every level; all-levels orders ours 1.81, Huberman 1.64 (slope vs log h). Step 8 (classical baselines) next.
- 2026-12-25 17:50 — steps 8–9 done: baselines VTP/FMM/heat 20/20 ×3 (25 min on 5 CPU nodes), `metrics.csv` 1280 rows
  0 missing; `report_update.py` generalised (`_real_log`, `SMAL_LOG`, `smal_log()`), report.tex `\upde` + section
  `sec:upd-smal` + Summary item + Appendix-B remark (SMAL without `$^*$`), registry `sl_ours`/`sl_hub`, PDF compiled
  (50 pages, SMAL section p. 18). Plan report written. Pending: rebuild once the no-floor pass ends (175/320 now).
- 2026-12-25 22:45 — Report entry of 25.12 completed in the style of the 21.12 / 22.12 entries: header block
  `% UPDATED 25.12`, date line, opening remark `\upde{What changed on 25 December...}`, Summary item 15 (moved to the
  END of the second list — it had been inserted as item 8 and shifted items 8–14), `% [updated 25.12]` source
  comments, "Where everything is" item. Rebuilt (compile OK, 50 pages; `USlNfMeshes` = 272 of 320 at build time).
  Published to the paper repository (`paper/` main, commit b467ac0, pushed): `experiments_report/` 4 new + 6 changed,
  `generated/PROVENANCE.md`. User pulls in Overleaf (Menu → GitHub → Pull GitHub changes). Pending: final rebuild +
  republish when the Huberman no-floor pass ends (272/320 at 22:30, ETA ~01:30 on 2026-12-26), then release
  `smal_host_a`/`smal_host_b` and the `smal_watchdog` tmux.
- 2026-12-26 01:18 — Huberman `--no_floor` pass COMPLETE 320/320 (host preempted at 280/320 on 25 Dec 23:30; reopened by
  hand on gipdeep10 with 16 CPUs at 23:42, the chain skipped the finished results and ran the last 40 meshes):
  **0 of 320 diverged** (TOSCA 9/288); error 0.97–1.27× the floors run (mean 1.07×). `smal_host_b` released, SMAL
  watchdog stopped. Report rebuilt (`USlNfMeshes` 320, new `USlNfRatio*` macros, sentence reworded with
  `% [updated 26.12]`) and published to the paper repository.
