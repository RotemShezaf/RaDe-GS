# Report: Figure-5 experiment (TOSCA log-ladder local solver) replicated on SMAL_r (2026-12-23 → 25)

Plan: [plan_smal_log_v2_fig5_2026-12-23.md](plan_smal_log_v2_fig5_2026-12-23.md). Request (user, 2026-12-23):
replicate the local-solver experiment of Figure 5 of `report_presentation/experiments_report_2026-11-24/report.tex`
(dataset `tosca_log_v2_k4`) on SMAL_r with the same hyper-parameters and metrics, keep the trained models for the
transfer experiments (E5), and document the run with the experiment-report conventions.

## Saved models (persistent, for E5)

| model | checkpoint | config | facts |
|---|---|---|---|
| Ours, 2-layer geo-PE transformer, ring 4 | `checkpoints/smal_r/mesh_multilevel_log_v2/smal_log_v2_k4_geo_ring4/best_model.pth` (+ `last_model.pth`, `train.log`) | `models/configs/smal_r/mesh_multilevel_log_v2/combined_smal_log_v2_k4_geo_ring4.yaml` | 572,162 params; 150 epochs, 5.9 min/epoch, best val MAE 1.76e-4 (TOSCA: 2.51e-4); no restart |
| Huberman et al. local solver (`deep_solver`, model1), ring 3 | `checkpoints/smal_r/mesh_multilevel_log_v2/smal_log_v2_k4_deep_ring3_f32c/best_model.pth` (+ `last_model.pth`, `train.log`) | `.../combined_smal_log_v2_k4_deep_ring3_f32c.yaml` | 1,676,161 params; 200 epochs, early stopping off, best val MAE 6.30e-4 (TOSCA: 8.03e-4); no restart |

Both configs differ from the TOSCA ones (`models/configs/tosca/mesh_multilevel_log_v2/combined_tosca_log_v2_k4_*.yaml`)
only in the dataset config, save dir, log file and W&B run name. The models are registered in
`report_presentation/paper_registry.yaml` (`sl_ours`, `sl_hub`) and verified on their checkpoints by the report build
(`collect_models.py`).

## Dataset `smal_log_v2_k4` (the TOSCA recipe, unchanged)

| item | value |
|---|---|
| geometry | `TrainData/SMAL_r/mesh_multilevel_log_v2/` — 49 shapes × 16 log levels 217,600 → 850, exact VTP distances from the ~2M-vertex level 0, 64 sources (built 2026-12-23, `report_faust_smal_log_v2_2026-12-20.md`) |
| split | 29 training shapes (cow, dog, fox, lion, wolf) / 20 held-out of **three unseen species** (cougar 1–4, hippo 1–6, horse 1–10); `DataSets/configs/smal_r/mesh_multilevel_log_v2_k4/gaussian_sources/{train,eval}_shapes.txt` |
| recipe | `input_type: mesh`, `dtype: float64`, `proportional_power: 4` (levels 1–7 carry data: 77.3 / 17.5 / 4.0 / 0.9 / 0.2 / 0.05 / 0.01 %), `num_sources: 1`, 20 train points, `use_r1_min_val`, geodesic neighbours with exact `mmp` PE (margin 2), `geo_center_norm_scale: max_neighbors`, `cap_drop_policy: farthest`, attributes xyz + geodesic_center |
| caps | saved = exact ring maxima over the training levels: **103 / 166** (3 / 4 rings; from 18.9 M vertices, `_ring_stats/`); model = p99.9 of the valid-neighbour count on 600 k generated patches: **39 / 67** (TOSCA: 103/167 → 40/69 class) |
| size | 7,999,820 examples per ring (ring 3: 521 columns, 33.3 GB; ring 4: 836 columns, 53.5 GB), float64, one merged `all/` file per ring, 0 culling; on the netapp share behind the symlink `TrainData/datasets/gaussian_patches/smal_log_v2_k4` |
| generation | 203 per-(shape, level) srun jobs on 108 CPU slots, 0 errors; `combine_to_all.py --dtype float64` (patched to `copyfile`: the CIFS share refuses chmod); verified by `check_all_patches.py` |
| configs | `DataSets/configs/smal_r/mesh_multilevel_log_v2_k4/{_base_geo,combined_smal_log_v2_k4}.yaml` |

## Evaluation (Figure-5 protocol)

`eval_checkpoint_fleet.py` on the 20 held-out shapes × 16 levels (320 propagations per model, one source
each, floors on; the baseline also with `--no_floor` = Algorithm 1 of the original paper), inside the training
host's GPU allocation, 6 in parallel. Classical baselines VTP / FMM / heat from the mesh-report skill
(`launch_baselines.sh --num_sources 1 --seed 42 --levels 1-16`, one source per (shape, level) = the evaluation's),
then `aggregate_metrics.py` → `report_mesh/metrics.csv` (1280 rows, 0 missing, 0 non-finite).

Results tree: `geodesic_propagation/eval_propagation_debug/smal_r/mesh_multilevel_log_v2/<tag>/SMAL_r/mesh_multilevel_log_v2/<shape>/level_N_v*/`
(tags `smal_log_v2_k4_geo_ring4`, `smal_log_v2_k4_deep_ring3_f32c`; no-floor results in `level_N_v*_nofloor/`
beside the floors ones; note the extra `SMAL_r/` layer, which the report code handles through the mesh-root name).

### Mean absolute error over the 20 held-out shapes (mesh units)

| level | V | ours | Huberman (floors) | exact polyhedral | FMM | heat | Hub / ours | VTP / ours |
|---|---|---|---|---|---|---|---|---|
| 1 | 217,600 | 4.71e-5 | 1.09e-4 | 4.42e-5 | 1.73e-3 | 5.16e-3 | 2.30 | 0.94 |
| 2 | 150,352 | 4.39e-5 | 9.75e-5 | 5.62e-5 | 2.01e-3 | 4.57e-3 | 2.22 | 1.28 |
| 3 | 103,887 | 8.06e-5 | 1.27e-4 | 6.79e-5 | 2.42e-3 | 4.27e-3 | 1.58 | 0.84 |
| 4 | 71,781 | 8.48e-5 | 1.97e-4 | 9.31e-5 | 2.77e-3 | 4.13e-3 | 2.32 | 1.10 |
| 5 | 49,598 | 1.42e-4 | 2.26e-4 | 1.73e-4 | 3.16e-3 | 4.11e-3 | 1.59 | 1.22 |
| 6 | 34,270 | 2.09e-4 | 3.72e-4 | 2.37e-4 | 3.46e-3 | 4.31e-3 | 1.78 | 1.13 |
| 7 | 23,679 | 3.18e-4 | 5.25e-4 | 3.81e-4 | 3.98e-3 | 4.66e-3 | 1.65 | 1.20 |
| 8 | 16,361 | 4.52e-4 | 7.66e-4 | 4.61e-4 | 4.72e-3 | 5.27e-3 | 1.69 | 1.02 |
| 9 | 11,305 | 4.84e-4 | 7.40e-4 | 5.55e-4 | 5.49e-3 | 5.98e-3 | 1.53 | 1.15 |
| 10 | 7,811 | 5.88e-4 | 8.91e-4 | 7.55e-4 | 6.26e-3 | 7.17e-3 | 1.52 | 1.28 |
| 11 | 5,397 | 8.89e-4 | 1.44e-3 | 1.14e-3 | 6.86e-3 | 8.35e-3 | 1.62 | 1.28 |
| 12 | 3,729 | 1.93e-3 | 2.64e-3 | 1.98e-3 | 7.52e-3 | 9.58e-3 | 1.37 | 1.03 |
| 13 | 2,577 | 2.40e-3 | 3.25e-3 | 2.41e-3 | 8.36e-3 | 1.12e-2 | 1.35 | 1.00 |
| 14 | 1,780 | 3.30e-3 | 4.66e-3 | 3.85e-3 | 9.98e-3 | 1.33e-2 | 1.41 | 1.17 |
| 15 | 1,230 | 4.00e-3 | 6.14e-3 | 5.22e-3 | 1.17e-2 | 1.59e-2 | 1.54 | 1.31 |
| 16 | 850 | 5.07e-3 | 7.08e-3 | 7.04e-3 | 1.50e-2 | 2.07e-2 | 1.40 | 1.39 |

Orders of accuracy (slope of log MAE vs log mean edge length, ± standard error): ours **1.80 ± 0.05**, Huberman
1.64 ± 0.05, exact polyhedral 1.87 ± 0.03, FMM 0.73, heat 0.55; on the trained levels 1–7 alone ours 1.82 ± 0.17,
Huberman 1.54 ± 0.17, exact polyhedral 1.99 ± 0.14. The reference-error estimate of the TOSCA section gives a
reference error of about 5.6e-6 (8× below our finest error) and a certifiable order of about 2.5 — here the
reference is not the visible limit; the solver follows the ~second-order behaviour of the polyhedral distances.

Comparison with TOSCA (Figure 5): same qualitative picture — ours below the baseline at all 16 levels (TOSCA:
all levels, 1.5–2.4×; SMAL: 1.35–2.3×), ours below the exact polyhedral distances on most levels (SMAL: 14 of 16),
orders ours ≈ polyhedral (TOSCA 2.05 vs 2.6 certifiable; SMAL 1.80 vs 2.5). Here the held-out shapes are
**unseen species**, not unseen poses.

No-floor baseline (final, 2026-12-26 01:18, 320 / 320 meshes after a preemption of the host at 280 / 320 and a
hand-reopened host on gipdeep10): the baseline propagated without the floors (Algorithm 1 of the original paper)
**diverges on 0 of 320 meshes** (TOSCA: 9 of 288, 6 shapes); its error is 0.97–1.27× the floors run per level
(mean 1.07×; max error anywhere 0.106). So on SMAL the floors change little, as on spheres. Report macros
`USlNfMeshes` = 320, `USlNfDiverged` = 0, new `USlNfRatio{Mean,Min,Max}`; the sentence of `sec:upd-smal` reworded
(`% [updated 26.12]`).

## Report integration

- `scripts/sphere_mesh/iso_log/report/report_update.py`: the TOSCA log-ladder section is generalised
  (`_real_log(DS, pfx, tag, …)`); `TOSCA_LOG` unchanged, new `SMAL_LOG` + `smal_log()` (skipped, with a
  message, while its `metrics.csv` is missing) → `gen/tab_upd_sl_{mae,order}.tex`, `gen/fig_upd_smal_log.pdf`,
  `USl*` macros; `write()` adds `all_ts["smal_log"]`; `build_experiments_report.py` counts `sl_*` models as new.
- `report_presentation/experiments_report_2026-11-24/report.tex`: macro `\upde` (Update, 25 December), new
  subsection "SMAL with the same recipe: unseen species" (`sec:upd-smal`, after the TOSCA one), a Summary item
  and a remark in Appendix B (datasets). SMAL carries no `$^*$` (that footnote is TOSCA-specific). PDF rebuilt.
- `report_presentation/paper_registry.yaml`: model rows `sl_ours`, `sl_hub` (group "SMAL log ladder").

## Timeline

| when | what |
|---|---|
| 23 Dec 15:00–19:30 | ring caps (exact, 18.9 M vertices), V⁴ allocation, configs, 203 patch jobs, merge (CIFS chmod failure → `copyfile`), model caps |
| 23 Dec 21:42 | both trainings (re)started with `--save_last`; `watchdog.sh` in tmux; 2 GPU hosts (gipdeep13 / 12), 30 loader workers each |
| 24 Dec 12:15 / 16:37 | trainings complete (150 / 200 epochs), evaluations start automatically in the chains |
| 25 Dec 09:50 / ~09:00 | ours 320/320; Huberman floors 320/320; no-floor pass started |
| 25 Dec 17:30–17:45 | classical baselines (3 methods × 20 shapes, 5 CPU nodes, ~25 min), `metrics.csv`, report code + section, PDF |

## Lessons

- The eval tree gets an extra `<Dataset>/` layer when the mesh root is `TrainData/<Dataset>/<root>`; every reader
  in the chain (`discover_eval`, `load_eval_tree(mesh_root=…)`) is recursive or keys on the mesh-root name, so
  nothing had to change, but a plain `find <tag>/mesh_multilevel_log_v2` finds nothing.
- `launch_baselines.sh` takes the MODEL root as `--eval_dir`; its `report_mesh/` must sit there for
  `build_dataset` (`<primary_eval>/report_mesh/metrics.csv`).
- Watchers started from a Claude session die with it; the tmux watchdog and the chains did not (nothing was lost
  across two session restarts).
