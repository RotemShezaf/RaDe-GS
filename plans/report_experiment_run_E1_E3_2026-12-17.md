# Report: `geodesic-experiment-run` skill + experiments E1–E3 (2026-12-17 → 2026-12-21)

Plan: [plan_experiment_run_E1_E3_2026-12-17.md](plan_experiment_run_E1_E3_2026-12-17.md) (decisions and the full log).
Source of the experiments: [experiment_plan.tex](../report_presentation/experiments_report_2026-11-24/experiment_plan.tex) (not edited).
Status: **DONE** — E1, E2 and E3 are run, evaluated and collected (2026-12-21 18:06). Nothing is
running; no GPU is held.

**The write-ups for the supervisor are two short notes** in
[report_presentation/experiments_E1_E3_2026-12/](../report_presentation/experiments_E1_E3_2026-12/):
[note.pdf](../report_presentation/experiments_E1_E3_2026-12/note.pdf) (E1, 18 December; also Section 6.4 of
the supervisor report, pushed to the paper repository on 18 December as commit `336e56a`) and
[note_e2_e3.pdf](../report_presentation/experiments_E1_E3_2026-12/note_e2_e3.pdf) (E2 and E3, 21 December;
also Section 6.5 and Summary item 14 of the supervisor report, pushed on 21 December as commit
`e872f5e`). This file is the short project record.

## What was built

| Piece | Where |
|---|---|
| Skill `geodesic-experiment-run` (stages `status \| prepare \| launch \| monitor \| collect \| isdone`, `--only`, `--dry_run`, `--relaunch`) | `~/.claude/skills/geodesic-experiment-run/` (11 tests) |
| Registry of E1–E6 (models, evaluation sets, items, GPU host slots) | [experiment_plan.yaml](../scripts/sphere_mesh/iso_log/experiment_plan.yaml) |
| Data and config helpers of the five trainings, spherical caps for E1 | [scripts/sphere_mesh/iso_log/plan/](../scripts/sphere_mesh/iso_log/plan/) ([README](../scripts/sphere_mesh/iso_log/plan/README.md)) |
| Results: `results.json`, 5 figures (PDF + PNG), 3 generated tables, number macros, 2 notes | [report_presentation/experiments_E1_E3_2026-12/](../report_presentation/experiments_E1_E3_2026-12/) |

## What was run

| Item | Training | Evaluation (unseen spheres 80–99) |
|---|---|---|
| E1, reference (ours, V⁴) below the trained range | none | 640/640, to h_min/16 on spheres and h_min/32 on caps |
| E2a, V⁴ + 1 % floor | 150 epochs, 6 resumes | 610/610, to h_min/8 |
| E2b, E2a + h embedding | 150 epochs, 7 resumes | 610/610 |
| E2c, uniform data, loss weight h⁻⁴ | 150 epochs, 4 resumes | 610/610 |
| E3a, u_FMM + h·u_C, bounded | 150 epochs, no interruption | 1130/1130 (with and without floors) |
| E3b, \|x − x₀\| + u₁ | early stopping at epoch 104 (best 74), 5 resumes | 1130/1130 |

Checkpoints: `checkpoints/sphere/mesh_multilevel_iso_log_plan/`; evaluation trees:
`geodesic_propagation/eval_propagation_debug/sphere/mesh_multilevel_iso_log_plan/`.

## Main numbers (MAE over the unseen spheres; h_min = 0.0465)

| Model | h = 0.130 | h_min | h_min/4 | h_min/8 | order, h ≥ h_min (24 levels) | order below h_min | slope a at h_min/8 |
|---|---|---|---|---|---|---|---|
| Reference (ours, V⁴) | 4.57e-4 | 1.41e-5 | 8.98e-6 | 1.06e-5 | 3.54 ± 0.08 | 0.07 ± 0.07 | −9.06e-6 |
| Uniform, no weights (existing) | 1.54e-4 | 7.53e-5 | 5.44e-5 | 5.17e-5 | 0.93 ± 0.15 | 0.17 ± 0.06 | +3.11e-5 |
| E2a | 1.44e-4 | 4.60e-5 | 6.47e-5 | 6.57e-5 | 1.21 ± 0.12 | −0.17 ± 0.03 | +3.98e-5 |
| E2b | 8.37e-5 | 3.35e-5 | 3.11e-4 | 7.08e-4 | 1.23 ± 0.20 | −1.77 ± 0.23 | +4.26e-4 |
| **E2c** | 1.04e-4 | 2.06e-5 | 1.39e-5 | 1.22e-5 | 2.25 ± 0.04 | 0.19 ± 0.06 | −9.42e-6 |
| E3a | 1.45e-3 | 1.75e-4 | 2.28e-4 | 3.08e-4 | 2.49 ± 0.06 | −0.35 ± 0.09 | +1.86e-4 |
| E3b | 1.69e-1 | 7.63e-2 | 3.51e-1 | 4.22e-1 | 0.56 ± 0.09 | −0.75 ± 0.14 | +5.31e-2 |

The slope a is that of the line c + a·d fitted to prediction minus truth against the distance d.

## Findings

- **E1.** Below the trained range the error of the reference stops falling (order 0.07 ± 0.07 over 8
  resolutions to h_min/16). The signed error is c(h) + a·d: the offset c still converges (order 0.84),
  the slope a settles at −9.2e-6. Float64 arithmetic gives the same error (0.04 %).
- **E2c is the variant to keep.** Within 1.5× of the reference at h_min and 1.2× at h_min/8, and it
  converges over all 24 levels where the reference was trained on only the 6 finest (4.4× better at
  h = 0.130, 12.6× at h = 0.364). 3.7× better at h_min than the same uniform data without weights.
- **E2a.** The 1 % floor costs 3.3× at h_min and 6.2× at h_min/8.
- **E2b.** The h embedding helps inside the trained range and fails below it (error grows 20× from
  h_min to h_min/8), as did the h-embedding model of the Haber round.
- **E3a.** The bound changes nothing against the unbounded correction of the Haber round; 12× worse
  than the reference at h_min.
- **E3b.** Negative as trained. One update given exact neighbours is accurate (MAE 1.44e-5 at h_min,
  one sphere), but the propagation amplifies the error: started from exact values to distance 1.0
  it regrows about 8-fold over five mesh steps. The cause is not established.
- **The slope.** Neither the h embedding nor a correction formulation reduces a; both enlarge it.
  The reference and E2c have the same slope (−9.1e-6, −9.4e-6) with different data and loss — an
  observation on two models, not an explanation.

## Limits of these results

- One training per variant; one source per sphere.
- Preemption: four of the five trainings were resumed (6 / 7 / 4 / 5 times). Each resume rebuilt the
  cosine learning-rate schedule over the remaining epochs, and the resumes before 19 December
  restarted from the best checkpoint and repeated epochs. Only E3a is an uninterrupted run.
- E2 and E3 were evaluated to h_min/8, the reference to h_min/16.
- The evaluation is not exactly repeatable (random filling of short patches; user decision
  18 December: leave as is). Three runs of one sphere at h_min: 1.46, 1.51, 1.64e-5.
- `results.json` warnings concern only the Haber-round correction model without floors
  (14/20 and 8/20 spheres on two fine sets); no number above uses those rows.

## Code changed outside the new folders

All opt-in; without the new key or flag the behaviour is unchanged.

| File | Change |
|---|---|
| `models/trainer.py`, `models/args.py`, `models/train_gaussian_patch_transformer.py` | `--save_last`: a `last_model.pth` every epoch, atomic checkpoint writes, resume from the newer of last / best (tests `models/tests/test_save_last.py`, 5 pass) |
| `geodesic_propagation/fast_marching.py`, `run_eval_propagation.py` | diagnostics `--oracle_radius R` (exact values up to distance R; output suffix `_exact<R>`); **no unit test** |
| `DataSets/gaussian_dataset.py`, `DataSets/utils/{config_utils,training_patches_helpers}.py`, `DataSets/create_tosca_training_patches.py`, `models/GaussianPatchTransformer.py`, `models/utils.py`, `models/loss_weight_utils.py` (new), `geodesic_propagation/{input_builder.py,utils/model_handler.py}` | the keys of the five trainings (floor row lists, per-example loss weights, bounded correction, additive factorisation); see the plan folder README |
| `~/.claude/skills/geodesic-paper-report/scripts/paper_publish.py`, `report_presentation/paper_registry.yaml` | publishing replaces only the staged entries of an extra folder and keeps files written in the paper repository (35 tests pass) |

Nothing of this is committed. `calculate_sdf.py`, `calculate_centers_sdf.py` and
`submodules/simple-knn` carry changes of other work and were left alone.

## Operations: what went wrong, and what to keep

- **Preemption.** 16 host allocations in partition `all` (gipdeep12/13) were preempted over the four days. Remedies now in
  the skill: `monitor --relaunch`, `--save_last` + `--resume` for trainings, evaluations skip
  finished results.
- **Stale build lock.** A process killed while importing `knn_cuda` leaves
  `…/site-packages/knn_cuda/csrc/_ext/knn/lock`; every later evaluation then waits forever.
  Launchers remove a lock older than 10 minutes.
- **Disk quota.** The home quota filled on 20 December 04:39 (the FAUST_r / SMAL_r build ran that
  night) and killed all five evaluations. Freed 2.4 GB of progress-bar logs of this run (user
  decision 21 December). A large write test is itself counted against the quota for minutes and
  made 33 jobs fail — do not test head-room with multi-GB files while jobs run.
- **gipdeep7** was overloaded on 21 December (load 571 on 80 cores); host slot C is no longer
  pinned to it.
- **The watcher** (`auto_relaunch.sh`, in the session scratchpad) dies with the session; twice
  hosts stayed dead for hours unnoticed. A cron job or a tmux-hosted watcher would not.
- Node rule (user, 18 December): take the free GPU on the highest-numbered node; use the 4-GPU
  quota before sharing a GPU.

## Open

- The five new trainings are not yet in the model tables of Appendix A of the supervisor report,
  and its plan section (Section 7) is still the status of 16 December.
- `experiment_plan.tex` was rewritten by the user after the meeting of 20 December (pulled on
  21 December); the registry `experiment_plan.yaml` still follows the version of 15 December.
- E1x (conditional items of the registry, `approved: false`): not run.
- A second, uninterrupted training of E2c, to separate the schedule from the method.
- The planar-patch measurement of ε₀ (note B2), the direct test of where the slope comes from.
- A unit test for `--oracle_radius`.
- E7 (random mesh size) was added to `experiment_plan.tex` by the user on 18 December; it is not
  part of this run and not yet in the registry.
- `TrainData/Sphere/_capcheck_tmp` (11 MB, scratch of the cap check) can be deleted.
