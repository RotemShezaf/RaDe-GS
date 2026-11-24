# Report: `geodesic-paper-report` skill — 2026-11-17

Plan: [plan_geodesic_paper_report_skill_2026-11-17.md](plan_geodesic_paper_report_skill_2026-11-17.md) (40 user decisions).
Status: **skill DONE and tested; the experiments that fill the remaining cells are still running.**

## What was built

| Piece | Where |
|---|---|
| Skill (SKILL.md, 5 scripts, tests) | `~/.claude/skills/geodesic-paper-report/` |
| Registry (the one file to edit) | [report_presentation/paper_registry.yaml](../report_presentation/paper_registry.yaml) |
| Offline target + compiled preview | [report_presentation/paper_generated/](../report_presentation/paper_generated/) (`generated/`, `main.tex`, `main.pdf`) |
| LaTeX engine for the compile check | conda env `tectonic` |
| TOSCA v2 classical baselines | cached under each level's `geodesic_baselines/` in `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2` |
| Rerun plumbing | `scripts/sphere_mesh/iso_log/train/run_chains_seq.sh`; ring-4 Huberman configs (k1/k2/k4) now `early_stopping: false` |

Stages: `coverage` → `generate` → `publish` (`--dry_run`, `--compute_baselines`,
`--no_compile`). One normal run: ~30 s. Output: 16 tables, 3 figures (the dataset-size
figure appears when sweep trials finish), 46 number macros, `results_main.tex`,
`results_appendix.tex`, `STATUS.md`, `PROVENANCE.md`.

## Verification

| Check | Result |
|---|---|
| Unit tests (`pytest ~/.claude/skills/geodesic-paper-report/tests`) | 15 passed |
| tectonic compile of the wrapper article | OK, 9 pages |
| Visual review of every page and figure | legend overlap in the allocation figure fixed; TOSCA error bars removed (spread across differently sized shapes exceeds the mean) |
| Numbers vs stored metrics | sphere level-1 means equal `report_mesh/tables/mae_by_animal_level.csv` (ours 1.41e-5, exact polyhedral 3.50e-4, FMM 1.149e-2) |
| Byte stability | a second run on unchanged results: 0 changed files (27 unchanged) |
| Overleaf workflow on a simulated clone | branch `auto-results` recreated from `origin/master`, one commit, `\input` inserted after the marker, missing marker and missing packages reported, nothing pushed, clone left clean |

## Deviations from the answers

- Q34 vs Q11/Q16: empty rows are hidden, except the TOSCA Huberman row, which is shown as
  `--*` because the user asked for it explicitly.
- Q23: figure legends carry the fitted order (`p = …`) instead of right-edge labels, which
  do not fit a 3.25 in figure.
- TOSCA figure has no error bars (see above); the caption says so.
- The Overleaf part could only be tested on a simulated repository: the real project needs
  the user's git token (Q1: work offline for now).

## State of the results at hand-over (2026-11-17 16:25)

- Sphere tables/figures: ours (all four V^k) + classical complete. Huberman ring-3 V⁴
  (the current main baseline): trained (200 epochs, best val MAE 7.0e-5), FM eval in
  progress (83/320, then the no-floor fleet).
- TOSCA*: 8 of 9 levels complete for ours + classical (level 1 lacks `michael19`).
- Dataset-size sweep: 0/14 trials finished (transformer 100k trained, evaluating).
- Reruns: ring-4 V⁴ training (early stopping off); V² and V¹ queued.
