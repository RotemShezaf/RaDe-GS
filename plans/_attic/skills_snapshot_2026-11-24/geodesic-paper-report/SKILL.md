---
name: geodesic-paper-report
description: >
  Build the PAPER material for the RaDe-GS geodesic project — ICML-format LaTeX tables
  (per-resolution MAE / L-infinity, order of accuracy, dataset-size scaling, per-animal,
  hyper-parameters), paper-styled convergence figures (PDF + PNG), headline-number macros
  and two include files — from the mesh-track eval trees (unit spheres and TOSCA*), and
  place them in a `generated/` folder of the Overleaf project (the GitHub repository Overleaf
  syncs with, submodule `paper/` of RaDe-GS; committed on its default branch and pushed), or
  in an offline stand-in that is compiled as a check. Use this
  skill whenever the user says "update the paper tables", "regenerate the paper figures",
  "fill the tables", "paper report", "ICML tables", "Overleaf tables", "update Overleaf",
  "put the results in the article", "refresh the generated results", "what is still
  pending for the paper", or asks to add / switch an experiment, baseline or dataset in the
  paper tables or figures (for example "use ring 4 Huberman as the baseline now"). It
  builds on the geodesic-viz-report-mesh skill (which it calls for metrics and slope rules);
  use that other skill instead when the user wants the Word report, heatmap renders or
  per-shape diagnostic plots rather than paper material.
---

# geodesic-paper-report

Turns finished evaluations into paper-ready tables, figures and numbers, and keeps them
in one folder (`generated/`) that this skill owns completely. Everything is driven by ONE
registry file, so changing what the paper shows is a registry edit, not a code change.

- Registry: `RaDe-GS/report_presentation/paper_registry.yaml`
- Offline target (until the Overleaf clone exists): `RaDe-GS/report_presentation/paper_generated/`
- Paper repository (when present): submodule `RaDe-GS/paper/` (Overleaf's GitHub repository), default branch, pushed
- Design decisions: `RaDe-GS/plans/plan_geodesic_paper_report_skill_2026-11-17.md`

## Run it

```bash
cd /home/rotem.shezaf/RaDe-GS && conda activate geo_splat
S=~/.claude/skills/geodesic-paper-report/scripts

python $S/paper_report.py --stage coverage            # what exists / what is pending (writes nothing)
python $S/paper_report.py --stage all --dry_run       # generate, then only report what would change
python $S/paper_report.py --stage all                 # generate + publish + compile the preview
```

Start with `coverage` and tell the user what is pending before generating — a table that
silently lacks a row is worse than one the user knew was incomplete. A normal run takes
about 30 s; the first run for a dataset is slower (minutes) because its metrics are
aggregated once.

| Flag | Meaning |
|---|---|
| `--stage coverage\|generate\|publish\|all` | run one stage or all three |
| `--dry_run` | stage everything, print new / changed / removed files per target, touch nothing |
| `--compute_baselines` | launch missing classical baselines (CPU srun jobs via the geodesic-viz-report-mesh launcher) and wait for them |
| `--no_compile` | skip the tectonic compile check |
| `--registry PATH` | use another registry |

The skill never launches GPU evaluations: the account is limited to 4 GPUs and jobs can
be preempted, so starting an eval is the user's explicit decision. `coverage` and
`generated/STATUS.md` name the eval directory that is missing; offer to run it.

## What it writes

```
generated/
  results_main.tex        \input this in the experiments section
  results_appendix.tex    \input this in the appendix
  numbers.tex             \SphereOursFinestMAE, \SphereHubermanOrder, ... (safe to \input twice)
  tables/tab_<dataset>_{mae,linf,order}[_full].tex, tab_tosca_per_animal.tex,
         tab_precision.tex (float64 vs float32 runs side by side),
         tab_models_{arch,train}.tex (every trained model, measured on its checkpoint),
         tab_datasize[_full].tex, tab_hparams_{training,data,inference}.tex
  figures/fig_{sphere_convergence,allocation,datasize,tosca_convergence}.{pdf,png}
  STATUS.md               every pending / partial row, skipped figures
  PROVENANCE.md           eval dirs + result counts behind each table, repo commit, time, macro values
```

Main part: sphere MAE table, sphere order table (main rows + all V^k variants of ours +
the float64 / float32 runs of the doubling ladder), the float-precision table, sphere
convergence figure, allocation (V^k) figure, dataset-size table + figure, TOSCA* MAE table
+ convergence figure. Appendix: L-infinity tables,
all-variants tables, the doubling-ladder sphere set, TOSCA* order and per-animal tables,
the dataset-size table with validation error, hyper-parameters.

Files are byte-stable: re-running on unchanged results changes nothing except the
timestamp in PROVENANCE.md, so the branch diff shows only real changes.

## Rules the output follows (and why)

- **A cell needs every expected shape.** A partial average would look like a result and
  quietly change later; an incomplete cell prints `--` and is listed in STATUS.md.
- **Rows with no result are hidden** from the paper, so unfinished experiments never
  appear as empty rows in a draft. The one exception is a row marked
  `show_when_empty: true` (the TOSCA Huberman row, which the user wants visible as `--*`).
- **Starred datasets** (`star: true`, currently TOSCA) carry `*` in captions and on their
  pending rows plus the footnote "TOSCA experiments are in progress". Remove the flag when
  TOSCA is final.
- **Per-column power of ten** in the per-level tables: errors span four orders of
  magnitude across resolutions, so a single scale would be unreadable. Best per column is
  bold, computed among the rows actually shown.
- **Order of accuracy** uses the geodesic-viz-report-mesh rule (`auto_asymptotic_mask`) so
  tables, paper figures and the Word report always quote the same slopes. Two orders are
  always reported together — over all levels and over the asymptotic range — in the order
  table and in every convergence legend (`name (all | asymptotic)`), because either one
  alone misleads: the all-levels fit blends regimes, the asymptotic one depends on a range.
- **Every order carries ± = the standard error of the fitted slope** (user decision
  2026-11-24), and the all-levels order is the main number; the asymptotic range is
  secondary. The ± is large when one power law describes the curve poorly, so it tells the
  reader how much a slope can be trusted — two methods whose orders differ by less than the
  combined ± are not separated by their orders, and the text must not say they are.
- **The asymptotic range excludes a collapse jump** (user decision 2026-11-17). A learned
  solver far outside its training resolutions can lose an order of magnitude between two
  adjacent levels; that interval has a huge local order and used to sit inside the
  "asymptotic" range, inflating it (ours V^4 3.83 instead of 3.63, V^2 4.30 instead of
  2.68). Such an outlier interval is now in neither the asymptotic nor the pre-asymptotic
  range. The rule lives in the report skill (`AUTO_JUMP_K`); do not re-implement it here.
  When a new curve gets a surprising range, print its local orders before trusting or
  changing anything — an S-shaped curve (no clean power law) makes the range ambiguous,
  and that is a finding to show the user, not to tune away.
- **A row evaluated on part of the ladder** keeps `--` in the missing cells, its order is
  fitted on the levels it has, and the order table prints that level range next to the
  all-levels value, so a partial fit is never read as a full one.
- **Figures**: 3.25 in (one column) or 6.75 in (two panels), serif 8 pt, no title inside
  the image; colors and markers are fixed per method in the registry and identical to the
  report skill's. Legends sit under the axes: the figures are regenerated as results
  arrive, and a legend inside the axes ends up on top of the next curve that appears. The dataset-size figure shows the propagation (fast-marching) error; the
  validation error is appendix-only.

## Changing what the paper shows — edit the registry

- **Add an experiment**: add a row under the dataset (`key`, `label`, `group`, `style`,
  `eval_dir`, optional `suffix: _nofloor`, `family`, `k`, `ring`). It appears by itself
  once its eval tree is complete.
- **Switch the main Huberman baseline**: set `main_huberman:` to another row key. The main
  table, figure 1 and the `\...Huberman...` macros all follow. The user decided on
  2026-11-24 that the baseline STAYS `hub_k4_r3` (ring 3, the support of the original paper,
  trained on the same V^4 examples as ours); the ring-4 and other-allocation variants are
  shown in the V^k figure and the appendix tables. The early-stopped ring-4 run lives in
  `..._deep_ring4_f32c_earlystop69` and must never appear in the paper output (it may be
  listed with `report_only: true` under `models:`, which keeps it out of `generated/`).
- **Model table**: the `models:` list (key, group, label, `train_config`, optional
  `checkpoint`, `result: {dataset, row}`; `trials_glob` = a sweep family as one row). Its
  facts are not typed in: `scripts/sphere_mesh/iso_log/tables/collect_models.py` rebuilds
  each network from its checkpoint, counts the parameters and checks the count against the
  checkpoint. Config comments and doc strings have been wrong about these before (three
  different networks were in use; one "finished" run had been early-stopped), which is why
  the table reads the checkpoints and logs instead.
- **Main-table rows**: `main_rows` (use the token `MAIN_HUBERMAN`); everything visible
  goes to the `_full` appendix tables.
- **Order-table rows**: `order_rows` (same syntax; absent = `main_rows`). `order_extra`
  appends rows of another dataset under an italic heading:
  `- {dataset: sphere_doubling, rows: [ours, ours_f32], heading: "Doubling ladder ..."}`.
- **Side-by-side table of two runs** (`precision_table`, top level): `dataset`, `rows`
  (two rows give a ratio row, labelled `ratio_label`), `after` (the dataset whose order
  table it follows), `place: main|appendix`.
- **New dataset**: add a `datasets:` entry with `mesh_root`, `primary_eval` (the tree whose
  `report_mesh/metrics.csv` carries "ours" + classical baselines), `num_sources`,
  `expected_shapes` (`auto` = every shape in the tree). Set `appendix_only`, `star`,
  `per_animal`, `error_bars: false` as needed.

The dataset-size and hyper-parameter sections are read from
`scripts/sphere_mesh/iso_log/tables/experiments.yaml` (`sphere_registry`), the same file
that feeds the Markdown mirror in `scripts/sphere_mesh/iso_log/EXPERIMENTS.md`.

## Overleaf

The paper lives in the GitHub repository that Overleaf syncs with, added to RaDe-GS as the
git submodule `paper/` (registry `overleaf_clone: paper`; user decision 2026-11-29,
`plans/plan_overleaf_github_submodule_2026-11-29.md`). Until `paper/` exists the skill only
fills the offline target and compiles `main.tex` there (a stand-alone wrapper, not the
article) → `main.pdf`.

Overleaf ⇄ GitHub is a manual sync of ONE branch (the default one): in Overleaf,
*Menu → GitHub → Pull GitHub changes into Overleaf* and *Push Overleaf changes to GitHub*.
Tell the user to pull after every publish; nothing shows on Overleaf before that.

The user may add two comment lines to the article where the results belong:
`% AUTO-RESULTS-MAIN` and `% AUTO-RESULTS-APPENDIX`. Each run (registry `overleaf_push: main`):

1. stops if the paper repository has uncommitted changes;
2. fetches and checks out the default branch at its latest remote state (edits made on
   Overleaf and pushed to GitHub are kept; local commits that were never pushed are merged);
3. replaces `generated/` and every `overleaf_extra` folder (now `experiments_report/`: the
   report source, its tables / figures and `report.pdf`, self-contained — links followed,
   `report.tex` gets two `% AUTO-PATHS` lines so it compiles from its folder or the root);
4. inserts `\input{generated/results_main}` / `\input{generated/results_appendix}` right
   after the markers (idempotent; a missing marker is reported, never guessed);
5. reports any of `booktabs`, `graphicx`, `amsmath` missing from the project — it does not
   edit the preamble, ICML style files are easy to break;
6. makes one commit of ONLY the paths it owns and pushes it to the default branch on
   GitHub. `--no_push` stops after the commit. A rejected push keeps the commit; the next
   run merges the remote first. After a push the RaDe-GS submodule pointer `paper` is
   modified — commit it in RaDe-GS when the user asks for a commit.

`overleaf_push: branch` is the old rule (local branch `auto-results`, recreated from the
default branch, never pushed; no extra folders).

The experiments report is NOT rebuilt by this skill: rebuild it first with
`scripts/sphere_mesh/iso_log/report/build_experiments_report.py` when its numbers changed.

Relay the `[overleaf]` messages to the user verbatim; they are what the user must act on.

## Checks to do after a run

- The compile line says `OK`. If it failed, the LaTeX log tail is printed — fix the
  offending table writer rather than hand-editing a generated file.
- Open `generated/figures/*.png` and look at them (legend not covering data, no clipped
  labels) whenever a figure gained or lost a series.
- Spot-check one number per new row against the source, for example
  `<eval_dir>/report_mesh/tables/mae_by_animal_level.csv` (the table uses the sample
  standard deviation, that CSV the population one, so only the means match exactly).
- Tests: `pytest ~/.claude/skills/geodesic-paper-report/tests -q`.

## Files

| File | Role |
|---|---|
| `scripts/paper_report.py` | CLI and the composition of main / appendix |
| `scripts/paper_data.py` | registry, metrics aggregation (calls geodesic-viz-report-mesh), statistics, coverage |
| `scripts/paper_tables.py` | LaTeX table writers and `numbers.tex` |
| `scripts/paper_figures.py` | paper-style figures |
| `scripts/paper_publish.py` | offline / Overleaf targets, markers, branch, tectonic |
| `tests/test_paper_report.py` | formatting, hide-empty, star, macros, markers, diff |

Dependencies: conda env `geo_splat` (numpy, pandas, matplotlib, yaml), conda env `tectonic`
for the compile check, the `geodesic-viz-report-mesh` skill, and the helpers in
`RaDe-GS/scripts/sphere_mesh/iso_log/tables/make_icml_tables.py`.
