---
name: geodesic-paper-report
description: >
  Build the PAPER material for the RaDe-GS geodesic project — ICML-format LaTeX tables
  (per-resolution MAE / L-infinity, order of accuracy, dataset-size scaling, per-animal,
  hyper-parameters), paper-styled convergence figures (PDF + PNG), headline-number macros
  and two include files — from the mesh-track eval trees (unit spheres and TOSCA*), and
  place them in a `generated/` folder of the Overleaf project on a local `auto-results`
  branch (never pushed), or in an offline stand-in that is compiled as a check. Use this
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
- Overleaf clone (when present): `~/overleaf/geodesic_paper`, branch `auto-results`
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
         tab_datasize[_full].tex, tab_hparams_{training,data,inference}.tex
  figures/fig_{sphere_convergence,allocation,datasize,tosca_convergence}.{pdf,png}
  STATUS.md               every pending / partial row, skipped figures
  PROVENANCE.md           eval dirs + result counts behind each table, repo commit, time, macro values
```

Main part: sphere MAE table, sphere order table, allocation (V^k) figure, dataset-size
table + figure, TOSCA* MAE table + convergence figure. Appendix: L-infinity tables,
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
  tables, paper figures and the Word report always quote the same slopes.
- **Figures**: 3.25 in (one column) or 6.75 in (two panels), serif 8 pt, no title inside
  the image; colors and markers are fixed per method in the registry and identical to the
  report skill's. The dataset-size figure shows the propagation (fast-marching) error; the
  validation error is appendix-only.

## Changing what the paper shows — edit the registry

- **Add an experiment**: add a row under the dataset (`key`, `label`, `group`, `style`,
  `eval_dir`, optional `suffix: _nofloor`, `family`, `k`, `ring`). It appears by itself
  once its eval tree is complete.
- **Switch the main Huberman baseline**: set `main_huberman:` to another row key. The main
  table, figure 1 and the `\...Huberman...` macros all follow. Planned switch: `hub_k4_r3`
  → `hub_k4_r4` once the ring-4 rerun (early stopping off) is trained and evaluated. The
  early-stopped ring-4 run lives in `..._deep_ring4_f32c_earlystop69` and must never be
  pointed at from the registry.
- **Main-table rows**: `main_rows` (use the token `MAIN_HUBERMAN`); everything visible
  goes to the `_full` appendix tables.
- **New dataset**: add a `datasets:` entry with `mesh_root`, `primary_eval` (the tree whose
  `report_mesh/metrics.csv` carries "ours" + classical baselines), `num_sources`,
  `expected_shapes` (`auto` = every shape in the tree). Set `appendix_only`, `star`,
  `per_animal`, `error_bars: false` as needed.

The dataset-size and hyper-parameter sections are read from
`scripts/sphere_mesh/iso_log/tables/experiments.yaml` (`sphere_registry`), the same file
that feeds the Markdown mirror in `scripts/sphere_mesh/iso_log/EXPERIMENTS.md`.

## Overleaf

Until `~/overleaf/geodesic_paper` exists the skill only fills the offline target and
compiles `main.tex` there (a stand-alone wrapper, not the article) → `main.pdf`.

To connect Overleaf the user clones the project once themselves (the git token must not
pass through Claude):

```bash
mkdir -p ~/overleaf && git clone https://git@git.overleaf.com/6ab6c4670fc66f72ed88b0e8 ~/overleaf/geodesic_paper
```

and adds two comment lines to the article where the results belong:
`% AUTO-RESULTS-MAIN` and `% AUTO-RESULTS-APPENDIX`. From then on each run:

1. stops if the clone has uncommitted changes;
2. fetches, recreates branch `auto-results` from the latest default branch (so the user's
   own Overleaf edits are always included and conflicts cannot pile up);
3. replaces `generated/`, inserts `\input{generated/results_main}` /
   `\input{generated/results_appendix}` right after the markers (idempotent; a missing
   marker is reported, never guessed);
4. reports any of `booktabs`, `graphicx`, `amsmath` missing from the project — it does not
   edit the preamble, ICML style files are easy to break;
5. makes one commit and **does not push**. Overleaf's git bridge accepts only its default
   branch; the user reviews `git diff origin/master..auto-results`, merges and pushes.

Relay steps 3–5's messages to the user verbatim; they are what the user must act on.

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
