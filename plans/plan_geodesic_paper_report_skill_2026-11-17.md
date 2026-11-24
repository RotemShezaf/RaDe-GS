# Plan: `geodesic-paper-report` skill — paper tables + figures (spheres + TOSCA*) → Overleaf branch — 2026-11-17

Status: **DONE** (2026-11-24). Decisions Q29 (switch the main Huberman baseline to ring 4) is SUPERSEDED: the user decided on 2026-11-24 that the baseline stays ring 3 (see plan_sphere_experiments_report_2026-11-24.md).
Parent plan: [plan_sphere_icml_experiments_2026-11-16.md](plan_sphere_icml_experiments_2026-11-16.md).
Final report: `report_geodesic_paper_report_skill_2026-11-17.md` (written at the end).

## Goal

A new skill, `geodesic-paper-report` (`~/.claude/skills/`), that turns the mesh-track eval
trees into paper material: it calls the (extended) `geodesic-viz-report-mesh` scripts for
metrics and slope rules, then writes ICML tables, paper-styled figures, number macros and
two include files into a `generated/` folder — inside the Overleaf clone on a local branch
when the clone exists, otherwise into an offline stand-in — and compiles a preview PDF.
Requested by the user 2026-11-17 together with: ring 3 = current Huberman baseline, and
"when skill and table done, rerun Huberman".

## Decisions (user Q&A 2026-11-17, 40 questions + 2 preceding)

| # | Decision |
|---|---|
| pre-A | Huberman baseline: use the **ring-3 V⁴** run as the current baseline; update tables + plots. |
| pre-B | Sweep: early stopping **OFF** for the Huberman trials. |
| Q1 | Overleaf: work **offline for now**; the user clones later (token never passes through Claude). |
| Q2 | Clone path (later): `~/overleaf/geodesic_paper`. |
| Q3 | Local branch, **never push**; the user merges + pushes. |
| Q4 | Sweep Huberman trials switch to **ring 3** (transformer stays ring 4). |
| Q5 | Skill name `geodesic-paper-report`. |
| Q6 | Installed in `~/.claude/skills/`. |
| Q7 | Calls `geodesic-viz-report-mesh` scripts (single source for metrics / slope rule). |
| Q8 | Staged: coverage → generate → publish, with `--dry_run`. |
| Q9 | Spheres: `iso_log` (main) + `iso_f64_k4` (second set). |
| Q10 | TOSCA: `tosca_mm_clrf_v2_84_mmp_r1min_geo_ring4`, marked with `*` (TOSCA not finished). |
| Q11 | TOSCA Huberman: later; a `--` row carrying the `*`. |
| Q12 | One paper-level registry file. |
| Q13 | Missing classical baselines: computed as CPU jobs only with `--compute_baselines`. |
| Q14 | Never launches GPU evals; prints the command for anything missing. |
| Q15 | A cell is filled only when ALL expected shapes are present. |
| Q16 | `*` in TOSCA captions and rows + footnote "TOSCA experiments are in progress". |
| Q17 | TOSCA: all-shapes main table + per-animal appendix table. |
| Q18 | TOSCA average = mean over shapes. |
| Q19 | TOSCA order-of-accuracy table, same definitions (caption caveat: GT = exact polyhedral on the finest mesh). |
| Q20 | Main: sphere MAE, order, dataset-size, TOSCA* MAE. Appendix: L∞, iso_f64_k4 set, TOSCA* per-animal, hyper-parameters (+ full-row tables, validation error). |
| Q21/Q25 | Figures: (1) sphere convergence with the Huberman baseline + classical; (2) different V^k for BOTH ours and Huberman; (3) dataset-size scaling; (4) TOSCA* convergence. |
| Q22 | PDF (vector) + 300-dpi PNG copy. |
| Q23 | Paper style layer: ICML column widths, serif 8–9 pt, no in-image title, report-skill colors/markers. |
| Q24 | Dataset-size figure = propagation (fast-marching) error only; validation error → appendix. |
| Q26 | `generated/results_main.tex` + `generated/results_appendix.tex`, one `\input` line each in the article. |
| Q27 | Insert at marker comments `% AUTO-RESULTS-MAIN` / `% AUTO-RESULTS-APPENDIX`; stop if missing. |
| Q28 | `generated/numbers.tex` with `\newcommand` headline numbers. |
| Q29 | Main Huberman baseline = ring 3 now, **ring 4 after its rerun**; the early-stopped run is never shown in the paper. |
| Q30 | Train Huberman on V¹ and V² (ring 4, early stopping off), queued behind the ring-4 V⁴ rerun. |
| Q31 | Rerun set = ring-4 V⁴ only. |
| Q32 | Compile check with `tectonic` (conda env `tectonic`). |
| Q33 | Missing `\usepackage`s are reported, the preamble is never edited. |
| Q34 | Paper tables/figures hide rows with no result; `generated/STATUS.md` lists what is pending; partly filled rows keep `--`. (Exception by Q11/Q16: the TOSCA Huberman row is shown as `--*`.) |
| Q35 | Layout `generated/{tables,figures}` + `results_main.tex`, `results_appendix.tex`, `numbers.tex`, `STATUS.md`, `PROVENANCE.md`. |
| Q36 | Offline stand-in: `report_presentation/paper_generated/` (+ minimal wrapper article). |
| Q37 | Branch `auto-results`, recreated from the latest default branch on every run, one commit. |
| Q38 | Header comment in every `.tex` + `PROVENANCE.md`. |
| Q39 | Testing: real end-to-end run, tectonic preview, visual check of every figure, numbers checked against stored metrics, unit tests for formatting. |
| Q40 | This plan + final report; SKILL.md; CLAUDE.md / EXPERIMENTS.md / parent-plan updates. |

## Design

```
~/.claude/skills/geodesic-paper-report/
  SKILL.md
  scripts/paper_report.py     CLI: coverage | generate | publish | all   [--dry_run] [--compute_baselines]
  scripts/paper_data.py       registry + metrics loading (calls geodesic-viz-report-mesh aggregate), macro stats, orders
  scripts/paper_tables.py     LaTeX writers (per-level, order, per-animal, datasize, hparams), numbers.tex
  scripts/paper_figures.py    paper-style figures (PDF + PNG)
  scripts/paper_publish.py    target resolution (Overleaf clone vs offline), branch logic, markers, tectonic
  tests/test_paper_report.py  formatting / completeness / hide-empty / marker tests
RaDe-GS/report_presentation/paper_registry.yaml     the ONE registry (datasets, rows, roles, figures)
RaDe-GS/report_presentation/paper_generated/        offline target: generated/ + main.tex wrapper + preview PDF
```
Reuses `scripts/sphere_mesh/iso_log/tables/make_icml_tables.py` helpers (eval-tree loading,
macro stats, order fits, dataset-size and hyper-parameter rows) so the Markdown mirror in
`EXPERIMENTS.md` and the paper tables can never disagree.

## Phases

| # | Phase | Status |
|---|---|---|
| 0 | Sweep fixes (Huberman: early stopping off, ring 3); ring 3 = current baseline in tables/plots | **done** |
| 1 | TOSCA v2 baselines (VTP/FMM/heat, CPU jobs) | **done** (90 shapes dispatched, 70 evaluated shapes × 9 levels covered) |
| 2 | tectonic env (`conda run -n tectonic tectonic`) | **done** |
| 3 | Registry `report_presentation/paper_registry.yaml` + skill scripts | **done** |
| 4 | End-to-end run, tectonic preview (9 pages), figure review, numbers vs stored metrics, 15 unit tests, simulated-Overleaf branch test | **done** |
| 5 | SKILL.md + docs + final report | **done** |
| 6 | Huberman reruns: ring-4 V⁴ (early stopping off), V², V¹ | **done** (all evaluated 2026-11-21) |

## Remaining manual steps

1. When the ring-4 V⁴ rerun is trained and evaluated (`coverage` shows `hub_k4_r4` complete):
   set `main_huberman: hub_k4_r4` in `report_presentation/paper_registry.yaml` (Q29) and re-run.
2. Overleaf: the user clones to `~/overleaf/geodesic_paper` and adds the two marker comments;
   the next run then creates the `auto-results` branch (never pushed).
3. TOSCA: `michael19` has no level-1 (217,600-vertex) eval, so the whole level-1 column of the
   TOSCA* table is `--` under the all-shapes rule (Q15). Running that one eval fills it.
4. When TOSCA is final: remove `star: true`; add a real eval dir to the `hub_tosca` row.

## Revision 2 — user review of the first output (2026-11-17, evening)

The user reported three problems; decisions via AskUserQuestion:

| # | Problem / question | Decision + what was done |
|---|---|---|
| R1 | "Why 320 evaluations, aren't there 20 spheres?" | 320 = 20 held-out spheres × 16 resolution levels (one fast-marching run per mesh). No change. |
| R2a | Figure 1 legend showed only the asymptotic order; figure 2 showed none | Every convergence legend now gives both orders, `name (all levels | asymptotic)`; figure 2 got fits + orders; legends moved under the axes (they covered data once labels grew). |
| R2b | Asymptotic range of ours V⁴ was levels 3–13 → 3.83; level 13 is the first COLLAPSED level (4e-2 → 2e-1, local order 7.6) | **User: exclude the jump.** New rule in the report skill (`AUTO_JUMP_K`, see its SKILL.md): an interval whose local order is a high outlier is in neither range. Ours V⁴ 3.63 (3–12), V² 2.68 (5–11; was 4.30), V¹ 1.86 (7–15). Classical rows, the doubling ladder and TOSCA are unchanged. |
| R2c | "Add the asymptotic order to the order table" | Column headers spelled out (`all levels / asymptotic / pre-asympt.`); main order table now also lists every V^k variant of ours (`order_rows`). |
| R3 | Add `mesh_multilevel_iso_f32_k4` and `…_iso_f64_k4` to the order table + "a new plot" | **User (answer): a new TABLE, no plots; keep empty places, more levels may be computed afterwards.** Registry `order_extra` (two rows under "Doubling ladder") + `precision_table` (`tab_precision.tex`: MAE + L∞ per level + ratio). The float32 run has levels 9–16 only → levels 2–8 print `--`. |

Found while checking ("you may search for other problems"):

- **Pre-asymptotic range** included the excluded jump (ours V² "pre-asympt. order" 4.92) →
  it now starts on the coarse side of the jump.
- **Watchdog bug**: `snode` colours its output inside tmux, the parser matched nothing, and
  the watchdog reported "no node available" for an hour after gipdeep10 preempted host
  `icml_host_r2` (17:03). Fixed (TERM=dumb + ANSI strip, preempted nodes tried last,
  gipdeep6 removed); replacement host `icml_host_r9` opened on gipdeep11 at 18:11.
- **TOSCA figure** had a single labelled x tick → 0.5 / 2 / 5 are labelled on short axes.
- **OPEN — Huberman's asymptotic range**: its curve is S-shaped (local orders 1.6–1.9 at
  levels 1–4, up to 7.0 at levels 5–7, then 3.6 → 1.5 towards the coarse end). The rule
  returns levels 8–15 (order 2.31), the COARSE side of the steep part; all levels: 3.27;
  fine side only (levels 1–5): 2.08; old rule (levels 1–15): 3.43. Kept as the rule gives it
  (one rule for every method, range printed in the table) and reported to the user, who may
  ask for a pinned range.
- **Not done — float32 levels 2–8**: the same evaluation for the float64 run took 944 min
  on 4 GPUs (job 96655, 2026-08-04). All 4 GPUs of the QOS are held by the Huberman
  campaign, so it waits; command in `scripts/sphere_mesh/iso_log/EXPERIMENTS.md` §2.5.

## Log

- 2026-11-17 — 40-question Q&A; plan written; skill built, tested and documented; reruns launched.
- 2026-11-17 (evening) — Revision 2 (above): jump-excluding range rule, both orders in the
  legends, float64/float32 rows + precision table, 23 unit tests, watchdog fix. The ring-3
  V⁴ Huberman evaluation finished (floors, 320/320) and is now in the main table / figure 1.
