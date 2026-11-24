# Plan: experiments report, model table, precision-limit check, next steps — 2026-11-24

Status: **DONE** (2026-11-24/25).
Parents: [plan_sphere_icml_experiments_2026-11-16.md](plan_sphere_icml_experiments_2026-11-16.md),
[plan_geodesic_paper_report_skill_2026-11-17.md](plan_geodesic_paper_report_skill_2026-11-17.md).
Final report (project record): `report_sphere_icml_experiments_2026-11-16.md`.
Deliverable for the supervisor: `report_presentation/experiments_report_2026-11-24/report.pdf`.

## Request (user, 2026-11-24)

All runs finished (7/7 Huberman chains, 14/14 sweep trials). Asked for: (1) a table of the
model parameters of ALL models used, in the reports; (2) a check whether the sphere
convergence ranges suit the `p_max` formula of the article (`main.tex`, Eq. maxacc);
(3) an elaborated report of what was done and the next steps — (a) better experiments on
TOSCA and other datasets, (b) a better test of the numerical-limit theory on spheres with
different floating-point precisions and ranges. 20 questions first. The supervisor wants
an ICML submission.

## Decisions (20 questions, AskUserQuestion, 2026-11-24)

| # | Decision |
|---|---|
| 1 | Model table goes into the paper appendix AND the new report. |
| 2 | One row per configuration (sweep = one row per family). |
| 3 | Columns: architecture, input, training recipe, outcome, number of parameters — "really check the parameters" ⇒ counted on the checkpoint, never copied from comments. |
| 4 | The early-stopped ring-4 V⁴ Huberman run is listed in the REPORT only, flagged discarded. |
| 5 | Formula check on: all 16 levels of the log ladder AND the doubling ladder (the wide range that is not log-spaced). Look for a COMMON epsilon. |
| 6 | Epsilon is FITTED to both ladders, with a tool that takes more ranges later. |
| 7 | Depth: plug-in + the two assumptions behind the formula + fit of the Appendix-B error model. |
| 8 | Do NOT use / edit `main.tex` for now. Write, as an appendix, exactly how the asymptotic range is computed (the formula). The user judges after reading the calculation. |
| 9 | Audience: supervisor-ready main part + candid appendix. |
| 10 | Format: PDF from LaTeX + source. |
| 11 | Orders are reported with ± = standard error of the fitted slope, in the tables. The asymptotic range is NOT the important measure; the all-levels fit ± is. |
| 12 | THE Huberman baseline = ring 3, as in the original paper (supersedes "switch to ring 4"); the other variants are shown as in the V^k figure. |
| 13 | New datasets: SMAL and SMPL. |
| 14 | Target on TOSCA / new datasets: order 3.5 or more. |
| 15 | Dataset plan: TOSCA with the sphere recipe, Huberman on TOSCA, cross-dataset generalization, SMAL + SMPL; and more sphere experiments to fill the gaps of the float-limit theory — spheres only for now, TOSCA afterwards. |
| 16 | Run nothing now. Cancel the finished jobs. Prepare everything for a NEW session. |
| 17 | Precision plan: more ranges for the float64 and float32 models, maybe float16 (many ranges become cheap to measure). float64 is required but scheduled LAST. |
| 18 | Range plan: new ladders with ranges planned from the formula. |
| 19 | Schedule against the ICML 2027 deadline; exact date unknown — assumed late January 2027 and marked as an assumption. |
| 20 | Handoff: final report of the experiment plan + docs + handoff note, AND commit on the branch (no push). |

## Phases

| # | Phase | Status |
|---|---|---|
| 0 | Cancel the idle allocation (job 121566), stop the refresh loop, close the campaign tmux sessions | done |
| 1 | `collect_models.py` (parameters counted on every checkpoint) + model tables in the paper skill | done |
| 2 | ± (standard error of the slope) on every fitted order | done |
| 3 | `analysis/precision_limit.py`: plug-in, assumptions, common epsilon, Appendix-B fits, sub-ranges, forecasts | done |
| 4 | Experiments report (LaTeX → PDF, 24 pages) incl. the asymptotic-range definition | done |
| 5 | Final report of the experiment plan, docs, memory, handoff note, commit | done |

## Log

- 2026-11-24 — 20 questions answered; cleanup done; model tables + ± done.
- 2026-11-24/25 — precision-limit analysis, report PDF, final report, handoff, docs, commit.

## Findings worth remembering

- Verifying the model table found: three different networks in the results (572,162 /
  968,706 / 968,705 parameters); the ring-3 uniform Huberman run was early-stopped at epoch
  95/200; Huberman trainings have loss spikes up to 2e9.
- The orders of ours and the ring-3 baseline are not separated (0.26 ± 0.20); the order
  depends on the allocation. Recommended headline = error per resolution.
- Formula check: common ε = 6.7e-7; assumptions fail individually; Appendix-B model with a
  shared floor fits both ladders (×1.10), s ∈ [½, 1] preferred over a constant floor.
- TOSCA reference caps the measurable order at ≈2.6.
- Interpretation of decision 12: "ring 3 as in the paper" = the ring-3 **V⁴** run (same data as
  ours, the strongest ring-3 model); the ring-3 uniform no-floors row is the paper-STYLE row
  and stays in the appendix tables until it is rerun without early stopping.
