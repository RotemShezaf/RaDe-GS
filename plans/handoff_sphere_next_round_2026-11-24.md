# Handoff: start here for the next round (written 2026-11-24)

The user wants to **begin again in a new session**. Nothing is running; no allocation is
held; everything is committed on `feat/deep-accurate-solver` (not pushed).

## Read first (10 minutes)

1. [report.pdf](../report_presentation/experiments_report_2026-11-24/report.pdf) — sections
   1 (summary), 4 (formula check), 5 (TOSCA ground truth), 6 (plan), appendix D (weak points).
2. [report_sphere_icml_experiments_2026-11-16.md](report_sphere_icml_experiments_2026-11-16.md).
3. [plan_sphere_experiments_report_2026-11-24.md](plan_sphere_experiments_report_2026-11-24.md)
   — the 20 decisions.

## Standing decisions of the user (do not re-ask)

- Supervisor (Ron Kimmel) wants an **ICML 2027** submission; deadline assumed late January
  2027 — **confirm the exact date with the user**.
- THE Huberman baseline = **ring 3, V⁴** (the paper's support). Other variants as in the V^k figure.
- Orders are reported **± standard error of the slope**; the all-levels order is the main
  number, the asymptotic range is secondary.
- Do not edit `main.tex` (the article); the user judges after reading the report.
- Targets: order ≥ 3.5 on TOSCA / SMAL / SMPL (see the ground-truth caveat below).
- Precision experiments: float32 and float64 on more ranges, float16 because many ranges
  become cheap; **float64 is required but goes last**. New ladders with ranges planned from
  the formula. Spheres first, TOSCA afterwards.
- Never push; commit only when asked.

## Proposed first steps (nothing launched yet — ask the user which to start)

| # | Step | Cost | Why first |
|---|---|---|---|
| 1 | Evaluate the doubling-ladder model on the 435,200-vertex level (`level_1_v435200`) | eval only, ~1 day / 4 GPUs | decides s = 1 vs ½ vs 0: predicted 1.39e-5 / 1.09e-5 / 7.9e-6 |
| 2 | float16 arithmetic on the existing weights, 6 sub-ladders | eval only, minutes–hours | predictions in `analysis/tab_pl_planned.tex` (negative orders on fine ranges) |
| 3 | TOSCA ground-truth budget (what order can L0-VTP certify per ladder) | CPU only | the 3.5 target cannot be met without it |
| 4 | Rerun Huberman ring-3 uniform with early stopping off + small LR/warm-up search | ~1 day / GPU each | the paper-style row is an early-stopped run; baseline unstable |
| 5 | Seeds (3×) for ours V⁴ and the ring-3 baseline | 14 h + 22 h per seed | no error bars on any ratio today |

Then: planned float32 ladders, float16 training, TOSCA with the sphere recipe, Huberman on
TOSCA, SMAL/SMPL, cross-dataset, ours ring 3, PE ablations, float64 (arithmetic test first,
one training last, ≈1 week on one GPU).

## Things that are easy to get wrong

- **Three different networks** are in the results: sphere log ladder 572,162 parameters
  (2 layers), doubling ladder 968,706 and TOSCA 968,705 (4 layers). Unify before the paper.
- **float16 inference is untested**: `compute_dtype` accepts only float32/float64 today; half
  precision needs code (model cast + FM bookkeeping) and a check that the network does not
  overflow. The "same weights, other arithmetic" tests need a ModelHandler dtype override
  (it currently follows the CHECKPOINT weight dtype).
- **TOSCA ground truth**: VTP on L0 is itself second order; estimated error 1.75e-3; max
  certifiable order on the present ladder ≈ 2.6.
- `snode` prints colour codes inside tmux — parse `TERM=dumb snode`.
- QOS `fourgpu`: max 4 GPUs; gipdeep10 preempts; gipdeep6 is too slow.
- Importing torch after pandas/matplotlib segfaults on the login node (use a subprocess, as
  `collect_models.py` does).

## Tools built in this round

| Tool | Use |
|---|---|
| `~/.claude/skills/geodesic-paper-report` | `paper_report.py --stage coverage|all` → paper tables/figures/macros |
| `scripts/sphere_mesh/iso_log/tables/collect_models.py` | verified facts of every checkpoint (registry `models:`) |
| `scripts/sphere_mesh/iso_log/analysis/precision_limit.py` (+ `.yaml`) | formula check; add a curve to add a range |
| `scripts/sphere_mesh/iso_log/report/build_experiments_report.py` | rebuild the PDF report |
| `scripts/sphere_mesh/iso_log/sweep/icml_watchdog.py`, `run_missing_trials.py` | multi-day runs under preemption |
| `scripts/sphere_mesh/iso_log/train/train_and_eval_chain.sh`, `eval/eval_checkpoint_fleet.py` | train → eval chains inside one allocation |
