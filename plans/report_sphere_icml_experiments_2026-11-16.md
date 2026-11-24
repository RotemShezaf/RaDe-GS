# Report: sphere ICML experiments (2026-11-16 → 2026-11-24)

Plan: [plan_sphere_icml_experiments_2026-11-16.md](plan_sphere_icml_experiments_2026-11-16.md).
Follow-ups: [plan_geodesic_paper_report_skill_2026-11-17.md](plan_geodesic_paper_report_skill_2026-11-17.md),
[plan_sphere_experiments_report_2026-11-24.md](plan_sphere_experiments_report_2026-11-24.md).
Status: **DONE** — every planned run finished and is evaluated (7/7 Huberman chains, 14/14 sweep
trials, 2026-11-21 08:38). Nothing is running; all allocations are released.

**The full write-up for the supervisor is the PDF**
[report_presentation/experiments_report_2026-11-24/report.pdf](../report_presentation/experiments_report_2026-11-24/report.pdf)
(24 pages; rebuild: `python scripts/sphere_mesh/iso_log/report/build_experiments_report.py`).
This file is the short project record.

## What was run

| Experiment | Result |
|---|---|
| Ours (transformer, ring 4, 2 layers, 572,162 parameters) × allocation V⁰/V¹/V²/V⁴ | 4 models, 320/320 evals each (existed before this round) |
| Huberman et al. replication (`deep_solver`, 1,676,161 parameters) | 6 trainings: ring 3 × {V⁴, uniform}, ring 4 × {uniform, V¹, V², V⁴}; each evaluated with floors, 4 also `--no_floor` |
| Dataset-size W&B sweep `ugef7aja` | 14/14 trials (2 architectures × 7 nested sizes) |
| Classical baselines (FMM, heat, VTP) | log ladder, doubling ladder, TOSCA v2 |
| Paper output | `geodesic-paper-report` skill → `report_presentation/paper_generated/` (21 tables, 4 figures, 77 macros, compiles) |

## Main numbers (sphere_iso_log, 20 held-out spheres × 16 levels, MAE)

| | finest level (V=6800) | order, all levels ± SE of the slope |
|---|---|---|
| Ours V⁴ | 1.41e-5 | 3.53 ± 0.11 |
| Huberman ring 3, V⁴ (main baseline, same data) | 4.05e-5 | 3.27 ± 0.17 |
| Huberman ring 4, V⁴ (rerun, early stopping off) | 3.81e-5 | 3.32 ± 0.20 |
| Huberman ring 3, uniform, no floors (paper-style) | 2.71e-4 | 0.70 ± 0.03 |
| Exact polyhedral (VTP) | 3.50e-4 | 1.94 ± 0.01 |

- Ours vs the ring-3 baseline: lower error on 14/16 levels; ×1.12–4.9 on the twelve finest.
- Best of ours vs best of the six Huberman models, per level: ours wins on 16/16 (×1.48–3.2).
- Data efficiency: ours with 100k examples ≤ the baseline with all 6.4M.
- The ORDERS of ours and the baseline are NOT separated (0.26 ± 0.20). The order also depends
  on the allocation: ours-uniform has order 0.63 yet is more accurate than ours-V⁴ on 12/16
  levels and beats VTP on 16/16. Recommended headline: error per resolution, not the order.

## Precision-limit check (article Eq. maxacc and Appendix B)

`scripts/sphere_mesh/iso_log/analysis/precision_limit.py` (curves in `precision_limit.yaml`;
add a curve there to add a range). On the log ladder and the doubling ladder:

- p_max(ε=1e-6): 3.51 vs measured 3.53 ± 0.11 (log); 1.88 vs 2.13 ± 0.09 (doubling).
  Common ε fitted to both = 6.7e-7 → 3.64 and 1.96.
- The formula's two assumptions do not hold individually (coarse end = collapsed plateau,
  0.24 and 0.06 of h_max²); the log-ladder agreement is partly a coincidence; on sub-ranges
  the simple formula is off by 3.35 (rms).
- The Appendix-B model α h^p + β h^-s with ONE shared floor term fits both ladders (two
  different networks) to ×1.10; s = 1 and s = ½ equally good, s = 0 somewhat worse (ΔAICc 11),
  no floor rejected (ΔAICc 53.5). Under s = ½ the two ladders separately give the same β
  (8.1e-7, 7.8e-7) = float32 machine epsilon × D^1.5 × 1.18.
- NOT shown: that the floor IS round-off — the network was float32 in every run.
- Forecasts written down before the experiments: 435,200-vertex level error 1.39e-5 (s=1) /
  1.09e-5 (s=½) / 7.9e-6 (s=0); float16 moves the crossover to h ≈ 0.2–0.3.

## TOSCA* (preliminary)

Ours ×1.33–1.84 below VTP on levels 2–9, order 1.77 ± 0.03 vs 1.71 ± 0.02. The reference
(VTP on the ~2M-vertex L0) has an estimated error of 1.75e-3, so an order above ≈2.6 cannot be
measured on this ladder by any solver; order 3.5 needs a better reference or coarser levels.

## Problems met and how they were handled

- Stale working-tree `fast_marching.py` (restored from HEAD; copy in `plans/_attic/`).
- QOS `fourgpu` (4 GPUs): shared 1-GPU host allocations; repeated preemptions (gipdeep10 at least twice) →
  `icml_watchdog.py` + `run_missing_trials.py`. Watchdog bug: `snode` colour codes inside tmux.
- First ring-4 V⁴ Huberman run cut by early stopping at epoch 69 → parked as `..._earlystop69`,
  rerun with early stopping off. **The ring-3 uniform Huberman run was ALSO cut by early
  stopping (epoch 95/200)** — found 2026-11-24 while verifying the model table; it must be
  rerun before it is shown as the paper-style row.
- Huberman trainings are unstable with the present recipe (lr 1e-3, no warm-up): training
  loss spikes up to 2e9 (ring-4 V²); final checkpoints are normal.
- Asymptotic range included the collapse jump (3.83 → 3.63 after the fix of 2026-11-17).
- My first impression "the fine-level floor is flat, not ∝ 1/h" (stated to the user on
  2026-11-24 before fitting) was WRONG: the joint fit prefers s ∈ [½, 1] over a flat floor.

## Not done / open

- Single seed everywhere (run-to-run factor ≈1.7 from one repeated pair).
- float32-pipeline control evaluated on levels 9–16 only (levels 2–8: ≈16 h on 4 GPUs).
- Ours with ring 3; PE ablations; one architecture for all datasets (572k vs 969k).
- TOSCA: `michael19` level 1, Huberman on TOSCA, the sphere recipe.
- Overleaf: the user clones later; `auto-results` branch never pushed.

## Next round

See [handoff_sphere_next_round_2026-11-24.md](handoff_sphere_next_round_2026-11-24.md).
