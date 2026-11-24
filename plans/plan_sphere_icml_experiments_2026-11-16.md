# Plan: sphere `iso_log` ICML experiments — tables, Huberman baseline, dataset-size sweep — 2026-11-16

Status: **DONE** (2026-11-24) — final report: [report_sphere_icml_experiments_2026-11-16.md](report_sphere_icml_experiments_2026-11-16.md).
Branch: `feat/deep-accurate-solver` (no commits unless the user asks).
Final report: `report_sphere_icml_experiments_2026-11-16.md` (written at the end).
Living experiment registry + Markdown tables: [scripts/sphere_mesh/iso_log/EXPERIMENTS.md](../scripts/sphere_mesh/iso_log/EXPERIMENTS.md).
LaTeX tables: `report_presentation/icml_tables/`.

## Goal

1. **Part 1** — inspect the sphere eval results on `TrainData/Sphere/mesh_multilevel_iso_log`
   and produce ICML-format tables (LaTeX + Markdown mirror) with `--` cells for pending runs.
2. **Part 2** — train + evaluate the Huberman/Bracha/Kimmel local solver
   (arXiv:2602.22275, `model.architecture: deep_solver`) as a baseline on iso_log; add it to all
   iso_log plots; extend the `geodesic-viz-report-mesh` skill to several learned methods.
3. **Part 3** — wandb sweep over **training-set size** (transformer + Huberman), FM-evaluate
   every run, fill the tables.

## State found at inspection (2026-11-16)

| Item | State |
|---|---|
| iso_log FM eval | ONLY `sphere_iso_log_mm_80_k4_geo_ring4` (transformer, k4): spheres 80–99 × 16 levels = 320 runs, + VTP/FMM/heat baselines + `report_mesh/` |
| iso_log transformer checkpoints | uniform / k1 / k2 / k4 all finished 150 epochs (2026-08-05); uniform/k1/k2 **never evaluated** |
| Huberman (`deep_solver`) | 8 ring-4 configs prepared (2026-09-18), **none trained** |
| iso_f64_k4 eval | `sphere_iso_mm_80_f64_k4_geo_ring4_f32c` on disk — user: valid, include as second table set |
| wandb | v0.24.0, logged in, project `gaussian-patch-transformer`; trainer has `max_examples` + `subset_seed` |
| **Working tree** | `geodesic_propagation/fast_marching.py` is a STALE pre-mesh-track version (mtime 2026-10-02; no `use_floors`, `seed_mode`, `blocked_indices`, `faces`/`input_type`) — incompatible with the current `run_eval_propagation.py` |
| Paper protocol (Sec. 5) | "randomly sampled spheres at different resolutions", **100,000 examples**, 3-ring support, double precision, unit-mean-L2 scaling; NO per-resolution weighting, NO optimizer/lr/epochs stated |

## Decisions (user Q&A 2026-11-16, 50 questions)

| # | Decision |
|---|---|
| Q1 | Stale `fast_marching.py`: explore, fix so it serves BOTH Huberman and transformer evals, verify with a small test. |
| Q2 | Tables cover iso_log (main). |
| Q3 | Run the three missing transformer FM evals (uniform, k1, k2). |
| Q4 | Metrics: MAE + L∞, macro mean ± std over the 20 eval spheres. |
| Q5 | Per-level table with all 16 levels (full-width `table*`) **plus** an order-of-accuracy table (asymptotic and non-asymptotic ranges, all methods) **plus** hyperparameter documentation. |
| Q6 | LaTeX (booktabs) + Markdown mirror. |
| Q7 | Mantissa with shared ×10⁻ᵏ header, best per column bold. |
| Q8 | Pending cells = `--` + caption footnote; generator fills them automatically. |
| Q9 | Hyperparameter tables: (a) training recipe per model, (b) dataset, (c) FM inference settings. |
| Q10 | Slope ranges = the report skill's existing asymptotic / all-fit split (stated in the caption). |
| Q11 | Order of accuracy on MAE and L∞. |
| Q12 | Baselines: VTP, FMM, heat **and Huberman** (Huberman = the most important baseline for the main results, k4). |
| Q13 | `iso_f64_k4` (`…_geo_ring4_f32c`) = second table set, same layout. |
| Q14 | Huberman trained on iso_log only; the f64_k4 table keeps a `--` Huberman row. |
| Q15/Q17 | Paper has no per-level weighting ⇒ uniform is the paper-style arm; first wave = k4 and uniform, f32c; more later. |
| Q16 | (superseded by Q17/Q25) full-f64 Huberman runs deferred to a later wave. |
| Q18 | Ring 3 (paper) + ring 4 (matched to our transformer). |
| Q19 | Sizes 100k (as published) and full 8M — the 100k point comes from the Part-3 sweep. |
| Q20 | Keep repo normalization (max-radius), documented as a deviation. |
| Q21/Q25 | **Four Huberman trainings: {uniform, k4} × {ring 3, ring 4}, f32c, full 8M, one per node.** |
| Q22 | Prepared MLP recipe: AdamW 1e-3, batch 1024, 200 epochs, no warmup, cosine→1e-6, wd 1e-4, clip 1.0, patience 30, MSE. |
| Q23 | Table-4 Model 1 only. |
| Q24 | 1 seed (42). |
| Q26 | Node map: k4-r4 → gipdeep12 (L40S), uniform-r3 → gipdeep10 (A6000), k4-r3 → gipdeep11, uniform-r4 → gipdeep9 (re-check `snode` at launch). |
| Q27 | 48 CPU / 44 workers per training job. |
| Q28 | Smoke test first (1 epoch, 20k examples, wandb off), then `--time 3-00:00:00`. |
| Q29 | Huberman eval in BOTH FM modes: with floors and `--no_floor`. |
| Q30 | Keep Euclidean ring-1 seeding for Huberman (same as transformer). |
| Q31 | Every new eval = spheres 80–99 × 16 levels, same sources as the k4 eval. |
| Q32 | Auto-chain FM eval when a training finishes. |
| Q33 | Label: "Huberman et al. (our reimpl.)". |
| Q34 | Plots: iso_log report only. |
| Q35 | Skill: generic opt-in `--extra_model LABEL=EVAL_DIR` (repeatable); absent ⇒ unchanged. |
| Q36 | Graphs + tables + docx (Huberman columns in the comparison grids; no extra per-shape heatmap sweep). |
| Q37 | Dataset size = number of training examples. |
| Q38 | Grid: 10k, 30k, 100k, 300k, 1M, 3M, 8M (full). |
| Q39 | Sweep both families: transformer + Huberman (14 runs). |
| Q40 | Sweep dataset: k4, ring 4. |
| Q41 | True wandb sweep (grid) with one agent per SLURM GPU job. |
| Q42 | wandb project `gaussian-patch-transformer`. |
| Q43 | Fixed gradient-step budget across sizes (epochs scaled up for small sets) + early stopping. |
| Q44 | One fixed shared validation set (opt-in trainer change). |
| Q45 | Nested uniform-random subsets (one seeded permutation of the train pool; size N = first N). |
| Q46 | Sweep metric = FM eval MAE on all 16 levels (+ wandb val MAE). |
| Q47 | Retrain the 8M point inside the sweep. |
| Q48 | Sweep runs in parallel with Huberman on leftover GPUs (≤6 agents). |
| Q49 | One plan + `EXPERIMENTS.md` + `report_presentation/icml_tables/`. |
| Q50 | Proceed end-to-end; stop only for suspicious data / failures. No git commits. |

## Phases

| # | Phase | Status (2026-11-16 18:45) |
|---|---|---|
| 0 | Plan file | **done** |
| 1 | `fast_marching.py`: stale working tree diagnosed (pre-mesh-track copy, mtime 2026-10-02, would crash every eval: no `use_floors`/`seed_mode`/`blocked_indices`/`faces`); backed up to `plans/_attic/fast_marching.stale_worktree_2026-10-02.{py.txt,patch}`; committed version restored; tests 221 passed / 18 failed (= the known baseline set); two stored k4 evals reproduced to 2.4e-7 | **done** |
| 2 | Table generator `scripts/sphere_mesh/iso_log/tables/{make_icml_tables.py,experiments.yaml}` → 10 `.tex` in `report_presentation/icml_tables/` + Markdown block in `EXPERIMENTS.md`; pending cells `--` | **done** (auto-refills) |
| 3 | Transformer FM evals uniform / k1 / k2 (inside the host allocations) | **running** (~80/320 each) |
| 4 | Huberman: ring-3 configs, 44 workers, smoke (train + eval floors/no-floor) PASS, 4 trainings launched one per node with evals chained | **running** (epoch ~4-5 of ≤200, ~4.5 min/epoch) |
| 5 | Sweep infra (`fixed_val_split`, nested subsets, `epoch_train_examples`; 15 tests), W&B sweep `ugef7aja`, trial runner, end-to-end smoke PASS, 3 agents launched + 4 follow-up agents queued behind the Huberman chains | **running** (trials n10k / n30k / n100k transformer) |
| 6 | Auto-chain: `train_and_eval_chain.sh` (Huberman), `run_datasize_trial.py` (sweep) | **done** (armed) |
| 7 | Skill `geodesic-viz-report-mesh`: `--extra_model`, `level_suffix`, collision-free slope labels; byte-identical without the flag; backup in `plans/_attic/geodesic-viz-report-mesh.backup_2026-11-16/` | **done**; plots regenerate automatically when Huberman evals complete |
| 8 | Fill tables (auto, `refresh_reports.py --loop_minutes 30` in tmux `icml_refresh`); `EXPERIMENTS.md`; CLAUDE.md / README updates; final report | docs **done**; final report **pending** (after the runs finish) |

## Deviations / findings during execution

- **QOS `fourgpu`**: the account may hold at most 4 GPUs. User decision (extra question):
  share GPUs. Implementation: four 1-GPU "host" allocations in tmux
  (`icml_host_gipdeep{9,10,11,12}`, 80/48/80/72 CPUs, `--time 5-00:00:00`, SLURM jobs
  120188–120191); every training / eval / sweep agent runs inside them as a background
  process. **The allocations end 2026-11-21 ~18:00** — anything unfinished then dies
  (sweep trials restart from scratch; evals are resumable).
- Q26 node map as decided (k4-r4 → gipdeep12, uniform-r3 → gipdeep10, k4-r3 → gipdeep11,
  uniform-r4 → gipdeep9). Q28: time limit is the host's 5 days (covers the sweep) rather
  than 3 days.
- Q7: one power of ten for a whole table is unreadable (4 orders of magnitude across
  levels), so the per-level tables use a per-COLUMN power-of-ten header row.
- Q10: besides "all" and "asymptotic" (the skill's auto range) the order table also
  reports the "pre-asymptotic" (coarser-than-asymptotic) fit.
- Q36: the sphere report never had heatmap grids (no renders exist), so the docx gets
  the graphs + tables only.
- "Dataset size" N counts TRAINING examples; the full point is 6,398,720 (= 80% of
  7,998,400), not 8M.
- f64_k4 second table set: classical baselines for the finest evaluated level (217,600)
  were missing and were computed (60 CPU jobs, all done); two heat failures remain
  (sphere81/L15, sphere90/L14) ⇒ those two heat cells stay `--`.
- First partial look (uniform-data transformer, 5 of 20 spheres): error is flat ~1e-4
  across all levels, unlike V⁴ (1e-5 fine, saturating to 0.2 at V ≤ 48). To be confirmed
  on the full 320-mesh eval.

## How to check progress

```bash
tail -n 20 geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/refresh_loop.log   # counts per run
tmux attach -t icml_refresh          # table/report refresh loop (every 30 min)
tmux attach -t icml_host_gipdeep12   # a host allocation shell (jobs are background processes)
ls geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/   # chain_*.log, agent_*.log, eval_*.log
```

## Log

- 2026-11-16 — inspection, 50-question Q&A, plan written; phases 1, 2, 6, 7 done; phases
  3, 4, 5 launched.
- 2026-11-16 20:35 — **gipdeep10 host PREEMPTED** (SLURM `preempt/partition_prio`: every
  gipdeep node also belongs to an owner partition with a higher priority tier, so any of
  our `all`-partition jobs can be killed; an interactive `srun --pty` host is not
  requeued). Lost: Huberman uniform/ring-3 at epoch 32 of ≤200.
- 2026-11-16 21:37 — added `scripts/sphere_mesh/iso_log/sweep/icml_watchdog.py` (tmux
  `icml_watchdog`, every 10 min; state in `_logs_icml_hosts/watchdog_state.json`): a dead
  host is replaced on the node with the most free CPUs, its Huberman chain restarted
  **from scratch** (dead run's checkpoints moved to `<dir>.preempted_<stamp>`; no resume,
  so every baseline follows one uninterrupted recipe; `--skip_train` if training had
  finished) and a sweep retry runner started. First cycle: host `icml_host_r1` on
  gipdeep6 (job 120664, 30 CPUs, GTX 1080 Ti), uniform/ring-3 restarted with 26 workers.
- Sweep retries: `wandb agent` never re-issues a crashed grid point and a run cannot be
  attached to sweep `ugef7aja` from outside its agent (tested: "sweep not found"), so
  `sweep/run_missing_trials.py` reruns dead trials as ordinary W&B runs of the same
  project (group `sphere-iso-log-k4-datasize`, tag `datasize-retry`).
  `run_datasize_trial.py` now refuses to start a trial that wrote a file in the last
  40 min (claim by activity), so agents and the retry runner never duplicate a trial.
- Measured pace (3.5 h in): Huberman 4.4–7.5 min/epoch (⇒ 15–25 h for 200 epochs);
  sweep transformer trials 9–14 min/epoch with 20–24 workers next to a Huberman run
  (⇒ up to ~30 h each if early stopping does not fire). Expect the sweep to need
  ~2.5–3 days; the host allocations end 2026-11-21 ~18:00.
- 2026-11-17 14:35 — gipdeep6 (2012 Xeons) ran the restarted uniform/ring-3 Huberman at
  ~24 min/epoch; released, run restarted from scratch on gipdeep11 (slot of its queued extra
  agent); replacement host `icml_host_r2` on gipdeep10 (job 121173, 54 CPUs) runs a sweep agent.
- 2026-11-17 — **Huberman ring-4 V⁴ was cut by early stopping at epoch 69** (training-loss
  spikes 25 / 764, val MAE 4e-4..2.5e-3, best 2.1e-4 at epoch 39) while ring-3 V⁴ ran all
  200 epochs to 7.0e-5. User decisions: ring-3 V⁴ = current baseline; sweep Huberman trials
  = ring 3 + early stopping off; rerun ring-4 V⁴ with early stopping off, then train ring-4
  V² and V¹; new `geodesic-paper-report` skill — see
  [plan_geodesic_paper_report_skill_2026-11-17.md](plan_geodesic_paper_report_skill_2026-11-17.md).
  The early-stopped run is parked as `sphere_iso_log_mm_80_k4_deep_ring4_f32c_earlystop69`.
- 2026-11-17 — first complete results: transformer evals uniform/k1/k2 (all 320/320).
  V² beats V⁴ at levels 3–12; V¹ and uniform trade fine-level accuracy for robustness at
  coarse levels (uniform: 7.5e-5 … 4.6e-4 across ALL levels). Early-stopped Huberman ring-4
  V⁴: 2.8e-4 at the finest level (ours 1.4e-5), asymptotic order 3.03 (ours 3.83), floors
  vs no floors nearly identical.
