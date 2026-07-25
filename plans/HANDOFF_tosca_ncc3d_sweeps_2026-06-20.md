# HANDOFF — TOSCA NCC-3D render + per-animal Gaussian sweeps (2026-06-20)

Pick-up doc for continuing in a new session. Companion to
`plan_tosca_ncc3d_missing_highres_2026-06-19.md` and
`doc_tosca_render_sweep_pipeline_2026-06-19.md`.

## Objective
Render NCC-3D COLMAP + train Gaussian sweeps for the 63 high-res TOSCA poses that
were missing from `TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/`.
**Render + Gaussians only** (no geodesic/MMP). New shapes will be added
**commented-out** to `tosca_all_ncc_3d.txt` until geodesic GT exists.

## DONE
1. **Render: all 63/63 poses complete** (900 imgs each, butterfly_3; wolf1/wolf2 butterfly_4).
   Steps recorded in `DataSets/configs/tosca/subdivide/subdivide_steps.txt` (63 appended).
2. **Per-animal sweep mechanism** (NEW — replaces flat u8/u14/u15/u17 for all shapes):
   - `scripts/tosca/benchmark/benchmark_sweep_ncc3d.sh` got a backward-compatible
     **`--configs u16,u17,u20`** flag. It selects from a `MASTER_CONFIGS` pool built by
     **parsing every `uNN` line in the file (active AND commented)** — so u16/u19/u20 and all
     other commented sweeps are selectable. Absent flag ⇒ unchanged behavior.
   - `scripts/tosca/benchmark/sweep_per_animal_ncc3d_tmux.sh` (NEW orchestrator): for each
     requested shape, runs ONLY the sweeps that exist for that shape's **animal** in
     `tosca_all_ncc_3d.txt`. One srun (N GPUs), loops animals, each calling the driver with
     the right `--configs`. Passes both resolutions so wolf(butterfly_4) and the rest
     (butterfly_3) each match; mismatches auto-skip.
3. **Per-animal sweep sets** (parsed from `tosca_all_ncc_3d.txt`, uncommented lines only):
   | animal | configs | | animal | configs |
   |---|---|---|---|---|
   | cat | u16,u17,u20 | | horse | u8,u14 |
   | centaur | u8,u14,u17,u19 | | michael | u14,u17 |
   | david | u17 | | victoria | u15 |
   | dog | u15,u17 | | wolf | u8 |
   | gorilla | **NONE** (all commented) | | | |

## RUNNING NOW (updated 2026-06-21)
### Batch 1 — first 20 shapes — FINISHING
- **Job 88072** on **gipdeep7** (3 GPU, 8 CPU), tmux `tosca_sweep_pa`. On its **final batch**
  (wolf1,wolf2 / butterfly_4 / u8) as of 2026-06-21. 18/20 shapes done; wolf training now.
- 20 shapes: cat1,cat3,cat4 · centaur2,centaur3 · david1,david6 · dog1,dog2,dog3 ·
  horse5,horse6 · michael1,michael3,michael4 · victoria1,victoria4,victoria7 · wolf1,wolf2.
- ⚠️ **cat1 had FAILED in batch 1** (3 stale error-report dirs, crashed first attempt,
  no train output). FIXED 2026-06-21: deleted the 3 stale dirs and re-queued cat1 in batch 2.
- Watcher `b7q4y1h0r` fires when 88072 finishes, reporting trained_sweeps/40.

### Batch 2 — next 20 shapes + cat1 re-run
- **Group A — DONE.** Job 88188 on gipdeep9 (tmux `tosca_sweep_pa2_g9`), 25/25 plys:
  cat1,cat5,cat6,cat7,cat8,cat9,cat10 (u16/u17/u20) + david10..13 (u17). cat1 re-run ✓.
- **Group B — RUNNING (2026-06-21, re-split off the stuck gipdeep10 job 88189 which was cancelled).**
  Original Group B (centaur4 + 5 dogs + 4 horses, 22 jobs) sat PENDING on gipdeep10 (0 free GPU)
  for ~10h; cancelled and re-split 1-GPU-each across two nodes to start immediately:
  - **Job 88208** on **gipdeep9** (1 GPU, 4 CPU), tmux `tosca_sweep_pa2b_g9`:
    dog5,dog6,dog7,dog8,dog10 (u15/u17) — 10 trainings, serial (max_parallel 1).
  - **Job 88207** on **gipdeep11** (1 GPU, 4 CPU), tmux `tosca_sweep_pa2b_g11`:
    centaur4 (u8/u14/u17/u19) + horse7,horse14,horse15,horse17 (u8/u14) — 12 trainings, serial.
  - 1 GPU each ⇒ slow (~8–13h/node). If a 2nd GPU frees, can bump for ~2× speed.
  - Check: `squeue -u $USER` · `tmux attach -t tosca_sweep_pa2b_g9` (or `_g11`).
- GOTCHA seen: orchestrator srun has no `--mem`, so jobs take a big default (~503G). Fine on the
  1 TB nodes; will NOT fit small nodes (gipdeep6 ~125G). Stick to the big nodes, or add `--mem`.
- GOTCHA: QOS is `fourgpu` (max 4 GPU/user). The mesh-multilevel model-training jobs (`mm_*_train`)
  also use GPUs — subtract those from the 4 before sizing sweep `--gpus`.

### Batch 3 — final 21 shapes (michael + victoria) — RUNNING (2026-06-21)
- **Job 88367** on **gipdeep9** (2 GPU, 8 CPU, max_parallel 2), tmux `tosca_sweep_pa3_g9`:
  michael5,6,7,8,9,10,11,12,13,14,15,17,18,19 (u14/u17) + victoria10,12,17,21,23,24,25 (u15).
  ~35 real trainings. Sized to 2 GPU because 2 of the 4-GPU QOS were held by `mm_*_train`.
- Check: `squeue -u $USER` · `tmux attach -t tosca_sweep_pa3_g9`.

## ALL NON-GORILLA SHAPES NOW COVERED
Batch 1 (20) + Batch 2 (21 incl. cat1 fix) + Batch 3 (21) = all 62 non-gorilla high-res poses
trained (or training). ONLY REMAINING: **gorilla1, gorilla14** — still blocked on the gorilla
sweep decision (see DECISION NEEDED above; gorilla has no valid sweeps in tosca_all_ncc_3d.txt).

## DECISION NEEDED
- **gorilla1, gorilla14**: gorilla has NO valid sweeps in `tosca_all_ncc_3d.txt` (all
  commented — no repair_partial geodesic). So the per-animal orchestrator SKIPS gorilla.
  Choose one: (a) skip gorilla for now; (b) use the commented gorilla sweeps (gorilla5 u8/u14,
  gorilla8 u27 — `--configs u8,u14,u27`); (c) use the default 4 (u8,u14,u15,u17).

## AFTER ALL SWEEPS (per shape)
1. `python scripts/tosca/benchmark/choose_sweep_results.py …` to pick the best `sweep_uXX`.
2. Append the chosen path(s) **commented-out** to
   `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt`
   (valid only after geodesic GT / repair_partial — out of current scope).

## NOTES / GOTCHAS
- Benchmark `--dry_run` STILL `mkdir`s empty `sweep_u*` dirs (mkdir precedes the dry-run
  check in `run_single_sweep`). If you dry-run the driver directly, clean stray empty dirs after.
- Render is CPU-bound (Open3D offscreen); GPUs idle during render. Training (benchmark) is GPU-bound.
- The `geo_*` SLURM jobs are the **mesh-vertex track** (`mesh_multilevel/`, CPU-only) — unrelated,
  no collision.
- Output per run: `<shape>/<res>/light_0/sweep_u<NN>/point_cloud/iteration_45000/point_cloud.ply`.
- Key files: driver `scripts/tosca/benchmark/benchmark_sweep_ncc3d.sh`;
  orchestrator `scripts/tosca/benchmark/sweep_per_animal_ncc3d_tmux.sh`;
  sweep sets `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt`.
