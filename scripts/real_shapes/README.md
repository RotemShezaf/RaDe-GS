# scripts/real_shapes — FAUST_r / SMAL_r mesh-vertex datasets "exactly like `tosca_log_v2`"

Plan: `plans/plan_faust_smal_log_v2_2026-12-20.md`; report (SMAL_r, 2026-12-23):
`plans/report_faust_smal_log_v2_2026-12-20.md`. Status: **SMAL_r done 49/49**; FAUST_r level 0 only.

## Pipeline (per shape, all CPU, conda `geo_splat`, every heavy step through `srun`)

| step | what | script | result file |
|---|---|---|---|
| 0 | download + convert the low-res meshes, names, splits | `prepare_inputs.py` | `TrainData/<D>/processed/<shape>/mesh_low_res_v<V>.ply`, `shapes.txt`, `splits/` |
| 1 | level 0: butterfly ×4 (ω 0.4) + CGAL isotropic remesh → ~2 M vertices | `build_l0_only.py` | `<v2>/<shape>/_l0_build.json`, `level_0_v<N>/mesh.ply` |
| 2 | halving ladder (3 extra levels + 217,600 … 3,400) + 64 FPS sources | `scripts/tosca/subdivide_mesh/build_l0_v2_parallel.py stage --transfer index` | `_geo_pending.json`, level dirs |
| 3 | exact VTP distances on level 0, 2 sources per chunk, 16 chunks at once | `… vtp --start --end --skip_existing` | `_d0_parts/part_XXXX_YYYY.npy` |
| 4 | assemble + index transfer + manifest | `… finalize` | `manifest_decl0_v2.json` |
| 5 | validation gate: every level + deep 1 M-triple check of level 0 | `scripts/tosca/subdivide_mesh/_validate_v2_one.py` | `TrainData/<D>/_validation/v2/<shape>.json` |
| 6 | log ladder, 16 levels 217,600 → 850 (TOSCA targets, retries) | `scripts/tosca/subdivide_mesh/build_log_ladder_v2.py` | `TrainData/<D>/mesh_multilevel_log_v2/<shape>/` |
| 7 | validation of the log ladder | `scripts/tosca/subdivide_mesh/validate_l0_v2.py --root <log root>` | `<shape>/validate_v2.json` |
| gate | decisions between steps; the record | `gate.py` | `TrainData/<D>/_status/<shape>.json` |

`run_shape.sh <D> <shape> [NPAR=16] [CHUNK=2] [UPTO=all|stage|finalize]` runs steps 1–7 for one shape
inside one allocation, skipping what exists. `run_pipeline.sh --dataset D --node_slots "node:k …"
--cpus N --upto …` runs one `srun` per shape, k at a time per node, skipping shapes whose status is ok.
`run_all.sh` (run inside tmux) does three phases sized from `snode`: **A** steps 1–2 at 2 CPUs,
**B** steps 3–4 at 16 CPUs (≤4 shapes per node; ~49 GB peak per shape), **C** steps 5–7 at 2 CPUs.

```bash
tmux new-session -d -s real_shapes "cd ~/RaDe-GS && DATASETS=SMAL_r bash scripts/real_shapes/run_all.sh 2>&1 | tee -a TrainData/_real_shapes_run.log"
```
Env knobs: `DATASETS`, `EXCLUDE="nodeA nodeB"`, `RESERVE` (CPUs left free per node), `CAP_A/B/C`.

## Gate rules (gate.py, plan decision 9)

The deliverable (the log ladder) is built from level 0 and `level_1_v217600` only. A shortcut edge /
Inf / non-manifold edge on another v2 level (an extra level or halving levels 2–7) is recorded in the
status JSON and the shape continues (TOSCA michael7 case; 5 SMAL_r shapes). A defect on level 0 or
level 1, any Inf, or a new-boundary fraction > 4 % stops the shape.

## Resume after a crash (read this first)

1. **`python scripts/real_shapes/check_parts.py --dataset D --delete`** — a disk-quota failure leaves
   files TRUNCATED, not missing (`np.load` → "No data left in file"; `_geo_pending.json` can be 0 bytes →
   `JSONDecodeError` in `vtp`). `--skip_existing` would keep a truncated part and `finalize` would build a
   wrong level 0. Delete a 0-byte `_geo_pending.json` by hand: `run_shape.sh` then reruns the stage.
2. Rerun the same `run_all.sh` / `run_pipeline.sh` command: shapes with `"ok": true` are skipped, the
   others continue from the first missing result.
3. A validator killed with rc −9 is an out-of-memory kill: the v2-root validator holds ~13 GB (CGAL tree
   over 4 M faces) and SLURM does not enforce `--mem` here, so never run more than ~8 on gipdeep6
   (128 GB). Move the stale `_validation/v2/<shape>.json` aside and rerun the shape with
   `srun --mem=64G --cpus-per-task=8 bash scripts/real_shapes/run_shape.sh D <shape> 16 2 all`.

## After the build

- `python scripts/real_shapes/aggregate_status.py --dataset D` → `_status/summary.{json,md}` (per-shape
  table: gate, levels, defects, deep check, log ladder completeness vs the TOSCA targets, minutes).
- `bash scripts/real_shapes/revalidate_all.sh D [P]` → fresh `validate_l0_v2.py` on every (root, shape),
  round-robin over big-memory nodes (`NODES=…` to override), logs in `_validation/recheck_<date>/`.
- `python scripts/real_shapes/integrity_sweep.py --dataset D` (through `srun --mem=48G`) →
  `_validation/integrity_sweep.json`: 0-byte files, `dvert` float32 (64, V) finite ≥ 0, self distance 0,
  source symmetry, source positions, level-0 links, target counts, level 1 identical in both roots.

## Storage

Per shape: v2 root ~1.5 GB (level 0 with 64-source distances 0.5 GB, three extra levels 0.8 GB),
log ladder ~0.11 GB. The home quota cannot be read and killed the 20 Dec build; the SMAL_r v2 root
therefore lives on `/mnt/gipnetapp_public/rotem.shezaf/TrainData/SMAL_r/…` behind a symlink at the
usual `TrainData/SMAL_r/mesh_multilevel_subset_cascade_ladder_rf_v2`. The share is mounted on every
gipdeep node (450–600 MB/s, files appear owned by root, mode 777) but **has no symlinks**, so the log
ladder (whose `level_0_v*` is a symlink) stays in home. FAUST_r went the same way on 2026-12-24: v2 root
147 GB on `/mnt/gipnetapp_public/rotem.shezaf/TrainData/FAUST_r/…` behind the symlink, log ladder 19 GB in home.
On the share `rsync` / `cp` cannot set modes or times (`--no-perms --no-owner --no-group`, `cp --no-preserve=mode`);
the warnings are harmless.

`run_all.sh` caps gipdeep6 (128 GB) per phase by memory (16 / 2 / 7 jobs): 14 phase-C validators of ~13 GB were
OOM-killed there on SMAL_r and had to be stopped by hand on FAUST_r (the stopped shapes keep their old status
and are picked up by a rerun of `run_pipeline.sh` on big-memory nodes).

## Figure-5 experiment on a real-shape dataset (`log_v2_experiment/`, 2026-12-23 → 25)

The TOSCA `tosca_log_v2_k4` recipe on SMAL_r (ready for FAUST_r with `--dataset FAUST_r`), in order:
`make_selectors_and_iters.py` (split from `splits/`, V⁴ allocation) → `make_dataset_configs.py --saved R3 R4`
(saved caps = exact ring maxima of the training levels; later `--model R3 R4 --model_measured` = p99.9 valid
neighbours of generated patches) → `make_model_configs.py` (TOSCA configs with the paths swapped) →
`generate_patches_perlevel.sh` (one srun per non-zero (shape, level), then `combine_to_all.py --dtype float64`;
`check_all_patches.py` verifies the merged arrays) → `open_gpu_host.sh` + `train_and_eval_chain.sh --dataset D
--model geo_ring4|deep_ring3_f32c [--no_floor_too] [--resume] [--skip_train]` (trainer with `--save_last`, then
`eval_checkpoint_fleet.py` on the held-out shapes) under `watchdog.sh D` (tmux; reopens a host and resumes after a
preemption). Afterwards: `launch_baselines.sh` + `aggregate_metrics.py` of the mesh-report skill on the model's eval
root, and `report_update.py` (`SMAL_LOG`) for the supervisor report. Record: `plans/report_smal_log_v2_fig5_2026-12-23.md`.
Gotcha: the eval tree has an extra `<Dataset>/` layer (`<tag>/SMAL_r/mesh_multilevel_log_v2/<shape>/…`).
