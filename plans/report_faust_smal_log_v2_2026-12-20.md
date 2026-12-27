# Report: SMAL_r and FAUST_r datasets "exactly like `tosca_log_v2`" (2026-12-23 / 2026-12-25)

Plan: [plan_faust_smal_log_v2_2026-12-20.md](plan_faust_smal_log_v2_2026-12-20.md). Sections 1–5 cover
**SMAL_r** (user request of 2026-12-22); the FAUST_r section (user request of 2026-12-24) follows the same layout.

## Result

| item | value |
|---|---|
| shapes | 49 / 49 ok (`TrainData/SMAL_r/_status/summary.md`) |
| v2 root | `TrainData/SMAL_r/mesh_multilevel_subset_cascade_ladder_rf_v2/` → symlink to `/mnt/gipnetapp_public/rotem.shezaf/TrainData/SMAL_r/mesh_multilevel_subset_cascade_ladder_rf_v2/`, 71 GB; per shape level 0 (1.95–2.00 M vertices, 64 exact VTP sources, float32), 3 extra levels (1,740,800 / 870,400 / 435,200), halving levels 1–7 (217,600 … 3,400) |
| log root | `TrainData/SMAL_r/mesh_multilevel_log_v2/` (home, 9.1 GB); per shape a `level_0_v*` symlink into the v2 root + 16 levels 217,600 → 850 (the TOSCA targets; 2 shapes have one retried level off the target: smaldog1 level 2 = 142,834, smalwolf3 level 5 = 53,566 — TOSCA has the same on centaur5 and michael12) |
| file format | identical to TOSCA: `mesh.ply`, `gt_geodesic.npz` (`dvert` float32 (64, V), `source_vertex_indices`, `source_positions`, `source_level0_indices`, `all_source_level0_indices`), `source_map.npz`, `bary_map.npz` |
| splits | `TrainData/SMAL_r/splits/{train,heldout}.txt` (29 / 20: cougar, hippo, horse held out) |
| defects recorded | 5 shapes with ONE shortcut edge on an unused extra level (smalcougar1, smalhippo3, smalhippo5 on `level_ex2_v870400`; smalhorse1, smalhorse10 on `level_ex3_v435200`); level 0 / level 1 clean, log ladders unaffected (plan decision 9) |

## Validation (all records under `TrainData/SMAL_r/_validation/`)

1. In-pipeline gates (phase C): per shape `validate_l0_v2.py` on every v2 level + deep check of level 0
   (`_validate_geo_mesh_l0.py`: 1 M random triangle triples, Euclidean lower bound on 200 k pairs,
   source self-distance, source–source symmetry, Inf fraction) → `v2/<shape>.json`, deep PASS 49/49;
   `validate_l0_v2.py` on the log root → `<shape>/validate_v2.json`, ALL PASS 49/49.
2. Fresh re-run of `validate_l0_v2.py` on every (root, shape) after the build
   (`scripts/real_shapes/revalidate_all.sh`, `recheck_2026-12-23/`): log root 49/49 ALL PASS; v2 root
   44 ALL PASS + the 5 recorded extra-level shortcut cases.
3. Independent file sweep (`scripts/real_shapes/integrity_sweep.py` → `integrity_sweep.json`):
   no 0-byte / unreadable file; every `dvert` float32 (64, V), finite, ≥ 0; self distance 0;
   source–source asymmetry 0; source positions equal the mesh vertices; level-0 links resolve;
   level 1 identical in the two roots; 16 log levels per shape → **CLEAN 49/49, 0 problems** (final run 2026-12-23 20:01, after smalwolf1).

The mesh-track counterparts of the `validate-geodesic` skill's checks (symmetry, triangle inequality,
Inf fraction, 1 M-triple sampling) are items 1 and 3; the skill's own scripts read the Gaussian-track
`geodesic_distance/gt_geodesic.npz` layout and do not apply here. The `launch-mesh-geodesic` skill's
pattern (one srun per shape, round-robin nodes, detached tmux, resumable, validate after) is what
`run_pipeline.sh` / `run_shape.sh` implement for this track; its launcher targets the older
`TrainData/TOSCA/mesh_multilevel` layout and was not used.

## What happened (timeline)

| when | event |
|---|---|
| 2026-12-20 04:39 | home quota full: phase A died (21 shapes at `stage`, 27 at `vtp`, pilot at the log ladder); 130 of 158 VTP parts and one `_geo_pending.json` left TRUNCATED (not missing) |
| 2026-12-22 | state audit; truncated parts deleted (`check_parts.py --delete`); v2 root moved to the netapp share (rsync, checksum-verified) behind a symlink — user decision; `DATASETS=SMAL_r run_all.sh` relaunched in tmux |
| 2026-12-22 21:19 → 23 00:53 | phase A 29 min (21 ladders, 2 CPUs each); phase B 95 min (48 shapes × 64 sources, 16 CPUs per shape, 25 shapes at once on 8 nodes); phase C 91 min → 47/49 |
| 2026-12-23 | `smalfox3`: level validator OOM-killed on gipdeep6 (rc −9, ~13 GB each × 14 jobs on a 128 GB node) → rerun with `--mem=64G`, PASS. `smalwolf1`: 0-byte `_geo_pending.json` → stage rerun end to end (51 min), PASS. 49/49 at 19:42 |

Per-shape wall time (16 CPUs in phase B, 2 CPUs otherwise): 10–91 min, pilot-like 46 min typical.

## Lessons / tooling added (`scripts/real_shapes/`)

- `check_parts.py` — verify (and delete) truncated `_d0_parts/part_*.npy` before any resume; a quota
  failure truncates files instead of removing them, and `--skip_existing` would keep them.
- `aggregate_status.py` — one table from `_status`, manifests, validation records and the log ladders.
- `revalidate_all.sh` — fresh `validate_l0_v2.py` fan-out over both roots; big-memory nodes only.
- `integrity_sweep.py` — file-level independent check of both roots.
- Memory limits: the v2-root validator needs ~13 GB; never pack more than ~8 on gipdeep6 (128 GB).
  SLURM does not enforce memory here (`DefMemPerNode = UNLIMITED`), so `--mem` is a declaration only.
- The netapp share has no symlinks; roots whose build creates symlinks (the log ladder) stay in home.

## FAUST_r (2026-12-24 → 25)

| item | value |
|---|---|
| shapes | 100 / 100 ok (`TrainData/FAUST_r/_status/summary.md`); splits 80 train (`faust0..79`) / 20 held-out (`faust80..99`) |
| v2 root | `TrainData/FAUST_r/mesh_multilevel_subset_cascade_ladder_rf_v2/` → symlink to `/mnt/gipnetapp_public/rotem.shezaf/TrainData/FAUST_r/mesh_multilevel_subset_cascade_ladder_rf_v2/`, 147 GB; per shape level 0 (1.99–2.06 M vertices, 64 exact VTP sources), 3 extra levels, halving levels 1–7 |
| log root | `TrainData/FAUST_r/mesh_multilevel_log_v2/` (home, 19 GB); 16 levels 217,600 → 850 per shape; faust22 level 13 = 2,500 (target 2,577; a retried level, as centaur5 / smaldog1) |
| defects | none: 0 shortcut edges on any level of any shape (SMAL_r had 5 shapes with one on an unused extra level) |
| validation | in-pipeline gate PASS + deep level-0 check PASS ×100; fresh `revalidate_all.sh` 200 / 200 ALL PASS (`_validation/recheck_2026-12-25/`); `integrity_sweep.py` CLEAN 100 / 100 (`_validation/integrity_sweep.json`) |
| time | phase A 01:23–02:25 (92 slots), phase B 02:25–04:54 (17 × 16 CPUs), phase C 04:54–05:32 (+ rerun of 7 shapes to 05:54); 36–46 min of compute per shape |

What was actually there before: only the pilot `faust0` (all steps) — the 20 Dec run had failed 99 shapes at the
level-0 step (quota), and the note "level 0 for 100 shapes" in the plan and CLAUDE.md was wrong. faust0 was rsynced
to the share (md5 of all 47 files identical, `_logs/rsync_checksum_2026-12-24.txt`), the partial level-0 folders of
faust58 / 79 / 99 deleted, and the pipeline run with `EXCLUDE="gipdeep12 gipdeep13 gipdeep14"` so that the two
SMAL_r trainings on gipdeep12 / 13 kept their memory.

Incident: in phase C `run_all.sh` put 14 validators (~13 GB each) on gipdeep6 (125 GB); 7 worker slots were stopped
by hand before the OOM killer acted and the 7 shapes rerun on gipdeep11 / 9 afterwards. `run_all.sh` now caps
gipdeep6 per phase by memory (16 / 2 / 7 jobs).

## Not done

- Training patches / dataset configs / training for FAUST_r and SMAL_r are outside this plan (the SMAL_r
  Figure-5 replication has its own plan, `plan_smal_log_v2_fig5_2026-12-23.md`).
