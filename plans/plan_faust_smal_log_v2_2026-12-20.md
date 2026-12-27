# Plan: FAUST_r and SMAL_r datasets "exactly like `tosca_log_v2`" (2026-12-20)

## Metadata

| field | value |
|---|---|
| created | 2026-12-20 |
| status | **DONE — SMAL_r 49/49 (2026-12-23), FAUST_r 100/100 (2026-12-25)**; see the Log and the report |
| request | user, 2026-12-20: build from FAUST_r and SMAL_r a dataset exactly like `tosca_log_v2` (experiment E5 of `report_presentation/experiments_report_2026-11-24/experiment_plan.tex`, Appendix F) |
| env | conda `geo_splat`; every heavy step through `srun` (CPU only) |
| TOSCA records followed | `plan_cascade_ladder_rf_v2_2026-07-08.md` (v2 geometry + exact distances), `report_clrf_v2_84_mmp_dataset_2026-07-15.md` (validation gate), `plan_must_run_2026-11-25.md` Phase B (log ladder) |
| out of scope | training patches, dataset / model configs, training, evaluation, zips |

## What is built

Per dataset `D` in {`FAUST_r`, `SMAL_r`}, two roots with the TOSCA layout:

| root | content | TOSCA counterpart |
|---|---|---|
| `TrainData/D/mesh_multilevel_subset_cascade_ladder_rf_v2/` | level 0 (fine reference mesh, about 2M vertices) with the exact distances of 64 sources; halving ladder (extras finer than 217,600, then 217,600 … 3,400) | `tosca_v2` |
| `TrainData/D/mesh_multilevel_log_v2/` | 16 log-spaced levels 217,600 → 850 (ratio 1.447); level 0 is a link into the root above | `tosca_log_v2` |

Inputs: `TrainData/D/processed/<shape>/mesh_low_res_v<V>.ply`, `shapes.txt`, `name_map.tsv`,
`splits/{train,heldout}.txt` (written by `scripts/real_shapes/prepare_inputs.py`).

## Source data

| dataset | shapes | vertices | source |
|---|---|---|---|
| FAUST_r | 100 (10 subjects × 10 poses) | 4,996–5,004 | bundle of the URSSM repository; its Google Drive link (the one in the experiment plan) is dead since Nov 2026 (issue #12 there). Taken from the unofficial copy `huggingface.co/liu-qilong/shape-corr-urssm`; the 100 FAUST_r meshes were compared with the original LIX release (`nuage.lix.polytechnique.fr/index.php/s/LJFXrsTG22wYCXx`): same faces, coordinates equal to 6e-7 |
| SMAL_r | 49 (8 species) | 5,202–5,225 | same copy; no second public source found to compare with |

All 149 meshes: closed, manifold, one component, genus 0, unit area. Raw files:
`TrainData/_downloads/`. Terms: research use (FAUST and SMAL licences) — to check before any
derived mesh is published.

## Decisions

| # | decision | why |
|---|---|---|
| 1 | Same pipeline as the TOSCA low-resolution path: butterfly subdivision (ω = 0.4) → CGAL isotropic remesh → level 0; halving ladder without source lock; 64 sources by farthest-point sampling on the coarsest level (3,400); exact polyhedral distances (VTP) on level 0; index transfer to every level | "exactly like TOSCA" |
| 2 | Level 0 ≈ 2M vertices: 4 butterfly steps give 1.28M (5 would give 5.1M), the remesh densifies to 2M | TOSCA reference meshes have about 2M vertices |
| 3 | Log ladder = the TOSCA targets: 217600, 150352, 103887, 71781, 49598, 34270, 23679, 16361, 11305, 7811, 5397, 3729, 2577, 1780, 1230, 850; sources locked; retries as on TOSCA | same |
| 4 | Distances float32 on disk, 64 sources | same as TOSCA (decision B7 there) |
| 5 | Shape names `faust0..faust99`, `smal<species><n>` (e.g. `smalcougar3`) | TOSCA naming (letters + number); the `smal` prefix avoids a clash with TOSCA's dog / horse / wolf |
| 6 | Splits = the usual ones: FAUST_r 80 / 20 (shapes 80–99 held out), SMAL_r 29 / 20 (cougar, hippo, horse held out) | Appendix F of the experiment plan |
| 7 | Coordinates unchanged (unit surface area) | no rescaling on TOSCA either |
| 8 | The original 5k-vertex mesh is NOT one of the levels (every level is a vertex subset of level 0) | consequence of 1 |
| 10 | (2026-12-22) The SMAL_r v2 root lives on the netapp share `/mnt/gipnetapp_public/rotem.shezaf/TrainData/SMAL_r/mesh_multilevel_subset_cascade_ladder_rf_v2`, reached through a symlink at the usual path `TrainData/SMAL_r/mesh_multilevel_subset_cascade_ladder_rf_v2`; the log ladder stays in home | the home quota killed the 20 Dec build; the share has 5.5 TB free, is mounted on every gipdeep node (450-600 MB/s) but has no symlinks, and the log ladder links level 0 with a symlink, so only the big root (1.5 GB/shape) moves. User choice 2026-12-22 (alternatives: free home space; drop the extra levels) |
| 11 | (2026-12-22) Before a resume, `scripts/real_shapes/check_parts.py --dataset D [--delete]` verifies every `_d0_parts/part_*.npy` (shape, dtype, finite, >= 0) | parts written while the quota was full were truncated (`No data left in file`); `vtp --skip_existing` would have kept them and `finalize` would have assembled a wrong level 0 |

## Steps

| # | step | script | check |
|---|---|---|---|
| 0 | disk space | `df` | 32 TB free; about 300 GB needed |
| 1 | download + convert | `scripts/real_shapes/prepare_inputs.py` | 149 meshes closed / manifold |
| 2 | pilot: one shape per dataset, end to end | steps 3–8 on `faust0`, `smalcougar1` | time, memory, gates |
| 3 | level 0 | `scripts/real_shapes/build_l0_only.py` | `_l0_build.json` |
| 4 | ladder + sources | `scripts/tosca/subdivide_mesh/build_l0_v2_parallel.py stage --transfer index` | `_geo_pending.json` |
| 5 | exact distances, one job per chunk of sources | `… build_l0_v2_parallel.py vtp --start --end` | 64 rows per shape |
| 6 | assemble + transfer | `… build_l0_v2_parallel.py finalize` | `manifest_decl0_v2.json` ok |
| 7 | validation gate (all levels + deep check of level 0) | `scripts/tosca/subdivide_mesh/_validate_v2_one.py` | PASS per shape |
| 8 | log ladder + validation | `build_log_ladder_v2.py --in_root --out_root`, `validate_l0_v2.py --root` | manifest ok, ALL PASS |
| 9 | report + docs | `plans/report_faust_smal_log_v2_2026-12-20.md` | |

Launcher for steps 3–8: `scripts/real_shapes/run_pipeline.sh` (resumable; one `srun` per job).

## Log

- 2026-12-20 02:40 — disk: 32 TB free on `/home`. Data downloaded, compared, converted
  (FAUST_r 100, SMAL_r 49). Pilot level-0 build started (`faust0` on gipdeep12, `smalcougar1`
  on gipdeep11).
- 2026-12-20 03:55 — pilot done. `faust0`: every gate PASS end to end (v2 root: 10 levels, 0 shortcut
  edges, no Inf, deep check of level 0 PASS; log ladder: 16 levels at attempt 0, ALL PASS), 46 min
  with 16 CPUs, peak memory 49 GB, 1.5 GB (v2) + 0.13 GB (log) on disk. Level 0 = 2,012,136
  vertices (13–17 min, single thread, 6 GB). `smalcougar1`: one shortcut edge on the unused
  extra level `level_ex2_v870400` → manifest `ok: false`. Same case as TOSCA `michael7`.
- Decision 9: a defect on a level the log ladder does not use (an extra level, or a halving
  level 2..7) is recorded and the shape continues; a defect on level 0 or level 1 stops the
  shape (`scripts/real_shapes/gate.py`). The record is in `TrainData/<D>/_status/<shape>.json`.
- Launch in three phases (`scripts/real_shapes/run_all.sh`, tmux `real_shapes`, log
  `TrainData/_real_shapes_run.log`): A = steps 3–4 of the table (level 0, ladder + sources;
  2 CPUs per shape), B = exact distances + assemble (16 CPUs per shape), C = validation + log
  ladder (2 CPUs per shape). gipdeep1 mounts the repository now and is used.
- Note: on a perfectly symmetric test mesh (icosphere) VTP leaves the sentinel value 1e100 at
  many vertices from a pole source. Not seen on the real shapes (`frac_inf` = 0 on every level
  of both pilots); the gate stops a shape with any Inf.

- 2026-12-20 04:39 — **home quota full** (`Errno 122`): phase A of SMAL_r died in the middle (21 shapes
  failed at `stage`, 27 at `vtp` after a second attempt at 05:09, the pilot `smalcougar1` at the log
  ladder, level 7); phase A of FAUST_r ran to 05:01 (level 0 only). The tmux session is gone.
- 2026-12-22 — resume of SMAL_r only (user request). State found: all 49 level-0 meshes intact
  (`_l0_build.json` ok, mesh.ply 97-100 MB); 27 shapes with `_geo_pending.json` (ladder + sources
  done), 21 without; 158 VTP parts of which **130 truncated** (deleted by `check_parts.py --delete`,
  28 intact kept: smaldog9 12, smalfox2 15, smalfox1 1); the partial `mesh_multilevel_log_v2/smalcougar1`
  (levels 1-6, interrupted while saving) removed, to be rebuilt. Home headroom unknown (a 4 GB probe
  passes; a 100 GB probe was refused), need about 77 GB → decision 10: v2 root moved to the netapp
  share (15 GB rsync, file lists + md5 samples identical), symlink left in `TrainData/SMAL_r/`.
  Launch: `DATASETS=SMAL_r bash scripts/real_shapes/run_all.sh` in tmux `real_shapes`
  (phase A stage 2 CPUs; phase B 16 CPUs, ≤4 shapes/node; phase C 2 CPUs), log
  `TrainData/_real_shapes_run.log`.
- 2026-12-22 21:19 → 23 00:53 — resumed run (`DATASETS=SMAL_r run_all.sh`): phase A 21 ladder jobs
  (29 min), phase B 48 shapes × 64 sources at 16 CPUs (25 shapes at once over 8 nodes, 95 min),
  phase C validation + log ladder (91 min). 47/49 ok. Two failures: `smalfox3` — `validate_l0_v2`
  on the v2 root was killed (rc −9) at the CGAL tree build on gipdeep6 (128 GB node, 14 validators
  at ~13 GB each); rerun alone with `--mem=64G` → ALL PASS (12 min). `smalwolf1` — its
  `_geo_pending.json` was a 0-byte file (truncated on 20 Dec; `vtp` failed in 14 s with
  `JSONDecodeError`); removed → stage rerun → 64 sources → finalize → validation → log ladder, all
  PASS (51 min, 16 CPUs, gipdeep12). **49/49 ok** on 2026-12-23 19:42.
- 2026-12-23 — fresh validation pass (`scripts/real_shapes/revalidate_all.sh SMAL_r 28`: one
  `validate_l0_v2.py` srun per (root, shape), round-robin over gipdeep1/7/9/10/11/12/13 with
  `--mem=30G`; never on gipdeep6): log root **48/48 ALL PASS** (+ smalwolf1 run after its build),
  v2 root 43 PASS + 5 with ONE shortcut edge (sc>20 = 1) on an unused extra level
  (smalcougar1 / smalhippo3 / smalhippo5 on `level_ex2_v870400`, smalhorse1 / smalhorse10 on
  `level_ex3_v435200`; level 0 and level 1 clean) — the decision-9 case, recorded in
  `_status/<shape>.json`. Independent file sweep (`scripts/real_shapes/integrity_sweep.py`:
  0-byte files, dvert float32 (64,V) finite ≥ 0, self distance 0, source symmetry, source positions,
  level-0 link, TOSCA targets, level 1 identical in both roots): 48/48 clean before smalwolf1.
  Two log ladders have one retried level with a count off the target (smaldog1 level 2 = 142,834;
  smalwolf3 level 5 = 53,566) — TOSCA has the same (centaur5, michael12). Sizes: v2 root 71 GB
  (netapp), log root 9.1 GB (home). Records: `_status/summary.{json,md}`,
  `_validation/recheck_2026-12-23/`, `_validation/integrity_sweep.json`.
- 2026-12-24 01:40 — FAUST_r build resumed (user request 2026-12-24, during the SMAL_r trainings). Actual
  state found: the 20 Dec phase A had completed only the pilot `faust0` (all 7 steps, 46 min); 99 shapes
  carry `failed_step: l0` (quota), with partial level-0 folders for faust58 / faust79 (mesh.ply only, no
  build record) and faust99 (0-byte mesh.ply) — the earlier note "level 0 built for 100 shapes" was wrong.
  Decision 10 applied to FAUST_r: `faust0` rsynced to the netapp root (47 files, md5 identical, record
  `_logs/rsync_checksum_2026-12-24.txt`), the home folder replaced by the symlink, the three partial
  folders deleted (rebuilt by the pipeline). Launch: `run_all.sh` with `DATASETS=FAUST_r`,
  `EXCLUDE="gipdeep12 gipdeep13 gipdeep14"` (the two training hosts keep their memory; gipdeep14 is not
  in partition `all`), log `TrainData/FAUST_r/_logs/run_all_2026-12-24.log`, tmux `real_shapes_faust`.
- 2026-12-24 05:10 — FAUST_r phases A and B done without a failure: phase A 01:23–02:25 (92 slots, 2 CPUs; 100
  level-0 builds, 99 ladders + sources), phase B 02:25–04:54 (17 slots × 16 CPUs; 64-source VTP + finalize:
  100 manifests, 0 `_geo_pending`, 0 "manifest not ok"). Memory during phase B: 94–184 GB of VTP processes per
  node, 319–834 GB available (sinfo's low "free" is page cache). gipdeep6's clock is 2 h behind (log stamps).
  Phase C started 04:54 with 94 slots (14 on gipdeep6 — the 13 GB validators may be OOM-killed there, as
  smalfox3 was; failed shapes are rerun on big-memory nodes afterwards).
- 2026-12-24 05:15 — phase C on gipdeep6: 14 validators × up to 13 GB on a 125 GB node (63 GB used 10 min in)
  → 7 of the 14 gipdeep6 worker slots stopped by hand (worker subshell killed, job cancelled; the
  parent-chain guard skipped the duplicate child-srun entries): faust11 12 14 15 16 18 19 are left for a
  rerun on big-memory nodes after RUN_ALL_DONE (`_logs/rerun_shapes_2026-12-24.txt`), 7 validators keep
  running there. run_all.sh should cap gipdeep6 by memory in phase C (13 GB × k ≤ ~90 GB → k ≤ 7).
- 2026-12-24 05:40 — RUN_ALL_DONE 05:32: **93 / 100 ok**, all 93 with v2 gate PASS, deep check PASS, no defect
  level (no shortcut-edge records at all, unlike SMAL_r's 5). The 7 shapes stopped on gipdeep6 (faust11 12 14
  15 16 18 19; manifests present, so only steps 5–7 remain) rerun with
  `run_pipeline.sh --dataset FAUST_r --node_slots 'gipdeep11:4 gipdeep9:3' --cpus 2 --upto all` (tmux
  `real_shapes_faust_rerun`, log `_logs/run_rerun_2026-12-24.log`).
- 2026-12-25 01:50 — FAUST_r **100 / 100 ok** (rerun of the 7 finished 05:54 on 24 Dec). `aggregate_status`: v2 gate
  PASS + deep PASS on all 100, 0 defect levels, log ladders complete; faust22 level 13 = 2,500 vertices (target
  2,577: a retried level, as TOSCA centaur5 / smaldog1). Sizes: v2 root 147 GB (netapp), log root 19 GB (home).
  Fresh `revalidate_all.sh FAUST_r 24` (NODES without the training hosts) and `integrity_sweep.py` launched
  (tmux `faust_revalidate`, `faust_integrity`; logs `_logs/{revalidate,integrity_sweep}_2026-12-25.log`).
