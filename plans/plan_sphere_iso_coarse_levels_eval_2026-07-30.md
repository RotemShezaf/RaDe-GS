# Plan: sphere_iso — 3 extra coarse levels (108/54/27) + 20 unseen eval spheres — 2026-07-30

Status: **IN PROGRESS** (started 2026-07-30). Branch: `feat/sphere-iso`.
Predecessor: [plan_sphere_iso_track_2026-07-25.md](plan_sphere_iso_track_2026-07-25.md)
/ [report_sphere_iso_track_2026-07-25.md](report_sphere_iso_track_2026-07-25.md).
Model under test: `sphere_iso_mm_80_geo_ring4` (`checkpoints/sphere/mesh_multilevel_iso/
sphere_iso_mm_80_geo_ring4/best_model.pth`, trained 2026-07-28; ring3 NOT trained).

## Goal

Extend the isotropic sphere track downward in resolution and outward to unseen
shapes, to measure how the trained ring-4 model extrapolates:

1. **3 new coarse levels** `level_13_v108`, `level_14_v54`, `level_15_v27` for
   every existing sphere (`sphere0..79`) — ALL vertices are sources.
2. **20 new eval-only spheres** `sphere80..99` (seeds 80..99), 15 levels each
   (the 12 production levels + the 3 new coarse ones).
3. Validation of the NEW data only.
4. FM-propagation eval of the new coarse levels on the 5 already-evaluated
   spheres (4, 16, 37, 39, 42).
5. FM-propagation eval of `sphere80..99` on levels 3..15.

## Decisions (user, 2026-07-30)

- **D1 — Location**: same root `TrainData/Sphere/mesh_multilevel_iso/`, shapes
  `sphere80..99`, seeds 80..99 (`shape_name`/`parse_shape_name` unchanged). The
  training selector stays the explicit 80-shape
  `DataSets/configs/sphere/mesh_multilevel_iso/gaussian_sources/spheres_all.txt`,
  so the new shapes cannot leak into `sphere_iso_mm_80` patches.
- **D2 — Ladder**: 15 targets = `ISO_TARGETS + (108, 54, 27)`. Level indices are
  POSITIONAL (`enumerate(targets, start=1)`), so passing the full 15-target list
  with `--skip_existing` keeps levels 1..12 byte-identical and appends 13/14/15.
- **D3 — Sources**: `--num_sources 128` unchanged; `analytic_fps` caps at
  `min(128, |V|)`, so the new levels get 108 / 54 / 27 sources = EVERY vertex
  (the user's requirement), with no code change.
- **D4 — Validation scope**: NEW DATA ONLY — `sphere80..99` all 15 levels;
  `sphere0..79` levels 13/14/15 only (needs a new `--levels` filter in
  `validate_sphere.py`, written to a level-scoped JSON so the existing full
  `validate_sphere.json` reports are not clobbered).
- **D5 — Execution order** (user-specified):
  1. CPU: build + validate levels 13/14/15 for spheres 4, 16, 37, 39, 42.
  2. GPU: launch the task-4 eval (those 5 shapes × new levels) on gipdeep9,
     4 GPU / 40 CPU. This doubles as the smoke test of the inference path on
     tiny meshes.
  3. CONCURRENTLY, a second tmux on the other free nodes: build spheres 80..99
     (15 levels) + levels 13/14/15 for the remaining 75 spheres.
  4. Validate the new data (D4).
  5. GPU: task-5 eval — `sphere80..99`, levels 3..15 — on gipdeep9, 4 GPU /
     40 CPU (the tiny task-4 jobs finish in minutes, so the allocation is free).
- **D6 — Eval job order**: COARSEST → FINEST, level-major (all shapes at
  level_15, then level_14, …, then level_3), so complete per-level results land
  early and the expensive fine levels come last. Needs a `--level_major` flag in
  the iso eval worker (default order unchanged).
- **D7 — Eval sources**: the eval keeps `num_sources: 4` from the dataset config
  (4 of the available GT source rows, min-field) at EVERY level, including the
  tiny ones — comparability with the existing levels 3..12 runs. (All-vertex
  sources are about the GT file, not the eval; using 108 sources on a
  108-vertex mesh would make the GT field identically 0.)
- **D8 — Manifest provenance**: re-running `build_shape --skip_existing` rewrites
  `manifest_sphere.json`, replacing the per-level gate reports of levels 1..12
  with `{"skipped_existing": true}`. `build_shape` will instead CARRY FORWARD the
  previous manifest's level report for a skipped level (adding
  `skipped_existing: true`), so the 2026-07-26 gate metrics survive. Also affects
  the `uv` track only in the (never-used) skip_existing-rerun path.

## Pre-flight results (2026-07-30, login node, seconds)

`build_iso_base` + `check_level_quality_iso` at the 3 new targets, seeds 0..4,
level_idx 13 (5 seeds × 3 targets):

| target | edge-CV (gate < 0.10) | min face angle (gate ≥ 25°) | attempts | pass |
|---|---|---|---|---|
| 108 | 0.068 – 0.078 | 43.3 – 46.1° | 1 (attempt 0) | 5/5 |
| 54  | 0.066 – 0.076 | 42.2 – 49.6° | 1 (attempt 0) | 5/5 |
| 27  | 0.067 – 0.085 | 45.1 – 52.4° | 1 (attempt 0) | 5/5 |

Exact vertex counts, Euler 2, watertight, winding-consistent, 1 component.
⇒ the hard iso gates hold at these counts with zero retries (byte-reproducible),
and the coarse levels cost seconds each.

## Runtime estimates (from the existing geo_ring4 eval logs, 1 GPU)

level_3 51 min, level_4 25 min, level_5 12.5 min, halving down; levels 3..12
≈ **1.7 GPU-h per shape** ⇒ 20 shapes ≈ 34 GPU-h ≈ **8–9 h wall on 4 GPUs**.
Levels 13/14/15 are seconds each (≈9 s at 212 verts today).
Geometry: ~19 min/shape for 12 levels (2026-07-26 production) ⇒ 20 new shapes
≈ 6.5 CPU-h, plus 80 × 3 coarse levels ≈ minutes (dominated by loading the
435 200-vertex finest mesh for the `source_level0_indices` KD-tree).

## Phases

### Phase 0 — code (small, strictly additive)
- `GenerateData/sphere_mesh/sphere_mesh_lib.py`: `ISO_EXT_TARGETS = (108, 54, 27)`
  + `ISO_TARGETS_EXT = ISO_TARGETS + ISO_EXT_TARGETS`; manifest carry-forward (D8).
- `GenerateData/sphere_mesh/create_sphere_levels.py`: `--ext_coarse` (append the
  3 coarse targets to the resolved default ladder; absent ⇒ unchanged).
- `scripts/sphere_mesh/iso/generate_iso_tmux.sh`: `--shapes`/`--shapes_file`,
  `--shape_start`, `--ext_coarse`, `--exclude_nodes` pass-through (defaults keep
  the 2026-07-26 behaviour).
- `scripts/sphere_mesh/validate_sphere.py`: `--levels` filter + level-scoped
  output name (D4).
- `scripts/sphere_mesh/iso/eval/run_eval_propagation_mesh_all.sh` +
  `..._tmux.sh`: `--level_major` (D6).

### Phase 1 — 5-shape coarse levels + validation (CPU)
`sphere4/16/37/39/42` × levels 13/14/15, one srun per shape, then
`validate_sphere.py --levels 13,14,15`.

### Phase 2 — task-4 eval (gipdeep9, 4 GPU / 40 CPU)
5 shapes × levels 15,14,13 (`--level_major`). Doubles as the inference smoke
test on tiny meshes (ring-4 BFS on 108/54/27 verts reaches a large fraction of
the mesh — the geo-cap keeps the 57 closest, which is expected model-cap
behaviour, not a bug; a crash here would gate everything downstream).

### Phase 0/1/2 RESULTS (2026-07-30)

- **Phase 0 code** (all strictly additive, defaults unchanged):
  `ISO_EXT_TARGETS`/`ISO_TARGETS_EXT` + manifest carry-forward (D8) in
  `sphere_mesh_lib.py`; `--ext_coarse` in `create_sphere_levels.py`; `--levels`
  (level-scoped report name) in `validate_sphere.py`; `--report_name/--out/
  --shapes_range` in `aggregate_sphere_report.py`; `--level_major` in the iso
  eval worker + tmux launcher; shape-selection/`--root`/`--levels` options in
  `generate_iso_tmux.sh` + `validate_spheres_tmux.sh`.
  Sphere pytest suite: **30 passed**. Scratch smoke run confirmed the extend
  path (levels 1..2 skipped WITH their gate metrics preserved, 3 new levels
  built, every vertex a source, level-scoped validator PASS).
  All 80 pre-existing manifests backed up to `manifest_sphere.pre_ext.json`.
- **Phase 1**: sphere4/16/37/39/42 × level_13_v108 / level_14_v54 / level_15_v27,
  5 parallel CPU sruns, **15/15 built on attempt 0** (min angle 43.1-49.4 deg),
  **15/15 validator PASS** (`validate_sphere_levels_13_14_15.json`).
- **Phase 2 (task 4)**: 15/15 jobs, 0 failures, **78 s** on gipdeep9 4 GPU /
  40 CPU, level-major 15->14->13. MAE (ring-4 model, full propagation,
  seed_mode none, 4 sources):

  | sphere | L13 (108 v) | L14 (54 v) | L15 (27 v) |
  |---|---|---|---|
  | 4  | 0.00272 | 0.02049 | 0.02710 |
  | 16 | 0.00362 | 0.03570 | 0.03245 |
  | 37 | 0.00275 | 0.03088 | 0.04447 |
  | 39 | 0.00285 | 0.01441 | 0.04611 |
  | 42 | 0.00237 | 0.02476 | 0.03205 |

  Reference on the same spheres (trained levels): L12 ~9.2e-4, L8 ~8.2e-5,
  L3 ~1.1e-5. So MAE rises ~3x from L12->L13 and another ~10x by L14/L15 —
  steep degradation once a ring-4 neighborhood spans much of the whole mesh,
  but no crash, no unreachable vertices, and the inference cap path handles
  ring sizes above the saved cap without error.

### Phase 3 — 20 new spheres + remaining 75 shapes' coarse levels (CPU, concurrent)
Second tmux on gipdeep6/12/13 (gipdeep9 left to the eval), 16-way, 8 CPUs/job.

### Phase 4 — validation of the new data (D4)
`sphere80..99` (all 15 levels) + `sphere0..79` levels 13/14/15 + aggregate.

### Phase 3/4 RESULTS (2026-07-30)

- **Geometry**: `sphere0..79` levels 13/14/15 = 240 levels, `sphere80..99` =
  300 levels (15 each), **ALL attempt-0** (0 retries, byte-reproducible), 0
  errors. Footprint: new spheres 9.7 GiB, new coarse levels 7.2 MiB.
- **Validation**: 240/240 (`_validation_summary_levels_13_14_15.json`) and
  20/20 shapes × 300 levels (`_validation_summary_new20.json`) **PASS**.
  Worst edge-CV 0.0948 / 0.0869 (gate 0.10); worst min-angle 38.55 / 33.87 deg
  (gate 25); triangle viol <= 2.4e-07 (f32 rounding); Euclid-LB 0 violations.
- **Ops issues hit** (see the report): `srun_parallel.sh` pins jobs to nodes at
  dispatch (a full gipdeep6 blocked ~11 jobs -> re-dispatched to gipdeep9/13);
  killing a dispatcher tmux session kills its in-flight sruns (5 shapes lost
  mid-build, no corrupt data, rebuilt); stale `_ALL_DONE` markers fire early.

### Phase 5 — task-5 eval (gipdeep9, 4 GPU / 40 CPU)
`sphere80..99` × levels 15→3, `--level_major`, `--skip_existing`.
LAUNCHED 2026-07-30 ~13:50 (session `ev_iso_new20`, 260 jobs, 24 h limit).

### Phase 6 — report + docs
Final report `plans/report_sphere_iso_coarse_levels_eval_2026-07-30.md`
(per-level MAE tables: extrapolation to coarser-than-trained levels, and
unseen-shape generalization), then ASK about CLAUDE.md / README updates.

### Phase 5 RESULTS (2026-07-30, completed)

260/260 jobs, **0 failures**, 31 417 s (8 h 44 m) on gipdeep9 4 GPU / 40 CPU.
Mean MAE over the 20 unseen spheres per level is in the report.

---

## Phase 7 — one MORE coarse level: `level_16_v14` (2026-07-31)

User request: add a 14-vertex level, build it for the 20 eval spheres first,
validate, eval, then extend it to the remaining 80.

### Decisions
- **D9 — Ladder**: 16 targets = `ISO_TARGETS_EXT + (14,)`. Same positional-index
  rule as D2: 14 is appended at the END of the descending list, so with
  `--skip_existing` levels 1..15 stay byte-identical and only `level_16_v14`
  is built. New CLI flag `--ext_coarse14` (a superset of `--ext_coarse`);
  `--ext_coarse` is UNCHANGED, so nothing that used it moves.
- **D10 — Sources**: unchanged `--num_sources 128` ⇒ `analytic_fps` caps at
  `min(128, 14)` = **all 14 vertices are sources**. Eval still uses the dataset
  config's 4 sources (D7).
- **D11 — Execution order** (user-specified): (1) build `sphere80..99`,
  (2) validate them, (3) eval them on gipdeep9 3 GPU / 40 CPU **and**
  gipdeep13 1 GPU / 20 CPU (disjoint shape subsets, two tmux sessions;
  gipdeep13 chosen for the second allocation — the request named gipdeep9
  twice), (4) build + validate `sphere0..79`.

### Pre-flight (login node, seconds) — the important finding
`build_level_iso(target=14, level_idx=16, iso_force_rand)` over seeds 0–4 and
80–89: **every seed passes on attempt 0 with IDENTICAL metrics** — V=14, F=24,
edge-CV **0.0679**, min angle **50.44°**, Euler 2, watertight, 1 component.
The sorted pairwise great-circle-distance signature is bit-identical across
seeds and the valence histogram is always 12×5 + 2×6 (hexagonal antiprism +
2 poles). At 14 points force relaxation reaches the **global** optimum
regardless of the random init, so **level_16 is the same mesh for every sphere
up to a rotation**. It therefore probes the coarse-mesh limit, NOT shape
diversity. Flagged to the user before building; proceeded as requested.

### Phase 7 RESULTS (2026-07-31)

- **Code** (strictly additive, defaults byte-identical): `ISO_EXT14_TARGETS` /
  `ISO_TARGETS_EXT14` in `sphere_mesh_lib.py`; `--ext_coarse14` in
  `create_sphere_levels.py` + `generate_iso_tmux.sh`. Sphere pytest suite
  **30 passed**. Scratch smoke run (`--targets 2000,1000` then
  `2000,1000,14 --skip_existing`) confirmed: levels skipped WITH their gate
  metrics carried forward, `level_3_v14` built, all 14 vertices are sources,
  level-scoped validator PASS. All 100 manifests backed up to
  `manifest_sphere.pre_l16.json`.
- **Task 1** — `sphere80..99` × `level_16_v14`: **20/20 built, all attempt-0**,
  ≤0.12 s each.
- **Task 2** — validator `--levels 16`: **20/20 PASS**
  (`_validation_summary_levels_16_new20.json`).
- **Task 3** — eval: 15 spheres on gipdeep9 (3 GPU/40 CPU, 97 s) + 5 spheres on
  gipdeep13 (1 GPU/20 CPU, 88 s) = **20/20 jobs, 0 failures**. 0 unvisited
  vertices, 0 non-finite predictions.
- **Task 4** — `sphere0..79` × `level_16_v14`: **80/80 built, all attempt-0**;
  validator **80/80 PASS** (`_validation_summary_levels_16_first80.json`).
  Dataset is now 100 shapes × level_16 (2.0 MiB total).

## Risks / notes
- **Ring-4 on tiny meshes**: at 27 verts a ring-4 BFS is the whole mesh; the
  model has never seen a patch where the neighborhood IS the surface. Phase 2
  will show whether this is a graceful degradation or a hard failure.
- **Manifest rewrite** touches all 80 existing shapes — mitigated by D8; the
  pre-existing `manifest_sphere.json` is backed up once to
  `manifest_sphere.pre_ext.json` before the first extend run.
- The existing `validate_sphere.json` files (12-level, 2026-07-26) are left
  untouched; the level-scoped runs write their own files.
- `spheres_all.txt` (patch/training selector) is NOT touched — no leakage.
