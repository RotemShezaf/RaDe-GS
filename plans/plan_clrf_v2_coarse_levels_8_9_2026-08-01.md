# Plan: `cascade_ladder_rf_v2` — 2 extra coarse levels (1700 / 850) + eval completion — 2026-08-01

Status: **IN PROGRESS** (started 2026-08-01). Branch: `feat/sphere-iso`.
Dataset: `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2` (87 shapes).
Model under test: `tosca_mm_clrf_v2_84_mmp_r1min_geo_ring4`
(`checkpoints/subdivide_mesh/tosca_mm_clrf_v2_84_mmp_r1min_geo_ring4/best_model.pth`,
trained 2026-07-19). Predecessor plans:
[plan_clrf_v2_84_mmp_r1min_2026-07-16.md](plan_clrf_v2_84_mmp_r1min_2026-07-16.md),
[plan_cascade_ladder_rf_v2_2026-07-08.md](plan_cascade_ladder_rf_v2_2026-07-08.md).
Sphere-track precedent for the same shape of work:
[plan_sphere_iso_coarse_levels_eval_2026-07-30.md](plan_sphere_iso_coarse_levels_eval_2026-07-30.md).

## Goal

1. Extend the halving ladder **two steps coarser**: `level_8_v1700` and
   `level_9_v850`, for **all 87 dataset shapes**, built in parallel.
2. Validate the NEW levels only.
3. FM-propagation eval on the **70 already-evaluated shapes**: the two new levels
   first, then complete every missing `(shape, level)` down to `level_1`,
   **coarsest → finest**, on 1 GPU / 24 CPU at **gipdeep13** and 1 GPU / 50 CPU at
   **gipdeep9**.

## Current state (measured 2026-08-01)

- Levels per shape: `level_1_v217600 … level_7_v3400` (core, halving) + 3
  `level_ex*` (870400 / 435200 / 1740800, excluded from training).
- Verified on `cat0`: levels are **exact nested L0 vertex subsets**
  (`V0[to0] == V` bit-exact), `transfer: index` ⇒
  `dvert == D0[:, to0]` **bit-exact**, `bary_map` is the index form
  (`face_vertices[:,k] == to0 ∀k`, `bary_weights == [1,0,0]`), and
  `to0[source_local] == source_level0_indices`.
- 64 FPS sources were selected on the **coarsest** level (3400) and are present in
  every finer level by the subset property.
- Eval tree `.../subdivide_mesh/tosca_mm_clrf_v2_84_mmp_r1min_geo_ring4/`:
  **70 shapes**, 456 results. Missing: L1 ×18, L2 ×3, L3 ×2, L4 ×2, L5 ×3,
  L6 ×3, L7 ×3 = **34 (shape,level) pairs**.
- Measured cost: `cat0/level_1` propagation **3899 s** (~65 min/shape/GPU);
  each coarser level roughly halves.

## Decisions (user, 2026-08-01)

| # | Decision |
|---|---|
| **D1 — Build scope** | **All 87 shapes** (cheap; avoids a second pass). |
| **D2 — Eval scope** | The **70 already-evaluated shapes** only. New levels 9+8 for all 70, then backfill the 34 missing pairs down to L1. The 16 never-evaluated selector shapes + shark0 stay out. |
| **D3 — Eval order** | **Coarsest → finest, level-major** (`level_9`, then `level_8`, …, then `level_1`) so complete per-level results land early. Needs a `--level_major` flag in the clrf_v2 eval worker (default order unchanged). |
| **D4 — Nodes** | gipdeep13: 1 GPU / 24 CPU; gipdeep9: 1 GPU / 50 CPU. Two tmux sessions with **disjoint shape subsets** (the launcher is one-node-per-invocation). |
| **D5 — Plan file** | Yes (this file) + final report. |

## Design — how the two levels are added

**NOT** a re-run of `build_shape_v2`: that FPS-selects the 64 sources on the
**coarsest** level, so adding coarser targets would re-select the sources and
invalidate every existing level's `gt_geodesic.npz` and all 456 eval results.

Instead a strictly **additive EXTEND** pass (`extend_coarse_levels_v2.py`) that
cascades from the existing `level_7`:

```
parent = level_7 (V, F, to0 from bary_map, src_local from source_map, dvert)
for target in (1700, 850):
    Vd, Fd, sel = decimate_subset_qem(V, F, target, locked=src_local, edge_flip=True)
    to0_new    = to0[sel]                  # compose parent->L0
    dvert_new  = dvert[:, sel]             # == D0[:, to0_new] (index transfer)
    src_local_new = inv(sel)[src_local]    # must be >= 0 for all 64 sources
    write level_{N+1}_v{len(Vd)}/{mesh.ply, source_map.npz, bary_map.npz, gt_geodesic.npz}
    parent = new level
```

Consequences / deviations, all deliberate:

- **Sources are LOCKED during decimation.** The original v2 build did *not* lock
  (it had no need — sources were chosen on the coarsest level). Here the subset
  invariant `sources ⊆ every level` can only survive further decimation if the 64
  source vertices are locked. 64/850 = 7.5 % of the coarsest mesh is forced; they
  are FPS-spread, so the quality impact should be small — **the validator gates it**
  (min-angle / slivers / folds / shortcuts).
- **No L0 load, no VTP.** `dvert_new = dvert_parent[:, sel]` is algebraically
  identical to `D0[:, to0_new]` (verified bit-exact on cat0), so the 465 MB L0
  `gt_geodesic.npz` is never touched. Build cost ≈ seconds/shape.
- **Existing levels are never rewritten.** Only two new dirs per shape, plus an
  appended `level_stats` entry in `manifest_decl0_v2.json` (backed up once to
  `manifest_decl0_v2.pre_ext.json`).
- **Exact counts are not guaranteed.** `decimate_to` with locks can stall slightly
  above the target; the dirname records the ACTUAL count (same convention as the
  existing ladder). Reported per shape.

## Phases

### Phase 0 — code (strictly additive, defaults unchanged)
- **NEW** `scripts/tosca/subdivide_mesh/extend_coarse_levels_v2.py` — the extend
  builder (`--shape/--shapes_list`, `--targets 1700 850`, `--skip_existing`,
  `--dry_run`). Refuses to run on a shape whose parent level is not index-transfer
  (suspicious-data policy).
- **NEW** `scripts/tosca/subdivide_mesh/extend_coarse_levels_tmux.sh` — one CPU
  `srun` per shape, round-robin over free nodes, detached tmux, resumable.
- `scripts/tosca/subdivide_mesh/validate_l0_v2.py`: `--levels` filter (validate
  only the named core levels; the nesting chain is seeded from the immediately
  finer level so the expensive L0 Hausdorff/CGAL work is not repeated for levels
  already validated in 2026-07) + level-scoped output name so the existing
  `validate_v2.json` reports are not clobbered.
- `.../mesh_multilevel_clrf_v2_mmp_r1min/run_eval_propagation_mesh_all.sh` +
  `..._tmux.sh`: `--level_major` (D3).

### Phase 1 — build the two levels for all 87 shapes
The build turned out to cost **~0.8 s/shape** (no L0 load, no VTP), so the planned
87-job `srun` fleet was dropped in favour of ONE `--all_shapes` pass.

### Phase 0/1 RESULTS (2026-08-01)

- **Code**: `extend_coarse_levels_v2.py` (new), `validate_l0_v2.py --levels`
  (additive, level-scoped JSON), `--level_major` in the clrf_v2_mmp_r1min eval
  worker + tmux launcher (additive; default order unchanged, verified by dry run:
  `L9 all shapes → L8 all shapes → L7 …`).
- **Pre-flight** (dry run, 8 diverse shapes incl. michael0/victoria0/wolf0/shark0):
  exact 1700/850 counts, 0 shortcuts, 0 non-manifold, 0 new boundary everywhere.
- **Build**: 90 dirs processed in **74 s**, 0 failures. The 3 stale
  `wolf*_pre_finer_backup` dirs were also matched by `--all_shapes`; their new
  levels were deleted and their manifests restored — the **87 real shapes** carry
  `level_8_v1700` + `level_9_v850`.
- **QA over all 87 × 2 new levels**: vertex counts **exactly 1700 / 850** (90/90),
  `shortcut_edges_gt20` **0**, non-manifold **0**, degenerate **0**, duplicate **0**,
  new-boundary-vs-parent **0.000 %**, `geo_ok` true.
  Sliver quality vs the EXISTING ladder (min-angle min / `<10°` mean):

  | level | min-angle (min) | `<10°` mean | `<10°` max |
  |---|---|---|---|
  | existing L1 | 0.090° | 0.04 % | 0.08 % |
  | existing L6 | 0.059° | 0.10 % | 0.63 % |
  | existing L7 | 0.624° | 0.10 % | 0.69 % |
  | **new L8 (1700)** | 0.372° | 0.12 % | 0.97 % |
  | **new L9 (850)** | 0.662° | 0.22 % | 1.36 % |

  ⇒ locking the 64 sources did **not** degrade mesh quality beyond the existing
  ladder's own spread.

### Phase 2 — validate the new levels
`validate_l0_v2.py --levels 8,9` per shape, 87 sruns via `srun_parallel.sh`
(session `val_v2_l89`, 4 CPU/job, gipdeep7/12/6/9), ~1 m 52 s per shape.
Gate: nesting (⊆ level_7), all 64 sources present, `dvert == D0[:, to0]`
(bary-transfer error), 0 shortcuts (sc>20), 0 folds, 0 non-manifold,
new-boundary ≤ 4 %, 0 Inf, self-dist 0, source symmetry, sampled triangle
inequality.

### Phase 3 — eval, coarsest → finest (2 GPUs)
Two tmux sessions, disjoint shape halves, `--level_major --skip_existing`,
`--levels 9,8,7,6,5,4,3,2,1`. gipdeep13 (1 GPU / 24 CPU) + gipdeep9
(1 GPU / 50 CPU). Estimated ~25 GPU-h total ⇒ ~13 h wall; SLURM `--time 48:00:00`.

### Phase 4 — report + docs
`plans/report_clrf_v2_coarse_levels_8_9_2026-08-01.md` (per-level MAE table:
how the ring-4 model extrapolates below the trained resolution), then ASK about
CLAUDE.md / README updates.

## Risks / notes

- **Ring-4 on an 850-vertex mesh** spans a large fraction of the surface; the
  model never saw a patch where the neighbourhood *is* the surface. The sphere
  track (levels down to 27 verts) showed graceful degradation, no crash — expect
  the same, with rising MAE.
- **Locked-source slivers** at 850 verts — gated by the validator (Phase 2).
- **Training data is untouched**: the patch dataset `tosca_mm_clrf_v2_84_mmp_r1min`
  and its selectors are NOT regenerated; levels 8/9 are eval-only.
- The 16 never-evaluated selector shapes (11 victoria, michael3/7, wolf0/1/2) and
  shark0 remain unevaluated by D2 — noted here so it is not mistaken for a gap.
