# Plan: `tosca_mm_clrf_v2_84_mmp_r1min` — r1_min dropout protection (2026-07-16)

Sibling of `tosca_mm_clrf_v2_84_mmp` with ONE change: **`use_r1_min_val: true`** so
SparseContextDropout never drops the closest-visited (geo-min) neighbour. The current
dataset is left untouched.

---

## Why

`tosca_mm_clrf_v2_84_mmp` (and its 81_tight predecessor) generate patches with
`use_r1_min_val: false`. With `p_dropout: 1` the dropout ALWAYS runs GaussianPatchDropout
mode, and without `r1_min_val` its candidate set is ALL valid neighbours — so the closest
(geo-min) neighbour, which sets `min_input` (the Stage-1 geodesic shift) and is ALWAYS
present at FM inference, can be dropped during training. That is a train/inference
mismatch. The fix appends the `r1_min_val` column at generation and routes it to the
dropout so only neighbours with `geo > r1_min_val` are droppable (the anchor is protected).

**r1_min is used for the DROPOUT ONLY — it is never a model input feature.** Verified:
`feature_size = examples.shape[1] - 2` when `use_r1_min` (subtracts r1_min AND target);
`__getitem__` extracts it and passes it only to `_pre_norm_transform` (the dropout).

## Locked decisions (16-question Q&A, 2026-07-16)

| # | Decision |
|---|----------|
| Name | `tosca_mm_clrf_v2_84_mmp_r1min`; dirs `mesh_multilevel_clrf_v2_mmp_r1min` (configs+scripts), `models/.../v2_mmp_r1min` |
| Fix | `use_r1_min_val: true` (gen) + `use_r1_min: true` (model → dropout only) |
| Scope | identical: 84 shapes, 9 levels (level_1..7 + v870400 + v435200), rings [2,3,4], `geodesic_method: mmp` |
| Model | caps 16/32/64, `geo_center_mode: drop`, geo_ring4 only |
| Dropout | `p: 0.5, max_dropout_ratio: 1.0, p_dropout: 1.0, min_valid: 1` |
| Parallelism | **per-(shape,level) fan-out**, 8 geo-threads/job, all free CPUs EXCEPT 16 on gipdeep9 + 16 on gipdeep10 |
| Validation | full (widths/geo-cap/NaN/counts + r1_min-present + dropout-routing + train smoke) |
| Cleanup | auto-delete `_parts`/`_per_shape` after a validated merge |

## Key facts (verified in code)

- **Regeneration cost == first run**: the MMP geodesic-from-center is UNCHANGED; r1_min
  just appends a scalar derived from the already-computed source geodesic. Speedups come
  only from the parallelism/threads.
- **Per-(shape,level) fan-out is byte-equivalent** to per-shape-with-9-workers:
  `normalization_factor` is computed PER LEVEL (`mean_edge_length_per_vertex` on that
  level's mesh, `create_tosca_training_patches.py:813`), so levels are fully independent.
  Reorganizing across jobs only changes example ordering (irrelevant, shuffled).
- **No `create_tosca` edit needed**: each job runs a single level (one output), so the
  mesh `num_output_workers=1` restriction is moot. The launcher provides the parallelism.
- **On-disk width +1** per ring (r1_min is one scalar per EXAMPLE): ring4 1005 → 1006.

## Execution

1. Configs: copy the v2_84_mmp selectors (identical scope) into the r1min config dir; write
   `_base_geo.yaml` (use_r1_min_val: true) + combined config; model geo_ring4 config
   (use_r1_min: true, dropout p0.5/1.0).
2. Launcher `generate_patches_perlevel.sh`: one srun per (shape, level) — 756 jobs, 8 CPUs
   / 8 geo-threads each, round-robin over gipdeep6/12 (full) + gipdeep9/10 (−16 reserved),
   `--skip_existing`, → `_parts/<shape>/<leveltag>/`.
3. Combine per shape (`_parts/<shape>/* → _per_shape/<shape>/`), then reuse
   `merge_per_shape.py` → per-animal, `--delete_per_shape`.
4. Validate (Task-4 + r1_min plumbing + train smoke). Auto-delete staging on pass.

## Acceptance
- On-disk ring width == saved*5 + point_feats + 1 (r1_min present); loader geo-caps to
  16/32/64; NaN/Inf 0; per-animal counts == 84-shape gate; loader routes r1_min to dropout,
  NOT into model features; 1-epoch train smoke finite.


## Result (2026-07-17) — DONE
Dataset built + validated PASS: 9 animals, ring2/3/4 = 7,559,925 / 7,559,999 / 7,560,000
examples, on-disk width 301/601/1006 (= saved*5 + 6, r1_min column present), NaN/Inf 0,
per-animal counts == the 84-shape gate. Loader plumbing (all rings): dropout receives
r1_min_val (True) while the model item stays (cap,5) — r1_min is dropout-only, never a
feature. 108 GB, staging auto-deleted. Generated via per-(shape,level) fan-out (756 jobs,
8 geo-threads, 17 concurrent). Launcher bug fixed: worker script must NOT `set -u` before
`conda activate` (conda trips set -u -> aborts before any srun); combine/merge/delete now
gated on each prior step + non-empty _parts.

**Model geo_ring4 training LAUNCHED** (gipdeep10, 1 GPU / 20 CPU / 18 workers, job 94041):
council-approved learning params num_epochs 100->150, warmup 10->15, min_lr 1e-6 (keep),
wd 5e-5 (keep); dropout p0.5/ratio1.0 (verified in the run log), use_r1_min:true,
geo_center_mode:drop, cap 64. NEW `geo_center_mode` model option (zero|drop) added +
tested (drop == zero bit-exact, removes the dead geo_center encoder column).
