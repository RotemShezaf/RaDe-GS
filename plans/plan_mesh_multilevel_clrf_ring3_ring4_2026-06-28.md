# Plan — TOSCA mesh-multilevel **cascade_ladder_rf** dataset + ring-3 & ring-4 models

**Date:** 2026-06-28
**Owner:** rotem.shezaf
**Status:** AWAITING APPROVAL → (then implement)

## Goal
Build a fresh mesh-vertex training-patches dataset over the topology-fixed
`TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/` (82 shapes, levels
1–7, xyz-only, mesh-topology rings), plus **two model configs and training
runs**: one **ring-3** and one **ring-4**, both `pos_encoding_type: index`,
identical hyperparameters (clean A/B on ring depth). Then generate the patches in
parallel and launch both trainings.

This is a direct sibling of `plan_tosca_mesh_multilevel_no_pe_2026-06-21.md`
(the `_87` build). **No model-code change is needed** — `pos_encoding_type:
index` already exists; this is pure config + script + data work.

Requirements gathered via 20 clarifying questions (see "Decisions").

---

## Decisions (from the 20-question intake)

| # | Decision |
|---|----------|
| Plan | Write this plan, get approval, THEN execute. |
| Naming | New family **`tosca_mm_clrf_82`** (patches dir, checkpoints, wandb). Old `_87` artifacts untouched. |
| Rings | Generate **[2, 3, 4]** in one pass (ring-3 & ring-4 models share the dataset; ring-2 kept for a possible ablation). |
| Ring-4 cap | **Auto-measure** the max ring-4 visited-neighbor count on a diverse sample, set `4: <measured, rounded up + small margin>`. |
| Pos encoding | **index** for both models. |
| Ring-4 hparams | **Identical** to ring-3 (embed 128, depth 4, heads 8, epochs 100, batch 512, lr 3e-4) — only `ring`/save_dir/wandb differ. |
| Levels | **1–7** (exclude the `level_0` 1.78M-vertex symlink). |
| Shapes | **All 82** present dirs (auto-discover; excludes `_dropped/`, `_*_logs`). |
| Selectors | Regenerate **per_shape** selectors (level_1..7, 82 shapes) in a **new clrf** gaussian_sources dir. |
| Patch nodes | `gipdeep 9 10 11 12 13 14` (excludes unmounted gipdeep7/1). |
| Patch limits | `max_parallel 14, cpus 4, time 08:00:00`. |
| Sampling | Keep `num_sources 4, num_train_points 20, num_iterations 500, seed 42`. |
| Train nodes | ring3 = **gipdeep9**, ring4 = **gipdeep11** (concurrent). |
| Train resources | 1 GPU, 6 cpus, 48:00:00 each. |
| wandb | **On** — project `gaussian-patch-transformer`, runs `tosca-mm-clrf-82-index-ring3` / `-ring4`. |
| Resume | **From scratch.** |
| Auto-chain | **No** — stop after merge, report counts/widths/disk, await go-ahead before training. |
| Script layout | New subdir `scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/`. |
| Disk | Proceed; delete `_per_shape` after a verified merge; report total + per-ring size. |
| Wrap-up | After launch: update CLAUDE.md/README + write a final report. |

---

## Shape inventory (82, auto-discovered)

| animal | n | weight (1/n) |
|--------|---|--------------|
| cat | 10 | 0.1 |
| centaur | 6 | 0.166667 |
| david | 7 | 0.142857 |
| dog | 9 | 0.111111 |
| gorilla | 4 | 0.25 |
| horse | 9 | 0.111111 |
| michael | 20 | 0.05 |
| shark | 1 | 1.0 |
| victoria | 13 | 0.076923 |
| wolf | 3 | 0.333333 |

(Excluded: david3 absent; horse9/12/13/16 in `_dropped/`.) These are exactly the
weights already present in the in-place-updated combined config → reused verbatim
for equal-per-animal sampling under `WeightedRandomSampler`.

---

## Expected size (locked formula from the `_87` plan)

- examples/ring = `shape-levels × num_iterations × num_train_points`
  = `(82 × 7) × 500 × 20` = **574 × 10,000 = 5,740,000 per ring**.
- rings [2,3,4] → **~17.2M examples**.
- row width = `cap × 4 + 4` (xyz+geo, no r1_min): ring2=164, ring3=252,
  ring4 = `cap4×4+4`. Float64.
- Disk estimate: ring2 ≈ 7.5 GB, ring3 ≈ 11.6 GB, ring4 ≈ 17–24 GB (cap-dependent)
  → **~36–43 GB merged**; transient peak with `_per_shape` ≈ ~2× during merge
  (deleted after verified merge).

> **Validation gate:** the formula assumes every shape has all 7 levels. The
> cascade_ladder_rf rebuild produced uniform `level_1..7` — **Step 0 verifies
> this** before anything else (Suspicious Data Policy). If any shape is missing a
> level, stop & report (selectors will include only existing levels and the
> per-animal row-count expectation adjusts).

---

## Execution steps

### Step 0 — Verify data completeness (gate)
Confirm all 82 shape dirs have `level_1..level_7` with `mesh.ply`, `normals.npz`,
`gt_geodesic.npz`. Report any gap; stop if suspicious.

### Step 1 — Auto-measure ring-4 cap (Investigation A, replicated)
Scratchpad script: sample ~10 diverse shapes × levels 1–7 × the 4 sources, build
mesh-topology ring-4 neighborhoods, measure the distribution of **visited-neighbor
counts** (neighbors with geodesic ≤ cap target, the same metric the generator
caps on). Set `ring_size_mapping.euclidean.4 = ceil(max) + margin` (a real margin
this time — the `_87` ring-3 cap had zero margin, flagged as risky). Record the
measured stats here.

### Step 2 — Dataset configs (new dir `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf/`)
- `_base.yaml` — per-shape launcher base: `input_type: mesh`,
  `mesh_root: …/mesh_multilevel_subset_cascade_ladder_rf`, `rings: [2,3,4]`,
  `ring_size_mapping.euclidean: {2:40, 3:62, 4:<measured>}`, `attributes:[xyz]`,
  `use_r1_min_val:false`, `disable_outlier_filtering:true`,
  `normalize_per_patch:false`, `mask_constant:-10.0`, `nn_mean:1`, sampling knobs.
- `combined_tosca_mm_clrf_82.yaml` — `CombinedGaussianPatchDataset` over 10
  per-animal sources; weights = 1/num_shapes (table above);
  `output_dir: TrainData/datasets/gaussian_patches/tosca_mm_clrf_82`; `rings:[2,3,4]`.
- 10 `<animal>.yaml` — `GaussianPatchDataset`, per-animal selector + output dir.
- `gaussian_sources/` — 10 `<animal>.txt` + `all.txt` + `per_shape/<shape>.txt`
  (82 files, lines `<shape>/level_{1..7}`), generated by globbing the data dir.

### Step 3 — Model configs (`models/configs/subdivide_mesh/`)
Clone `combined_tosca_mesh_multilevel_index_ring3.yaml` →
- `combined_tosca_mm_clrf_82_index_ring3.yaml` (`ring: 3`)
- `combined_tosca_mm_clrf_82_index_ring4.yaml` (`ring: 4`)
Both: `dataset_config` → new combined config; identical model/training/early-stop
blocks; `save_dir`/`wandb_run_name`/`log_file` carry `clrf_82_index_ring{3,4}`.

### Step 4 — Scripts (new dir `scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/`)
- `generate_patches_parallel.sh` — clone with clrf defaults (OUT_ROOT
  `tosca_mm_clrf_82`, new `_base.yaml`, new `per_shape` selector dir, NODES
  `gipdeep 9-14`, `ring_files_exist`/merge cover **rings 2,3,4**).
- `merge_per_shape.py` — clone with default `--rings 2 3 4` and clrf `DEFAULT_OUT`.
- `train_ring3.sh` / `train_ring3_tmux.sh` (node gipdeep9, session `train_clrf_r3`).
- `train_ring4.sh` / `train_ring4_tmux.sh` (node gipdeep11, session `train_clrf_r4`).
- `README.md`.

### Step 5 — Generate patches (CPU, parallel)
Dry-run → 1-shape smoke (cat10) → validate smoke (counts, widths 164/252/ring4,
NaN/Inf=0, cap-hits) → full 82 in detached tmux → monitor → merge (rings 2,3,4) →
delete `_per_shape`.

### Step 6 — Validate dataset (Suspicious Data Policy)
Load each per-animal + combined config via the datasets; per-animal row counts =
`n_shapes × 7 × 500 × 20`; tensor shapes/valid-mask/geodesic ranges; NaN/Inf;
ring-4 cap-hit fraction; sample a batch. Report size + per-ring breakdown.

### Step 7 — STOP, report, await go-ahead.

### Step 8 — Launch training (after go-ahead)
`train_ring3_tmux.sh` (gipdeep9) and `train_ring4_tmux.sh` (gipdeep11), 1 GPU /
6 cpus / 48h, wandb on, from scratch.

### Step 9 — Docs + final report
Update `DataSets/CLAUDE.md`, `models/CLAUDE.md`, root `CLAUDE.md`, the clrf scripts
README, and write `plans/report_mesh_multilevel_clrf_…md`. (Confirm scope at end.)

---

## Risks / watch-items
- **Ring-4 mesh topology** (4-hop BFS) path: the generator supports arbitrary
  `rings`; ring-4 is exercised for the first time here — the smoke test confirms it.
- **Disk peak** during merge (~2× transient). `_per_shape` deleted after verify.
- **Ring-4 cap** sized from a sample; smoke + full-run cap-hit stats reported;
  geo-min is always preserved on truncation.
- **Per-level oversampling uneven** (fixed 10k/shape-level): coarse levels heavily
  oversampled vs level_1 — intended (diversity over coverage), same as `_87`.

## Rollback
All new files live in new dirs (`mesh_multilevel_clrf/` configs + scripts,
`tosca_mm_clrf_82` patches, `clrf_82` checkpoints). Existing `_87`/`_90` configs,
scripts, patches, and model code are untouched.

---

## Progress log (implementation)

### Step 0 — Data completeness: PASS
82 shapes × level_1..7 = **574 shape-levels, 0 gaps**; every level has
mesh.ply/normals.npz/gt_geodesic.npz. Row-count formula holds.

### Step 1 — Ring-4 cap auto-measure: DONE
Sample = 10 diverse shapes (one/animal) × levels 1–7 × 3 source rows × 600 targets
(126,000 valid-count samples). Metric = `count(geo[nbr] ≤ geo[target])` (visited),
which is shift/scale-invariant ⇒ exact match to the generator's `valid_mask_arr`.

| ring | mean | p99 | p99.9 | **max valid** | full-ring max |
|------|------|-----|-------|----------------|----------------|
| 2 | 9.6 | 17 | 23 | **40** | — |
| 3 | 20.1 | 35 | 49 | **86** | — |
| 4 | 34.8 | 61 | 82 | **134** | 158 |

- **Sanity:** ring-2 max=40 matches the locked `_87` cap exactly.
- **ring-3 max 86 ≫ the old `_87` cap 62** — the cascade_ladder_rf meshes + 7
  levels + 64 sources legitimately produce larger ring-3 neighborhoods (horse/
  david thin features). The old 62 would truncate heavily on this data.
- **Chosen caps (≈ +15% margin):** `ring_size_mapping.euclidean = {2:44, 3:100, 4:156}`.
  ring4=156 is ~the observed full-ring max (158) ⇒ near-zero valid truncation.
  Cap-hit fractions reported after smoke + full run.
- Disk re-estimate with these caps: ring2≈8.3 GB, ring3≈17.8 GB, ring4≈28.8 GB →
  **~55 GB merged** (free-disk check before the full run).

### Step 2–4 — Configs + scripts: DONE
- Dataset: `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf/` (`_base.yaml`,
  `combined_tosca_mm_clrf_82.yaml`, 10 `<animal>.yaml`, `gaussian_sources/` = 10
  animal txt + `all.txt` + 82 `per_shape/`). Generated by a reproducible script;
  82 shapes, weights = 1/n verified, caps {2:44,3:100,4:156}.
- Model: `models/configs/subdivide_mesh/combined_tosca_mm_clrf_82_index_ring{3,4}.yaml`
  (clones of the index_ring3 template; identical hparams, only `ring`+names differ).
- Scripts: `scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/`
  (`generate_patches_parallel.sh` nodes 9-14 rings 2/3/4, `merge_per_shape.py`
  default rings 2/3/4, `train_ring{3,4}{,_tmux}.sh`, README). `bash -n` clean.

### Step 5 — Generation
- **Pre-flight:** disk 39T free; configs parse; smoke cat10 PASS (70k/ring, widths
  180/404/628, 0 NaN/Inf, 0 cap-sat, max-valid 38/55/108 < cap).
- **First full run (81 jobs):** 66 OK, **15 incomplete** → merge correctly skipped,
  `_per_shape` preserved (Suspicious Data Policy). Breakdown: **13 transient SLURM
  "Unable to allocate resources"** (no data issue) + **2 IndexError** (centaur0, michael0).
- **IndexError root cause (investigated):** mesh-topology **isolated (degree-0)
  vertices** — `get_neighborhood_by_ring` returned `np.array(list(set()))` (float64
  for the empty case) → `positions[nbrs]` raised "arrays used as indices must be
  integer". Quantified: a benign **1–4 isolated verts/shape** (cleanup-artifact
  singletons; centaur0=4, michael0=2, horse0=1; ≤0.12% at L7), consistent across
  levels. These cannot be training targets.
- **Fix (2 tiny, clearly-correct robustness changes; user-confirmed "if there's
  isolated vertexes, don't use them"):**
  1. `GenerateData/utils/data_generation_utils.py:get_neighborhood_by_ring` →
     `np.array(list(nbrs), dtype=np.int64)` (root cause; also protects FM inference).
  2. `DataSets/utils/training_patches_helpers.py:create_train_example` → early
     `if len(nbrs)==0: return None` (isolated targets skipped; `generate_training_examples`
     already drops None).
- **Verified on centaur0:** completes clean, ring2/3/4 = 69,978/69,975/69,981 (a few
  isolated-target samples dropped per level: 9,984–10,000/level). No errors.
- **Re-run:** 14 remaining shapes via `--skip_existing` → then merge all 82 +
  delete `_per_shape`. (in progress)
