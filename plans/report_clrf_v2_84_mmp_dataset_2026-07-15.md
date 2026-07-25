# Report: `tosca_mm_clrf_v2_84_mmp` — mesh-vertex dataset on cascade_ladder_rf_v2 (2026-07-15)

Final report for [plan_clrf_v2_84_mmp_dataset_2026-07-15.md](plan_clrf_v2_84_mmp_dataset_2026-07-15.md).
**Status: DONE — dataset built and validated (PASS).**

---

## TL;DR

Rebuilt the mesh-vertex training dataset on the **v2** geometry with an **exact MMP**
geodesic-from-center PE and the **saved-vs-model cap split**. The headline outcome is a
**measured, previously-silent bias removed**: the old caps `{2:22, 3:60, 4:80}` were
truncating **9.3 % / 0.2 % / 7.7 %** of patches *at generation time* — permanently. The new
dataset saves the **absolute maximum** (`{2:59, 3:119, 4:200}`, verified cull-free) and
applies the tight cap at **load time, after dropout** — a reversible, model-side choice.

| | old `tosca_mm_clrf_81_tight` | new `tosca_mm_clrf_v2_84_mmp` |
|---|---|---|
| mesh root | `..._cascade_ladder_rf` (v1) | `..._cascade_ladder_rf_v2` |
| shapes | 81 | **84** (87 − shark0 − horse5 − michael5) |
| levels/shape | 7 | **9** (+ the 2 coarsest excluded: v870400, v435200) |
| geodesic-from-center | `fmm` (approximate) | **`mmp` (EXACT)** |
| neighbour cap | culled to 22/60/80 **at generation** | saved **59/119/200**; model geo-caps to **24/48/83** at load |
| examples/ring | ~5.67 M | **~7.56 M** |
| size | 35 GB | 108 GB (+108 GB reclaimable `_per_shape`) |

---

## 1. The measured evidence (why the caps are what they are)

`scripts/tosca/subdivide_mesh/_ring_size_{exact,aggregate}_v2.py` — sparse k-hop
reachability (`ring_counts_sparse`), **verified bit-identical to the per-vertex
`get_neighborhood_by_ring` BFS** on cat0/level_7 for rings 2/3/4. Ring membership is pure
mesh topology (the geodesic solver only *re-ranks* within the same BFS set), so these
sizes are exactly what patch generation saves.

**EXACT over all 149,416,400 vertices** of the shipped scope (9 levels):

| ring | **MAX** | p99.99 | p99.9 | p99 | p95 | p90 | p50 | mean | old cap | **old truncation** |
|------|---------|--------|-------|-----|-----|-----|-----|------|---------|--------------------|
| 2 | **59** | 32 | 28 | 25 | 23 | 22 | 19 | 18.8 | 22 | **9.3 %** |
| 3 | **119** | 67 | 58 | 52 | 47 | 45 | 39 | 39.2 | 60 | 0.2 % |
| 4 | **200** | 116 | 100 | 88 | 81 | 77 | 67 | 67.4 | 80 | **7.7 %** |

Three findings that changed decisions:
1. **Sampling is not good enough.** A 9-shape sample said max = 38/81/146; the truth is
   **59/119/200**. A sampled `patch_max_neighbors` would have silently re-introduced
   culling. The all-vertex scan was necessary.
2. **Scope sets the maximum.** `shark0`/level_2 is the global extreme (ring4 = **228**);
   excluding it drops ring4 to **200** (`cat4`/level_2). The 84-shape shipped set still
   contains cat4 + victoria4, so **the caps stay exactly 59/119/200**.
3. **The 2 added excluded levels do NOT raise the max** — they are finer *and smoother*
   (per-level ring-4 max: ex435200 = 151, ex870400 = 145, vs level_2 = **200**). Checking
   this mattered: adding levels finer than level_1 could plausibly have blown the cap.

Chosen model caps (~p95; user rationale: the farthest neighbours are mostly unvisited
during FM anyway) truncate only **1.7 % / 3.1 % / ~2.8 %**, keeping >=99.74 % of neighbours —
strictly better than the old ring-4 = 80 (7.7 %).

## 2. Validation gate (Task 1) — 87/87 validated: **84 PASS, 3 FAIL**

`validate_l0_v2.py` (all levels) + a deep 1M-triangle-triple / Euclidean-LB pass on the L0
VTP reference (`_validate_geo_mesh_l0.py`, written for the mesh `dvert` layout since the
validate-geodesic skill targets the Gaussian `dgauss`/gt_partial format).

- **All 5 v1-dropped shapes PASS** (david3, horse9/12/13/16) — the v2 isotropic remesh
  rescued them exactly as designed, so they are re-admitted.
- **centaur0/4/5 PASS with source-symmetry EXACTLY 0** — 3 of the 6 shapes that failed the
  v1 Phase-0 audit (inherited VTP source-asymmetry). The fresh v2 VTP cleared it.
- **3 FAIL**, each exactly ONE shortcut edge (`sc>20 = 1`) on ONE `used=False` level;
  everything else clean; build manifests agree (genuine, not a validator artifact):

  | shape | failing level | in the 9-level selection? | outcome |
  |---|---|---|---|
  | michael7 | `level_ex2_v1740800` | **NO** | force-included (guarded) |
  | horse5 | `level_ex2_v435200` | YES | **dropped** (user decision) |
  | michael5 | `level_ex3_v870400` | YES | **dropped** (user decision) |

  `make_selectors.py --force_include` **hard-fails** if a force-included shape's failing
  level is ever actually emitted, so the exemption cannot silently leak a defect.

## 3. Bug found and fixed (would have broken inference)

`DataSets/utils/training_patches_helpers.py` propagated `patch_max_neighbors` into the
merged `config.yaml` but **not `model_ring_size_mapping` / `cap_drop_policy`**, so the
generated config recorded `model_ring_size_mapping: null`. Anything reading that config
back (the loader; FM inference per `report_pipeline_bias_fixes_2026-07-14.md`) would have
silently used **model cap = saved cap = 200 instead of the trained 83** — precisely the
train/inference mismatch this rebuild exists to remove. Caught by the pre-launch smoke
test. Fix is additive (absent => unchanged); `test_model_cap.py` +
`test_geodesic_neighbors.py` = **12/12 pass**.

## 4. Results

**Generation:** 84/84 shapes, **0 errors**, 9/9 animals merged.

| ring | saved cap | model cap | on-disk cols | examples | NaN | Inf | loader item |
|------|-----------|-----------|--------------|----------|-----|-----|-------------|
| 2 | 59 | 24 | 300 = 59*5+5 | 7,559,924 | 0 | 0 | `(24, 5)` OK |
| 3 | 119 | 48 | 600 = 119*5+5 | 7,559,997 | 0 | 0 | `(48, 5)` OK |
| 4 | 200 | 83 | **1005 = 200*5+5** | **7,560,000** | 0 | 0 | **`(83, 5)`** OK |

- **Zero culling proven**: on-disk width == `saved*5+5` for every ring x animal.
- **Yield**: ring4 = 7,560,000 = 84 x 9 x 500 x 20 **exactly** (100 %); ring2/ring3 lose
  only 76 / 3 examples to degenerate neighbourhoods.
- **Gate honoured, independently**: every shape contributes exactly 90,000 examples, so the
  per-animal counts read back the shape list — horse = 1,080,000 => **12 shapes** (horse5
  gone), michael = 1,710,000 => **19** (michael5 gone); total **84**.
- **Task 4 = PASS, 0 problems** (`_v2_validation/dataset_validation.json`).

## 5. Artifacts

| what | where |
|---|---|
| dataset | `TrainData/datasets/gaussian_patches/tosca_mm_clrf_v2_84_mmp/` |
| dataset configs | `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/` |
| model config | `models/configs/subdivide_mesh/v2_mmp/combined_tosca_mm_clrf_v2_84_mmp_geo_ring4.yaml` |
| scripts + README | `scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/` |
| ring statistics | `_ring_stats/ring_size_{exact_all87,exact_noshark,combined_noshark,combined_84}.json` |
| validation | `_v2_validation/` (per-shape verdicts + `dataset_validation.json`) |

## 6. Follow-ups / open items

1. **Train**: `bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/train_geo_ring4_tmux.sh --node <N>`
   (seq-len 1 CLS + 83).
2. **`_per_shape` staging (108 GB)** is redundant now that the merge is validated — delete
   when convenient (kept deliberately: the merge is resumable from it).
3. **`_denormalize_results` xyz-offset bug is LIVE** (user deferred): geodesic_center's
   offset resolves to the y-column, so eval/FM neighbour-xyz reconstruction is corrupted.
   It does NOT affect this dataset, training, or the geo-cap (which uses its own correct
   offsets), but it **will** affect FM eval of the resulting model. Decide before evaluating.
4. Only `geo_ring4` was requested; `geo_ring3` / `none_ring4` ablations would reuse this
   same dataset (rings 2/3/4 are all present).
