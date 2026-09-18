# DataSets/ — Training Patch Generation and Loading

Creates training examples for the geodesic transformer: each example is a target Gaussian, its ring-k neighborhood, and the GT geodesic distance from a source.

## Active Dataset Variants

| Dataset | Config dir | Patches dir | Status |
|---------|-----------|-------------|--------|
| `new_data_4_sources` (current, 4 sources/patch) | `configs/polynomial/new_data_4_sources/` | `TrainData/datasets/gaussian_patches/new_data_4_sources/` | **Active** |
| `new_data_4_sources_uniform` (4 sources, uniform) | `configs/polynomial/new_data_4_sources_uniform/` | `TrainData/datasets/gaussian_patches/new_data_4_sources_uniform/` | **Active** |
| `new_dataset_1_source` (1 source/patch) | `configs/polynomial/…_one_source/` | `TrainData/datasets/gaussian_patches/new_dataset_1_source/` | Older, kept for comparison |
| `combined_polynomial_all` (old, FPS downsampled) | `configs/polynomial/combined_polynomial_all.yaml` | `TrainData/datasets/gaussian_patches/combined_polynomial_all/` | **Outdated** |

### Key Differences: new_data_4_sources vs old

| Setting | Old (`combined_polynomial_all`) | New (`new_data_4_sources`) |
|---------|--------------------------------|---------------------------|
| `normalize_per_patch` | `true` | **`false`** |
| `mask_constant` | `-20.0` | **`-5.0`** |
| FPS downsampling | Yes (`fps_downsample_pct`) | **No** |
| Sources per example | 4 | 4 |

`normalize_per_patch: false` means Stage-2 normalization does NOT normalize each patch independently — check the `GaussianPatchDataset` code for the exact behavior difference before comparing old and new results.

---

## Key Scripts

| Script | Purpose |
|--------|---------|
| `create_gaussian_training_patches.py` | Generate patches for polynomial surfaces |
| `create_tosca_training_patches.py` | Generate patches for TOSCA (area-weighted source sampling) |
| `gaussian_dataset.py` | PyTorch datasets: `GaussianPatchDataset`, `CombinedGaussianPatchDataset`, `GaussianPatchSubsetDataset` |
| `data_transformation.py` | Data augmentation transforms |
| `analyze_geodesic_valid_neighbors.py` | Analysis of valid neighbor statistics |
| `analyze_outlier_filtering.py` | Analysis of outlier filtering behavior |

---

## Two-Stage Normalization

**Critical**: Both stages must be applied identically in training AND inference (FM propagation). Mismatch → garbage predictions.

### Stage 1 (at patch generation time, in `utils/training_patches_helpers.py`)
1. **Geodesic shift**: subtract `min_input` (minimum geodesic among visited neighbors) from all neighbor geodesics. This shifts the reference so the closest visited neighbor has geodesic 0.
2. **Spatial scaling**: divide all XYZ coords and geodesic distances by `normalization_factor` (mean nearest-neighbor distance of the scene, or per-patch if `normalize_per_patch: true`).

### Stage 2 (at dataset loading time, in `GaussianPatchDataset`)
1. **Attribute min-max normalization**: each attribute column normalized to [0,1] using global statistics.
2. **XYZ centering**: subtract XYZ mean of the neighborhood.
3. **Max-distance scaling**: divide XYZ and geodesic by the max geodesic in the neighborhood.

### Denormalization (inference)
Must reverse both stages in order:
1. Undo Stage 2: multiply by `max_dist`
2. Undo Stage 1: multiply by `current_normalization / nn_mean`, then add `min_input`
Result is clamped to ≥ `min_input`.

**Mesh track verified (2026-06-25):** for `input_type: mesh` the Stage-1 scale is
the per-vertex `mean_edge_length_per_vertex` (global mean when
`normalize_per_patch: false`, as in the mesh configs). The whole two-stage forward
+ inverse was empirically confirmed against a real eval by
`scripts/tosca/subdivide_mesh/debug_mesh_normalization.py` (denorm reproduces the
logged `pred_dist` to ~1e-14; round-trips ~1e-6; the edge-length factor matches an
independent reimpl exactly). No mesh-specific normalization bug.

---

## SparseContextDropout

Two modes (check `data_transformation.py:SparseContextDropout`):
1. **Standard**: uniformly drop random neighbors.
2. **Sparse-context** (`use_r1_min: true`): only drops neighbors with `geodesic >= r1_min_val` where `r1_min_val` = minimum geodesic among ring-1 neighbors of the target. This preserves the closest context, mimicking the FM scenario where nearby neighbors are visited first.

Config key: `min_valid` sets the minimum number of valid (non-dropped) neighbors retained.

### Saved-vs-model neighbour caps (opt-in, 2026-07-14)

Two neighbour caps can be decoupled (plan_pipeline_bias_fixes_2026-07-14; absent ⇒
single-cap, byte-identical):
- **`patch_max_neighbors: {euclidean: {ring: N}}`** — the SAVED/on-disk width
  (generation saves up to this absolute max; takes precedence over `ring_size_mapping`
  for the save width; the force-keep-geo-min-anchor is inert since nothing is culled).
- **`model_ring_size_mapping: {euclidean: {ring: M}}`** — the MODEL cap (transformer
  seq-len), `M ≤ N`.
- **`cap_drop_policy: farthest` (default) | `random`**.
- **(2026-07-15 fix)** `training_patches_helpers` now propagates `model_ring_size_mapping` +
  `cap_drop_policy` into the MERGED `config.yaml` too (previously only `patch_max_neighbors`
  was, so the generated config recorded `model_ring_size_mapping: null` and anything reading
  it back — loader / FM inference — silently reverted the model cap to the SAVED cap).

The dataset (`GaussianPatchDataset`) resolves `self.saved_max_neighbors` (disk width,
used only by the index/reshape layout) and `self.max_neighbors` (= model cap, its
meaning everywhere else). `__getitem__` order: **`reshape(saved) → dropout → GEO-CAP
to model_max → normalize → pad(model_max)`**. The geo-cap (`_model_cap_indices`) keeps
the **closest `model_max` by geodesic-from-center** (`geodesic_center` column, else
euclidean-from-center) among the post-dropout survivors — so the geo-min anchor +
ring-1 survive automatically; `random` keeps a random valid subset (training
augmentation). **Inference** (`get_item_from_raw`) runs the geo-cap **deterministically**
(closest, no dropout), so live neighbourhoods match training. SparseContextDropout is
**unchanged** (mask-only). New keys reach combined-dataset sub-datasets via
`SHARED_CONFIG_KEYS`. Tests: `DataSets/tests/test_model_cap.py`.

> **FIXED (verified 2026-07-17):** `GaussianPatchDataset._denormalize_results` now
> uses a dim map **including `"xyz":3`** (both the `xyz_offset` and the
> `geodesic_center` `gc_off` loops), so `geodesic_center` denormalizes at its true
> column (offset 3 for `[xyz, geodesic_center]`) and the y-column is untouched.
> Round-trip normalize→denormalize on the `sphere_mm_80` config: geodesic_center err
> ~6e-8, y-column err ~1e-7 (float32 noise). Forward `_normalize_patches` was always
> correct (uses the `attr_offsets` dict). The old bug (dim map missing `"xyz":3`,
> collapsing `geodesic_center`'s offset onto the y-column) no longer applies. NOTE: the
> stale inline comment at `gaussian_dataset.py:211-213` still calls
> `_denormalize_results` "buggy" — that comment is out of date.

---

## Ring Neighborhoods

- **Ring-1**: Direct k-NN neighbors (k = `n_neighbors`, typically 14)
- **Ring-2**: Ring-1 of ring-1, excluding ring-1 and self. Typical size: ~48–87
- **Ring-3**: Ring-2 of ring-1, excluding ring-2, ring-1, and self. Typical size: ~100–192

Adaptive kNN: binary search on k to reach `adaptive_target_neighbors` in ring `adaptive_target_ring`. Parameters: `n_neighbors` (base k), `adaptive_k_boost` (max extra k), `adaptive_max_steps`.

### Recursive KNN (paper KNNᵢ,ₖ — opt-in)

With `use_recursive_knn: true`, ring-1 uses a **fixed small k** (`recursive_k`,
default 6) and higher rings come from the existing recursive union — reproducing
the recursive local support from the geodesic-solver paper (Huberman, Bracha &
Kimmel, arXiv:2602.22275v1, §5.3 Eq 15):

```
KNN_{1,k}(p)   = KNN_k(p)
KNN_{i+1,k}(p) = KNN_{i,k}(p) ∪ ( ∪_{p_j ∈ KNN_{i,k}(p)} KNN_{1,k}(p_j) )
```

- **Works with Euclidean and Mahalanobis** (`use_mahalanobis: true` makes ring-1
  the two-stage symmetric Mahalanobis selection, then recurses on that graph).
- **`rings` drives the recursion depth** `i`: a ring-3 patch is exactly KNN₃,₆.
  `recursive_levels` (default 3) is a documented cap/default, not an override of
  `rings`. `ring_size_mapping` padding caps still apply.
- **Precedence**: `use_recursive_knn` takes precedence over the adaptive binary
  search; `symmetrize_neighbors` is honored.
- **Strictly opt-in**: absent keys ⇒ unchanged behavior. The implementation is
  thin reuse — it only sets ring-1's k to `recursive_k` (the
  `get_neighborhood_by_ring` recursion already equals Eq 15). Both patch
  generation **and** FM inference (`geodesic_propagation/input_builder.py`) read
  these keys, so train/inference neighborhoods stay consistent.

### Mahalanobis neighborhoods (two-stage)

With `use_mahalanobis: true`, ring-1 KNN uses a **two-stage** rule (see
`GenerateData/utils/data_generation_utils.py:_compute_knn_mahalanobis`):
1. **Euclidean candidate selection** — a Euclidean KNN gathers a large pool of
   `mahalanobis_candidate_factor × n_neighbors` candidates per point (default 8×).
2. **Symmetric-Mahalanobis re-rank** — candidates are re-ranked by the symmetric
   distance `d_sym(A,B) = ½(d_M(μ_B|μ_A,Σ_A) + d_M(μ_A|μ_B,Σ_B))` and the best
   `n_neighbors` are kept.

The Stage-1 spatial-normalization scale (`per_point_nn_dist`) is the **Euclidean**
nearest-neighbor distance (dimensionally correct for XYZ), not the Mahalanobis one.

`symmetrize_neighbors: true` makes the ring-1 graph undirected (adds reverse
edges). Default `false` — the KNN graph stays directed (see CLAUDE.md "KNN is
NOT symmetric"). Symmetric distances make this optional, not automatic.

---

## Outlier Filtering

A neighbor is an outlier if `geodesic_dist / euclidean_dist > max(5 × median_ratio, 2)`. Outlier neighbors are masked (set to `mask_constant`) during patch generation. This handles non-smooth surfaces where the graph neighborhood crosses geodesic shortcuts.

---

## Bad-Gaussian Handling (TOSCA)

Two separate mechanisms — do not confuse them:

### `bad_gaussian_indices` — triangle-inequality violators
Loaded from `gt_geodesic_bad_mask.npz` (auto-resolved, or `--bad_mask_path`). These Gaussians are **excluded as training targets** (`create_train_example` returns `None` for them). They can still appear as *neighbors* in other points' patches, where their geodesic distance is set to `inf` so the model treats them as beyond the wavefront.

### Non-finite SDF points (`inf`/`nan` in `centers_sdf_mode_a_k2_rec.ply`)
~1–3% of TOSCA Gaussians have `inf` SDF (failed estimation or outside the implicit surface). These are **NOT excluded as training targets**. Instead, wherever a non-finite SDF appears (target point or neighbor), its SDF feature value is replaced with `mask_constant` in `create_train_example()`. The point's geodesic label and all other features remain unchanged.

**Training vs evaluation asymmetry:**
- **Training**: bad-SDF points participate as examples with SDF feature masked to `mask_constant`
- **Evaluation** (`run_eval_propagation.py`): bad-SDF points' predicted distances are overwritten to `inf` after FM completes, then excluded from all metrics/plots/CSV

This is intentional: at training time the geodesic label is still valid; at eval time the model's prediction for a point whose SDF was `inf` during training may be unreliable, so it's excluded from the report.

---

## Mesh Input Track (`input_type: mesh`)

A dataset-config switch selects the input domain:

- **`input_type: point_cloud`** (default): points are Gaussian centers;
  neighborhoods come from **Euclidean/Mahalanobis KNN** (existing behavior).
- **`input_type: mesh`**: points are **mesh vertices**; neighborhoods come from
  **MESH TOPOLOGY** — ring-1 = 1-ring (edge-adjacent) neighbors, ring-k = k-hop
  BFS. **No KNN, no Mahalanobis.** Default `attributes: [xyz]` (cotangent
  normals stored per level can be added via `attributes: [xyz, normals]`).

### Geodesic neighbors (opt-in `use_geodesic_neighbors`, mesh track) — 2026-06-30
With `use_geodesic_neighbors: true` (+ `geodesic_center` in `attributes`), the
mesh-track ring neighborhoods carry a per-neighbor **geodesic-from-center**
distance (each vertex is its own single-source FMM origin), and patch generation
**sorts & culls neighbors by geodesic-from-center instead of Euclidean** (still
force-keeping the source-geo-min anchor; the FM-wavefront valid/beyond test is
unchanged). Ring **membership** is the SAME BFS set as the topology path —
geodesic only re-ranks/culls. The distance is computed by the C++
`local_geodesic` FMM solver (`distance/external/local_geodesic/`, build with
`bash build.sh`) via
`GenerateData/utils/data_generation_utils.py:compute_mesh_geodesic_neighbors`.
The `geodesic_center` column is normalized like `euclidean_distances` (Stage-1
spatial scale, **no** geodesic shift; Stage-2 max_dist scaling). Config keys:
`use_geodesic_neighbors`, `geodesic_margin` (accuracy buffer / submesh halo, default 2),
`geodesic_n_threads`, and **`geodesic_method: fmm (default) | mmp | vtp`** (2026-07-14):
`mmp` = **EXACT** geodesic-from-center (== full-mesh gdist, 0 unreachable, and faster than
FMM at fine levels — **recommended for bias-free geodesics**); `vtp` = exact but unreliable
on bounded submeshes (use `mmp`). Strictly opt-in (absent ⇒ unchanged). Pairs with the
transformer `pos_encoding_type: geodesic_center` (see models/CLAUDE.md). Smoke
configs under `DataSets/configs/tosca/subdivide_mesh/geodesic_neighbors/`; tests
in `DataSets/tests/test_geodesic_neighbors.py`. Plan/report:
`plans/{plan,report}_local_geodesic_neighbors_2026-06-30.md`.

Implementation:
- `GenerateData/utils/data_generation_utils.py`: `mesh_topology_ring1`,
  `get_all_points_nbrs_single_ring_mesh`, `mean_edge_length_per_vertex`
  (the per-vertex Stage-1 normalization scale, analogous to mean NN distance).
- `create_tosca_training_patches.py`: `process_single_mesh_level()` loads
  `mesh.ply` / `normals.npz` / `gt_geodesic.npz` from
  `TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>_v<count>/`, builds topology
  rings, and feeds the **same** `create_train_example` / `generate_training_examples`
  path — the patch `.npy` format is identical to the point-cloud track.
- `GaussianPatchDataset` stores `self.input_type`; loading/normalization are
  unchanged (patch format identical).
- Dataset selector: `DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh.txt`
  (lines `<shape>/level_<N>`). Example configs:
  `DataSets/configs/tosca/subdivide_mesh/combined_tosca_mesh.yaml` and
  `models/configs/subdivide_mesh/combined_tosca_mesh_ring3.yaml`.

Generate mesh patches:
```bash
python DataSets/create_tosca_training_patches.py \
    --config DataSets/configs/tosca/subdivide_mesh/combined_tosca_mesh.yaml
```
(Prereq: build meshes + geodesics via `scripts/tosca/subdivide_mesh/`.)

### `tosca_mesh_multilevel_87` — 87-shape, no-positional-encoding dataset (2026-06-21)

A larger mesh-track dataset for the **`pos_encoding_type: none`** ablation
(permutation-invariant set transformer, no point token, xyz-only).

> **UPDATED 2026-06-27 — `mesh_root` now points at the topology-fixed
> `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/`** (cascade-ladder + per-level
> ratio-floor rebuild; see `GenerateData/CLAUDE.md` → "`--scheme cascade_ladder_rf`" +
> `plans/report_cascade_ladder_rf_compare_2026-06-27.md`). **82 shapes** (david3 +
> horse9/12/13/16 dropped), **7 uniform levels** `level_1..7` (217600,108800,54400,27200,
> 13600,6800,3400) — the `gaussian_sources/*.txt` selectors are regenerated to `level_1..7`
> and the combined-config david/horse weights to 1/7, 1/9. **Patches below are STALE** (old
> butterfly levels) → regenerate on the new `mesh_root` before retraining.

- (history) The ORIGINAL build: **all 87 shapes**, levels **2-6** (8 shapes — david3,
  horse8/9/12/13/16, shark0, victoria19 — had only 2-5; selectors included whatever existed).
- **~8.54M examples** (ring2 4,269,482 / ring3 4,269,684), ~14 GB float64.
- `num_sources: 4`, `num_iterations: 500`, `num_train_points: 20`,
  `ring_size_mapping: {2: 40, 3: 62}` (sized to the **max visited-neighbor count**),
  `attributes: [xyz]`, **`use_r1_min_val: false`** (no r1_min column),
  `mask_constant: -10.0`. (7/4.27M ring-3 patches hit the 62 cap — negligible,
  geo-min always preserved.)
- Configs: `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/`
  (`combined_tosca_mesh_multilevel.yaml` = `CombinedGaussianPatchDataset` over 10
  per-animal sources with **weight = 1/num_shapes** for equal-per-animal sampling;
  `<animal>.yaml`; `_base.yaml`; `gaussian_sources/`).
- Model config: `models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_none_ring3.yaml`.
- Patches: `TrainData/datasets/gaussian_patches/tosca_mesh_multilevel_87/`
  (see its `CLAUDE.md`).
- Generate (parallel per-shape srun + merge):
  `scripts/tosca/subdivide_mesh/mesh_multilevel/generate_patches_parallel.sh`.

> **`pos_encoding_type: none`** (in `models/GaussianPatchTransformer.py`): adds NO
> positional encoding. If a point token exists it adds only a length-2 segment marker
> (special-vs-neighbor); with `point_attributes: []` nothing is added (pure set).

### `tosca_mm_clrf_81_tight` — tight geodesic-neighbor dataset (2026-07-01)

Tight-cap variant with **`use_geodesic_neighbors: true`** (geodesic-from-center
sort/cull + `geodesic_center` PE column, C++ `local_geodesic` solver), **81 shapes
(shark dropped)**, **no per-animal weights** (proportional), **`normalize_from_center:
true`**, `attributes: [xyz, geodesic_center]`. Caps auto-measured tight:
`{2:22, 3:60, 4:80}` (+ `_r3q` `{3:46}` for the 2-layer). Per-neighbor entry is 5-wide
(xyz+geodesic_center+source_geo); the `geodesic_center` column is **zeroed at the model**
(PE/sort-only). ring2/3/4 ≈ **5.67M** each (35 GB); `_r3q` ring3 5.67M (10 GB); NaN/Inf 0.
Configs: `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/`
(`_base_geo*.yaml`, `combined_tosca_mm_clrf_81_tight{,_r3q}.yaml`). Gen/train scripts:
`scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/` (CPU gen, 4 GPU models).
Report: `plans/report_clrf81_geodesic_pe_2026-06-30.md`.

### `tosca_mm_clrf_v2_84_mmp` — v2 geometry + EXACT mmp PE + saved/model cap split (2026-07-15) — CURRENT

Successor to `tosca_mm_clrf_81_tight`. **84 shapes** (all v2 minus shark0 + horse5/michael5;
validation-gated), **9 levels/shape** (`level_1..7` **plus the two coarsest EXCLUDED levels**
`v870400`, `v435200`), `geodesic_method: **mmp**` (EXACT, was fmm), `attributes: [xyz,
geodesic_center]`, `normalize_from_center: true`. **~7.56 M examples/ring** (ring4 = 84x9x500x20
exactly), 108 GB. mesh_root = `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2`.

**The point of this dataset — generation no longer culls.** Exact ring-size stats over ALL
149,416,400 vertices showed the old tight caps were truncating patches AT GENERATION:
ring2@22 = **9.3 %**, ring4@80 = **7.7 %** (ring3@60 = 0.2 %). True maxima are **59 / 119 / 200**
(with shark0: 60/137/228 — `shark0/level_2` is the global extreme). So:
- `patch_max_neighbors: {2:59, 3:119, 4:200}` = the ABSOLUTE max ⇒ **saved = full ring, 0 culling**
  (verified: on-disk row width == `saved*5+5`, e.g. ring4 = 1005).
- `model_ring_size_mapping: {2:24, 3:48, 4:83}` (~p95) = the tight cap, applied at LOAD time
  **after dropout, before normalization**, `cap_drop_policy: farthest` ⇒ truncates only
  1.7/3.1/~2.8 % and is a reversible model-side choice.
- **A 9-shape SAMPLE under-estimated the max badly (38/81/146)** — always scan all vertices
  (`scripts/tosca/subdivide_mesh/_ring_size_{exact,aggregate}_v2.py`, sparse k-hop reachability,
  verified == per-vertex BFS). The 2 added excluded levels do NOT raise the max (they are finer
  AND smoother: ring-4 max 151/145 vs level_2's 200).

Configs `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/`
(`_base_geo.yaml`, `combined_tosca_mm_clrf_v2_84_mmp.yaml`, `gaussian_sources/`);
model `models/configs/subdivide_mesh/v2_mmp/combined_tosca_mm_clrf_v2_84_mmp_geo_ring4.yaml`
(seq-len 1 CLS + 83); scripts + README `scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/`.
Plan/report: `plans/{plan,report}_clrf_v2_84_mmp_dataset_2026-07-15.md`.

> **Selector gotcha:** the two excluded levels exist in 87/87 shapes but their `ex` INDEX
> varies (14 shapes have 2 excluded levels, 39 have 3, 34 have 4) while the vertex COUNT is
> universal ⇒ selectors MUST list the fully-resolved dir (`cat0/level_ex3_v435200`).
> `make_selectors.py` does this; a bare `level_ex3` token would resolve to the wrong level.

### `tosca_mm_clrf_v2_84_mmp_r1min` — v2_84_mmp + r1_min dropout protection (2026-07-16) — CURRENT

SIBLING of `tosca_mm_clrf_v2_84_mmp` with ONE data change: **`use_r1_min_val: true`**. The
appended `r1_min_val` column lets `SparseContextDropout` protect the closest-visited
(geo-min) neighbour so it is never dropped — matching FM inference (nearest visited first).
Same v2 geometry / 84 shapes / 9 levels / mmp `geodesic_center` PE / caps 59/119/200 saved
→ 16/32/64 model / `geo_center_mode: drop`. Model config `use_r1_min: true` + dropout
`p:0.5, max_dropout_ratio:1.0, p_dropout:1`. Configs
`DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/`, model
`models/configs/subdivide_mesh/v2_mmp_r1min/`, scripts+README
`scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/`.
Plan: `plans/plan_clrf_v2_84_mmp_r1min_2026-07-16.md`. **~7.56 M examples/ring, 108 GB.**

- **r1_min is DROPOUT-ONLY, never a model feature.** `feature_size = examples.shape[1] - 2`
  when `use_r1_min` (subtracts r1_min AND target); `__getitem__` extracts it and passes it
  ONLY to `_pre_norm_transform` (the dropout). Model item stays `(cap, 5)` whether the flag
  is on or off — the flag only toggles whether the dropout USES it (spy-verified all rings).
- **On-disk width +1** (r1_min is ONE scalar per EXAMPLE): ring4 1005 → **1006** (= saved*5 + 6).
- **MMP cost is UNCHANGED** vs v2_84_mmp (r1_min derives from the ring-1 geodesic-from-SOURCE
  already in gt_geodesic). Regeneration was faster only from the per-(shape,level) fan-out.

---

### `sphere_mm_80` - sphere mesh-vertex track (2026-07-16; PATCHES 2026-07-17)

Same `input_type: mesh` + `use_geodesic_neighbors` pipeline over the SPHERE track
(`mesh_root: TrainData/Sphere/mesh_multilevel`; see root CLAUDE.md): 80 noisy unit
spheres x 10 independent pyacvd levels, ANALYTIC great-circle GT, 128 sources/level.
Configs: `DataSets/configs/sphere/mesh_multilevel/` (`_base_geo.yaml`,
`combined_sphere_mm_80.yaml` **GENERATED from the base by
`scripts/sphere_mesh/patches/make_combined_config.py`** — never hand-edit the combined,
`gaussian_sources/spheres_all.txt` = ONE selector for all 80 shapes, fully-resolved
`sphere<i>/level_<N>_v<count>` lines from `scripts/sphere_mesh/make_selectors.py`).
Mirrors `mesh_multilevel_clrf_v2_mmp_r1min` (EXACT **mmp** geodesic_center PE,
`normalize_from_center`, saved/model cap split, `cap_drop_policy: farthest`,
**`use_r1_min_val: true`**).

- **Saved cap** `patch_max_neighbors`/`ring_size_mapping` = the EXACT dataset-wide ring
  maxima **{2:38, 3:71, 4:108}** (r1=14; full scan of all vertices × 800 levels,
  `_validation_summary.json.exact_ring_size_max`) ⇒ saved width = full ring, **0 culling**.
- **Model cap** `model_ring_size_mapping` = **{2:16, 3:34, 4:58}** (~p99.9 of the measured
  VALID-neighbour distribution — `scripts/sphere_mesh/patches/_valid_count_topo.py`, 11.5 M
  patches: valid = `dvert[src,nbr] ≤ dvert[src,pt]`; ring2/3/4 valid mean 9.4/19.4/33.1,
  max 26/52/84). The geo-cap only drops a VALID neighbour when valid_count>cap ⇒ truncates
  ~0.05/0.09/0.12% of patches. Applied at LOAD, AFTER dropout, keeps closest by
  geodesic_center. **Changing it needs NO regeneration** (load-time).
- Row layout with `use_r1_min_val: true`: per-neighbour ENTRY=5 (xyz3+geo_center1+
  source_geo1), trailing=6 (p_features4 + r1_min1 + target1) ⇒ width `cap×5+6` = 196/361/546.
- **~8.0 M examples/ring** (80 × 10 × 500 × 20), **float32** on disk (~35 GB), ONE merged
  `all/gaussian_examples_ring{2,3,4}_n*.npy` (the loader reads exactly one file per ring).
- Models: `models/configs/sphere/mesh_multilevel/combined_sphere_mm_80_geo_ring{3,4}.yaml`.
  Scripts + README: `scripts/sphere_mesh/patches/` (gen) + `scripts/sphere_mesh/train/`.
- Levels are NOT nested and have no bary_map.npz; the geodesic label is exact by construction.
  Plan: `plans/plan_sphere_patches_2026-07-17.md`.

### `sphere_iso_mm_80` - ISOTROPIC sphere track, PROPORTIONAL patches (2026-07-26)

SIBLING of `sphere_mm_80` on the new iso geometry (`TrainData/Sphere/mesh_multilevel_iso/`,
80 force-relaxed spheres x 12 levels incl. coarse 425/212; see GenerateData/CLAUDE.md).
Recipe identical (mmp geodesic_center PE, `use_r1_min_val: true`, `cap_drop_policy:
farthest`, float32, ONE `all/` file per ring) with THREE deltas:
- **PROPORTIONAL allocation (Q29-Q33)**: per-(shape,level) examples ∝ ACTUAL vertex
  count, total EXACTLY 8,000,000/ring (iters 2501@435200 -> 1@212, no floor), via
  per-job `--num_iterations` from `gaussian_sources/proportional_iters.json`.
  **GOTCHA: the config merge is config-wins for numerics** ⇒ the base config sets
  `num_iterations: null` so the CLI value survives.
- **Caps re-derived on iso geometry**: saved 23/45/73 = EXACT ring maxima over all
  960 levels (0 culling; much tighter than noisy 38/71/108 - isotropy shrinks the
  irregular tail); model 16/34/57 = ~p99.9 valid-neighbour (18.9M patches/ring
  sampled; >=99.87% valid kept). Widths cap*5+6 = 121/231/371 (~23 GB total).
- Model configs (`models/configs/sphere/mesh_multilevel_iso/`) set
  **`model.geo_pe_scale: max_neighbors`** (multiplies the geodesic_center PE input
  by the SAVED cap; see models/CLAUDE.md).
Configs: `DataSets/configs/sphere/mesh_multilevel_iso/` (combined GENERATED from the
base). Scripts: `scripts/sphere_mesh/iso/`. Validated end-to-end (dataset + loader +
proportionality PASS). Report: `plans/report_sphere_iso_track_2026-07-25.md`.

### `sphere_iso_mm_80_f64_k4` - FLOAT64 pipeline + V⁴ allocation (2026-07-31)

SIBLING of `sphere_iso_mm_80` (SAME iso geometry root) with three deltas
(plan_sphere_iso_f64_k4_2026-07-31):
- **`dtype: float64`** (see "Pipeline float precision" below): gt `dvert` upgraded to
  f64 IN PLACE for all 100 spheres × 16 levels (`scripts/sphere_mesh/iso/
  upgrade_dvert_f64.py` — analytic recompute from the f64 mesh, verify-before-write,
  atomic, resumable), patch parts stay f64 through `combine_to_all.py --dtype float64`
  (widths cap*5+6 = 121/231/371, ~46 GB), loader emits f64 tensors.
- **`proportional_power: 4`**: examples ∝ V⁴, EXACT with NO floor
  (`compute_proportional_iters.py --power 4 --shapes_range 0-79 --levels_range 1-16`):
  per shape level_1=4687 iters (93.75%), level_2=293, level_3=18, level_4=1, **levels
  5..16 = 0** (in the selector with 0 allocation; the launcher skips them). 320
  non-zero jobs, 7,998,400 examples/ring.
- **Selector fences**: levels 1..16 × `sphere0..79` ONLY — **`sphere80..99` are
  EVAL-ONLY** and MUST NOT enter the selector/allocation.
- **`geo_center_norm_scale: max_neighbors`** (D6, 2026-08-01; see the dedicated
  section below): the geo-PE factor (saved per-ring cap) is applied to the
  `geodesic_center` column at Stage-2 normalization IN FLOAT64 (before any model
  boundary cast); the model configs' `geo_pe_scale: learnable` init resolves to 1.0.
Caps UNCHANGED (saved 23/45/73 / model 16/34/57): only levels 1..4 receive patches
(inside the original 960-level exact scan); coarse levels 13..16 were exact-scanned
anyway (ring maxima ≤ 13/18/22, far under the caps). Configs:
`DataSets/configs/sphere/mesh_multilevel_iso_f64_k4/`; scripts:
`scripts/sphere_mesh/iso_f64_k4/` (README has the full workflow); model configs:
`models/configs/sphere/mesh_multilevel_iso_f64_k4/` (`compute_dtype: float64` full-f64
+ `_f32c` boundary-cast sibling — benchmark: full f64 12.4× slower, boundary FREE).

### `sphere_iso_mm_80_f32_k4` - FLOAT32 control of the dtype experiment (2026-08-01)

Phase-9/D7 CONTROL of `sphere_iso_mm_80_f64_k4`: **the SAME V⁴ training examples**
(the f64_k4 `_parts` re-combined via `combine_to_all.py --dtype float32`, ~23 GB,
spot-verified bitwise == f32-cast of the f64 files) with a config identical except
**`dtype: float32`** — training f32_k4 vs f64_k4-`_f32c` isolates the pipeline
float-precision impact (same examples, same f32 model arithmetic; only
data/normalization/loss precision differs); either vs the iso baseline (∝V)
isolates the V⁴ allocation. Same D6 `geo_center_norm_scale: max_neighbors` (the
×cap simply runs in f32 — the point of the control), caps, selector fences
(spheres 80..99 EVAL-ONLY). Configs `DataSets/configs/sphere/mesh_multilevel_iso_f32_k4/`
(combined GENERATED); model `models/configs/sphere/mesh_multilevel_iso_f32_k4/`;
scripts `scripts/sphere_mesh/iso_f32_k4/`. Validated PASS (f32 on-disk, counts ==
V⁴ allocation, loader caps, 0 NaN/Inf).

### `sphere_iso_log_mm_80_{uniform,k1,k2,k4}` - LOG-ladder allocation-power study (2026-08-05)

FOUR sibling datasets on NEW geometry `TrainData/Sphere/mesh_multilevel_iso_log/`
(100 iso_force_rand spheres × 16 levels LOG-spaced INCLUSIVE between the old
level-7 and level-16 resolutions: 6800, 4502, 2981, 1973, 1306, 865, 573, 379,
251, 166, 110, 73, 48, 32, 21, 14 — ratio ≈1.510; dvert FLOAT64 at build time,
1600/1600 gates PASS). They differ ONLY in the allocation power
(`proportional_power`): examples ∝ **V⁰ (uniform) / V¹ / V² / V⁴**, budget
8M/ring each, EXACT no floor (k2 zeroes levels 12–16, k4 zeroes levels 7–16; k1
and uniform cover every level). Recipe otherwise = `sphere_iso_mm_80_f64_k4`
(dtype float64, mmp geodesic_center PE, `use_r1_min_val: true`, D6
`geo_center_norm_scale: max_neighbors`, `cap_drop_policy: farthest`,
spheres 80..99 EVAL-ONLY) with TWO deltas:
- **`num_sources: 1`** (decision L9): ONE source per generation iteration —
  labels are single-source distances, not min-of-4. Examples/iter is still
  `num_train_points` (20) EXCEPT on levels with V − 1 < 20 (level_16: 13/iter);
  `compute_proportional_iters.py --num_sources 1` accounts for this (per-tag
  `examples` map in the JSON, honored by `check_proportionality.py`).
- **Caps re-derived on the iso_log geometry** (decision L11): saved
  `{2:22, 3:44, 4:72}` = EXACT ring maxima over all 1600 levels (0 culling;
  widths cap×5+6 = 116/226/366); model `{2:17, 3:35, 4:60}` = p99.9 of the
  valid-neighbour distribution (12.9M sampled patches).
On-disk counts EXACTLY match the allocations (uniform 7,988,240 / k1 7,997,200 /
k2 8,000,000 / k4 7,998,400; ~43 GB f64 each). Configs
`DataSets/configs/sphere/mesh_multilevel_iso_log_{variant}/` (combined GENERATED);
models `models/configs/sphere/mesh_multilevel_iso_log/` (**encoder_depth 2**,
`compute_dtype: float32` boundary-cast); scripts + README
`scripts/sphere_mesh/iso_log/`. Validated PASS ×4 (dataset + proportionality).
See `plans/plan_sphere_iso_log16_2026-08-04.md`.

## Pipeline float precision — `dtype` (opt-in, 2026-07-31)

Dataset-config key **`dtype: float32|float64`** (absent ⇒ `float32`, byte-identical;
any other value raises). In `SHARED_CONFIG_KEYS` so it reaches combined sub-datasets.
- **Generation** (`create_tosca_training_patches.py`): math is always f64; the key sets
  the SAVED dtype of the combined per-source file, and is echoed into the merged
  `config.yaml` (+ `proportional_power`) for provenance.
- **Loader** (`GaussianPatchDataset`): `self.dtype_str/np_dtype/torch_dtype`; eager
  cast, lazy per-row cast, `get_item_from_raw`, subset materialization, and the
  geo-cap sort keys all follow the configured dtype. Transforms are dtype-faithful
  (CanonicalRotate target casts to the data dtype; flip masks likewise).
- **Training**: `model.compute_dtype` (see models/CLAUDE.md) — full-f64 model or
  boundary-cast f32 model on f64 data (Trainer `_boundary_cast`; loss/metrics at
  DATA precision). `compute_dtype: float64` on a float32 dataset is REJECTED.
- **Inference**: `GaussianInputBuilder.per_point_nn_distances` follows
  `dataset.np_dtype`; `ModelHandler` doubles the model from the CHECKPOINT-WEIGHT
  dtype BEFORE `load_state_dict` and boundary-casts `predict()` back to the input
  dtype. FM scratch was already float64.
- Tests: `DataSets/tests/test_dtype_flag.py` (incl. bitwise f32 back-compat and a
  denorm round-trip <1e-12 rel in f64 vs ~1e-5 in f32).

### `geo_center_norm_scale` — geo-PE factor in the data path (opt-in, 2026-08-01, D6)

Dataset-config key **`geo_center_norm_scale: float | max_neighbors`** (absent ⇒ 1.0,
byte-identical; `max_neighbors` = the SAVED per-ring cap, same preset semantics as
`model.geo_pe_scale`; in `SHARED_CONFIG_KEYS`; echoed into the merged generation
config for provenance). The loader multiplies the `geodesic_center` column by the
resolved factor at **Stage-2 normalization** (right after the `/= max_dist`), at the
**dataset dtype** — i.e. in float64 on a `dtype: float64` dataset, BEFORE any model
boundary cast — and divides it back out in `_denormalize_results`.
`get_item_from_raw` shares `_normalize_patches`, so FM inference mirrors
automatically. **LOAD-time key: changing it needs NO patch regeneration.**
Model side: `resolve_geo_pe_scale` is dataset-aware — with a dataset factor ≠ 1 the
`max_neighbors`/`learnable` presets resolve the PE scale/init to **1.0** (the factor
already lives in the data; `enc(scale=1)(x·cap) == enc(scale=cap)(x)` exactly), and
an explicit numeric `geo_pe_scale ≠ 1` raises (double-scaling guard). Set on
`sphere_iso_mm_80_f64_k4` (`geo_center_norm_scale: max_neighbors`) so the ×cap runs
in f64 before the `_f32c` boundary cast. Tests:
`DataSets/tests/test_geo_center_norm_scale.py`,
`models/tests/test_geo_center_norm_scale_model.py`.

### `tosca_mm_clrf_v2_84_mmp_r1min` — r1_min dropout protection (2026-07-16)

SIBLING of `tosca_mm_clrf_v2_84_mmp` with ONE change: **`use_r1_min_val: true`**. Appends the
`r1_min_val` column so `SparseContextDropout` protects the closest-visited (geo-min) neighbour
(only neighbours with geo > r1_min are droppable), matching FM inference. **r1_min is used for
the DROPOUT ONLY, never a model feature** — `feature_size` subtracts it, the loader routes it to
`_pre_norm_transform`, model item stays `(cap,5)`; the model `use_r1_min` flag only toggles
whether the dropout USES it. On-disk width +1 (ring4 1005→1006 = saved*5+6). Same 84 shapes / 9
levels / rings 2,3,4 / mmp / caps 59/119/200 saved → 16/32/64 model; dropout p0.5/ratio1.0.
Configs `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/`; model
`models/configs/subdivide_mesh/v2_mmp_r1min/` (`geo_center_mode: drop`); scripts+README
`scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/` (per-(shape,level) fan-out gen).
Plan: `plans/plan_clrf_v2_84_mmp_r1min_2026-07-16.md`.

## Dataset Config Structure

```yaml
dataset_class: GaussianPatchDataset | CombinedGaussianPatchDataset
gaussian_output: "TrainData/…/output"   # where the .ply and geodesic_distance/ live
num_sources: 4                           # sources sampled per training example
num_train_points: 15                     # target Gaussians per source
n_neighbors: 14                          # ring-1 kNN k
adaptive_target_ring: 3
adaptive_target_neighbors: 128
adaptive_k_boost: 22
adaptive_max_mean_cut: 0.00
adaptive_max_steps: 8
use_mahalanobis: false
symmetrize_neighbors: false              # add reverse edges → undirected ring-1 graph (default false)
mahalanobis_candidate_factor: 8          # Euclidean candidate pool = factor × n_neighbors (Maha only)
use_recursive_knn: false                 # opt-in paper KNNᵢ,ₖ (Eq 15); precedence over adaptive
recursive_k: 6                           # fixed small ring-1 k recursively expanded (paper: 6)
recursive_levels: 3                      # depth cap/default; `rings` drives the actual depths
normalize_per_patch: false               # NEW: per-patch spatial scaling disabled
rings: [2, 3]                            # which ring levels to generate patches for
attributes: [xyz]                        # neighbor feature attributes
mask_constant: -5.0                      # sentinel for padded/invalid neighbors
nn_mean: 1                              # global mean NN distance (overridden at load time)
```

---

## GaussianPatchDataset Key API

```python
from DataSets.gaussian_dataset import GaussianPatchDataset, CombinedGaussianPatchDataset

# Load single-surface dataset
ds = GaussianPatchDataset(
    config="DataSets/configs/polynomial/new_data_4_sources/paraboloid_all.yaml",
    ring=3,
    attributes=["xyz", "opacity", "scale", "rotation"],
)

# Each sample: (neighborhood, point_features, valid_mask, target_geodesic)
neighborhood, point_features, valid_mask, target = ds[0]
# neighborhood: (max_neighbors, feature_dim)
# valid_mask: (max_neighbors,) bool — False for padded entries

# Inference-only (no loading patches from disk):
result = ds.get_item_from_raw(neighborhood_raw, point_features_raw, valid_mask_raw)
```

---

## Generating Patches (Typical Workflow)

```bash
# Polynomial (one surface at a time, then combined config loads all)
python DataSets/create_gaussian_training_patches.py \
    --config DataSets/configs/polynomial/new_data_4_sources/paraboloid_all.yaml
python DataSets/create_gaussian_training_patches.py \
    --config DataSets/configs/polynomial/new_data_4_sources/saddle_all.yaml
python DataSets/create_gaussian_training_patches.py \
    --config DataSets/configs/polynomial/new_data_4_sources/hyperbolic_paraboloid_all.yaml

# OR via bash script
bash scripts/polynomial/new_data_4_sources/patches/generate_polynomial_training_patches.sh

# TOSCA (area-weighted source sampling for irregular meshes)
python DataSets/create_tosca_training_patches.py \
    --config DataSets/configs/tosca/subdivide/…
```

---

## TOSCA-Specific: Area-Weighted Source Sampling

TOSCA shapes have irregular mesh density. To avoid over-representing densely tessellated regions, sources are drawn with probability proportional to the barycentric area of their mesh vertex. This is implemented in `create_tosca_training_patches.py`.

---

## Non-Obvious Details

- **`mask_constant` must match between training config and inference**: if a model was trained with `mask_constant: -5.0` but inference uses `-20.0`, the valid mask detection breaks. The constant is stored in the checkpoint's companion YAML.
- **Patches directory layout**: one `.npz` file per source per surface. The `CombinedGaussianPatchDataset` concatenates them during loading with optional per-source weights.
- **`use_r1_min` in dataset config vs model config**: the dataset config controls patch generation; the model training config controls dropout augmentation during training. Both need to be consistent.
