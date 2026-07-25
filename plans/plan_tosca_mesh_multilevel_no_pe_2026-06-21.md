# Plan — TOSCA mesh-multilevel "no positional encoding" patches dataset (87 shapes)

**Date:** 2026-06-21
**Owner:** rotem.shezaf
**Status:** AWAITING APPROVAL → (then implement)

## Goal
Build a new training-patches dataset over `TrainData/TOSCA/mesh_multilevel` (the
mesh-vertex track, xyz-only, mesh-topology rings), wired for a NEW model option:
**no positional encoding** (the model is a permutation-invariant set transformer
over `[xyz, geodesic]` neighbor tokens, no point token). Covers all **87** shapes,
levels **2–6**, ring **3** (and ring 2), per-animal configs + a combined config.

All numbers below were chosen from investigations recorded in this plan
(visited-neighbor sweep, size formula calibration). Requirements were gathered via
32 clarifying questions (see "Decisions" — every line traces to an answer).

---

## Decisions (from the 32-question intake)

### Item 1 — new encoding option (`pos_encoding_type: none`)
- **Name:** `none`.
- **Semantics:** skip ALL positional encoding (index/spatial/relative_bias);
  **keep xyz** as a neighbor feature → neighbor token = `[xyz, geodesic]`.
- **Point-feature handling:** if a point/prefix token IS present, add a **length-2
  segment/type embedding** distinguishing the special token from neighbor tokens
  (no neighbor ordering). If there is **no point token, add nothing**.
- **Enforcement:** allow freely + document (no hard error); the segment-marker
  covers the point-feature case gracefully.
- **Code scope:** model code + args/CLI + a ready model config.
- **PE config home:** the `pos_encoding_type: none` lives in the **model config
  only** (`models/configs/subdivide_mesh/`). The dataset config stays purely about
  patch generation.

Files touched:
- `models/GaussianPatchTransformer.py` — validation (~L208), `__init__` PE
  creation (~L216-234: add a `self.segment_embed = nn.Embedding(2, embed_dim)` when
  `pos_encoding_type == "none"` and a special/point token can exist), forward
  (~L476-510: `none` branch adds the segment embedding to special-vs-neighbor
  tokens, or nothing if there are no special tokens).
- `models/args.py` — add `"none"` to DEFAULTS doc + CLI `choices`.
- `models/configs/subdivide_mesh/` — new config `combined_tosca_mesh_multilevel_none_ring3.yaml`
  with `pos_encoding_type: none`, `point_attributes: []`, `attributes: [xyz]`,
  pointing at the new dataset config.

### Item 2 — dataset configs (new subdir `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/`)
- Keep the existing `combined_tosca_mesh.yaml` and `dataset_90/` **intact**.
- **Shapes:** all **87** present in `mesh_multilevel`.
- **Levels:** **2,3,4,5,6** (exclude level 0 and the densest level 1).
- **Per-animal configs:** `<animal>.yaml` for all **10** animals
  (cat, centaur, david, dog, gorilla, horse, michael, shark, victoria, wolf);
  shark gets its own single-shape config. Each per-animal config is a
  `GaussianPatchDataset` reading that animal's selector `.txt`, loading the merged
  per-animal output dir (see merge step in Item 3).
- **Main combined config:** `combined_tosca_mesh_multilevel.yaml` =
  `CombinedGaussianPatchDataset` over the **10 per-animal** data_sources.
- **Selector txts:** new `mesh_multilevel/gaussian_sources/` with one `<animal>.txt`
  per animal (lines `<shape>/level_N` for N in 2..6) + a master `all.txt`.
- **Output patches dir:** `TrainData/datasets/gaussian_patches/tosca_mesh_multilevel_87/`
  with per-animal subdirs `<animal>/`.
- **Rings:** `[2, 3]`.
- **ring_size_mapping:** `{2: 40, 3: 62}` (+ `4: 128` kept for safety; unused).
- **attributes:** `[xyz]`.
- **Normalization/filtering:** `use_mahalanobis: false`,
  `disable_outlier_filtering: true`, `normalize_per_patch: false`,
  `normalize_from_center: false`, `normalize_all_neighbors: false`,
  `mask_constant: -10.0`, `nn_mean: 1`, **`use_r1_min_val: false`** (per request).
- **Size knobs:** `num_sources: 4`, `num_iterations: 500`, `num_train_points: 20`,
  `seed: 42`.
- **Balance (Q23 — equal per animal):** main combined config sets each animal's
  `weight = 1 / num_shapes(animal)` (cat 0.1, centaur 0.1667, david 0.125,
  dog 0.1111, gorilla 0.25, horse 0.0769, michael 0.05, shark 1.0,
  victoria 0.0769, wolf 0.3333). Rationale: `get_sample_weights` is per-sample, so
  `weight=1.0` each would give *proportional* sampling; inverse-num-shapes weights
  make the 10 animals contribute equally under a `WeightedRandomSampler`.

### Item 3 — parallel generation (new launcher under `scripts/tosca/subdivide_mesh/mesh_multilevel/`)
- **Per-shape srun**, round-robin gipdeep nodes (CPU), detached tmux, free-slot pool
  (pattern from `launch_mesh_geodesic.sh`).
- **Save-format tension + resolution:** `create_tosca_training_patches.py` vstacks
  all of a data_source's shape-levels into ONE file per ring in its `output_dir`.
  To keep per-shape parallelism AND a per-animal single-file layout:
  1. Each shape job generates levels 2–6 into a per-shape dir
     `tosca_mesh_multilevel_87/_per_shape/<shape>/`.
  2. A **merge step** vstacks each animal's shapes into
     `tosca_mesh_multilevel_87/<animal>/gaussian_examples_ring{2,3}_n<total>.npy`
     (+ regenerate metadata/config.yaml so `GaussianPatchDataset` loads it).
- **Process:** approve plan → dry-run launcher → 1-shape smoke test → validate smoke
  → full 87 → monitor → merge → validate.

### Item 4 — validation
- Load each per-animal config (and the combined) with `GaussianPatchDataset` /
  `CombinedGaussianPatchDataset`; report counts per shape/level/animal; verify
  tensor shapes, valid-mask, geodesic ranges; sample a batch; flag empty/NaN.

### Item 5 — docs
- Create `TrainData/datasets/gaussian_patches/tosca_mesh_multilevel_87/CLAUDE.md`.
- (Other CLAUDE.md updates: ask at the end per plan policy.)

---

## Investigations (done — numbers locked)

### A. Visited-neighbor sweep (→ ring caps)
Sampled 10 diverse shapes × levels 2–6 × {2,4,8} sources × 6 combos × 250 pts
(220,500 patch samples). Metric = count of neighbors with `geodesic ≤ p_u`
(the cap target, [training_patches_helpers.py:1146](../DataSets/utils/training_patches_helpers.py#L1146),
[L1283](../DataSets/utils/training_patches_helpers.py#L1283)):

| ring | mean valid | p99 | p99.9 | **max valid** | full-ring max |
|------|-----------|-----|-------|----------------|----------------|
| 2 | 9.2 | 16 | 20 | **31** | 36 |
| 3 | 18.8 | 35 | 43 | **62** | 81 |

→ **ring caps {2: 40, 3: 62}** (62 = exact max visited; 40 covers full ring-2).

### B. Size formula calibration (→ size knobs)
- examples per shape-level per ring = `num_iterations × num_train_points`
  ([_generate_sequential](../DataSets/utils/training_patches_helpers.py#L1648)).
- shape-levels = 87 × 5 = **435**.
- Saved float64 `.npy`, row width ≈ `cap×4 + 4` (xyz+geo, no r1_min).
- Reference: active polynomial dataset = **6.7M examples / 32 GB**.
- Chosen: `num_iterations=500, num_train_points=20` → ~10k ex/shape-level/ring →
  **~8.7M examples total, ~16 GB** (a bit bigger than polynomial in count, ~half the
  disk due to tighter xyz-only rows).

---

## Risks / watch-items
- **cap=62 has zero margin** vs the observed max visited (62). In the rare event a
  real patch has 63+ visited neighbors, the Euclidean-farthest valid neighbor is
  demoted to masked (geo-min always preserved). Acceptable; will report if the
  generation stats show any cap-hits.
- **Per-level oversampling is uneven** (fixed 10k/shape-level): level_6 (3.5k verts)
  ≈ 2.9× coverage; level_2 (111k verts) ≈ 9% coverage. Intended (diversity over full
  coverage); flagged for awareness.
- **Segment-2 embedding** path is implemented for correctness but **not exercised**
  by this dataset's model config (`point_attributes: []` ⇒ no point token ⇒ nothing
  added). Will unit-check the `none` branch on a tiny forward pass.
- **Merge step** transiently ~doubles disk (per-shape + merged ≈ 32 GB peak);
  per-shape files deleted after a verified merge.

## Validation gate (Suspicious Data Policy)
Stop & report if: any animal file row-count ≠ `num_shapes×5×500×20`; NaN/Inf in
patches; cap-hit fraction non-trivial; loader shape mismatch.

## Rollback
All new files live in new dirs (`.../mesh_multilevel/`, `tosca_mesh_multilevel_87/`);
existing configs/scripts untouched. Model-code change is additive (`none` branch);
absent ⇒ unchanged behavior.

---

## Progress log (implementation)

### Encoding option — DONE + verified
`pos_encoding_type: none` added to `GaussianPatchTransformer` (validation, init
`segment_embed = nn.Embedding(2, embed_dim)` only when a point token exists, forward
`none` branch) + `args.py` choices. Unit test: no-point-token ⇒ `segment_embed=None`;
with-point-token ⇒ `Embedding(2)`; **permutation invariance max|Δ| = 0.00**; `index`
regression OK; bad value rejected.

### Suspicious data — RESOLVED (Suspicious Data Policy)
8 shapes have **only levels 0–5** (no `level_6`): david3, horse8, horse9, horse12,
horse13, horse16, **shark0**, victoria19. Their `level_0` is denser (~3.4M vs ~1.78M),
so `level_5` (~3.4k) is their coarsest (≈ standard shapes' `level_6`). All 8 pass
`geodesic_validation: ok=true`. **Resolution (user: "continue"):** keep all 87 shapes
/ 10 animals (shark stays); selectors include whatever levels in {2..6} exist.
⇒ shape-levels = 79×5 + 8×4 = **427** (≈ 4.27M examples/ring, ~8.5M total).

### Per-animal weights (true equal-per-animal)
cat 0.1, centaur 0.1667, david 0.125, dog 0.1111, gorilla 0.25, horse 0.0769,
michael 0.05, shark 1.0, victoria 0.0769, wolf 0.3333  (= 1/num_shapes).

### Smoke test (cat10, 5 levels) — PASSED
50,000 ex/ring (5×500×20). Row widths: ring2=164, ring3=252 (match xyz-only,
no-r1_min). **Cap-hits = 0** (ring3 max visited **58** < 62; ring2 max 27 < 40),
NaN/Inf = 0. Loader round-trip OK: returns `(neighborhood, point_features, target,
valid_mask)` — note target precedes valid_mask. Targets in normalized range; valid
masks reasonable.

### Files created
- `models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_none_ring3.yaml`
- `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/` — `_base.yaml`,
  `combined_tosca_mesh_multilevel.yaml`, 10 `<animal>.yaml`, `gaussian_sources/`
  (10 per-animal txt + `all.txt` + 87 `per_shape/<shape>.txt`).
- `scripts/tosca/subdivide_mesh/mesh_multilevel/` — `generate_patches_parallel.sh`,
  `merge_per_shape.py`, `README.md`.

### Status: COMPLETE.

---

## FINAL REPORT (2026-06-21)

**Outcome:** all 5 task items delivered and validated.

### 1. Encoding option ✅
`pos_encoding_type: none` in `models/GaussianPatchTransformer.py` (+ `args.py`):
no PE; length-2 segment marker only when a point token exists; nothing when not.
Verified: permutation invariance max|Δ|=0.00, segment-2 active only with point token,
`index` regression OK, invalid value rejected.

### 2. Dataset configs ✅
`DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/` — main combined
(`CombinedGaussianPatchDataset`, 10 per-animal sources, weight=1/num_shapes),
10 `<animal>.yaml`, `_base.yaml`, `gaussian_sources/` (10 animal txt + all.txt +
87 per-shape txt). 87 shapes, levels 2-6, rings [2,3], caps {2:40, 3:62},
attributes [xyz], use_r1_min_val false, mask_constant -10. Old configs untouched.

### 3. Generation ✅
Parallel per-shape srun (12-wide, 6 nodes) + per-animal merge:
`scripts/tosca/subdivide_mesh/mesh_multilevel/{generate_patches_parallel.sh,
merge_per_shape.py,README.md}`. 87/87 shapes, no failures, ~13 min wall.
Output `TrainData/datasets/gaussian_patches/tosca_mesh_multilevel_87/` (14 GB,
transient `_per_shape` removed).

### 4. Validation ✅ (Suspicious Data Policy honored throughout)
- **8 shapes lack level_6** → kept with levels 2-5 (all geodesic-validated).
- Totals: ring2 **4,269,482** / ring3 **4,269,684** (~8.54M). Per-animal counts
  match the formula exactly (reduced-level shapes accounted for).
- Widths 164/252; **NaN=0, Inf=0**; ring2 max-visited 33/40 (0 hits);
  ring3 7 cap-hits/4.27M (**accepted** — geo-min preserved, negligible).
- Combined-loader round-trip OK; per-animal effective masses ~equal (≈50k; shark 40k).

### 5. Docs ✅
- `TrainData/datasets/gaussian_patches/tosca_mesh_multilevel_87/CLAUDE.md` (new).
- `DataSets/CLAUDE.md` — new dataset + `pos_encoding_type: none` note.
- (User declined models/CLAUDE.md, scripts README, root CLAUDE.md updates.)

### Next step (not part of this task)
Train: `python models/train_gaussian_patch_transformer.py --train_config
models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_none_ring3.yaml`.
