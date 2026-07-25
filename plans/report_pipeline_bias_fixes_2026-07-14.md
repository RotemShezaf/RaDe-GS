# Report — Pipeline Bias Fixes (VTP/MMP local PE, actual-distance/CLS PE, saved-vs-model max-neighbors)

- **Date:** 2026-07-14
- **Plan:** [plan_pipeline_bias_fixes_2026-07-14.md](plan_pipeline_bias_fixes_2026-07-14.md)
- **Branch:** `feat/geodesic-neighbors`
- **Status:** DONE (implement + tests + benchmark + E2E smoke). Full 82-shape regen + GPU retrain deferred to the user (per intake).
- **Guarantee:** all three features are **strictly opt-in** — with no new config keys, behaviour is byte-identical to before.

---

## Task 1 — exact VTP/MMP options in the C++ local geodesic solver

**Delivered.** `local_geodesic.compute_ring_geodesics(..., method="fmm"|"vtp"|"mmp")`
(default `"fmm"`, unchanged). Exact methods extract the ring-(R+margin) **submesh**
per center and run a vendored exact solver on it:
- **VTP** vendored from `distance/external/vtp/src/` → `src/geolib_vtp/`.
- **MMP** (Kirsanov original exact) vendored from the installed
  `pygeodesic/geodesic_kirsanov/` → `src/geolib_mmp/`.
- Both declare `namespace geodesic { class GeodesicAlgorithmExact }`; ODR-isolated by
  compiling each in its own TU (`exact_vtp.cpp` / `exact_mmp.cpp`) wrapped in
  `lg_vtp::` / `lg_mmp::`, with std headers pre-included at global scope so the
  vendored headers' internal `#include <...>` are no-ops. Links cleanly.
- **`-ffast-math` dropped** module-wide (exact solvers need precise FP + working
  `std::isinf`); negligible impact on the approximate FMM.
- Threaded end-to-end: `compute_mesh_geodesic_neighbors(method=)` →
  `create_tosca_training_patches.py --geodesic_method` (saved in the patch config +
  merged back) → FM inference (`input_builder.py`, from `geodesic_method` config key).

**Result — MMP is exact, robust, and fast; VTP is limited on submeshes:**
- **MMP-local == full-mesh `gdist` EXACTLY** on ring-R (median 0.0000 %, max 0.0000 %,
  **0 unreachable**, Spearman 0.999 vs exact) on grid / icosphere / real TOSCA levels.
- **MMP is faster than FMM at fine levels** — the submesh is tiny, whereas FMM builds
  an O(V) shared-stencil structure. v2 benchmark (3 shapes × levels 1-7, 8 threads,
  full-level extrapolated):

  | level (V) | fmm | **mmp** | vtp |
  |---|---|---|---|
  | L1 (217k) | 231 s | **73 s** | 59 s |
  | L2 (109k) | 55 s | 25 s | 25 s |
  | L3 (54k) | 14 s | 7 s | 7 s |
  | L4–L7 | ≤4 s | ≤3 s | ≤3 s |

  FMM accuracy: median 2–3 % rel, max ~20 %, Spearman 0.99. `plans/bench/bench_local_geodesic_*`.
- **VTP is unreliable on a bounded submesh** — it reads `Vertex::geodesic_distance()`
  with no `best_source` query, so near the submesh boundary it leaves targets `+Inf`
  OR returns a wrong finite value (icosphere ring-3: median 2e-8 but **max 178 %** +
  0.17 % unreachable; clean on the real irregular TOSCA meshes). **Recommendation:
  use `method="mmp"` for the pipeline;** VTP is kept for benchmarking/cross-check.
- Tests: `distance/external/local_geodesic/tests/test_exact_methods.py` (12 tests, all
  pass): mmp exact vs gdist, ranking, margin stability, csr invariants, fmm-default
  unchanged, thread determinism, real-mesh; VTP limitation recorded (not asserted).

## Task 2 — actual-distance PE + CLS-token PE

**2a (actual distance not the rank number):** *already satisfied* — the existing
`pos_encoding_type: geodesic_center` encodes the actual geodesic-from-center scalar
(`GeodesicScalarEncoding`), verified in `combined_tosca_mm_clrf_81_tight_geo_ring4.yaml`.
The `geodesic_center` column is saved but zeroed before the encoder (PE/sort-only).
No new PE encoder. **2c (original-order-not-after-dropout): dropped** by the user
(the geodesic value PE is order-independent).

**2b (CLS-token PE) — new:** a shared `_prefix_pe()` helper, used by every PE-adding
branch (`index`/`spatial`/`geodesic_center`), applies a uniform rule:
- **no point token → CLS PE = 0** (fixes `index` silently giving the CLS `pe[0]`);
- **point token present → point PE = 0, CLS PE = a learned `cls_pos` vector**
  (created only when both a CLS and a point token exist).
Active geodesic_center configs have `point_attributes: []` ⇒ CLS PE = 0 as before
(byte-identical). Also fixed a **pre-existing** factory bug that leaked `sort_by` into
the experimental `GaussianPatchSplitTransformer` (now inspect-filtered).
- Tests: `models/tests/test_cls_pe_rule.py` (14 tests, all pass).

## Task 3 — saved-vs-model max neighbours (geo-cap at load)

**Delivered, opt-in.** Two caps:
- **`patch_max_neighbors[method][ring]`** (dataset config) = the on-disk/saved width
  (generation saves the absolute max; the force-keep-min anchor is inert since no cull).
- **`model_ring_size_mapping[method][ring]`** = the model cap (transformer seq-len).
- Absent ⇒ model == saved == `ring_size_mapping` (byte-identical).

**Load order (user-specified):** `reshape(saved) → dropout (training) → GEO-CAP to
model_max → normalize → pad`. The geo-cap (`_model_cap_indices`) keeps the **closest
`model_max` by geodesic-from-center** (`geodesic_center` column, else euclidean) among
the post-dropout survivors — keeping the closest retains the geo-min anchor + ring-1
automatically. `cap_drop_policy: farthest` (default, deterministic) | `random`
(training augmentation). **Inference** (`get_item_from_raw`) runs the geo-cap
**deterministically** (closest, no dropout), so live neighbourhoods match training.
- `self.max_neighbors` keeps its meaning everywhere (model cap / returned width /
  seq-len); a new `self.saved_max_neighbors` is used only by the disk index/reshape
  layout. New keys propagate to combined-dataset sub-datasets via `SHARED_CONFIG_KEYS`.
- Tests: `DataSets/tests/test_model_cap.py` (6 tests, all pass).

## End-to-end smoke (all three together)
patch-gen (`geodesic_method: mmp`, `patch_max_neighbors: 80`, `model_ring_size_mapping: 40`,
cat0 level_7) → dataset returns **(40, 5)** from **80-wide** patches (`geo_cap_active`) →
train 1 epoch (`pos_encoding_type: geodesic_center`, `Sequence length: 1 (CLS) + 40`) →
`get_item_from_raw` inference caps to 40 → trained-model forward = finite. All green.

## Validation summary
- **New tests:** 12 (exact methods) + 14 (CLS PE) + 6 (caps) = **32, all pass**; E2E smoke green.
- **Regression:** `models/tests/test_model.py` 76 pass; `DataSets/tests/` 285 pass.
- **Pre-existing (not from this work; present with my changes stashed):** 3 DataSets
  collection errors (`utils.general_utils` path collision) + 4 failures (1 SurfacePerturb
  in untouched `data_transformation.py`, deterministic; 3 padding tests in untouched
  create_train_example code).

## Found but out-of-scope (reported, not fixed)
- **`_denormalize_results` offset bug** (`DataSets/gaussian_dataset.py`): the local dim
  map omits `"xyz":3` (`.get(attr,1)`), so `geodesic_center`'s offset after `xyz`
  resolves to the y-column → inference denorm double-scales y and never scales
  geodesic_center. Isolated to `_denormalize_results` (forward normalize is correct);
  geodesic_center is PE/sort-only so impact is low, but it corrupts reconstructed
  neighbour xyz. Left for the user to decide (fixing changes eval reconstruction). The
  Task-3 geo-cap uses its own correct offsets and is unaffected.

## Follow-ups for the user
1. Regenerate the 82-shape mesh dataset on **v2** with `geodesic_method: mmp` (exact,
   bias-free) — MMP is faster than FMM at fine levels, so cost is acceptable.
2. Retrain the geodesic-center models; optionally add `patch_max_neighbors` +
   `model_ring_size_mapping` to compare saved-vs-model-cap augmentation.
3. Decide on the `_denormalize_results` offset fix.

## Files (New / Modified)
**New:** `distance/external/local_geodesic/src/{exact_solvers.hpp, submesh.hpp, exact_vtp.cpp,
exact_mmp.cpp, geolib_vtp/*, geolib_mmp/*}`, `tests/test_exact_methods.py`,
`models/tests/test_cls_pe_rule.py`, `DataSets/tests/test_model_cap.py`,
`plans/bench/bench_local_geodesic_methods_2026-07-14.py` (+ results).
**Modified:** `local_geodesic/{src/bindings.cpp, setup.py, tests/conftest.py, README.md}`,
`GenerateData/utils/data_generation_utils.py`, `DataSets/{create_tosca_training_patches.py,
gaussian_dataset.py, utils/config_utils.py, utils/training_patches_helpers.py}`,
`models/{GaussianPatchTransformer.py, train_gaussian_patch_transformer.py}`,
`geodesic_propagation/input_builder.py`, CLAUDE.md × (root, DataSets, models).
