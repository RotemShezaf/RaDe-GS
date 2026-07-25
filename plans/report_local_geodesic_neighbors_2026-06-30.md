# Report — Localized C++ Geodesic Neighbor Solver + Geodesic-Sorted Patches & PE

**Date:** 2026-06-30
**Plan:** [plan_local_geodesic_neighbors_2026-06-30.md](plan_local_geodesic_neighbors_2026-06-30.md)
**Branch:** `feat/geodesic-neighbors` (off `merge-upstream`)
**Status:** DONE (smoke-test scope per Q50). Full 82-shape patch regen + retrain left to the user.

---

## 1. What was built

### Step A — C++ localized geodesic solver (`distance/external/local_geodesic/`)
A standalone, parallel, **single-source-per-vertex** Fast Marching solver with
early termination, plus pybind11 bindings.

- `src/fmm_local.hpp` — the kernel. **Reuses the repo FMM math verbatim**
  (vendored `globals.hpp`/`march.hpp`/`heap.h`): the Kimmel–Sethian per-vertex
  stencil construction (incl. obtuse-angle virtual splitting) is built ONCE and
  shared read-only; per source we run a localized FMM restricted to the
  ring-(R+margin) BFS region with a lazy-deletion heap, terminating once all
  ring-R neighbors are finalized. Per-thread scratch is reset in O(region).
- `src/bindings.cpp` — `compute_ring_geodesics(vertices, faces, ring, margin,
  vertex_subset, n_threads, sort_by_distance)` → CSR dict (`indptr`,
  `neighbor_indices` [global, self-excluded, sorted asc by geodesic],
  `distances` [f32, +Inf if unreachable], `hops` [1..R], `row_vertices`,
  `n_unreachable`).
- `setup.py` / `build.sh` — pure STL + OpenMP, no external deps; `.so` for cp39.
- `README.md` + `tests/` (12 tests).

**Validation (`tests/`, 12 pass):**
- **vs repo full FMM (`fmmdist`): exact match** (rtol 1e-4) on ring-R targets —
  the localization/early-stop is provably correct.
- **vs exact VTP (`vtpdist`):** median ~2.6% on the *coarsest* TOSCA level (the
  inherent first-order FMM error); **ranking Spearman ≈ 0.99** (mean), 0.97 (min)
  — excellent for the sort/cull use.
- **Perf:** 217,600-vertex level, ring-3, all vertices, **~3.6 s on 8 cores**,
  0 unreachable (budget < 15 s @ 16 cores — met).
- Planar/sphere closed-form, CSR invariants, subset==full, thread determinism,
  and the tube **shortcut property** (geodesic ≫ Euclidean across the tube — the
  property that targets the mesh-track shortcut-edge error tail, Q32).

### Step B — pipeline integration (opt-in `use_geodesic_neighbors`, mesh track)
A third per-neighbor distance — **geodesic-from-center** (each vertex its own FMM
source) — distinct from the existing geodesic-from-source label and the
Euclidean-from-center sort key.

- **Wrapper:** `GenerateData/utils/data_generation_utils.py:compute_mesh_geodesic_neighbors`
  → `(ring_nbrs, geo_center)`; ring membership is the **same BFS set** as
  `get_neighborhood_by_ring` (verified), with aligned per-neighbor geodesics.
- **Patch gen** (`DataSets/utils/training_patches_helpers.py`,
  `create_tosca_training_patches.py`): new `geodesic_center` column
  (`[xyz, geodesic_center, source_geo]`); neighbors **sorted & culled by
  geodesic-from-center** (still force-keeping the source-geo-min anchor — Q41/Q43);
  Stage-1 spatial scaling like `euclidean_distances` (no geodesic shift — Q48).
  New args/config keys: `use_geodesic_neighbors`, `geodesic_margin`,
  `geodesic_n_threads`; flag saved into the patch `config.yaml`.
- **Dataset** (`gaussian_dataset.py`): generic 1-dim attribute handling +
  Stage-2 max_dist scaling of `geodesic_center` (Q49); `ATTRIBUTE_DIMS` updated.
- **Transformer** (`models/GaussianPatchTransformer.py`, `models/utils.py`,
  `models/args.py`): new `pos_encoding_type: geodesic_center` (sort by the column
  + `GeodesicScalarEncoding` 1-D sinusoidal PE), and a `sort_by`
  `{euclidean, geodesic, none}` option (auto-`geodesic` for the new PE). The
  `geodesic_center` column is **zeroed before the neighbor encoder** so it drives
  sort + PE ONLY and is never a learned feature (Q46).
- **Inference parity** (`geodesic_propagation/input_builder.py`,
  `utils/model_handler.py`): `_compute_mesh_neighborhoods` calls the same solver,
  builds the same `geodesic_center` column and sort/cull; `build_input` re-aligns
  and passes it to `create_train_example`. The handler infers
  `pos_encoding_type=geodesic_center` + `sort_by=geodesic` + attributes from the
  checkpoint's `geo_center_pos_embed` submodule.

---

## 2. End-to-end smoke (cat7) — all green
- C++ build in `geo_splat`: OK; 12 Step-A tests pass.
- Patch generation (`cat7_smoke.yaml`): 1600 ring-2 + 1600 ring-3 patches with the
  `geodesic_center` column.
- Dataset load: entry `(62, 5)` = xyz(3)+geodesic_center(1)+source_geo(1); ~19
  valid neighbors/patch; column finite + ascending.
- Training (`geodesic_center_smoke.yaml`, 2 epochs): runs; MAE 0.168→0.146;
  checkpoint contains `geo_center_pos_embed` weights (confirms the PE is active).
- FM inference (`create_propagator` + the smoke checkpoint): all 3400 verts
  propagate finite with `geo_center set=True`, `use_geodesic_neighbors=True`,
  attributes `[xyz, geodesic_center]`.
- Pipeline tests (`DataSets/tests/test_geodesic_neighbors.py`): 5 pass.
- Regression: `test_mesh_topology_rings.py` (4) + `local_geodesic/tests` (12) pass;
  legacy `index` PE / `sort_by=euclidean` unchanged.

---

## 3. Key decisions / non-obvious points
- **FMM over exact MMP** (Q1): sliver-robust (MMP hangs on coarse-level slivers)
  and naturally early-terminating; ranking quality (Spearman 0.99) is what matters
  for sorting, and absolute error is the user-accepted speed/accuracy trade.
- **+margin (default 2)** is a propagation *accuracy buffer*: FMM propagates within
  ring-(R+2) but only ring-R distances are returned.
- **geodesic_center is PE/sort-only**, not a model feature — enforced by zeroing the
  column before the encoder (keeps column indices stable, true exclusion).
- **valid/beyond unchanged** (Q43 clarified): the FM-wavefront test
  (`source_geo ≤ p_u`) is untouched; only the over-cap cull ranks by geodesic.
- **Strictly opt-in**: absent `use_geodesic_neighbors` ⇒ byte-identical behavior on
  all existing tracks.

---

## 4. Follow-ups (left to the user)
1. **Regenerate patches** for the full 82-shape mesh dataset with
   `use_geodesic_neighbors: true` + `attributes: [xyz, geodesic_center]`
   (parallel per-shape srun; mirror `mesh_multilevel/generate_patches_parallel.sh`).
2. **Train** the full model with `pos_encoding_type: geodesic_center`
   (mirror `combined_tosca_mesh_multilevel_none_ring3.yaml`).
3. **Eval** vs the baseline (Euclidean-sort / `none`/`index` PE), specifically on
   the shortcut-edge error tail (`report_mesh_outlier_analysis_2026-06-25.md`).
4. Handle any `+Inf` geodesic_center (unreachable) if a future mesh produces them
   (0 observed on the cascade-ladder-rf dataset).

---

## 5. Files
**New:** `distance/external/local_geodesic/{src/fmm_local.hpp, src/bindings.cpp,
setup.py, build.sh, README.md, tests/*}`,
`DataSets/configs/tosca/subdivide_mesh/geodesic_neighbors/{cat7_smoke.yaml,
cat7_smoke_sources.txt}`, `models/configs/subdivide_mesh/geodesic_center_smoke.yaml`,
`DataSets/tests/test_geodesic_neighbors.py`, this report + the plan.

**Modified:** `GenerateData/utils/data_generation_utils.py`,
`DataSets/utils/training_patches_helpers.py`, `DataSets/create_tosca_training_patches.py`,
`DataSets/gaussian_dataset.py`, `models/GaussianPatchTransformer.py`, `models/utils.py`,
`models/args.py`, `models/train_gaussian_patch_transformer.py`,
`geodesic_propagation/input_builder.py`, `geodesic_propagation/utils/model_handler.py`.
