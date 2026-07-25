# Plan — Localized C++ Geodesic Neighbor Solver + Geodesic-Sorted Patches & PE

**Date:** 2026-06-30
**Author:** Claude + rotem
**Status:** DONE 2026-06-30 — implemented + smoke-tested end-to-end (cat7). See
[report_local_geodesic_neighbors_2026-06-30.md](report_local_geodesic_neighbors_2026-06-30.md).
Full 82-shape patch regen + retrain left to the user (Q50).
**Scope:** Mesh-vertex track only (`input_type: mesh`). Strictly opt-in; absent keys ⇒ unchanged behavior.

**Files primarily touched / created:**
- NEW `distance/external/local_geodesic/` — C++ FMM kernel + pybind11 bindings + build + tests
- [GenerateData/utils/data_generation_utils.py](../GenerateData/utils/data_generation_utils.py) — geodesic neighbor wrapper
- [DataSets/utils/training_patches_helpers.py](../DataSets/utils/training_patches_helpers.py) — sort/cull by geodesic, `geodesic_center` column, normalization
- [DataSets/create_tosca_training_patches.py](../DataSets/create_tosca_training_patches.py) — call the solver in `process_single_mesh_level`
- [DataSets/gaussian_dataset.py](../DataSets/gaussian_dataset.py) — `_calculate_feature_indices` for the new column
- [geodesic_propagation/input_builder.py](../geodesic_propagation/input_builder.py) — mirror in `_compute_mesh_neighborhoods` (train/infer parity)
- [models/utils.py](../models/utils.py) — `ATTRIBUTE_DIMS["geodesic_center"]=1`, 1-D sinusoidal PE
- [models/GaussianPatchTransformer.py](../models/GaussianPatchTransformer.py) — `pos_encoding_type: geodesic_center`, `sort_by` option
- [models/args.py](../models/args.py) — config plumbing
- configs under `DataSets/configs/.../subdivide_mesh/` and `models/configs/subdivide_mesh/` (new opt-in variants)

---

## 1. Goal

Three steps from the user's brief:

- **Step A** — A C++ function that, for each mesh vertex, runs a **single-source FMM from that vertex**, **terminating early** once all topological **ring-R neighbors are finalized** (propagating within the **ring-(R+2)** region as an accuracy buffer; may extend to +3 if a target isn't finalized). It must **not copy the mesh** (one shared read-only mesh + per-thread scratch), be **OpenMP-parallel**, and be **fast for ≤200k vertices**. Output per vertex: geodesic distance to its ring-R neighbors. **pybind11** Python bindings. Fully tested + documented.
- **Step B** — Route the mesh-track "get all ring neighbors" through the new binding; expose **geodesic-from-center** as an optional per-neighbor attribute; **sort & cull neighbors by geodesic** (not Euclidean); add a new transformer **positional encoding** (`geodesic_center`) that leverages it.
- **Step C** — 50 questions (done), this plan, then implement + final report + docs.

### Architectural framing — THREE distances now coexist
1. **geodesic-from-source → neighbor** — the existing label context (always the last patch column). **Unchanged.**
2. **Euclidean-from-center → neighbor** — current sort/cull key (patch-gen + model re-sort). **Being replaced** by #3 on the mesh track.
3. **geodesic-from-center → neighbor** — NEW. Each vertex is its own FMM source. Drives sorting, culling, and the new PE. Stored as a new column `geodesic_center`.

---

## 2. Decisions (confirmed with user 2026-06-30 — 50 questions)

### Step A — C++ solver
| # | Decision | Choice |
|---|----------|--------|
| 1 | Algorithm | **FMM** (Eikonal; sliver-robust; natural early-stop) |
| 2 | Library | **Extend repo FMM math, standalone module**; quick-test it's accurate enough for sorting |
| 3 | Accuracy vs speed | **Speed** (≈1% error fine for sort/cull/PE) |
| 4 | Binding | **pybind11** |
| 5 | Reuse style | **Standalone** (copy math; don't touch `distance/external/fmm`) |
| 6 | Precision | **f64 in, f32 out** |
| 7 | "ring+2" | **R+2 propagation region** (ring=3 ⇒ FMM over ring-5); may use +3 if needed |
| 8 | Ring arg | **= patch ring R**; +2 margin added internally |
| 9 | "visited" | **finalized/settled** |
| 10 | BFS rings | **computed in C++** (also replaces the slow Python dict-comprehension) |
| 11 | Returned set | **ring-R only** (ring+2 distances NOT returned) |
| 12 | Boundary finalize | **OK to touch a few extra verts** to finalize ring-R |
| 13 | Output container | **CSR** (`indptr`, `neighbor_indices`, `distances`, `hops`) |
| 14 | Index space | **global** vertex ids |
| 15 | Sort | **pre-sorted ascending by geodesic in C++** |
| 16 | Self | **excluded** |
| 17 | Hop id | **emit per-neighbor hop/ring id (1..R)** |
| 18 | Parallel | **OpenMP** |
| 19 | Perf budget | **< 15 s for 200k verts (ring-3) on ~16 cores** |
| 20 | "No mesh copy" | **shared read-only mesh + per-thread scratch** (generation-stamped buffers, O(\|region\|) reset) |
| 21 | Threads | **expose `n_threads`** (default all cores) |
| 22 | Subset | **support `vertex_subset` + full mesh** |
| 23 | Location | **`distance/external/local_geodesic/`** |
| 24 | Import name | **`local_geodesic`** |
| 25 | Build | **`setup.py build_ext --inplace` + `build.sh` + checked-in `.so`** |
| 26 | Python | **3.9 / `geo_splat` only** |
| 27 | Deps | **env Eigen/CGAL; prefer pure STL** (FMM needs no external lib) |
| 28 | Ref + tol | **validate vs in-repo VTP; FMM ≤ 2% rel (median ≪ 1%)** |
| 29 | Boundaries | **handle open holes natively** |
| 30 | Sliver guard | **N/A (FMM)** |
| 31 | Unreachable target | **leave Inf** (rare; BFS guarantees reachability) |
| 32 | Shortcut tail | **explicit goal/metric** — validate the fix vs `report_mesh_outlier_analysis_2026-06-25.md` |

### Step B — pipeline + transformer
| # | Decision | Choice |
|---|----------|--------|
| 33 | Test meshes | **synthetic (grid/sphere) + real TOSCA levels** (small + ~108k/217k) |
| 34 | Test location | **module `tests/` + `DataSets/tests/`** (pytest) |
| 35 | Integration | **opt-in flag `use_geodesic_neighbors`, default off** |
| 36 | Scope | **mesh track only** (`input_type: mesh`) |
| 37 | Quantity | **geodesic-from-center** (each vertex = its own source) |
| 38 | Membership | **BFS ring-R defines membership; geodesic re-ranks/culls** |
| 39 | Inference | **mirror in `input_builder._compute_mesh_neighborhoods`** (required) |
| 40 | Sort key | **geodesic-from-center** (ascending) |
| 41 | Cull | **keep K-closest by geodesic-from-center**; force-keep source-geo-min anchor |
| 42 | ring-priority | **geodesic only** for sort + removal |
| 43 | valid/beyond | **RESOLVED**: keep the FM-wavefront test (`source_geodesic ≤ p_u`) unchanged; when culling the farthest *valid* neighbors over the cap, rank by **center-geodesic** (= §5, Q41) |
| 44 | PE name | **`geodesic_center`** |
| 45 | PE method | **sort by geodesic + sinusoidal encoding of the geodesic value** |
| 46/47 | `sort_by` + feature | **add `sort_by {euclidean,geodesic,none}`; new PE ⇒ geodesic; geodesic_center used for PE/sort ONLY, NOT a model input feature** |
| 48 | Stage-1 norm | **like `euclidean_distances`**: spatial scale (÷ mean edge length × nn_mean), **no geodesic shift** |
| 49 | Stage-2 norm | **(default)** same as other distance columns; add to `ATTRIBUTE_DIMS` |
| 50 | Done bar | **(default)** C++ + tests + opt-in wiring + smoke-test on ONE shape (cat7); full 82-shape regen + retrain left to user; **new branch** |

---

## 3. Step A — C++ FMM solver design

### 3.1 Python API
```python
import local_geodesic
out = local_geodesic.compute_ring_geodesics(
    vertices,            # (V,3) float64
    faces,               # (F,3) int32/int64
    ring=3,              # patch ring R; finalizes ring-R, propagates ring-(R+2)
    margin=2,            # extra rings; auto-extend to 3 if a ring-R target isn't finalized
    vertex_subset=None,  # optional (M,) int array; None ⇒ all V
    n_threads=-1,        # -1 ⇒ all cores
    sort_by_distance=True,
)
# CSR result (ring-R neighbors only, self excluded, sorted asc by geodesic):
#   out.indptr            (rows+1,) int64
#   out.neighbor_indices  (nnz,)   int64  — GLOBAL vertex ids
#   out.distances         (nnz,)   float32
#   out.hops              (nnz,)   int16  — ring/hop id 1..R
#   out.row_vertices      (rows,)  int64  — row→vertex (identity when full mesh)
```

### 3.2 Shared read-only mesh (built once, no per-vertex copy)
- CSR **1-ring adjacency** (from faces; both directions).
- **Vertex→incident-faces** CSR (for the Eikonal triangle updates).
- Vertex positions (f64).

### 3.3 Per-source kernel (parallel over rows via `#pragma omp parallel for`)
1. **Local BFS** from source `v` over 1-ring adjacency to depth `R+margin`; record `hop[u]`. Region = all `u` with `hop ≤ R+margin`. Return-set = `hop ≤ R`.
2. **FMM (Dijkstra-like min-heap)** restricted to the region:
   - `dist[v]=0`; relax only vertices in-region.
   - Pop min → finalize; for each incident triangle, update the opposite vertex with the Kimmel–Sethian 2-D Eikonal update (planar-unfold; obtuse handled by edge fallback).
   - **Early stop**: when all `hop ≤ R` vertices are finalized. (margin lets the wavefront enter ring R+1/R+2 so ring-R distances are accurate; if any ring-R target is still tentative when the region empties, extend margin by 1 up to +3.)
3. Gather `hop ≤ R` distances (Inf if unreachable), **sort ascending**, write CSR.

### 3.4 Per-thread scratch — generation-stamped (O(region) reset, not O(V))
- `dist` (V f32), `dist_gen` (V i32), `state` (V i8), `stamp` (V i32). A buffer entry is "current" iff its gen/stamp == this source's id. No O(V) clearing between sources. ≈ 9·V bytes/thread (~1.8 MB at 200k). Heap is thread-local.

### 3.5 Build / packaging
- `distance/external/local_geodesic/`: `src/fmm_local.hpp` (kernel), `src/bindings.cpp` (pybind11), `setup.py` (`Pybind11Extension`, `-O3 -fopenmp -std=c++17 -ffast-math`), `build.sh`, checked-in `.so` for cp39, `README.md`, `tests/`.
- **No external deps** (pure STL) → trivially builds in `geo_splat`.

### 3.6 Edge cases
- **Open boundaries**: boundary verts just have fewer incident faces — native.
- **Unreachable ring-R target** (degenerate isolated spot): **leave Inf** (flagged via Inf in `distances`); downstream patch-gen treats Inf neighbors like the existing bad-neighbor `inf` handling.
- **Degenerate/sliver triangles**: FMM is robust (no MMP unfold hang).
- **Isolated vertex**: empty row.

### 3.7 Testing (Step A)
- `tests/test_correctness.py`: planar grid (geodesic == Euclidean within tol), sphere patch (great-circle), vs **in-repo VTP** on a real TOSCA level — **median rel-err ≪ 1%, p99 ≤ 2%** over ring-3.
- `tests/test_api.py`: CSR invariants (sorted asc, self excluded, global ids, hops ≤ R, indptr monotonic), subset == full subset, determinism vs `n_threads`.
- `tests/test_perf.py`: ~217k-vertex level, ring-3, assert **< 15 s on 16 cores** (skipped if cores < N).
- **Shortcut metric (Q32)**: on a near-self-contact shape (e.g. `centaur`/`horse`), assert center-geodesic ≫ Euclidean across the shortcut edges flagged in the mesh-outlier analysis.

---

## 4. Step B — neighbor retrieval integration

Gated by `use_geodesic_neighbors: true` (dataset config, mesh track). When ON:

- `process_single_mesh_level` ([create_tosca_training_patches.py](../DataSets/create_tosca_training_patches.py)) calls `local_geodesic.compute_ring_geodesics(vertices, faces, ring=R)` **once** → CSR of ring-R neighbors with center-geodesic, pre-sorted.
- The solver's `hop ≤ R` set **equals** `get_neighborhood_by_ring(R)` (same BFS) ⇒ membership unchanged (Q38); we additionally get the center-geodesic per neighbor and the sort order — and skip the slow Python BFS (Q10).
- Per-neighbor **center-geodesic** stored as a dedicated column `geodesic_center` (see §6 layout).

---

## 5. Step B — sort & cull (patch generation)

In [training_patches_helpers.py](../DataSets/utils/training_patches_helpers.py) (the `len > max_num_nbrs` branch, ~L1319-1351), when the flag is on:
- **Sort** neighbors by **center-geodesic** ascending (replaces `np.argsort(valid_euc_dists)`).
- **Cull**: keep the `max_num_nbrs` smallest by center-geodesic; the rest become "beyond" (masked).
- **Still force-keep** the **source-geodesic min** neighbor (existing normalization anchor at L1340) — both minima preserved.
- `truncate_ring_priority`: tiebreaker after hop becomes center-geodesic (Q42).

---

## 6. Patch column layout (opt-in)

When `use_geodesic_neighbors` is on, each neighbor row becomes:
```
[ ...attributes... , geodesic_center , geodesic_from_source ]
                      ^ NEW, 2nd-to-last     ^ existing last column (label context)
```
- `geodesic_center` is a **dedicated column**, NOT part of `attributes` (mirrors how the source-geodesic last column is special). It is read by the model for **sort + PE only** and is **excluded from the encoded feature vector** (Q46).
- `_calculate_feature_indices` ([gaussian_dataset.py](../DataSets/gaussian_dataset.py)) learns its index and exposes it separately (e.g. `self.geo_center_index`).
- Absent flag ⇒ column absent ⇒ entry_size and all existing indexing unchanged.

---

## 7. Step B — normalization

- **Stage-1** (`normalize_neighborhood`): scale `geodesic_center` by the same spatial factor as xyz/`euclidean_distances` (÷ `current_normalization` × `nn_mean`, where the mesh-track scale is `mean_edge_length_per_vertex`). **No geodesic shift** (shift is only for the source-geodesic label). (Q48)
- **Stage-2** (`get_item_from_raw`): same min-max + max-dist scaling as other distance columns; `ATTRIBUTE_DIMS["geodesic_center"]=1`. (Q49 default)
- Inf center-geodesic (unreachable) → treated as `mask_constant`, consistent with existing bad-neighbor handling.

---

## 8. Step B — transformer

[GaussianPatchTransformer.py](../models/GaussianPatchTransformer.py) + [models/utils.py](../models/utils.py) + [args.py](../models/args.py):
- **`sort_by` option** `{euclidean (default), geodesic, none}` in `_sort_neighbors_by_distance`. `geodesic` sorts on the `geodesic_center` column; `none` trusts patch order.
- **`pos_encoding_type: geodesic_center`**: sets `sort_by=geodesic`, then adds a **1-D sinusoidal encoding of the geodesic_center value** (new `GeodesicScalarEncoding` in utils.py, analogous to `SpatialPositionalEncoding` but 1-D), zero PE on CLS/point prefix tokens. (Q44/Q45)
- `geodesic_center` column is read for sort/PE but **stripped before the neighbor feature encoder** (Q46) — so it never enters the token features.
- Validation: requires `geodesic_center` present in the patch; choices updated in `args.py` + `__init__`.

---

## 9. Step B — inference parity (required)

[input_builder.py](../geodesic_propagation/input_builder.py) `_compute_mesh_neighborhoods` (L610-616): when the dataset config has `use_geodesic_neighbors`, call the **same solver**, build the **same** `geodesic_center` column, sort/cull identically, and produce the same patch layout — so FM propagation matches training. The model's `sort_by`/PE read the column the same way.

---

## 10. CONFIRM items — RESOLVED 2026-06-30

1. **Q43 — valid/beyond.** RESOLVED: keep the FM-wavefront test (`source_geodesic ≤ p_u`) **unchanged**; "redefine using geodesic" meant **culling the farthest *valid* neighbors over the cap by center-geodesic** (already §5/Q41). No change to training/masking semantics; FM consistency preserved.
2. **Q49 Stage-2** — CONFIRMED: same as other distance columns; add to `ATTRIBUTE_DIMS`.
3. **Q50 Done bar** — CONFIRMED: C++ + tests + opt-in wiring + smoke-test cat7 only; no full regen/retrain; new branch `feat/geodesic-neighbors`.

---

## 11. Implementation order

1. **Branch** `feat/geodesic-neighbors` off `merge-upstream`.
2. **C++ kernel + pybind11 + build** (`distance/external/local_geodesic/`); `build.sh`; import smoke.
3. **Step-A tests** (correctness vs VTP, API invariants, perf, shortcut metric).
4. **Python wrapper** in `data_generation_utils.py` (`get_geodesic_ring_neighbors`), flag-gated.
5. **Patch-gen**: column layout, sort/cull, normalization; `gaussian_dataset` indices.
6. **Transformer**: `sort_by`, `geodesic_center` PE, args plumbing.
7. **Inference parity** in `input_builder.py`.
8. **Pipeline tests** in `DataSets/tests/` + opt-in configs.
9. **Smoke-test cat7** end-to-end (gen few patches → train few steps → short FM eval).
10. **Final report** + docs (CLAUDE.md updates).

## 12. Done bar
C++ module builds in `geo_splat` + Step-A tests pass (≤2% vs VTP, <15 s/200k); opt-in pipeline wired (patch-gen + model + inference) with absent-flag backward-compat verified; cat7 smoke-test runs end-to-end; final report written. Full regen/retrain deferred to user.

## 13. Docs to update (on completion)
`distance/external/local_geodesic/README.md` (new), root `CLAUDE.md`, `DataSets/CLAUDE.md`, `models/CLAUDE.md`, `geodesic_propagation/CLAUDE.md`, `GenerateData/CLAUDE.md` + this plan's final report.
