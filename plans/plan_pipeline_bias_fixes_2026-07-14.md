# Plan — Pipeline Bias Fixes (VTP/MMP local PE, actual-distance/CLS PE, saved-vs-model max-neighbors)

- **Date:** 2026-07-14
- **Owner:** rotem.shezaf (with Claude)
- **Status:** DRAFT — awaiting approval
- **Branch:** `feat/geodesic-neighbors` (single combined plan, this branch — Q29)
- **Scope:** Three independent, strictly-opt-in bias-reduction fixes to the mesh-track pipeline. Absent config keys ⇒ **byte-identical** current behavior (Q28). Implement + tests + benchmark; **defer** full 82-shape patch regen + GPU retrain to the user (Q26).
- **Report (on completion):** `plans/report_pipeline_bias_fixes_2026-07-14.md`

Related prior work: `plans/{plan,report}_local_geodesic_neighbors_2026-06-30.md`, `plans/report_clrf81_geodesic_pe_2026-06-30.md`.

---

## Goal

Reduce three sources of bias in the geodesic-neighbor mesh track:

1. **Task 1** — the positional-encoding geodesic-from-center distances are computed with an *approximate* localized FMM. Add **exact VTP and MMP** options so the sort/cull/PE can use bias-free geodesics, and **measure** their real cost on the current dataset.
2. **Task 2** — verify/confirm the PE already uses the **actual geodesic distance** (not the rank "number"), and fix the **classification-token PE** so it is not silently biased.
3. **Task 3** — decouple the **saved** neighbor cap from the **model** neighbor cap, so the model can be fed a dropout-reduced subset of a richer saved neighborhood (augmentation + no-regen cap changes), removing the "always the closest-N" bias.

---

## Environment / ground-truth facts (verified 2026-07-14)

- Conda env `geo_splat` (Python 3.9). Build C++: `cd distance/external/local_geodesic && bash build.sh`.
- Modules importable: `local_geodesic` ✓, `vtpdist` ✓, `gdist` ✓, `pygeodesic` ✓. `fmmdist` **not built** (the local solver vendors FMM math internally, so runtime is unaffected; the existing `test_correctness.py::test_matches_repo_full_fmm_exactly` may skip).
- **VTP source** (exact, optimized): `distance/external/vtp/src/{geodesic_algorithm_exact.h, geodesic_algorithm_base.h, geodesic_mesh*.h, geodesic_memory.h, geodesic_constants_and_simple_functions.h, geodesic_algorithm_exact_elements.h}`.
- **MMP source** (Kirsanov original exact): `…/site-packages/pygeodesic/geodesic_kirsanov/geodesic_algorithm_exact.h` (+ same base-library headers). Local, no download needed.
- Both use namespace `geodesic::` with class `GeodesicAlgorithmExact` → **must be namespace-isolated** when vendored into one module (compile in separate translation units under `vtp_geo::` / `mmp_geo::` wrappers, or `#define`-rename per TU).
- Current geodesic-neighbor entry point: `GenerateData/utils/data_generation_utils.py::compute_mesh_geodesic_neighbors` → `local_geodesic.compute_ring_geodesics(...)`.
- Benchmark dataset (Q27, **v2 is current**): `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2/<shape>/level_{1..7}_v*/mesh.ply`. 88 shapes; levels 1–7 = 217600→3400 verts (+ level_0 ~2M, ex1–3 finer).

---

## Decisions (from the 30-question intake)

### Task 1 — VTP/MMP in the C++ local solver
| # | Decision |
|---|----------|
| T1.1 | **Local submesh + exact**: per center vertex extract the ring-(R+margin) submesh, run the exact solver on it, remap indices back to global. |
| T1.2 | Buffer = **ring-(R+margin), margin=2** (same BFS region FMM uses), configurable; add an **exactness check** that enlarging the margin does not change ring-R distances. |
| T1.3 | API: **`method='fmm'|'vtp'|'mmp'`** kwarg on `compute_ring_geodesics` (default `'fmm'`, existing callers unchanged). |
| T1.4 | **VTP** vendored from repo `distance/external/vtp/src/`; **MMP** vendored from `pygeodesic/geodesic_kirsanov/` (Kirsanov original exact, a *distinct* code path from VTP). |
| T1.5 | **Drop gdist as a runtime dep**; keep `gdist` (+ `vtpdist`) only as **test oracles**. |
| T1.6 | Parallelize across centers with **OpenMP** (reuse `geodesic_n_threads`). |
| T1.7 | **No timeout** in production. Benchmark harness = **record + recommend** for slow/sliver levels (no auto-fallback). |
| T1.8 | Test oracle = local-exact **== full-mesh VTP (`vtpdist`) AND `gdist`** on ring-R targets (tight tol) + Spearman vs FMM-local. |
| T1.9 | Benchmark = **3 shapes × levels 1–7** on v2: wall-clock fmm/vtp/mmp + accuracy (median rel err, Spearman) vs full-mesh exact VTP. |

### Task 2 — actual-distance PE + CLS token
| # | Decision |
|---|----------|
| T2.1 | **2a is already satisfied**: `pos_encoding_type: geodesic_center` (verified in `combined_tosca_mm_clrf_81_tight_geo_ring4.yaml`) encodes the **actual geodesic-from-center value** via `GeodesicScalarEncoding`, not the rank number. No new PE encoder. |
| T2.2 | The `geodesic_center` column is **saved but zeroed before the neighbor encoder** (PE/sort-only, never a feature) — already true; verify + document. |
| T2.3 | **2c (original-order-not-after-dropout) is DROPPED** — the geodesic value PE is order-independent. |
| T2.4 | **2b CLS-token rule (NEW):** if **no point token** ⇒ CLS PE = **zero**; if a **point token exists** ⇒ point PE = **zero** and CLS gets a **learned** PE vector. Apply uniformly across all `pos_encoding_type` branches (also removes the silent `pe[0]` on the CLS under `index`). |

### Task 3 — saved-vs-model max neighbors
| # | Decision |
|---|----------|
| T3.1 | **Optional** route (Q21 "one, but add that route as optional"). Absent keys ⇒ current behavior (geo-cap at generation) unchanged. |
| T3.2 | **Move the cap from generation to load** (user refinement 2026-07-14). Today the geo-cull to `ring_size_mapping` happens at **patch generation** (`training_patches_helpers.py`, force-keeping the geo-min anchor). New opt-in: **generation saves up to an absolute max `patch_max_neighbors`** (no model-cap geo-cull, **no force-keep-min** — "no need to save minimum"), and the model cap is applied at **load**. |
| T3.3 | Config: dataset-config **`patch_max_neighbors[method][ring]`** = the absolute/disk cap (saved width); **`model_ring_size_mapping[method][ring]`** = the model cap applied at load. When `patch_max_neighbors` is absent, generation behaves exactly as today (`ring_size_mapping`, cap-at-generation). Require `patch_max ≥ model`. |
| T3.4 | **Dataset `__getitem__` order** (opt-in path): `reshape(patch_max)` → **dropout** (mask; training only) → **geo-cap to `model_max`** → **then normalize** → **pad(model_max)**. The geo-cap happens **after dropout, before normalization**, and is a **uniform step, independent of the dropout route** ("disregard to dropout"). |
| T3.5 | **Geo-cap = keep the closest `model_max` neighbors by geodesic-from-center among the post-dropout survivors** (`geodesic_center` col if present, else euclidean-from-center); invalidate the farther valid ones. If fewer than `model_max` survive dropout, keep all survivors (model sees `< model_max` — intended augmentation). Config **`cap_drop_policy: farthest` (default, drop farthest-by-geo) | `random`**. Keeping the *closest* keeps the geo-min anchor + ring-1 automatically — no carve-out. SparseContextDropout stays **mask-only/unchanged**. |
| T3.6 | **Inference** (`geodesic_propagation/input_builder.py`): dropout is off, so it does **only** the geo-cap → clean closest-`model_max`, matching the training window's definition. Transformer seq-len/PE size off `model_max`. **Verify the config params flow** end-to-end (Q25). |

### Process
| # | Decision |
|---|----------|
| P.1 | Scope now = **implement + tests + benchmark**; defer full regen + retrain. |
| P.2 | **v2** dataset is current. |
| P.3 | **Strictly opt-in** for all three. |
| P.4 | **One combined plan** on `feat/geodesic-neighbors`. |
| P.5 | **Full docs + smoke train**: update root/DataSets/models CLAUDE.md + local_geodesic/README + plan/report; C++ pytest + Python unit tests + end-to-end smoke (patch-gen → train 1 epoch → inference) + v2 benchmark. |

---

## Design detail

### Task 1 — exact local geodesics via submesh extraction

New C++ (in `distance/external/local_geodesic/src/`):
- `submesh.hpp` — given the shared adjacency + a center `s`, BFS the ring-(R+margin) region (reuse the FMM path's BFS), build a compact local vertex list + local faces (all faces whose 3 verts are in-region), and a `local→global` map. Track `hop[]` so ring-R targets are identifiable.
- `exact_vtp.cpp` — wraps the vendored VTP `GeodesicAlgorithmExact` (namespace `vtp_geo`), builds a `geodesic::Mesh` from the submesh, `propagate(local_s)`, reads distances for local ring-R targets.
- `exact_mmp.cpp` — same, wrapping Kirsanov original MMP (namespace `mmp_geo`).
- `fmm_local.hpp::compute_ring_geodesics(..., method)` — dispatch: `fmm` = existing path; `vtp`/`mmp` = per-center submesh loop (OpenMP `for schedule(dynamic)`), each thread building its own submesh + solver. Output CSR is **identical** (indptr/neighbor_indices/distances/hops/row_vertices/n_unreachable), so all downstream code is unchanged.
- `bindings.cpp` — add `method` (default `"fmm"`) to the `py::dict` signature; validate against `{fmm,vtp,mmp}`.

Vendoring layout: one copy of the shared base headers under `src/geolib/`; two algorithm TUs isolated by a per-TU `namespace` wrapper (or `#define GeodesicAlgorithmExact VtpExact` style include shim) so the two same-named classes don't clash. `setup.py` compiles `bindings.cpp + exact_vtp.cpp + exact_mmp.cpp`.

Exactness note (T1.2): geodesic distance to a ring-R vertex can in principle use a path leaving the submesh; margin=2 makes this negligible (paths to ring-R almost never exit ring-(R+2)). The exactness test asserts ring-R distances are stable when margin grows 2→3 (to tol) and that they match full-mesh `vtpdist`/`gdist`.

Python wrapper (`compute_mesh_geodesic_neighbors`): thread `method=` through from a new dataset-config key **`geodesic_method`** (default `'fmm'`). Patch-gen (`create_tosca_training_patches.py`) and FM inference (`geodesic_propagation/input_builder.py`) both read it, so train/inference stay consistent.

Benchmark: `plans/bench/bench_local_geodesic_methods_2026-07-14.py` → for 3 shapes × levels 1–7, run each method, record wall-clock + n_unreachable + accuracy vs full-mesh VTP, write a CSV + markdown table into the report. Slow levels: recorded, flagged, `fmm` recommended there.

### Task 2 — CLS/point-token PE rule

Single shared helper in `GaussianPatchTransformer.forward` that builds `prefix_pe` for the `n_prefix` special tokens and is used by **every** PE branch:
- `use_point_token == False` (current clrf configs): `prefix_pe = 0` for the lone CLS token (already the effective behavior for spatial/geodesic_center; **newly also** for `index`, replacing the silent `pe[0]`).
- `use_point_token == True`: point token PE = **0**; CLS PE = a **new learned `nn.Parameter` `cls_pos`** `(1,1,embed_dim)` (trunc-normal init). This distinguishes CLS from the point token without imposing a neighbor-order signal.

Guarded so absent point-token configs are byte-identical except the `index`-mode CLS, which changes from `pe[0]`→`0` (documented; `index` is not used by the active geo configs). Add a flag `cls_pe_mode` if a no-op path is needed for exact reproduction of an old `index` run (default = new rule).

### Task 3 — saved-vs-model cap

**Generation (`training_patches_helpers.py`):** add opt-in **`patch_max_neighbors[method][ring]`**. When present, the over-cap cull target becomes `patch_max_neighbors` (absolute max, large enough to hold the full ring) and the **force-keep-geo-min-anchor** step is skipped (inert anyway when nothing is culled) — "no need to save minimum". Absent ⇒ current behavior (cull to `ring_size_mapping` with anchor force-keep). Padding is to `patch_max_neighbors`.

**Dataset (`gaussian_dataset.py`):**
- `self.saved_max_neighbors = patch_max_neighbors[method][ring]` if present else `ring_size_mapping[method][ring]` (disk width); `self.max_neighbors = model_ring_size_mapping[method][ring]` if present else `= saved` (assert `saved ≥ model`).
- `__getitem__` (geo-cap at load — NOT in SparseContextDropout, which stays **mask-only/unchanged**):

```
view(saved_max, entry_size)     # matches the on-disk width
  → apply transforms (dropout)   # masks some survivors (augmentation) — training only
  → GEO-CAP to model_max          # among the POST-DROPOUT survivors, keep the closest
      model_max by geodesic-from-center (geodesic_center col if present, else
      euclidean-from-center); invalidate the farther valid ones. If < model_max
      survive dropout, keep all survivors. Uniform step, independent of the
      dropout route. cap_drop_policy: 'farthest' (default) | 'random'.
  → Stage-2 normalize on the capped set
  → pad to model_max width
```

Keeping the *closest* keeps the geo-min anchor + ring-1 automatically. `train_gaussian_patch_transformer.py:256` reads `model_ring_size_mapping` when present for the transformer `max_neighbors` (seq-len/PE).

**FM inference (`geodesic_propagation/input_builder.py`):** dropout is off → the geo-cap is the **only** reduction: keep the closest `model_max` by geodesic-from-center whenever `model_ring_size_mapping` is present, so live neighborhoods match the training window's definition.

---

## Files to change / create

| File | Change |
|------|--------|
| `distance/external/local_geodesic/src/fmm_local.hpp` | `method` dispatch; expose BFS region builder for reuse |
| `distance/external/local_geodesic/src/submesh.hpp` | **new** — submesh extraction + local↔global map |
| `distance/external/local_geodesic/src/exact_vtp.cpp` | **new** — vendored VTP wrapper |
| `distance/external/local_geodesic/src/exact_mmp.cpp` | **new** — vendored MMP (Kirsanov) wrapper |
| `distance/external/local_geodesic/src/geolib/*` | **new** — vendored geodesic base library (+ 2 exact algos) |
| `distance/external/local_geodesic/src/bindings.cpp` | add `method=` kwarg + validation |
| `distance/external/local_geodesic/setup.py` | compile the new TUs |
| `distance/external/local_geodesic/tests/test_exact_methods.py` | **new** — correctness vs vtpdist+gdist, exactness-margin, ranking |
| `distance/external/local_geodesic/README.md` | document methods + when to use each |
| `GenerateData/utils/data_generation_utils.py` | thread `method=` through `compute_mesh_geodesic_neighbors` |
| `DataSets/create_tosca_training_patches.py` | read `geodesic_method` |
| `DataSets/gaussian_dataset.py` | saved vs model cap; **geo-cap to model_max at the normalization step** + `cap_drop_policy`; pad |
| `DataSets/data_transformation.py` | **unchanged** — `SparseContextDropout` stays mask-only (geo-cap moved to the dataset normalization step, 2026-07-14 refinement) |
| `models/GaussianPatchTransformer.py` | CLS/point-token PE rule (`cls_pos`), shared prefix-PE helper |
| `DataSets/utils/training_patches_helpers.py` | opt-in `patch_max_neighbors` (absolute-max save, skip force-keep-min) |
| `models/args.py` | new keys: `cls_pe_mode`, plumb `patch_max_neighbors`, `model_ring_size_mapping`, `geodesic_method`, `cap_drop_policy` |
| `models/train_gaussian_patch_transformer.py` | model cap from `model_ring_size_mapping` |
| `geodesic_propagation/input_builder.py` | `geodesic_method` + model-cap in live neighborhoods |
| `DataSets/tests/`, `models/tests/` | new unit tests (PE rule, caps, dropout reduction) |
| `plans/bench/bench_local_geodesic_methods_2026-07-14.py` | **new** — v2 benchmark |
| root/`DataSets/`/`models/` `CLAUDE.md` | document all three opt-in features |

---

## Tests (P.5)

1. **C++**: `test_exact_methods.py` — vtp/mmp local == full-mesh `vtpdist`/`gdist` on ring-R (tol); margin-2 vs margin-3 stability; Spearman(vtp, fmm) high; CSR invariants unchanged; `method='fmm'` byte-identical to before.
2. **PE**: no-point-token ⇒ CLS PE all-zero (all pos types incl. `index`); point-token ⇒ point PE zero + CLS uses `cls_pos`; geodesic_center column still zeroed pre-encoder.
3. **Caps**: absent `model_ring_size_mapping` ⇒ identical shapes/values; present ⇒ output width == model cap, anchor + `≤ r1_min_val` always survive, `cap_drop_policy` farthest vs random honored, eval deterministic.
4. **Flow**: dataset-config `geodesic_method`/`model_ring_size_mapping` reach the model and FM inference (guard against silent-default regressions).
5. **Smoke E2E**: generate a tiny mesh patch set (1 shape, 1–2 levels, `method='vtp'`, saved>model) → train 1 epoch → run FM inference; assert it completes and shapes/normalization round-trip.
6. **Benchmark**: the v2 timing/accuracy run (its own script; results into the report).

## Key finding (2026-07-14): MMP robust, VTP limited on submeshes
Build + validation done. **MMP-local == full-mesh `gdist` EXACTLY** on ring-3 (median 0.0000%, max 0.0000%, 0 unreachable, Spearman 0.999 vs exact; FMM baseline median ~3.2%). **VTP, however, only sets `Vertex::geodesic_distance()` for "top vertices" during window propagation and exposes NO `best_source` query**, so on a *bounded submesh* it leaves boundary-region ring-R targets at +Inf (grid: 866/13606; icosphere: 155; not fixed by larger margin; even full-mesh `vtpdist` shows occasional Inf). MMP's `best_source` recovers every vertex robustly.
- **Consequence:** **`mmp` is the recommended exact method for the pipeline** (bias-free, complete). `vtp` is kept (exact where defined, identical to MMP on covered vertices) for benchmarking/cross-check; its unreachable fraction is reported, not hidden (matches T1.7 record+recommend). The `geodesic_method` default for exact runs should be `mmp`.

## Risks / watch-items
- **Namespace clash** of the two `GeodesicAlgorithmExact` — RESOLVED: per-TU `lg_vtp::`/`lg_mmp::` wrap + global-scope std pre-includes; links cleanly.
- **VTP submesh incompleteness** (above) — documented; use `mmp` for the pipeline.
- **`-ffast-math` dropped** module-wide (exact solvers need precise FP + working `std::isinf`); negligible FMM impact.
- **Sliver hang** at coarse levels for vtp/mmp — no production timeout by decision; the benchmark records/where it's impractical and recommends fmm.
- **Submesh boundary exactness** — covered by the margin-stability test.
- **gdist/pygeodesic only needed for tests** — document as test-only deps.
- **Suspicious data**: v2 vs non-v2 `mesh_root` — v2 is authoritative (P.2); flag before editing any config's `mesh_root`.

## Rollback
All three are opt-in; reverting = remove the new config keys (behavior returns to current). The C++ `.so` rebuild is additive (`method='fmm'` default unchanged); keep the prior `.so` until the new one passes tests.

## Status checklist
- [x] Plan approved (T1→T2→T3, check-in per task)
- [x] Task 1: vendor + submesh + dispatch + build + tests (12 pass; MMP exact/robust, VTP recorded-limited)
- [x] Task 1: v2 benchmark (3 shapes × levels 1-7; MMP exact + FASTER than FMM at fine levels)
- [x] Task 2: CLS/point PE rule + tests (14 pass) + split-factory robustness fix
- [x] Task 3: caps + dropout reduction + inference + tests (6 pass; saved 80→model 40 verified)
- [x] E2E smoke (patch-gen method=mmp + patch_max 80→model 40 → train 1 epoch → inference; all green)
- [x] Docs (CLAUDE.md × top-3 + README)
- [x] Final report → `plans/report_pipeline_bias_fixes_2026-07-14.md`

### Found (out-of-scope) — reported, not fixed
- **`_denormalize_results` offset bug** (`DataSets/gaussian_dataset.py`): the dim map
  `{"rotation":4,"normals":3,...}.get(attr,1)` OMITS `"xyz":3`, so `gc_off` for
  `geodesic_center` after `xyz` resolves to 1 (the y-col) instead of 3 → the inference
  denorm double-scales y and never scales geodesic_center. Isolated to `_denormalize_results`
  (forward normalize uses a correct `attr_offsets`); geodesic_center is PE/sort-only so impact
  is low, but it corrupts reconstructed neighbour xyz. NOT fixed (out of the 3-task scope;
  changing it alters eval reconstruction). Task-3 geo-cap uses its own correct offsets.
- **Pre-existing test failures** (WIP branch, present with my changes stashed): 3 DataSets
  collection errors (`utils.general_utils` path collision) + 4 failures (1 SurfacePerturb in
  untouched `data_transformation.py`; 3 padding tests in create_train_example, untouched by me).

### Benchmark headline (v2, ring-3, 8 threads, full-level extrapolated)
| level (V) | fmm | mmp | vtp | mmp accuracy |
|---|---|---|---|---|
| L1 (217k) | 231 s | **73 s** | 59 s | exact, 0 unreach |
| L2 (109k) | 55 s | 25 s | 25 s | exact |
| L3 (54k) | 14 s | 7 s | 7 s | exact (rho 1.0) |
| L4-L7 | ≤4 s | ≤3 s | ≤3 s | exact |
FMM: median 2-3% rel, max ~20%, Spearman 0.99. **MMP is exact everywhere AND faster than FMM at fine levels** (small submesh vs FMM's O(V) shared-stencil build). VTP exact on the real irregular meshes (its boundary-Inf/wrong-tail is icosphere-specific).

## Progress log
- 2026-07-14: 30-question intake completed; codebase surveyed; MMP source located (`pygeodesic/geodesic_kirsanov`); plan drafted.
- 2026-07-14: Task-3 refinement — geo-cap is the primary reduction, identical at train & inference; moved OUT of SparseContextDropout INTO the `gaussian_dataset.py` normalization step; order = dropout → geo-cap(closest model_max, disregard dropout) → normalize → pad; inference caps by geo first. Updated T3.4–T3.6 + Task-3 design + files table.
- 2026-07-14: Task-3 refinement #2 — the cap MOVES from generation to load. Generation gets opt-in `patch_max_neighbors` (save absolute max, no force-keep-min); load caps to `model_ring_size_mapping` by geo among post-dropout survivors, then normalizes. Approved (T1→T2→T3, check-in per task). Starting Task 1.
