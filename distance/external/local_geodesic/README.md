# local_geodesic — localized parallel geodesic neighbour solver

For each requested mesh vertex, runs a **single-source Fast Marching from that
vertex** and **terminates early** once all topological **ring-R** neighbours are
finalized (propagating within the **ring-(R+margin)** BFS region as an accuracy
buffer). Returns, per vertex, the **geodesic-from-center** distance to each ring-R
neighbour — pre-sorted ascending, self excluded, globally indexed (CSR).

This is the engine behind the opt-in `use_geodesic_neighbors` mesh-track pipeline
(sort/cull neighbours by geodesic instead of Euclidean; `geodesic_center`
positional encoding). See `plans/plan_local_geodesic_neighbors_2026-06-30.md`.

## `method=` — fmm (default) / mmp / vtp  (2026-07-14, plan_pipeline_bias_fixes)
`compute_ring_geodesics(..., method=)` selects the geodesic solver:

| method | what | accuracy | when |
|--------|------|----------|------|
| `"fmm"` (default) | localized Fast Marching (this file) | approximate (~2–3 % median) | fast, robust everywhere; **unchanged default** |
| `"mmp"` | **EXACT** MMP (Kirsanov / Surazhsky-Kirsanov-Gortler) on the ring-(R+margin) **submesh** | **exact**, 0 unreachable | **recommended for bias-free geodesics** |
| `"vtp"` | EXACT VTP (Qin 2016) on the submesh | exact where defined | benchmarking/cross-check only |

**Exact methods** extract the ring-(R+margin) submesh around each center and run the
vendored exact solver on it (VTP from `distance/external/vtp/`, MMP from
`pygeodesic/geodesic_kirsanov/`), namespace-isolated (`lg_vtp::`/`lg_mmp::`) in
separate TUs (`exact_vtp.cpp`/`exact_mmp.cpp`). The CSR output contract is identical
to FMM, so all downstream code is unchanged.

- **Use `mmp` for the pipeline.** It reproduces the full-mesh exact geodesic to
  ring-R vertices **exactly** (== full-mesh `gdist`, 0 unreachable, Spearman ≈1) and
  is **faster than FMM at fine levels** (217k verts: ~73 s vs ~231 s @8 threads —
  the submesh is tiny, whereas FMM builds an O(V) shared-stencil structure).
- **`vtp` is unreliable on bounded submeshes**: it reads `Vertex::geodesic_distance()`
  (no `best_source` query), so near the submesh boundary it can leave targets `+Inf`
  OR return a wrong finite value (icosphere: median 2e-8 but max ~178 %; clean on the
  real irregular TOSCA meshes). Kept for benchmarking; **prefer `mmp`**. No timeout —
  see `plans/bench/bench_local_geodesic_methods_2026-07-14.*` for the measured cost.
- `gdist`/`pygeodesic` are needed only for the **tests** (exact oracle), not at runtime.

## Why FMM was the original default (not exact MMP/VTP)
- **Sliver-robust**: exact MMP/VTP can hang on the sliver triangles in coarse mesh
  levels; FMM does not. (The submesh-exact path above bounds each solve to a small
  local mesh, which sidesteps most of this; still, keep FMM as the robust default.)
- **Localized early-stop is natural** (Dijkstra-like wavefront).
- The kernel **reuses the repo FMM math verbatim** (the Kimmel–Sethian stencil
  construction with obtuse-angle virtual splitting from `distance/external/fmm`).
  It is therefore a **byte-exact match to the repo's full FMM** on ring-R targets
  (validated in `tests/`), while being localized + parallel.

## Accuracy (validated, `tests/`)
- **vs repo full FMM**: exact (rtol 1e-4) — confirms the localization is correct.
- **vs exact VTP**: median ~2–3 % on the *coarsest* TOSCA level (inherent
  first-order FMM error); lower on finer levels.
- **Ranking (sort key) vs exact VTP**: Spearman ≈ 0.99 — excellent for the
  sort/cull use case.

## Performance
- 217,600-vertex level, ring-3, all vertices: **~3.6 s on 8 cores** (0 unreachable).
  Budget is < 15 s at 16 cores.

## Build
```bash
conda activate geo_splat
cd distance/external/local_geodesic
bash build.sh         # or: python setup.py build_ext --inplace
```
Pure STL + OpenMP, no external dependencies. Produces `local_geodesic*.so`
(Python 3.9 / `geo_splat`).

## API
```python
import sys; sys.path.insert(0, "distance/external/local_geodesic")
import local_geodesic as lg

out = lg.compute_ring_geodesics(
    vertices,            # (V,3) float64
    faces,               # (F,3) int32/int64
    ring=3,              # patch ring R; returned neighbours have hop in 1..R
    margin=2,            # extra BFS rings used as the FMM accuracy buffer
    vertex_subset=None,  # (M,) int64 or None (None = all vertices)
    n_threads=-1,        # OpenMP threads (-1 = all cores)
    sort_by_distance=True,
    method="fmm",        # "fmm" (default) | "mmp" (exact, recommended) | "vtp" (exact, bench)
)
# CSR result (dict of numpy arrays):
#   out["indptr"]            (rows+1,) int64
#   out["neighbor_indices"]  (nnz,)    int64   global ids, self excluded
#   out["distances"]         (nnz,)    float32 geodesic-from-center; +Inf if unreachable
#   out["hops"]              (nnz,)    int16   ring id 1..R
#   out["row_vertices"]      (rows,)   int64   row -> source vertex
#   out["n_unreachable"], out["num_vertices"], out["ring"], out["margin"]
```

## Tests
```bash
cd distance/external/local_geodesic
python -m pytest tests/ -v
```
`test_api.py` (CSR invariants, subset==full, thread determinism),
`test_correctness.py` (planar/sphere closed-form, exact match vs repo FMM,
ranking vs exact VTP, tube shortcut property), `test_perf.py` (200k < budget;
skips if the large mesh is absent), `test_exact_methods.py` (mmp == full-mesh
gdist exactly, margin stability, `method="fmm"` default unchanged, VTP submesh
limitation recorded; needs `gdist`).

## Design notes
- **No mesh copy**: the stencil/adjacency structure is built once and shared
  read-only; each thread keeps small mutable scratch (`U`/`state`/region) reset in
  O(region) between sources via the touched-vertex list.
- **Unreachable** ring-R targets (degenerate isolated spots) are returned as
  `+Inf` (rare; BFS guarantees topological reachability).
- Distances use the repo FMM sentinel `MAX_DISTANCE` (=999) internally; local ring
  patches are far below it.
