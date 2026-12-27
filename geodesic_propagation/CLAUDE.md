# geodesic_propagation/ — Fast Marching Inference

Computes geodesic distances for all Gaussians using the trained transformer model via a Fast Marching Method (FMM) on the Gaussian graph.

## Status: Experimental

The FM propagator produces useful results but has **known issues** (see `debug/DIAGNOSIS.md` and current eval output). Specifically:
- Small-distance predictions tend to compress/collapse, breaking the FM greedy ordering near the source.
- Far-frontier points (few visited neighbors) show ~10-11% relative error.
- `propagate_batch()` is preferred over `propagate()` — it uses batched GPU inference and Euclidean seeding.

Current eval results: `eval_output/combined_polynomial_ring3/blue_texture/…/model_vs_gt.csv`

---

## Module Structure

```
geodesic_propagation/
├── fast_marching.py      ← Core FM algorithm + create_propagator() factory
├── input_builder.py      ← Builds model inputs (two-stage normalization)
├── priority_queue.py     ← Min-heap wavefront (lazy deletion)
├── parallel_propagation.py ← Lockstep mini-propagations (the --boost stage)
├── __init__.py
│
├── evaluate_geodesic.py          ← CLI: FM propagation + optional GT compare
├── evaluate_model_vs_gt.py       ← CLI: per-point model vs GT (bypasses FM)
│                                  (FPS downsampling: use --fps_target N or --fps_downsample_pct P
│                                   on run_eval_propagation.py — the dedicated run_eval_fps.py
│                                   was removed 2026-05-29)
├── run_eval_density_test.py      ← CLI: density sweep
│
├── utils/
│   ├── model_handler.py    ← Load checkpoint, read companion YAML, inference
│   ├── output_path.py      ← build_eval_output_dir() structured paths
│   └── results_saver.py    ← NPZ + PLY + CSV export
│
├── tests/                  ← pytest suite (unit + integration)
└── debug/                  ← All debug and diagnostic scripts (read DIAGNOSIS.md first)
```

---

## Quick Start

### One-Call Factory (Recommended)

```python
from geodesic_propagation.fast_marching import create_propagator

propagator = create_propagator(
    model_path="checkpoints/down_sample_dataset/new_data_4_sources/combined_polynomial_ring3/best_model.pth",
    gaussian_data={
        "positions": positions,   # (N, 3) float32
        "scales": scales,         # (N, 3) optional
        "rotations": rotations,   # (N, 4) optional
        "opacities": opacities,   # (N,) or (N,1) optional
        "sh_features": sh_features,  # (N, K) optional
    },
    device="cuda",
)
distances = propagator.propagate_batch([0, 100, 200])
```

`create_propagator` reads `dataset_config` and `ring` from the checkpoint's companion YAML automatically. All kNN parameters come from the dataset config.

### CLI Evaluation

```bash
# FM propagation + GT comparison
python -m geodesic_propagation.evaluate_geodesic \
    --model_path checkpoints/…/best_model.pth \
    --gaussian_output TrainData/…/output \
    --source_indices 0 100 200 \
    --output_dir geodesic_propagation/eval_output

# Per-point model vs GT (bypasses FM — isolates model accuracy)
python geodesic_propagation/evaluate_model_vs_gt.py \
    --train_config models/configs/combined_polynomial_ring3.yaml
```

---

## FM Algorithm

```
Initialize:
  - Source points → VISITED with distance 0
  - Ring-1 neighbors of sources → accept with Euclidean distance to source
    (model is unreliable with only 1 visited context → Euclidean seeding)
  - Ring-2+ wavefront → predict with model

Main loop (until all visited):
  1. Pop minimum wavefront point p' → VISITED
  2. Expand ring-1 neighbors of p' into wavefront (ring-1 expansion, not ring-k)
  3. Re-predict all wavefront points whose ring-k stencil contains p'
     (via reverse neighbor map — handles KNN asymmetry)
```

**Key design**: wavefront expansion uses ring-1 (not ring-k), matching deep_eikonal_revisit. This ensures each new wavefront point has a nearby visited neighbor before being predicted.

**KNN asymmetry**: `ring_neighbors[A]` containing `B` does NOT imply `ring_neighbors[B]` contains `A`. The propagator precomputes a `reverse_ring_neighbors` map so affected wavefront points are correctly identified.

---

## propagate() vs propagate_batch()

| Method | Use | Notes |
|--------|-----|-------|
| `propagate_batch()` | **Preferred** | GPU-batched forward passes, Euclidean seeding, refinement passes |
| `propagate()` | Debug/reference | Sequential, slower, older implementation |

`propagate_batch()` parameters:
- `batch_size`: max Gaussians per model forward pass (default 32)
- `refine_passes`: post-FM re-prediction passes to reduce error accumulation (default 0)
- `blocked_indices`: optional array of Gaussian indices that are permanently excluded from FM — they never enter the wavefront and stay `inf` throughout. Used for `bad_gaussian_indices` (triangle-inequality violators loaded from `gt_geodesic_bad_mask.npz`). Matches the training convention where bad-Gaussian neighbors have their geodesic set to `inf`.
- `refine_interval`: periodic refinement every N visited points (default 0)
- `gt_distances`: (debug) pop wavefront in GT distance order instead of predicted order

---

## GaussianInputBuilder

Wraps dataset config to build model inputs identical to training time. Two-stage normalization happens internally — DO NOT apply it manually before calling `build_input`.

```python
result = builder.build_input(
    point_idx=u,
    all_neighbor_indices=ring_nbrs[u],
    neighbor_distances=distances,         # global (N,) array
    ring1_neighbor_indices=ring1_nbrs[u],
    visited_mask=visited,                 # global bool (N,) array
)
# Returns: (neighborhood, point_features, valid_mask, build_info)
# Returns None if not enough visited context

absolute_dist = builder.denormalize_result(raw_pred, build_info)
```

`build_info` keys: `min_input`, `current_normalization`, `max_dist`, `neighborhood`, `point_features`

### Mesh input (`input_type: mesh`)

For the mesh-vertex track, `GaussianInputBuilder` accepts `faces` and
`input_type='mesh'` (or reads `input_type` from the dataset config). It then
builds **mesh-topology ring neighborhoods** (ring-1 = 1-ring, ring-k = BFS) via
`_compute_mesh_neighborhoods()` instead of KNN, and sets the Stage-1
normalization scale to the per-vertex mean incident-edge length — matching the
mesh patch-generation path. `create_propagator(gaussian_data=...)` passes these
through `gaussian_data` keys:

```python
propagator = create_propagator(
    model_path=...,
    gaussian_data={
        "positions": verts,       # (V,3) mesh vertices
        "faces": faces,           # (F,3) — REQUIRED for input_type=mesh
        "input_type": "mesh",     # or omit and set in the dataset config
        "normals": normals,       # optional, only if attributes include normals
    },
)
```

### Geodesic neighbors (`use_geodesic_neighbors`, mesh track) — 2026-06-30

When the dataset config sets `use_geodesic_neighbors: true`,
`_compute_mesh_neighborhoods` builds ring neighborhoods via the C++
`local_geodesic` FMM (`compute_mesh_geodesic_neighbors`) instead of the plain BFS,
attaching a per-neighbor **geodesic-from-center** map (`self.geo_center`).
`build_input` re-aligns that map to the caller's neighbor order and passes it to
`create_train_example` so inference sort/cull-by-geodesic and the `geodesic_center`
column match training exactly. `ModelHandler` auto-detects the
`geo_center_pos_embed` submodule in the checkpoint and sets
`pos_encoding_type=geodesic_center` + `sort_by=geodesic` + attributes (so a
companion YAML is not strictly required). Opt-in; absent ⇒ unchanged. See
DataSets/CLAUDE.md + `plans/{plan,report}_local_geodesic_neighbors_2026-06-30.md`.

### Boost (`--boost`, model-predicted geodesic-from-center) — 2026-08-01

`run_eval_propagation.py --boost` (mesh track + `use_geodesic_neighbors` only)
replaces the MMP `geo_center` table — neighbor **sort**, **cull**, and the
`geodesic_center` **PE** — with **model predictions**. Hypothesis: the model was
trained on analytic GT (sphere track), so its geodesic-from-center predictions
can beat the polyhedral mesh-MMP values, improving main-FM accuracy.

Flow: (1) MMP table computed as usual (it feeds the boost-stage patches);
(2) `parallel_propagation.LockstepMiniPropagator.boost_geo_center()` runs one
**mini FM propagation per vertex** (center = source at 0, NO ring-1 Euclidean
seeding, full `propagate_batch` semantics incl. reverse-map re-prediction and
the Euclidean/max-visited floor, stop when all `ring_neighbors[c]` visited) —
mini-props run **lockstep in chunks** (`--boost_chunk`, default 8192) so model
forwards form large GPU batches (`--boost_batch_size`, default 1024, independent
of `--batch_size`); (3) the table is swapped in (MMP fallback for any
non-finite entry), neighbors re-sorted ascending by the boosted values, and the
main FM eval runs on it. Lockstep is bit-identical to sequential (mini-props
share no mutable state; asserted in `tests/test_parallel_propagation.py`).

Outputs: eval dir gets a **`_boost` suffix** (never clobbers normal runs);
`boosted_geo_center.npz` (CSR: indptr / neighbor_indices / boosted / mmp /
from_model + stats) is saved beside `propagation_debug.npz`; the log prints
boost-vs-MMP MAE, a per-ring split (sampled), and — on unit spheres
(auto-detected) — MAE of both tables vs **analytic** `arccos`. `--geo_threads`
(default -1 = all cores) caps the C++ MMP OpenMP threads. Strictly opt-in;
without `--boost` the path is byte-identical. See
`plans/{plan,report}_boost_geo_center_2026-08-01.md`.

### Recursive KNN (`use_recursive_knn`)

When the dataset config sets `use_recursive_knn: true`, `_compute_neighborhoods`
builds ring-1 with the small fixed `recursive_k` (default 6, Euclidean or
two-stage symmetric Mahalanobis) and expands to `ring` via the same
`get_neighborhood_by_ring` recursion as training — so the inference neighborhood
is exactly the paper's KNN_{ring, recursive_k} (Eq 15) and matches the
recursive-KNN patch-generation graph. It takes **precedence over the adaptive
branch** and honors `symmetrize_neighbors` / `mahalanobis_candidate_factor`. The
`ring` comes from the checkpoint's companion YAML, as always. Opt-in; absent ⇒
the existing adaptive/fixed path is unchanged.

---

### Local-solver architecture + `--no_floor` (2026-09-18, plan_deep_accurate_solver)

The FM loop is architecture-agnostic (`ModelHandler.predict` → `(B, 1)`). Besides the
transformer it now runs **`DeepAccurateSolver`** (`models/deep_accurate_solver.py`,
`model.architecture: deep_solver` — the residual point-MLP + max-pool local solver of
arXiv:2602.22275v1 Fig. 3; see models/CLAUDE.md). `ModelHandler.load_model` recognises
the solver's state-dict layout, infers its structure from tensor shapes, and resolves the
attribute list from the training YAML's `dataset_config` (validated against the input
width — a mismatch raises). Pass the training YAML via `--train_config`, as always.

`FastMarchingPropagator(..., use_floors=True)` / `create_propagator(..., use_floors=)`:
with `use_floors=False` (CLI **`--no_floor`**) the model output is accepted AS-IS —
no Euclidean-to-source floor, no global max-visited floor, and no clamp to the min
visited-neighbour distance (`GaussianInputBuilder.denormalize_result(...,
clamp_min_input=False)`) — i.e. the paper's Algorithm 1. Works with either architecture;
the default is unchanged (all three floors on). The eval output dir gets a **`_nofloor`**
suffix (like `_boost`) so runs never clobber each other. Sphere launchers:
`scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_{all,tmux}.sh --variant <v>
--model geo_ring4|deep_ring4|deep_ring4_f32c [--no_floor] [--eval_shapes]`.
Tests: `tests/test_deep_solver_inference.py`.

---

### Diagnostics: `--oracle_inputs` and `--oracle_radius` (opt-in)

Two flags of `run_eval_propagation.py` that separate the error of the local update from the
error of the propagation. Absent ⇒ unchanged.
- `--oracle_inputs` — the one-step test: every vertex is predicted once from the EXACT
  distances of its accepted neighbours, so nothing accumulates. Output dir suffix `_onestep`.
- `--oracle_radius R` (2026-12-19) — exact start: a vertex whose true distance is ≤ R is
  accepted with its exact value, the rest is propagated normally
  (`propagate_batch(oracle_radius=, oracle_values=)`). Output dir suffix `_exact<R>`. Cannot be
  combined with `--oracle_inputs`. **No unit test yet.**
Used on E3b (additive factorisation, 2026-12-19): one-step MAE 1.4e-5 at h_min, but with an
exact start to distance 1.0 the error regrows about 8-fold over five mesh steps — the update is
accurate and the propagation unstable.

`formulation: additive_factorization` at inference needs no side-car file: the Euclidean
distances come from the vertex and source positions
(`GaussianInputBuilder.set_src_euclid_distances`); it stops if the run has more than one source.

**Gotcha — stale `knn_cuda` build lock (2026-12-19):** `knn_cuda` compiles its extension on
import behind a lock FILE in the shared conda env
(`…/site-packages/knn_cuda/csrc/_ext/knn/lock`). A process killed during that import (a
preempted allocation) leaves the lock, and every later evaluation waits forever with idle
GPUs. Remove a lock older than a few minutes; the launchers of the `geodesic-experiment-run`
skill do it.

---

## Normalization Consistency

This is the most common source of bugs. The FM input builder calls `create_train_example` (Stage 1) then `GaussianPatchDataset.get_item_from_raw` (Stage 2) — exactly the same path as training. If the dataset config changes (e.g., new `mask_constant`), the model trained on the old config will mismatch.

**Always check**: the checkpoint's companion YAML matches the `dataset_config` being used for inference.

**Mesh-track normalization is verified (2026-06-25).** For `input_type: mesh`,
`scripts/tosca/subdivide_mesh/debug_mesh_normalization.py` empirically confirms the
full chain against a real eval: feeding a `model_vs_gt.csv` `raw_pred` back through
`builder.denormalize_result` reproduces the logged `pred_dist` to **~1e-14**;
Stage-1/2 round-trips ~1e-6; the Stage-1 scale (per-vertex `mean_edge_length_per_vertex`,
global mean since `normalize_per_patch: false`) matches an independent reimpl exactly;
config params (`attributes`/`mask_constant`/`nn_mean`/`max_neighbors`/`ring`/`input_type`)
propagate correctly; and the eval transform is the deterministic
`GaussianPatchCanonicalRotate` (stochastic `SparseContextDropout` stripped via
`INFERENCE_SAFE_TRANSFORMS` — it is **not** `transform=None`). Run that script if a
mesh outlier looks like it might be a normalization artifact rather than a model/GT
effect. (The `analyze-outliers` skill auto-detects mesh eval trees; see its SKILL.md.)

---

## Output Path Convention

`build_eval_output_dir(base, model_path, gaussian_output_path)` → structured path:
```
eval_output/
└── <model_name>/
    └── <texture>/
        └── <shape>/
            └── <resolution>/
```
All four eval scripts use this automatically from `--output_dir`.

---

## Debug Scripts (when something is wrong)

Start with `debug/DIAGNOSIS.md` for documented known issues.

| Script | When to use |
|--------|-------------|
| `debug/debug_model_on_training_data.py` | First sanity check: does the model predict correctly on training data? |
| `debug/debug_model_accuracy_vs_gt_distance.py` | Bypass FM; test model intrinsic accuracy with GT neighbor distances |
| `debug/debug_gt_distances_test.py` | Replace FM distances with GT in model input — isolates FM cascading errors |
| `debug/debug_fm_trace.py` | Step-by-step FM trace; detect distance collapse |
| `debug/debug_normalization.py` | Comprehensive normalization audit (training vs inference path) |
| `debug/debug_accuracy_vs_distance.py` | FM accuracy binned by GT distance |
| `debug/debug_two_pass.py` | Test two-pass: Euclidean Dijkstra → model refinement |

All debug scripts run from project root: `python geodesic_propagation/debug/<script>.py`

Most debug scripts have hardcoded `GAUSSIAN_OUT` / `MODEL_PATH` at the top — edit before running.

---

## Tests

```bash
# Run all tests
pytest geodesic_propagation/tests/ -v

# Run specific test
pytest geodesic_propagation/tests/test_priority_queue.py -v

# With coverage
pytest geodesic_propagation/tests/ -v --cov=geodesic_propagation
```

---

## Known Issues

1. **Small-distance compression**: Model compresses distances near the source (see DIAGNOSIS.md). Current fix: Euclidean seeding for ring-1 source neighbors.
2. **Far-frontier underprediction**: Points with few visited neighbors (~10-11% RE). Expected and difficult to fix without better training data diversity.
3. **Error accumulation**: Cascading errors as FM propagates further. `refine_passes` parameter helps but adds compute.
4. **Check `eval_output/` for current accuracy numbers** — they may be more up-to-date than this file.
