# Plan: TOSCA Multi-Level Mesh Track — Downsampling, Geodesic GT, and Mesh-Vertex Transformer Support

---

## Metadata

| field        | value |
|--------------|-------|
| author       | Claude (agent session) |
| created      | 2026-06-06 |
| status       | DRAFT — awaiting approval |
| workspace    | `/home/rotem.shezaf/RaDe-GS` |
| runtime env  | conda `geo_splat` (`/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python`) |
| GPU/SLURM    | `srun --nodelist=gipdeepNN --gres=gpu:1`; heavy jobs gated on user go-ahead |

---

## TL;DR

A **new mesh-vertex track** parallel to the existing Gaussian track. We take each TOSCA shape's
butterfly-subdivided mesh, **anisotropically remesh** it to a ~2M-vertex **level 0**, then build a
**nested hierarchy** of decimated meshes (levels 1–6 at 160k/80k/40k/20k/10k/5k vertices) where each
level's vertices are a **strict subset** of the level above — so every vertex lies exactly on the
level-0 surface and geodesic transfer between levels is pure index subsetting (no interpolation).
Ground-truth geodesics are computed once on level 0 with **exact VTP** from **32 FPS sources** chosen
on the lowest-res level, then restricted to each level. The existing transformer pipeline
(`create_train_example`, `GaussianPatchDataset`, patch generator, `input_builder`, `fast_marching`)
gains an `input_type: mesh` path that uses **mesh-topology rings** (ring-1 = 1-ring neighbors, no KNN)
and **xyz-only** features (normals / euclidean-distance optional).

Two NEW split scripts (mesh creation, geodesic) live in `GenerateData/tosca_mesh/`; a new
`scripts/tosca/subdivide_mesh/` holds SLURM parallelization `.sh` launchers. Everything downstream is
**added to existing code**, not new scripts.

---

## Decisions (from 24-question Q&A)

| Topic | Decision |
|-------|----------|
| Input domain | **Mesh vertices** (pure geometry); no Gaussian splatting in this track |
| Level 0 | The butterfly-subdivided high-res mesh, **anisotropically remeshed** to a ~2,000,000-vertex base (**hard cap 3.3M**). Prefer the existing subdivided mesh closest to 2M *as-is*; high-res base preferred, else low-res |
| Subdivision (when base must be built) | **Butterfly** default; **√3** option for shapes where butterfly's vertex-count control is poor; explicit `--subdiv_steps` overrides |
| Levels | L0 = original (~2M); **L1–L6 = 160k, 80k, 40k, 20k, 10k, 5k** |
| Nesting | Each level's vertices ⊆ level above (strict subset) ⇒ exactly on surface; never skip a level |
| Decimation | **Chained `vtkDecimatePro`** (pyvista/VTK vertex-removal): verify subset ⊆ original, preserve manifold/topology, splitting off. **±2%** vertex-count tolerance |
| Anisotropic remesh (L0) | **pymeshlab adaptive isotropic explicit remeshing** (curvature-adaptive edge length) + **closest-point projection onto the butterfly surface**. *(Flagged for confirmation — see Open Items.)* |
| Geodesic algorithm | **VTP exact** (`distance/external/vtp`); fall back to heat method only if 2M proves intractable |
| Sources | **32**, FPS-sampled on the **lowest-res level (L6)**; by nesting they are exact vertices of every level |
| Transfer | **Subset restriction** of level-0 distances (no barycentric); per-level `gt_geodesic.npz` + `level→level0` index map |
| Validation | Validate **L0 + all levels**; focus on **VTP correctness** + **index translation across resolutions** (slivers/embedding are non-issues here) |
| Normals | **Cotangent-Laplacian mean-curvature normal**, normalized, outward-aligned, with area-weighted fallback; stored per level |
| KNN | `input_type: mesh` ⇒ **mesh-topology rings** (ring-1 = edge neighbors, ring-k = BFS), **no KNN, no Mahalanobis**. `input_type: point_cloud` ⇒ existing Euclidean KNN |
| Attributes | **`[xyz]` only** by default; `normals` and `euclidean_distances` optional |
| Scripts | One parametrized `.py` (shape arg), **split** into mesh-creation + geodesic, in `GenerateData/tosca_mesh/`; SLURM `.sh` in new `scripts/tosca/subdivide_mesh/` (NO benchmark/protected_remesh/render). Rest of pipeline = **add mesh support to existing code** |
| Data layout | `TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>_v<count>/` → `mesh.ply`, `normals.npz`, `gt_geodesic.npz`, `level_map.npz` |
| Dataset selection | Driven by a mesh **sources `.txt`** (analog of `tosca_all_ncc_3d.txt`); create **example** dataset + model configs from the active TOSCA config |
| Scope | Enable mesh support across patches/train/propagation **+ tests + example configs**; downsample **one** shape (cat0) to validate after tests; **no heavy training/eval** launched without go-ahead |
| Testing | **Unit + tiny synthetic (icosphere) integration**, plus a real cat0 test after the one-shape downsample |
| Compute | **SLURM-aware** launchers (`--node/--gpus/--cpus/--time/--dry_run`); **ask before heavy 2M-vertex jobs** |
| Docs | Update `GenerateData/`, `DataSets/`, `geodesic_propagation/` CLAUDE.md + top-level CLAUDE.md + relevant README |

---

## Target Data Layout

```
TrainData/TOSCA/mesh_multilevel/
└── <shape>/                         # e.g. cat0
    ├── level_0_v<~2M>/
    │   ├── mesh.ply                 # anisotropically remeshed, projected to butterfly surface
    │   ├── normals.npz              # cotangent-Laplacian per-vertex normals (V,3)
    │   ├── gt_geodesic.npz          # dvert (32, V), source_vertex_indices (32,), source_positions
    │   └── level_map.npz            # identity for L0
    ├── level_1_v160000/
    │   ├── mesh.ply                 # vertices ⊆ level_0
    │   ├── normals.npz
    │   ├── gt_geodesic.npz          # = level-0 distances restricted to this level's vertices
    │   └── level_map.npz            # to_level0 (this_V,) int64 ; from_level_above (this_V,) int64
    ├── level_2_v80000/  …  level_6_v5000/
```

**`gt_geodesic.npz` keys (mesh variant):**
| key | shape | desc |
|-----|-------|------|
| `dvert` | (n_sources, V) f32 | geodesic from each source to each vertex of this level |
| `source_vertex_indices` | (n_sources,) i64 | source vertex IDs *in this level's indexing* |
| `source_positions` | (n_sources, 3) f64 | source 3D positions (identical across levels) |
| `source_level0_indices` | (n_sources,) i64 | source vertex IDs in level-0 indexing |

**`level_map.npz` keys:** `to_level0` (V,) i64 — for each vertex of this level, its index in level 0.

---

## Phase 1 — Mesh Creation (`GenerateData/tosca_mesh/`)

**New files**
- `GenerateData/tosca_mesh/__init__.py`
- `GenerateData/tosca_mesh/mesh_levels_lib.py` — shared library:
  - `select_or_build_base_mesh(shape, data_root, base_target=2_000_000, max_verts=3_300_000, scheme='butterfly', steps=None, prefer='high_res')` → `(verts, faces)`.
    Enumerate existing meshes (raw + `*_subdivide_butterfly_N_*` + low_res); pick the one **closest to `base_target` and ≤ `max_verts`**; if none reaches the band, subdivide the best base (butterfly/√3, estimated steps) without exceeding `max_verts`. Reuse `GenerateData/utils/mesh_subdivision.py`.
  - `anisotropic_remesh_to_surface(verts, faces, target_verts, ref_verts, ref_faces)` → `(verts0, faces0)`.
    pymeshlab adaptive isotropic explicit remeshing to ~`target_verts`, then project every output vertex to the closest point on the reference (butterfly) surface via `find_closest_mesh_faces_barycentric` (trimesh/CGAL) → guarantees on-surface. This produces **level 0**.
  - `decimate_subset(verts, faces, target_verts, tol=0.02)` → `(sub_verts, sub_faces, parent_index)`.
    `pyvista` `decimate_pro(reduction, preserve_topology=True, splitting=False)`; binary-search reduction to hit `target_verts ± tol`; map survivors back to parent indices by exact position match (KDTree, atol≈1e-9). Assert subset.
  - `build_level_hierarchy(verts0, faces0, targets=(160000,80000,40000,20000,10000,5000), tol=0.02)` → list of `(verts, faces, to_level0)`. Chains `decimate_subset` (Lk from Lk-1) and composes index maps to level 0. Asserts nesting Lk ⊆ Lk-1 ⊆ … ⊆ L0.
  - `cotangent_vertex_normals(verts, faces)` → `(V,3)` mean-curvature normal (libigl `cotmatrix`/`massmatrix`), normalized, area-weighted fallback for ~0 rows, sign-aligned outward (flip against area-weighted normal if needed).
  - `save_level(out_dir, level_idx, verts, faces, normals, to_level0)`.
- `GenerateData/tosca_mesh/create_mesh_levels.py` — CLI driver (thin):
  - Args: `--shape` (or `--shapes_list <txt>`), `--data_root TrainData/TOSCA`, `--out_root TrainData/TOSCA/mesh_multilevel`, `--base_target 2000000`, `--max_verts 3300000`, `--subdiv_scheme butterfly|sqrt3`, `--subdiv_steps INT`, `--targets 160000 …`, `--tolerance 0.02`, `--prefer high_res|low_res|auto`, `--overwrite`, `--dry_run`.
  - Flow per shape: base → anisotropic remesh → L0 → hierarchy → normals per level → save. Writes a `manifest.json` (per-level vertex/face counts, subset-check results).

**Tests** `GenerateData/tests/test_mesh_levels.py` (synthetic icosphere, ~5k verts, small targets):
nesting (Lk ⊆ Lk-1 by index map), on-surface (max dist of Lk verts to L0 surface ≈ 0), manifold/edge-manifold check, vertex-count within tolerance, cotangent normals unit-length & roughly radial on a sphere, index-map round-trip.

---

## Phase 2 — Geodesic GT (`GenerateData/tosca_mesh/`)

**New files**
- `GenerateData/tosca_mesh/mesh_geodesic_lib.py`:
  - `fps_sources_on_level(verts, n=32, seed=0)` → indices on the lowest-res level (reuse `utils/misc.fps_gs` or geodesic-FPS).
  - `compute_vtp_multi_source(verts0, faces0, source_idx0)` → `(n_sources, V0)` via `distance/external/vtp` (`exact_geodesic_via_vtp_vertex_distance`), per-source loop with progress/caching.
  - `restrict_to_level(d0, to_level0)` → `(n_sources, Vk)` subset transfer.
  - `save_geodesic(out_dir, dvert, source_idx_this_level, source_idx0, source_positions)`.
- `GenerateData/tosca_mesh/compute_mesh_geodesic.py` — CLI driver (thin, simplified vs. the Gaussian one: no embedding/projection/orphan logic):
  - Args: `--dataset_txt <mesh sources txt>` (or `--shape`), `--mesh_root TrainData/TOSCA/mesh_multilevel`, `--num_sources 32`, `--method vtp`, `--fps_seed 0`, `--validate`, `--dry_run`.
  - Flow: load L6 (lowest) → FPS 32 sources → map sources to L0 indices (via `to_level0`) → VTP on L0 → write L0 `gt_geodesic.npz` → for each Lk: restrict + remap source indices → write per-level npz. Optionally run validation.

**Tests** `GenerateData/tests/test_mesh_geodesic_transfer.py`:
on the icosphere, verify (a) VTP source→self = 0, symmetry on shared sources, Euclidean ≤ geodesic; (b) **index translation**: `dvert_Lk[s, j] == dvert_L0[s, to_level0[j]]`; (c) source positions identical across levels.

**Validation** reuse the `validate-geodesic` skill / `step7b` checks per level; emphasize index-translation correctness.

---

## Phase 3 — Orchestration (`scripts/tosca/subdivide_mesh/`)

**New files** (mirroring the butterfly scripts' tmux/SLURM idiom, with `--node/--gpus/--cpus/--time/--session/--dry_run`):
- `scripts/tosca/subdivide_mesh/create_mesh_levels_parallel.sh` — one job per shape from a shapes list → `create_mesh_levels.py`.
- `scripts/tosca/subdivide_mesh/compute_mesh_geodesic_parallel.sh` — one job per shape → `compute_mesh_geodesic.py`.
- `DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh.txt` — dataset list of `<shape>/level_<N>_v<count>` entries (the geodesic + dataset selector).
- `scripts/tosca/subdivide_mesh/README.md` — what's included and excluded (no benchmark/remesh/render).

---

## Phase 4 — Dataset & Mesh-Topology Rings (`DataSets/`, `GenerateData/utils/`)

**`GenerateData/utils/data_generation_utils.py`** (add, don't break existing):
- `mesh_topology_ring1(faces, n_vertices, symmetrize=True)` → `Dict[int, np.ndarray]` 1-ring adjacency from faces.
- `get_all_points_nbrs_single_ring_mesh(faces, n_vertices, ring)` → `(ring1_nbrs, ring_nbrs)` using `mesh_topology_ring1` + existing `get_neighborhood_by_ring` (BFS to ring-k). No adaptive-k, no Mahalanobis.

**`DataSets/utils/training_patches_helpers.py`** (`create_train_example`, `GaussianData`, `PatchConfig`):
- Allow `GaussianData` with only `positions` (+ optional `normals`); attribute loop already gates on the `attributes` list, so `[xyz]` reads only positions. Add guard: in mesh mode, assert no Gaussian-only attribute (scale/opacity/rotation/sh/sdf) is requested.
- No geometry-math changes — Stage-1 normalization is identical.

**`DataSets/create_tosca_training_patches.py`** (extend; the user's "add mesh support to existing"):
- Read `input_type` from config. If `mesh`:
  - Load per-level `mesh.ply` (verts, faces), `normals.npz`, `gt_geodesic.npz`, `level_map.npz` for each entry in the sources `.txt`.
  - Build rings via `get_all_points_nbrs_single_ring_mesh` (topology), set `use_mahalanobis=False`.
  - Targets/sources come from `dvert`/`source_vertex_indices`; `per_point_nn_distances` = mean 1-ring edge length (for Stage-1 scaling) computed from topology.
  - Reuse `generate_training_examples` unchanged downstream.

**`DataSets/gaussian_dataset.py`** (`GaussianPatchDataset`):
- Accept/store `input_type` from config (default `point_cloud`); thread to attribute validation and `get_item_from_raw`. The `.npy` patch format is identical, so loading/normalization is unchanged. Add `input_type='mesh'` acceptance so inference (`input_builder`) can read it back.

**`DataSets/utils/config_utils.py`**: recognize new keys `input_type`, `knn_mode` (mesh|euclidean), `mesh_root`.

**Example configs**
- `DataSets/configs/tosca/subdivide_mesh/combined_tosca_mesh.yaml` — based on active `combined_tosca_all_ncc_3d.yaml`; `input_type: mesh`, `attributes: [xyz]`, `rings: [2,3]`, sources txt path, `mesh_root`.
- `models/configs/subdivide_mesh/combined_tosca_mesh.yaml` — based on the active TOSCA model config; input dim derived from `attributes` (xyz ⇒ 3 + geodesic).

**Tests**
- `DataSets/tests/test_mesh_topology_rings.py` — 1-ring correctness on a known small mesh; ring-2/3 BFS; symmetry.
- `DataSets/tests/test_create_train_example_mesh.py` — mesh-mode example build on a synthetic mesh, xyz-only entry size = 3 (+1 geodesic), normals-optional path, get_item_from_raw round-trip.

---

## Phase 5 — Propagation / Inference (`geodesic_propagation/`)

**`geodesic_propagation/input_builder.py`** (`GaussianInputBuilder`):
- Accept `faces` + `input_type`. When `input_type == 'mesh'`, `_compute_neighborhoods` uses `get_all_points_nbrs_single_ring_mesh` (topology) instead of `ring1_neighbors_gaussians` (KNN). `positions` = mesh vertices; `normals` optional.

**`geodesic_propagation/fast_marching.py`** (`create_propagator`):
- `gaussian_data` gains optional `faces` and `input_type`; pass through to the builder. FM loop and Euclidean ring-1 source seeding are unchanged (ring-1 now = mesh 1-ring).

**Tests** `geodesic_propagation/tests/test_mesh_input_builder.py` + `test_mesh_propagation.py`:
builder with `input_type='mesh'` on a synthetic mesh produces correct topological neighborhoods; a short propagation on the icosphere with a mock/identity model runs end-to-end and respects ring-1 topology.

---

## Phase 6 — End-to-End Validation

1. Run the full unit + synthetic-integration suite (Phases 1–5).
2. **Downsample one real shape (cat0)** via `create_mesh_levels.py` (login node if light, else `srun`; ask first if heavy) → verify nesting/on-surface/normals + `manifest.json`.
3. Compute geodesic on cat0 L0 (VTP, 32 sources) — **ask before launching** (2M verts) — validate L0 + levels.
4. Generate a small patch set on cat0 mesh levels; smoke-test `GaussianPatchDataset` load + one `create_propagator` step.
5. Report findings; **stop and report** on any suspicious data (counts, NaN/Inf, non-subset) per policy.

---

## Phase 7 — Documentation

- `GenerateData/CLAUDE.md` — new `tosca_mesh/` track (mesh creation + geodesic), data layout, npz formats.
- `DataSets/CLAUDE.md` — `input_type: mesh`, topology rings, xyz-only attributes, example configs.
- `geodesic_propagation/CLAUDE.md` — mesh input path for `input_builder`/`create_propagator`.
- top-level `CLAUDE.md` — add the mesh track to the module map + pipeline.
- `scripts/tosca/subdivide_mesh/README.md` + relevant README updates.
- **Final report** in `plans/report_tosca_mesh_multilevel_<date>.md`.

---

## Open Items / Risks (to confirm or watch)

1. **Anisotropic remesh backend** — recommending pymeshlab adaptive isotropic explicit remeshing + surface projection (CGAL python binding availability is uncertain in `geo_splat`). Will confirm the actual filter/params on first run; alternative is the repo's existing CGAL remesh path if importable.
2. **VTP on ~2M vertices** — exact MMP memory/time is the main feasibility risk; if a single source is intractable, fall back to libigl heat method (already installed) and note the accuracy trade-off. Gated on user go-ahead.
3. **`decimate_pro` strict subset** — must verify VTK returns only original vertices (splitting off, preserve_topology on); asserted in tests + per-shape manifest.
4. **Stage-1 normalization scale in mesh mode** — `per_point_nn_distances` is defined from mesh 1-ring edge lengths; confirm this matches the model config's expectation.
5. **Cotangent normals on decimated (non-C2) levels** — fallback path matters more on coarse levels than on the C2 butterfly L0.

---

## Status Log

- 2026-06-06: Plan drafted from 24-question Q&A. Awaiting approval before Phase 1.
