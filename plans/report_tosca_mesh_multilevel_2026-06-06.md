# Report: TOSCA Multi-Level Mesh Track — Implementation

**Date:** 2026-06-06  **Plan:** [plan_tosca_mesh_multilevel_transformer_2026-06-06.md](plan_tosca_mesh_multilevel_transformer_2026-06-06.md)
**Status:** Code + tests + scripts + configs + docs complete. cat0 downsample run as validation. Geodesic VTP run gated on user go-ahead.

---

## What was built

A new **mesh-vertex geodesic track** for TOSCA (pure geometry; no Gaussian
splatting, rendering, or embedding), implemented as a thin per-shape CLI over a
shared library, with mesh support added to the *existing* dataset / patch /
propagation code (not new forks).

### New files

| Path | Role |
|------|------|
| `GenerateData/tosca_mesh/__init__.py` | package |
| `GenerateData/tosca_mesh/mesh_levels_lib.py` | base selection → CGAL remesh (L0) → nested `vtkDecimatePro` (L1-6) → cotangent normals → save |
| `GenerateData/tosca_mesh/create_mesh_levels.py` | CLI: build mesh hierarchy (`--shape`/`--shapes_list`, `--validate`, `--dry_run`) |
| `GenerateData/tosca_mesh/mesh_validation.py` | sliver stats + nesting containment checks |
| `GenerateData/tosca_mesh/mesh_geodesic_lib.py` | FPS sources, VTP on L0, subset-restriction transfer, index maps |
| `GenerateData/tosca_mesh/compute_mesh_geodesic.py` | CLI: geodesic GT + transfer (`--validate`) |
| `scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh` | round-robin `srun` dispatch (mesh build) |
| `scripts/tosca/subdivide_mesh/compute_mesh_geodesic_all.sh` | round-robin `srun` dispatch (geodesic, heavy) |
| `scripts/tosca/subdivide_mesh/README.md` | stage overview (excludes benchmark/remesh/render) |
| `DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh_shapes.txt` | 17 active shapes |
| `DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh.txt` | dataset selector (`<shape>/level_<N>`) |
| `DataSets/configs/tosca/subdivide_mesh/combined_tosca_mesh.yaml` | example dataset config (`input_type: mesh`) |
| `models/configs/subdivide_mesh/combined_tosca_mesh_ring3.yaml` | example model config |
| `GenerateData/tests/test_mesh_levels.py` | 10 tests (subset/nesting/normals/sanitize/CGAL smoke) |
| `GenerateData/tests/test_mesh_geodesic.py` | 7 tests (FPS, index translation, transfer, IO; VTP smoke opt-in) |
| `DataSets/tests/test_mesh_topology_rings.py` | 4 tests (1-ring vs trimesh, BFS, edge length) |
| `DataSets/tests/test_mesh_patches.py` | 3 tests (mesh patch gen + dataset load + attr guard) |
| `geodesic_propagation/tests/test_mesh_input_builder.py` | 4 tests (mesh rings, build_input) |

### Modified files (mesh support added; existing behavior preserved)

| Path | Change |
|------|--------|
| `GenerateData/utils/data_generation_utils.py` | `mesh_topology_ring1`, `get_all_points_nbrs_single_ring_mesh`, `mean_edge_length_per_vertex` |
| `DataSets/create_tosca_training_patches.py` | `--input_type`/`--mesh_root`, `resolve_mesh_level_dirs`, `process_single_mesh_level`, mesh branch in `process_single_source` |
| `DataSets/utils/training_patches_helpers.py` | `merge_config_with_args`: pass through `input_type`/`mesh_root` |
| `DataSets/gaussian_dataset.py` | store `self.input_type` from config |
| `geodesic_propagation/input_builder.py` | `faces`/`input_type` args + `_compute_mesh_neighborhoods` |
| `geodesic_propagation/fast_marching.py` | `create_propagator` passes `faces`/`input_type`/`normals` |
| `CLAUDE.md`, `GenerateData/CLAUDE.md`, `DataSets/CLAUDE.md`, `geodesic_propagation/CLAUDE.md` | mesh-track docs |

---

## Design (as implemented, per Q&A decisions)

1. **Level 0** = existing butterfly mesh closest to ~2M verts (cap 3.3M), CGAL
   `isotropic_remeshing` (the "anisotropic remeshing" step; keeps verts on the
   input surface). Low-res-only shapes are butterfly/√3-subdivided up first.
2. **Levels 1-6** (160k/80k/40k/20k/10k/5k) via chained `vtkDecimatePro`
   (vertex removal, `splitting=False`), each snapped back to **exact parent
   vertex indices** → each level is a strict subset of the level above (and of
   L0). Verified by the nesting-containment check.
3. **Geodesic GT**: 32 FPS sources on the **lowest-res level** (so each source
   is an exact vertex of every level), exact **VTP** on L0, then per-level
   `dvert_Lk = D0[:, to_level0_Lk]` — pure index subsetting, zero transfer error.
4. **Normals**: cotangent-Laplacian mean-curvature normals (libigl), area-
   weighted fallback, stored per level.
5. **Dataset/KNN**: `input_type: mesh` ⇒ mesh-topology rings (ring-1 = 1-ring,
   ring-k = BFS), **no KNN/Mahalanobis**; `attributes: [xyz]` default (normals
   optional). The patch `.npy` format is identical to the point-cloud track.

---

## Test results

All **28 new mesh tests pass** (run per-directory; pytest cannot collect two
`tests` packages at once — a pre-existing repo structure quirk):

- `GenerateData/tests/test_mesh_levels.py` + `test_mesh_geodesic.py`: 16 passed, 1 skipped (VTP smoke, opt-in via `RUN_VTP_SMOKE=1`).
- `DataSets/tests/test_mesh_topology_rings.py` + `test_mesh_patches.py`: 7 passed.
- `geodesic_propagation/tests/test_mesh_input_builder.py`: 4 passed.
- `DataSets/tests/test_gaussian_dataset.py` (edited module regression): 35 passed.

### Pre-existing failures (NOT from this work)

The `merge-upstream` branch has substantial uncommitted WIP. These failures
reproduce **without** the mesh changes (verified by stashing my edits) and are
unrelated to the mesh track:
- `geodesic_propagation/tests/test_fast_marching.py` ×3 — WIP `_source_positions`/
  `_euclidean_floor` refactor not initialized on the direct `_make_propagator`
  path.
- `geodesic_propagation/tests/test_input_builder.py::...test_no_visited_gives_at_most_one_valid` ×1.
- `DataSets/tests/test_training_patches_helpers.py` ×3 — WIP padding tests.

---

## cat0 validation run

`srun` on gipdeep13: `create_mesh_levels.py --shape cat0 --validate`.
- Base: `mesh_high_res_..._subdivide_butterfly_3_...ply` (1,783,088 v) used as-is.
- CGAL remesh → **level 0 = 2,408,809 v** in ~5.4 min (≤ 3.3M cap). *(Note:
  area-based `target_edge` slightly overshoots 2M; well within cap. Tune the
  edge factor if exactly ~2M is wanted.)*
- Levels 1-6 via chained `vtkDecimatePro`, **all with `snap_max = 0.0`** (exact
  subset). Total 7 levels in 493s (~8.2 min).

| level | verts | err vs target | min angle | <1° frac | subset | pos_err |
|------:|------:|--------------:|----------:|---------:|:------:|--------:|
| 0 | 2,408,809 | — | 6.62° | 0.000% | ✓ | 0.0 |
| 1 | 160,283 | +0.18% | 0.019° | 0.286% | ✓ | 0.0 |
| 2 | 80,152 | +0.19% | 0.022° | 0.319% | ✓ | 0.0 |
| 3 | 40,152 | +0.38% | 0.141° | 0.319% | ✓ | 0.0 |
| 4 | 20,152 | +0.76% | 0.250° | 0.249% | ✓ | 0.0 |
| 5 | 10,153 | +1.53% | 0.252° | 0.432% | ✓ | 0.0 |
| 6 | 5,154 | +3.08% | 0.309° | 0.763% | ✓ | 0.0 |

- **Validation: `nesting_ok=True`, `sliver_ok=True`.** Every level is an exact
  subset of the level above (`pos_err = 0`), confirming the core invariant.
- Note: level 6 lands at +3.08% (just above the ±2% target) — `vtkDecimatePro`
  granularity is coarse at ~5k verts; the binary search hit `max_tries`. Raise
  `max_tries` or relax the coarsest target if exact ±2% is required.

---

## How to run the full pipeline

```bash
# 1. Build meshes (CPU; one shape or all)
python -m GenerateData.tosca_mesh.create_mesh_levels --shape cat0 --validate
bash scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh --dry   # then without --dry

# 2. Geodesic GT (HEAVY VTP on ~2M verts — via SLURM)
bash scripts/tosca/subdivide_mesh/compute_mesh_geodesic_all.sh --shape cat0 --time 06:00:00

# 3. Patches (mesh mode)
python DataSets/create_tosca_training_patches.py \
    --config DataSets/configs/tosca/subdivide_mesh/combined_tosca_mesh.yaml

# 4. Train
python models/train_gaussian_patch_transformer.py \
    --train_config models/configs/subdivide_mesh/combined_tosca_mesh_ring3.yaml
```

---

## Open items / notes

1. **VTP on ~2.4M verts** not yet run (awaiting user go-ahead for a 1-source check).
2. **`target_edge` calibration**: remesh overshoots the 2M target by ~20% (still
   ≤ cap). A small factor (×1.1 on `target_edge`) would land closer to 2M if desired.
3. The low-res-only subdivide path (e.g. gorilla0) is covered by unit tests but
   not exercised on real data here; the active 17-shape list's gorillas (5,8)
   have butterfly_3 and use the "existing-as-is" path.
4. Decimation uses `preserve_topology=True` first, falling back to `False` only
   if the vertex target is unreachable — logged per call.
