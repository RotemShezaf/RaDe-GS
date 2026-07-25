# HANDOFF — TOSCA mesh-vertex butterfly pipeline (state as of 2026-06-15)

Full state so a fresh session can continue without re-deriving anything.

## Goal
Pure-geometry TOSCA track: predict geodesics on **mesh vertices** (xyz + normals,
no Gaussians/rendering). Per shape, build a multi-resolution mesh hierarchy by
**butterfly subdivision with source-only pinning**, compute exact VTP geodesics on
the finest level (L0) and transfer (barycentric + exact at pinned sources) to all
levels. Then train the transformer per level.

## ACTIVE builder = `butterfly` (finalized + validated 2026-06-15)
`GenerateData/tosca_mesh/mesh_levels_lib.py` :: `build_butterfly_levels` (called by
`process_shape(builder="butterfly")`, default). Legacy builders (`remesh`,
subset-QEM, quadric) are kept in the file but NOT used.

### Finalized config (CLI defaults in `create_mesh_levels.py`)
| param | value | meaning |
|-------|-------|---------|
| omega | 0.4 | butterfly tension, HIGH family |
| low_omega | 0.5 | butterfly tension, LOW family (swept: best similarity+smoothness balance) |
| high_steps | 3 | high base (~28k) ×4³ → 28k,112k,446k,1.78M |
| high_skip | [2] | drop the 446k level → high family = 28k,112k,1.78M (L0) |
| low_steps | 3 | high+low LOW family: 3.4k,13.6k,54k,218k (fills both high gaps) |
| low_only_steps | 5 | low-only: 3.4k…→3.48M finest (>1M) |
| low_only_omega | 0.6 | extra smoothing for low-only |
| low_base_target | 3400 | low base vertex count |
| wrap_alpha_div | 120 | fine alpha-wrap for fragmented low bases |
| num_sources | 64 | FPS source pool (pinned) |

### Level structure (sorted by vertex count; L0 = finest = geodesic VTP ref)
- **high+low (7 levels):** 1.78M(L0,high), 218k(low), 112k(high), 54k(low), 28k(high), 13.6k(low), 3.4k(low)
- **low-only (6 levels):** 3.48M(L0), 870k, 218k, 54k, 13.6k, 3.4k

### LOW base construction (`_make_low_base`)
- **high+low:** DECIMATE the high mesh (quadric) → ~3.4k, keep largest comp. Clean +
  faithful to high (~0.06–0.09% bbox). **Fixes victoria0** (raw low was 7.3% garbage).
- **low-only fragmented** (largest comp < 0.97, e.g. lioness 60+ pieces): fine
  **alpha-wrap (α=diag/120)** → 1 watertight comp → decimate → ~3.4k.
- **low-only clean:** raw low mesh as-is.

### Sources (`select_butterfly_sources` + `embed_points_in_mesh` + `_butterfly_family_pinned`)
- FPS `num_sources` on the HIGH base (real high verts → no high slivers); keep only
  those whose projection onto the LOW base has barycentric coords in [0.2,0.8]
  (interior → sliver-safe embed).
- Embed the **high source position AS-IS** into the low base (3-split) → sources are
  **byte-identical across both families** (srcErr=0 everywhere).
- Pinning: butterfly ω>0 moves vertices, so after each subdivision step the 64
  source rows are reset to exact (`_butterfly_family_pinned`). All other verts smooth.

### Normals (FIXED 2026-06-15)
`cotangent_vertex_normals` now returns **robust geometric (angle-weighted) normals**,
NOT mean-curvature (which spiked at slivers). Embedded in **every mesh.ply** (nx,ny,nz)
+ saved to normals.npz. (`save_mesh(..., normals=)`.)

### Geodesic (`mesh_geodesic_lib.compute_and_save`, `compute_mesh_geodesic.py`)
VTP on L0 (finest) from the pinned sources → for each other level: **barycentric
transfer** of D0 (closest L0 triangle, CGAL) + **exact override** at the pinned
source vertices. Resumable (num_sources pool, current_sources batches, merge).
VTP cost: 1.78M ≈ 100s/src; 3.48M ≈ heavy (parallelize per-source across SLURM).

## Data
- **High-res `.off`** (80 shapes, 9 animals) processed into `processed/<shape>/` via
  `preprocess_tosca.py --off_dir TrainData/TOSCA/matlab/high_res_off_files`
  (mesh_high_res_arc*.ply + normals). 65/90 selected shapes are now high-res.
- **90-shape list** (balanced, high-first, low-res-by-quality, keep low-only animals):
  `DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh90_shapes.txt`
  = **65 high + 25 low** across 12 animals (cat9 centaur6 david9 dog9 gorilla10 horse9
  lioness9 michael9 seahorse6 shark1 victoria10 wolf3). Old list backed up `*.OLD_*.txt`.
- Output: `TrainData/TOSCA/mesh_multilevel/<shape>/` — `level_<N>_v<count>/{mesh.ply,
  normals.npz,source_map.npz,gt_geodesic.npz}`, `sources.npz`, `manifest.json`.

## How to run
```bash
# build ONE shape (butterfly defaults)
python -m GenerateData.tosca_mesh.create_mesh_levels --shape cat0 --overwrite
# build ALL 90 (parallel srun) — see scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh
# geodesic (heavy VTP, SLURM): python -m GenerateData.tosca_mesh.compute_mesh_geodesic --shape <s> --num_sources 64 --current_sources 32 --validate
# validate the butterfly build (mesh-only): GenerateData/tosca_mesh/_shape_pipeline_validate.py <shape> <n_geo_src>
```
Env: `geo_splat`. Heavy jobs via `srun`. openmesh installed (legacy subset builder only).

## Validation (all PASS, 2026-06-15)
- **cat0** (high+low): 7 levels, srcErr=0, low↔high ≤0.1%, normals in ply, geodesic ok.
- **cat1** (high+low now): clean.
- **lioness2** (low-only fragmented): wrap+decimate → 6 levels, L0=3.48M, <10° 0.55–3.09%,
  srcErr=0, geodesic ok (VTP works on 3.48M).
- victoria0 low↔high: 7.3% (raw) → 0.085% (decimate-from-high).

## Key decisions / rationale
- **Taubin smoothing DROPPED** — it *hurts* low↔high similarity (0.1→0.6% as iters rise)
  and gives no subdivided-level smoothness gain.
- **low_omega=0.5** — swept {0,0.2,0.4,0.6,0.8}: similarity flat & excellent (≤0.014%),
  smoothness improves with ω; 0.5 = balance.
- **decimate-from-high low base** — kills the raw low ⊄ high mismatch (victoria0).
- **alpha=diag/120 wrap** — merges even 67-piece lioness to 1 comp with best fidelity;
  decimate after so the base stays ~3.4k.
- **geometric normals** — mean-curvature normals spiked at slivers (visible in ply).

## Full 90-shape BUILD + VALIDATION (2026-06-15)
**Build** — all 90 built with the butterfly builder:
```bash
bash scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh \
  --shapes_file DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh90_shapes.txt \
  --nodes "gipdeep12 gipdeep9 gipdeep7 gipdeep10" --cpus 8 --mem 80G --max_parallel 12 --overwrite
```
(The dispatch now `rm -rf`s each shape dir first, then builds with butterfly defaults;
NO legacy `--validate`.) First pass: 72/90 OK; 18 failed in `select_butterfly_sources`
("only N sources satisfy the low-embed barycentric constraint"). FIX applied: source
selection is now **ADAPTIVE** — escalating FPS pool (12→30→50→60×) + graceful bary_lo
fallback (0.2→0.15→0.10). Rebuilt the 18 → **90/90 built**.

**Validation** — mesh-only, one srun job per shape + aggregate:
```bash
bash scripts/tosca/subdivide_mesh/validate_mesh_all.sh \
  --shapes_file .../tosca_mesh90_shapes.txt --nodes "gipdeep12 gipdeep9 gipdeep7 gipdeep10"
# per-shape: GenerateData/tosca_mesh/_validate_mesh_only.py <shape> -> <shape>/mesh_validation.json
```
Checks per shape: sources pinned byte-exact, normals in every ply, components,
non-manifold edges, sliver fractions, low↔high surface similarity, finest>1M (low-only).
**Result: 87/90 PASS.** 3 FAIL on NON-MANIFOLD edges only (sources/normals OK):
- **david7** (2016 nm), **seahorse4** (2016 nm): raw low base used (frac≥0.97) but the raw
  scan has a non-manifold edge + >1 FACE-component → not wrapped → butterfly propagates it.
- **gorilla20** (63 nm): wrapped clean, but `decimate_quadric` introduced 1 non-manifold edge.

### PENDING FIX (diagnosed, NOT yet applied) for the 3 non-manifold fails
In `mesh_levels_lib._make_low_base`:
1. **Extend the wrap trigger** to also fire on `count_face_components>1` OR
   `nonmanifold_edges>0` (not just `largest_component_fraction<0.97`) → catches
   david7 / seahorse4.
2. **Manifold-preserving decimation** for the wrap path: replace `decimate_quadric`
   with vtkDecimatePro `preserve_topology=True` (e.g. `pyvista .decimate_pro(red,
   preserve_topology=True, splitting=False)`) → fixes gorilla20.
3. Then rebuild ONLY those 3 (`create_mesh_levels_all.sh --shapes_file <3-list> --overwrite`)
   and re-validate. (Keep `decimate_quadric` for decimate-from-high — those 72 passed.)

## Status / next steps
- [x] .off processed, 90 re-selected, low-base + normals + omega + levels finalized & validated
- [x] recreate all 90 meshes (adaptive source selection); **90/90 built**
- [x] validate all 90 (mesh-only, 90 srun) — **87/90 PASS**
- [ ] **apply the manifold fix above + rebuild david7/seahorse4/gorilla20** → expect 90/90
- [ ] geodesic GT (heavy VTP, gated) — `compute_mesh_geodesic` per shape across SLURM
- [ ] training patches (`DataSets/create_tosca_training_patches.py --input_type mesh`) + train

## Build / validation scripts
- Build all: `scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh` (round-robin
  srun, throttled; cleans each dir then butterfly-builds).
- Validate all: `scripts/tosca/subdivide_mesh/validate_mesh_all.sh` (one srun/shape +
  aggregate) → per shape `GenerateData/tosca_mesh/_validate_mesh_only.py` writes
  `TrainData/TOSCA/mesh_multilevel/<shape>/mesh_validation.json` (key: `ok`,
  `sources_exact_all`, `normals_all`, `nonmanifold_total`, `finest_verts`, `levels`).
- End-to-end (build+validate+geodesic) one shape: `GenerateData/tosca_mesh/_shape_pipeline_validate.py <shape> <n_geo_src>`.

## Investigation artifacts (this session)
`GenerateData/tosca_mesh/_*.py` (sweeps/tests: `_low_omega_sweep`, `_tb_test`,
`_alpha_blend_sweep`, `_low_from_high_test`, `_shape_pipeline_validate`,
`_validate_mesh_only`) + their `_*.json`. Plans:
`plan_tosca_mesh_butterfly_levels_2026-06-14.md`,
`plan_tosca_highres_off_reselect_2026-06-15.md`.
