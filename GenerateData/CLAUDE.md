# GenerateData/ — Synthetic Data Generation

Creates COLMAP-compatible multi-view datasets and computes ground-truth geodesic distances for training the geodesic transformer.

## Key Scripts

### Polynomial Surfaces

| Script | Purpose |
|--------|---------|
| `GenerateRawPolynomialMesh.py` | Generate triangulated meshes for Paraboloid (z=x²+y²), Saddle (z=x²-y²), HyperbolicParaboloid (z=x²-y²+xy) at multiple resolution levels |
| `create_synthetic_colmap_dataset_from_mesh.py` | Render multi-view images from polynomial meshes → COLMAP sparse point cloud |
| `compute_gaussian_geodesic_distances.py` | Compute GT geodesic distances (polynomial pipeline) via barycentric interpolation on mesh faces |

### TOSCA Shapes

| Script | Purpose |
|--------|---------|
| `preprocess_tosca.py` | Convert TOSCA `.mat` files → high/low-res PLY with normals |
| `create_synthetic_colmap_dataset_from_mesh_tosca.py` | Render TOSCA multi-view COLMAP dataset |
| `compute_gaussian_geodesic_distances_tosca.py` | Compute GT geodesic for TOSCA (Gaussian embedding approach — embeds Gaussians as mesh vertices) |
| `compute_geodesic_mesh_for_gaussians.py` | Alternative: insert Gaussian positions as new mesh vertices |

### Utility Modules (`utils/`)

- `camera_utils.py` — Camera intrinsics, Fibonacci sphere sampling, auto radius
- `rendering_utils.py` — Open3D offline rendering
- `lighting.py` — 5 light presets + 10 decoupled appearance groups
- `io_utils.py` — COLMAP binary/text I/O
- `geodesic_mesh_utils.py` — Surface projection, Delaunay triangulation, **protected isotropic remesh**
- `data_generation_utils.py` — KNN (Euclidean / two-stage symmetric Mahalanobis), neighborhood rings. Mahalanobis selection = Euclidean candidate pool (`candidate_factor × k`) re-ranked by symmetric distance `d_sym(A,B) = ½(d_M(μ_B|μ_A,Σ_A) + d_M(μ_A|μ_B,Σ_B))`; `map_points_to_surface` uses the same candidate→re-rank with a single-sided (non-symmetric) distance. **Recursive KNN (opt-in, `use_recursive_knn`):** the paper's KNNᵢ,ₖ (arXiv:2602.22275v1 §5.3 Eq 15) — `get_all_points_nbrs_all_rings` / `get_all_points_nbrs_single_ring` set ring-1's k to the small fixed `recursive_k` (default 6, Euclidean or Mahalanobis) and the existing `get_neighborhood_by_ring` recursion yields KNNᵢ,ₖ exactly. Precedence over adaptive kNN; honors `symmetrize`; strictly opt-in (default off ⇒ unchanged).
- `compute_gaussian_geodesic_distances_helper.py` — Barycentric interpolation, MMP helpers
- `data_generation_utils.py:compute_mesh_geodesic_neighbors` — **(2026-06-30)** opt-in
  geodesic-from-center ring neighbors for the mesh track. Thin wrapper over the C++
  `local_geodesic` FMM solver (`distance/external/local_geodesic/`, a standalone
  parallel localized Fast Marching that reuses the repo FMM math — build with
  `bash distance/external/local_geodesic/build.sh`). Returns `(ring_nbrs, geo_center)`
  with the SAME BFS membership as `get_neighborhood_by_ring` but sorted by geodesic.
  Used by patch-gen + FM inference when `use_geodesic_neighbors: true`. See
  DataSets/CLAUDE.md + `plans/{plan,report}_local_geodesic_neighbors_2026-06-30.md`.

---

## TOSCA Multi-Level Mesh Track (`tosca_mesh/`)

A **pure-geometry** track (no Gaussian splatting, no rendering, no embedding):
the model operates directly on **mesh vertices**. Two split CLIs over a shared
library; orchestration lives in `scripts/tosca/subdivide_mesh/`.

> **ACTIVE level builder = `butterfly` (default, since 2026-06-14).** Levels are
> built by **butterfly subdivision (ω=0.4) with source-only pinning**, NOT by the
> old CGAL-remesh + `vtkDecimatePro` nested-subset path (now `--builder remesh`,
> legacy). See **Butterfly builder (ACTIVE)** below. The validated design lives in
> `plans/plan_tosca_mesh_butterfly_levels_2026-06-14.md`.

| File | Purpose |
|------|---------|
| `tosca_mesh/mesh_levels_lib.py` | **ACTIVE** `build_butterfly_levels` (+ `select_butterfly_sources`, `_butterfly_family_pinned`): high family (fine) + low family (coarse) by butterfly subdivision, source-only pinning → cotangent normals. Legacy `build_remesh_levels` kept under `--builder remesh` |
| `tosca_mesh/create_mesh_levels.py` | CLI: build levels (`--shape cat0`); butterfly defaults (finalized 2026-06-15): `--omega 0.4 --low_omega 0.5 --high_steps 3 --high_skip 2 --low_steps 3 --low_only_steps 5 --low_only_omega 0.6 --num_sources 64`. See `plans/HANDOFF_tosca_mesh_butterfly_2026-06-15.md` |
| `tosca_mesh/mesh_validation.py` | Validation (nesting/slivers/quality) — written for the LEGACY nested model; butterfly is NOT nested (only sources pinned), so use `_validate_butterfly_levels.py` for the active builder |
| `tosca_mesh/mesh_geodesic_lib.py` | FPS pool on L0 (`sources.npz`), FPS-subselect `current_sources` (resumable/merge) → exact VTP on L0 (the high finest) → **barycentric transfer + exact pinned sources** to all levels (`save_level0=True` also saves L0) |
| `tosca_mesh/compute_mesh_geodesic.py` | CLI: geodesic GT + transfer (`--num_sources 64 --current_sources 32 --validate`) — **heavy VTP, run via SLURM** |
| `tosca_mesh/shape_selection.py` | Category-balanced shape selection (high-res first, low-res fill) |
| `tosca_mesh/build_dataset.py` | Build a full dataset: selection + txts + dataset/model configs + scripts (engine for the `create_new_dataset` skill) |

### Butterfly builder (ACTIVE) — finalized config 2026-06-15
**Full state + rationale: `plans/HANDOFF_tosca_mesh_butterfly_2026-06-15.md`.** Key updates
since the first cut:
- **High-res `.off` meshes** (`TrainData/TOSCA/matlab/high_res_off_files`, 80 shapes / 9
  animals) are processed into `processed/<shape>/` via `preprocess_tosca.py --off_dir …`;
  65/90 selected shapes are now high-res.
- **LOW base = `_make_low_base`:** high+low → DECIMATE the high mesh (quadric) to ~3.4k
  (clean, faithful to high — **fixes the raw low ⊄ high mismatch**, e.g. victoria0 7.3%→0.085%);
  fragmented low-only (lioness/seahorse, <0.97 largest comp) → fine **alpha-wrap (α=diag/120)**
  + decimate → 1 clean comp; clean low-only → raw low.
- **Separate `low_omega=0.5`** (low family) vs `omega=0.4` (high). `high_skip=[2]` drops the
  446k high level → L0=1.78M. `low_steps=3` (high+low → 7 interleaved levels), `low_only_steps=5`
  (low-only finest ~3.48M >1M).
- **Normals = robust GEOMETRIC** (angle-weighted), embedded in EVERY `mesh.ply` (nx,ny,nz) +
  normals.npz. (Was mean-curvature → spiked at slivers; FIXED.) Taubin smoothing was tested and
  DROPPED (hurts low↔high similarity).
- **ω = 0.4 + SOURCE-ONLY pinning.** Butterfly is interpolating only at ω=0; at
  ω=0.4 (smoother, approximating) it moves every vertex, so we hold ONLY the
  source rows byte-exact after each step (`_butterfly_family_pinned`). All other
  vertices smooth. (ω is geodesic-neutral — transfer error and roughness
  inflation are both negligible — so ω=0.4 is chosen for the smoother surface.)
- **Two families, shared sources.** High family (from the high-res base) → FINE
  levels; the finest is **L0** (the VTP reference). Low family (from the low-res
  base) → COARSE levels. Sources = **FPS on the high base**, kept only where they
  project into a LOW triangle interior (barycentric coords ≥ ~0.15, distinct low
  faces) so they **embed into the low mesh without slivers** (`embed_points_in_mesh`).
  Low-res ⊄ high-res, so sources can't be reused by index — they're FPS-on-high
  then embedded into low.
- **Low-res-only shapes:** low family only, higher `low_only_omega` (≈0.6).
- **Geodesic:** VTP runs ONLY on the clean L0 (high finest); every other level
  gets **barycentric transfer + exact override at the pinned sources** (uniform
  for all non-nested levels — same `compute_and_save` path). So low-family slivers
  (from the poor low base) do NOT affect geodesic correctness.
- **CGAL barycentric projection — ALWAYS use this for closest-face/barycentric
  projection:** `GenerateData.utils.compute_gaussian_geodesic_distances_helper.find_closest_mesh_faces_barycentric_cgal(query, V, F, return_distances=?, return_face_ids=?)`
  (CGAL AABB tree over polyhedron facets; build tree once, query many; reconstruct
  the on-surface point as `(bary[:,:,None]*V[face_verts]).sum(1)`). It is exact and
  much cheaper than `trimesh.proximity.closest_point` at multi-million-vertex
  scale. `level_bary_map` and `select_butterfly_sources` both use it; prefer it
  over the trimesh `find_closest_mesh_faces_barycentric` everywhere.

### Validation invariants — LEGACY remesh/subset model (`mesh_validation`)
*(These nesting invariants do NOT apply to the ACTIVE butterfly builder, which is
not nested — only the sources are pinned. Validate butterfly with
`_validate_butterfly_levels.py`.)*
- **Nesting**: each level's vertices are an exact subset of the level above (`pos_err=0`).
- **Geodesic transfer**: `dvert_Lk == D0[:, to_level0_Lk]` exactly (index translation).
- **Holes match original**: boundary (open-hole) vertex set is identical across all levels (= source). TOSCA meshes are often open; this is preserved, never closed/opened.
- **Components match original**: every level keeps the same number of SIGNIFICANT components (≥3% of verts) as the source; tiny debris specks are dropped (`keep_top_k_components`, k = `count_significant_components`).
- **Fragmented sources (largest component < 97%) → alpha-wrap repair**: TOSCA gorilla (24-38 pieces) and lioness (~63 pieces) low-res scans are heavily fragmented/non-manifold; **butterfly subdivision shatters open/fragmented meshes** (multiplies boundary edges, creates non-manifold edges). For such sources `select_or_build_base` calls `alpha_wrap_mesh` (CGAL `alpha_wrap_3`) to bridge the pieces into ONE clean watertight manifold first, then subdivides normally → all levels come out single-component, manifold, no slivers (so VTP is safe). Debris shapes (≥97% one piece, e.g. david/dog with 3-5-vertex specks) are NOT wrapped — their specks are just dropped, preserving the original geometry + open holes. Shape selection (`shape_selection.scan_pool`) ranks low-res meshes best-quality-first per category.

### Pipeline (ACTIVE — butterfly)

```
1. create_mesh_levels.py --shape <s> [--builder butterfly]  (CPU, ~30s/shape)
   high base (raw ~28k) --butterfly(ω0.4)--> high family (e.g. 28k,112k,446k = FINE)
   low  base (raw ~3k)  --butterfly(ω0.4)--> low family  (e.g. 3k,14k = COARSE)
   sources = FPS on high, embedded sliver-safe into low, pinned in both families.
   L0 = the high finest (e.g. 446k). Levels = both families sorted finest→coarse.

2. compute_mesh_geodesic.py  (CPU, heavy VTP — run via SLURM)
   64 FPS sources (pinned) → exact VTP on L0 (high finest) → for each other level:
   BARYCENTRIC transfer of D0 (closest L0 triangle, CGAL) + EXACT override at the
   pinned source vertices. (Legacy nested builder used pure index subsetting.)
```

Legacy (`--builder remesh`): CGAL `isotropic_remeshing` to L0 (~2M) → protected
isotropic remesh / `vtkDecimatePro` to nested subsets → index-subset transfer.

### Output layout — `TrainData/TOSCA/mesh_multilevel/<shape>/`

```
level_<N>_v<count>/   # level 0 = FINEST (high family); N increasing = coarser
    mesh.ply          # triangle mesh
    normals.npz       # normals (V,3) f32 — cotangent-Laplacian mean-curvature
    source_map.npz    # source_local (P,) i64 — local idx of each pinned source
    level_map.npz     # to_level0 (V,) i64 — LEGACY nested model ONLY (absent for butterfly)
    gt_geodesic.npz   # dvert (n_sources,V) f32, source_vertex_indices,
                      #   source_positions, source_level0_indices
sources.npz           # source_positions (P,3), source_l0_indices (P,) i64 (into L0)
manifest.json         # builder/omega/steps + per-level {family, verts, faces, min_angle}
geodesic_validation.json
```

### Reuses / libraries
- **CGAL** `isotropic_remeshing` via `tools/protected_remesh_embedded.py`
  (`build_polyhedron` / `polyhedron_to_arrays`) — this is the "anisotropic
  remeshing" step; CGAL keeps new vertices on the input surface.
- **pyvista** `decimate_pro` (vtkDecimatePro, vertex removal, `splitting=False`)
  for strict-subset decimation; survivors are snapped back to exact parent
  indices so nesting is exact.
- **libigl** `cotmatrix` for cotangent normals (area-weighted fallback for flat
  regions); **VTP** (`distance/external/vtp`) for exact geodesics.

### Non-obvious
- **"Level 0" (butterfly) = the high family's FINEST level** (e.g. 446k for cat0
  = raw 28k butterflied ×2). It is the VTP reference; its geodesic is exact and is
  saved only with `save_level0=True` (default: L0 is reference-only, training uses
  L1…). Legacy "level 0" was instead the ~2M CGAL-remeshed base.
- **ω=0.4 butterfly is NOT interpolating** (it is at ω=0 only) → it moves every
  vertex → levels are NOT nested; we hold ONLY the sources byte-exact (source-only
  pinning) and transfer non-source geodesics barycentrically.
- **Low family is slivery** (poor low-res base; min angle can be <0.3°) but this
  does NOT affect geodesics — VTP runs only on the clean high L0; low levels are
  barycentric-transferred. (Quantified in `_butterfly_cat0_*` / `_geodesic_omega_compare.json`.)
- **Sources: FPS on the high base**, filtered so they embed into a low-triangle
  interior without slivers, then pinned in both families (low-res ⊄ high-res, so
  they can't be index-reused).

### On-L0 rebuild post-process (`tosca_mesh/_rebuild_onL0.py`) — APPLIED to all 87
Rebuilds every non-L0 level so its vertices lie exactly ON the L0 surface (bottom-up,
ω=0 interpolating butterfly; parents stay byte-fixed, only new midpoints projected;
sources byte-exact pinned; L0 never modified). Overwrites `mesh.ply` + `normals.npz`,
backing up `mesh.orig.ply` / `normals.orig.npz` ONCE (the TRUE original). Geodesic stays
barycentric (on-surface → exact). **`_fold_fix`** guarantees 0 folds/non-manifold/
degenerate via, in order: **phase 0 normal-consistent SURFACE re-projection** (a fold is
a new midpoint that projected to the WRONG SHEET of a thin feature → re-project it onto
the nearest of K=48 L0 faces whose normal agrees with the local target, keeping it ON the
L0 surface + fold-free; `_surface_reproject_phase`, the biggest lever) → phase 1 snap
fold-causers to closest L0 vertex → **phase 2 BFS-middle** (relocate fold-causers +
same-L0 collision-losers onto the minimax BFS-middle L0 vertex of their mesh 1-ring
neighbors' L0 counterparts, accept only if no-fold + unused) → phase 3 the 1-ring
collision resolution → phase 4 revert remaining folds to the ω=0 interpolated reference
(~0.001% off L0; the ONLY off-L0 outcome). Both fixes are **default-on**
(`--no_surf_reproj`, `--no_bfs_middle` disable them; `--no_bfs_middle` alone reproduces
v1 exactly). KEY INSIGHT (diagnostic `_diag_onL0_placement.py`): ~95-98% of verts are
closest-SURFACE projections (already exact-on-L0); vertex-snapping/BFS only ever touched
the small fold/collision tail, so the on-surface re-projection of folded midpoints is what
actually moves the needle. Result: 87/87 all_clean, off-L0 reverts 236,697 (v1) →
214,609 (v2, BFS-only, −9.3%) → **143,558 (v3, +surf-reproj, −39.3%)** with NO
sliver/roughness regression.
**v4 = `--per_level` (`iter_perlevel_surfproj`) — CURRENT CANONICAL, the winner:** instead
of the bottom-up ω=0 rebuild, project EACH level's ORIGINAL mesh (`mesh.orig.ply`) onto the
L0 SURFACE INDEPENDENTLY (every vertex → closest surface point, original ω=0.4 connectivity
kept, sources pinned, then `_fold_fix`). Keeps the original smoothness while landing on L0,
so almost nothing folds. A final **smooth-revert** (v5, `_fold_fix` phase 4,
`use_smooth_revert` default-on, `--no_smooth_revert`): a vertex that would revert OFF-L0 is
instead set to the **L0-projection of its 1-ring neighbor mean** (Laplacian smooth onto the
surface) so it stays ON L0; the original off-L0 revert is kept only as the 0-fold backstop.
Result: **99.99707% of all 46.5M verts lie EXACTLY on the L0 surface** (only 1,364 off, down
from 2,118 without smooth-revert; median 0.033% bbox, max 0.273% — thin-feature verts;
reports `plans/revert_distance_perlevel{,_v5_smoothrevert}_2026-06-18.txt`). 87/87 all_clean,
AND slivers/roughness BETTER than the bottom-up v3 (e.g. shark0 <10°slivers 18.3→12.0%,
roughness 0.030→0.019). **Per-level + smooth-revert is the DEFAULT** (both `_rebuild_onL0.py`
and `_validate_rebuild.py`); `--bottom_up` selects the old ω=0 rebuild. On-disk meshes are this.
Rejected en route: `--vsnap_all` (snap all to closest L0 VERTEX) was 9× WORSE (off-L0 1.3M,
2–4× rougher) — removed. Validate v4 with `_diag_sliver_compare.py` / `_diag_onL0_placement.py`
on the SAVED meshes (NOT `_validate_rebuild.py`, which recomputes the bottom-up path).
Backups: `mesh.orig.ply` (original), `mesh.v3.ply` (v3), `rebuild_onL0.v{1,2,3}.json`.
Plans: `plans/plan_bfs_middle_rebuild_2026-06-18.md` (v2/v3/v4),
`plans/plan_rebuild_onL0_bottomup_2026-06-18.md` (v1). Validate with `_validate_rebuild.py`
(slivers/roughness vs the original butterfly mesh). **NOTE:** any `gt_geodesic.npz` from
pre-rebuild meshes is STALE → barycentric re-transfer when the geodesic stage runs.

### Mesh-vertex geodesic GT + VTP-Inf repair (2026-06-20)
Computed 64-source GT on the v5 meshes via the `launch-mesh-geodesic` skill (VTP on L0 +
barycentric transfer, sources pinned, `--save_level0` so L0 D0 is stored for cheap future
re-transfer). After any mesh change the stale `bary_map.npz` MUST be deleted (`level_bary_map`
blindly reuses cache); launcher has `--delete_bary` / `--save_level0`.
**VTP leaves per-source Inf** at a few reachable verts on single-component meshes (the
wavefront can't enter degenerate/sliver spots) — 16/87 shapes, tiny (≤~1255 src-vert pairs).
gdist (MMP) is a DEAD END (≈1 hr/source → michael0 timed out; leaves residual Inf).
**FIX = local FMM warm-start repair**, `GenerateData/tosca_mesh/_fix_inf_fmm.py`: a THIN
driver that REUSES `scripts/tosca/subdivide/geodesic/compute_fmm_sentinel_repair_v3.py`
(`load_mesh_and_components` + `repair_one_source` = 3-hop BFS patch per Inf vert → union-find
merge overlapping patches → unified sub-mesh → timeout-protected `geodesic_distance_warm`
seeded by finite VTP). Fills Inf on the L0 D0 rows, re-transfers fixed rows to all levels via
bary_map. **16/16 ALL_FIXED, 0 residual** (michael0 in 93s); post-repair Inf=0, triangle
inequality + source-symmetry PASS. Backups: `level_0*/gt_geodesic.inf_backup.npz`. Diagnostics:
`_diag_triangle_ineq.py` (symmetry + triangle), `_diag_inf_verts.py` (isolated vs reachable).
Plan: `plans/plan_fmm_inf_repair_2026-06-20.md`.

### decimate_l0 builder — TOPOLOGY-FIX rebuild of non-L0 levels (2026-06-26) — ACTIVE
**`GenerateData/tosca_mesh/decimate_l0_lib.py`.** Fixes the mesh-track geodesic error tail
(level-decimation SHORTCUT edges; see `plans/report_mesh_outlier_analysis_2026-06-25.md` §5.1
+ `plans/plan_mesh_topology_fix_2026-06-25.md` + report `plans/report_decl0_compare_cat7.md`).
Rebuilds EVERY non-L0 level by **decimating the existing clean L0 directly** (reusing the
stored L0 `dvert`=D0 → **NO VTP, L0 never touched**), replacing the butterfly low-family build
whose welded low base (`_make_low_base`→`decimate_quadric`) created the shortcuts.
- **method `subset` (THE choice):** `decimate_subset_qem` (openmesh QEM half-edge collapse:
  `ModQuadric` curvature + `ModNormalFlipping` anti-fold + LOCKED sources). Vertices are an
  EXACT L0 vertex subset ⇒ trivially **on L0** (onL0=0 machine-exact), geodesic exact, sources
  pinned byte-exact, and a shortcut edge cannot be synthesised (collapse only removes edges).
- **method `quadric_proj` (REJECTED):** off-vertex `decimate_quadric` + project-to-L0. Built &
  validated head-to-head on cat7 — it RE-CREATES the welding (29,780 shortcuts, 530 folds, 153
  holes, 37% slivers) because off-vertex quadric welds thin features and projection folds onto
  the wrong sheet. Marginally better Hausdorff, but on a broken mesh. Use `subset`.
- **Idea-B cleanup (default on):** detect bad verts (shortcut-edge endpoints via D0 ∪ genuine
  degenerate/non-manifold) → delete → **fill holes with L0 verts** (planar constrained Delaunay)
  with a **SHORTCUT-GUARD** (reject a fill that would create a high-ratio edge → leave the neck
  OPEN; an open boundary beats a phantom geodesic shortcut) → **iterate** → **winding/dedup
  repair** (fix_winding + unique/nondegenerate faces; no vertex moves). On near-self-contact
  shapes (centaur junction, horse legs, michael fingers) this is what drives residual
  shortcuts/folds to 0.
- **Geodesic:** `barycentric_transfer` of the stored L0 D0 via a per-vertex CGAL closest-face
  bary_map (`L0Projector.project_bary`, tree built ONCE/shape) + **exact override at sources**.
  Writes per level `mesh.ply` (+embedded normals), `normals.npz`, `source_map.npz`,
  `gt_geodesic.npz`, `bary_map.npz` + `manifest_decl0.json`.
- **Targets** ~`{92k,48k,24k,12k,6k,3k}` (6 levels). Rebuilt non-destructively to
  `TrainData/TOSCA/mesh_multilevel_subset/` (live `mesh_multilevel` untouched; L0 symlinked):
  **0 shortcuts, 0 folds, sources exact, all on L0.** Drivers/validators in
  `scripts/tosca/subdivide_mesh/` (`rebuild_levels_decimate_l0*.{py,sh}`,
  `validate_decimate_l0.py`, `compare_decl0_report.py`, `aggregate_decl0_report.py`).
- **`--cascade` (THE production builder, 2026-06-26 — BEST):** decimate each level from the
  **previous finer level** (L6⊂…⊂L1⊂L0) instead of from L0 directly. Each step is far less
  aggressive (92k→3k vs 3.5M→3k) ⇒ **dramatically fewer slivers AND better Hausdorff** (cat7
  L6 <10°: 0.57%→0.20%, worst-angle 0.5°→6.6°, Hausdorff 0.88%→0.66%; michael0/victoria0
  worst-angle ~0°→3–6°), **~30× faster** for the coarse levels, still an EXACT L0 subset
  (geodesic/on-L0 unchanged). Output `mesh_multilevel_subset_cascade/`. **Use `--cascade`.**
- **Phase-2 alternatives REJECTED** (`plans/report_mesh_topology_fix_2026-06-26.md`):
  `--method clean_butterfly` (clean the original butterfly meshes) is UNRELIABLE — butterfly
  verts aren't exact L0 ⇒ shortcut detection is sheet-ambiguous (build sc=0 vs validator
  sc=1165) + worse Hausdorff + folds/holes. `--curvature` (ModRoundness anti-sliver) STALLS
  or worsens the <10° fraction (openmesh has no per-vertex quadric weight); a relaxation loop
  was added but coarse slivers are intrinsic to direct 3.5M→3k — **cascade is the real fix**.
- **`david3` quarantined** (`mesh_multilevel_subset/_dropped/`): low-only L0=3.47M ⇒ 60%
  slivers at 3k under DIRECT decimation. (cascade may rescue it — under review.)
- **Residual strict-validator fails** = INHERITED L0 VTP source-asymmetry (centaur0/horse0/
  horse7, present in the L0 gt_geodesic) + small thin-feature holes — NOT rebuild defects.
- **NOTE:** new level scheme ⇒ patch regen + model retrain is a separate follow-up phase.

#### `--scheme cascade_ladder_rf` — 7-level + ladder + per-level ratio-floor (2026-06-27) — ACTIVE
The current production scheme (`plans/plan_cascade_ladder_rf_2026-06-27.md`). A convenience
bundle on top of `--cascade` (implies `--cascade --ladder --perlevel_ratio` + V2 targets).
Output `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/` (86 shapes; david3 excluded
via the launcher `--exclude david3`). Three refinements:
- **7 USED levels** `DEFAULT_DECL0_TARGETS_V2 = {217600,108800,54400,27200,13600,6800,3400}`
  (coarsest 3400, ×2 up; `level_1`=finest=217600 … `level_7`=coarsest=3400). Was 6 levels
  `{92k…3k}` ⇒ **dataset configs + level `.txt` need a `level_7` update before patch regen.**
- **In-memory ladder cascade parents** (`--ladder`, `compute_ladder_targets`): between L0 and
  `level_1`=217600 (the `--l1_anchor`), `k=log2(|L0|/217600)` → `0` (k≤2, e.g. wolf), `1`
  (k≤3.5, e.g. centaur/cat/horse/dog), `2` (else, e.g. victoria/michael/david/shark), geometric
  spacing. Decimated as cascade parents but **NOT written to disk** (gentle ~×2.5 steps instead
  of one ×8–15 jump). Prior "extra sub-steps" experiment halved fine-level distortion but was
  ~5.5× slower (handoff §3); accepted here, capped at 2 + in-memory to bound the cost.
- **Per-(shape, used level) `ratio_floor` / `ratio_mult` / `guard_ratio`** (`--perlevel_ratio`,
  `compute_perlevel_ratio_params`) replacing the single global 20. For each used target, the
  **fold-free butterfly reference** of nearest vertex count — prefer `mesh.orig.ply`, **fall
  back to the fold-free v5 `mesh.ply`** if that orig level has folds (michael/wolf fine levels
  do) — gives `max |Δgeo|/chord` (nearest-L0-vertex, same metric as the validator); then
  `floor=clip(max,8,20)`, `mult=clip(max/median,4,12)`, `guard=floor`. Net: **tighter detection
  at fine levels** (floor→8, catches moderate folds the global 20 misses) and **conservative 20
  at coarse** (genuine long edges, avoids over-deletion).
- **4 % new-boundary budget** (`--max_boundary_frac 0.04`): maximize fold/shortcut removal even
  if the guarded fill must leave small necks OPEN; manifest `ok` (and `validate_decimate_l0`)
  accept up to 4 % NEW boundary verts/level (replaces the old `new_holes==0`).
- **FINAL = 82 shapes** (`plans/report_cascade_ladder_rf_compare_2026-06-27.md`): built all 86
  (david3 excluded via `--exclude`); **dropped horse9/12/13/16** to `_dropped/` — their 3.48M
  sliver-heavy L0 (min-angle 0.06°, david3 class) tears 2 small planar holes per shape that
  exceed 4 % at L6/L7. **Torn-hole fill is a DEAD-END** (`fill_torn_holes`, default OFF): 3
  closure methods (interior-L0 Delaunay, loop-only Delaunay, `trimesh.repair.fill_holes`) all
  add folds + non-manifold — WORSE than the clean open boundary; the open-hole mesh ships, the
  4 shapes are dropped instead. Final stats: **0 bridges (sc>20), 0 non-manifold, max
  new-boundary 0.47 %, slivers ≤0.71 % (mean 0.12 %), Hausdorff ≤1.13 %**; 75/82 pass the strict
  validator (7 fails = inherited L0-VTP source-asymmetry, present in the baseline, not mesh
  defects). vs baseline `subset_cascade` (60/86): better Hausdorff/slivers, 0 over-deletion holes.
- **Dataset configs** point at this dir (`DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/`,
  `mesh_root` + `gaussian_sources/*.txt` level_1..7); patch-regen + retrain are a follow-up.

---

## Sphere Mesh-Vertex Track (`sphere_mesh/`) - analytic geodesics (2026-07-16)

80 noisy **unit-sphere** meshes, seed = shape index (fully deterministic, retries
included). Per (shape, level): fresh UV `pyvista.Sphere` base ~3x the level target
(per-shape aspect ratio) -> Gaussian xyz noise (sigma ~ U[0.1,0.5] x base mean edge
length, per shape) -> radial re-projection -> **pyacvd** ACVD clustering to the
target (+-2%, ACTUAL count in dirname) -> radial re-projection (float64, unit norm
<1e-12) -> quality gate (watertight, winding-consistent, Euler 2, single component,
no degenerate faces; min-angle WARN-only) with seed-bumped retries. Geodesic GT is
ANALYTIC: `dvert = arccos(clip(u.v))` float64 math / float32 storage, 128
analytic-geodesic-FPS sources per level (INDEPENDENT per level).

| File | Purpose |
|------|---------|
| `sphere_mesh/sphere_mesh_lib.py` | core: noisy base, `untangle_and_orient`, `repair_output_topology`, `keep_largest_component`, quality gate, analytic FPS/geodesic, float64-PLY writer, `build_shape` |
| `sphere_mesh/create_sphere_levels.py` | CLI (`--shape sphere0 --skip_existing`; `--targets`, `--num_sources`) |
| `sphere_mesh/tests/` | pytest: unit-norm/schema, quality/counts, analytic-vs-FMM/gdist, reproducibility + DataSets-loader integration |

Non-obvious (all found the hard way, 2026-07-16):
- **Noise folds break pyacvd**: Gaussian noise folds a few triangles; ACVD on a
  folded base emits boundary/non-manifold edges and flipped faces. Fix =
  `untangle_and_orient` (flip inward-wound faces radially; Laplacian-smooth only
  vertices on duplicated DIRECTED edges; re-project) run on the base AND the output.
- **pyacvd output defects at scale**: rarely an incidence-3 edge (extra face), a
  tiny hole, or a sealed-off bubble -> `repair_output_topology` (drop smallest-area
  extras, fan-fill loops) + `keep_largest_component`; gate re-checks everything.
- **v2 hardening (found on the 80-shape run)**: (a) `untangle_and_orient` can
  OSCILLATE smoothing only the offending vertices -> stall detection widens the
  smoothed set by 1-ring every 3 stalled iters (max_iter 200); (b) a 3x-target
  base is TOO THIN for pyacvd at coarse levels -> `base_floor` (default 20,000)
  minimum base density; (c) **ACVD RESONANCES (the real 8/80 killer)**: at
  razor-thin (grid, n_clusters) combos ACVD shreds the output with giant holes
  (e.g. aspect 1.245 + base 326400 + target 108800 -> 525 boundary edges with
  ZERO noise, while +-15% base density is clean; noise/sigma irrelevant). A retry
  must vary the GRID, not the noise seed -> `build_level` bumps base density
  +7%/attempt (attempt 0 unchanged => passing levels reproduce byte-identically).
  Manifest `generator: sphere_mesh_lib v2`.
- Levels are **NOT nested** and there is **no level_0 / no bary_map.npz**; anything
  expecting an L0 transfer must fail loudly. `source_level0_indices` = nearest
  FINEST-level vertex (bookkeeping parity with the TOSCA schema only).
- `mesh.ply` is **float64** (custom writer - trimesh exports f32) so the unit-norm
  <1e-12 gate survives the round-trip; normals = positions (embedded + normals.npz).
- Fine levels have sub-0.1-degree slivers (WARN-only gate) - watch MMP runtime at
  patch generation (slivers are the classic MMP hazard).

Output: `TrainData/Sphere/mesh_multilevel/sphere<i>/level_<N>_v<count>/{mesh.ply,
gt_geodesic.npz, normals.npz, source_map.npz}` + `manifest_sphere.json` +
`validate_sphere.json`. Orchestration/validators: `scripts/sphere_mesh/`.

**`iso_log` ladder (2026-08-05):** `--targets` accepts ANY custom ladder — the
`sphere_iso_log` track builds 100 shapes × 16 LOG-spaced levels (6800→14, ratio
≈1.510; `--base_mode iso_force_rand --dvert_dtype float64`, out_root
`TrainData/Sphere/mesh_multilevel_iso_log`). All 1600 levels passed the hard iso
gates (worst CV 0.094, worst min-angle 34.85°; 1598/1600 attempt-0). Launcher:
`scripts/sphere_mesh/iso_log/generate_iso_log_tmux.sh`. See
`plans/plan_sphere_iso_log16_2026-08-04.md`.
Plan/report: `plans/{plan,report}_sphere_mesh_track_2026-07-16.md`.

### Isotropic sibling track `--base_mode iso_force_rand` (sphere_iso, 2026-07-26)

`create_sphere_levels.py --base_mode {uv,iso_force_rand,iso_force_fib}` (default
`uv` = the noisy path above, byte-identical incl. manifest). Iso modes build each
level by **DistMesh-style force relaxation** (`force_relax_sphere`: repulsion-only
edge springs vs h0=1.2x mean edge, hull re-triangulation every 2 iters, exact
radial re-projection every step; `build_iso_base` inits i.i.d.-random (`rand`,
production - independent topology per seed) or jittered-Fibonacci (`fib`)).
EXACT vertex counts (every spherical point is a hull vertex). 12-level
`ISO_TARGETS` (10 doubling + 425 + 212), default out_root
`TrainData/Sphere/mesh_multilevel_iso/`. HARD gates (`check_level_quality_iso`):
edge-CV < 10% + min-face-angle >= 25 deg on top of the v2 topology gate; retries
re-draw the init seed. Chosen by a 220-combo benchmark
(`scripts/sphere_mesh/iso/benchmark_iso_methods.py`) where BOTH originally
specified methods (icosphere+noise+pyacvd, Lloyd-CVT) FAIL the CV gate
(pyacvd intrinsically injects ~12-17% edge spread even at sigma=0; Lloyd stalls
glassy at CV~0.17). Production: 80x12 all attempt-0 (byte-reproducible), worst
CV 0.082, worst min-angle 31.5 deg. Tests:
`GenerateData/sphere_mesh/tests/test_iso_generation.py`.
Plan/report: `plans/{plan,report}_sphere_iso_track_2026-07-25.md`.

**dvert dtype (2026-07-31):** `analytic_geodesic(..., out_dtype)` /
`save_level(..., dvert_dtype)` / `build_shape(..., dvert_dtype)` +
`create_sphere_levels.py --dvert_dtype {float32,float64}` control the STORED
dtype of `gt_geodesic.npz:dvert` (math was always float64; default float32 =
byte-identical; manifest records `dvert_dtype`). The existing iso dataset was
upgraded IN PLACE to float64 (all 100 spheres × 16 levels, ~44→89 GB) by
`scripts/sphere_mesh/iso/upgrade_dvert_f64.py` — analytic recompute from the
float64 mesh + same source indices, verify-before-write (stored f32 must equal
the f32-rounding of the recompute), atomic tmp+rename, resumable; a mismatch is
REFUSED and reported (suspicious-data policy). Tests:
`tests/test_dvert_dtype.py`. Plan: `plans/plan_sphere_iso_f64_k4_2026-07-31.md`.

---

## TOSCA Geodesic Pipeline (Complex)

The TOSCA geodesic pipeline is substantially more involved than the polynomial one due to irregular mesh topology.

### Step-by-Step

1. **Embed Gaussians in GT mesh** (`compute_gaussian_geodesic_distances_tosca.py`)
   - Projects each Gaussian center onto the nearest mesh face
   - Inserts Gaussian as a new mesh vertex (eliminates barycentric transfer error)
   - Uses CGAL for robust projection

2. **Isotropic protected remesh** (`utils/geodesic_mesh_utils.py:protected_remesh_embedded`)
   - CGAL constrained remesh on the embedded mesh
   - "Protected" = Gaussian vertex positions are constraints that must be preserved
   - Output: `geodesic_distance/embedded_mesh/geodesic_mesh_data.npz`

3. **Run MMP geodesic** on the embedded+remeshed mesh
   - Per-source batch jobs (32 sources per shape, each an `srun`)
   - Output: `geodesic_distance_mmp_debug/mesh_batch_cache/mesh_batch_<src>_<src>.npz`

4. **Merge batches** → `gt_geodesic.npz`

### Known Issues: Orphan Gaussians and Slivers

**Problem**: CGAL isotropic remesh returns meshes with "orphan vertices" — Gaussian vertices that the remesher moved or orphaned. Re-embedding these orphan Gaussians using naive face-splitting (3-split) creates sliver triangles (nearly-degenerate faces with angles → 0). Slivers cause the MMP algorithm to hang (infinite unfold loop in `distance/external/fmm/src/globals.hpp:257`).

**Fix (root cause, Track B)**: `utils/geodesic_mesh_utils.py:repair_orphan_gaussians`
- Uses CGAL closest-face projection (barycentric) for each orphan
- Snaps to vertex if max(bary) > 1−1e-6
- Snaps to edge midpoint if min(bary) < 1e-3  
- Only falls back to 3-split if no snap is possible
- Reduces sliver count dramatically

**Fix (existing data, Track A)**: Post-processing via edge-collapse:
- `scripts/tosca/subdivide/geodesic/collapse_slivers_and_remap.py`
- Union-find collapse: Gaussian vertices are soft-protected (prefer as survivor), MMP source vertices are hard-protected (never collapse)
- Translates all downstream NPZs (mesh_batch_cache/, gt_partial/) to new vertex indices

**Status**: See `planes/CLAUDE.md` for current completion state.

### Orphan-Gaussian CAP bug → triangle violations (2026-06-27, FIXED)
**Symptom**: ~7/52 sweeps' geodesic GT had triangle-inequality violations (2–6.5% rel);
all caused by **orphan Gaussians**, not the GT (clean zero-orphan sweeps were ~1e-7).
**Root cause**: dup-coord orphan Gaussians are **appended as ISOLATED singleton vertices**
(face-degree 0) at the SAME coordinate as their real main-component twin.
`find_closest_mesh_faces_barycentric_cgal` built the position→index map **last-wins**, so
the orphan's face resolved to the isolated index → its at-vertex distance was Inf → the
per-batch `Inf→finite_max*2` cap (`helper.py:_compute_batch_pipeline`) → because the cap
differs per batch, the same orphan got two distances and broke the triangle inequality.
(NOT bad triangles / NOT a solver issue — VTP reaches 100% of the main component; MMP/FMM
cannot help an isolated singleton with no edges.)
**Fix**: (1) `find_closest_mesh_faces_barycentric_cgal` now builds the map **first-wins**
(`setdefault`) so a dup coordinate resolves to the real twin → the orphan barycentric
rescue reads finite main-component distances. (2) Existing data repaired in place by
`scripts/tosca/subdivide/protected_remesh/_fix_orphan_columns.py` (re-transfers ONLY the
orphan columns from the finite `mesh_batch_cache`, idempotent, backs up to
`gt_partial/orig_pre_orphanfix/` + `orphan_fix_applied.json` marker). After the fix all 71
non-gorilla sweeps PASS (triangle 6.5%→~1e-7). Full writeup:
`plans/plan_orphan_cap_fix_2026-06-27.md`. Validators (same dir):
`_validate_geo_oneshape.py` (skill per-shape), `_investigate_geo.py`,
`_investigate_unreachable.py` (topology: isolated-singleton confirmation).

### Mesh refinement method: isotropic (default) vs butterfly (opt-in) — 2026-06-24
`tools/protected_remesh_embedded.py` now takes `--embed_method {isotropic,butterfly}`
(default `isotropic` ⇒ unchanged). `butterfly` (`tools/butterfly_embed.py`) is an
**opt-in alternative**: build from the coarse base mesh, butterfly-subdivide (ω=0,
interpolatory) to `max-embed_before`, embed Gaussians with the existing
`embed_gaussians_in_mesh`, **pin the Gaussian indices** through the final
subdivision (`mesh_levels_lib._butterfly_family_pinned`), then project the new
midpoints back onto the L0 (GT butterfly) surface (CGAL barycentric). Output is
schema-identical (`geodesic_mesh_data.npz` + `butterfly_embed_stats.json`); budget
auto-caps the level so V stays under the 3.3M cap (wolf butterfly_4→3). Wired into
`batch_remesh_one.sh <shape> <sweep> [method] [embed_before]`, `dispatch_remesh_all.sh
--method --embed_before --sources`, and `validate_all.py` (reads either stats schema).

**VERDICT (16-sweep comparison, `plans/report_embedding_comparison.md`): keep
ISOTROPIC as default.** Both methods pin Gaussians byte-exact (`pin_err=0`) and are
surface-faithful (butterfly Hausdorff ≤0.06% bbox-diag; isotropic ~machine-zero by
CGAL construction) and match GT holes; **but butterfly produces 2–10% <5° slivers vs
isotropic's <0.8%** — and slivers hang MMP. Butterfly's only edge: it retains 100% of
Gaussians (isotropic drops ~0.04% as CGAL dup-coord phantoms; orphans=0). Those
dropped Gaussians are a **non-issue**: `transfer_geodesic_to_gaussians` barycentric
mode re-projects EVERY original Gaussian onto the final mesh and interpolates — proven
148,823/148,823 on cat0/u17 (`scripts/tosca/subdivide/protected_remesh/test_barycentric_dropped_gaussians.py`).
Full design + decisions: `plans/plan_butterfly_embed_tosca_2026-06-24.md`.

---

## Data Paths

```
TrainData/Polynomial/SyntheticColmapData/
└── blue_texture/
    └── <Surface>/           # Paraboloid, Saddle, HyperbolicParaboloid
        └── level_0<N>/      # 02, 03, 04 (mesh resolution levels)
            └── output/
                ├── point_cloud/iteration_45000/point_cloud.ply   # Gaussian splat output
                └── geodesic_distance/
                    ├── gt_partial/sources_batch_*.npz            # Per-source batches
                    └── gt_geodesic.npz                           # Merged GT distances

TrainData/TOSCA/SyntheticColmapData/
└── ncc_3d_texture/
    └── <shape>/             # cat0, cat2, centaur0, … wolf0
        └── high_res_subdivide_butterfly_3/
            └── light_0/
                └── sweep_uXX/        # Best benchmark sweep chosen per shape
                    ├── output/        # Gaussian splat output
                    └── geodesic_distance/
                        ├── embedded_mesh/geodesic_mesh_data.npz
                        ├── embedded_mesh_fixedB/…                # Track B (orphan-fix) output
                        └── …/gt_geodesic.npz
```

---

## GT Geodesic NPZ Format (`gt_geodesic.npz`)

| Key | Shape | Description |
|-----|-------|-------------|
| `dgauss` | (n_sources, n_gaussians) | Geodesic distance from each source to each Gaussian |
| `source_indices` | (n_sources,) | Mesh vertex IDs of sources |
| `source_gaussian_indices` | (n_sources,) | Gaussian indices of source Gaussians |
| `closest_mesh_indices` | (n_gaussians,) | Mesh vertex each Gaussian is anchored to |

---

## Mesh NPZ Format (`embedded_mesh/geodesic_mesh_data.npz`)

| Key | Shape | Description |
|-----|-------|-------------|
| `vertices` | (V, 3) f64 | Mesh vertex positions |
| `faces` | (T, 3) i32 | Triangle vertex indices |
| `gaussian_vertex_indices` | (n_gauss,) i64 | Which vertex index each Gaussian maps to |
| `main_component_vertex_mask` | (V,) bool | Mask of main connected component |

---

## Texture Types

- **`blue_texture`** (polynomial): Simple uniform blue. Minimal photometric complexity.
- **`ncc_3d_texture`** (TOSCA): More photometric variation for better NCC multi-view consistency during Gaussian training. Provides richer color variation so the photometric loss drives better geometry.

---

## TOSCA Butterfly Subdivision

`high_res_subdivide_butterfly_3` = the original TOSCA mesh was Butterfly-subdivided 3 times before being used as the GT mesh. This provides:
1. Higher resolution mesh for more accurate geodesic computation
2. Better COLMAP point cloud (sampled from subdivided mesh)
3. The COLMAP images are also rendered from the subdivided mesh

**The Gaussian training uses images rendered from the subdivided mesh**, but geodesic computation happens on the protected-remeshed version of the subdivided+embedded mesh.

---

## Non-Obvious Details

- **Barycentric vs vertex-snapping GT**: Polynomial pipeline uses barycentric interpolation of face-vertex geodesics (O(h²) accuracy). TOSCA uses Gaussian embedding (inserts Gaussians as actual mesh vertices), which eliminates the transfer error entirely.
- **Normal-guided projection** (TOSCA): Gaussian is projected along the interpolated vertex normal rather than orthogonally. This is more accurate for curved surfaces.
- **FPS source sampling** (TOSCA): Sources are selected via Farthest Point Sampling on embedded Gaussian positions, ensuring uniform coverage.
- **MMP source count**: 32 sources per shape (each an independent SLURM job). These 32 sources become the training "source points" for that shape.
- **`gaussian_positions` in gt_partial are raw PLY Gaussian centers — NOT mesh surface positions.**
  The `gaussian_positions` field in `gt_partial/sources_batch_*.npz` stores the original 3D Gaussian splat center positions read directly from the PLY file. Gaussian splats are volumetric blobs that can float anywhere in 3D space; they are NOT constrained to the mesh surface. The embedding step projects each Gaussian onto the nearest mesh face to create a representative mesh vertex (`gaussian_vertex_indices` / `closest_mesh_indices`), but the raw PLY position is preserved separately. As a result, `closest_mesh_distances` (the distance from the raw Gaussian center to its nearest mesh vertex) can be large — up to ~4 units — and is NOT an error or a sign the embedding is wrong. Do NOT use `gaussian_positions` to verify embedded mesh vertex correctness; use `vertices[gaussian_vertex_indices]` instead.
