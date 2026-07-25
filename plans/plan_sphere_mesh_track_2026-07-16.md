# Plan: Sphere Mesh-Vertex Track (analytic geodesics) — 2026-07-16

## Goal

A fourth data track (alongside Polynomial, TOSCA-Gaussian, TOSCA-mesh): unit-sphere
meshes with varied triangulations, multi-level isotropic remeshing via **pyacvd**,
and **analytic** geodesic ground truth (great-circle distance). Plugs into the
existing `input_type: mesh` pipeline unchanged (patch generation → transformer →
FM inference).

Scope agreed via 50 clarifying questions (2026-07-16). Deliverables: generation
code, pytest suite (green), the generated + validated 80-shape dataset,
DataSets configs (patch generation NOT run), docs, report, memory entry.

## Decisions (from the 50-question session)

| Topic | Decision |
|---|---|
| Scripts | `GenerateData/sphere_mesh/` (lib + thin CLI), orchestration in `scripts/sphere_mesh/` |
| Data root | `TrainData/Sphere/mesh_multilevel/sphere<i>/level_<N>_v<count>/` |
| Shapes | 80, named `sphere0..sphere79`, fully determined by seed = shape index |
| Base mesh | `pyvista.Sphere` (UV), **per-level** fresh noisy base ≈ 3× that level's target; theta/phi resolution ratio varies per shape |
| Noise | Gaussian on xyz, σ ~ U[0.1, 0.5] × mean edge length (drawn per shape), then radial re-projection to radius 1 |
| Levels | 10 levels, pure doubling: 435200, 217600, 108800, 54400, 27200, 13600, 6800, 3400, 1700, 850 (`level_1` finest … `level_10` coarsest). User may drop levels at model-config time |
| Level independence | Each level = independent pyacvd clustering (NOT nested; no L0 — analytic GT needs no transfer) |
| Counts | ±2% of target accepted; ACTUAL count in dirname (`level_<N>_v<actual>`) |
| Unit sphere | ALL vertices radially projected to radius 1; mesh.ply saved with **float64** vertices; gate: max abs(norm(v)−1) < 1e-12 after reload |
| Quality | Per-level checks (manifold, single component, Euler=2, count); on failure retry clustering with perturbed seed (few attempts) then fail shape loudly |
| Geodesic | d(u,v) = arccos(clip(u·v, −1, 1)), float64 math, float32 `dvert` |
| Sources | 128 per level, **independent per level**, analytic-geodesic FPS seeded per (shape, level) |
| npz schema | Full TOSCA parity: `dvert (S,V) f32`, `source_vertex_indices i64`, `source_positions f64`, `source_level0_indices` = nearest **finest-level** vertex (bookkeeping only, documented), `all_source_level0_indices` = same |
| Side files | `source_map.npz` only (no bary_map.npz — no transfer exists); normals embedded in PLY **and** `normals.npz` (f32) |
| Manifests | `manifest_sphere.json` + `validate_sphere.json` per shape |
| Configs | `DataSets/configs/sphere/mesh_multilevel/`: `_base_geo.yaml` + combined yaml mirroring `mesh_multilevel_clrf_v2_mmp` (input_type mesh, use_geodesic_neighbors, geodesic_method mmp, rings [2,3,4], attributes [xyz, geodesic_center], saved/model caps, cap_drop_policy farthest); ONE selector `spheres_all.txt` (80 shapes × 10 levels, fully resolved names) |
| Orchestration | srun fan-out: auto-discover free nodes, max_parallel 16, 8 CPUs/job, detached tmux, resumable `--skip_existing` |
| Env | `pip install pyacvd` into geo_splat (pyvista 0.46.5 present) |
| Git | Stay on `feat/geodesic-neighbors`; no commit unless asked |
| Tests | pytest in `GenerateData/sphere_mesh/tests/`, tiny on-the-fly ladders (temp dir): unit-sphere+schema, quality+counts, analytic-vs-FMM sanity (mean<1%, max<3%, small-distance floor), reproducibility + DataSets mesh-loader integration |
| Validation | `validate_sphere.py` per shape (srun fan-out) + aggregator; gate: unit-norm<1e-12, counts ±2%, single component, manifold, 0 Inf/NaN, self-dist<1e-6, dvert ≤ π, chord ≤ arc, triangle-inequality sample; min-angle warn-only. validate-geodesic skill: deep on 8-shape sample, fast on all. validate-mesh skill: run, document non-applicability of Gaussian-embedding parts |
| Docs | Root CLAUDE.md, GenerateData/CLAUDE.md, DataSets/CLAUDE.md, DataSets/README.md. No new module READMEs |
| Disk | ~40 GB accepted (128 sources × ∑V≈870k × 80 shapes) |

## Implementation steps

1. **`GenerateData/sphere_mesh/sphere_mesh_lib.py`**
   - `shape_rng(shape_idx)` / per-(shape,level) child seeds — full determinism.
   - `build_noisy_base(target_points, sigma_rel, theta_phi_ratio, rng)` → pyvista UV
     sphere ≈ 3× level target, Gaussian xyz noise, radial re-projection.
   - `cluster_level(base, target, rng)` → pyacvd Clustering → cluster(target) →
     create_mesh → verts/faces, outward orientation, radial projection (float64).
   - `check_level_quality(V, F, target)` → dict (counts, manifold, components,
     Euler, min-angle stats) + pass/fail.
   - `analytic_fps(V, n, rng)` → 128 source indices (geodesic FPS = arccos dots).
   - `analytic_geodesic(src_pos, V)` → (S,V) f32 via chunked float64 arccos.
   - `save_level(dir, V, F, sources…)` → float64 binary PLY (custom writer with
     double x/y/z/nx/ny/nz), `gt_geodesic.npz`, `source_map.npz`, `normals.npz`.
   - `build_shape(shape_idx, out_root, targets, num_sources, …)` → finest-first
     loop (finest KDTree gives `source_level0_indices`), retries, manifest.
2. **`GenerateData/sphere_mesh/create_sphere_levels.py`** — CLI: `--shapes` /
   `--num_shapes`, `--out_root`, `--targets`, `--num_sources 128`, `--seed_base 0`,
   `--skip_existing`, `--validate`, `--dry_run`.
3. **`scripts/sphere_mesh/`** — `generate_spheres_tmux.sh` (srun fan-out),
   `validate_sphere.py` (per shape → validate_sphere.json),
   `validate_spheres_tmux.sh`, `aggregate_sphere_report.py`,
   `make_selectors.py` (globs actual dirs → `spheres_all.txt`).
4. **Tests** (`GenerateData/sphere_mesh/tests/`) — see table above; loader
   integration via the DataSets mesh path on a tiny 3-level ladder.
5. **Generate** 80 shapes (srun fan-out, 16 jobs). Monitor + resume.
6. **Validate** (fan-out + aggregate + skills). Suspicious-data policy applies.
7. **Configs** under `DataSets/configs/sphere/mesh_multilevel/`.
8. **Docs / report / memory.**

## Known asymmetries vs the TOSCA mesh track (documented, intentional)

- No `level_0` dir and no cross-level nesting/pinning (analytic GT, independent
  per-level sources). `source_level0_indices` = nearest finest-level vertex,
  bookkeeping only.
- No `bary_map.npz`. Anything that requires an L0 transfer must fail loudly.
- mesh.ply is float64 (TOSCA saves float32) — unit-norm 1e-12 gate requires it.

## Status log

- 2026-07-16: Plan created after 50-question scoping session. Implementation started.
- 2026-07-16: Module + CLI + scripts + configs done. 15/15 tests green. Three
  generation hardening fixes found en route (documented in GenerateData/CLAUDE.md):
  (1) noise folds break pyacvd -> `untangle_and_orient` on base AND output;
  (2) rare pyacvd topology defects -> `repair_output_topology` (extra faces at
  incidence-3 edges, tiny hole fan-fill) + `keep_largest_component`;
  (3) FMM sanity test: max-err gate applied to far field >20h (near-source error
  is first-order; exact gdist holds mean<1%/max<3% strictly at 5h floor).
  sphere0 full ladder: ~9.5 min, all 10 levels PASS validate_sphere
  (ring maxima sphere0: r2=30 r3=58 r4=96). 79-shape srun fan-out dispatched
  (tmux sphere_gen, 4 nodes x 16).

- 2026-07-17: Fan-out finished: 72/80 OK, 8 failed (sphere4/18/20/30/42/66/73/79),
  all with giant-boundary-loop pyacvd outputs. ROOT CAUSE (probed empirically): a
  razor-thin ACVD RESONANCE — e.g. (aspect 1.245, base 326400, target 108800)
  yields 525 boundary edges even with ZERO noise, while +-15% base density at the
  SAME aspect is perfectly clean; neighboring aspects 1.22/1.28 clean. Noise and
  sigma are irrelevant (failed shapes include sigma 0.17; sigma 0.45 shapes pass).
  v1 retries only re-drew noise (same grid) so resonances were fatal. FIX (v2):
  +7%/attempt base-density bump in build_level (attempt 0 unchanged =>
  already-passing levels byte-identical) + untangle stall-expansion + base_floor
  20k. Coarse levels 8-10 to be regenerated under v2 for uniform provenance.

- 2026-07-17: Resonance fix VERIFIED: all 9 failing (shape, level) cases pass
  (attempts 0-2). Decision: regenerate ALL 80 shapes under v2 (v1 data wiped,
  logs archived to _gen_logs_v1) — v1-passing levels are not guaranteed
  byte-reproducible under v2 (stall-expansion can alter untangle trajectories),
  and a single-version dataset keeps the "seed => byte-identical" guarantee
  honest. v2 fan-out dispatched (80 shapes, 16 parallel).

- 2026-07-17: v2 regeneration COMPLETE: 80/80 shapes, 0 failures, 39 GB, median
  14.1 min/shape, 38/800 levels auto-retried. Validation: 80/80 PASS
  (aggregate + per-shape gate), deep validate-geodesic 8/8 PASS (worst triangle
  viol 2.38e-07 = f32 rounding, 0 Inf), validate-mesh applicable subset 3/3 PASS.
  Exact ring maxima r1=14 r2=38 r3=71 r4=108 -> final caps in configs (0 culling).
  Selector written (800 lines, --require_pass). DONE — see
  report_sphere_mesh_track_2026-07-16.md.

## Progress

- [x] pyacvd installed (0.3.3 + pykdtree)
- [x] Module code
- [x] Orchestration scripts
- [x] Tests green (15/15)
- [x] Dataset generated (80/80, v2, 0 failures)
- [x] Validation PASS (80/80 + deep 8/8 + mesh-quality 3/3)
- [x] Configs written (caps = EXACT measured ring maxima 38/71/108)
- [x] Docs updated
- [x] Report + memory
