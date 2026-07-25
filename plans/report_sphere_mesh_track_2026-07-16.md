# Report: Sphere Mesh-Vertex Track (analytic geodesics) — 2026-07-17

Plan: [plan_sphere_mesh_track_2026-07-16.md](plan_sphere_mesh_track_2026-07-16.md)
(scoped via a 50-question session). Status: **COMPLETE — 80/80 shapes generated
and validated PASS.**

## What was built

A fourth data track: 80 noisy **unit-sphere** meshes (`sphere0..sphere79`,
seed = shape index, fully deterministic) with **analytic** great-circle geodesic
GT (`d = arccos(u·v)`), 10 independent pyacvd levels per shape
(435200 → 850, pure doubling), 128 analytic-FPS sources per level.
Plugs into the existing `input_type: mesh` pipeline unchanged.

| Deliverable | Where |
|---|---|
| Generation lib + CLI | `GenerateData/sphere_mesh/{sphere_mesh_lib.py, create_sphere_levels.py}` |
| Tests (15, all green) | `pytest GenerateData/sphere_mesh/tests/` |
| Orchestration | `scripts/sphere_mesh/{generate_spheres_tmux.sh, validate_spheres_tmux.sh}` |
| Validators | `scripts/sphere_mesh/{validate_sphere.py, aggregate_sphere_report.py, _validate_geo_deep.py, _validate_mesh_quality.py}` |
| Selector maker | `scripts/sphere_mesh/make_selectors.py` |
| Dataset configs | `DataSets/configs/sphere/mesh_multilevel/{_base_geo.yaml, combined_sphere_mm_80.yaml, gaussian_sources/spheres_all.txt}` |
| Data (39 GB) | `TrainData/Sphere/mesh_multilevel/sphere<i>/level_<N>_v<count>/` |
| Docs | root CLAUDE.md, GenerateData/CLAUDE.md, DataSets/CLAUDE.md, DataSets/README.md |

Per-level files: `mesh.ply` (float64, unit-norm < 1e-12 after reload, normals
embedded), `gt_geodesic.npz` (TOSCA-parity keys; `dvert` (128,V) f32),
`normals.npz`, `source_map.npz`. Per shape: `manifest_sphere.json`,
`validate_sphere.json`, `geodesic_validation_report.{json,pdf}` (8-shape deep
sample), `mesh_validation_report.{json,pdf}` (3-shape sample). No `level_0`,
no `bary_map.npz`, levels NOT nested (analytic GT needs no transfer);
`source_level0_indices` = nearest finest-level vertex, bookkeeping only.

## Generation stats

- 80/80 shapes, 800/800 levels, **0 failures** under generator v2.
- Median build 14.1 min/shape (max 51.2 with resonance retries); 16-way srun
  fan-out over 4–5 free gipdeep nodes; total wall ≈ 1.5 h per full pass.
- 38/800 levels needed retry attempts (all recovered automatically).
- Disk: 39 GB (within the accepted 40 GB budget).

## Validation results (all PASS)

- **Per-shape gate (80/80 PASS)** — `validate_sphere.py` on every level:
  unit-norm < 1e-12 (measured 2.2e-16), counts ±2% (dirname = actual), single
  component, watertight + winding-consistent, Euler 2, 0 Inf/NaN, self-dist
  < 1e-6, dvert ≤ π, chord ≤ arc, triangle-inequality sample, source-source
  symmetry, stored-vs-analytic recompute ≤ f32 rounding.
- **Deep validate-geodesic (skill), 8-shape sample** (sphere0/4/20/30/42/55/73/79
  — biased toward resonance-affected shapes), all levels: **1M randomized
  triangle triples + 200k NN-Lipschitz pairs per level — 8/8 PASS**, worst
  triangle violation 2.38e-07 (pure float32 rounding), 0 Inf.
- **validate-mesh (skill), applicable subset** on sphere0/30/73: topology +
  triangle-quality PASS, 0 warnings. The skill's core CGAL-Gaussian-projection
  flow is **N/A by design** (no Gaussians, no embedded mesh) — matching the
  skill's own "mesh-vertex dataset" note.
- **Exact ring-size scan** (ALL vertices × 800 levels): max ring1=14, ring2=38,
  ring3=71, ring4=108 (means ~5/19/39/67). These are the configs' saved caps
  ⇒ 0 culling. The pre-scan placeholder (36) would have culled ring-2.

## Two pyacvd failure modes found + fixed (generator v2)

1. **Noise folds break ACVD**: Gaussian noise folds triangles; clustering a
   folded base emits boundary/non-manifold edges and flipped faces. Fixed by
   `untangle_and_orient` (radial winding fix + Laplacian smoothing of vertices
   on duplicated directed edges, with stall-driven 1-ring expansion) run on the
   base AND the output, plus `repair_output_topology` (drop extra faces at
   incidence-3 edges, fan-fill tiny holes) + `keep_largest_component`.
2. **ACVD resonances (the 8/80 killer)**: at razor-thin (grid, n_clusters)
   combos ACVD shreds the output with giant holes — e.g. (aspect 1.245, base
   326400, target 108800) → 525 boundary edges with ZERO noise, while ±15%
   base density at the same aspect is clean. Noise/sigma irrelevant. Since a
   noise-seed retry keeps the same grid, v1 retries were futile. Fixed by a
   **+7%/attempt base-density bump** (attempt 0 unchanged ⇒ passing levels
   reproduce byte-identically) + `base_floor` 20k for coarse levels.

After the v2 fixes the ENTIRE dataset was regenerated from scratch under one
code version (v1 data wiped, logs archived to `_gen_logs_v1`) so the
"seed ⇒ byte-identical" guarantee holds for the shipped data.

## Notes / follow-ups

- **Slivers**: min face angle can reach ~0.002° at fine levels (warn-only by
  agreed gate; pct<1° ≤ 0.1% everywhere, aspect ratios modest). Analytic GT is
  unaffected; watch MMP runtime during patch generation (classic MMP hazard).
- Patch generation was intentionally NOT run (agreed scope). One command away:
  `python DataSets/create_tosca_training_patches.py --config
  DataSets/configs/sphere/mesh_multilevel/combined_sphere_mm_80.yaml`
- FMM sanity vs analytic (test suite): mean rel err < 1% everywhere; max gate
  applied to far field (>20 mean edges) because FMM near-source error is
  first-order; exact gdist meets mean<1% / max<3% strictly.
- Known repo-wide (pre-existing) issue that will affect sphere eval too:
  `_denormalize_results` xyz-offset bug (see report_pipeline_bias_fixes_2026-07-14).
