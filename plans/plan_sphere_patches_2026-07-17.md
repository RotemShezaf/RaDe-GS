# Plan: Sphere mesh-vertex training-patch dataset (`sphere_mm_80`) — 2026-07-17

Follow-up to [plan_sphere_mesh_track_2026-07-16.md](plan_sphere_mesh_track_2026-07-16.md)
/ [report_sphere_mesh_track_2026-07-16.md](report_sphere_mesh_track_2026-07-16.md).
The sphere GEOMETRY (80 shapes × 10 pyacvd levels, analytic geodesic GT, 128
sources/level) is generated + validated (80/80 PASS). This plan turns it into the
**training-patch dataset** and the gen/train scripts, mirroring the active TOSCA
`mesh_multilevel_clrf_v2_mmp` (+ `_r1min`) pipeline.

## Decisions (from the 20-question intake, 2026-07-17)

| Topic | Decision |
|---|---|
| `patch_max_neighbors` (saved width) | **38 / 71 / 108** = exact dataset-wide topology maxima (ring2/3/4) ⇒ 0 culling at generation |
| `model_ring_size_mapping` (model cap) | **decide from measured sphere VALID-neighbor stats** → task-2 AskUserQuestion |
| `use_r1_min_val` | **true** (mirror `_r1min`; user edited `_base_geo.yaml`) → trailing block = 6, ENTRY=5 |
| `geodesic_method` | **mmp** (EXACT geo-from-center for sort/cull + PE) |
| rings | **2, 3, 4** |
| size | full **500 / 20** → ~8.0 M examples/ring (80 shapes × 10 levels × 500 × 20) |
| on-disk dtype | **float32** (cast in the combine step; loader trains in f32 anyway) → ~35 GB |
| scope | all 80 shapes, levels 1–10 (no exclusion gate; all PASSED) |
| task-3 sliver test | worst 5 by min-angle (sphere5/level_5 @ 0.0017°, +4 fine level_1); **gate generation on it** |
| gen nodes | **gipdeep7 (80) + gipdeep9 + gipdeep12 + gipdeep10** — gipdeep1 NOT mounted (checked 2026-07-17), gipdeep7 IS |
| model cap (chosen 2026-07-17) | **{2:16, 3:34, 4:58}** — ~p99.9 valid, truncates ~0.05/0.09/0.12% of patches |
| geo_threads/job | 8 (mirror `_r1min` perlevel launcher) |
| scripts location | `scripts/sphere_mesh/patches/` + `scripts/sphere_mesh/train/` |
| launcher | per-(shape,level) srun (mirror `_r1min/generate_patches_perlevel.sh`) |
| model configs | geo_ring4 (main) + geo_ring3 |
| launch training | **no** — create scripts/configs only |
| plan file | this file (Plan Policy) |
| config sync | fix `_base_geo.yaml`, regenerate `combined_sphere_mm_80.yaml` from base |
| docs | DataSets/CLAUDE.md, new scripts README, scripts/CLAUDE.md, root CLAUDE.md + MEMORY |
| validation | full: on-disk width==saved, loader==model cap, NaN/Inf, counts, geo-cap monotonic + valid-count |

## Wiring verification (done, 2026-07-17) — all PASS

mesh-topology rings; `normalize_from_center` read from config; load-time order =
reshape(saved)→**dropout(drop source-geo > r1_min)**→**geo-cap(closest model_max by
`geodesic_center`)**→normalize→pad; PE + sort by geodesic_center (zeroed as feature);
geo-from-center via mmp. Row layout with r1_min=true: per-neighbor ENTRY=5
(xyz3+geo_center1+source_geo1), trailing=6 (p_features4 + r1_min1 + target1) ⇒ row
width = `saved_cap*5 + 6` (ring2 196, ring3 361, ring4 546). The geo-cap only ever
drops a VALID neighbor when valid_count>model_cap ⇒ model cap sized from VALID-count
distribution.

## Steps

1. [done] Read report, gather templates, verify wiring + row layout.
2. [in progress] **Task 2** — measure sphere VALID-neighbor-count distribution
   (topology rings + 128-source dvert; valid ⇔ dvert[src,nbr] ≤ dvert[src,pt]).
   Show percentiles + truncation table; AskUserQuestion for `model_ring_size_mapping`.
3. **Task 3** — MMP sliver smoke test on the worst-5 levels (no-hang + finite +
   exact-vs-fmm agreement); gate generation on PASS.
4. Finalize `_base_geo.yaml` (chosen model cap) + regenerate combined config.
5. **Task 4** — scripts: `patches/` (perlevel launcher + combine, float32 merge) +
   `train/` (train_geo_ring{3,4}{,_tmux}.sh) + model configs geo_ring3/geo_ring4.
6. Verify gipdeep1/7 mount (fallback gipdeep9/12/10).
7. **Task 8** — generate (800 per-level jobs → combine per-shape → merge to single
   `all/` float32 file per ring).
8. **Task 9** — full validation.
9. **Task 7** — update docs + MEMORY; write final report.

## Progress (2026-07-17)
- Wiring + row layout verified; smoke-gen (sphere0/level_9) confirms widths
  196/361/546 = cap×5+6 and loader returns model caps 16/34/58 (NaN/Inf-clean,
  geo-cap monotonic). combine_to_all casts f64→f32 correctly.
- Task-2 valid-count: model cap **{2:16, 3:34, 4:58}** (~p99.9; truncates ~0.05/0.09/0.12%).
- Task-3 sliver MMP: **5/5 PASS** — no hang on min-angle 0.0017° (sphere5/level_5) or the
  435k level_1 slivers; 0 non-finite/neg/LB-viol; ~51s/435k-level ring4. Gate cleared.
- Task-8 generation DONE (~52 min wall, 0 errors): **8,000,000 examples/ring exactly**,
  widths 196/361/546, float32, **34 GB**, `_parts` auto-deleted after the gated combine.
- Task-9 validation **PASS (0 problems)**: on-disk width==saved×5+6 (0-culling proof),
  dtype float32, counts 8M, NaN/Inf=0, labels finite&≥0, loader rows==model caps 16/34/58,
  geo-cap monotonic by geodesic_center. Report: `report_sphere_patches_2026-07-17.md`.
- **STATUS: COMPLETE.**

## Open risks
- MMP on slivers can hang (classic hazard) → task-3 gate + per-level timeout.
- Single merged `all/` ring4 file ≈ 8M×546×4 B ≈ 17 GB (f32); loader reads ONE file
  per ring (globs, picks first match) ⇒ merge to a single file is REQUIRED.
