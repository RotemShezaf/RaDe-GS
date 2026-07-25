# Plan — Orphan-Gaussian cap fix (TOSCA Gaussian track) 2026-06-27

Companion to `HANDOFF_tosca_geodesic_2026-06-26.md`. Conda env `geo_splat`.

## Context / how we got here
User reported the geodesic jobs were "stuck". They were not running at all — the
overnight sbatch round finished ~01:03 (2026-06-27) and the pipeline stalled.
State of the 64-source GT (FPS-64, nested 32⊂64 via two resumable c32 runs):
- **52/74 sweeps complete at 64 sources** (49 non-gorilla + 3 gorilla).
- **22 non-gorilla sweeps stuck at 32** (their 2nd c32 run failed to schedule / cancelled).
- Nothing merged to `gt_geodesic.npz`.

Per user request, validated the 52 complete sweeps FIRST (validate-geodesic skill)
and investigated GT quality before finishing/merging.

## Validation findings (52 complete sweeps)
- **Gate (49 non-gorilla): PERFECT** — source self-distance = 0; the 64 sources ARE
  the seeded FPS-64 (positional match ≤0.2% bbox = the documented Gaussian-centre
  remap); **zero batch overlap (no double)**; **zero reachable/main-component Inf**
  in `mesh_batch_cache`.
- **42/52 clean** (tri_rel ≈ 1e-7). The **13 zero-orphan sweeps** are exactly the
  perfectly-clean ones.
- **7 non-gorilla sweeps "FAIL"** with relative triangle violations 2.2–6.5% — caused
  ENTIRELY by orphan Gaussians (see root cause). `worstK_capped = N/N` for all.
- **Gorilla (3): FMM** — asymmetry 9–14% + teeth Inf + gorilla8/u27 self-dist 0.10 /
  FPS 2.5%. PARKED (user will try MMP later).

## ROOT CAUSE (confirmed on david10/u17)
- Mesh main component = **100.000%** (3,137,931 verts). The only Inf verts are **11
  isolated singletons** (component size 1), Inf from ALL sources: **7 = appended
  orphan-Gaussian verts** (face-degree 0) + 4 stray. No bad-triangle blockage, no
  flaky/partial Inf. (So MMP/FMM CANNOT help — singletons have no edges.)
- Orphan Gaussians = dup-coord phantoms CGAL dropped, then **appended as isolated
  vertices** at the *same coordinate* as their real main twin.
- `find_closest_mesh_faces_barycentric_cgal` builds a **last-wins** position→index
  map ([helper.py:1073-1075]) → the shared coordinate resolves to the **isolated
  orphan index** → barycentric rescue reads Inf → cap (`finite_max*2`, [helper.py:395-401]).
- Cap is **per-batch** (david10: 369.89 vs 409.79) ⇒ same orphan gets two different
  fake distances ⇒ triangle inequality breaks by up to the gap (6.5%).
- Scope: **294 orphan Gaussians across 39/52 sweeps** (0.005% of Gaussians). All
  non-orphan GT is exact.

## FIX (approved: barycentric onto main component)
1. **Code fix** — `find_closest_mesh_faces_barycentric_cgal`: build `pos_to_idx`
   **first-wins** (`setdefault`) so a dup coordinate resolves to the real (earlier,
   main-component) vertex, never the appended isolated orphan. One-line, fixes the
   rescue for ALL future runs (incl. the 22 stuck). [STATUS: DONE — setdefault]
2. **Validate fix** on david10 — orphan barycentric now finite, per-source-varying,
   ≤ non-orphan max. [STATUS: DONE — david10 orphans 4.56–195.10 (was const 369.89/409.79), 0 Inf face verts]
3. **Re-transfer existing 39 affected sweeps** (orphan columns only) — targeted
   post-process: reuse `mesh_batch_cache` (finite main distances) + fixed barycentric,
   overwrite ONLY the orphan columns in `gt_partial` (backup first). No VTP, leaves
   the 99.99% correct non-orphan data untouched. [STATUS: DONE — 37 fixed (all_finite),
   11 no-orphan, david10 already; backups in gt_partial/orig_pre_orphanfix/].
4. **Re-validate** the fixed sweeps (validate-geodesic skill). [STATUS: DONE — 49/49
   non-gorilla PASS, 0 WARN/FAIL; the 7 previously-elevated sweeps now tri ~1e-5].

## THEN (gated on confirmation)
5. **Finish the 22 stuck sweeps → 64** (resumable dispatch, fixed code so orphans
   correct from the start). [STATUS: DONE — 22/22 COMPLETED (jobids 89987-90008,
   1.5-3.2h each), all at 64 sources. Orphan re-transfer applied to the 13 orphan-bearing
   ones via `_fix_orphan_columns.py` (13 fixed all_finite, 9 no-orphans, 0 problems).]
6. **Merge all 74 → `gt_geodesic.npz`** (`--merge_only`) + final validate. [STATUS: DONE —
   74/74 gt_geodesic.npz written; sanity 74/74 OK (64 src, 0 NaN, non-gorilla 0 Inf, sane
   max); skill re-validate: 49/49 complete non-gorilla PASS + 22/22 newly-finished PASS =
   **71/71 non-gorilla PASS, 0 WARN/0 FAIL**. Gorilla (3) parked.]
7. Gorilla MMP attempt — LATER (user). Docs + memory update.

## DONE — 2026-06-27
All 74 sweeps complete at 64 FPS sources; orphan-cap bug fixed (code first-wins +
data re-transfer, 290+ orphans across 51 sweeps); 71/71 non-gorilla PASS; merged
`gt_geodesic.npz` for all 74. Remaining (separate phases): gorilla MMP (user),
docs/memory update, then patches regen + model retrain.

## Key artifacts
- Validators: `scripts/tosca/subdivide/protected_remesh/_validate_geo_oneshape.py`,
  `_investigate_geo.py`, `_investigate_unreachable.py`, `_test_orphan_fix.py`
- Summary: `TrainData/TOSCA/.../ncc_3d_texture/geodesic_validation_summary_complete64.json`
- Lists: `gaussian_sources/{tosca_p4_complete64.txt (52), tosca_p4_stuck32.txt (22)}`
