# Plan: Restore Pre-Collapse Meshes + FMM Patch Sliver-Split Repair (2026-05-24)

## Context

The Track-A sliver-collapse approach (collapse_slivers_and_remap.py) was applied to all 28 sweeps
on 2026-05-23. Post-collapse MMP data now shows fundamental validation failures:
- Triangle inequality violations with max ~334 (should be near 0)
- Symmetry failures with max ~322

Root cause: the vertex remapping introduced by collapse (remap[], compact arrays, orphan-fix)
produced vertex-index bugs that corrupted the translated MMP distances. The pre-collapse MMP data
(in .bak files and tarballs) is valid — it was computed on the original mesh.

New approach:
1. Restore the original pre-collapse mesh + MMP from .bak files (cross-check against tarballs)
2. Rename current collapsed-mesh files to .bak_post_collapse_* (in-place, recoverable)
3. **Main mesh is NOT modified** — slivers remain in the original mesh
4. Update FMM repair: when building the local sub-mesh patch around each inf-distance cluster,
   split slivers within that patch before running FMM on it
   - Split is midpoint-of-longest-edge, iterative until no slivers in patch
   - Result vertices beyond original patch boundary are discarded after FMM;
     only original-mesh vertex distances are kept
5. Run updated FMM repair per source → fill inf-distance regions
6. Rebuild gt_partial from restored mesh_batch_cache + FMM repair
7. Validate: triangle inequality + symmetry must show only small errors

## Dependencies

- .bak_pre_collapse_* files exist in all 28 sweep dirs (confirmed)
- _geodesic_backups_2026-05-23 tarballs exist for all 28 sweeps (confirmed)
  - Tarballs contain: geodesic_distance/embedded_mesh/ + geodesic_distance_mmp_debug/mesh_batch_cache/
  - Tarballs do NOT contain gt_partial/ → gt_partial must be rebuilt
- 17 sweeps have mesh_batch_cache (full FMM repair in scope)
- 11 sweeps have no mesh_batch_cache (mesh restore only; MMP/FMM deferred)

## Sweep Scope

### Full scope (restore + FMM patch repair + gt_partial rebuild):
cat0/u16, cat0/u17, cat2/u20, centaur0/u8, centaur0/u17, centaur5/u14, centaur5/u19,
david0/u17, dog0/u15, dog0/u17, gorilla5/u8, horse0/u8, horse10/u14, michael2/u14,
michael2/u17, victoria0/u15, wolf0/u8

### Mesh-restore only (no MMP/FMM yet):
centaur1/u14, david0/u16, gorilla5/u14, gorilla8/u27, horse10/u15, michael0/u15,
michael0/u17, michael16/u16, michael16/u17, victoria2/u17, victoria2/u15_okd

## Steps

### Phase 0: Baseline check
- [ ] **0a** — Read all existing `geodesic_validation_report.json` / `step6_validation_report.json`
      to confirm which sweeps have triangle-inequality hard fails.
      Script to write: `scripts/tosca/subdivide/geodesic/check_all_validation_reports.py`
      Output: summary table (sweep | n_violations | max_violation | symmetry_pass | status)

### Phase 1: Restore pre-collapse meshes (all 28 sweeps)

- [ ] **1a** — Write restore script: `scripts/tosca/subdivide/geodesic/restore_pre_collapse_mesh.py`
      
      Per sweep:
      1. Discover bak suffix via glob: `geodesic_distance/embedded_mesh/geodesic_mesh_data.npz.bak_pre_collapse_*`
      2. Cross-check against tarball: compare vertex count + first 100 vertex positions (warn if mismatch)
      3. For `geodesic_distance/embedded_mesh/`:
         - Rename `geodesic_mesh_data.npz`   → `geodesic_mesh_data.npz.bak_post_collapse_<TS>`
         - Rename `geodesic_mesh.ply`         → `geodesic_mesh.ply.bak_post_collapse_<TS>` (if exists)
         - Copy `.bak_pre_collapse_*`         → `geodesic_mesh_data.npz` (active)
         - Delete `orphan_fix_v1_applied.json` (no longer valid)
      4. For `geodesic_distance_mmp_debug/mesh_batch_cache/`:
         - For each `mesh_batch_*.npz`: rename → `mesh_batch_*.npz.bak_post_collapse_<TS>`
         - For each `mesh_batch_*.npz.bak_pre_collapse_*`: copy → `mesh_batch_*.npz` (active)
      5. For `geodesic_distance_mmp_debug/gt_partial/`:
         - Rename all `sources_batch_*.npz` → `sources_batch_*.npz.bak_post_collapse_<TS>`
         - (gt_partial rebuilt in Phase 3; do not restore old bak gt_partial)
      6. Write marker: `restore_pre_collapse_applied.json` with {timestamp, V_old, sweep_path}
      
      Flags: --sweep PATH, --all (all 28), --dry-run, --shapes (filter by shape name)

- [ ] **1b** — Pilot run on wolf0/u8:
      ```bash
      python scripts/tosca/subdivide/geodesic/restore_pre_collapse_mesh.py \
          --sweep TrainData/TOSCA/.../wolf0/.../sweep_u8 --dry-run
      # if ok:
      python scripts/tosca/subdivide/geodesic/restore_pre_collapse_mesh.py \
          --sweep TrainData/TOSCA/.../wolf0/.../sweep_u8
      ```

- [ ] **1c** — Sanity-check restored wolf0/u8:
      - Restored `geodesic_mesh_data.npz`: V count ~1,476,050 (pre-collapse), no orphan row marker
      - One `mesh_batch_cache/mesh_batch_*.npz`: distances[source_vertex] ≈ 0 (self-distance < 0.01)
      - Max distance plausible (< 400 for wolf0)

- [ ] **1d** — Batch restore on all 27 remaining sweeps.

### Phase 2: Update FMM repair — add patch-local sliver split

The main mesh (geodesic_mesh_data.npz) is **never modified**. Slivers remain in the global mesh.
Sliver splitting happens only inside the local patch extracted by the FMM repair.

- [ ] **2a** — Read `compute_fmm_sentinel_repair_v2.py` carefully:
      - Find where the sub-mesh patch is extracted (BFS expansion around inf-distance cluster)
      - Identify the data structures: local vertex list, local face list, distance initialisation

- [ ] **2b** — Add `_split_patch_slivers(patch_verts, patch_faces, patch_dists)` function:
      ```
      L = median edge length of patch
      sliver: area < (L*1e-5)^2 OR shortest_height < L*1e-5
      
      iterative rounds (max 50):
        for each sliver face:
          find longest edge (e0, e1)
          mid = (patch_verts[e0] + patch_verts[e1]) / 2
          new_vid = len(patch_verts)
          append mid to patch_verts; append inf to patch_dists (FMM will fill)
          replace face [A,B,C] with [new_vid,A,C] + [new_vid,B,C]
          find and split neighbor sharing edge (A,B): [A,B,D] → [new_vid,A,D]+[new_vid,B,D]
        check if new faces are slivers → add to next round
        if no slivers: break
      
      returns: extended patch_verts, extended patch_faces, extended patch_dists,
               n_original_verts (index boundary — only [0:n_original_verts] results kept)
      ```

- [ ] **2c** — Wire `_split_patch_slivers` into the FMM patch pipeline:
      - Call it after the BFS patch is assembled, before `fmmdist` is invoked
      - After FMM runs on the extended patch, discard distances for indices >= n_original_verts
      - Only original patch vertices (which have global mesh indices) get their distances stored
      - Write result to `repair_partial/repair_<src_v>.npz` (same schema as current script)

- [ ] **2d** — Test on wolf0/u8: run updated repair for 2-3 sources.
      Verify: repair_partial files contain no inf, distances look locally smooth.

### Phase 3: Rebuild gt_partial from restored mesh_batch_cache + FMM repair

- [ ] **3a** — Check `integrate_fmm_repair_v2.py` — does it already:
      - Load `mesh_batch_cache/mesh_batch_<V>_<V>.npz` for a source
      - Overlay `repair_partial/repair_<V>.npz` distances
      - Index into final distances using `gaussian_vertex_indices`
      - Write `gt_partial/sources_batch_0_<V>_<V+1>.npz`
      If yes, reuse as-is (it runs on the restored pre-collapse vertex space now).
      If no, write `rebuild_gt_partial.py` with the above logic.

- [ ] **3b** — Run on wolf0/u8 pilot.

### Phase 4: Validate

- [ ] **4a** — Run `step7b_validate_2026-05-22.py` for wolf0/u8.
      Pass criteria: triangle inequality violations near 0 (< 0.01%), symmetry near 0, self-dist < 0.01.

- [ ] **4b** — Batch validation across all 17 full-scope sweeps.

- [ ] **4c** — Final merge: `step7_merge_symmetrize_2026-05-22.py` → `gt_geodesic.npz`,
      re-run step7b_validate on merged output.

## Decisions Log

- **Restore source**: .bak_pre_collapse_* files (primary); cross-check vertex count+positions against tarballs.
  Tarballs confirmed: mesh + mesh_batch_cache only, no gt_partial.
- **Collapsed-mesh fate**: Rename to .bak_post_collapse_* in-place (recoverable).
- **Main mesh**: NOT touched — slivers remain in geodesic_mesh_data.npz. No global split script.
- **Sliver fix scope**: Local only — within the FMM patch sub-mesh, before FMM runs. Split vertices
  are temporary; only original-mesh vertex distances are written back.
- **Sliver split algorithm**: Midpoint of longest edge (2-split), iterative, applied to patch only.
- **gt_partial**: Rebuild from restored mesh_batch_cache + FMM repair. Do not use/translate old baks.
- **FMM repair scope**: Inf-distance vertices in main component (original MMP + slivers blocking FMM).
- **11 no-MMP sweeps**: Mesh restore only. FMM repair deferred until MMP is run.
- **Pilot**: wolf0/u8 first at each phase.

## Key Files

```
scripts/tosca/subdivide/geodesic/
  check_all_validation_reports.py        ← NEW — Phase 0
  restore_pre_collapse_mesh.py           ← NEW — Phase 1
  compute_fmm_sentinel_repair_v2.py     ← MODIFY: add _split_patch_slivers — Phase 2
  integrate_fmm_repair_v2.py            ← check/reuse — Phase 3
  step7b_validate_2026-05-22.py         ← reuse — Phase 4
  step7_merge_symmetrize_2026-05-22.py  ← reuse — Phase 4

TrainData/_geodesic_backups_2026-05-23/        ← reference tarballs (mesh + mesh_batch_cache)
TrainData/TOSCA/.../sweep_*/
  geodesic_distance/embedded_mesh/
    geodesic_mesh_data.npz               ← restored (pre-collapse, slivers intact)
    geodesic_mesh_data.npz.bak_post_collapse_*  ← renamed collapsed version
  geodesic_distance_mmp_debug/
    mesh_batch_cache/mesh_batch_*.npz    ← restored (pre-collapse MMP)
    repair_partial/repair_*.npz         ← FMM repair output (patch-split applied internally)
    gt_partial/sources_batch_*.npz      ← rebuilt from mesh_batch_cache + repair_partial
```

## Progress Log

- Phase 0 (validation summary): complete — 17 FAIL / 11 PASS sweeps identified from geodesic_validation_report.json (all 28 have MMP data). FAIL sweeps have max violations up to ~625. No separate script written — data collected by Explore agent.
- Phase 1 (restore script): `restore_pre_collapse_mesh.py` written and tested. Dry-run ✓. wolf0/u8 live restore ✓ — V_old=1,476,050 confirmed, 33 cache + 33 gt_partial files restored, orphan marker deleted.
- Phase 2 (FMM patch sliver-split): `_split_patch_slivers()` added to `compute_fmm_sentinel_repair_v2.py`. Sub-mesh slivers split by midpoint-of-longest-edge before FMM; new vertices get MAX_DISTANCE init; seed_local indices unchanged.
- Phase 4 pilot: FMM repair running on wolf0/u8 (4 workers). Self-distances confirmed 0.0 on restored MMP. Awaiting completion.

## Final Report

*(written when plan is complete)*
