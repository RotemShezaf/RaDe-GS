# Plan: Migrate All TOSCA Sweeps to fixedB+B3.5 Mesh (2026-05-23)

## Context

Track B produced `embedded_mesh_fixedB/` for 26/28 active sweeps (orphan-fix via CGAL projection + snap). These meshes are better than Track A (no artificial slivers from naive 3-split), but still have residual CGAL slivers (~100–11k per sweep). This plan:

1. Generates the 2 missing fixedB dirs (dog0/u15, michael16/u17)
2. Runs B3.5 sliver-collapse on all 28 fixedB dirs
3. Modifies `collapse_slivers_and_remap.py` to (a) accept `--mesh_subdir`, (b) save `vertex_remap.npy`
4. Translates existing MMP data (mesh_batch_cache + gt_partial) from current vertex space → fixedB+B3.5 vertex space
5. Renames: `embedded_mesh` → `embedded_mesh_backup`, `embedded_mesh_fixedB` → `embedded_mesh`
6. Runs FMM repair for all shapes with MMP data
7. Runs MMP from scratch for shapes with no MMP data
8. Validates with `step7b_validate_2026-05-22.py`

**Git branch**: `merge-upstream` (current branch — no new branch needed unless user requests)

## Dependencies

- Depends on: Track A complete (A3 ✓), Track B B3 complete (26/28 ✓)
- Blocked by: dog0/u15 fixedB generation (Phase 0) before B3.5 can run on it
- Blocked by: michael16/u17 fixedB regeneration (Phase 0) before B3.5 can run on it
- Must complete Phase 2 verification before Phase 3 translation

## Active Sweep Inventory (28 sweeps)

### Track A Projection Validity (2026-05-23 sanity check)

Checked `V_A[gvi_A[k]] == bak_pre_protected surface projection[k]` for all 28 shapes.
**24 shapes: Track A correct (max_dist=0).**
**4 shapes: Track A WRONG — orphan Gaussians placed at 3-split centroids, NOT surface projections:**

| Shape | N_gauss | bad>1e-3 | % wrong | max_dist |
|---|---|---|---|---|
| dog0/u15  | 86,445  | 55,662 | 64% | 0.74 |
| gorilla5/u14 | 140,671 | 111,273 | 79% | 0.77 |
| gorilla5/u8  | 141,577 | 111,589 | 79% | 1.37 |
| michael2/u17 | 101,787 | 75,537  | 74% | 0.47 |

These 4 shapes have invalid Track A meshes — their MMP data (where it exists) is computed
on a mesh with many Gaussian vertices at wrong positions. fixedB is the correct replacement.
Note: gorilla5 fixedB has V=8.4M (2.7× Track A) and michael2/u17 fixedB has V=18M (5.6×
Track A) — over-remeshing issue to resolve before using those fixedB meshes.

```
Group A — Has MMP data, fixedB OK, Track A valid (13 shapes):
  cat0/u16  cat0/u17*  cat2/u20   centaur0/u8   centaur0/u17
  centaur5/u14  centaur5/u19  david0/u17  dog0/u17
  horse0/u8  horse10/u14  michael2/u14  victoria0/u15  wolf0/u8

  * cat0/u17: 10/32 cache files in OLD (pre-Track A) vertex space (dist_shape=(1,2072489));
    22/32 cache files in Track A space (dist_shape=(1,1940379));
    ALL 32 gt_partial untranslated (OLD space: source_indices up to 2,059,245, closest_mesh_indices up to 2,072,488);
    need OLD backup NPZ for mapping: geodesic_mesh_data.npz.bak_pre_collapse_20260523_045752

Group A2 — Has MMP data, fixedB exists BUT Track A WRONG (3 shapes — invalid projections):
  dog0/u15  (cache=31, gt=31; fixedB generated from bak_pre_remesh copy)
  gorilla5/u8  (fixedB V=8.4M — over-remeshed, needs re-evaluation)
  michael2/u17  (fixedB V=18M — over-remeshed, needs re-evaluation)

Group B — No MMP data, fixedB OK, Track A valid (9 shapes):
  centaur1/u14  david0/u16  gorilla8/u27  horse10/u15
  michael0/u15  michael0/u17  michael16/u16  victoria2/u15_okd  victoria2/u17

Group B2 — No MMP data, fixedB OK, Track A WRONG (1 shape):
  gorilla5/u14  (fixedB needs re-evaluation — likely over-remeshed like gorilla5/u8)

Group C — No fixedB (needs Phase 0 first):
  (dog0/u15 moved to A2 — fixedB now generated)

Group D — fixedB dir broken (NPZ missing, B3 job failed):
  michael16/u17  (no MMP data)
```

## fixedB Sliver Counts (pre-B3.5)

| Shape/sweep | slivers <1° |
|---|---|
| cat0/u16 | 1,965 |
| cat0/u17 | 2,240 |
| cat2/u20 | 5,065 |
| centaur0/u8 | 7,679 |
| centaur0/u17 | 2,596 |
| centaur1/u14 | 9,013 |
| centaur5/u14 | 10,795 |
| centaur5/u19 | 1,915 |
| david0/u16 | 2,789 |
| david0/u17 | 4,553 |
| dog0/u17 | 4,256 |
| gorilla5/u14 | 273 |
| gorilla5/u8 | 278 |
| gorilla8/u27 | 5,786 |
| horse0/u8 | 7,557 |
| horse10/u14 | 10,934 |
| horse10/u15 | 1,918 |
| michael0/u15 | 1,932 |
| michael0/u17 | 4,685 |
| michael2/u14 | 4,311 |
| michael2/u17 | 109 |
| michael16/u16 | 1,924 |
| victoria0/u15 | 2,486 |
| victoria2/u15_okd | 2,055 |
| victoria2/u17 | 4,495 |
| wolf0/u8 | 7,539 |
| dog0/u15 | (need Phase 0 first) |
| michael16/u17 | (need Phase 0 first) |

## MMP Data File Format (for reference during translation)

**mesh_batch_cache/mesh_batch_<src>_<src>.npz:**
- `source_indices`: (n_src,) int64 — Gaussian embedded vertex index in OLD/TrackA space → **remap**
- `distances`: (n_src, V_mesh) float64 — geodesic dist to ALL mesh verts → **remap shape**

**gt_partial/sources_batch_0_<src>_<src+1>.npz:**
- `gaussian_positions`: (N_gauss, 3) float32 — preserved as-is
- `source_indices`: (n_src,) int64 — Gaussian embedded vertex index → **remap**
- `source_positions`: (n_src, 3) float64 — preserved as-is
- `geodesic_distances`: (n_src, N_gauss) float64 — pure values, **no remap needed**
- `closest_mesh_indices`: (N_gauss,) int64 — Gaussian embedded vertex index → **remap**
- `closest_mesh_distances`: (N_gauss,) float64 — preserved as-is
- `source_gaussian_indices`: (n_src,) int64 — Gaussian ordering index 0..N-1, **no remap**

**Translation key insight**: Only `source_indices`, `closest_mesh_indices`, and `distances` need remapping.
Gaussian ordering (0..N-1) is preserved across all vertex space changes.

**Distances remap**: build sparse new array (n_src, V_fixedB_b35):
- For each Gaussian k: `new_dists[:, gaussian_vertex_indices_fixedB_b35[k]] = old_dists[:, gaussian_vertex_indices_old[k]]`
- All other entries = inf (non-Gaussian fixedB vertices) → filled by FMM repair

## Steps

### Phase 0: Fix Missing fixedB Entries

- [ ] **0a** dog0/u15: run `geodesic_remesh_orphan_fix.py --bak-dir embedded_mesh.bak_pre_protected --force` → generates `embedded_mesh_fixedB/`
  - Affected: `TrainData/.../dog0/.../geodesic_distance/`
- [ ] **0b** michael16/u17: re-run `geodesic_remesh_orphan_fix.py --bak-dir embedded_mesh.bak_pre_protected --force` → generates fixedB NPZ
  - Affected: `TrainData/.../michael16/.../sweep_u17/geodesic_distance/`
- [ ] **0c** Verify both: check `_orphan_fix_stats.json` exists, status=review or ok, NPZ has vertices+faces+gaussian_vertex_indices

### Phase 1 (B3.5): Collapse Residual Slivers in fixedB

- [ ] **1a** Modify `scripts/tosca/subdivide/geodesic/collapse_slivers_and_remap.py`:
  - Add `--mesh_subdir` argument (default `embedded_mesh`)
  - After computing `cum_old_to_current`, save `np.save(mesh_dir / 'vertex_remap.npy', cum_old_to_current)` (shape V_old, dtype int64)
  - Also save `np.save(mesh_dir / 'vertex_remap_new_count.npy', np.array([n_new_verts]))`
  - No other logic changes; existing `_translate_*` functions still run for `embedded_mesh` default
  - Affected: `scripts/tosca/subdivide/geodesic/collapse_slivers_and_remap.py`

- [ ] **1b** Run B3.5 on all 28 fixedB dirs (after Phase 0):
  ```bash
  # From project root, activate geo_splat
  SHAPES_FILE=DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
  while IFS= read -r p; do [[ "$p" == "#"* ]] && continue
    python scripts/tosca/subdivide/geodesic/collapse_slivers_and_remap.py \
      --sweep "$p" --mesh_subdir embedded_mesh_fixedB
  done < "$SHAPES_FILE"
  ```
  Each run: updates `embedded_mesh_fixedB/geodesic_mesh_data.npz` in place, saves `vertex_remap.npy`
  - Affected: 28 `embedded_mesh_fixedB/geodesic_mesh_data.npz`

- [ ] **1c** Write `collapse_stats_b35.json` per sweep (output from collapse script — add if not already written)

### Phase 2: Verify fixedB+B3.5 Meshes

- [ ] **2a** Write spot-check script `planes/fixedB_migration/verify_fixedB_meshes.py`:
  - For each active sweep: load fixedB+B3.5 NPZ and Track A NPZ
  - Assert N_gaussian unchanged (all Gaussian vertices survived collapse)
  - Assert Gaussian positions match within 1e-5 tolerance (Track A vs fixedB+B3.5)
  - Assert 0 slivers < 1° (recount after B3.5)
  - Report any failures → STOP if any shape fails

- [ ] **2b** Run `verify_fixedB_meshes.py` — must pass all 28 shapes before proceeding
  - **STOP AND REVIEW if any shape has N_gaussian mismatch or position mismatch**

### Phase 3: Translate MMP Data

- [ ] **3a** Write translation script `planes/fixedB_migration/translate_mmp_to_fixedB.py`:
  - Arguments: `--sweep <path>` `--dry-run`
  - For each sweep, loads: Track A `embedded_mesh/geodesic_mesh_data.npz`, fixedB+B3.5 `embedded_mesh_fixedB/geodesic_mesh_data.npz`
  - Builds Gaussian vertex mapping: `old_gv_idx_to_new[gaussian_vertex_indices_A[k]] = gaussian_vertex_indices_fixedB[k]` for all k
  - **cat0/u17 special case**: 10 cache files AND all 32 gt_partial files are in OLD space;
    22 cache files are in Track A space.
    Use `embedded_mesh/geodesic_mesh_data.npz.bak_pre_collapse_20260523_045752` to get OLD gaussian_vertex_indices → fixedB mapping.
    Use current `embedded_mesh/geodesic_mesh_data.npz` gaussian_vertex_indices for the 22 Track-A-space cache files.
  - For each `mesh_batch_cache/mesh_batch_*.npz` (skip if `.bak_pre_translate_fixedB` backup already exists):
    - Backup file with suffix `.bak_pre_translate_fixedB`
    - Remap `source_indices` using Gaussian vertex mapping
    - Rebuild `distances` as (n_src, V_fixedB) sparse array (Gaussian entries preserved, rest = inf)
    - Save updated NPZ in place
  - For each `gt_partial/sources_batch_*.npz` (skip if backup exists):
    - Backup file with suffix `.bak_pre_translate_fixedB`
    - Remap `source_indices` and `closest_mesh_indices`
    - Save updated NPZ in place
  - Write `_translation_done.json` on success with: n_cache_translated, n_gt_translated, n_already_done

- [ ] **3b** Run translation on Group A shapes (16 shapes with MMP data):
  - First run with `--dry-run` to verify no mapping errors
  - Then run for real, check `_translation_done.json` written for each shape

- [ ] **3c** Run translation on Group C (dog0/u15):
  - Same as Group A; dog0/u15 is in Track A space
  
### Phase 4: Rename Embedded Meshes

- [ ] **4a** Rename for all 28 active sweeps:
  ```bash
  # embedded_mesh → embedded_mesh_backup  (Track A, now superseded)
  # embedded_mesh_fixedB → embedded_mesh  (new canonical)
  while IFS= read -r p; do [[ "$p" == "#"* ]] && continue
    geo="$p/geodesic_distance"
    mv "$geo/embedded_mesh" "$geo/embedded_mesh_backup"
    mv "$geo/embedded_mesh_fixedB" "$geo/embedded_mesh"
  done < DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
  ```
  - **Affected**: 28 sweep dirs (rename only, no file content changes)

### Phase 5: Validation Script

- [ ] **5a** Write `planes/fixedB_migration/validate_translation.py`:
  - Loads the new `embedded_mesh/geodesic_mesh_data.npz` (post-rename)
  - For each mesh_batch_cache file: verify `source_indices` are valid Gaussian vertex indices (in `gaussian_vertex_indices` array)
  - For each gt_partial file: verify `source_indices` and `closest_mesh_indices` are valid Gaussian vertex indices
  - Verify `distances` shape matches `(n_src, V_new_mesh)`
  - Flag any invalid indices or shape mismatches

- [ ] **5b** Run validation for all 28 shapes — must pass before FMM repair

### Phase 6: FMM Repair (Group A + C shapes with MMP data)

- [ ] **6a** Run `compute_fmm_sentinel_repair_v2.py` + `integrate_fmm_repair_v2.py` in parallel for all 17 shapes with MMP data
  - Use SLURM if available, else tmux parallelism
  - Dispatch script: `planes/fixedB_migration/dispatch_fmm_repair.sh`

- [ ] **6b** Verify repair output: `repair_partial/` files exist for each shape

### Phase 7: MMP from Scratch (Group B + D — 11 shapes)

- [ ] **7a** Run MMP for shapes with no MMP data:
  - centaur1/u14, david0/u16, gorilla5/u14, gorilla8/u27, horse10/u15
  - michael0/u15, michael0/u17, michael16/u16, michael16/u17, victoria2/u15_okd, victoria2/u17
  - Use existing SLURM MMP dispatch script

### Phase 8: Final Validation

- [ ] **8a** Run `step7b_validate_2026-05-22.py` for all 28 shapes
- [ ] **8b** Report: shapes passing, shapes with residual sentinels, any unexpected failures

## Decisions Log

- **2026-05-23**: Use fixedB+B3.5 as canonical mesh (not Track A) — better quality, no slivers from naive 3-split
- **2026-05-23**: Save `vertex_remap.npy` during B3.5 collapse for use in validation/translation
- **2026-05-23**: Translate only Gaussian vertex distances from old `distances` array; set non-Gaussian rows to inf (FMM repair fills them) — simpler than full mesh vertex mapping
- **2026-05-23**: Use `.bak_pre_translate_fixedB` suffix for MMP backup files to distinguish from Track A `.bak_pre_collapse_*` backups
- **2026-05-23**: cat0/u17 special case: 10 cache files in OLD space (pre-Track-A); use `.bak_pre_collapse_20260523_045752` of geodesic_mesh_data.npz to get OLD gaussian_vertex_indices

## Progress Log

- [ ] Phase 0: Fix broken fixedB (dog0/u15, michael16/u17)
- [ ] Phase 1: B3.5 collapse of all 28 fixedB dirs
- [ ] Phase 2: Mesh verification (must pass before Phase 3)
- [ ] Phase 3: MMP data translation (Group A=16 shapes + Group C=1 shape)
- [ ] Phase 4: Rename embedded_mesh dirs
- [ ] Phase 5: Translation validation
- [ ] Phase 6: FMM repair (17 shapes)
- [ ] Phase 7: MMP from scratch (11 shapes)
- [ ] Phase 8: Final validation

## Final Report

*(to be written when plan is complete)*
