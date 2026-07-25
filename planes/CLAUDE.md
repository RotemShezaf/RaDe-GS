# planes/ — Design Plans

This directory holds plans for multi-step tasks. Each plan is a markdown file (or subfolder for multi-file plans).

---

## Plan Policy

Before starting any task that touches more than one file or has more than two steps:
1. Ask if a plan is wanted.
2. Create a plan file here. Include: context, steps, dependencies between steps, affected files.
3. Ask if a new git branch is needed for this plan.
4. Update the plan as decisions are made and steps complete — **do not let the plan go stale**.
5. When plan is done, create a final report (update the plan's status + write summary).
6. Ask if relevant READMEs and CLAUDE.md files should be updated.
7. Ask if the plan branch should be merged.

**Plans are living documents**: update status inline, mark steps done, add decisions and their rationale.

---

## Active Plans

| Plan | File/Folder | Status | Branch |
|------|-------------|--------|--------|
| Sliver collapse + geodesic remap + orphan Gaussian fix | `fix/plane_repaire_bad vertexes_woth_fmm_and_orpha_gaussian` | **Track A: Complete** / **Track B B3: Complete** (26/28 fixedB dirs) | `merge-upstream` |
| Migrate all TOSCA sweeps to fixedB+B3.5 mesh | `fixedB_migration/plan.md` | **Phase 0: Not started** | `merge-upstream` |
| Restore pre-collapse meshes + sliver-split + FMM repair | `restore_and_sliver_split_plan.md` | **Phase 0: Not started** | `merge-upstream` |

---

## Completed Plans

*(Move plans here when their final report is written and the plan is closed.)*

---

## Plan File Conventions

Each plan file should contain:

```markdown
# Plan: <short title> (<date>)

## Context
Why this plan exists. What problem it solves. Link to related CLAUDE.md or README sections.

## Dependencies
- Depends on: <other plans or states>
- Blocked by: <what must be done first>

## Steps
1. [ ] Step description — affected files: …
2. [ ] Step description
…

## Decisions Log
- Decision X: rationale

## Progress Log (updated live)
- Step 1: done (timestamp)

## Final Report
*(written when plan is complete)*
```

---

## Current Plan: Sliver Collapse + Orphan Gaussian Fix

**File**: `fix/plane_repaire_bad vertexes_woth_fmm_and_orpha_gaussian`

### Summary

Two parallel tracks to fix TOSCA geodesic data quality:

**Track A — Collapse existing slivers** (live data recovery):
- Sliver-collapse + vertex remap on all 27 sweeps
- Translate `geodesic_mesh_data.npz`, `mesh_batch_cache/`, `gt_partial/` to new vertex indices
- Gap-fill missing MMP source slots
- FMM sentinel patch-repair
- **Status**: Track A **complete** — all 27 sweeps collapsed, 0 slivers, 26 SLURM jobs submitted for Track B

**Track B — Fix root cause** (parallel, independent):
- Patch `GenerateData/utils/geodesic_mesh_utils.py:repair_orphan_gaussians`
  - Old: naive 3-split → creates slivers
  - New: CGAL closest-face + snap-to-vertex (bary<1e-6) + snap-to-edge (bary<1e-3) + fallback 3-split
- Run on `embedded_mesh.bak_pre_protected/` → output to `embedded_mesh_fixedB/`
- Then MMP on fixedB meshes
- **Status**: 26 SLURM jobs submitted (81815..81840), pending completion + B3.5 collapse pass

### Pending Steps (Track B)
- B3.5: `collapse_slivers_and_remap.py` on each `embedded_mesh_fixedB/` (residual ~2k slivers)
- A4: MMP gap-fill — scan for missing source slots per collapsed sweep
- A5: FMM sentinel patch-repair on shapes with remaining sentinels
- A6: `step7b_validate_2026-05-22.py` per shape
- B4: MMP on `embedded_mesh_fixedB/`
- B5: Compare Track A vs Track B `gt_geodesic.npz` on cat0/u17

### Key Files

```
GenerateData/utils/geodesic_mesh_utils.py          ← repair_orphan_gaussians (patched in Track B)
scripts/tosca/subdivide/geodesic/
  collapse_slivers_and_remap.py                    ← Track A sliverfix + remap
  geodesic_remesh_orphan_fix.py                    ← Track B per-sweep re-remesh
  step7b_validate_2026-05-22.py                    ← Validation
  compute_fmm_sentinel_repair_v2.py                ← FMM patch repair (Track A5)
  integrate_fmm_repair_v2.py                       ← Overlay sentinels (Track A5)
TrainData/_geodesic_backups_2026-05-23/            ← Backups (tar.gz per sweep)
```

### Vertex Protection Rules (sliver collapse)
- **SOURCE_VERTS** (hard-protected): 32 MMP source vertex IDs per shape — never the loser
- **GAUSSIAN_VERTS** (soft-protected): Gaussian vertex indices — prefer as winner
- **FREE**: everything else — lower index wins
