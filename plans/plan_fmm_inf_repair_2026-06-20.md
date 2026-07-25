# Plan — FMM local-patch repair of Inf in mesh-vertex geodesic GT (2026-06-20)

## Context
64-source geodesic GT computed (VTP) on the v5 per-level meshes. 16/87 shapes have tiny
**per-source Inf** (centaur0 ~1255 src-vert pairs worst, most ≤100, 71 shapes 0 Inf). Root
cause: VTP wavefront fails to enter degenerate/sliver spots on a single-component L0, so a
few reachable verts are left Inf for SOME sources. gdist (MMP) is too slow (1 hr/source →
michael0 timed out) and leaves residual Inf → dead end.

## Approach (user: "use fmm repair, 3 ring; union-find for overlapping patches")
Reuse the existing FMM warm-start repair (`scripts/tosca/subdivide/geodesic/
compute_fmm_sentinel_repair_v3.py`), which is exactly local-patch FMM repair:
1. For each Inf vertex, **fixed 3-hop BFS** patch (`_bfs_fixed_hops`).
2. **Union-Find** merge patches that overlap (`UnionFind`; vertex_to_ii overlap → union) →
   unified patches.
3. Per unified patch: extract submesh (faces fully inside, drop zero-area), **warm-start FMM**
   `geodesic_distance_warm(sub_v, sub_f, sub_init)` with init = finite VTP dist / MAX_DISTANCE
   at Inf; run in a **fork child with timeout** (`_call_fmm_with_timeout`, SIGKILL — FMM can
   hang on bad configs). Repaired = result < ~999 (C MAX_DISTANCE).
v3 is hardcoded for the GAUSSIAN track (geodesic_mesh_data.npz, gaussian filter, mesh_batch_
cache). PORT the core to the mesh-vertex format; DROP the gaussian-vertex patch filter.

## Decisions (user, 2026-06-20)
- Fill Inf on the **L0 D0 source rows** via warm-FMM, then **re-transfer the fixed rows to all
  levels** via bary_map (same as the gdist fix). Surgical: only Inf entries change; VTP
  finite values untouched.
- **3 finite buffer rings**, auto-grow BFS to enclose each island; **union-find merges
  overlapping 3-ring patches** (confirmed v3 does this).
- **Defer & report** residual large Inf islands; vertex repair (collapse/snap degenerate L0
  verts) changes the mesh/GT → get user OK before doing it. Phase 2, conditional.

## Impl — `GenerateData/tosca_mesh/_fix_inf_fmm.py`
Reuse from v3 (import via importlib): `UnionFind`, `_bfs_fixed_hops`, `_call_fmm_with_timeout`,
`MAX_DISTANCE`, `geodesic_distance_warm`. Per shape:
1. Load L0 mesh + D0 (gt_geodesic.npz); build vert-adjacency CSR + vertex→face CSR.
2. corrupted sources = rows with any Inf; snapshot pre-fix rows
   (`gt_geodesic.vtp_corrupt_backup.npz`; don't overwrite if exists).
3. Per corrupted source: BFS-3-hop patches per Inf vert → union-find merge → per unified
   patch warm-FMM (timeout 60s) → D0[s, repaired] = fmm value. Track still-inf.
4. Pin source self-dist 0; save L0 D0; re-transfer fixed rows to every non-L0 level via
   bary_map; pin source self-dist 0 per level; save.
5. Write `inf_fmm_repair.json` (per-source inf before/after, still-inf, timing).
Run: one srun/shape on the 16 Inf shapes (parallel). Backups make it reversible.

## Validation
- Inf count per shape after repair (expect ~0; residual = degenerate islands FMM can't fill).
- Triangle inequality / source-symmetry unaffected (repair only fills Inf with local FMM).
- Report shapes with residual large islands → phase-2 vertex-fix decision (deferred).

## Status — DONE (2026-06-20)
- [x] plan (this file)
- [x] implement `GenerateData/tosca_mesh/_fix_inf_fmm.py` — THIN driver: builds meshinfo via
      `v3.load_mesh_and_components` (temp npz, all-vertices-"gaussian" so v3's group filter
      keeps every patch) and calls `v3.repair_one_source` per corrupted L0 source row; applies
      repairs to D0, re-transfers fixed rows to all levels via bary_map. Reuses the ENTIRE
      repair algorithm from v3.
- [x] smoke-test cat0 (10→0, 35s), centaur0 (4+583→0, 23s) — ALL_FIXED
- [x] ran all 16 Inf shapes (buffer_hops=3, fmm_timeout=60s): **16/16 ALL_FIXED, 0 residual**;
      **michael0 (gdist timed out 7h) fixed in 93s**. No large residual islands → phase-2
      vertex-fix NOT needed.
- [x] validated: post-repair **Inf=0** across all levels; source-symmetry max asym ≤0.044%bbox,
      **triangle inequality 0 violations** (1M triples/shape), 16/16 PASS.
- [x] docs (plan + GenerateData/CLAUDE.md + memory).

## RESULT
All 87 shapes have complete, **Inf-free**, validated **64-source** geodesic GT on the v5
meshes. FMM local-patch warm-start repair is the remedy for VTP per-source Inf (fast, exact-
seeded, reuses `compute_fmm_sentinel_repair_v3.repair_one_source`). Backups: per-shape
`level_0*/gt_geodesic.inf_backup.npz` (+ earlier `.vtp_corrupt_backup.npz` from the gdist try).
NOTE: per-shape `geodesic_validation.json` still show PRE-repair Inf (stale; GT itself is fixed).
