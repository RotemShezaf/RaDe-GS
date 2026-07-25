# Plan — Bottom-up ω=0 rebuild of levels ON L0 (user algo, 2026-06-18)

Replaces the "snap the finished butterfly levels" approach (which folded/thrashed
on sharp human high-family levels). Build each family's non-L0 levels bottom-up so
on-L0 vertices never move and only new midpoints are projected.

## Algorithm (per shape, per family: high & low separately)
L0 = current finest (VTP reference) — NEVER modified.
1. **Coarsest level of the family** (= family base): snap its vertices to the
   **closest L0 VERTEX** (L0 is dense → accurate). Pin the 64 sources byte-exact
   to their L0 source positions.
2. **Each finer level** (one ω=0 butterfly step from the previous rebuilt level):
   - `butterfly_subdivide(prev, 1, omega=0)` → interpolating: prev vertices stay
     byte-fixed (leading rows), new edge-midpoints appended.
   - **Project ONLY the new midpoints** onto the **L0 surface** (plain closest
     point — NO normal-consistency; it confused edges).
   - **Pin sources** byte-exact.
   - **Fold-fix**: while folded faces exist, snap the fold-causing (non-source)
     vertices to the **closest L0 vertex** (any normal), iterate; then a
     **revert-to-interpolated** fallback guarantees 0 folds (the ω=0 interpolated
     mesh is fold-free) → a few vertices end ~0.01% off L0.
3. Connectivity comes from the subdivision (deterministic) and must match the
   existing level's face/vertex counts (verified; abort on mismatch).

## Decisions (12 Qs, 2026-06-18)
- Rebuild from coarsest (discard current non-L0 geometry, keep topology); L0 kept.
- Vertex-snap ONLY the coarsest; finer levels project to L0 surface.
- Each family separately. ω=0 interpolating. Project only new midpoints.
- Projection = plain closest surface point (NO normal-consistency).
- Connectivity via re-running ω=0 butterfly subdivision.
- Fold fix = snap fold-causing verts to closest L0 vertex (any), iterate.
- Geodesic: keep barycentric (on-surface → exact). Sources: byte-exact pinned.
- Output: overwrite mesh.ply + normals.npz; backup mesh.orig.ply / normals.orig.npz
  (once); skip levels already done (mesh.orig.ply present).
- Test: cat0 horse5 shark0 centaur0 michael0 michael19 victoria0 david0 dog0 gorilla1.

## Impl
`GenerateData/tosca_mesh/_rebuild_onL0.py` — `L0Projector` (build CGAL AABB tree
ONCE per shape, query many) + `butterfly_subdivide(omega=0)` from
`GenerateData/utils/mesh_subdivision.py`. Reuses face_normals / topology_report /
geometric_vertex_normals from `_snap_levels_to_L0.py`.

## Implementation (key gotchas)
- `_rebuild_onL0.py`: `L0Projector` builds the CGAL AABB tree ONCE — MUST keep the
  polyhedron alive (`self._P`) or queries SEGFAULT. Manifest key is `n_verts`.
- `_fold_fix`: project new midpoints → phase1 snap fold-causing verts to closest L0
  vertex (track l0map) → phase2 **collision resolution** (two verts on the same L0
  vertex → reassign to distinct verts of C={that L0 vertex}∪its L0 1-ring, pick
  no-fold + lowest local roughness) → phase3 revert remaining folded/degenerate to
  the ω=0-interpolated reference ⇒ guaranteed 0 folds + 0 degenerate.
- Collision resolution helps off-L0 only marginally (most off-L0 verts are
  wrong-side folds, not collisions): cat0 0.27→0.23%, shark0 5.3→5.0%, michael 0.42→0.39%.

## Validation (slivers + smoothness, rebuilt ω0 vs original ω0.4-0.6)
ω=0 rebuild is rougher: low-family ~+35-58% umbrella roughness, ~1.5-3x more
sub-10° slivers; high family ~neutral. Tradeoff accepted by user for vertices-on-L0.
Per-level table: `<shape>/validate_rebuild.json`; script `_validate_rebuild.py`.

## DONE (2026-06-18) — applied to ALL 87
`_rebuild_onL0.py --save` on all 87 (parallel srun). Result: **87/87 all_clean=True**,
0 not-clean levels. mesh.ply overwritten with the on-L0 rebuild; mesh.orig.ply =
original backup (514 non-L0 levels). ~99.7% of verts exactly on L0, ~0.3% reverted
(interpolated, ~0.001% off); sources byte-exact. L0 untouched.

## SUPERSEDED BY v2 (BFS-middle) + v3 (surface re-projection) — 2026-06-18
This bottom-up ω=0 rebuild is **v1**. Two follow-up fold-fix phases in the same
`_rebuild_onL0.py` (both default-on): **v2** `_bfs_middle_phase` (relocate fold-causers +
same-L0 collision-losers onto the minimax BFS-middle of neighbors' L0 counterparts) and
**v3** `_surface_reproject_phase` (re-project folded midpoints onto the nearest
normal-consistent L0 face — the correct sheet of a thin feature — keeping them ON the L0
surface). Together they cut off-L0 reverts **236,697 → 214,609 (v2) → 143,558 (v3, −39.3%)**
with NO regression and no sliver cost; all 87 re-saved (mesh.ply overwritten, mesh.orig.ply
untouched). v1/v2 outputs kept as `rebuild_onL0.v1.json`/`.v2.json`.
See **`plans/plan_bfs_middle_rebuild_2026-06-18.md`**. `--no_bfs_middle --no_surf_reproj`
reproduces this v1.

## Status
- [x] implement `_rebuild_onL0.py` (+ collision resolution)
- [x] test on 10 shapes → all clean, fast (~30-90s)
- [x] validation (slivers/smoothness) shown to user
- [x] APPLIED to all 87 (--save, overwrite mesh.ply + backup .orig)
- [ ] FOLLOW-UP: 34 shapes had gt_geodesic.npz computed on PRE-rebuild meshes →
      now STALE (vertices moved onto L0). Re-transfer geodesic (barycentric, cheap,
      no VTP) on the rebuilt meshes when the geodesic stage runs. Most shapes have
      no geodesic yet → computed fresh on the rebuilt meshes.
